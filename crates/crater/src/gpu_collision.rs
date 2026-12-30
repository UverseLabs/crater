//! GPU broad phase for [`MeshColliderInstance::colliding_pairs`]. The GPU
//! walks B's query BVH once per triangle of A and keeps every pair that no
//! separating axis separates by more than a margin far above f32 error
//! (`gpu_collision.wgsl`). The kernel also certifies, one-sidedly, the
//! candidates the CPU's exact f64 raw-contact test is proven to accept (a
//! strict, error-bounded edge-through-interior crossing); the CPU test runs
//! only on the undecided rest, so the returned pairs are the CPU's exactly.
//! Every f32 operation of the kernel is bounded by magnitude-scaled terms;
//! data far from its local origin is recentred by exact f32 shifts first
//! (`gpu_vertices`), so those terms follow the mesh extent. When the host
//! cannot establish the bounds (non-finite or nearly singular transforms,
//! recentred coordinates beyond `MAX_GPU_COORDINATE`) the query runs the
//! exact CPU path instead.
mod resident;
pub use resident::{CollisionPairOutput, ResidentCollisionPairs};

use crate::gpu_pending_map::PendingMap;
use futures_channel::oneshot;
use glam::{DVec3, Mat4};

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::gpu_mesh_query::GpuPreparedMeshQuery;
use crate::{
    CollisionOptions, MeshCollider, MeshColliderInstance, SelfCollisionFilter, TrianglePair,
};

/// Relative margin (of the pair's combined extent) below which the GPU never
/// rejects a pair (covers the CPU's own f64 rounding near its tolerances).
/// The kernel's f32 errors are bounded separately, scaled by the coordinate
/// magnitudes (`separation_margin` in `gpu_collision.wgsl`).
const RELATIVE_MARGIN: f64 = 1.0e-5;

/// Largest coordinate magnitude (B's local frame, A's points as mapped) the
/// kernel runs on: the f32 projections of cross-product axes then stay
/// finite (edges <= 2^41, axes <= 2^83, projections < 2^125); larger
/// configurations take the exact CPU path.
const MAX_GPU_COORDINATE: f64 = (1u64 << 40) as f64;

/// Bit 31 of an emitted A index: the GPU certified the pair as a contact.
const CERTIFIED: u32 = 0x8000_0000;

/// Smallest candidate readback window (8 KiB).
const MIN_WINDOW: u32 = 1024;

fn readback_buffer(device: &wgpu::Device, window: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute collision candidate readback"),
        size: 8 + u64::from(window) * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

/// Prepared buffers for one ordered pair of colliders.
pub struct GpuPreparedCollision {
    device: GpuMeshDevice,
    _a_buffers: [wgpu::Buffer; 2],
    _b_query: GpuPreparedMeshQuery,
    pairs: wgpu::Buffer,
    count: wgpu::Buffer,
    params: wgpu::Buffer,
    // Count (padded to 8 bytes) then the first `window` candidates, read
    // in one round trip; the window follows the last query's count.
    readback: wgpu::Buffer,
    window: u32,
    pipeline: wgpu::ComputePipeline,
    bind_group: Option<wgpu::BindGroup>,
    dispatch: (u32, u32),
    capacity: u32,
    a_triangles: usize,
    b_triangles: usize,
    extents: (f64, f64),
    // Largest |coordinate| of A's and B's local vertices (transform error
    // bounds, `gpu_collision_frame`, and the kernel's projection bounds).
    max_coordinates: (f64, f64),
    // The same bounds over the vertices the GPU holds (smaller when
    // recentred), the exact f32-valued shifts (zero when not recentred) and
    // the shifted vertices' rounding bounds (`gpu_vertices`).
    gpu_max: (f64, f64),
    shifts: (DVec3, DVec3),
    residuals: (f64, f64),
    // Whether bit 31 of an emitted A index is the contact certificate (A
    // indices must then fit in 31 bits).
    certify: bool,
    resident: Option<resident::Pipelines>,
}

fn mesh_extent(mesh: &crate::Mesh) -> f64 {
    let bounds = mesh.bounds();
    f64::from((bounds.max - bounds.min).max_element())
}

fn max_coordinate(mesh: &crate::Mesh) -> f64 {
    let bounds = mesh.bounds();
    f64::from(bounds.min.abs().max(bounds.max.abs()).max_element())
}

/// A mesh is recentred for the GPU when its largest coordinate exceeds this
/// many times its extent (UTM-style data far from its local origin). Below
/// it the GPU keeps the source coordinates bit for bit.
const RECENTRE_RATIO: f64 = 4.0;

/// The vertices the GPU holds for one mesh: the source vertices, or (data
/// far from its local origin) the vertices minus an f32-valued `shift`.
struct GpuVertices {
    /// Exact f32 values; zero when not recentred.
    shift: DVec3,
    /// `None`: the source vertices themselves.
    shifted: Option<Vec<[f32; 3]>>,
    /// Bound on |v' - (v - shift)|_inf over all vertices (0 when every
    /// subtraction was exact, the usual case).
    residual: f64,
    /// Bound on |v'|_inf over the vertices the GPU holds.
    max: f64,
}

/// `x - c` rounded to f32 and a bound on its rounding error. In f64,
/// d + e is the exact difference (two-sum, f64 has no contraction here)
/// and `d - y` is exact (y is d rounded to f32), so the error of y is at
/// most |d - y| + |e|.
fn shifted_coordinate(x: f32, c: f64) -> (f32, f64) {
    let x = f64::from(x);
    let d = x - c;
    let z = d - x;
    let e = (x - (d - z)) + (-c - z);
    let y = d as f32;
    (y, (d - f64::from(y)).abs() + e.abs())
}

fn gpu_vertices(mesh: &crate::Mesh) -> GpuVertices {
    let max = max_coordinate(mesh);
    let extent = mesh_extent(mesh);
    let source = GpuVertices {
        shift: DVec3::ZERO,
        shifted: None,
        residual: 0.0,
        max,
    };
    if !(max.is_finite() && extent > 0.0 && max > RECENTRE_RATIO * extent) {
        return source;
    }
    // The bounds centre snapped to a multiple of a power of two q <= extent
    // (exact in f64), then made an f32 value: for data far from the origin
    // every v - shift is then usually exact in f32 (Sterbenz-like); any
    // rounding is measured into `residual`.
    let bounds = mesh.bounds();
    let q = 2f64.powi(extent.log2().floor() as i32);
    let centre = (bounds.min.as_dvec3() + bounds.max.as_dvec3()) * 0.5;
    let shift = ((centre / q).round() * q).as_vec3().as_dvec3();
    let mut residual = 0.0f64;
    let mut shifted_max = 0.0f64;
    let shifted = mesh
        .vertices()
        .iter()
        .map(|v| {
            let mut out = [0.0f32; 3];
            for axis in 0..3 {
                let (y, error) = shifted_coordinate(v[axis], shift[axis]);
                residual = residual.max(error);
                shifted_max = shifted_max.max(f64::from(y.abs()));
                out[axis] = y;
            }
            out
        })
        .collect();
    // Slack for the rounding of the residual sums (each at most 2^-52 off).
    let residual = residual * (1.0 + 1.0e-12);
    if !(residual.is_finite() && shifted_max.is_finite()) || shifted_max >= max {
        return source;
    }
    GpuVertices {
        shift,
        shifted: Some(shifted),
        residual,
        max: shifted_max,
    }
}

impl GpuMeshDevice {
    /// Prepares the GPU broad phase of `a` against `b` (any instances of
    /// these colliders). Candidate storage starts at four pairs per triangle
    /// and grows when a query needs more.
    pub fn prepare_collision(
        &self,
        a: &MeshCollider,
        b: &MeshCollider,
    ) -> GpuMeshAssetResult<GpuPreparedCollision> {
        self.check_device()?;
        let (a_mesh, b_mesh) = (a.mesh(), b.mesh());
        if a_mesh.triangle_count() == 0 || b_mesh.triangle_count() == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        // Data far from its local origin is recentred by exact f32 shifts,
        // so the kernel's magnitude-scaled error bounds (and the contact
        // certificate) see the mesh extent, not the distance to the origin.
        let (a_gpu, b_gpu) = (gpu_vertices(a_mesh), gpu_vertices(b_mesh));
        let b_query = match &b_gpu.shifted {
            Some(vertices) => {
                let shifted = crate::Mesh::new(vertices.clone(), b_mesh.triangles().to_vec())
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                self.prepare_mesh_query(&shifted)?
            }
            None => self.prepare_mesh_query(b_mesh)?,
        };
        let device = self.raw_device();
        let init = |label, contents: &[u8]| {
            crate::gpu_kept::KeptDevice::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                },
            )
        };
        let positions: Vec<[f32; 4]> = a_gpu
            .shifted
            .as_deref()
            .unwrap_or(a_mesh.vertices())
            .iter()
            .map(|p| [p[0], p[1], p[2], 0.0])
            .collect();
        let triangles: Vec<[u32; 4]> = a_mesh
            .triangles()
            .iter()
            .map(|t| [t[0], t[1], t[2], 0])
            .collect();
        let a_buffers = [
            init(
                "BoolCompute collision A positions",
                bytemuck::cast_slice(&positions),
            ),
            init(
                "BoolCompute collision A triangles",
                bytemuck::cast_slice(&triangles),
            ),
        ];
        let limits = self.raw_limits();
        let groups = a_mesh.triangle_count().div_ceil(64);
        let max = limits.max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "collision dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            });
        }
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute collision parameters"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute collision candidate count"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU collision shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_collision.wgsl").into()),
        });
        let pipeline = device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU collision pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("candidates"),
            compilation_options: Default::default(),
            cache: None,
        });
        let capacity = a_mesh.triangle_count().saturating_mul(4).clamp(1024, 1 << 26) as u32;
        let mut prepared = GpuPreparedCollision {
            device: self.clone(),
            _a_buffers: a_buffers,
            _b_query: b_query,
            pairs: count.clone(),
            count,
            params,
            readback: readback_buffer(device, MIN_WINDOW),
            window: MIN_WINDOW,
            bind_group: None,
            pipeline,
            dispatch: (x as u32, y as u32),
            capacity: 0,
            a_triangles: a_mesh.triangle_count(),
            b_triangles: b_mesh.triangle_count(),
            extents: (mesh_extent(a_mesh), mesh_extent(b_mesh)),
            max_coordinates: (max_coordinate(a_mesh), max_coordinate(b_mesh)),
            gpu_max: (a_gpu.max, b_gpu.max),
            shifts: (a_gpu.shift, b_gpu.shift),
            residuals: (a_gpu.residual, b_gpu.residual),
            resident: None,
            certify: a_mesh.triangle_count() <= CERTIFIED as usize,
        };
        prepared.allocate(capacity);
        Ok(prepared)
    }
}

impl GpuPreparedCollision {
    /// Fits the readback window to `count` with headroom: grows past it,
    /// shrinks when it is eight times larger.
    fn resize_window(&mut self, count: u32) {
        let fitted = count
            .saturating_mul(2)
            .next_power_of_two()
            .clamp(MIN_WINDOW, self.capacity.max(MIN_WINDOW));
        if fitted > self.window || fitted.saturating_mul(8) <= self.window {
            self.window = fitted;
            self.readback = readback_buffer(self.device.raw_device(), fitted);
        }
    }

    fn allocate(&mut self, capacity: u32) {
        let device = self.device.raw_device();
        self.capacity = capacity;
        self.pairs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute collision candidates"),
            size: u64::from(capacity) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let [b_positions, b_triangles, b_nodes] = self._b_query.buffers();
        let buffers = [
            &self._a_buffers[0],
            &self._a_buffers[1],
            b_positions,
            b_triangles,
            b_nodes,
            &self.pairs,
            &self.count,
            &self.params,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute collision bind group"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        }));
    }

    /// The exact `MeshColliderInstance::colliding_pairs` of `a` against `b`
    /// (instances of the prepared colliders), from GPU candidates. Self
    /// filters other than `Disabled` are refused.
    pub async fn colliding_pairs(
        &mut self,
        a: MeshColliderInstance<'_>,
        b: MeshColliderInstance<'_>,
        options: CollisionOptions,
    ) -> GpuMeshAssetResult<Vec<TrianglePair>> {
        self.submit(a, b, options)?.colliding_pairs().await
    }

    /// The conservative GPU candidate pairs (unsorted, may contain pairs the
    /// exact test rejects).
    pub async fn candidates(
        &mut self,
        a: MeshColliderInstance<'_>,
        b: MeshColliderInstance<'_>,
        options: CollisionOptions,
    ) -> GpuMeshAssetResult<Vec<TrianglePair>> {
        self.submit(a, b, options)?.candidates().await
    }

    /// Submits the candidate search and its readback without waiting, so
    /// several prepared pairs can be in flight; finish with
    /// [`GpuCollisionQuery::colliding_pairs`] or
    /// [`GpuCollisionQuery::candidates`]. When the kernel's error bounds
    /// cannot be established for these transforms, nothing is submitted and
    /// the query answers with the exact CPU path.
    pub fn submit<'q, 'a, 'b>(
        &'q mut self,
        a: MeshColliderInstance<'a>,
        b: MeshColliderInstance<'b>,
        options: CollisionOptions,
    ) -> GpuMeshAssetResult<GpuCollisionQuery<'q, 'a, 'b>> {
        let frame = self.checked_frame(a, b, options)?;
        let pending = frame.map(|frame| self.encode(frame));
        Ok(GpuCollisionQuery { prepared: self, a, b, options, frame, pending })
    }

    fn checked_frame(
        &self,
        a: MeshColliderInstance<'_>,
        b: MeshColliderInstance<'_>,
        options: CollisionOptions,
    ) -> GpuMeshAssetResult<Option<Frame>> {
        self.device.check_device()?;
        let (a_mesh, _, a_scale) = a.gpu_parts();
        let (b_mesh, _, b_scale) = b.gpu_parts();
        if a_mesh.triangle_count() != self.a_triangles
            || b_mesh.triangle_count() != self.b_triangles
            || options.self_collision != SelfCollisionFilter::Disabled
        {
            return Err(GpuMeshAssetError::Execution(
                "GPU collision needs instances of the prepared colliders and no self filter".into(),
            ));
        }
        // Source B magnitude (the CPU's f64 rounding of fl(M b)); the GPU's
        // own magnitudes (recentred when far from the origin).
        let (_, b_max) = self.max_coordinates;
        let (a_gpu_max, b_gpu_max) = self.gpu_max;
        let (a_residual, b_residual) = self.residuals;
        // Combined extent in B's local units, generously.
        let extent = (self.extents.0 * a_scale / b_scale).max(self.extents.1) * 2.0;
        let requested = (finite(options.absolute_tolerance) / b_scale)
            + finite(options.relative_tolerance) * extent;
        // The kernel adds, per thread, the GPU points' distance bounds from
        // the mapped CPU configuration (`a_error`, `b_error` and its own f32
        // evaluation) and the projections' rounding, all scaled by the
        // coordinate magnitudes it sees (`separation_margin` in the shader).
        let margin = requested.max(RELATIVE_MARGIN * extent) * (1.0 + 1.0e-6);
        let frame = crate::collision::gpu_collision_frame(
            a,
            b,
            a_gpu_max,
            b_max,
            self.shifts,
            a_residual,
        )
        .and_then(|frame| {
            // B's GPU vertices are within `b_residual` of b - b_shift.
            let b_error = frame.b_error + b_residual;
            // |G a'|_inf <= |G|_inf a_max + |t|_inf (f32 entries, exact).
            let columns = frame.b_from_a.to_cols_array_2d();
            let row = |i: usize| {
                (columns[0][i].abs() + columns[1][i].abs() + columns[2][i].abs()) as f64
                    * a_gpu_max
                    + columns[3][i].abs() as f64
            };
            let reach = row(0).max(row(1)).max(row(2)).max(b_gpu_max)
                + margin
                + frame.a_error
                + b_error;
            let fits = reach * (1.0 + 1.0e-6) <= MAX_GPU_COORDINATE;
            fits.then(|| Frame {
                b_from_a: frame.b_from_a,
                margin: round_up(margin),
                a_error: round_up(frame.a_error * 1.0001),
                b_error: round_up(b_error * 1.0001),
                b_max: round_up(b_gpu_max),
            })
        });
        Ok(frame)
    }

    /// Writes the parameters and submits the search and the windowed
    /// readback copy, with its map requested.
    fn encode(&mut self, frame: Frame) -> PendingRead {
        let (mut encoder, window) = self.encode_search(frame, false);
        encoder.copy_buffer_to_buffer(&self.count, 0, &self.readback, 0, 4);
        encoder.copy_buffer_to_buffer(&self.pairs, 0, &self.readback, 8, u64::from(window) * 8);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        PendingRead::start(&self.readback, submission, window)
    }

    fn encode_search(&self, frame: Frame, resident: bool) -> (wgpu::CommandEncoder, u32) {
        let mut params = [0u32; 24];
        params[..16].copy_from_slice(bytemuck::cast_slice(&frame.b_from_a.to_cols_array()));
        params[16] = frame.margin.to_bits();
        params[17] = self.capacity;
        params[18] = u32::from(self.certify);
        params[19] = frame.a_error.to_bits();
        params[20] = frame.b_error.to_bits();
        params[21] = frame.b_max.to_bits();
        params[22] = u32::from(resident);
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        queue.write_buffer(&self.count, 0, &[0; 8]);
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU collision candidates"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU collision candidates"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref(), &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        (encoder, self.window.min(self.capacity))
    }
}

/// A submitted candidate search; the GPU works while other queries are
/// submitted.
pub struct GpuCollisionQuery<'q, 'a, 'b> {
    prepared: &'q mut GpuPreparedCollision,
    a: MeshColliderInstance<'a>,
    b: MeshColliderInstance<'b>,
    options: CollisionOptions,
    // `None` (and no submission) when the host could not bound the kernel's
    // arithmetic: the exact CPU path then answers.
    frame: Option<Frame>,
    pending: Option<PendingRead>,
}

/// The per-query kernel parameters besides the capacity and certificate
/// switch: B-from-A matrix, broad-phase margin, the transform error bounds
/// of A's and B's points (`gpu_collision_frame`) and B's largest coordinate,
/// each rounded up to f32.
#[derive(Clone, Copy)]
struct Frame {
    b_from_a: Mat4,
    margin: f32,
    a_error: f32,
    b_error: f32,
    b_max: f32,
}

/// The smallest f32 at least `value` (finite non-negative `value`).
fn round_up(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        rounded.next_up()
    } else {
        rounded
    }
}

impl GpuCollisionQuery<'_, '_, '_> {
    /// The exact `MeshColliderInstance::colliding_pairs` from the candidates:
    /// certified pairs are kept, the CPU's exact test decides the rest.
    pub async fn colliding_pairs(self) -> GpuMeshAssetResult<Vec<TrianglePair>> {
        let (a, b, options) = (self.a, self.b, self.options);
        if self.pending.is_none() {
            return Ok(a.colliding_pairs(b, options));
        }
        if !self.prepared.certify {
            let pairs = self.words(pair_from_word).await?;
            return Ok(crate::collision::exact_pairs_from_candidates(
                a, b, options, pairs,
            ));
        }
        // Sort key: A index, B index, then 1 for undecided (0 certified),
        // built straight from the mapped readback.
        let keys = self
            .words(|[x, y]| {
                let pair = (u64::from(x & !CERTIFIED) << 32) | u64::from(y);
                (pair << 1) | u64::from(x & CERTIFIED == 0)
            })
            .await?;
        Ok(crate::collision::exact_pairs_from_certified_keys(
            a, b, options, keys,
        ))
    }

    /// The conservative candidate pairs (unsorted).
    pub async fn candidates(self) -> GpuMeshAssetResult<Vec<TrianglePair>> {
        if self.pending.is_none() {
            // The exact pairs are a valid (tightest) candidate set.
            return Ok(self.a.colliding_pairs(self.b, self.options));
        }
        let mask = if self.prepared.certify { !CERTIFIED } else { u32::MAX };
        self.words(|[x, y]| pair_from_word([x & mask, y])).await
    }

    /// Diagnostic census: the number of candidates and how many of them the
    /// GPU certified as contacts (the exact CPU test runs on the rest).
    #[doc(hidden)]
    pub async fn candidate_census(self) -> GpuMeshAssetResult<(usize, usize)> {
        if self.pending.is_none() {
            return Ok((self.a.colliding_pairs(self.b, self.options).len(), 0));
        }
        let certify = self.prepared.certify;
        let flags = self.words(|[x, _]| certify && x & CERTIFIED != 0).await?;
        let certified = flags.iter().filter(|&&flag| flag).count();
        Ok((flags.len(), certified))
    }

    /// The emitted candidate words (A index with the certificate bit, B
    /// index), unsorted, each converted by `convert` as it is read from the
    /// mapped readback (no intermediate copies).
    async fn words<T>(self, convert: impl Fn([u32; 2]) -> T) -> GpuMeshAssetResult<Vec<T>> {
        let prepared = self.prepared;
        let (Some(frame), Some(mut pending)) = (self.frame, self.pending) else {
            unreachable!("CPU-path queries return before reading words");
        };
        let read = |bytes: &[u8], out: &mut Vec<T>| {
            out.extend(bytes.chunks_exact(8).map(|word| {
                let half = |at: usize| {
                    u32::from_le_bytes(word[at..at + 4].try_into().expect("four bytes"))
                };
                convert([half(0), half(4)])
            }));
        };
        loop {
            let window = pending.window;
            let capacity = prepared.capacity;
            let (count, mut pairs) = pending
                .finish(&prepared.device, &prepared.readback, |bytes| {
                    let count = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
                    let mut pairs = Vec::new();
                    if count <= capacity {
                        pairs.reserve_exact(count as usize);
                        let found = count.min(window) as usize;
                        read(&bytes[8..8 + found * 8], &mut pairs);
                    }
                    (count, pairs)
                })
                .await?;
            if count > capacity {
                // Too many candidates: grow to the reported count and rerun.
                prepared.allocate(count.next_power_of_two());
                prepared.resize_window(count);
                pending = prepared.encode(frame);
                continue;
            }
            if count > window {
                // Beyond the window: one more round trip for the rest.
                let rest = u64::from(count - window) * 8;
                let extra = prepared
                    .device
                    .raw_device()
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute collision candidate overflow readback"),
                        size: rest,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    });
                let mut encoder = prepared
                    .device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(
                    &prepared.pairs,
                    u64::from(window) * 8,
                    &extra,
                    0,
                    rest,
                );
                let submission = prepared.device.raw_queue().submit([encoder.finish()]);
                PendingRead::start(&extra, submission, 0)
                    .finish(&prepared.device, &extra, |bytes| read(bytes, &mut pairs))
                    .await?;
            }
            prepared.resize_window(count);
            return Ok(pairs);
        }
    }
}

fn pair_from_word([triangle_a, triangle_b]: [u32; 2]) -> TrianglePair {
    TrianglePair {
        triangle_a,
        triangle_b,
    }
}

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// A mapped readback in flight.
struct PendingRead {
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    window: u32,
    /// Takes the mapping back when the call is dropped.
    mapping: PendingMap,
}

impl PendingRead {
    fn start(buffer: &wgpu::Buffer, submission: wgpu::SubmissionIndex, window: u32) -> Self {
        let (sender, receiver) = oneshot::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        Self {
            submission,
            receiver,
            window,
            mapping: PendingMap::new(buffer),
        }
    }

    /// Waits for the mapping and hands the mapped bytes to `read`.
    async fn finish<R>(
        self,
        device: &GpuMeshDevice,
        buffer: &wgpu::Buffer,
        read: impl FnOnce(&[u8]) -> R,
    ) -> GpuMeshAssetResult<R> {
        #[cfg(not(target_arch = "wasm32"))]
        device.finish_polled(self.submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = self.submission;
        let mapped = self
            .receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("collision map callback dropped".into()))?;
        self.mapping.settled();
        if let Err(error) = mapped {
            buffer.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        let result = {
            let mapped = buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()));
            match mapped {
                Ok(bytes) => Ok(read(&bytes)),
                Err(error) => Err(error),
            }
        };
        buffer.unmap();
        let result = result?;
        device.check_device()?;
        Ok(result)
    }
}
