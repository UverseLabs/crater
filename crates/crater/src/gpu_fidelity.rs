//! GPU sampled directed surface fidelity (source samples to a target
//! [`GpuPreparedMeshQuery`]), the f32 counterpart of
//! [`crate::sampled_directed_surface_fidelity`]. Source samples are the
//! CPU's stratum centroids (`subdivisions²` equal-area barycentric strata per
//! triangle) with their normalized area weights, built in f64 once at
//! preparation; degenerate facets keep a zero weight unless the whole source
//! is degenerate, which falls back to uniform weights. Each evaluation runs
//! the GPU closest-point batch over the samples and reduces the maximum
//! distance and the weighted distance moments on the GPU
//! (`gpu_fidelity.wgsl`); 32 bytes of totals stay resident. One evaluation is
//! one submission; [`GpuPreparedFidelity::evaluate_resident_group`] submits
//! many pairs at once and reads every member's totals in one round trip.
use futures_channel::oneshot;
use glam::Vec3;

use crate::Mesh;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::gpu_mesh_query::{GpuPreparedClosestPointBatch, GpuPreparedMeshQuery};

/// Samples per `partial_sums` workgroup (256 threads, 4 samples each).
const SAMPLES_PER_WORKGROUP: usize = 1024;

/// From this many samples in one submission, the closest pass takes the
/// near-surface (eight-lane, ICP) dispatch: fidelity samples lie on a source
/// surface, usually close to the target, so traversals are short and
/// throughput wins (Medium x1 0.37 vs 0.61 ms, Huge x1 7.4 vs 13.2 ms, Giant
/// x1 78 vs 99 ms, Small x10 group 0.18 vs 0.23 ms). A lone Small pair (960
/// samples) is latency bound and keeps the cooperative pass (0.09 vs
/// 0.10 ms).
const NEAR_SURFACE_SAMPLES: usize = 1 << 12;

/// One-way sampled fidelity read back from the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSurfaceFidelity {
    pub sample_count: usize,
    pub positive_area_sample_count: usize,
    pub source_surface_area: f64,
    pub sampled_chamfer_mean_distance: f64,
    pub sampled_chamfer_root_mean_square_distance: f64,
    /// Largest sample distance: a lower bound on directed Hausdorff.
    pub sampled_hausdorff_lower_bound: f64,
    /// The lower bound plus the source covering radius (longest edge over
    /// subdivisions), as in the CPU contract.
    pub covering_hausdorff_upper_bound: f64,
}

/// Prepared samples, closest-point batch and reduction buffers.
pub struct GpuPreparedFidelity {
    device: GpuMeshDevice,
    batch: GpuPreparedClosestPointBatch,
    totals: wgpu::Buffer,
    readback: wgpu::Buffer,
    partial_pipeline: wgpu::ComputePipeline,
    final_pipeline: wgpu::ComputePipeline,
    partial_bind_group: wgpu::BindGroup,
    final_bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
    /// One `partial_sums` workgroup writes the totals itself.
    single_group: bool,
    sample_count: usize,
    positive_area_sample_count: usize,
    source_surface_area: f64,
    covering_radius: f64,
}

/// Sample positions, normalized weights, positive-area sample count, source
/// area and covering radius.
type Strata = (Vec<Vec3>, Vec<f32>, usize, f64, f64);

/// The CPU's stratum centroids, their normalized weights, the source area
/// and the covering radius.
fn stratified_samples(source: &Mesh, subdivisions: usize) -> GpuMeshAssetResult<Strata> {
    let per_triangle = subdivisions * subdivisions;
    let count = source
        .triangle_count()
        .checked_mul(per_triangle)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "fidelity samples",
        })?;
    let mut areas = Vec::with_capacity(source.triangle_count());
    let mut total_area = 0.0_f64;
    let mut maximum_edge = 0.0_f64;
    let n = subdivisions as f64;
    let lattice = |i: usize, j: usize| [1.0 - (i + j) as f64 / n, i as f64 / n, j as f64 / n];
    let centroid = |points: [[f64; 3]; 3]| {
        let b: [f64; 3] =
            std::array::from_fn(|axis| (points[0][axis] + points[1][axis] + points[2][axis]) / 3.0);
        let sum = b[0] + b[1] + b[2];
        [b[0] / sum, b[1] / sum, b[2] / sum]
    };
    for &[ia, ib, ic] in source.triangles() {
        let vertex = |i: u32| Vec3::from(source.vertices()[i as usize]).as_dvec3();
        let (a, b, c) = (vertex(ia), vertex(ib), vertex(ic));
        let area = 0.5 * (b - a).cross(c - a).length();
        if !area.is_finite() {
            return Err(GpuMeshAssetError::Execution(
                "fidelity source area is not finite".into(),
            ));
        }
        areas.push(area);
        total_area += area;
        maximum_edge = maximum_edge
            .max(a.distance(b))
            .max(b.distance(c))
            .max(c.distance(a));
        let mut push = |bary: [f64; 3]| {
            let p = a * bary[0] + b * bary[1] + c * bary[2];
            positions.push(p.as_vec3());
        };
        for i in 0..subdivisions {
            for j in 0..(subdivisions - i) {
                push(centroid([
                    lattice(i, j),
                    lattice(i + 1, j),
                    lattice(i, j + 1),
                ]));
                if i + j + 1 < subdivisions {
                    push(centroid([
                        lattice(i + 1, j),
                        lattice(i + 1, j + 1),
                        lattice(i, j + 1),
                    ]));
                }
            }
        }
    }
    let use_area = total_area > 0.0 && total_area.is_finite();
    let mut weights = Vec::with_capacity(count);
    let mut positive = 0;
    for &area in &areas {
        positive += if area > 0.0 { per_triangle } else { 0 };
        let weight = if use_area {
            area / per_triangle as f64 / total_area
        } else {
            1.0
        };
        weights.extend(std::iter::repeat_n(weight as f32, per_triangle));
    }
    Ok((positions, weights, positive, total_area, maximum_edge / n))
}

impl GpuPreparedMeshQuery {
    /// Prepares directed fidelity from `source` to this mesh.
    pub fn prepare_sampled_fidelity(
        &self,
        source: &Mesh,
        subdivisions: u32,
    ) -> GpuMeshAssetResult<GpuPreparedFidelity> {
        self.prepare_fidelity(source, subdivisions, false)
    }

    /// `two_pass` keeps the partial/final reduction even when one workgroup
    /// holds every sample (tests compare it with the single-group skip).
    fn prepare_fidelity(
        &self,
        source: &Mesh,
        subdivisions: u32,
        two_pass: bool,
    ) -> GpuMeshAssetResult<GpuPreparedFidelity> {
        let device = self.device().clone();
        device.check_device()?;
        if source.triangle_count() == 0 || subdivisions == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let (positions, weights, positive_area_sample_count, source_surface_area, covering_radius) =
            stratified_samples(source, subdivisions as usize)?;
        let batch = self.prepare_closest_points(&positions)?;
        let sample_count = positions.len();
        let groups = sample_count.div_ceil(SAMPLES_PER_WORKGROUP);
        let max = device.raw_limits().max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "fidelity dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            });
        }
        let raw = device.raw_device();
        let init = |label, contents: &[u8], usage| {
            wgpu::util::DeviceExt::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                },
            )
        };
        let weights = init(
            "BoolCompute fidelity weights",
            bytemuck::cast_slice(&weights),
            wgpu::BufferUsages::STORAGE,
        );
        let partials = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute fidelity partials"),
            // Two entries (32 bytes) per workgroup; two zero-initialized
            // workgroups force the two-pass reduction.
            size: if two_pass { groups.max(2) } else { groups } as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // Zero-initialized, as the shader's running maximum requires.
        let maximum = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute fidelity maximum"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let totals = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident fidelity totals"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The shader's opaque zero (a uniform no compiler can fold).
        let zero = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute fidelity opaque zero"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute fidelity readback"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU fidelity shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_fidelity.wgsl").into()),
        });
        let pipeline = |entry_point| {
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU fidelity pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let partial_pipeline = pipeline("partial_sums");
        let final_pipeline = pipeline("final_sums");
        let bind = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute fidelity bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let partial_bind_group = bind(
            &partial_pipeline,
            &[
                (0, batch.output_buffer()),
                (1, &weights),
                (2, &partials),
                (3, &maximum),
                (4, &totals),
                (5, &zero),
            ],
        );
        let final_bind_group = bind(
            &final_pipeline,
            &[(2, &partials), (3, &maximum), (4, &totals), (5, &zero)],
        );
        Ok(GpuPreparedFidelity {
            device,
            batch,
            totals,
            readback,
            partial_pipeline,
            final_pipeline,
            partial_bind_group,
            final_bind_group,
            dispatch: (x as u32, y as u32),
            single_group: groups == 1 && !two_pass,
            sample_count,
            positive_area_sample_count,
            source_surface_area,
            covering_radius,
        })
    }
}

impl GpuPreparedFidelity {
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Phase `phase` of the closest-point dispatches; false past the last
    /// one. `near_surface` (see [`NEAR_SURFACE_SAMPLES`]) selects the
    /// eight-lane dispatch, otherwise the batch's `project_resident` choice.
    fn encode_closest(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        phase: usize,
        near_surface: bool,
    ) -> bool {
        let Some(&(pipeline, bind_group, (x, y))) =
            self.batch.projection_dispatches(near_surface).get(phase)
        else {
            return false;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        true
    }

    /// The partial and final reductions into the resident totals.
    fn encode_reduction(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.partial_pipeline);
        pass.set_bind_group(0, &self.partial_bind_group, &[]);
        pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        if self.single_group {
            return;
        }
        pass.set_pipeline(&self.final_pipeline);
        pass.set_bind_group(0, &self.final_bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Queue the same reduction for a WebGPU consumer without copying
    /// totals into host staging. The consumer fences before drawing.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn submit_preview(&self) -> GpuMeshAssetResult<&wgpu::Buffer> {
        self.device.check_device()?;
        let mut encoder = self.device.raw_device().create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Crater fidelity preview"),
                timestamp_writes: None,
            });
            let near_surface = self.sample_count >= NEAR_SURFACE_SAMPLES;
            let mut phase = 0;
            while self.encode_closest(&mut pass, phase, near_surface) {
                phase += 1;
            }
            self.encode_reduction(&mut pass);
        }
        self.device.raw_queue().submit([encoder.finish()]);
        Ok(&self.totals)
    }

    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn preview_covering_radius(&self) -> f64 {
        self.covering_radius
    }

    /// Closest points of every sample, then the reductions, in one compute
    /// pass and one submission.
    pub fn evaluate_resident(&mut self) -> GpuMeshAssetResult<GpuResidentFidelity<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU fidelity"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU fidelity"),
                timestamp_writes: None,
            });
            let near_surface = self.sample_count >= NEAR_SURFACE_SAMPLES;
            let mut phase = 0;
            while self.encode_closest(&mut pass, phase, near_surface) {
                phase += 1;
            }
            self.encode_reduction(&mut pass);
        }
        encoder.copy_buffer_to_buffer(&self.totals, 0, &self.readback, 0, 32);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentFidelity {
            batch: self,
            submission: Some(submission),
            values: None,
        })
    }

    /// Evaluates every member in ONE submission: all members' first
    /// closest-point phase, then the later phases, then the reductions, so
    /// independent members overlap on the GPU. Members must share a device.
    pub fn evaluate_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedFidelity>,
    ) -> GpuMeshAssetResult<GpuResidentFidelityGroup<'a>> {
        let members: Vec<_> = members.into_iter().collect();
        let first = members.first().ok_or(GpuMeshAssetError::EmptyAssetGroup)?;
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index });
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU fidelity group"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU fidelity group"),
                timestamp_writes: None,
            });
            let samples: usize = members.iter().map(|member| member.sample_count).sum();
            let near_surface = samples >= NEAR_SURFACE_SAMPLES;
            let mut phase = 0;
            loop {
                let mut any = false;
                for member in &members {
                    any |= member.encode_closest(&mut pass, phase, near_surface);
                }
                if !any {
                    break;
                }
                phase += 1;
            }
            for member in &members {
                member.encode_reduction(&mut pass);
            }
        }
        for member in &members {
            encoder.copy_buffer_to_buffer(&member.totals, 0, &member.readback, 0, 32);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentFidelityGroup {
            device,
            members,
            submission: Some(submission),
            values: None,
        })
    }

    /// Decodes this member's totals.
    fn decode(&self, v: [f32; 8]) -> GpuMeshAssetResult<GpuSurfaceFidelity> {
        let pair = |hi: f32, lo: f32| f64::from(hi) + f64::from(lo);
        let weight = pair(v[4], v[5]);
        let maximum = f64::from(v[6]);
        let fidelity = GpuSurfaceFidelity {
            sample_count: self.sample_count,
            positive_area_sample_count: self.positive_area_sample_count,
            source_surface_area: self.source_surface_area,
            sampled_chamfer_mean_distance: pair(v[0], v[1]) / weight,
            sampled_chamfer_root_mean_square_distance: (pair(v[2], v[3]) / weight).sqrt(),
            sampled_hausdorff_lower_bound: maximum,
            covering_hausdorff_upper_bound: maximum + self.covering_radius,
        };
        if weight.is_nan()
            || weight <= 0.0
            || !fidelity.sampled_chamfer_mean_distance.is_finite()
            || !fidelity
                .sampled_chamfer_root_mean_square_distance
                .is_finite()
        {
            return Err(GpuMeshAssetError::Execution(
                "GPU fidelity totals are not finite".into(),
            ));
        }
        Ok(fidelity)
    }

    /// Writes CPU totals into the same resident layout, for a
    /// same-destination A/B against [`Self::evaluate_resident`].
    pub fn upload_cpu_fidelity_resident(
        &mut self,
        mean: f64,
        root_mean_square: f64,
        maximum: f64,
    ) -> GpuMeshAssetResult<GpuResidentFidelity<'_>> {
        self.device.check_device()?;
        let split = |value: f64| {
            let hi = value as f32;
            [hi, (value - f64::from(hi)) as f32]
        };
        let [a, b] = split(mean);
        let [c, d] = split(root_mean_square * root_mean_square);
        let values = [a, b, c, d, 1.0, 0.0, maximum as f32, 0.0];
        self.device
            .raw_queue()
            .write_buffer(&self.totals, 0, bytemuck::cast_slice(&values));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.totals, 0, &self.readback, 0, 32);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentFidelity {
            batch: self,
            submission: Some(submission),
            values: None,
        })
    }
}

/// Resident totals ([`Self::buffer`]) once complete.
pub struct GpuResidentFidelity<'a> {
    batch: &'a mut GpuPreparedFidelity,
    submission: Option<wgpu::SubmissionIndex>,
    values: Option<[f32; 8]>,
}

impl GpuResidentFidelity<'_> {
    /// (Σwd hi, lo, Σwd² hi, lo), (Σw hi, lo, max distance, 0) as f32.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.totals
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        self.read().await.map(|_| ())
    }

    pub async fn download(mut self) -> GpuMeshAssetResult<GpuSurfaceFidelity> {
        let v = self.read().await?;
        self.batch.decode(v)
    }

    async fn read(&mut self) -> GpuMeshAssetResult<[f32; 8]> {
        if let Some(values) = self.values {
            return Ok(values);
        }
        let device = self.batch.device.clone();
        let values = read_totals(&device, &mut self.submission, &[&*self.batch]).await?[0];
        self.values = Some(values);
        Ok(values)
    }
}

/// Resident totals of a one-submission group, per member.
pub struct GpuResidentFidelityGroup<'a> {
    device: GpuMeshDevice,
    members: Vec<&'a mut GpuPreparedFidelity>,
    submission: Option<wgpu::SubmissionIndex>,
    values: Option<Vec<[f32; 8]>>,
}

impl GpuResidentFidelityGroup<'_> {
    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// One member's resident totals, laid out as [`GpuResidentFidelity::buffer`].
    pub fn buffer(&self, member: usize) -> Option<&wgpu::Buffer> {
        self.members.get(member).map(|member| &member.totals)
    }

    /// Waits once for the group, reading every member's 32-byte totals.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        self.read().await.map(|_| ())
    }

    /// Every member's fidelity, in member order.
    pub async fn download_all(mut self) -> GpuMeshAssetResult<Vec<GpuSurfaceFidelity>> {
        let values = self.read().await?;
        self.members
            .iter()
            .zip(values)
            .map(|(member, v)| member.decode(v))
            .collect()
    }

    async fn read(&mut self) -> GpuMeshAssetResult<Vec<[f32; 8]>> {
        if let Some(values) = &self.values {
            return Ok(values.clone());
        }
        let members: Vec<&GpuPreparedFidelity> = self.members.iter().map(|m| &**m).collect();
        let values = read_totals(&self.device, &mut self.submission, &members).await?;
        self.values = Some(values.clone());
        Ok(values)
    }
}

/// Maps every member's readback after `submission` (one wait for all), in
/// member order.
async fn read_totals(
    device: &GpuMeshDevice,
    submission: &mut Option<wgpu::SubmissionIndex>,
    members: &[&GpuPreparedFidelity],
) -> GpuMeshAssetResult<Vec<[f32; 8]>> {
    let mut receivers = Vec::with_capacity(members.len());
    for member in members {
        let (sender, receiver) = oneshot::channel();
        member
            .readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        receivers.push(receiver);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(submission) = submission.take()
        && let Err(error) = device.finish_polled(submission)
    {
        // Cancel every pending map, so the readbacks stay usable for the
        // next evaluation.
        for member in members {
            member.readback.unmap();
        }
        return Err(error);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission.take();
    let mut failure = None;
    let mut values = Vec::with_capacity(members.len());
    for (member, receiver) in members.iter().zip(receivers) {
        match receiver.await {
            Ok(Ok(())) => {
                if failure.is_none() {
                    match member.readback.slice(..).get_mapped_range() {
                        Ok(view) => {
                            let floats: &[f32] = bytemuck::cast_slice(&view);
                            values.push(std::array::from_fn(|i| floats[i]));
                        }
                        Err(error) => {
                            failure = Some(GpuMeshAssetError::Execution(error.to_string()));
                        }
                    }
                }
                member.readback.unmap();
            }
            Ok(Err(error)) => {
                failure.get_or_insert(GpuMeshAssetError::Execution(error.to_string()));
            }
            Err(_) => {
                failure.get_or_insert(GpuMeshAssetError::Execution(
                    "fidelity map callback dropped".into(),
                ));
            }
        }
    }
    if let Some(error) = failure {
        return Err(error);
    }
    device.check_device()?;
    Ok(values)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::gpu_asset::GpuMeshDevice;
    use crate::primitives;

    /// The single-workgroup skip (partial sums write the totals directly)
    /// gives bit for bit the two-pass reduction's results.
    #[test]
    fn single_group_skip_matches_two_pass_reduction_bitwise() {
        let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
            return;
        };
        let target = primitives::uv_sphere(1.0, 32, 16).unwrap();
        let query = device.prepare_mesh_query(&target).unwrap();
        let sources = [
            primitives::cube(1.5).unwrap(),
            primitives::deformed_sphere(0.8, 8, 6).unwrap(),
        ];
        let mut checked = 0;
        for source in &sources {
            for subdivisions in [1, 2, 3, 5, 9] {
                let mut skip = query.prepare_fidelity(source, subdivisions, false).unwrap();
                if !skip.single_group {
                    continue;
                }
                let mut two_pass = query.prepare_fidelity(source, subdivisions, true).unwrap();
                assert!(!two_pass.single_group);
                for _ in 0..2 {
                    let a = pollster::block_on(skip.evaluate_resident().unwrap().download())
                        .unwrap();
                    let b = pollster::block_on(two_pass.evaluate_resident().unwrap().download())
                        .unwrap();
                    let bits = |f: super::GpuSurfaceFidelity| {
                        [
                            f.source_surface_area,
                            f.sampled_chamfer_mean_distance,
                            f.sampled_chamfer_root_mean_square_distance,
                            f.sampled_hausdorff_lower_bound,
                            f.covering_hausdorff_upper_bound,
                        ]
                        .map(f64::to_bits)
                    };
                    assert_eq!(bits(a), bits(b), "{subdivisions} subdivisions");
                    assert_eq!(a.sample_count, b.sample_count);
                }
                checked += 1;
            }
        }
        assert!(checked >= 4, "single-group cases checked: {checked}");
    }
}
