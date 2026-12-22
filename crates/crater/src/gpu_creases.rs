//! GPU-resident crease edges of a [`GpuMeshAsset`], identical to
//! [`crate::features::extract_crease_edges`]: consistently oriented two-face
//! edges of non-degenerate triangles whose f64 normals differ by more than
//! the angle (`dot.clamp(-1, 1).acos() > angle`), as (low, high) vertex pairs
//! in key order.
//!
//! Exactness: an f32 screen decides an edge only when a rigorous error bound
//! (f32 rounding, measured sqrt accuracy, the CPU's own f64 rounding and a
//! libm `acos` within 2^-40 rad) puts it on one side of the threshold. Every
//! other edge is recomputed with the CPU's f64 operations bit for bit in
//! software binary64 on the GPU; only an edge whose f64 dot product lies
//! within ~4e-12 of the threshold's cosine (an edge exactly at the threshold)
//! returns its dot product to the host, which applies the CPU's own `acos`.
//! A host round costs one extra submission on the resident path and none on
//! the emit path (the decoder merges the host decisions in key order).
//!
//! The asset's sorted edge records make each call a flag pass plus an
//! ordered compaction, so changing the angle (a feature slider) costs one
//! submission (`gpu_creases.wgsl`, appended to `gpu_softf64.wgsl`).
use futures_channel::oneshot;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

/// Edges per counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Sources of at most this many edges run in one workgroup (`SMALL_EDGES`
/// in the shader).
const SMALL_EDGES: usize = 4096;
/// Control words: screen-undecided edges, host records, crease count, the
/// angle's f64 bits (high, low), padding.
const CONTROL_BYTES: u64 = 32;
/// The status copied for the host: the first five control words.
const STATUS_BYTES: u64 = 20;
const MODE_COS_CREASE: u32 = 1;
const MODE_COS_OPEN: u32 = 2;
const MODE_FORCE_EXACT: u32 = 4;
const MODE_FORCE_HOST: u32 = 8;
const MODE_FORCE_FULL: u32 = 16;
/// Workgroups of `resolve_exact`, which loops over the undecided edges.
const RESOLVE_GROUPS: usize = 128;

/// Entry point, its (binding, buffer) entries and workgroup counts.
type PassSpec<'a> = (&'a str, Vec<(u32, &'a wgpu::Buffer)>, (u32, u32));

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Reusable crease buffers and passes for one asset.
pub struct GpuPreparedCreases {
    device: GpuMeshDevice,
    creases: wgpu::Buffer,
    control: wgpu::Buffer,
    flags: wgpu::Buffer,
    params: wgpu::Buffer,
    status_readback: wgpu::Buffer,
    /// Screen, exact resolution and compaction (or the fused small path).
    passes: Vec<Pass>,
    /// The compaction alone, rerun after a host round.
    compaction: Vec<Pass>,
    fixup_pipeline: wgpu::ComputePipeline,
    /// Edge keys in edge order, for merging host decisions on the emit path.
    edge_keys: Vec<[u32; 2]>,
    test_mode: u32,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuMeshAssetResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "crease dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn invalid_angle(crease_angle_radians: f64) -> GpuMeshAssetResult<()> {
    if (0.0..=std::f64::consts::PI).contains(&crease_angle_radians) {
        Ok(())
    } else {
        Err(GpuMeshAssetError::Execution(
            "crease angle must be within 0..=pi".into(),
        ))
    }
}

/// Crease buffer pairs taken by `records` host records of three words.
fn host_pairs(records: u64) -> u64 {
    (3 * records).div_ceil(2)
}

/// The CPU's decision for an f64 dot product of two unit normals.
fn cpu_decision(dot: f64, crease_angle_radians: f64) -> bool {
    dot.clamp(-1.0, 1.0).acos() > crease_angle_radians
}

fn f64_words(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits >> 32) as u32, bits as u32]
}

fn f64_from_words(high: u32, low: u32) -> f64 {
    f64::from_bits((u64::from(high) << 32) | u64::from(low))
}

/// f64 values in their numeric order as integers (-0 just below +0).
fn ordered(value: f64) -> i64 {
    let bits = value.to_bits() as i64;
    bits ^ ((bits >> 63) & i64::MAX)
}

fn unordered(key: i64) -> f64 {
    f64::from_bits((key ^ ((key >> 63) & i64::MAX)) as u64)
}

/// Bisects f64 values between `from` (`predicate` true) and `to` (false):
/// the true value next to the switch, and the false one.
fn boundary(from: f64, to: f64, predicate: impl Fn(f64) -> bool) -> (f64, f64) {
    let (mut yes, mut no) = (ordered(from), ordered(to));
    while (yes - no).abs() > 1 {
        let middle = yes + (no - yes) / 2;
        if predicate(unordered(middle)) {
            yes = middle;
        } else {
            no = middle;
        }
    }
    (unordered(yes), unordered(no))
}

/// The shader's uniform parameters for an angle (64 bytes).
fn params_words(crease_angle_radians: f64, test_mode: u32) -> [u32; 16] {
    let angle = crease_angle_radians;
    let margin = 2f64.powi(-38);
    // With |acos_libm - acos| <= 2^-40, every clamped dot product at most
    // d_lo has an exact acos above angle + 2^-40, so the CPU's acos exceeds
    // the angle; every one at least d_hi has the CPU's acos below it.
    let up = angle + margin;
    let down = angle - margin;
    let d_lo = if (-1.0f64).acos() > up {
        if 1.0f64.acos() > up {
            1.0
        } else {
            boundary(-1.0, 1.0, |d| d.acos() > up).0
        }
    } else {
        -2.0
    };
    let d_hi = if 1.0f64.acos() < down {
        if (-1.0f64).acos() < down {
            -1.0
        } else {
            boundary(1.0, -1.0, |d| d.acos() < down).0
        }
    } else {
        2.0
    };
    let exact_points = u32::from(cpu_decision(1.0, angle))
        | u32::from(cpu_decision(-1.0, angle)) << 1
        | u32::from(cpu_decision(0.0, angle)) << 2
        | u32::from(cpu_decision(-0.0, angle)) << 3;
    let wide = 2f64.powi(-30);
    let mut mode = test_mode;
    if angle <= std::f64::consts::PI - wide {
        mode |= MODE_COS_CREASE;
    }
    if angle >= wide {
        mode |= MODE_COS_OPEN;
    }
    let [d_lo_high, d_lo_low] = f64_words(d_lo);
    let [d_hi_high, d_hi_low] = f64_words(d_hi);
    let [angle_high, angle_low] = f64_words(angle);
    // The prefilter's bounds: its ratio is within 18.5 * 2^-53 of the CPU's
    // dot product, and each subtraction here rounds by at most 2^-53.
    let prefilter = 2f64.powi(-47);
    let [pre_lo_high, pre_lo_low] = f64_words(d_lo - prefilter);
    let [pre_hi_high, pre_hi_low] = f64_words(d_hi + prefilter);
    [
        (angle.cos() as f32).to_bits(),
        (angle.sin() as f32).to_bits(),
        mode,
        exact_points,
        d_lo_high,
        d_lo_low,
        d_hi_high,
        d_hi_low,
        angle_high,
        angle_low,
        0,
        0,
        pre_lo_high,
        pre_lo_low,
        pre_hi_high,
        pre_hi_low,
    ]
}

/// Host records (edge, d high, d low) that the CPU's `acos` makes creases.
fn host_creases(records: &[u32], crease_angle_radians: f64) -> Vec<u32> {
    let mut edges: Vec<u32> = records
        .chunks_exact(3)
        .filter(|record| {
            cpu_decision(f64_from_words(record[1], record[2]), crease_angle_radians)
        })
        .map(|record| record[0])
        .collect();
    edges.sort_unstable();
    edges
}

impl GpuMeshDevice {
    /// Prepares crease extraction over `asset`'s fixed topology; positions
    /// may change between calls.
    pub fn prepare_creases(&self, asset: &GpuMeshAsset) -> GpuMeshAssetResult<GpuPreparedCreases> {
        self.check_device()?;
        let edge_count = asset.incidence().edges().len();
        if edge_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let blocks = edge_count.div_ceil(BLOCK);
        let limits = self.raw_limits();
        // Creases and host records together: count + 1.5 * records pairs,
        // with count + records <= edges.
        let crease_bytes = (edge_count as u64 + (edge_count as u64).div_ceil(2) + 1) * 8;
        if crease_bytes > u64::from(limits.max_storage_buffer_binding_size) {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "crease output",
                required: crease_bytes,
                limit: u64::from(limits.max_storage_buffer_binding_size),
            });
        }
        let device = self.raw_device();
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let block_counts = buffer(
            "BoolCompute crease block counts",
            (blocks as u64 + 1) * 4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let creases = buffer(
            "BoolCompute resident crease edges",
            crease_bytes,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let control = buffer(
            "BoolCompute crease control",
            CONTROL_BYTES,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let flags = buffer(
            "BoolCompute crease flags",
            edge_count as u64 * 4,
            wgpu::BufferUsages::STORAGE,
        );
        // Room for the screen-undecided edges of ordinary meshes (a few per
        // 10,000 edges); more (forced test routes, adversarial inputs) make
        // `resolve_exact` scan every flag instead.
        let undecided_ids = buffer(
            "BoolCompute crease undecided edges",
            edge_count.div_ceil(8).max(256).min(edge_count) as u64 * 4,
            wgpu::BufferUsages::STORAGE,
        );
        let params = buffer(
            "BoolCompute crease threshold",
            64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let status_readback = buffer(
            "BoolCompute crease status readback",
            STATUS_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU crease shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_softf64.wgsl"),
                    include_str!("shaders/gpu_creases.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = |entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU crease pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let build = |specs: Vec<PassSpec<'_>>| -> Vec<Pass> {
            specs
                .into_iter()
                .map(|(entry_point, buffers, dispatch)| {
                    let pipeline = pipeline(entry_point);
                    let entries: Vec<_> = buffers
                        .iter()
                        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                            binding,
                            resource: buffer.as_entire_binding(),
                        })
                        .collect();
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("BoolCompute GPU crease bind group"),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    });
                    Pass {
                        pipeline,
                        bind_group,
                        dispatch,
                    }
                })
                .collect()
        };
        let block_dispatch = dispatch(limits, blocks)?;
        let edge_dispatch = dispatch(limits, edge_count.div_ceil(256))?;
        let compaction_specs = || -> Vec<PassSpec<'_>> {
            vec![
                (
                    "count_blocks",
                    vec![(4, &flags), (5, &block_counts)],
                    block_dispatch,
                ),
                (
                    "scan_blocks",
                    vec![(5, &block_counts), (7, &params), (8, &control)],
                    (1, 1),
                ),
                (
                    "scatter",
                    vec![
                        (2, asset.edge_buffer()),
                        (4, &flags),
                        (5, &block_counts),
                        (6, &creases),
                        (8, &control),
                    ],
                    block_dispatch,
                ),
            ]
        };
        let source = [
            (0, asset.position_buffer()),
            (1, asset.triangle_buffer()),
            (2, asset.edge_buffer()),
            (3, asset.edge_incident_buffer()),
        ];
        let specs: Vec<PassSpec<'_>> = if edge_count > SMALL_EDGES {
            let mut specs = vec![
                (
                    "flag_creases",
                    [
                        &source[..],
                        &[(4, &flags), (7, &params), (8, &control), (10, &undecided_ids)],
                    ]
                    .concat(),
                    edge_dispatch,
                ),
                (
                    "resolve_exact",
                    [
                        &source[..],
                        &[
                            (4, &flags),
                            (6, &creases),
                            (7, &params),
                            (8, &control),
                            (10, &undecided_ids),
                        ],
                    ]
                    .concat(),
                    (edge_count.div_ceil(256).min(RESOLVE_GROUPS) as u32, 1),
                ),
            ];
            specs.extend(compaction_specs());
            specs
        } else {
            vec![(
                "small_all",
                [
                    &source[..],
                    &[(4, &flags), (6, &creases), (7, &params), (8, &control)],
                ]
                .concat(),
                (1, 1),
            )]
        };
        let passes = build(specs);
        let compaction = build(compaction_specs());
        let fixup_pipeline = pipeline("apply_fixups");
        let edge_keys = asset
            .incidence()
            .edges()
            .iter()
            .map(|edge| edge.vertices)
            .collect();
        Ok(GpuPreparedCreases {
            device: self.clone(),
            creases,
            control,
            flags,
            params,
            status_readback,
            passes,
            compaction,
            fixup_pipeline,
            edge_keys,
            test_mode: 0,
        })
    }
}

impl GpuPreparedCreases {
    /// Test hook: send every candidate edge to the software-f64 path
    /// (`force_exact`), skip its prefilter (`force_full`) and send every
    /// exact decision to the host (`force_host`, which implies `force_full`).
    /// The result is the same; only the route and its cost change.
    #[doc(hidden)]
    pub fn set_exactness_test_mode(&mut self, force_exact: bool, force_full: bool, force_host: bool) {
        self.test_mode = if force_exact { MODE_FORCE_EXACT } else { 0 }
            | if force_full { MODE_FORCE_FULL } else { 0 }
            | if force_host { MODE_FORCE_HOST } else { 0 };
    }

    /// Queues the parameters and clears the control words.
    fn write_params(&self, crease_angle_radians: f64) {
        let queue = self.device.raw_queue();
        let words = params_words(crease_angle_radians, self.test_mode);
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&words));
        queue.write_buffer(&self.control, 0, &[0; CONTROL_BYTES as usize]);
    }

    fn record(&self, pass: &mut wgpu::ComputePass<'_>, step: &Pass) {
        pass.set_pipeline(&step.pipeline);
        pass.set_bind_group(0, &step.bind_group, &[]);
        pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
    }

    /// Extracts every crease above `crease_angle_radians` (0..=pi) into the
    /// resident edge list, in one submission (plus one host round when an
    /// edge lies at the threshold within the CPU's acos accuracy).
    pub fn extract_resident(
        &mut self,
        crease_angle_radians: f64,
    ) -> GpuMeshAssetResult<GpuResidentCreases<'_>> {
        let mut outputs = Self::extract_resident_group([self], crease_angle_radians)?;
        Ok(outputs.pop().expect("one member"))
    }

    /// [`Self::extract_resident`] for several members (each its own asset)
    /// in ONE submission, recorded stage by stage in one compute pass.
    pub fn extract_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedCreases>,
        crease_angle_radians: f64,
    ) -> GpuMeshAssetResult<Vec<GpuResidentCreases<'a>>> {
        invalid_angle(crease_angle_radians)?;
        let members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index });
        }
        for member in &members {
            member.write_params(crease_angle_radians);
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU creases"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU creases"),
                timestamp_writes: None,
            });
            let stages = members.iter().map(|m| m.passes.len()).max().unwrap_or(0);
            for stage in 0..stages {
                for member in &members {
                    if let Some(step) = member.passes.get(stage) {
                        member.record(&mut pass, step);
                    }
                }
            }
        }
        for member in &members {
            encoder.copy_buffer_to_buffer(
                &member.control,
                0,
                &member.status_readback,
                0,
                STATUS_BYTES,
            );
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(members
            .into_iter()
            .map(|batch| GpuResidentCreases {
                batch,
                submission: Some(submission.clone()),
                count: None,
                undecided: 0,
                host_records: 0,
            })
            .collect())
    }

    /// Host round: marks the host-decided creases, clears the records and
    /// reruns the compaction.
    fn submit_host_round(&self, creases: &[u32]) -> wgpu::SubmissionIndex {
        let device = self.device.raw_device();
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.control, 4, &[0; 4]);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute GPU crease host round"),
        });
        let fixups = (!creases.is_empty()).then(|| {
            let buffer = wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute crease host decisions"),
                    contents: bytemuck::cast_slice(creases),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute crease host decisions"),
                layout: &self.fixup_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.flags.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: buffer.as_entire_binding(),
                    },
                ],
            });
            bind_group
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if let Some(bind_group) = &fixups {
                let groups = creases.len().div_ceil(256);
                let max = self.device.raw_limits().max_compute_workgroups_per_dimension as usize;
                let x = groups.clamp(1, max);
                pass.set_pipeline(&self.fixup_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(x as u32, groups.div_ceil(x) as u32, 1);
            }
            for step in &self.compaction {
                self.record(&mut pass, step);
            }
        }
        encoder.copy_buffer_to_buffer(&self.control, 0, &self.status_readback, 0, STATUS_BYTES);
        queue.submit([encoder.finish()])
    }

    /// Uploads CPU creases into the same resident list, for an A/B.
    pub fn upload_cpu_creases_resident(
        &mut self,
        creases: &[[u32; 2]],
    ) -> GpuMeshAssetResult<GpuResidentCreases<'_>> {
        self.device.check_device()?;
        if creases.len() > self.edge_keys.len() {
            return Err(GpuMeshAssetError::Execution(
                "more creases than edges".into(),
            ));
        }
        let queue = self.device.raw_queue();
        if !creases.is_empty() {
            queue.write_buffer(&self.creases, 0, bytemuck::cast_slice(creases));
        }
        let status = [0, 0, creases.len() as u32, 0, 0, 0, 0, 0];
        queue.write_buffer(&self.control, 0, bytemuck::cast_slice(&status));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.control, 0, &self.status_readback, 0, STATUS_BYTES);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentCreases {
            batch: self,
            submission: Some(submission),
            count: None,
            undecided: 0,
            host_records: 0,
        })
    }
}

/// Resident crease list ([`Self::buffer`], `vec2<u32>` each) once complete.
pub struct GpuResidentCreases<'a> {
    batch: &'a mut GpuPreparedCreases,
    submission: Option<wgpu::SubmissionIndex>,
    count: Option<u32>,
    undecided: u32,
    host_records: u32,
}

impl GpuResidentCreases<'_> {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.creases
    }

    /// Waits and reads the crease count (a 20-byte status; an edge at the
    /// threshold adds one host round).
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<u32> {
        if let Some(count) = self.count {
            return Ok(count);
        }
        let device = self.batch.device.clone();
        let mut submission = self.submission.take();
        loop {
            let bytes = read(&device, &self.batch.status_readback, 0, STATUS_BYTES, submission)
                .await?;
            let status: &[u32] = bytemuck::cast_slice(&bytes);
            let (records, total) = (u64::from(status[1]), status[2]);
            if self.host_records == 0 {
                self.undecided = status[0];
            }
            if records == 0 {
                self.count = Some(total);
                return Ok(total);
            }
            if host_pairs(records) * 8 > self.batch.creases.size() {
                return Err(GpuMeshAssetError::Execution(
                    "crease host records exceed the crease buffer".into(),
                ));
            }
            self.host_records = records as u32;
            let angle = f64_from_words(status[3], status[4]);
            let record_bytes = read_copy(&device, &self.batch.creases, records * 12).await?;
            let creases = host_creases(bytemuck::cast_slice(&record_bytes), angle);
            submission = Some(self.batch.submit_host_round(&creases));
        }
    }

    /// (Edges the f32 screen left to the exact path, edges whose f64 dot
    /// product the host decided), after [`Self::wait_retain`].
    pub fn exactness_counts(&self) -> (u32, u32) {
        (self.undecided, self.host_records)
    }

    pub async fn download(mut self) -> GpuMeshAssetResult<Vec<[u32; 2]>> {
        let count = self.wait_retain().await? as u64;
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = read_copy(&self.batch.device, &self.batch.creases, count * 8).await?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}

/// Copies the first `size` bytes of a storage buffer to a fresh readback
/// buffer and reads them.
async fn read_copy(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    size: u64,
) -> GpuMeshAssetResult<Vec<u8>> {
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute crease readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, size);
    let submission = device.raw_queue().submit([encoder.finish()]);
    read(device, &readback, 0, size, Some(submission)).await
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshAssetResult<Vec<u8>> {
    let slice = buffer.slice(offset..offset + size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    // Without a submission (a retry after a failed wait) still poll, so
    // the new mapping callback fires.
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission)?,
        None => {
            device
                .raw_device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("crease map callback dropped".into()))?;
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
        .to_vec();
    buffer.unmap();
    device.check_device()?;
    Ok(bytes)
}

impl crate::gpu_host_emit::sealed::EmitSource for GpuPreparedCreases {
    /// Crease angle in radians (0..=pi).
    type Params = f64;
    type Output = Vec<[u32; 2]>;
    type Error = GpuMeshAssetError;

    fn emit_device(&self) -> &GpuMeshDevice {
        &self.device
    }

    fn emit_prepare(&mut self, crease_angle_radians: f64) -> GpuMeshAssetResult<()> {
        invalid_angle(crease_angle_radians)?;
        self.write_params(crease_angle_radians);
        Ok(())
    }

    fn emit_stage_count(&self) -> usize {
        self.passes.len()
    }

    fn emit_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize, _group: usize) {
        self.record(pass, &self.passes[stage]);
    }

    fn emit_status(&self) -> crate::gpu_host_emit::sealed::Region<'_> {
        (&self.control, 0, STATUS_BYTES)
    }

    /// Payload pairs: the host records, then the creases.
    fn emit_count(&self, status: &[u32]) -> GpuMeshAssetResult<u64> {
        let pairs = host_pairs(u64::from(status[1])) + u64::from(status[2]);
        if pairs > self.emit_max_hint() {
            return Err(GpuMeshAssetError::Execution(
                "crease count exceeds the crease buffer".into(),
            ));
        }
        Ok(pairs)
    }

    fn emit_initial_hint(&self) -> u64 {
        4096
    }

    fn emit_max_hint(&self) -> u64 {
        self.creases.size() / 8
    }

    fn emit_regions(&self, hint: u64) -> Vec<crate::gpu_host_emit::sealed::Region<'_>> {
        vec![(&self.creases, 0, hint * 8)]
    }

    fn emit_decode(
        &self,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
    ) -> GpuMeshAssetResult<Vec<[u32; 2]>> {
        let mut output = Vec::new();
        self.emit_decode_into(status, count, hint, payload, &mut output)?;
        Ok(output)
    }

    /// Reuses `output`'s allocation; host-decided creases are merged into
    /// the GPU's key-ordered list.
    fn emit_decode_into(
        &self,
        status: &[u32],
        _count: u64,
        _hint: u64,
        payload: &[u32],
        output: &mut Vec<[u32; 2]>,
    ) -> GpuMeshAssetResult<()> {
        let records = status[1] as usize;
        let total = status[2] as usize;
        let start = host_pairs(records as u64) as usize * 2;
        let gpu: &[[u32; 2]] = bytemuck::cast_slice(&payload[start..start + total * 2]);
        if records == 0 {
            return crate::gpu_host_emit::map_into(gpu, output, |&pair| pair);
        }
        output.clear();
        let angle = f64_from_words(status[3], status[4]);
        let host = host_creases(&payload[..records * 3], angle);
        let mut keys = Vec::with_capacity(host.len());
        for &edge in &host {
            keys.push(*self.edge_keys.get(edge as usize).ok_or_else(|| {
                GpuMeshAssetError::Execution("crease host record outside the edges".into())
            })?);
        }
        output.reserve(total + keys.len());
        let (mut i, mut j) = (0, 0);
        while i < gpu.len() && j < keys.len() {
            if gpu[i] < keys[j] {
                output.push(gpu[i]);
                i += 1;
            } else {
                output.push(keys[j]);
                j += 1;
            }
        }
        output.extend_from_slice(&gpu[i..]);
        output.extend_from_slice(&keys[j..]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_brackets_the_cpu_decision() {
        for angle in [
            0.0,
            1e-12,
            1e-6,
            0.25f64.to_radians(),
            30f64.to_radians(),
            std::f64::consts::FRAC_PI_2,
            (1.0f64 / 3.0).acos(),
            3.0,
            std::f64::consts::PI - 1e-9,
            std::f64::consts::PI,
        ] {
            let words = params_words(angle, 0);
            let d_lo = f64_from_words(words[4], words[5]);
            let d_hi = f64_from_words(words[6], words[7]);
            assert!(d_lo < d_hi, "{angle}: {d_lo} {d_hi}");
            if d_lo >= -1.0 {
                assert!(cpu_decision(d_lo, angle));
            }
            if d_hi <= 1.0 {
                assert!(!cpu_decision(d_hi, angle));
            }
            // The window is a few ulps of acos wide, not more.
            if d_lo >= -1.0 && d_hi <= 1.0 {
                assert!(d_hi - d_lo < 1e-11, "{angle}: {d_lo} {d_hi}");
            }
        }
    }

    #[test]
    fn ordered_keys_round_trip() {
        for value in [-1.0, -0.5, -1e-300, -0.0, 0.0, 1e-300, 0.5, 1.0] {
            assert_eq!(unordered(ordered(value)).to_bits(), f64::to_bits(value));
        }
        assert!(ordered(-0.0) < ordered(0.0));
        assert!(ordered(-1.0) < ordered(-0.5));
    }
}
