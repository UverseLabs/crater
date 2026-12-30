//! GPU-resident surface area and origin-referenced signed volume of a
//! [`GpuMeshAsset`], compensated throughout (`gpu_measure.wgsl`):
//! per-triangle terms in double-f32 from exact coordinate differences and
//! Dekker products, double-f32 workgroup sums of 1024 triangles, combined by
//! one workgroup in double-f32. Rigorous bound against the exact values
//! (which the CPU's f64 [`crate::surface_area`] and [`crate::signed_volume`]
//! meet to 2^-50 of the same magnitudes): |area - A| <= 2^-38 Σ |b - a|
//! |c - a| / 2 and |volume - V| <= 2^-38 Σ |a| |b| |c| / 6 over the
//! triangles (a, b, c), plus 2^-120 per triangle where D3D flushes
//! subnormals. The result is deterministic: built from correctly rounded
//! additions and multiplications only, it equals [`reference_measurement`]
//! (the same arithmetic on the CPU) bit for bit on every backend unless an
//! intermediate is subnormal. The totals stay in a 16-byte resident
//! buffer, (area hi, area lo, volume hi, volume lo), for GPU consumers;
//! [`GpuResidentMeasurement::download`] reads them as f64. Like the CPU
//! volume, the signed volume is meaningful as enclosed volume only for the
//! conditions [`crate::volume_properties`] reports.
use futures_channel::oneshot;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

/// Triangles per `partial_sums` workgroup (256 threads, 4 triangles each).
const TRIANGLES_PER_WORKGROUP: usize = 1024;

/// Most members one group combination dispatch reduces (two storage
/// bindings each; the device limit may allow fewer).
const GROUP_FINAL_MAX_MEMBERS: usize = 16;

/// Bind groups kept per group leader (distinct member sets in use).
const GROUP_BIND_GROUP_CACHE: usize = 8;

/// The group combination's zero uniform, past every member binding.
const GROUP_ZERO_BINDING: u32 = 2 * GROUP_FINAL_MAX_MEMBERS as u32;

/// Area and signed volume read back from the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMeasurement {
    pub surface_area: f64,
    pub signed_volume: f64,
}

/// Reusable reduction buffers for one asset.
pub struct GpuPreparedMeasurement {
    device: GpuMeshDevice,
    totals: wgpu::Buffer,
    readback: wgpu::Buffer,
    partial_pipeline: wgpu::ComputePipeline,
    final_pipeline: wgpu::ComputePipeline,
    partial_bind_group: wgpu::BindGroup,
    final_bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
    partials: wgpu::Buffer,
    /// A 16-byte zero uniform: the TwoSum/Dekker opacity operand.
    zero: wgpu::Buffer,
    /// Bytes of this measurement's own GPU buffers.
    resident_bytes: u64,
    /// Group combination pipelines and bind groups, used when this
    /// measurement leads a group.
    group_finals: GroupFinals,
}

/// Cached `group_final` pipelines (by member count) and bind groups (by
/// member totals, most recently used last).
#[derive(Default)]
struct GroupFinals {
    pipelines: Vec<(usize, wgpu::ComputePipeline)>,
    bind_groups: Vec<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl GroupFinals {
    /// Pipeline and bind group combining `chunk`'s (partials, totals).
    fn get(
        &mut self,
        device: &crate::gpu_kept::KeptDevice,
        chunk: &[(wgpu::Buffer, wgpu::Buffer)],
        zero: &wgpu::Buffer,
    ) -> (wgpu::ComputePipeline, wgpu::BindGroup) {
        let count = chunk.len();
        let pipeline = match self.pipelines.iter().find(|(k, _)| *k == count) {
            Some((_, pipeline)) => pipeline.clone(),
            None => {
                let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("BoolCompute GPU measurement group shader"),
                    source: wgpu::ShaderSource::Wgsl(group_final_source(count).into()),
                });
                let pipeline = device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU measurement group pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("group_final"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                self.pipelines.push((count, pipeline.clone()));
                pipeline
            }
        };
        let key: Vec<wgpu::Buffer> = chunk.iter().map(|(_, totals)| totals.clone()).collect();
        if let Some(position) = self.bind_groups.iter().position(|(members, _)| *members == key) {
            let entry = self.bind_groups.remove(position);
            let bind_group = entry.1.clone();
            self.bind_groups.push(entry);
            return (pipeline, bind_group);
        }
        let zero_entry = wgpu::BindGroupEntry {
            binding: GROUP_ZERO_BINDING,
            resource: zero.as_entire_binding(),
        };
        let entries: Vec<_> = chunk
            .iter()
            .enumerate()
            .flat_map(|(k, (partials, totals))| {
                [
                    wgpu::BindGroupEntry {
                        binding: 2 * k as u32,
                        resource: partials.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2 * k as u32 + 1,
                        resource: totals.as_entire_binding(),
                    },
                ]
            })
            .chain(std::iter::once(zero_entry))
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute measurement group bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if self.bind_groups.len() >= GROUP_BIND_GROUP_CACHE {
            self.bind_groups.remove(0);
        }
        self.bind_groups.push((key, bind_group.clone()));
        (pipeline, bind_group)
    }
}

/// The generated group combination shader for `count` members (for
/// backend compile tests).
#[doc(hidden)]
pub fn group_final_wgsl(count: usize) -> String {
    group_final_source(count)
}

/// `final_sums` of `gpu_measure.wgsl` for `count` members at once:
/// workgroup `k` combines member `k`'s partials into its totals, with the
/// same loop, tree and compensated arithmetic. The members are separate
/// bindings, selected by switches outside every barrier.
fn group_final_source(count: usize) -> String {
    let mut bindings = String::new();
    let mut lengths = String::new();
    let mut loads = String::new();
    let mut stores = String::new();
    for k in 0..count {
        bindings.push_str(&format!(
            "@group(0) @binding({}) var<storage, read> partials_{k}: array<vec4<f32>>;\n",
            2 * k
        ));
        bindings.push_str(&format!(
            "@group(0) @binding({}) var<storage, read_write> totals_{k}: array<vec4<f32>>;\n",
            2 * k + 1
        ));
        lengths.push_str(&format!("        case {k}u: {{ return arrayLength(&partials_{k}); }}\n"));
        loads.push_str(&format!("        case {k}u: {{ return partials_{k}[index]; }}\n"));
        stores.push_str(&format!("        case {k}u: {{ totals_{k}[0] = value; }}\n"));
    }
    format!(
        "{bindings}
@group(0) @binding({GROUP_ZERO_BINDING}) var<uniform> zero: vec4<u32>;

fn partial_count(member: u32) -> u32 {{
    switch member {{
{lengths}        default: {{ return 0u; }}
    }}
}}

fn load_partial(member: u32, index: u32) -> vec4<f32> {{
    switch member {{
{loads}        default: {{ return vec4<f32>(0.0); }}
    }}
}}

fn store_totals(member: u32, value: vec4<f32>) {{
    switch member {{
{stores}        default: {{}}
    }}
}}

// See `gpu_measure.wgsl`: opaque intermediates keep the exact sums IEEE.
fn opaque(x: f32) -> f32 {{
    return bitcast<f32>(bitcast<u32>(x) ^ zero.x);
}}

// Fast2Sum on magnitude-ordered operands: the exact error of a + b.
fn two_sum(a: f32, b: f32) -> vec2<f32> {{
    let s = opaque(a + b);
    let ordered = abs(a) >= abs(b);
    let big = select(b, a, ordered);
    let small = select(a, b, ordered);
    return vec2<f32>(s, opaque(small - opaque(s - big)));
}}

fn add_double(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {{
    let s = two_sum(x.x, y.x);
    return two_sum(s.x, opaque(opaque(s.y + x.y) + y.y));
}}

var<workgroup> area_tree: array<vec2<f32>, 256>;
var<workgroup> volume_tree: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn group_final(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {{
    let member = workgroup_id.x;
    let count = partial_count(member);
    var area = vec2<f32>(0.0);
    var volume = vec2<f32>(0.0);
    for (var index = local; index < count; index += 256u) {{
        let partial = load_partial(member, index);
        area = add_double(area, partial.xy);
        volume = add_double(volume, partial.zw);
    }}
    area_tree[local] = area;
    volume_tree[local] = volume;
    workgroupBarrier();
    for (var width = 128u; width > 0u; width /= 2u) {{
        if local < width {{
            area_tree[local] = add_double(area_tree[local], area_tree[local + width]);
            volume_tree[local] = add_double(volume_tree[local], volume_tree[local + width]);
        }}
        workgroupBarrier();
    }}
    if local == 0u {{
        store_totals(member, vec4<f32>(area_tree[0], volume_tree[0]));
    }}
}}
"
    )
}

impl GpuMeshDevice {
    /// Prepares area and volume reductions over `asset`'s resident positions
    /// and triangles; later position updates of the asset are measured too.
    pub fn prepare_measurement(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedMeasurement> {
        self.check_device()?;
        if asset.triangle_count() == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let groups = asset.triangle_count().div_ceil(TRIANGLES_PER_WORKGROUP);
        let limits = self.raw_limits();
        let max = limits.max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "measurement dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            });
        }
        let device = self.raw_device();
        let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU measurement shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_measure.wgsl").into()),
        });
        let pipeline = |entry_point| {
            device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU measurement pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        // Half the topology bytes when every triangle's second and third
        // corners lie within 16-bit differences of its first (true of most
        // locally indexed meshes): the reduction is bandwidth bound.
        let compact = compact_topology(asset.triangles())?;
        let partial_pipeline = pipeline(if compact.is_some() {
            "partial_sums_compact"
        } else {
            "partial_sums"
        });
        let final_pipeline = pipeline("final_sums");
        let partials = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute measurement partials"),
            size: groups as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let totals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident measurement totals"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute measurement readback"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let zero = crate::gpu_kept::KeptDevice::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute measurement zero"),
                contents: &[0; 16],
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let bind = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute measurement bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let partial_bind_group = match &compact {
            Some(compact) => {
                let compact = crate::gpu_kept::KeptDevice::create_buffer_init(
                    device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("BoolCompute measurement compact topology"),
                        contents: bytemuck::cast_slice(compact),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                );
                bind(
                    &partial_pipeline,
                    &[
                        (0, asset.position_buffer()),
                        (4, &compact),
                        (2, &partials),
                        (5, &zero),
                    ],
                )
            }
            None => bind(
                &partial_pipeline,
                &[
                    (0, asset.position_buffer()),
                    (1, asset.triangle_buffer()),
                    (2, &partials),
                    (5, &zero),
                ],
            ),
        };
        let final_bind_group =
            bind(&final_pipeline, &[(2, &partials), (3, &totals), (5, &zero)]);
        let partials = partials.clone();
        // Partials, totals, readback, the zero uniform and the compact topology (8 bytes per
        // triangle) when it is used.
        let resident_bytes = groups as u64 * 16
            + 48
            + compact.as_ref().map_or(0, |compact| compact.len() as u64 * 8);
        // Start the uploads of the prepared buffers now (an empty
        // submission flushes them) instead of inside the first measurement.
        self.raw_queue().submit(std::iter::empty());
        Ok(GpuPreparedMeasurement {
            device: self.clone(),
            totals,
            readback,
            partial_pipeline,
            final_pipeline,
            partial_bind_group,
            final_bind_group,
            dispatch: (x as u32, y as u32),
            resident_bytes,
            partials,
            zero,
            group_finals: GroupFinals::default(),
        })
    }
}

/// Each triangle as (first corner, 16-bit differences of the second and
/// third corners), if every difference fits.
fn compact_topology(triangles: &[[u32; 3]]) -> GpuMeshAssetResult<Option<Vec<[u32; 2]>>> {
    let delta = |from: u32, to: u32| {
        let difference = i64::from(to) - i64::from(from);
        i16::try_from(difference).ok().map(|d| u32::from(d as u16))
    };
    let mut compact = Vec::new();
    compact
        .try_reserve_exact(triangles.len())
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "measurement compact topology",
        })?;
    for &[a, b, c] in triangles {
        let (Some(b), Some(c)) = (delta(a, b), delta(a, c)) else {
            return Ok(None);
        };
        compact.push([a, b | (c << 16)]);
    }
    Ok(Some(compact))
}

impl GpuPreparedMeasurement {
    /// Bytes of GPU memory this measurement allocates beyond its asset: the
    /// partial sums, the 16-byte totals and readback, and the compact
    /// topology copy (8 bytes per triangle) when the asset's triangles allow
    /// it.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.encode_partials(pass);
        self.encode_final(pass);
    }

    fn encode_partials(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.partial_pipeline);
        pass.set_bind_group(0, &self.partial_bind_group, &[]);
        pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
    }

    fn encode_final(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.final_pipeline);
        pass.set_bind_group(0, &self.final_bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Several measurements on one device in ONE submission; each member's
    /// totals stay resident in its own buffer. The members' final
    /// combinations run as one generated dispatch per up to 16 members (as
    /// many as the storage-binding limit allows: four at the WebGPU
    /// defaults), with the same arithmetic as a single measurement.
    pub fn measure_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedMeasurement>,
    ) -> GpuMeshAssetResult<Vec<GpuResidentMeasurement<'a>>> {
        let mut members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        let mut encoder = Self::encode_group(&mut members);
        for member in &members {
            encoder.copy_buffer_to_buffer(&member.totals, 0, &member.readback, 0, 16);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        // Every member's readback completes with the one submission.
        Ok(members
            .into_iter()
            .map(|batch| GpuResidentMeasurement {
                batch,
                submission: Some(submission.clone()),
                values: None,
            })
            .collect())
    }

    /// An encoder with every member's reductions (one compute pass) into
    /// its resident totals; `members` must not be empty.
    fn encode_group(members: &mut [&mut GpuPreparedMeasurement]) -> wgpu::CommandEncoder {
        let device = members[0].device.clone();
        // Every member's combination in as few dispatches as the storage
        // binding limit allows: one barrier per dispatch, not per member.
        let per_dispatch = GROUP_FINAL_MAX_MEMBERS
            .min(device.raw_limits().max_storage_buffers_per_shader_stage as usize / 2);
        let fused = members.len() > 1 && per_dispatch > 1;
        let mut finals = Vec::new();
        if fused {
            let buffers: Vec<_> = members
                .iter()
                .map(|member| (member.partials.clone(), member.totals.clone()))
                .collect();
            let raw = device.raw_device().clone();
            let zero = members[0].zero.clone();
            for chunk in buffers.chunks(per_dispatch) {
                let (pipeline, bind_group) = members[0].group_finals.get(&raw, chunk, &zero);
                finals.push((pipeline, bind_group, chunk.len() as u32));
            }
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU measurement group"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU measurement group reductions"),
                timestamp_writes: None,
            });
            // Every member's partial sums, then every combination: the
            // partial dispatches need no barrier between them.
            for member in members.iter() {
                member.encode_partials(&mut pass);
            }
            if fused {
                for (pipeline, bind_group, count) in &finals {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(*count, 1, 1);
                }
            } else {
                for member in members.iter() {
                    member.encode_final(&mut pass);
                }
            }
        }
        encoder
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
                label: Some("Crater measurement preview"),
                timestamp_writes: None,
            });
            self.encode(&mut pass);
        }
        self.device.raw_queue().submit([encoder.finish()]);
        Ok(&self.totals)
    }

    /// Area and volume into the resident totals, in one submission.
    pub fn measure_resident(&mut self) -> GpuMeshAssetResult<GpuResidentMeasurement<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU measurement"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU measurement reductions"),
                timestamp_writes: None,
            });
            self.encode(&mut pass);
        }
        encoder.copy_buffer_to_buffer(&self.totals, 0, &self.readback, 0, 16);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentMeasurement {
            batch: self,
            submission: Some(submission),
            values: None,
        })
    }

    /// Writes CPU-computed totals into the same resident buffer, for a
    /// same-destination A/B against [`Self::measure_resident`].
    pub fn upload_cpu_measurement_resident(
        &mut self,
        measurement: GpuMeasurement,
    ) -> GpuMeshAssetResult<GpuResidentMeasurement<'_>> {
        self.device.check_device()?;
        let split = |value: f64| {
            let hi = value as f32;
            [hi, (value - f64::from(hi)) as f32]
        };
        let [a, b] = split(measurement.surface_area);
        let [c, d] = split(measurement.signed_volume);
        self.device
            .raw_queue()
            .write_buffer(&self.totals, 0, bytemuck::cast_slice(&[a, b, c, d]));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.totals, 0, &self.readback, 0, 16);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentMeasurement {
            batch: self,
            submission: Some(submission),
            values: None,
        })
    }
}

/// Totals resident in [`Self::buffer`] once the submission completes.
pub struct GpuResidentMeasurement<'a> {
    batch: &'a mut GpuPreparedMeasurement,
    submission: Option<wgpu::SubmissionIndex>,
    /// The totals, once read.
    values: Option<[f32; 4]>,
}

impl GpuResidentMeasurement<'_> {
    /// (area hi, area lo, volume hi, volume lo) as f32.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.totals
    }

    /// Waits for completion; the 16-byte readback is the fence.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        self.read().await.map(|_| ())
    }

    pub async fn download(mut self) -> GpuMeshAssetResult<GpuMeasurement> {
        let [a, b, c, d] = self.read().await?;
        let measurement = GpuMeasurement {
            surface_area: f64::from(a) + f64::from(b),
            signed_volume: f64::from(c) + f64::from(d),
        };
        if !measurement.surface_area.is_finite() || !measurement.signed_volume.is_finite() {
            return Err(GpuMeshAssetError::Execution(
                "GPU measurement overflowed f32; use the f64 CPU measurement".into(),
            ));
        }
        Ok(measurement)
    }

    async fn read(&mut self) -> GpuMeshAssetResult<[f32; 4]> {
        if let Some(values) = self.values {
            return Ok(values);
        }
        let device = &self.batch.device;
        let slice = self.batch.readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.batch.readback);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(submission) = self.submission.take()
            && let Err(error) = device.finish_polled(submission).await
        {
            return Err(error);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = self.submission.take();
        let mapped = receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("measurement map callback dropped".into()))?;
        pending.settled();
        if let Err(error) = mapped {
            self.batch.readback.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        let values = {
            let view = slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let values: &[f32] = bytemuck::cast_slice(&view);
            [values[0], values[1], values[2], values[3]]
        };
        self.batch.readback.unmap();
        device.check_device()?;
        self.values = Some(values);
        Ok(values)
    }
}

/// Back-to-back group measurements emitted to the host with up to `depth`
/// calls in flight (a readback ring): call N's readback and its host wait
/// overlap call N + 1's reductions, as in a stream of frames. Each call
/// measures the members' positions as of its submission (later position
/// updates are ordered after it), reads every member's totals back in one
/// mapping, and returns the bits [`GpuPreparedMeasurement::measure_resident_group`]
/// and [`GpuResidentMeasurement::download`] return.
pub struct GpuMeasurementStream {
    device: GpuMeshDevice,
    depth: usize,
    /// Readback buffers not in flight, with their sizes in bytes.
    free: Vec<(wgpu::Buffer, u64)>,
    in_flight: std::collections::VecDeque<StreamCall>,
}

/// One submitted call: its readback, member count and mapping signal.
struct StreamCall {
    buffer: wgpu::Buffer,
    size: u64,
    members: usize,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    submission: wgpu::SubmissionIndex,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    mapped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl GpuMeasurementStream {
    /// A stream on `device` with at most `depth` (at least 1) calls in
    /// flight.
    pub fn new(device: &GpuMeshDevice, depth: usize) -> Self {
        Self {
            device: device.clone(),
            depth: depth.max(1),
            free: Vec::new(),
            in_flight: std::collections::VecDeque::new(),
        }
    }

    /// Calls submitted and not yet received.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Submits one measurement of `members` (one submission, as
    /// [`GpuPreparedMeasurement::measure_resident_group`]); the totals also
    /// stay resident in each member's buffer. Fails when `depth` calls are
    /// in flight: [`Self::receive`] the oldest first.
    pub fn submit<'a>(
        &mut self,
        members: impl IntoIterator<Item = &'a mut GpuPreparedMeasurement>,
    ) -> GpuMeshAssetResult<()> {
        if self.in_flight.len() >= self.depth {
            return Err(GpuMeshAssetError::Execution(
                "measurement stream full: receive the oldest call first".into(),
            ));
        }
        let mut members: Vec<_> = members.into_iter().collect();
        if members.is_empty() {
            return Err(GpuMeshAssetError::Execution("empty measurement group".into()));
        }
        self.device.check_device()?;
        let size = members.len() as u64 * 16;
        let (buffer, size) = match self.free.iter().position(|&(_, capacity)| capacity >= size) {
            Some(index) => self.free.swap_remove(index),
            None => (
                self.device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute measurement stream readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                size,
            ),
        };
        let mut encoder = GpuPreparedMeasurement::encode_group(&mut members);
        for (k, member) in members.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&member.totals, 0, &buffer, k as u64 * 16, 16);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = mapped.clone();
        let (sender, receiver) = oneshot::channel();
        buffer
            .slice(..members.len() as u64 * 16)
            .map_async(wgpu::MapMode::Read, move |result| {
                signal.store(true, std::sync::atomic::Ordering::Release);
                let _ = sender.send(result);
            });
        self.in_flight.push_back(StreamCall {
            buffer,
            size,
            members: members.len(),
            submission,
            mapped,
            receiver,
        });
        Ok(())
    }

    /// The oldest call's measurements in member order, waiting for it;
    /// `None` when no call is in flight.
    pub async fn receive(&mut self) -> GpuMeshAssetResult<Option<Vec<GpuMeasurement>>> {
        let Some(call) = self.in_flight.pop_front() else {
            return Ok(None);
        };
        let bytes = call.members as u64 * 16;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mapped = call.mapped.clone();
            if let Err(error) = self.device.finish_polled_until(call.submission.clone(), move || {
                mapped.load(std::sync::atomic::Ordering::Acquire)
            }).await {
                call.buffer.unmap();
                return Err(error);
            }
        }
        let result = call
            .receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("measurement map callback dropped".into()))?;
        if let Err(error) = result {
            call.buffer.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()));
        }
        let measurements = {
            let view = call
                .buffer
                .slice(..bytes)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let values: &[f32] = bytemuck::cast_slice(&view);
            values
                .chunks_exact(4)
                .map(|v| GpuMeasurement {
                    surface_area: f64::from(v[0]) + f64::from(v[1]),
                    signed_volume: f64::from(v[2]) + f64::from(v[3]),
                })
                .collect::<Vec<_>>()
        };
        call.buffer.unmap();
        self.free.push((call.buffer, call.size));
        self.device.check_device()?;
        if measurements
            .iter()
            .any(|m| !m.surface_area.is_finite() || !m.signed_volume.is_finite())
        {
            return Err(GpuMeshAssetError::Execution(
                "GPU measurement overflowed f32; use the f64 CPU measurement".into(),
            ));
        }
        Ok(Some(measurements))
    }
}

/// The GPU measurement's definition on the CPU: the shader's arithmetic
/// (`gpu_measure.wgsl`) in strict IEEE f32, with the same per-thread loops,
/// workgroup trees of 1,024 triangles and combination. The shader uses only
/// correctly rounded additions, subtractions and multiplications (no
/// hardware square root or division, which drivers do not round correctly)
/// and keeps every rounded intermediate opaque to reassociation and
/// contraction, so [`GpuResidentMeasurement::download`] returns these bits
/// exactly on every backend, as long as no intermediate is subnormal (D3D
/// flushes those). Sequential and slow: a test oracle, not a fallback.
pub fn reference_measurement(mesh: &crate::Mesh) -> GpuMeasurement {
    reference::measure(mesh)
}

/// Strict IEEE f32 emulation of `gpu_measure.wgsl`. The error-free
/// transformations use Knuth's TwoSum and Veltkamp's split here and
/// Fast2Sum and a bit-pattern split in the shader: their results are the
/// exact errors, which are unique, so both give the same bits.
mod reference {
    type Double = (f32, f32);
    type Quad = [f32; 4];

    fn two_sum(a: f32, b: f32) -> Double {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    }

    fn fast_two_sum(a: f32, b: f32) -> Double {
        let s = a + b;
        (s, b - (s - a))
    }

    fn split(a: f32) -> Double {
        let c = 4097.0 * a;
        let high = c - (c - a);
        (high, a - high)
    }

    fn two_product(x: f32, y: f32) -> Double {
        let p = x * y;
        let a = split(x);
        let b = split(y);
        (p, (((a.0 * b.0 - p) + a.0 * b.1) + a.1 * b.0) + a.1 * b.1)
    }

    fn add_double(x: Double, y: Double) -> Double {
        let s = two_sum(x.0, y.0);
        two_sum(s.0, (s.1 + x.1) + y.1)
    }

    fn add_quad(x: Quad, y: Quad) -> Quad {
        let area = add_double((x[0], x[1]), (y[0], y[1]));
        let volume = add_double((x[2], x[3]), (y[2], y[3]));
        [area.0, area.1, volume.0, volume.1]
    }

    fn cross_term(x: Double, y: Double, z: Double, w: Double) -> Double {
        let p = two_product(x.0, y.0);
        let q = two_product(z.0, w.0);
        let h = two_sum(p.0, -q.0);
        let small = (x.0 * y.1 + x.1 * y.0) - (z.0 * w.1 + z.1 * w.0);
        let low = ((p.1 - q.1) + h.1) + small;
        two_sum(h.0, low)
    }

    fn cross_single(b: f32, c: f32, d: f32, e: f32) -> Double {
        let p = two_product(b, c);
        let q = two_product(d, e);
        let h = two_sum(p.0, -q.0);
        (h.0, (p.1 - q.1) + h.1)
    }

    fn norm_squared(x: Double, y: Double, z: Double) -> Double {
        let a = two_product(x.0, x.0);
        let b = two_product(y.0, y.0);
        let c = two_product(z.0, z.0);
        let s = two_sum(a.0, b.0);
        let t = two_sum(s.0, c.0);
        let cross = (x.0 * x.1 + y.0 * y.1) + z.0 * z.1;
        let low = (((a.1 + b.1) + c.1) + (s.1 + t.1)) + 2.0 * cross;
        fast_two_sum(t.0, low)
    }

    fn dot_double(v: [f32; 3], x: Double, y: Double, z: Double) -> Double {
        let a = two_product(v[0], x.0);
        let b = two_product(v[1], y.0);
        let c = two_product(v[2], z.0);
        let s = two_sum(a.0, b.0);
        let t = two_sum(s.0, c.0);
        let small = (v[0] * x.1 + v[1] * y.1) + v[2] * z.1;
        let low = (((a.1 + b.1) + c.1) + (s.1 + t.1)) + small;
        two_sum(t.0, low)
    }

    fn sqrt_double(x: Double) -> Double {
        if !(x.0 > 0.0) {
            return (0.0, 0.0);
        }
        let tiny = x.0 < 2.0f32.powi(-60);
        let scale = if tiny { 2.0f32.powi(64) } else { 1.0 };
        let unscale = if tiny { 2.0f32.powi(-32) } else { 1.0 };
        let hi = x.0 * scale;
        let lo = x.1 * scale;
        let half = 0.5 * hi;
        let mut y = f32::from_bits(0x5f37_5a86 - (hi.to_bits() >> 1));
        for _ in 0..3 {
            y *= 1.5 - (half * y) * y;
        }
        let half_y = 0.5 * y;
        let r0 = hi * y;
        let p0 = two_product(r0, r0);
        let r = r0 + (((hi - p0.0) - p0.1) + lo) * half_y;
        let p = two_product(r, r);
        let residual = ((hi - p.0) - p.1) + lo;
        let root = two_sum(r, residual * half_y);
        (root.0 * unscale, root.1 * unscale)
    }

    fn sixth_double(x: Double) -> Double {
        let sixth = f32::from_bits(0x3e2a_aaab);
        let q = x.0 * sixth;
        let p = two_product(q, 6.0);
        let remainder = ((x.0 - p.0) - p.1) + x.1;
        two_sum(q, remainder * sixth)
    }

    fn triangle_terms(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Quad {
        let ex = two_sum(b[0], -a[0]);
        let ey = two_sum(b[1], -a[1]);
        let ez = two_sum(b[2], -a[2]);
        let fx = two_sum(c[0], -a[0]);
        let fy = two_sum(c[1], -a[1]);
        let fz = two_sum(c[2], -a[2]);
        let nx = cross_term(ey, fz, ez, fy);
        let ny = cross_term(ez, fx, ex, fz);
        let nz = cross_term(ex, fy, ey, fx);
        let root = sqrt_double(norm_squared(nx, ny, nz));
        let area = (root.0 * 0.5, root.1 * 0.5);
        let norm = |p: [f32; 3]| p[0].abs().max(p[1].abs()).max(p[2].abs());
        let (la, lb, lc) = (norm(a), norm(b), norm(c));
        let near = if lb < la { b } else { a };
        let l_near = la.min(lb);
        let v = if lc < l_near { c } else { near };
        let lv = l_near.min(lc);
        let le = ex.0.abs().max(ey.0.abs()).max(ez.0.abs());
        let lf = fx.0.abs().max(fy.0.abs()).max(fz.0.abs());
        let dot = if (lv * le) * lf <= ((4.0 * la) * lb) * lc {
            dot_double(v, nx, ny, nz)
        } else {
            dot_double(
                a,
                cross_single(b[1], c[2], b[2], c[1]),
                cross_single(b[2], c[0], b[0], c[2]),
                cross_single(b[0], c[1], b[1], c[0]),
            )
        };
        let volume = sixth_double(dot);
        [area.0, area.1, volume.0, volume.1]
    }

    /// 256 values reduced like the shader's workgroup tree.
    fn tree(mut values: Vec<Quad>) -> Quad {
        let mut width = 128;
        while width > 0 {
            for local in 0..width {
                values[local] = add_quad(values[local], values[local + width]);
            }
            width /= 2;
        }
        values[0]
    }

    pub(super) fn measure(mesh: &crate::Mesh) -> super::GpuMeasurement {
        let vertices = mesh.vertices();
        let triangles = mesh.triangles();
        let corner = |index: u32| vertices[index as usize];
        let groups = triangles.len().div_ceil(super::TRIANGLES_PER_WORKGROUP);
        let partials: Vec<Quad> = (0..groups)
            .map(|group| {
                let sums = (0..256)
                    .map(|local| {
                        let mut sum = [0.0f32; 4];
                        for k in 0..4 {
                            let index = group * super::TRIANGLES_PER_WORKGROUP + k * 256 + local;
                            if let Some(&[a, b, c]) = triangles.get(index) {
                                let terms = triangle_terms(corner(a), corner(b), corner(c));
                                sum = add_quad(sum, terms);
                            }
                        }
                        sum
                    })
                    .collect();
                tree(sums)
            })
            .collect();
        let sums = (0..256)
            .map(|local| {
                partials
                    .iter()
                    .skip(local)
                    .step_by(256)
                    .fold([0.0f32; 4], |sum, &partial| add_quad(sum, partial))
            })
            .collect();
        let total = tree(sums);
        super::GpuMeasurement {
            surface_area: f64::from(total[0]) + f64::from(total[1]),
            signed_volume: f64::from(total[2]) + f64::from(total[3]),
        }
    }
}
