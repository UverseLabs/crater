//! SOURCE-ONLY corrected exact-power2 fresh GPU normalization experiment; no hook/default-device change installed.
//! Intended GPU-gated gpu_asset child alongside the UNCHANGED measurement_edge_trial.
//! Area/Volume:16-byte nonfinal+workgroup state; FINAL48-byte ABI unchanged.
//! Combined uses original edge arithmetic with fresh normalized XYZ-bit/flag inputs;48-byte hierarchy unchanged.
//! ALL live arithmetic/guards/tree/lifecycle retained; no classifier elimination.
//! No builds/GPU QA/speed/precision certificate by this author.
use super::*;
#[path = "gpu_measurement_exact_power2.rs"]
mod exact_power2;
const WG:u32=128;
const RECORD_BYTES:u64=48;
const PARTIAL_BYTES:u64=16;
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct NormalizePartial {scalar:f32,mass:f32,absolute_term:f32,flags:u32}
const STATUS_BYTES:u64=16;
const MAX_PARTIALS:u32=65_536;
const ABSOLUTE_FACTOR:f64=2e-9;
const RELATIVE_FACTOR:f64=5e-6;

// Alias ORIGINAL semantic types; no duplicated contract or widened API.
pub use super::measurement_edge_trial::{
    EdgeMeasurementMode as NormalizeMeasurementMode,
    EdgeOwnedMeasurement as NormalizeOwnedMeasurement,
    EdgeScaledMeasurementPair as NormalizeScaledMeasurementPair,
    EdgeMeasurementTrialError as NormalizeMeasurementTrialError,
};
fn mode_bits(mode:NormalizeMeasurementMode)->u32 {
    match mode {NormalizeMeasurementMode::Area=>1,NormalizeMeasurementMode::SignedVolume=>2,
        NormalizeMeasurementMode::AreaAndVolume=>3}
}
type TrialResult<T>=Result<T,NormalizeMeasurementTrialError>;
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct Parameters {counts:[u32;4],scales:[f32;4],budgets:[f32;4]}
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct WireRecord {values:[f32;4],absolute:[f32;4],status:[u32;4]}
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct NormalizedPosition {xyz_bits:[u32;3],flags:u32}
const _: [();16]=[();std::mem::size_of::<NormalizedPosition>()];
const _: [();12]=[();std::mem::offset_of!(NormalizedPosition,flags)];
const _: [();16]=[();std::mem::size_of::<NormalizePartial>()];
const _: [();48]=[();std::mem::size_of::<Parameters>()];
const _: [();48]=[();std::mem::size_of::<WireRecord>()];

struct Stage {
    bind:wgpu::BindGroup,_parameters:wgpu::Buffer,output:wgpu::Buffer,dispatch:(u32,u32),
}
struct Member<'asset> {
    asset:&'asset GpuMeshAsset,generations:GpuMeshGenerations,exponent:i32,
    stages:Vec<Stage>,result:wgpu::Buffer,
    normalized_positions:wgpu::Buffer,normalize_bind:wgpu::BindGroup,normalize_dispatch:(u32,u32),
}
/// Immutable real-asset borrows prevent normal API mutation while the plan lives.
/// Bindings are padded vec4 triangles, NOT mesh-copy flat u32 triplets.
/// No cached output; every compute dispatches every original triangle again.
pub struct NormalizeMeasurementTrialGroup<'asset> {
    runtime:GpuShared<GpuMeshRuntime>,mode:NormalizeMeasurementMode,members:Vec<Member<'asset>>,
    geometry_pipeline:wgpu::ComputePipeline,reduction_pipeline:wgpu::ComputePipeline,
    normalization_pipeline:wgpu::ComputePipeline,
    _dummy:wgpu::Buffer,readback:wgpu::Buffer,completion:wgpu::Buffer,
    scratch_bytes:u64,owned_bytes:u64,completion_bytes:u64,normalization_gpu_bytes:u64,
}
fn partial_bytes(mode:NormalizeMeasurementMode)->u64 {
    if mode==NormalizeMeasurementMode::AreaAndVolume {RECORD_BYTES} else {PARTIAL_BYTES}
}
fn stage_output_bytes(mode:NormalizeMeasurementMode,count:u32)->u64 {
    u64::from(count)*if count==1 {RECORD_BYTES} else {partial_bytes(mode)}
}
fn unsupported(member: usize, reason: &'static str) -> NormalizeMeasurementTrialError {
    NormalizeMeasurementTrialError::Unsupported { member, reason }
}
fn reserve<T>(count: usize, resource: &'static str) -> TrialResult<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    Ok(values)
}

/// CPU preflight scans only coordinate/range metadata, never area/volume results.
fn parameters(asset: &GpuMeshAsset, mode: NormalizeMeasurementMode, member: usize) -> TrialResult<(Parameters, i32, (u32, u32))> {
    let mut largest = 0.0_f32;
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for position in &asset.positions {
        for axis in 0..3 {
            let value = position[axis];
            if !value.is_finite() || (value != 0.0 && !value.is_normal()) {
                return Err(unsupported(member, "nonfinite/subnormal source coordinate"));
            }
            largest = largest.max(value.abs());
            minimum[axis] = minimum[axis].min(f64::from(value));
            maximum[axis] = maximum[axis].max(f64::from(value));
        }
    }
    if asset.positions.is_empty() || asset.triangles.is_empty() {
        return Err(unsupported(member, "empty geometry is outside this bounded trial"));
    }
    let exponent = if largest == 0.0 { 0 } else { ((largest.to_bits() >> 23) & 255) as i32 - 127 };
    let first_exponent = (-exponent) / 2;
    let second_exponent = -exponent - first_exponent;
    let first = 2.0_f64.powi(first_exponent) as f32;
    let second = 2.0_f64.powi(second_exponent) as f32;
    exact_power2::validate_coefficients(member,first,second,exponent)?;
    for position in &asset.positions {
        for &value in position {
            let scaled = (value * first) * second;
            if value != 0.0 && (!scaled.is_normal()
                || f64::from(scaled) * 2.0_f64.powi(exponent) != f64::from(value)) {
                return Err(unsupported(member, "coordinate span exceeds exact safe power-of-two scaling domain"));
            }
        }
    }
    let diagonal_squared = (0..3).map(|axis| {
        let edge = (maximum[axis] - minimum[axis]) * 2.0_f64.powi(-exponent);
        edge * edge
    }).sum::<f64>();
    let area_budget = ABSOLUTE_FACTOR * diagonal_squared;
    let volume_budget = area_budget * diagonal_squared.sqrt();
    // Round screening budgets downward; the fixed external oracle budgets stay unchanged.
    let down = |value: f64| -> Option<f32> {
        let rounded = value as f32;
        if !rounded.is_finite() || (value > 0.0 && !rounded.is_normal()) { return None; }
        Some(if f64::from(rounded) > value { f32::from_bits(rounded.to_bits() - 1) } else { rounded })
    };
    let area_abs = down(area_budget).ok_or_else(|| unsupported(member, "unrepresentable area conditioning budget"))?;
    let volume_abs = down(volume_budget).ok_or_else(|| unsupported(member, "unrepresentable volume conditioning budget"))?;
    let count = u32::try_from(asset.triangles.len()).map_err(|_| unsupported(member, "triangle count exceeds u32"))?;
    let partials = count.div_ceil(WG);
    if partials > MAX_PARTIALS { return Err(unsupported(member, "more than 65536 partials / 8388608 triangles")); }
    let limit = asset.runtime.limits.max_compute_workgroups_per_dimension;
    let x = partials.min(limit);
    if x == 0 { return Err(unsupported(member, "zero compute dispatch limit")); }
    let y = partials.div_ceil(x);
    if y > limit || u64::from(x) * u64::from(y) * u64::from(WG) > u64::from(u32::MAX) {
        return Err(unsupported(member, "dispatch dimensions exceed this trial"));
    }
    let relative = down(RELATIVE_FACTOR).expect("fixed normal finite relative budget");
    let depth = 32 - (count - 1).leading_zeros();
    let reduction_screen = (depth + 1) as f32 * f32::EPSILON;
    let tiny_floor = count as f32 * 2.0_f32.powi(-120);
    Ok((Parameters { counts: [count, mode_bits(mode), u32::from(partials == 1), partials],
        scales: [first, second, area_abs, volume_abs],
        budgets: [relative, reduction_screen, 2.0 * f32::EPSILON, tiny_floor] }, exponent, (x, y)))
}


#[derive(Clone,Debug)]
pub struct NormalizeResourceAccounting {
    pub additional_gpu_buffer_bytes:u64,
    pub normalization_gpu_bytes:u64,
    pub normalizer_dispatches_per_compute:usize,
    pub actual_dispatches_per_compute:usize,
    pub normalizer_storage_bindings:u32,
    pub normalizer_uniform_bindings:u32,
    pub geometry_storage_bindings:u32,
    pub geometry_uniform_bindings:u32,
    pub normalizer_bind_groups:usize,
    pub normalizer_logical_binding_descriptors:usize,
    pub normalizer_extra_uniform_gpu_bytes:u64,
    pub retained_rust_object_payload_bytes:u64,
    /// UNKNOWN opaque driver/pipeline/descriptor memory is not charged as zero.
    pub opaque_runtime_and_descriptor_bytes:Option<u64>,
    pub unmeasured_prepare_peak_bytes:Option<u64>,
}

impl<'asset> NormalizeMeasurementTrialGroup<'asset> {
    pub fn adapter_info(&self) -> wgpu::AdapterInfo { self.runtime.device.adapter_info() }
    pub fn device_features(&self)->wgpu::Features {self.runtime.device.features()}

    pub async fn prepare(assets:Vec<&'asset GpuMeshAsset>,mode:NormalizeMeasurementMode)->TrialResult<Self> {
        let runtime=assets.first().ok_or(NormalizeMeasurementTrialError::Empty)?.runtime.clone();
        runtime.check_device()?;
        if runtime.limits.max_compute_workgroup_storage_size<WG*partial_bytes(mode) as u32 {
            return Err(unsupported(0,"insufficient workgroup storage"));
        }
        let count=u64::try_from(assets.len()).map_err(|_|GpuMeshAssetError::IndexCapacity)?;
        let owned_bytes=count.checked_mul(RECORD_BYTES).ok_or(GpuMeshAssetError::IndexCapacity)?;
        let completion_bytes=count.checked_mul(STATUS_BYTES).ok_or(GpuMeshAssetError::IndexCapacity)?;
        if owned_bytes>runtime.limits.max_buffer_size { return Err(unsupported(0,"complete readback buffer limit")); }
        let mut metadata=reserve(assets.len(),"compact stage metadata")?;
        let mut members=reserve(assets.len(),"compact members")?;
        let mut scratch_bytes=owned_bytes.checked_add(completion_bytes+partial_bytes(mode)).ok_or(GpuMeshAssetError::IndexCapacity)?;
        let mut normalization_gpu_bytes=0u64;
        for (member,asset) in assets.iter().enumerate() {
            if !GpuShared::ptr_eq(&runtime,&asset.runtime) {return Err(NormalizeMeasurementTrialError::DifferentDevice {member});}
            let (parameters,exponent,_)=parameters(asset,mode,member)?;
            // Match actual original vec4 buffer capacity, not a refreshed CPU geometry.
            let normalized_bytes=asset.position_buffer.size();
            if normalized_bytes%16!=0 || normalized_bytes/16!=asset.positions.len() as u64 {
                return Err(unsupported(member,"original padded source/CPU capacity mismatch"));
            }
            if normalized_bytes>runtime.limits.max_buffer_size || normalized_bytes>u64::from(runtime.limits.max_storage_buffer_binding_size) {
                return Err(unsupported(member,"normalized storage capacity limit"));
            }
            let vertex_workgroups=(normalized_bytes/16).div_ceil(u64::from(WG));
            let limit=u64::from(runtime.limits.max_compute_workgroups_per_dimension);
            let nx=vertex_workgroups.min(limit);
            if nx==0 {return Err(unsupported(member,"zero normalization dispatch dimension"));}
            let ny=vertex_workgroups.div_ceil(nx);
            if ny>limit || nx*ny*u64::from(WG)>u64::from(u32::MAX) {
                return Err(unsupported(member,"normalization dispatch/index capacity limit"));
            }
            let normalize_dispatch=(nx as u32,ny as u32);
            normalization_gpu_bytes=normalization_gpu_bytes.checked_add(normalized_bytes).ok_or(GpuMeshAssetError::IndexCapacity)?;
            scratch_bytes=scratch_bytes.checked_add(normalized_bytes).ok_or(GpuMeshAssetError::IndexCapacity)?;
            let mut stage_parameters=reserve(4,"compact stage parameters")?;
            let mut stage_input=parameters.counts[0];
            loop {
                let output=stage_input.div_ceil(WG);
                let bytes=stage_output_bytes(mode,output);
                if bytes>runtime.limits.max_buffer_size || bytes>u64::from(runtime.limits.max_storage_buffer_binding_size) {
                    return Err(unsupported(member,"compact hierarchy storage limit"));
                }
                let limit=runtime.limits.max_compute_workgroups_per_dimension;
                let x=output.min(limit);
                if x==0 {return Err(unsupported(member,"zero dispatch dimension limit"));}
                let y=output.div_ceil(x);
                if y>limit || u64::from(x)*u64::from(y)*u64::from(WG)>u64::from(u32::MAX) {
                    return Err(unsupported(member,"hierarchy dispatch limit"));
                }
                let mut values=parameters;
                values.counts=[stage_input,mode_bits(mode),u32::from(output==1),output];
                stage_parameters.push((values,(x,y)));
                scratch_bytes=scratch_bytes.checked_add(bytes+48).ok_or(GpuMeshAssetError::IndexCapacity)?;
                if output==1 {break;}
                stage_input=output;
            }
            let stages=reserve(stage_parameters.len(),"compact stages")?;
            metadata.push((exponent,stage_parameters,stages,normalize_dispatch,normalized_bytes));
        }
        let validation=runtime.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory=runtime.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader=runtime.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:Some("unaccepted ordinary-f32 edge trial"),
            source:wgpu::ShaderSource::Wgsl(exact_power2::compose_shader(if mode==NormalizeMeasurementMode::AreaAndVolume {
                include_str!("shaders/gpu_measurement_normalize_combined_trial.wgsl")
            } else {include_str!("shaders/gpu_measurement_normalize_trial.wgsl")})?.into())});
        let storage=|binding,read_only|wgpu::BindGroupLayoutEntry {
            binding,visibility:wgpu::ShaderStages::COMPUTE,
            ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {read_only},has_dynamic_offset:false,min_binding_size:None},count:None};
        let layout=runtime.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:Some("compact padded geometry layout"),entries:&[storage(0,true),storage(1,true),
                wgpu::BindGroupLayoutEntry {binding:2,visibility:wgpu::ShaderStages::COMPUTE,
                    ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Uniform,has_dynamic_offset:false,min_binding_size:None},count:None},
                storage(3,true),storage(4,false)]});
        let pipeline_layout=runtime.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label:Some("compact trial layout"),bind_group_layouts:&[Some(&layout)],immediate_size:0});
        let pipeline=|entry_point|runtime.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("compact trial pipeline"),layout:Some(&pipeline_layout),module:&shader,entry_point:Some(entry_point),
            compilation_options:Default::default(),cache:None});
        let (geometry_entry,reduction_entry)=match mode {
            NormalizeMeasurementMode::Area=>("area_triangle_pass","area_reduce_pass"),
            NormalizeMeasurementMode::SignedVolume=>("volume_triangle_pass","volume_reduce_pass"),
            NormalizeMeasurementMode::AreaAndVolume=>("triangle_pass","reduce_pass"),
        };
        let geometry_pipeline=pipeline(geometry_entry);let reduction_pipeline=pipeline(reduction_entry);
        let normalization_shader=runtime.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:Some("SOURCE-ONLY exact fresh live-position normalization"),
            source:wgpu::ShaderSource::Wgsl(exact_power2::compose_shader(include_str!("shaders/gpu_measurement_normalize_positions_trial.wgsl"))?.into()),
        });
        let normalization_pipeline=runtime.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("fresh normalization BEFORE geometry on EVERY genuine compute"),
            layout:None,module:&normalization_shader,entry_point:Some("normalize_positions"),
            compilation_options:Default::default(),cache:None,
        });
        let normalization_layout=normalization_pipeline.get_bind_group_layout(0);
        let buffer=|size,usage,label|runtime.device.create_buffer(&wgpu::BufferDescriptor {label:Some(label),size,usage,mapped_at_creation:false});
        let dummy=buffer(partial_bytes(mode),wgpu::BufferUsages::STORAGE,"compact unused geometry source binding");
        let readback=buffer(owned_bytes,wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,"compact COMPLETE owned readback");
        let completion=buffer(completion_bytes,wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,"compact complete status readback");
        for (asset,(exponent,stage_parameters,mut stages,normalize_dispatch,normalized_bytes)) in assets.into_iter().zip(metadata) {
            let normalized_positions=buffer(normalized_bytes,
                wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST,
                "fresh per-invocation XYZ bits + coordinate flags; NOT prepared geometry snapshot");
            for (values,dispatch) in stage_parameters {
                let parameters=runtime.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label:Some("compact immutable per-stage parameters"),contents:bytemuck::bytes_of(&values),usage:wgpu::BufferUsages::UNIFORM});
                let output=buffer(stage_output_bytes(mode,values.counts[3]),
                    wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST,"compact hierarchy output");
                let input=stages.last().map(|stage:&Stage|&stage.output).unwrap_or(&dummy);
                let bind=runtime.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label:Some("compact real geometry/per-stage buffers"),layout:&layout,entries:&[
                        wgpu::BindGroupEntry {binding:0,resource:normalized_positions.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:1,resource:asset.triangle_buffer.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:2,resource:parameters.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:3,resource:input.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:4,resource:output.as_entire_binding()}]});
                stages.push(Stage {bind,_parameters:parameters,output,dispatch});
            }
            let result=stages.last().expect("at least geometry stage").output.clone();
            let normalize_bind=runtime.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label:Some("ORIGINAL live source + reused Stage0 parameters + fresh normalized records"),
                layout:&normalization_layout,entries:&[
                    wgpu::BindGroupEntry {binding:0,resource:asset.position_buffer.as_entire_binding()},
                    wgpu::BindGroupEntry {binding:1,resource:stages[0]._parameters.as_entire_binding()},
                    wgpu::BindGroupEntry {binding:2,resource:normalized_positions.as_entire_binding()},
                ],
            });
            members.push(Member {asset,generations:asset.generations,exponent,stages,result,
                normalized_positions,normalize_bind,normalize_dispatch});
        }
        let allocation_error=memory.pop().await;let validation_error=validation.pop().await;
        runtime.check_device()?;
        if let Some(error)=allocation_error.or(validation_error) {return Err(GpuMeshAssetError::Execution(error.to_string()).into());}
        Ok(Self {runtime,mode,members,geometry_pipeline,reduction_pipeline,normalization_pipeline,_dummy:dummy,
            readback,completion,scratch_bytes,owned_bytes,completion_bytes,normalization_gpu_bytes})
    }
    /// Additional measurement allocations only. Callers must also charge all
    /// source assets, mirrors/incidence, pipeline preparation and retained outputs.
    pub fn scratch_bytes(&self) -> u64 { self.scratch_bytes }
    pub fn actual_dispatch_count(&self)->usize {
        self.members.len()+self.members.iter().map(|m|m.stages.len()).sum::<usize>()
    }
    pub fn resource_accounting(&self)->NormalizeResourceAccounting {
        let stage_slots:usize=self.members.iter().map(|m|m.stages.capacity()).sum();
        let payload=(std::mem::size_of::<Self>()
            +self.members.capacity()*std::mem::size_of::<Member<'asset>>()
            +stage_slots*std::mem::size_of::<Stage>()) as u64;
        NormalizeResourceAccounting {
            additional_gpu_buffer_bytes:self.scratch_bytes,normalization_gpu_bytes:self.normalization_gpu_bytes,
            normalizer_dispatches_per_compute:self.members.len(),actual_dispatches_per_compute:self.actual_dispatch_count(),
            normalizer_storage_bindings:2,normalizer_uniform_bindings:1,
            geometry_storage_bindings:4,geometry_uniform_bindings:1,
            normalizer_bind_groups:self.members.len(),normalizer_logical_binding_descriptors:3*self.members.len(),
            normalizer_extra_uniform_gpu_bytes:0,retained_rust_object_payload_bytes:payload,
            opaque_runtime_and_descriptor_bytes:None,unmeasured_prepare_peak_bytes:None,
        }
    }
    fn check(&self) -> TrialResult<()> {
        self.runtime.check_device()?;
        for (index, member) in self.members.iter().enumerate() {
            if member.asset.generations != member.generations { return Err(unsupported(index, "geometry generations changed")); }
        }
        Ok(())
    }
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        {
            // Real pass boundary supplies all normalizer writes before geometry reads.
            // No reuse/generation cache: ALL bounded source vertices are rewritten.
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label:Some("fresh ORIGINAL live-source normalization"),timestamp_writes:None,
            });
            pass.set_pipeline(&self.normalization_pipeline);
            for member in &self.members {
                pass.set_bind_group(0,&member.normalize_bind,&[]);
                pass.dispatch_workgroups(member.normalize_dispatch.0,member.normalize_dispatch.1,1);
            }
        }
        let count = self.members.iter().map(|member| member.stages.len()).max().expect("nonempty group");
        for stage_index in 0..count {
            // Every hierarchy level is a REAL separate compute pass.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact trial bounded pairwise level"), timestamp_writes: None });
            pass.set_pipeline(if stage_index == 0 { &self.geometry_pipeline } else { &self.reduction_pipeline });
            for member in &self.members {
                if let Some(stage) = member.stages.get(stage_index) {
                    pass.set_bind_group(0, &stage.bind, &[]);
                    pass.dispatch_workgroups(stage.dispatch.0, stage.dispatch.1, 1);
                }
            }
        }
    }
    pub fn stage_count(&self, member: usize) -> TrialResult<usize> {
        self.members.get(member).map(|m|m.stages.len()).ok_or_else(||unsupported(member,"member index"))
    }
    fn encoder(&self) -> wgpu::CommandEncoder { self.runtime.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("measurement private trial") }) }
    fn copies(&self, encoder: &mut wgpu::CommandEncoder) {
        for (index, member) in self.members.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&member.result, 0, &self.readback, index as u64 * RECORD_BYTES, RECORD_BYTES);
        }
    }
    pub async fn compute_owned(&mut self) -> TrialResult<Vec<NormalizeOwnedMeasurement>> {
        self.check()?;
        let mut encoder = self.encoder();
        self.encode(&mut encoder);
        self.copies(&mut encoder);
        let submission = self.runtime.queue.submit([encoder.finish()]);
        self.read_owned(Some(submission)).await
    }
    pub fn compute_resident(&mut self) -> TrialResult<NormalizeResidentMeasurements<'_, 'asset>> {
        self.check()?;
        let mut encoder = self.encoder();
        self.encode(&mut encoder);
        for (index, member) in self.members.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&member.result, 32, &self.completion, index as u64 * STATUS_BYTES, STATUS_BYTES);
        }
        let submission = self.runtime.queue.submit([encoder.finish()]);
        Ok(NormalizeResidentMeasurements { group: self, submission: Some(submission), completed: false })
    }

    /// Fresh CPU world scalars -> same ordinary-f32 resident representation.
    /// All mode/value/range checks and scratch allocation finish before any write.
    /// This certifies transport only; external oracle certificates remain mandatory.
    pub fn upload_scalars_resident(&mut self,inputs:&[(Option<f64>,Option<f64>)])->TrialResult<NormalizeResidentMeasurements<'_,'asset>> {
        self.check()?;
        if inputs.len()!=self.members.len() {return Err(unsupported(0,"CPU upload member count"));}
        let mut records=reserve(inputs.len(),"compact CPU scalar upload scratch")?;
        for (index,(input,member)) in inputs.iter().zip(&self.members).enumerate() {
            if input.0.is_some()!=(mode_bits(self.mode)&1!=0) || input.1.is_some()!=(mode_bits(self.mode)&2!=0) {
                return Err(unsupported(index,"CPU upload mode/channel mismatch"));
            }
            let pack=|value:Option<f64>,power:i32,nonnegative:bool|->TrialResult<f32> {
                let Some(value)=value else {return Ok(0.);};
                if !value.is_finite() || (nonnegative && value<0.) {return Err(unsupported(index,"invalid CPU scalar"));}
                let normalized=value*2.0_f64.powi(-power*member.exponent);
                let scalar=normalized as f32;
                if !scalar.is_finite() || (scalar!=0. && !scalar.is_normal()) || (value!=0. && scalar==0.) {
                    return Err(unsupported(index,"CPU scalar outside ordinary-f32 resident representation"));
                }
                let roundtrip=f64::from(scalar)*2.0_f64.powi(power*member.exponent);
                if !roundtrip.is_finite() || (roundtrip-value).abs()>RELATIVE_FACTOR*value.abs() {
                    return Err(unsupported(index,"CPU scalar transport exceeds fixed relative budget"));
                }
                Ok(scalar)
            };
            records.push(WireRecord {values:[pack(input.0,2,true)?,pack(input.1,3,false)?,0.,0.],absolute:[0.;4],status:[0;4]});
        }
        self.check()?;
        for (member,record) in self.members.iter().zip(&records) {
            self.runtime.queue.write_buffer(&member.result,0,bytemuck::bytes_of(record));
        }
        let mut encoder=self.encoder();
        for (index,member) in self.members.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&member.result,32,&self.completion,index as u64*STATUS_BYTES,STATUS_BYTES);
        }
        let submission=self.runtime.queue.submit([encoder.finish()]);
        Ok(NormalizeResidentMeasurements {group:self,submission:Some(submission),completed:false})
    }
    async fn read_owned(&self, submission: Option<wgpu::SubmissionIndex>) -> TrialResult<Vec<NormalizeOwnedMeasurement>> {
        let mut outputs = reserve(self.members.len(), "measurement complete owned outputs")?;
        let _unmap = Unmap(&self.readback);
        let slice = self.readback.slice(..self.owned_bytes);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = sender.send(result); });
        finish(&self.runtime, submission, receiver).await?;
        let mapped = slice.get_mapped_range().map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        let records: &[WireRecord] = bytemuck::try_cast_slice(&mapped).map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        if records.len() != self.members.len() { return Err(GpuMeshAssetError::Execution("incomplete measurement record map".into()).into()); }
        for (index, (record, member)) in records.iter().zip(&self.members).enumerate() {
            outputs.push(decode(*record, member.exponent, member.generations, self.mode, index)?);
        }
        // All local mapped views drop before the unmap guard on every return path.
        Ok(outputs)
    }
}

fn decode(record:WireRecord,exponent:i32,generations:GpuMeshGenerations,mode:NormalizeMeasurementMode,member:usize)->TrialResult<NormalizeOwnedMeasurement> {
    if record.status!=[0;4] {return Err(NormalizeMeasurementTrialError::ShaderStatus {member,flags:record.status[0]|u32::from(record.status[1..].iter().any(|&v|v!=0))});}
    if record.values.iter().chain(&record.absolute).any(|x|!x.is_finite()) {return Err(NormalizeMeasurementTrialError::ShaderStatus {member,flags:1});}
    let scaled=NormalizeScaledMeasurementPair {area:record.values[0],signed_volume:record.values[1],coordinate_exponent:exponent};
    let area=f64::from(scaled.area)*2.0_f64.powi(2*exponent);
    let volume=f64::from(scaled.signed_volume)*2.0_f64.powi(3*exponent);
    if !area.is_finite() || !volume.is_finite() || area<0. {return Err(NormalizeMeasurementTrialError::ShaderStatus {member,flags:1});}
    Ok(NormalizeOwnedMeasurement {area:(mode_bits(mode)&1!=0).then_some(area),signed_volume:(mode_bits(mode)&2!=0).then_some(volume),scaled,generations})
}
pub struct NormalizeResidentMeasurements<'plan, 'asset> {
    group: &'plan mut NormalizeMeasurementTrialGroup<'asset>,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}
impl NormalizeResidentMeasurements<'_, '_> {
    /// The buffer contains a 48-byte scaled record; generation/exponent metadata
    /// is mandatory for interpretation. Consumers must inspect status after wait.
    pub fn buffer(&self, member: usize) -> TrialResult<(&wgpu::Buffer, i32, GpuMeshGenerations)> {
        self.group.check()?;
        let value = self.group.members.get(member).ok_or_else(|| unsupported(member, "member index out of range"))?;
        Ok((&value.result, value.exponent, value.generations))
    }
    pub async fn wait_retain(&mut self) -> TrialResult<()> {
        self.group.check()?;
        if self.completed { return Ok(()); }
        let _unmap = Unmap(&self.group.completion);
        let slice = self.group.completion.slice(..self.group.completion_bytes);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = sender.send(result); });
        // Retain the real submission marker until the mapping AND statuses succeed.
        finish(&self.group.runtime, self.submission.clone(), receiver).await?;
        let mapped = slice.get_mapped_range().map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        let statuses: &[[u32; 4]] = bytemuck::try_cast_slice(&mapped).map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        if statuses.len() != self.group.members.len() { return Err(GpuMeshAssetError::Execution("incomplete measurement status map".into()).into()); }
        for (member, status) in statuses.iter().enumerate() {
            if *status != [0; 4] { return Err(NormalizeMeasurementTrialError::ShaderStatus { member, flags: status[0] | u32::from(status[1..].iter().any(|&v| v != 0)) }); }
        }
        self.submission = None;
        self.completed = true;
        Ok(())
    }
    /// Downloads these exact resident results. It never redispatches for validation.
    pub async fn download(self) -> TrialResult<Vec<NormalizeOwnedMeasurement>> {
        self.group.check()?;
        let mut encoder = self.group.encoder();
        self.group.copies(&mut encoder);
        let submission = self.group.runtime.queue.submit([encoder.finish()]);
        self.group.read_owned(Some(submission)).await
    }
}

struct Unmap<'buffer>(&'buffer wgpu::Buffer);
impl Drop for Unmap<'_> { fn drop(&mut self) { self.0.unmap(); } }
async fn finish(runtime: &GpuMeshRuntime, submission: Option<wgpu::SubmissionIndex>, receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>) -> TrialResult<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(submission) = submission {
        if let Err(error) = runtime.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }) {
            // Do not wait for a callback that might never arrive after known poll failure.
            runtime.check_device()?;
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapping = receiver.await.map_err(|_| GpuMeshAssetError::Execution("measurement mapping callback dropped".into()))?;
    runtime.check_device()?;
    mapping.map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
    Ok(())
}





#[cfg(test)]
#[path="gpu_measurement_normalize_root_tests.rs"]
mod tests;
