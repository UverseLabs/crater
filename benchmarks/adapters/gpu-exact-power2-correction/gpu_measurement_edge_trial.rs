//! SOURCE-ONLY corrected exact-power2 original edge geometry/control.
//! Shared integer normalization; original downstream math/tree/lifecycles retained.
//! Old zero-output exponent127 reference is INVALID. No inherited GPU/timing certificate.
use super::*;
#[path = "gpu_measurement_exact_power2.rs"]
mod exact_power2;
const WG:u32=128;
const RECORD_BYTES:u64=48;
const STATUS_BYTES:u64=16;
const MAX_PARTIALS:u32=65_536;
const ABSOLUTE_FACTOR:f64=2e-9;
const RELATIVE_FACTOR:f64=5e-6;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum EdgeMeasurementMode { Area,SignedVolume,AreaAndVolume }
impl EdgeMeasurementMode {
    fn bits(self)->u32 { match self { Self::Area=>1,Self::SignedVolume=>2,Self::AreaAndVolume=>3 } }
}
#[derive(Debug,thiserror::Error)]
pub enum EdgeMeasurementTrialError {
    #[error(transparent)] Gpu(#[from] GpuMeshAssetError),
    #[error("edge measurement requires actual assets")] Empty,
    #[error("edge measurement member {member} uses another device")] DifferentDevice {member:usize},
    #[error("edge measurement member {member} unsupported: {reason}")] Unsupported {member:usize,reason:&'static str},
    #[error("edge measurement member {member} shader refusal flags {flags:#x}")] ShaderStatus {member:usize,flags:u32},
}
type TrialResult<T>=Result<T,EdgeMeasurementTrialError>;
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct Parameters {counts:[u32;4],scales:[f32;4],budgets:[f32;4]}
#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct WireRecord {values:[f32;4],absolute:[f32;4],status:[u32;4]}

/// Ordinary f32 results, not hi/lo pairs. World values are f64(area)*2^(2E)
/// and f64(signed_volume)*2^(3E). f64 materialization ADDS NO geometric precision.
#[derive(Clone,Copy,Debug)]
pub struct EdgeScaledMeasurementPair {
    pub area:f32,pub signed_volume:f32,pub coordinate_exponent:i32,
}
#[derive(Clone,Copy,Debug)]
pub struct EdgeOwnedMeasurement {
    pub area:Option<f64>,pub signed_volume:Option<f64>,
    pub scaled:EdgeScaledMeasurementPair,pub generations:GpuMeshGenerations,
}
struct Stage {
    bind:wgpu::BindGroup,_parameters:wgpu::Buffer,output:wgpu::Buffer,dispatch:(u32,u32),
}
struct Member<'asset> {
    asset:&'asset GpuMeshAsset,generations:GpuMeshGenerations,exponent:i32,
    stages:Vec<Stage>,result:wgpu::Buffer,
}
/// Immutable real-asset borrows prevent normal API mutation while the plan lives.
/// Bindings are padded vec4 triangles, NOT mesh-copy flat u32 triplets.
/// No cached output; every compute dispatches every original triangle again.
pub struct EdgeMeasurementTrialGroup<'asset> {
    runtime:GpuShared<GpuMeshRuntime>,mode:EdgeMeasurementMode,members:Vec<Member<'asset>>,
    geometry_pipeline:wgpu::ComputePipeline,reduction_pipeline:wgpu::ComputePipeline,
    _dummy:wgpu::Buffer,readback:wgpu::Buffer,completion:wgpu::Buffer,
    scratch_bytes:u64,owned_bytes:u64,completion_bytes:u64,
}
fn unsupported(member: usize, reason: &'static str) -> EdgeMeasurementTrialError {
    EdgeMeasurementTrialError::Unsupported { member, reason }
}
fn reserve<T>(count: usize, resource: &'static str) -> TrialResult<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    Ok(values)
}

/// CPU preflight scans only coordinate/range metadata, never area/volume results.
fn parameters(asset: &GpuMeshAsset, mode: EdgeMeasurementMode, member: usize) -> TrialResult<(Parameters, i32, (u32, u32))> {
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
    Ok((Parameters { counts: [count, mode.bits(), u32::from(partials == 1), partials],
        scales: [first, second, area_abs, volume_abs],
        budgets: [relative, reduction_screen, 2.0 * f32::EPSILON, tiny_floor] }, exponent, (x, y)))
}


impl<'asset> EdgeMeasurementTrialGroup<'asset> {
    pub fn adapter_info(&self) -> wgpu::AdapterInfo { self.runtime.device.adapter_info() }

    pub async fn prepare(assets:Vec<&'asset GpuMeshAsset>,mode:EdgeMeasurementMode)->TrialResult<Self> {
        let runtime=assets.first().ok_or(EdgeMeasurementTrialError::Empty)?.runtime.clone();
        runtime.check_device()?;
        if runtime.limits.max_compute_workgroup_storage_size<128*RECORD_BYTES as u32 {
            return Err(unsupported(0,"insufficient workgroup storage"));
        }
        let count=u64::try_from(assets.len()).map_err(|_|GpuMeshAssetError::IndexCapacity)?;
        let owned_bytes=count.checked_mul(RECORD_BYTES).ok_or(GpuMeshAssetError::IndexCapacity)?;
        let completion_bytes=count.checked_mul(STATUS_BYTES).ok_or(GpuMeshAssetError::IndexCapacity)?;
        if owned_bytes>runtime.limits.max_buffer_size { return Err(unsupported(0,"complete readback buffer limit")); }
        let mut metadata=reserve(assets.len(),"edge stage metadata")?;
        let mut members=reserve(assets.len(),"edge members")?;
        let mut scratch_bytes=owned_bytes.checked_add(completion_bytes+RECORD_BYTES).ok_or(GpuMeshAssetError::IndexCapacity)?;
        for (member,asset) in assets.iter().enumerate() {
            if !GpuShared::ptr_eq(&runtime,&asset.runtime) {return Err(EdgeMeasurementTrialError::DifferentDevice {member});}
            let (parameters,exponent,_)=parameters(asset,mode,member)?;
            let mut stage_parameters=reserve(4,"edge stage parameters")?;
            let mut stage_input=parameters.counts[0];
            loop {
                let output=stage_input.div_ceil(WG);
                let bytes=u64::from(output)*RECORD_BYTES;
                if bytes>runtime.limits.max_buffer_size || bytes>u64::from(runtime.limits.max_storage_buffer_binding_size) {
                    return Err(unsupported(member,"edge hierarchy storage limit"));
                }
                let limit=runtime.limits.max_compute_workgroups_per_dimension;
                let x=output.min(limit);
                if x==0 {return Err(unsupported(member,"zero dispatch dimension limit"));}
                let y=output.div_ceil(x);
                if y>limit || u64::from(x)*u64::from(y)*u64::from(WG)>u64::from(u32::MAX) {
                    return Err(unsupported(member,"hierarchy dispatch limit"));
                }
                let mut values=parameters;
                values.counts=[stage_input,mode.bits(),u32::from(output==1),output];
                stage_parameters.push((values,(x,y)));
                scratch_bytes=scratch_bytes.checked_add(bytes+48).ok_or(GpuMeshAssetError::IndexCapacity)?;
                if output==1 {break;}
                stage_input=output;
            }
            let stages=reserve(stage_parameters.len(),"edge stages")?;
            metadata.push((exponent,stage_parameters,stages));
        }
        let validation=runtime.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory=runtime.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let shader=runtime.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:Some("unaccepted ordinary-f32 edge trial"),
            source:wgpu::ShaderSource::Wgsl(exact_power2::compose_shader(include_str!("shaders/gpu_measurement_edge_trial.wgsl"))?.into())});
        let storage=|binding,read_only|wgpu::BindGroupLayoutEntry {
            binding,visibility:wgpu::ShaderStages::COMPUTE,
            ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {read_only},has_dynamic_offset:false,min_binding_size:None},count:None};
        let layout=runtime.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:Some("edge padded geometry layout"),entries:&[storage(0,true),storage(1,true),
                wgpu::BindGroupLayoutEntry {binding:2,visibility:wgpu::ShaderStages::COMPUTE,
                    ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Uniform,has_dynamic_offset:false,min_binding_size:None},count:None},
                storage(3,true),storage(4,false)]});
        let pipeline_layout=runtime.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label:Some("edge trial layout"),bind_group_layouts:&[Some(&layout)],immediate_size:0});
        let pipeline=|entry_point|runtime.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("edge trial pipeline"),layout:Some(&pipeline_layout),module:&shader,entry_point:Some(entry_point),
            compilation_options:Default::default(),cache:None});
        let geometry_pipeline=pipeline("triangle_pass");let reduction_pipeline=pipeline("reduce_pass");
        let buffer=|size,usage,label|runtime.device.create_buffer(&wgpu::BufferDescriptor {label:Some(label),size,usage,mapped_at_creation:false});
        let dummy=buffer(RECORD_BYTES,wgpu::BufferUsages::STORAGE,"edge unused geometry source binding");
        let readback=buffer(owned_bytes,wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,"edge COMPLETE owned readback");
        let completion=buffer(completion_bytes,wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,"edge complete status readback");
        for (asset,(exponent,stage_parameters,mut stages)) in assets.into_iter().zip(metadata) {
            for (values,dispatch) in stage_parameters {
                let parameters=runtime.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label:Some("edge immutable per-stage parameters"),contents:bytemuck::bytes_of(&values),usage:wgpu::BufferUsages::UNIFORM});
                let output=buffer(u64::from(values.counts[3])*RECORD_BYTES,
                    wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST,"edge hierarchy output");
                let input=stages.last().map(|stage:&Stage|&stage.output).unwrap_or(&dummy);
                let bind=runtime.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label:Some("edge real geometry/per-stage buffers"),layout:&layout,entries:&[
                        wgpu::BindGroupEntry {binding:0,resource:asset.position_buffer.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:1,resource:asset.triangle_buffer.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:2,resource:parameters.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:3,resource:input.as_entire_binding()},
                        wgpu::BindGroupEntry {binding:4,resource:output.as_entire_binding()}]});
                stages.push(Stage {bind,_parameters:parameters,output,dispatch});
            }
            let result=stages.last().expect("at least geometry stage").output.clone();
            members.push(Member {asset,generations:asset.generations,exponent,stages,result});
        }
        let allocation_error=memory.pop().await;let validation_error=validation.pop().await;
        runtime.check_device()?;
        if let Some(error)=allocation_error.or(validation_error) {return Err(GpuMeshAssetError::Execution(error.to_string()).into());}
        Ok(Self {runtime,mode,members,geometry_pipeline,reduction_pipeline,_dummy:dummy,
            readback,completion,scratch_bytes,owned_bytes,completion_bytes})
    }
    /// Additional measurement allocations only. Callers must also charge all
    /// source assets, mirrors/incidence, pipeline preparation and retained outputs.
    pub fn scratch_bytes(&self) -> u64 { self.scratch_bytes }
    fn check(&self) -> TrialResult<()> {
        self.runtime.check_device()?;
        for (index, member) in self.members.iter().enumerate() {
            if member.asset.generations != member.generations { return Err(unsupported(index, "geometry generations changed")); }
        }
        Ok(())
    }
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let count = self.members.iter().map(|member| member.stages.len()).max().expect("nonempty group");
        for stage_index in 0..count {
            // Every hierarchy level is a REAL separate compute pass.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("edge trial bounded pairwise level"), timestamp_writes: None });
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
    pub async fn compute_owned(&mut self) -> TrialResult<Vec<EdgeOwnedMeasurement>> {
        self.check()?;
        let mut encoder = self.encoder();
        self.encode(&mut encoder);
        self.copies(&mut encoder);
        let submission = self.runtime.queue.submit([encoder.finish()]);
        self.read_owned(Some(submission)).await
    }
    pub fn compute_resident(&mut self) -> TrialResult<EdgeResidentMeasurements<'_, 'asset>> {
        self.check()?;
        let mut encoder = self.encoder();
        self.encode(&mut encoder);
        for (index, member) in self.members.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&member.result, 32, &self.completion, index as u64 * STATUS_BYTES, STATUS_BYTES);
        }
        let submission = self.runtime.queue.submit([encoder.finish()]);
        Ok(EdgeResidentMeasurements { group: self, submission: Some(submission), completed: false })
    }

    /// Fresh CPU world scalars -> same ordinary-f32 resident representation.
    /// All mode/value/range checks and scratch allocation finish before any write.
    /// This certifies transport only; external oracle certificates remain mandatory.
    pub fn upload_scalars_resident(&mut self,inputs:&[(Option<f64>,Option<f64>)])->TrialResult<EdgeResidentMeasurements<'_,'asset>> {
        self.check()?;
        if inputs.len()!=self.members.len() {return Err(unsupported(0,"CPU upload member count"));}
        let mut records=reserve(inputs.len(),"edge CPU scalar upload scratch")?;
        for (index,(input,member)) in inputs.iter().zip(&self.members).enumerate() {
            if input.0.is_some()!=(self.mode.bits()&1!=0) || input.1.is_some()!=(self.mode.bits()&2!=0) {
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
        Ok(EdgeResidentMeasurements {group:self,submission:Some(submission),completed:false})
    }
    async fn read_owned(&self, submission: Option<wgpu::SubmissionIndex>) -> TrialResult<Vec<EdgeOwnedMeasurement>> {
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

fn decode(record:WireRecord,exponent:i32,generations:GpuMeshGenerations,mode:EdgeMeasurementMode,member:usize)->TrialResult<EdgeOwnedMeasurement> {
    if record.status!=[0;4] {return Err(EdgeMeasurementTrialError::ShaderStatus {member,flags:record.status[0]|u32::from(record.status[1..].iter().any(|&v|v!=0))});}
    if record.values.iter().chain(&record.absolute).any(|x|!x.is_finite()) {return Err(EdgeMeasurementTrialError::ShaderStatus {member,flags:1});}
    let scaled=EdgeScaledMeasurementPair {area:record.values[0],signed_volume:record.values[1],coordinate_exponent:exponent};
    let area=f64::from(scaled.area)*2.0_f64.powi(2*exponent);
    let volume=f64::from(scaled.signed_volume)*2.0_f64.powi(3*exponent);
    if !area.is_finite() || !volume.is_finite() || area<0. {return Err(EdgeMeasurementTrialError::ShaderStatus {member,flags:1});}
    Ok(EdgeOwnedMeasurement {area:(mode.bits()&1!=0).then_some(area),signed_volume:(mode.bits()&2!=0).then_some(volume),scaled,generations})
}
pub struct EdgeResidentMeasurements<'plan, 'asset> {
    group: &'plan mut EdgeMeasurementTrialGroup<'asset>,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}
impl EdgeResidentMeasurements<'_, '_> {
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
            if *status != [0; 4] { return Err(EdgeMeasurementTrialError::ShaderStatus { member, flags: status[0] | u32::from(status[1..].iter().any(|&v| v != 0)) }); }
        }
        self.submission = None;
        self.completed = true;
        Ok(())
    }
    /// Downloads these exact resident results. It never redispatches for validation.
    pub async fn download(self) -> TrialResult<Vec<EdgeOwnedMeasurement>> {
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
mod tests {
    use super::*;
    use crate::primitives;
    use glam::DVec3;
    const MODES:[EdgeMeasurementMode;3]=[EdgeMeasurementMode::Area,EdgeMeasurementMode::SignedVolume,EdgeMeasurementMode::AreaAndVolume];
    fn actual_device()->GpuMeshDevice {
        let device=pollster::block_on(GpuMeshDevice::request()).expect("actual adapter REQUIRED");
        eprintln!("EDGE TRIAL actual adapter={:?}; backend={:?}; ordinary f32, no precision/performance acceptance implied",
            device.adapter_name(),device.runtime.device.adapter_info().backend);
        device
    }

    #[test]
    fn pure_wire_decode_and_real_hierarchy_shape() {
        assert_eq!(std::mem::size_of::<WireRecord>(),48);
        assert_eq!(std::mem::size_of::<Parameters>(),48);
        let record=WireRecord {values:[1.,-2.,0.,0.],absolute:[0.;4],status:[0;4]};
        for mode in MODES {
            let output=decode(record,60,GpuMeshGenerations::default(),mode,0).unwrap();
            assert_eq!(output.area,(mode.bits()&1!=0).then_some(2.0_f64.powi(120)));
            assert_eq!(output.signed_volume,(mode.bits()&2!=0).then_some(-2.*2.0_f64.powi(180)));
        }
        let mut bad=record; bad.status[0]=8;
        assert!(matches!(decode(bad,0,GpuMeshGenerations::default(),MODES[2],2),
            Err(EdgeMeasurementTrialError::ShaderStatus {member:2,flags:8})));
        bad=record; bad.values[0]=f32::NAN;
        assert!(decode(bad,0,GpuMeshGenerations::default(),MODES[0],0).is_err());
        // Counts match the actual host loop; every element is a distinct GPU stage.
        let counts=|mut n:u32| {let mut result=Vec::new(); loop {n=n.div_ceil(WG);result.push(n);if n==1 {break;}}result};
        assert_eq!(counts(128),[1]);
        assert_eq!(counts(129),[2,1]);
        assert_eq!(counts(16_385),[129,2,1]);
        assert_eq!(counts(2_654_208),[20_736,162,2,1]);
    }
    fn sum(values: impl Iterator<Item = f64>) -> f64 {
        let (mut total, mut correction) = (0.0_f64, 0.0_f64);
        for value in values { let next = total + value; correction += if total.abs() >= value.abs() { (total - next) + value } else { (value - next) + total }; total = next; }
        total + correction
    }
    // Independent f64 source-order oracles. Origin reference is mandatory for
    // open/non-manifold public algebraic volume QA; closed formal certificates
    // must ALSO retain the existing first-source-vertex oracle unchanged.
    fn oracle(mesh: &Mesh) -> (f64, f64, f64) {
        let mut lo = DVec3::splat(f64::INFINITY); let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for &point in mesh.vertices() { let p = DVec3::from_array(point.map(f64::from)); lo = lo.min(p); hi = hi.max(p); }
        let area = sum(mesh.triangles().iter().map(|&[a,b,c]| {
            let a = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
            let b = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
            let c = DVec3::from_array(mesh.vertices()[c as usize].map(f64::from));
            (b-a).cross(c-a).length() * 0.5
        }));
        let volume = sum(mesh.triangles().iter().map(|&[a,b,c]| {
            let a = DVec3::from_array(mesh.vertices()[a as usize].map(f64::from));
            let b = DVec3::from_array(mesh.vertices()[b as usize].map(f64::from));
            let c = DVec3::from_array(mesh.vertices()[c as usize].map(f64::from));
            a.dot(b.cross(c)) / 6.0
        }));
        (area, volume, (hi-lo).length())
    }
    fn check(mesh: &Mesh, output: EdgeOwnedMeasurement) {
        let (area, volume, diagonal) = oracle(mesh);
        if let Some(value) = output.area { assert!((value-area).abs() <= ABSOLUTE_FACTOR * diagonal.powi(2) + RELATIVE_FACTOR * area.abs()); }
        if let Some(value) = output.signed_volume { assert!((value-volume).abs() <= ABSOLUTE_FACTOR * diagonal.powi(3) + RELATIVE_FACTOR * volume.abs()); }
        // Robust baseline remains unchanged; these comparisons are not f32 baselines.
        let robust = crate::area_and_volume(mesh);
        assert!((robust.0-area).abs() <= ABSOLUTE_FACTOR * diagonal.powi(2) + RELATIVE_FACTOR * area.abs());
        assert!((robust.1-volume).abs() <= ABSOLUTE_FACTOR * diagonal.powi(3) + RELATIVE_FACTOR * volume.abs());
    }
    fn affine(mesh: &Mesh, scale: [f32;3], translation: [f32;3], reverse: bool) -> Mesh {
        Mesh::new(mesh.vertices().iter().map(|p| std::array::from_fn(|axis| p[axis]*scale[axis]+translation[axis])).collect(),
            mesh.triangles().iter().map(|&[a,b,c]| if reverse { [a,c,b] } else { [a,b,c] }).collect()).unwrap()
    }
    fn fixture(name: &str) -> Mesh {
        let cube = primitives::cube(2.0).unwrap();
        match name {
            "closed" => cube,
            "reversed" => affine(&cube, [1.;3], [0.;3], true),
            "translated" => affine(&cube, [1.;3], [4.,2.,1.], false),
            "tiny" => affine(&cube, [2.0_f32.powi(-60);3], [0.;3], false),
            "huge" => affine(&cube, [2.0_f32.powi(60);3], [0.;3], false),
            "thin" => affine(&cube, [1.,1.,2.0_f32.powi(-16)], [0.;3], false),
            "open" => Mesh::new(vec![[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]], vec![[0,1,2]]).unwrap(),
            "nonmanifold" => Mesh::new(vec![[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,-1.,0.]], vec![[0,1,2],[1,0,3],[0,1,3]]).unwrap(),
            "degenerate" => Mesh::new(vec![[0.;3],[1.,0.,0.],[2.,0.,0.]], vec![[0,1,2],[0,0,1]]).unwrap(),
            "sphere" => primitives::deformed_sphere(1.0,32,16).unwrap(),
            "cancelling" => { let mut triangles = cube.triangles().to_vec(); triangles.extend(cube.triangles().iter().map(|&[a,b,c]|[a,c,b])); Mesh::new(cube.vertices().to_vec(), triangles).unwrap() },
            _ => unreachable!(),
        }
    }
    #[test]
    fn pure_open_origin_volume_differs_from_recentered_volume() {
        let mesh = fixture("open");
        assert!((oracle(&mesh).1 - 1.0/6.0).abs() < 1e-15);
        // Recentring this SINGLE triangle at its first vertex would wrongly return zero.
        let translated = affine(&mesh, [1.;3], [4.,2.,1.], false);
        assert_ne!(oracle(&mesh).1, oracle(&translated).1);
    }

    fn exercise(device:&GpuMeshDevice,meshes:&[Mesh],mode:EdgeMeasurementMode,three_stages:bool) {
        let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
        let mut plan=pollster::block_on(EdgeMeasurementTrialGroup::prepare(assets.iter().collect(),mode))
            .expect("required healthy fixtures must prepare: no fallback/omission");
        if three_stages {assert!(plan.stage_count(0).unwrap()>=3);}
        let charged=plan.scratch_bytes();
        let owned=pollster::block_on(plan.compute_owned()).expect("required quality gate cannot count refusal as pass");
        assert_eq!(owned.len(),meshes.len());
        for (mesh,&out) in meshes.iter().zip(&owned) {check(mesh,out);}
        let cpu:Vec<_>=meshes.iter().map(|mesh| {let (a,v)=crate::area_and_volume(mesh);
            ((mode.bits()&1!=0).then_some(a),(mode.bits()&2!=0).then_some(v))}).collect();
        let mut upload=plan.upload_scalars_resident(&cpu).unwrap();
        pollster::block_on(upload.wait_retain()).unwrap();
        let uploaded=pollster::block_on(upload.download()).unwrap();
        for (mesh,&out) in meshes.iter().zip(&uploaded) {check(mesh,out);}
        // Existing scalar throughput baselines are retained when they satisfy
        // the UNCHANGED independent oracle. Invalid fast CPU values are not wins.
        if mode!=EdgeMeasurementMode::AreaAndVolume {
            let fast:Vec<_>=meshes.iter().map(|mesh|match mode {
                EdgeMeasurementMode::Area=>(Some(crate::surface_area_f32(mesh)),None),
                EdgeMeasurementMode::SignedVolume=>(None,Some(crate::signed_volume_f32(mesh))),
                EdgeMeasurementMode::AreaAndVolume=>unreachable!(),
            }).collect();
            let eligible=meshes.iter().zip(&fast).all(|(mesh,input)| {
                let (a,v,d)=oracle(mesh);
                input.0.is_none_or(|x|x.is_finite() && (x-a).abs()<=ABSOLUTE_FACTOR*d.powi(2)+RELATIVE_FACTOR*a.abs())
                    && input.1.is_none_or(|x|x.is_finite() && (x-v).abs()<=ABSOLUTE_FACTOR*d.powi(3)+RELATIVE_FACTOR*v.abs())
            });
            if eligible {
                let mut upload=plan.upload_scalars_resident(&fast).unwrap();
                pollster::block_on(upload.wait_retain()).unwrap();
                for (mesh,&out) in meshes.iter().zip(&pollster::block_on(upload.download()).unwrap()) {check(mesh,out);}
            }
        }
        // Fresh compute replaces CPU uploads; owned outputs are independent values.
        for _ in 0..2 {
            let mut resident=plan.compute_resident().unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            for (i,asset) in assets.iter().enumerate() {
                assert_eq!(resident.buffer(i).unwrap().2,asset.generations());
            }
            let actual=pollster::block_on(resident.download()).unwrap();
            assert_eq!(actual.len(),meshes.len());
            for ((mesh,&out),&prior) in meshes.iter().zip(&actual).zip(&owned) {
                check(mesh,out);
                assert_eq!(out.area.map(f64::to_bits),prior.area.map(f64::to_bits));
                assert_eq!(out.signed_volume.map(f64::to_bits),prior.signed_volume.map(f64::to_bits));
            }
            assert_eq!(plan.scratch_bytes(),charged);
        }
        let fresh=pollster::block_on(plan.compute_owned()).unwrap();
        for ((mesh,&out),&prior) in meshes.iter().zip(&fresh).zip(&owned) {
            check(mesh,out);assert_eq!(out.area,prior.area);assert_eq!(out.signed_volume,prior.signed_volume);
        }
    }
    #[test]
    #[ignore="MANDATORY real GPU quality: all modes, healthy/negative/open/nonmanifold/degenerate, one/ten, serialize"]
    fn real_gpu_modes_one_ten_owned_resident_upload_reuse() {
        let device=actual_device();
        let names=["closed","reversed","translated","tiny","huge","thin","open","nonmanifold","degenerate","sphere"];
        let meshes:Vec<_>=names.iter().map(|name|fixture(name)).collect();
        for mode in MODES {
            for mesh in &meshes {exercise(&device,std::slice::from_ref(mesh),mode,false);}
            exercise(&device,&meshes,mode,false);
        }
    }
    #[test]
    #[ignore="MANDATORY real GPU cyclic rotation + reversed winding + translated open semantics; serialize"]
    fn real_gpu_cyclic_winding_origin_contract() {
        let device=actual_device();
        for source in [fixture("closed"),fixture("open"),fixture("nonmanifold"),
            affine(&fixture("open"),[1.;3],[4.,2.,1.],false)] {
            for reverse in [false,true] {
                let meshes:Vec<_>=(0..3).map(|rotation|Mesh::new(source.vertices().to_vec(),
                    source.triangles().iter().map(|&f| {
                        let [a,b,c]=[f[rotation],f[(rotation+1)%3],f[(rotation+2)%3]];
                        if reverse {[a,c,b]} else {[a,b,c]}
                    }).collect()).unwrap()).collect();
                for mode in MODES {exercise(&device,&meshes,mode,false);}
            }
        }
    }
    fn required_fixture(name:&str)->Mesh {
        match name {
            "Small"=>primitives::deformed_sphere(1.0,32,16).unwrap(),
            "Medium"=>primitives::deformed_sphere(1.0,160,96).unwrap(),
            "Huge"=>primitives::deformed_sphere(1.0,512,512).unwrap(),
            "Giant"=>primitives::deformed_sphere(1.0,1152,1152).unwrap(),
            "Lion"=>{
                use crate::mesh_io::{import_mesh,MeshFileFormat,MeshImportOptions};
                let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../benchmarks/fixtures/custom-lion-static/input.obj");
                let bytes=std::fs::read(path).expect("original pinned Lion REQUIRED; do not substitute/repair");
                let mut options=MeshImportOptions::default();
                options.limits.max_working_bytes=usize::try_from(8_u64*1024*1024*1024).unwrap_or(usize::MAX);
                let mesh=import_mesh(&bytes,Some(MeshFileFormat::Obj),options).unwrap().mesh;
                assert_eq!(mesh.vertices().len(),176_331);assert_eq!(mesh.triangles().len(),300_000);
                mesh
            },
            _=>panic!("PHOTON_EDGE_QA_FIXTURE must be Small, Medium, Huge, Giant, or Lion"),
        }
    }
    #[test]
    fn pure_all_four_required_procedural_fixture_shapes() {
        // Not numerical GPU acceptance. Real numerical checks below remain mandatory.
        for name in ["Small","Medium","Huge","Giant"] {
            let mesh=required_fixture(name);
            assert!(!mesh.vertices().is_empty() && !mesh.triangles().is_empty());
            if name!="Small" {assert!(mesh.triangles().len()>16_384);}
        }
    }
    #[test]
    #[ignore="MANDATORY EACH of Small/Medium/Huge/Giant/Lion via PHOTON_EDGE_QA_FIXTURE; no missing-env skip, serialize"]
    fn real_gpu_required_five_case_oracle_one_ten() {
        let name=std::env::var("PHOTON_EDGE_QA_FIXTURE").expect("run independently for ALL five required fixtures");
        let source=required_fixture(&name);
        let meshes:Vec<_>=(0..10).map(|i|affine(&source,[1.+i as f32*0.03125;3],[0.;3],i%2==1)).collect();
        let device=actual_device();
        for mode in MODES {
            exercise(&device,&meshes[..1],mode,name!="Small");
            exercise(&device,&meshes,mode,name!="Small");
        }
    }
    #[test]
    #[ignore="MANDATORY explicit translated/thin/cancelling/FTZ refusals + late-member cleanup; real GPU, serialize"]
    fn real_gpu_refusal_and_complete_mapper_recovery() {
        let device=actual_device();
        let subnormal=affine(&fixture("closed"),[1.,1.,2.0_f32.powi(-140)],[0.;3],false);
        let asset=device.prepare_mesh(&subnormal).unwrap();
        assert!(matches!(pollster::block_on(EdgeMeasurementTrialGroup::prepare(vec![&asset],MODES[2])),
            Err(EdgeMeasurementTrialError::Unsupported {..})));
        for mesh in [affine(&fixture("closed"),[1.;3],[4096.;3],false),
            affine(&fixture("thin"),[1.;3],[4096.,4096.,0.],false),fixture("cancelling")] {
            let asset=device.prepare_mesh(&mesh).unwrap();
            for mode in [MODES[1],MODES[2]] {
                let mut plan=pollster::block_on(EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
                assert!(matches!(pollster::block_on(plan.compute_owned()),
                    Err(EdgeMeasurementTrialError::ShaderStatus {flags,..}) if flags&(4|8)!=0),
                    "unsupported ill-conditioning must not become a GPU win");
            }
            // A volume-only refusal must not silently conflate/disable area-only.
            exercise(&device,std::slice::from_ref(&mesh),MODES[0],false);
        }
        let meshes:Vec<_>=(0..3).map(|i|affine(&fixture("closed"),[1.+i as f32*0.25;3],[0.;3],false)).collect();
        let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
        let mut plan=pollster::block_on(EdgeMeasurementTrialGroup::prepare(assets.iter().collect(),MODES[2])).unwrap();
        let prior=pollster::block_on(plan.compute_owned()).unwrap();
        plan.runtime.queue.write_buffer(&plan.members[2].result,0,bytemuck::bytes_of(&f32::NAN));
        let mut encoder=plan.encoder();plan.copies(&mut encoder);
        let ticket=plan.runtime.queue.submit([encoder.finish()]);
        assert!(matches!(pollster::block_on(plan.read_owned(Some(ticket))),
            Err(EdgeMeasurementTrialError::ShaderStatus {member:2,..})));
        let recovered=pollster::block_on(plan.compute_owned()).unwrap();
        for ((mesh,&out),&old) in meshes.iter().zip(&recovered).zip(&prior) {
            check(mesh,out);assert_eq!(out.area,old.area);assert_eq!(out.signed_volume,old.signed_volume);
        }
    }
    #[cfg(not(target_arch="wasm32"))]
    #[test]
    #[ignore="MANDATORY pending map cancellation/reuse; real GPU, no native/browser equivalence claim"]
    fn real_gpu_pending_map_cleanup() {
        use std::future::Future;
        use std::task::{Context,Poll,Waker};
        let device=actual_device();
        let mesh=fixture("closed");let asset=device.prepare_mesh(&mesh).unwrap();
        let mut plan=pollster::block_on(EdgeMeasurementTrialGroup::prepare(vec![&asset],MODES[2])).unwrap();
        pollster::block_on(plan.compute_owned()).unwrap();
        let mut encoder=plan.encoder();plan.copies(&mut encoder);
        let ticket=plan.runtime.queue.submit([encoder.finish()]);
        plan.runtime.device.poll(wgpu::PollType::Wait {submission_index:Some(ticket),timeout:None}).unwrap();
        let mut pending=Box::pin(plan.read_owned(None));
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(pending.as_mut().poll(&mut context),Poll::Pending));drop(pending);
        check(&mesh,pollster::block_on(plan.compute_owned()).unwrap()[0]);
        let mut resident=plan.compute_resident().unwrap();
        let mut pending=Box::pin(resident.wait_retain());
        // Native synchronous poll MAY immediately finish. Only the controlled
        // read_owned(None) above certifies a pending-map cancellation in this test.
        let _first_poll=pending.as_mut().poll(&mut context);drop(pending);
        pollster::block_on(resident.wait_retain()).unwrap();
        check(&mesh,pollster::block_on(resident.download()).unwrap()[0]);
    }
}
