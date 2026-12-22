//! SOURCE-ONLY native live-array EXTRA QA. Child of measurement_live_array_trial::tests.
//! Three ignored jobs; serialize every run. Root owns compilation and actual GPU QA.
use super::*;
use wgpu::util::DeviceExt;
#[path="gpu_measurement_normalize_record_tests.rs"]
mod records;

#[derive(Clone, Copy)]
struct ArrayExtraOracle {
    area:f64, volume:f64, diagonal:f64, closed_volume:Option<f64>,
}
fn array_extra_oracle(mesh:&Mesh,closed:bool)->ArrayExtraOracle {
    // Oracle preparation is UNTIMED validation work, never a supplied GPU answer.
    let(area,volume,diagonal)=oracle(mesh);
    let robust=crate::area_and_volume(mesh);
    assert!((robust.0-area).abs()<=ABSOLUTE_FACTOR*diagonal.powi(2)+RELATIVE_FACTOR*area.abs());
    assert!((robust.1-volume).abs()<=ABSOLUTE_FACTOR*diagonal.powi(3)+RELATIVE_FACTOR*volume.abs());
    ArrayExtraOracle {area,volume,diagonal,closed_volume:closed.then(||closed_reference(mesh))}
}
fn array_extra_check(reference:ArrayExtraOracle,out:LiveArrayOwnedMeasurement) {
    if let Some(value)=out.area {
        assert!((value-reference.area).abs()<=ABSOLUTE_FACTOR*reference.diagonal.powi(2)+RELATIVE_FACTOR*reference.area.abs());
    }
    if let Some(value)=out.signed_volume {
        assert!((value-reference.volume).abs()<=ABSOLUTE_FACTOR*reference.diagonal.powi(3)+RELATIVE_FACTOR*reference.volume.abs());
        if let Some(closed)=reference.closed_volume {
            assert!((value-closed).abs()<=ABSOLUTE_FACTOR*reference.diagonal.powi(3)+RELATIVE_FACTOR*closed.abs());
        }
    }
}
struct ArrayExtraRaw {
    bytes:Vec<[u8;48]>,status:Option<(usize,u32)>,
    exponents:Vec<i32>,generations:Vec<GpuMeshGenerations>,
}
fn array_extra_capture(
    device:&GpuMeshDevice,edge:&mut control::EdgeMeasurementTrialGroup<'_>,
    native:&mut LiveArrayMeasurementTrialGroup<'_>,count:usize,native_first:bool,
)->ArrayExtraRaw {
    let(mut a,mut b)=if native_first {
        let b=native.compute_resident().unwrap();let a=edge.compute_resident().unwrap();(a,b)
    } else {(edge.compute_resident().unwrap(),native.compute_resident().unwrap())};
    let old_status=refusal(pollster::block_on(a.wait_retain()));
    let status=refusal(pollster::block_on(b.wait_retain()));
    assert_eq!(old_status,status,"EXTRA first bad member and ALL refusal bits");
    let mut old_buffers=Vec::new();let mut new_buffers=Vec::new();
    let mut exponents=Vec::new();let mut generations=Vec::new();
    for member in 0..count {
        let(old,old_exp,old_gen)=a.buffer(member).unwrap();
        let(new,exp,generation)=b.buffer(member).unwrap();
        assert_eq!(old.size(),48);assert_eq!(new.size(),48);
        assert_eq!(old_exp,exp);assert_eq!(old_gen,generation);assert_ne!(old,new);
        for prior in &old_buffers {assert_ne!(old,prior);}
        for prior in &new_buffers {assert_ne!(new,prior);}
        old_buffers.push(old.clone());new_buffers.push(new.clone());
        exponents.push(exp);generations.push(generation);
    }
    let old=pollster::block_on(raw_buffers(&device.runtime,&old_buffers)).unwrap();
    let bytes=pollster::block_on(raw_buffers(&device.runtime,&new_buffers)).unwrap();
    assert_eq!(old.len(),count);assert_eq!(bytes.len(),count);
    for member in 0..count {assert_eq!(old[member],bytes[member],"EXTRA entire48 including reserved words, member{member}");}
    ArrayExtraRaw {bytes,status,exponents,generations}
}
fn array_extra_check_all(raw:&ArrayExtraRaw,mode:LiveArrayMeasurementMode,references:&[ArrayExtraOracle]) {
    assert_eq!(raw.status,None,"healthy EXTRA geometry cannot pass by numerical refusal");
    assert_eq!(raw.bytes.len(),references.len());
    for (member,&reference) in references.iter().enumerate() {
        let record=bytemuck::pod_read_unaligned::<WireRecord>(&raw.bytes[member]);
        array_extra_check(reference,decode(record,raw.exponents[member],raw.generations[member],mode,member).unwrap());
    }
}
fn array_extra_accounting(plan:&LiveArrayMeasurementTrialGroup<'_>) {
    let count=plan.members.len();
    let width=if plan.mode==LiveArrayMeasurementMode::AreaAndVolume {48u64}else{16u64};
    let mut original_output_bytes=0u64;let mut original_stage_count=0usize;let mut normalized_bytes=0u64;
    let mut output_ids=Vec::new();
    for member in &plan.members {
        let mut input=member.asset.triangle_count() as u64;
        for stage in &member.stages {
            let output=input.div_ceil(128);
            let expected=if output==1 {48}else{output*width};
            assert_eq!(stage.output.size(),expected);
            assert_eq!(stage._parameters.size(),48);
            assert!(stage._parameters.usage().contains(wgpu::BufferUsages::UNIFORM));
            for earlier in &output_ids {assert_ne!(&stage.output,earlier);}
            output_ids.push(stage.output.clone());
            original_output_bytes+=expected;original_stage_count+=1;input=output;
        }
        assert_eq!(input,1);
        assert_eq!(member.result.size(),48);
        assert_eq!(&member.result,&member.stages.last().unwrap().output);
        let size=member.normalized_positions.size();
        assert_eq!(size,member.asset.position_buffer().size());
        assert_eq!(size,16*member.asset.vertex_count() as u64);
        assert!(member.normalized_positions.usage().contains(wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC));
        assert_ne!(&member.normalized_positions,member.asset.position_buffer());
        assert_ne!(&member.normalized_positions,member.asset.triangle_buffer());
        assert_ne!(&member.normalized_positions,&plan.readback);assert_ne!(&member.normalized_positions,&plan.completion);
        for output in &output_ids {assert_ne!(&member.normalized_positions,output);}
        for prior in plan.members.iter().take_while(|m|m.asset.position_buffer()!=member.asset.position_buffer()) {
            assert_ne!(&member.normalized_positions,&prior.normalized_positions);
        }
        let n=(size/16).div_ceil(128) as u32;
        let x=n.min(plan.runtime.limits.max_compute_workgroups_per_dimension);
        assert_eq!(member.normalize_dispatch,(x,n.div_ceil(x)));
        assert!(u64::from(x)*u64::from(n.div_ceil(x))*128<=u64::from(u32::MAX));
        normalized_bytes+=size;
    }
    assert_eq!(plan.readback.size(),48*count as u64);
    assert_eq!(plan.completion.size(),16*count as u64);
    assert_eq!(plan._dummy.size(),width);
    let exact=48*count as u64+16*count as u64+width+original_output_bytes+48*original_stage_count as u64+normalized_bytes;
    assert_eq!(plan.scratch_bytes(),exact);
    let report=plan.resource_accounting();
    assert_eq!(report.additional_gpu_buffer_bytes,exact);
    assert_eq!(report.normalization_gpu_bytes,normalized_bytes);
    assert_eq!(report.normalizer_dispatches_per_compute,count);
    assert_eq!(report.actual_dispatches_per_compute,count+original_stage_count);
    assert_eq!(plan.actual_dispatch_count(),count+original_stage_count);
    assert_eq!(report.normalizer_storage_bindings,2);assert_eq!(report.normalizer_uniform_bindings,1);
    assert_eq!(report.geometry_storage_bindings,4);assert_eq!(report.geometry_uniform_bindings,1);
    assert_eq!(report.normalizer_bind_groups,count);
    assert_eq!(report.normalizer_logical_binding_descriptors,3*count);
    assert_eq!(report.normalizer_extra_uniform_gpu_bytes,0);
    assert!(report.retained_rust_object_payload_bytes>0);
    assert_eq!(report.opaque_runtime_and_descriptor_bytes,None);
    assert_eq!(report.unmeasured_prepare_peak_bytes,None);
}
fn array_extra_repeated_face(cube:&Mesh,count:usize)->Mesh {
    // Eight source vertices, ONE repeated oriented face; no huge vertex allocation.
    // This is an open/duplicate soup: origin volume is mandatory; never recenter it.
    Mesh::new(cube.vertices().to_vec(),vec![cube.triangles()[0];count]).unwrap()
}

#[test]
#[ignore="MANDATORY actual native GPU: mixed1/2/3/4 depths in4 rotations, all modes FULL48 and exact batch accounting; serialize"]
fn real_gpu_live_array_extra_mixed_four_depth_rotations_and_accounting() {
    let device=actual_device();
    assert_eq!(device.runtime.device.features(),wgpu::Features::empty());
    let cube=fixture("closed");
    let meshes=vec![cube.clone(),array_extra_repeated_face(&cube,129),
        array_extra_repeated_face(&cube,16_385),array_extra_repeated_face(&cube,2_097_153)];
    let references:Vec<_>=meshes.iter().enumerate().map(|(i,m)|array_extra_oracle(m,i==0)).collect();
    let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect(); // ONCE
    assert!(meshes.iter().all(|m|m.vertex_count()==8));
    for rotation in 0..4 {
        let order:Vec<_>=(0..4).map(|i|(rotation+i)%4).collect();
        let ordered_assets:Vec<_>=order.iter().map(|&i|&assets[i]).collect();
        let ordered_references:Vec<_>=order.iter().map(|&i|references[i]).collect();
        for mode in MODES {
            let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(ordered_assets.clone(),mode)).unwrap();
            let mut native=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(ordered_assets.clone(),mode)).unwrap();
            assert_eq!(native.actual_dispatch_count(),14);
            for (member,&source) in order.iter().enumerate() {assert_eq!(native.stage_count(member).unwrap(),source+1);}
            array_extra_accounting(&native);
            let charge=native.resource_accounting();
            assert_eq!(charge.normalization_gpu_bytes,512);
            assert_eq!(charge.normalizer_extra_uniform_gpu_bytes,0);
            assert_eq!(native.scratch_bytes(),if mode==LiveArrayMeasurementMode::AreaAndVolume {800_640}else{267_840});
            for native_first in [false,true] {
                let raw=array_extra_capture(&device,&mut edge,&mut native,4,native_first);
                array_extra_check_all(&raw,mode,&ordered_references);
            }
        }
    }
}

/// Audits a COPY_SRC helper buffer as bytes. Original rich geometry buffers do
/// NOT have COPY_SRC, so producer verification uses GPU audit output instead.
async fn array_extra_bytes(device:&GpuMeshDevice,source:&wgpu::Buffer)->TrialResult<Vec<u8>> {
    assert!(source.usage().contains(wgpu::BufferUsages::COPY_SRC));
    let size=source.size();assert!(size>0&&size<=4096);
    let staging=device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label:Some("array EXTRA exact GPU audit staging"),size,
        usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false,
    });
    let mut encoder=device.raw_device().create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("array EXTRA audit copy")});
    encoder.copy_buffer_to_buffer(source,0,&staging,0,size);
    let ticket=device.raw_queue().submit([encoder.finish()]);
    let _unmap=Unmap(&staging);let slice=staging.slice(..);
    let(sender,receiver)=oneshot::channel();
    slice.map_async(wgpu::MapMode::Read,move|r|{let _=sender.send(r);});
    finish(&device.runtime,Some(ticket),receiver).await?;
    let mapped=slice.get_mapped_range().map_err(|e|GpuMeshAssetError::Execution(e.to_string()))?;
    let bytes=mapped.to_vec();drop(mapped);Ok(bytes)
}
const ARRAY_EXTRA_PRODUCER:&str=r#"
struct Edit { values:vec4<u32> } // word offset, exact new bits, reserved, reserved
@group(0) @binding(0) var<uniform> edit:Edit;
@group(0) @binding(1) var<storage,read_write> actual_source:array<u32>;
@group(0) @binding(2) var<storage,read_write> audit:array<u32>;
@compute @workgroup_size(1) fn write_source_word() {
    actual_source[edit.values.x]=edit.values.y;
    audit[0]=actual_source[edit.values.x];
    audit[1]=edit.values.x;
}
"#;
fn array_extra_producer(device:&GpuMeshDevice)->wgpu::ComputePipeline {
    let shader=device.raw_device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label:Some("array EXTRA genuine source compute producer"),source:wgpu::ShaderSource::Wgsl(ARRAY_EXTRA_PRODUCER.into()),
    });
    device.raw_device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:Some("array EXTRA genuine source compute producer"),layout:None,module:&shader,
        entry_point:Some("write_source_word"),compilation_options:Default::default(),cache:None,
    })
}
fn array_extra_gpu_write(device:&GpuMeshDevice,pipeline:&wgpu::ComputePipeline,target:&wgpu::Buffer,word:u32,bits:u32) {
    assert!(target.usage().contains(wgpu::BufferUsages::STORAGE));
    assert!(u64::from(word)*4+4<=target.size());
    let params=device.raw_device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:Some("array EXTRA producer parameters, NOT geometry upload"),
        contents:bytemuck::cast_slice(&[word,bits,0u32,0u32]),usage:wgpu::BufferUsages::UNIFORM,
    });
    let audit=device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label:Some("array EXTRA compute audit output"),size:8,
        usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
    });
    let bind=device.raw_device().create_bind_group(&wgpu::BindGroupDescriptor {
        label:Some("array EXTRA actual source producer binding"),layout:&pipeline.get_bind_group_layout(0),
        entries:&[
            wgpu::BindGroupEntry{binding:0,resource:params.as_entire_binding()},
            wgpu::BindGroupEntry{binding:1,resource:target.as_entire_binding()},
            wgpu::BindGroupEntry{binding:2,resource:audit.as_entire_binding()},
        ],
    });
    let mut encoder=device.raw_device().create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("array EXTRA genuine GPU source edit")});
    {
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("array EXTRA genuine GPU source edit"),timestamp_writes:None});
        pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(1,1,1);
    }
    device.raw_queue().submit([encoder.finish()]);
    let observed=pollster::block_on(array_extra_bytes(device,&audit)).unwrap();
    assert_eq!(observed.len(),8);
    assert_eq!(u32::from_ne_bytes(observed[0..4].try_into().unwrap()),bits);
    assert_eq!(u32::from_ne_bytes(observed[4..8].try_into().unwrap()),word);
}
fn array_extra_distinct_meshes()->Vec<Mesh> {
    let cube=fixture("closed");
    (0..10).map(|i|affine(&cube,[1.+i as f32*0.03125;3],[0.;3],i%2==1)).collect()
}
fn array_extra_mirrors_unchanged(assets:&[GpuMeshAsset],meshes:&[Mesh],generations:&[GpuMeshGenerations]) {
    for (i,asset) in assets.iter().enumerate() {
        assert_eq!(asset.generations(),generations[i]);
        assert_eq!(bytemuck::cast_slice::<[f32;3],u8>(asset.positions()),bytemuck::cast_slice::<[f32;3],u8>(meshes[i].vertices()));
        assert_eq!(asset.triangles(),meshes[i].triangles());
    }
}

#[test]
#[ignore="MANDATORY actual native GPU: ten distinct live sources, GPU first/interior/last coordinate+invalid final corner edits AFTER prepare, ALL48/status/oracle/recovery; serialize"]
fn real_gpu_live_array_extra_ten_gpu_producers_and_first_bad_member() {
    let device=actual_device();let producer=array_extra_producer(&device);
    let meshes=array_extra_distinct_meshes();
    let references:Vec<_>=meshes.iter().map(|m|array_extra_oracle(m,true)).collect();
    let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
    let generations:Vec<_>=assets.iter().map(|a|a.generations()).collect();
    for i in 0..10 {for j in 0..i {
        assert_ne!(assets[i].position_buffer(),assets[j].position_buffer());
        assert_ne!(assets[i].triangle_buffer(),assets[j].triangle_buffer());
    }}
    // Cache exact known-producer f64 references BEFORE any measurement capture.
    let changed_references:Vec<_>=[0usize,5,9].into_iter().map(|selected| {
        let mut vertices=meshes[selected].vertices().to_vec();
        vertices[0][0]=f32::from_bits(vertices[0][0].to_bits()^0x80000000);
        array_extra_oracle(&Mesh::new(vertices,meshes[selected].triangles().to_vec()).unwrap(),true)
    }).collect();
    for mode in MODES {
        let borrowed:Vec<_>=assets.iter().collect();
        let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(borrowed.clone(),mode)).unwrap();
        let mut native=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(borrowed,mode)).unwrap();
        array_extra_accounting(&native);
        let prior=array_extra_capture(&device,&mut edge,&mut native,10,false);
        array_extra_check_all(&prior,mode,&references);
        for (edit_index,selected) in [0usize,5,9].into_iter().enumerate() {
            let original_x=meshes[selected].vertices()[0][0].to_bits();
            // Original padded vec4 stride4: first vertex x is source word0.
            array_extra_gpu_write(&device,&producer,assets[selected].position_buffer(),0,original_x^0x80000000);
            array_extra_mirrors_unchanged(&assets,&meshes,&generations);
            let mut edited_refs=references.clone();edited_refs[selected]=changed_references[edit_index];
            let changed=array_extra_capture(&device,&mut edge,&mut native,10,false);
            array_extra_check_all(&changed,mode,&edited_refs);
            assert_ne!(changed.bytes[selected],prior.bytes[selected],"selected actual GPU coordinate must affect every requested mode");
            for member in 0..10 {if member!=selected {assert_eq!(changed.bytes[member],prior.bytes[member]);}}
            let second_order=array_extra_capture(&device,&mut edge,&mut native,10,true);
            assert_eq!(second_order.bytes,changed.bytes);array_extra_check_all(&second_order,mode,&edited_refs);
            let last=meshes[selected].triangle_count()-1;
            let final_word=(last as u32)*4+2;
            let original_corner=meshes[selected].triangles()[last][2];
            for bad in [meshes[selected].vertex_count() as u32,u32::MAX] {
                array_extra_gpu_write(&device,&producer,assets[selected].triangle_buffer(),final_word,bad);
                array_extra_mirrors_unchanged(&assets,&meshes,&generations);
                for native_first in [false,true] {
                    let failed=array_extra_capture(&device,&mut edge,&mut native,10,native_first);
                    let(member,flags)=failed.status.expect("actual GPU invalid corner MUST refuse");
                    assert_eq!(member,selected);assert_ne!(flags&2,0);
                    for other in 0..10 {if other!=selected {assert_eq!(failed.bytes[other],prior.bytes[other]);}}
                }
                array_extra_gpu_write(&device,&producer,assets[selected].triangle_buffer(),final_word,original_corner);
                for native_first in [false,true] {
                    let recovered=array_extra_capture(&device,&mut edge,&mut native,10,native_first);
                    assert_eq!(recovered.bytes,changed.bytes);
                    array_extra_check_all(&recovered,mode,&edited_refs);
                }
            }
            array_extra_gpu_write(&device,&producer,assets[selected].position_buffer(),0,original_x);
            array_extra_mirrors_unchanged(&assets,&meshes,&generations);
            for native_first in [false,true] {
                let recovered=array_extra_capture(&device,&mut edge,&mut native,10,native_first);
                assert_eq!(recovered.bytes,prior.bytes);array_extra_check_all(&recovered,mode,&references);
            }
        }
    }
}

#[test]
#[ignore="MANDATORY actual GPU: default empty-feature device, no native extension, count1/count10, all modes and resource accounting"]
fn real_gpu_normalize_extra_default_feature_limits() {
    assert!(std::env::var_os("PHOTON_NATIVE_ARRAY_DEVICE").is_none());
    let native_device=actual_device();
    assert_eq!(native_device.runtime.device.features(),wgpu::Features::empty());
    assert!(native_device.runtime.limits.max_storage_buffers_per_shader_stage>=4);
    assert!(native_device.runtime.limits.max_uniform_buffers_per_shader_stage>=1);
    assert!(native_device.runtime.limits.max_bindings_per_bind_group>=5);
    assert!(native_device.runtime.limits.max_compute_workgroups_per_dimension>=10);
    let meshes=array_extra_distinct_meshes();
    let refs:Vec<_>=meshes.iter().map(|m|array_extra_oracle(m,true)).collect();
    let assets:Vec<_>=meshes.iter().map(|m|native_device.prepare_mesh(m).unwrap()).collect();
    for count in [1usize,10] {for mode in MODES {
        let borrowed:Vec<_>=assets[..count].iter().collect();
        let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(borrowed.clone(),mode)).unwrap();
        let mut native=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(borrowed,mode)).unwrap();
        assert_eq!(native.actual_dispatch_count(),2*count);
        array_extra_accounting(&native);
        assert_eq!(native.resource_accounting().normalization_gpu_bytes,128*count as u64);
        for native_first in [false,true] {
            let raw=array_extra_capture(&native_device,&mut edge,&mut native,count,native_first);
            array_extra_check_all(&raw,mode,&refs[..count]);
        }
    }}
}
