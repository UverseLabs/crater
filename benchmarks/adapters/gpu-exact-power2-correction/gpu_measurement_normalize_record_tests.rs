//! Additional actual-GPU record/coherence qualification, no timing claims.
use super::*;

const NORMALIZE_RECORD_AUDIT:&str=r#"
struct NormalizedPosition {xyz_bits:vec3<u32>,flags:u32}
@group(0) @binding(0) var<storage,read> expected:array<NormalizedPosition>;
@group(0) @binding(1) var<storage,read> actual:array<NormalizedPosition>;
@group(0) @binding(2) var<storage,read_write> audit:array<atomic<u32>>;
@compute @workgroup_size(128)
fn compare_all_vertices(@builtin(local_invocation_index) lane:u32,
    @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let index=(group.x+group.y*groups.x)*128u+lane;
    if (index>=arrayLength(&expected)) {return;}
    if (index>=arrayLength(&actual)) {atomicAdd(&audit[3],1u);return;}
    if (any(expected[index].xyz_bits!=actual[index].xyz_bits)) {atomicAdd(&audit[0],1u);}
    if (expected[index].flags!=actual[index].flags) {atomicAdd(&audit[1],1u);}
    atomicAdd(&audit[2],1u);
}
"#;
fn record_audit_pipeline(device:&GpuMeshDevice)->wgpu::ComputePipeline {
    let shader=device.raw_device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label:Some("independent original normalization full-record GPU audit"),
        source:wgpu::ShaderSource::Wgsl(NORMALIZE_RECORD_AUDIT.into()),
    });
    device.raw_device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:Some("independent original normalization full-record GPU audit"),layout:None,module:&shader,
        entry_point:Some("compare_all_vertices"),compilation_options:Default::default(),cache:None,
    })
}
fn record_audit(device:&GpuMeshDevice,pipeline:&wgpu::ComputePipeline,member:&Member<'_>)->[u32;4] {
    // Untimed test reference reads ACTUAL GPU source words, never stale mirrors.
    // CPU uses separately rounded products for accepted normal inputs, not the
    // shader's exponent-rewrite algorithm or the known wrong old GPU expression.
    let source=snapshot_source_words(device,member);
    let reference:Vec<NormalizedPosition>=source.into_iter().map(|s| {
        let xyz:[(u32,u32);3]=std::array::from_fn(|i|independent_normalize_word(s[i],member.exponent));
        NormalizedPosition {xyz_bits:xyz.map(|v|v.0),flags:xyz.into_iter().fold(0,|a,v|a|v.1)}
    }).collect();
    let expected=device.raw_device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:Some("QA-only independent CPU expected records, NOT algorithm inputs"),
        contents:bytemuck::cast_slice(&reference),usage:wgpu::BufferUsages::STORAGE,
    });
    let audit=device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label:Some("full normalized record mismatch/count output"),size:16,
        usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
    });
    let bind=device.raw_device().create_bind_group(&wgpu::BindGroupDescriptor {
        label:Some("original/live-normalized QA comparison"),layout:&pipeline.get_bind_group_layout(0),
        entries:&[
            wgpu::BindGroupEntry {binding:0,resource:expected.as_entire_binding()},
            wgpu::BindGroupEntry {binding:1,resource:member.normalized_positions.as_entire_binding()},
            wgpu::BindGroupEntry {binding:2,resource:audit.as_entire_binding()},
        ],
    });
    let mut encoder=device.raw_device().create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("full normalization QA audit")});
    {
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("full normalization QA audit"),timestamp_writes:None});
        pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);
        pass.dispatch_workgroups(member.normalize_dispatch.0,member.normalize_dispatch.1,1);
    }
    device.raw_queue().submit([encoder.finish()]);
    let bytes=pollster::block_on(array_extra_bytes(device,&audit)).unwrap();
    assert_eq!(bytes.len(),16);bytemuck::pod_read_unaligned(&bytes)
}
fn independent_normalize_word(word:u32,world:i32)->(u32,u32) {
    let magnitude=word&0x7fffffff;let sign=word&0x80000000;let source_bias=(word>>23)&255;
    if magnitude==0 {return(word,0);}
    if source_bias==255 {return(word,1);}
    if source_bias==0 {return(sign,4);}
    let target=source_bias as i32-world;
    if target<1 {return(sign,4);}
    if target>254 {return(sign|0x7f800000,1);}
    let first_exponent=(-world)/2;let second_exponent=-world-first_exponent;
    let first=2.0_f64.powi(first_exponent) as f32;let second=2.0_f64.powi(second_exponent) as f32;
    let scaled=(f32::from_bits(word)*first)*second;
    assert!(scaled.is_normal(),"CPU independently accepted-normal reference");
    (scaled.to_bits(),0)
}
fn snapshot_source_words(device:&GpuMeshDevice,member:&Member<'_>)->Vec<[u32;4]> {
    let text=r#"
@group(0) @binding(0) var<storage,read> source:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read_write> snapshot:array<vec4<u32>>;
@compute @workgroup_size(128) fn snapshot_words(@builtin(local_invocation_index) lane:u32,
 @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
 let i=(group.x+group.y*groups.x)*128u+lane;
 if(i<arrayLength(&source)){snapshot[i]=source[i];}
}
"#;
    let shader=device.raw_device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label:Some("QA-only actual source word snapshot"),source:wgpu::ShaderSource::Wgsl(text.into()),
    });
    let pipeline=device.raw_device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:Some("QA-only actual source word snapshot"),layout:None,module:&shader,
        entry_point:Some("snapshot_words"),compilation_options:Default::default(),cache:None,
    });
    let size=member.asset.position_buffer().size();
    let snapshot=device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label:Some("QA-only raw source snapshot, never compute input"),size,
        usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
    });
    let staging=device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label:Some("QA-only raw source map"),size,
        usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false,
    });
    let bind=device.raw_device().create_bind_group(&wgpu::BindGroupDescriptor {
        label:Some("QA-only actual source read"),layout:&pipeline.get_bind_group_layout(0),entries:&[
            wgpu::BindGroupEntry {binding:0,resource:member.asset.position_buffer().as_entire_binding()},
            wgpu::BindGroupEntry {binding:1,resource:snapshot.as_entire_binding()},
        ],
    });
    let mut encoder=device.raw_device().create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("QA-only source snapshot")});
    {
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("QA-only source snapshot"),timestamp_writes:None});
        pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);
        pass.dispatch_workgroups(member.normalize_dispatch.0,member.normalize_dispatch.1,1);
    }
    encoder.copy_buffer_to_buffer(&snapshot,0,&staging,0,size);
    let ticket=device.raw_queue().submit([encoder.finish()]);
    let _unmap=Unmap(&staging);let slice=staging.slice(..);let(sender,receiver)=oneshot::channel();
    slice.map_async(wgpu::MapMode::Read,move|r|{let _=sender.send(r);});
    pollster::block_on(finish(&device.runtime,Some(ticket),receiver)).unwrap();
    let mapped=slice.get_mapped_range().unwrap();
    let result=bytemuck::cast_slice::<u8,[u32;4]>(&mapped).to_vec();drop(mapped);
    assert_eq!(result.len(),member.asset.vertex_count());result
}
fn all_records_match(device:&GpuMeshDevice,pipeline:&wgpu::ComputePipeline,plan:&LiveArrayMeasurementTrialGroup<'_>) {
    for (i,member) in plan.members.iter().enumerate() {
        assert_eq!(record_audit(device,pipeline,member),[0,0,member.asset.vertex_count() as u32,0],"every normalized coordinate bit/flag, member{i}");
    }
}

#[test]
#[ignore="MANDATORY actual GPU: every normalized XYZ bit/flag for all5 fixtures, all modes/counts1/10; original final48+f64 differential"]
fn real_gpu_normalize_every_vertex_record_matches_original() {
    let device=actual_device();assert_eq!(device.runtime.device.features(),wgpu::Features::empty());
    let auditor=record_audit_pipeline(&device);
    // Two individually NORMAL multipliers can have a SUBNORMAL combined
    // coefficient at exponent127. Compiled reassociation must not erase geometry.
    for exponent in [-126,127] {
        let mesh=affine(&fixture("closed"),[2.0_f32.powi(exponent);3],[0.;3],false);
        let reference=array_extra_oracle(&mesh,true);let asset=device.prepare_mesh(&mesh).unwrap();
        for mode in MODES {
            let mut old=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
            let mut new=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
            let raw=array_extra_capture(&device,&mut old,&mut new,1,false);
            let record=bytemuck::pod_read_unaligned::<WireRecord>(&raw.bytes[0]);
            eprintln!("STRICT scale edge: exponent={exponent}, mode={mode:?}, expected_area={:?}, expected_volume={:?}, normalized_values={:?}, status={:?}, world_exponent={:?}",
                reference.area,reference.volume,record.values,raw.status,raw.exponents);
            array_extra_check_all(&raw,mode,&[reference]);all_records_match(&device,&auditor,&new);
        }
    }
    for fixture_name in ["Small","Medium","Huge","Giant","Lion"] {
        let mesh=required_fixture(fixture_name);
        let references=vec![array_extra_oracle(&mesh,fixture_name!="Lion");10];
        let assets:Vec<_>=(0..10).map(|_|device.prepare_mesh(&mesh).unwrap()).collect();
        for count in [1usize,10] {for mode in MODES {
            let borrowed:Vec<_>=assets[..count].iter().collect();
            let mut old=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(borrowed.clone(),mode)).unwrap();
            let mut new=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(borrowed,mode)).unwrap();
            array_extra_accounting(&new);
            for new_first in [false,true] {
                let raw=array_extra_capture(&device,&mut old,&mut new,count,new_first);
                array_extra_check_all(&raw,mode,&references[..count]);
                all_records_match(&device,&auditor,&new);
            }
        }}
    }
}

#[test]
#[ignore="MANDATORY actual GPU: unused poisoned vertex stays local, genuine refresh after prepare, used NaN refusal/restoration, scalar upload must not normalize"]
fn real_gpu_normalize_unused_vertex_flags_and_transport_coherence() {
    let device=actual_device();let producer=array_extra_producer(&device);let auditor=record_audit_pipeline(&device);
    let cube=fixture("closed");let mut vertices=cube.vertices().to_vec();vertices.push([0.;3]);
    let mesh=Mesh::new(vertices,cube.triangles().to_vec()).unwrap();
    let reference=array_extra_oracle(&mesh,true);
    let asset=device.prepare_mesh(&mesh).unwrap();let generations=asset.generations();
    let unused=(mesh.vertex_count()-1) as u32;let unused_word=unused*4;
    for mode in MODES {
        let mut old=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let mut new=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let prior=array_extra_capture(&device,&mut old,&mut new,1,false);
        array_extra_check_all(&prior,mode,&[reference]);all_records_match(&device,&auditor,&new);
        // Scalar transport writes only supplied results; it is not a geometry invocation.
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),unused_word,0x7fc00000);
        let inputs=[(if mode==LiveArrayMeasurementMode::SignedVolume {None}else{Some(reference.area)},
            if mode==LiveArrayMeasurementMode::Area {None}else{Some(reference.volume)})];
        let mut transport=new.upload_scalars_resident(&inputs).unwrap();
        pollster::block_on(transport.wait_retain()).unwrap();drop(transport);
        let stale=record_audit(&device,&auditor,&new.members[0]);
        assert_eq!(stale[0],1);assert_eq!(stale[1],1);assert_eq!(stale[2],mesh.vertex_count() as u32);assert_eq!(stale[3],0);
        for new_first in [false,true] {
            let raw=array_extra_capture(&device,&mut old,&mut new,1,new_first);
            assert_eq!(raw.bytes,prior.bytes);array_extra_check_all(&raw,mode,&[reference]);
            all_records_match(&device,&auditor,&new);
        }
        let bytes=pollster::block_on(array_extra_bytes(&device,&new.members[0].normalized_positions)).unwrap();
        assert_eq!(u32::from_ne_bytes(bytes[unused as usize*16+12..unused as usize*16+16].try_into().unwrap()),1);
        for bits in [0x7f800000u32,0xff800000,1,0x80000001] {
            array_extra_gpu_write(&device,&producer,asset.position_buffer(),unused_word,bits);
            let raw=array_extra_capture(&device,&mut old,&mut new,1,false);
            assert_eq!(raw.bytes,prior.bytes);assert_eq!(raw.status,None);
            all_records_match(&device,&auditor,&new);
        }
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),unused_word,0);
        let original_x=mesh.vertices()[0][0].to_bits();
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),0,0x7fc00000);
        for new_first in [false,true] {
            let raw=array_extra_capture(&device,&mut old,&mut new,1,new_first);
            let(member,flags)=raw.status.expect("used NaN must refuse, never healthy");
            assert_eq!(member,0);assert_ne!(flags&1,0);all_records_match(&device,&auditor,&new);
        }
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),0,original_x);
        let restored=array_extra_capture(&device,&mut old,&mut new,1,true);
        assert_eq!(restored.bytes,prior.bytes);array_extra_check_all(&restored,mode,&[reference]);
        all_records_match(&device,&auditor,&new);
        assert_eq!(asset.generations(),generations);
        assert_eq!(bytemuck::cast_slice::<[f32;3],u8>(asset.positions()),bytemuck::cast_slice::<[f32;3],u8>(mesh.vertices()));
    }
}

#[test]
#[ignore="MANDATORY actual GPU: corrected raw-source policy for signs/mantissas/normal limits/subnormal/underflow/overflow/Inf/qNaN/sNaN; invalid face precedence"]
fn real_gpu_exact_scale_policy_all_words_and_invalid_face_precedence() {
    let device=actual_device();assert_eq!(device.runtime.device.features(),wgpu::Features::empty());
    let producer=array_extra_producer(&device);let auditor=record_audit_pipeline(&device);
    let patterns=[0u32,0x80000000,0x00800000,0x00800001,0x00ffffff,0x3f800001,0x3fc00000,
        0x3fffffff,0x7f7fffff,0xff7fffff,0x00000001,0x80000001,0x7f800000,0xff800000,
        0x7fc00001,0xffc12345,0x7f800001,0xff800001];
    for world in [-126,0,127] {
        let cube=affine(&fixture("closed"),[2.0_f32.powi(world);3],[0.;3],false);
        let mut vertices=cube.vertices().to_vec();vertices.push([0.;3]);
        let mesh=Mesh::new(vertices,cube.triangles().to_vec()).unwrap();
        let reference=array_extra_oracle(&mesh,true);let asset=device.prepare_mesh(&mesh).unwrap();
        let generation=asset.generations();let unused=(mesh.vertex_count()-1) as u32;
        for mode in MODES {
            let mut old=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
            let mut new=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
            let prior=array_extra_capture(&device,&mut old,&mut new,1,false);
            array_extra_check_all(&prior,mode,&[reference]);
            for bits in patterns {
                array_extra_gpu_write(&device,&producer,asset.position_buffer(),unused*4,bits);
                for new_first in [false,true] {
                    let raw=array_extra_capture(&device,&mut old,&mut new,1,new_first);
                    assert_eq!(raw.bytes,prior.bytes,"unused policy input must never globally contaminate output");
                    array_extra_check_all(&raw,mode,&[reference]);all_records_match(&device,&auditor,&new);
                }
                let bytes=pollster::block_on(array_extra_bytes(&device,&new.members[0].normalized_positions)).unwrap();
                let actual=bytemuck::pod_read_unaligned::<NormalizedPosition>(&bytes[unused as usize*16..unused as usize*16+16]);
                let(expected,flags)=independent_normalize_word(bits,new.members[0].exponent);
                assert_eq!(actual.xyz_bits,[expected,0,0]);assert_eq!(actual.flags,flags);
            }
            array_extra_gpu_write(&device,&producer,asset.position_buffer(),unused*4,0);
            assert_eq!(asset.generations(),generation);
            assert_eq!(bytemuck::cast_slice::<[f32;3],u8>(asset.positions()),bytemuck::cast_slice::<[f32;3],u8>(mesh.vertices()));
        }
    }
    // A single invalid face must return flag2 BEFORE loading a referenced NaN.
    // Normalizer may inspect the NaN, but it must never OR flags globally.
    let mesh=fixture("open");let asset=device.prepare_mesh(&mesh).unwrap();
    for mode in MODES {
        let mut old=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let mut new=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let healthy=array_extra_capture(&device,&mut old,&mut new,1,false);
        assert_eq!(healthy.status,None);
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),0,0x7f800001);
        array_extra_gpu_write(&device,&producer,asset.triangle_buffer(),2,mesh.vertex_count() as u32);
        for new_first in [false,true] {
            let failed=array_extra_capture(&device,&mut old,&mut new,1,new_first);
            assert_eq!(failed.status,Some((0,2)));all_records_match(&device,&auditor,&new);
        }
        array_extra_gpu_write(&device,&producer,asset.position_buffer(),0,mesh.vertices()[0][0].to_bits());
        array_extra_gpu_write(&device,&producer,asset.triangle_buffer(),2,mesh.triangles()[0][2]);
        let restored=array_extra_capture(&device,&mut old,&mut new,1,true);
        assert_eq!(restored.bytes,healthy.bytes);assert_eq!(restored.status,None);
    }
}
