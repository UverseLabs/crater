use super::*;
use super::{NormalizeMeasurementMode as LiveArrayMeasurementMode,
    NormalizeMeasurementTrialGroup as LiveArrayMeasurementTrialGroup,
    NormalizeOwnedMeasurement as LiveArrayOwnedMeasurement,
    NormalizeMeasurementTrialError as LiveArrayMeasurementTrialError};
type LiveArrayPartial = NormalizePartial;
use crate::primitives;
use glam::DVec3;
const MODES:[LiveArrayMeasurementMode;3]=[LiveArrayMeasurementMode::Area,LiveArrayMeasurementMode::SignedVolume,LiveArrayMeasurementMode::AreaAndVolume];
#[test]
fn pure_exact_coefficient_validation() {
    for world in -126..=127 {
        let first_shift=(-world)/2;let second_shift=-world-first_shift;
        let first=2.0_f64.powi(first_shift) as f32;let second=2.0_f64.powi(second_shift) as f32;
        exact_power2::validate_coefficients(7,first,second,world).unwrap();
    }
    for (first,second,world) in [
        (0.,1.,0),(-1.,1.,0),(1.5,1.,0),(f32::INFINITY,1.,0),
        (f32::from_bits(1),1.,0),(2.,0.5,0),(1.,1.,1),(1.,1.,i32::MIN),
    ] {
        assert!(matches!(exact_power2::validate_coefficients(7,first,second,world),
            Err(LiveArrayMeasurementTrialError::Unsupported {member:7,..})),"malformed metadata must refuse before dispatch");
    }
}
fn actual_device()->GpuMeshDevice {
    let device=pollster::block_on(GpuMeshDevice::request()).expect("actual adapter REQUIRED");
    eprintln!("LIVE ARRAY TRIAL actual adapter={:?}; backend={:?}; ordinary f32, no precision/performance acceptance implied",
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
        assert_eq!(output.area,(mode_bits(mode)&1!=0).then_some(2.0_f64.powi(120)));
        assert_eq!(output.signed_volume,(mode_bits(mode)&2!=0).then_some(-2.*2.0_f64.powi(180)));
    }
    let mut bad=record; bad.status[0]=8;
    assert!(matches!(decode(bad,0,GpuMeshGenerations::default(),MODES[2],2),
        Err(LiveArrayMeasurementTrialError::ShaderStatus {member:2,flags:8})));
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
fn check(mesh: &Mesh, output: LiveArrayOwnedMeasurement) {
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

fn exercise(device:&GpuMeshDevice,meshes:&[Mesh],mode:LiveArrayMeasurementMode,three_stages:bool) {
    let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
    let mut plan=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(assets.iter().collect(),mode))
        .expect("required healthy fixtures must prepare: no fallback/omission");
    if three_stages {assert!(plan.stage_count(0).unwrap()>=3);}
    let charged=plan.scratch_bytes();
    let owned=pollster::block_on(plan.compute_owned()).expect("required quality gate cannot count refusal as pass");
    assert_eq!(owned.len(),meshes.len());
    for (mesh,&out) in meshes.iter().zip(&owned) {check(mesh,out);}
    let cpu:Vec<_>=meshes.iter().map(|mesh| {let (a,v)=crate::area_and_volume(mesh);
        ((mode_bits(mode)&1!=0).then_some(a),(mode_bits(mode)&2!=0).then_some(v))}).collect();
    let mut upload=plan.upload_scalars_resident(&cpu).unwrap();
    pollster::block_on(upload.wait_retain()).unwrap();
    let uploaded=pollster::block_on(upload.download()).unwrap();
    for (mesh,&out) in meshes.iter().zip(&uploaded) {check(mesh,out);}
    // Existing scalar throughput baselines are retained when they satisfy
    // the UNCHANGED independent oracle. Invalid fast CPU values are not wins.
    if mode!=LiveArrayMeasurementMode::AreaAndVolume {
        let fast:Vec<_>=meshes.iter().map(|mesh|match mode {
            LiveArrayMeasurementMode::Area=>(Some(crate::surface_area_f32(mesh)),None),
            LiveArrayMeasurementMode::SignedVolume=>(None,Some(crate::signed_volume_f32(mesh))),
            LiveArrayMeasurementMode::AreaAndVolume=>unreachable!(),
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
        _=>panic!("PHOTON_COMPACT_QA_FIXTURE must be Small, Medium, Huge, Giant, or Lion"),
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
#[ignore="MANDATORY EACH of Small/Medium/Huge/Giant/Lion via PHOTON_COMPACT_QA_FIXTURE; no missing-env skip, serialize"]
fn real_gpu_live_array_required_five_case_oracle_and_raw48_differential() {
    let name=std::env::var("PHOTON_COMPACT_QA_FIXTURE").expect("run independently for ALL five required fixtures");
    let source=required_fixture(&name);
    let meshes:Vec<_>=(0..10).map(|i|affine(&source,[1.+i as f32*0.03125;3],[0.;3],i%2==1)).collect();
    let device=actual_device();
    for mode in MODES {
        exercise(&device,&meshes[..1],mode,name!="Small");
        exercise(&device,&meshes,mode,name!="Small");
        for count in [1,10] {differential(&device,&meshes[..count],mode,false,name!="Lion");}
    }
}
#[test]
#[ignore="MANDATORY explicit translated/thin/cancelling/FTZ refusals + late-member cleanup; real GPU, serialize"]
fn real_gpu_refusal_and_complete_mapper_recovery() {
    let device=actual_device();
    let subnormal=affine(&fixture("closed"),[1.,1.,2.0_f32.powi(-140)],[0.;3],false);
    let asset=device.prepare_mesh(&subnormal).unwrap();
    assert!(matches!(pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],MODES[2])),
        Err(LiveArrayMeasurementTrialError::Unsupported {..})));
    for mesh in [affine(&fixture("closed"),[1.;3],[4096.;3],false),
        affine(&fixture("thin"),[1.;3],[4096.,4096.,0.],false),fixture("cancelling")] {
        let asset=device.prepare_mesh(&mesh).unwrap();
        for mode in [MODES[1],MODES[2]] {
            let mut plan=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
            assert!(matches!(pollster::block_on(plan.compute_owned()),
                Err(LiveArrayMeasurementTrialError::ShaderStatus {flags,..}) if flags&(4|8)!=0),
                "unsupported ill-conditioning must not become a GPU win");
        }
        // A volume-only refusal must not silently conflate/disable area-only.
        exercise(&device,std::slice::from_ref(&mesh),MODES[0],false);
    }
    let meshes:Vec<_>=(0..3).map(|i|affine(&fixture("closed"),[1.+i as f32*0.25;3],[0.;3],false)).collect();
    let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
    let mut plan=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(assets.iter().collect(),MODES[2])).unwrap();
    let prior=pollster::block_on(plan.compute_owned()).unwrap();
    plan.runtime.queue.write_buffer(&plan.members[2].result,0,bytemuck::bytes_of(&f32::NAN));
    let mut encoder=plan.encoder();plan.copies(&mut encoder);
    let ticket=plan.runtime.queue.submit([encoder.finish()]);
    assert!(matches!(pollster::block_on(plan.read_owned(Some(ticket))),
        Err(LiveArrayMeasurementTrialError::ShaderStatus {member:2,..})));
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
    let mut plan=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],MODES[2])).unwrap();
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

#[test]
fn pure_live_array_layout_stage_bytes_and_final_word_map() {
    assert_eq!(std::mem::size_of::<NormalizedPosition>(),16);
    assert_eq!(std::mem::offset_of!(NormalizedPosition,flags),12);
    assert_eq!(std::mem::size_of::<LiveArrayPartial>(),16);
    assert_eq!(std::mem::offset_of!(LiveArrayPartial,flags),12);
    assert_eq!(std::mem::size_of::<WireRecord>(),48);
    assert_eq!(std::mem::offset_of!(WireRecord,status),32);
    assert_eq!(std::mem::size_of::<Parameters>(),48);
    for mode in MODES {
        for count in [1_u32,128,129,16_384,16_385,2_097_152,2_097_153,8_388_608] {
            let mut input=count;
            let mut levels=Vec::new();
            loop {
                let output=input.div_ceil(WG);
                let bytes=stage_output_bytes(mode,output);
                assert_eq!(bytes,if output==1 {48} else {
                    u64::from(output)*if mode==LiveArrayMeasurementMode::AreaAndVolume {48} else {16}
                });
                levels.push(output);if output==1 {break;}input=output;
            }
            assert_eq!(*levels.last().unwrap(),1);
            if count>16_384 {assert!(levels.len()>=3);}
            if count>2_097_152 {assert_eq!(levels.len(),4);}
        }
    }
    assert_eq!(MAX_PARTIALS*WG,8_388_608);
    // Mirror ONLY the raw ABI writer, not numerical GPU acceptance.
    let partial=LiveArrayPartial {scalar:-6.,mass:8.,absolute_term:10.,flags:0};
    let words=[0u32,(partial.scalar/6.).to_bits(),0,partial.mass.to_bits(),
        0,partial.absolute_term.to_bits(),0,0,partial.flags,0,0,0];
    let record=bytemuck::pod_read_unaligned::<WireRecord>(bytemuck::bytes_of(&words));
    let decoded=decode(record,0,GpuMeshGenerations::default(),LiveArrayMeasurementMode::SignedVolume,0).unwrap();
    assert_eq!(decoded.area,None);assert_eq!(decoded.signed_volume,Some(-1.));
    let area_words=[2.0_f32.to_bits(),0,8.0_f32.to_bits(),0,10.0_f32.to_bits(),0,0,0,0,0,0,0];
    let record=bytemuck::pod_read_unaligned::<WireRecord>(bytemuck::bytes_of(&area_words));
    assert_eq!(decode(record,0,GpuMeshGenerations::default(),LiveArrayMeasurementMode::Area,0).unwrap().area,Some(2.));
    let mut negative_zero=words;negative_zero[1]=(-0.0_f32/6.).to_bits();
    let record=bytemuck::pod_read_unaligned::<WireRecord>(bytemuck::bytes_of(&negative_zero));
    assert_eq!(decode(record,0,GpuMeshGenerations::default(),LiveArrayMeasurementMode::SignedVolume,0)
        .unwrap().signed_volume.unwrap().to_bits(),(-0.0_f64).to_bits());
}

// Sibling ORIGINAL CONTROL is read through its existing resident API ONLY.
// No modification/access to edge private members/mapper is needed.
use super::super::measurement_edge_trial as control;
async fn raw_buffers(runtime:&GpuMeshRuntime,buffers:&[wgpu::Buffer])->TrialResult<Vec<[u8;48]>> {
    runtime.check_device()?;
    let bytes=buffers.len() as u64*RECORD_BYTES;
    let staging=runtime.device.create_buffer(&wgpu::BufferDescriptor {
        label:Some("compact QA COMPLETE original/candidate raw48 staging"),
        size:bytes,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=runtime.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("compact QA raw48 copy")});
    for (i,buffer) in buffers.iter().enumerate() {
        assert_eq!(buffer.size(),RECORD_BYTES);
        encoder.copy_buffer_to_buffer(buffer,0,&staging,i as u64*RECORD_BYTES,RECORD_BYTES);
    }
    let ticket=runtime.queue.submit([encoder.finish()]);
    let _unmap=Unmap(&staging);
    let slice=staging.slice(..bytes);
    let(sender,receiver)=oneshot::channel();
    slice.map_async(wgpu::MapMode::Read,move|r| {let _=sender.send(r);});
    finish(runtime,Some(ticket),receiver).await?;
    let mapped=slice.get_mapped_range().map_err(|e|GpuMeshAssetError::Execution(e.to_string()))?;
    assert_eq!(mapped.len(),buffers.len()*48);
    let mut result=reserve(buffers.len(),"compact raw differential result bytes")?;
    for chunk in mapped.chunks_exact(48) {result.push(chunk.try_into().expect("exact48-byte chunk"));}
    Ok(result) // mapped view drops BEFORE unmap guard and owned staging buffer.
}
fn refusal(result:TrialResult<()>)->Option<(usize,u32)> {
    match result {Ok(())=>None,Err(LiveArrayMeasurementTrialError::ShaderStatus {member,flags})=>Some((member,flags)),
        Err(error)=>panic!("execution/device/map failure, NOT numerical refusal: {error:?}")}
}
fn closed_reference(mesh:&Mesh)->f64 {
    let first=DVec3::from_array(mesh.vertices()[0].map(f64::from));
    let p=|i:u32|DVec3::from_array(mesh.vertices()[i as usize].map(f64::from))-first;
    sum(mesh.triangles().iter().map(|&[a,b,c]|p(a).dot(p(b).cross(p(c)))/6.))
}
fn differential(device:&GpuMeshDevice,meshes:&[Mesh],mode:LiveArrayMeasurementMode,expected_refusal:bool,closed:bool) {
    let assets:Vec<_>=meshes.iter().map(|m|device.prepare_mesh(m).unwrap()).collect();
    let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(assets.iter().collect(),mode)).unwrap();
    let mut compact=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(assets.iter().collect(),mode)).unwrap();
    for (member,mesh) in compact.members.iter().zip(meshes) {
        let mut input=mesh.triangles().len() as u32;
        for stage in &member.stages {
            let output=input.div_ceil(WG);
            assert_eq!(stage.output.size(),stage_output_bytes(mode,output));
            input=output;
        }
        assert_eq!(member.result.size(),48);
    }
    // Both dispatch orders; every compare uses ACTUAL completed final buffers.
    for compact_first in [false,true] {
        let (mut a,mut b)=if compact_first {
            let b=compact.compute_resident().unwrap();
            let a=edge.compute_resident().unwrap();(a,b)
        } else {(edge.compute_resident().unwrap(),compact.compute_resident().unwrap())};
        let edge_status=refusal(pollster::block_on(a.wait_retain()));
        let compact_status=refusal(pollster::block_on(b.wait_retain()));
        assert_eq!(edge_status,compact_status,"ALL original refusal flags/member must agree");
        assert_eq!(compact_status.is_some(),expected_refusal);
        let mut a_buffers=Vec::new();let mut b_buffers=Vec::new();
        for i in 0..meshes.len() {
            let(aa,ae,ag)=a.buffer(i).unwrap();let(bb,be,bg)=b.buffer(i).unwrap();
            assert_eq!(ae,be);assert_eq!(ag,bg);assert_eq!(ag,assets[i].generations());
            assert_ne!(aa,bb,"candidate/control outputs must not alias");
            for earlier in &b_buffers {assert_ne!(bb,earlier,"distinct members must not alias");}
            a_buffers.push(aa.clone());b_buffers.push(bb.clone());
        }
        let a_raw=pollster::block_on(raw_buffers(&device.runtime,&a_buffers)).unwrap();
        let b_raw=pollster::block_on(raw_buffers(&device.runtime,&b_buffers)).unwrap();
        assert_eq!(a_raw.len(),meshes.len());assert_eq!(b_raw.len(),meshes.len());
        for (i,((aa,bb),mesh)) in a_raw.iter().zip(&b_raw).zip(meshes).enumerate() {
            assert_eq!(aa,bb,"FULL48-byte differential member{i}, mode{mode:?}, compact_first={compact_first}");
            if !expected_refusal {
                let record=bytemuck::pod_read_unaligned::<WireRecord>(bb);
                let output=decode(record,b.buffer(i).unwrap().1,assets[i].generations(),mode,i).unwrap();
                check(mesh,output); // independent ORIGIN + robust f64, unchanged tolerances.
                if closed {
                    if let Some(value)=output.signed_volume {
                        let reference=closed_reference(mesh);let diagonal=oracle(mesh).2;
                        assert!((value-reference).abs()<=ABSOLUTE_FACTOR*diagonal.powi(3)+RELATIVE_FACTOR*reference.abs());
                    }
                }
            }
        }
        drop(a);drop(b);
    }
    // Actual CPU upload also preserves the SAME48-byte ABI/freshness.
    if !expected_refusal {
        let cpu:Vec<_>=meshes.iter().map(|mesh| {let(a,v)=crate::area_and_volume(mesh);
            ((mode_bits(mode)&1!=0).then_some(a),(mode_bits(mode)&2!=0).then_some(v))}).collect();
        let mut a=edge.upload_scalars_resident(&cpu).unwrap();
        let mut b=compact.upload_scalars_resident(&cpu).unwrap();
        pollster::block_on(a.wait_retain()).unwrap();pollster::block_on(b.wait_retain()).unwrap();
        let a_buffers:Vec<_>=(0..meshes.len()).map(|i|a.buffer(i).unwrap().0.clone()).collect();
        let b_buffers:Vec<_>=(0..meshes.len()).map(|i|b.buffer(i).unwrap().0.clone()).collect();
        assert_eq!(pollster::block_on(raw_buffers(&device.runtime,&a_buffers)).unwrap(),
            pollster::block_on(raw_buffers(&device.runtime,&b_buffers)).unwrap());
        drop(a);drop(b);
        let fresh=pollster::block_on(compact.compute_owned()).unwrap();
        for (mesh,&output) in meshes.iter().zip(&fresh) {check(mesh,output);}
    }
}
#[test]
#[ignore="MANDATORY healthy/adversarial/mixed-stage FULL48-byte differential + preflight refusals; serialize"]
fn real_gpu_live_array_adversarial_and_mixed_stage_raw48_differential() {
    let device=actual_device();
    let names=["closed","reversed","translated","tiny","huge","thin","open","nonmanifold","degenerate","sphere"];
    let meshes:Vec<_>=names.iter().map(|name|fixture(name)).collect();
    for mode in MODES {
        for mesh in &meshes {differential(&device,std::slice::from_ref(mesh),mode,false,false);}
        differential(&device,&meshes,mode,false,false);
        // One group contains1-,2-,3-stage members: FINAL48 must never be reread as partial16.
        let mixed=[fixture("closed"),fixture("sphere"),required_fixture("Medium")];
        differential(&device,&mixed,mode,false,true);
    }
    for source in [affine(&fixture("closed"),[1.;3],[4096.;3],false),
        affine(&fixture("thin"),[1.;3],[4096.,4096.,0.],false),fixture("cancelling")] {
        let meshes:Vec<_>=(0..10).map(|i|affine(&source,[1.;3],[0.;3],i%2==1)).collect();
        for mode in MODES {for count in [1,10] {
            differential(&device,&meshes[..count],mode,mode!=LiveArrayMeasurementMode::Area,true);
        }}
    }
    let mesh=affine(&fixture("closed"),[1.,1.,2.0_f32.powi(-140)],[0.;3],false);
    let asset=device.prepare_mesh(&mesh).unwrap();
    for mode in MODES {
        assert!(matches!(pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)),
            Err(LiveArrayMeasurementTrialError::Unsupported {..})));
        assert!(matches!(pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)),
            Err(LiveArrayMeasurementTrialError::Unsupported {..})));
    }
}
#[test]
#[ignore="MANDATORY compact intermediate live mass/nonfinite and refusal OR propagation; actual GPU, serialize"]
fn real_gpu_live_array_intermediate_guard_propagation() {
    let device=actual_device();let source=fixture("closed");
    let triangles=(0..129).map(|i|source.triangles()[i%source.triangles().len()]).collect();
    let mesh=Mesh::new(source.vertices().to_vec(),triangles).unwrap();
    let asset=device.prepare_mesh(&mesh).unwrap();
    for mode in [LiveArrayMeasurementMode::Area,LiveArrayMeasurementMode::SignedVolume] {
        let mut plan=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        assert_eq!(plan.members[0].stages.len(),2);
        for (partial,required) in [
            (LiveArrayPartial {scalar:1.,mass:f32::NAN,absolute_term:1.,flags:0},1),
            (LiveArrayPartial {scalar:1.,mass:1.,absolute_term:f32::INFINITY,flags:0},1),
            // Known flagged subnormal producer refusal must survive even if
            // backend flushes input/result. No unsupported gradual-underflow claim.
            (LiveArrayPartial {scalar:1.,mass:f32::from_bits(1),absolute_term:1.,flags:4},4),
            (LiveArrayPartial {scalar:1.,mass:1.,absolute_term:1.,flags:32},32),
        ] {
            let inputs=[partial,LiveArrayPartial::zeroed()];
            plan.runtime.queue.write_buffer(&plan.members[0].stages[0].output,0,bytemuck::bytes_of(&inputs));
            let mut encoder=plan.encoder();
            {
                let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("compact QA ONLY final reduction"),timestamp_writes:None});
                let batch=&plan.members[0].stages[1];
                pass.set_pipeline(&plan.reduction_pipeline);pass.set_bind_group(0,&batch.bind,&[]);
                pass.dispatch_workgroups(batch.dispatch.0,batch.dispatch.1,1);
            }
            plan.copies(&mut encoder);let ticket=plan.runtime.queue.submit([encoder.finish()]);
            assert!(matches!(pollster::block_on(plan.read_owned(Some(ticket))),
                Err(LiveArrayMeasurementTrialError::ShaderStatus {flags,..}) if flags&required!=0));
        }
        // Genuine fresh geometry overwrites poison and reuses every mapper.
        for &output in &pollster::block_on(plan.compute_owned()).unwrap() {check(&mesh,output);}
    }
}

#[test]
#[ignore="MANDATORY source-coherence: actual GPU position/topology writers after plan preparation; serialize"]
fn real_gpu_actual_writer_source_coherence() {
    let device=actual_device();
    let source=fixture("closed");
    let asset=device.prepare_mesh(&source).unwrap();
    let generation=asset.generations();
    let layout=device.runtime.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label:Some("QA live geometry writer layout"),
        entries:&[0,1].map(|binding|wgpu::BindGroupLayoutEntry {
            binding,visibility:wgpu::ShaderStages::COMPUTE,
            ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {read_only:false},
                has_dynamic_offset:false,min_binding_size:None},count:None}),
    });
    let shader=device.runtime.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:Some("QA actual GPU raw-source writers"),
        source:wgpu::ShaderSource::Wgsl(r#"
            @group(0) @binding(0) var<storage,read_write> p:array<vec4<f32>>;
            @group(0) @binding(1) var<storage,read_write> t:array<vec4<u32>>;
            @compute @workgroup_size(1) fn move_corner() {p[0].x=-0.5;}
            @compute @workgroup_size(1) fn reverse_faces() {
                for(var i=0u;i<arrayLength(&t);i+=1u) {
                    let before=t[i];t[i]=vec4<u32>(before.x,before.z,before.y,before.w);
                }
            }
        "#.into()),
    });
    let pipeline_layout=device.runtime.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label:Some("QA writer explicit layout"),bind_group_layouts:&[Some(&layout)],immediate_size:0,
    });
    let pipeline=|name|device.runtime.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label:Some("QA writer"),layout:Some(&pipeline_layout),module:&shader,
        entry_point:Some(name),compilation_options:Default::default(),cache:None,
    });
    let move_corner=pipeline("move_corner");let reverse_faces=pipeline("reverse_faces");
    let bind=device.runtime.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:Some("QA actual authoritative source buffers"),layout:&layout,
        entries:&[wgpu::BindGroupEntry {binding:0,resource:asset.position_buffer.as_entire_binding()},
            wgpu::BindGroupEntry {binding:1,resource:asset.triangle_buffer.as_entire_binding()}],
    });
    let mut expected=source.clone();
    for mode in MODES {
        // Restore the actual buffers BEFORE preparing both plans, using
        // original bytes; subsequent writes are genuine GPU dispatches.
        let positions:Vec<_>=source.vertices().iter().map(|v|[v[0],v[1],v[2],0.]).collect();
        let triangles:Vec<_>=source.triangles().iter().map(|t|[t[0],t[1],t[2],0u32]).collect();
        device.runtime.queue.write_buffer(&asset.position_buffer,0,bytemuck::cast_slice(&positions));
        device.runtime.queue.write_buffer(&asset.triangle_buffer,0,bytemuck::cast_slice(&triangles));
        let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let mut compact=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        for phase in 0..3 {
            if phase==0 {expected=source.clone();}
            else {
                let mut encoder=device.runtime.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("QA source mutation")});
                {
                    let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("QA genuine GPU input writer"),timestamp_writes:None});
                    pass.set_pipeline(if phase==1 {&move_corner} else {&reverse_faces});
                    pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(1,1,1);
                }
                // No CPU mirror refresh, generation update, reprepare or
                // CPU poll. Queue ordering is the required dependency.
                device.runtime.queue.submit([encoder.finish()]);
                let mut vertices=expected.vertices().to_vec();
                let mut triangles=expected.triangles().to_vec();
                if phase==1 {vertices[0][0]=-0.5;}
                else {for triangle in &mut triangles {triangle.swap(1,2);}}
                expected=Mesh::new(vertices,triangles).unwrap();
                assert_eq!(asset.generations(),generation);
                assert_eq!(asset.positions(),source.vertices());
                assert_eq!(asset.triangles(),source.triangles());
            }
            for candidate_first in [false,true] {
                let (mut a,mut b)=if candidate_first {
                    let b=compact.compute_resident().unwrap();let a=edge.compute_resident().unwrap();(a,b)
                }else{(edge.compute_resident().unwrap(),compact.compute_resident().unwrap())};
                pollster::block_on(a.wait_retain()).unwrap();pollster::block_on(b.wait_retain()).unwrap();
                let a_raw=pollster::block_on(raw_buffers(&device.runtime,&[a.buffer(0).unwrap().0.clone()])).unwrap();
                let b_raw=pollster::block_on(raw_buffers(&device.runtime,&[b.buffer(0).unwrap().0.clone()])).unwrap();
                assert_eq!(a_raw,b_raw,"FULL48 live writer phase{phase}, mode{mode:?}");
                let actual=pollster::block_on(b.download()).unwrap();
                check(&expected,actual[0]);
                if phase==1 {
                    let stale=oracle(&source).0;let current=oracle(&expected).0;
                    assert!((stale-current).abs()>RELATIVE_FACTOR*stale);
                }
                drop(a);
            }
        }
    }
}
#[test]
#[ignore="MANDATORY typed position update generation/reprepare coherence; serialize"]
fn real_gpu_typed_position_update_source_coherence() {
    let device=actual_device();let source=fixture("closed");
    let mut asset=device.prepare_mesh(&source).unwrap();let before=asset.generations();
    let mut vertices=source.vertices().to_vec();vertices[0][0]=-0.5;
    asset.update_positions(0,&vertices[..1]).unwrap();
    assert_ne!(asset.generations().positions,before.positions);
    assert_eq!(asset.generations().topology,before.topology);
    let expected=Mesh::new(vertices,source.triangles().to_vec()).unwrap();
    for mode in MODES {
        let mut edge=pollster::block_on(control::EdgeMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let mut compact=pollster::block_on(LiveArrayMeasurementTrialGroup::prepare(vec![&asset],mode)).unwrap();
        let mut a=edge.compute_resident().unwrap();let mut b=compact.compute_resident().unwrap();
        pollster::block_on(a.wait_retain()).unwrap();pollster::block_on(b.wait_retain()).unwrap();
        assert_eq!(pollster::block_on(raw_buffers(&device.runtime,&[a.buffer(0).unwrap().0.clone()])).unwrap(),
            pollster::block_on(raw_buffers(&device.runtime,&[b.buffer(0).unwrap().0.clone()])).unwrap());
        let actual=pollster::block_on(b.download()).unwrap();assert_eq!(actual[0].generations,asset.generations());
        check(&expected,actual[0]);drop(a);
    }
}
#[path = "gpu_measurement_normalize_extra_tests.rs"]
mod extra;
