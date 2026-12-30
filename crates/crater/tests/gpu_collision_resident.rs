#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_collision::CollisionPairOutput;
use crater::{
    CollisionOptions, CoplanarContactPolicy, Mat4, Mesh, MeshCollider, SelfCollisionFilter, Vec3,
};

#[test]
fn complete_pair_buffers_preserve_order_and_ownership() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(err) => panic!("{err}"),
    };
    let mesh = |xyz, faces| Mesh::new(xyz, vec![[0, 1, 2]; faces]).unwrap();
    let mesh_a = mesh(
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        65,
    );
    let mesh_b = mesh(
        vec![[-0.3, -0.3, -0.5], [0.65, -0.25, 0.5], [-0.3, 0.625, 0.5]],
        33,
    );
    let a = MeshCollider::new(&mesh_a);
    let b = MeshCollider::new(&mesh_b);
    let options = CollisionOptions::default();
    let mut prepared = device.prepare_collision(&a, &b).unwrap();
    let expected = a.identity().colliding_pairs(b.identity(), options);
    assert_eq!(expected.len(), 2145);
    let result =
        pollster::block_on(prepared.colliding_pairs_resident(a.identity(), b.identity(), options))
            .unwrap();
    let CollisionPairOutput::Resident(first) = result else {
        panic!("strict interior crossings should certify");
    };
    assert_eq!(first.len() as usize, expected.len());
    let far = b
        .instance(Mat4::from_translation(Vec3::new(32.0, 0.0, 0.0)))
        .unwrap();
    let result =
        pollster::block_on(prepared.colliding_pairs_resident(a.identity(), far, options)).unwrap();
    let CollisionPairOutput::Resident(empty) = result else {
        panic!("empty candidate set");
    };
    assert!(empty.is_empty());
    assert!(pollster::block_on(empty.download()).unwrap().is_empty());
    assert_eq!(pollster::block_on(first.download()).unwrap(), expected);
    let options = CollisionOptions {
        self_collision: SelfCollisionFilter::DistinctTriangles,
        ..options
    };
    assert!(matches!(
        pollster::block_on(prepared.colliding_pairs_resident(a.identity(), b.identity(), options)),
        Err(GpuMeshAssetError::Execution(_))
    ));

    let mut coplanar = device.prepare_collision(&a, &a).unwrap();
    for policy in [
        CoplanarContactPolicy::Ignore,
        CoplanarContactPolicy::OverlappingArea,
        CoplanarContactPolicy::AnyIntersection,
    ] {
        let opt = CollisionOptions {
            coplanar: policy,
            ..Default::default()
        };
        let result =
            pollster::block_on(coplanar.colliding_pairs_resident(a.identity(), a.identity(), opt))
                .unwrap();
        let CollisionPairOutput::Cpu(pairs) = result else {
            panic!("uncertified coplanarity must fall back");
        };
        assert_eq!(pairs, a.identity().colliding_pairs(a.identity(), opt));
    }
}
