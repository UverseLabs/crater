//! Untimed collision capability gate for a possible native MeshLib comparison.
//! These cases alone do not certify full collision-feature parity.
use crater::{
    CollisionOptions, CoplanarContactPolicy, Mesh, MeshCollider, MeshInstance, TrianglePair,
    collide_meshes,
};

fn triangle(vertices: [[f32; 3]; 3]) -> Mesh {
    Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap()
}

#[test]
fn pinned_single_triangle_collision_capability_cases() {
    let base = triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]);
    let cases = [
        (
            "transverse-interior",
            triangle([[0.0, -0.5, -1.0], [0.0, -0.5, 1.0], [0.0, 0.5, 0.5]]),
            true,
            true,
        ),
        (
            "separated",
            triangle([[3.0, -0.5, -1.0], [3.0, -0.5, 1.0], [3.0, 0.5, 0.5]]),
            false,
            false,
        ),
        (
            "coplanar-positive-area",
            triangle([[-0.8, -1.0, 0.0], [1.2, -1.0, 0.0], [0.2, 1.0, 0.0]]),
            false,
            true,
        ),
        (
            "coplanar-vertex-touch",
            triangle([[1.0, -1.0, 0.0], [2.0, -1.0, 0.0], [1.0, 1.0, 0.0]]),
            false,
            false,
        ),
    ];
    for (name, other, ignore_expected, default_expected) in cases {
        for (policy, expected) in [
            (CoplanarContactPolicy::Ignore, ignore_expected),
            (CoplanarContactPolicy::OverlappingArea, default_expected),
        ] {
            let output = collide_meshes(
                MeshInstance::new(&base),
                MeshInstance::new(&other),
                CollisionOptions {
                    coplanar: policy,
                    absolute_tolerance: 0.0,
                    relative_tolerance: 0.0,
                    ..CollisionOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                !output.contacts.is_empty(),
                expected,
                "{name} with {policy:?}"
            );
            assert!(output.exhaustive, "{name} with {policy:?}");
            assert_eq!(output.contacts.len(), usize::from(expected), "{name}");
            for contact in output.contacts {
                assert_eq!((contact.pair.triangle_a, contact.pair.triangle_b), (0, 0));
            }
        }
    }
}

#[test]
fn pinned_open_and_nonmanifold_source_pairs_match_native_meshlib_probe() {
    let vertices = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let faces = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
    let cutter = triangle([[0.2, -0.7, -1.0], [0.2, -0.7, 1.0], [0.2, 0.4, 0.2]]);
    let b = MeshCollider::new(&cutter);
    let options = CollisionOptions {
        coplanar: CoplanarContactPolicy::Ignore,
        absolute_tolerance: 0.0,
        relative_tolerance: 0.0,
        ..CollisionOptions::default()
    };
    for count in [2, 3] {
        let source = Mesh::new(vertices.clone(), faces[..count].to_vec()).unwrap();
        let a = MeshCollider::new(&source);
        let expected = (0..count)
            .map(|index| TrianglePair {
                triangle_a: index as u32,
                triangle_b: 0,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            a.identity().colliding_pairs(b.identity(), options),
            expected
        );
        let rich = a.identity().collide(b.identity(), options);
        assert_eq!(
            rich.contacts
                .iter()
                .map(|contact| contact.pair)
                .collect::<Vec<_>>(),
            expected
        );
    }
}
