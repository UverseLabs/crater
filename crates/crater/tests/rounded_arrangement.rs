//! The rounded arrangements: the strict result where there is one, and an
//! answer of the same shape for aligned inputs, where the strict form refuses.
use crater::arrangement::ArrangementOptions;
use crater::nary_intersection::{
    NaryIntersectionOptions, trace_nary_mesh_intersection, trace_nary_mesh_intersection_rounded,
};
use crater::primitives::{cube, uv_sphere};
use crater::{Mat4, Mesh, MeshCollider, MeshInstance, Vec3};

fn area(mesh: &Mesh) -> f64 {
    let corner = |v: u32| mesh.vertices()[v as usize].map(f64::from);
    let triangles = mesh.triangles().iter();
    triangles
        .map(|&[a, b, c]| {
            let [a, b, c] = [a, b, c].map(corner);
            let [u, v] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            cross.map(|x| x * x).iter().sum::<f64>().sqrt() / 2.0
        })
        .sum()
}

/// Shifts along the axes, as people place things, and without any pattern.
fn placements() -> Vec<Mat4> {
    let aligned = (1..=20).map(|i| {
        let step = i as f32 * 0.05;
        Mat4::from_translation(Vec3::new(step, step / 2.0, 0.0))
    });
    let turned = (1..=8).map(|i| {
        let i = i as f32;
        let turn = Mat4::from_rotation_y(0.37 * i) * Mat4::from_rotation_x(0.71 * i);
        let shift = Vec3::new(0.31 + 0.013 * i, 0.17, 0.0711 * i);
        Mat4::from_translation(shift) * turn
    });
    let mirrored = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let moved: Vec<_> = aligned.chain(turned).collect();
    let turned_over = moved.iter().step_by(5).map(|&place| place * mirrored);
    moved.iter().copied().chain(turned_over).collect()
}

#[test]
fn aligned_shapes_are_arranged_and_strict_results_do_not_change() {
    let options = ArrangementOptions::default();
    let mut rescued = 0;
    for mesh in [uv_sphere(1.0, 24, 12).unwrap(), cube(1.0).unwrap()] {
        let collider = MeshCollider::new(&mesh);
        for place in placements() {
            let still = || collider.instance(Mat4::IDENTITY).unwrap();
            let moved = || collider.instance(place).unwrap();
            let rounded = still()
                .arrange_intersection_rounded(moved(), options)
                .unwrap();
            for (side, whole) in [(&rounded.a, &mesh), (&rounded.b, &mesh)] {
                let (got, want) = (area(&side.mesh), area(whole));
                assert!((got - want).abs() < 1e-5 * want, "{got} is not {want}");
            }
            match still().arrange_intersection(moved(), options) {
                Ok(strict) => assert_eq!(strict, rounded),
                Err(_) => rescued += 1,
            }
        }
    }
    assert!(rescued > 0, "the strict form accepts all of these now");
}

#[test]
fn networks_of_aligned_shapes_are_traced_and_strict_results_do_not_change() {
    let options = NaryIntersectionOptions::default();
    let mut rescued = 0;
    for mesh in [uv_sphere(1.0, 12, 6).unwrap(), cube(1.0).unwrap()] {
        for place in placements().into_iter().step_by(3) {
            let across = Mat4::from_rotation_z(1.1);
            let inputs = [Mat4::IDENTITY, place, across]
                .map(|transform| MeshInstance::with_transform(&mesh, transform));
            let rounded = trace_nary_mesh_intersection_rounded(&inputs, options).unwrap();
            assert!(!rounded.paths.is_empty());
            match trace_nary_mesh_intersection(&inputs, options) {
                Ok(strict) => assert_eq!(strict, rounded),
                Err(_) => rescued += 1,
            }
        }
    }
    assert!(rescued > 0, "the strict form accepts all of these now");
}

#[test]
fn a_mesh_that_cuts_itself_keeps_its_area() {
    let mesh = uv_sphere(1.0, 24, 12).unwrap();
    for place in placements() {
        let count = mesh.vertices().len() as u32;
        let mut vertices = mesh.vertices().to_vec();
        vertices.extend(
            mesh.vertices()
                .iter()
                .map(|&v| place.transform_point3(Vec3::from_array(v)).to_array()),
        );
        let mut triangles = mesh.triangles().to_vec();
        triangles.extend(mesh.triangles().iter().map(|t| t.map(|v| v + count)));
        let both = Mesh::new(vertices, triangles).unwrap();
        let found = MeshCollider::new(&both)
            .arrange_self_intersection_rounded(Mat4::IDENTITY, ArrangementOptions::default())
            .unwrap();
        let (got, want) = (area(&found.arranged.mesh), area(&both));
        assert!((got - want).abs() < 1e-5 * want, "{got} is not {want}");
    }
}
