//! `PreparedPlaneSlicer` against `slice_plane`: equal results (positions
//! bit for bit) on axis-aligned and oblique planes, planes through vertices,
//! with a tolerance, on degenerate and non-manifold meshes, and the same
//! errors.

use crater::{
    Mesh, PreparedPlaneSlicer, SliceError, SliceOptions, SlicePlane, SliceResult, primitives,
    slice_plane,
};

fn assert_same(prepared: &SliceResult, reference: &SliceResult, context: &str) {
    assert_eq!(prepared, reference, "{context}");
    for (left, right) in prepared.points.iter().zip(&reference.points) {
        assert_eq!(
            left.position.map(f64::to_bits),
            right.position.map(f64::to_bits),
            "{context}: positions differ in their bits"
        );
    }
}

fn planes(mesh: &Mesh) -> Vec<SlicePlane> {
    let mut planes = Vec::new();
    for level in [
        -1.5, -0.9, -0.5, -0.25, 0.0, 0.125, 0.3, 0.5, 0.7, 0.999, 1.5,
    ] {
        for axis in 0..3 {
            let mut normal = [0.0; 3];
            normal[axis] = 1.0;
            let mut point = [0.0; 3];
            point[axis] = level;
            planes.push(SlicePlane::from_point_normal(point, normal).unwrap());
            normal[axis] = -1.0;
            planes.push(SlicePlane::from_point_normal(point, normal).unwrap());
        }
    }
    // Planes through vertices (on-plane vertices: the general path).
    let last = mesh.vertices().len() - 1;
    for vertex in [0, 7.min(last), last / 2, last] {
        let position = mesh.vertices()[vertex].map(f64::from);
        planes.push(SlicePlane::from_point_normal(position, [0.0, 0.0, 1.0]).unwrap());
        planes.push(SlicePlane::from_point_normal(position, [0.3, -0.2, 0.9]).unwrap());
    }
    for (index, normal) in [
        [0.3, -0.2, 0.9],
        [1.0, 1.0, 1.0],
        [-0.7, 0.1, 0.05],
        [1e-12, 1.0, 1e-9],
        [0.0, 1.0, -1e-300],
    ]
    .into_iter()
    .enumerate()
    {
        for level in [-0.6, 0.0, 0.2, 0.45] {
            let point = [level, 0.5 * level, 0.1 * index as f64];
            planes.push(SlicePlane::from_point_normal(point, normal).unwrap());
        }
    }
    planes
}

fn check(mesh: &Mesh, name: &str) {
    let mut slicer = PreparedPlaneSlicer::new(mesh);
    let mut reused = slicer
        .slice(planes(mesh)[0], SliceOptions::default())
        .unwrap();
    for (index, plane) in planes(mesh).into_iter().enumerate() {
        for tolerance in [0.0, 1e-3] {
            let options = SliceOptions {
                tolerance,
                ..SliceOptions::default()
            };
            let reference = slice_plane(mesh, plane, options).unwrap();
            let context = format!("{name}, plane {index}, tolerance {tolerance}");
            assert_same(&slicer.slice(plane, options).unwrap(), &reference, &context);
            slicer.slice_into(plane, options, &mut reused).unwrap();
            assert_same(&reused, &reference, &format!("{context}, reused output"));
        }
    }
}

#[test]
fn prepared_slices_match_slice_plane_on_spheres_and_a_cube() {
    check(
        &primitives::deformed_sphere(1.0, 96, 80).unwrap(),
        "deformed sphere",
    );
    check(&primitives::uv_sphere(1.0, 33, 17).unwrap(), "uv sphere");
    check(&primitives::cube(1.0).unwrap(), "cube");
    check(&primitives::sheet(1.0).unwrap(), "sheet");
}

#[test]
fn prepared_slices_match_slice_plane_on_a_large_sphere() {
    let mesh = primitives::deformed_sphere(1.0, 512, 512).unwrap();
    let mut slicer = PreparedPlaneSlicer::new(&mesh);
    let mut serial = PreparedPlaneSlicer::new(&mesh);
    serial.set_parallel(false);
    for plane in planes(&mesh) {
        let reference = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();
        assert_same(
            &slicer.slice(plane, SliceOptions::default()).unwrap(),
            &reference,
            "large deformed sphere",
        );
        assert_same(
            &serial.slice(plane, SliceOptions::default()).unwrap(),
            &reference,
            "large deformed sphere, serial",
        );
    }
}

#[test]
fn prepared_slices_match_on_degenerate_and_non_manifold_triangles() {
    let vertices = vec![
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.5, 0.5, -0.5],
        [3.0, 3.0, 3.0],
    ];
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        // A third triangle on edge (0, 1) and a degenerate one.
        [0, 1, 5],
        [0, 0, 2],
        [1, 5, 5],
    ];
    let mesh = Mesh::new(vertices, triangles).unwrap();
    check(&mesh, "non-manifold");
}

#[test]
fn prepared_slices_report_the_errors_of_slice_plane() {
    let mesh = primitives::cube(1.0).unwrap();
    let mut slicer = PreparedPlaneSlicer::new(&mesh);
    let plane = SlicePlane::from_point_normal([0.0; 3], [0.0, 0.0, 1.0]).unwrap();
    let invalid = SliceOptions {
        tolerance: -1.0,
        ..SliceOptions::default()
    };
    assert!(matches!(
        slice_plane(&mesh, plane, invalid),
        Err(SliceError::InvalidTolerance)
    ));
    assert!(matches!(
        slicer.slice(plane, invalid),
        Err(SliceError::InvalidTolerance)
    ));
}
