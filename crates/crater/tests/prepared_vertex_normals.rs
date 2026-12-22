// `PreparedVertexNormals` must return the bits of `vertex_normals` for every
// weighting: on closed and open meshes, on every size class of the one-shot
// function (serial, the 65,536-triangle area threshold, the 262,144-triangle
// uniform/angle threshold), and on soups with degenerate, duplicate,
// reversed, non-manifold and unreferenced elements.

use crater::generators::{PlaneOptions, plane};
use crater::{Mesh, PreparedVertexNormals, VertexNormalWeighting, primitives, vertex_normals};

const WEIGHTINGS: [VertexNormalWeighting; 3] = [
    VertexNormalWeighting::Uniform,
    VertexNormalWeighting::Area,
    VertexNormalWeighting::Angle,
];

fn assert_same_bits(label: &str, mesh: &Mesh) {
    let prepared = PreparedVertexNormals::new(mesh);
    let mut reused = vec![[7.0f32; 3]; 3];
    for weighting in WEIGHTINGS {
        let expected = vertex_normals(mesh, weighting);
        let actual = prepared.normals(weighting);
        assert_eq!(actual.len(), expected.len(), "{label} {weighting:?}");
        for (vertex, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.map(f32::to_bits),
                e.map(f32::to_bits),
                "{label} {weighting:?} vertex {vertex}: {a:?} vs {e:?}"
            );
        }
        // Reused storage of another length holds the same bits afterwards.
        prepared.normals_into(weighting, &mut reused);
        assert!(
            reused.len() == expected.len()
                && reused
                    .iter()
                    .zip(&expected)
                    .all(|(a, e)| a.map(f32::to_bits) == e.map(f32::to_bits)),
            "{label} {weighting:?}: normals_into differs"
        );
    }
}

fn soup() -> Mesh {
    // A fan around vertex 0 with a repeated-index triangle, a collinear
    // triangle, a duplicate, a reversed duplicate, a third face on one edge
    // (non-manifold), a sliver, widely different scales and an unreferenced
    // vertex (index 9).
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.25],
        [0.0, -1.0, -0.5],
        [2.0, 0.0, 0.0],
        [0.5, 0.5, 3.0],
        [1.0e-4, 2.0e-4, 1.0e3],
        [1.0, 1.0e-7, 0.0],
        [5.0, 5.0, 5.0],
    ];
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [0, 0, 1],
        [0, 1, 5],
        [0, 1, 2],
        [2, 1, 0],
        [0, 1, 6],
        [1, 2, 7],
        [0, 1, 8],
        [3, 3, 3],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn sheet() -> Mesh {
    let flat = plane(PlaneOptions {
        x_segments: 80,
        z_segments: 60,
        ..Default::default()
    })
    .unwrap();
    let vertices = flat
        .vertices()
        .iter()
        .map(|&[x, _, z]| [x, 0.07 * (9.0 * x).sin() * (4.0 * z).cos(), z])
        .collect();
    Mesh::new(vertices, flat.triangles().to_vec()).unwrap()
}

#[test]
fn prepared_vertex_normals_are_bit_identical_to_vertex_normals() {
    assert_same_bits("soup", &soup());
    assert_same_bits("small sphere", &primitives::deformed_sphere(1.0, 32, 16).unwrap());
    // 15,202 vertices: the prepared form runs in parallel, the one-shot
    // function serially.
    assert_same_bits("medium sphere", &primitives::deformed_sphere(1.0, 160, 96).unwrap());
    assert_same_bits("open sheet", &sheet());
    // 81,600 triangles: above the one-shot area threshold.
    assert_same_bits("area-threshold sphere", &primitives::deformed_sphere(1.0, 240, 171).unwrap());
    // 523,264 triangles: above the one-shot uniform/angle threshold.
    assert_same_bits("huge sphere", &primitives::deformed_sphere(1.0, 512, 512).unwrap());
}

#[test]
fn prepared_vertex_normals_handle_degenerate_and_unreferenced_input() {
    // `Mesh::new` rejects a mesh without triangles; the nearest case is one
    // whose only triangles repeat an index, plus an unreferenced vertex.
    let lone = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [4.0, 4.0, 4.0]],
        vec![[0, 0, 1], [2, 2, 2]],
    )
    .unwrap();
    assert_same_bits("degenerate only", &lone);
    let prepared = PreparedVertexNormals::new(&lone);
    for weighting in WEIGHTINGS {
        assert_eq!(prepared.normals(weighting), vec![[0.0; 3]; 4], "{weighting:?}");
    }
    assert_eq!(prepared.mesh().vertex_count(), 4);
}
