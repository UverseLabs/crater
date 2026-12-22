// Large face-normal outputs are written with streaming stores once a mesh is
// known to take the fast path. The first call of a mesh classifies every
// triangle on the checked path; later calls must return the same bits.

use crater::{Mesh, face_normals, face_normals_into, primitives};

fn assert_repeat_bits(label: &str, mesh: &Mesh) {
    let checked = face_normals(mesh);
    assert_eq!(checked.len(), mesh.triangle_count(), "{label}");
    let fast = face_normals(mesh);
    let mut reused = vec![[3.0f32; 3]; 5];
    face_normals_into(mesh, &mut reused);
    for (name, normals) in [("fresh", &fast), ("reused", &reused)] {
        assert_eq!(normals.len(), checked.len(), "{label} {name}");
        for (triangle, (a, e)) in normals.iter().zip(&checked).enumerate() {
            assert_eq!(
                a.map(f32::to_bits),
                e.map(f32::to_bits),
                "{label} {name} triangle {triangle}"
            );
        }
    }
}

#[test]
fn streaming_face_normals_match_the_checked_path() {
    // 262,144 triangles exactly (the streaming threshold), then counts that
    // leave a partial last group of four and a large mesh.
    assert_repeat_bits("threshold", &primitives::deformed_sphere(1.0, 512, 257).unwrap());
    assert_repeat_bits("odd", &primitives::deformed_sphere(1.0, 517, 263).unwrap());
    assert_repeat_bits("large", &primitives::deformed_sphere(1.0, 1152, 600).unwrap());
}
