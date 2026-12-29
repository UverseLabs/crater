//! Meshes in a place: a matrix can be worked into the vertices, and a matrix
//! that stretches is taken apart, because the engine takes only those that
//! move, turn, mirror and scale evenly.
use crater::{Mat4, Mesh, MeshAttributes};

use crate::{Result, bad, err};

/// The columns are at right angles and equally long.
pub fn scales_evenly(matrix: &Mat4) -> bool {
    let [x, y, z] = [matrix.x_axis, matrix.y_axis, matrix.z_axis].map(|c| c.truncate().as_dvec3());
    let size = (x.dot(x) + y.dot(y) + z.dot(z)) / 3.0;
    let near = |value: f64, target: f64| (value - target).abs() <= 1e-6 * size;
    size > 0.0
        && [x, y, z].iter().all(|c| near(c.dot(*c), size))
        && [x.dot(y), y.dot(z), z.dot(x)].iter().all(|&d| near(d, 0.0))
}

/// An error unless the matrix keeps a volume a volume.
pub fn check(matrix: &Mat4) -> Result<()> {
    if !matrix.is_finite() {
        return Err(bad(
            "the matrix contains a value that is not a finite number",
        ));
    }
    if matrix.row(3).to_array() != [0.0, 0.0, 0.0, 1.0] {
        return Err(bad("the last row of a matrix must be 0, 0, 0, 1"));
    }
    let size = matrix.as_dmat4().determinant();
    if size == 0.0 || !size.is_finite() {
        return Err(bad("the matrix flattens the mesh"));
    }
    Ok(())
}

/// `matrix` as `rest * baked`, where `rest` scales evenly and `baked` holds
/// the stretching and shearing.
pub fn split_scale(matrix: &Mat4) -> (Option<Mat4>, Mat4) {
    if scales_evenly(matrix) {
        return (None, *matrix);
    }
    let lengths = [matrix.x_axis, matrix.y_axis, matrix.z_axis].map(|c| c.truncate().length());
    if lengths.iter().all(|&length| length > 0.0) {
        let stretch = Mat4::from_scale(lengths.into());
        let rest = *matrix * Mat4::from_scale(lengths.map(f32::recip).into());
        if scales_evenly(&rest) {
            return (Some(stretch), rest);
        }
    }
    // Sheared: only the position stays outside.
    let mut baked = *matrix;
    baked.w_axis = crater::Vec3::ZERO.extend(1.0);
    let place = Mat4::from_translation(matrix.w_axis.truncate());
    (Some(baked), place)
}

/// The mesh with the matrix worked into its vertices.
pub fn transformed(mesh: &Mesh, matrix: &Mat4) -> Result<Mesh> {
    check(matrix)?;
    if mesh.vertices().is_empty() || *matrix == Mat4::IDENTITY {
        return Ok(mesh.clone());
    }
    let turn = matrix.as_dmat4();
    let place = |p: &[f32; 3]| {
        turn.transform_point3(crater::Vec3::from(*p).as_dvec3())
            .as_vec3()
            .to_array()
    };
    let mirrored = turn.determinant() < 0.0;
    // How a matrix turns normals: with the inverse of its transpose.
    let normal_turn = turn.inverse().transpose();
    let along = |matrix: &glam::DMat4, v: [f32; 3]| {
        matrix
            .transform_vector3(crater::Vec3::from(v).as_dvec3())
            .normalize_or_zero()
            .as_vec3()
            .to_array()
    };
    let source = mesh.attributes();
    let attributes = MeshAttributes {
        normals: source
            .normals
            .as_ref()
            .map(|all| all.iter().map(|&n| along(&normal_turn, n)).collect()),
        tangents: source.tangents.as_ref().map(|all| {
            let turned = all.iter().map(|&[x, y, z, side]| {
                let [x, y, z] = along(&turn, [x, y, z]);
                [x, y, z, if mirrored { -side } else { side }]
            });
            turned.collect()
        }),
        tex_coords_0: source.tex_coords_0.clone(),
        colors_0: source.colors_0.clone(),
    };
    let faces = mesh.triangles().iter();
    let triangles = faces.map(|&[a, b, c]| if mirrored { [a, c, b] } else { [a, b, c] });
    Mesh::new_with_attributes_deferred(
        mesh.vertices().iter().map(place).collect(),
        triangles.collect(),
        attributes,
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .map_err(err)
}
