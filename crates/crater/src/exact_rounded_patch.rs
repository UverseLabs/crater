//! A cut can round three distinct output vertices to a straight segment.
//! If the opposite patch triangle spans that segment, splitting it at the
//! middle vertex replaces the pair with two faces of positive area over
//! the same rounded surface. The outer four directed edges stay identical.

use super::{Error, MeshInstance, P3, Result, TriangleProvenance, world_vertex};
use super::super::{ChannelTransform, VertexChannels, source_channels};
use crate::exact::big::{BigInt, ScaledInputs, rational_to_f32};
use crate::exact_predicates::orient2d;
use crate::fast_hash::{u64_map_with_capacity, unordered_edge_key};
use smallvec::SmallVec;

fn collinear([a, b, c]: [P3; 3]) -> bool {
    [(0, 1), (1, 2), (2, 0)].into_iter().all(|(x, y)| {
        orient2d([a[x], a[y]], [b[x], b[y]], [c[x], c[y]]) == 0.0
    })
}

/// The long directed edge and its opposite, strictly interior vertex.
/// Coordinates are promoted exactly from the final f32 output positions.
fn straight_segment(tri: [u32; 3], p: [P3; 3]) -> Option<[u32; 3]> {
    if !collinear(p) {
        return None;
    }
    let axis = (0..3).find(|&k| p[0][k] != p[1][k] || p[0][k] != p[2][k])?;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let m = (i + 2) % 3;
        let (u, v, mid) = (p[i][axis], p[j][axis], p[m][axis]);
        if u.min(v) < mid && mid < u.max(v) {
            return Some([tri[i], tri[j], tri[m]]);
        }
    }
    None
}

pub(super) fn retriangulate(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    vertices: &[[f32; 3]],
    triangles: &mut [[u32; 3]],
    provenance: &mut [TriangleProvenance],
    channels: &[VertexChannels],
    mut used_sources: [bool; 2],
) -> Result<()> {
    let offset_b = a.mesh.vertex_count();
    let sources = offset_b + b.mesh.vertex_count();
    let generated = |v: u32| v as usize >= sources;
    let position = |v: u32| {
        let i = v as usize;
        if i >= sources {
            vertices[i - sources].map(f64::from)
        } else if i >= offset_b {
            world_vertex(b, (i - offset_b) as u32)
        } else {
            world_vertex(a, v)
        }
    };
    // A generated middle vertex and a generated endpoint imply that
    // neither the old nor the new diagonal can have a kept source face
    // incident on it. The full output incidence is known from the patch.
    let candidates: Vec<_> = triangles.iter().enumerate().filter_map(|(id, &t)| {
        if t.iter().filter(|&&v| generated(v)).count() < 2 {
            return None;
        }
        let [u, v, mid] = straight_segment(t, t.map(position))?;
        generated(mid).then_some((id, u, v, mid))
    }).collect();
    if candidates.is_empty() {
        return Ok(());
    }
    // Availability is uniform within each operand. A channel is retained
    // only if it exists on every referenced source and generated vertex,
    // exactly as in materialized_channels.
    let transforms = (!channels.is_empty()).then(|| [a, b].map(ChannelTransform::of));
    let channel_at = |v: u32| {
        let i = v as usize;
        if i >= sources {
            channels[i - sources]
        } else if i >= offset_b {
            source_channels(b.mesh, (i - offset_b) as u32, transforms.unwrap()[1])
        } else {
            source_channels(a.mesh, v, transforms.unwrap()[0])
        }
    };
    let retained = transforms.map(|_| {
        for &v in triangles.iter().flatten() {
            if (v as usize) < sources {
                used_sources[usize::from(v as usize >= offset_b)] = true;
            }
        }
        let representatives = [0, offset_b as u32].into_iter().zip(used_sources)
            .filter(|(_, used)| *used).map(|(v, _)| channel_at(v));
        channels.iter().copied().chain(representatives).fold([true; 4], |mut present, c| {
            let next = [c.normal.is_some(), c.tangent.is_some(), c.tex_coord_0.is_some(), c.color_0.is_some()];
            for k in 0..4 { present[k] &= next[k]; }
            present
        })
    });
    let keys = |t: [u32; 3]| [0, 1, 2].map(|i| unordered_edge_key(t[i], t[(i + 1) % 3]));
    let mut faces = u64_map_with_capacity::<SmallVec<[usize; 2]>>(triangles.len() * 2);
    for (id, &t) in triangles.iter().enumerate() {
        for key in keys(t) {
            faces.entry(key).or_default().push(id);
        }
    }
    for (id, u, v, mid) in candidates {
        let edge = unordered_edge_key(u, v);
        let [first, second] = faces[&edge].as_slice() else { continue };
        let neighbor = if *first == id { *second } else { *first };
        let other = triangles[neighbor];
        let Some(i) = (0..3).find(|&i| other[i] == v && other[(i + 1) % 3] == u) else {
            continue;
        };
        let opposite = other[(i + 2) % 3];
        // A boundary, a fan, a pre-existing new diagonal, or a collapsed
        // neighbor is not the two-triangle disk this replacement proves.
        // Keep the operand grouping used by the preview's draw ranges.
        if provenance[id].operand != provenance[neighbor].operand
            || faces.get(&unordered_edge_key(mid, opposite)).is_some_and(|ids| !ids.is_empty())
            || collinear(other.map(position))
        {
            continue;
        }
        if let Some(retained) = retained {
            let points = [u, v, mid].map(position);
            let axis = (0..3).find(|&k| points[0][k] != points[1][k]).unwrap();
            let line = points.map(|p| p[axis]);
            let [u, v, m] = [u, v, mid].map(channel_at);
            let normals = [u.normal, v.normal, m.normal];
            // Both faces already name the same source. Every affected vertex
            // keeps its original incident source set and its stored normal.
            // Certify the new edge sample by rounding the exact interpolation
            // once, without normalizing it a second time.
            let normal_ok = !retained[0] || if provenance[id].source_triangle == provenance[neighbor].source_triangle {
                compatible_sample(&edge_weights(line), normals)
            } else {
                affine(line, true, normals)
            };
            if !(normal_ok
                && affine(line, retained[1], [u.tangent, v.tangent, m.tangent])
                && affine(line, retained[2], [u.tex_coord_0, v.tex_coord_0, m.tex_coord_0])
                && affine(line, retained[3], [u.color_0, v.color_0, m.color_0]))
            {
                return Err(Error::InvalidOutput(
                    "rounded collinear Surface cut cannot preserve the vertex channels across its spanning edge".into(),
                ));
            }
        }
        for (face, new) in [(id, [v, mid, opposite]), (neighbor, [mid, u, opposite])] {
            for key in keys(triangles[face]) {
                faces.get_mut(&key).unwrap().retain(|owner| *owner != face);
            }
            triangles[face] = new;
            for key in keys(new) {
                faces.entry(key).or_default().push(face);
            }
        }
        provenance[id] = provenance[neighbor];
    }
    Ok(())
}

fn edge_weights(line: [f64; 3]) -> [BigInt; 3] {
    let scale = ScaledInputs::new(line);
    let [u, v, m] = line.map(|x| scale.convert(x));
    [v.sub_ref(&m), m.sub_ref(&u), v.sub_ref(&u)]
}

fn compatible_sample<const N: usize>(
    [left, right, denominator]: &[BigInt; 3],
    values: [Option<[f32; N]>; 3],
) -> bool {
    let [Some(u), Some(v), Some(m)] = values else { return false };
    (0..N).all(|k| {
        let (a, b, mid) = (u[k], v[k], m[k]);
        if !a.is_finite() || !b.is_finite() || !mid.is_finite() {
            return false;
        }
        // Retain a constant bit pattern, including an all-negative-zero
        // component. Exact cancellation otherwise yields positive zero.
        if a.to_bits() == b.to_bits() {
            return a.to_bits() == mid.to_bits();
        }
        let ends = [f64::from(a), f64::from(b)];
        let scale = ScaledInputs::new(ends);
        let [a, b] = ends.map(|x| scale.convert(x));
        let numerator = left.mul_ref(&a) + right.mul_ref(&b);
        rational_to_f32(&numerator, denominator, i64::from(scale.shift)).to_bits() == mid.to_bits()
    })
}

fn affine<const N: usize>(line: [f64; 3], retained: bool, values: [Option<[f32; N]>; 3]) -> bool {
    if !retained {
        return true;
    }
    let [Some(u), Some(v), Some(m)] = values else { return false };
    (0..N).all(|k| {
        [u[k], v[k], m[k]].iter().all(|x| x.is_finite()) && orient2d(
            [line[0], f64::from(u[k])], [line[1], f64::from(v[k])], [line[2], f64::from(m[k])],
        ) == 0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BooleanOperand, Mesh};

    #[test]
    fn stored_edge_samples_round_once_and_keep_zero_signs() {
        let check = |line, a, b, mid| compatible_sample(
            &edge_weights(line), [Some([a]), Some([b]), Some([mid])],
        );
        let next = |v: f32, steps| f32::from_bits(v.to_bits() + steps);
        // Opposite halfway directions at an even and an odd low endpoint.
        assert!(check([0., 2., 1.], 1., next(1., 1), 1.));
        assert!(!check([0., 2., 1.], 1., next(1., 1), next(1., 1)));
        assert!(check([2., 0., 1.], next(1., 1), next(1., 2), next(1., 2)));
        let tiny = f32::from_bits(1);
        assert!(check([0., 2., 1.], -tiny, 0., -0.));
        assert!(!check([0., 2., 1.], -tiny, 0., 0.));
        assert!(check([0., 2., 1.], tiny, 0., 0.));
        assert!(check([0., 2., 1.], -0., -0., -0.));
        assert!(!check([0., 2., 1.], -0., -0., 0.));
        assert!(check([0., 2., 1.], -0., 0., 0.));
        assert!(check([0., 2., 1.], f32::MAX, -f32::MAX, 0.));
        assert!(!check([0., 2., 1.], 0., 0., tiny));
        // Small pose 172. The unrounded normal x lies 1/3 ULP above mid.
        let [u, v, m] = [1057890479,1057890478,1057890478].map(f32::from_bits);
        assert!(check([0., 3., 2.], u, v, m));
        assert!(!check([0., 3., 2.], u, v, next(m, 1)));
    }

    #[test]
    fn rounding_only_applies_to_normals_without_a_change_of_source() {
        let mesh = Mesh::empty_internal();
        let a = MeshInstance::new(&mesh);
        let pos = [[0.,0.,0.], [3.,0.,0.], [2.,0.,0.], [0.,1.,0.]];
        let values = [1057890479,1057890478,1057890478,1057890478].map(f32::from_bits);
        let run = |channels: [VertexChannels;4], different_source: bool| {
            let mut triangles = [[0,1,2], [1,0,3]];
            let mut sources = [0, u32::from(different_source)].map(|face| TriangleProvenance {
                operand: BooleanOperand::A, source_triangle: face, material_id: None,
            });
            retriangulate(a, a, &pos, &mut triangles, &mut sources, &channels, [false;2])
        };
        let normal = |v| VertexChannels { normal: Some([v,0.,0.]), ..Default::default() };
        assert!(run(values.map(normal), false).is_ok());
        let mut changed = values.map(normal);
        changed[2] = normal(values[0]);
        assert!(run(changed, false).is_err());
        assert!(run(values.map(normal), true).is_err());
        assert!(run(values.map(|v| VertexChannels { tex_coord_0: Some([v,0.]), ..Default::default() }), false).is_err());
        assert!(run(values.map(|v| VertexChannels { color_0: Some([0.,0.,v,1.]), ..Default::default() }), false).is_err());
        assert!(run(values.map(|v| VertexChannels { tangent: Some([v,0.,0.,1.]), ..Default::default() }), false).is_err());
        assert!(run(values.map(|v| VertexChannels { tangent: Some([1.,0.,0.,v]), ..Default::default() }), false).is_err());
    }

    #[test]
    fn rounded_disk_preserves_fields_materials_and_nonzero_slivers() {
        let mesh = Mesh::empty_internal();
        let instance = MeshInstance::new(&mesh);
        let vertices = [[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [0., 2., 0.]];
        let original = [[0, 1, 2], [1, 0, 3]];
        let owners = [11, 22].map(|face| TriangleProvenance {
            operand: BooleanOperand::A, source_triangle: face, material_id: Some(face),
        });
        let uv = |u| VertexChannels { tex_coord_0: Some([u, 0.]), ..Default::default() };
        let run = |vertices: &[[f32; 3]], channels: &[VertexChannels]| {
            let (mut tris, mut source) = (original, owners);
            retriangulate(instance, instance, vertices, &mut tris, &mut source, channels, [false; 2])?;
            Ok::<_, Error>((tris, source))
        };
        let fields = [uv(0.), uv(2.), uv(1.), uv(0.)];
        assert_eq!(run(&vertices, &fields).unwrap(), ([[1, 2, 3], [2, 0, 3]], [owners[1]; 2]));
        let mut incompatible = fields;
        incompatible[2] = uv(0.25);
        assert!(matches!(run(&vertices, &incompatible), Err(Error::InvalidOutput(_))));
        // This UV is absent from the final mesh because one output vertex
        // lacks it. It imposes no interpolation constraint on the flip.
        incompatible[3] = VertexChannels::default();
        assert!(run(&vertices, &incompatible).is_ok());
        let mut sliver = vertices;
        sliver[2][1] = f32::from_bits(1);
        assert_eq!(run(&sliver, &fields).unwrap(), (original, owners));
    }
}
