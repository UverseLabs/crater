//! The exact Surface Boolean with vertex channels and with the
//! `OrientedSheet` fill rule (Section 26 of
//! `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`).
//!
//! Vertex channels: the output geometry is the channel-free output, bit for
//! bit; source vertices keep their transformed channels; a generated vertex
//! carries the exact barycentric interpolation of one source triangle that
//! uses it, rounded once, at every scale (checked against an independent f64
//! interpolation), and the result is the unit result scaled at powers of two
//! and close to it at any other scale.
//!
//! `OrientedSheet`: the nearest oriented triangle decides, exactly.

use crater::primitives::{cube, deformed_sphere, sheet, uv_sphere};
use crater::TopologyReport;
use crater::{
    Backend, BooleanOperand, BooleanOperation, BooleanRequest, BooleanResult, Engine, FillRule,
    Mat4, Mesh, MeshAttributes, MeshInstance, Quat, Vec3,
};

/// Closed and consistently oriented. An exact result may hold facets whose
/// rounded f32 area is zero; they change neither parity nor volume.
fn closed(report: &TopologyReport) -> bool {
    report.boundary_edges == 0 && report.non_manifold_edges == 0 && report.orientation_conflicts == 0
}

const OPERATIONS: [BooleanOperation; 3] = [
    BooleanOperation::Difference,
    BooleanOperation::Union,
    BooleanOperation::Intersection,
];

fn request(operation: BooleanOperation) -> BooleanRequest {
    BooleanRequest {
        operation,
        backend: Backend::Cpu,
        ..BooleanRequest::default()
    }
}

#[test]
fn generated_uv_preserves_underflow_sign_and_canonical_exact_zero() {
    let unit = cube(2.0).unwrap();
    let smallest = f32::from_bits(1);
    let make_box = |bounds: [[f32; 2]; 3], varying: bool| {
        let positions: Vec<[f32; 3]> = unit.vertices().iter().map(|v| {
            std::array::from_fn(|axis| bounds[axis][usize::from(v[axis] > 0.0)])
        }).collect();
        let uvs = positions.iter().map(|p| {
            [0.0, if varying && p[0] < 0.0 { -smallest } else { smallest }]
        }).collect();
        Mesh::new_with_attributes(
            positions,
            unit.triangles().to_vec(),
            MeshAttributes { tex_coords_0: Some(uvs), ..Default::default() },
            None,
        ).unwrap()
    };
    let a = make_box([[-1.0, 1.0]; 3], true);
    for sign in [-1.0_f32, 1.0] {
        let delta = sign * 2.0_f32.powi(-100);
        let b = make_box([[delta, 0.75], [-0.625, 0.5], [-1.5, 1.5]], false);
        let cut = Engine::default().boolean(&a, &b, request(BooleanOperation::Intersection)).unwrap();
        assert!(closed(&cut.diagnostics.output));
        let uvs = cut.mesh.attributes().tex_coords_0.as_ref().unwrap();
        let mut underflow_samples = 0;
        for (p, uv) in cut.mesh.vertices().iter().zip(uvs) {
            assert_eq!(uv[0].to_bits(), 0);
            if p[0] == delta && !a.vertices().contains(p) && !b.vertices().contains(p) {
                // On A the exact value is x * 2^-149 = +/-2^-249. B's field
                // is +2^-149, so a zero-valued UV here also identifies A.
                assert_eq!(uv[1].to_bits(), (sign * 0.0).to_bits());
                underflow_samples += 1;
            }
        }
        assert_eq!(underflow_samples, 8);
    }
}

#[test]
fn finite_sheet_on_zero_y_emits_positive_zero_cut_positions() {
    let solid = cube(2.0).unwrap();
    let plane = sheet(6.0).unwrap();
    let cut = Engine::default().boolean(
        &solid, &plane, sheet_request(BooleanOperation::Intersection),
    ).unwrap();
    assert!(closed(&cut.diagnostics.output));
    let mut cap_vertices = 0;
    for p in cut.mesh.vertices() {
        if p[1] == 0.0 {
            // The cube has y=+/-1, and the finite sheet's corners are outside
            // the cube. Every point on this output cap is a generated cut.
            assert_eq!(p[1].to_bits(), 0);
            cap_vertices += 1;
        }
    }
    assert!(cap_vertices > 0);
}

/// Every channel, smooth but not affine, so interpolation is visible.
fn with_channels(mesh: &Mesh) -> Mesh {
    let vertices = mesh.vertices();
    let normals = vertices
        .iter()
        .map(|&v| Vec3::from(v).normalize_or_zero().to_array())
        .collect();
    let tangents = vertices
        .iter()
        .map(|&v| {
            let p = Vec3::from(v).normalize_or_zero();
            let t = Vec3::Y.cross(p).normalize_or_zero();
            [t.x, t.y, t.z, if p.z >= 0.0 { 1.0 } else { -1.0 }]
        })
        .collect();
    let tex_coords = vertices
        .iter()
        .map(|&v| {
            let p = Vec3::from(v).normalize_or_zero();
            [0.5 + p.x.atan2(p.z) / std::f32::consts::TAU, 0.5 + 0.5 * p.y]
        })
        .collect();
    let colors = vertices
        .iter()
        .map(|&v| {
            let p = Vec3::from(v).normalize_or_zero();
            [p.x * p.x, p.y * p.y, p.z * p.z, 1.0]
        })
        .collect();
    Mesh::new_with_attributes(
        vertices.to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(tex_coords),
            colors_0: Some(colors),
        },
        None,
    )
    .unwrap()
}

fn scaled(mesh: &Mesh, scale: f32) -> Mesh {
    Mesh::new_with_attributes(
        mesh.vertices()
            .iter()
            .map(|&v| (Vec3::from(v) * scale).to_array())
            .collect(),
        mesh.triangles().to_vec(),
        mesh.attributes().clone(),
        None,
    )
    .unwrap()
}

fn plain(mesh: &Mesh) -> Mesh {
    Mesh::new(mesh.vertices().to_vec(), mesh.triangles().to_vec()).unwrap()
}

fn poses(scale: f32) -> Vec<Mat4> {
    (0..4)
        .map(|index| {
            let step = index as f32;
            Mat4::from_rotation_translation(
                Quat::from_axis_angle(Vec3::new(0.3, 1.0, -0.2).normalize(), 0.37 * step),
                (Vec3::new(0.55, 0.08, 0.02) + Vec3::new(0.013, -0.021, 0.017) * step) * scale,
            )
        })
        .collect()
}

/// f64 barycentric interpolation of a source triangle's channel at `point`
/// (least squares in the triangle's plane), the independent reference.
fn reference<const N: usize>(
    corners: [Vec3; 3],
    values: [[f32; N]; 3],
    point: Vec3,
) -> [f64; N] {
    let [a, b, c] = corners.map(|v| v.as_dvec3());
    let p = point.as_dvec3();
    let (e0, e1, ep) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (e0.dot(e0), e0.dot(e1), e1.dot(e1));
    let (d20, d21) = (ep.dot(e0), ep.dot(e1));
    let denominator = d00 * d11 - d01 * d01;
    let v = (d11 * d20 - d01 * d21) / denominator;
    let w = (d00 * d21 - d01 * d20) / denominator;
    let u = 1.0 - v - w;
    std::array::from_fn(|k| {
        u * f64::from(values[0][k]) + v * f64::from(values[1][k]) + w * f64::from(values[2][k])
    })
}

/// Checks the channel contract of one result: every output vertex's
/// channels equal the f64 interpolation (then the operand's channel
/// transform, here a rotation) of at least one source triangle whose output
/// triangle uses it, within a tolerance relative to the channel values only.
fn check_interpolation(
    result: &BooleanResult,
    meshes: [(&Mesh, Mat4); 2],
    label: &str,
) {
    let provenance = result.triangle_provenance.as_deref().expect("provenance");
    let mesh = &result.mesh;
    let attributes = mesh.attributes();
    let uvs = attributes.tex_coords_0.as_ref().expect("uvs survive");
    let colors = attributes.colors_0.as_ref().expect("colors survive");
    let normals = attributes.normals.as_ref().expect("normals survive");
    let mut satisfied = vec![false; mesh.vertex_count()];
    for (triangle, source) in mesh.triangles().iter().zip(provenance) {
        let (operand_mesh, transform) = match source.operand {
            BooleanOperand::A => meshes[0],
            BooleanOperand::B => meshes[1],
        };
        let indices = operand_mesh.triangles()[source.source_triangle as usize];
        let corners = indices.map(|v| transform.transform_point3(operand_mesh.vertex(v)));
        let source_attributes = operand_mesh.attributes();
        let rotation = glam::Mat3::from_mat4(transform);
        let scale = rotation.x_axis.length();
        for &vertex in triangle {
            let point = Vec3::from(mesh.vertices()[vertex as usize]);
            let uv = reference(
                corners,
                indices.map(|v| source_attributes.tex_coords_0.as_ref().unwrap()[v as usize]),
                point,
            );
            let color = reference(
                corners,
                indices.map(|v| source_attributes.colors_0.as_ref().unwrap()[v as usize]),
                point,
            );
            let normal = reference(
                corners,
                indices.map(|v| source_attributes.normals.as_ref().unwrap()[v as usize]),
                point,
            );
            let normal = (rotation
                * Vec3::new(normal[0] as f32, normal[1] as f32, normal[2] as f32)
                / scale)
                .normalize_or_zero();
            let close = |actual: &[f32], expected: &[f64]| {
                actual
                    .iter()
                    .zip(expected)
                    .all(|(&a, &e)| (f64::from(a) - e).abs() <= 2.0e-5)
            };
            if close(&uvs[vertex as usize], &uv)
                && close(&colors[vertex as usize], &color)
                && close(
                    &normals[vertex as usize],
                    &normal.to_array().map(f64::from),
                )
            {
                satisfied[vertex as usize] = true;
            }
        }
    }
    let failing = satisfied.iter().filter(|&&ok| !ok).count();
    assert_eq!(failing, 0, "{label}: {failing} vertices off every incident source interpolation");
}

#[test]
fn vertex_channel_geometry_is_the_channel_free_result() {
    let body = with_channels(&deformed_sphere(1.0, 48, 24).unwrap());
    let cutter = with_channels(&uv_sphere(0.82, 40, 20).unwrap());
    let (body_plain, cutter_plain) = (plain(&body), plain(&cutter));
    let engine = Engine::default();
    for (index, pose) in poses(1.0).into_iter().enumerate() {
        for operation in OPERATIONS {
            let label = format!("pose {index} {operation:?}");
            let with = engine
                .boolean_instances(
                    MeshInstance::new(&body),
                    MeshInstance::with_transform(&cutter, pose),
                    request(operation),
                )
                .unwrap();
            let without = engine
                .boolean_instances(
                    MeshInstance::new(&body_plain),
                    MeshInstance::with_transform(&cutter_plain, pose),
                    request(operation),
                )
                .unwrap();
            assert!(!with.diagnostics.approximate, "{label}");
            assert_eq!(with.mesh.vertices(), without.mesh.vertices(), "{label}");
            assert_eq!(with.mesh.triangles(), without.mesh.triangles(), "{label}");
            assert_eq!(with.diagnostics.output, without.diagnostics.output, "{label}");
            assert_eq!(
                with.triangle_provenance, without.triangle_provenance,
                "{label}"
            );
            assert!(closed(&with.diagnostics.output), "{label}");
            check_interpolation(
                &with,
                [(&body, Mat4::IDENTITY), (&cutter, pose)],
                &label,
            );
        }
    }
}

/// At every scale the channels are the exact interpolation, so they match
/// the f64 reference; at powers of two the whole result is the unit result
/// scaled, bit for bit; at other scales the channels of equal-topology
/// results stay within 1e-5 of the unit result.
#[test]
fn vertex_channels_are_scale_correct_at_every_scale() {
    let body = with_channels(&deformed_sphere(1.0, 48, 24).unwrap());
    let cutter = with_channels(&uv_sphere(0.82, 40, 20).unwrap());
    let engine = Engine::default();
    let run = |scale: f32| {
        let (body, cutter) = (scaled(&body, scale), scaled(&cutter, scale));
        poses(scale)
            .into_iter()
            .flat_map(|pose| {
                OPERATIONS.map(|operation| {
                    let result = engine
                        .boolean_instances(
                            MeshInstance::new(&body),
                            MeshInstance::with_transform(&cutter, pose),
                            request(operation),
                        )
                        .unwrap();
                    check_interpolation(
                        &result,
                        [(&body, Mat4::IDENTITY), (&cutter, pose)],
                        &format!("scale {scale:e} {operation:?}"),
                    );
                    result
                })
            })
            .collect::<Vec<_>>()
    };
    let unit = run(1.0);
    for scale in [2.0_f32.powi(-20), 2.0_f32.powi(30), 1.0e-6, 3.7, 1.0e3, 0.3] {
        let power_of_two = scale.log2().fract() == 0.0;
        let mut compared = 0;
        for (index, (result, unit)) in run(scale).iter().zip(&unit).enumerate() {
            let label = format!("scale {scale:e} call {index}");
            if power_of_two {
                let expected: Vec<[f32; 3]> = unit
                    .mesh
                    .vertices()
                    .iter()
                    .map(|&v| (Vec3::from(v) * scale).to_array())
                    .collect();
                assert_eq!(result.mesh.vertices(), expected.as_slice(), "{label}");
                assert_eq!(result.mesh.triangles(), unit.mesh.triangles(), "{label}");
                assert_eq!(result.mesh.attributes(), unit.mesh.attributes(), "{label}");
                compared += 1;
                continue;
            }
            // Other scales round positions differently, so the meshes need
            // not share indices: match each vertex to the unit vertex at the
            // same (unscaled) position and compare channels there.
            let (left, right) = (result.mesh.attributes(), unit.mesh.attributes());
            let unit_points: Vec<Vec3> = unit.mesh.vertices().iter().map(|&v| Vec3::from(v)).collect();
            let mut matched = 0;
            for (vertex, &position) in result.mesh.vertices().iter().enumerate() {
                let position = Vec3::from(position) / scale;
                let Some((nearest, distance)) = unit_points
                    .iter()
                    .enumerate()
                    .map(|(index, point)| (index, point.distance(position)))
                    .min_by(|x, y| x.1.total_cmp(&y.1))
                else {
                    continue;
                };
                if distance > 1.0e-6 {
                    continue;
                }
                matched += 1;
                let pairs: [(&[f32], &[f32]); 4] = [
                    (&left.normals.as_ref().unwrap()[vertex], &right.normals.as_ref().unwrap()[nearest]),
                    (&left.tangents.as_ref().unwrap()[vertex], &right.tangents.as_ref().unwrap()[nearest]),
                    (&left.tex_coords_0.as_ref().unwrap()[vertex], &right.tex_coords_0.as_ref().unwrap()[nearest]),
                    (&left.colors_0.as_ref().unwrap()[vertex], &right.colors_0.as_ref().unwrap()[nearest]),
                ];
                for (a, b) in pairs {
                    let worst = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                    assert!(worst <= 1.0e-5, "{label} vertex {vertex}: channels differ by {worst}");
                }
            }
            assert!(
                matched * 10 >= result.mesh.vertex_count() * 9,
                "{label}: matched {matched} of {}",
                result.mesh.vertex_count()
            );
            compared += 1;
        }
        assert!(compared >= 6, "scale {scale:e}: only {compared} comparable results");
    }
}

/// A channel only one operand carries survives only while the output holds
/// no vertex of the other operand.
#[test]
fn a_channel_of_one_operand_survives_only_without_the_other() {
    let body = with_channels(&deformed_sphere(1.0, 48, 24).unwrap());
    let cutter = plain(&uv_sphere(0.82, 40, 20).unwrap());
    let engine = Engine::default();
    let crossing = engine
        .boolean_instances(
            MeshInstance::new(&body),
            MeshInstance::translated(&cutter, Vec3::new(0.55, 0.08, 0.02)),
            request(BooleanOperation::Difference),
        )
        .unwrap();
    assert_eq!(crossing.mesh.attributes(), &MeshAttributes::default());
    let apart = engine
        .boolean_instances(
            MeshInstance::new(&body),
            MeshInstance::translated(&cutter, Vec3::new(5.0, 0.0, 0.0)),
            request(BooleanOperation::Difference),
        )
        .unwrap();
    // Untouched, the body's channels pass through the identity channel
    // transform (normals and tangent directions renormalised).
    let (kept, source) = (apart.mesh.attributes(), body.attributes());
    assert_eq!(kept.tex_coords_0, source.tex_coords_0);
    assert_eq!(kept.colors_0, source.colors_0);
    for (left, right) in [
        (kept.normals.as_ref().unwrap().as_flattened(), source.normals.as_ref().unwrap().as_flattened()),
        (kept.tangents.as_ref().unwrap().as_flattened(), source.tangents.as_ref().unwrap().as_flattened()),
    ] {
        assert_eq!(left.len(), right.len());
        assert!(left.iter().zip(right).all(|(a, b)| (a - b).abs() <= 1.0e-6));
    }
}

fn sheet_request(operation: BooleanOperation) -> BooleanRequest {
    BooleanRequest {
        fill_rule_b: FillRule::OrientedSheet,
        ..request(operation)
    }
}

/// The sheet's side is decided by the nearest oriented triangle, exactly: a
/// cube cut by a tilted sheet keeps the part behind the sheet's winding
/// normal for Intersection and the rest for Difference; the two volumes add
/// up to the cube's, and both results are closed.
#[test]
fn oriented_sheet_splits_a_volume_exactly() {
    let solid = cube(2.0).unwrap();
    let cutter = sheet(6.0).unwrap();
    let engine = Engine::default();
    for (index, angle) in [0.0_f32, 0.3, -0.7, 1.2].into_iter().enumerate() {
        let pose = Mat4::from_rotation_translation(
            Quat::from_axis_angle(Vec3::new(1.0, 0.2, -0.4).normalize(), angle),
            Vec3::new(0.1, 0.17 * index as f32 - 0.2, -0.05),
        );
        let run = |operation| {
            engine
                .boolean_instances(
                    MeshInstance::new(&solid),
                    MeshInstance::with_transform(&cutter, pose),
                    sheet_request(operation),
                )
                .unwrap()
        };
        let difference = run(BooleanOperation::Difference);
        let intersection = run(BooleanOperation::Intersection);
        for (name, result) in [("difference", &difference), ("intersection", &intersection)] {
            assert!(!result.diagnostics.approximate);
            assert!(
                closed(&result.diagnostics.output),
                "pose {index} {name}: {:#?}",
                result.diagnostics.output
            );
        }
        let total = difference.diagnostics.output.absolute_volume()
            + intersection.diagnostics.output.absolute_volume();
        assert!((total - 8.0).abs() < 1.0e-5, "pose {index}: {total}");
        // The sheet's winding normal is +y in its frame; the intersection
        // is the part on the negative side.
        let normal = pose.transform_vector3(Vec3::Y);
        let offset = pose.transform_point3(Vec3::ZERO);
        let side = |v: &[f32; 3]| (Vec3::from(*v) - offset).dot(normal);
        assert!(intersection.mesh.vertices().iter().all(|v| side(v) <= 1.0e-5), "pose {index}");
        assert!(difference.mesh.vertices().iter().all(|v| side(v) >= -1.0e-5), "pose {index}");
    }
}

/// A folded (non-planar) sheet: every sample's side comes from its nearest
/// facet, including near the fold where both facets are almost as near.
/// The result matches the analytic split of the cube by the two half-planes.
#[test]
fn folded_oriented_sheet_uses_the_nearest_facet() {
    // Two half-planes meeting at x = 0 along z, folded upwards by 45 degrees
    // on the right, winding normals pointing up (+y side outside).
    let w = 4.0_f32;
    let cutter = Mesh::new(
        vec![
            [-w, 0.0, -w],
            [0.0, 0.0, -w],
            [0.0, 0.0, w],
            [-w, 0.0, w],
            [w, w, -w],
            [w, w, w],
        ],
        vec![[0, 2, 1], [0, 3, 2], [1, 5, 4], [1, 2, 5]],
    )
    .unwrap();
    let solid = cube(2.0).unwrap();
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean_instances(
                MeshInstance::translated(&solid, Vec3::new(0.0, 0.5, 0.0)),
                MeshInstance::new(&cutter),
                sheet_request(operation),
            )
            .unwrap()
    };
    let intersection = run(BooleanOperation::Intersection);
    let difference = run(BooleanOperation::Difference);
    // Inside is below the fold: the cube [-1,1] x [-0.5,1.5] x [-1,1] below
    // y = 0 (x < 0) and below y = x (x > 0): 2 * (0.5 * 1 + 0.5 * (0.5 + 1.5) / 2 ... )
    // computed by integrating over x: x in [-1, 0]: height 0.5; x in [0, 1]:
    // height 0.5 + x. Times depth 2.
    let expected_inside = 2.0 * (0.5 + (0.5 + 0.5 * 1.0));
    let inside = intersection.diagnostics.output.absolute_volume();
    assert!((inside - expected_inside).abs() < 1.0e-5, "inside {inside}");
    let outside = difference.diagnostics.output.absolute_volume();
    assert!((outside - (8.0 - expected_inside)).abs() < 1.0e-5, "outside {outside}");
    assert!(closed(&intersection.diagnostics.output));
    assert!(closed(&difference.diagnostics.output));
}

/// The sheet as operand A (with an even-odd cutter): A's region is behind
/// the sheet, so a sphere cutter's part behind the sheet is the
/// intersection.
#[test]
fn oriented_sheet_as_the_first_operand() {
    let cutter = sheet(6.0).unwrap();
    let ball = uv_sphere(0.8, 48, 24).unwrap();
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean_instances(
                MeshInstance::new(&cutter),
                MeshInstance::translated(&ball, Vec3::new(0.0, 0.3, 0.0)),
                BooleanRequest {
                    fill_rule_a: FillRule::OrientedSheet,
                    ..request(operation)
                },
            )
            .unwrap()
    };
    let ball_volume = ball.topology_report().absolute_volume();
    let intersection = run(BooleanOperation::Intersection);
    let inside = intersection.diagnostics.output.absolute_volume();
    assert!(
        closed(&intersection.diagnostics.output),
        "{:#?} {} vertices {} triangles",
        intersection.diagnostics.output,
        intersection.mesh.vertex_count(),
        intersection.mesh.triangles().len()
    );
    assert!(inside > 0.0 && inside < 0.5 * ball_volume, "{inside} of {ball_volume}");
}

/// Triangles as corner records (position bits and every channel's bits),
/// each rotated to start at its smallest corner, sorted: equal for equal
/// meshes whatever their vertex order.
#[cfg(feature = "gpu-core")]
fn canonical(mesh: &Mesh) -> Vec<[Vec<u32>; 3]> {
    let attributes = mesh.attributes();
    let corner = |vertex: usize| -> Vec<u32> {
        let mut bits: Vec<u32> = mesh.vertices()[vertex].iter().map(|x| x.to_bits()).collect();
        if let Some(normals) = &attributes.normals {
            bits.extend(normals[vertex].iter().map(|x| x.to_bits()));
        }
        if let Some(tangents) = &attributes.tangents {
            bits.extend(tangents[vertex].iter().map(|x| x.to_bits()));
        }
        if let Some(tex_coords) = &attributes.tex_coords_0 {
            bits.extend(tex_coords[vertex].iter().map(|x| x.to_bits()));
        }
        if let Some(colors) = &attributes.colors_0 {
            bits.extend(colors[vertex].iter().map(|x| x.to_bits()));
        }
        bits
    };
    let mut triangles: Vec<[Vec<u32>; 3]> = mesh
        .triangles()
        .iter()
        .map(|triangle| {
            let corners = triangle.map(|vertex| corner(vertex as usize));
            let first = (0..3).min_by(|&i, &j| corners[i].cmp(&corners[j])).unwrap();
            [0, 1, 2].map(|k| corners[(first + k) % 3].clone())
        })
        .collect();
    triangles.sort();
    triangles
}

/// gpu-cpu and gpu-only return the cpu-only result for vertex channels and
/// for an `OrientedSheet` operand: the same triangles, positions and
/// channels, bit for bit (gpu-only may order its vertices differently).
#[cfg(feature = "gpu-core")]
#[test]
fn gpu_lanes_equal_the_cpu_lane_for_channels_and_sheets() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    let engine = Engine::default();
    let body = with_channels(&deformed_sphere(1.0, 48, 24).unwrap());
    let cutter = with_channels(&uv_sphere(0.82, 40, 20).unwrap());
    let solid = cube(2.0).unwrap();
    let blade = sheet(6.0).unwrap();
    let mut cases: Vec<(String, MeshInstance<'_>, MeshInstance<'_>, BooleanRequest)> = Vec::new();
    for (index, pose) in poses(1.0).into_iter().enumerate().take(3) {
        for operation in OPERATIONS {
            cases.push((
                format!("channels pose {index} {operation:?}"),
                MeshInstance::new(&body),
                MeshInstance::with_transform(&cutter, pose),
                request(operation),
            ));
        }
    }
    for (index, angle) in [0.3_f32, -0.7].into_iter().enumerate() {
        let pose = Mat4::from_rotation_translation(
            Quat::from_axis_angle(Vec3::new(1.0, 0.2, -0.4).normalize(), angle),
            Vec3::new(0.1, 0.17 * index as f32 - 0.2, -0.05),
        );
        for operation in OPERATIONS {
            cases.push((
                format!("sheet pose {index} {operation:?}"),
                MeshInstance::new(&solid),
                MeshInstance::with_transform(&blade, pose),
                sheet_request(operation),
            ));
        }
    }
    for (label, a, b, cpu_request) in cases {
        let cpu = engine.boolean_instances(a, b, cpu_request).unwrap();
        let reference = canonical(&cpu.mesh);
        let gpu_request = BooleanRequest {
            backend: Backend::Gpu,
            ..cpu_request
        };
        let host = gpu.boolean_instances_blocking(a, b, gpu_request).unwrap();
        assert!(!host.diagnostics.approximate, "{label} gpu-cpu");
        assert_eq!(host.mesh.vertices(), cpu.mesh.vertices(), "{label} gpu-cpu vertices");
        assert_eq!(host.mesh.triangles(), cpu.mesh.triangles(), "{label} gpu-cpu triangles");
        assert_eq!(host.mesh.attributes(), cpu.mesh.attributes(), "{label} gpu-cpu channels");
        let preview = gpu
            .prepare_surface_preview_instances_blocking(a, b, gpu_request)
            .unwrap();
        let baked = gpu.materialize_surface_preview_blocking(preview).unwrap();
        assert!(canonical(&baked.mesh) == reference, "{label} gpu-only");
    }
}

/// Transfer a crossing cut through words, draw it, and bake its attributes.
/// A readback of the drawn buffers contains indexed positions only.
#[cfg(feature = "gpu-core")]
#[test]
fn worker_payload_preserves_patch_channels_and_drawn_geometry() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    let body = with_channels(&cube(2.0).unwrap());
    let cutter = with_channels(&uv_sphere(0.82, 24, 12).unwrap());
    let a = MeshInstance::new(&body);
    let b = MeshInstance::translated(&cutter, Vec3::new(0.6, 0.1, 0.02));
    let engine = Engine::default();
    let req = request(BooleanOperation::Difference);
    let expected = engine.boolean_instances(a, b, req).unwrap();
    let draw = |words| {
        let payload = crater::SurfacePreviewPayload::from_words(words);
        gpu.prepare_surface_preview_from_payload(a, b, req, &payload)
    };
    let words = engine.surface_preview_payload_instances(a, b, req).unwrap().into_words();
    let channel_words = words[13] as usize;
    assert!(words[11] > 0 && channel_words > 0, "fixture must cut attributed triangles");
    let drawn = gpu.readback_surface_preview_blocking(draw(words.clone()).unwrap()).unwrap();
    assert!(canonical(&drawn) == canonical(&plain(&expected.mesh)));
    let baked = gpu.materialize_surface_preview_blocking(draw(words.clone()).unwrap()).unwrap();
    assert!(canonical(&baked.mesh) == canonical(&expected.mesh));
    assert_eq!(baked.triangle_provenance.as_deref(), expected.triangle_provenance.as_deref());
    eprintln!("worker payload geometry and channels: {:?}", baked.mesh.fingerprint());

    let channel_start = words.len() - channel_words;
    let mut malformed = words.clone();
    malformed[channel_start] |= 1 << 31;
    assert!(draw(malformed).is_err());
    let mut truncated = words.clone();
    truncated.pop();
    assert!(draw(truncated).is_err());

    // Version 2 has no channel tail. Archived words remain drawable and
    // materialize the indexed geometry available in that version.
    let mut legacy = words[..channel_start].to_vec();
    legacy[1] = 2;
    legacy[13] = 0;
    let baked_legacy = gpu.materialize_surface_preview_blocking(draw(legacy).unwrap()).unwrap();
    assert!(canonical(&baked_legacy.mesh) == canonical(&plain(&expected.mesh)));
}

#[test]
fn finite_oriented_sheet_cannot_supply_the_entire_cut() {
    let body = cube(2.0).unwrap();
    let blade = sheet(2.5).unwrap();
    let engine = Engine::default();
    for offset in [0.75, 4.0] {
        let blade = MeshInstance::translated(&blade, Vec3::new(offset, 0.0, 0.0));
        for (a, b, first) in [
            (MeshInstance::new(&body), blade, false),
            (blade, MeshInstance::new(&body), true),
        ] {
            let request = BooleanRequest {
                fill_rule_a: if first { FillRule::OrientedSheet } else { FillRule::EvenOdd },
                fill_rule_b: if first { FillRule::EvenOdd } else { FillRule::OrientedSheet },
                ..request(BooleanOperation::Intersection)
            };
            #[cfg(feature = "gpu-core")]
            assert!(matches!(
                engine.surface_preview_payload_instances(a, b, request),
                Err(crater::Error::UnsupportedSheetExtent)
            ));
            match engine.boolean_instances(a, b, request) {
                Err(crater::Error::UnsupportedSheetExtent) => {}
                Err(error) => panic!("unexpected error: {error}"),
                Ok(result) => panic!("finite sheet at {offset}, first={first}: {:#?}", result.diagnostics.output),
            }
        }
    }
}

/// Two parallel sheets with identical winding introduce a nearest-facet
/// switch halfway between the layers. Neither layer contains that boundary.
#[test]
fn parallel_oriented_layers_cannot_supply_the_nearest_facet_switch() {
    let layer = sheet(6.0).unwrap();
    let vertices = [-0.5, 0.5].into_iter().flat_map(|y| {
        layer.vertices().iter().map(move |&[x, _, z]| [x, y, z])
    }).collect();
    let mut faces = layer.triangles().to_vec();
    faces.extend(layer.triangles().iter().map(|f| f.map(|i| i + 4)));
    let layers = Mesh::new(vertices, faces).unwrap();
    let result = Engine::default().boolean(
        &cube(2.0).unwrap(), &layers, sheet_request(BooleanOperation::Intersection),
    );
    assert!(matches!(result, Err(crater::Error::UnsupportedSheetExtent)));
}

#[test]
fn spanning_height_chart_retains_the_analytic_cut() {
    // Four distinct supporting planes. Over [-1,1]^2 the mean height
    // is 0.25 * mean(|x|) + 0.125 * mean(|z|) = 0.1875.
    let mut vertices = Vec::new();
    for z in [-3.0_f32, 0.0, 3.0] {
        for x in [-3.0_f32, 0.0, 3.0] {
            vertices.push([x, 0.25 * x.abs() + 0.125 * z.abs(), z]);
        }
    }
    let mut faces = Vec::new();
    for i in [0, 1, 3, 4] {
        faces.extend([[i, i + 3, i + 1], [i + 1, i + 3, i + 4]]);
    }
    let cutter = Mesh::new(vertices, faces).unwrap();
    let result = Engine::default().boolean(
        &cube(2.0).unwrap(), &cutter, sheet_request(BooleanOperation::Intersection),
    ).unwrap();
    assert!(closed(&result.diagnostics.output));
    assert!((result.diagnostics.output.absolute_volume() - 4.75).abs() < 1.0e-5);
}

#[test]
fn unbounded_sheet_operations_emit_finite_source_fragments() {
    let body = cube(2.0).unwrap();
    let blade = sheet(6.0).unwrap();
    let engine = Engine::default();
    for (operation, a, b, sheet_first) in [
        (BooleanOperation::Union, &body, &blade, false),
        (BooleanOperation::Difference, &blade, &body, true),
    ] {
        let result = engine.boolean(a, b, BooleanRequest {
            fill_rule_a: if sheet_first { FillRule::OrientedSheet } else { FillRule::EvenOdd },
            fill_rule_b: if sheet_first { FillRule::EvenOdd } else { FillRule::OrientedSheet },
            ..request(operation)
        }).unwrap();
        // The retained plane is the 6x6 input with a 2x2 opening. The
        // remaining boundary is the upper (union) or lower (sheet-minus-
        // solid) half of the cube: one 2x2 cap and four 2x1 walls.
        assert_eq!(result.diagnostics.output.boundary_edges, 4);
        assert_eq!(result.diagnostics.output.non_manifold_edges, 0);
        assert!((crater::surface_area(&result.mesh) - 44.0).abs() < 1.0e-5);
        let mesh_bounds = result.mesh.bounds();
        let ys = if sheet_first { [-1.0, 0.0] } else { [0.0, 1.0] };
        assert_eq!(mesh_bounds.min.to_array(), [-3.0, ys[0], -3.0]);
        assert_eq!(mesh_bounds.max.to_array(), [3.0, ys[1], 3.0]);
    }
}

/// Baking a compact draw after its inputs and prepared cache have been dropped
/// preserves both the per-vertex channel intersection and source materials.
#[cfg(feature = "gpu-core")]
#[test]
fn compact_draw_fields_survive_cache_clear_and_operand_drop() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        return;
    };
    for operation in OPERATIONS {
        let (draw, expected) = {
            let shape = cube(2.0).unwrap();
            let left = with_channels(&shape);
            let mut fields = left.attributes().clone();
            fields.colors_0 = None;
            fields.tex_coords_0.as_mut().unwrap()[0][0] = -0.0;
            let right = Mesh::new_with_attributes(
                shape.vertices().to_vec(),
                shape.triangles().to_vec(),
                fields,
                Some(vec![7; shape.triangle_count()]),
            )
            .unwrap();
            let transform = Mat4::from_scale_rotation_translation(
                Vec3::new(-0.84, 0.84, 0.84),
                Quat::from_rotation_z(0.27),
                Vec3::new(0.35, 0.12, -0.08),
            );
            let a = MeshInstance::new(&left);
            let b = MeshInstance::with_transform(&right, transform);
            let request = request(operation);
            let expected = Engine::default().boolean_instances(a, b, request).unwrap();
            let draw = gpu
                .prepare_surface_preview_instances_blocking(
                    a,
                    b,
                    BooleanRequest {
                        backend: Backend::Gpu,
                        ..request
                    },
                )
                .unwrap();
            (draw, expected)
        };
        gpu.clear_cache();
        let actual = gpu.materialize_surface_preview_blocking(draw).unwrap();
        assert_eq!(actual.mesh.fingerprint(), expected.mesh.fingerprint());
        assert_eq!(actual.triangle_provenance, expected.triangle_provenance);
        assert_eq!(actual.diagnostics.output, expected.diagnostics.output);
        let read = actual.stats.gpu_readback.unwrap();
        assert_eq!(read.path, crater::GpuReadbackPath::SurfaceMesh);
        assert_eq!(
            read.copied_bytes,
            expected.mesh.vertex_count() * 16 + expected.mesh.triangle_count() * 12
        );
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn compact_draw_rejects_incompatible_fields_before_upload() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        return;
    };
    let mesh = |vertices, triangles, values: [f32; 4]| {
        Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes {
                tex_coords_0: Some(values.map(|u| [u, 0.0]).to_vec()),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let a = mesh(
        vec![[0., 1., 0.], [4., 1., 0.], [2., 2., 0.], [2., 0., 0.]],
        vec![[0, 1, 2], [1, 0, 3]],
        [0., 0., 67108864., 0.],
    );
    let b = mesh(
        vec![
            [2., 1., -1.],
            [2., 1. + 2.0_f32.powi(-23), 7.],
            [-6., 1. - 2.0_f32.powi(-20), 7.],
            [10., 1. - 2.0_f32.powi(-20), 7.],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        [0.; 4],
    );
    let req = request(BooleanOperation::Intersection);
    for right in [
        MeshInstance::new(&b),
        MeshInstance::with_transform(&b, Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0))),
    ] {
        let a = MeshInstance::new(&a);
        let expected = Engine::default()
            .boolean_instances(a, right, req)
            .err()
            .unwrap()
            .to_string();
        let req = BooleanRequest {
            backend: Backend::Gpu,
            ..req
        };
        assert_eq!(
            gpu.boolean_instances_blocking(a, right, req)
                .err()
                .unwrap()
                .to_string(),
            expected
        );
        assert_eq!(
            gpu.prepare_surface_preview_instances_blocking(a, right, req)
                .err()
                .unwrap()
                .to_string(),
            expected
        );
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn compact_draw_bake_reads_the_current_vertex_buffer() {
    let Ok(gpu) = crater::GpuEngine::new_blocking() else {
        return;
    };
    let left = with_channels(&cube(2.0).unwrap());
    let right = with_channels(&cube(1.5).unwrap());
    let a = MeshInstance::new(&left);
    let b = MeshInstance::translated(&right, Vec3::new(0.75, 0.125, -0.125));
    let req = request(BooleanOperation::Difference);
    let expected = Engine::default().boolean_instances(a, b, req).unwrap();
    let draw = gpu
        .prepare_surface_preview_instances_blocking(
            a,
            b,
            BooleanRequest {
                backend: Backend::Gpu,
                ..req
            },
        )
        .unwrap();
    let mut point = expected.mesh.vertices()[0];
    point[0] += 0.03125;
    let packed: Vec<_> = [point[0], point[1], point[2], 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    gpu.queue()
        .write_buffer(draw.vertex_buffer().unwrap(), 0, &packed);
    let actual = gpu.materialize_surface_preview_blocking(draw).unwrap();
    assert_eq!(
        actual.mesh.vertices()[0].map(f32::to_bits),
        point.map(f32::to_bits)
    );
    assert_eq!(actual.mesh.vertices()[1..], expected.mesh.vertices()[1..]);
    assert_eq!(actual.mesh.triangles(), expected.mesh.triangles());
    assert_eq!(actual.mesh.attributes(), expected.mesh.attributes());
    assert_eq!(actual.triangle_provenance, expected.triangle_provenance);
}
