//! End-to-end checks for the optional surface fit.
use super::*;

fn verify_fit(source: &Mesh, fitted: &MeshSimplifyResult, target: usize) {
    let report = &fitted.report;
    assert_eq!(report.requested_triangle_count, target);
    assert!(report.reached_target());
    assert_eq!(report.achieved_triangle_count, target);
    assert_eq!(fitted.mesh.triangle_count(), target);
    for (reported, actual) in [
        (&report.topology_before, source.topology_report()),
        (&report.topology_after, fitted.mesh.topology_report()),
    ] {
        assert_eq!(reported, &actual);
        assert_eq!(reported.signed_volume.to_bits(), actual.signed_volume.to_bits());
        assert!(actual.is_closed_manifold());
    }
    assert_eq!(report.constraints, SimplifyConstraintSummary::default());
    let rejected = &report.rejections;
    assert_eq!(
        report.candidate_attempts,
        report.accepted_collapses
            + rejected.policy_or_link_condition
            + rejected.triangle_area
            + rejected.normal_deviation
            + rejected.duplicate_facet
            + rejected.target_overshoot
    );
    let mut parent = (0..source.vertex_count()).collect::<Vec<_>>();
    let mut removed_at = vec![None; source.triangle_count()];
    let mut steps = vec![Vec::new(); report.accepted_collapses];
    assert_eq!(report.triangle_removals.len(), source.triangle_count() - target);
    assert!(report.triangle_removals.windows(2).all(|p| p[0].source_triangle < p[1].source_triangle));
    for removal in &report.triangle_removals {
        let slot = &mut removed_at[removal.source_triangle as usize];
        assert!(slot.replace(removal.accepted_collapse).is_none());
        steps[removal.accepted_collapse as usize - 1].push(*removal);
    }
    let root = |mut id: usize, parent: &[usize]| {
        while parent[id] != id {
            id = parent[id];
        }
        id
    };
    for step in steps {
        assert_eq!(step.len(), 2);
        assert_eq!(step[0].reason, step[1].reason);
        let SimplifyTriangleRemovalReason::CollapsedEdge { representative_edge } = step[0].reason;
        let [low, high] = representative_edge.map(|v| v as usize);
        assert!(low < high);
        assert_eq!(parent[low], low);
        assert_eq!(parent[high], high);
        for removal in step {
            let corners = source.triangles()[removal.source_triangle as usize]
                .map(|v| root(v as usize, &parent));
            assert!(corners.contains(&low) && corners.contains(&high));
        }
        parent[high] = low;
    }
    let input = source.attributes();
    let output = fitted.mesh.attributes();
    assert_eq!(input.normals.is_some(), output.normals.is_some());
    assert_eq!(input.tangents.is_some(), output.tangents.is_some());
    assert_eq!(input.tex_coords_0.is_some(), output.tex_coords_0.is_some());
    assert_eq!(input.colors_0.is_some(), output.colors_0.is_some());
    let mut seen = vec![false; source.vertex_count()];
    assert_eq!(fitted.mesh.vertex_count(), report.vertex_provenance.len());
    for (i, group) in report.vertex_provenance.iter().enumerate() {
        assert_eq!(group.output_vertex as usize, i);
        assert_eq!(group.representative_source_vertex, group.source_vertices[0]);
        assert!(group.source_vertices.windows(2).all(|p| p[0] < p[1]));
        for &v in &group.source_vertices {
            assert!(!std::mem::replace(&mut seen[v as usize], true));
            assert_eq!(root(v as usize, &parent), group.representative_source_vertex as usize);
            assert_eq!(report.source_vertex_to_output[v as usize], Some(i as u32));
        }
        let mut weight = 0.0;
        let mut normal = DVec3::ZERO;
        let mut tangent = DVec3::ZERO;
        let mut handedness = 0.0;
        let mut color = [0.0_f64; 4];
        let mut uv = [0.0_f64; 2];
        for w in &group.contributions {
            assert!(w.weight > 0.0 && w.weight.is_finite());
            assert!(group.source_vertices.binary_search(&w.source_vertex).is_ok());
            weight += w.weight;
            let id = w.source_vertex as usize;
            if let Some(values) = &input.normals {
                normal += w.weight * DVec3::from_array(values[id].map(f64::from));
            }
            if let Some(values) = &input.tangents {
                let [x, y, z, sign] = values[id].map(f64::from);
                tangent += w.weight * DVec3::new(x, y, z);
                handedness += w.weight * sign;
            }
            if let Some(values) = &input.colors_0 {
                for (value, channel) in color.iter_mut().zip(values[id]) {
                    *value += w.weight * f64::from(channel);
                }
            }
            if let Some(values) = &input.tex_coords_0 {
                for (axis, value) in uv.iter_mut().enumerate() {
                    *value += w.weight * f64::from(values[w.source_vertex as usize][axis]);
                }
            }
        }
        assert!((weight - 1.0).abs() < 1.0e-12);
        if let Some(values) = &output.normals {
            let actual = DVec3::from_array(values[i].map(f64::from));
            assert!((actual - normal.normalize_or_zero()).length() < 1.0e-6);
        }
        if let Some(values) = &output.tangents {
            let [x, y, z, sign] = values[i].map(f64::from);
            assert!((DVec3::new(x, y, z) - tangent.normalize_or_zero()).length() < 1.0e-6);
            assert_eq!(sign, if handedness < 0.0 { -1.0 } else { 1.0 });
        }
        if let Some(values) = &output.colors_0 {
            for (actual, expected) in values[i].iter().zip(color) {
                assert!((f64::from(*actual) - expected).abs() < 1.0e-6);
            }
        }
        if let Some(values) = &output.tex_coords_0 {
            for (actual, expected) in values[i].iter().zip(uv) {
                assert!((f64::from(*actual) - expected).abs() < 1.0e-6);
            }
        }
    }
    assert!(seen.into_iter().all(|flag| flag));
    for (i, &mapped) in report.source_triangle_to_output.iter().enumerate() {
        assert_eq!(mapped.is_none(), removed_at[i].is_some());
        if let Some(out) = mapped {
            assert_eq!(report.output_triangle_sources[out as usize] as usize, i);
            let ids = source.triangles()[i].map(|v| report.source_vertex_to_output[v as usize].unwrap());
            assert_eq!(fitted.mesh.triangles()[out as usize], ids);
            let before = source.triangles()[i].map(|v| source.vertices()[v as usize]);
            let after = ids.map(|v| fitted.mesh.vertices()[v as usize]);
            assert!(exact::normal_within(before, after, 0.5));
        }
    }
}

#[test]
fn surface_fit_replays_every_mapping_and_weight() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let count = mesh.vertex_count();
    let attributes = MeshAttributes {
        normals: Some((0..count).map(|i| [0.0, 0.125, if i % 2 == 0 { 1.0 } else { -1.0 }]).collect()),
        tangents: Some((0..count).map(|i| [1.0, (i % 5) as f32 * 0.125, 0.0, -1.0]).collect()),
        tex_coords_0: Some((0..count).map(|i| [(i % 7) as f32, (i % 11) as f32]).collect()),
        colors_0: Some((0..count).map(|i| [1.0, (i % 7) as f32 / 8.0, 0.5, 1.0]).collect()),
    };
    let mesh = Mesh::new_with_attributes(
        mesh.vertices().to_vec(), mesh.triangles().to_vec(), attributes,
        Some(vec![7; mesh.triangle_count()]),
    ).unwrap();
    let target = SimplifyTarget::TriangleRatio(0.5);
    let fitted = mesh.simplified_surface(target).unwrap();
    verify_fit(&mesh, &fitted, mesh.triangle_count() / 2);
    assert!(fitted.mesh.triangle_materials().unwrap().iter().all(|&m| m == 7));
    assert_complete_result(&fitted, &mesh.simplified_surface(target).unwrap());
}

#[test]
fn surface_fit_uses_the_same_order_across_worker_counts() {
    let mesh = closed_torus(128, 72);
    let target = SimplifyTarget::TriangleRatio(0.5);
    let result = mesh.simplified_surface(target).unwrap();
    verify_fit(&mesh, &result, mesh.triangle_count() / 2);
    #[cfg(not(target_arch = "wasm32"))]
    for width in [1, 2, 7] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().unwrap();
        let actual = pool.install(|| mesh.simplified_surface(target)).unwrap();
        assert_complete_result(&result, &actual);
        // A public call inside a Rayon worker intentionally runs serially.
        // Exercise the real parallel branch in each pool as well.
        let forced = pool.install(|| {
            surface::fit_surface(&mesh, mesh.triangle_count() / 2, None, true)
        }).unwrap().expect("the closed torus must fit without fallback");
        assert_complete_result(&result, &forced);
    }
}

#[test]
fn surface_fit_preserves_noop_vertices_and_target_errors() {
    let mesh = Mesh::new(
        vec![[0.0; 3], [1.0, 0.0, 0.125], [0.0, 1.0, 0.0625], [-1.0, -1.0, 0.1875]],
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
    ).unwrap();
    for count in [3, 4, 12] {
        let fit = mesh.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
        assert_eq!(fit.report.accepted_collapses, 0);
        assert_channel_bits(Some(mesh.vertices()), Some(fit.mesh.vertices()));
    }
    for target in [
        SimplifyTarget::TriangleCount(0),
        SimplifyTarget::TriangleRatio(f32::NAN),
        SimplifyTarget::TriangleRatio(0.0),
        SimplifyTarget::TriangleRatio(f32::INFINITY),
        SimplifyTarget::TriangleRatio(1.01),
    ] {
        let old = mesh.simplified(MeshSimplifyOptions { target, ..Default::default() }).unwrap_err();
        let actual = mesh.simplified_surface(target).unwrap_err();
        assert_eq!(format!("{old:?}"), format!("{actual:?}"));
    }
}

#[test]
fn surface_fit_rejects_the_positive_area_sliver() {
    let mesh = Mesh::new(
        vec![
            [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-2.0, 0.0, 0.0],
            [0.0, -3.0, 0.0], [0.0, 0.0, -3.0], [0.0, 1.0, 0.0],
            [0.0, -1.0 + f32::EPSILON * 0.5, 0.0],
        ],
        vec![
            [6, 0, 1], [6, 1, 2], [6, 2, 3], [6, 3, 7], [6, 7, 0], [7, 3, 4],
            [7, 4, 0], [5, 1, 0], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 0, 4],
        ],
    ).unwrap();
    let result = mesh.simplified_surface(SimplifyTarget::TriangleCount(10)).unwrap();
    assert_eq!(result.mesh.topology_report().degenerate_triangles, 0);
    assert_eq!(result.report.topology_after, result.mesh.topology_report());
}

#[test]
fn surface_fit_delegates_restricted_inputs_without_changing_the_result() {
    let mut sources = fallback_sources();
    let torus = closed_torus(16, 8);
    sources.push(("material seams", attributed(&torus, true)));
    let mut vertices = torus.vertices().to_vec();
    vertices.push([2.0, 3.0, 4.0]);
    sources.push(("isolated vertex", Mesh::new(vertices, torus.triangles().to_vec()).unwrap()));
    for (name, mesh) in sources {
        let target = SimplifyTarget::TriangleCount(mesh.triangle_count().saturating_sub(2).max(1));
        let regular = mesh.simplified(MeshSimplifyOptions {
            placement: SimplifyPlacement::Unconstrained,
            target,
            ..Default::default()
        });
        let surface = mesh.simplified_surface(target);
        match (regular, surface) {
            (Ok(a), Ok(b)) => assert_complete_result(&a, &b),
            (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{name}"),
            _ => panic!("surface fallback disagreed on {name}"),
        }
    }
}

#[test]
fn surface_fit_uses_both_degeneracy_predicates_on_the_source() {
    // This face clears the public threshold by one bit but fails the
    // simplifier's guard. The whole call must take the ordinary path.
    let baseline = closed_torus(128, 64);
    // The tetrahedron extends into positive x. Keep the torus clear of it
    // so a crossing does not mask the source degeneracy comparison.
    let mut points: Vec<_> = baseline.vertices().iter().map(|&[x, y, z]| [x - 4.0, y, z]).collect();
    let mut faces = baseline.triangles().to_vec();
    let offset = points.len() as u32;
    points.extend([
        [0.0, 0.0, 0.0],
        [499991.0, 4500001.0, 0.0],
        [1000000.0, 9000000.0, 0.0],
        [0.0, 0.0, 9000000.0],
    ]);
    for t in [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]] {
        faces.push(t.map(|v| offset + v));
    }
    let mesh = Mesh::new(points, faces).unwrap();
    let sliver = [offset, offset + 1, offset + 2];
    assert!(!crate::topology::triangle_is_degenerate(&mesh, sliver));
    assert!(triangle_is_degenerate(sliver.map(|v| dposition(&mesh, v))));
    for count in [mesh.triangle_count() - 2, mesh.triangle_count()] {
        let target = SimplifyTarget::TriangleCount(count);
        let original = mesh.simplified(MeshSimplifyOptions {
            target,
            placement: SimplifyPlacement::Unconstrained,
            ..Default::default()
        }).unwrap();
        assert_complete_result(&original, &mesh.simplified_surface(target).unwrap());
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
            let nested = pool.install(|| mesh.simplified_surface(target)).unwrap();
            assert_complete_result(&original, &nested);
        }
    }
}

#[test]
fn surface_fit_keeps_power_of_two_scales_and_high_degree_stars_valid() {
    let original = primitives::uv_sphere(1.0, 192, 6).unwrap();
    let count = original.triangle_count() - 96;
    for scale in [2_f32.powi(-60), 1.0, 2_f32.powi(60)] {
        let source = transformed(&original, scale, [0.0; 3]);
        let reduced = source.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
        verify_fit(&source, &reduced, count);
        assert!(reduced.report.maximum_accepted_quadric_error.is_finite());
        assert!(reduced.report.accumulated_quadric_error.is_finite());
    }
}

fn torus_and_fixed_tetrahedron(height: f32) -> Mesh {
    let torus = closed_torus(96, 40);
    let mut points = torus.vertices().to_vec();
    if height != 0.0 {
        for p in &mut points {
            p[2] += height;
        }
    }
    let mut faces = torus.triangles().to_vec();
    let offset = points.len();
    // A flat tetrahedron cannot lose any faces. A last-bit shift along
    // a fitted normal is visible here even with f32 storage at the origin.
    let scale = 2_f32.powi(60);
    points.extend([
        [0.0, 0.0, 0.0],
        [scale, 0.0, scale / 64.0],
        [0.0, scale, scale / 128.0],
        [-scale, -scale, 3.0 * scale / 128.0],
    ]);
    for t in [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]] {
        faces.push(t.map(|v| offset as u32 + v));
    }
    Mesh::new(points, faces).unwrap()
}

#[test]
fn surface_fit_preserves_input_when_the_torus_crosses_a_fixed_tetrahedron() {
    // The XY torus intersects the three lower faces near the origin.
    // A partial torus reduction must not certify this as an embedding.
    let input = torus_and_fixed_tetrahedron(0.0);
    let base = (input.triangle_count() - 4) as u32;
    for face in base..base + 3 {
        assert!((0..base).any(|i| matches!(
            crate::repair::exact_triangle_contact(&input, i, face), Some((_, true))
        )));
    }
    let target = input.triangle_count() - 512;
    let output = input.simplified_surface(SimplifyTarget::TriangleCount(target)).unwrap();
    assert_eq!(output.report.stop_reason, SimplifyStopReason::NoLegalCollapse);
    assert_eq!(output.report.requested_triangle_count, target);
    assert_eq!(output.report.accepted_collapses, 0);
    assert_eq!(output.mesh.vertices(), input.vertices());
    assert_eq!(output.mesh.triangles(), input.triangles());
}

#[test]
fn surface_fit_leaves_an_unmodified_component_untouched() {
    // Keep the torus below the tetrahedron. Its lower vertex remains
    // at the origin, so even the smallest stored displacement is visible.
    let input = torus_and_fixed_tetrahedron(-2.0);
    let offset = input.vertex_count() - 4;
    let count = input.triangle_count() - 512;
    let output = input.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
    verify_fit(&input, &output, count);
    for v in offset..offset + 4 {
        let index = output.report.source_vertex_to_output[v].unwrap() as usize;
        assert_eq!(input.vertices()[v].map(f32::to_bits), output.mesh.vertices()[index].map(f32::to_bits));
    }
}

#[test]
fn fitted_surface_retains_sharp_tripod_tips() {
    let source = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let mut points = source.vertices().to_vec();
    let mut faces = source.triangles().to_vec();
    let tip = points.len();
    let [a, b, c] = faces.swap_remove(415);
    let [x, y, z] = [a, b, c].map(|v| glam::Vec3::from_array(points[v as usize]));
    let p = (x + y + z) / 3.0 + (y - x).cross(z - x).normalize() * 2.0;
    points.push(p.to_array());
    faces.extend([[a, b, tip as u32], [b, c, tip as u32], [c, a, tip as u32]]);
    let mesh = Mesh::new(points, faces).unwrap();
    let count = mesh.triangle_count() - 400;
    let result = mesh.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
    verify_fit(&mesh, &result, count);
    let kept = result.report.source_vertex_to_output[tip].unwrap() as usize;
    assert_eq!(result.mesh.vertices()[kept].map(f32::to_bits), p.to_array().map(f32::to_bits));
}

#[test]
fn fitted_surface_keeps_a_narrow_recess_open_at_three_depths() {
    // A turned part with two facing lips 0.014 units apart. The end of
    // the slot is much narrower than the edges around the circumference.
    let profile = [
        (0.37, -0.42), (0.73, -0.42), (0.78, -0.37), (0.78, -0.21),
        (0.86, -0.17), (1.17, -0.17), (1.20, -0.142), (1.20, -0.117),
        (1.19, -0.107), (0.89, -0.107), (0.89, -0.093), (1.19, -0.093),
        (1.20, -0.083), (1.20, -0.058), (1.17, -0.03), (0.87, -0.03),
        (0.82, 0.02), (0.82, 0.25), (0.79, 0.28), (0.65, 0.28),
        (0.65, 0.41), (0.62, 0.44), (0.38, 0.44), (0.35, 0.41), (0.35, -0.4),
    ];
    let segments = 104;
    let mut points = Vec::new();
    let mut indices = Vec::new();
    let id = |i: usize, j: usize| ((i % segments) * profile.len() + j % profile.len()) as u32;
    for i in 0..segments {
        let (s, c) = (std::f64::consts::TAU * i as f64 / segments as f64).sin_cos();
        for (j, &(r, z)) in profile.iter().enumerate() {
            points.push([(r * c) as f32, (r * s) as f32, z]);
            let a = id(i, j);
            let b = id(i + 1, j);
            let c = id(i + 1, j + 1);
            let d = id(i, j + 1);
            indices.extend(if (i + j) % 2 != 0 {
                [[a, b, d], [b, c, d]]
            } else {
                [[a, b, c], [a, c, d]]
            });
        }
    }
    let mesh = Mesh::new(points, indices).unwrap();
    for quarter in 1..=3 {
        let count = mesh.triangle_count() * quarter / 4;
        let out = mesh.simplified_surface(SimplifyTarget::TriangleCount(count)).unwrap();
        verify_fit(&mesh, &out, count);
        // Beyond radius 1 the allowed z interval for each lip lies on
        // one side of the slot. Test every portion of every output edge
        // outside that circle, including crossings between its endpoints.
        let mut lower = f64::NEG_INFINITY;
        let mut upper = f64::INFINITY;
        for &face in out.mesh.triangles() {
            let points = face.map(|id| DVec3::from_array(out.mesh.vertices()[id as usize].map(f64::from)));
            for i in 0..3 {
                let p = points[i];
                let v = points[(i + 1) % 3] - p;
                let a = v.x * v.x + v.y * v.y;
                let b = v.x * p.x + v.y * p.y;
                let c = p.x * p.x + p.y * p.y - 1.0;
                let disc = b * b - a * c;
                let mut cuts = [0.0, 0.0, 0.0, 1.0];
                if a > 0.0 && disc > 0.0 {
                    cuts[1] = ((-b - disc.sqrt()) / a).clamp(0.0, 1.0);
                    cuts[2] = ((-b + disc.sqrt()) / a).clamp(0.0, 1.0);
                }
                for pair in cuts.windows(2) {
                    let mid = (pair[0] + pair[1]) * 0.5;
                    if pair[0] == pair[1] || (a * mid + 2.0 * b) * mid + c < 0.0 {
                        continue;
                    }
                    let start = p.z + v.z * pair[0];
                    let end = p.z + v.z * pair[1];
                    if start.max(end) < -0.1 {
                        lower = lower.max(start.max(end));
                    } else {
                        assert!(start.min(end) > -0.1);
                        upper = upper.min(start.min(end));
                    }
                }
            }
        }
        assert!((0.013..0.015).contains(&(upper - lower)), "retained {quarter}/4, z = {lower}, {upper}");
    }
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[test]
fn fitted_prepared_source_can_change_targets_across_worker_contexts() {
    use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(err) => panic!("{err}"),
    };
    let mesh = closed_torus(128, 72);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let worker = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    // A nested call uses serial setup. The fixed source is later reused
    // outside the pool and again inside it, including two passes of replay.
    let mut prepared = worker.install(|| {
        device.prepare_surface_simplifier(&asset, &mesh).unwrap()
    });
    let n = mesh.triangle_count();
    for target in [n / 2, n * 3 / 4, n * 7 / 8, n / 2] {
        let request = SimplifyTarget::TriangleCount(target);
        let expected = surface::fit_surface(&mesh, target, None, false)
            .unwrap().expect("this fixture should use the fitted method");
        let current = prepared.simplify(&asset, request).unwrap();
        let nested = worker.install(|| prepared.simplify(&asset, request).unwrap());
        assert_complete_result(&expected, &current);
        assert_complete_result(&expected, &nested);
    }
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[test]
fn fitted_gpu_links_match_the_cpu_and_invalidate_on_edit() {
    use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
    use crate::gpu_simplify::GpuSimplifyError;
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(err) => panic!("{err}"),
    };
    let torus = closed_torus(96, 48);
    // Buffer identifiers can be reused across independently created devices.
    let other = pollster::block_on(GpuMeshDevice::request()).unwrap();
    let own = device.prepare_mesh(&torus).unwrap();
    let foreign = other.prepare_mesh(&torus).unwrap();
    let mut fitted = device.prepare_surface_simplifier(&own, &torus).unwrap();
    let half = SimplifyTarget::TriangleRatio(0.5);
    assert!(matches!(fitted.simplify(&foreign, half), Err(GpuSimplifyError::StaleAsset)));
    assert!(matches!(
        device.prepare_surface_simplifier(&foreign, &torus),
        Err(GpuSimplifyError::Gpu(_)),
    ));
    let mut flipped = torus.vertices().to_vec();
    let zero = flipped.iter_mut().flatten().find(|x| **x == 0.0).unwrap();
    *zero = -*zero;
    let signed = Mesh::new(flipped, torus.triangles().to_vec()).unwrap();
    assert_eq!(signed.vertices(), torus.vertices());
    assert!(matches!(
        device.prepare_surface_simplifier(&own, &signed),
        Err(GpuSimplifyError::MeshMismatch),
    ));
    let mut saturated = device.prepare_mesh(&torus).unwrap();
    let mut counters = saturated.generations();
    counters.positions = u64::MAX;
    saturated.set_generations_for_test(counters);
    let mut cap = device.prepare_surface_simplifier(&saturated, &torus).unwrap();
    saturated.update_positions(0, &[[3.5, 1.0, 4.0]]).unwrap();
    assert!(matches!(cap.simplify(&saturated, half), Err(GpuSimplifyError::StaleAsset)));
    let mut missing = torus.triangles().to_vec();
    missing.truncate(missing.len() - 4);
    let open = Mesh::new(torus.vertices().to_vec(), missing).unwrap();
    // Two otherwise closed links share only the origin. Its valence exceeds
    // the short-link kernel limit and the CPU must reject its two cycles.
    let mut points = vec![[0.0; 3]];
    let mut faces = Vec::new();
    for z in [-1.0, 1.0] {
        let pole = points.len() as u32;
        points.push([0.0, 0.0, 2.0 * z]);
        for i in 0..10 {
            let theta = std::f32::consts::TAU * i as f32 / 10.0;
            points.push([theta.cos(), theta.sin(), z]);
            let a = pole + 1 + i;
            let b = pole + 1 + (i + 1) % 10;
            faces.extend([[0, a, b], [pole, b, a]]);
        }
    }
    let split = Mesh::new(points, faces).unwrap();
    let ordinary = split.simplified(MeshSimplifyOptions {
        placement: SimplifyPlacement::Unconstrained,
        target: half,
        ..Default::default()
    }).unwrap();
    // Each edge has two opposite uses even though the origin has two fans.
    assert!(ordinary.report.topology_before.is_closed_manifold());
    assert!(ordinary.report.constraints.non_manifold_vertices > 0);
    assert_complete_result(&ordinary, &split.simplified_surface(half).unwrap());
    for source in [torus, primitives::uv_sphere(1.0, 72, 24).unwrap(), open, split] {
        let mut asset = device.prepare_mesh(&source).unwrap();
        let second = device.prepare_mesh(&source).unwrap();
        let mut prepared = device.prepare_surface_simplifier(&asset, &source).unwrap();
        let different = primitives::uv_sphere(1.0, 12, 10).unwrap();
        assert!(matches!(
            device.prepare_surface_simplifier(&asset, &different),
            Err(GpuSimplifyError::MeshMismatch),
        ));
        let half = SimplifyTarget::TriangleRatio(0.5);
        assert!(matches!(prepared.simplify(&second, half), Err(GpuSimplifyError::StaleAsset)));
        for target in [
            half,
            SimplifyTarget::TriangleCount(source.triangle_count() - 1),
            SimplifyTarget::TriangleCount(source.triangle_count()),
            SimplifyTarget::TriangleRatio(f32::NAN),
            half,
        ] {
            let actual = prepared.simplify(&asset, target);
            match (source.simplified_surface(target), actual) {
                (Ok(cpu), Ok(gpu)) => assert_complete_result(&cpu, &gpu),
                (Err(cpu), Err(GpuSimplifyError::Simplify(gpu))) => {
                    assert_eq!(cpu.to_string(), gpu.to_string());
                }
                (expected, actual) => panic!("unexpected simplification: {expected:?} {actual:?}"),
            }
        }
        let mut second = second;
        let mut alternate = device.prepare_surface_simplifier(&second, &source).unwrap();
        let mut reversed = source.triangles().to_vec();
        reversed.reverse();
        second.replace_topology(reversed).unwrap();
        assert!(matches!(alternate.simplify(&second, half), Err(GpuSimplifyError::StaleAsset)));
        let mut point = source.vertices()[0];
        point[0] += 0.125;
        asset.update_positions(0, &[point]).unwrap();
        assert!(matches!(prepared.simplify(&asset, half), Err(GpuSimplifyError::StaleAsset)));
    }
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[test]
fn fitted_gpu_rejected_placements_keep_the_resolved_target() {
    use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(err) => panic!("{err}"),
    };
    let mesh = Mesh::new_with_attributes(
        vec![
            [7.,6.,4.], [0.,8.,0.], [-8.,0.,0.], [8.,0.,0.], [-7.,-14.,-1.],
            [3.,-0.,7.],
        ],
        vec![[0,1,2],[0,2,3],[0,3,1],[4,2,1],[4,3,2],[4,1,3]],
        MeshAttributes {
            normals: Some(vec![[0., -0., 3.]; 6]),
            tangents: Some(vec![[2., 0., 0., -2.]; 6]),
            ..MeshAttributes::default()
        },
        Some(vec![0,0,0,0,1,0]),
    ).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_surface_simplifier(&asset, &mesh).unwrap();
    for (target, requested) in [
        (SimplifyTarget::TriangleCount(4), 4),
        (SimplifyTarget::TriangleRatio(0.5), 3),
        (SimplifyTarget::TriangleRatio(0.625), 4),
        (SimplifyTarget::TriangleCount(3), 3),
    ] {
        for placement in [SimplifyPlacement::Unconstrained, SimplifyPlacement::EdgeConstrained] {
            let ordinary = mesh.simplified(MeshSimplifyOptions {
                target, placement, ..Default::default()
            }).unwrap();
            assert_eq!(ordinary.report.accepted_collapses, 1);
            assert!(ordinary.report.signed_volume_after < 0.);
        }
        let cpu = mesh.simplified_surface(target).unwrap();
        let gpu = prepared.simplify(&asset, target).unwrap();
        assert_complete_result(&cpu, &gpu);
        assert_eq!(gpu.mesh, mesh);
        assert_eq!(gpu.report.requested_triangle_count, requested);
        assert_eq!(gpu.report.achieved_triangle_count, 6);
        assert_eq!(gpu.report.accepted_collapses, 0);
        assert_eq!(gpu.report.stop_reason, SimplifyStopReason::NoLegalCollapse);
        assert!(!gpu.report.reached_target());
        assert_eq!(gpu.report.source_vertex_to_output[5], Some(5));
        assert!(gpu.report.triangle_removals.is_empty());
    }
}
