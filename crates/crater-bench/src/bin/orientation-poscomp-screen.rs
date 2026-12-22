//! Fresh owned CPU orientation timing screen; development evidence only.
//! The parent executor owns all execution and independent certification.
#[allow(dead_code)] // The reused producer retains its separate correctness CLI.
#[path = "orientation-poscomp-probe.rs"]
mod probe;

use crater::{MeshAttributes, OrientationResult};
use serde_json::json;
use std::{
    error::Error,
    fs::OpenOptions,
    hint::black_box,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const WARMUPS: usize = 20;

fn rows_equal<const WIDTH: usize>(left: &[[f32; WIDTH]], right: &[[f32; WIDTH]]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
}

fn channel_equal<const WIDTH: usize>(
    left: &Option<Vec<[f32; WIDTH]>>,
    right: &Option<Vec<[f32; WIDTH]>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => rows_equal(a, b),
        _ => false,
    }
}

fn attributes_equal(left: &MeshAttributes, right: &MeshAttributes) -> bool {
    channel_equal(&left.normals, &right.normals)
        && channel_equal(&left.tangents, &right.tangents)
        && channel_equal(&left.tex_coords_0, &right.tex_coords_0)
        && channel_equal(&left.colors_0, &right.colors_0)
}

// No formatting, JSON construction, buffer cloning, or allocation on success.
// Derived report equality covers every public field, enum, vector and nested
// record; explicit float-bit checks additionally distinguish signed zeros.
fn compare_results(
    actual: &OrientationResult,
    reference: &OrientationResult,
) -> Result<(), &'static str> {
    if !rows_equal(actual.mesh.vertices(), reference.mesh.vertices()) {
        return Err("repeated vertex bits differ from cold output");
    }
    if actual.mesh.triangles() != reference.mesh.triangles() {
        return Err("repeated indexed triangles differ from cold output");
    }
    if !attributes_equal(actual.mesh.attributes(), reference.mesh.attributes()) {
        return Err("repeated attribute presence or bits differ from cold output");
    }
    if actual.mesh.triangle_materials() != reference.mesh.triangle_materials() {
        return Err("repeated material presence or IDs differ from cold output");
    }
    if actual.report != reference.report {
        return Err("complete repeated public report differs from cold output");
    }
    for (actual, reference) in actual.report.regions.iter().zip(&reference.report.regions) {
        if actual.signed_volume_before.to_bits() != reference.signed_volume_before.to_bits()
            || actual.signed_volume_consistent.to_bits()
                != reference.signed_volume_consistent.to_bits()
            || actual.signed_volume_after.to_bits() != reference.signed_volume_after.to_bits()
        {
            return Err("repeated public report floating bits differ from cold output");
        }
    }
    Ok(())
}

// The cold witness is independently checked against the immutable decoded
// source for retention, then the external oracle certifies orientation. These
// checks happen after the timer and do not supply any orientation decisions.
fn check_cold_retention(
    fixture: &probe::Fixture,
    result: &OrientationResult,
) -> Result<(), &'static str> {
    if !rows_equal(&fixture.vertices, result.mesh.vertices())
        || !attributes_equal(&fixture.attributes, result.mesh.attributes())
        || fixture.materials.as_deref() != result.mesh.triangle_materials()
    {
        return Err("cold result changed source position, payload or material bits");
    }
    if fixture.triangles.len() != result.mesh.triangles().len() {
        return Err("cold result changed source triangle count");
    }
    for (source, actual) in fixture.triangles.iter().zip(result.mesh.triangles()) {
        if *actual != *source && *actual != [source[0], source[2], source[1]] {
            return Err("cold result changed source face membership or first corner");
        }
    }
    Ok(())
}

fn measure(fixture: &probe::Fixture) -> Result<(f64, OrientationResult), String> {
    let start = Instant::now();
    // Fresh source arrays and Mesh ownership, actual public orient_mesh, all
    // output ownership/channels/materials and complete actual public reports.
    // The source object's natural destruction also occurs before return.
    let result = probe::compute_fixture(black_box(fixture))?;
    black_box(&result);
    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    Ok((elapsed, result))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: orientation-poscomp-screen INPUT.ofi SAMPLES NEW_TRACE.jsonl".into());
    }
    let samples: usize = args[1]
        .to_str()
        .ok_or("samples must be an integer")?
        .parse()?;
    if !(1..=10_000).contains(&samples) {
        return Err("samples must be 1..10000".into());
    }
    let fixture = probe::read_fixture(Path::new(&args[0]))?;
    match probe::guard_fixture_domain(&fixture) {
        Ok(()) => {}
        Err(probe::DomainError::Outside(message)) => return Err(message.into()),
        Err(probe::DomainError::Arithmetic(message)) => return Err(message.into()),
    }
    // Opening a fresh file is outside timing and never overwrites evidence.
    let mut trace = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(Path::new(&args[2]))?,
    );

    // No orientation call or Rayon query/pool initialization precedes this.
    let (one_shot_ms, reference) = measure(&fixture)?;
    check_cold_retention(&fixture, &reference)?;
    serde_json::to_writer(&mut trace, &probe::result_json(&reference))?;
    trace.write_all(b"\n")?;

    let mut warm_ms = Vec::with_capacity(samples);
    for call in 0..WARMUPS + samples {
        let (elapsed, result) = measure(&fixture)?;
        compare_results(&result, &reference)?;
        trace.write_all(b"{\"reference_exact\":true}\n")?;
        if call >= WARMUPS {
            warm_ms.push(elapsed);
        }
        // Final result destruction is outside its timer, as in the existing
        // fresh-owned lane. It cannot be reused by the next public operation.
        drop(result);
    }
    trace.flush()?;

    // Collect configured capacity only after all timed calls. Small operations
    // may never use Rayon; this budget is not observed worker participation.
    let reported_default_rayon_budget = rayon::current_num_threads();
    let available_parallelism = std::thread::available_parallelism()?.get();
    println!(
        "{}",
        json!({
            "schema": "photonmesh-orientation-poscomp-screen-1",
            "evidence_status": "development-not-certified",
            "library": "photonmesh",
            "lane": "fresh-owned-cpu-mesh-with-reports",
            "result_cache_hits": 0,
            "driver_processes": 1,
            "samples": samples,
            "warmups": WARMUPS,
            "full_result_checks": samples + WARMUPS + 1,
            "trace_encoding": "cold-full-plus-per-call-exact-comparison",
            "source_state": env!("CRATER_BINARY_SOURCE_STATE"),
            "scheduler": "library-default-rayon",
            "one_shot_ms": one_shot_ms,
            "warm_ms": warm_ms,
            "build_profile": env!("CRATER_BUILD_PROFILE"),
            "build_flags": env!("CRATER_BUILD_FLAGS"),
            "reported_default_rayon_budget": reported_default_rayon_budget,
            "available_parallelism": available_parallelism,
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("orientation-poscomp-screen: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod comparison_tests {
    use super::*;
    use crater::{
        Mesh, OrientationConflict, OrientationEdge, OrientationReport, PositiveOrientationStatus,
    };

    fn reference() -> OrientationResult {
        let fixture = probe::Fixture {
            vertices: vec![
                [-0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
            attributes: MeshAttributes {
                normals: Some(vec![[0.0, -0.0, 1.0]; 4]),
                tangents: Some(vec![[1.0, 0.0, -0.0, 1.0]; 4]),
                tex_coords_0: Some(vec![[0.0, -0.0]; 4]),
                colors_0: Some(vec![[1.0, 0.5, -0.0, 1.0]; 4]),
            },
            materials: Some(vec![0, u32::MAX, 31, 7]),
        };
        let result = probe::compute_fixture(&fixture).unwrap();
        check_cold_retention(&fixture, &result).unwrap();
        result
    }

    fn mutated_mesh(
        reference: &OrientationResult,
        change: impl FnOnce(
            &mut Vec<[f32; 3]>,
            &mut Vec<[u32; 3]>,
            &mut MeshAttributes,
            &mut Option<Vec<u32>>,
        ),
    ) -> OrientationResult {
        let mut actual = reference.clone();
        let mut vertices = reference.mesh.vertices().to_vec();
        let mut triangles = reference.mesh.triangles().to_vec();
        let mut attributes = reference.mesh.attributes().clone();
        let mut materials = reference.mesh.triangle_materials().map(<[u32]>::to_vec);
        change(
            &mut vertices,
            &mut triangles,
            &mut attributes,
            &mut materials,
        );
        actual.mesh =
            Mesh::new_with_attributes(vertices, triangles, attributes, materials).unwrap();
        actual
    }

    #[test]
    fn typed_mesh_comparison_rejects_every_channel_bit_presence_and_index_change() {
        let expected = reference();
        compare_results(&expected, &expected).unwrap();
        let changes = [
            mutated_mesh(&expected, |v, _, _, _| v[0][0] = 0.0),
            mutated_mesh(&expected, |_, t, _, _| t[0].swap(1, 2)),
            mutated_mesh(&expected, |_, t, _, _| t.swap(0, 1)),
            mutated_mesh(&expected, |_, t, _, _| t[0].rotate_left(1)),
            mutated_mesh(&expected, |_, _, a, _| {
                a.normals.as_mut().unwrap()[0][1] = 0.0
            }),
            mutated_mesh(&expected, |_, _, a, _| {
                a.tangents.as_mut().unwrap()[0][2] = 0.0
            }),
            mutated_mesh(&expected, |_, _, a, _| {
                a.tex_coords_0.as_mut().unwrap()[0][1] = 0.0
            }),
            mutated_mesh(&expected, |_, _, a, _| {
                a.colors_0.as_mut().unwrap()[0][2] = 0.0
            }),
            mutated_mesh(&expected, |_, _, a, _| a.normals = None),
            mutated_mesh(&expected, |_, _, a, _| a.tangents = None),
            mutated_mesh(&expected, |_, _, a, _| a.tex_coords_0 = None),
            mutated_mesh(&expected, |_, _, a, _| a.colors_0 = None),
            mutated_mesh(&expected, |_, _, _, m| m.as_mut().unwrap()[1] -= 1),
            mutated_mesh(&expected, |_, _, _, m| *m = None),
            mutated_mesh(&expected, |_, t, _, m| {
                t.pop();
                m.as_mut().unwrap().pop();
            }),
        ];
        for (index, actual) in changes.iter().enumerate() {
            assert!(
                compare_results(actual, &expected).is_err(),
                "mesh mutation {index} escaped"
            );
        }
        assert!(!rows_equal(&[[0.0; 3]], &[[0.0; 3], [0.0; 3]]));
        assert!(!channel_equal(
            &Some(vec![[0.0; 2]]),
            &Some(vec![[0.0; 2], [0.0; 2]])
        ));
        assert!(!channel_equal(&None::<Vec<[f32; 3]>>, &Some(vec![])));
    }

    #[test]
    fn typed_comparison_rejects_every_public_report_and_region_field_change() {
        type Mutation = (&'static str, fn(&mut OrientationReport));
        let expected = reference();
        let changes: &[Mutation] = &[
            ("triangle_count", |r| r.triangle_count += 1),
            ("region_count", |r| r.region_count += 1),
            ("flipped_triangles", |r| {
                r.flipped_triangles.pop();
            }),
            ("provenance length", |r| {
                r.provenance.pop();
            }),
            ("provenance source_triangle", |r| {
                r.provenance[0].source_triangle += 1
            }),
            ("provenance region", |r| r.provenance[0].region += 1),
            ("provenance flipped", |r| {
                r.provenance[0].flipped = !r.provenance[0].flipped
            }),
            ("regions length", |r| {
                r.regions.pop();
            }),
            ("region region", |r| r.regions[0].region += 1),
            ("first_source_triangle", |r| {
                r.regions[0].first_source_triangle += 1
            }),
            ("region triangle_count", |r| {
                r.regions[0].triangle_count += 1
            }),
            ("flipped_triangle_count", |r| {
                r.regions[0].flipped_triangle_count += 1
            }),
            ("boundary_edge_count", |r| {
                r.regions[0].boundary_edge_count += 1
            }),
            ("blocked_non_manifold_edge_count", |r| {
                r.regions[0].blocked_non_manifold_edge_count += 1
            }),
            ("blocked_degenerate_edge_count", |r| {
                r.regions[0].blocked_degenerate_edge_count += 1
            }),
            ("degenerate_triangle_count", |r| {
                r.regions[0].degenerate_triangle_count += 1
            }),
            ("constraint_conflict_count", |r| {
                r.regions[0].constraint_conflict_count += 1
            }),
            ("signed_volume_before", |r| {
                r.regions[0].signed_volume_before =
                    f64::from_bits(r.regions[0].signed_volume_before.to_bits() ^ 1)
            }),
            ("signed_volume_consistent", |r| {
                r.regions[0].signed_volume_consistent =
                    f64::from_bits(r.regions[0].signed_volume_consistent.to_bits() ^ 1)
            }),
            ("signed_volume_after", |r| {
                r.regions[0].signed_volume_after =
                    f64::from_bits(r.regions[0].signed_volume_after.to_bits() ^ 1)
            }),
            ("positive_orientation", |r| {
                r.regions[0].positive_orientation = PositiveOrientationStatus::NotRequested
            }),
            ("boundary_edges", |r| {
                r.boundary_edges.push(OrientationEdge {
                    vertices: [0, 1],
                    incident_triangles: vec![0],
                })
            }),
            ("blocked_non_manifold_edges", |r| {
                r.blocked_non_manifold_edges.push(OrientationEdge {
                    vertices: [0, 1],
                    incident_triangles: vec![0, 1, 2],
                })
            }),
            ("blocked_degenerate_edges", |r| {
                r.blocked_degenerate_edges.push(OrientationEdge {
                    vertices: [0, 0],
                    incident_triangles: vec![0],
                })
            }),
            ("orientation_conflicts", |r| {
                r.orientation_conflicts.push(OrientationConflict {
                    edge: [0, 1],
                    incident_triangles: [0, 1],
                })
            }),
            ("degenerate_triangles", |r| r.degenerate_triangles.push(0)),
        ];
        for &(name, change) in changes {
            let mut actual = expected.clone();
            change(&mut actual.report);
            assert!(
                compare_results(&actual, &expected).is_err(),
                "report {name} mutation escaped"
            );
        }
    }

    #[test]
    fn typed_report_comparison_detects_nested_edge_and_conflict_field_mutations() {
        let expected = reference();
        for collection in 0..3 {
            let mut baseline = expected.clone();
            let edges = match collection {
                0 => &mut baseline.report.boundary_edges,
                1 => &mut baseline.report.blocked_non_manifold_edges,
                _ => &mut baseline.report.blocked_degenerate_edges,
            };
            edges.push(OrientationEdge {
                vertices: [0, 1],
                incident_triangles: vec![0, 1],
            });
            for member in 0..2 {
                let mut actual = baseline.clone();
                let edges = match collection {
                    0 => &mut actual.report.boundary_edges,
                    1 => &mut actual.report.blocked_non_manifold_edges,
                    _ => &mut actual.report.blocked_degenerate_edges,
                };
                if member == 0 {
                    edges[0].vertices[0] += 1;
                } else {
                    edges[0].incident_triangles[0] += 1;
                }
                assert!(compare_results(&actual, &baseline).is_err());
            }
        }
        let mut baseline = expected.clone();
        baseline
            .report
            .orientation_conflicts
            .push(OrientationConflict {
                edge: [0, 1],
                incident_triangles: [0, 1],
            });
        for member in 0..2 {
            let mut actual = baseline.clone();
            if member == 0 {
                actual.report.orientation_conflicts[0].edge[0] += 1;
            } else {
                actual.report.orientation_conflicts[0].incident_triangles[0] += 1;
            }
            assert!(compare_results(&actual, &baseline).is_err());
        }
    }

    #[test]
    fn every_report_float_field_is_compared_bitwise_even_when_values_are_equal() {
        let expected = reference();
        for member in 0..3 {
            let mut baseline = expected.clone();
            let region = &mut baseline.report.regions[0];
            match member {
                0 => region.signed_volume_before = 0.0,
                1 => region.signed_volume_consistent = 0.0,
                _ => region.signed_volume_after = 0.0,
            }
            let mut actual = baseline.clone();
            let region = &mut actual.report.regions[0];
            match member {
                0 => region.signed_volume_before = -0.0,
                1 => region.signed_volume_consistent = -0.0,
                _ => region.signed_volume_after = -0.0,
            }
            assert_eq!(
                actual.report, baseline.report,
                "numeric PartialEq alone must miss signed zero"
            );
            assert!(
                compare_results(&actual, &baseline).is_err(),
                "signed-zero report field {member} escaped"
            );
        }
    }
}
