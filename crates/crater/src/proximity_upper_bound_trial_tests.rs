//! Full-rich bit/counter audit for the private upper-bound carry trial.
//! Wire as a NESTED module inside that trial, not directly inside proximity.rs.
//! Adapter: use super::* imports minimum_instance_distance_upper_mode<A,H,C>,
//! copied traverse_proximity_pairs<A,H>, and inherited parent numerical types.
//! Compare DFS work counters against the uncached DFS reference. Production
//! uses a best-first traversal and must agree on every result and witness bit.
//! No clocks, instrumentation, benchmark rows, production selector, or env paths.
#![cfg(all(test, not(target_arch = "wasm32")))]

use super::*;
use glam::{Quat, Vec3};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::error::Error;
use std::io::Read;
use std::path::Path;

#[path = "proximity_child_bound_tests.rs"]
mod child_bound_tests;

#[path = "proximity_child_bound_query_tests.rs"]
mod child_bound_query_tests;

fn pools() -> [ThreadPool; 2] {
    [1, 4].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    })
}

fn options(broad_phase: ProximityBroadPhase, contact_tolerance: f64) -> ProximityOptions {
    ProximityOptions {
        broad_phase,
        contact_tolerance,
    }
}

fn assert_semantic_bits(actual: MeshProximity, expected: MeshProximity) {
    assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits()
    );
    assert_eq!(actual.relation, expected.relation);
    for (actual, expected) in [
        (actual.witness_a, expected.witness_a),
        (actual.witness_b, expected.witness_b),
    ] {
        assert_eq!(actual.triangle, expected.triangle);
        assert_eq!(
            actual.position.map(f64::to_bits),
            expected.position.map(f64::to_bits)
        );
        assert_eq!(
            actual.barycentric.map(f64::to_bits),
            expected.barycentric.map(f64::to_bits)
        );
    }
}

fn assert_report_bits(actual: MeshProximity, expected: MeshProximity) {
    assert_semantic_bits(actual, expected);
    assert_eq!(actual.broad_phase, expected.broad_phase);
    assert_eq!(actual.node_pair_tests, expected.node_pair_tests);
    assert_eq!(actual.triangle_pair_tests, expected.triangle_pair_tests);
    assert_eq!(actual, expected); // Supplemental future-field guard, not the bit guard.
}

fn assert_candidate_bits(actual: PairCandidate, expected: PairCandidate) {
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits()
    );
    assert_eq!(actual.triangle_a, expected.triangle_a);
    assert_eq!(actual.triangle_b, expected.triangle_b);
    assert_eq!(
        actual.local_a.to_array().map(f64::to_bits),
        expected.local_a.to_array().map(f64::to_bits)
    );
    assert_eq!(
        actual.local_b.to_array().map(f64::to_bits),
        expected.local_b.to_array().map(f64::to_bits)
    );
    assert_eq!(
        actual.barycentric_a.map(f64::to_bits),
        expected.barycentric_a.map(f64::to_bits)
    );
    assert_eq!(
        actual.barycentric_b.map(f64::to_bits),
        expected.barycentric_b.map(f64::to_bits)
    );
    assert_eq!(
        squared_distance_upper(actual.local_a, actual.local_b).to_bits(),
        squared_distance_upper(expected.local_a, expected.local_b).to_bits()
    );
}

fn context_and_seed<'a, 'b>(
    a: ProximityInstance<'a>,
    b: ProximityInstance<'b>,
) -> (ProximityTraversalContext<'a, 'b>, PairCandidate) {
    // Exact current query frame/seed expressions; never use rounded world witnesses.
    let common_origin = a.transform.translation.min(b.transform.translation);
    let common_from_a = Affine64 {
        linear: a.transform.linear,
        translation: a.transform.translation - common_origin,
    };
    let common_from_b = Affine64 {
        linear: b.transform.linear,
        translation: b.transform.translation - common_origin,
    };
    let first_a = a.prepared.triangles[0];
    let first_b = b.prepared.triangles[0];
    let seed = triangle_pair_distance(first_a, first_b, common_from_a, common_from_b, false);
    (
        ProximityTraversalContext {
            a,
            b,
            common_from_a,
            common_from_b,
            first_pair: (first_a.index, first_b.index),
        },
        seed,
    )
}

fn traversal<const A: bool, const H: usize, const C: bool>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
) -> ProximityTraversalWork {
    let (context, seed) = context_and_seed(a, b);
    let mut stack = try_vec_with_capacity(128, "upper-bound test stack").unwrap();
    stack.push(NodePair {
        a: a.prepared.root,
        b: b.prepared.root,
        lower: node_pair_lower(
            a.prepared.root,
            b.prepared.root,
            a,
            b,
            context.common_from_a,
            context.common_from_b,
        ),
    });
    let work = if C {
        super::traverse_proximity_pairs::<A, H>(
            context,
            &mut stack,
            ProximityTraversalWork::new(seed, 1),
        )
    } else {
        crate::proximity::child_bound_query_reference::traverse_proximity_pairs::<A, H>(
            context,
            &mut stack,
            ProximityTraversalWork::new(seed, 1),
        )
    }
    .unwrap();
    assert!(
        stack.is_empty(),
        "all assigned regions consumed exactly once"
    );
    work
}

fn assert_work(actual: ProximityTraversalWork, expected: ProximityTraversalWork) {
    assert_candidate_bits(actual.best, expected.best);
    assert_eq!(actual.triangle_pair_tests, expected.triangle_pair_tests);
    assert_eq!(actual.node_pair_tests, expected.node_pair_tests);
    assert_eq!(actual.handoff, expected.handoff);
    assert_eq!(actual.handoff_tasks, expected.handoff_tasks);
}

fn check<const A: bool, const H: usize>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    settings: ProximityOptions,
    pools: &[ThreadPool; 2],
) -> MeshProximity {
    let mut previous: Option<(MeshProximity, Option<ProximityTraversalWork>)> = None;
    for pool in pools {
        let (actual, work) = pool.install(|| {
            let expected =
                minimum_instance_distance_upper_mode::<A, H, false>(a, b, settings).unwrap();
            let actual =
                minimum_instance_distance_upper_mode::<A, H, true>(a, b, settings).unwrap();
            assert_report_bits(actual, expected);
            let production =
                crate::proximity::minimum_instance_distance_mode::<A, H>(a, b, settings).unwrap();
            assert_semantic_bits(production, expected);
            assert_eq!(production.broad_phase, expected.broad_phase);
            let repeat =
                minimum_instance_distance_upper_mode::<A, H, true>(a, b, settings).unwrap();
            assert_report_bits(repeat, expected);
            let work = if settings.broad_phase == ProximityBroadPhase::Bvh {
                let old = traversal::<A, H, false>(a, b);
                let new = traversal::<A, H, true>(a, b);
                assert_work(new, old);
                assert_eq!(actual.triangle_pair_tests, new.triangle_pair_tests);
                assert_eq!(actual.node_pair_tests, new.node_pair_tests);
                Some(new)
            } else {
                assert_eq!(actual.node_pair_tests, 0);
                assert_eq!(
                    actual.triangle_pair_tests,
                    a.prepared.triangles.len() * b.prepared.triangles.len()
                );
                None
            };
            (actual, work)
        });
        if let Some((prior, prior_work)) = previous {
            assert_report_bits(actual, prior);
            if let (Some(work), Some(prior_work)) = (work, prior_work) {
                assert_work(work, prior_work);
            }
        }
        previous = Some((actual, work));
    }
    previous.unwrap().0
}

fn face(z: f32) -> [[f32; 3]; 3] {
    [[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]]
}

fn repeated(vertices: [[f32; 3]; 3], count: usize, shared: bool) -> Mesh {
    if shared {
        return Mesh::new(vertices.to_vec(), vec![[0, 1, 2]; count]).unwrap();
    }
    let mut points = Vec::with_capacity(3 * count);
    let mut triangles = Vec::with_capacity(count);
    for _ in 0..count {
        let start = u32::try_from(points.len()).unwrap();
        points.extend(vertices);
        triangles.push([start, start + 1, start + 2]);
    }
    Mesh::new(points, triangles).unwrap()
}

fn corpus(a: ProximityInstance<'_>, b: ProximityInstance<'_>, pools: &[ThreadPool; 2]) {
    for (a, b) in [(a, b), (b, a)] {
        for tolerance in [0.0, 2.0, -1.0, f64::NAN, f64::INFINITY] {
            let complete = check::<false, 1>(
                a,
                b,
                options(ProximityBroadPhase::CompletePairs, tolerance),
                pools,
            );
            let serial =
                check::<false, 1>(a, b, options(ProximityBroadPhase::Bvh, tolerance), pools);
            let forced =
                check::<true, 1>(a, b, options(ProximityBroadPhase::Bvh, tolerance), pools);
            let default = check::<true, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
                a,
                b,
                options(ProximityBroadPhase::Bvh, tolerance),
                pools,
            );
            // Serial/parallel/broad-phase counters may legitimately differ;
            // only C=true versus C=false SAME-policy checks require all fields.
            for result in [serial, forced, default] {
                assert_semantic_bits(result, complete);
            }
        }
    }
}

#[test]
fn seed_only_leaf_and_handoff_boundaries_count_every_kernel_once() {
    let pools = pools();
    for count in [1, 8, 9, 16, 32] {
        let a = PreparedProximityMesh::new(&repeated(face(0.0), count, true)).unwrap();
        let b = PreparedProximityMesh::new(&repeated(face(1.0), count, false)).unwrap();
        corpus(a.identity(), b.identity(), &pools);
        let work = pools[0].install(|| traversal::<true, 1, true>(a.identity(), b.identity()));
        assert_eq!(work.triangle_pair_tests, count * count);
        assert_eq!(work.handoff.is_some(), count > LEAF_TRIANGLES);
    }
    let a = PreparedProximityMesh::new(&repeated(face(0.0), 32, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated(face(1.0), 32, true)).unwrap();
    macro_rules! boundary {
        ($h:expr) => {{
            let result = check::<true, { $h }>(
                a.identity(),
                b.identity(),
                ProximityOptions::default(),
                &pools,
            );
            assert_eq!(result.triangle_pair_tests, 32 * 32);
        }};
    }
    boundary!(63);
    boundary!(64);
    boundary!(65);
    boundary!(255);
    boundary!(256);
    boundary!(257);
    boundary!(usize::MAX);
    let root = pools[0].install(|| traversal::<true, 1, true>(a.identity(), b.identity()));
    assert_eq!(root.handoff, Some((1, 4)));
    assert!(root.handoff_tasks >= 2);
}

#[test]
fn distance_equal_source_id_updates_in_worker_and_serial_paths_keep_bits() {
    let pools = pools();
    let soup = |z| {
        Mesh::new(
            vec![
                [2.0, 0.0, z],
                [3.0, 0.0, z],
                [2.0, 1.0, z],
                [-2.0, 0.0, z],
                [-1.0, 0.0, z],
                [-2.0, 1.0, z],
            ],
            (0..64)
                .map(|i| if i % 2 == 0 { [0, 1, 2] } else { [3, 4, 5] })
                .collect(),
        )
        .unwrap()
    };
    for z in [0.0, 1.0] {
        let a = PreparedProximityMesh::new(&soup(0.0)).unwrap();
        let b = PreparedProximityMesh::new(&soup(z)).unwrap();
        assert_ne!(a.triangles[0].index, 0);
        assert_ne!(b.triangles[0].index, 0);
        corpus(a.identity(), b.identity(), &pools);
        for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
            let (_, seed) = context_and_seed(a, b);
            let work = pools[0].install(|| traversal::<true, 1, true>(a, b));
            assert_eq!(work.handoff.unwrap().0, 1); // No nonseed kernel before dispatch.
            assert_eq!(
                work.best.squared_distance.to_bits(),
                seed.squared_distance.to_bits()
            );
            assert!(work.best.precedes(seed)); // Worker/merge tie improvement, not lower distance.
            assert_eq!((work.best.triangle_a, work.best.triangle_b), (0, 0));
        }
    }
}

#[test]
fn open_duplicate_reversed_point_collinear_and_intersecting_soups() {
    let pools = pools();
    let cases = [
        (face(0.0), face(1.0)),
        (face(0.0), face(0.0)),
        ([[0.0, -0.0, 0.0]; 3], [[0.0, -0.0, 1.0]; 3]),
        (
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        ),
        (
            [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]],
            [[0.0, -1.0, -1.0], [0.0, -1.0, 1.0], [0.0, 1.0, 0.0]],
        ),
    ];
    for (va, vb) in cases {
        for shared in [false, true] {
            let a = PreparedProximityMesh::new(&repeated(va, 17, shared)).unwrap();
            let b = PreparedProximityMesh::new(&repeated(vb, 32, shared)).unwrap();
            corpus(a.identity(), b.identity(), &pools);
        }
    }
    let mixed = |z| {
        Mesh::new(
            vec![[-0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z], [2.0, 0.0, z]],
            (0..32)
                .map(|i| match i % 4 {
                    0 => [0, 1, 2],
                    1 => [0, 2, 1],
                    2 => [0, 0, 0],
                    _ => [0, 1, 3],
                })
                .collect(),
        )
        .unwrap()
    };
    for z in [0.0, 1.0] {
        let a = PreparedProximityMesh::new(&mixed(0.0)).unwrap();
        let b = PreparedProximityMesh::new(&mixed(z)).unwrap();
        corpus(a.identity(), b.identity(), &pools);
    }
}

#[test]
fn equal_score_worker_update_changes_the_outward_bound_bits() {
    // Unit Y and Z have equal scores, but the historical ordered outward
    // accumulation produces different upper-bound bits. This exercises a
    // source-ID tie update that really must refresh the carried expression.
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated([[0.0; 3]; 3], 32, true)).unwrap();
    let mesh = Mesh::new(
        vec![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        (0..64)
            .map(|i| if i % 2 == 0 { [0, 0, 0] } else { [1, 1, 1] })
            .collect(),
    )
    .unwrap();
    let b = PreparedProximityMesh::new(&mesh).unwrap();
    assert_eq!(b.triangles[0].index, 1);
    for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
        corpus(a, b, &pools);
        let (_, seed) = context_and_seed(a, b);
        let work = pools[0].install(|| traversal::<true, 1, true>(a, b));
        assert_eq!(work.handoff.unwrap().0, 1);
        assert_eq!(
            work.best.squared_distance.to_bits(),
            seed.squared_distance.to_bits()
        );
        assert!(work.best.precedes(seed));
        assert_eq!((work.best.triangle_a, work.best.triangle_b), (0, 0));
        assert_ne!(
            squared_distance_upper(work.best.local_a, work.best.local_b).to_bits(),
            squared_distance_upper(seed.local_a, seed.local_b).to_bits()
        );
    }
}

#[test]
fn common_huge_translation_and_finite_f32_extreme_scales() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated(face(0.0), 17, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated(face(1.0), 32, true)).unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.73),
        Quat::from_rotation_y(0.47) * Quat::from_rotation_x(-0.31),
        Vec3::new(1.0e30, -2.0e30, 3.0e30),
    );
    let ia = a.instance(transform).unwrap();
    let ib = b.instance(transform).unwrap();
    corpus(ia, ib, &pools);
    let result = check::<true, 1>(ia, ib, ProximityOptions::default(), &pools);
    assert!(result.distance > 0.0);
    assert_eq!(
        result.witness_a.position.map(f64::to_bits),
        result.witness_b.position.map(f64::to_bits)
    );
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
        for sign in [-1.0, 1.0] {
            let transform = Mat4::from_scale(Vec3::new(sign * scale, scale, scale));
            corpus(
                a.instance(transform).unwrap(),
                b.instance(transform).unwrap(),
                &pools,
            );
        }
    }
    // Existing parallel-test analytic extreme-scale regression, unchanged geometry.
    let tiny = f32::from_bits(1);
    let huge = PreparedProximityMesh::new(&repeated(
        [[0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0], [0.0, f32::MAX, 0.0]],
        32,
        true,
    ))
    .unwrap();
    let small = PreparedProximityMesh::new(&repeated(
        [[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [0.0, tiny, 0.0]],
        32,
        true,
    ))
    .unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(f32::MAX),
        Quat::from_rotation_x(-0.493),
        Vec3::Z,
    );
    corpus(huge.identity(), small.instance(transform).unwrap(), &pools);
    let result = check::<true, 1>(
        huge.identity(),
        small.instance(transform).unwrap(),
        ProximityOptions::default(),
        &pools,
    );
    let expected = 1.0 + f64::from(transform.y_axis.z) * f64::from(tiny);
    assert!(expected > 0.0 && expected < 1.0);
    assert!((result.distance - expected).abs() <= 1.0e-15);
}

#[test]
fn deterministic_irregular_ordered_and_permuted_faces_with_real_pruning() {
    let pools = pools();
    let irregular = |offset: f32, reverse: bool| {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..41_u32 {
            let x = ((i * 17) % 23) as f32 * 0.125;
            let y = ((i * 13) % 19) as f32 * 0.25;
            let z = ((i * 7) % 11) as f32 * 0.03125 + offset;
            let base = u32::try_from(vertices.len()).unwrap();
            vertices.extend([
                [x, y, z],
                [x + 0.5, y - 0.125, z + 0.0625],
                [x - 0.25, y + 0.75, z],
            ]);
            triangles.push(if reverse {
                [base + 2, base, base + 1]
            } else {
                [base, base + 1, base + 2]
            });
        }
        if reverse {
            triangles.reverse();
        }
        Mesh::new(vertices, triangles).unwrap()
    };
    for reverse in [false, true] {
        let a = PreparedProximityMesh::new(&irregular(0.0, reverse)).unwrap();
        let b = PreparedProximityMesh::new(&irregular(1.0, !reverse)).unwrap();
        corpus(a.identity(), b.identity(), &pools);
        let result = check::<false, 1>(
            a.identity(),
            b.identity(),
            ProximityOptions::default(),
            &pools,
        );
        assert!(result.triangle_pair_tests < 41 * 41);
    }
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, Box<dyn Error>> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let word = bytes.get(*offset..end).ok_or("truncated SFP1 input")?;
    *offset = end;
    Ok(u32::from_le_bytes(word.try_into()?))
}

// Existing kernel_profile_tests loader is private to a sibling. This bounded
// copy retains its accepted carrier policy instead of widening production API.
fn read_frozen_mesh(name: &str) -> Result<Mesh, Box<dyn Error>> {
    assert!(matches!(
        name,
        "cube-grid-8.sfp" | "sphere-deformed-24x12.sfp"
    ));
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fixtures/proximity")
        .join(name);
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() < 20 || &bytes[..4] != b"SFP1" {
        return Err("invalid SFP1 header".into());
    }
    let mut offset = 4;
    let vertices = read_u32(&bytes, &mut offset)? as usize;
    let faces = read_u32(&bytes, &mut offset)? as usize;
    let _target = read_u32(&bytes, &mut offset)?;
    let _policy = read_u32(&bytes, &mut offset)?;
    let expected = vertices
        .checked_add(faces)
        .and_then(|count| count.checked_mul(12))
        .and_then(|count| count.checked_add(20))
        .ok_or("SFP1 size overflow")?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != expected
    {
        return Err("SFP1 indexed mesh outside bounds".into());
    }
    let mut points = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let point = [
            f32::from_bits(read_u32(&bytes, &mut offset)?),
            f32::from_bits(read_u32(&bytes, &mut offset)?),
            f32::from_bits(read_u32(&bytes, &mut offset)?),
        ];
        if point.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite SFP1 coordinate".into());
        }
        points.push(point);
    }
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..faces {
        let face = [
            read_u32(&bytes, &mut offset)?,
            read_u32(&bytes, &mut offset)?,
            read_u32(&bytes, &mut offset)?,
        ];
        if face.iter().any(|&index| index as usize >= vertices)
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
        {
            return Err("invalid SFP1 triangle indices".into());
        }
        triangles.push(face);
    }
    assert_eq!(offset, bytes.len());
    Ok(Mesh::new(points, triangles)?)
}

#[test]
#[ignore = "manual tracked-fixture correctness only; root executes serially"]
fn frozen_upper_bound_carry_complete_reports_and_seed_worker_updates() -> Result<(), Box<dyn Error>>
{
    let pools = pools();
    let cube_mesh = read_frozen_mesh("cube-grid-8.sfp")?;
    let sphere_mesh = read_frozen_mesh("sphere-deformed-24x12.sfp")?;
    let cube = PreparedProximityMesh::new(&cube_mesh)?;
    let sphere = PreparedProximityMesh::new(&sphere_mesh)?;
    for (name, other) in [("cube-cube", &cube), ("cube-sphere", &sphere)] {
        let a = cube.identity();
        let b = other.instance(Mat4::from_translation(Vec3::X * 3.0))?;
        for (a, b) in [(a, b), (b, a)] {
            let serial = check::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
                a,
                b,
                ProximityOptions::default(),
                &pools,
            );
            let default = check::<true, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
                a,
                b,
                ProximityOptions::default(),
                &pools,
            );
            let forced = check::<true, 1>(a, b, ProximityOptions::default(), &pools);
            assert_semantic_bits(default, serial);
            assert_semantic_bits(forced, serial);
            let (_, seed) = context_and_seed(a, b);
            let work = pools[0].install(|| traversal::<true, 1, true>(a, b));
            assert_eq!(work.handoff.unwrap().0, 1);
            assert!(
                work.best.squared_distance < seed.squared_distance,
                "frozen seed must require a worker-local strict-distance update"
            );
            println!("upper-bound-carry correctness case={name} serial kernels={} nodes={} default kernels={} nodes={} forced kernels={} nodes={} forced_tasks={}",
                serial.triangle_pair_tests, serial.node_pair_tests, default.triangle_pair_tests, default.node_pair_tests,
                forced.triangle_pair_tests, forced.node_pair_tests, work.handoff_tasks);
        }
    }
    Ok(())
}
