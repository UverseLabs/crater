//! Child of proximity::upper_bound_trial::tests, reusing builders/loaders,
//! options and full-bit comparison helpers only. No carry query is called.
#![cfg(not(target_arch = "wasm32"))]
use super::*;
use crate::proximity::child_bound_query_trial as candidate;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Census {
    streams: usize,
    n2: usize,
    n4: usize,
    fallback: usize,
    original: usize,
    reused: usize,
    nonempty_prefixes: usize,
}

fn census(trace: &candidate::Trace) -> Census {
    let mut total = Census::default();
    for (stream, events) in trace.snapshot() {
        total.streams += 1;
        assert!(stream <= PARALLEL_PROXIMITY_FRONTIER_LIMIT);
        for (ordinal, event) in events.into_iter().enumerate() {
            assert_eq!(event.ordinal, ordinal);
            assert_eq!(event.operands.len(), event.source.len());
            assert_eq!(event.lower.len(), event.source.len());
            assert_eq!(event.sorted.len(), event.source.len());
            assert_eq!(event.original_source_evaluations, 2 * event.source.len());
            assert!(event.candidate_source_evaluations <= event.original_source_evaluations);
            match (event.source.len(), event.reused) {
                (2, true) => total.n2 += 1,
                (4, true) => total.n4 += 1,
                _ => {
                    total.fallback += 1;
                    assert!(!event.reused);
                }
            }
            total.original += event.original_source_evaluations;
            total.reused += event.candidate_source_evaluations;
            total.nonempty_prefixes += usize::from(!event.prefix.is_empty());
        }
    }
    total
}

fn report_equal(actual: ProximityResult<MeshProximity>, expected: ProximityResult<MeshProximity>) {
    match (actual, expected) {
        (Ok(actual), Ok(expected)) => assert_report_bits(actual, expected),
        (Err(actual), Err(expected)) => assert_eq!(actual, expected),
        (actual, expected) => panic!("result-kind mismatch: {actual:?} versus {expected:?}"),
    }
}

fn check<const A: bool, const H: usize>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    opts: ProximityOptions,
) -> (ProximityResult<MeshProximity>, Census) {
    let original = crate::proximity::child_bound_query_reference::original_mode::<A, H>(a, b, opts);
    let production = crate::proximity::minimum_instance_distance_mode::<A, H>(a, b, opts);
    match (&original, &production) {
        (Ok(expected), Ok(actual)) => assert_semantic_bits(*actual, *expected),
        (Err(expected), Err(actual)) => assert_eq!(actual, expected),
        _ => panic!("result-kind mismatch: {production:?} versus {original:?}"),
    }
    let off = candidate::minimum_instance_distance_mode::<A, H>(a, b, opts, None);
    report_equal(off.clone(), original.clone());
    let trace = candidate::Trace::default();
    let on = candidate::minimum_instance_distance_mode::<A, H>(a, b, opts, Some(&trace));
    report_equal(on, original.clone());
    let count = census(&trace);
    if opts.broad_phase == ProximityBroadPhase::CompletePairs {
        assert_eq!(count.original, 0);
        assert!(trace.snapshot().is_empty());
    }
    if !A {
        assert!(trace.snapshot().keys().all(|&stream| stream == 0));
    }
    // Repeated capture proves per-stream ordering, without imposing cross-worker order.
    let repeat = candidate::Trace::default();
    report_equal(
        candidate::minimum_instance_distance_mode::<A, H>(a, b, opts, Some(&repeat)),
        original.clone(),
    );
    assert_eq!(trace.snapshot(), repeat.snapshot());
    (production, count)
}

fn policies(a: ProximityInstance<'_>, b: ProximityInstance<'_>, opts: ProximityOptions) {
    let (serial, _) = check::<false, 256>(a, b, opts);
    let (default, _) = check::<true, 256>(a, b, opts);
    // Literal prepared public default is evaluated independently, not captured.
    report_equal(a.minimum_distance(b, opts), default.clone());
    if let (Ok(serial), Ok(default)) = (serial, default) {
        assert_semantic_bits(serial, default);
    }
    for result in [
        check::<true, 1>(a, b, opts),
        check::<true, 64>(a, b, opts),
        check::<true, 256>(a, b, opts),
    ] {
        if let (Ok(reference), Ok(actual)) = (
            crate::proximity::minimum_instance_distance_mode::<false, 256>(a, b, opts),
            result.0,
        ) {
            assert_semantic_bits(actual, reference);
        }
    }
}

#[test]
fn synthetic_full_query_observer_on_off_all_worker_policies() {
    let pools: Vec<_> = [1, 4, 16]
        .into_iter()
        .map(|threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect();
    for (va, vb) in [
        (face(0.0), face(1.0)),
        (face(0.0), face(0.0)),
        (
            [[0.0, -0.0, 0.0]; 3],
            [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        ),
    ] {
        for shared in [false, true] {
            let ma = repeated(va, 17, shared);
            let mb = repeated(vb, 32, !shared);
            let a = PreparedProximityMesh::new(&ma).unwrap();
            let b = PreparedProximityMesh::new(&mb).unwrap();
            for transform in [
                Mat4::IDENTITY,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(-0.125),
                    Quat::from_rotation_y(0.31),
                    Vec3::splat(1.0e20),
                ),
            ] {
                let ai = a.instance(transform).unwrap();
                let bi = b.instance(transform).unwrap();
                for pool in &pools {
                    pool.install(|| {
                        for (ai, bi) in [(ai, bi), (bi, ai)] {
                            policies(ai, bi, options(ProximityBroadPhase::Bvh, 0.0));
                            // CompletePairs branch never invokes expansion observer.
                            let (complete, _) = check::<true, 1>(
                                ai,
                                bi,
                                options(ProximityBroadPhase::CompletePairs, 1.0),
                            );
                            complete.unwrap();
                        }
                    });
                }
            }
        }
    }
}

#[test]
#[ignore = "manual frozen full-query correctness/census only; root executes serially"]
fn frozen_full_query_both_cases_directions_and_worker_policies() -> Result<(), Box<dyn Error>> {
    let cube_mesh = read_frozen_mesh("cube-grid-8.sfp")?;
    let sphere_mesh = read_frozen_mesh("sphere-deformed-24x12.sfp")?;
    let cube = PreparedProximityMesh::new(&cube_mesh)?;
    let sphere = PreparedProximityMesh::new(&sphere_mesh)?;
    let mut prior = std::collections::BTreeMap::new();
    for threads in [1, 4, 16] {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
        for (name, other) in [("cube-cube", &cube), ("cube-sphere", &sphere)] {
            let a = cube.identity();
            let b = other.instance(Mat4::from_translation(Vec3::X * 3.0))?;
            for (direction, a, b) in [("forward", a, b), ("swapped", b, a)] {
                pool.install(|| {
                    policies(a, b, ProximityOptions::default());
                    // Source-expression census, no clock or emitted-instruction claim.
                    let serial = check::<false, 256>(a, b, ProximityOptions::default()).1;
                    let h1 = check::<true, 1>(a, b, ProximityOptions::default()).1;
                    let h64 = check::<true, 64>(a, b, ProximityOptions::default()).1;
                    let h256 = check::<true, 256>(a, b, ProximityOptions::default()).1;
                    assert!(h1.streams > 1, "forced frozen query must capture actual worker expansions");
                    let counts = [serial, h1, h64, h256];
                    if let Some(previous) = prior.insert((name, direction), counts) {
                        assert_eq!(counts, previous, "same-policy source census must be pool-independent");
                    }
                    eprintln!("{name}/{direction}/{threads}: serial={serial:?}, h1={h1:?}, h64={h64:?}, default=h256={h256:?}");
                });
            }
        }
    }
    Ok(())
}
