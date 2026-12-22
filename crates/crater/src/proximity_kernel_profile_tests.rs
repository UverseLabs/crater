//! Manual native diagnostics over the actual serial BVH narrow-phase inputs.
//! These measurements are NOT publishable competitor rows or end-to-end timings.
#![cfg(all(test, not(target_arch = "wasm32")))]

use super::*;
use glam::Vec3;
use std::cell::RefCell;
use std::error::Error;
use std::hint::black_box;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

#[path = "proximity_endpoint_eligibility_tests.rs"]
mod endpoint_eligibility_tests;

const WARMUPS: usize = 25;
const BATCHES: usize = 101;
const MINIMUM_BATCH_PAIRS: usize = 4096;
const EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

#[derive(Clone, Copy)]
struct TracedPair {
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
}

thread_local! {
    // No capture occurs unless this manual test explicitly starts a scope.
    static TRACE: RefCell<Option<Vec<TracedPair>>> = const { RefCell::new(None) };
}

/// Call only under cfg(test), at the beginning of triangle_pair_distance_transformed.
pub(super) fn trace_pair(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) {
    TRACE.with(|trace| {
        if let Some(pairs) = trace.borrow_mut().as_mut() {
            pairs.push(TracedPair {
                triangle_a,
                triangle_b,
                a,
                b,
                guaranteed_disjoint,
            });
        }
    });
}

struct TraceScope;

impl TraceScope {
    fn start() -> Self {
        TRACE.with(|trace| {
            let mut trace = trace.borrow_mut();
            assert!(trace.is_none(), "nested trace scope");
            *trace = Some(Vec::new());
        });
        Self
    }

    fn finish(self) -> Vec<TracedPair> {
        let pairs = TRACE.with(|trace| trace.borrow_mut().take().expect("active trace scope"));
        // Drop also clears capture on unwinding; capture is already None here.
        drop(self);
        pairs
    }
}

impl Drop for TraceScope {
    fn drop(&mut self) {
        TRACE.with(|trace| *trace.borrow_mut() = None);
    }
}

fn assert_capture_disabled() {
    TRACE.with(|trace| assert!(trace.borrow().is_none(), "replay must not capture itself"));
}

#[test]
fn scoped_capture_is_inert_outside_scope_and_cleans_up_without_finish() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = a.map(|vertex| vertex + DVec3::Z * 3.0);
    let triangle_a = Triangle64::new(u32::MAX - 1, a[0], a[1], a[2]);
    let triangle_b = Triangle64::new(u32::MAX, b[0], b[1], b[2]);
    assert_capture_disabled();
    trace_pair(triangle_a, triangle_b, a, b, true);
    assert_capture_disabled();
    let scope = TraceScope::start();
    let expected = triangle_pair_distance_transformed(triangle_a, triangle_b, a, b, true);
    let pairs = scope.finish();
    assert_capture_disabled();
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].triangle_a.index, u32::MAX - 1);
    assert_eq!(pairs[0].triangle_b.index, u32::MAX);
    assert_eq!(pairs[0].a, a);
    assert_eq!(pairs[0].b, b);
    assert!(pairs[0].guaranteed_disjoint);
    assert_candidate_bits(
        complete_pair(pairs[0]).expect("captured candidate"),
        expected,
    );
    assert_capture_disabled();
    {
        let _unfinished_scope = TraceScope::start();
        trace_pair(triangle_a, triangle_b, a, b, true);
    }
    assert_capture_disabled();
    assert!(TraceScope::start().finish().is_empty());
    assert_capture_disabled();
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, Box<dyn Error>> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let word = bytes.get(*offset..end).ok_or("truncated SFP1 input")?;
    *offset = end;
    Ok(u32::from_le_bytes(word.try_into()?))
}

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
    // Native proximity-screen ignores these simplification-carrier fields too.
    let _target = read_u32(&bytes, &mut offset)?;
    let _policy = read_u32(&bytes, &mut offset)?;
    let expected_bytes = vertices
        .checked_add(faces)
        .and_then(|count| count.checked_mul(12))
        .and_then(|count| count.checked_add(20))
        .ok_or("SFP1 size overflow")?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != expected_bytes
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

fn complete_pair(pair: TracedPair) -> Option<PairCandidate> {
    Some(triangle_pair_distance_transformed(
        pair.triangle_a,
        pair.triangle_b,
        pair.a,
        pair.b,
        pair.guaranteed_disjoint,
    ))
}

// These components retain the current production expressions and feature order.
// They call the original numeric helpers; no kernel arithmetic is replaced.
fn vertex_candidates(pair: TracedPair) -> Option<PairCandidate> {
    let TracedPair {
        triangle_a,
        triangle_b,
        a,
        b,
        ..
    } = pair;
    let mut best = pair_from_point_triangle(
        a[0],
        [1.0, 0.0, 0.0],
        b,
        triangle_a.index,
        triangle_b.index,
        true,
    );
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let candidate = pair_from_point_triangle(
            a[index],
            barycentric,
            b,
            triangle_a.index,
            triangle_b.index,
            true,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let candidate = pair_from_point_triangle(
            b[index],
            barycentric,
            a,
            triangle_a.index,
            triangle_b.index,
            false,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    Some(best)
}

fn edge_candidates(pair: TracedPair) -> Option<PairCandidate> {
    let TracedPair {
        triangle_a,
        triangle_b,
        a,
        b,
        ..
    } = pair;
    let mut best: Option<PairCandidate> = None;
    for &(a0, a1) in &EDGES {
        for &(b0, b1) in &EDGES {
            let (parameter_a, parameter_b) = closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
            let local_a = a[a0].lerp(a[a1], parameter_a);
            let local_b = b[b0].lerp(b[b1], parameter_b);
            let mut barycentric_a = [0.0; 3];
            barycentric_a[a0] = 1.0 - parameter_a;
            barycentric_a[a1] = parameter_a;
            let mut barycentric_b = [0.0; 3];
            barycentric_b[b0] = 1.0 - parameter_b;
            barycentric_b[b1] = parameter_b;
            let candidate = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a: triangle_a.index,
                triangle_b: triangle_b.index,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            if best.is_none_or(|best| candidate.precedes(best)) {
                best = Some(candidate);
            }
        }
    }
    best
}

fn intersection_candidates(pair: TracedPair) -> Option<PairCandidate> {
    let TracedPair {
        triangle_a,
        triangle_b,
        a,
        b,
        guaranteed_disjoint,
    } = pair;
    let mut intersection: Option<PairCandidate> = None;
    if !guaranteed_disjoint {
        for &(first, second) in &EDGES {
            if let Some((parameter, barycentric_b)) =
                segment_triangle_intersection(a[first], a[second], b)
            {
                let mut barycentric_a = [0.0; 3];
                barycentric_a[first] = 1.0 - parameter;
                barycentric_a[second] = parameter;
                let position = a[first].lerp(a[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
            if let Some((parameter, barycentric_a)) =
                segment_triangle_intersection(b[first], b[second], a)
            {
                let mut barycentric_b = [0.0; 3];
                barycentric_b[first] = 1.0 - parameter;
                barycentric_b[second] = parameter;
                let position = b[first].lerp(b[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
        }
    }
    intersection
}

fn assert_candidate_bits(actual: PairCandidate, expected: PairCandidate) {
    assert_eq!(actual.triangle_a, expected.triangle_a);
    assert_eq!(actual.triangle_b, expected.triangle_b);
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits()
    );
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
}

#[test]
fn component_decomposition_preserves_complete_candidate_bits() {
    let mut triangles = vec![
        [DVec3::ZERO, DVec3::X, DVec3::Y],
        [DVec3::new(-0.0, 0.0, -0.0); 3],
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(f32::MAX),
            DVec3::Y * f64::from(f32::MAX),
        ],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(f32::from_bits(1)),
            DVec3::Y * f64::from(f32::from_bits(1)),
        ],
        [DVec3::ZERO, DVec3::X * 1e30, DVec3::Y * 1e-30],
    ];
    let mut state = 0x485f_916c_217b_42d9_u64;
    for _ in 0..512 {
        triangles.push(std::array::from_fn(|_| {
            DVec3::from_array(std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 32) as i32 as f64) / 65_536.0
            }))
        }));
    }
    for (index, &a) in triangles.iter().enumerate() {
        for b in triangles.iter().copied().take(6).chain([
            triangles[(index * 17 + 3) % triangles.len()],
            a.map(|vertex| vertex + DVec3::new(3.0, -0.125, 0.5)),
        ]) {
            let triangle_a = Triangle64::new(13, a[0], a[1], a[2]);
            let triangle_b = Triangle64::new(29, b[0], b[1], b[2]);
            let disjoint = triangle_a.bounds.squared_distance_lower(triangle_b.bounds) > 0.0;
            for guaranteed_disjoint in [false, disjoint] {
                let pair = TracedPair {
                    triangle_a,
                    triangle_b,
                    a,
                    b,
                    guaranteed_disjoint,
                };
                let actual = triangle_pair_distance_transformed(
                    triangle_a,
                    triangle_b,
                    a,
                    b,
                    guaranteed_disjoint,
                );
                assert_candidate_bits(decomposed_pair(pair), actual);
            }
        }
    }
}

fn decomposed_pair(pair: TracedPair) -> PairCandidate {
    intersection_candidates(pair).unwrap_or_else(|| {
        let vertices = vertex_candidates(pair).expect("six vertex candidates");
        let edges = edge_candidates(pair).expect("nine edge candidates");
        if edges.precedes(vertices) {
            edges
        } else {
            vertices
        }
    })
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

fn replay_query_result(
    best: PairCandidate,
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    serial: MeshProximity,
) -> MeshProximity {
    let source_a = triangle_by_source_index(a.prepared, best.triangle_a);
    let source_b = triangle_by_source_index(b.prepared, best.triangle_b);
    let local_a_source = barycentric_position(source_a.vertices, best.barycentric_a);
    let local_b_source = barycentric_position(source_b.vertices, best.barycentric_b);
    let world_a = a.transform.transform_point(local_a_source);
    let world_b = b.transform.transform_point(local_b_source);
    let distance = best.squared_distance.sqrt();
    let squared_distance = distance * distance;
    MeshProximity {
        distance,
        squared_distance,
        witness_a: SurfaceWitness {
            triangle: best.triangle_a,
            position: world_a.to_array(),
            barycentric: normalize_barycentric(best.barycentric_a),
        },
        witness_b: SurfaceWitness {
            triangle: best.triangle_b,
            position: world_b.to_array(),
            barycentric: normalize_barycentric(best.barycentric_b),
        },
        relation: if distance <= 0.0 {
            UnsignedSurfaceRelation::ContactOrOverlap
        } else {
            UnsignedSurfaceRelation::Separated
        },
        // Replay does not enumerate nodes; retain the validated capture's counters.
        node_pair_tests: serial.node_pair_tests,
        triangle_pair_tests: serial.triangle_pair_tests,
        broad_phase: serial.broad_phase,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchResult {
    checksum: u64,
    candidates: usize,
}

fn replay_batch(
    pairs: &[TracedPair],
    repetitions: usize,
    component: fn(TracedPair) -> Option<PairCandidate>,
) -> BatchResult {
    let mut checksum = 0_u64;
    let mut candidates = 0;
    for _ in 0..repetitions {
        for &pair in black_box(pairs) {
            // Consume the full returned witness to retain all candidate arithmetic.
            if let Some(candidate) = black_box(component(black_box(pair))) {
                candidates += 1;
                for word in [candidate.squared_distance.to_bits()]
                    .into_iter()
                    .chain(candidate.local_a.to_array().map(f64::to_bits))
                    .chain(candidate.local_b.to_array().map(f64::to_bits))
                    .chain(candidate.barycentric_a.map(f64::to_bits))
                    .chain(candidate.barycentric_b.map(f64::to_bits))
                    .chain([candidate.triangle_a as u64, candidate.triangle_b as u64])
                {
                    checksum = checksum.rotate_left(7).wrapping_add(word);
                }
            } else {
                checksum = checksum.rotate_left(7).wrapping_add(0x9e37_79b9_7f4a_7c15);
            }
        }
    }
    black_box(BatchResult {
        checksum,
        candidates,
    })
}

fn profile_component(
    case: &str,
    name: &str,
    pairs: &[TracedPair],
    component: fn(TracedPair) -> Option<PairCandidate>,
) {
    assert_capture_disabled();
    assert!(
        !pairs.is_empty(),
        "component has no applicable traced inputs"
    );
    let repetitions = MINIMUM_BATCH_PAIRS.div_ceil(pairs.len());
    let expected = replay_batch(pairs, repetitions, component);
    let mut milliseconds = Vec::with_capacity(BATCHES);
    for batch in 0..WARMUPS + BATCHES {
        // Exactly one clock interval per whole batch, never per triangle pair.
        let start = Instant::now();
        let actual = replay_batch(pairs, repetitions, component);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(actual, expected, "component replay changed across batches");
        if batch >= WARMUPS {
            milliseconds.push(elapsed);
        }
    }
    let mut sorted = milliseconds.clone();
    sorted.sort_by(f64::total_cmp);
    let percentile = |percent: usize| sorted[(sorted.len() - 1) * percent / 100];
    let mean = milliseconds.iter().sum::<f64>() / milliseconds.len() as f64;
    println!(
        "DIAGNOSTIC_ONLY_NOT_PUBLISHABLE case={case} component={name} trace_inputs={} repetitions_per_batch={repetitions} replayed_pairs_per_batch={} warmups={WARMUPS} batches={BATCHES} batch_ms_min={:.9} p10={:.9} p50={:.9} p90={:.9} p95={:.9} max={:.9} mean={mean:.9} checksum={} returned_candidates={} batch_ms={milliseconds:?}",
        pairs.len(),
        pairs.len() * repetitions,
        sorted[0],
        percentile(10),
        percentile(50),
        percentile(90),
        percentile(95),
        sorted[sorted.len() - 1],
        expected.checksum,
        expected.candidates,
    );
    assert_capture_disabled();
}

#[test]
#[ignore = "manual native component profiler; diagnostic only, not competitor timings"]
fn frozen_serial_bvh_kernel_components() -> Result<(), Box<dyn Error>> {
    let cube = PreparedProximityMesh::new(&read_frozen_mesh("cube-grid-8.sfp")?)?;
    let sphere = PreparedProximityMesh::new(&read_frozen_mesh("sphere-deformed-24x12.sfp")?)?;
    println!(
        "DIAGNOSTIC_ONLY_NOT_PUBLISHABLE: fixed serial BVH input replay; includes replay, black_box, and checksum overhead; complete kernel includes disabled test-only TLS hook; component timings are not additive; no competitor comparison."
    );
    for (case, prepared_b) in [("cube-cube", &cube), ("cube-sphere", &sphere)] {
        let a = cube.identity();
        let b = prepared_b.instance(Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)))?;
        let options = ProximityOptions::default();
        let current_serial = minimum_instance_distance_mode::<
            false,
            PARALLEL_PROXIMITY_PAIR_THRESHOLD,
        >(a, b, options)?;
        let reference = minimum_instance_distance_mode::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
            a,
            b,
            ProximityOptions {
                broad_phase: ProximityBroadPhase::CompletePairs,
                ..options
            },
        )?;
        assert_semantic_bits(current_serial, reference);
        assert_eq!(
            reference.triangle_pair_tests,
            cube.triangles.len() * prepared_b.triangles.len()
        );
        let scope = TraceScope::start();
        let captured_serial = minimum_instance_distance_mode::<
            false,
            PARALLEL_PROXIMITY_PAIR_THRESHOLD,
        >(a, b, options)?;
        let pairs = scope.finish();
        assert_capture_disabled();
        assert_eq!(
            captured_serial, current_serial,
            "capture changed the full serial query result"
        );
        assert_semantic_bits(captured_serial, current_serial);
        assert_eq!(
            pairs.len(),
            captured_serial.triangle_pair_tests,
            "hook must capture every actual serial kernel call, including seed"
        );
        assert!(!pairs.is_empty());
        assert_eq!(captured_serial.relation, UnsignedSurfaceRelation::Separated);
        assert!(captured_serial.distance.is_finite() && captured_serial.distance > 0.0);
        let mut replay_best: Option<PairCandidate> = None;
        for &pair in &pairs {
            let complete = complete_pair(pair).expect("complete pair candidate");
            assert_candidate_bits(decomposed_pair(pair), complete);
            if replay_best.is_none_or(|best| complete.precedes(best)) {
                replay_best = Some(complete);
            }
        }
        let replayed =
            replay_query_result(replay_best.expect("nonempty trace"), a, b, captured_serial);
        assert_eq!(
            replayed, captured_serial,
            "replayed kernel winner changed full query output"
        );
        assert_semantic_bits(replayed, reference);
        let intersection_inputs: Vec<_> = pairs
            .iter()
            .copied()
            .filter(|pair| !pair.guaranteed_disjoint)
            .collect();
        println!(
            "DIAGNOSTIC_ONLY_NOT_PUBLISHABLE case={case} translation_x=3 serial_triangle_pair_tests={} serial_node_pair_tests={} trace_pairs={} intersection_applicable_pairs={} distance={} witness_a={} witness_b={} serial_reference_and_decomposition_verified=true",
            captured_serial.triangle_pair_tests,
            captured_serial.node_pair_tests,
            pairs.len(),
            intersection_inputs.len(),
            captured_serial.distance,
            captured_serial.witness_a.triangle,
            captured_serial.witness_b.triangle
        );
        profile_component(
            case,
            "complete_transformed_pair_kernel",
            &pairs,
            complete_pair,
        );
        profile_component(
            case,
            "six_vertex_to_triangle_candidates",
            &pairs,
            vertex_candidates,
        );
        profile_component(
            case,
            "nine_edge_to_edge_candidates",
            &pairs,
            edge_candidates,
        );
        // Seed uses guaranteed_disjoint=false, so each frozen query must exercise this.
        assert!(
            !intersection_inputs.is_empty(),
            "expected actual seed intersection checks"
        );
        profile_component(
            case,
            "intersection_checks_on_applicable_inputs",
            &intersection_inputs,
            intersection_candidates,
        );
    }
    Ok(())
}
