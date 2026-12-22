//! Native test-only observer of actual original leaf-row projection/edge opportunity.
//! Observes the actual original query; never selects a candidate result.
use super::*;
use std::error::Error;
use std::io::Read;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, MutexGuard};

static ENABLED: AtomicBool = AtomicBool::new(false);
static ACTIVE: Mutex<Option<Arc<Capture>>> = Mutex::new(None);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Record {
    key: (u32, usize, usize),
    counts: Census,
    edges: [EdgeOpportunity; 2],
}
#[derive(Default, Debug, PartialEq, Eq)]
struct EdgeOpportunity {
    admitted_pairs: usize,
    refused_pairs: usize,
    tested: usize,
    would_skip: usize,
    initial_would_skip: usize,
    upper_updates: usize,
}
impl EdgeOpportunity {
    fn add(&mut self, other: &Self) {
        self.admitted_pairs += other.admitted_pairs;
        self.refused_pairs += other.refused_pairs;
        self.tested += other.tested;
        self.would_skip += other.would_skip;
        self.initial_would_skip += other.initial_would_skip;
        self.upper_updates += other.upper_updates;
    }
}
#[derive(Default)]
struct Aggregate {
    rows: Vec<Record>,
}
impl Aggregate {
    fn edge_totals(&self, policy: usize) -> EdgeOpportunity {
        let mut total = EdgeOpportunity::default();
        for row in &self.rows {
            total.add(&row.edges[policy]);
        }
        total
    }
    fn totals(&self) -> Census {
        let mut total = Census::default();
        for row in &self.rows {
            let c = &row.counts;
            total.pairs += c.pairs;
            total.intersection_attempts += c.intersection_attempts;
            total.intersection_returns += c.intersection_returns;
            total.projection_calls += c.projection_calls;
            total.hits += c.hits;
            total.edge_pairs += c.edge_pairs;
            total.original_projection_calls += c.original_projection_calls;
            total.original_intersection_attempts += c.original_intersection_attempts;
            total.original_edge_pairs += c.original_edge_pairs;
        }
        total
    }
}
struct Capture {
    closed: AtomicBool,
    inflight: AtomicUsize,
    aggregate: Mutex<Aggregate>,
}
struct Scope {
    capture: Arc<Capture>,
    active: bool,
    thread_affine: PhantomData<Rc<()>>,
}
impl Scope {
    fn start() -> Self {
        let mut global = lock(&ACTIVE);
        if global.is_some() {
            drop(global);
            panic!("nested original-leaf capture");
        }
        let capture = Arc::new(Capture {
            closed: AtomicBool::new(false),
            inflight: AtomicUsize::new(0),
            aggregate: Mutex::new(Aggregate::default()),
        });
        *global = Some(Arc::clone(&capture));
        ENABLED.store(true, AtomicOrdering::Release);
        Self {
            capture,
            active: true,
            thread_affine: PhantomData,
        }
    }
    fn close(&mut self) {
        if !self.active {
            return;
        }
        let mut global = lock(&ACTIVE);
        if global
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &self.capture))
        {
            ENABLED.store(false, AtomicOrdering::Release);
            self.capture.closed.store(true, AtomicOrdering::Release);
            *global = None;
        }
        self.active = false;
    }
    fn finish(mut self) -> Aggregate {
        assert_eq!(
            self.capture.inflight.load(AtomicOrdering::Acquire),
            0,
            "cannot finish with a live leaf row"
        );
        self.close();
        let mut result = std::mem::take(&mut *lock(&self.capture.aggregate));
        result.rows.sort_by_key(|row| row.key);
        result
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        self.close();
    }
}

pub(in super::super) struct ObservedRow {
    capture: Arc<Capture>,
    memo: RowMemo,
    key: (u32, usize, usize),
    edges: [EdgeOpportunity; 2],
}
pub(in super::super) fn begin_row(
    triangle_a: Triangle64,
    a: [DVec3; 3],
    start_b: usize,
    end_b: usize,
) -> Option<ObservedRow> {
    if !ENABLED.load(AtomicOrdering::Acquire) {
        return None;
    }
    let capture = lock(&ACTIVE).as_ref().map(Arc::clone)?;
    capture.inflight.fetch_add(1, AtomicOrdering::AcqRel);
    Some(ObservedRow {
        capture,
        memo: RowMemo::new(triangle_a, a),
        key: (triangle_a.index, start_b, end_b),
        edges: Default::default(),
    })
}
impl ObservedRow {
    pub(in super::super) fn observe(
        &mut self,
        triangle_b: Triangle64,
        b: [DVec3; 3],
        ids: [u32; 3],
        disjoint: bool,
        original: PairCandidate,
    ) {
        if self.capture.closed.load(AtomicOrdering::Acquire) {
            return;
        }
        let mut counted_original = RowMemo::new(self.memo.triangle_a, self.memo.a);
        let counted = counted_original.pair::<false>(triangle_b, b, ids, disjoint);
        assert_candidate_bits(original, counted);
        let memo = self.memo.pair::<true>(triangle_b, b, ids, disjoint);
        assert_candidate_bits(original, memo);
        for (edges, auditor) in self.edges.iter_mut().zip([
            single_axis_edge_proof::audit_edge_tail,
            single_axis_edge_proof::audit_edge_tail_witness_axis,
        ]) {
            if let Some(census) =
                auditor(self.memo.triangle_a, triangle_b, self.memo.a, b, disjoint)
            {
                edges.admitted_pairs += 1;
                edges.tested += census.tested;
                edges.would_skip += census.would_skip;
                edges.initial_would_skip += census.initial_would_skip;
                edges.upper_updates += census.upper_updates;
            } else {
                edges.refused_pairs += 1;
            }
        }
        self.memo.census.original_projection_calls += counted_original.census.projection_calls;
        self.memo.census.original_intersection_attempts +=
            counted_original.census.intersection_attempts;
        self.memo.census.original_edge_pairs += counted_original.census.edge_pairs;
    }
}
impl Drop for ObservedRow {
    fn drop(&mut self) {
        if !self.capture.closed.load(AtomicOrdering::Acquire) {
            lock(&self.capture.aggregate).rows.push(Record {
                key: self.key,
                counts: std::mem::take(&mut self.memo.census),
                edges: std::mem::take(&mut self.edges),
            });
        }
        self.capture.inflight.fetch_sub(1, AtomicOrdering::AcqRel);
    }
}

#[test]
#[ignore = "root-only global observer-state checks; run isolated with one test thread"]
fn scope_disabled_nested_unwind_and_old_rows_are_isolated() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let triangle_a = triangle(1, a);
    assert!(begin_row(triangle_a, a, 0, 1).is_none());
    {
        let scope = Scope::start();
        assert!(std::panic::catch_unwind(Scope::start).is_err());
        let mut row = begin_row(triangle_a, a, 0, 1).unwrap();
        let b = a.map(|p| p + DVec3::Z);
        let source_b = triangle(2, b);
        let original = triangle_pair_distance_transformed(triangle_a, source_b, a, b, true);
        row.observe(source_b, b, [0, u32::MAX, 2], true, original);
        drop(row);
        assert_eq!(scope.finish().totals().projection_calls, 6);
    }
    assert!(begin_row(triangle_a, a, 0, 1).is_none());
    assert!(
        std::panic::catch_unwind(|| {
            let _scope = Scope::start();
            let _row = begin_row(triangle_a, a, 0, 1).unwrap();
            panic!("intentional unwind");
        })
        .is_err()
    );
    assert!(begin_row(triangle_a, a, 0, 1).is_none());
    let scope = Scope::start();
    let old_row = begin_row(triangle_a, a, 0, 1).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scope.finish())).is_err());
    let next = Scope::start();
    drop(old_row);
    assert!(next.finish().rows.is_empty());
}

fn read_word(bytes: &[u8], offset: &mut usize) -> Result<u32, Box<dyn Error>> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let word = bytes.get(*offset..end).ok_or("truncated SFP1")?;
    *offset = end;
    Ok(u32::from_le_bytes(word.try_into()?))
}
fn read_source(name: &str) -> Result<Mesh, Box<dyn Error>> {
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
        return Err("invalid SFP1".into());
    }
    let mut offset = 4;
    let vertices = read_word(&bytes, &mut offset)? as usize;
    let faces = read_word(&bytes, &mut offset)? as usize;
    let _target = read_word(&bytes, &mut offset)?;
    let _policy = read_word(&bytes, &mut offset)?;
    let expected = vertices
        .checked_add(faces)
        .and_then(|n| n.checked_mul(12))
        .and_then(|n| n.checked_add(20))
        .ok_or("SFP1 size overflow")?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != expected
    {
        return Err("SFP1 bounds".into());
    }
    let mut points = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let point = [
            f32::from_bits(read_word(&bytes, &mut offset)?),
            f32::from_bits(read_word(&bytes, &mut offset)?),
            f32::from_bits(read_word(&bytes, &mut offset)?),
        ];
        if point.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite source".into());
        }
        points.push(point);
    }
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..faces {
        let face = [
            read_word(&bytes, &mut offset)?,
            read_word(&bytes, &mut offset)?,
            read_word(&bytes, &mut offset)?,
        ];
        if face.iter().any(|&index| index as usize >= vertices)
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
        {
            return Err("invalid source face".into());
        }
        triangles.push(face);
    }
    assert_eq!(offset, bytes.len());
    Ok(Mesh::new(points, triangles)?)
}

fn assert_report_bits(left: MeshProximity, right: MeshProximity) {
    assert_eq!(left.distance.to_bits(), right.distance.to_bits());
    assert_eq!(
        left.squared_distance.to_bits(),
        right.squared_distance.to_bits()
    );
    for (a, b) in [
        (left.witness_a, right.witness_a),
        (left.witness_b, right.witness_b),
    ] {
        assert_eq!(a.triangle, b.triangle);
        assert_eq!(a.position.map(f64::to_bits), b.position.map(f64::to_bits));
        assert_eq!(
            a.barycentric.map(f64::to_bits),
            b.barycentric.map(f64::to_bits)
        );
    }
    assert_eq!(left.relation, right.relation);
    assert_eq!(left.broad_phase, right.broad_phase);
    assert_eq!(left.node_pair_tests, right.node_pair_tests);
    assert_eq!(left.triangle_pair_tests, right.triangle_pair_tests);
}

#[test]
#[ignore = "manual original-public-query opportunity census; no timing"]
fn frozen_actual_original_leaf_projection_opportunity() -> Result<(), Box<dyn Error>> {
    let cube = PreparedProximityMesh::new(&read_source("cube-grid-8.sfp")?)?;
    let sphere = PreparedProximityMesh::new(&read_source("sphere-deformed-24x12.sfp")?)?;
    let mut reference_counts: [Option<[usize; 12]>; 4] = [None; 4];
    for threads in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        for (case, (name, operand_b)) in [("cube-cube", &cube), ("cube-sphere", &sphere)]
            .into_iter()
            .enumerate()
        {
            for reverse in [false, true] {
                let x = cube.identity();
                let y =
                    operand_b.instance(Mat4::from_translation(glam::Vec3::new(3.0, 0.0, 0.0)))?;
                let (a, b) = if reverse { (y, x) } else { (x, y) };
                let query = || a.minimum_distance(b, ProximityOptions::default());
                let before = pool.install(query)?;
                let scope = Scope::start();
                let observed = pool.install(query)?;
                let aggregate = scope.finish();
                let after = pool.install(query)?;
                assert_report_bits(before, observed);
                assert_report_bits(before, after);
                let counts = aggregate.totals();
                // The original query evaluates its seed once outside leaf rows.
                assert_eq!(counts.pairs + 1, observed.triangle_pair_tests);
                assert_eq!(
                    counts.original_projection_calls,
                    counts.projection_calls + counts.hits
                );
                assert_eq!(
                    counts.original_intersection_attempts,
                    counts.intersection_attempts
                );
                assert_eq!(counts.original_edge_pairs, counts.edge_pairs);
                let productive = aggregate
                    .rows
                    .iter()
                    .filter(|row| row.counts.hits > 0)
                    .count();
                let census_bits = [
                    aggregate.rows.len(),
                    productive,
                    counts.pairs,
                    counts.intersection_attempts,
                    counts.intersection_returns,
                    counts.projection_calls,
                    counts.hits,
                    counts.edge_pairs,
                    counts.original_projection_calls,
                    counts.original_intersection_attempts,
                    counts.original_edge_pairs,
                    observed.node_pair_tests,
                ];
                let slot = &mut reference_counts[case * 2 + usize::from(reverse)];
                if let Some(reference) = slot {
                    assert_eq!(*reference, census_bits);
                } else {
                    *slot = Some(census_bits);
                }
                println!(
                    "{name} reverse={reverse} threads={threads} rows={} productive_rows={productive} counts={counts:?}",
                    aggregate.rows.len()
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual isolated original-public-query single-axis edge census; no timing"]
fn frozen_actual_original_leaf_single_axis_edge_opportunity() -> Result<(), Box<dyn Error>> {
    let cube = PreparedProximityMesh::new(&read_source("cube-grid-8.sfp")?)?;
    let sphere = PreparedProximityMesh::new(&read_source("sphere-deformed-24x12.sfp")?)?;
    let mut reference_counts: [Option<[EdgeOpportunity; 2]>; 4] = std::array::from_fn(|_| None);
    for threads in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        for (case, (name, operand_b)) in [("cube-cube", &cube), ("cube-sphere", &sphere)]
            .into_iter()
            .enumerate()
        {
            for reverse in [false, true] {
                let x = cube.identity();
                let y =
                    operand_b.instance(Mat4::from_translation(glam::Vec3::new(3.0, 0.0, 0.0)))?;
                let (a, b) = if reverse { (y, x) } else { (x, y) };
                let query = || a.minimum_distance(b, ProximityOptions::default());
                let before = pool.install(query)?;
                let scope = Scope::start();
                let observed = pool.install(query)?;
                let aggregate = scope.finish();
                let after = pool.install(query)?;
                assert_report_bits(before, observed);
                assert_report_bits(before, after);
                let both_counts = [aggregate.edge_totals(0), aggregate.edge_totals(1)];
                for (policy, counts) in both_counts.iter().enumerate() {
                    assert_eq!(
                        counts.admitted_pairs + counts.refused_pairs + 1,
                        observed.triangle_pair_tests
                    );
                    assert_eq!(counts.tested, counts.admitted_pairs * 9);
                    assert_eq!(
                        counts.refused_pairs, 0,
                        "all frozen nonseed leaf pairs must be admitted"
                    );
                    assert_eq!(aggregate.totals().original_edge_pairs, counts.tested);
                    assert!(counts.would_skip <= counts.tested);
                    assert!(counts.initial_would_skip <= counts.tested);
                    println!(
                        "single_axis_edge policy={policy} case={name} reverse={reverse} threads={threads} rows={} counts={counts:?} seed_excluded=true no_executed_skips=true",
                        aggregate.rows.len()
                    );
                }
                let slot = &mut reference_counts[case * 2 + usize::from(reverse)];
                if let Some(reference) = slot {
                    assert_eq!(reference, &both_counts);
                } else {
                    *slot = Some(both_counts);
                }
            }
        }
    }
    Ok(())
}
