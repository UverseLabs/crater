//! Development screen, not certified competitor-matrix evidence.
//!
//! `repair-gpu-screen SCALE COPIES SAMPLES WORKLOAD` with SCALE = small |
//! medium | huge | giant (the feature-matrix deformed spheres with every
//! repair defect, see `defective`), or SEGMENTSxRINGS for a sphere of
//! another size (small is 32x16), and WORKLOAD =
//!
//! - `diagnose`: `diagnose_mesh_repair` without self-intersections (edge
//!   incidence, boundary loops, fans, duplicates, topology and geometry);
//! - `si`: the same with the self-intersection diagnosis at the default
//!   limits (huge and giant exceed the 50M candidate-pair limit: the result
//!   is that `ResourceLimit` error on both sides);
//! - `repair`: `repair_mesh` with certified duplicate removal, exact seam
//!   stitching and planar hole filling (self-intersections disabled);
//! - `flat`: the same repair through `repair_mesh_flat` (flat provenance;
//!   its `into_result` is checked once, outside the timer, to equal the
//!   `repair_mesh` result bit for bit);
//! - `lean`: `lean_repair_mesh` with `LeanRepairOptions::trueform_equivalent`
//!   (exact weld, degenerate and any-winding duplicate removal, compaction,
//!   then the boundary edges and loops: the steps of Trueform's
//!   `cleaned` + `boundary_paths`);
//! - `lean-complete`: the same lean call with all ordered output paths
//!   included in the resident fence; the screen requires actual device output.
//! - `profile`: one CPU call of each.
//!
//! Lanes, COPIES meshes per call, back to back:
//!
//! - `cpu-only`: the CPU function per copy;
//! - `gpu-only`: input resident on the GPU; the clock stops at the
//!   completion fence of the GPU diagnosis (the host's f64 sums are not
//!   included); the result is downloaded after the clock for the check;
//! - `gpu-cpu`: every call uploads its input and emits the complete result
//!   to host memory inside the clock (diagnoses and lean repairs of several
//!   copies are pipelined across one diagnoser per copy).
//!
//! The last call of every lane is compared with the CPU result (equal
//! values, or the equal error) outside the timer.
//!
//! Diagnostic knobs (environment, GPU lanes only; never set for reported
//! cells):
//!
//! - `REPAIR_SCREEN_IDLE_MS`: sleep that long before every call, outside
//!   the clock (the GPU duty cycle of the lane);
//! - `REPAIR_SCREEN_ALTERNATE`: the `diagnose` lanes alternate between the
//!   mesh and a copy without its last triangle, without forgetting the
//!   resident mesh (a small suffix upload and a rebuild of the passes per
//!   call, as inside a repair);
//! - `REPAIR_SCREEN_GPU_WARM=small|medium|huge`: a second thread keeps the
//!   GPU busy with back-to-back diagnoses of that mesh;
//! - `REPAIR_SCREEN_NO_PACK`: triangle uploads are sent unpacked (three
//!   words per triangle);
//! - `REPAIR_SCREEN_DOUBLE_PERMILLE=n`: the mesh gets a second copy of n
//!   in 1000 of its triangles (1000: a doubled surface), all of them
//!   duplicate facets the repair removes;
//! - `REPAIR_SCREEN_CPU_BELOW=n`: the GPU repair lanes run meshes with fewer
//!   triangles than n on the CPU pipeline (0: never);
//! - `REPAIR_SCREEN_DERIVE_DIVISOR=n`, `REPAIR_SCREEN_DERIVE_FLOOR=n`: the
//!   cutoff of the derived diagnosis after duplicate removal (a divisor
//!   of 0 lifts it).
//!
//! The gpu-only `diagnose` lane also prints the medians of its submit and
//! fence-wait parts.
use std::{error::Error, hint::black_box, time::{Duration, Instant}};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_repair::{GpuMeshRepair, GpuMeshRepairError};
use crater::gpu_cleanup::GpuPreparedMeshCleanup;
use crater::repair::{
    BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillPolicy, HoleMaterialPolicy,
    LeanRepairOptions, LeanRepairResult, MeshRepairDiagnostics, MeshRepairOptions,
    MeshRepairFlatReport, MeshRepairFlatResult, MeshRepairReport, RepairError,
    RepairResourceLimits, SelfIntersectionPolicy, UnfillableHolePolicy, diagnose_mesh_repair,
    lean_repair_mesh, repair_mesh, repair_mesh_flat,
};
use crater::{Mesh, primitives};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The allocator of the feature-matrix binaries.
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const WARMUP_TIME: Duration = Duration::from_millis(500);

fn distribution(samples: Vec<f64>) -> Value {
    if samples.is_empty() {
        return Value::Null;
    }
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "samples": ordered.len()})
}

/// The deformed sphere with every repair defect: a split seam ring (two
/// exactly coincident, oppositely directed boundary loops), removed
/// triangles (three-edge holes), same- and opposite-winding duplicate
/// facets, repeated-index degenerate facets and free triangles crossing
/// the surface.
fn defective(segments: u32, rings: u32) -> Result<Mesh> {
    let base = primitives::deformed_sphere(1.0, segments, rings)?;
    let mut vertices = base.vertices().to_vec();
    let mut triangles = base.triangles().to_vec();
    // Split the seam: triangles of the band below seam ring `k` use copies.
    let k = rings / 2;
    let ring_first = 1 + (k - 1) * segments;
    let copy_first = vertices.len() as u32;
    for segment in 0..segments {
        vertices.push(vertices[(ring_first + segment) as usize]);
    }
    let band_first = (segments + 2 * (k - 1) * segments) as usize;
    for triangle in &mut triangles[band_first..band_first + 2 * segments as usize] {
        for vertex in triangle.iter_mut() {
            if (ring_first..ring_first + segments).contains(vertex) {
                *vertex = copy_first + (*vertex - ring_first);
            }
        }
    }
    // Holes: drop isolated triangles away from the seam and the poles.
    let holes = 8usize;
    let count = triangles.len();
    let mut removed = Vec::new();
    for hole in 0..holes {
        let ring = 2 + (hole as u32 * (rings - 6)) / holes as u32;
        let ring = if ring + 1 >= k && ring <= k + 1 { ring + 3 } else { ring };
        let segment = (hole as u32 * 7 + 3) % segments;
        removed.push((segments + 2 * (ring - 1) * segments + 2 * segment) as usize);
    }
    removed.sort_unstable();
    removed.dedup();
    let kept: Vec<[u32; 3]> = (0..count)
        .filter(|index| removed.binary_search(index).is_err())
        .map(|index| triangles[index])
        .collect();
    let mut triangles = kept;
    // Duplicates (same and opposite winding) and repeated-index degenerates.
    let original = triangles.len();
    for index in 0..8usize {
        let [a, b, c] = triangles[(index * 7919 + 11) % original];
        triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
    }
    for index in 0..4usize {
        let [a, _, c] = triangles[(index * 104_729 + 5) % original];
        triangles.push([a, a, c]);
    }
    // Free triangles crossing the surface near a few vertices.
    for index in 0..4usize {
        let anchor = vertices[(index * 31 + 7) % base.vertex_count()];
        let p = |scale: f32, shift: [f32; 3]| {
            [
                anchor[0] * scale + shift[0],
                anchor[1] * scale + shift[1],
                anchor[2] * scale + shift[2],
            ]
        };
        let first = vertices.len() as u32;
        vertices.push(p(0.97, [0.0, 0.0, 0.0]));
        vertices.push(p(1.03, [0.004, 0.0, 0.0]));
        vertices.push(p(1.03, [0.0, 0.004, 0.003]));
        triangles.push([first, first + 1, first + 2]);
    }
    Ok(Mesh::new(vertices, triangles)?)
}

fn repair_options(limits: RepairResourceLimits) -> MeshRepairOptions {
    MeshRepairOptions {
        boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
        hole_fill: HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole: 64,
            material: HoleMaterialPolicy::MajorityBoundary,
            unfillable: UnfillableHolePolicy::Preserve,
        },
        self_intersections: SelfIntersectionPolicy::Disabled,
        duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
        limits,
        ..MeshRepairOptions::default()
    }
}

type Outcome = std::result::Result<Output, RepairError>;

#[derive(Debug, PartialEq)]
enum Output {
    Diagnostics(Box<MeshRepairDiagnostics>),
    Repaired(Box<(Mesh, MeshRepairReport)>),
    RepairedFlat(Box<(Mesh, MeshRepairFlatReport)>),
    Lean(Box<LeanRepairResult>),
}

fn flat(result: MeshRepairFlatResult) -> Output {
    Output::RepairedFlat(Box::new((result.mesh, result.report)))
}

#[derive(Clone, Copy)]
enum Work {
    Diagnose(SelfIntersectionPolicy, RepairResourceLimits),
    Repair(MeshRepairOptions),
    Flat(MeshRepairOptions),
    Lean(LeanRepairOptions),
}

fn cpu(mesh: &Mesh, work: Work) -> Outcome {
    match work {
        Work::Diagnose(policy, limits) => diagnose_mesh_repair(mesh, policy, limits)
            .map(|diagnostics| Output::Diagnostics(Box::new(diagnostics))),
        Work::Repair(options) => repair_mesh(mesh, options)
            .map(|result| Output::Repaired(Box::new((result.mesh, result.report)))),
        Work::Flat(options) => repair_mesh_flat(mesh, options).map(flat),
        Work::Lean(options) => {
            lean_repair_mesh(mesh, options).map(|result| Output::Lean(Box::new(result)))
        }
    }
}

/// Splits a GPU result into the CPU-comparable outcome; device errors stop
/// the screen.
fn gpu_outcome<T>(
    result: std::result::Result<T, GpuMeshRepairError>,
    wrap: impl FnOnce(T) -> Output,
) -> Result<Outcome> {
    match result {
        Ok(value) => Ok(Ok(wrap(value))),
        Err(GpuMeshRepairError::Repair(error)) => Ok(Err(error)),
        Err(error) => Err(error.into()),
    }
}

fn diagnostics(value: MeshRepairDiagnostics) -> Output {
    Output::Diagnostics(Box::new(value))
}

fn summary(outcome: &Outcome) -> String {
    match outcome {
        Ok(Output::Diagnostics(d)) => format!(
            "diagnostics: boundary {} non-manifold {} loops {} dups {} fans {} candidates {} \
             narrow {} contacts {}",
            d.topology.boundary_edges,
            d.topology.non_manifold_edges,
            d.boundary_loops,
            d.duplicate_facets.len(),
            d.disconnected_vertex_fans,
            d.self_intersections.broad_phase_candidates,
            d.self_intersections.exact_narrow_phase_tests,
            d.self_intersections.contacts.len()
        ),
        Ok(Output::Repaired(result)) => format!(
            "repaired: F {} stitch {:?} fills {} removed {}",
            result.0.triangle_count(),
            result.1.boundary_stitch_status,
            result.1.hole_fills.len(),
            result.1.removed_duplicate_facets.len()
        ),
        Ok(Output::RepairedFlat(result)) => format!(
            "repaired (flat): F {} stitch {:?} fills {} removed {}",
            result.0.triangle_count(),
            result.1.boundary_stitch_status,
            result.1.hole_fills.len(),
            result.1.removed_duplicate_facets.len()
        ),
        Ok(Output::Lean(result)) => format!(
            "lean: F {} boundary {} loops {} trails {}",
            result.mesh.triangle_count(),
            result.boundary_edges,
            result.boundary_loops.len(),
            result.open_boundary_trails
        ),
        Err(error) => format!("error: {error}"),
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scale, copies, samples, workload] = args.as_slice() else {
        return Err("usage: repair-gpu-screen SCALE COPIES SAMPLES WORKLOAD".into());
    };
    let (copies, samples): (usize, usize) = (copies.parse()?, samples.parse()?);
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        other => match other.split_once('x') {
            Some((segments, rings)) => (segments.parse()?, rings.parse()?),
            None => return Err("scale must be small|medium|huge|giant|SEGMENTSxRINGS".into()),
        },
    };
    // `RAYON_NUM_THREADS` (for the digest at several pool sizes); 16 otherwise.
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(16);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let mut mesh = defective(segments, rings)?;
    let double_permille = std::env::var("REPAIR_SCREEN_DOUBLE_PERMILLE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&permille| (1..=1000).contains(&permille));
    if let Some(permille) = double_permille {
        let mut triangles = mesh.triangles().to_vec();
        for (index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            // Evenly spread: triangle `index` when it starts a new thousandth.
            if (index * permille) / 1000 != ((index + 1) * permille) / 1000 {
                triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
            }
        }
        // The triangles that touch a vertex of an appended copy: what the
        // derived diagnosis after the removal recounts.
        let original = mesh.triangle_count();
        let mut member = vec![false; mesh.vertex_count()];
        for triangle in &triangles[original..] {
            for &vertex in triangle {
                member[vertex as usize] = true;
            }
        }
        let near = triangles
            .iter()
            .filter(|triangle| triangle.iter().any(|&vertex| member[vertex as usize]))
            .count();
        eprintln!(
            "doubled: {} triangles, {} appended, {near} touch a vertex of an appended one",
            triangles.len(),
            triangles.len() - original
        );
        mesh = Mesh::new(mesh.vertices().to_vec(), triangles)?;
    }
    let limits = RepairResourceLimits::default();
    let work = match workload.as_str() {
        "profile" => return profile(&mesh),
        "digest" => return digest(),
        "export" => return export(&mesh),
        "diagnose" => Work::Diagnose(SelfIntersectionPolicy::Disabled, limits),
        "si" => Work::Diagnose(SelfIntersectionPolicy::Diagnose, limits),
        "repair" => Work::Repair(repair_options(limits)),
        "flat" => Work::Flat(repair_options(limits)),
        "lean" | "lean-complete" => Work::Lean(LeanRepairOptions::trueform_equivalent()),
        _ => return Err("workload must be profile|diagnose|si|repair|flat|lean|lean-complete".into()),
    };
    let device = pollster::block_on(GpuMeshDevice::request())?;
    if workload == "lean-complete" {
        eprintln!("{} {:?}", device.adapter_name(), device.adapter_backend());
    }
    let idle = std::env::var("REPAIR_SCREEN_IDLE_MS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .map(|ms| Duration::from_secs_f64(ms / 1000.0));
    let alternate = match std::env::var_os("REPAIR_SCREEN_ALTERNATE") {
        Some(_) => {
            let triangles = mesh.triangles();
            Some(Mesh::new(
                mesh.vertices().to_vec(),
                triangles[..triangles.len() - 1].to_vec(),
            )?)
        }
        None => None,
    };
    let warm_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let warm = match std::env::var("REPAIR_SCREEN_GPU_WARM") {
        Ok(scale) => {
            let (segments, rings) = match scale.as_str() {
                "small" => (32, 16),
                "medium" => (160, 96),
                "huge" => (512, 512),
                _ => return Err("REPAIR_SCREEN_GPU_WARM must be small|medium|huge".into()),
            };
            let load = defective(segments, rings)?;
            let mut repair = device.mesh_repair()?;
            let stop = warm_stop.clone();
            Some(std::thread::spawn(move || {
                let mut calls = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let done = repair
                        .submit_diagnosis(&load, SelfIntersectionPolicy::Disabled, limits)
                        .and_then(|diagnosis| diagnosis.wait_resident());
                    if done.is_err() {
                        break;
                    }
                    calls += 1;
                }
                calls
            }))
        }
        Err(_) => None,
    };
    // One diagnoser per copy (their GPU work overlaps the host finish of
    // the others) unless that much memory is unreasonable.
    let parallel = copies * mesh.triangle_count() <= 6_000_000;
    let instances = if parallel { copies } else { 1 };
    let setup_start = Instant::now();
    let mut repairs: Vec<GpuMeshRepair> = (0..instances)
        .map(|_| device.mesh_repair())
        .collect::<std::result::Result<_, _>>()?;
    let knob = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
    };
    let (derive_divisor, derive_floor) = (
        knob("REPAIR_SCREEN_DERIVE_DIVISOR"),
        knob("REPAIR_SCREEN_DERIVE_FLOOR"),
    );
    if derive_divisor.is_some() || derive_floor.is_some() {
        for repair in &mut repairs {
            let (divisor, floor) = repair.derive_cutoff();
            repair.set_derive_cutoff(
                derive_divisor.unwrap_or(divisor),
                derive_floor.unwrap_or(floor),
            );
        }
    }
    if let Some(triangles) = knob("REPAIR_SCREEN_CPU_BELOW") {
        for repair in &mut repairs {
            repair.set_cpu_below_triangles(triangles);
        }
    }
    if std::env::var_os("REPAIR_SCREEN_NO_PACK").is_some() {
        for repair in &mut repairs {
            repair.set_pack_min_triangles(usize::MAX);
        }
    }
    let mut cleanups: Vec<GpuPreparedMeshCleanup> = if matches!(work, Work::Lean(_)) {
        (0..instances)
            .map(|_| device.prepare_mesh_cleanup(&mesh))
            .collect::<std::result::Result<_, _>>()?
    } else {
        Vec::new()
    };
    let setup_ms = setup_start.elapsed().as_secs_f64() * 1000.0;
    let reference_start = Instant::now();
    let reference = cpu(&mesh, work);
    let reference_ms = reference_start.elapsed().as_secs_f64() * 1000.0;
    eprintln!("{scale} x{copies} {workload}: CPU {reference_ms:.1} ms {}", summary(&reference));
    if let (Work::Flat(options), Ok(Output::RepairedFlat(result))) = (work, &reference) {
        // The flat report expands to the `repair_mesh` report, bit for bit.
        let expanded = MeshRepairFlatResult {
            mesh: result.0.clone(),
            report: result.1.clone(),
        }
        .into_result();
        let legacy = repair_mesh(&mesh, options)?;
        if expanded.mesh != legacy.mesh || expanded.report != legacy.report {
            return Err("repair_mesh_flat(..).into_result() differs from repair_mesh".into());
        }
        eprintln!("flat report expands to the repair_mesh report: equal");
    }
    // Long CPU calls: one round and fewer samples (and no x10 CPU call when
    // it would take minutes; that cell is extrapolated, see the JSON).
    let cpu_call_ms = reference_ms * copies as f64;
    let cpu_extrapolated = cpu_call_ms > 40_000.0;
    let budget = Duration::from_secs(if mesh.triangle_count() > 1_000_000 { 12 } else { 8 });
    let lanes: Vec<&str> = match work {
        Work::Diagnose(..) | Work::Lean(_) => vec!["cpu-only", "gpu-only", "gpu-cpu"],
        Work::Repair(_) | Work::Flat(_) => vec!["cpu-only", "gpu-cpu"],
    };
    let mut rounds = Vec::new();
    let mut host_pairs = 0usize;
    let mut host_fans = 0usize;
    let mut gpu_counts = (0, 0);
    for round in 0..2 {
        let order: Vec<&str> = if round == 0 {
            lanes.clone()
        } else {
            lanes.iter().rev().copied().collect()
        };
        for &lane in &order {
            if lane == "cpu-only" && (cpu_extrapolated || (round == 1 && cpu_call_ms > 4_000.0)) {
                continue;
            }
            // `REPAIR_SCREEN_GPU_ONLY` set: GPU lanes only (for A/B holds
            // whose CPU cells are measured in separate runs).
            if lane == "cpu-only" && std::env::var_os("REPAIR_SCREEN_GPU_ONLY").is_some() {
                continue;
            }
            let mut times = Vec::new();
            let mut sustained = Vec::new();
            let mut first = None;
            let lane_start = Instant::now();
            let warmups = if lane == "cpu-only" && cpu_call_ms > 1_000.0 { 0 } else { 2 };
            let mut calls = 0usize;
            let mut submit_ms = Vec::new();
            let mut fence_ms = Vec::new();
            loop {
                if let (Some(idle), true) = (idle, lane != "cpu-only") {
                    std::thread::sleep(idle);
                }
                let warming = calls < warmups
                    || (lane != "cpu-only" && lane_start.elapsed() < WARMUP_TIME && calls < 50);
                let done = !warming
                    && (times.len() + 1 >= samples
                        || (lane_start.elapsed() > budget && times.len() + 1 >= 3));
                let last = done;
                // The alternate mesh on every second call, never on the last.
                let target = match &alternate {
                    Some(other) if !last && calls % 2 == 1 => other,
                    _ => &mesh,
                };
                let start = Instant::now();
                let mut complete_fence = None;
                let mut per_call = Vec::with_capacity(copies);
                let mut finals: Vec<Outcome> = Vec::new();
                match (lane, work) {
                    ("cpu-only", _) => {
                        for _ in 0..copies {
                            let call = Instant::now();
                            let outcome = cpu(&mesh, work);
                            per_call.push(call.elapsed());
                            black_box(&outcome);
                            if last {
                                finals.push(outcome);
                            }
                        }
                    }
                    ("gpu-only", Work::Diagnose(policy, limits)) => {
                        if parallel {
                            let mut pending = Vec::with_capacity(copies);
                            for repair in repairs.iter_mut() {
                                pending.push(repair.submit_diagnosis(target, policy, limits)?);
                            }
                            let submitted = start.elapsed();
                            for diagnosis in &pending {
                                diagnosis.wait_resident()?;
                                per_call.push(start.elapsed());
                            }
                            let stop = start.elapsed();
                            if !warming {
                                submit_ms.push(submitted.as_secs_f64() * 1000.0);
                                fence_ms.push((stop - submitted).as_secs_f64() * 1000.0);
                            }
                            per_call = vec![stop / copies as u32; copies];
                            if last {
                                for diagnosis in pending {
                                    finals.push(gpu_outcome(
                                        pollster::block_on(diagnosis.download()),
                                        diagnostics,
                                    )?);
                                }
                            }
                        } else {
                            for copy in 0..copies {
                                let call = Instant::now();
                                let diagnosis = repairs[0].submit_diagnosis(&mesh, policy, limits)?;
                                diagnosis.wait_resident()?;
                                per_call.push(call.elapsed());
                                if last && copy + 1 == copies {
                                    finals.push(gpu_outcome(
                                        pollster::block_on(diagnosis.download()),
                                        diagnostics,
                                    )?);
                                }
                            }
                        }
                    }
                    ("gpu-cpu", Work::Diagnose(policy, limits)) => {
                        // Every call uploads its input and emits the full
                        // diagnosis to host memory.
                        if parallel {
                            let mut pending = Vec::with_capacity(copies);
                            for repair in repairs.iter_mut() {
                                if alternate.is_none() {
                                    repair.forget_resident();
                                }
                                pending.push(repair.submit_diagnosis(target, policy, limits)?);
                            }
                            for diagnosis in pending {
                                let outcome = gpu_outcome(
                                    pollster::block_on(diagnosis.download()),
                                    diagnostics,
                                )?;
                                per_call.push(start.elapsed());
                                black_box(&outcome);
                                if last {
                                    finals.push(outcome);
                                }
                            }
                            // Per-call latency of call k: its own share of
                            // the back-to-back stream.
                            let mut previous = Duration::ZERO;
                            for at in per_call.iter_mut() {
                                let own = *at - previous;
                                previous = *at;
                                *at = own;
                            }
                        } else {
                            for _ in 0..copies {
                                let call = Instant::now();
                                repairs[0].forget_resident();
                                let outcome = gpu_outcome(
                                    pollster::block_on(repairs[0].diagnose(&mesh, policy, limits)),
                                    diagnostics,
                                )?;
                                per_call.push(call.elapsed());
                                black_box(&outcome);
                                if last {
                                    finals.push(outcome);
                                }
                            }
                        }
                        host_pairs = repairs[0].host_pair_decisions();
                        host_fans = repairs[0].host_fan_decisions();
                    }
                    ("gpu-cpu", Work::Repair(options)) => {
                        for copy in 0..copies {
                            let repair = &mut repairs[copy % instances];
                            let call = Instant::now();
                            repair.forget_resident();
                            let before = repair.diagnosis_counts();
                            let outcome = gpu_outcome(
                                pollster::block_on(repair.repair(&mesh, options)),
                                |result| Output::Repaired(Box::new((result.mesh, result.report))),
                            )?;
                            per_call.push(call.elapsed());
                            let after = repair.diagnosis_counts();
                            gpu_counts = (after.0 - before.0, after.1 - before.1);
                            black_box(&outcome);
                            if last {
                                finals.push(outcome);
                            }
                        }
                    }
                    ("gpu-cpu", Work::Flat(options)) => {
                        for copy in 0..copies {
                            let repair = &mut repairs[copy % instances];
                            repair.forget_resident();
                            let before = repair.diagnosis_counts();
                            let outcome = gpu_outcome(
                                pollster::block_on(repair.repair_flat(&mesh, options)),
                                flat,
                            )?;
                            let after = repair.diagnosis_counts();
                            gpu_counts = (after.0 - before.0, after.1 - before.1);
                            black_box(&outcome);
                            if last {
                                finals.push(outcome);
                            }
                        }
                    }
                    ("gpu-only", Work::Lean(options)) if workload == "lean-complete" => {
                        use crater::gpu_repair::GpuCompleteLeanRepair;
                        for group in (0..copies).step_by(instances) {
                            let mut completed = Vec::with_capacity(instances);
                            let mut submitted = Vec::with_capacity(instances);
                            for (repair, cleanup) in repairs.iter_mut().zip(cleanups.iter_mut()) {
                                submitted.push(repair.lean_repair_submit(cleanup, options)?);
                            }
                            for submission in submitted {
                                let result = pollster::block_on(async {
                                    submission.resolve().await?.complete().await
                                })?;
                                let GpuCompleteLeanRepair::Resident(_) = &result else {
                                    return Err("complete lean output used host materialization".into());
                                };
                                completed.push(result);
                            }
                            let stop = start.elapsed();
                            if group + instances == copies {
                                complete_fence = Some(stop);
                                per_call = vec![stop / copies as u32; copies];
                            }
                            for result in completed {
                                if last && group + instances == copies {
                                    finals.push(gpu_outcome(pollster::block_on(result.download()),
                                        |value| Output::Lean(Box::new(value)))?);
                                }
                            }
                        }
                    }
                    ("gpu-only", Work::Lean(options)) => {
                        // Input resident; the clock stops at the fence of
                        // the boundary pass (cleaned mesh resident). With one
                        // repair per copy, all cleanups are submitted first.
                        if parallel {
                            let mut submitted = Vec::with_capacity(copies);
                            for (repair, cleanup) in repairs.iter_mut().zip(cleanups.iter_mut()) {
                                submitted.push(repair.lean_repair_submit(cleanup, options)?);
                            }
                            let mut pending = Vec::with_capacity(copies);
                            for submission in submitted {
                                pending.push(pollster::block_on(submission.resolve())?);
                            }
                            for lean in &pending {
                                lean.wait_resident()?;
                            }
                            let stop = start.elapsed();
                            per_call = vec![stop / copies as u32; copies];
                            if last {
                                for lean in pending {
                                    finals.push(gpu_outcome(
                                        pollster::block_on(lean.download()),
                                        |result| Output::Lean(Box::new(result)),
                                    )?);
                                }
                            }
                        } else {
                            for copy in 0..copies {
                                let call = Instant::now();
                                let pending = pollster::block_on(
                                    repairs[0].lean_repair_resident(&mut cleanups[0], options),
                                )?;
                                pending.wait_resident()?;
                                per_call.push(call.elapsed());
                                if last && copy + 1 == copies {
                                    finals.push(gpu_outcome(
                                        pollster::block_on(pending.download()),
                                        |result| Output::Lean(Box::new(result)),
                                    )?);
                                }
                            }
                        }
                    }
                    ("gpu-cpu", Work::Lean(options)) => {
                        // Every call uploads its input and emits the cleaned
                        // mesh and boundary loops to host memory.
                        if parallel {
                            let mut submitted = Vec::with_capacity(copies);
                            for (repair, cleanup) in repairs.iter_mut().zip(cleanups.iter_mut()) {
                                cleanup.upload_source();
                                submitted.push(repair.lean_repair_submit(cleanup, options)?);
                            }
                            let mut pending = Vec::with_capacity(copies);
                            for submission in submitted {
                                pending.push(pollster::block_on(submission.resolve())?);
                            }
                            for lean in pending {
                                let outcome = gpu_outcome(
                                    pollster::block_on(lean.download()),
                                    |result| Output::Lean(Box::new(result)),
                                )?;
                                per_call.push(start.elapsed());
                                black_box(&outcome);
                                if last {
                                    finals.push(outcome);
                                }
                            }
                            let mut previous = Duration::ZERO;
                            for at in per_call.iter_mut() {
                                let own = *at - previous;
                                previous = *at;
                                *at = own;
                            }
                        } else {
                            for _ in 0..copies {
                                let call = Instant::now();
                                cleanups[0].upload_source();
                                let outcome = gpu_outcome(
                                    pollster::block_on(async {
                                        repairs[0]
                                            .lean_repair_resident(&mut cleanups[0], options)
                                            .await?
                                            .download()
                                            .await
                                    }),
                                    |result| Output::Lean(Box::new(result)),
                                )?;
                                per_call.push(call.elapsed());
                                black_box(&outcome);
                                if last {
                                    finals.push(outcome);
                                }
                            }
                        }
                    }
                    _ => unreachable!("lane {lane}"),
                }
                let elapsed = complete_fence.unwrap_or_else(|| start.elapsed()).as_secs_f64() * 1000.0;
                first.get_or_insert(elapsed);
                calls += 1;
                if !warming {
                    times.push(elapsed);
                    sustained.push(elapsed / copies as f64);
                }
                if last {
                    for outcome in &finals {
                        if *outcome != reference {
                            return Err(format!(
                                "{lane} differs from the CPU: {} vs {}",
                                summary(outcome),
                                summary(&reference)
                            )
                            .into());
                        }
                    }
                    break;
                }
            }
            eprintln!(
                "repair {workload} {scale} x{copies} round {round} {lane}: one-hit {:.2} ms, \
                 median {:.2} ms ({} samples)",
                first.unwrap_or(0.0),
                distribution(times.clone())["median_ms"],
                times.len()
            );
            if !fence_ms.is_empty() {
                eprintln!(
                    "repair {workload} {scale} x{copies} round {round} {lane} parts: submit median \
                     {:.3} ms, fence wait median {:.3} ms, p95 {:.3} ms",
                    distribution(submit_ms)["median_ms"],
                    distribution(fence_ms.clone())["median_ms"],
                    distribution(fence_ms)["p95_ms"],
                );
            }
            let timings = if workload == "lean-complete" {
                let mut summary = distribution(times.clone());
                summary["samples_ms"] = json!(times);
                summary
            } else {
                distribution(times)
            };
            rounds.push(json!({"round": round, "lane": lane, "one_hit_ms": first,
                "distribution": timings,
                "sustained_per_mesh": distribution(sustained)}));
        }
    }
    warm_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let warm_calls = warm.map(|thread| thread.join().unwrap_or(0));
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "kind": "development-screen-not-certified", "op": "mesh-repair",
            "knob_idle_ms": idle.map(|idle| idle.as_secs_f64() * 1000.0),
            "knob_alternate": alternate.is_some(), "knob_gpu_warm_calls": warm_calls,
            "workload": workload, "scale": scale, "copies": copies,
            "input_vertices": mesh.vertex_count(), "input_triangles": mesh.triangle_count(),
            "result": summary(&reference),
            "cpu_reference_ms": reference_ms,
            "cpu_x_copies_extrapolated_ms": if cpu_extrapolated { Some(cpu_call_ms) } else { None },
            "gpu_instances": instances, "gpu_setup_ms": setup_ms,
            "host_pair_decisions": host_pairs, "host_fan_decisions": host_fans,
            "repair_gpu_and_cached_diagnoses": [gpu_counts.0, gpu_counts.1],
            "gpu_stitch_remaps": repairs.iter().map(GpuMeshRepair::gpu_remap_count).sum::<usize>(),
            "gpu_packed_uploads": repairs.iter().map(GpuMeshRepair::packed_upload_count).sum::<usize>(),
            "gpu_derived_diagnoses": repairs.iter().map(GpuMeshRepair::derived_diagnosis_count).sum::<usize>(),
            "gpu_declined_derivations": repairs.iter().map(GpuMeshRepair::declined_derivation_count).sum::<usize>(),
            "gpu_derived_stitch_diagnoses": repairs.iter().map(GpuMeshRepair::derived_stitch_diagnosis_count).sum::<usize>(),
            "gpu_cpu_path_repairs": repairs.iter().map(GpuMeshRepair::cpu_repair_count).sum::<usize>(),
            "triangles": mesh.triangle_count(),
            "knob_double_permille": double_permille,
            "samples": samples, "rounds": rounds,
        }))?
    );
    Ok(())
}

/// FNV-1a over the bytes fed to it.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn words(&mut self, words: impl IntoIterator<Item = u32>) {
        for word in words {
            self.bytes(&word.to_le_bytes());
        }
    }
}

/// Every bit of a repaired mesh and the debug text of its report (floats
/// print in their shortest round-trip form).
fn digest_of(mesh: &Mesh, report: &MeshRepairReport) -> u64 {
    let mut hash = Fnv(0xcbf2_9ce4_8422_2325);
    hash.words([mesh.vertex_count() as u32, mesh.triangle_count() as u32]);
    hash.words(mesh.vertices().iter().flatten().map(|value| value.to_bits()));
    hash.words(mesh.triangles().iter().flatten().copied());
    let attributes = mesh.attributes();
    for (tag, values) in [
        (1_u32, attributes.normals.as_ref().map(|values| values.as_flattened().to_vec())),
        (2, attributes.tangents.as_ref().map(|values| values.as_flattened().to_vec())),
        (3, attributes.tex_coords_0.as_ref().map(|values| values.as_flattened().to_vec())),
        (4, attributes.colors_0.as_ref().map(|values| values.as_flattened().to_vec())),
    ] {
        hash.words([tag, u32::from(values.is_some())]);
        if let Some(values) = values {
            hash.words(values.iter().map(|value| value.to_bits()));
        }
    }
    hash.words([5, u32::from(mesh.triangle_materials().is_some())]);
    if let Some(materials) = mesh.triangle_materials() {
        hash.words(materials.iter().copied());
    }
    hash.bytes(format!("{report:?}").as_bytes());
    hash.0
}

/// The mesh with every vertex channel and triangle materials: values that
/// depend on the position and on the vertex index, so the two copies of a
/// seam vertex differ in their channels.
fn with_channels(mesh: &Mesh) -> Result<Mesh> {
    let vertices = mesh.vertices().to_vec();
    let unit = |[x, y, z]: [f32; 3]| {
        let length = (x * x + y * y + z * z).sqrt().max(1.0e-6);
        [x / length, y / length, z / length]
    };
    let normals = vertices
        .iter()
        .enumerate()
        .map(|(index, &[x, y, z])| unit([x, y + (index % 7) as f32 * 0.01, z]))
        .collect();
    let tangents = vertices
        .iter()
        .enumerate()
        .map(|(index, &[x, y, z])| {
            let [a, b, c] = unit([y - z, z - x + 0.5, x - y + (index % 5) as f32 * 0.02]);
            [a, b, c, if index % 2 == 0 { 1.0 } else { -1.0 }]
        })
        .collect();
    let tex_coords = vertices
        .iter()
        .enumerate()
        .map(|(index, &[x, y, _])| [x * 0.5 + 0.5, y * 0.5 + 0.5 + (index % 3) as f32 * 0.125])
        .collect();
    let colors = vertices
        .iter()
        .enumerate()
        .map(|(index, &[x, y, z])| [x.abs(), y.abs(), z.abs(), (index % 4) as f32 * 0.25])
        .collect();
    let materials = (0..mesh.triangle_count() as u32).map(|triangle| triangle / 97 % 3).collect();
    Ok(Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        crater::MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(tex_coords),
            colors_0: Some(colors),
        },
        Some(materials),
    )?)
}

/// CPU only: a digest of `repair_mesh` (and a check that `repair_mesh_flat`
/// expands to it) for every screen fixture, with and without channels,
/// under several option sets. Two builds that print the same lines repair
/// these meshes to the same bits.
fn digest() -> Result<()> {
    let limits = RepairResourceLimits::default();
    let fill = HoleFillPolicy::PlanarEarClipping {
        max_edges_per_hole: 64,
        material: HoleMaterialPolicy::MajorityBoundary,
        unfillable: UnfillableHolePolicy::Preserve,
    };
    let full = repair_options(limits);
    let options: [(&str, MeshRepairOptions); 7] = [
        ("full", full),
        (
            "within-distance",
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::WithinDistance { max_distance: 1.0e-3 },
                ..full
            },
        ),
        (
            "stitch-only",
            MeshRepairOptions {
                hole_fill: HoleFillPolicy::Disabled,
                ..full
            },
        ),
        (
            "fill-only",
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::Disabled,
                ..full
            },
        ),
        (
            "keep-duplicates",
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
                hole_fill: fill,
                self_intersections: SelfIntersectionPolicy::Disabled,
                limits,
                ..MeshRepairOptions::default()
            },
        ),
        (
            "tiny-holes",
            MeshRepairOptions {
                hole_fill: HoleFillPolicy::PlanarEarClipping {
                    max_edges_per_hole: 2,
                    material: HoleMaterialPolicy::MajorityBoundary,
                    unfillable: UnfillableHolePolicy::Preserve,
                },
                ..full
            },
        ),
        ("default", MeshRepairOptions::default()),
    ];
    let mut fixtures = Vec::new();
    for (name, segments, rings) in [("small", 32, 16), ("medium", 160, 96), ("huge", 512, 512)] {
        let mesh = defective(segments, rings)?;
        fixtures.push((format!("{name}+channels"), with_channels(&mesh)?));
        fixtures.push((name.to_owned(), mesh));
    }
    fixtures.push(("giant".to_owned(), defective(1152, 1152)?));
    // Duplicate-heavy inputs: every 10th triangle and every triangle doubled
    // (the derived diagnoses decline past their cutoff there).
    for (name, segments, rings) in [("small", 32, 16), ("medium", 160, 96)] {
        let mesh = defective(segments, rings)?;
        for permille in [100_usize, 1000] {
            let mut triangles = mesh.triangles().to_vec();
            for (index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
                if (index * permille) / 1000 != ((index + 1) * permille) / 1000 {
                    triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
                }
            }
            fixtures.push((
                format!("{name}-doubled{permille}"),
                Mesh::new(mesh.vertices().to_vec(), triangles)?,
            ));
        }
    }
    for (name, mesh) in &fixtures {
        for (label, options) in options {
            let line = match repair_mesh(mesh, options) {
                Ok(result) => {
                    let flat = repair_mesh_flat(mesh, options)?.into_result();
                    if flat.mesh != result.mesh || flat.report != result.report {
                        return Err(format!("{name} {label}: the flat result differs").into());
                    }
                    format!(
                        "{:016x} F {} V {} stitch {:?} fills {} removed {}",
                        digest_of(&result.mesh, &result.report),
                        result.mesh.triangle_count(),
                        result.mesh.vertex_count(),
                        result.report.boundary_stitch_status,
                        result.report.hole_fills.len(),
                        result.report.removed_duplicate_facets.len()
                    )
                }
                Err(error) => format!("error {error}"),
            };
            println!("digest {name} {label}: {line}");
        }
    }
    Ok(())
}

/// Writes the input as OBJ to `$REPAIR_OBJ` (shortest round-trip f32).
fn export(mesh: &Mesh) -> Result<()> {
    use std::io::Write;
    let path = std::env::var("REPAIR_OBJ")?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    for [x, y, z] in mesh.vertices() {
        writeln!(out, "v {x:?} {y:?} {z:?}")?;
    }
    for [a, b, c] in mesh.triangles() {
        writeln!(out, "f {} {} {}", a + 1, b + 1, c + 1)?;
    }
    Ok(())
}

fn profile(mesh: &Mesh) -> Result<()> {
    let limits = RepairResourceLimits {
        max_candidate_pairs: usize::MAX,
        ..RepairResourceLimits::default()
    };
    eprintln!("mesh V={} F={}", mesh.vertex_count(), mesh.triangle_count());
    for policy in [SelfIntersectionPolicy::Disabled, SelfIntersectionPolicy::Diagnose] {
        let start = Instant::now();
        let diagnostics = diagnose_mesh_repair(mesh, policy, limits)?;
        eprintln!(
            "diagnose {policy:?}: {:?} loops {} trails {} dups {} fans {} contacts {}",
            start.elapsed(),
            diagnostics.boundary_loops,
            diagnostics.open_boundary_trails,
            diagnostics.duplicate_facets.len(),
            diagnostics.disconnected_vertex_fans,
            diagnostics.self_intersections.contacts.len()
        );
    }
    // `REPAIR_SCREEN_PROFILE_FLAT=N`: N CPU flat repairs back to back (for
    // host phase traces with `CRATER_TRACE_REPAIR`; no GPU is touched).
    if let Some(count) = std::env::var("REPAIR_SCREEN_PROFILE_FLAT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        let options = repair_options(RepairResourceLimits::default());
        let mut times = Vec::new();
        for _ in 0..count {
            let start = Instant::now();
            black_box(repair_mesh_flat(mesh, options)?);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        eprintln!("flat repair x{count}: {}", distribution(times));
        return Ok(());
    }
    let start = Instant::now();
    let result = repair_mesh(mesh, repair_options(limits))?;
    eprintln!(
        "repair: {:?} stitch {:?} fills {} removed {} out F={}",
        start.elapsed(),
        result.report.boundary_stitch_status,
        result.report.hole_fills.len(),
        result.report.removed_duplicate_facets.len(),
        result.mesh.triangle_count()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
