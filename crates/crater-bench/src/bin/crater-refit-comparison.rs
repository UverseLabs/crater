//! Stateful comparator bring-up. These development records are not accepted
//! feature-matrix rows; cross-library/replay certification must precede promotion.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crater::mesh_io::{MeshFileFormat, MeshImportOptions, import_mesh};
use crater::{
    Mesh, MeshQuery, MeshQueryBuildStrategy, MeshQueryRefitOptions, PreparedRayBatch,
    RefittableMeshQuery, Vec3,
};
use crater_bench::feature_validation_io::generate_ray_query_sidecar;
use crater_bench::refit_workload::{
    HitReader, HitWriter, MAX_FRAMES, RecordedHit, WorkloadReader, write_input_header,
    write_updates,
};
use serde_json::json;

type AnyResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn main() -> AnyResult<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.first().map(String::as_str) {
        Some("generate-case") if args.len() == 3 => {
            let fixture = crater_bench::refit_fixtures::fixture(&args[1])?;
            let mut file = BufWriter::new(File::options().write(true).create_new(true).open(&args[2])?);
            write_input_header(&mut file, &fixture.mesh, &fixture.rays, fixture.frames.len() as u32)?;
            for frame in &fixture.frames { write_updates(&mut file, frame)?; }
            file.flush()?;
            println!("{}", json!({"fixture":args[1],"expected_distances":fixture.distances,"purpose":"analytical correctness only"}));
            Ok(())
        }
        Some("generate") if args.len() == 5 => generate(&args[1], &args[2], args[3].parse()?, args[4].parse()?),
        Some("run") if args.len() >= 4 => {
            let (strategy, explicit) = parse_run_strategy(&args[4..])?;
            let threads: usize = std::env::var("RAYON_NUM_THREADS")?.parse()?;
            if threads == 0 { return Err("RAYON_NUM_THREADS must be positive".into()); }
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            pool.install(|| run(&args[1], &args[2], &args[3], threads, strategy, explicit))
        }
        Some("validate") if args.len() >= 3 => validate(&args[1], &args[2..]),
        Some("inspect-ray") if args.len() >= 5 => inspect_ray(&args[1], args[2].parse()?, args[3].parse()?, &args[4..]),
        _ => Err("usage: crater-refit-comparison generate-case name input.bcr | generate mesh.obj input.bcr measured-samples dirty-basis-points | run input.bcr output.bch report.json [--build-strategy trace-optimized|fast-build] | validate input.bcr output.bch [other.bch ...] | inspect-ray input.bcr frame ray output.bch [other.bch ...]".into()),
    }
}

fn parse_run_strategy(args: &[String]) -> AnyResult<(MeshQueryBuildStrategy, bool)> {
    match args {
        [] => Ok((MeshQueryBuildStrategy::TraceOptimized, false)),
        [flag, value] if flag == "--build-strategy" => match value.as_str() {
            "trace-optimized" => Ok((MeshQueryBuildStrategy::TraceOptimized, true)),
            "fast-build" => Ok((MeshQueryBuildStrategy::FastBuild, true)),
            _ => Err("build strategy must be trace-optimized or fast-build".into()),
        },
        _ => {
            Err("expected optional --build-strategy trace-optimized|fast-build exactly once".into())
        }
    }
}

fn strategy_label(strategy: MeshQueryBuildStrategy) -> &'static str {
    match strategy {
        MeshQueryBuildStrategy::TraceOptimized => "trace-optimized",
        MeshQueryBuildStrategy::FastBuild => "fast-build",
    }
}

// Diagnostic only: an exhaustive f64 triangle scan independent of the BVH and
// production projected-edge intersection kernel. This uses a different f64
// formulation, not exact predicates. Never used as a timed fallback.
fn inspect_ray(
    input: &str,
    target_frame: u32,
    ray_index: usize,
    outputs: &[String],
) -> AnyResult<()> {
    let mut workload = WorkloadReader::new(BufReader::new(File::open(input)?))?;
    if target_frame >= workload.frame_count || ray_index >= workload.rays.len() {
        return Err("diagnostic frame or ray is out of range".into());
    }
    let (ray, limit) = workload.rays[ray_index];
    let ray_count = workload.rays.len();
    let origin = ray.origin().as_dvec3();
    let direction = ray.direction().as_dvec3();
    let mut positions = workload.mesh.vertices().to_vec();
    let mut edits = Vec::new();
    let mut nearest = None;
    let mut source_probe = None;
    let mut epsilon = 0.0;
    let mut frame = 0;
    while workload.next_updates(&mut edits)? {
        if frame <= target_frame {
            for &(id, value) in &edits {
                positions[id as usize] = value;
            }
        }
        if frame == target_frame {
            epsilon = 2.0e-6 * diagonal(&positions);
            let frozen = Mesh::new(positions.clone(), workload.mesh.triangles().to_vec())?;
            let hit = MeshQuery::new(&frozen).raycast_max(ray, limit);
            source_probe = hit.map(|hit| json!({"triangle":hit.triangle,"distance":hit.distance,
                "vertices":workload.mesh.triangles()[hit.triangle as usize].map(|id|positions[id as usize])}));
            let mut closest = f64::from(limit);
            for (id, face) in workload.mesh.triangles().iter().enumerate() {
                let [a, b, c] = face.map(|id| Vec3::from(positions[id as usize]).as_dvec3());
                let edge1 = b - a;
                let edge2 = c - a;
                let p = direction.cross(edge2);
                let determinant = edge1.dot(p);
                if determinant == 0.0 {
                    continue;
                }
                let s = origin - a;
                let u = s.dot(p) / determinant;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(edge1);
                let v = direction.dot(q) / determinant;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let distance = edge2.dot(q) / determinant;
                if distance >= 0.0 && distance <= closest {
                    closest = distance;
                    nearest = Some((id, distance, (origin + direction * distance).to_array()));
                }
            }
        }
        frame += 1;
    }
    let input_hash = workload.finish()?;
    let mut observed = Vec::new();
    for path in outputs {
        let mut reader = HitReader::new(BufReader::new(File::open(path)?))?;
        if reader.frames != frame || reader.rays as usize != ray_count {
            return Err("diagnostic output dimensions mismatch".into());
        }
        let mut hits = Vec::new();
        let mut selected = None;
        let mut output_frame = 0;
        while reader.frame(&mut hits)? {
            if output_frame == target_frame {
                selected = Some(hits[ray_index]);
            }
            output_frame += 1;
        }
        reader.finish()?;
        let hit = selected.ok_or("missing diagnostic frame")?;
        observed.push(json!({"path":path,"hit":hit.hit,"distance":hit.distance,"position":hit.position,
            "distance_error_f64":nearest.filter(|_|hit.hit).map(|(_,t,_)| (f64::from(hit.distance)-t).abs()),
            "point_linf_error_f64":nearest.filter(|_|hit.hit).map(|(_,_,p)| (0..3).map(|axis|(f64::from(hit.position[axis])-p[axis]).abs()).fold(0.0_f64,f64::max))}));
    }
    println!(
        "{}",
        json!({"diagnostic":"exhaustive-f64-ray-triangle-scan","input_sha256":input_hash,
        "frame":target_frame,"ray":ray_index,"position_tolerance":epsilon,"nearest":nearest,"observed":observed,
        "source_probe":source_probe,"origin":ray.origin().to_array(),"direction":ray.direction().to_array(),
        "limitation":"single-probe diagnostic, not an exact-predicate proof or full-workload certificate"})
    );
    Ok(())
}

fn generate(input: &str, output: &str, samples: u32, dirty_basis_points: u32) -> AnyResult<()> {
    let frames = samples
        .checked_add(2)
        .filter(|&n| (3..=MAX_FRAMES).contains(&n))
        .ok_or("samples must be 1..10000")?;
    if !(1..=10_000).contains(&dirty_basis_points) {
        return Err("dirty fraction must be 1..10000 basis points".into());
    }
    let mut options = MeshImportOptions::default();
    options.limits.max_working_bytes =
        usize::try_from(8_u64 * 1024 * 1024 * 1024).unwrap_or(usize::MAX);
    let mesh = import_mesh(&fs::read(input)?, Some(MeshFileFormat::Obj), options)?.mesh;
    let rays = generate_ray_query_sidecar(&mesh)
        .map_err(|error| error.to_string())?
        .rays
        .into_iter()
        .map(|query| (query.ray, query.max_distance))
        .collect::<Vec<_>>();
    let mut incident = vec![false; mesh.vertex_count()];
    for face in mesh.triangles() {
        for &id in face {
            incident[id as usize] = true;
        }
    }
    let eligible = incident
        .into_iter()
        .enumerate()
        .filter_map(|(id, used)| used.then_some(id as u32))
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return Err("no incident vertices to deform".into());
    }
    let count = (eligible.len() * dirty_basis_points as usize)
        .div_ceil(10_000)
        .max(1);
    let selected = (0..count)
        .map(|index| eligible[index * eligible.len() / count])
        .collect::<Vec<_>>();
    let diagonal = diagonal(mesh.vertices());
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return Err("invalid input bounds".into());
    }
    // Generate positions once in Rust. Native consumers read these exact bits;
    // neither language re-evaluates the displacement formula during timing.
    let mut output_file =
        BufWriter::new(File::options().write(true).create_new(true).open(output)?);
    write_input_header(&mut output_file, &mesh, &rays, frames)?;
    let mut edits = Vec::with_capacity(count);
    for frame in 0..frames {
        edits.clear();
        for &id in &selected {
            let position = std::array::from_fn(|axis| {
                let phase = ((frame + 1)
                    .wrapping_mul(4051)
                    .wrapping_add(id.wrapping_mul(0x9e37))
                    .wrapping_add((axis as u32).wrapping_mul(0x61c9)))
                    & 0xffff;
                (f64::from(mesh.vertices()[id as usize][axis])
                    + (f64::from(phase) - 32768.0) / 32768.0 * diagonal * 0.001)
                    as f32
            });
            edits.push((id, position));
        }
        write_updates(&mut output_file, &edits)?;
    }
    output_file.flush()?;
    drop(output_file);
    // Reject unrepresentable/no-op motion rather than labeling it moving.
    let mut replay = WorkloadReader::new(BufReader::new(File::open(output)?))?;
    while replay.next_updates(&mut edits)? {}
    let sha256 = replay.finish()?;
    println!(
        "{}",
        json!({"format":"BCREFIT1","input_sha256":sha256,"frames":frames,
        "measured_samples":samples,"dirty_vertices_per_frame":count,"dirty_basis_points":dirty_basis_points,
        "vertices":mesh.vertex_count(),"triangles":mesh.triangle_count(),"rays":rays.len(),
        "deformation_recipe":"absolute-vertex-dependent-mod65536-phase4051-diagonal-0.001-v1"})
    );
    Ok(())
}

fn run(
    input: &str,
    output: &str,
    report: &str,
    threads: usize,
    build_strategy: MeshQueryBuildStrategy,
    build_strategy_explicit: bool,
) -> AnyResult<()> {
    if Path::new(input) == Path::new(output)
        || Path::new(input) == Path::new(report)
        || Path::new(output) == Path::new(report)
    {
        return Err("input/output/report paths must be distinct".into());
    }
    let mut workload = WorkloadReader::new(BufReader::new(File::open(input)?))?;
    let options = MeshQueryRefitOptions {
        build_strategy,
        ..MeshQueryRefitOptions::default()
    };
    let start = Instant::now();
    let prepared_rays = PreparedRayBatch::new(&workload.rays);
    let mut query = RefittableMeshQuery::new_with_options(&workload.mesh, options)?;
    let mut hits = Vec::with_capacity(workload.rays.len());
    let mut recorded = Vec::with_capacity(workload.rays.len());
    let mut updates = Vec::new();
    let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let output_file = File::options().write(true).create_new(true).open(output)?;
    let mut writer = HitWriter::new(
        BufWriter::new(output_file),
        workload.frame_count,
        workload.rays.len() as u32,
    )?;
    let mut timings = Vec::with_capacity(workload.frame_count as usize);
    let mut diagnostics = Vec::with_capacity(workload.frame_count as usize);
    while workload.next_updates(&mut updates)? {
        let start = Instant::now();
        let update = query.update_vertices(&updates)?;
        query.raycast_prepared_projections_into(&prepared_rays, &mut hits);
        recorded.clear();
        recorded.extend(hits.iter().copied().map(RecordedHit::from));
        std::hint::black_box(&recorded);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        timings.push(elapsed);
        diagnostics.push(json!({"kind":format!("{:?}",update.kind),"dirty_vertices":update.dirty_vertices,
            "dirty_triangles":update.dirty_triangles,"rebuild_deferred":update.rebuild_deferred,
            "cumulative_refits":update.cumulative_refits,"cumulative_rebuilds":update.cumulative_rebuilds}));
        // No oracle rebuild touches the measured query between ticks. Output
        // serialization, hashing and later replay are explicitly outside timing.
        writer.frame(&recorded)?;
    }
    let vertices = workload.mesh.vertex_count();
    let triangles = workload.mesh.triangle_count();
    let rays = workload.rays.len();
    let input_hash = workload.finish()?;
    let output_hash = writer.finish()?;
    let measured = &timings[2..];
    let median = percentile(measured, 0.5);
    let deviations = measured
        .iter()
        .map(|&x| (x - median).abs())
        .collect::<Vec<_>>();
    let result = json!({
        "schema":"boolcompute-refit-development-v1","feature_id":"spatial.refittable-mesh-query",
        "library":"boolcompute","source_state":env!("CRATER_BINARY_SOURCE_STATE"),
        "build_configuration":env!("CRATER_BUILD_PROFILE"),
        "build_flags":env!("CRATER_BUILD_FLAGS"),
        "validation_status":"requires-separate-replay-and-cross-library-certification",
        "execution":"cpu","thread_budget":threads,"input_sha256":input_hash,"output_sha256":output_hash,
        "build_strategy":strategy_label(build_strategy),"build_strategy_explicit":build_strategy_explicit,
        "rebuild_policy":{"dirty_triangle_fraction":options.rebuild_dirty_triangle_fraction,
            "quality_ratio":options.rebuild_quality_ratio,
            "minimum_quality_rebuild_triangles":options.minimum_quality_rebuild_triangles},
        "vertices":vertices,"triangles":triangles,"ray_count":rays,"result_cache_hits":0,
        "timed_scope":"absolute vertex writes and declared-strategy/default-threshold update/rebuild, bounded first-hit batch, ordered CPU hit/distance/position materialization",
        "preparation_ms":preparation_ms,"prepared_first_ms":timings[0],
        "preparation_plus_first_ms":preparation_ms+timings[0],"discarded_warmup_ms":timings[1],
        "samples_ms":measured,"median_ms":median,"p95_ms":percentile(measured,0.95),
        "p99_ms":percentile(measured,0.99),"mad_ms":percentile(&deviations,0.5),"frames":diagnostics,
    });
    let mut report_file = File::options().write(true).create_new(true).open(report)?;
    serde_json::to_writer_pretty(&mut report_file, &result)?;
    report_file.write_all(b"\n")?;
    println!(
        "{}",
        json!({"report":report,"status":"development-only","samples":measured.len()})
    );
    Ok(())
}

fn validate(input: &str, outputs: &[String]) -> AnyResult<()> {
    let mut workload = WorkloadReader::new(BufReader::new(File::open(input)?))?;
    let mut streams = outputs
        .iter()
        .map(|path| HitReader::new(BufReader::new(File::open(path)?)))
        .collect::<Result<Vec<_>, std::io::Error>>()?;
    if streams.iter().any(|stream| {
        stream.frames != workload.frame_count || stream.rays as usize != workload.rays.len()
    }) {
        return Err("input/output dimensions differ".into());
    }
    let mut vertices = workload.mesh.vertices().to_vec();
    let triangles = workload.mesh.triangles().to_vec();
    let mut updates = Vec::new();
    let mut observed = Vec::new();
    let mut expected = Vec::new();
    let mut frame = 0;
    let mut checked = 0_u64;
    while workload.next_updates(&mut updates)? {
        for &(vertex, position) in &updates {
            vertices[vertex as usize] = position;
        }
        let mesh = Mesh::new(vertices.clone(), triangles.clone())?;
        let oracle = MeshQuery::new(&mesh);
        oracle.raycast_max_batch_into(&workload.rays, &mut expected);
        let epsilon = 2.0e-6 * diagonal(&vertices);
        for (stream, path) in streams.iter_mut().zip(outputs) {
            if !stream.frame(&mut observed)? {
                return Err("missing output frame".into());
            }
            for (index, ((actual, expected), &(ray, bound))) in observed
                .iter()
                .zip(&expected)
                .zip(&workload.rays)
                .enumerate()
            {
                let context = || format!("{path}: frame {frame}, ray {index}");
                let Some(expected) = expected else {
                    if actual.hit {
                        return Err(format!("{}: expected miss", context()).into());
                    }
                    continue;
                };
                if !actual.hit {
                    return Err(format!("{}: expected hit", context()).into());
                }
                let distance_tolerance = epsilon
                    + 2.0e-5 * f64::from(actual.distance.abs().max(expected.distance.abs()));
                if actual.distance > bound
                    || f64::from((actual.distance - expected.distance).abs()) > distance_tolerance
                {
                    return Err(format!("{}: nearest distance mismatch", context()).into());
                }
                let expected_position = expected.position.to_array();
                let ray_position = ray.origin().as_dvec3()
                    + ray.direction().as_dvec3() * f64::from(actual.distance);
                if (0..3).any(|axis| {
                    (f64::from(actual.position[axis]) - f64::from(expected_position[axis])).abs()
                        > epsilon
                        || (f64::from(actual.position[axis]) - ray_position[axis]).abs() > epsilon
                }) {
                    return Err(format!("{}: point or ray residual mismatch", context()).into());
                }
                let surface = oracle.closest_point(Vec3::from(actual.position));
                if f64::from(surface.distance_squared).sqrt() > epsilon {
                    return Err(format!("{}: source-surface residual mismatch", context()).into());
                }
                checked += 1;
            }
        }
        frame += 1;
    }
    let hash = workload.finish()?;
    for stream in streams {
        stream.finish()?;
    }
    println!(
        "{}",
        json!({"status":"rebuild-oracle-passed","input_sha256":hash,"frames":frame,
        "streams":outputs.len(),"verified_hits":checked,"oracle":"fresh BoolCompute MeshQuery per deformed frame",
        "limitation":"not an independent exhaustive triangle oracle or proof of feature-wide parity"})
    );
    Ok(())
}

fn diagonal(vertices: &[[f32; 3]]) -> f64 {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for point in vertices {
        for axis in 0..3 {
            low[axis] = low[axis].min(f64::from(point[axis]));
            high[axis] = high[axis].max(f64::from(point[axis]));
        }
    }
    (0..3)
        .map(|axis| (high[axis] - low[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}
fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    ordered[((ordered.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(ordered.len() - 1)]
}
