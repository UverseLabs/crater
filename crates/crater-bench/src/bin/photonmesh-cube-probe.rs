//! Untimed, externally checkable centered-cube construction capability probe.

use crater::primitives;
use serde_json::json;
use std::{hint::black_box, time::Instant};

const TRACE_OFFSET: u64 = 14_695_981_039_346_656_037;

fn trace_word(hash: &mut u64, word: u64) {
    for byte in word.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(1_099_511_628_211);
    }
}

fn mesh_trace(mesh: &crater::Mesh) -> u64 {
    let mut hash = TRACE_OFFSET;
    trace_word(&mut hash, mesh.vertices().len() as u64);
    trace_word(&mut hash, mesh.triangles().len() as u64);
    for vertex in mesh.vertices() {
        for &coordinate in vertex {
            trace_word(&mut hash, f64::from(coordinate).to_bits());
        }
    }
    for triangle in mesh.triangles() {
        for &index in triangle {
            trace_word(&mut hash, u64::from(index));
        }
    }
    hash
}

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let (bench_case, revision) = match arguments.as_slice() {
        [revision] => (None, revision),
        [flag, samples, size, revision] if flag == "--bench" => {
            let count = samples.parse::<usize>()?;
            if !(1..=10_000).contains(&count) {
                return Err("samples must be 1..10000".into());
            }
            let size = match size.as_str() {
                "0.5" => 0.5_f32,
                "1" => 1.0,
                "2" => 2.0,
                _ => return Err("size must be 0.5, 1, or 2".into()),
            };
            (Some((count, size, 128)), revision)
        }
        [flag, samples, size, operations, revision] if flag == "--bench-batch" => {
            let count = samples.parse::<usize>()?;
            if !(1..=10_000).contains(&count) {
                return Err("samples must be 1..10000".into());
            }
            let size = match size.as_str() {
                "0.5" => 0.5_f32,
                "1" => 1.0,
                "2" => 2.0,
                _ => return Err("size must be 0.5, 1, or 2".into()),
            };
            let operations = operations.parse::<usize>()?;
            if operations != 128 && operations != 4096 {
                return Err("operations per tick must be 128 or 4096".into());
            }
            (Some((count, size, operations)), revision)
        }
        _ => {
            return Err("usage: photonmesh-cube-probe [--bench SAMPLES SIZE | --bench-batch SAMPLES SIZE 128|4096] GIT_REVISION".into());
        }
    };
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("source revision must be a 40-character Git hash".into());
    }
    if let Some((samples, size, operations)) = bench_case {
        benchmark(samples, size, operations, revision)?;
        return Ok(());
    }
    let cases = [0.5_f32, 1.0, 2.0]
        .into_iter()
        .map(|size| {
            let mesh = primitives::cube(size)?;
            Ok(json!({
                "size": size,
                "vertices": mesh.vertices(),
                "triangles": mesh.triangles(),
            }))
        })
        .collect::<crater::Result<Vec<_>>>()?;
    println!(
        "{}",
        json!({
            "schema": "photonmesh-cube-capability-1",
            "library": "photonmesh",
            "revision": revision,
            "cases": cases,
        })
    );
    Ok(())
}

fn benchmark(
    samples: usize,
    size: f32,
    operations_per_tick: usize,
    revision: &str,
) -> crater::Result<()> {
    let case = {
        let timed = |count: usize, expected: Option<&crater::Mesh>| {
            let mut outputs = Vec::with_capacity(count);
            let start = Instant::now();
            for _ in 0..count {
                outputs.push(primitives::cube(black_box(size))?);
                black_box(outputs.last().unwrap());
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.0 / count as f64;
            let mut trace = TRACE_OFFSET;
            for output in &outputs {
                if let Some(expected) = expected {
                    assert_eq!(output.vertices(), expected.vertices());
                    assert_eq!(output.triangles(), expected.triangles());
                }
                trace_word(&mut trace, mesh_trace(output));
            }
            Ok::<_, crater::Error>((elapsed, outputs.remove(0), format!("{trace:016x}")))
        };
        let (one_shot_ms, expected, one_shot_trace) = timed(1, None)?;
        assert_eq!(expected.vertices().len(), 8);
        assert_eq!(expected.triangles().len(), 12);
        let warmup_traces = (0..20)
            .map(|_| timed(operations_per_tick, Some(&expected)).map(|result| result.2))
            .collect::<crater::Result<Vec<_>>>()?;
        let warm = (0..samples)
            .map(|_| timed(operations_per_tick, Some(&expected)))
            .collect::<crater::Result<Vec<_>>>()?;
        let warm_ms = warm.iter().map(|result| result.0).collect::<Vec<_>>();
        let warm_traces = warm.into_iter().map(|result| result.2).collect::<Vec<_>>();
        json!({
            "size": size,
            "one_shot_ms": one_shot_ms,
            "one_shot_trace": one_shot_trace,
            "warm_ms": warm_ms,
            "warmup_traces": warmup_traces,
            "warm_traces": warm_traces,
            "outputs_checked": 1 + (samples + 20) * operations_per_tick,
        })
    };
    println!(
        "{}",
        json!({
            "schema": "photonmesh-cube-construction-screen-1",
            "library": "photonmesh",
            "revision": revision,
            "timed_scope": format!("fresh-native-cpu-indexed-mesh-construction-batch{operations_per_tick}-v1"),
            "samples": samples,
            "warmup": 20,
            "operations_per_tick": operations_per_tick,
            "cases": [case],
        })
    );
    Ok(())
}
