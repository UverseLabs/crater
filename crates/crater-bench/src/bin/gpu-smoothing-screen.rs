//! Development timing lanes; not an independently certified matrix producer.
// The competitors' runners allocate with mimalloc (Trueform's own, MeshLib's
// packaged one). With the Windows system heap every large fresh output is
// mapped and faulted in again per call, which the lanes that return an owned
// result would pay and the competitors would not.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crater::gpu_asset::GpuMeshDevice;
use crater::{MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingConstraint};
use crater_bench::{feature_validation_io, smoothing_reference};
use serde_json::json;
use std::{error::Error, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() {
    if let Err(error) = pollster::block_on(run()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(4..=6).contains(&args.len()) {
        return Err(
            "usage: gpu-smoothing-screen INPUT.obj PASSES SAMPLES cpu|cpu-upload|gpu-resident|gpu-readback [OUTPUT.bcv] [WARMUP]"
                .into(),
        );
    }
    let passes: u32 = args[1].parse()?;
    let samples: usize = args[2].parse()?;
    let lane = args[3].as_str();
    if passes > 50
        || !(1..=10000).contains(&samples)
        || !["cpu", "cpu-upload", "gpu-resident", "gpu-readback"].contains(&lane)
    {
        return Err("unsupported lane, passes or sample count".into());
    }
    let warmup: usize = args.get(5).map_or(Ok(20), |value| value.parse())?;
    if !(1..=100_000).contains(&warmup) {
        return Err("warmup must be 1..100000".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = feature_validation_io::topology_fixture_obj(&std::fs::read(&args[0])?)?;
    let options = MeshSmoothingOptions {
        iterations: passes,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..Default::default()
    };
    let device = if lane == "cpu" {
        None
    } else {
        Some(GpuMeshDevice::request().await?)
    };
    let start = Instant::now();
    let cpu = matches!(lane, "cpu" | "cpu-upload").then(|| PreparedMeshSmoothing::new(&mesh));
    let mut gpu = if let Some(device) = &device {
        Some(device.prepare_uniform_smoothing(&mesh).await?)
    } else {
        None
    };
    let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut expected = None::<Vec<[f32; 3]>>;
    let mut last = Vec::new();
    let mut times = Vec::with_capacity(samples + warmup + 1);
    let trace_readback =
        std::env::var_os("PHOTONMESH_GPU_SMOOTHING_TRACE").is_some() && lane == "gpu-readback";
    let mut submit_ms = Vec::new();
    let mut download_ms = Vec::new();
    for _ in 0..samples + warmup + 1 {
        let start = Instant::now();
        let (elapsed, output) = if let Some(cpu) = &cpu {
            let output = cpu.smooth_positions(options)?;
            if lane == "cpu-upload" {
                let mut resident = gpu
                    .as_mut()
                    .expect("upload lane")
                    .upload_positions_resident(&output)?;
                resident.wait_retain().await?;
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                (elapsed, resident.download().await?)
            } else {
                (start.elapsed().as_secs_f64() * 1000.0, output)
            }
        } else {
            let mut resident = gpu.as_mut().expect("GPU lane").smooth_resident(passes)?;
            let submitted = trace_readback.then(|| start.elapsed().as_secs_f64() * 1000.0);
            if lane == "gpu-resident" {
                resident.wait_retain().await?;
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                (elapsed, resident.download().await?)
            } else {
                let output = resident.download().await?;
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                if let Some(submit) = submitted {
                    submit_ms.push(submit);
                    download_ms.push(elapsed - submit);
                }
                (elapsed, output)
            }
        };
        if output.len() != mesh.vertex_count() {
            return Err("output count changed".into());
        }
        for (i, p) in output.iter().enumerate() {
            for axis in 0..3 {
                if !p[axis].is_finite()
                    || expected
                        .as_ref()
                        .is_some_and(|e| p[axis].to_bits() != e[i][axis].to_bits())
                {
                    return Err("nonfinite or unstable smoothing output".into());
                }
            }
        }
        if expected.is_none() {
            expected = Some(output.clone());
        }
        times.push(elapsed);
        last = output;
    }
    let comparison = smoothing_reference::compare_positions(&mesh, passes, &last)?;
    if comparison.violating_coordinates != 0 {
        return Err("independent source-diagonal quality gate failed".into());
    }
    let evidence = feature_validation_io::certify_validation_payload(
        args.get(4).map(std::path::Path::new),
        feature_validation_io::ValidationPayload::OrderedPositions(last),
    )?;
    let mut report = json!({
        "schema":"photonmesh-gpu-smoothing-screen-1", "lane":lane,
        "validation":"all-call-bitwise-stability-v1",
        "boolcompute_source_state":env!("CRATER_BINARY_SOURCE_STATE"),
        "adapter":device.as_ref().map(GpuMeshDevice::adapter_name),
        "threads":16,"passes":passes,"samples":samples,"warmup":warmup,
        "outputs_checked":times.len(),"preparation_ms":preparation_ms,
        "one_shot_ms":times[0],"warm_ms":&times[warmup + 1..],
        "input_exact_sha256":feature_validation_io::exact_input_sha256(&mesh),
        "output_exact_sha256":evidence.exact_output_sha256,
        "output_sidecar_sha256":evidence.sidecar_sha256,
        "output_kind":evidence.kind.name(),
        "vertices":mesh.vertex_count(),"triangles":mesh.triangle_count(),
        "validation_contract":smoothing_reference::POSITION_CONTRACT,
        "source_diagonal":comparison.source_diagonal,
        "maximum_coordinate_error":comparison.maximum_coordinate_error,
        "allowed_coordinate_error":comparison.allowed_coordinate_error,
        "violating_coordinates":comparison.violating_coordinates,
        "note":"Development only. Resident validation downloads are outside timing. CPU-upload includes compute, vec4 packing, upload and fence; full readback includes staging, fence, allocation and conversion. Preparation includes the shared GPU smoothing container, not an optimized upload-only container."
    });
    if trace_readback {
        report["trace"] = json!({
            "contract":"host-submit-versus-download-wall-time-v1",
            "note":"Diagnostic only; phase instrumentation changes the timed path and is not matrix evidence.",
            "submit_ms":submit_ms,
            "download_ms":download_ms,
        });
    }
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    Ok(())
}
