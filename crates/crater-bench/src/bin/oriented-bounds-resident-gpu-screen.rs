//! Measures the public prepared solid oriented-box API on SFP1 fixtures.
//! Pass fixture and binary CPU reference directories plus the backend. Each line
//! of standard input supplies size, method, copy count and warm sample count.
//! All returned fields are checked after every resident or host-emission call.
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_oriented_bounds::GpuPreparedSolidBounds;
use crater::oriented_bounds::{
    BoundsDimension, BoundsMethod, FacetFrameOptions, FrameProvenance, OrientedBox,
    PreparedOrientedBounds,
};
use std::{
    error::Error,
    fs,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn words(b: &OrientedBox) -> Vec<u8> {
    assert_eq!(b.dimension, BoundsDimension::Solid);
    assert!(b.planar_bounds.is_none());
    let mut out = Vec::with_capacity(320);
    for d in b
        .center
        .into_iter()
        .chain(b.axes.into_iter().flatten())
        .chain(b.half_extents)
    {
        out.extend(d.to_le_bytes());
    }
    let (kind, facet, a, c) = match b.provenance {
        FrameProvenance::WorldAxes => (0, 0, 0, 0),
        FrameProvenance::PrincipalAxes => (1, 0, 0, 0),
        FrameProvenance::HullFacetEdge {
            facet,
            edge_source_points: [a, c],
        } => (2, facet, a as u32, c as u32),
    };
    for word in [4, kind, facet, a, c] {
        out.extend(word.to_le_bytes());
    }
    for v in b.support_witnesses {
        let s = v.unwrap();
        out.extend((s.source_point as u32).to_le_bytes());
        for x in s.position {
            out.extend(x.to_le_bytes());
        }
        out.extend(s.projection.to_le_bytes());
    }
    for x in [b.volume, b.surface_area, b.footprint_area, b.length] {
        out.extend(x.to_le_bytes());
    }
    out.extend(0u32.to_le_bytes());
    out
}
fn fixture(file: &Path) -> Result<Vec<[f32; 3]>> {
    let bytes = fs::read(file)?;
    if &bytes[0..4] != b"SFP1" {
        return Err("expected SFP1".into());
    }
    let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let points = (0..n)
        .map(|i| {
            std::array::from_fn(|k| {
                let at = 20 + 12 * i + 4 * k;
                f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            })
        })
        .collect();
    Ok(points)
}
fn run_case(
    device: &GpuMeshDevice,
    shared: &mut Option<GpuPreparedSolidBounds>,
    locations: &[String],
    args: &[&str],
) -> Result<()> {
    let [size, name, copies, samples] = args else {
        return Err("expected size method copies samples".into());
    };
    let copies: usize = copies.parse()?;
    let samples: usize = samples.parse()?;
    if copies == 0 || samples == 0 {
        return Err("positive copies and samples required".into());
    }
    let method = match *name {
        "hull" => BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
        "pca" => BoundsMethod::PrincipalAxes,
        _ => return Err("unsupported method".into()),
    };
    let input = fixture(&Path::new(&locations[1]).join(format!("obb-{size}.sfp")))?;
    let reference = fs::read(Path::new(&locations[2]).join(format!("{size}-{name}.ref")))?;
    assert_eq!(reference.len(), 320);
    let begin = Instant::now();
    let prepared = PreparedOrientedBounds::from_points(&input)?;
    if shared.is_none() {
        *shared = pollster::block_on(prepared.prepare_solid_bounds_gpu(method, device))?;
    }
    let shared = shared.as_ref().ok_or("expected solid inputs")?;
    let plans: Vec<_> = (0..copies)
        .map(|_| {
            pollster::block_on(shared.prepare_another(&prepared, method))?
                .ok_or_else(|| "expected solid input".into())
        })
        .collect::<Result<_>>()?;
    let prep = begin.elapsed().as_secs_f64() * 1000.;
    eprintln!("ready {size} {name} x{copies} {prep:.1}ms");
    for emit in [false, true] {
        let mut times = Vec::new();
        let wall = Instant::now();
        for i in 0..=samples {
            let start = Instant::now();
            let mut outputs = Vec::with_capacity(copies);
            for plan in &plans {
                outputs.push(plan.submit()?);
            }
            let mut boxes = Vec::with_capacity(copies);
            if emit {
                for output in &outputs {
                    boxes.push(pollster::block_on(output.read())?);
                }
            } else {
                pollster::block_on(outputs.last().unwrap().wait())?;
            }
            times.push(start.elapsed().as_secs_f64() * 1000.);
            if !emit {
                for output in &outputs {
                    boxes.push(pollster::block_on(output.read())?);
                }
            }
            for b in &boxes {
                assert_eq!(words(b), reference, "{size} {name} x{copies}");
            }
            if i >= 3 && wall.elapsed().as_secs_f64() > 18. {
                break;
            }
        }
        let lane = if emit { "emit" } else { "resident" };
        println!(
            r#"{{"fixture":"{size}","method":"{name}","points":{},"copies":{copies},"lane":"{lane}","preparation_ms":{prep},"first_ms":{},"warm_ms":{:?},"bit_checked_outputs":{}}}"#,
            input.len(), times[0], &times[1..], times.len() * copies
        );
        io::stdout().flush()?;
    }
    Ok(())
}
fn main() -> Result<()> {
    let locations: Vec<_> = std::env::args().collect();
    if locations.len() != 4 {
        return Err("expected fixture path, CPU reference path, backend".into());
    }
    let backend = match locations[3].as_str() {
        "vulkan" => crater::wgpu::Backends::VULKAN,
        "dx12" => crater::wgpu::Backends::DX12,
        _ => return Err("unknown backend".into()),
    };
    let device = pollster::block_on(GpuMeshDevice::request_with_backends(backend))?;
    eprintln!(
        "physical adapter: {} {:?}",
        device.adapter_name(),
        device.adapter_backend()
    );
    let mut shared = None;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let args: Vec<_> = line.split_whitespace().collect();
        if args == ["quit"] {
            break;
        }
        run_case(&device, &mut shared, &locations, &args)?;
        println!("DONE");
        io::stdout().flush()?;
    }
    Ok(())
}
