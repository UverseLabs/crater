//! Development screen, not certified competitor-matrix evidence.
//!
//! `icp-prep-screen SCALE REPEATS [oneshot]`: cold CPU preparation of the
//! exact ICP target, `PreparedRegistrationSurface::new`, on the
//! `point-to-plane-icp-gpu-screen` fixture (SCALE = small | medium | huge |
//! giant, the ellipsoid with analytic vertex normals; or SEGMENTSxRINGS for
//! another triangle count). CPU only; no GPU device is requested.
//!
//! - `first_ms`: the first construction in the process (the one-hit).
//! - `repeat_ms`: REPEATS further constructions in the same process, each
//!   dropped outside the clock.
//! - `oneshot_ms` (with `oneshot`): one `register_points_point_to_plane`
//!   call, which prepares the target and registers, 4096 samples.
//!
//! Receipts, outside every clock: `registration_sha256` is the SHA-256 of
//! the `{:?}` text of the prepared registration result (4096 samples, with
//! every final correspondence's triangle, barycentric weights and
//! distance). `CRATER_PREP_STATE_HASH=1` adds `state_sha256`, the
//! SHA-256 of the `{:?}` text of the whole prepared surface (triangles,
//! normals, triangle order, every node, root; floats print as their
//! shortest round-trip text), so two builds can be compared bit for bit.
use std::{error::Error, fmt::Write as _, hint::black_box, time::Instant};

use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions,
    register_points_point_to_plane, register_points_point_to_plane_prepared,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};
use serde_json::json;
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Hashes formatted text without holding it.
struct HashSink(Sha256, u64);

impl std::fmt::Write for HashSink {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.0.update(text.as_bytes());
        self.1 += text.len() as u64;
        Ok(())
    }
}

fn debug_sha256(value: &dyn std::fmt::Debug) -> Result<(String, u64)> {
    let mut sink = HashSink(Sha256::new(), 0);
    write!(sink, "{value:?}")?;
    let digest = sink.0.finalize();
    Ok((digest.iter().map(|byte| format!("{byte:02x}")).collect(), sink.1))
}

fn ellipsoid(segments: u32, rings: u32) -> Result<Mesh> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * axes).to_array())
        .collect();
    let normals = vertices
        .iter()
        .map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array())
        .collect();
    Ok(Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )?)
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (scale, repeats, oneshot) = match args.as_slice() {
        [scale, repeats] => (scale, repeats.parse::<usize>()?, false),
        [scale, repeats, mode] if mode == "oneshot" => (scale, repeats.parse::<usize>()?, true),
        _ => return Err("usage: icp-prep-screen SCALE REPEATS [oneshot]".into()),
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        // Any other triangle count, 2 * SEGMENTS * (RINGS - 1).
        custom => match custom.split_once('x') {
            Some((segments, rings)) => (segments.parse()?, rings.parse()?),
            None => return Err("scale must be small|medium|huge|giant|SEGMENTSxRINGS".into()),
        },
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let target = ellipsoid(segments, rings)?;
    let moved = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    let options = PointToPlaneIcpOptions {
        rigid: RigidIcpOptions {
            maximum_samples: Some(4096),
            ..Default::default()
        },
        ..Default::default()
    };

    let start = Instant::now();
    let surface = PreparedRegistrationSurface::new(&target)?;
    let first_ms = milliseconds(start);
    black_box(&surface);

    let mut repeat_ms = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let again = PreparedRegistrationSurface::new(&target)?;
        repeat_ms.push(milliseconds(start));
        black_box(&again);
    }

    let oneshot_ms = if oneshot {
        let start = Instant::now();
        let result = register_points_point_to_plane(&source, &target, options)?;
        let elapsed = milliseconds(start);
        black_box(&result);
        Some(elapsed)
    } else {
        None
    };

    let start = Instant::now();
    let result = register_points_point_to_plane_prepared(&source, &surface, options)?;
    let registration_ms = milliseconds(start);
    let (registration_sha256, registration_text_bytes) = debug_sha256(&result)?;
    let state = if std::env::var("CRATER_PREP_STATE_HASH").is_ok_and(|value| value == "1") {
        let (digest, bytes) = debug_sha256(&surface)?;
        Some(json!({"state_sha256": digest, "state_text_bytes": bytes}))
    } else {
        None
    };
    println!(
        "{}",
        serde_json::to_string(&json!({
            "kind": "development-screen-not-certified", "op": "icp-cold-preparation",
            "scale": scale, "triangles": target.triangle_count(),
            "vertices": target.vertex_count(),
            "first_ms": first_ms, "repeat_ms": repeat_ms, "oneshot_ms": oneshot_ms,
            "acceleration_bytes": surface.acceleration_byte_size(),
            "prepared_registration_ms": registration_ms,
            "iterations": result.iterations.len(),
            "termination": format!("{:?}", result.termination),
            "final_correspondences": result.final_correspondences.len(),
            "registration_sha256": registration_sha256,
            "registration_text_bytes": registration_text_bytes,
            "state": state,
        }))?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
