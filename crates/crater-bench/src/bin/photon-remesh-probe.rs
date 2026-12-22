//! Untimed remeshing capability capture. No performance admission is implied.
use crater::{
    IsotropicRemeshOptions, Mesh, RemeshBoundaryPolicy, RemeshFeaturePolicy,
    RemeshFlipSurfacePolicy, RemeshNonManifoldPolicy, RemeshOrientationPolicy, isotropic_remesh,
};
use serde_json::json;
use std::{error::Error, hint::black_box};

fn decode(bytes: &[u8]) -> Result<(Mesh, f32), Box<dyn Error>> {
    if bytes.len() < 20 || &bytes[..4] != b"RMP1" || !bytes.len().is_multiple_of(4) {
        return Err("invalid RMP1 framing".into());
    }
    let words: Vec<_> = bytes[4..]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let (version, nv, nf, length) = (
        words[0],
        words[1] as usize,
        words[2] as usize,
        f32::from_bits(words[3]),
    );
    if version != 1
        || !(3..=16384).contains(&nv)
        || !(1..=32768).contains(&nf)
        || bytes.len() != 20 + 12 * (nv + nf)
        || !length.is_finite()
        || !(1.0 / 1024.0..=1024.0).contains(&length)
    {
        return Err("RMP1 size/version/edge length outside bounds".into());
    }
    let points = words[4..4 + 3 * nv]
        .chunks_exact(3)
        .map(|p| {
            [
                f32::from_bits(p[0]),
                f32::from_bits(p[1]),
                f32::from_bits(p[2]),
            ]
        })
        .collect();
    let faces = words[4 + 3 * nv..]
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    Ok((Mesh::new(points, faces)?, length))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    let mode = match args.as_slice() {
        [_, _] => "guarded",
        [_, _, flag] if flag == "--split-only" => "split-only",
        [_, _, flag] if flag == "--unrestricted-flips" => "unrestricted",
        _ => {
            return Err(
                "usage: photon-remesh-probe INPUT.rmp [--split-only|--unrestricted-flips]".into(),
            );
        }
    };
    if std::fs::metadata(&args[1])?.len() > 20 + 12 * (16384 + 32768) {
        return Err("RMP1 file exceeds input bound".into());
    }
    let (source, length) = decode(&std::fs::read(&args[1])?)?;
    let mut options = IsotropicRemeshOptions {
        target_edge_length: length,
        iterations: 1,
        features: RemeshFeaturePolicy::Ignore,
        relaxation: 0.0,
        boundary: RemeshBoundaryPolicy::Reject,
        non_manifold: RemeshNonManifoldPolicy::Reject,
        orientation: RemeshOrientationPolicy::RejectConflicts,
        ..IsotropicRemeshOptions::default()
    };
    // Diagnostic control: every interior edge is a preserved feature. Long
    // feature edges may still split; their vertices cannot collapse or flip.
    // This is not an equivalent-quality performance lane.
    if mode == "split-only" {
        options.features = RemeshFeaturePolicy::Preserve;
        options.feature_angle_radians = 0.0;
    }
    if mode == "unrestricted" {
        options.flip_surface = RemeshFlipSurfacePolicy::Unrestricted;
    }
    let result = black_box(isotropic_remesh(&source, options)?);
    if result.mesh.vertex_count() > 65536 || result.mesh.triangle_count() > 65536 {
        return Err("remesh capability output exceeds capture bound".into());
    }
    println!(
        "{}",
        json!({"schema":"remesh-capability-untimed-1", "library":"photonmesh",
        "source_state":env!("CRATER_BINARY_SOURCE_STATE"), "timing_permitted":false,
        "target_edge_length":length, "policy":match mode { "split-only" => "diagnostic-preserve-all-features-split-only", "unrestricted" => "closed-reject-irregular-one-cycle-ignore-features-zero-relaxation", _ => "closed-reject-irregular-one-cycle-sampled-flip-fidelity-zero-relaxation" },
        "stage_counts":result.report.iterations.iter().map(|r| json!({"split_edges":r.split_edges,"collapsed_edges":r.collapsed_edges,"flipped_edges":r.flipped_edges,"relaxed_vertices":r.relaxed_vertices,"flip_surface_deviation_rejections":r.rejections.flip_surface_deviation})).collect::<Vec<_>>(),
        "source":{"positions":source.vertices(),"triangles":source.triangles()},
        "output":{"positions":result.mesh.vertices(),"triangles":result.mesh.triangles()},
        "complete_rich_report_debug":format!("{:#?}", result.report)})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input() -> Vec<u8> {
        let mut b = b"RMP1".to_vec();
        for word in [1, 3, 1, 0.5_f32.to_bits()] {
            b.extend(word.to_le_bytes());
        }
        for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for v in p {
                b.extend(v.to_bits().to_le_bytes());
            }
        }
        for v in [0_u32, 1, 2] {
            b.extend(v.to_le_bytes());
        }
        b
    }
    #[test]
    fn retains_input_bits_and_indices() {
        let (mesh, l) = decode(&input()).unwrap();
        assert_eq!(l, 0.5);
        assert_eq!(mesh.triangles(), &[[0, 1, 2]]);
        assert_eq!(mesh.vertices()[1], [1.0, 0.0, 0.0]);
    }
    #[test]
    fn refuses_bad_framing_and_bounds() {
        let base = input();
        for size in 0..base.len() {
            assert!(decode(&base[..size]).is_err());
        }
        let mut b = base.clone();
        b.extend([0; 4]);
        assert!(decode(&b).is_err());
        for (offset, value) in [
            (4, 2_u32),
            (8, u32::MAX),
            (12, u32::MAX),
            (16, f32::NAN.to_bits()),
            (16, 0),
        ] {
            let mut b = base.clone();
            b[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&b).is_err());
        }
    }
    #[test]
    fn refuses_invalid_geometry() {
        let mut b = input();
        b[20..24].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
        assert!(decode(&b).is_err());
        let mut b = input();
        let n = b.len();
        b[n - 4..].copy_from_slice(&3_u32.to_le_bytes());
        assert!(decode(&b).is_err());
    }
}
