//! Development-only direct public per-side-domain capture. No timing claims.
//! Input admission and output certification are external independent steps.
use crater::{Mesh, MeshDomainOptions, OpenDomainPolicy, decompose_mesh_domains};
use serde_json::json;
use std::{error::Error, fs::OpenOptions, io::Write};

const CASES: &[&str] = &[
    "radial-three-tetra-v1",
    "radial-three-tetra-one-reversed-v1",
    "nested-tetra-deepest-first-v1",
    "disconnected-two-tetra-v1",
];

fn capture(bytes: &[u8], case: &str) -> Result<serde_json::Value, Box<dyn Error>> {
    if !CASES.contains(&case) || bytes.len() < 12 || bytes.len() > 4096 {
        return Err("unsupported analytic case or transport bound".into());
    }
    let words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four-byte chunk")))
        .collect::<Vec<_>>();
    if !bytes.len().is_multiple_of(4) || words[0] != 0x3149_4644 {
        return Err("invalid DFI1 transport".into());
    }
    let n = words[1] as usize;
    let f = words[2] as usize;
    if !(4..=12).contains(&n) || !(4..=12).contains(&f) || words.len() != 3 + 3 * n + 3 * f {
        return Err("analytic transport count/length bound".into());
    }
    let vertices = words[3..3 + 3 * n]
        .chunks_exact(3)
        .map(|row| [row[0], row[1], row[2]].map(f32::from_bits))
        .collect::<Vec<_>>();
    if vertices
        .iter()
        .flatten()
        .any(|x| !x.is_finite() || x.abs() > 64.0 || x.fract() != 0.0)
    {
        return Err("analytic coordinate bound".into());
    }
    let triangles = words[3 + 3 * n..]
        .chunks_exact(3)
        .map(|row| [row[0], row[1], row[2]])
        .collect::<Vec<_>>();
    let source = Mesh::new(vertices, triangles)?;
    let domains = decompose_mesh_domains(
        &source,
        MeshDomainOptions {
            open_policy: OpenDomainPolicy::Reject,
            ..MeshDomainOptions::default()
        },
    )?;
    let source_bits = domains
        .source()
        .vertices()
        .iter()
        .map(|row| row.map(f32::to_bits))
        .collect::<Vec<_>>();
    let labels = domains
        .labels()
        .iter()
        .map(|row| [row.reversed, row.forward])
        .collect::<Vec<_>>();
    Ok(json!({
        "schema":"domain-analytic-result-v1", "role":"photonmesh", "case_id":case,
        "contract_id":"domains-per-side-analytic-labels-v1",
        "source":{"vertices":source_bits,"triangles":domains.source().triangles()},
        "labels":labels,"domain_count":domains.domain_count(),"universe":domains.outer_domain()
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 4 {
        return Err(
            "usage: domains-per-side-analytic-capture INPUT.dfi CASE_ID NEW_RESULT.json".into(),
        );
    }
    // Preserve native refusal as a distinct artifact, never as a successful row.
    let bytes = std::fs::read(&args[1])?;
    let result = match capture(&bytes, &args[2]) {
        Ok(result) => result,
        Err(error) => json!({"schema":"domain-analytic-refusal-v1", "role":"photonmesh",
            "case_id":args[2],"reason":error.to_string(),"matrix_eligible":false}),
    };
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[3])?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    out.write_all(b"\n")?;
    if result["schema"] == "domain-analytic-refusal-v1" {
        return Err("domain producer refused input; refusal artifact preserved".into());
    }
    Ok(())
}
