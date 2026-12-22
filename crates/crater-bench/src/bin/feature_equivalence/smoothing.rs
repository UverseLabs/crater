//! Strict source-order position certificate for the frozen smoothing contract.
use super::{
    AnyResult, Mesh, Report, Sidecar, Value, base_certificate, json, require_string, require_u64,
    validate_exact_output_hash,
};
use crater_bench::smoothing_reference::{
    POSITION_CONTRACT, POSITION_DIAGONAL_FACTOR, compare_positions,
};

const ORACLE: &str = "source-index-uniform-jacobi-f64-constant-field-exact-v1";

fn contract_passes(operation: &str, contract: &Value) -> AnyResult<u32> {
    let passes = match operation.strip_suffix("_resident").unwrap_or(operation) {
        "smoothing_uniform_prepared_p1" => 1,
        "smoothing_uniform_prepared_p3" => 3,
        "smoothing_uniform_prepared_p10" => 10,
        "smoothing_uniform_prepared_p50" => 50,
        _ => return Err("unsupported smoothing operation identity".into()),
    };
    if require_u64(contract, "passes")? != u64::from(passes)
        || require_string(contract, "oracle_algorithm")? != ORACLE
        || contract["relaxation"].as_f64() != Some(0.5)
        || contract["absolute_diagonal_factor"].as_f64() != Some(POSITION_DIAGONAL_FACTOR)
    {
        return Err("smoothing contract differs from frozen quality gate".into());
    }
    Ok(passes)
}

pub(super) fn certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    contract: &Value,
) -> AnyResult<Value> {
    let operation = require_string(&cpu.identity, "operation_id")?;
    let passes = contract_passes(operation, contract)?;
    let resident = operation.ends_with("_resident");
    let (feature, equivalence, exactness, residency, residency_contract) = if resident {
        (
            "resources.gpu-mesh-assets",
            "gpu-resident-uniform-laplacian-source-order-diagonal-quality-v1",
            "resource-semantics",
            "gpu",
            "gpu-resident-source-order-position-vec4-f32-v1",
        )
    } else {
        (
            "smoothing.mesh-smoothing",
            POSITION_CONTRACT,
            "deterministic-numeric",
            "cpu",
            "cpu-materialized-v1",
        )
    };
    if resident && (cpu.role != "boolcompute-cpu" || candidate.role != "boolcompute-gpu") {
        return Err("resident smoothing requires matched CPU-upload and GPU roles".into());
    }
    for report in [cpu, candidate] {
        for (field, expected) in [
            ("operation_id", operation),
            ("feature_id", feature),
            ("equivalence_contract", equivalence),
            ("exactness_class", exactness),
            ("output_residency", residency),
            ("residency_contract", residency_contract),
            ("output_order", "source-vertex-order"),
            ("output_hash_algorithm", "fnv1a64-ordered-xyz-q1e-6-le-v1"),
            ("output_exact_hash_algorithm", "sha256-ordered-f32xyz-v1"),
        ] {
            if require_string(&report.identity, field)? != expected {
                return Err(format!("unsupported smoothing identity {field}").into());
            }
        }
        if require_u64(&report.identity, "output_count")? != mesh.vertex_count() as u64 {
            return Err("smoothing output count differs from source".into());
        }
    }
    let Sidecar::OrderedPositions(left) = cpu_sidecar else {
        return Err("CPU sidecar is not ordered-positions".into());
    };
    let Sidecar::OrderedPositions(right) = candidate_sidecar else {
        return Err("candidate sidecar is not ordered-positions".into());
    };
    // Same ordered xyz content hash layout as normal vectors; the BCV1 kind
    // above is independently required and never inferred from that hash.
    validate_exact_output_hash(cpu, super::normals_exact_hash(left))?;
    validate_exact_output_hash(candidate, super::normals_exact_hash(right))?;
    let a = compare_positions(mesh, passes, left)?;
    let b = compare_positions(mesh, passes, right)?;
    if a.violating_coordinates != 0 || b.violating_coordinates != 0 {
        return Err("smoothing output exceeds frozen geometric quality budget".into());
    }
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "uniform-laplacian-positions-v1",
            "oracle_algorithm": ORACLE,
            "passes": passes,
            "relaxation": 0.5,
            "vertices_checked": a.vertices_checked,
            "coordinates_checked": a.coordinates_checked,
            "source_diagonal": a.source_diagonal,
            "allowed_coordinate_error": a.allowed_coordinate_error,
            "maximum_coordinate_error": { (cpu.role.clone()): a.maximum_coordinate_error, (candidate.role.clone()): b.maximum_coordinate_error },
            "rms_coordinate_error": { (cpu.role.clone()): a.rms_coordinate_error, (candidate.role.clone()): b.rms_coordinate_error },
            "lane_vertices_checked": { (cpu.role.clone()): a.vertices_checked, (candidate.role.clone()): b.vertices_checked },
            "violation_count": 0,
            "worst_index": if a.maximum_coordinate_error >= b.maximum_coordinate_error {a.worst_vertex_index} else {b.worst_vertex_index},
            "passed": true
        }),
        None,
        Some("ordered-positions"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn certificate_rejects_wrong_geometry_kind_and_hash_binding() {
        let mesh = Mesh::new(
            vec![[0.0; 3], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let correct = vec![[0.5, 0.5, 0.0], [1.0, 0.5, 0.0], [0.5, 1.0, 0.0]];
        let identity = json!({
            "operation_id": "smoothing_uniform_prepared_p1", "feature_id": "smoothing.mesh-smoothing",
            "equivalence_contract": POSITION_CONTRACT, "exactness_class": "deterministic-numeric",
            "output_residency": "cpu", "residency_contract": "cpu-materialized-v1", "output_order": "source-vertex-order",
            "output_hash_algorithm": "fnv1a64-ordered-xyz-q1e-6-le-v1", "output_hash": "0000000000000000",
            "output_exact_hash_algorithm": "sha256-ordered-f32xyz-v1", "output_exact_hash": super::super::normals_exact_hash(&correct), "output_count": 3
        });
        let report = |identity: Value, role: &str| Report {
            document: json!({}),
            identity,
            role: role.into(),
        };
        let cpu = report(identity.clone(), "boolcompute-cpu");
        let native = report(identity.clone(), "trueform");
        let contract = json!({"passes":1,"oracle_algorithm":ORACLE,"relaxation":0.5,"absolute_diagonal_factor":POSITION_DIAGONAL_FACTOR});
        let sidecar = Sidecar::OrderedPositions(correct.clone());
        // Dirty development builds must still fail provenance; no unit-test
        // override can accidentally publish a clean certificate for this tree.
        if let Err(error) = certificate(&cpu, &native, &sidecar, &sidecar, &mesh, &contract) {
            assert!(
                error.to_string().contains("built from a dirty source tree"),
                "{error}"
            );
        }
        let wrong_kind = Sidecar::Normals(correct.clone());
        let mut resident_identity = identity.clone();
        for (field, value) in [
            ("operation_id", "smoothing_uniform_prepared_p1_resident"),
            ("feature_id", "resources.gpu-mesh-assets"),
            (
                "equivalence_contract",
                "gpu-resident-uniform-laplacian-source-order-diagonal-quality-v1",
            ),
            ("exactness_class", "resource-semantics"),
            ("output_residency", "gpu"),
            (
                "residency_contract",
                "gpu-resident-source-order-position-vec4-f32-v1",
            ),
        ] {
            resident_identity[field] = json!(value);
        }
        let resident_cpu = report(resident_identity.clone(), "boolcompute-cpu");
        let resident_gpu = report(resident_identity.clone(), "boolcompute-gpu");
        if let Err(error) = certificate(
            &resident_cpu,
            &resident_gpu,
            &sidecar,
            &sidecar,
            &mesh,
            &contract,
        ) {
            assert!(
                error.to_string().contains("built from a dirty source tree"),
                "{error}"
            );
        }
        for field in [
            "feature_id",
            "equivalence_contract",
            "exactness_class",
            "output_residency",
            "residency_contract",
        ] {
            let mut mixed = resident_identity.clone();
            mixed[field] = identity[field].clone();
            assert!(
                certificate(
                    &resident_cpu,
                    &report(mixed, "boolcompute-gpu"),
                    &sidecar,
                    &sidecar,
                    &mesh,
                    &contract
                )
                .unwrap_err()
                .to_string()
                .contains("unsupported smoothing identity")
            );
        }
        assert!(
            certificate(
                &resident_cpu,
                &report(resident_identity, "trueform"),
                &sidecar,
                &sidecar,
                &mesh,
                &contract
            )
            .unwrap_err()
            .to_string()
            .contains("matched CPU-upload and GPU roles")
        );
        assert!(
            certificate(&cpu, &native, &sidecar, &wrong_kind, &mesh, &contract)
                .unwrap_err()
                .to_string()
                .contains("not ordered-positions")
        );
        let mut rebound = identity.clone();
        rebound["output_exact_hash"] = json!("0".repeat(64));
        assert!(
            certificate(
                &cpu,
                &report(rebound, "trueform"),
                &sidecar,
                &sidecar,
                &mesh,
                &contract
            )
            .unwrap_err()
            .to_string()
            .contains("SHA-256 differs")
        );
        let mut wrong = correct;
        wrong[2][2] = 0.01;
        let mut wrong_identity = identity;
        wrong_identity["output_exact_hash"] = json!(super::super::normals_exact_hash(&wrong));
        let wrong_sidecar = Sidecar::OrderedPositions(wrong);
        assert!(
            certificate(
                &report(wrong_identity.clone(), "boolcompute-cpu"),
                &report(wrong_identity, "trueform"),
                &wrong_sidecar,
                &wrong_sidecar,
                &mesh,
                &contract
            )
            .unwrap_err()
            .to_string()
            .contains("exceeds frozen")
        );
    }
    #[test]
    fn operation_identity_binds_pass_count_and_quality_budget() {
        let contract = json!({"passes": 3, "oracle_algorithm": ORACLE, "relaxation": 0.5, "absolute_diagonal_factor": POSITION_DIAGONAL_FACTOR});
        assert_eq!(
            contract_passes("smoothing_uniform_prepared_p3", &contract).unwrap(),
            3
        );
        assert!(contract_passes("smoothing_uniform_prepared_p1", &contract).is_err());
        assert!(contract_passes("smoothing_uniform_prepared_p2", &contract).is_err());
        for (field, bad) in [
            ("passes", json!(50)),
            ("oracle_algorithm", json!("other")),
            ("relaxation", json!(0.4)),
            ("absolute_diagonal_factor", json!(0.01)),
        ] {
            let mut altered = contract.clone();
            altered[field] = bad;
            assert!(contract_passes("smoothing_uniform_prepared_p3", &altered).is_err());
        }
    }
}
