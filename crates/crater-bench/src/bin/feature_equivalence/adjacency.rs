//! Independent source-index edge-use oracle. No production adjacency APIs.

use std::collections::BTreeMap;

use super::{AnyResult, Digest, Mesh, Report, Sha256, Sidecar, Value, base_certificate};
use super::{json, require_string, require_u64, validate_exact_output_hash};

const ORACLE: &str = "independent-source-edge-face-incidence-v1";

pub(super) struct EdgeFaceIncidence {
    vertices: usize,
    faces: usize,
    edges: Vec<[u32; 2]>,
    offsets: Vec<usize>,
    face_ids: Vec<u32>,
    exact_hash: String,
    hash: String,
}

pub(super) fn parse(count: usize, payload: &[u8]) -> AnyResult<EdgeFaceIncidence> {
    if payload.len() < 16 {
        return Err("adjacency payload lacks source counts".into());
    }
    let vertices = usize::try_from(u64::from_le_bytes(payload[..8].try_into()?))?;
    let faces = usize::try_from(u64::from_le_bytes(payload[8..16].try_into()?))?;
    // Verify the complete shape before allocation or any variable-range slice.
    let uses = faces.checked_mul(3).ok_or("adjacency incidence overflow")?;
    let edge_end = count
        .checked_mul(8)
        .and_then(|v| v.checked_add(16))
        .ok_or("adjacency edge bytes overflow")?;
    let offset_end = count
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| edge_end.checked_add(v))
        .ok_or("adjacency offset bytes overflow")?;
    let expected = uses
        .checked_mul(4)
        .and_then(|v| offset_end.checked_add(v))
        .ok_or("adjacency face bytes overflow")?;
    if expected != payload.len() || vertices > u32::MAX as usize || faces > u32::MAX as usize {
        return Err("adjacency payload shape or source counts invalid".into());
    }
    let edges = payload[16..edge_end]
        .chunks_exact(8)
        .map(|b| {
            Ok([
                u32::from_le_bytes(b[..4].try_into()?),
                u32::from_le_bytes(b[4..].try_into()?),
            ])
        })
        .collect::<AnyResult<Vec<_>>>()?;
    if edges.iter().any(|&[a, b]| a > b || b as usize >= vertices)
        || edges.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("adjacency edges are out of range, reversed, duplicate, or unsorted".into());
    }
    let offsets = payload[edge_end..offset_end]
        .chunks_exact(8)
        .map(|b| Ok(usize::try_from(u64::from_le_bytes(b.try_into()?))?))
        .collect::<AnyResult<Vec<_>>>()?;
    if offsets[0] != 0 || offsets[count] != uses || offsets.windows(2).any(|p| p[0] >= p[1]) {
        return Err("adjacency offsets must cover all uses with nonempty edge rows".into());
    }
    let face_ids = payload[offset_end..]
        .chunks_exact(4)
        .map(|b| Ok(u32::from_le_bytes(b.try_into()?)))
        .collect::<AnyResult<Vec<_>>>()?;
    if face_ids.iter().any(|&id| id as usize >= faces) {
        return Err("adjacency face ID out of source range".into());
    }
    for edge in 0..count {
        if face_ids[offsets[edge]..offsets[edge + 1]]
            .windows(2)
            .any(|p| p[0] > p[1])
        {
            return Err("adjacency face row is not sorted".into());
        }
    }
    let count_bytes = u64::try_from(count)?.to_le_bytes();
    let mut digest = Sha256::new();
    digest.update(count_bytes);
    digest.update(payload);
    let hash = count_bytes
        .iter()
        .chain(payload)
        .fold(0xcbf29ce484222325_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
    Ok(EdgeFaceIncidence {
        vertices,
        faces,
        edges,
        offsets,
        face_ids,
        exact_hash: format!("{:x}", digest.finalize()),
        hash: format!("{hash:016x}"),
    })
}

fn check_oracle(
    vertices: usize,
    triangles: &[[u32; 3]],
    lanes: &[&EdgeFaceIncidence],
) -> AnyResult<usize> {
    let mut expected = BTreeMap::<[u32; 2], Vec<u32>>::new();
    for (face, &[a, b, c]) in triangles.iter().enumerate() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a as usize >= vertices || b as usize >= vertices {
                return Err("oracle source index out of range".into());
            }
            expected
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push(u32::try_from(face)?);
        }
    }
    for (lane_index, lane) in lanes.iter().enumerate() {
        if lane.vertices != vertices
            || lane.faces != triangles.len()
            || lane.edges.len() != expected.len()
        {
            return Err(
                format!("adjacency lane {lane_index} source or edge count mismatch").into(),
            );
        }
        for (edge_index, (edge, faces)) in expected.iter().enumerate() {
            if lane.edges[edge_index] != *edge
                || lane.face_ids[lane.offsets[edge_index]..lane.offsets[edge_index + 1]] != *faces
            {
                return Err(format!(
                    "adjacency lane {lane_index} edge {edge_index} differs from source oracle"
                )
                .into());
            }
        }
    }
    Ok(expected.len())
}

pub(super) fn certificate(
    cpu: &Report,
    candidate: &Report,
    cpu_sidecar: &Sidecar,
    candidate_sidecar: &Sidecar,
    mesh: &Mesh,
    contract: &Value,
) -> AnyResult<Value> {
    if require_string(contract, "oracle_algorithm")? != ORACLE {
        return Err("unsupported edge-face incidence oracle".into());
    }
    validate_identities(&cpu.identity, &candidate.identity)?;
    let Sidecar::EdgeFaceIncidence(left) = cpu_sidecar else {
        return Err("CPU sidecar is not adjacency kind".into());
    };
    let Sidecar::EdgeFaceIncidence(right) = candidate_sidecar else {
        return Err("candidate sidecar is not adjacency kind".into());
    };
    for (report, lane) in [(cpu, left), (candidate, right)] {
        if require_u64(&report.identity, "output_count")? != u64::try_from(lane.edges.len())?
            || require_string(&report.identity, "output_hash")? != lane.hash
        {
            return Err("adjacency count or output hash differs from BCV1".into());
        }
        validate_exact_output_hash(report, lane.exact_hash.clone())?;
    }
    let edges = check_oracle(mesh.vertex_count(), mesh.triangles(), &[left, right])?;
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "edge-face-incidence-v1", "oracle_algorithm": ORACLE,
            "source_vertices_checked": mesh.vertex_count(), "source_triangles_checked": mesh.triangle_count(),
            "edges_checked": edges, "source_edge_uses_checked": mesh.triangle_count() * 3,
            "lane_edge_uses_checked": { (cpu.role.clone()): left.face_ids.len(), (candidate.role.clone()): right.face_ids.len() },
            "violation_count": 0, "worst_index": 0, "passed": true,
        }),
        None,
        Some("edge-face-incidence"),
    )
}

// Residency belongs to the operation contract, not to the lane's CPU/GPU name.
// The CPU resident lane builds on CPU and uploads; CPU readback stays a distinct
// case. Select the tuple once so even two independently valid tuples cannot mix.
fn validate_identities(cpu: &Value, candidate: &Value) -> AnyResult<()> {
    let operation = require_string(cpu, "operation_id")?;
    let (feature, exactness, output, equivalence, residency) = match operation {
        "adjacency_build_edge_face_csr" => (
            "topology.adjacency",
            "topology-exact",
            "cpu",
            "source-index-undirected-edge-face-incidence-build-v1",
            "cpu-materialized-v1",
        ),
        "adjacency_build_edge_face_csr_resident" => (
            "resources.gpu-mesh-assets",
            "resource-semantics",
            "gpu",
            "gpu-resident-source-index-undirected-edge-face-incidence-build-v1",
            "gpu-resident-source-edge-face-csr-u32-u64-u32-v1",
        ),
        _ => return Err("unsupported adjacency operation_id".into()),
    };
    for identity in [cpu, candidate] {
        for (field, expected) in [
            ("operation_id", operation),
            ("feature_id", feature),
            ("equivalence_contract", equivalence),
            ("exactness_class", exactness),
            ("output_residency", output),
            ("residency_contract", residency),
            ("output_order", "source-edge-then-source-face-id"),
            (
                "output_exact_hash_algorithm",
                "sha256-edge-face-incidence-csr-le-v1",
            ),
            (
                "output_hash_algorithm",
                "fnv1a64-edge-face-incidence-csr-le-v1",
            ),
        ] {
            if require_string(identity, field)? != expected {
                return Err(format!("unsupported adjacency identity {field}").into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(
        vertices: u64,
        faces: u64,
        edges: &[[u32; 2]],
        offsets: &[u64],
        ids: &[u32],
    ) -> Vec<u8> {
        [vertices, faces]
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .chain(edges.iter().flatten().flat_map(|n| n.to_le_bytes()))
            .chain(offsets.iter().flat_map(|n| n.to_le_bytes()))
            .chain(ids.iter().flat_map(|n| n.to_le_bytes()))
            .collect()
    }

    #[test]
    fn malformed_shape_offsets_edges_and_ids_rejected() {
        let edges = [[0, 0], [0, 1]];
        for bytes in [
            vec![],
            payload(2, u64::MAX, &edges, &[0, 1, 3], &[0, 0, 0]),
            payload(2, 1, &edges, &[1, 1, 3], &[0, 0, 0]),
            payload(2, 1, &edges, &[0, u64::MAX, 3], &[0, 0, 0]),
            payload(2, 1, &edges, &[0, 0, 3], &[0, 0, 0]),
            payload(2, 1, &edges, &[0, 1, 4], &[0, 0, 0]),
            payload(2, 1, &[[0, 1], [0, 0]], &[0, 1, 3], &[0, 0, 0]),
            payload(2, 1, &[[0, 0], [1, 0]], &[0, 1, 3], &[0, 0, 0]),
            payload(2, 1, &[[0, 0], [0, 2]], &[0, 1, 3], &[0, 0, 0]),
            payload(2, 1, &[[0, 0], [0, 0]], &[0, 1, 3], &[0, 0, 0]),
            payload(2, 1, &edges, &[0, 1, 3], &[0, 1, 0]),
            payload(2, 2, &edges, &[0, 1, 6], &[0, 1, 0, 0, 0, 0]),
        ] {
            assert!(parse(2, &bytes).is_err());
        }
        assert!(parse(usize::MAX, &[0; 24]).is_err());
        assert!(parse(0, &payload(0, 0, &[], &[0], &[])).is_ok());
        let valid = payload(2, 1, &edges, &[0, 1, 3], &[0, 0, 0]);
        for end in 0..valid.len() {
            assert!(parse(2, &valid[..end]).is_err());
        }
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(parse(2, &trailing).is_err());
    }

    #[test]
    fn independent_oracle_retains_self_edges_multiplicity_and_nonmanifold_fans() {
        let triangles = [
            [0, 0, 1],
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [0, 1, 2],
            [2, 1, 0],
            [4, 4, 4],
        ];
        let edges = [
            [0, 0],
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [1, 3],
            [1, 4],
            [4, 4],
        ];
        let ids = [
            0, 0, 0, 1, 2, 3, 4, 5, 1, 4, 5, 2, 3, 1, 4, 5, 2, 3, 6, 6, 6,
        ];
        let bytes = payload(6, 7, &edges, &[0, 1, 8, 11, 12, 13, 16, 17, 18, 21], &ids);
        let correct = parse(9, &bytes).unwrap();
        assert_eq!(
            check_oracle(6, &triangles, &[&correct, &correct]).unwrap(),
            9
        );
        assert!(check_oracle(5, &triangles, &[&correct]).is_err());
        assert!(check_oracle(3, &triangles, &[&correct]).is_err());
        // Matching lanes can still be wrong: replace the last edge's face IDs.
        let mut wrong_ids = ids;
        wrong_ids[18..].fill(5);
        let wrong = parse(
            9,
            &payload(
                6,
                7,
                &edges,
                &[0, 1, 8, 11, 12, 13, 16, 17, 18, 21],
                &wrong_ids,
            ),
        )
        .unwrap();
        assert!(check_oracle(6, &triangles, &[&wrong, &wrong]).is_err());
        assert_ne!(correct.exact_hash, wrong.exact_hash);
        assert_ne!(correct.hash, wrong.hash);
    }

    #[test]
    fn strict_source_obj_preserves_repeated_corners_and_source_face_order() {
        let mesh = crater_bench::feature_validation_io::topology_fixture_obj(
            b"v 0 0 0\nv 1 0 0\nv 9 9 9\nf 1 1 2\nf 2 1 1\nf 2 2 2\n",
        )
        .unwrap();
        assert_eq!(mesh.triangles(), &[[0, 0, 1], [1, 0, 0], [1, 1, 1]]);
        let lane = parse(
            3,
            &payload(
                3,
                3,
                &[[0, 0], [0, 1], [1, 1]],
                &[0, 2, 6, 9],
                &[0, 1, 0, 0, 1, 1, 2, 2, 2],
            ),
        )
        .unwrap();
        assert_eq!(
            check_oracle(mesh.vertex_count(), mesh.triangles(), &[&lane]).unwrap(),
            3
        );
    }

    #[test]
    fn report_contract_and_payload_bindings_are_required() {
        let bytes = payload(2, 1, &[[0, 0], [0, 1]], &[0, 1, 3], &[0, 0, 0]);
        let lane = parse(2, &bytes).unwrap();
        let identity = json!({
            "operation_id": "adjacency_build_edge_face_csr", "feature_id": "topology.adjacency",
            "equivalence_contract": "source-index-undirected-edge-face-incidence-build-v1",
            "exactness_class": "topology-exact", "output_residency": "cpu",
            "residency_contract": "cpu-materialized-v1",
            "output_order": "source-edge-then-source-face-id",
            "output_exact_hash_algorithm": "sha256-edge-face-incidence-csr-le-v1",
            "output_hash_algorithm": "fnv1a64-edge-face-incidence-csr-le-v1",
            "output_count": 2, "output_hash": lane.hash, "output_exact_hash": lane.exact_hash,
        });
        let left = Report {
            document: json!({}),
            identity: identity.clone(),
            role: "cpu".into(),
        };
        let sidecar = Sidecar::EdgeFaceIncidence(lane);
        let mesh = crater_bench::feature_validation_io::topology_fixture_obj(
            b"v 0 0 0\nv 1 0 0\nf 1 1 2\n",
        )
        .unwrap();
        let contract = json!({"oracle_algorithm": ORACLE});
        for field in [
            "operation_id",
            "feature_id",
            "equivalence_contract",
            "exactness_class",
            "output_residency",
            "residency_contract",
            "output_order",
            "output_exact_hash_algorithm",
            "output_hash_algorithm",
            "output_hash",
            "output_exact_hash",
            "output_count",
        ] {
            let mut wrong = identity.clone();
            wrong[field] = if field == "output_count" {
                json!(3)
            } else {
                json!("wrong")
            };
            let right = Report {
                document: json!({}),
                identity: wrong,
                role: "candidate".into(),
            };
            assert!(
                certificate(&left, &right, &sidecar, &sidecar, &mesh, &contract).is_err(),
                "{field}"
            );
        }
        assert!(
            certificate(
                &left,
                &left,
                &sidecar,
                &sidecar,
                &mesh,
                &json!({"oracle_algorithm":"wrong"})
            )
            .is_err()
        );
    }

    #[test]
    fn resident_and_materialized_identity_tuples_cannot_be_mixed() {
        let cpu = json!({
            "operation_id": "adjacency_build_edge_face_csr", "feature_id": "topology.adjacency",
            "equivalence_contract": "source-index-undirected-edge-face-incidence-build-v1",
            "exactness_class": "topology-exact", "output_residency": "cpu",
            "residency_contract": "cpu-materialized-v1",
            "output_order": "source-edge-then-source-face-id",
            "output_exact_hash_algorithm": "sha256-edge-face-incidence-csr-le-v1",
            "output_hash_algorithm": "fnv1a64-edge-face-incidence-csr-le-v1",
        });
        let mut resident = cpu.clone();
        for (field, value) in [
            ("operation_id", "adjacency_build_edge_face_csr_resident"),
            ("feature_id", "resources.gpu-mesh-assets"),
            (
                "equivalence_contract",
                "gpu-resident-source-index-undirected-edge-face-incidence-build-v1",
            ),
            ("exactness_class", "resource-semantics"),
            ("output_residency", "gpu"),
            (
                "residency_contract",
                "gpu-resident-source-edge-face-csr-u32-u64-u32-v1",
            ),
        ] {
            resident[field] = json!(value);
        }
        assert!(validate_identities(&cpu, &cpu).is_ok());
        assert!(validate_identities(&resident, &resident).is_ok());
        assert!(validate_identities(&cpu, &resident).is_err());
        assert!(validate_identities(&resident, &cpu).is_err());
        for valid in [&cpu, &resident] {
            for field in [
                "operation_id",
                "feature_id",
                "equivalence_contract",
                "exactness_class",
                "output_residency",
                "residency_contract",
                "output_order",
                "output_exact_hash_algorithm",
                "output_hash_algorithm",
            ] {
                let mut wrong = valid.clone();
                wrong[field] = json!("wrong");
                assert!(validate_identities(valid, &wrong).is_err(), "{field}");
                assert!(validate_identities(&wrong, &wrong).is_err(), "{field}");
                let mut missing = valid.clone();
                missing.as_object_mut().unwrap().remove(field);
                assert!(
                    validate_identities(valid, &missing).is_err(),
                    "missing {field}"
                );
            }
        }
    }
}
