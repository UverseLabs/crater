//! Independent source-edge oracle, deliberately not using production topology APIs.

use super::{AnyResult, Mesh, Report, Sha256, Sidecar, Value, base_certificate};
use super::{Digest, json, require_string, require_u64, validate_exact_output_hash};

const ORACLE: &str = "independent-undirected-edge-two-hop-v1";

pub(super) struct Neighborhoods {
    offsets: Vec<usize>,
    ids: Vec<u32>,
    exact_hash: String,
}

pub(super) fn parse(count: usize, payload: &[u8]) -> AnyResult<Neighborhoods> {
    // Check the complete shape against the available bytes before allocating.
    let offset_count = count.checked_add(1).ok_or("neighborhood count overflow")?;
    let offset_bytes = offset_count
        .checked_mul(8)
        .ok_or("neighborhood offsets overflow")?;
    if payload.len() < offset_bytes || !(payload.len() - offset_bytes).is_multiple_of(4) {
        return Err("neighborhood BCV1 payload length is invalid".into());
    }
    let id_count = (payload.len() - offset_bytes) / 4;
    let offsets = payload[..offset_bytes]
        .chunks_exact(8)
        .map(|bytes| Ok(usize::try_from(u64::from_le_bytes(bytes.try_into()?))?))
        .collect::<AnyResult<Vec<_>>>()?;
    if offsets[0] != 0
        || offsets[count] != id_count
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err("neighborhood offsets must be monotone and cover every ID".into());
    }
    let ids = payload[offset_bytes..]
        .chunks_exact(4)
        .map(|bytes| Ok(u32::from_le_bytes(bytes.try_into()?)))
        .collect::<AnyResult<Vec<_>>>()?;
    for center in 0..count {
        let row = &ids[offsets[center]..offsets[center + 1]];
        if row
            .iter()
            .any(|&id| id as usize >= count || id as usize == center)
            || row.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(format!(
                "neighborhood {center} has out-of-range, self, duplicate, or unsorted IDs"
            )
            .into());
        }
    }
    let mut digest = Sha256::new();
    digest.update(u64::try_from(count)?.to_le_bytes());
    digest.update(payload);
    Ok(Neighborhoods {
        offsets,
        ids,
        exact_hash: format!("{:x}", digest.finalize()),
    })
}

fn source_adjacency(count: usize, triangles: &[[u32; 3]]) -> AnyResult<Vec<Vec<u32>>> {
    let mut adjacency = vec![Vec::new(); count];
    for &[a, b, c] in triangles {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a as usize >= count || b as usize >= count {
                return Err("source triangle index outside vertex range".into());
            }
            if a != b {
                adjacency[a as usize].push(b);
                adjacency[b as usize].push(a);
            }
        }
    }
    for neighbors in &mut adjacency {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    Ok(adjacency)
}

fn check_oracle(adjacency: &[Vec<u32>], lanes: &[&Neighborhoods]) -> AnyResult<usize> {
    if lanes
        .iter()
        .any(|lane| lane.offsets.len() != adjacency.len() + 1)
    {
        return Err("neighborhood sidecar does not cover every source vertex".into());
    }
    let mut expected = Vec::new();
    let mut total = 0_usize;
    for (center, direct) in adjacency.iter().enumerate() {
        expected.clear();
        expected.extend_from_slice(direct);
        for &neighbor in direct {
            expected.extend_from_slice(&adjacency[neighbor as usize]);
        }
        expected.retain(|&id| id as usize != center);
        expected.sort_unstable();
        expected.dedup();
        total = total
            .checked_add(expected.len())
            .ok_or("oracle ID count overflow")?;
        for (lane_index, lane) in lanes.iter().enumerate() {
            if lane.ids[lane.offsets[center]..lane.offsets[center + 1]] != expected {
                return Err(format!(
                    "neighborhood lane {lane_index}, source vertex {center} differs from independent two-hop oracle"
                )
                .into());
            }
        }
    }
    Ok(total)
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
        return Err("unsupported vertex-neighborhood oracle".into());
    }
    for (field, expected) in [
        ("operation_id", "neighborhoods_within2"),
        ("feature_id", "neighborhood.vertex-rings-radius"),
        (
            "equivalence_contract",
            "prepared-all-vertex-within2-neighbor-ids-v1",
        ),
        ("exactness_class", "deterministic-numeric"),
        ("output_residency", "cpu"),
        ("output_order", "source-vertex-then-neighbor-id"),
        (
            "output_exact_hash_algorithm",
            "sha256-vertex-neighborhood-csr-u64-u32le-v1",
        ),
    ] {
        if require_string(&cpu.identity, field)? != expected {
            return Err(format!("unsupported neighborhood identity {field}").into());
        }
    }
    let Sidecar::VertexNeighborhoods(left) = cpu_sidecar else {
        return Err("CPU sidecar is not vertex-neighborhoods kind".into());
    };
    let Sidecar::VertexNeighborhoods(right) = candidate_sidecar else {
        return Err("candidate sidecar is not vertex-neighborhoods kind".into());
    };
    let count = mesh.vertex_count();
    for (report, lane) in [(cpu, left), (candidate, right)] {
        if require_u64(&report.identity, "output_count")? != u64::try_from(count)?
            || lane.offsets.len() != count + 1
        {
            return Err("neighborhood output_count differs from source vertex count".into());
        }
        validate_exact_output_hash(report, lane.exact_hash.clone())?;
    }
    let adjacency = source_adjacency(count, mesh.triangles())?;
    let total = check_oracle(&adjacency, &[left, right])?;
    base_certificate(
        cpu,
        candidate,
        [0, 0],
        json!({
            "mode": "vertex-neighborhood-v1",
            "oracle_algorithm": ORACLE,
            "centers_checked": count,
            "source_vertices_checked": count,
            "source_triangles_checked": mesh.triangle_count(),
            "lane_centers_checked": { (cpu.role.clone()): count, (candidate.role.clone()): count },
            "neighbor_ids_checked": { (cpu.role.clone()): left.ids.len(), (candidate.role.clone()): right.ids.len() },
            "oracle_neighbor_ids": total,
            "violation_count": 0,
            "worst_index": 0,
            "passed": true,
        }),
        None,
        Some("vertex-neighborhoods"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(offsets: &[u64], ids: &[u32]) -> Vec<u8> {
        offsets
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .chain(ids.iter().flat_map(|value| value.to_le_bytes()))
            .collect()
    }

    #[test]
    fn malformed_offsets_and_payloads_are_rejected_before_slicing() {
        for bytes in [
            payload(&[1, 1, 1], &[0]),
            payload(&[0, 2, 1], &[0]),
            payload(&[0, 0, 2], &[0]),
            payload(&[0, u64::MAX, 1], &[0]),
            payload(&[0, 0], &[]),
            vec![0; 25],
        ] {
            assert!(parse(2, &bytes).is_err());
        }
        assert!(parse(usize::MAX, &[]).is_err());
        assert!(parse(usize::MAX / 8, &[]).is_err());
    }

    #[test]
    fn invalid_neighbor_ids_are_rejected() {
        for ids in [[0, 1], [1, 1], [2, 1], [1, 3]] {
            assert!(parse(3, &payload(&[0, 2, 2, 2], &ids)).is_err());
        }
        assert!(parse(3, &payload(&[0, 2, 2, 2], &[1, 2])).is_ok());
    }

    #[test]
    fn independent_oracle_handles_degenerate_nonmanifold_duplicate_and_isolated_vertices() {
        // Triangle-edge fan at 0--1, duplicate/reversed face, self-edge, and isolated 5.
        let triangles = [[0, 1, 2], [1, 0, 3], [0, 1, 4], [2, 1, 0], [0, 0, 1]];
        let adjacency = source_adjacency(6, &triangles).unwrap();
        let correct = parse(
            6,
            &payload(
                &[0, 4, 8, 12, 16, 20, 20],
                &[1, 2, 3, 4, 0, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 4, 0, 1, 2, 3],
            ),
        )
        .unwrap();
        assert_eq!(check_oracle(&adjacency, &[&correct, &correct]).unwrap(), 20);
        assert!(source_adjacency(2, &triangles).is_err());
    }

    #[test]
    fn matching_but_wrong_lanes_and_last_center_tampering_fail() {
        // A path of length four formed from index-degenerate triangles.
        let adjacency = source_adjacency(5, &[[0, 1, 1], [1, 2, 2], [2, 3, 3], [3, 4, 4]]).unwrap();
        let correct = parse(
            5,
            &payload(
                &[0, 2, 5, 9, 12, 14],
                &[1, 2, 0, 2, 3, 0, 1, 3, 4, 1, 2, 4, 2, 3],
            ),
        )
        .unwrap();
        assert_eq!(check_oracle(&adjacency, &[&correct]).unwrap(), 14);
        let wrong = parse(
            5,
            &payload(
                &[0, 2, 5, 9, 12, 14],
                &[1, 2, 0, 2, 3, 0, 1, 3, 4, 1, 2, 4, 1, 3],
            ),
        )
        .unwrap();
        assert!(check_oracle(&adjacency, &[&wrong, &wrong]).is_err());
        assert!(check_oracle(&adjacency, &[&correct, &wrong]).is_err());
        assert_ne!(correct.exact_hash, wrong.exact_hash);
        let short = parse(4, &payload(&[0, 0, 0, 0, 0], &[])).unwrap();
        assert!(check_oracle(&adjacency, &[&short]).is_err());
    }
}
