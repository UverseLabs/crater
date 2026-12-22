//! Encoding shared with the resident report kernels. All IDs, individual
//! contributions and reported scalars have already been produced on the device.
use super::*;

pub(crate) const MAX_SOURCE_FACES: usize = 32_768;

pub(crate) fn accepts_source<const CHECK_PUBLIC: bool>(source: &Mesh) -> bool {
    let rows = build_vertex_triangles(source);
    let initial = InitialTopology::build(source, MeshSimplifyOptions::default(), &rows);
    initial.summary() == SimplifyConstraintSummary::default()
        && initial.report.unreferenced_vertices == 0
        && (!CHECK_PUBLIC || initial.report.degenerate_triangles == 0)
}
pub(crate) fn word_count(vertices: usize, faces: usize) -> usize {
    64 + 8 * vertices + 2 + 6 * faces
}

fn invalid_report() -> Error {
    Error::InvalidOutput("inconsistent resident simplification report".into())
}
pub(crate) fn decode(
    words: &[u32],
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
) -> Result<MeshSimplifyResult> {
    decode_with_limit(words, vertices, triangles, MAX_SOURCE_FACES)
}
pub(crate) fn decode_with_limit(
    words: &[u32],
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    max_source_faces: usize,
) -> Result<MeshSimplifyResult> {
    if words.len() < 64 || words[0] != 0x31525343 {
        return Err(invalid_report());
    }
    let v = words[1] as usize;
    let f = words[2] as usize;
    let nv = words[3] as usize;
    let nf = words[4] as usize;
    let accepted = words[8] as usize;
    if v > 3 * max_source_faces
        || f > max_source_faces
        || words.len() != word_count(v, f)
        || vertices.len() != nv
        || triangles.len() != nf
        || nv > v
        || nf > f
        || accepted > v
        || accepted > f / 2
    {
        return Err(invalid_report());
    }
    let fingerprint = words[60..64]
        .iter()
        .fold(0u128, |a, &b| (a << 32) | u128::from(b));
    let mesh = Mesh::from_decoded_resident_geometry(
        vertices,
        triangles,
        crate::MeshFingerprint(fingerprint),
    )?;
    let reps = 64 + v;
    let mo = reps + v;
    let members = mo + v + 1;
    let co = members + v;
    let contributions = co + v + 1;
    let sf = contributions + 3 * v;
    let os = sf + f;
    let rm = os + f;
    let double = |i: usize| f64::from_bits((u64::from(words[i]) << 32) | u64::from(words[i + 1]));
    let mut vertex_provenance = Vec::with_capacity(nv);
    for i in 0..nv {
        let range = |offset: usize| -> Result<std::ops::Range<usize>> {
            let a = words[offset + i] as usize;
            let b = words[offset + i + 1] as usize;
            if a > b || b > v {
                return Err(invalid_report());
            }
            Ok(a..b)
        };
        let group = range(mo)?;
        vertex_provenance.push(SimplifyVertexProvenance {
            output_vertex: i as u32,
            representative_source_vertex: words[reps + i],
            source_vertices: words[members + group.start..members + group.end].to_vec(),
            contributions: range(co)?
                .map(|j| {
                    let k = contributions + 3 * j;
                    SimplifyVertexContribution {
                        source_vertex: words[k],
                        weight: double(k + 1),
                    }
                })
                .collect(),
        });
    }
    let optional = |id: u32| (id != u32::MAX).then_some(id);
    let topology =
        |offset: usize, vertex_count: usize, triangle_count: usize, z: usize| TopologyReport {
            vertex_count,
            triangle_count,
            degenerate_triangles: words[offset] as usize,
            boundary_edges: words[offset + 1] as usize,
            non_manifold_edges: words[offset + 2] as usize,
            orientation_conflicts: words[offset + 3] as usize,
            unreferenced_vertices: words[offset + 4] as usize,
            signed_volume: double(z),
        };
    let stop_reason = match words[6] {
        0 => SimplifyStopReason::TargetReached,
        1 => SimplifyStopReason::NoLegalCollapse,
        _ => return Err(invalid_report()),
    };
    let report = MeshSimplifyReport {
        topology_before: topology(24, v, f, 50),
        topology_after: topology(29, nv, nf, 52),
        requested_triangle_count: words[5] as usize,
        achieved_triangle_count: nf,
        stop_reason,
        candidate_attempts: words[7] as usize,
        accepted_collapses: accepted,
        accepted_boundary_collapses: words[9] as usize,
        accepted_non_manifold_collapses: words[10] as usize,
        accepted_orientation_conflict_collapses: words[11] as usize,
        constraints: SimplifyConstraintSummary {
            boundary_vertices: words[12] as usize,
            non_manifold_vertices: words[13] as usize,
            orientation_conflict_vertices: words[14] as usize,
            material_seam_vertices: words[15] as usize,
            coincident_index_seam_vertices: words[16] as usize,
            degenerate_facet_vertices: words[17] as usize,
        },
        rejections: SimplifyRejectionSummary {
            stale_candidates: words[18] as usize,
            policy_or_link_condition: words[19] as usize,
            normal_deviation: words[20] as usize,
            triangle_area: words[21] as usize,
            duplicate_facet: words[22] as usize,
            target_overshoot: words[23] as usize,
        },
        maximum_accepted_quadric_error: double(34),
        accumulated_quadric_error: double(36),
        maximum_source_vertex_displacement: double(38),
        rms_source_vertex_displacement: double(40),
        surface_area_before: double(42),
        surface_area_after: double(44),
        signed_volume_before: double(46),
        signed_volume_after: double(48),
        source_vertex_to_output: words[64..64 + v].iter().copied().map(optional).collect(),
        vertex_provenance,
        source_triangle_to_output: words[sf..sf + f].iter().copied().map(optional).collect(),
        output_triangle_sources: words[os..os + nf].to_vec(),
        triangle_removals: words[rm..rm + 4 * (f - nf)]
            .chunks_exact(4)
            .map(|r| SimplifyTriangleRemoval {
                source_triangle: r[0],
                accepted_collapse: r[1],
                reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                    representative_edge: [r[2], r[3]],
                },
            })
            .collect(),
    };
    Ok(MeshSimplifyResult { mesh, report })
}
