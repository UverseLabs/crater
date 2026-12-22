//! Private full-engine candidate, child of the mutation trial.
//! Test-only admission; no production route or performance claim.
//! Original simplify.rs remains independently unchanged as reference.
use super::{
    CornerNode, EdgeBucket, EdgeClass, FaceLink, FacetBucket, MATERIAL_SEAM, MutableTopology, NIL,
    checked_slots, pair_key,
};
use crate::simplify as original;
use original::*;

fn initial_topology(mesh: &Mesh, owner: &MutableTopology) -> InitialTopology {
    let topology = &owner.topology;
    let mut report = TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        unreferenced_vertices: topology.vertices.iter().filter(|r| r.degree == 0).count(),
        ..TopologyReport::default()
    };
    let coincident_seam = coincident_vertex_seams(mesh);
    let mut first_geometric_facet = coincident_seam
        .iter()
        .any(|&seam| seam)
        .then(|| HashMap::<[[u32; 3]; 3], [u32; 3]>::with_capacity(mesh.triangle_count()));
    let mut duplicate_facet = vec![false; mesh.vertex_count()];
    let mut degenerate = vec![false; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        report.degenerate_triangles +=
            usize::from(crate::topology::triangle_is_degenerate(mesh, [a, b, c]));
        report.signed_volume += crate::topology::triangle_volume_term(mesh, a, b, c);
        let pa = dposition(mesh, a);
        let pb = dposition(mesh, b);
        let pc = dposition(mesh, c);
        if a == b || b == c || c == a || triangle_is_degenerate([pa, pb, pc]) {
            for v in distinct_indices([a, b, c]) {
                degenerate[v as usize] = true;
            }
        }
        let indices = [a, b, c];
        let bucket = topology.facet_index[&face_key(indices)];
        if topology.facets[bucket as usize].len > 1 {
            for v in distinct_indices(indices) {
                duplicate_facet[v as usize] = true;
            }
        }
        if let Some(first) = &mut first_geometric_facet {
            let key = geometric_face_key(mesh, indices);
            if let Some(previous) = first.get(&key) {
                for v in distinct_indices(*previous).chain(distinct_indices(indices)) {
                    duplicate_facet[v as usize] = true;
                }
            } else {
                first.insert(key, indices);
            }
        }
    }
    // Builder creation order is lexicographic edge key, independently tested.
    let edges = topology
        .edges
        .iter()
        .map(|e| (e.low, e.high))
        .collect::<Vec<_>>();
    let mut boundary = vec![false; mesh.vertex_count()];
    let mut non_manifold = topology.disconnected_fans(mesh.triangles());
    for (value, duplicate) in non_manifold.iter_mut().zip(duplicate_facet) {
        *value |= duplicate;
    }
    let mut orientation_conflict = vec![false; mesh.vertex_count()];
    let mut material_seam = vec![false; mesh.vertex_count()];
    for (slot, edge) in topology.edges.iter().enumerate() {
        match edge.directed_uses {
            1 => report.boundary_edges += 1,
            2 if edge.direction_balance != 0 => report.orientation_conflicts += 1,
            2 => {}
            _ => report.non_manifold_edges += 1,
        }
        let (low, high) = (edge.low as usize, edge.high as usize);
        let duplicate_index_edge = topology
            .edge_faces(slot as u32)
            .any(|face| topology.facets[topology.faces[face as usize].bucket as usize].len > 1);
        if edge.directed_uses == 1 {
            boundary[low] = true;
            boundary[high] = true;
        } else if duplicate_index_edge || edge.directed_uses > 2 {
            non_manifold[low] = true;
            non_manifold[high] = true;
        } else if edge.directed_uses == 2 && edge.direction_balance != 0 {
            orientation_conflict[low] = true;
            orientation_conflict[high] = true;
        }
        if edge.flags & MATERIAL_SEAM != 0 {
            material_seam[low] = true;
            material_seam[high] = true;
        }
    }
    // Self/repeated-index sources cannot reach this builder; wrapper falls back
    // BEFORE allocation so original public self-edge report path stays intact.
    InitialTopology {
        report,
        edges,
        boundary,
        non_manifold,
        orientation_conflict,
        material_seam,
        coincident_seam,
        degenerate,
    }
}

fn active_edge(
    low: u32,
    high: u32,
    _triangles: &[TriangleState],
    owner: &MutableTopology,
    materials: Option<&[u32]>,
) -> Option<ActiveEdge> {
    let slot = *owner.topology.edge_index.get(&pair_key(low, high))?;
    let triangles = owner
        .topology
        .edge_faces(slot)
        .map(|f| f as usize)
        .collect::<SmallVec<[usize; 2]>>();
    let class = match owner.topology.active_edge_class(slot) {
        EdgeClass::Boundary => ActiveEdgeClass::Boundary,
        EdgeClass::Interior => ActiveEdgeClass::Interior,
        EdgeClass::NonManifold => ActiveEdgeClass::NonManifold,
        EdgeClass::OrientationConflict => ActiveEdgeClass::OrientationConflict,
    };
    // CRITICAL original contract: callers passing None deliberately get no
    // material classification. General queue admission calls None; enforcing
    // cached seams there would change pushes/stale/rejection/report counts.
    let material_seam =
        materials.is_some() && owner.topology.edges[slot as usize].flags & MATERIAL_SEAM != 0;
    Some(ActiveEdge {
        triangles,
        class,
        material_seam,
    })
}

pub(super) fn simplify(mesh: &Mesh, options: MeshSimplifyOptions) -> Result<MeshSimplifyResult> {
    simplify_entry::<false>(mesh, options)
}
#[cfg(test)]
pub(super) fn simplify_checked(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
) -> Result<MeshSimplifyResult> {
    simplify_entry::<true>(mesh, options)
}
fn simplify_entry<const CHECK_TOPOLOGY: bool>(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
) -> Result<MeshSimplifyResult> {
    // Preserve original public error precedence before private admission.
    validate_public_id_capacity(mesh.vertex_count(), mesh.triangle_count())?;
    if mesh.vertex_count() == 0 {
        return Err(Error::EmptyVertices);
    }
    if mesh.triangle_count() == 0 {
        return Err(Error::EmptyTriangles);
    }
    let _ = validate_and_resolve_target(mesh, options)?;
    let unsupported = checked_slots(mesh.vertex_count(), mesh.triangle_count()).is_err()
        || mesh
            .triangles()
            .iter()
            .any(|&[a, b, c]| a == b || b == c || c == a);
    if unsupported {
        return original::simplify_mesh_impl::<true, true>(mesh, options);
    }
    simplify_admitted::<true, true, CHECK_TOPOLOGY>(mesh, options)
}

fn simplify_admitted<
    const INCREMENTAL_REFRESH: bool,
    const FAST_EDGE_CHECK: bool,
    const CHECK_TOPOLOGY: bool,
>(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
) -> Result<MeshSimplifyResult> {
    validate_public_id_capacity(mesh.vertex_count(), mesh.triangle_count())?;
    if mesh.vertex_count() == 0 {
        return Err(Error::EmptyVertices);
    }
    if mesh.triangle_count() == 0 {
        return Err(Error::EmptyTriangles);
    }
    let target = validate_and_resolve_target(mesh, options)?;
    // The initial fan check and the collapse loop use the same ordered source
    // incidence. Build it once; only the loop mutates it after initialization.
    let mut topology = MutableTopology::build(
        mesh.vertex_count(),
        mesh.triangles(),
        mesh.triangle_materials(),
    )
    .expect("private admission prechecked immutable valid Mesh source");
    let initial = initial_topology(mesh, &topology);
    let topology_before = initial.report.clone();

    if options.non_manifold == SimplifyNonManifoldPolicy::Reject
        && initial.non_manifold.iter().any(|&value| value)
    {
        return Err(invalid(
            "input contains a non-manifold edge, disconnected vertex fan, or duplicate facet",
        ));
    }
    if options.orientation_conflicts == SimplifyOrientationConflictPolicy::Reject
        && initial.orientation_conflict.iter().any(|&value| value)
    {
        return Err(invalid("input contains a directed orientation conflict"));
    }

    let mut vertices = make_vertices(mesh);
    let mut channels = ChannelState::source(mesh);
    let mut cluster_parents = (0..mesh.vertex_count()).collect::<Vec<_>>();
    let mut provenance_blends = Vec::new();
    let mut triangles = mesh
        .triangles()
        .iter()
        .enumerate()
        .map(|(source, &indices)| {
            Ok(TriangleState {
                indices,
                active: true,
                source: checked_public_id(source, "source triangle")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    accumulate_source_quadrics(mesh, &mut vertices);
    #[cfg(test)]
    if CHECK_TOPOLOGY {
        super::verify_active(&topology, &triangles, mesh.triangle_materials());
    }
    let constraints = initial.summary();
    // Collapsing an interior edge whose vertex link is exactly its two
    // opposite vertices preserves a closed oriented two-manifold. The
    // duplicate-face check below rules out the other local topology change.
    // On this input class, no boundary/non-manifold/conflict locus can arise,
    // so the repeated one-ring edge classification is unnecessary.
    let mut regular_closed = constraints.boundary_vertices == 0
        && constraints.non_manifold_vertices == 0
        && constraints.orientation_conflict_vertices == 0
        && constraints.degenerate_facet_vertices == 0;
    let mut live_loci = LiveConstraintLoci::from_initial(&initial);
    let locked = initial.locked(options);
    let mut heap = CandidateQueue::new();
    for &(low, high) in &initial.edges {
        if FAST_EDGE_CHECK && regular_closed && constraints.material_seam_vertices == 0 {
            push_candidate_regular::<true>(
                &mut heap, low, high, &vertices, &triangles, &topology, &locked, options,
            );
        } else {
            push_candidate(
                &mut heap, low, high, &vertices, &triangles, &topology, &locked, options,
            );
        }
    }
    drop(initial);
    #[cfg(test)]
    queue_census::snapshot(&heap, &vertices);

    let mut active_triangle_count = mesh.triangle_count();
    let mut rejections = SimplifyRejectionSummary::default();
    let mut attempts = 0_usize;
    let mut accepted = 0_usize;
    let mut accepted_boundary = 0_usize;
    let mut accepted_non_manifold = 0_usize;
    let mut accepted_conflict = 0_usize;
    let mut maximum_error = 0.0_f64;
    let mut accumulated_error = 0.0_f64;
    let mut removals = Vec::new();
    let mut hit_error_limit = false;
    let mut rejected_edges = HashSet::<(u32, u32)>::new();

    while active_triangle_count > target {
        let Some(candidate) = heap.pop() else {
            break;
        };
        if !candidate.is_current(&vertices) {
            rejections.stale_candidates += 1;
            continue;
        }
        let track_rejections =
            INCREMENTAL_REFRESH && regular_closed && constraints.material_seam_vertices == 0;
        let candidate_edge = (candidate.low, candidate.high);
        if track_rejections {
            rejected_edges.remove(&candidate_edge);
        }
        #[cfg(not(feature = "experimental-simplify-midpoint"))]
        if let Some(limit) = options.maximum_quadric_error
            && candidate.cost > limit
        {
            hit_error_limit = true;
            break;
        }
        let Some(candidate) = candidate.resolve(&vertices, options.placement) else {
            rejections.triangle_area += 1;
            if track_rejections {
                rejected_edges.insert(candidate_edge);
            }
            continue;
        };
        if let Some(limit) = options.maximum_quadric_error
            && candidate.cost > limit
        {
            hit_error_limit = true;
            continue;
        }
        attempts += 1;
        let plan = match validate_collapse(
            &candidate,
            target,
            active_triangle_count,
            &vertices,
            &triangles,
            &topology,
            &locked,
            &live_loci,
            regular_closed,
            mesh.triangle_materials(),
            options,
        ) {
            Ok(plan) => plan,
            Err(reason) => {
                reason.record(&mut rejections);
                if track_rejections {
                    rejected_edges.insert(candidate_edge);
                }
                continue;
            }
        };

        regular_closed &=
            !plan.loci.boundary && !plan.loci.non_manifold && !plan.loci.orientation_conflict;

        accepted += 1;
        if plan.loci.boundary {
            accepted_boundary += 1;
        }
        if plan.loci.non_manifold {
            accepted_non_manifold += 1;
        }
        if plan.loci.orientation_conflict {
            accepted_conflict += 1;
        }
        maximum_error = maximum_error.max(candidate.cost);
        accumulated_error += candidate.cost;
        active_triangle_count -= plan.removed.len();
        let accepted_collapse = checked_public_id(accepted, "accepted collapse")?;
        let fast_refresh =
            INCREMENTAL_REFRESH && regular_closed && constraints.material_seam_vertices == 0;
        let touched = apply_collapse::<CHECK_TOPOLOGY>(
            candidate,
            plan,
            accepted_collapse,
            &mut vertices,
            &mut triangles,
            &mut topology,
            &mut removals,
            &mut channels,
            &mut cluster_parents,
            &mut provenance_blends,
            &mut live_loci,
            mesh.vertex_count(),
            options,
            fast_refresh,
            &rejected_edges,
            mesh.triangle_materials(),
        );
        for (low, high) in touched {
            if fast_refresh {
                rejected_edges.remove(&(low, high));
            }
            if FAST_EDGE_CHECK && fast_refresh {
                push_candidate_regular::<false>(
                    &mut heap, low, high, &vertices, &triangles, &topology, &locked, options,
                );
            } else {
                push_candidate(
                    &mut heap, low, high, &vertices, &triangles, &topology, &locked, options,
                );
            }
        }
        #[cfg(test)]
        queue_census::snapshot(&heap, &vertices);
    }

    #[cfg(test)]
    queue_census::snapshot(&heap, &vertices);
    let stop_reason = if active_triangle_count <= target {
        SimplifyStopReason::TargetReached
    } else if hit_error_limit {
        SimplifyStopReason::MaximumQuadricError
    } else {
        SimplifyStopReason::NoLegalCollapse
    };
    let output = build_output(
        mesh,
        vertices,
        triangles,
        channels,
        cluster_parents,
        provenance_blends,
        options,
        removals,
    )?;
    let emitted_triangle_count = output.mesh.triangle_count();
    if emitted_triangle_count != active_triangle_count {
        return Err(Error::InvalidOutput(format!(
            "mesh simplification tracked {active_triangle_count} active triangles but emitted {emitted_triangle_count}"
        )));
    }
    let topology_after = output.mesh.topology_report();
    let (max_displacement, rms_displacement) = source_displacement(mesh, &output);
    let (area_before, volume_before) = geometric_integrals(mesh);
    let (area_after, volume_after) = geometric_integrals(&output.mesh);
    Ok(MeshSimplifyResult {
        mesh: output.mesh,
        report: MeshSimplifyReport {
            topology_before,
            topology_after,
            requested_triangle_count: target,
            achieved_triangle_count: emitted_triangle_count,
            stop_reason,
            candidate_attempts: attempts,
            accepted_collapses: accepted,
            accepted_boundary_collapses: accepted_boundary,
            accepted_non_manifold_collapses: accepted_non_manifold,
            accepted_orientation_conflict_collapses: accepted_conflict,
            constraints,
            rejections,
            maximum_accepted_quadric_error: maximum_error,
            accumulated_quadric_error: accumulated_error,
            maximum_source_vertex_displacement: max_displacement,
            rms_source_vertex_displacement: rms_displacement,
            surface_area_before: area_before,
            surface_area_after: area_after,
            signed_volume_before: volume_before,
            signed_volume_after: volume_after,
            source_vertex_to_output: output.source_vertex_to_output,
            vertex_provenance: output.vertex_provenance,
            source_triangle_to_output: output.source_triangle_to_output,
            output_triangle_sources: output.output_triangle_sources,
            triangle_removals: output.removals,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn push_candidate(
    heap: &mut CandidateQueue,
    first: u32,
    second: u32,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    topology: &MutableTopology,
    locked: &[bool],
    options: MeshSimplifyOptions,
) {
    let (low, high) = sorted_edge(first, second);
    if low == high
        || !vertices[low as usize].active
        || !vertices[high as usize].active
        || locked[low as usize]
        || locked[high as usize]
    {
        return;
    }
    let Some(edge) = active_edge(low, high, triangles, topology, None) else {
        return;
    };
    if !edge_policy_allows(&edge, options) {
        return;
    }
    let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
    let start = vertices[low as usize].position;
    let end = vertices[high as usize].position;
    let Some(cost) = queue_priority(quadric, start, end, options.placement) else {
        return;
    };
    #[cfg(test)]
    let previous_capacity = heap.capacity();
    heap.push(Candidate {
        low,
        high,
        low_version: vertices[low as usize].version,
        high_version: vertices[high as usize].version,
        cost,
        edge_length_squared: (end - start).length_squared(),
    });
    #[cfg(test)]
    queue_census::push(heap, previous_capacity);
}

#[allow(clippy::too_many_arguments)]
fn push_candidate_regular<const KNOWN_EDGE: bool>(
    heap: &mut CandidateQueue,
    first: u32,
    second: u32,
    vertices: &[VertexState],
    _triangles: &[TriangleState],
    topology: &MutableTopology,
    locked: &[bool],
    options: MeshSimplifyOptions,
) {
    let (low, high) = sorted_edge(first, second);
    if low == high
        || !vertices[low as usize].active
        || !vertices[high as usize].active
        || locked[low as usize]
        || locked[high as usize]
    {
        return;
    }
    if !KNOWN_EDGE
        && !topology
            .topology
            .edge_index
            .contains_key(&pair_key(low, high))
    {
        return;
    }
    let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
    let start = vertices[low as usize].position;
    let end = vertices[high as usize].position;
    let Some(cost) = queue_priority(quadric, start, end, options.placement) else {
        return;
    };
    #[cfg(test)]
    let previous_capacity = heap.capacity();
    heap.push(Candidate {
        low,
        high,
        low_version: vertices[low as usize].version,
        high_version: vertices[high as usize].version,
        cost,
        edge_length_squared: (end - start).length_squared(),
    });
    #[cfg(test)]
    queue_census::push(heap, previous_capacity);
}

#[allow(clippy::too_many_arguments)]
fn validate_collapse(
    candidate: &ResolvedCandidate,
    target: usize,
    active_triangle_count: usize,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    topology: &MutableTopology,
    locked: &[bool],
    live_loci: &LiveConstraintLoci,
    regular_closed: bool,
    materials: Option<&[u32]>,
    options: MeshSimplifyOptions,
) -> std::result::Result<CollapsePlan, CollapseRejection> {
    if !candidate.position.is_finite()
        || round_to_mesh_position(candidate.position) != Some(candidate.position)
    {
        return Err(CollapseRejection::Area);
    }
    if locked[candidate.low as usize] || locked[candidate.high as usize] {
        return Err(CollapseRejection::Policy);
    }
    let edge = active_edge(
        candidate.low,
        candidate.high,
        triangles,
        topology,
        materials,
    )
    .ok_or(CollapseRejection::Policy)?;
    if !edge_policy_allows(&edge, options) {
        return Err(CollapseRejection::Policy);
    }
    let loci = if regular_closed && edge.class == ActiveEdgeClass::Interior {
        live_loci.endpoints(candidate.low, candidate.high)
    } else {
        live_loci
            .endpoints(candidate.low, candidate.high)
            .union(active_vertex_loci(candidate.low, triangles, topology))
            .union(active_vertex_loci(candidate.high, triangles, topology))
    }
    .with_edge_class(edge.class);
    if edge.class != ActiveEdgeClass::Boundary && loci.boundary {
        // BoundaryPolicy::Allow authorizes simplification along the boundary
        // curve. It does not authorize collapsing an interior chord between
        // boundary vertices, which can pinch or delete a disk region.
        return Err(CollapseRejection::Policy);
    }
    if loci.non_manifold && options.non_manifold != SimplifyNonManifoldPolicy::Allow {
        return Err(CollapseRejection::Policy);
    }
    if loci.orientation_conflict
        && options.orientation_conflicts != SimplifyOrientationConflictPolicy::Allow
    {
        return Err(CollapseRejection::Policy);
    }
    if edge.class != ActiveEdgeClass::NonManifold
        && !link_condition(candidate.low, candidate.high, &edge, triangles, topology)
    {
        return Err(CollapseRejection::Policy);
    }
    if active_triangle_count.saturating_sub(edge.triangles.len()) < target {
        return Err(CollapseRejection::TargetOvershoot);
    }

    let mut affected = SmallVec::<[usize; 32]>::new();
    affected.extend(
        topology
            .topology
            .vertex_faces(candidate.low)
            .map(|id| id as usize),
    );
    affected.extend(
        topology
            .topology
            .vertex_faces(candidate.high)
            .map(|id| id as usize),
    );
    affected.sort_unstable();
    affected.dedup();
    affected.retain(|index| triangles[*index].active);
    let removed: SmallVec<[usize; 2]> = edge.triangles.iter().copied().collect();
    let minimum_normal_dot = options.maximum_normal_deviation_radians.cos();
    let mut remapped = SmallVec::new();
    // The affected one-ring is usually small. Keep duplicate-face detection
    // inline instead of allocating a hash table for every attempted collapse.
    let mut mapped_faces = SmallVec::<[[u32; 3]; 16]>::new();

    for &triangle_index in &affected {
        let old = triangles[triangle_index].indices;
        if removed.contains(&triangle_index) {
            continue;
        }
        let mut new = old;
        for vertex in &mut new {
            if *vertex == candidate.high {
                *vertex = candidate.low;
            }
        }
        let old_points = old.map(|index| vertices[index as usize].position);
        let new_points = new.map(|index| {
            if index == candidate.low {
                candidate.position
            } else {
                vertices[index as usize].position
            }
        });
        let old_cross = (old_points[1] - old_points[0]).cross(old_points[2] - old_points[0]);
        let new_cross = (new_points[1] - new_points[0]).cross(new_points[2] - new_points[0]);
        let new_area = new_cross.length() * 0.5;
        if new_area <= options.minimum_triangle_area
            || !new_area.is_finite()
            || triangle_is_degenerate(new_points)
        {
            return Err(CollapseRejection::Area);
        }
        // A regular closed input starts without degenerate facets, and each
        // accepted replacement below is checked before it becomes live.
        // Rechecking the old facet on every candidate repeats that work.
        if (!regular_closed && triangle_is_degenerate(old_points))
            || old_cross.normalize().dot(new_cross.normalize()) < minimum_normal_dot
        {
            return Err(CollapseRejection::Normal);
        }
        let key = face_key(new);
        if mapped_faces.contains(&key) {
            return Err(CollapseRejection::Duplicate);
        }
        mapped_faces.push(key);
        if new != old {
            if topology
                .topology
                .facet_index
                .get(&key)
                .is_some_and(|&slot| {
                    topology
                        .topology
                        .facet_faces(slot)
                        .any(|index| affected.binary_search(&(index as usize)).is_err())
                })
            {
                return Err(CollapseRejection::Duplicate);
            }
            remapped.push((triangle_index, new));
        }
    }
    let mut touched_vertices = SmallVec::<[u32; 16]>::new();
    for &triangle_index in &affected {
        touched_vertices.extend(distinct_indices(triangles[triangle_index].indices));
    }
    touched_vertices.sort_unstable();
    touched_vertices.dedup();
    Ok(CollapsePlan {
        loci,
        removed,
        remapped,
        touched_vertices,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_collapse<const CHECK_TOPOLOGY: bool>(
    candidate: ResolvedCandidate,
    plan: CollapsePlan,
    accepted_collapse: u32,
    vertices: &mut [VertexState],
    triangles: &mut [TriangleState],
    topology: &mut MutableTopology,
    removals: &mut Vec<SimplifyTriangleRemoval>,
    channels: &mut ChannelState,
    cluster_parents: &mut [usize],
    provenance_blends: &mut Vec<ProvenanceBlend>,
    live_loci: &mut LiveConstraintLoci,
    source_vertex_count: usize,
    options: MeshSimplifyOptions,
    fast_refresh: bool,
    rejected_edges: &HashSet<(u32, u32)>,
    materials: Option<&[u32]>,
) -> BTreeSet<(u32, u32)> {
    #[cfg(test)]
    if CHECK_TOPOLOGY {
        super::verify_active(topology, triangles, materials);
    }
    topology.commit_trusted(&plan, triangles, materials);
    let affected_loci = plan.loci;
    let changed = plan
        .remapped
        .iter()
        .map(|&(index, new)| (index, triangles[index].indices, new))
        .collect::<Vec<_>>();
    for &triangle_index in &plan.removed {
        triangles[triangle_index].active = false;
        removals.push(SimplifyTriangleRemoval {
            source_triangle: triangles[triangle_index].source,
            accepted_collapse,
            reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                representative_edge: [candidate.low, candidate.high],
            },
        });
    }
    for &(triangle_index, _old, new) in &changed {
        triangles[triangle_index].indices = new;
    }

    let high_quadric = vertices[candidate.high as usize].quadric;
    let high_provenance = vertices[candidate.high as usize].provenance_node;
    vertices[candidate.high as usize].active = false;
    vertices[candidate.high as usize].version =
        vertices[candidate.high as usize].version.wrapping_add(1);
    vertices[candidate.low as usize].position = candidate.position;
    vertices[candidate.low as usize].quadric =
        vertices[candidate.low as usize].quadric + high_quadric;
    if options.attributes == SimplifyAttributePolicy::Interpolate {
        channels.blend(
            candidate.low as usize,
            candidate.high as usize,
            candidate.edge_parameter,
        );
        let blend_index = provenance_blends.len();
        provenance_blends.push(ProvenanceBlend {
            left: vertices[candidate.low as usize].provenance_node,
            right: high_provenance,
            right_weight: candidate.edge_parameter,
        });
        vertices[candidate.low as usize].provenance_node = source_vertex_count + blend_index;
    }
    cluster_parents[candidate.high as usize] = candidate.low as usize;
    live_loci.merge(candidate.low, candidate.high, affected_loci);

    if fast_refresh {
        // Only this endpoint changed position and quadric. Edges between
        // other live vertices keep their heap score and, on a regular closed
        // material-uniform surface, their allowed edge class. A previously
        // rejected edge can become legal when a nearby facet changes, so
        // retry those whose endpoint one-ring was touched as well.
        vertices[candidate.low as usize].version =
            vertices[candidate.low as usize].version.wrapping_add(1);
    } else {
        for &vertex in &plan.touched_vertices {
            let state = &mut vertices[vertex as usize];
            if state.active {
                state.version = state.version.wrapping_add(1);
            }
        }
    }
    let mut edges = BTreeSet::new();
    if fast_refresh {
        for triangle in topology
            .topology
            .vertex_faces(candidate.low)
            .map(|id| id as usize)
        {
            if triangles[triangle].active {
                for (from, to) in directed_edges(triangles[triangle].indices) {
                    if from == candidate.low || to == candidate.low {
                        edges.insert(sorted_edge(from, to));
                    }
                }
            }
        }
        for &edge in rejected_edges {
            if plan.touched_vertices.binary_search(&edge.0).is_ok()
                || plan.touched_vertices.binary_search(&edge.1).is_ok()
            {
                edges.insert(edge);
            }
        }
    } else {
        for vertex in plan.touched_vertices {
            if !vertices[vertex as usize].active {
                continue;
            }
            for triangle in topology.topology.vertex_faces(vertex).map(|id| id as usize) {
                if !triangles[triangle].active {
                    continue;
                }
                for (from, to) in directed_edges(triangles[triangle].indices) {
                    if from != to {
                        edges.insert(sorted_edge(from, to));
                    }
                }
            }
        }
    }
    #[cfg(test)]
    if CHECK_TOPOLOGY {
        super::verify_active(topology, triangles, materials);
    }
    edges
}

fn active_neighbors(
    vertex: u32,
    triangles: &[TriangleState],
    topology: &MutableTopology,
) -> SmallVec<[u32; 24]> {
    let mut result = SmallVec::<[u32; 24]>::new();
    for triangle in topology.topology.vertex_faces(vertex).map(|id| id as usize) {
        if triangles[triangle].active {
            result.extend(distinct_indices(triangles[triangle].indices));
        }
    }
    result.sort_unstable();
    result.dedup();
    if let Ok(index) = result.binary_search(&vertex) {
        result.remove(index);
    }
    result
}

fn active_vertex_loci(
    vertex: u32,
    triangles: &[TriangleState],
    topology: &MutableTopology,
) -> ConstraintLoci {
    active_neighbors(vertex, triangles, topology)
        .into_iter()
        .filter_map(|neighbor| {
            active_edge(vertex, neighbor, triangles, topology, None).map(|edge| edge.class)
        })
        .fold(ConstraintLoci::default(), ConstraintLoci::with_edge_class)
}

fn link_condition(
    low: u32,
    high: u32,
    edge: &ActiveEdge,
    triangles: &[TriangleState],
    topology: &MutableTopology,
) -> bool {
    let low_neighbors = active_neighbors(low, triangles, topology);
    let high_neighbors = active_neighbors(high, triangles, topology);
    let mut common = SmallVec::<[u32; 2]>::new();
    let (mut left, mut right) = (0, 0);
    while left < low_neighbors.len() && right < high_neighbors.len() {
        match low_neighbors[left].cmp(&high_neighbors[right]) {
            Ordering::Less => left += 1,
            Ordering::Greater => right += 1,
            Ordering::Equal => {
                common.push(low_neighbors[left]);
                left += 1;
                right += 1;
            }
        }
    }
    let mut opposite = SmallVec::<[u32; 2]>::new();
    for &triangle_index in &edge.triangles {
        let mut vertices = distinct_indices(triangles[triangle_index].indices)
            .filter(|&vertex| vertex != low && vertex != high);
        let Some(vertex) = vertices.next() else {
            return false;
        };
        if vertices.next().is_some() {
            return false;
        }
        opposite.push(vertex);
    }
    opposite.sort_unstable();
    common == opposite
}

impl MutableTopology {
    fn commit_trusted(
        &mut self,
        plan: &CollapsePlan,
        triangles: &[TriangleState],
        materials: Option<&[u32]>,
    ) {
        // Keys, not recyclable slot IDs: an emptied old slot can become an
        // unrelated new edge during this transaction. Source material IDs are
        // immutable, so only changed memberships can affect their seam cache.
        let mut touched = smallvec::SmallVec::<[u64; 64]>::new();
        for id in plan
            .removed
            .iter()
            .copied()
            .chain(plan.remapped.iter().map(|p| p.0))
        {
            let f = triangles[id].indices;
            touched.extend([
                pair_key(f[0], f[1]),
                pair_key(f[1], f[2]),
                pair_key(f[2], f[0]),
            ]);
        }
        for &(_, f) in &plan.remapped {
            touched.extend([
                pair_key(f[0], f[1]),
                pair_key(f[1], f[2]),
                pair_key(f[2], f[0]),
            ]);
        }
        touched.sort_unstable();
        touched.dedup();
        for &id in &plan.removed {
            self.engine_detach_face(id as u32, triangles[id].indices);
        }
        for &(id, _) in &plan.remapped {
            self.engine_detach_face(id as u32, triangles[id].indices);
        }
        for &(id, new) in &plan.remapped {
            self.engine_attach_face(id as u32, new);
        }
        for key in touched {
            let Some(&slot) = self.topology.edge_index.get(&key) else {
                continue;
            };
            let seam = if let Some(m) = materials {
                let mut first = None;
                self.topology.edge_faces(slot).any(|face| {
                    let value = m[triangles[face as usize].source as usize];
                    match first {
                        Some(old) => old != value,
                        None => {
                            first = Some(value);
                            false
                        }
                    }
                })
            } else {
                false
            };
            self.topology.edges[slot as usize].flags = if seam { MATERIAL_SEAM } else { 0 };
        }
    }

    fn engine_detach_face(&mut self, face: u32, old: [u32; 3]) {
        for (c, &vertex) in old.iter().enumerate() {
            let node = 3 * face + c as u32;
            let n = self.topology.corners[node as usize];
            let row = &mut self.topology.vertices[vertex as usize];
            if n.vertex_prev == NIL {
                assert_eq!(row.head, node);
                row.head = n.vertex_next;
            } else {
                self.topology.corners[n.vertex_prev as usize].vertex_next = n.vertex_next;
            }
            if n.vertex_next == NIL {
                assert_eq!(row.tail, node);
                row.tail = n.vertex_prev;
            } else {
                self.topology.corners[n.vertex_next as usize].vertex_prev = n.vertex_prev;
            }
            row.degree -= 1;
            let slot = n.edge_slot;
            let e = &mut self.topology.edges[slot as usize];
            if n.edge_prev == NIL {
                assert_eq!(e.head, node);
                e.head = n.edge_next;
            } else {
                self.topology.corners[n.edge_prev as usize].edge_next = n.edge_next;
            }
            if n.edge_next == NIL {
                assert_eq!(e.tail, node);
                e.tail = n.edge_prev;
            } else {
                self.topology.corners[n.edge_next as usize].edge_prev = n.edge_prev;
            }
            // Distinct-index admitted faces have exactly one use of each edge.
            e.directed_uses -= 1;
            e.distinct_faces -= 1;
            e.direction_balance -= if old[c] < old[(c + 1) % 3] { 1 } else { -1 };
            if e.directed_uses == 0 {
                assert_eq!(
                    self.topology.edge_index.remove(&pair_key(e.low, e.high)),
                    Some(slot)
                );
                *e = EdgeBucket {
                    low: NIL,
                    high: NIL,
                    head: NIL,
                    tail: NIL,
                    directed_uses: 0,
                    distinct_faces: 0,
                    direction_balance: 0,
                    flags: 0,
                    reserved: 0,
                };
                self.free_edges.push(slot);
            }
            self.topology.corners[node as usize] = CornerNode {
                vertex_prev: NIL,
                vertex_next: NIL,
                edge_prev: NIL,
                edge_next: NIL,
                edge_slot: NIL,
                flags: 0,
            };
        }
        let f = self.topology.faces[face as usize];
        let b = &mut self.topology.facets[f.bucket as usize];
        if f.prev == NIL {
            assert_eq!(b.head, face);
            b.head = f.next;
        } else {
            self.topology.faces[f.prev as usize].next = f.next;
        }
        if f.next == NIL {
            assert_eq!(b.tail, face);
            b.tail = f.prev;
        } else {
            self.topology.faces[f.next as usize].prev = f.prev;
        }
        b.len -= 1;
        if b.len == 0 {
            assert_eq!(self.topology.facet_index.remove(&b.key), Some(f.bucket));
            *b = FacetBucket {
                key: [NIL; 3],
                head: NIL,
                tail: NIL,
                len: 0,
            };
            self.free_facets.push(f.bucket);
        }
        self.topology.faces[face as usize] = FaceLink {
            bucket: NIL,
            prev: NIL,
            next: NIL,
        };
    }

    fn engine_edge_slot(&mut self, a: u32, b: u32) -> u32 {
        let key = pair_key(a, b);
        if let Some(&slot) = self.topology.edge_index.get(&key) {
            return slot;
        }
        let blank = EdgeBucket {
            low: a.min(b),
            high: a.max(b),
            head: NIL,
            tail: NIL,
            directed_uses: 0,
            distinct_faces: 0,
            direction_balance: 0,
            flags: 0,
            reserved: 0,
        };
        let slot = if let Some(slot) = self.free_edges.pop() {
            self.topology.edges[slot as usize] = blank;
            slot
        } else {
            assert!(self.topology.edges.len() < self.topology.corners.len());
            let slot = self.topology.edges.len() as u32;
            self.topology.edges.push(blank);
            slot
        };
        assert!(self.topology.edge_index.insert(key, slot).is_none());
        slot
    }

    fn engine_facet_slot(&mut self, key: [u32; 3]) -> u32 {
        if let Some(&slot) = self.topology.facet_index.get(&key) {
            return slot;
        }
        let blank = FacetBucket {
            key,
            head: NIL,
            tail: NIL,
            len: 0,
        };
        let slot = if let Some(slot) = self.free_facets.pop() {
            self.topology.facets[slot as usize] = blank;
            slot
        } else {
            assert!(self.topology.facets.len() < self.topology.faces.len());
            let slot = self.topology.facets.len() as u32;
            self.topology.facets.push(blank);
            slot
        };
        assert!(self.topology.facet_index.insert(key, slot).is_none());
        slot
    }

    fn engine_attach_face(&mut self, face: u32, new: [u32; 3]) {
        for (c, &vertex) in new.iter().enumerate() {
            let node = 3 * face + c as u32;
            let mut next = self.topology.vertices[vertex as usize].head;
            let mut prev = NIL;
            while next != NIL && next / 3 < face {
                prev = next;
                next = self.topology.corners[next as usize].vertex_next;
            }
            assert!(next == NIL || next / 3 != face);
            self.topology.corners[node as usize].vertex_prev = prev;
            self.topology.corners[node as usize].vertex_next = next;
            if prev == NIL {
                self.topology.vertices[vertex as usize].head = node;
            } else {
                self.topology.corners[prev as usize].vertex_next = node;
            }
            if next == NIL {
                self.topology.vertices[vertex as usize].tail = node;
            } else {
                self.topology.corners[next as usize].vertex_prev = node;
            }
            self.topology.vertices[vertex as usize].degree += 1;
            let slot = self.engine_edge_slot(new[c], new[(c + 1) % 3]);
            let mut next = self.topology.edges[slot as usize].head;
            let mut prev = NIL;
            while next != NIL && next < node {
                prev = next;
                next = self.topology.corners[next as usize].edge_next;
            }
            assert_ne!(next, node);
            self.topology.corners[node as usize].edge_slot = slot;
            self.topology.corners[node as usize].edge_prev = prev;
            self.topology.corners[node as usize].edge_next = next;
            if prev == NIL {
                self.topology.edges[slot as usize].head = node;
            } else {
                self.topology.corners[prev as usize].edge_next = node;
            }
            if next == NIL {
                self.topology.edges[slot as usize].tail = node;
            } else {
                self.topology.corners[next as usize].edge_prev = node;
            }
            let e = &mut self.topology.edges[slot as usize];
            e.directed_uses += 1;
            e.distinct_faces += 1;
            e.direction_balance += if new[c] < new[(c + 1) % 3] { 1 } else { -1 };
        }
        let slot = self.engine_facet_slot(face_key(new));
        let mut next = self.topology.facets[slot as usize].head;
        let mut prev = NIL;
        while next != NIL && next < face {
            prev = next;
            next = self.topology.faces[next as usize].next;
        }
        assert_ne!(next, face);
        self.topology.faces[face as usize] = FaceLink {
            bucket: slot,
            prev,
            next,
        };
        if prev == NIL {
            self.topology.facets[slot as usize].head = face;
        } else {
            self.topology.faces[prev as usize].next = face;
        }
        if next == NIL {
            self.topology.facets[slot as usize].tail = face;
        } else {
            self.topology.faces[next as usize].prev = face;
        }
        self.topology.facets[slot as usize].len += 1;
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;
    #[test]
    fn invalid_requests_keep_original_error_precedence() {
        for source in [Mesh::empty_internal(), crate::primitives::cube(2.).unwrap()] {
            for options in [
                MeshSimplifyOptions::default(),
                MeshSimplifyOptions::triangle_count(0),
                MeshSimplifyOptions::triangle_ratio(f32::NAN),
                MeshSimplifyOptions {
                    maximum_quadric_error: Some(-1.),
                    ..MeshSimplifyOptions::triangle_count(0)
                },
                MeshSimplifyOptions {
                    maximum_quadric_error: Some(f64::NAN),
                    ..MeshSimplifyOptions::default()
                },
                MeshSimplifyOptions {
                    maximum_normal_deviation_radians: f64::NAN,
                    ..MeshSimplifyOptions::default()
                },
                MeshSimplifyOptions {
                    minimum_triangle_area: -1.,
                    ..MeshSimplifyOptions::default()
                },
            ] {
                let expected = original::simplify_mesh_impl::<true, true>(&source, options);
                for checked in [false, true] {
                    let actual = if checked {
                        simplify_checked(&source, options)
                    } else {
                        simplify(&source, options)
                    };
                    match (&expected, actual) {
                        (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
                        (Ok(a), Ok(b)) => {
                            assert_eq!(a.mesh, b.mesh);
                            assert_eq!(a.report, b.report);
                            compare_report_float_bits(&a.report, &b.report);
                        }
                        _ => panic!("candidate changed public error precedence"),
                    }
                }
            }
        }
    }
    fn compare_report_float_bits(a: &MeshSimplifyReport, b: &MeshSimplifyReport) {
        let bits = |r: &MeshSimplifyReport| {
            [
                r.maximum_accepted_quadric_error,
                r.accumulated_quadric_error,
                r.maximum_source_vertex_displacement,
                r.rms_source_vertex_displacement,
                r.surface_area_before,
                r.surface_area_after,
                r.signed_volume_before,
                r.signed_volume_after,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(bits(a), bits(b));
    }
    #[test]
    fn initial_flags_and_source_report_preserve_original_geometry_and_fan_contract() {
        let geometric_alias = Mesh::new(
            vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [-0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [9., 9., 9.],
            ],
            vec![[0, 1, 2], [3, 5, 4]],
        )
        .unwrap();
        for mesh in [
            crate::primitives::cube(2.).unwrap(),
            crate::primitives::deformed_sphere(1., 24, 12).unwrap(),
            crate::primitives::sheet(2.).unwrap(),
            geometric_alias,
        ] {
            let owner = MutableTopology::build(
                mesh.vertex_count(),
                mesh.triangles(),
                mesh.triangle_materials(),
            )
            .unwrap();
            let actual = initial_topology(&mesh, &owner);
            // Original independent builders are permitted in tests ONLY.
            let incidence = original::build_vertex_triangles(&mesh);
            let expected =
                InitialTopology::build(&mesh, MeshSimplifyOptions::default(), &incidence);
            assert_eq!(actual.report, expected.report);
            assert_eq!(
                actual.report.signed_volume.to_bits(),
                expected.report.signed_volume.to_bits()
            );
            assert_eq!(actual.edges, expected.edges);
            assert_eq!(actual.boundary, expected.boundary);
            assert_eq!(actual.non_manifold, expected.non_manifold);
            assert_eq!(actual.orientation_conflict, expected.orientation_conflict);
            assert_eq!(actual.material_seam, expected.material_seam);
            assert_eq!(actual.coincident_seam, expected.coincident_seam);
            assert_eq!(actual.degenerate, expected.degenerate);
        }
    }
    #[test]
    fn whole_candidate_matches_original_and_trusted_commits_reconstruct() {
        for mesh in [
            crate::primitives::cube(2.).unwrap(),
            crate::primitives::deformed_sphere(1., 24, 12).unwrap(),
            crate::primitives::sheet(2.).unwrap(),
        ] {
            for placement in [
                SimplifyPlacement::EdgeConstrained,
                SimplifyPlacement::Unconstrained,
            ] {
                let options = MeshSimplifyOptions {
                    placement,
                    boundary: SimplifyBoundaryPolicy::Allow,
                    ..MeshSimplifyOptions::triangle_ratio(0.75)
                };
                let expected = original::simplify_mesh_impl::<true, true>(&mesh, options).unwrap();
                let checked = simplify_checked(&mesh, options).unwrap();
                let plain = simplify(&mesh, options).unwrap();
                assert_eq!(checked.mesh, expected.mesh);
                assert_eq!(checked.report, expected.report);
                assert_eq!(plain.mesh, expected.mesh);
                assert_eq!(plain.report, expected.report);
                compare_report_float_bits(&checked.report, &expected.report);
                compare_report_float_bits(&plain.report, &expected.report);
                for (a, b) in plain.mesh.vertices().iter().zip(expected.mesh.vertices()) {
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
            }
        }
        // Root's unchanged full channel/weight/source-bit assertion facade and
        // four-frozen/material/irregular regressions are STILL mandatory.
    }
    #[test]
    fn repeated_index_fallback_and_original_error_precedence_are_preserved() {
        let mesh = Mesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            vec![[0, 0, 1], [0, 1, 2]],
        )
        .unwrap();
        let options = MeshSimplifyOptions {
            boundary: SimplifyBoundaryPolicy::Allow,
            non_manifold: SimplifyNonManifoldPolicy::Allow,
            orientation_conflicts: SimplifyOrientationConflictPolicy::Allow,
            ..MeshSimplifyOptions::triangle_count(1)
        };
        match (
            simplify(&mesh, options),
            original::simplify_mesh_impl::<true, true>(&mesh, options),
        ) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a.mesh, b.mesh);
                assert_eq!(a.report, b.report);
                compare_report_float_bits(&a.report, &b.report);
            }
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            _ => panic!("fallback diverged from unchanged original"),
        }
    }
}
