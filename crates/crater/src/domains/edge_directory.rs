//! Closed edge fans grouped by the lower indexed vertex, with direct lookup
//! of the typical low-degree neighbor list inside existing workspace.
use super::{
    ClosedFans, EdgeIncident, EdgeRecord, EdgeTable, Mesh, MeshDomainResult, edge_incident_order,
    face_collinear, finish_sorted_edges, scan_edge_records, sort_edge_buckets, triangle_edges,
    try_vec_capacity, union_parents,
};
// A source-edge code is its triangle/corner index followed by three flags.
// Eligibility leaves the high bit available for a continuation link.
const FORWARD: u32 = 1;
const COLLINEAR: u32 = 2;
const STACK_ANCHOR: u32 = 4;

fn decode_incident(mesh: &Mesh, code: u32) -> EdgeIncident {
    let source = code >> 3;
    let triangle = source / 3;
    let local = (source % 3) as usize;
    let [a, b, _] = triangle_edges(mesh.triangles()[triangle as usize])[local];
    EdgeIncident {
        vertices: [a.min(b), a.max(b)],
        triangle,
        local_edge: local as u8,
        forward: code & FORWARD != 0,
        collinear: code & COLLINEAR != 0,
        stack_anchor: code & STACK_ANCHOR != 0,
    }
}

// Every slot begins with an upper vertex ID plus one. The second field holds
// a source-edge code. The last field holds another code, VACANT, or a link
// to a continuation row allocated from the far end of the same vertex bucket.
// A continuation row has an initial zero and two codes or a code and a link.
const LINK: u32 = 1 << 31;
const VACANT: u32 = u32::MAX;
fn visit_extra_incidents(slots: &[[u32; 3]], mut link: u32, mut visit: impl FnMut(u32)) {
    while link & LINK != 0 {
        let [_, a, b] = slots[(link & !LINK) as usize];
        visit(a);
        link = b;
    }
    visit(link);
}
fn restore_incidents(mesh: &Mesh, slots: &[[u32; 3]], events: &mut Vec<EdgeIncident>) {
    events.clear();
    for &[upper, a, b] in slots {
        if upper == 0 {
            continue;
        }
        events.push(decode_incident(mesh, a));
        if b == VACANT {
            continue;
        }
        if b & LINK == 0 {
            events.push(decode_incident(mesh, b));
        } else {
            visit_extra_incidents(slots, b, |code| events.push(decode_incident(mesh, code)));
        }
    }
}
fn collect_fans(
    mesh: &Mesh,
    slots: &[[u32; 3]],
    parents: &mut [usize],
    events: &mut Vec<EdgeIncident>,
    prefix: usize,
) -> Option<ClosedFans> {
    let third = |code: u32| {
        let src = code >> 3;
        mesh.triangles()[(src / 3) as usize][((src % 3 + 2) % 3) as usize]
    };
    // Keep the earliest regular pair for the original radial reservation.
    let first = events[..mesh.vertex_count()].iter().find_map(|bucket| {
        slots[bucket.vertices[0] as usize..bucket.vertices[1] as usize]
            .iter()
            .filter(|slot| slot[2] < LINK)
            .min_by_key(|slot| slot[0])
            .copied()
    });
    events.clear();
    if let Some([_, a, b]) = first {
        events.extend([a, b].map(|code| decode_incident(mesh, code)));
    }
    let mut info = ClosedFans {
        unique_edges: 0,
        manifold_pairs: 0,
        prefix,
    };
    for &[upper, a, b] in slots {
        if upper == 0 {
            continue;
        }
        info.unique_edges += 1;
        if b == VACANT {
            return None;
        }
        if b & LINK == 0 {
            if (a ^ b) & FORWARD == 0
                || (a | b) & COLLINEAR != 0
                || a & b & STACK_ANCHOR != 0 && third(a) == third(b)
            {
                return None;
            }
            union_parents(parents, ((a >> 3) / 3) as usize, ((b >> 3) / 3) as usize);
            info.manifold_pairs += 1;
        } else {
            let mut codes = [0u32; 8];
            codes[0] = a;
            let mut incident_count = 1usize;
            visit_extra_incidents(slots, b, |code| {
                if incident_count < codes.len() {
                    codes[incident_count] = code;
                }
                incident_count += 1;
            });
            if incident_count > codes.len() {
                return None;
            }
            let mut thirds = [0u32; 8];
            let mut anchor_count = 0;
            for &code in &codes[..incident_count] {
                if code & STACK_ANCHOR != 0 {
                    let opposite = third(code);
                    if thirds[..anchor_count].contains(&opposite) {
                        return None;
                    }
                    thirds[anchor_count] = opposite;
                    anchor_count += 1;
                }
                events.push(decode_incident(mesh, code));
            }
        }
    }
    events.sort_unstable_by(edge_incident_order);
    Some(info)
}
pub(super) fn build(
    mesh: &Mesh,
    mut events: Vec<EdgeIncident>,
    capacity: usize,
) -> MeshDomainResult<EdgeTable> {
    // The incidence vector initially holds one counter row per lower vertex
    // and, independently, the exact collinearity flag of each source face.
    let scratch_len = mesh.vertex_count().max(mesh.triangle_count());
    let empty = EdgeIncident {
        vertices: [0; 2],
        triangle: 0,
        local_edge: 0,
        forward: false,
        collinear: false,
        stack_anchor: false,
    };
    events.resize(scratch_len, empty);
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        events[triangle].collinear = face_collinear(mesh, [a, b, c]);
        for lower in [a.min(b), b.min(c), c.min(a)] {
            events[lower as usize].triangle += 1;
        }
    }
    // Reserve both public working buffers in their ordinary order. The
    // record arena contains disjoint fragment parents and three-word slots.
    let mut records = try_vec_capacity::<EdgeRecord>(capacity, "edge records")?;
    const MAX_DIRECTORY_BUCKET: u32 = 96;
    if events[..mesh.vertex_count()]
        .iter()
        .any(|row| row.triangle > MAX_DIRECTORY_BUCKET)
    {
        records.resize(
            mesh.triangle_count(),
            EdgeRecord {
                vertices: [0; 2],
                start: 0,
                end: 0,
            },
        );
        // Large vertex fans keep the established sorted-edge implementation.
        // Keep source predicate results before reusing the incidence vector.
        for (i, entry) in events[..mesh.triangle_count()].iter().enumerate() {
            records[i].vertices[0] = u32::from(entry.collinear);
        }
        events.clear();
        for (tri, &row) in mesh.triangles().iter().enumerate() {
            for (local, corners) in triangle_edges(row).into_iter().enumerate() {
                events.push(
                    EdgeIncident::new(tri, local, corners, records[tri].vertices[0] != 0).unwrap(),
                );
            }
        }
        records.clear();
        sort_edge_buckets(mesh, &mut events, &mut records);
        return Ok(finish_sorted_edges(mesh, events, records, 0));
    }
    let prefix = mesh
        .triangle_count()
        .div_ceil(size_of::<EdgeRecord>() / size_of::<usize>());

    let words_per_row = size_of::<EdgeRecord>() / size_of::<u32>();
    let slot_rows = (3 * capacity).div_ceil(words_per_row);
    records.resize(
        prefix + slot_rows,
        EdgeRecord {
            vertices: [0; 2],
            start: 0,
            end: 0,
        },
    );
    let (parents, storage) = records.split_at_mut(prefix);
    let parents = &mut bytemuck::cast_slice_mut::<_, usize>(parents)[..mesh.triangle_count()];
    let slots = &mut bytemuck::cast_slice_mut::<_, u32>(storage)[..3 * capacity];
    let (slots, _) = slots.as_chunks_mut::<3>();
    for (id, p) in parents.iter_mut().enumerate() {
        *p = id;
    }
    let mut end = 0u32;
    for row in &mut events[..mesh.vertex_count()] {
        row.vertices = [end, end];
        end += row.triangle;
        row.triangle = end;
    }
    for (tri, &corners) in mesh.triangles().iter().enumerate() {
        let collinear = if events[tri].collinear { COLLINEAR } else { 0 };
        for (local, [a, b, c]) in triangle_edges(corners).into_iter().enumerate() {
            let upper = a.max(b);
            let code = ((3 * tri + local) as u32) << 3
                | u32::from(a < b)
                | collinear
                | (u32::from(c > upper) << 2);
            let row = &mut events[a.min(b) as usize];
            let first = row.vertices[0] as usize;
            let used = row.vertices[1] as usize;
            let upper = upper + 1;
            if let Some(j) = slots[first..used].iter().position(|slot| slot[0] == upper) {
                let i = first + j;
                let second = slots[i][2];
                if second == VACANT {
                    slots[i][2] = code;
                } else {
                    row.triangle -= 1;
                    let link = row.triangle;
                    slots[link as usize] = if second & LINK == 0 {
                        [0, second, code]
                    } else {
                        [0, code, second]
                    };
                    slots[i][2] = LINK | link;
                }
            } else {
                slots[used] = [upper, code, VACANT];
                row.vertices[1] += 1;
            }
        }
    }
    let closed_fans = collect_fans(mesh, slots, parents, &mut events, prefix);
    if closed_fans.is_none() {
        restore_incidents(mesh, slots, &mut events);
        records.clear();
        for bucket in events.chunk_by_mut(|a, b| a.vertices[0] == b.vertices[0]) {
            bucket.sort_unstable_by(edge_incident_order);
        }
    } else {
        records.truncate(prefix);
    }
    scan_edge_records(&events, &mut records);
    Ok(EdgeTable {
        events,
        records,
        degenerate_uses: 0,
        closed_fans,
    })
}
// Imbalance cheaply selects the general sorted route for many open or
// inconsistently oriented meshes. A zero sum still requires full fan checks.
pub(super) fn is_applicable(mesh: &Mesh, capacity: usize) -> bool {
    if capacity < 4096 || capacity > (u32::MAX >> 4) as usize || mesh.vertex_count() > capacity {
        return false;
    }
    let mut forward = 0usize;
    for &[a, b, c] in mesh.triangles() {
        if a == b || b == c || c == a {
            return false;
        }
        forward += usize::from(a < b) + usize::from(b < c) + usize::from(c < a);
    }
    forward == capacity - forward
}
