//! Native sparse-cut classifier for the same ordered clip/merge used by
//! GPU-classified plane splits. Only nondegenerate, strictly one-sided
//! triangles are passive. Everything else takes the ordinary f64 clip.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

use super::gpu_split_finish::{
    NO_RANK, SplitClassification, SplitSource, split_classified_blocks,
};
use super::{
    Mesh, MeshAttributes, PlaneSplit, PlaneSplitOptions, Sign, SliceError, SlicePlane, classify,
    cross, squared_length, subtract, to_f64,
};

// Short CPU blocks let homogeneous runs skip the opposite side's scan.
// The GPU protocol uses its own fixed counting block size.
const BLOCK: usize = 256;
const MIN_TRIANGLES: usize = 1 << 14;
const NEGATIVE: u8 = 0;
const POSITIVE: u8 = 1;
const IN_BAND: u8 = 2;
const NON_FINITE: u8 = 3;
const FLAG: u32 = 1 << 31;
// At most 3 * 256 first occurrences per block. The staging tag prevents
// a local rank written by a winning block from looking like another owner.
const LOCAL_BITS: u32 = 10;
const LOCAL_MASK: u32 = (1 << LOCAL_BITS) - 1;
const MAX_BLOCKS: usize = 1 << (31 - LOCAL_BITS);
const _: () = assert!(3 * BLOCK < (1 << LOCAL_BITS));

struct Scan {
    // First occurrences within this block (vertex ID), interleaved with
    // active triangles (FLAG | face ID) in source order.
    events: Vec<u32>,
    negative: u32,
    active: u32,
}

struct Ranked {
    counts: [u32; 4],
    active: Vec<[u32; 3]>,
}

fn passive(vertices: &[[f32; 3]], triangle: [u32; 3]) -> bool {
    // Same zero-area predicate as SideBuilder::push_triangle. Repeated
    // corners also have zero area and therefore take the clip path.
    let [a, b, c] = triangle.map(|i| to_f64(vertices[i as usize]));
    squared_length(cross(subtract(b, a), subtract(c, a))) != 0.0
}

/// None delegates to the general path, including all oversized-index
/// checks, cap validation, exceptional distances and attribute handling.
pub(super) fn sparse_split(
    mesh: &Mesh,
    plane: SlicePlane,
    options: PlaneSplitOptions,
) -> Option<Result<PlaneSplit, SliceError>> {
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    // Besides fitting the packed owner, these bounds keep each side under
    // 2^31 vertices even if every face contributes two new cut vertices.
    if triangles.len() < MIN_TRIANGLES
        || triangles.len() > MAX_BLOCKS * BLOCK
        || vertices.len() >= 1 << 30
        || options.cap
        || mesh.attributes() != &MeshAttributes::default()
    {
        return None;
    }

    let mut signs = Vec::new();
    signs.try_reserve_exact(vertices.len()).ok()?;
    vertices
        .par_iter()
        .with_min_len(8192)
        .map(|&v| {
            let value = plane.signed_distance(to_f64(v));
            if !value.is_finite() {
                return NON_FINITE;
            }
            match classify(value, options.slice.tolerance) {
                Sign::Negative => NEGATIVE,
                Sign::Positive => POSITIVE,
                Sign::Zero => IN_BAND,
            }
        })
        .collect_into_vec(&mut signs);
    if signs.contains(&NON_FINITE) {
        return None;
    }

    let mut owners = Vec::new();
    owners.try_reserve_exact(vertices.len()).ok()?;
    owners.resize_with(vertices.len(), || AtomicU32::new(NO_RANK));

    // The minimum block ID owns a passive vertex. Each block scans
    // corners in order and records at most one successful claim per
    // vertex. A later winner can only be an earlier block.
    let scans: Vec<Scan> = triangles
        .par_chunks(BLOCK)
        .enumerate()
        .map(|(block, faces)| {
            let mut events = Vec::with_capacity(faces.len() / 2 + 16);
            let mut negative = 0;
            let mut active = 0;
            for (offset, &face) in faces.iter().enumerate() {
                let side = signs[face[0] as usize];
                if side >= IN_BAND
                    || signs[face[1] as usize] != side
                    || signs[face[2] as usize] != side
                    || !passive(vertices, face)
                {
                    events.push(FLAG | (block * BLOCK + offset) as u32);
                    active += 1;
                    continue;
                }
                negative += u32::from(side == NEGATIVE);
                for v in face {
                    let owner = &owners[v as usize];
                    if owner.load(Relaxed) > block as u32
                        && owner.fetch_min(block as u32, Relaxed) > block as u32
                    {
                        events.push(v);
                    }
                }
            }
            Scan { events, negative, active }
        })
        .collect();
    let active_count: usize = scans.iter().map(|scan| scan.active as usize).sum();
    if active_count > triangles.len() / 8 {
        return None;
    }

    // The preceding join froze ownership. A non-owner reads either the
    // winning block number or its tagged local rank and ignores both.
    let ranked: Vec<Ranked> = scans
        .into_par_iter()
        .enumerate()
        .map(|(block, scan)| {
            let mut counts = [scan.active, scan.negative, 0, 0];
            let mut active = Vec::with_capacity(scan.active as usize);
            for event in scan.events {
                if event & FLAG != 0 {
                    active.push([event & !FLAG, counts[2], counts[3]]);
                } else {
                    let vertex = event as usize;
                    let owner = &owners[vertex];
                    if owner.load(Relaxed) == block as u32 {
                        let rank = &mut counts[2 + signs[vertex] as usize];
                        owner.store(FLAG | ((block as u32) << LOCAL_BITS) | *rank, Relaxed);
                        *rank += 1;
                    }
                }
            }
            Ranked { counts, active }
        })
        .collect();

    let mut block_counts = Vec::with_capacity(ranked.len() + 1);
    let mut active = Vec::with_capacity(active_count);
    let mut prefix = [0u32; 4];
    for block in ranked {
        block_counts.push(prefix);
        for [face, neg, pos] in block.active {
            active.push([face, neg + prefix[2], pos + prefix[3]]);
        }
        for (sum, count) in prefix.iter_mut().zip(block.counts) {
            *sum += count;
        }
    }
    block_counts.push(prefix);

    let mut vertex_ranks = Vec::new();
    vertex_ranks.try_reserve_exact(vertices.len()).ok()?;
    owners
        .into_par_iter()
        .zip(signs.into_par_iter())
        .with_min_len(8192)
        .map(|(owner, side)| {
            let word = owner.into_inner();
            if word == NO_RANK {
                return NO_RANK;
            }
            let block = ((word & !FLAG) >> LOCAL_BITS) as usize;
            let rank = block_counts[block][2 + side as usize] + (word & LOCAL_MASK);
            if side == NEGATIVE { rank | FLAG } else { rank }
        })
        .collect_into_vec(&mut vertex_ranks);

    Some(split_classified_blocks::<BLOCK>(
        SplitSource {
            vertices,
            triangles,
            attributes: mesh.attributes(),
            triangle_materials: mesh.triangle_materials(),
        },
        plane,
        options,
        &SplitClassification {
            vertex_ranks: &vertex_ranks,
            block_counts: &block_counts,
            active: &active,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slice::{SliceOptions, split_mesh_by_plane, split_mesh_by_plane_general};

    fn check(actual: &PlaneSplit, expected: &PlaneSplit) {
        assert_eq!(actual.capped, expected.capped);
        assert_eq!(actual.contour, expected.contour);
        for (a, b) in actual.contour.points.iter().zip(&expected.contour.points) {
            assert_eq!(a.position.map(f64::to_bits), b.position.map(f64::to_bits));
        }
        for (a, b) in [
            (&actual.negative, &expected.negative),
            (&actual.positive, &expected.positive),
        ] {
            assert_eq!(a.triangle_provenance, b.triangle_provenance);
            assert_eq!(a.mesh, b.mesh);
            if let (Some(a), Some(b)) = (&a.mesh, &b.mesh) {
                assert_eq!(a.fingerprint(), b.fingerprint());
                for (x, y) in a.vertices().iter().zip(b.vertices()) {
                    assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn sparse_first_occurrences_match_across_workers() {
        let vertices = vec![
            [-0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0],
            [0.0, -0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0],
            [0.2, 0.25, 0.0], [0.7, 0.75, -0.0], [2.0, 0.0, -1.0],
            [1.5, 1.5, 0.001], [3.0, -3.0, -0.0],
        ];
        let faces: Vec<_> = (0..(MIN_TRIANGLES + BLOCK + 7))
            .map(|i| match i % BLOCK {
                0 => [2, 3, 1], // first use on a clipped face
                1 => [3, 2, 1], // opposite traversal of the same edge
                2 => [0, 1, 8], // zero area despite distinct indices
                3 => [0, 0, 2],
                4 => [6, 7, 5],
                5 => [6, 9, 7],
                6 => [9, 1, 4],
                _ if i % 2 == 0 => [0, 1, 2],
                _ => [3, 4, 5],
            })
            .collect();
        let materials = (0..faces.len() as u32).map(|t| t % 31).collect();
        let mesh = Mesh::new_with_attributes(
            vertices, faces, MeshAttributes::default(), Some(materials),
        ).unwrap();
        let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], 0.0).unwrap();
        for tolerance in [0.0, 0.002] {
            let options = PlaneSplitOptions {
                slice: SliceOptions { tolerance, include_coplanar_interior_edges: true },
                ..Default::default()
            };
            let expected = split_mesh_by_plane_general(&mesh, plane, options).unwrap();
            for workers in [1, 3, 7] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                let result = pool.install(|| sparse_split(&mesh, plane, options)).unwrap().unwrap();
                check(&result, &expected);
            }
        }
    }

    #[test]
    fn every_corner_new_in_homogeneous_and_partial_blocks() {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for i in 0..(MIN_TRIANGLES + BLOCK + 5) {
            let z = if (i / BLOCK) % 2 == 0 { -1.0 } else { 1.0 };
            let a = vertices.len() as u32;
            vertices.extend([[0.0, 0.0, z], [1.0, -0.0, z], [0.0, 1.0, z]]);
            // Reverse first occurrences within each face. The local
            // ranks span 0..3*BLOCK even with coincident positions.
            faces.push([a + 2, a + 1, a]);
        }
        let mesh = Mesh::new(vertices, faces).unwrap();
        let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], 0.0).unwrap();
        let options = PlaneSplitOptions::default();
        let expected = split_mesh_by_plane_general(&mesh, plane, options).unwrap();
        let result = sparse_split(&mesh, plane, options).unwrap().unwrap();
        check(&result, &expected);
    }

    #[test]
    fn sparse_parallel_contour_at_density_limit() {
        let m = f32::MAX;
        let vertices = vec![
            [-m, -0.0, -m], [m, 0.0, -m], [0.0, -m, -m],
            [m, -0.0, m], [-m, 0.0, m], [-0.0, m, m],
            [-0.0, 0.0, 0.0], [1.0, 2.0, -0.0], [2.0, 1.0, 0.0],
        ];
        // Exactly one eighth active, above the parallel contour threshold.
        // Include duplicate on-plane edges, coplanar facets, signed zero
        // and crossings between opposite extremes of finite mesh precision.
        let faces = (0..(40 * 1024))
            .map(|i| match i % 32 {
                0 => [0, 3, 5],
                8 => [6, 7, 2],
                16 => [4, 1, 6],
                24 => [7, 8, 6],
                _ if i % 2 == 0 => [0, 1, 2],
                _ => [3, 4, 5],
            })
            .collect();
        let mesh = Mesh::new(vertices, faces).unwrap();
        let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], 0.0).unwrap();
        let options = PlaneSplitOptions { cap_material: Some(23), ..Default::default() };
        let expected = split_mesh_by_plane_general(&mesh, plane, options).unwrap();
        let result = sparse_split(&mesh, plane, options).unwrap().unwrap();
        check(&result, &expected);
    }

    #[test]
    fn sparse_sphere_matches_both_sides_and_empty_halfspace() {
        let mesh = crate::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        for (normal, offset) in [
            ([0.0, 0.0, 1.0], -0.125),
            ([0.3, -0.7, 0.2], 0.08),
            ([1.0, 0.0, 0.0], 9.0),
            ([1.0, 0.0, 0.0], -9.0),
        ] {
            let options = PlaneSplitOptions { cap_material: Some(17), ..Default::default() };
            let plane = SlicePlane::from_equation(normal, offset).unwrap();
            let expected = split_mesh_by_plane_general(&mesh, plane, options).unwrap();
            let result = sparse_split(&mesh, plane, options).unwrap().unwrap();
            check(&result, &expected);
        }
        let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], 0.0).unwrap();
        let mut options = PlaneSplitOptions { cap: true, ..Default::default() };
        assert!(sparse_split(&mesh, plane, options).is_none());
        options.cap = false;
        options.slice.tolerance = 1e6;
        assert!(sparse_split(&mesh, plane, options).is_none());
        options.slice.tolerance = -1.0;
        assert!(matches!(
            split_mesh_by_plane(&mesh, plane, options),
            Err(SliceError::InvalidTolerance)
        ));
    }
}
