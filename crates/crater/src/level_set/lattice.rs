//! The lattice extraction: [`PreparedLevelSet::extract_reference`]'s mesh,
//! counts and topology report, computed from cell ownership instead of a
//! crossing hash map.
//!
//! The reference meets the cells in z/y/x order and creates the vertex of a
//! crossing lattice edge the first time it meets it. A crossing edge's
//! containing cells are all mixed, so it is first met in the lowest cell
//! containing it, its owner; inside that cell the crossing edges are first met
//! in [`Tables::edges`] order (tetrahedra in order, their edges in
//! `TETRAHEDRON_EDGES` order). So a vertex's index is the owned crossing
//! edges of all earlier cells plus its rank among its owner's, and a cell's
//! triangles follow all earlier cells' triangles.
//!
//! - **Pass 1** (parallel 4-cell block layers): [`CellBlocks`], the sample
//!   range of every 4x4x4-cell block (computed at preparation), skips every
//!   block whose cells all lie on one side of the isovalue. A straddling
//!   block reads its 125 samples' signs once into 128 bits, which give its
//!   cells' corner masks. Per cell layer: the mixed cells in x order, each
//!   with the owned crossing edges before it in its layer. Layer prefix sums
//!   give every layer's first vertex and triangle.
//! - **Pass 2** (cell layers, taken in order from a shared counter): each
//!   mixed cell interpolates its
//!   crossing edges (owned or not: the same values and lattice positions give
//!   the same bits), writes its owned vertices at their indices, finds the
//!   other crossing edges' indices in their owner cells (neighbors at most one
//!   layer, row or column below), and replays its tetrahedra's triangles and
//!   orientation tests from a per-mask program.
//!
//! The topology report follows from the structure, as on the GPU: every
//! crossing edge of a mixed tetrahedron is used by its triangles, so no vertex
//! is unreferenced; every mesh edge is a segment of a mixed tetrahedron face
//! (used by the one or two tetrahedra sharing the face) or the diagonal of a
//! quad (used by its two triangles), so no edge is non-manifold and the
//! boundary edges are the mixed tetrahedron faces on the grid boundary.
//! Orientation conflicts: [`Tables::programs`] holds each triangle's
//! orientation for generic crossings (`expected`), and these orientations
//! agree on every shared segment (`tests/mesh_level_set.rs` checks every sign
//! pattern of two adjacent cells). A shared segment therefore conflicts
//! exactly when one of its two triangles took the other orientation. When no
//! triangle did, there are no conflicts; otherwise the bucketed report
//! counts them. Degenerate triangles and the signed-volume terms are
//! evaluated per triangle on its world vertices (a conservative f64 area
//! screen decides the clearly non-degenerate ones, the exact test the rest);
//! the volume is summed in triangle order, layer by layer as the layers
//! finish.
//!
//! Any limit, error or non-finite coordinate returns `None`, and the caller
//! runs the reference, which reports it exactly.

use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use glam::DVec3;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use super::{
    LevelSetExtractionCounts, LevelSetGrid, LevelSetLimits, TETRAHEDRA,
    TETRAHEDRON_EDGES, check_count, check_extraction_workspace, interpolation, reserved_vec,
};
use crate::TopologyReport;
use crate::topology::triangle_is_degenerate_coordinates;

/// Cells below which the passes run on the calling thread.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_CELLS: usize = 1 << 13;

/// The tetrahedra and edges of a cell, as tables.
pub(super) struct Tables {
    /// The 19 lattice edges of a cell (cube corners `a < b`), in the order
    /// the reference first meets them.
    edges: [[u8; 2]; 19],
    /// The crossing edges of each corner mask (bit `c`: corner `c` inside).
    cross: [u32; 256],
    /// The edges a cell owns, by its zero-coordinate flags (bit 0: x = 0,
    /// bit 1: y = 0, bit 2: z = 0).
    owned: [u32; 8],
    /// For an edge the cell does not own, by flags: the owner's offset below
    /// the cell (bit 0: x, bit 1: y, bit 2: z) << 5 | the edge's index in the
    /// owner.
    owner: [[u8; 19]; 8],
    programs: [Program; 256],
    /// Each tetrahedron's faces on a cube face: corners and the cube face
    /// (axis, or 3 + axis on the max side).
    tet_faces: [[[u8; 4]; 2]; 6],
}

/// The reference's polygonization of one corner mask.
#[derive(Clone, Copy, Default)]
struct Program {
    /// Triangles in output order: tetrahedron, then three cell edges in the
    /// order `push_triangle` receives them.
    triangles: [[u8; 4]; 12],
    /// Bit k: triangle k swaps its last two vertices for generic crossings.
    expected: u16,
    count: u8,
    /// Mixed tetrahedra.
    tetrahedra: u8,
}

const CUBE_CORNERS: [[u32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> Tables {
    let mut edges = Vec::with_capacity(19);
    let mut slot = [[u8::MAX; 8]; 8];
    for tetrahedron in TETRAHEDRA {
        for [i, j] in TETRAHEDRON_EDGES {
            let (a, b) = (tetrahedron[i], tetrahedron[j]);
            debug_assert!(a < b);
            if slot[a][b] == u8::MAX {
                slot[a][b] = edges.len() as u8;
                edges.push([a as u8, b as u8]);
            }
        }
    }
    let edges: [[u8; 2]; 19] = edges.try_into().expect("a Freudenthal cell has 19 edges");
    let cross = std::array::from_fn(|mask| {
        edges
            .iter()
            .enumerate()
            .filter(|(_, [a, b])| (mask >> a) & 1 != (mask >> b) & 1)
            .fold(0_u32, |bits, (edge, _)| bits | 1 << edge)
    });
    // The owner of the edge between cube corners a < b of a cell: along an
    // axis the edge does not extend, the lowest containing cell starts one
    // below the edge when the edge is not at coordinate zero. A flagged axis
    // has cell coordinate 0, any other stands for a positive coordinate.
    let mut owned = [0_u32; 8];
    let mut owner = [[0_u8; 19]; 8];
    for flags in 0..8_usize {
        let cell: [u32; 3] = std::array::from_fn(|axis| u32::from(flags >> axis & 1 == 0));
        for (edge, &[a, b]) in edges.iter().enumerate() {
            let pa: [u32; 3] = std::array::from_fn(|axis| cell[axis] + CUBE_CORNERS[a as usize][axis]);
            let pb: [u32; 3] = std::array::from_fn(|axis| cell[axis] + CUBE_CORNERS[b as usize][axis]);
            let lowest: [u32; 3] =
                std::array::from_fn(|axis| pa[axis] - u32::from(pa[axis] == pb[axis] && pa[axis] != 0));
            if lowest == cell {
                owned[flags] |= 1 << edge;
                continue;
            }
            let corner = |p: [u32; 3]| (p[0] - lowest[0] + 2 * (p[1] - lowest[1]) + 4 * (p[2] - lowest[2])) as usize;
            let offset = (0..3).fold(0_u8, |bits, axis| bits | (u8::from(cell[axis] != lowest[axis]) << axis));
            owner[flags][edge] = offset << 5 | slot[corner(pa)][corner(pb)];
        }
    }
    let programs = std::array::from_fn(|mask| program(mask as u8, &slot));
    let tet_faces = std::array::from_fn(|tet| {
        let corners = TETRAHEDRA[tet];
        let mut faces = [[0_u8; 4]; 2];
        let mut found = 0;
        for omitted in 0..4 {
            let face: Vec<usize> = (0..4).filter(|&k| k != omitted).map(|k| corners[k]).collect();
            for axis in 0..3 {
                let side = CUBE_CORNERS[face[0]][axis];
                if face.iter().all(|&c| CUBE_CORNERS[c][axis] == side) {
                    faces[found] = [face[0] as u8, face[1] as u8, face[2] as u8, (axis + 3 * side as usize) as u8];
                    found += 1;
                }
            }
        }
        debug_assert_eq!(found, 2);
        faces
    });
    Tables { edges, cross, owned, owner, programs, tet_faces }
}

/// The reference's triangles for one corner mask, with the orientation it
/// chooses when every crossing is an edge midpoint of the unit cube.
fn program(mask: u8, slot: &[[u8; 8]; 8]) -> Program {
    let mut program = Program::default();
    let corner = |c: usize| DVec3::from_array(CUBE_CORNERS[c].map(f64::from));
    let midpoint = |edge: u8, edges: &[(usize, usize)]| {
        let (a, b) = edges[edge as usize];
        corner(a).lerp(corner(b), 0.5)
    };
    let mut edge_pairs = vec![(0, 0); 19];
    for (a, row) in slot.iter().enumerate() {
        for (b, &edge) in row.iter().enumerate() {
            if edge != u8::MAX {
                edge_pairs[edge as usize] = (a, b);
            }
        }
    }
    for (tet, tetrahedron) in TETRAHEDRA.into_iter().enumerate() {
        let mut sign_mask = 0_u8;
        for (local, &cube_corner) in tetrahedron.iter().enumerate() {
            sign_mask |= ((mask >> cube_corner) & 1) << local;
        }
        let inside_count = sign_mask.count_ones() as usize;
        if inside_count == 0 || inside_count == 4 {
            continue;
        }
        program.tetrahedra += 1;
        let crossings: Vec<u8> = TETRAHEDRON_EDGES
            .iter()
            .filter(|[i, j]| (sign_mask >> i) & 1 != (sign_mask >> j) & 1)
            .map(|&[i, j]| slot[tetrahedron[i]][tetrahedron[j]])
            .collect();
        let triangles: Vec<[u8; 3]> = if crossings.len() == 3 {
            vec![[crossings[0], crossings[1], crossings[2]]]
        } else {
            debug_assert_eq!((crossings.len(), inside_count), (4, 2));
            let [c00, c01, c11, c10] = if sign_mask & 1 != 0 {
                [crossings[0], crossings[1], crossings[3], crossings[2]]
            } else {
                [crossings[0], crossings[2], crossings[3], crossings[1]]
            };
            vec![[c00, c01, c11], [c00, c11, c10]]
        };
        let mut inside_center = DVec3::ZERO;
        let mut outside_center = DVec3::ZERO;
        for (local, &cube_corner) in tetrahedron.iter().enumerate() {
            if sign_mask & (1 << local) != 0 {
                inside_center += corner(cube_corner);
            } else {
                outside_center += corner(cube_corner);
            }
        }
        let outward = outside_center / (4 - inside_count) as f64 - inside_center / inside_count as f64;
        for [e0, e1, e2] in triangles {
            let [p0, p1, p2] = [e0, e1, e2].map(|edge| midpoint(edge, &edge_pairs));
            let orientation = (p1 - p0).cross(p2 - p0).dot(outward);
            debug_assert!(orientation != 0.0);
            let k = program.count as usize;
            program.expected |= u16::from(orientation < 0.0) << k;
            program.triangles[k] = [tet as u8, e0, e1, e2];
            program.count += 1;
        }
    }
    program
}

/// Cells per block edge of [`CellBlocks`].
const BLOCK: usize = 4;

/// The minimum and maximum sample of every block of 4 x 4 x 4 cells (its
/// 5 x 5 x 5 samples, fewer at the grid's far sides), in x-major block order.
/// Built with the prepared samples: an extraction reads samples only inside
/// the blocks that straddle its isovalue.
#[derive(Clone, Debug, Default)]
pub(super) struct CellBlocks {
    counts: [usize; 3],
    bounds: Vec<[f64; 2]>,
}

impl CellBlocks {
    /// Blocks of a grid with these sample dimensions.
    pub(super) fn count(dimensions: [u32; 3]) -> Option<usize> {
        dimensions
            .into_iter()
            .try_fold(1_usize, |product, samples| product.checked_mul((samples as usize - 1).div_ceil(BLOCK)))
    }

    pub(super) fn new(grid: LevelSetGrid, samples: &[f64]) -> Option<Self> {
        let [width, height, depth] = grid.dimensions.map(|samples| samples as usize);
        let counts = [width, height, depth].map(|samples| (samples - 1).div_ceil(BLOCK));
        let [blocks_x, blocks_y, blocks_z] = counts;
        let layer = blocks_x * blocks_y;
        let mut bounds: Vec<[f64; 2]> = reserved_vec(Self::count(grid.dimensions)?).ok()?;
        bounds.resize(layer * blocks_z, [f64::INFINITY, f64::NEG_INFINITY]);
        let fill = |(bz, out): (usize, &mut [[f64; 2]])| {
            let mut segments = vec![[f64::INFINITY, f64::NEG_INFINITY]; blocks_x];
            for z in bz * BLOCK..=(bz * BLOCK + BLOCK).min(depth - 1) {
                for y in 0..height {
                    let row = &samples[(z * height + y) * width..][..width];
                    for (bx, segment) in segments.iter_mut().enumerate() {
                        let first = bx * BLOCK;
                        *segment = row[first..=(first + BLOCK).min(width - 1)]
                            .iter()
                            .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], &value| {
                                [low.min(value), high.max(value)]
                            });
                    }
                    // Sample row y belongs to block rows y / 4 and, on a
                    // block boundary, the one below.
                    let block_rows = [Some(y / BLOCK), (y % BLOCK == 0).then(|| y / BLOCK).and_then(|by| by.checked_sub(1))];
                    for by in block_rows.into_iter().flatten().filter(|&by| by < blocks_y) {
                        for (bound, segment) in out[by * blocks_x..][..blocks_x].iter_mut().zip(&segments) {
                            *bound = [bound[0].min(segment[0]), bound[1].max(segment[1])];
                        }
                    }
                }
            }
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        bounds.par_chunks_mut(layer).enumerate().for_each(fill);
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        bounds.chunks_mut(layer).enumerate().for_each(fill);
        Some(Self { counts, bounds })
    }
}

/// A mixed cell of a layer.
#[derive(Clone, Copy)]
struct Active {
    x: u32,
    mask: u8,
    /// Owned crossing edges of the earlier mixed cells of its layer.
    vertex: u32,
}

/// Pass 1's result for one cell layer.
struct Layer {
    cells: Vec<Active>,
    /// Where each cell row starts in `cells`, plus the end.
    rows: Vec<u32>,
    vertices: usize,
    triangles: usize,
    tetrahedra: usize,
}

/// [`triangle_is_degenerate_coordinates`], with a screen first: the
/// unsorted, unscaled f64 normal of the f32 corners. When its squared length
/// exceeds 1e-6 times the squared longest edge squared, the test's own
/// (sorted, power-of-two scaled) normal is within a few f64 rounding units
/// of it and lies far above the test's 1e-12 threshold, so the triangle is
/// not degenerate. Otherwise the test runs.
#[inline]
fn degenerate(corners: [[f32; 3]; 3]) -> bool {
    let [a, b, c] = corners.map(|corner| DVec3::from_array(corner.map(f64::from)));
    let (ab, ac, bc) = (b - a, c - a, c - b);
    let longest = ab.length_squared().max(ac.length_squared()).max(bc.length_squared());
    let normal = ab.cross(ac).length_squared();
    // Tiny magnitudes (where the products could leave the normal f64 range)
    // fall through to the test.
    if longest.is_finite() && longest > 1.0e-150 && normal > longest * longest * 1.0e-6 {
        return false;
    }
    triangle_is_degenerate_coordinates(corners)
}

/// One layer's output slices: vertices, triangles, volume terms.
type Chunks<'a> = (
    &'a mut [MaybeUninit<[f32; 3]>],
    &'a mut [MaybeUninit<[u32; 3]>],
    &'a mut [MaybeUninit<f64>],
);

/// Pass 2's per-layer measurements.
#[derive(Clone, Copy, Default)]
struct LayerReport {
    degenerate: usize,
    boundary: usize,
    /// Triangles whose orientation is not the generic one.
    flipped: usize,
    /// A world coordinate overflowed f32.
    overflow: bool,
}

/// The extraction and its structural report; `None` sends the request to
/// the reference.
pub(super) struct Extracted {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub counts: LevelSetExtractionCounts,
    /// `None` when some orientation is not the generic one: the caller
    /// computes the report from the mesh.
    pub topology: Option<TopologyReport>,
}

/// Maps `f` over `0..count` in order, on rayon when `parallel`.
fn map_indices<T: Send>(count: usize, parallel: bool, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        return (0..count).into_par_iter().map(f).collect();
    }
    let _ = parallel;
    (0..count).map(f).collect()
}

pub(super) fn extract(
    grid: LevelSetGrid,
    field: &[f64],
    blocks: &CellBlocks,
    iso_value: f64,
    limits: LevelSetLimits,
    mark: &mut dyn FnMut(&'static str),
) -> Option<Extracted> {
    let tables = tables();
    let [width, height, depth] = grid.dimensions;
    let (width, height, depth) = (width as usize, height as usize, depth as usize);
    let (cells_x, cells_y, cells_z) = (width - 1, height - 1, depth - 1);
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let parallel = grid.cell_count() >= PARALLEL_CELLS;
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let parallel = false;
    // Pass 1: the mixed cells of every layer, read only inside the cell
    // blocks whose sample range straddles the isovalue (a cell of any other
    // block has eight corners on one side). One task per block layer: the
    // signs of each straddling block's samples are read once.
    let budget = Budget {
        vertices: AtomicUsize::new(0),
        triangles: AtomicUsize::new(0),
        field_samples: field.len(),
        limits,
    };
    let [blocks_x, blocks_y, blocks_z] = blocks.counts;
    let block_layers: Vec<Option<Vec<Layer>>> = map_indices(blocks_z, parallel, |bz| {
        let block_layer = &blocks.bounds[bz * blocks_x * blocks_y..][..blocks_x * blocks_y];
        let first_z = bz * BLOCK;
        let end_z = (first_z + BLOCK).min(cells_z);
        // Per block row: (bx, sign bits) of each straddling block, bit
        // i + 5 j + 25 k for its sample (i, j, k).
        let mut straddling: Vec<Vec<(usize, u128)>> = vec![Vec::new(); blocks_y];
        for (index, &[minimum, maximum]) in block_layer.iter().enumerate() {
            if maximum < iso_value || !(minimum < iso_value) {
                continue;
            }
            let (by, bx) = (index / blocks_x, index % blocks_x);
            let (x0, y0) = (bx * BLOCK, by * BLOCK);
            let [nx, ny, nz] = [
                (x0 + BLOCK).min(cells_x) - x0,
                (y0 + BLOCK).min(cells_y) - y0,
                end_z - first_z,
            ];
            let mut bits = 0_u128;
            for k in 0..=nz {
                for j in 0..=ny {
                    let start = ((first_z + k) * height + y0 + j) * width + x0;
                    for (i, &value) in field[start..=start + nx].iter().enumerate() {
                        bits |= u128::from(value < iso_value) << (i + 5 * j + 25 * k);
                    }
                }
            }
            straddling[by].push((bx, bits));
        }
        let mut layers = Vec::with_capacity(end_z - first_z);
        for z in first_z..end_z {
            let k = z - first_z;
            let mut cells: Vec<Active> = Vec::new();
            let mut rows = Vec::with_capacity(cells_y + 1);
            let (mut vertices, mut triangles, mut tetrahedra) = (0_usize, 0_usize, 0_usize);
            let z_flag = u32::from(z == 0) << 2;
            for y in 0..cells_y {
                rows.push(u32::try_from(cells.len()).ok()?);
                let flags_y = z_flag | u32::from(y == 0) << 1;
                let row_start = (vertices, triangles);
                let j = y % BLOCK;
                for &(bx, bits) in &straddling[y / BLOCK] {
                    // Sample rows (j, k), (j + 1, k), (j, k + 1), (j + 1, k + 1):
                    // corners 0/1, 2/3, 4/5, 6/7.
                    let rows4 = [(j, k), (j + 1, k), (j, k + 1), (j + 1, k + 1)]
                        .map(|(j, k)| ((bits >> (5 * j + 25 * k)) & 31) as u8);
                    let first = bx * BLOCK;
                    for x in first..(first + BLOCK).min(cells_x) {
                        let i = x - first;
                        let mut mask = 0_u8;
                        for (index, row) in rows4.iter().enumerate() {
                            mask |= ((row >> i) & 3) << (2 * index);
                        }
                        if mask == 0 || mask == u8::MAX {
                            continue;
                        }
                        let flags = (flags_y | u32::from(x == 0)) as usize;
                        let program = &tables.programs[mask as usize];
                        cells.try_reserve(1).ok()?;
                        cells.push(Active {
                            x: x as u32,
                            mask,
                            vertex: u32::try_from(vertices).ok()?,
                        });
                        vertices += (tables.owned[flags] & tables.cross[mask as usize]).count_ones() as usize;
                        triangles += program.count as usize;
                        tetrahedra += program.tetrahedra as usize;
                    }
                }
                if (vertices, triangles) != row_start {
                    budget_charge(&budget, vertices - row_start.0, triangles - row_start.1)?;
                }
            }
            rows.push(u32::try_from(cells.len()).ok()?);
            layers.push(Layer { cells, rows, vertices, triangles, tetrahedra });
        }
        Some(layers)
    });
    let layers: Vec<Layer> = block_layers.into_iter().collect::<Option<Vec<_>>>()?.into_iter().flatten().collect();
    let mut vertex_bases = Vec::with_capacity(cells_z + 1);
    let mut triangle_bases = Vec::with_capacity(cells_z + 1);
    let (mut vertex_count, mut triangle_count) = (0_usize, 0_usize);
    let mut counts = LevelSetExtractionCounts {
        visited_cells: grid.cell_count(),
        ..LevelSetExtractionCounts::default()
    };
    for layer in &layers {
        vertex_bases.push(vertex_count);
        triangle_bases.push(triangle_count);
        vertex_count = vertex_count.checked_add(layer.vertices)?;
        triangle_count = triangle_count.checked_add(layer.triangles)?;
        counts.intersected_cells += layer.cells.len();
        counts.polygonized_tetrahedra += layer.tetrahedra;
    }
    vertex_bases.push(vertex_count);
    triangle_bases.push(triangle_count);
    if triangle_count == 0 || vertex_count > u32::MAX as usize {
        return None;
    }
    // The reference's incremental checks are monotone in the counts, so the
    // final counts decide them (edges = vertices).
    check_count(
        "output vertices",
        vertex_count,
        limits.max_output_vertices.min(u32::MAX as usize),
    )
    .ok()?;
    check_count(
        "output triangles",
        triangle_count,
        limits.max_output_triangles.min(u32::MAX as usize),
    )
    .ok()?;
    check_extraction_workspace(field.len(), vertex_count, triangle_count, vertex_count, limits).ok()?;
    counts.output_vertices = vertex_count;
    counts.output_triangles = triangle_count;
    mark("cells");

    // Pass 2: every layer writes its vertices, triangles and volume terms.
    let mut vertices: Vec<[f32; 3]> = reserved_vec(vertex_count).ok()?;
    let mut triangles: Vec<[u32; 3]> = reserved_vec(triangle_count).ok()?;
    let mut terms: Vec<f64> = reserved_vec(triangle_count).ok()?;
    let volume = std::sync::Mutex::new((0_usize, 0.0_f64));
    let reports: Vec<LayerReport> = {
        let finished: Vec<OnceLock<&[f64]>> = (0..cells_z).map(|_| OnceLock::new()).collect();
        let mut vertex_rest = &mut vertices.spare_capacity_mut()[..vertex_count];
        let mut triangle_rest = &mut triangles.spare_capacity_mut()[..triangle_count];
        let mut term_rest = &mut terms.spare_capacity_mut()[..triangle_count];
        let mut chunks: Vec<Chunks<'_>> = Vec::with_capacity(cells_z);
        for layer in &layers {
            let (vertex_chunk, rest) = vertex_rest.split_at_mut(layer.vertices);
            vertex_rest = rest;
            let (triangle_chunk, rest) = triangle_rest.split_at_mut(layer.triangles);
            triangle_rest = rest;
            let (term_chunk, rest) = term_rest.split_at_mut(layer.triangles);
            term_rest = rest;
            chunks.push((vertex_chunk, triangle_chunk, term_chunk));
        }
        let axes: [Vec<f64>; 3] = std::array::from_fn(|axis| {
            let samples = grid.dimensions[axis];
            let cells = f64::from(samples - 1);
            (0..samples).map(|index| index as f64 / cells).collect()
        });
        let context = Context {
            tables,
            field,
            iso_value,
            dims: [width, height, depth],
            axes: &axes,
            min: grid.min(),
            extent: grid.extent(),
            layers: &layers,
            vertex_bases: &vertex_bases,
        };
        // The signed volume is the sum of the terms in triangle order. Whichever
        // thread finishes a layer adds every finished layer in order; a thread
        // that finds the sum taken checks nothing more, and the holder looks
        // again after releasing it.
        let run = |(z, (vertex_chunk, triangle_chunk, term_chunk)): (usize, Chunks<'_>)| {
            let report = context.layer(z, vertex_chunk, triangle_chunk, term_chunk);
            // SAFETY: `layer` wrote every term of the chunk.
            let terms: &[f64] = unsafe { &*(term_chunk as *mut [MaybeUninit<f64>] as *const [f64]) };
            let _ = finished[z].set(terms);
            while let Ok(mut sum) = volume.try_lock() {
                while let Some(terms) = finished.get(sum.0).and_then(OnceLock::get) {
                    for term in *terms {
                        sum.1 += term;
                    }
                    sum.0 += 1;
                }
                let next = sum.0;
                drop(sum);
                if finished.get(next).and_then(OnceLock::get).is_none() {
                    break;
                }
            }
            report
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let reports = if parallel {
            // Layers are taken in order from a shared counter, so they finish
            // roughly in order and the volume sum trails the emission.
            let slots: Vec<std::sync::Mutex<Option<Chunks<'_>>>> =
                chunks.into_iter().map(|chunk| std::sync::Mutex::new(Some(chunk))).collect();
            let reports: Vec<OnceLock<LayerReport>> = (0..cells_z).map(|_| OnceLock::new()).collect();
            let next = AtomicUsize::new(0);
            let workers = rayon::current_num_threads().clamp(1, cells_z);
            (0..workers).into_par_iter().for_each(|_| {
                loop {
                    let z = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(z) else { break };
                    let chunk = slot.lock().ok().and_then(|mut chunk| chunk.take()).expect("each layer runs once");
                    let _ = reports[z].set(run((z, chunk)));
                }
            });
            reports.into_iter().map(|report| report.into_inner().expect("every layer ran")).collect()
        } else {
            chunks.into_iter().enumerate().map(run).collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let reports = chunks.into_iter().enumerate().map(run).collect();
        // Every layer has finished: add any layers the try_lock hand-off
        // left (it relies on the order of a failed try_lock and the holder's
        // last look, which the memory model does not promise), still in
        // triangle order.
        if let Ok(mut sum) = volume.lock() {
            while let Some(terms) = finished.get(sum.0).and_then(OnceLock::get) {
                for term in *terms {
                    sum.1 += term;
                }
                sum.0 += 1;
            }
        }
        reports
    };
    if reports.iter().any(|report| report.overflow) {
        return None;
    }
    // SAFETY: pass 2 wrote every element: each layer's vertex chunk holds
    // exactly its cells' owned crossing edges, each written at its rank, and
    // each cell writes its program's triangles and terms consecutively.
    unsafe {
        vertices.set_len(vertex_count);
        triangles.set_len(triangle_count);
        terms.set_len(triangle_count);
    }
    mark("emit");
    let flipped: usize = reports.iter().map(|report| report.flipped).sum();
    let (summed, signed_volume) = volume.into_inner().ok()?;
    debug_assert_eq!(summed, cells_z);
    let topology = (flipped == 0).then(|| {
        TopologyReport {
            vertex_count,
            triangle_count,
            degenerate_triangles: reports.iter().map(|report| report.degenerate).sum(),
            boundary_edges: reports.iter().map(|report| report.boundary).sum(),
            non_manifold_edges: 0,
            orientation_conflicts: 0,
            unreferenced_vertices: 0,
            signed_volume,
        }
    });
    drop(terms);
    mark("volume");
    Some(Extracted { vertices, triangles, counts, topology })
}

/// The output counts of all layers so far, checked against the limits while
/// pass 1 grows, so it never holds much more than the reference may allocate
/// before it fails. The totals never exceed the final counts and every check
/// is monotone in them, so a failure here means the reference fails too.
struct Budget {
    vertices: AtomicUsize,
    triangles: AtomicUsize,
    field_samples: usize,
    limits: LevelSetLimits,
}

fn budget_charge(budget: &Budget, vertices: usize, triangles: usize) -> Option<()> {
    let vertices = budget.vertices.fetch_add(vertices, Ordering::Relaxed) + vertices;
    let triangles = budget.triangles.fetch_add(triangles, Ordering::Relaxed) + triangles;
    check_count(
        "output vertices",
        vertices,
        budget.limits.max_output_vertices.min(u32::MAX as usize),
    )
    .ok()?;
    check_count(
        "output triangles",
        triangles,
        budget.limits.max_output_triangles.min(u32::MAX as usize),
    )
    .ok()?;
    check_extraction_workspace(budget.field_samples, vertices, triangles, vertices, budget.limits).ok()
}

struct Context<'a> {
    tables: &'static Tables,
    field: &'a [f64],
    iso_value: f64,
    dims: [usize; 3],
    /// Normalized lattice coordinates per axis (`normalized_position`'s).
    axes: &'a [Vec<f64>; 3],
    min: DVec3,
    extent: DVec3,
    layers: &'a [Layer],
    vertex_bases: &'a [usize],
}

/// The mixed cell at `x` of a row, scanning forward from `cursor` (no cell
/// before `cursor` lies at `x` or beyond).
#[inline]
fn find(row: &[Active], cursor: usize, x: u32) -> &Active {
    let mut index = cursor;
    while row[index].x < x {
        index += 1;
    }
    debug_assert_eq!(row[index].x, x);
    &row[index]
}

impl Context<'_> {
    fn layer(
        &self,
        z: usize,
        vertex_out: &mut [MaybeUninit<[f32; 3]>],
        triangle_out: &mut [MaybeUninit<[u32; 3]>],
        term_out: &mut [MaybeUninit<f64>],
    ) -> LayerReport {
        let tables = self.tables;
        let [width, height, depth] = self.dims;
        let (cells_x, cells_y, cells_z) = (width - 1, height - 1, depth - 1);
        let layer = &self.layers[z];
        let below = z.checked_sub(1).map(|z| &self.layers[z]);
        let base = self.vertex_bases[z] as u32;
        let below_base = below.map_or(0, |_| self.vertex_bases[z - 1] as u32);
        let row = |layer: &Layer, y: usize| -> std::ops::Range<usize> {
            layer.rows[y] as usize..layer.rows[y + 1] as usize
        };
        let empty: &[Active] = &[];
        let mut report = LayerReport::default();
        let mut next_triangle = 0_usize;
        let [axis_x, axis_y, axis_z] = self.axes;
        let corner_offsets = [
            0,
            1,
            width,
            width + 1,
            width * height,
            width * height + 1,
            width * height + width,
            width * height + width + 1,
        ];
        for y in 0..cells_y {
            let current = &layer.cells[row(layer, y)];
            if current.is_empty() {
                continue;
            }
            // Owner rows: (y - 1, z), (y, z - 1), (y - 1, z - 1).
            let neighbor_rows: [&[Active]; 3] = [
                if y > 0 { &layer.cells[row(layer, y - 1)] } else { empty },
                below.map_or(empty, |below| &below.cells[row(below, y)]),
                match below {
                    Some(below) if y > 0 => &below.cells[row(below, y - 1)],
                    _ => empty,
                },
            ];
            let mut cursors = [0_usize; 3];
            let flags_y = u32::from(z == 0) << 2 | u32::from(y == 0) << 1;
            let ys = [axis_y[y], axis_y[y + 1]];
            let zs = [axis_z[z], axis_z[z + 1]];
            for (index, cell) in current.iter().enumerate() {
                let x = cell.x as usize;
                for (cursor, row) in cursors.iter_mut().zip(&neighbor_rows) {
                    while *cursor < row.len() && (row[*cursor].x as usize) + 1 < x {
                        *cursor += 1;
                    }
                }
                let mask = cell.mask as usize;
                let flags = (flags_y | u32::from(x == 0)) as usize;
                let cross = tables.cross[mask];
                let owned = tables.owned[flags] & cross;
                let sample = (z * height + y) * width + x;
                let values: [f64; 8] = corner_offsets.map(|offset| self.field[sample + offset]);
                let xs = [axis_x[x], axis_x[x + 1]];
                let positions: [DVec3; 8] =
                    std::array::from_fn(|corner| DVec3::new(xs[corner & 1], ys[(corner >> 1) & 1], zs[corner >> 2]));
                let mut points = [DVec3::ZERO; 19];
                let mut world = [[0.0_f32; 3]; 19];
                let mut ids = [0_u32; 19];
                let mut remaining = cross;
                while remaining != 0 {
                    let edge = remaining.trailing_zeros() as usize;
                    remaining &= remaining - 1;
                    let [a, b] = tables.edges[edge].map(usize::from);
                    let point = positions[a].lerp(positions[b], interpolation(values[a], values[b], self.iso_value));
                    let mapped = (self.min + self.extent * point).as_vec3();
                    report.overflow |= !mapped.is_finite();
                    points[edge] = point;
                    world[edge] = mapped.to_array();
                    let bit = 1_u32 << edge;
                    ids[edge] = if owned & bit != 0 {
                        let local = cell.vertex + (owned & (bit - 1)).count_ones();
                        vertex_out[local as usize].write(world[edge]);
                        base + local
                    } else {
                        let code = tables.owner[flags][edge];
                        let offset = code >> 5;
                        let owner_x = x - usize::from(offset & 1);
                        let (owner, owner_base, owner_flags) = match offset >> 1 {
                            // Same row, one cell to the left.
                            0 => (&current[index - 1], base, flags_y),
                            // The row below in this layer.
                            1 => (
                                find(neighbor_rows[0], cursors[0], owner_x as u32),
                                base,
                                flags_y | u32::from(y == 1) << 1,
                            ),
                            // The layer below.
                            2 => (
                                find(neighbor_rows[1], cursors[1], owner_x as u32),
                                below_base,
                                u32::from(z == 1) << 2 | u32::from(y == 0) << 1,
                            ),
                            _ => (
                                find(neighbor_rows[2], cursors[2], owner_x as u32),
                                below_base,
                                u32::from(z == 1) << 2 | u32::from(y == 1) << 1,
                            ),
                        };
                        debug_assert_eq!(owner.x as usize, owner_x);
                        let owner_flags = (owner_flags | u32::from(owner_x == 0)) as usize;
                        let owner_owned = tables.owned[owner_flags] & tables.cross[owner.mask as usize];
                        let owner_edge = code & 31;
                        owner_base + owner.vertex + (owner_owned & ((1_u32 << owner_edge) - 1)).count_ones()
                    };
                }
                let program = &tables.programs[mask];
                let mut outward = DVec3::ZERO;
                let mut outward_tet = u8::MAX;
                let on_boundary = x == 0 || y == 0 || z == 0 || x + 1 == cells_x || y + 1 == cells_y || z + 1 == cells_z;
                for (k, &[tet, e0, e1, e2]) in program.triangles[..program.count as usize].iter().enumerate() {
                    if tet != outward_tet {
                        outward_tet = tet;
                        let tetrahedron = TETRAHEDRA[tet as usize];
                        let mut inside_center = DVec3::ZERO;
                        let mut outside_center = DVec3::ZERO;
                        let (mut inside_count, mut outside_count) = (0_usize, 0_usize);
                        for cube_corner in tetrahedron {
                            let position = positions[cube_corner];
                            if (mask >> cube_corner) & 1 != 0 {
                                inside_center += position;
                                inside_count += 1;
                            } else {
                                outside_center += position;
                                outside_count += 1;
                            }
                        }
                        // `sum / count as f64` for the counts 1, 2 and 3: the
                        // same correctly rounded values.
                        let mean = |sum: DVec3, count: usize| match count {
                            1 => sum,
                            2 => sum * 0.5,
                            _ => sum / 3.0,
                        };
                        outward = mean(outside_center, outside_count) - mean(inside_center, inside_count);
                        if on_boundary {
                            report.boundary += self.boundary_faces(tet as usize, mask, [x, y, z]);
                        }
                    }
                    let [e0, e1, e2] = [e0, e1, e2].map(usize::from);
                    let swap = (points[e1] - points[e0]).cross(points[e2] - points[e0]).dot(outward) < 0.0;
                    report.flipped += usize::from(swap != ((program.expected >> k) & 1 != 0));
                    let (e1, e2) = if swap { (e2, e1) } else { (e1, e2) };
                    let triangle = [ids[e0], ids[e1], ids[e2]];
                    let corners = [world[e0], world[e1], world[e2]];
                    report.degenerate += usize::from(degenerate(corners));
                    triangle_out[next_triangle].write(triangle);
                    term_out[next_triangle].write(super::volume_term_of(triangle, corners));
                    next_triangle += 1;
                }
            }
        }
        debug_assert_eq!(next_triangle, triangle_out.len());
        report
    }

    /// The mixed faces of tetrahedron `tet` of the cell at `cell` that lie
    /// on the grid boundary: each carries a segment used by one triangle.
    fn boundary_faces(&self, tet: usize, mask: usize, cell: [usize; 3]) -> usize {
        let cells = self.dims.map(|samples| samples - 1);
        self.tables.tet_faces[tet]
            .iter()
            .filter(|&&[a, b, c, side]| {
                let axis = (side % 3) as usize;
                let on_grid_boundary = if side >= 3 { cell[axis] + 1 == cells[axis] } else { cell[axis] == 0 };
                let [a, b, c] = [a, b, c].map(|corner| (mask >> corner) & 1);
                on_grid_boundary && (a != b || a != c)
            })
            .count()
    }
}
