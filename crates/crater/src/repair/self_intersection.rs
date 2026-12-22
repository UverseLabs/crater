// Self-intersection candidate enumeration and exact narrow phase.
//
// The candidate pairs are exactly the unordered triangle pairs whose closed
// `f32` bounding boxes overlap on all three axes. They are found with a
// uniform grid whose cell is a power of two (so every cell coordinate is an
// exact `floor`), and each pair is reported once, in the cell holding the
// low corner of the intersection of the two boxes. Triangles covering more
// than [`LARGE_COVER`] cells are compared with every triangle directly. The
// pair set, and therefore every count and contact, is independent of the
// cell size and of the evaluation order; the work is parallel where rayon
// threads exist.
//
// `max_candidate_pairs` bounds the overlapping pairs: counting stops at the
// first pair above it, before any exact test runs.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::{
    RepairError, RepairResourceLimits, SelfIntersectionContact, SelfIntersectionDiagnosisStatus,
    SelfIntersectionDiagnostics, TriangleBounds, checked_u32, collinear3, exact_triangle_contact,
    limit, try_reserve,
};
use crate::Mesh;

/// Triangles covering more grid cells are compared with every triangle.
const LARGE_COVER: u64 = 64;
/// Bits per packed cell coordinate.
const CELL_BITS: u32 = 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GridEntry {
    cell: u64,
    min_x: u32,
    triangle: u32,
}

/// Bounds and exact degeneracy of every triangle, in triangle order.
pub(crate) fn triangle_bounds(mesh: &Mesh) -> Result<Vec<TriangleBounds>, RepairError> {
    checked_u32(mesh.triangle_count())?;
    let vertices = mesh.vertices();
    let bound = |(triangle, indices): (usize, &[u32; 3])| {
        let points = indices.map(|vertex| vertices[vertex as usize]);
        let points64 = points.map(|point| point.map(f64::from));
        TriangleBounds {
            min: std::array::from_fn(|axis| {
                points[0][axis].min(points[1][axis]).min(points[2][axis])
            }),
            max: std::array::from_fn(|axis| {
                points[0][axis].max(points[1][axis]).max(points[2][axis])
            }),
            triangle: triangle as u32,
            exact_degenerate: collinear3(points64[0], points64[1], points64[2]),
        }
    };
    let mut bounds = Vec::new();
    try_reserve(&mut bounds, mesh.triangle_count(), "self-intersection bounds")?;
    #[cfg(not(target_arch = "wasm32"))]
    bounds.par_extend(mesh.triangles().par_iter().enumerate().map(bound));
    #[cfg(target_arch = "wasm32")]
    bounds.extend(mesh.triangles().iter().enumerate().map(bound));
    Ok(bounds)
}

fn overlap(left: &TriangleBounds, right: &TriangleBounds) -> bool {
    (0..3).all(|axis| left.min[axis] <= right.max[axis] && right.min[axis] <= left.max[axis])
}

/// Total order key of an `f32` with both zeros equal.
fn ordered_key(value: f32) -> u32 {
    let bits = if value == 0.0 { 0 } else { value.to_bits() };
    if bits >> 31 == 1 { !bits } else { bits | 0x8000_0000 }
}

/// `2^exponent` for exponents of normal `f64` values.
fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((exponent.clamp(-1000, 1000) + 1023) as u64) << 52)
}

/// Smallest exponent `e` with `value <= 2^e` (one more for rounding slack).
fn exponent_above(value: f64) -> i32 {
    if value > 0.0 {
        value.log2().ceil() as i32 + 1
    } else {
        -10_000
    }
}

struct Grid {
    inverse_cell: f64,
    base: [f64; 3],
    entries: Vec<GridEntry>,
    /// Start of every run of equal cells in `entries`, then `entries.len()`.
    cells: Vec<usize>,
    large: Vec<u32>,
}

impl Grid {
    fn cell(&self, point: [f32; 3]) -> [u64; 3] {
        std::array::from_fn(|axis| {
            ((f64::from(point[axis]) * self.inverse_cell).floor() - self.base[axis]) as u64
        })
    }

    fn key(cell: [u64; 3]) -> u64 {
        cell[0] | cell[1] << CELL_BITS | cell[2] << (2 * CELL_BITS)
    }

    fn build(bounds: &[TriangleBounds]) -> Result<Self, RepairError> {
        // Cell: four times the median largest extent (as a power of two),
        // coarsened until the span of the whole mesh fits CELL_BITS bits
        // and every scaled coordinate is an exact integer-range f64.
        let mut histogram = [0usize; 256];
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for bound in bounds {
            let extent = (0..3)
                .map(|axis| bound.max[axis] - bound.min[axis])
                .fold(0.0_f32, f32::max);
            histogram[((extent.to_bits() >> 23) & 0xff) as usize] += 1;
            for axis in 0..3 {
                low[axis] = low[axis].min(f64::from(bound.min[axis]));
                high[axis] = high[axis].max(f64::from(bound.max[axis]));
            }
        }
        let half = bounds.len().div_ceil(2);
        let mut seen = 0;
        let mut median_bin = 0;
        for (bin, &count) in histogram.iter().enumerate() {
            seen += count;
            if seen >= half {
                median_bin = bin as i32;
                break;
            }
        }
        let mut exponent = median_bin - 127 + 2;
        for axis in 0..3 {
            let span = high[axis] - low[axis];
            let magnitude = low[axis].abs().max(high[axis].abs());
            exponent = exponent
                .max(exponent_above(span) - (CELL_BITS as i32 - 1))
                .max(exponent_above(magnitude) - 50);
        }
        let inverse_cell = power_of_two(-exponent);
        let base = std::array::from_fn(|axis| (low[axis] * inverse_cell).floor());
        let mut grid = Self {
            inverse_cell,
            base,
            entries: Vec::new(),
            cells: Vec::new(),
            large: Vec::new(),
        };
        let covers: Vec<([u64; 3], [u64; 3], u64)> = {
            let cover = |bound: &TriangleBounds| {
                let first = grid.cell(bound.min);
                let last = grid.cell(bound.max);
                let count = (0..3).map(|axis| last[axis] - first[axis] + 1).product::<u64>();
                (first, last, count)
            };
            #[cfg(not(target_arch = "wasm32"))]
            let covers = bounds.par_iter().map(cover).collect();
            #[cfg(target_arch = "wasm32")]
            let covers = bounds.iter().map(cover).collect();
            covers
        };
        let entry_count = covers
            .iter()
            .filter(|cover| cover.2 <= LARGE_COVER)
            .map(|cover| cover.2 as usize)
            .sum::<usize>();
        try_reserve(&mut grid.entries, entry_count, "self-intersection grid entries")?;
        let entries = |(bound, &(first, last, count)): (&TriangleBounds, &([u64; 3], [u64; 3], u64))| {
            let min_x = ordered_key(bound.min[0]);
            let triangle = bound.triangle;
            let cells = if count <= LARGE_COVER { count } else { 0 };
            (0..cells).map(move |index| {
                let span = [last[0] - first[0] + 1, last[1] - first[1] + 1];
                let cell = [
                    first[0] + index % span[0],
                    first[1] + (index / span[0]) % span[1],
                    first[2] + index / (span[0] * span[1]),
                ];
                GridEntry {
                    cell: Self::key(cell),
                    min_x,
                    triangle,
                }
            })
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            grid.entries
                .par_extend(bounds.par_iter().zip(&covers).flat_map_iter(entries));
            grid.entries.par_sort_unstable();
        }
        #[cfg(target_arch = "wasm32")]
        {
            grid.entries
                .extend(bounds.iter().zip(&covers).flat_map(entries));
            grid.entries.sort_unstable();
        }
        grid.large = bounds
            .iter()
            .zip(&covers)
            .filter(|(_, cover)| cover.2 > LARGE_COVER)
            .map(|(bound, _)| bound.triangle)
            .collect();
        let starts = |index: &usize| {
            *index == 0 || grid.entries[*index].cell != grid.entries[*index - 1].cell
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut cells: Vec<usize> = (0..grid.entries.len()).into_par_iter().filter(starts).collect();
        #[cfg(target_arch = "wasm32")]
        let mut cells: Vec<usize> = (0..grid.entries.len()).filter(starts).collect();
        cells.push(grid.entries.len());
        grid.cells = cells;
        Ok(grid)
    }

    /// Calls `visit(a, b)` with `a < b` for every overlapping pair whose
    /// intersection low corner lies in cell run `run`; stops early when
    /// `visit` returns false.
    fn visit_cell(
        &self,
        bounds: &[TriangleBounds],
        run: usize,
        mut visit: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let cell_entries = &self.entries[self.cells[run]..self.cells[run + 1]];
        let cell = cell_entries[0].cell;
        for (offset, entry) in cell_entries.iter().enumerate() {
            let left = &bounds[entry.triangle as usize];
            for other in &cell_entries[offset + 1..] {
                let right = &bounds[other.triangle as usize];
                if right.min[0] > left.max[0] {
                    break;
                }
                if !overlap(left, right) {
                    continue;
                }
                let corner = std::array::from_fn(|axis| left.min[axis].max(right.min[axis]));
                if Self::key(self.cell(corner)) != cell {
                    continue;
                }
                let (a, b) = if entry.triangle < other.triangle {
                    (entry.triangle, other.triangle)
                } else {
                    (other.triangle, entry.triangle)
                };
                if !visit(a, b) {
                    return false;
                }
            }
        }
        true
    }

    /// Pairs of large triangle `large[index]` with every other triangle
    /// (each large-large pair once).
    fn visit_large(
        &self,
        bounds: &[TriangleBounds],
        index: usize,
        large_flags: &[bool],
        mut visit: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let triangle = self.large[index];
        let left = &bounds[triangle as usize];
        for right in bounds {
            if right.triangle == triangle
                || (large_flags[right.triangle as usize] && right.triangle < triangle)
            {
                continue;
            }
            if overlap(left, right) {
                let (a, b) = (triangle.min(right.triangle), triangle.max(right.triangle));
                if !visit(a, b) {
                    return false;
                }
            }
        }
        true
    }

    /// Work units: cell runs, then large triangles.
    fn units(&self) -> usize {
        self.cells.len() - 1 + self.large.len()
    }

    fn visit_unit(
        &self,
        bounds: &[TriangleBounds],
        unit: usize,
        large_flags: &[bool],
        visit: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let runs = self.cells.len() - 1;
        if unit < runs {
            self.visit_cell(bounds, unit, visit)
        } else {
            self.visit_large(bounds, unit - runs, large_flags, visit)
        }
    }
}

#[derive(Default)]
struct NarrowTotals {
    tests: usize,
    ignored: usize,
    contacts: Vec<SelfIntersectionContact>,
}

impl NarrowTotals {
    fn merge(mut self, other: Self) -> Self {
        self.tests += other.tests;
        self.ignored += other.ignored;
        self.contacts.extend(other.contacts);
        self
    }
}

pub(crate) fn diagnose(
    mesh: &Mesh,
    limits: RepairResourceLimits,
) -> Result<SelfIntersectionDiagnostics, RepairError> {
    let bounds = triangle_bounds(mesh)?;
    if bounds.is_empty() {
        return Ok(SelfIntersectionDiagnostics {
            status: SelfIntersectionDiagnosisStatus::Complete,
            broad_phase_candidates: 0,
            exact_narrow_phase_tests: 0,
            shared_topology_contacts_ignored: 0,
            contacts: Vec::new(),
        });
    }
    let has_exact_degenerate_facets = bounds.iter().any(|bound| bound.exact_degenerate);
    let grid = Grid::build(&bounds)?;
    let mut large_flags = vec![false; bounds.len()];
    for &triangle in &grid.large {
        large_flags[triangle as usize] = true;
    }
    // Count the candidates, stopping above the limit.
    let candidates = AtomicUsize::new(0);
    let exceeded = AtomicBool::new(false);
    let count_unit = |unit: usize| {
        if exceeded.load(Ordering::Relaxed) {
            return;
        }
        let mut local = 0usize;
        let complete = grid.visit_unit(&bounds, unit, &large_flags, |_, _| {
            local += 1;
            local & 0xffff != 0 || {
                let total = candidates.fetch_add(local, Ordering::Relaxed) + local;
                local = 0;
                total <= limits.max_candidate_pairs
            }
        });
        let total = candidates.fetch_add(local, Ordering::Relaxed) + local;
        if !complete || total > limits.max_candidate_pairs {
            exceeded.store(true, Ordering::Relaxed);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    (0..grid.units()).into_par_iter().for_each(count_unit);
    #[cfg(target_arch = "wasm32")]
    (0..grid.units()).for_each(count_unit);
    if exceeded.load(Ordering::Relaxed) {
        limit(
            "self-intersection candidate pairs",
            limits.max_candidate_pairs.saturating_add(1),
            limits.max_candidate_pairs,
        )?;
    }
    let broad_phase_candidates = candidates.load(Ordering::Relaxed);
    // Exact narrow phase, stopping above the contact limit.
    let contacts_found = AtomicUsize::new(0);
    let narrow_unit = |unit: usize| {
        let mut totals = NarrowTotals::default();
        if contacts_found.load(Ordering::Relaxed) > limits.max_self_intersections {
            return totals;
        }
        grid.visit_unit(&bounds, unit, &large_flags, |a, b| {
            if bounds[a as usize].exact_degenerate || bounds[b as usize].exact_degenerate {
                return true;
            }
            totals.tests += 1;
            match exact_triangle_contact(mesh, a, b) {
                Some((_, false)) => totals.ignored += 1,
                Some((contact, true)) => {
                    totals.contacts.push(contact);
                    let found = contacts_found.fetch_add(1, Ordering::Relaxed) + 1;
                    if found > limits.max_self_intersections {
                        return false;
                    }
                }
                None => {}
            }
            true
        });
        totals
    };
    #[cfg(not(target_arch = "wasm32"))]
    let totals = (0..grid.units())
        .into_par_iter()
        .map(narrow_unit)
        .reduce(NarrowTotals::default, NarrowTotals::merge);
    #[cfg(target_arch = "wasm32")]
    let totals = (0..grid.units())
        .map(narrow_unit)
        .fold(NarrowTotals::default(), NarrowTotals::merge);
    if contacts_found.load(Ordering::Relaxed) > limits.max_self_intersections {
        limit(
            "self-intersection contacts",
            limits.max_self_intersections.saturating_add(1),
            limits.max_self_intersections,
        )?;
    }
    let mut contacts = totals.contacts;
    contacts.sort_unstable_by_key(|contact| (contact.triangle_a, contact.triangle_b));
    contacts.dedup();
    Ok(SelfIntersectionDiagnostics {
        status: if has_exact_degenerate_facets {
            SelfIntersectionDiagnosisStatus::IncompleteDegenerateFacets
        } else {
            SelfIntersectionDiagnosisStatus::Complete
        },
        broad_phase_candidates,
        exact_narrow_phase_tests: totals.tests,
        shared_topology_contacts_ignored: totals.ignored,
        contacts,
    })
}
