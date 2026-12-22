//! CPU stages of the GPU 3D hull ([`crate::gpu_convex`]).
//!
//! The GPU selects extreme points `Q` of the input; their exact hull is an
//! inner polytope `P` with `P ⊆ hull(input)`. The GPU then evaluates every
//! input point against every face of `P` in f32 with a certified error bound
//! and discards only points strictly inside `P`, which can be neither hull
//! vertices nor on the hull boundary.
//!
//! Every surviving point also gets a set of direction cells. The unit sphere
//! of facet normals is split into [`CELL_COUNT`] closed cells (octant of the
//! normal's signs times its dominant axis, decided exactly). If a point `s`
//! maximizes `n·x` over the input for an outward direction `n`, then
//! `n·s ≥ h_P(n)`, so `s` is on or beyond a face of `P` incident to the
//! support vertex of `P` in direction `n`, and `n` lies in that vertex's normal
//! cone. Each face therefore carries the cells met by the (conservatively
//! inflated) normal cones of its vertices, and the GPU ORs the cells of every
//! face that a point is not certified strictly below.
//!
//! Hence, for a cell `g`, the survivors `T_g` carrying `g` contain every point
//! that maximizes some direction in `g`. A facet of `hull(T_g)` whose exact
//! outward normal lies in `g` is then a facet of the input's hull, with the
//! same extreme perimeter, and every hull facet appears in the hull of the
//! cell holding its normal. The per-cell hulls run in parallel; the collected
//! perimeters go through the CPU's canonical solid assembly, so the result
//! equals [`super::convex_hull_3d`] exactly.
use rayon::prelude::*;

use super::{
    ConvexHull3d, ConvexHull3dGeometry, ConvexHullError, ConvexHullFacet, ConvexHullOptions,
    ConvexHullResult, DuplicatePointPolicy, ExactPlaneNormal, HeapCandidate, HullCandidateQueue,
    InputPointDisposition, Mesh, Point3, SolidAssembly, canonical_zero, check_facet_count,
    checked_triangle_count, collinear3, compare_3d, conflict_hull, conflict_hull_fused,
    conflict_hull_scheduled, cross3, discover_facets_from_faces, discover_facets_split, dot3,
    exact_plane_normal, expansion_sign, facet_polygon, farthest_from_line, farthest_from_plane,
    grow_expansion, hull_topology_is_valid, mark_hull_sources, orient3_approx_and_permanent,
    reserve_exact, rotate_smallest_first, subtract3, translated_signed_volume_sign_exact,
};

/// Direction cells: sign octant (8) times dominant axis (3).
pub(crate) const CELL_COUNT: usize = 24;
const ALL_CELLS: u32 = (1 << CELL_COUNT) - 1;

/// One inner-polytope face as the GPU reads it. A point `p` is certified
/// strictly inside the face when
/// `n·p - w < -(alpha * |p|_1 + beta)` in f32; otherwise it receives `cells`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuHullFace {
    /// Outward unit normal and offset `w`.
    pub(crate) plane: [f32; 4],
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
    pub(crate) cells: u32,
    pub(crate) pad: u32,
}

impl GpuHullFace {
    /// A face no point is certified inside of (finite values only, so the
    /// test stays free of infinities and NaNs).
    fn never_certified(cells: u32) -> Self {
        Self {
            plane: [0.0; 4],
            alpha: 0.0,
            beta: f32::MAX,
            cells,
            pad: 0,
        }
    }

    /// Padding up to a whole face tile: no cells.
    pub(crate) const PADDING: Self = Self {
        plane: [0.0, 0.0, 0.0, 1.0],
        alpha: 0.0,
        beta: 0.0,
        cells: 0,
        pad: 0,
    };
}

/// The inner polytope's faces and a full-dimensional simplex of its vertices.
pub(crate) struct InnerPolytope {
    pub(crate) faces: Vec<GpuHullFace>,
    simplex: [[f64; 3]; 4],
}

/// Unit roundoff multiples covering a four-term f32 dot product minus offset
/// (gamma_4 is about 4 * 2^-24), with a factor of two to spare.
const F32_DOT_BOUND: f64 = 8.0 / 16_777_216.0;
/// Flush-to-zero and underflow: at most 2^-126 per operation.
const F32_ABSOLUTE_BOUND: f64 = 1.0e-36;

/// Smallest f32 that is not below `value`, saturating at `f32::MAX` (a test
/// value is bounded far below it on the coordinate range the GPU serves).
fn f32_up(value: f64) -> f32 {
    if !(value < f64::from(f32::MAX)) {
        return f32::MAX;
    }
    let rounded = value as f32;
    if f64::from(rounded) < value {
        rounded.next_up()
    } else {
        rounded
    }
}

/// Outward unit normal of the triangle `abc` with a bound on its deviation
/// from the exact normal direction; `None` when ill-conditioned.
fn unit_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<([f64; 3], f64)> {
    let first_edge = subtract3(b, a);
    let second_edge = subtract3(c, a);
    let normal = cross3(first_edge, second_edge);
    let length = dot3(normal, normal).sqrt();
    let max_abs = |v: [f64; 3]| v[0].abs().max(v[1].abs()).max(v[2].abs());
    let condition = max_abs(first_edge) * max_abs(second_edge) / length;
    let error = 1.0e-14 * condition + 1.0e-15;
    if !(length > 0.0 && length.is_finite() && error.is_finite() && error < 1.0e-3) {
        return None;
    }
    Some((normal.map(|component| component / length), error))
}

/// Builds the inner polytope from candidate extreme input indices; `None` when
/// they do not span a volume (the caller then uses the CPU path). Without
/// `with_cells`, every face carries the placeholder cell set `1` (a pure
/// inside test). The GPU tests points multiplied by `scale` (exact powers of
/// two per axis), so the face planes are those of the scaled polytope; the
/// direction cells stay those of the input's normals.
pub(crate) fn inner_polytope(
    points: &[[f32; 3]],
    candidates: impl IntoIterator<Item = usize>,
    with_cells: bool,
    scale: [f64; 3],
) -> Option<InnerPolytope> {
    let mut hull_points = candidates
        .into_iter()
        .filter(|&index| index < points.len())
        .filter_map(|index| {
            let point = points[index];
            point.iter().all(|value| value.is_finite()).then(|| Point3 {
                coordinate: point.map(|value| f64::from(canonical_zero(value))),
                source: index,
            })
        })
        .collect::<Vec<_>>();
    hull_points.sort_unstable_by(|left, right| {
        compare_3d(left.coordinate, right.coordinate).then_with(|| left.source.cmp(&right.source))
    });
    hull_points.dedup_by(|right, left| right.coordinate == left.coordinate);
    if hull_points.len() < 4 {
        return None;
    }
    let (first, last) = (0, hull_points.len() - 1);
    let third = farthest_from_line(&hull_points, first, last)?;
    let fourth = farthest_from_plane(&hull_points, first, last, third)?;
    let simplex = [first, last, third, fourth];
    let triangles = conflict_hull(&hull_points, simplex);

    // Outward unit normals with a bound on their deviation from the exact
    // normal direction of the f32 triangle: of the input (for the cells) and
    // of the scaled triangle (for the GPU planes; scaling by powers of two
    // is exact in f64).
    let scaled = |index: usize| {
        let coordinate = hull_points[index].coordinate;
        [0, 1, 2].map(|axis| coordinate[axis] * scale[axis])
    };
    let normals = triangles
        .iter()
        .map(|face| {
            let [a, b, c] = face.0.map(|index| hull_points[index].coordinate);
            unit_normal(a, b, c)
        })
        .collect::<Vec<_>>();
    let plane_normals = if scale == [1.0; 3] {
        normals.clone()
    } else {
        triangles
            .iter()
            .map(|face| {
                let [a, b, c] = face.0.map(scaled);
                unit_normal(a, b, c)
            })
            .collect::<Vec<_>>()
    };

    // Conservative normal-cone caps of the polytope vertices.
    let mut incident = vec![Vec::new(); hull_points.len()];
    for (face, triangle) in triangles.iter().enumerate() {
        for index in triangle.0 {
            incident[index].push(face);
        }
    }
    let vertex_cells = incident
        .iter()
        .map(|faces| {
            if !with_cells {
                return 1;
            }
            if faces.is_empty() {
                return 0;
            }
            let mut center = [0.0; 3];
            let mut max_error = 0.0_f64;
            for &face in faces {
                let Some((normal, error)) = normals[face] else {
                    return ALL_CELLS;
                };
                for axis in 0..3 {
                    center[axis] += normal[axis];
                }
                max_error = max_error.max(error);
            }
            let length = dot3(center, center).sqrt();
            if !(length > 1.0e-6) {
                return ALL_CELLS;
            }
            let center = center.map(|component| component / length);
            let mut radius = 0.0_f64;
            for &face in faces {
                let normal = normals[face].expect("checked above").0;
                radius = radius.max(dot3(center, normal).clamp(-1.0, 1.0).acos());
            }
            cap_cells(center, radius + 2.0 * 3.0_f64.sqrt() * max_error + 1.0e-7)
        })
        .collect::<Vec<_>>();

    let faces = triangles
        .iter()
        .zip(&plane_normals)
        .map(|(triangle, normal)| {
            let cells = triangle
                .0
                .iter()
                .fold(0, |cells, &index| cells | vertex_cells[index]);
            let Some((unit, error)) = *normal else {
                return GpuHullFace::never_certified(cells);
            };
            let a = scaled(triangle.0[0]);
            let rounded = unit.map(|component| component as f32);
            let normal_error = (0..3)
                .map(|axis| (unit[axis] - f64::from(rounded[axis])).abs())
                .fold(0.0, f64::max)
                + error;
            let offset = dot3(unit, a);
            let rounded_offset = offset as f32;
            let a_norm = a[0].abs() + a[1].abs() + a[2].abs();
            let offset_error = (offset - f64::from(rounded_offset)).abs()
                + (error + 1.0e-15) * a_norm
                + 4.0 * f64::EPSILON * a_norm;
            let alpha = (normal_error + F32_DOT_BOUND * 1.0001) * 1.001;
            let beta = (offset_error + F32_DOT_BOUND * f64::from(rounded_offset.abs())) * 1.001
                + F32_ABSOLUTE_BOUND;
            if !rounded_offset.is_finite() {
                return GpuHullFace::never_certified(cells);
            }
            GpuHullFace {
                plane: [rounded[0], rounded[1], rounded[2], rounded_offset],
                alpha: f32_up(alpha),
                beta: f32_up(beta),
                cells,
                pad: 0,
            }
        })
        .collect();
    Some(InnerPolytope {
        faces,
        simplex: simplex.map(|index| hull_points[index].coordinate),
    })
}

/// Cell constraints `a·n >= 0` (unit `a`): three signs, two dominances.
fn cell_constraints(cell: usize) -> [[f64; 3]; 5] {
    let dominant = cell / 8;
    let sign = |axis: usize| {
        if cell & (1 << axis) != 0 {
            -1.0
        } else {
            1.0
        }
    };
    let mut constraints = [[0.0; 3]; 5];
    for axis in 0..3 {
        constraints[axis][axis] = sign(axis);
    }
    let mut slot = 3;
    for other in (0..3).filter(|&other| other != dominant) {
        let scale = std::f64::consts::FRAC_1_SQRT_2;
        constraints[slot][dominant] = sign(dominant) * scale;
        constraints[slot][other] = -sign(other) * scale;
        slot += 1;
    }
    constraints
}

/// Cells that a spherical cap may meet: a cell is dropped only when the cap
/// lies strictly on the wrong side of one of its constraints.
fn cap_cells(center: [f64; 3], radius: f64) -> u32 {
    if !(radius < 1.5) {
        return ALL_CELLS;
    }
    let reach = radius.sin() + 1.0e-12;
    (0..CELL_COUNT)
        .filter(|&cell| {
            cell_constraints(cell)
                .iter()
                .all(|constraint| dot3(*constraint, center) >= -reach)
        })
        .fold(0, |cells, cell| cells | (1 << cell))
}

/// The exact cell of a nonzero normal: octant of its signs (zero counts as
/// positive) and dominant axis (ties go to the lower axis).
fn exact_cell(normal: &ExactPlaneNormal) -> usize {
    let components = &normal.components;
    let negative = components
        .each_ref()
        .map(|component| expansion_sign(component) < 0);
    // |n_i| >= |n_j|, exactly.
    let at_least = |i: usize, j: usize| {
        let mut sum = components[i]
            .iter()
            .map(|&value| if negative[i] { -value } else { value })
            .collect::<Vec<_>>();
        for &value in &components[j] {
            grow_expansion(&mut sum, if negative[j] { value } else { -value });
        }
        expansion_sign(&sum) >= 0
    };
    let dominant = if at_least(0, 1) && at_least(0, 2) {
        0
    } else if at_least(1, 2) {
        1
    } else {
        2
    };
    dominant * 8
        + usize::from(negative[0])
        + (usize::from(negative[1]) << 1)
        + (usize::from(negative[2]) << 2)
}

/// [`exact_cell`] of the normal `(b - a) × (c - a)`, decided in f64 when an
/// error bound separates every sign and dominance comparison.
fn facet_cell(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> usize {
    let first = subtract3(b, a);
    let second = subtract3(c, a);
    let products = [
        (first[1] * second[2], first[2] * second[1]),
        (first[2] * second[0], first[0] * second[2]),
        (first[0] * second[1], first[1] * second[0]),
    ];
    // Rounded differences, products, and the final subtraction stay well
    // below 8 units of roundoff of the product magnitudes (f32 inputs cannot
    // underflow these f64 products).
    let unit = f64::EPSILON * 0.5;
    let normal = products.map(|(left, right)| left - right);
    let error = products.map(|(left, right)| 8.0 * unit * (left.abs() + right.abs()));
    let magnitude = normal.map(f64::abs);
    let decided = (0..3).all(|axis| magnitude[axis] > error[axis])
        && [(0, 1), (0, 2), (1, 2)].into_iter().all(|(i, j)| {
            let gap = (magnitude[i] - magnitude[j]).abs();
            gap > error[i] + error[j] + 2.0 * unit * (magnitude[i] + magnitude[j])
        });
    if !decided {
        return exact_cell(&exact_plane_normal(a, b, c));
    }
    let dominant = if magnitude[0] >= magnitude[1] && magnitude[0] >= magnitude[2] {
        0
    } else if magnitude[1] >= magnitude[2] {
        1
    } else {
        2
    };
    dominant * 8
        + usize::from(normal[0] < 0.0)
        + (usize::from(normal[1] < 0.0) << 1)
        + (usize::from(normal[2] < 0.0) << 2)
}

/// `assemble_polygons` with the sort and the facet construction in
/// parallel: the same assembly, or `None` when the mesh fails
/// `solid_is_valid` (checked while the facets are built). Without
/// `with_facets` (geometry-only calls) the facet lists stay empty.
fn assemble_polygons_parallel(
    points: &[Point3],
    mut polygons: Vec<Vec<usize>>,
    with_facets: bool,
) -> ConvexHullResult<Option<SolidAssembly>> {
    polygons.par_sort_unstable();
    polygons.dedup();
    check_facet_count(polygons.len())?;

    let mut used_mask = vec![false; points.len()];
    for &index in polygons.iter().flatten() {
        used_mask[index] = true;
    }
    let used = used_mask
        .into_iter()
        .enumerate()
        .filter_map(|(index, used)| used.then_some(index))
        .collect::<Vec<_>>();
    if used.len() < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    let mut map = vec![u32::MAX; points.len()];
    for (new, &old) in used.iter().enumerate() {
        map[old] =
            u32::try_from(new).map_err(|_| ConvexHullError::TooManyPoints { count: used.len() })?;
    }
    let vertices = used
        .iter()
        .map(|&index| points[index].output())
        .collect::<Vec<_>>();
    let vertex_sources = used
        .iter()
        .map(|&index| points[index].source)
        .collect::<Vec<_>>();
    let polygon_sizes = polygons.iter().map(Vec::len).collect::<Vec<_>>();
    let triangle_count = checked_triangle_count(&polygon_sizes)?;
    let mut triangles = Vec::new();
    reserve_exact(&mut triangles, "hull triangles", triangle_count)?;
    let mut facets = Vec::new();
    let mut triangle_facets = Vec::new();
    if with_facets {
        reserve_exact(&mut facets, "hull facets", polygons.len())?;
        reserve_exact(
            &mut triangle_facets,
            "triangle-to-facet IDs",
            triangle_count,
        )?;
    }
    let map = &map;
    triangles.par_extend(polygons.par_iter().flat_map_iter(|polygon| {
        let anchor = map[polygon[0]];
        (1..polygon.len() - 1)
            .map(move |corner| [anchor, map[polygon[corner]], map[polygon[corner + 1]]])
    }));
    let mesh = Mesh::new(vertices, triangles)
        .map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))?;
    if !with_facets {
        if !solid_is_valid_parallel(&mesh) {
            return Ok(None);
        }
        return Ok(Some((mesh, vertex_sources, facets, triangle_facets)));
    }
    let (valid, ()) = rayon::join(
        || solid_is_valid_parallel(&mesh),
        || build_facets(points, polygons, polygon_sizes, map, &mut facets, &mut triangle_facets),
    );
    if !valid {
        return Ok(None);
    }
    Ok(Some((mesh, vertex_sources, facets, triangle_facets)))
}

/// The facets (output vertex and source lists, triangle ranges) and the
/// triangle-to-facet IDs of the sorted `polygons`.
fn build_facets(
    points: &[Point3],
    polygons: Vec<Vec<usize>>,
    polygon_sizes: Vec<usize>,
    map: &[u32],
    facets: &mut Vec<ConvexHullFacet>,
    triangle_facets: &mut Vec<u32>,
) {
    triangle_facets.par_extend(
        polygons
            .par_iter()
            .enumerate()
            .flat_map_iter(|(facet, polygon)| std::iter::repeat_n(facet as u32, polygon.len() - 2)),
    );
    let mut starts = Vec::with_capacity(polygon_sizes.len());
    let mut start = 0;
    for size in polygon_sizes {
        starts.push(start);
        start += size - 2;
    }
    facets.par_extend(
        polygons
            .into_par_iter()
            .zip(starts)
            .map(|(mut polygon, start)| {
                let remapped = polygon.iter().map(|&index| map[index]).collect::<Vec<_>>();
                let end = start + polygon.len() - 2;
                for index in &mut polygon {
                    *index = points[*index].source;
                }
                ConvexHullFacet {
                    vertices: remapped,
                    source_points: polygon,
                    triangles: start..end,
                }
            }),
    );
}

/// `solid_is_valid` evaluated in parallel: the same answer.
fn solid_is_valid_parallel(mesh: &Mesh) -> bool {
    topology_is_valid_parallel(mesh)
        && translated_signed_volume_sign_parallel(mesh) > 0
        && mesh.triangles().par_iter().all(|&[a, b, c]| {
            let point = |index: u32| mesh.vertices()[index as usize].map(f64::from);
            !collinear3(point(a), point(b), point(c))
        })
}

/// [`hull_topology_is_valid`]: every vertex referenced, and every undirected
/// edge used exactly once in each direction.
fn topology_is_valid_parallel(mesh: &Mesh) -> bool {
    if mesh.vertex_count() >= 1 << 31 {
        return hull_topology_is_valid(mesh);
    }
    // Key: low vertex, high vertex, and whether the edge runs from high to
    // low or is a loop (`hull_topology_is_valid`'s direction 2).
    let mut keys = mesh
        .triangles()
        .par_iter()
        .flat_map_iter(|&[a, b, c]| {
            [(a, b), (b, c), (c, a)].map(|(from, to)| {
                let (low, high) = if from < to { (from, to) } else { (to, from) };
                (u64::from(low) << 32) | (u64::from(high) << 1) | u64::from(from >= to)
            })
        })
        .collect::<Vec<_>>();
    keys.par_sort_unstable();
    let mut referenced = vec![false; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &index in triangle {
            referenced[index as usize] = true;
        }
    }
    keys.len() % 2 == 0
        && keys
            .par_chunks(2)
            .all(|pair| pair[0] & 1 == 0 && pair[1] == pair[0] | 1)
        && referenced.into_iter().all(|used| used)
}

/// `translated_signed_volume_sign` with the filtered sums in parallel: the
/// summation bound holds for every summation order, and undecided totals use
/// the same exact expansion.
fn translated_signed_volume_sign_parallel(mesh: &Mesh) -> i8 {
    let origin = mesh.vertices()[0].map(f64::from);
    let point = |index: u32| mesh.vertices()[index as usize].map(f64::from);
    let (determinant_sum, determinant_magnitude_sum, predicate_error_sum) = mesh
        .triangles()
        .par_iter()
        .map(|&[a, b, c]| {
            let (determinant, permanent) =
                orient3_approx_and_permanent(origin, point(a), point(b), point(c));
            (
                determinant,
                determinant.abs(),
                7.771_561_172_376_103e-16 * permanent,
            )
        })
        .reduce(
            || (0.0, 0.0, 0.0),
            |left, right| (left.0 + right.0, left.1 + right.1, left.2 + right.2),
        );
    let operations = mesh.triangle_count() as f64;
    let unit_roundoff = f64::EPSILON * 0.5;
    let scaled_roundoff = operations * unit_roundoff;
    if scaled_roundoff <= 0.125 {
        let gamma = scaled_roundoff / (1.0 - scaled_roundoff);
        let error_bound =
            2.0 * (predicate_error_sum * (1.0 + gamma) + gamma * determinant_magnitude_sum);
        if determinant_sum.abs() > error_bound {
            return if determinant_sum > 0.0 { 1 } else { -1 };
        }
    }
    translated_signed_volume_sign_exact(mesh, origin)
}

/// The GPU classification in f32, in the shader's operation order: the cells
/// of every face a point is not certified strictly inside, for points with
/// at least one cell.
#[cfg(test)]
pub(crate) fn classify_cpu(points: &[[f32; 3]], faces: &[GpuHullFace]) -> Vec<[u32; 2]> {
    points
        .par_iter()
        .enumerate()
        .filter_map(|(index, p)| {
            let norm = p[0].abs() + p[1].abs() + p[2].abs();
            let mut cells = 0;
            for face in faces {
                let [x, y, z, w] = face.plane;
                let value = x * p[0] + y * p[1] + z * p[2] - w;
                let margin = face.alpha * norm + face.beta;
                if !(value < -margin) {
                    cells |= face.cells;
                }
            }
            (cells != 0).then_some([index as u32, cells])
        })
        .collect()
}

/// Per-cell exact hulls of the survivors and the canonical assembly; `None`
/// when a GPU-side invariant fails, so the caller reruns the CPU path.
fn assemble_survivors(
    points: &[[f32; 3]],
    survivors: &[[u32; 2]],
    inner: &InnerPolytope,
    with_facets: bool,
    cell_hull: CellHull,
) -> ConvexHullResult<Option<SolidAssembly>> {
    let Some((unique, masks, simplex)) = unique_survivors(points, survivors, inner) else {
        return Ok(None);
    };
    let polygons = cell_polygons_with::<Vec<HeapCandidate>>(&unique, &masks, simplex, cell_hull)?;
    assemble_polygons_parallel(&unique, polygons, with_facets)
}

/// The survivors in coordinate order with their cells, equal coordinates
/// merged, and the inner polytope's simplex as positions in that order;
/// `None` when a simplex point is not among the survivors.
fn unique_survivors(
    points: &[[f32; 3]],
    survivors: &[[u32; 2]],
    inner: &InnerPolytope,
) -> Option<(Vec<Point3>, Vec<u32>, [usize; 4])> {
    let mut entries = survivors
        .par_iter()
        .map(|&[index, cells]| {
            let point = points[index as usize];
            (
                Point3 {
                    coordinate: point.map(|value| f64::from(canonical_zero(value))),
                    source: index as usize,
                },
                cells,
            )
        })
        .collect::<Vec<_>>();
    entries.par_sort_unstable_by(|left, right| {
        compare_3d(left.0.coordinate, right.0.coordinate)
            .then_with(|| left.0.source.cmp(&right.0.source))
    });
    // Keep the first source of equal coordinates; the GPU assigns equal
    // coordinates equal cells, the union only guards that invariant.
    let mut unique = Vec::<Point3>::with_capacity(entries.len());
    let mut masks = Vec::<u32>::with_capacity(entries.len());
    for (point, cells) in entries {
        if unique
            .last()
            .is_some_and(|last| last.coordinate == point.coordinate)
        {
            *masks.last_mut().expect("aligned with unique") |= cells;
        } else {
            unique.push(point);
            masks.push(cells);
        }
    }
    let mut simplex = [0; 4];
    for (slot, coordinate) in inner.simplex.iter().enumerate() {
        let Ok(position) =
            unique.binary_search_by(|point| compare_3d(point.coordinate, *coordinate))
        else {
            return None;
        };
        simplex[slot] = position;
    }
    Some((unique, masks, simplex))
}

/// Construction switches of the per-cell hulls. Neither changes a facet's
/// extreme perimeter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellHull {
    /// The conflict hulls track each face's farthest outside point while
    /// they assign points (`conflict_hull_fused`).
    pub(crate) fused: bool,
    /// Faces without a coplanar neighbour become facet perimeters directly.
    pub(crate) whole_face_facets: bool,
}

const CELL_HULL_FUSED: bool = true;
const CELL_HULL_WHOLE_FACE_FACETS: bool = true;

impl CellHull {
    /// The cell hulls before these switches existed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const REFERENCE: Self = Self {
        fused: false,
        whole_face_facets: false,
    };
    pub(crate) const DEFAULT: Self = Self {
        fused: CELL_HULL_FUSED,
        whole_face_facets: CELL_HULL_WHOLE_FACE_FACETS,
    };
}

/// The outward extreme perimeters of every hull facet of the `unique`
/// survivors, each from the exact hull of the cell holding its normal.
/// Cell members are survivors, mostly hull vertices, so the conflict hulls
/// run depth first, as `solid_3d` does on partition-reduced clouds.
#[cfg(test)]
fn cell_polygons(
    unique: &[Point3],
    masks: &[u32],
    simplex: [usize; 4],
) -> ConvexHullResult<Vec<Vec<usize>>> {
    cell_polygons_with::<Vec<HeapCandidate>>(unique, masks, simplex, CellHull::DEFAULT)
}

/// [`cell_polygons`] with the conflict hulls' candidate queue `Q`. The
/// queue only changes the construction order; every facet's extreme
/// perimeter, and hence the result, is the same.
fn cell_polygons_with<Q: HullCandidateQueue>(
    unique: &[Point3],
    masks: &[u32],
    simplex: [usize; 4],
    cell_hull: CellHull,
) -> ConvexHullResult<Vec<Vec<usize>>> {
    let cell_hull = |cell: usize| -> ConvexHullResult<Vec<Vec<usize>>> {
        let bit = 1_u32 << cell;
        let members = (0..unique.len())
            .filter(|&index| masks[index] & bit != 0 || simplex.contains(&index))
            .collect::<Vec<_>>();
        let local = members
            .iter()
            .map(|&index| unique[index])
            .collect::<Vec<_>>();
        let local_simplex = simplex.map(|index| {
            members
                .binary_search(&index)
                .expect("simplex points belong to every cell")
        });
        // Coplanar faces of one facet share its exact outward normal and
        // hence its cell, so facets of other cells can be dropped face
        // by face before the facet merge.
        let hull_faces = if cell_hull.fused {
            conflict_hull_fused::<Q>(&local, local_simplex)
        } else {
            conflict_hull_scheduled::<true, false, Q>(&local, local_simplex)
        };
        let faces = hull_faces
            .into_iter()
            .filter(|face| {
                let corner = |slot: usize| local[face.0[slot]].coordinate;
                facet_cell(corner(0), corner(1), corner(2)) == cell
            })
            .collect::<Vec<_>>();
        let mut polygons = Vec::new();
        let merged = if cell_hull.whole_face_facets {
            // A kept face without a coplanar neighbour among the kept faces
            // is a whole facet of this cell (its coplanar neighbours would
            // share its cell), wound outward by the construction.
            let (whole, merged) = discover_facets_split(&local, &faces);
            for mut polygon in whole {
                rotate_smallest_first(&mut polygon);
                for index in &mut polygon {
                    *index = members[*index];
                }
                polygons.push(polygon);
            }
            merged
        } else {
            discover_facets_from_faces(&local, &faces)
        };
        for key in merged {
            let Some(mut polygon) = facet_polygon(&local, key, local_simplex)? else {
                continue;
            };
            let corner = |slot: usize| local[polygon[slot]].coordinate;
            if facet_cell(corner(0), corner(1), corner(2)) != cell {
                continue;
            }
            // `members` is increasing, so the smallest-first rotation and
            // the global polygon order are unchanged by this map.
            for index in &mut polygon {
                *index = members[*index];
            }
            polygons.push(polygon);
        }
        Ok(polygons)
    };
    let per_cell = (0..CELL_COUNT)
        .into_par_iter()
        .map(cell_hull)
        .collect::<ConvexHullResult<Vec<_>>>()?;
    Ok(per_cell.into_iter().flatten().collect())
}

/// The CPU's duplicate error for a complete GPU duplicate list, if the
/// options reject duplicates.
pub(crate) fn duplicate_error(
    options: ConvexHullOptions,
    duplicates: &[[u32; 2]],
) -> Option<ConvexHullError> {
    if options.duplicates != DuplicatePointPolicy::Reject {
        return None;
    }
    duplicates
        .iter()
        .min_by_key(|pair| pair[0])
        .map(|&[index, first]| ConvexHullError::DuplicatePoint {
            index: index as usize,
            first_index: first as usize,
        })
}

/// [`super::convex_hull_3d`] from GPU survivors and the complete GPU
/// duplicate list `(index, first index)`; `None` means use the CPU path.
pub(crate) fn hull_3d_from_survivors(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    survivors: &[[u32; 2]],
    duplicates: &[[u32; 2]],
    inner: &InnerPolytope,
    disposition: Option<Vec<InputPointDisposition>>,
) -> ConvexHullResult<Option<ConvexHull3d>> {
    hull_3d_from_survivors_with(
        points,
        options,
        survivors,
        duplicates,
        inner,
        disposition,
        CellHull::DEFAULT,
    )
}

/// [`hull_3d_from_survivors`] with explicit cell-hull switches.
pub(crate) fn hull_3d_from_survivors_with(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    survivors: &[[u32; 2]],
    duplicates: &[[u32; 2]],
    inner: &InnerPolytope,
    disposition: Option<Vec<InputPointDisposition>>,
    cell_hull: CellHull,
) -> ConvexHullResult<Option<ConvexHull3d>> {
    if let Some(error) = duplicate_error(options, duplicates) {
        return Err(error);
    }
    let Some((mesh, vertex_sources, facets, triangle_facets)) =
        assemble_survivors(points, survivors, inner, true, cell_hull)?
    else {
        return Ok(None);
    };
    let mut disposition = match disposition {
        Some(disposition) if disposition.len() == points.len() => disposition,
        _ => {
            let mut disposition = Vec::new();
            reserve_exact(&mut disposition, "3D input dispositions", points.len())?;
            disposition.par_extend(
                (0..points.len())
                    .into_par_iter()
                    .map(|_| InputPointDisposition::NotHullVertex),
            );
            disposition
        }
    };
    for &[index, first] in duplicates {
        disposition[index as usize] = InputPointDisposition::DuplicateOf(first as usize);
    }
    mark_hull_sources(&mut disposition, &vertex_sources)?;
    Ok(Some(ConvexHull3d {
        geometry: ConvexHull3dGeometry::Solid(mesh),
        vertex_sources,
        input_disposition: disposition,
        facets,
        triangle_facets,
        planar_normal: None,
    }))
}

/// `convex_hull_3d(points, options).geometry` from GPU survivors; duplicate
/// rejection needs the GPU duplicate list (`None` when it was not computed
/// because duplicates merge).
pub(crate) fn hull_geometry_from_survivors(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    survivors: &[[u32; 2]],
    duplicates: Option<&[[u32; 2]]>,
    inner: &InnerPolytope,
    cell_hull: CellHull,
) -> ConvexHullResult<Option<ConvexHull3dGeometry>> {
    if let Some(error) = duplicates.and_then(|duplicates| duplicate_error(options, duplicates)) {
        return Err(error);
    }
    Ok(assemble_survivors(points, survivors, inner, false, cell_hull)?
        .map(|(mesh, ..)| ConvexHull3dGeometry::Solid(mesh)))
}

#[cfg(test)]
mod tests {
    use super::super::convex_hull_3d;
    use super::*;

    /// A bumpy UV sphere (the deformed-sphere fixture's shape).
    fn bumpy_sphere(segments: u32, rings: u32) -> Vec<[f32; 3]> {
        let mut points = vec![[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]];
        for ring in 1..rings {
            let polar = std::f32::consts::PI * ring as f32 / rings as f32;
            for segment in 0..segments {
                let azimuth = std::f32::consts::TAU * segment as f32 / segments as f32;
                let d = [
                    polar.sin() * azimuth.cos(),
                    polar.cos(),
                    polar.sin() * azimuth.sin(),
                ];
                let wave = 1.0
                    + 0.08 * (d[0] * 9.0).sin() * (d[1] * 7.0).cos()
                    + 0.04 * (d[2] * 13.0).sin();
                points.push(d.map(|v| v * wave));
            }
        }
        points
    }

    fn fibonacci_extremes(points: &[[f32; 3]], count: usize) -> Vec<usize> {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..count)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
                let r = (1.0 - z * z).sqrt();
                let t = golden * i as f64;
                let d = [r * t.cos(), r * t.sin(), z];
                (0..points.len())
                    .into_par_iter()
                    .max_by(|&l, &r| {
                        let v = |p: [f32; 3]| dot3(p.map(f64::from), d);
                        v(points[l]).total_cmp(&v(points[r]))
                    })
                    .unwrap()
            })
            .collect()
    }

    fn duplicates(points: &[[f32; 3]]) -> Vec<[u32; 2]> {
        let mut first = std::collections::HashMap::new();
        let mut pairs = Vec::new();
        for (index, p) in points.iter().enumerate() {
            let key = p.map(|v| canonical_zero(v).to_bits());
            match first.get(&key) {
                Some(&f) => pairs.push([index as u32, f]),
                None => {
                    first.insert(key, index as u32);
                }
            }
        }
        pairs
    }

    fn check(points: &[[f32; 3]], directions: usize) {
        let expected = convex_hull_3d(points, ConvexHullOptions::default()).unwrap();
        let extremes = fibonacci_extremes(points, directions);
        let inner = inner_polytope(points, extremes, true, [1.0; 3]).unwrap();
        let survivors = classify_cpu(points, &inner.faces);
        let actual = hull_3d_from_survivors(
            points,
            ConvexHullOptions::default(),
            &survivors,
            &duplicates(points),
            &inner,
            None,
        )
        .unwrap()
        .expect("survivor assembly");
        assert_eq!(actual, expected);
    }

    #[test]
    fn survivor_cells_reproduce_cpu_hull_on_deformed_sphere() {
        let points = bumpy_sphere(96, 64);
        for directions in [16, 64, 256] {
            check(&points, directions);
        }
    }

    #[test]
    fn survivor_cells_reproduce_cpu_hull_on_degenerate_inputs() {
        // A lattice cube: coplanar facets, collinear edges, interior points
        // and duplicates.
        let mut points = Vec::new();
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    points.push([x as f32 * 0.5, y as f32 * 0.5, z as f32 * 0.5 - 1.0]);
                }
            }
        }
        points.extend_from_within(10..40);
        points.push([-0.0, 0.0, -1.0]);
        for directions in [6, 26, 200] {
            check(&points, directions);
        }
        // Points on an axis-aligned box surface: normals on cell borders.
        let mut state = 0x9e37_79b9_u32;
        let mut box_points = Vec::new();
        for _ in 0..3000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let u = (state % 64) as f32 / 8.0 - 4.0;
            let v = ((state >> 8) % 64) as f32 / 8.0 - 4.0;
            let face = (state >> 20) % 6;
            box_points.push(match face {
                0 => [4.0, u, v],
                1 => [-4.0, u, v],
                2 => [u, 4.0, v],
                3 => [u, -4.0, v],
                4 => [u, v, 4.0],
                _ => [u, v, -4.0],
            });
        }
        for directions in [8, 64] {
            check(&box_points, directions);
        }
        // Octahedron with points on its facets: normals on every cell border.
        let mut octa = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for i in 0..16 {
            let t = i as f32 / 16.0;
            octa.push([t, 1.0 - t, 0.0]);
            octa.push([0.25 * t, 0.25, 0.75 - 0.25 * t]);
            octa.push([0.1 * t, 0.1 * t, 0.0]);
        }
        check(&octa, 32);
    }
}

/// Survivor census of the certified pre-filter on the hull screen's fixture
/// (the deformed sphere's vertices at Small, Medium, Huge and Giant),
/// emulated on the CPU in the GPU's two stages: coarse extremes and
/// classification of every point, then fine extremes and classification of
/// the coarse candidates. Every scale checks that the survivor assembly
/// equals `convex_hull_3d` exactly, and prints the survivor fraction against
/// the hull-vertex floor plus CPU timings of the hull of the survivors alone
/// (the "pre-filter, then exact CPU hull" plan; see
/// `benchmarks/reports/GPU_EXACT_HULL_KERNEL_DESIGN.md`). Huge and Giant are ignored
/// by default; run them with
/// `cargo test --profile correctness -p crater-mesh --features gpu --lib survivor_census -- --ignored --nocapture --test-threads 1`.
#[cfg(test)]
mod survivor_census {
    use std::collections::BinaryHeap;
    use std::time::{Duration, Instant};

    use super::super::{convex_hull_3d, convex_hull_geometry_3d};
    use super::*;

    /// The GPU's direction set (`gpu_convex::fibonacci_directions`), in f64.
    fn directions(count: usize) -> Vec<[f64; 3]> {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..count)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
                let r = (1.0 - z * z).sqrt();
                let t = golden * i as f64;
                [r * t.cos(), r * t.sin(), z]
            })
            .collect()
    }

    /// One maximizer per direction among `subset` (any input points give a
    /// valid inner polytope, so the GPU's tie rule does not matter here).
    fn extremes(points: &[[f32; 3]], subset: &[u32], count: usize) -> Vec<usize> {
        directions(count)
            .par_iter()
            .map(|&d| {
                let value = |index: u32| dot3(points[index as usize].map(f64::from), d);
                subset
                    .iter()
                    .copied()
                    .max_by(|&l, &r| value(l).total_cmp(&value(r)))
                    .unwrap() as usize
            })
            .collect()
    }

    fn duplicates(points: &[[f32; 3]]) -> Vec<[u32; 2]> {
        let mut first = std::collections::HashMap::new();
        let mut pairs = Vec::new();
        for (index, p) in points.iter().enumerate() {
            let key = p.map(|v| canonical_zero(v).to_bits());
            match first.get(&key) {
                Some(&f) => pairs.push([index as u32, f]),
                None => {
                    first.insert(key, index as u32);
                }
            }
        }
        pairs
    }

    /// Best of `runs` timings of `f` (the machine is shared, so the minimum
    /// is the least noisy estimate) and the last result.
    fn best_of<T>(runs: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
        let mut best = Duration::MAX;
        let mut last = None;
        for _ in 0..runs {
            let start = Instant::now();
            let value = f();
            best = best.min(start.elapsed());
            last = Some(value);
        }
        (best, last.unwrap())
    }

    fn ms(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1e3
    }

    fn census(scale: &str, segments: u32, rings: u32) {
        let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let points = mesh.vertices();
        let n = points.len();
        let all: Vec<u32> = (0..n as u32).collect();

        // Stage 1: coarse extremes and classification of every point.
        let coarse_extremes = extremes(points, &all, crate::gpu_convex::COARSE_DIRECTIONS);
        let coarse = inner_polytope(points, coarse_extremes, false, [1.0; 3]).unwrap();
        let candidates: Vec<u32> = classify_cpu(points, &coarse.faces)
            .into_iter()
            .map(|[index, _]| index)
            .collect();

        // Stage 2: fine extremes of the candidates, then their classification.
        let fine_extremes = extremes(points, &candidates, crate::gpu_convex::DIRECTIONS);
        let inner = inner_polytope(points, fine_extremes, true, [1.0; 3]).unwrap();
        let candidate_points: Vec<[f32; 3]> =
            candidates.iter().map(|&index| points[index as usize]).collect();
        let survivors: Vec<[u32; 2]> = classify_cpu(&candidate_points, &inner.faces)
            .into_iter()
            .map(|[local, cells]| [candidates[local as usize], cells])
            .collect();
        let memberships: u32 = survivors.iter().map(|&[_, cells]| cells.count_ones()).sum();

        // Exactness: the survivor assembly equals the CPU hull, bit for bit.
        let duplicate_pairs = duplicates(points);
        let options = ConvexHullOptions::default();
        let (cpu_full, expected) = best_of(3, || convex_hull_3d(points, options).unwrap());
        let (assembly, actual) = best_of(3, || {
            hull_3d_from_survivors(points, options, &survivors, &duplicate_pairs, &inner, None)
                .unwrap()
                .expect("survivor assembly")
        });
        assert_eq!(actual, expected, "{scale}: survivor hull differs from convex_hull_3d");
        let hull_vertices = expected.vertex_sources.len();
        assert!(survivors.len() >= hull_vertices, "{scale}: a hull vertex was discarded");

        // The "pre-filter, then exact CPU hull" plan: the plain CPU hull of the
        // survivor coordinates alone.
        let survivor_points: Vec<[f32; 3]> =
            survivors.iter().map(|&[index, _]| points[index as usize]).collect();
        let (cpu_geometry, geometry) =
            best_of(3, || convex_hull_geometry_3d(points, options).unwrap());
        let (survivor_geometry, filtered) =
            best_of(3, || convex_hull_geometry_3d(&survivor_points, options).unwrap());
        let same_geometry = filtered == geometry;

        println!(
            "census {scale}: n={n} candidates={} ({:.2}%) survivors={} ({:.2}%) \
             hull_vertices={hull_vertices} ({:.2}%) survivors/hull={:.3} \
             cell_memberships={memberships} ({:.2}/survivor) coarse_faces={} fine_faces={} \
             duplicates={} | cpu_full={:.3}ms survivor_assembly={:.3}ms \
             cpu_geometry={:.3}ms survivor_only_geometry={:.3}ms \
             survivor_geometry_equal={same_geometry}",
            candidates.len(),
            100.0 * candidates.len() as f64 / n as f64,
            survivors.len(),
            100.0 * survivors.len() as f64 / n as f64,
            100.0 * hull_vertices as f64 / n as f64,
            survivors.len() as f64 / hull_vertices as f64,
            memberships as f64 / survivors.len().max(1) as f64,
            coarse.faces.len(),
            inner.faces.len(),
            duplicate_pairs.len(),
            ms(cpu_full),
            ms(assembly),
            ms(cpu_geometry),
            ms(survivor_geometry),
        );
    }

    /// The census's emulated GPU survivors of `points` and the fine inner
    /// polytope.
    fn emulated_survivors(points: &[[f32; 3]]) -> (InnerPolytope, Vec<[u32; 2]>) {
        let all: Vec<u32> = (0..points.len() as u32).collect();
        let coarse_extremes = extremes(points, &all, crate::gpu_convex::COARSE_DIRECTIONS);
        let coarse = inner_polytope(points, coarse_extremes, false, [1.0; 3]).unwrap();
        let candidates: Vec<u32> = classify_cpu(points, &coarse.faces)
            .into_iter()
            .map(|[index, _]| index)
            .collect();
        let fine_extremes = extremes(points, &candidates, crate::gpu_convex::DIRECTIONS);
        let inner = inner_polytope(points, fine_extremes, true, [1.0; 3]).unwrap();
        let candidate_points: Vec<[f32; 3]> =
            candidates.iter().map(|&index| points[index as usize]).collect();
        let survivors = classify_cpu(&candidate_points, &inner.faces)
            .into_iter()
            .map(|[local, cells]| [candidates[local as usize], cells])
            .collect();
        (inner, survivors)
    }

    /// Stage times of the survivor assembly (best of `runs`), and why the
    /// plain geometry hull of the survivors differs from the full input's.
    fn profile(scale: &str, segments: u32, rings: u32, runs: usize) {
        let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let points = mesh.vertices();
        let options = ConvexHullOptions::default();
        let (inner, survivors) = emulated_survivors(points);
        let duplicate_pairs = duplicates(points);
        let expected = convex_hull_3d(points, options).unwrap();

        let (t_unique, unique) =
            best_of(runs, || unique_survivors(points, &survivors, &inner).unwrap());
        let (unique, masks, simplex) = unique;
        let (t_cells, polygons) =
            best_of(runs, || cell_polygons(&unique, &masks, simplex).unwrap());
        let (t_sort, _) = best_of(runs, || {
            let mut sorted = polygons.clone();
            sorted.par_sort_unstable();
            sorted.dedup();
            sorted
        });
        let (t_clone, _) = best_of(runs, || polygons.clone());

        // Interleaved A/B per round: the cell hulls' candidate queue (heap,
        // then depth first). The sorted polygons must agree exactly.
        let mut heap_ms = Vec::new();
        let mut depth_ms = Vec::new();
        for _ in 0..runs {
            let start = Instant::now();
            let mut heap =
                cell_polygons_with::<BinaryHeap<HeapCandidate>>(
                    &unique,
                    &masks,
                    simplex,
                    CellHull::DEFAULT,
                )
                .unwrap();
            heap_ms.push(ms(start.elapsed()));
            let start = Instant::now();
            let mut depth =
                cell_polygons_with::<Vec<HeapCandidate>>(
                    &unique,
                    &masks,
                    simplex,
                    CellHull::DEFAULT,
                )
                .unwrap();
            depth_ms.push(ms(start.elapsed()));
            for polygons in [&mut heap, &mut depth] {
                polygons.par_sort_unstable();
                polygons.dedup();
            }
            assert_eq!(heap, depth, "{scale}: the queue changed the polygons");
        }
        let summary = |samples: &mut Vec<f64>| {
            samples.sort_by(f64::total_cmp);
            format!("min {:.3} median {:.3}", samples[0], samples[samples.len() / 2])
        };
        println!(
            "ab {scale}: cells heap {} | cells depth-first {}",
            summary(&mut heap_ms),
            summary(&mut depth_ms),
        );
        let (t_geometry, _) = best_of(runs, || {
            assemble_polygons_parallel(&unique, polygons.clone(), false).unwrap().unwrap()
        });
        let (t_full, assembled) = best_of(runs, || {
            assemble_polygons_parallel(&unique, polygons.clone(), true).unwrap().unwrap()
        });
        let (t_valid, valid) = best_of(runs, || solid_is_valid_parallel(&assembled.0));
        assert!(valid);
        let (t_hull, actual) = best_of(runs, || {
            hull_3d_from_survivors(points, options, &survivors, &duplicate_pairs, &inner, None)
                .unwrap()
                .unwrap()
        });
        assert_eq!(actual, expected, "{scale}: survivor hull differs from convex_hull_3d");

        // The geometry-only CPU path keeps the conflict hull's own triangles
        // and order, so it differs from the canonical assembly even on the
        // complete input; it is a different output contract, not an error.
        let geometry_all = convex_hull_geometry_3d(points, options).unwrap();
        let contract_equal = geometry_all == expected.geometry;
        // Canonical remap of the survivors' plain hull: the conflict hull of
        // the unique survivors, then the canonical facet merge and assembly
        // with the original indices, equals `convex_hull_3d`.
        let faces = conflict_hull(&unique, simplex);
        let mut canonical = Vec::new();
        for key in discover_facets_from_faces(&unique, &faces) {
            if let Some(polygon) = facet_polygon(&unique, key, simplex).unwrap() {
                canonical.push(polygon);
            }
        }
        let remapped = assemble_polygons_parallel(&unique, canonical, false)
            .unwrap()
            .unwrap();
        let remap_equal = ConvexHull3dGeometry::Solid(remapped.0) == expected.geometry;
        assert!(remap_equal, "{scale}: canonical survivor hull differs");

        println!(
            "profile {scale}: survivors={} unique={} polygons={} | unique_survivors={:.3}ms \
             cell_polygons={:.3}ms polygon_sort+dedup={:.3}ms (clone {:.3}ms) \
             assemble_geometry={:.3}ms assemble_full={:.3}ms (each incl. clone) \
             solid_is_valid={:.3}ms hull_3d_from_survivors={:.3}ms | \
             geometry_only_equals_full_on_all_points={contract_equal} \
             canonical_survivor_hull_equal={remap_equal}",
            survivors.len(),
            unique.len(),
            polygons.len(),
            ms(t_unique),
            ms(t_cells),
            ms(t_sort),
            ms(t_clone),
            ms(t_geometry),
            ms(t_full),
            ms(t_valid),
            ms(t_hull),
        );
    }

    /// Wave 15 screen of the per-cell hull switches ([`CellHull`]) on the
    /// emulated survivors. CPU only; every arm's polygons and hull are
    /// compared with the reference's.
    fn cell_hull_screen(scale: &str, segments: u32, rings: u32, rounds: usize) {
        let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let points = mesh.vertices();
        let options = ConvexHullOptions::default();
        let all: Vec<u32> = (0..points.len() as u32).collect();
        let coarse_extremes = extremes(points, &all, crate::gpu_convex::COARSE_DIRECTIONS);
        let coarse = inner_polytope(points, coarse_extremes, false, [1.0; 3]).unwrap();
        let candidates: Vec<u32> = classify_cpu(points, &coarse.faces)
            .into_iter()
            .map(|[index, _]| index)
            .collect();
        let fine_extremes = extremes(points, &candidates, crate::gpu_convex::DIRECTIONS);
        let inner = inner_polytope(points, fine_extremes, true, [1.0; 3]).unwrap();
        let candidate_points: Vec<[f32; 3]> =
            candidates.iter().map(|&index| points[index as usize]).collect();
        let survivors: Vec<[u32; 2]> = classify_cpu(&candidate_points, &inner.faces)
            .into_iter()
            .map(|[local, cells]| [candidates[local as usize], cells])
            .collect();
        let expected_hull = convex_hull_3d(points, options).unwrap();
        let (unique, masks, simplex) = unique_survivors(points, &survivors, &inner).unwrap();
        let sorted = |mut polygons: Vec<Vec<usize>>| {
            polygons.par_sort_unstable();
            polygons.dedup();
            polygons
        };
        let arm = |fused, whole_face_facets| CellHull {
            fused,
            whole_face_facets,
        };
        let arms = [
            ("reference", CellHull::REFERENCE),
            ("fused farthest", arm(true, false)),
            ("whole-face facets", arm(false, true)),
            ("both", arm(true, true)),
        ];
        let cells = |cell_hull: CellHull| {
            cell_polygons_with::<Vec<HeapCandidate>>(&unique, &masks, simplex, cell_hull).unwrap()
        };
        let expected = sorted(cells(CellHull::REFERENCE));
        let duplicate_pairs = duplicates(points);
        let mut cell_ms = vec![Vec::new(); arms.len()];
        let mut host_ms = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            for step in 0..arms.len() {
                let slot = if round % 2 == 0 { step } else { arms.len() - 1 - step };
                let start = Instant::now();
                let polygons = cells(arms[slot].1);
                cell_ms[slot].push(ms(start.elapsed()));
                let start = Instant::now();
                let hull = hull_3d_from_survivors_with(
                    points,
                    options,
                    &survivors,
                    &duplicate_pairs,
                    &inner,
                    None,
                    arms[slot].1,
                )
                .unwrap()
                .expect("survivor assembly");
                host_ms[slot].push(ms(start.elapsed()));
                if round == 0 {
                    assert!(sorted(polygons) == expected, "{scale}: {} polygons differ", arms[slot].0);
                    assert!(hull == expected_hull, "{scale}: {} hull differs", arms[slot].0);
                }
            }
        }
        let memberships: u32 = masks.iter().map(|mask| mask.count_ones()).sum();
        for ((name, _), (cell, host)) in arms.iter().zip(cell_ms.iter_mut().zip(host_ms.iter_mut()))
        {
            cell.sort_by(f64::total_cmp);
            host.sort_by(f64::total_cmp);
            println!(
                "cell hull screen {scale} | {name} | survivors={} memberships={memberships} \
                 facets={} | cell_polygons min {:.3} median {:.3} ms | hull_3d_from_survivors \
                 min {:.3} median {:.3} ms ({rounds} rounds)",
                unique.len(),
                expected.len(),
                cell[0],
                cell[cell.len() / 2],
                host[0],
                host[host.len() / 2],
            );
        }
    }

    /// The cell-hull switches on every combination give the reference's
    /// hull (the screen fixtures at Small and Medium; Huge and Giant run in
    /// the ignored screen).
    #[test]
    fn cell_hull_switches_equal_the_reference() {
        cell_hull_screen("small", 32, 16, 1);
        cell_hull_screen("medium", 160, 96, 1);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn cell_hull_screen_huge_and_giant() {
        cell_hull_screen("medium", 160, 96, 41);
        cell_hull_screen("huge", 512, 512, 41);
        cell_hull_screen("giant", 1152, 1152, 21);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn survivor_profile() {
        profile("small", 32, 16, 9);
        profile("medium", 160, 96, 9);
        profile("huge", 512, 512, 7);
        profile("giant", 1152, 1152, 5);
    }

    #[test]
    fn survivor_census_small() {
        census("small", 32, 16);
    }

    #[test]
    fn survivor_census_medium() {
        census("medium", 160, 96);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn survivor_census_huge() {
        census("huge", 512, 512);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn survivor_census_giant() {
        census("giant", 1152, 1152);
    }

    /// The Minkowski screen's tool: the 12 vertices of an icosahedron of
    /// circumradius `radius` (`minkowski-gpu-screen`).
    fn icosahedron(radius: f32) -> Vec<[f32; 3]> {
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let scale = f64::from(radius) / (1.0 + phi * phi).sqrt();
        let mut points = Vec::new();
        for a in [-1.0, 1.0] {
            for b in [-phi, phi] {
                points.push([0.0, a, b]);
                points.push([a, b, 0.0]);
                points.push([b, 0.0, a]);
            }
        }
        points
            .into_iter()
            .map(|p: [f64; 3]| p.map(|v| (v * scale) as f32))
            .collect()
    }

    /// Emulated Minkowski Medium survivor set: pair sums of the Medium
    /// deformed sphere and the icosahedron, filtered by the GPU's two
    /// certified stages (emulated), sorted and deduplicated like
    /// `gpu_minkowski`'s survivor sort.
    fn minkowski_medium_survivors() -> Vec<[f32; 3]> {
        let mesh = crate::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        let tool = icosahedron(0.05);
        let candidates: Vec<[f32; 3]> = mesh
            .vertices()
            .iter()
            .flat_map(|l| {
                tool.iter()
                    .map(move |r| [l[0] + r[0], l[1] + r[1], l[2] + r[2]])
            })
            .collect();
        let (_, survivors) = emulated_survivors(&candidates);
        let mut points: Vec<[f32; 3]> = survivors
            .iter()
            .map(|&[index, _]| candidates[index as usize])
            .collect();
        points.sort_unstable_by(|l, r| {
            l.map(f64::from)
                .partial_cmp(&r.map(f64::from))
                .unwrap()
        });
        points.dedup();
        points
    }

    fn percentile(sorted: &[f64], q: f64) -> f64 {
        let rank = ((sorted.len() as f64 * q).ceil() as usize).clamp(1, sorted.len());
        sorted[rank - 1]
    }

    /// Design note section 6 step 1: the exact 26-direction Akl-Toussaint
    /// pre-filter of the serial solid path (`prefilter_solid_points`, which
    /// keeps every point's source index, so the canonical assembly is
    /// unchanged) below its 32,768-point threshold. Interleaved A/B of
    /// `convex_hull_3d` without (base) and with the filter on the Medium hull
    /// fixture and the emulated Minkowski Medium survivor set; the hulls must
    /// be equal, field for field, on every round. Also prints the base path's
    /// stage times (best of `rounds`).
    fn akl_toussaint_ab(name: &str, points: &[[f32; 3]], rounds: usize) {
        use super::super::{
            HeapCandidate, assemble_solid_owned, conflict_hull_scheduled, convex_hull_3d_with,
            discover_facets_from_faces, farthest_from_line, farthest_from_plane, prepare_3d,
            prefilter_solid_points_min, solid_is_valid,
        };
        let options = ConvexHullOptions::default();
        let expected = convex_hull_3d(points, options).unwrap();

        let (t_prepare, prepared) = best_of(rounds, || prepare_3d(points, options).unwrap());
        let unique = prepared.0;
        let last = unique.len() - 1;
        let third = farthest_from_line(&unique, 0, last).unwrap();
        let fourth = farthest_from_plane(&unique, 0, last, third).unwrap();
        let simplex = [0, last, third, fourth];
        let (t_filter, (kept, kept_simplex)) =
            best_of(rounds, || prefilter_solid_points_min(unique.clone(), simplex, 0));
        let (t_clone, _) = best_of(rounds, || unique.clone());
        let (t_conflict, faces) = best_of(rounds, || {
            conflict_hull_scheduled::<true, false, BinaryHeap<HeapCandidate>>(&unique, simplex)
        });
        let (t_conflict_kept, _) = best_of(rounds, || {
            conflict_hull_scheduled::<true, false, BinaryHeap<HeapCandidate>>(&kept, kept_simplex)
        });
        let (t_conflict_depth, _) = best_of(rounds, || {
            conflict_hull_scheduled::<true, false, Vec<HeapCandidate>>(&unique, simplex)
        });
        let (t_discover, keys) = best_of(rounds, || discover_facets_from_faces(&unique, &faces));
        let (t_assemble, assembled) = best_of(rounds, || {
            assemble_solid_owned(&unique, keys.clone(), simplex).unwrap()
        });
        let (t_keys_clone, _) = best_of(rounds, || keys.clone());
        let (t_valid, valid) = best_of(rounds, || solid_is_valid(&assembled.0));
        assert!(valid);
        println!(
            "akl-toussaint {name}: n={} unique={} kept={} ({:.1}%) hull_vertices={} | prepare {:.3} filter {:.3} conflict(all) {:.3} conflict(kept) {:.3} conflict(all, depth first) {:.3} discover {:.3} assemble {:.3} validate {:.3} ms",
            points.len(),
            unique.len(),
            kept.len(),
            100.0 * kept.len() as f64 / unique.len() as f64,
            expected.vertex_sources.len(),
            ms(t_prepare),
            (ms(t_filter) - ms(t_clone)).max(0.0),
            ms(t_conflict),
            ms(t_conflict_kept),
            ms(t_conflict_depth),
            ms(t_discover),
            (ms(t_assemble) - ms(t_keys_clone)).max(0.0),
            ms(t_valid),
        );

        // Interleaved A/B; the arm that goes first alternates per round.
        let mut base = Vec::with_capacity(rounds);
        let mut filtered = Vec::with_capacity(rounds);
        for round in 0..rounds {
            for arm in 0..2 {
                let filter = (arm + round) % 2 == 1;
                let threshold = if filter { 0 } else { usize::MAX };
                let start = Instant::now();
                let hull = convex_hull_3d_with(points, options, threshold, false).unwrap();
                let elapsed = start.elapsed().as_secs_f64() * 1e3;
                assert!(hull == expected, "{name}: filtered hull differs");
                if filter {
                    filtered.push(elapsed);
                } else {
                    base.push(elapsed);
                }
            }
        }
        // Interleaved A/B of the serial path's candidate queue: heap (base)
        // against depth first (`Vec`), no pre-filter.
        let mut depth = Vec::with_capacity(rounds);
        let mut heap = Vec::with_capacity(rounds);
        for round in 0..rounds {
            for arm in 0..2 {
                let depth_first = (arm + round) % 2 == 1;
                let start = Instant::now();
                let hull = convex_hull_3d_with(points, options, usize::MAX, depth_first).unwrap();
                let elapsed = start.elapsed().as_secs_f64() * 1e3;
                assert!(hull == expected, "{name}: depth-first hull differs");
                if depth_first {
                    depth.push(elapsed);
                } else {
                    heap.push(elapsed);
                }
            }
        }
        for (arm, samples) in [
            ("base", &mut base),
            ("filtered", &mut filtered),
            ("heap-queue", &mut heap),
            ("depth-first-queue", &mut depth),
        ] {
            samples.sort_by(f64::total_cmp);
            println!(
                "akl-toussaint {name} {arm}: rounds={} min {:.3} median {:.3} p95 {:.3} max {:.3} ms",
                samples.len(),
                samples[0],
                percentile(samples, 0.5),
                percentile(samples, 0.95),
                samples[samples.len() - 1],
            );
        }
    }

    #[test]
    fn akl_toussaint_prefilter_is_exact_below_threshold() {
        let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
        akl_toussaint_ab("small", mesh.vertices(), 3);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn akl_toussaint_medium_ab() {
        let rounds = std::env::var("AKL_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(41);
        let mesh = crate::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        akl_toussaint_ab("hull-medium", mesh.vertices(), rounds);
        akl_toussaint_ab("minkowski-medium-survivors", &minkowski_medium_survivors(), rounds);
    }
}

/// CPU reference of the flip-flop hull stage
/// (`benchmarks/reports/GPU_EXACT_HULL_KERNEL_DESIGN.md`, section 4, step 3 of
/// section 6). Every decision is an exact `orient3` sign, so the reference
/// fixes the algorithm and its round counts before any WGSL is written:
///
/// 1. an exact inner polytope `F0` (the hull of the 26 axis/diagonal
///    extremes and the solid simplex, as in `prefilter_solid_points`) and a
///    center `o` (the f32-rounded centroid of its vertices, verified strictly
///    inside every face);
/// 2. points strictly inside `F0` are dropped; every other point is inserted
///    into a star-shaped triangulated surface by its central projection from
///    `o`: a split of the triangle whose cone contains it, an edge split when
///    it lies on the plane through `o` and an edge, and a replacement of the
///    vertex on the same ray when it lies farther out (the nearer of two
///    points on a ray from an interior `o` is interior);
/// 3. rounds of flips of reflex edges whose flipped pair stays visible from
///    `o`, and flops of reflex degree-3 vertices, with a per-round
///    independent-set rule (a triangle changes at most once per round), until
///    no edge is reflex;
/// 4. the canonical assembly (`discover_facets_from_faces`,
///    `assemble_solid_owned`) of the final triangles, which must equal
///    `convex_hull_3d` field for field.
///
/// A fixed point with a reflex edge left ("stuck") is reported, not hidden:
/// the production stage would hand such inputs to the exact CPU hull.
#[cfg(test)]
mod flip_flop_reference {
    use std::collections::HashMap;
    use std::time::Instant;

    use super::super::{
        ConvexHull3dGeometry, ConvexHullOptions, Face, Point3, SolidAssembly, assemble_solid_owned,
        conflict_hull, convex_hull_3d, discover_facets_from_faces, dot3, farthest_from_line,
        farthest_from_plane, orient3, prepare_3d,
    };

    #[derive(Debug, Default)]
    struct Stats {
        seed_faces: usize,
        inserted: usize,
        edge_splits: usize,
        ray_replacements: usize,
        triangles: usize,
        rounds: usize,
        flips: usize,
        flops: usize,
        degree_flips: usize,
        stuck_reflex_edges: usize,
    }

    struct Surface<'a> {
        points: &'a [Point3],
        o: [f64; 3],
        triangles: Vec<[usize; 3]>,
        alive: Vec<bool>,
        bucket: Vec<usize>,
        edges: HashMap<(usize, usize), usize>,
    }

    impl Surface<'_> {
        fn p(&self, index: usize) -> [f64; 3] {
            self.points[index].coordinate
        }

        fn add(&mut self, triangle: [usize; 3], bucket: usize) -> usize {
            let id = self.triangles.len();
            self.triangles.push(triangle);
            self.alive.push(true);
            self.bucket.push(bucket);
            for k in 0..3 {
                let previous = self.edges.insert((triangle[k], triangle[(k + 1) % 3]), id);
                assert!(previous.is_none(), "directed edge used twice");
            }
            id
        }

        fn unlink(&mut self, id: usize) {
            let triangle = self.triangles[id];
            for k in 0..3 {
                self.edges.remove(&(triangle[k], triangle[(k + 1) % 3]));
            }
        }

        fn replace(&mut self, id: usize, triangle: [usize; 3]) {
            self.unlink(id);
            self.triangles[id] = triangle;
            for k in 0..3 {
                let previous = self.edges.insert((triangle[k], triangle[(k + 1) % 3]), id);
                assert!(previous.is_none(), "directed edge used twice");
            }
        }

        /// Flips edge `(u, v)` to the other diagonal of its quad when both
        /// new triangles face away from `o` and the new edge is not already
        /// in the surface.
        fn flip_edge(&mut self, u: usize, v: usize) -> bool {
            let (id, other) = (self.edges[&(u, v)], self.edges[&(v, u)]);
            let (t, o) = (self.triangles[id], self.triangles[other]);
            let c = t[(t.iter().position(|&x| x == u).unwrap() + 2) % 3];
            let d = o[(o.iter().position(|&x| x == u).unwrap() + 1) % 3];
            let (first, second) = ([c, u, d], [d, v, c]);
            if !self.visible(first)
                || !self.visible(second)
                || self.edges.contains_key(&(c, d))
                || self.edges.contains_key(&(d, c))
            {
                return false;
            }
            self.unlink(other);
            self.replace(id, first);
            self.triangles[other] = second;
            for e in 0..3 {
                self.edges.insert((second[e], second[(e + 1) % 3]), other);
            }
            true
        }

        fn kill(&mut self, id: usize) {
            self.unlink(id);
            self.alive[id] = false;
        }

        /// Signs of `p` against the three planes through `o` and the
        /// triangle's edges; all `>= 0` means `p` is in its (closed) cone.
        fn cone(&self, triangle: [usize; 3], p: usize) -> [i8; 3] {
            let point = self.p(p);
            [0, 1, 2].map(|k| {
                orient3(self.o, self.p(triangle[k]), self.p(triangle[(k + 1) % 3]), point)
            })
        }

        /// `orient3(a, b, c, o) < 0`: the outward triangle faces away from
        /// `o`, so the surface stays star-shaped.
        fn visible(&self, triangle: [usize; 3]) -> bool {
            orient3(
                self.p(triangle[0]),
                self.p(triangle[1]),
                self.p(triangle[2]),
                self.o,
            ) < 0
        }

        /// Whether `far` lies beyond `near` on their common ray from `o`.
        fn farther_on_ray(&self, far: usize, near: usize) -> bool {
            let (f, n) = (self.p(far), self.p(near));
            let axis = (0..3).find(|&k| n[k] != self.o[k]).expect("a vertex is not o");
            (f[axis] > n[axis]) == (n[axis] > self.o[axis])
        }

        /// The vertices around `vertex` in outward (counter-clockwise)
        /// order, and the triangles between them, starting at `start`.
        fn ring(&self, vertex: usize, start: usize) -> Option<(Vec<usize>, Vec<usize>)> {
            let mut ring = Vec::new();
            let mut ids = Vec::new();
            let mut id = start;
            loop {
                let triangle = self.triangles[id];
                let k = triangle.iter().position(|&v| v == vertex)?;
                let (next, after) = (triangle[(k + 1) % 3], triangle[(k + 2) % 3]);
                ring.push(next);
                ids.push(id);
                id = *self.edges.get(&(vertex, after))?;
                if id == start {
                    return Some((ring, ids));
                }
                if ids.len() > self.triangles.len() {
                    return None;
                }
            }
        }

        fn insert(&mut self, p: usize, buckets: &[Vec<usize>], seed: &[[usize; 3]], stats: &mut Stats) {
            let seed_face = seed
                .iter()
                .position(|&face| self.cone(face, p).iter().all(|&s| s >= 0))
                .expect("the seed cones cover every direction");
            let (id, signs) = buckets[seed_face]
                .iter()
                .copied()
                .filter(|&id| self.alive[id])
                .find_map(|id| {
                    let signs = self.cone(self.triangles[id], p);
                    signs.iter().all(|&s| s >= 0).then_some((id, signs))
                })
                .expect("the bucket tiles its seed cone");
            let triangle = self.triangles[id];
            let zeros: Vec<usize> = (0..3).filter(|&k| signs[k] == 0).collect();
            match zeros.len() {
                0 => {
                    let [a, b, c] = triangle;
                    let bucket = self.bucket[id];
                    self.replace(id, [a, b, p]);
                    self.add([b, c, p], bucket);
                    self.add([c, a, p], bucket);
                }
                1 => {
                    let k = zeros[0];
                    let (a, b, c) = (triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]);
                    let other = self.edges[&(b, a)];
                    let other_triangle = self.triangles[other];
                    let j = other_triangle.iter().position(|&v| v == b).unwrap();
                    let d = other_triangle[(j + 2) % 3];
                    let (bucket, other_bucket) = (self.bucket[id], self.bucket[other]);
                    self.unlink(other);
                    self.replace(id, [a, p, c]);
                    self.add([p, b, c], bucket);
                    self.triangles[other] = [b, p, d];
                    for e in 0..3 {
                        let t = self.triangles[other];
                        self.edges.insert((t[e], t[(e + 1) % 3]), other);
                    }
                    self.add([p, a, d], other_bucket);
                    stats.edge_splits += 1;
                }
                _ => {
                    // Two zero planes: p is on the ray through their shared
                    // vertex. Keep the farther point.
                    let shared = if zeros[1] == zeros[0] + 1 {
                        triangle[zeros[1]]
                    } else {
                        triangle[zeros[0]]
                    };
                    stats.ray_replacements += 1;
                    if self.farther_on_ray(p, shared) {
                        let ids: Vec<usize> = (0..self.triangles.len())
                            .filter(|&t| self.alive[t] && self.triangles[t].contains(&shared))
                            .collect();
                        for &t in &ids {
                            self.unlink(t);
                        }
                        for &t in &ids {
                            let triangle = self.triangles[t].map(|v| if v == shared { p } else { v });
                            self.triangles[t] = triangle;
                            for e in 0..3 {
                                self.edges.insert((triangle[e], triangle[(e + 1) % 3]), t);
                            }
                        }
                    }
                    return;
                }
            }
            stats.inserted += 1;
        }
    }

    /// Runs the reference; `None` when it gets stuck or a precondition
    /// (center strictly inside `F0`) fails.
    fn flip_flop_hull(points: &[[f32; 3]]) -> (Option<SolidAssembly>, Stats, f64) {
        let start = Instant::now();
        let mut stats = Stats::default();
        let options = ConvexHullOptions::default();
        let (unique, _) = prepare_3d(points, options).unwrap();
        let last = unique.len() - 1;
        let third = farthest_from_line(&unique, 0, last).unwrap();
        let fourth = farthest_from_plane(&unique, 0, last, third).unwrap();
        let simplex = [0, last, third, fourth];

        // 1. Seed polytope: simplex plus the 26 axis/diagonal extremes.
        let mut selected: Vec<usize> = simplex.to_vec();
        for x in -1_i8..=1 {
            for y in -1_i8..=1 {
                for z in -1_i8..=1 {
                    if x == 0 && y == 0 && z == 0 {
                        continue;
                    }
                    let d = [f64::from(x), f64::from(y), f64::from(z)];
                    let best = (0..unique.len())
                        .max_by(|&l, &r| {
                            dot3(unique[l].coordinate, d)
                                .total_cmp(&dot3(unique[r].coordinate, d))
                                .then(r.cmp(&l))
                        })
                        .unwrap();
                    selected.push(best);
                }
            }
        }
        selected.sort_unstable();
        selected.dedup();
        let local: Vec<Point3> = selected.iter().map(|&i| unique[i]).collect();
        let local_simplex = simplex.map(|i| selected.binary_search(&i).unwrap());
        let seed: Vec<[usize; 3]> = conflict_hull(&local, local_simplex)
            .into_iter()
            .map(|face| face.0.map(|i| selected[i]))
            .collect();
        stats.seed_faces = seed.len();
        let mut seed_vertices: Vec<usize> = seed.iter().flatten().copied().collect();
        seed_vertices.sort_unstable();
        seed_vertices.dedup();
        let centroid = seed_vertices
            .iter()
            .fold([0.0; 3], |acc, &i| {
                let c = unique[i].coordinate;
                [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]]
            })
            .map(|v| (v / seed_vertices.len() as f64) as f32 as f64);
        let mut surface = Surface {
            points: &unique,
            o: centroid,
            triangles: Vec::new(),
            alive: Vec::new(),
            bucket: Vec::new(),
            edges: HashMap::new(),
        };
        if !seed.iter().all(|&face| surface.visible(face)) {
            return (None, stats, start.elapsed().as_secs_f64() * 1e3);
        }
        for (index, &face) in seed.iter().enumerate() {
            surface.add(face, index);
        }

        // 2. Insertion of every point not strictly inside F0.
        let is_seed_vertex = {
            let mut mask = vec![false; unique.len()];
            for &v in &seed_vertices {
                mask[v] = true;
            }
            mask
        };
        for p in 0..unique.len() {
            if is_seed_vertex[p] {
                continue;
            }
            let strictly_inside = seed.iter().all(|face| {
                orient3(
                    unique[face[0]].coordinate,
                    unique[face[1]].coordinate,
                    unique[face[2]].coordinate,
                    unique[p].coordinate,
                ) < 0
            });
            if strictly_inside {
                continue;
            }
            let mut buckets = vec![Vec::new(); seed.len()];
            for (id, &bucket) in surface.bucket.iter().enumerate() {
                if surface.alive[id] {
                    buckets[bucket].push(id);
                }
            }
            surface.insert(p, &buckets, &seed, &mut stats);
        }

        // 3. Flip and flop rounds.
        loop {
            let mut touched = vec![false; surface.triangles.len()];
            let mut changed = false;
            let mut reflex = 0;
            for id in 0..surface.triangles.len() {
                if !surface.alive[id] || touched[id] {
                    continue;
                }
                for k in 0..3 {
                    if touched[id] {
                        break;
                    }
                    let triangle = surface.triangles[id];
                    let (u, v, c) = (triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]);
                    let other = surface.edges[&(v, u)];
                    let other_triangle = surface.triangles[other];
                    let j = other_triangle.iter().position(|&x| x == u).unwrap();
                    let d = other_triangle[(j + 1) % 3];
                    if orient3(surface.p(u), surface.p(v), surface.p(c), surface.p(d)) <= 0 {
                        continue;
                    }
                    reflex += 1;
                    if touched[other] {
                        continue;
                    }
                    let (first, second) = ([c, u, d], [d, v, c]);
                    if surface.visible(first)
                        && surface.visible(second)
                        && !surface.edges.contains_key(&(c, d))
                        && !surface.edges.contains_key(&(d, c))
                    {
                        surface.unlink(other);
                        surface.replace(id, first);
                        surface.triangles[other] = second;
                        for e in 0..3 {
                            surface.edges.insert((second[e], second[(e + 1) % 3]), other);
                        }
                        touched[id] = true;
                        touched[other] = true;
                        stats.flips += 1;
                        changed = true;
                        continue;
                    }
                    // Not flippable: flop an endpoint of degree three that
                    // lies on or below its link triangle.
                    for vertex in [u, v] {
                        let Some((ring, ids)) = surface.ring(vertex, id) else {
                            continue;
                        };
                        if ring.len() != 3 || ids.iter().any(|&t| touched[t]) {
                            continue;
                        }
                        let link = [ring[0], ring[1], ring[2]];
                        let below = orient3(
                            surface.p(link[0]),
                            surface.p(link[1]),
                            surface.p(link[2]),
                            surface.p(vertex),
                        ) <= 0;
                        if !below || !surface.visible(link) {
                            continue;
                        }
                        surface.kill(ids[1]);
                        surface.kill(ids[2]);
                        surface.replace(ids[0], link);
                        for &t in &ids {
                            touched[t] = true;
                        }
                        stats.flops += 1;
                        changed = true;
                        break;
                    }
                    if touched[id] {
                        continue;
                    }
                    // Neither: reduce the degree of the endpoint at which the
                    // quad is reflex in projection by flipping another of its
                    // edges (flip-flop's degree reduction), so that it can be
                    // flopped later. Only flips whose new edge is convex or
                    // flat, so no reflex flip undoes them.
                    for vertex in [u, v] {
                        let blocked = if vertex == u {
                            !surface.visible(first)
                        } else {
                            !surface.visible(second)
                        };
                        if !blocked {
                            continue;
                        }
                        let Some((ring, ids)) = surface.ring(vertex, id) else {
                            continue;
                        };
                        if ring.len() <= 3 {
                            continue;
                        }
                        let count = ring.len();
                        let done = (0..count).any(|i| {
                            let (t1, t2) = (ids[i], ids[(i + count - 1) % count]);
                            if touched[t1] || touched[t2] {
                                return false;
                            }
                            let (w, c, d) = (ring[i], ring[(i + 1) % count], ring[(i + count - 1) % count]);
                            let convex = orient3(
                                surface.p(c),
                                surface.p(vertex),
                                surface.p(d),
                                surface.p(w),
                            ) <= 0;
                            if convex && surface.flip_edge(vertex, w) {
                                touched[t1] = true;
                                touched[t2] = true;
                                true
                            } else {
                                false
                            }
                        });
                        if done {
                            stats.degree_flips += 1;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            stats.rounds += 1;
            if stats.rounds > 2_000 {
                stats.stuck_reflex_edges = reflex.max(1);
                break;
            }
            if !changed {
                stats.stuck_reflex_edges = reflex;
                break;
            }
        }
        stats.triangles = surface.alive.iter().filter(|&&a| a).count();
        if stats.stuck_reflex_edges > 0 {
            return (None, stats, start.elapsed().as_secs_f64() * 1e3);
        }

        // 4. Canonical assembly of the final surface.
        let faces: Vec<Face> = (0..surface.triangles.len())
            .filter(|&id| surface.alive[id])
            .map(|id| Face(surface.triangles[id]))
            .collect();
        let keys = discover_facets_from_faces(&unique, &faces);
        let assembled = assemble_solid_owned(&unique, keys, simplex).ok();
        (assembled, stats, start.elapsed().as_secs_f64() * 1e3)
    }

    /// Prints the census line; `false` only when the reference certified a
    /// surface whose assembly differs from `convex_hull_3d` (or fails); a stuck
    /// reference is reported, not an error (production falls back to the
    /// exact CPU hull there).
    fn check(name: &str, points: &[[f32; 3]]) -> bool {
        let expected = convex_hull_3d(points, ConvexHullOptions::default()).unwrap();
        let (assembled, stats, elapsed) = flip_flop_hull(points);
        let equal = assembled.as_ref().is_some_and(|(mesh, sources, facets, triangle_facets)| {
            matches!(&expected.geometry, ConvexHull3dGeometry::Solid(m) if m == mesh)
                && *sources == expected.vertex_sources
                && *facets == expected.facets
                && *triangle_facets == expected.triangle_facets
        });
        println!(
            "flip-flop {name}: n={} hull_vertices={} equal={equal} reference_ms={elapsed:.1} {stats:?}",
            points.len(),
            expected.vertex_sources.len(),
        );
        equal || stats.stuck_reflex_edges > 0
    }

    fn lattice_cube() -> Vec<[f32; 3]> {
        let mut points = Vec::new();
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    points.push([x as f32 * 0.5, y as f32 * 0.5, z as f32 * 0.5 - 1.0]);
                }
            }
        }
        points.extend_from_within(10..40);
        points.push([-0.0, 0.0, -1.0]);
        points
    }

    fn box_surface() -> Vec<[f32; 3]> {
        let mut state = 0x9e37_79b9_u32;
        let mut points = Vec::new();
        for _ in 0..3000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let u = (state % 64) as f32 / 8.0 - 4.0;
            let v = ((state >> 8) % 64) as f32 / 8.0 - 4.0;
            let face = (state >> 20) % 6;
            points.push(match face {
                0 => [4.0, u, v],
                1 => [-4.0, u, v],
                2 => [u, 4.0, v],
                3 => [u, -4.0, v],
                4 => [u, v, 4.0],
                _ => [u, v, -4.0],
            });
        }
        points
    }

    fn octahedron_with_facet_points() -> Vec<[f32; 3]> {
        let mut points = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for i in 0..16 {
            let t = i as f32 / 16.0;
            points.push([t, 1.0 - t, 0.0]);
            points.push([0.25 * t, 0.25, 0.75 - 0.25 * t]);
            points.push([0.1 * t, 0.1 * t, 0.0]);
        }
        points
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn flip_flop_reference_census() {
        let mut all = true;
        for (name, segments, rings) in [("small", 32, 16), ("medium", 160, 96)] {
            let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
            all &= check(name, mesh.vertices());
        }
        all &= check("lattice-cube", &lattice_cube());
        all &= check("box-surface", &box_surface());
        all &= check("octahedron-facet-points", &octahedron_with_facet_points());
        if std::env::var("FLIP_FLOP_HUGE").is_ok() {
            let mesh = crate::primitives::deformed_sphere(1.0, 512, 512).unwrap();
            all &= check("huge", mesh.vertices());
        }
        assert!(all, "a certified flip-flop surface differs from convex_hull_3d");
    }
}

/// Certified f32 orientation filter, written in the operation order a WGSL
/// kernel would use: the prototype building block of a GPU exact-hull stage
/// that certifies candidate facets (support tests) and edge flips (see
/// `benchmarks/reports/GPU_EXACT_HULL_KERNEL_DESIGN.md`). Returns `Some(sign)` of
/// `orient3(a, b, c, d)` (the CPU hull's sign convention) when the f32
/// determinant clears twice Shewchuk's `o3derrboundA` for f32 plus an
/// absolute term covering flush-to-zero, and `None` when the exact path must
/// decide. A fused multiply-add only removes roundings, so the bound also
/// holds where a driver contracts `x * y - z`.
///
/// Preconditions (the GPU path's power-of-two scaling provides them): finite
/// inputs with coordinate differences of magnitude at most 2^40, so no
/// product overflows. The flush-to-zero term is a first-order bound and still
/// needs a written proof before a kernel ships.
#[cfg(test)]
pub(crate) fn orient3_f32_filter(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> Option<i8> {
    const EPSILON: f32 = 5.960_464_5e-8; // 2^-24
    const RELATIVE: f32 = 2.0 * (7.0 + 56.0 * EPSILON) * EPSILON;
    const FLUSH: f32 = 3.009_265_5e-36; // 2^-118
    let ad = [a[0] - d[0], a[1] - d[1], a[2] - d[2]];
    let bd = [b[0] - d[0], b[1] - d[1], b[2] - d[2]];
    let cd = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
    let m0 = bd[1] * cd[2] - bd[2] * cd[1];
    let m1 = bd[2] * cd[0] - bd[0] * cd[2];
    let m2 = bd[0] * cd[1] - bd[1] * cd[0];
    let determinant = -(ad[0] * m0 + ad[1] * m1 + ad[2] * m2);
    let permanent = ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs()) * ad[0].abs()
        + ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs()) * ad[1].abs()
        + ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs()) * ad[2].abs();
    let largest = ad
        .iter()
        .chain(&bd)
        .chain(&cd)
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    let bound = RELATIVE * permanent + FLUSH * (1.0 + largest) * (1.0 + largest);
    if determinant > bound {
        Some(1)
    } else if -determinant > bound {
        Some(-1)
    } else {
        None
    }
}

/// The certified f32 orientation filter against the exact predicate, and its
/// undecided rate on the predicates a GPU exact-hull kernel evaluates: edge
/// flips (each hull edge's triangle against the opposite vertex of its
/// neighbour) and support tests (hull triangles against sampled survivors).
#[cfg(test)]
mod orient_filter_census {
    use super::super::{ConvexHull3dGeometry, ConvexHullOptions, convex_hull_3d};
    use super::orient3_f32_filter;
    use crate::convex::orient3_f32_for_test as orient3_exact;

    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    #[test]
    fn filter_never_disagrees_with_the_exact_sign() {
        let mut state = 0x2545_f491_u32;
        let mut decided = 0;
        let coordinate = |state: &mut u32, scale: f32| {
            (xorshift(state) % 2001) as f32 / 1000.0 * scale - scale
        };
        for round in 0..200_000 {
            let scale = [1.0e-30, 1.0e-3, 1.0, 1.0e6, 1.0e11][round % 5];
            let a = [0; 3].map(|_| coordinate(&mut state, scale));
            let b = [0; 3].map(|_| coordinate(&mut state, scale));
            let c = [0; 3].map(|_| coordinate(&mut state, scale));
            // Every third case is near-degenerate: d on the plane of a, b, c
            // up to rounding of the affine combination.
            let d = if round % 3 == 0 {
                let (s, t) = ((xorshift(&mut state) % 1000) as f32 / 999.0, 0.37_f32);
                [0, 1, 2].map(|k| a[k] + s * (b[k] - a[k]) + t * (c[k] - a[k]))
            } else {
                [0; 3].map(|_| coordinate(&mut state, scale))
            };
            let exact = orient3_exact(a, b, c, d);
            if let Some(sign) = orient3_f32_filter(a, b, c, d) {
                assert_eq!(sign, exact, "{a:?} {b:?} {c:?} {d:?}");
                decided += 1;
            }
            // Exact zeros are never certified.
            if exact == 0 {
                assert_eq!(orient3_f32_filter(a, b, c, d), None);
            }
        }
        assert!(decided > 50_000, "the filter decided only {decided} cases");
    }

    fn census(scale: &str, segments: u32, rings: u32) {
        let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let points = mesh.vertices();
        let hull = convex_hull_3d(points, ConvexHullOptions::default()).unwrap();
        let ConvexHull3dGeometry::Solid(solid) = &hull.geometry else {
            panic!("{scale}: the fixture's hull is not a solid");
        };
        let (vertices, triangles) = (solid.vertices(), solid.triangles());
        let mut opposite = std::collections::HashMap::with_capacity(triangles.len() * 3);
        for triangle in triangles {
            for k in 0..3 {
                opposite.insert((triangle[k], triangle[(k + 1) % 3]), triangle[(k + 2) % 3]);
            }
        }
        let tally = |counts: &mut [usize; 4], a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]| {
            let exact = orient3_exact(a, b, c, d);
            match orient3_f32_filter(a, b, c, d) {
                Some(sign) => {
                    assert_eq!(sign, exact, "{scale}: filter disagrees");
                    counts[0] += 1;
                }
                None if exact == 0 => counts[2] += 1,
                None => counts[1] += 1,
            }
            counts[3] += 1;
        };
        // [decided, undecided nonzero, exact zero, total]
        let mut flips = [0usize; 4];
        for triangle in triangles {
            for k in 0..3 {
                let (u, v) = (triangle[k], triangle[(k + 1) % 3]);
                if u > v {
                    continue;
                }
                let &d = opposite.get(&(v, u)).expect("closed hull");
                let [a, b, c] = triangle.map(|i| vertices[i as usize]);
                tally(&mut flips, a, b, c, vertices[d as usize]);
            }
        }
        let mut supports = [0usize; 4];
        let mut state = 0x9e37_79b9_u32;
        for triangle in triangles {
            let [a, b, c] = triangle.map(|i| vertices[i as usize]);
            for _ in 0..4 {
                let p = points[xorshift(&mut state) as usize % points.len()];
                tally(&mut supports, a, b, c, p);
            }
        }
        let rate = |counts: [usize; 4]| 100.0 * counts[1] as f64 / counts[3].max(1) as f64;
        println!(
            "orient filter {scale}: hull triangles={} | flips total={} undecided={} ({:.3}%) \
             exact_zero={} | supports total={} undecided={} ({:.3}%) exact_zero={}",
            triangles.len(),
            flips[3],
            flips[1],
            rate(flips),
            flips[2],
            supports[3],
            supports[1],
            rate(supports),
            supports[2],
        );
    }

    #[test]
    fn orient_filter_census_small_medium() {
        census("small", 32, 16);
        census("medium", 160, 96);
    }

    #[test]
    #[ignore = "seconds; run with --ignored --nocapture"]
    fn orient_filter_census_huge_giant() {
        census("huge", 512, 512);
        census("giant", 1152, 1152);
    }
}
