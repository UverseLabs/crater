use glam::{DVec3, Vec3};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceVertex {
    source_and_flags: u64,
    pub position: Vec3,
    pub barycentric: [f32; 3],
}

impl SurfaceVertex {
    const SOURCE_PRESENT: u64 = 1_u64 << 32;
    const ON_INTERSECTION: u64 = 1_u64 << 33;

    pub(crate) fn source(
        position: Vec3,
        source_vertex: u32,
        on_intersection: bool,
        barycentric: [f32; 3],
    ) -> Self {
        Self {
            source_and_flags: u64::from(source_vertex)
                | Self::SOURCE_PRESENT
                | (Self::ON_INTERSECTION * u64::from(on_intersection)),
            position,
            barycentric,
        }
    }

    fn generated(position: Vec3, on_intersection: bool, barycentric: [f32; 3]) -> Self {
        Self {
            source_and_flags: Self::ON_INTERSECTION * u64::from(on_intersection),
            position,
            barycentric,
        }
    }

    pub(crate) const fn source_vertex(self) -> Option<u32> {
        if self.source_and_flags & Self::SOURCE_PRESENT != 0 {
            Some(self.source_and_flags as u32)
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(crate) const fn on_intersection(self) -> bool {
        self.source_and_flags & Self::ON_INTERSECTION != 0
    }

    fn mark_intersection(&mut self) {
        self.source_and_flags |= Self::ON_INTERSECTION;
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceFragment {
    pub vertices: [SurfaceVertex; 3],
    /// Read by this module's tests only; the arrangement path ignores them.
    #[cfg_attr(not(test), allow(dead_code))]
    pub source_triangle: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub classification_group: u32,
}

impl SurfaceFragment {
    #[cfg(test)]
    pub fn positions(self) -> [Vec3; 3] {
        self.vertices.map(|vertex| vertex.position)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CutSegment {
    pub start: Vec3,
    pub end: Vec3,
}

/// Builds the planar straight-line arrangement induced by intersection
/// segments inside one source triangle, extracts its bounded faces, and
/// triangulates each face without moving any source or intersection vertex.
#[cfg(test)]
pub(crate) fn split_triangle(
    triangle: [Vec3; 3],
    source_indices: [u32; 3],
    source_triangle: u32,
    cuts: &[CutSegment],
    tolerance: f64,
) -> Result<Vec<SurfaceFragment>, String> {
    let mut fragments = Vec::new();
    split_triangle_into(
        triangle,
        source_indices,
        source_triangle,
        cuts,
        tolerance,
        true,
        &mut fragments,
    )?;
    Ok(fragments)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn split_triangle_into(
    triangle: [Vec3; 3],
    source_indices: [u32; 3],
    source_triangle: u32,
    cuts: &[CutSegment],
    tolerance: f64,
    group_connected_regions: bool,
    fragments: &mut Vec<SurfaceFragment>,
) -> Result<(), String> {
    let edge_a = dvec3(triangle[1]) - dvec3(triangle[0]);
    let edge_b = dvec3(triangle[2]) - dvec3(triangle[0]);
    let edge_c = dvec3(triangle[2]) - dvec3(triangle[1]);
    let normal = scaled_cross(edge_a, edge_b);
    if triangle_is_collinear_relative(edge_a, edge_b, edge_c) {
        fragments.push(SurfaceFragment {
            vertices: std::array::from_fn(|corner| {
                SurfaceVertex::source(
                    triangle[corner],
                    source_indices[corner],
                    false,
                    one_hot(corner),
                )
            }),
            source_triangle,
            classification_group: 0,
        });
        return Ok(());
    }
    if cuts.is_empty() {
        // Spade's single bounded face is emitted in this cyclic order. Keep
        // that established order so downstream deterministic repair tie-breaks
        // remain bit-for-bit stable while skipping the empty arrangement.
        fragments.push(SurfaceFragment {
            vertices: [2, 0, 1].map(|corner| {
                SurfaceVertex::source(
                    triangle[corner],
                    source_indices[corner],
                    false,
                    one_hot(corner),
                )
            }),
            source_triangle,
            classification_group: 0,
        });
        return Ok(());
    }
    let projection = Projection::new(normal);
    if cuts.len() == 1
        && split_boundary_chord(
            triangle,
            source_indices,
            source_triangle,
            cuts[0],
            projection,
            tolerance,
            normal,
            fragments,
        )
        .map_err(|error| {
            format!(
                "source triangle {source_triangle} {triangle:?} with boundary chord {:?}: {error}",
                cuts[0]
            )
        })?
    {
        // The chord fast path constructs both sides directly from the source
        // triangle boundary, so they partition the original by construction.
        // The general constrained triangulator below keeps its area audit.
        return Ok(());
    }
    let mut arrangement = Arrangement::new(triangle, source_indices, projection, tolerance);
    let mut cut_edges = Vec::with_capacity(cuts.len());
    for cut in cuts {
        let start = arrangement.insert(cut.start);
        let end = arrangement.insert(cut.end);
        if start != end {
            cut_edges.push((start, end));
        }
    }

    let mut constraints = vec![(0, 1), (1, 2), (0, 2)];
    constraints.extend(cut_edges);
    arrangement.insert_constraint_crossings(&constraints);
    // Split every constraint at every arrangement vertex that lies on it,
    // including interior crossings inserted by the planarization pass.
    for (constraint_index, (start, end)) in constraints.into_iter().enumerate() {
        arrangement.connect_through_vertices(
            start,
            end,
            (constraint_index < 3).then_some(constraint_index),
        );
    }
    let triangulated = arrangement
        .triangulate(group_connected_regions)
        .map_err(|error| {
            format!(
                "source triangle {source_triangle} {triangle:?} with {} cuts {cuts:?}: {error}",
                cuts.len()
            )
        })?;
    if triangulated.is_empty() {
        return Err("intersection constraints did not form bounded triangle fragments".into());
    }
    validate_triangulated_area(&triangulated, &arrangement).map_err(|error| {
        format!(
            "source triangle {source_triangle} {triangle:?} with {} cuts {cuts:?}: {error}",
            cuts.len()
        )
    })?;
    for TriangulatedFace {
        indices,
        classification_group,
    } in triangulated
    {
        let mut vertices = indices.map(|index| arrangement.points[index].vertex);
        let edge_a = dvec3(vertices[1].position) - dvec3(vertices[0].position);
        let edge_b = dvec3(vertices[2].position) - dvec3(vertices[0].position);
        let fragment_normal = scaled_cross(edge_a, edge_b);
        let materialized_collinear = edges_are_collinear_relative(edge_a, edge_b);
        validate_materialized_face(
            indices.map(|index| arrangement.points[index]),
            arrangement.projection,
            materialized_collinear,
        )
        .map_err(|error| {
            format!(
                "source triangle {source_triangle} {triangle:?} materialized face {indices:?} with {} cuts {cuts:?}: {error}",
                cuts.len()
            )
        })?;
        if materialized_collinear {
            continue;
        }
        if fragment_normal.dot(normal) < 0.0 {
            vertices.swap(1, 2);
        }
        fragments.push(SurfaceFragment {
            vertices,
            source_triangle,
            classification_group,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct TaggedVertex {
    vertex: SurfaceVertex,
    projected: Vec2d,
    projection_error_budget: f64,
    source_boundary_mask: u8,
    endpoints: u8,
}

#[allow(clippy::too_many_arguments)]
fn split_boundary_chord(
    triangle: [Vec3; 3],
    source_indices: [u32; 3],
    source_triangle: u32,
    cut: CutSegment,
    projection: Projection,
    tolerance: f64,
    normal: DVec3,
    fragments: &mut Vec<SurfaceFragment>,
) -> Result<bool, String> {
    let projected_triangle = triangle.map(|point| projection.project(point));
    let mut corners: [TaggedVertex; 3] = std::array::from_fn(|corner| TaggedVertex {
        vertex: SurfaceVertex::source(
            triangle[corner],
            source_indices[corner],
            false,
            one_hot(corner),
        ),
        projected: projected_triangle[corner],
        projection_error_budget: 0.0,
        source_boundary_mask: [0b101, 0b011, 0b110][corner],
        endpoints: 0,
    });
    let mut edge_points = [[None; 2]; 3];
    let mut edge_point_counts = [0_usize; 3];

    for (endpoint, position) in [cut.start, cut.end].into_iter().enumerate() {
        let tag = 1_u8 << endpoint;
        let projected = projection.project(position);
        let boundary_line_mask =
            source_boundary_line_mask(projected, projected_triangle, tolerance);
        if let Some(corner) = projected_triangle
            .iter()
            .enumerate()
            .position(|(corner, &point)| {
                let corner_mask = [0b101, 0b011, 0b110][corner];
                point.distance(projected)
                    <= tolerance + projected_f32_input_uncertainty(point, projected)
                    && corner_mask & boundary_line_mask != 0
            })
        {
            corners[corner].vertex.mark_intersection();
            corners[corner].endpoints |= tag;
            continue;
        }

        let mut boundary_edge = None;
        for edge in 0..3 {
            let a = projected_triangle[edge];
            let b = projected_triangle[(edge + 1) % 3];
            let direction = b - a;
            let length_squared = direction.length_squared();
            if length_squared <= tolerance * tolerance {
                continue;
            }
            let t = (projected - a).dot(direction) / length_squared;
            let closest = a + direction * t;
            let distance = closest.distance(projected);
            if (0.0..=1.0).contains(&t)
                && distance <= tolerance
                && boundary_edge.is_none_or(|(_, best_distance)| distance < best_distance)
            {
                boundary_edge = Some((edge, distance));
            }
        }
        let Some((edge, _)) = boundary_edge else {
            return Ok(false);
        };
        let a = projected_triangle[edge];
        let direction = projected_triangle[(edge + 1) % 3] - a;
        let t = (projected - a).dot(direction) / direction.length_squared();
        let snapped = a + direction * t;
        let point_count = &mut edge_point_counts[edge];
        if *point_count == edge_points[edge].len() {
            return Ok(false);
        }
        edge_points[edge][*point_count] = Some((
            t,
            TaggedVertex {
                vertex: SurfaceVertex::generated(
                    position,
                    true,
                    barycentric_2d(projected, projected_triangle),
                ),
                projected: snapped,
                projection_error_budget: tolerance,
                source_boundary_mask: 1_u8 << edge,
                endpoints: tag,
            },
        ));
        *point_count += 1;
    }

    let mut boundary = [corners[0]; 5];
    let mut boundary_count = 0;
    for edge in 0..3 {
        boundary[boundary_count] = corners[edge];
        boundary_count += 1;
        if edge_point_counts[edge] == 2
            && edge_points[edge][0].unwrap().0 > edge_points[edge][1].unwrap().0
        {
            edge_points[edge].swap(0, 1);
        }
        for point in edge_points[edge][..edge_point_counts[edge]]
            .iter()
            .flatten()
        {
            boundary[boundary_count] = point.1;
            boundary_count += 1;
        }
    }
    let boundary = &boundary[..boundary_count];
    let Some(start) = boundary.iter().position(|vertex| vertex.endpoints & 1 != 0) else {
        return Ok(false);
    };
    let Some(end) = boundary.iter().position(|vertex| vertex.endpoints & 2 != 0) else {
        return Ok(false);
    };
    if start == end {
        return Ok(false);
    }

    let fragment_start = fragments.len();
    fragments.reserve(boundary.len().saturating_sub(2));
    let result = triangulate_boundary_chain(
        boundary,
        start,
        end,
        source_triangle,
        0,
        projection,
        normal,
        fragments,
    )
    .and_then(|()| {
        triangulate_boundary_chain(
            boundary,
            end,
            start,
            source_triangle,
            1,
            projection,
            normal,
            fragments,
        )
    });
    if let Err(error) = result {
        fragments.truncate(fragment_start);
        return Err(error);
    }
    Ok(fragments.len() != fragment_start)
}

fn source_boundary_line_mask(point: Vec2d, triangle: [Vec2d; 3], tolerance: f64) -> u8 {
    let mut mask = 0_u8;
    for (edge, (start, end)) in [(0, 1), (1, 2), (0, 2)].into_iter().enumerate() {
        let a = triangle[start];
        let direction = triangle[end] - a;
        let length_squared = direction.length_squared();
        if length_squared <= tolerance * tolerance {
            continue;
        }
        let t = (point - a).dot(direction) / length_squared;
        let closest = a + direction * t;
        if closest.distance(point) <= tolerance {
            mask |= 1_u8 << edge;
        }
    }
    mask
}

#[allow(clippy::too_many_arguments)]
fn triangulate_boundary_chain(
    boundary: &[TaggedVertex],
    start: usize,
    end: usize,
    source_triangle: u32,
    classification_group: u32,
    projection: Projection,
    normal: DVec3,
    fragments: &mut Vec<SurfaceFragment>,
) -> Result<(), String> {
    let root = boundary[start];
    let mut previous = (start + 1) % boundary.len();
    while previous != end {
        let next = (previous + 1) % boundary.len();
        push_oriented_fragment(
            [root, boundary[previous], boundary[next]],
            source_triangle,
            classification_group,
            projection,
            normal,
            fragments,
        )?;
        previous = next;
    }
    Ok(())
}

fn push_oriented_fragment(
    points: [TaggedVertex; 3],
    source_triangle: u32,
    classification_group: u32,
    projection: Projection,
    normal: DVec3,
    fragments: &mut Vec<SurfaceFragment>,
) -> Result<(), String> {
    let mut vertices = points.map(|point| point.vertex);
    let edge_a = dvec3(vertices[1].position) - dvec3(vertices[0].position);
    let edge_b = dvec3(vertices[2].position) - dvec3(vertices[0].position);
    let fragment_normal = scaled_cross(edge_a, edge_b);
    let materialized_collinear = edges_are_collinear_relative(edge_a, edge_b);
    validate_materialized_face(
        points.map(|point| Point {
            projected: point.projected,
            vertex: point.vertex,
            projection_error_budget: point.projection_error_budget,
            source_boundary_mask: point.source_boundary_mask,
        }),
        projection,
        materialized_collinear,
    )
    .map_err(|error| format!("boundary-chain face {points:?}: {error}"))?;
    if points[0].source_boundary_mask
        & points[1].source_boundary_mask
        & points[2].source_boundary_mask
        != 0
    {
        return Ok(());
    }
    if materialized_collinear {
        return Ok(());
    }
    if fragment_normal.dot(normal) < 0.0 {
        vertices.swap(1, 2);
    }
    fragments.push(SurfaceFragment {
        vertices,
        source_triangle,
        classification_group,
    });
    Ok(())
}

fn projected_face_area(indices: [usize; 3], points: &[Point]) -> f64 {
    orient_2d(
        points[indices[0]].projected,
        points[indices[1]].projected,
        points[indices[2]].projected,
    )
    .abs()
}

fn projected_reconstruction_budget(source: [Vec3; 3], projection: Projection) -> f64 {
    let coordinate_scale = source
        .into_iter()
        .map(|point| projection.project(point))
        .flat_map(|point| [point.x.abs(), point.y.abs()])
        .fold(0.0_f64, f64::max);
    // The reconstructed crossing uses three f32 barycentric weights, three
    // f32 products, and two f32 additions per coordinate. This deliberately
    // conservative gamma bound also covers the tiny-weight cleanup in
    // `barycentric_2d`; it is a construction bound, not an observed-error
    // allowance.
    coordinate_scale * (32.0 * f64::from(f32::EPSILON) + 4.0e-12)
        + f64::from(f32::from_bits(1)) * 32.0
}

fn projected_f32_input_uncertainty(left: Vec2d, right: Vec2d) -> f64 {
    let coordinate_scale = left
        .x
        .abs()
        .max(left.y.abs())
        .max(right.x.abs())
        .max(right.y.abs());
    // Each endpoint coordinate originated as f32. Two independently rounded
    // coordinates can differ from their exact values in opposite directions;
    // two epsilons conservatively bound that 2D endpoint uncertainty.
    coordinate_scale * f64::from(f32::EPSILON) * 2.0 + f64::from(f32::from_bits(1)) * 2.0
}

fn floating_guard(scale: f64) -> f64 {
    scale.abs() * f64::EPSILON * 64.0 + f64::MIN_POSITIVE
}

fn validate_materialized_face(
    points: [Point; 3],
    projection: Projection,
    materialized_collinear: bool,
) -> Result<(), String> {
    let ideal = points.map(|point| point.projected);
    let materialized = points.map(|point| projection.project(point.vertex.position));
    let errors = std::array::from_fn::<_, 3, _>(|index| materialized[index] - ideal[index]);
    for index in 0..3 {
        let displacement = errors[index].length_squared().sqrt();
        let guard = floating_guard(
            materialized[index]
                .length_squared()
                .sqrt()
                .max(ideal[index].length_squared().sqrt()),
        );
        if displacement > points[index].projection_error_budget + guard {
            return Err(format!(
                "materialized point {index} moved {displacement:.12e} from its planar arrangement, exceeding construction budget {:.12e}",
                points[index].projection_error_budget
            ));
        }
    }

    let u = ideal[1] - ideal[0];
    let v = ideal[2] - ideal[0];
    let d1 = errors[1] - errors[0];
    let d2 = errors[2] - errors[0];
    let ideal_twice_area = u.cross(v);
    let materialized_twice_area =
        (materialized[1] - materialized[0]).cross(materialized[2] - materialized[0]);
    let perturbation_bound = u.length_squared().sqrt() * d2.length_squared().sqrt()
        + v.length_squared().sqrt() * d1.length_squared().sqrt()
        + d1.length_squared().sqrt() * d2.length_squared().sqrt();
    let guard = floating_guard(
        ideal_twice_area
            .abs()
            .max(materialized_twice_area.abs())
            .max(u.length_squared().sqrt() * v.length_squared().sqrt())
            .max(perturbation_bound),
    );
    let collapse_bound = perturbation_bound + guard;
    if (materialized_twice_area - ideal_twice_area).abs() > collapse_bound {
        return Err(format!(
            "materialized face area differs from its planar arrangement by {:.12e}, exceeding perturbation bound {collapse_bound:.12e}",
            (materialized_twice_area - ideal_twice_area).abs()
        ));
    }
    if materialized_collinear {
        if ideal_twice_area.abs() > collapse_bound {
            return Err(format!(
                "materialized collinear face drops planar area {:.12e}, exceeding perturbation bound {collapse_bound:.12e}",
                ideal_twice_area.abs()
            ));
        }
        return Ok(());
    }
    if ideal_twice_area * materialized_twice_area < 0.0 && ideal_twice_area.abs() > collapse_bound {
        return Err(format!(
            "materialized face reverses planar orientation with area {:.12e} above perturbation bound {collapse_bound:.12e}",
            ideal_twice_area.abs()
        ));
    }
    Ok(())
}

fn validate_triangulated_area(
    faces: &[TriangulatedFace],
    arrangement: &Arrangement,
) -> Result<(), String> {
    let source_area = orient_2d(
        arrangement.triangle[0],
        arrangement.triangle[1],
        arrangement.triangle[2],
    )
    .abs();
    let mut face_area = 0.0;
    let mut compensation = 0.0;
    let mut face_edges = Vec::<(usize, usize)>::with_capacity(faces.len().saturating_mul(3));
    for face in faces {
        let area = projected_face_area(face.indices, &arrangement.points);
        let corrected = area - compensation;
        let next = face_area + corrected;
        compensation = (next - face_area) - corrected;
        face_area = next;
        for edge in [
            ordered_edge(face.indices[0], face.indices[1]),
            ordered_edge(face.indices[1], face.indices[2]),
            ordered_edge(face.indices[2], face.indices[0]),
        ] {
            face_edges.push(edge);
        }
    }
    if (source_area - face_area).abs() > source_area * 1.0e-9 {
        return Err(format!(
            "triangulated arrangement covers area {face_area:.12e}, expected {source_area:.12e}"
        ));
    }
    face_edges.sort_unstable();
    let mut edge_incidence = Vec::<((usize, usize), usize)>::new();
    let mut start = 0;
    while start < face_edges.len() {
        let edge = face_edges[start];
        let mut end = start + 1;
        while end < face_edges.len() && face_edges[end] == edge {
            end += 1;
        }
        edge_incidence.push((edge, end - start));
        start = end;
    }
    let mut boundary_edges = arrangement.boundary_edges.clone();
    boundary_edges.sort_unstable();
    boundary_edges.dedup();
    for &boundary in &boundary_edges {
        let count = edge_incidence
            .binary_search_by_key(&boundary, |&(edge, _)| edge)
            .map_or(0, |index| edge_incidence[index].1);
        if count != 1 {
            return Err(format!(
                "triangulated arrangement boundary edge {boundary:?} has incidence {count}, expected 1; faces {faces:?}; points {:?}",
                arrangement.points
            ));
        }
    }
    for &(edge, count) in &edge_incidence {
        let expected = if boundary_edges.binary_search(&edge).is_ok() {
            1
        } else {
            2
        };
        if count != expected {
            return Err(format!(
                "triangulated arrangement edge {edge:?} has incidence {count}, expected {expected}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
fn validate_fragment_area(
    fragments: &[SurfaceFragment],
    triangle_2d: [Vec2d; 3],
    projection: Projection,
) -> Result<(), String> {
    let source_area = orient_2d(triangle_2d[0], triangle_2d[1], triangle_2d[2]).abs();
    let fragment_area: f64 = fragments
        .iter()
        .map(|fragment| {
            let points = fragment.positions().map(|point| projection.project(point));
            orient_2d(points[0], points[1], points[2]).abs()
        })
        .sum();
    // Input positions and generated endpoints are f32, and summing several
    // reconstructed fragments compounds their rounding. Keep the audit
    // relative to the source area instead of imposing an absolute unit scale;
    // one part in ten thousand remains far below a missing geometric fragment.
    let area_tolerance = source_area * 1.0e-4;
    if (source_area - fragment_area).abs() > area_tolerance {
        return Err(format!(
            "split fragments cover area {fragment_area:.12e}, expected {source_area:.12e}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Point {
    projected: Vec2d,
    vertex: SurfaceVertex,
    projection_error_budget: f64,
    source_boundary_mask: u8,
}

struct Arrangement {
    points: Vec<Point>,
    edges: Vec<(usize, usize)>,
    boundary_edges: Vec<(usize, usize)>,
    projection: Projection,
    tolerance: f64,
    triangle: [Vec2d; 3],
}

#[derive(Debug)]
struct TriangulatedFace {
    indices: [usize; 3],
    classification_group: u32,
}

impl Arrangement {
    fn new(
        triangle: [Vec3; 3],
        source_indices: [u32; 3],
        projection: Projection,
        tolerance: f64,
    ) -> Self {
        let projected_triangle = triangle.map(|point| projection.project(point));
        Self {
            points: (0..3)
                .map(|corner| Point {
                    projected: projection.project(triangle[corner]),
                    vertex: SurfaceVertex::source(
                        triangle[corner],
                        source_indices[corner],
                        false,
                        one_hot(corner),
                    ),
                    projection_error_budget: 0.0,
                    source_boundary_mask: [0b101, 0b011, 0b110][corner],
                })
                .collect(),
            edges: Vec::new(),
            boundary_edges: Vec::new(),
            projection,
            tolerance,
            triangle: projected_triangle,
        }
    }

    fn insert(&mut self, position: Vec3) -> usize {
        let materialized = self.projection.project(position);
        let (projected, source_boundary_mask) = self.snap_to_triangle_boundary(materialized);
        let projection_error_budget = if projected == materialized {
            0.0
        } else {
            self.tolerance
        };
        self.insert_projected(
            projected,
            position,
            barycentric_2d(materialized, self.triangle),
            projection_error_budget,
            source_boundary_mask,
        )
    }

    fn snap_to_triangle_boundary(&self, projected: Vec2d) -> (Vec2d, u8) {
        let mut best = None;
        for edge in 0..3 {
            let start = self.triangle[edge];
            let direction = self.triangle[(edge + 1) % 3] - start;
            let length_squared = direction.length_squared();
            if length_squared <= self.tolerance * self.tolerance {
                continue;
            }
            let t = (projected - start).dot(direction) / length_squared;
            let closest = start + direction * t.clamp(0.0, 1.0);
            let distance = projected.distance(closest);
            if distance <= self.tolerance
                && best.is_none_or(|(_, best_distance, _)| distance < best_distance)
            {
                best = Some((closest, distance, 1_u8 << edge));
            }
        }
        best.map_or((projected, 0), |(snapped, _, boundary_mask)| {
            (snapped, boundary_mask)
        })
    }

    fn insert_projected(
        &mut self,
        projected: Vec2d,
        position: Vec3,
        barycentric: [f32; 3],
        projection_error_budget: f64,
        source_boundary_mask: u8,
    ) -> usize {
        if let Some(index) = self.points.iter().position(|point| {
            let boundary_compatible = source_boundary_mask == 0
                || point.source_boundary_mask == 0
                || point.source_boundary_mask & source_boundary_mask != 0;
            let corner_uncertainty = if source_boundary_mask != 0
                && point.vertex.source_vertex().is_some()
                && point.source_boundary_mask & source_boundary_mask != 0
            {
                projected_f32_input_uncertainty(point.projected, projected)
            } else {
                0.0
            };
            boundary_compatible
                && point.projected.distance(projected) <= self.tolerance + corner_uncertainty
        }) {
            if source_boundary_mask != 0 && self.points[index].source_boundary_mask == 0 {
                self.points[index].projected = projected;
                self.points[index].projection_error_budget = self.points[index]
                    .projection_error_budget
                    .max(projection_error_budget);
            }
            self.points[index].source_boundary_mask |= source_boundary_mask;
            self.points[index].vertex.mark_intersection();
            return index;
        }
        let index = self.points.len();
        self.points.push(Point {
            projected,
            vertex: SurfaceVertex::generated(position, true, barycentric),
            projection_error_budget,
            source_boundary_mask,
        });
        index
    }

    fn insert_constraint_crossings(&mut self, constraints: &[(usize, usize)]) {
        let mut crossings = Vec::new();
        for (left_index, &(left_start, left_end)) in constraints.iter().enumerate() {
            let left_a = self.points[left_start].projected;
            let left_b = self.points[left_end].projected;
            for &(right_start, right_end) in &constraints[left_index + 1..] {
                if left_start == right_start
                    || left_start == right_end
                    || left_end == right_start
                    || left_end == right_end
                {
                    continue;
                }
                let right_a = self.points[right_start].projected;
                let right_b = self.points[right_end].projected;
                if let Some(crossing) =
                    segment_crossing(left_a, left_b, right_a, right_b, self.tolerance)
                {
                    crossings.push(crossing);
                }
            }
        }

        let source =
            [self.points[0], self.points[1], self.points[2]].map(|point| point.vertex.position);
        let reconstruction_budget = projected_reconstruction_budget(source, self.projection);
        for crossing in crossings {
            let (crossing, source_boundary_mask) = self.snap_to_triangle_boundary(crossing);
            let barycentric = barycentric_2d(crossing, self.triangle);
            let position = source[0] * barycentric[0]
                + source[1] * barycentric[1]
                + source[2] * barycentric[2];
            self.insert_projected(
                crossing,
                position,
                barycentric,
                reconstruction_budget.max(if source_boundary_mask == 0 {
                    0.0
                } else {
                    self.tolerance
                }),
                source_boundary_mask,
            );
        }
    }

    fn connect_through_vertices(
        &mut self,
        start: usize,
        end: usize,
        source_boundary: Option<usize>,
    ) {
        let a = self.points[start].projected;
        let b = self.points[end].projected;
        let direction = b - a;
        let length_squared = direction.length_squared();
        if length_squared <= self.tolerance * self.tolerance {
            return;
        }
        let mut on_segment: Vec<(f64, usize)> = self
            .points
            .iter()
            .enumerate()
            .filter_map(|(index, point)| {
                let offset = point.projected - a;
                let t = offset.dot(direction) / length_squared;
                let closest = a + direction * t;
                let on_line = source_boundary.map_or_else(
                    || closest.distance(point.projected) <= self.tolerance,
                    |boundary| point.source_boundary_mask & (1_u8 << boundary) != 0,
                );
                ((0.0..=1.0).contains(&t) && on_line).then_some((t, index))
            })
            .collect();
        on_segment.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        on_segment.dedup_by_key(|entry| entry.1);
        for pair in on_segment.windows(2) {
            let edge = ordered_edge(pair[0].1, pair[1].1);
            if edge.0 != edge.1 && !self.edges.contains(&edge) {
                self.edges.push(edge);
            }
            if source_boundary.is_some() && edge.0 != edge.1 && !self.boundary_edges.contains(&edge)
            {
                self.boundary_edges.push(edge);
            }
        }
    }

    fn triangulate(&self, group_connected_regions: bool) -> Result<Vec<TriangulatedFace>, String> {
        let mut cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
        let mut handles = Vec::with_capacity(self.points.len());
        let mut point_by_handle = Vec::with_capacity(self.points.len());
        for (index, point) in self.points.iter().enumerate() {
            let handle = cdt
                .insert(Point2::new(point.projected.x, point.projected.y))
                .map_err(|error| format!("could not insert local Surface vertex: {error:?}"))?;
            if handle.index() >= point_by_handle.len() {
                point_by_handle.resize(handle.index() + 1, usize::MAX);
            }
            if point_by_handle[handle.index()] == usize::MAX {
                point_by_handle[handle.index()] = index;
            }
            handles.push(handle);
        }
        for &(start, end) in &self.edges {
            let from = handles[start];
            let to = handles[end];
            if from == to || cdt.exists_constraint(from, to) {
                continue;
            }
            if !cdt.can_add_constraint(from, to) {
                return Err("local Surface constraints cross away from a shared vertex".into());
            }
            cdt.add_constraint(from, to);
        }

        let mut triangles = Vec::with_capacity(cdt.num_inner_faces());
        for face in cdt.inner_faces() {
            let indices = face.vertices().map(|vertex| {
                let index = point_by_handle[vertex.fix().index()];
                debug_assert_ne!(index, usize::MAX);
                index
            });
            if indices[0] == indices[1] || indices[1] == indices[2] || indices[2] == indices[0] {
                continue;
            }
            if self.points[indices[0]].source_boundary_mask
                & self.points[indices[1]].source_boundary_mask
                & self.points[indices[2]].source_boundary_mask
                != 0
            {
                // All three ideal points lie on the same source edge. Spade
                // can expose this zero-area boundary chain as an inner face
                // because its f64 coordinates are not symbolically exact.
                continue;
            }
            let a = self.points[indices[0]].projected;
            let edge_a = self.points[indices[1]].projected - a;
            let edge_b = self.points[indices[2]].projected - a;
            let area_scale = edge_a.length_squared().sqrt() * edge_b.length_squared().sqrt();
            if edge_a.cross(edge_b).abs() <= floating_guard(area_scale) {
                // A point snapped to an ideal source boundary can still be a
                // few f64 operations away from exact collinearity. Spade may
                // expose the resulting numerical sliver as an inner face;
                // it has no area in the intended planar arrangement.
                continue;
            }
            let centroid = (self.points[indices[0]].projected
                + self.points[indices[1]].projected
                + self.points[indices[2]].projected)
                * (1.0 / 3.0);
            if point_in_triangle_inclusive(centroid, self.triangle, self.tolerance) {
                triangles.push(indices);
            }
        }
        if !group_connected_regions {
            return Ok(triangles
                .into_iter()
                .enumerate()
                .map(|(classification_group, indices)| TriangulatedFace {
                    indices,
                    classification_group: classification_group as u32,
                })
                .collect());
        }
        let mut parents = (0..triangles.len()).collect::<Vec<_>>();
        let mut unmatched_edges = Vec::<((usize, usize), usize)>::new();
        for (fragment, triangle) in triangles.iter().enumerate() {
            for edge in [
                ordered_edge(triangle[0], triangle[1]),
                ordered_edge(triangle[1], triangle[2]),
                ordered_edge(triangle[2], triangle[0]),
            ] {
                if self.edges.contains(&edge) {
                    continue;
                }
                if let Some((position, &(_, neighbor))) = unmatched_edges
                    .iter()
                    .enumerate()
                    .find(|(_, (candidate, _))| *candidate == edge)
                {
                    union_fragment_components(&mut parents, fragment, neighbor);
                    unmatched_edges.swap_remove(position);
                } else {
                    unmatched_edges.push((edge, fragment));
                }
            }
        }
        let mut group_by_root = vec![u32::MAX; triangles.len()];
        let mut next_group = 0_u32;
        let mut grouped = triangles
            .into_iter()
            .enumerate()
            .map(|(fragment, indices)| {
                let root = fragment_component_root(&mut parents, fragment);
                let classification_group = if group_by_root[root] == u32::MAX {
                    let group = next_group;
                    next_group += 1;
                    group_by_root[root] = group;
                    group
                } else {
                    group_by_root[root]
                };
                TriangulatedFace {
                    indices,
                    classification_group,
                }
            })
            .collect::<Vec<_>>();
        grouped.sort_by_key(|face| face.classification_group);
        Ok(grouped)
    }
}

fn fragment_component_root(parents: &mut [usize], mut fragment: usize) -> usize {
    let mut root = fragment;
    while parents[root] != root {
        root = parents[root];
    }
    while parents[fragment] != fragment {
        let next = parents[fragment];
        parents[fragment] = root;
        fragment = next;
    }
    root
}

fn union_fragment_components(parents: &mut [usize], left: usize, right: usize) {
    let left = fragment_component_root(parents, left);
    let right = fragment_component_root(parents, right);
    if left != right {
        let (root, child) = if left < right {
            (left, right)
        } else {
            (right, left)
        };
        parents[child] = root;
    }
}

fn point_in_triangle_inclusive(point: Vec2d, triangle: [Vec2d; 3], tolerance: f64) -> bool {
    let edges = [(0, 1), (1, 2), (2, 0)];
    let signs = edges.map(|(start, end)| {
        let a = triangle[start];
        let b = triangle[end];
        let scaled_tolerance = tolerance * (b - a).length_squared().sqrt();
        (orient_2d(a, b, point), scaled_tolerance)
    });
    signs.iter().all(|&(sign, limit)| sign >= -limit)
        || signs.iter().all(|&(sign, limit)| sign <= limit)
}

fn segment_crossing(a: Vec2d, b: Vec2d, c: Vec2d, d: Vec2d, tolerance: f64) -> Option<Vec2d> {
    let ab = b - a;
    let cd = d - c;
    let ab_length = ab.length_squared().sqrt();
    let cd_length = cd.length_squared().sqrt();
    if ab_length <= tolerance || cd_length <= tolerance {
        return None;
    }
    let denominator = ab.cross(cd);
    let parallel_tolerance = tolerance * (ab_length + cd_length).max(tolerance);
    if denominator.abs() <= parallel_tolerance {
        // Collinear constraints are already split by their endpoints in
        // `connect_through_vertices`.
        return None;
    }
    let offset = c - a;
    let t = offset.cross(cd) / denominator;
    let u = offset.cross(ab) / denominator;
    let t_tolerance = tolerance / ab_length;
    let u_tolerance = tolerance / cd_length;
    (t >= -t_tolerance && t <= 1.0 + t_tolerance && u >= -u_tolerance && u <= 1.0 + u_tolerance)
        .then(|| a + ab * t.clamp(0.0, 1.0))
}

fn ordered_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn one_hot(corner: usize) -> [f32; 3] {
    let mut value = [0.0; 3];
    value[corner] = 1.0;
    value
}

fn barycentric_2d(point: Vec2d, triangle: [Vec2d; 3]) -> [f32; 3] {
    let denominator = orient_2d(triangle[0], triangle[1], triangle[2]);
    if denominator == 0.0 {
        return [1.0 / 3.0; 3];
    }
    let mut weights = [
        orient_2d(triangle[1], triangle[2], point) / denominator,
        orient_2d(triangle[2], triangle[0], point) / denominator,
        orient_2d(triangle[0], triangle[1], point) / denominator,
    ];
    for weight in &mut weights {
        if weight.abs() < 1.0e-12 {
            *weight = 0.0;
        }
    }
    let sum = weights.iter().sum::<f64>();
    weights.map(|weight| (weight / sum) as f32)
}

#[derive(Clone, Copy)]
struct Projection {
    dropped_axis: usize,
}

impl Projection {
    fn new(normal: DVec3) -> Self {
        let normal = normal.abs();
        let dropped_axis = if normal.x >= normal.y && normal.x >= normal.z {
            0
        } else if normal.y >= normal.z {
            1
        } else {
            2
        };
        Self { dropped_axis }
    }

    fn project(self, point: Vec3) -> Vec2d {
        match self.dropped_axis {
            0 => Vec2d::new(point.y as f64, point.z as f64),
            1 => Vec2d::new(point.x as f64, point.z as f64),
            _ => Vec2d::new(point.x as f64, point.y as f64),
        }
    }
}

fn dvec3(value: Vec3) -> DVec3 {
    DVec3::new(f64::from(value.x), f64::from(value.y), f64::from(value.z))
}

/// Returns a cross product with the scale of each input removed. Finite f32
/// coordinates can have edge products outside f32, and squaring a perfectly
/// valid f32 cross can overflow even around 1e10. The independently scaled
/// f64 vectors keep every intermediate bounded while preserving the exact
/// cross direction and relative sine needed by the split predicates.
fn scaled_cross(left: DVec3, right: DVec3) -> DVec3 {
    let left_scale = left.abs().max_element();
    let right_scale = right.abs().max_element();
    if left_scale == 0.0 || right_scale == 0.0 {
        return DVec3::ZERO;
    }
    (left / left_scale).cross(right / right_scale)
}

fn edges_are_collinear_relative(left: DVec3, right: DVec3) -> bool {
    let left_scale = left.abs().max_element();
    let right_scale = right.abs().max_element();
    if left_scale == 0.0 || right_scale == 0.0 {
        return true;
    }
    let left = left / left_scale;
    let right = right / right_scale;
    left.cross(right).length_squared() <= left.length_squared() * right.length_squared() * 1.0e-12
}

fn triangle_is_collinear_relative(edge_a: DVec3, edge_b: DVec3, edge_c: DVec3) -> bool {
    let scale = edge_a
        .abs()
        .max_element()
        .max(edge_b.abs().max_element())
        .max(edge_c.abs().max_element());
    if scale == 0.0 {
        return true;
    }
    let edge_a = edge_a / scale;
    let edge_b = edge_b / scale;
    let edge_c = edge_c / scale;
    let longest_edge_squared = edge_a
        .length_squared()
        .max(edge_b.length_squared())
        .max(edge_c.length_squared());
    edge_a.cross(edge_b).length_squared() <= longest_edge_squared * longest_edge_squared * 1.0e-12
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Vec2d {
    x: f64,
    y: f64,
}

impl Vec2d {
    const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    fn length_squared(self) -> f64 {
        self.dot(self)
    }

    fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    fn distance(self, other: Self) -> f64 {
        (self - other).length_squared().sqrt()
    }
}

impl std::ops::Add for Vec2d {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl std::ops::Sub for Vec2d {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl std::ops::Mul<f64> for Vec2d {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

fn orient_2d(a: Vec2d, b: Vec2d, c: Vec2d) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_surface_vertex_retains_full_source_identity_and_flags() {
        assert_eq!(std::mem::size_of::<SurfaceVertex>(), 32);
        let source = SurfaceVertex::source(Vec3::X, u32::MAX, true, [0.25, 0.5, 0.25]);
        assert_eq!(source.source_vertex(), Some(u32::MAX));
        assert!(source.on_intersection());
        let generated = SurfaceVertex::generated(Vec3::Y, false, [0.5, 0.25, 0.25]);
        assert_eq!(generated.source_vertex(), None);
        assert!(!generated.on_intersection());
    }

    #[test]
    fn empty_constraints_preserve_the_source_triangle_exactly() {
        let triangle = [Vec3::new(-0.25, 0.5, 1.0), Vec3::X, Vec3::Y];
        let fragments = split_triangle(triangle, [10, 11, 12], 7, &[], 1.0e-8).unwrap();

        assert_eq!(fragments.len(), 1);
        let fragment = fragments[0];
        assert_eq!(
            fragment.positions(),
            [triangle[2], triangle[0], triangle[1]]
        );
        assert_eq!(fragment.source_triangle, 7);
        for (vertex, corner) in fragment.vertices.iter().zip([2, 0, 1]) {
            assert_eq!(vertex.source_vertex(), Some(10 + corner as u32));
            assert!(!vertex.on_intersection());
            assert_eq!(vertex.barycentric, one_hot(corner));
        }
    }

    #[test]
    fn one_chord_splits_only_the_source_triangle() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let fragments = split_triangle(
            triangle,
            [10, 11, 12],
            7,
            &[CutSegment {
                start: Vec3::new(0.5, 0.0, 0.0),
                end: Vec3::new(0.0, 0.5, 0.0),
            }],
            1.0e-8,
        )
        .unwrap();
        assert_eq!(fragments.len(), 3);
        let mut group_counts = [0_usize; 2];
        for fragment in &fragments {
            group_counts[fragment.classification_group as usize] += 1;
        }
        group_counts.sort_unstable();
        assert_eq!(group_counts, [1, 2]);
    }

    #[test]
    fn same_boundary_chord_does_not_emit_a_materialized_sliver() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let fragments = split_triangle(
            triangle,
            [0, 1, 2],
            0,
            &[CutSegment {
                start: Vec3::new(0.25, 5.0e-5, 0.0),
                end: Vec3::new(0.75, -5.0e-5, 0.0),
            }],
            1.0e-4,
        )
        .unwrap();

        assert_eq!(fragments.len(), 2);
        assert!(fragments.iter().all(|fragment| {
            let [a, b, c] = fragment.positions();
            !edges_are_collinear_relative(dvec3(b) - dvec3(a), dvec3(c) - dvec3(a))
        }));
    }

    #[test]
    fn f32_uncertain_corner_endpoint_does_not_create_a_skinny_sliver() {
        let triangle = [
            Vec3::new(0.6031569, 0.32439804, 0.74025875),
            Vec3::new(0.57391876, 0.29885107, 0.7525878),
            Vec3::new(0.604441, 0.29885107, 0.74836606),
        ];
        let fragments = split_triangle(
            triangle,
            [0, 1, 2],
            12_073,
            &[CutSegment {
                start: Vec3::new(0.60315675, 0.3243979, 0.7402588),
                end: Vec3::new(0.57963145, 0.29885107, 0.7517976),
            }],
            2.295_722_663_402_557_3e-7,
        )
        .unwrap();

        assert_eq!(fragments.len(), 2);
        assert!(fragments.iter().all(|fragment| {
            let [a, b, c] = fragment.positions();
            !edges_are_collinear_relative(dvec3(b) - dvec3(a), dvec3(c) - dvec3(a))
        }));
    }

    #[test]
    fn high_coordinate_interior_endpoint_does_not_use_boundary_chord_fast_path() {
        let base = 1.0e6_f32;
        let triangle = [
            Vec3::new(base, base, 0.0),
            Vec3::new(base + 10.0, base, 0.0),
            Vec3::new(base, base + 10.0, 0.0),
        ];
        let projection = Projection::new(DVec3::Z);
        let mut fragments = Vec::new();
        let accepted = split_boundary_chord(
            triangle,
            [0, 1, 2],
            0,
            CutSegment {
                start: Vec3::new(base + 0.0625, base + 0.0625, 0.0),
                end: Vec3::new(base + 5.0, base, 0.0),
            },
            projection,
            0.01,
            DVec3::Z,
            &mut fragments,
        )
        .unwrap();

        assert!(!accepted);
        assert!(fragments.is_empty());
    }

    #[test]
    fn closed_interior_loop_preserves_full_triangle_area() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let points = [
            Vec3::new(0.2, 0.2, 0.0),
            Vec3::new(0.5, 0.2, 0.0),
            Vec3::new(0.2, 0.5, 0.0),
        ];
        let cuts = [
            CutSegment {
                start: points[0],
                end: points[1],
            },
            CutSegment {
                start: points[1],
                end: points[2],
            },
            CutSegment {
                start: points[2],
                end: points[0],
            },
        ];
        let fragments = split_triangle(triangle, [0, 1, 2], 9, &cuts, 1.0e-8).unwrap();
        assert!(fragments.len() >= 4);
        let mut groups = fragments
            .iter()
            .map(|fragment| fragment.classification_group)
            .collect::<Vec<_>>();
        groups.sort_unstable();
        groups.dedup();
        assert_eq!(groups, [0, 1]);
    }

    #[test]
    fn crossing_chords_are_planarized_before_constrained_triangulation() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let crossing = Vec3::new(0.25, 0.25, 0.0);
        let cuts = [
            CutSegment {
                start: Vec3::new(0.0, 0.25, 0.0),
                end: Vec3::new(0.75, 0.25, 0.0),
            },
            CutSegment {
                start: Vec3::new(0.25, 0.0, 0.0),
                end: Vec3::new(0.25, 0.75, 0.0),
            },
        ];
        let fragments = split_triangle(triangle, [0, 1, 2], 10, &cuts, 1.0e-8).unwrap();
        assert!(fragments.len() >= 6);
        assert!(fragments.iter().any(|fragment| {
            fragment
                .positions()
                .iter()
                .any(|&position| position.distance(crossing) <= 1.0e-7)
        }));
    }

    #[test]
    fn tolerance_near_vertex_outside_constraint_is_not_clamped_onto_endpoint() {
        let triangle = [
            Vec3::new(0.6230998, -0.37925702, -0.696258),
            Vec3::new(0.64945555, -0.37925702, -0.6915515),
            Vec3::new(0.6464764, -0.40132108, -0.67657405),
        ];
        let shared = Vec3::new(0.6328658, -0.38847443, -0.68803483);
        let cuts = [
            CutSegment {
                start: shared,
                end: Vec3::new(0.6290809, -0.37925702, -0.69518995),
            },
            CutSegment {
                start: Vec3::new(0.6328658, -0.38847467, -0.6880347),
                end: shared,
            },
        ];

        let fragments = split_triangle(triangle, [0, 1, 2], 21_208, &cuts, 2.3305e-7)
            .expect("exterior near-endpoint vertices must not reroute a constraint");
        assert!(!fragments.is_empty());
    }

    #[test]
    fn rounded_boundary_chain_preserves_projected_arrangement_area() {
        let triangle = [
            Vec3::new(0.4756331, -0.79986113, 0.011769576),
            Vec3::new(0.47744447, -0.79993826, 0.016465476),
            Vec3::new(0.47732797, -0.79993826, 0.016506363),
        ];
        let middle = Vec3::new(0.47648457, -0.799899, 0.014088973);
        let cuts = [
            CutSegment {
                start: Vec3::new(0.47655427, -0.79990035, 0.014157626),
                end: middle,
            },
            CutSegment {
                start: middle,
                end: Vec3::new(0.47645137, -0.7998984, 0.014056451),
            },
        ];

        let fragments = split_triangle(triangle, [0, 1, 2], 521_417, &cuts, 2.3305e-7)
            .expect("rounded boundary endpoints must retain complete local coverage");
        assert!(!fragments.is_empty());
    }

    #[test]
    fn well_shaped_boundary_chords_split_at_representable_f32_extremes() {
        for scale in [f32::from_bits(8), f32::MAX / 4.0] {
            let half = scale * 0.5;
            let triangle = [
                Vec3::ZERO,
                Vec3::new(scale, 0.0, 0.0),
                Vec3::new(0.0, scale, 0.0),
            ];
            let fragments = split_triangle(
                triangle,
                [0, 1, 2],
                0,
                &[CutSegment {
                    start: Vec3::new(half, 0.0, 0.0),
                    end: Vec3::new(0.0, half, 0.0),
                }],
                0.0,
            )
            .unwrap();

            assert_eq!(fragments.len(), 3, "scale={scale:e}");
            assert!(fragments.iter().all(|fragment| {
                let [a, b, c] = fragment.positions().map(dvec3);
                !edges_are_collinear_relative(b - a, c - a)
            }));
        }
    }

    #[test]
    fn fragment_area_audit_rejects_missing_material_at_every_scale() {
        for scale in [1.0e-8_f32, 1.0, 1.0e10] {
            let triangle = [
                Vec3::ZERO,
                Vec3::new(scale, 0.0, 0.0),
                Vec3::new(0.0, scale, 0.0),
            ];
            let fragment = SurfaceFragment {
                vertices: [
                    SurfaceVertex::generated(triangle[0], false, [1.0, 0.0, 0.0]),
                    SurfaceVertex::generated(triangle[1], false, [0.0, 1.0, 0.0]),
                    SurfaceVertex::generated(triangle[2] * 0.999, false, [0.001, 0.0, 0.999]),
                ],
                source_triangle: 0,
                classification_group: 0,
            };
            let projection = Projection::new(DVec3::Z);
            let triangle_2d = triangle.map(|point| projection.project(point));
            assert!(
                validate_fragment_area(&[fragment], triangle_2d, projection).is_err(),
                "scale={scale:e}"
            );
        }
    }

    #[test]
    fn projected_arrangement_area_audit_rejects_missing_faces() {
        for scale in [1.0e-8_f32, 1.0, 1.0e10] {
            let triangle = [Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale];
            let projection = Projection::new(DVec3::Z);
            let mut arrangement =
                Arrangement::new(triangle, [0, 1, 2], projection, f64::from(scale) * 1.0e-8);
            let midpoint = arrangement.insert(Vec3::new(scale * 0.5, 0.0, 0.0));
            arrangement.connect_through_vertices(0, 1, Some(0));
            arrangement.connect_through_vertices(1, 2, Some(1));
            arrangement.connect_through_vertices(0, 2, Some(2));
            let complete = [
                TriangulatedFace {
                    indices: [0, midpoint, 2],
                    classification_group: 0,
                },
                TriangulatedFace {
                    indices: [midpoint, 1, 2],
                    classification_group: 0,
                },
            ];
            assert!(validate_triangulated_area(&complete, &arrangement).is_ok());

            let missing_half = [TriangulatedFace {
                indices: [0, midpoint, 2],
                classification_group: 0,
            }];
            assert!(validate_triangulated_area(&missing_half, &arrangement).is_err());

            let duplicate = [
                TriangulatedFace {
                    indices: [0, midpoint, 2],
                    classification_group: 0,
                },
                TriangulatedFace {
                    indices: [midpoint, 1, 2],
                    classification_group: 0,
                },
                TriangulatedFace {
                    indices: [0, midpoint, 2],
                    classification_group: 0,
                },
            ];
            assert!(validate_triangulated_area(&duplicate, &arrangement).is_err());
        }
    }

    #[test]
    fn boundary_snap_is_bounded_and_uses_lowest_edge_for_ties() {
        let projection = Projection::new(DVec3::Z);
        let tolerance = 1.0e-6;
        let arrangement = Arrangement::new(
            [Vec3::ZERO, Vec3::X, Vec3::Y],
            [0, 1, 2],
            projection,
            tolerance,
        );

        let (at_limit, mask) = arrangement.snap_to_triangle_boundary(Vec2d::new(0.5, tolerance));
        assert_eq!(at_limit, Vec2d::new(0.5, 0.0));
        assert_eq!(mask, 0b001);

        let outside = Vec2d::new(0.5, tolerance * 1.01);
        assert_eq!(arrangement.snap_to_triangle_boundary(outside), (outside, 0));

        let (tie, mask) = arrangement.snap_to_triangle_boundary(Vec2d::new(tolerance, tolerance));
        assert_eq!(tie, Vec2d::new(tolerance, 0.0));
        assert_eq!(mask, 0b001);
    }

    #[test]
    fn nearby_points_on_distinct_acute_edges_keep_distinct_boundary_identity() {
        let angle = 1.0e-3_f32;
        let triangle = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(angle.cos(), angle.sin(), 0.0),
        ];
        let projection = Projection::new(DVec3::Z);
        let mut arrangement = Arrangement::new(triangle, [0, 1, 2], projection, 6.0e-4);
        let on_first = arrangement.insert(Vec3::new(0.5, 0.0, 0.0));
        let on_third = arrangement.insert(triangle[2] * 0.5);

        assert_ne!(on_first, on_third);
        assert_eq!(arrangement.points[on_first].source_boundary_mask, 0b001);
        assert_eq!(arrangement.points[on_third].source_boundary_mask, 0b100);
    }

    #[test]
    fn materialized_face_enforces_projection_budget_and_collapse_bound() {
        let projection = Projection::new(DVec3::Z);
        let point = |projected: Vec2d, position: Vec3, budget: f64| Point {
            projected,
            vertex: SurfaceVertex::generated(position, true, [1.0 / 3.0; 3]),
            projection_error_budget: budget,
            source_boundary_mask: 0,
        };

        let over_budget = [
            point(Vec2d::new(0.0, 0.0), Vec3::ZERO, 0.0),
            point(Vec2d::new(1.0, 0.0), Vec3::X, 0.0),
            point(Vec2d::new(0.0, 1.0), Vec3::new(0.01, 1.0, 0.0), 1.0e-3),
        ];
        assert!(validate_materialized_face(over_budget, projection, false).is_err());

        let collapsible = [
            point(Vec2d::new(0.0, 0.0), Vec3::ZERO, 0.0),
            point(Vec2d::new(1.0, 0.0), Vec3::X, 0.0),
            point(Vec2d::new(0.5, 1.0e-7), Vec3::new(0.5, 0.0, 0.0), 1.0e-7),
        ];
        assert!(validate_materialized_face(collapsible, projection, true).is_ok());

        let falsely_collinear = [
            point(Vec2d::new(0.0, 0.0), Vec3::ZERO, 0.0),
            point(Vec2d::new(1.0, 0.0), Vec3::X, 0.0),
            point(Vec2d::new(0.0, 1.0), Vec3::Y, 0.0),
        ];
        assert!(validate_materialized_face(falsely_collinear, projection, true).is_err());
    }
}
