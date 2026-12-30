//! Caps for [`split_mesh_by_plane_keeping_flat`](super::split_mesh_by_plane_keeping_flat):
//! faces with holes, and cuts along vertices and edges that lie on the plane.

use std::collections::BTreeMap;

use super::{
    PointHit, PointKey, Sign, SliceError, SlicePlane, dot, plane_basis, point_in_polygon,
    polygon_area,
};
use crate::triangulation::{
    PlanarPolygon, PlanarTriangulationOptions, triangulate_with_straight_corners,
};

/// The edges in which the part below the plane ends, as its triangles run.
#[derive(Default)]
pub(super) struct CutEdges {
    next: BTreeMap<PointKey, Vec<PointKey>>,
    positions: BTreeMap<PointKey, [f64; 3]>,
}

impl CutEdges {
    /// Looks for them in a triangle that was clipped to the part below.
    pub(super) fn add(&mut self, polygon: &[PointHit], sign: impl Fn(u32) -> Sign) {
        if polygon.len() < 3 {
            return;
        }
        let on_plane = |hit: &PointHit| match hit.key {
            PointKey::Vertex(vertex) => sign(vertex) == Sign::Zero,
            PointKey::Edge(..) => true,
        };
        for (i, from) in polygon.iter().enumerate() {
            let to = &polygon[(i + 1) % polygon.len()];
            if !on_plane(from) || !on_plane(to) {
                continue;
            }
            // Both triangles of a ridge that only touches the plane are below.
            if let Some(back) = self.next.get_mut(&to.key)
                && let Some(at) = back.iter().position(|key| *key == from.key)
            {
                back.swap_remove(at);
                if back.is_empty() {
                    self.next.remove(&to.key);
                }
                continue;
            }
            self.next.entry(from.key).or_default().push(to.key);
            self.positions.insert(from.key, from.position);
            self.positions.insert(to.key, to.position);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.next.is_empty()
    }

    /// The triangles of the caps, counterclockwise seen from in front of the
    /// plane. Each has the first point of its outline.
    pub(super) fn triangulate(
        self,
        plane: SlicePlane,
    ) -> Result<Vec<(PointKey, [PointHit; 3])>, SliceError> {
        let refuse = |reason| Err(SliceError::CannotCap { reason });
        let (axis_u, axis_v) = plane_basis(plane.normal);
        let flat = |key: &PointKey| {
            let position = self.positions[key];
            [dot(position, axis_u), dot(position, axis_v)]
        };
        let mut edges = Vec::new();
        let mut leaving = BTreeMap::new();
        for (&from, ends) in &self.next {
            leaving.insert(from, edges.len()..edges.len() + ends.len());
            edges.extend(ends.iter().map(|&to| (from, to)));
        }
        // Outlines can meet in a point. The cap is on the right of an edge, so
        // its outline goes on with the first edge on that side.
        let after = |edge: usize| {
            let (from, at) = edges[edge];
            let all = leaving.get(&at)?.clone();
            if all.len() == 1 {
                return Some(all.start);
            }
            let center = flat(&at);
            let direction = |key: &PointKey| {
                let to = flat(key);
                (to[1] - center[1]).atan2(to[0] - center[0])
            };
            let back = direction(&from);
            let turn = |i: usize| (direction(&edges[i].1) - back).rem_euclid(std::f64::consts::TAU);
            all.min_by(|&a, &b| turn(a).total_cmp(&turn(b)))
        };
        let mut used = vec![false; edges.len()];
        let mut outer = Vec::new();
        let mut holes = Vec::new();
        for start in 0..edges.len() {
            if used[start] {
                continue;
            }
            let mut outline = Vec::new();
            let mut edge = start;
            loop {
                used[edge] = true;
                outline.push(edges[edge].0);
                match after(edge) {
                    Some(next) if next == start => break,
                    Some(next) if !used[next] => edge = next,
                    _ => return refuse("an outline of the cut is open"),
                }
            }
            // The cap runs along each edge the other way.
            outline.reverse();
            let flat = outline.iter().map(flat).collect::<Vec<_>>();
            let area = polygon_area(&flat);
            if area > 0.0 {
                outer.push((outline, flat, area, Vec::new()));
            } else {
                holes.push((outline, flat));
            }
        }
        // A hole belongs to the smallest outline around it.
        outer.sort_by(|a, b| a.2.total_cmp(&b.2));
        for hole in holes {
            let around = outer.iter_mut().find(|own| {
                let [low, high] = bounds(&own.1);
                let point = hole.1[0];
                (0..2).all(|i| low[i] <= point[i] && point[i] <= high[i])
                    && point_in_polygon(point, &own.1)
            });
            match around {
                Some(own) => own.3.push(hole),
                None => return refuse("a hole of the cut has no outline around it"),
            }
        }

        let mut triangles = Vec::new();
        for (mut keys, mut vertices, _, holes) in outer {
            let first = keys[0];
            let mut polygon = PlanarPolygon {
                outer: (0..keys.len() as u32).collect(),
                ..Default::default()
            };
            for (outline, flat) in holes {
                let start = keys.len() as u32;
                keys.extend(outline);
                vertices.extend(flat);
                polygon.holes.push((start..keys.len() as u32).collect());
            }
            polygon.vertices = vertices;
            let Ok(made) = triangulate_with_straight_corners(&polygon, &unlimited()) else {
                return refuse("an outline of the cut crosses itself or another one");
            };
            triangles.extend(made.triangle_provenance.iter().map(|triangle| {
                let corners = triangle.input_vertices.map(|i| {
                    let key = keys[i as usize];
                    let position = self.positions[&key];
                    PointHit { key, position }
                });
                (first, corners)
            }));
        }
        Ok(triangles)
    }
}

/// The triangles of one simple outline, given counterclockwise.
pub(super) fn triangulate_outline(
    points: &[u32],
    vertices: Vec<[f64; 2]>,
) -> Result<Vec<[u32; 3]>, SliceError> {
    let polygon = PlanarPolygon {
        outer: (0..points.len() as u32).collect(),
        vertices,
        ..Default::default()
    };
    match triangulate_with_straight_corners(&polygon, &unlimited()) {
        Ok(made) => Ok(made
            .triangle_provenance
            .iter()
            .map(|triangle| triangle.input_vertices.map(|i| points[i as usize]))
            .collect()),
        Err(_) => Err(SliceError::CannotCap {
            reason: "a contour loop is degenerate or self-intersecting",
        }),
    }
}

fn unlimited() -> PlanarTriangulationOptions {
    PlanarTriangulationOptions {
        max_vertices: usize::MAX,
        max_holes: usize::MAX,
        max_segments: usize::MAX,
        max_output_triangles: usize::MAX,
        max_segment_pair_tests: usize::MAX,
        max_hole_pair_tests: usize::MAX,
        max_point_in_ring_edge_tests: usize::MAX,
    }
}

pub(super) fn bounds(points: &[[f64; 2]]) -> [[f64; 2]; 2] {
    let mut all = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
    for point in points {
        for i in 0..2 {
            all[0][i] = all[0][i].min(point[i]);
            all[1][i] = all[1][i].max(point[i]);
        }
    }
    all
}
