//! The operations beyond Booleans, repair and rays. Each returns a plain
//! JavaScript object or typed array, so the TypeScript half has nothing to
//! free. Work that needs to know which triangles touch runs on the joined
//! shape; its results are put back onto the vertices and triangles that the
//! caller knows.
use std::collections::{HashMap, HashSet};

use crater::convex::{ConvexHull3dGeometry, convex_hull_2d, convex_hull_3d};
use crater::curvature::{CurvatureFeatureKind, MeshCurvature, VertexCurvature, analyze_curvature};
use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, deform_mesh,
};
use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapProvenance, DistanceMapRequest,
    DistanceMapSign, PreparedDistanceMesh,
};
use crater::features::extract_crease_edges;
use crater::generators::{
    CapMode, CapsuleOptions, ConeOptions, CylinderOptions, ExtrudeOptions, GeneratorAttributes,
    PlaneOptions, RevolveOptions, TorusOptions, TubeOptions,
};
use crater::geodesic::{ExactPathLocation, GeodesicField, SurfaceGeodesic, SurfacePointProvenance};
use crater::level_set::{LevelSetGrid, LevelSetOptions, PreparedLevelSet};
use crater::minkowski::{
    ConvexMinkowskiOperation, ConvexMinkowskiOptions, convex_minkowski_points,
};
use crater::offset::{
    BoundaryWallSeamPolicy, MeshOffsetResult, OffsetAttributePolicy, OffsetIntersectionKind,
    OffsetOperation, OffsetTriangleRole, OffsetVertexRole, ShellPlacement, offset_mesh,
};
use crater::oriented_bounds::oriented_bounds;
use crater::pointcloud::{NormalEstimationOptions, NormalOrientation, PointCloud};
use crater::pointcloud_filters::{
    RadiusOutlierOptions, StatisticalOutlierOptions, classify_radius_outliers,
    classify_statistical_outliers, consolidate_exact_duplicates, voxel_downsample,
};
use crater::pointcloud_reconstruction::{
    ExactDuplicatePolicy, OrientedPoint, PointCloudReconstructionOptions,
    reconstruct_oriented_point_cloud,
};
use crater::proximity::{
    MeshProximity, PreparedProximityMesh, ProximityOptions, SignedSeparation,
    SurfaceFidelityOptions,
};
use crater::registration::{
    IcpTermination, PreparedRegistrationSurface, RigidIcpOptions,
    register_points_point_to_plane_prepared, register_points_to_prepared_surface,
};
use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplerPreparationOptions};
use crater::segmentation::{
    FaceSegmentationSignals, SegmentationCriteria, SegmentationOptions, segment_mesh,
};
use crater::similarity_registration::{
    SimilarityIcpOptions, register_points_similarity_to_prepared_surface,
};
use crater::triangulation::{
    PlanarEdgeProvenance, PlanarPolygon, PlanarRefinementOptions, PlanarRingId,
    PlanarSegmentProvenance, PlanarTriangulationOptions, RefinedPlanarEdgeProvenance,
    refine_planar_polygon_with_options, triangulate_planar_polygon_with_options,
};
use crater::{
    Bounds, CollisionOptions, CollisionSearch, ComponentConnectivity, ContactGeometry,
    IntersectionOptions, IntersectionSegmentKind, IsotropicRemeshConstraints,
    IsotropicRemeshOptions, KRingSelection, MeshAdjacency, MeshCollider, MeshComponents,
    MeshConcatenationOptions, MeshIntersection, MeshOpsLimits, MeshSmoothingOptions,
    MeshSubsetOptions, MultiContourLimits, NeighborhoodLimits, OuterShellBoundarySelection,
    OuterShellFillRule, OuterShellOptions, OuterShellSemantics, SelfCollisionFilter,
    SmoothingMethod, SubdivisionScheme, TriangleContactKind, VertexNeighborhoodIndex,
    VertexNormalWeighting, concatenate_mesh_instances, decompose_mesh_domains,
    extract_mesh_triangles, extract_outer_shell, isotropic_remesh_with_constraints,
    scalar_isobands, scalar_multilevel_isocontours, signed_volume, smooth_mesh, subdivide_mesh,
    vertex_normals,
};

use super::*;
#[cfg(not(target_arch = "wasm32"))]
use crate::reports::{self, Source};
use crate::settings::Settings;

/// "Nothing" in lists of indices.
pub(crate) const NONE: u32 = u32::MAX;

impl Reply {
    pub(crate) fn set(self, name: &str, value: impl Into<Value>) -> Self {
        self.put(name, value);
        self
    }
    pub(crate) fn some(self, name: &str, value: Option<impl Into<Value>>) -> Self {
        match value {
            Some(value) => self.set(name, value),
            None => self,
        }
    }
    pub(crate) fn done(self) -> Value {
        self.value()
    }
}

pub(crate) fn f32s(values: &[f32]) -> Float32Array {
    values.into()
}
pub(crate) fn f64s(values: &[f64]) -> Float64Array {
    values.into()
}
pub(crate) fn u32s(values: &[u32]) -> Uint32Array {
    values.into()
}

pub(crate) fn mesh_reply(mesh: &Mesh) -> Reply {
    Reply::of_mesh(mesh)
}

/// Every channel as an array of its own.
#[cfg(target_arch = "wasm32")]
pub(crate) fn copied_mesh(mesh: &Mesh) -> Reply {
    let channels = mesh.attributes();
    Reply::new()
        .set("positions", f32s(mesh.vertices().as_flattened()))
        .set("indices", u32s(mesh.triangles().as_flattened()))
        .some(
            "normals",
            channels.normals.as_ref().map(|v| f32s(v.as_flattened())),
        )
        .some(
            "tangents",
            channels.tangents.as_ref().map(|v| f32s(v.as_flattened())),
        )
        .some(
            "uvs",
            channels
                .tex_coords_0
                .as_ref()
                .map(|v| f32s(v.as_flattened())),
        )
        .some(
            "colors",
            channels.colors_0.as_ref().map(|v| f32s(v.as_flattened())),
        )
        .some("materials", mesh.triangle_materials().map(u32s))
}

pub(crate) fn mesh_data(mesh: &Mesh) -> Value {
    mesh_reply(mesh).done()
}

pub(crate) fn list(values: impl IntoIterator<Item = Value>) -> Value {
    values.into_iter().collect::<Array>().into()
}

pub(crate) fn cells(points: &[f32]) -> Result<Vec<[f32; 3]>> {
    let points = rows::<_, 3>(points, "points")?;
    if points.as_flattened().iter().any(|value| !value.is_finite()) {
        return Err(err("a point contains a value that is not a finite number"));
    }
    Ok(points)
}

pub(crate) fn cloud(points: &[f32]) -> Result<PointCloud> {
    PointCloud::new(points_of(points)?).map_err(err)
}

/// Rows of different lengths in one list: row `i` is
/// `values[offsets[i]..offsets[i + 1]]`.
pub(crate) fn offsets(lengths: impl IntoIterator<Item = usize>) -> Vec<u32> {
    let mut end = 0;
    std::iter::once(0)
        .chain(lengths.into_iter().map(|length| {
            end += length as u32;
            end
        }))
        .collect()
}

pub(crate) fn remesh_options(edge: f32, iterations: u32, angle: f32) -> IsotropicRemeshOptions {
    IsotropicRemeshOptions {
        target_edge_length: edge,
        iterations,
        feature_angle_radians: angle.to_radians(),
        ..Default::default()
    }
}

pub(crate) fn weld_options(distance: f32) -> MeshCleanupOptions {
    MeshCleanupOptions {
        weld: if distance > 0.0 {
            VertexWeld::Epsilon { distance }
        } else {
            VertexWeld::Exact
        },
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        compact_unreferenced_vertices: true,
        ..Default::default()
    }
}

/// Far below what the 32-bit positions can hold.
pub(crate) fn deformation_options() -> MeshDeformationOptions {
    MeshDeformationOptions {
        maximum_iterations: 10_000,
        relative_tolerance: 1.0e-7,
        ..Default::default()
    }
}

pub(crate) fn segmentation_options(angle: f64) -> SegmentationOptions {
    SegmentationOptions {
        criteria: SegmentationCriteria {
            max_dihedral_angle_radians: Some(angle.to_radians()),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Taubin smoothing keeps the volume, Laplacian smoothing shrinks the mesh.
pub(crate) fn smoothing_options(iterations: u32, keep_volume: bool) -> MeshSmoothingOptions {
    MeshSmoothingOptions {
        iterations,
        method: if keep_volume {
            SmoothingMethod::Taubin {
                forward_relaxation: 0.5,
                reverse_relaxation: -0.53,
            }
        } else {
            SmoothingMethod::default()
        },
        ..Default::default()
    }
}

/// The number of a kind of curved place, as in `kinds.curvature`.
pub(crate) fn kind_number(kind: CurvatureFeatureKind) -> u8 {
    match kind {
        CurvatureFeatureKind::Unclassified => 0,
        CurvatureFeatureKind::Flat => 1,
        CurvatureFeatureKind::ConvexElliptic => 2,
        CurvatureFeatureKind::ConcaveElliptic => 3,
        CurvatureFeatureKind::Saddle => 4,
        CurvatureFeatureKind::Ridge => 5,
        CurvatureFeatureKind::Valley => 6,
    }
}

pub(crate) fn hull_mesh(geometry: &ConvexHull3dGeometry) -> Result<&Mesh> {
    match geometry {
        ConvexHull3dGeometry::Solid(mesh) | ConvexHull3dGeometry::Planar(mesh) => Ok(mesh),
        _ => Err(err(
            "the points lie on one line, so their hull has no surface",
        )),
    }
}

pub(crate) fn proximity_reply(
    metric: &MeshProximity,
    a: &MeshHandle,
    b: &MeshHandle,
) -> Result<Reply> {
    Ok(Reply::new()
        .set("distance", metric.distance)
        .set("touching", metric.has_surface_contact())
        .set("pointA", f64s(&metric.witness_a.position))
        .set("pointB", f64s(&metric.witness_b.position))
        .set("triangleA", a.shape()?.source(metric.witness_a.triangle))
        .set("triangleB", b.shape()?.source(metric.witness_b.triangle)))
}

/// `rms` is the distance that is left. Without `end` there were no steps.
pub(crate) fn pose_reply(
    transform: Mat4,
    iterations: usize,
    scale: f64,
    rms: f64,
    end: Option<IcpTermination>,
) -> Value {
    Reply::new()
        .set("matrix", f32s(&transform.to_cols_array()))
        .set("iterations", iterations as u32)
        .set("scale", scale)
        .set("rms", rms)
        .set("converged", end != Some(IcpTermination::MaximumIterations))
        .done()
}

pub(crate) fn rigid_options(initial: &[f32], iterations: u32) -> Result<RigidIcpOptions> {
    Ok(RigidIcpOptions {
        initial_transform: matrix(initial)?,
        maximum_iterations: iterations.max(1) as usize,
        ..Default::default()
    })
}

pub(crate) fn similarity_options(
    settings: &Settings,
    initial: &[f32],
    iterations: u32,
) -> Result<SimilarityIcpOptions> {
    let mut options = SimilarityIcpOptions {
        initial_transform: matrix(initial)?,
        maximum_iterations: iterations.max(1) as usize,
        #[cfg(target_arch = "wasm32")]
        capture_correspondence_provenance: false,
        #[cfg(not(target_arch = "wasm32"))]
        capture_correspondence_provenance: reports::on(),
        ..Default::default()
    };
    // Only what is set: the defaults differ from those of the rigid fit.
    let rigid = settings.icp(initial, iterations)?;
    options.reflection_handling = rigid.reflection_handling;
    if settings.get("minMove").is_some() {
        options.translation_tolerance = rigid.translation_tolerance;
    }
    if settings.get("minTurn").is_some() {
        options.rotation_tolerance_radians = rigid.rotation_tolerance_radians;
    }
    if settings.get("stopBelow").is_some() {
        options.root_mean_square_tolerance = rigid.root_mean_square_tolerance;
    }
    if settings.get("degenerate").is_some() {
        options.degeneracy_tolerance = rigid.degeneracy_tolerance;
    }
    settings.similarity(&mut options)?;
    if settings.get("minPoints").is_some() {
        options.minimum_correspondences = rigid.minimum_correspondences;
    }
    if settings.get("share").is_some() {
        options.trim_fraction = rigid.trim_fraction;
    }
    if settings.get("maxDistance").is_some() {
        options.maximum_correspondence_distance = rigid.maximum_correspondence_distance;
    }
    if settings.get("samples").is_some() {
        options.maximum_samples = rigid.maximum_samples;
    }
    if let Some(kernel) = settings.kernel()? {
        options.robust_kernel = kernel;
    }
    Ok(options)
}

pub(crate) fn plate(thickness: f64, side: &str) -> Result<OffsetOperation> {
    let placement = match side {
        "both" => ShellPlacement::Centered,
        "front" => ShellPlacement::Positive,
        "back" => ShellPlacement::Negative,
        _ => return Err(err("the side must be both, front or back")),
    };
    Ok(OffsetOperation::ThickenOpenSheets {
        thickness,
        placement,
    })
}

/// How the values of the joined shape come back onto the mesh.
impl MeshHandle {
    /// The vertex of the joined shape for every vertex of the mesh, `NONE`
    /// where the shape has nothing at its place.
    pub(crate) fn joined_vertices(&self) -> Result<Vec<u32>> {
        let shape = self.shape()?;
        let mut to = vec![NONE; self.mesh.vertex_count()];
        for (t, joined) in shape.mesh.triangles().iter().enumerate() {
            let own = self.mesh.triangles()[shape.source(t as u32) as usize];
            for (own, joined) in own.into_iter().zip(joined) {
                to[own as usize] = *joined;
            }
        }
        // three.js leaves some doubles at the poles of a sphere unused.
        if to.contains(&NONE) {
            let key = |p: &[f32; 3]| p.map(|v| (v + 0.0).to_bits());
            let places: std::collections::HashMap<_, _> = (0..)
                .zip(shape.mesh.vertices())
                .map(|(i, p)| (key(p), i))
                .collect();
            for (to, place) in to.iter_mut().zip(self.mesh.vertices()) {
                if *to == NONE {
                    *to = places.get(&key(place)).copied().unwrap_or(NONE);
                }
            }
        }
        Ok(to)
    }

    pub(crate) fn joined_ids(&self, vertices: &[u32]) -> Result<Vec<u32>> {
        let to = self.joined_vertices()?;
        vertices
            .iter()
            .map(|&v| match to.get(v as usize) {
                Some(&id) if id != NONE => Ok(id),
                _ => Err(err(format!("vertex {v} does not belong to a triangle"))),
            })
            .collect()
    }

    /// One value per vertex of the mesh.
    pub(crate) fn per_vertex<T: Copy>(&self, joined: &[T], missing: T) -> Result<Vec<T>> {
        let to = self.joined_vertices()?;
        Ok(to
            .iter()
            .map(|&v| joined.get(v as usize).copied().unwrap_or(missing))
            .collect())
    }

    /// One label per triangle of the mesh, -1 for triangles without area that
    /// joining the vertices took away.
    pub(crate) fn labels(&self, joined: &[u32], count: usize) -> Result<Value> {
        let shape = self.shape()?;
        let mut labels = vec![-1i32; self.mesh.triangle_count()];
        for (t, &label) in joined.iter().enumerate() {
            labels[shape.source(t as u32) as usize] = label as i32;
        }
        Ok(Reply::new()
            .set("count", count as u32)
            .set("labels", Int32Array::from(labels.as_slice()))
            .done())
    }

    /// The mesh with exactly the triangles of the shape, in the same order.
    pub(crate) fn channels(&self) -> Result<Mesh> {
        let shape = self.shape()?;
        if shape.sources.is_none() {
            return Ok(self.mesh.clone());
        }
        let ids = 0..shape.mesh.triangle_count() as u32;
        let kept: Vec<_> = ids.map(|t| shape.source(t) as usize).collect();
        let source = &self.mesh;
        Mesh::new_with_attributes(
            source.vertices().to_vec(),
            kept.iter().map(|&t| source.triangles()[t]).collect(),
            source.attributes().clone(),
            source
                .triangle_materials()
                .map(|ids| kept.iter().map(|&t| ids[t]).collect()),
        )
        .map_err(err)
    }

    /// The mesh with the positions of `moved`, which has the shape's
    /// triangles. UVs, colours and materials stay.
    pub(crate) fn moved(&self, moved: &Mesh) -> Result<Mesh> {
        let own = &self.mesh;
        let bare = own.attributes() == &MeshAttributes::default()
            && own.triangle_materials().is_none()
            && own.vertex_count() == moved.vertex_count();
        if bare && own.triangles() == moved.triangles() {
            return Ok(moved.clone());
        }
        on_positions(&self.channels()?, moved)
    }

    /// Finishes a remeshed surface like a simplified one.
    fn finish_new_surface(&self, mesh: Mesh) -> Result<Mesh> {
        let Some(normals) = &self.mesh.attributes().normals else {
            return Ok(mesh);
        };
        let nearest: Vec<_> = MeshQuery::new(&self.mesh)
            .closest_points(&normal_lookups(&mesh))
            .iter()
            .map(|hit| (hit.triangle, hit.barycentric))
            .collect();
        with_nearest_normals(&mesh, &self.mesh, normals, &nearest)
    }

    pub(crate) fn source_pairs(
        &self,
        other: &MeshHandle,
        pairs: impl Iterator<Item = (u32, u32)>,
    ) -> Result<Vec<u32>> {
        let (a, b) = (self.shape()?, other.shape()?);
        Ok(pairs
            .flat_map(|(i, j)| [a.source(i), b.source(j)])
            .collect())
    }

    /// Open meshes are fine.
    pub(crate) fn proximity(&self, settings: &Settings<'_>) -> Result<PreparedProximityMesh> {
        PreparedProximityMesh::with_options(&self.shape()?.mesh, settings.limits()?).map_err(err)
    }
}

/// `channels` with the positions of `shape`, which has the same triangles in
/// the same order. The normals are made again; corners that shared a normal
/// at one position still do.
pub(crate) fn on_positions(channels: &Mesh, shape: &Mesh) -> Result<Mesh> {
    let source = channels.attributes();
    let mut positions = channels.vertices().to_vec();
    let corners = || {
        let own = channels.triangles().as_flattened().iter();
        own.zip(shape.triangles().as_flattened())
            .map(|(&own, &joined)| (own as usize, joined as usize))
    };
    for (own, joined) in corners() {
        positions[own] = shape.vertices()[joined];
    }
    let normals = source.normals.as_ref().map(|old| {
        // Per joined vertex, the old directions and the new sums.
        let mut groups: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); shape.vertex_count()];
        let mut group_of = vec![0; old.len()];
        for (corner, (own, joined)) in corners().enumerate() {
            let [a, b, c] =
                shape.triangles()[corner / 3].map(|v| Vec3::from(shape.vertices()[v as usize]));
            let face = (b - a).cross(c - a);
            let direction = Vec3::from(old[own]);
            let known = groups[joined]
                .iter()
                .position(|(other, _)| other.dot(direction) > 0.99);
            let at = known.unwrap_or_else(|| {
                groups[joined].push((direction, Vec3::ZERO));
                groups[joined].len() - 1
            });
            groups[joined][at].1 += face;
            group_of[own] = at;
        }
        let mut new = old.clone();
        for (own, joined) in corners() {
            let sum = groups[joined][group_of[own]].1;
            if let Some(normal) = sum.try_normalize() {
                new[own] = normal.to_array();
            }
        }
        new
    });
    let attributes = MeshAttributes {
        normals,
        tangents: None,
        tex_coords_0: source.tex_coords_0.clone(),
        colors_0: source.colors_0.clone(),
    };
    let materials = channels.triangle_materials().map(<[u32]>::to_vec);
    Mesh::new_with_attributes(
        positions,
        channels.triangles().to_vec(),
        attributes,
        materials,
    )
    .map_err(err)
}

/// The pairs of triangles that cut each other in a moved surface.
pub(crate) fn crossings_of(result: &MeshOffsetResult) -> Vec<(u32, u32)> {
    let found = &result.report.embedding;
    let exact = found.intersections.iter();
    let exact: Vec<_> = exact.map(|p| (p.triangle_a, p.triangle_b)).collect();
    if exact.is_empty() {
        // Only the boxes were compared.
        let pairs = found.potential_pairs.iter();
        return pairs.map(|p| (p.triangle_a, p.triangle_b)).collect();
    }
    exact
}

/// 255 where only the boxes of two triangles are known to touch.
pub(crate) fn crossing_kinds(result: &MeshOffsetResult) -> Uint8Array {
    let found = &result.report.embedding.intersections;
    let kinds: Vec<u8> = if found.is_empty() {
        vec![255; crossings_of(result).len()]
    } else {
        let kinds = found.iter().map(|pair| match pair.kind {
            OffsetIntersectionKind::Crossing => 0,
            OffsetIntersectionKind::DegenerateContact => 1,
            OffsetIntersectionKind::SharedCornerOverlap => 2,
            OffsetIntersectionKind::SharedEdgeFold => 3,
            OffsetIntersectionKind::CoincidentFacets => 4,
        });
        kinds.collect()
    };
    kinds.as_slice().into()
}

/// The way over a surface: its points, how far each is from the start, and
/// on which vertex, edge or triangle it lies.
fn path_reply(
    points: &[[f64; 3]],
    along: &[f64],
    distance: f64,
    places: impl Iterator<Item = (u8, [u32; 2])>,
) -> Value {
    let (kinds, places): (Vec<u8>, Vec<[u32; 2]>) = places.unzip();
    Reply::new()
        .set("points", f64s(points.as_flattened()))
        .set("along", f64s(along))
        .set("distance", distance)
        .set("kinds", Uint8Array::from(kinds.as_slice()))
        .set("places", u32s(places.as_flattened()))
        .done()
}

impl MeshHandle {
    /// The kind of place, the shape index and how curved it is, per vertex.
    pub(crate) fn curvature_details(
        &self,
        found: &MeshCurvature,
    ) -> Result<(Uint8Array, Float32Array, Float32Array)> {
        let vertices = found.vertices.iter();
        let kinds: Vec<_> = vertices.map(|v| kind_number(v.feature)).collect();
        let numbers = |value: &dyn Fn(&VertexCurvature) -> Option<f64>| {
            let values = found.vertices.iter().map(value);
            let values: Vec<_> = values.map(|v| v.map_or(f32::NAN, |v| v as f32)).collect();
            Ok::<_, Error>(f32s(&self.per_vertex(&values, f32::NAN)?))
        };
        Ok((
            self.per_vertex(&kinds, 0)?.as_slice().into(),
            numbers(&|v| v.shape_index)?,
            numbers(&|v| v.curvedness)?,
        ))
    }

    /// Two rings from the GPU, whose lists leave out the vertex itself.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn two_ring_reply(
        &self,
        index: &crater::VertexNeighborhoodIndex,
        starts: &[usize],
        near: &[u32],
        options: crater::NeighborhoodOptions,
    ) -> Result<Value> {
        let (mut rows, mut vertices, mut hops) = (vec![0], Vec::new(), Vec::new());
        for (center, range) in (0u32..).zip(starts.windows(2)) {
            let row = &near[range[0]..range[1]];
            let beside = index.adjacent_vertices(center).unwrap_or(&[]);
            let at = row.partition_point(|&v| v < center);
            for (place, &v) in row.iter().enumerate() {
                if place == at && options.include_center {
                    vertices.push(center);
                    hops.push(0);
                }
                vertices.push(v);
                hops.push(if beside.contains(&v) { 1 } else { 2 });
            }
            if at == row.len() && options.include_center {
                vertices.push(center);
                hops.push(0);
            }
            rows.push(vertices.len());
        }
        self.neighbor_reply(&rows, &vertices, &hops)
    }

    /// The first vertex of the mesh at every vertex of the joined shape.
    pub(crate) fn first_vertices(&self) -> Result<Vec<u32>> {
        let mut first = vec![NONE; self.shape()?.mesh.vertex_count()];
        for (own, &joined) in self.joined_vertices()?.iter().enumerate().rev() {
            if joined != NONE {
                first[joined as usize] = own as u32;
            }
        }
        Ok(first)
    }

    /// The way through the graph of a distance field.
    pub(crate) fn walked_path(&self, field: &GeodesicField, to: u32) -> Result<Value> {
        let Some(path) = field.shortest_path_to(to).map_err(err)? else {
            return Ok(Value::NULL);
        };
        note!(&path, self.as_input()?);
        let (shape, first) = (self.shape()?, self.first_vertices()?);
        let points: Vec<_> = path
            .points
            .iter()
            .map(|p| p.position.map(f64::from))
            .collect();
        let along: Vec<_> = path.points.iter().map(|p| p.distance_from_source).collect();
        let edge = |vertices: &[u32; 2]| vertices.map(|v| first[v as usize]);
        let places = path.points.iter().map(|point| match &point.provenance {
            SurfacePointProvenance::Vertex { vertex } => (0, [first[*vertex as usize]; 2]),
            SurfacePointProvenance::EdgeCrossing { vertices } => (1, edge(vertices)),
            SurfacePointProvenance::EdgeMidpoint { vertices, .. } => (2, edge(vertices)),
            SurfacePointProvenance::TriangleCentroid { triangle } => {
                (3, [shape.source(*triangle); 2])
            }
        });
        Ok(path_reply(&points, &along, path.distance, places))
    }
}

pub(crate) fn segment_kind(kind: IntersectionSegmentKind) -> u8 {
    match kind {
        IntersectionSegmentKind::Transverse => 0,
        IntersectionSegmentKind::CoplanarBoundary => 1,
    }
}

fn lines_of(found: &MeshIntersection, a: &MeshHandle, b: &MeshHandle) -> Result<Contours> {
    note!(found, a.as_input()?, b.as_input()?);
    let (a, b) = (a.shape()?, b.shape()?);
    let mut contours = Contours::default();
    for path in &found.paths {
        let keep = match (path.closed, path.points.first() == path.points.last()) {
            (true, true) => path.points.len() - 1,
            _ => path.points.len(),
        };
        let points = path.points[..keep].iter();
        contours
            .points
            .extend(points.flat_map(|&p| found.points[p as usize].position));
        contours.sizes.push(keep as u32);
        contours.closed.push(path.closed.into());
        for &segment in &path.segments {
            let segment = &found.segments[segment as usize];
            contours.kinds.push(segment_kind(segment.kind));
            let pair = segment.source_pairs.first();
            contours.triangles.extend(match pair {
                Some(pair) => [a.source(pair.triangle_a), b.source(pair.triangle_b)],
                None => [NONE; 2],
            });
        }
    }
    contours.layers.push(found.paths.len() as u32);
    Ok(contours)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod told {
    //! What the operations above tell a caller that listens.
    use super::*;
    use crate::reports::Input;
    use crater::{
        MeshReindexMaps, MeshSubdivisionReport, SubdivisionTriangleProvenance,
        SubdivisionVertexOrigin,
    };

    fn signed(list: &[u32]) -> Vec<i32> {
        list.iter().map(|&i| i as i32).collect()
    }

    impl MeshHandle {
        pub(crate) fn subset(&self, maps: &MeshReindexMaps) {
            let vertices = signed(&maps.vertices.output_to_source);
            let faces = signed(&maps.triangles.output_to_source);
            reports::source(Some(Source::of_vertices(&self.mesh, faces, vertices)));
            reports::note(maps, vec![Default::default()]);
        }

        pub(crate) fn deformed(
            &self,
            result: &crater::deformation::MeshDeformationResult,
            mesh: &Mesh,
        ) -> Result<()> {
            reports::note(&result.report, vec![self.as_input()?]);
            reports::note_result(&result.mesh, mesh);
            reports::same(self, mesh)
        }
    }

    /// One level after the other: `faces` has the caller's triangles, and
    /// `input` what the numbers of the next report mean.
    pub(crate) struct Subdivided {
        faces: Vec<u32>,
        input: Input,
    }

    impl Subdivided {
        pub(crate) fn new(mesh: &MeshHandle, smooth: bool) -> Result<Self> {
            let shape = mesh.shape()?;
            let count = shape.mesh.triangle_count() as u32;
            Ok(Self {
                faces: (0..count).map(|t| shape.source(t)).collect(),
                input: if smooth {
                    mesh.as_input()?
                } else {
                    mesh.channel_input()?
                },
            })
        }
        pub(crate) fn faces(&mut self, from: &[SubdivisionTriangleProvenance]) {
            let old = |face: &SubdivisionTriangleProvenance| face.source_triangle as usize;
            self.faces = from.iter().map(|face| self.faces[old(face)]).collect();
        }
        pub(crate) fn level(&mut self, report: &MeshSubdivisionReport) {
            let faces = report.triangle_provenance.iter();
            let faces: Vec<_> = faces.map(|face| face.source_triangle).collect();
            let vertices = report.vertex_provenance.iter().map(|v| match v.origin {
                SubdivisionVertexOrigin::SourceVertex(v) => Some(v),
                _ => None,
            });
            let next = self.input.after(&faces, vertices);
            let input = std::mem::replace(&mut self.input, next);
            reports::note(report, vec![input]);
        }
        /// The GPU tells no more than this.
        #[cfg(feature = "gpu-core")]
        pub(crate) fn gpu_level(
            &mut self,
            vertices: &Vec<SubdivisionVertexOrigin>,
            triangles: &Vec<SubdivisionTriangleProvenance>,
        ) {
            let faces: Vec<_> = triangles.iter().map(|face| face.source_triangle).collect();
            let old = vertices.iter().map(|v| match v {
                SubdivisionVertexOrigin::SourceVertex(v) => Some(*v),
                _ => None,
            });
            let next = self.input.after(&faces, old);
            let input = std::mem::replace(&mut self.input, next);
            reports::note(vertices, vec![input.clone()]);
            reports::note(triangles, vec![input]);
        }
        /// The middle of an edge lies on the old surface.
        pub(crate) fn done(&self, from: &MeshHandle, fine: &Mesh) {
            let face = |t: usize| Some((0, self.faces[t]));
            let from = [(&from.mesh, Mat4::IDENTITY)];
            reports::source(Some(Source::on_surface(fine, &from, face)));
        }
    }

    pub(crate) use crate::reports::{count, forget};

    /// Where the triangles of the last meshes come from. Empty when nobody
    /// listens, as everything below.
    pub(crate) fn taken() -> Vec<Vec<i32>> {
        let all = reports::take_sources().into_iter();
        all.map(|from| from.map_or(Vec::new(), |from| from.triangles))
            .collect()
    }

    pub(crate) fn through(from: &[i32], ids: &[i32]) -> Vec<i32> {
        let from = ids.iter().map(|&t| from.get(t as usize).copied());
        from.map(|t| t.unwrap_or(-1)).collect()
    }

    /// After a Boolean of two meshes.
    pub(crate) fn taken_from(a: &[i32], b: &[i32]) -> Vec<i32> {
        let Some(Some(new)) = reports::take_sources().pop() else {
            return Vec::new();
        };
        let pairs = new.triangles.iter().zip(&new.triangle_inputs);
        pairs
            .map(|(&t, &input)| [a, b][input as usize][t as usize])
            .collect()
    }

    pub(crate) fn on_surface(source: &Mesh, result: &Mesh, from: &[i32]) {
        if reports::on() {
            let from = |t: usize| u32::try_from(from[t]).ok().map(|t| (0, t));
            let source = [(source, Mat4::IDENTITY)];
            reports::source(Some(Source::on_surface(result, &source, from)));
        }
    }
}
#[cfg(target_arch = "wasm32")]
mod told {
    //! Nobody listens in the web.
    use crater::Mesh;
    pub(crate) fn count() {}
    pub(crate) fn forget(_: ()) {}
    pub(crate) fn taken() -> Vec<Vec<i32>> {
        Vec::new()
    }
    pub(crate) fn through(_: &[i32], _: &[i32]) -> Vec<i32> {
        Vec::new()
    }
    pub(crate) fn taken_from(_: &[i32], _: &[i32]) -> Vec<i32> {
        Vec::new()
    }
    pub(crate) fn on_surface(_: &Mesh, _: &Mesh, _: &[i32]) {}
}
#[cfg(not(target_arch = "wasm32"))]
use told::Subdivided;

/// New meshes from this one.
#[wasm_bindgen]
impl MeshHandle {
    /// `protect` (vertices) and `regions` (one per triangle) in the settings
    /// hold parts of the surface in place.
    pub fn remesh(
        &self,
        edge: f32,
        iterations: u32,
        angle: f32,
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let options = settings.remesh(edge, iterations, angle)?;
        let (protect, regions) = (settings.uints("protect")?, settings.uints("regions")?);
        if let Some(regions) = &regions
            && regions.len() != self.mesh.triangle_count()
        {
            return Err(err("regions needs one number per triangle"));
        }
        let flags = |count: usize, to: &[u32]| -> Result<Vec<bool>> {
            let Some(protect) = &protect else {
                return Ok(Vec::new());
            };
            let mut flags = vec![false; count];
            for &v in protect {
                match to.get(v as usize) {
                    Some(&id) if id != NONE => flags[id as usize] = true,
                    _ => return Err(err(format!("vertex {v} does not belong to a triangle"))),
                }
            }
            Ok(flags)
        };
        let room = settings.limits::<IsotropicRemeshConstraints>()?;
        let room = room.max_workspace_bytes;
        let run = |mesh: &Mesh, protected: &[bool], regions: &[u32]| {
            let constraints = IsotropicRemeshConstraints {
                protected_vertices: protected,
                face_regions: regions,
                max_workspace_bytes: room,
            };
            isotropic_remesh_with_constraints(mesh, options, constraints)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut input = self.as_input()?;
        let mesh = match self.plain_shape()? {
            Some(shape) => {
                let own = self.shape()?;
                let regions: Vec<_> = match &regions {
                    Some(regions) => (0..shape.triangle_count() as u32)
                        .map(|t| regions[own.source(t) as usize])
                        .collect(),
                    None => Vec::new(),
                };
                let protected = match protect {
                    Some(_) => flags(shape.vertex_count(), &self.joined_vertices()?)?,
                    None => Vec::new(),
                };
                run(shape, &protected, &regions)
            }
            None => {
                let (mesh, to) = join_identical_mapped(&self.mesh)?;
                let protected = flags(mesh.vertex_count(), &to)?;
                listening!(input = reports::Input::joined(&to, mesh.vertex_count()));
                run(&mesh, &protected, regions.as_deref().unwrap_or(&[]))
            }
        };
        let made = mesh.map_err(err)?;
        let mesh = self.finish_new_surface(made.mesh.clone())?;
        listening! {
            let faces = made.report.triangle_provenance.iter();
            let faces = faces.map(|face| match face.source_triangles.first() {
                Some(&t) => input.own_triangle(t) as i32,
                None => -1,
            });
            reports::source(Some(Source::of_triangles(faces.collect())));
            reports::note(&made.report, vec![input]);
            reports::note_result(&made.mesh, &mesh);
        }
        Ok(mesh_data(&mesh))
    }

    pub fn smooth(&self, iterations: u32, keep_volume: bool, settings: &Value) -> Result<Value> {
        let options = Settings(settings).smoothing(iterations, keep_volume)?;
        let smooth = smooth_mesh(&self.shape()?.mesh, options).map_err(err)?;
        let mesh = self.moved(&smooth.mesh)?;
        listening! {
            reports::note(&smooth.report, vec![self.as_input()?]);
            reports::note_result(&smooth.mesh, &mesh);
            reports::same(self, &mesh)?;
        }
        Ok(mesh_data(&mesh))
    }

    pub fn subdivide(&self, levels: u32, smooth: bool, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let options = |scheme| settings.subdivision(scheme);
        let limits = settings.limits::<MeshOpsLimits>()?;
        if settings.number("limits")?.is_some() {
            let count = self
                .mesh
                .triangle_count()
                .saturating_mul(4_usize.saturating_pow(levels));
            let limit = limits.max_output_triangles;
            if count > limit {
                return Err(err(format!(
                    "subdivide makes {count} triangles, above the limit of {limit}"
                )));
            }
        }
        let mut channels = self.channels()?;
        let mut shape = self.shape()?.mesh.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let mut steps = Subdivided::new(self, smooth)?;
        for _ in 0..levels {
            let fine = subdivide_mesh(&channels, options(SubdivisionScheme::Midpoint)?);
            let fine = fine.map_err(err)?;
            listening! {
                steps.faces(&fine.report.triangle_provenance);
                if !smooth {
                    steps.level(&fine.report);
                }
            }
            channels = fine.mesh;
            if smooth {
                let fine = subdivide_mesh(&shape, options(SubdivisionScheme::Loop)?);
                let fine = fine.map_err(err)?;
                listening!(steps.level(&fine.report));
                shape = fine.mesh;
            }
        }
        listening!(steps.done(self, &channels));
        // Midpoints lie on the old surface, so its normals still fit.
        Ok(mesh_data(&if smooth {
            on_positions(&channels, &shape)?
        } else {
            channels
        }))
    }

    /// Every vertex moves along its normal.
    pub fn offset(&self, distance: f64, settings: &Value) -> Result<Value> {
        let operation = OffsetOperation::Surface { distance };
        let settings = Settings(settings);
        let result = offset_mesh(&self.shape()?.mesh, operation, settings.offset()?);
        self.offset_reply(&result.map_err(err)?, &settings)
    }
}

/// Which corner of a source vertex an output vertex is: its layer, or a wall
/// that shares no vertex with another one.
type PlateCorner = (u32, u32, u32);

impl MeshHandle {
    /// A plate with the channels of the surface on both layers. The walls get
    /// those of the rim and flat normals.
    pub(crate) fn plate_reply(
        &self,
        result: &MeshOffsetResult,
        settings: &Settings,
    ) -> Result<Value> {
        let wall = settings.wall()?;
        let layers = settings.layer_normals()?;
        // Walls that share the vertices of the rim have no edge there.
        let sharp = settings.sharp_walls()? == BoundaryWallSeamPolicy::DuplicateBoundaryVertices;
        let shape = self.shape()?;
        let from = self.mesh.attributes();
        let old = self.mesh.triangle_materials();
        let origin = &result.report.vertex_provenance;
        let mut numbers: HashMap<PlateCorner, u32> = HashMap::new();
        let (mut vertices, mut sources) = (Vec::new(), Vec::new());
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut triangles = Vec::with_capacity(result.mesh.triangle_count());
        let mut materials = Vec::new();
        for (t, &triangle) in result.mesh.triangles().iter().enumerate() {
            let made = &result.report.triangle_provenance[t];
            let source = shape.source(made.source_triangle) as usize;
            let joined = shape.mesh.triangles()[made.source_triangle as usize];
            let own = self.mesh.triangles()[source];
            // 0 and 1 are the layers. Each wall stands alone.
            let (part, side) = match made.role {
                OffsetTriangleRole::Surface | OffsetTriangleRole::PositiveLayer => (0, 1.0),
                OffsetTriangleRole::NegativeLayer => (1, -1.0),
                OffsetTriangleRole::BoundaryWallFirst { source_edge }
                | OffsetTriangleRole::BoundaryWallSecond { source_edge } => {
                    let corner = joined.iter().position(|&v| v == source_edge[0]);
                    let edge = 3 * made.source_triangle as usize + corner.unwrap_or(0);
                    (2 + edge as u32, 0.0)
                }
            };
            let [a, b, c] = triangle.map(|v| Vec3::from(result.mesh.vertices()[v as usize]));
            let flat = (b - a).cross(c - a).normalize_or_zero().to_array();
            triangles.push(triangle.map(|v| {
                let corner = joined
                    .iter()
                    .position(|&j| j == origin[v as usize].source_vertex);
                let own = own[corner.unwrap_or(0)];
                let positive = matches!(
                    origin[v as usize].role,
                    OffsetVertexRole::Surface
                        | OffsetVertexRole::PositiveLayer
                        | OffsetVertexRole::PositiveWallRail
                );
                let (part, side) = match part {
                    0 | 1 => (part, side),
                    _ if sharp => (part, side),
                    _ if positive => (0, 1.0),
                    _ => (1, -1.0),
                };
                *numbers.entry((v, own, part)).or_insert_with(|| {
                    vertices.push(result.mesh.vertices()[v as usize]);
                    sources.push(own as usize);
                    normals.push(match (&from.normals, part) {
                        (Some(normals), 0 | 1) => {
                            let side = match layers {
                                OffsetAttributePolicy::PreserveSource => 1.0,
                                _ => side,
                            };
                            normals[own as usize].map(|n| n * side)
                        }
                        _ => flat,
                    });
                    vertices.len() as u32 - 1
                })
            }));
            let kept = old.map_or(0, |ids| ids[source]);
            materials.push(if part > 1 { wall.unwrap_or(kept) } else { kept });
        }
        let attributes = MeshAttributes {
            normals: (from.normals.is_some() && layers != OffsetAttributePolicy::DropDirectional)
                .then_some(normals),
            tex_coords_0: from
                .tex_coords_0
                .as_ref()
                .map(|uvs| sources.iter().map(|&v| uvs[v]).collect()),
            colors_0: from
                .colors_0
                .as_ref()
                .map(|colors| sources.iter().map(|&v| colors[v]).collect()),
            ..Default::default()
        };
        let materials = (old.is_some() || wall.is_some()).then_some(materials);
        let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, materials);
        let mesh = mesh.map_err(err)?;
        listening! {
            let faces = result.report.triangle_provenance.iter();
            let faces = faces.map(|face| match face.role {
                OffsetTriangleRole::BoundaryWallFirst { .. }
                | OffsetTriangleRole::BoundaryWallSecond { .. } => -1,
                _ => shape.source(face.source_triangle) as i32,
            });
            let vertices = sources.iter().map(|&v| v as i32).collect();
            let from = Source::of_vertices(&self.mesh, faces.collect(), vertices);
            reports::source(Some(from));
            reports::note(&result.report, vec![self.as_input()?]);
            reports::note_result(&result.mesh, &mesh);
        }
        let pairs = crossings_of(result).into_iter();
        let pairs: Vec<_> = pairs.flat_map(|(a, b)| [a, b]).collect();
        Ok(mesh_reply(&mesh)
            .set("crossings", u32s(&pairs))
            .set("crossingKinds", crossing_kinds(result))
            .done())
    }

    /// The normals that a moved surface gets: new ones, the old ones or none.
    pub(crate) fn with_layer_normals(
        &self,
        mesh: Mesh,
        normals: OffsetAttributePolicy,
    ) -> Result<Mesh> {
        let mut attributes = mesh.attributes().clone();
        match normals {
            OffsetAttributePolicy::LayerAware => return Ok(mesh),
            OffsetAttributePolicy::PreserveSource => {
                let source = self.mesh.attributes();
                attributes.normals = source.normals.clone();
                attributes.tangents = source.tangents.clone();
            }
            OffsetAttributePolicy::DropDirectional => {
                attributes.normals = None;
                attributes.tangents = None;
            }
        }
        Mesh::new_with_attributes(
            mesh.vertices().to_vec(),
            mesh.triangles().to_vec(),
            attributes,
            mesh.triangle_materials().map(<[u32]>::to_vec),
        )
        .map_err(err)
    }

    pub(crate) fn offset_reply(
        &self,
        result: &MeshOffsetResult,
        settings: &Settings,
    ) -> Result<Value> {
        let pairs = self.source_pairs(self, crossings_of(result).into_iter())?;
        let normals = settings.layer_normals()?;
        let mesh = self.with_layer_normals(self.moved(&result.mesh)?, normals)?;
        listening! {
            reports::note(&result.report, vec![self.as_input()?]);
            reports::note_result(&result.mesh, &mesh);
            reports::same(self, &mesh)?;
        }
        Ok(mesh_reply(&mesh)
            .set("crossings", u32s(&pairs))
            .set("crossingKinds", crossing_kinds(result))
            .done())
    }
}

#[wasm_bindgen]
impl MeshHandle {
    /// An open surface becomes a closed plate.
    pub fn thicken(&self, thickness: f64, side: &str, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let options = settings.offset()?;
        let result = offset_mesh(&self.shape()?.mesh, plate(thickness, side)?, options);
        self.plate_reply(&result.map_err(err)?, &settings)
    }

    /// Joins equal vertices and removes flat, double and unused elements.
    pub fn weld(&self, distance: f32, settings: &Value) -> Result<Value> {
        let clean = cleanup_mesh(&self.mesh, Settings(settings).weld(distance)?);
        let clean = clean.map_err(err)?;
        listening! {
            let faces = clean.report.output_triangle_sources.iter();
            let vertices = clean.report.output_vertex_sources.iter();
            let vertices = vertices.map(|all| all.first().map_or(-1, |&v| v as i32));
            let faces = faces.map(|&t| t as i32).collect();
            let from = Source::of_vertices(&self.mesh, faces, vertices.collect());
            reports::source(Some(from));
            reports::note(&clean.report, vec![Default::default()]);
        }
        Ok(mesh_data(&clean.mesh))
    }

    pub fn orient(&self, settings: &Value) -> Result<Value> {
        let shape = self.shape()?;
        let options = Settings(settings).orientation()?;
        let result = orient_mesh(&shape.mesh, options).map_err(err)?;
        note!(&result.report, self.as_input()?);
        self.turned(&result.report.flipped_triangles)
    }
}

impl MeshHandle {
    /// The mesh with these triangles of the joined shape turned around.
    pub(crate) fn turned(&self, flipped: &[u32]) -> Result<Value> {
        let shape = self.shape()?;
        let mut triangles = self.mesh.triangles().to_vec();
        let mut attributes = self.mesh.attributes().clone();
        let mut turned = vec![0i32; self.mesh.vertex_count()];
        for t in 0..shape.mesh.triangle_count() as u32 {
            for v in triangles[shape.source(t) as usize] {
                turned[v as usize] += 1;
            }
        }
        for &t in flipped {
            let triangle = &mut triangles[shape.source(t) as usize];
            for v in *triangle {
                turned[v as usize] -= 2;
            }
            triangle.swap(1, 2);
        }
        if let Some(normals) = &mut attributes.normals {
            for (normal, turned) in normals.iter_mut().zip(&turned) {
                if *turned < 0 {
                    *normal = normal.map(|v| -v);
                }
            }
        }
        let materials = self.mesh.triangle_materials().map(<[u32]>::to_vec);
        let vertices = self.mesh.vertices().to_vec();
        let mesh =
            Mesh::new_with_attributes(vertices, triangles, attributes, materials).map_err(err)?;
        listening!(reports::same(self, &mesh)?);
        Ok(mesh_reply(&mesh)
            .set("flipped", flipped.len() as u32)
            .done())
    }
}

#[wasm_bindgen]
impl MeshHandle {
    pub fn extract(&self, triangles: &[u32], settings: &Value) -> Result<Value> {
        let options = Settings(settings).subset()?;
        let subset = extract_mesh_triangles(&self.mesh, triangles, options).map_err(err)?;
        listening!(self.subset(&subset.maps));
        Ok(mesh_data(&subset.mesh))
    }

    /// Handles are vertices of this mesh and where they go; the rest follows.
    /// `free` in the settings names the only vertices that may follow.
    pub fn deform(&self, vertices: &[u32], targets: &[f32], settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let handles = self.deformation_handles(vertices, targets)?;
        let free = self.free_vertices(&settings, &handles)?;
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: free.as_deref(),
        };
        let options = settings.deformation()?;
        let result = deform_mesh(&self.shape()?.mesh, constraints, options).map_err(err)?;
        let mesh = self.moved(&result.mesh)?;
        listening!(self.deformed(&result, &mesh)?);
        Ok(mesh_reply(&mesh)
            .set("converged", result.report.converged)
            .done())
    }

    /// Only what can be seen from outside.
    #[wasm_bindgen(js_name = outerShell)]
    pub fn outer_shell(&self, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        if self.shape()?.faults() != 0 {
            return Err(err("the mesh must be closed to have an outer shell"));
        }
        let fill = [
            ("winding", OuterShellFillRule::NonZeroWinding),
            ("parity", OuterShellFillRule::Parity),
        ];
        // Only this one looks at the walls of rooms and at doubled parts as
        // they are; the usual way takes every part as a solid.
        if let Some(fill_rule) = settings.choice("fill", &fill)? {
            let semantics = OuterShellSemantics {
                fill_rule,
                boundary: OuterShellBoundarySelection::RegularizedBoundary,
            };
            let shell =
                extract_outer_shell(&self.shape()?.mesh, semantics, settings.outer_shell()?);
            let shell = shell.map_err(err)?;
            listening! {
                let faces = &shell.report.triangle_provenance;
                let from = |t: usize| Some(faces[t].owner);
                reports::on_shape(self, Mat4::IDENTITY, &shell.mesh, from)?;
                reports::note(&shell.report, vec![self.as_input()?]);
            }
            return Ok(mesh_data(&shell.mesh));
        }
        let steps = told::count();
        let mut solids = Vec::new();
        let parts = self.parts(ComponentConnectivity::Edge)?;
        // The caller's triangle for each one, only when somebody listens.
        let mut origins = told::taken().into_iter();
        for part in parts {
            let mut from = origins.next().unwrap_or_default();
            // The walls of a room face into it. As a solid, the room is hidden.
            let part = if signed_volume(&part) < 0.0 {
                part.reversed_winding().map_err(err)?
            } else {
                part
            };
            let solid = MeshHandle::from_mesh(part).without_crossings(settings.outer_shell()?)?;
            if let Some(new) = told::taken().pop() {
                from = told::through(&from, &new);
            }
            solids.push((solid, from));
        }
        // Two by two, so that no part is cut more often than needed.
        let engine = BooleanEngine::new();
        let still = Mat4::IDENTITY.to_cols_array();
        while solids.len() > 1 {
            let mut joined = Vec::with_capacity(solids.len().div_ceil(2));
            let mut rest = solids.into_iter();
            while let Some((a, from_a)) = rest.next() {
                let Some((b, from_b)) = rest.next() else {
                    joined.push((a, from_a));
                    break;
                };
                let both = engine
                    .compute("union", &a, &still, &b, &still, &[])?
                    .take()
                    .ok_or_else(|| err("the parts could not be joined"))?;
                joined.push((both, told::taken_from(&from_a, &from_b)));
            }
            solids = joined;
        }
        let Some((whole, from)) = solids.pop() else {
            return Ok(mesh_data(&self.mesh));
        };
        // Together the parts can still enclose rooms.
        let meshes = whole.parts(ComponentConnectivity::Edge)?;
        let kept = told::taken();
        told::forget(steps);
        if meshes.len() < 2 {
            told::on_surface(&self.mesh, &whole.mesh, &from);
            return Ok(mesh_data(&whole.mesh));
        }
        let seen = |part: &&Mesh| signed_volume(part) > 0.0;
        let seen: Vec<_> = meshes.iter().filter(seen).map(MeshInstance::new).collect();
        let options = MeshConcatenationOptions {
            limits: settings.limits()?,
        };
        let all = concatenate_mesh_instances(&seen, options).map_err(err)?;
        let kept = kept.iter().zip(&meshes);
        let kept: Vec<_> = kept
            .filter(|(_, part)| signed_volume(part) > 0.0)
            .flat_map(|(ids, _)| told::through(&from, ids))
            .collect();
        told::on_surface(&self.mesh, &all.mesh, &kept);
        Ok(mesh_data(&all.mesh))
    }

    /// One mesh per connected part.
    pub fn separate(&self, settings: &Value) -> Result<Value> {
        let connected = Settings(settings).connectivity()?;
        Ok(list(self.parts(connected)?.iter().map(mesh_data)))
    }

    /// One closed mesh per enclosed volume.
    pub fn volumes(&self, settings: &Value) -> Result<Value> {
        use crater::OpenDomainPolicy::{ConnectSides, IgnoreFragments, Reject};
        let open = [
            ("connect", ConnectSides),
            ("ignore", IgnoreFragments),
            ("stop", Reject),
        ];
        let settings = Settings(settings);
        let open = settings.choice("open", &open)?;
        let options = crater::MeshDomainOptions {
            exclude_outer_domain: settings.flag("outside")? != Some(true),
            open_policy: open.unwrap_or(ConnectSides),
            // Faces that lie on each other count as one wall, or as many.
            resolve_exact_face_stacks: settings.flag("keepStacks")? != Some(true),
            limits: settings.limits()?,
            ..Default::default()
        };
        let domains = decompose_mesh_domains(&self.shape()?.mesh, options).map_err(err)?;
        let shells = domains.split().map_err(err)?;
        listening! {
            reports::note(&domains.diagnostics(), vec![self.as_input()?]);
            reports::note(&domains.labels().to_vec(), vec![self.as_input()?]);
            reports::note(&shells, vec![self.as_input()?]);
        }
        let shape = self.shape()?;
        let sides = [false, true].map(|flipped| Placed {
            source: &self.mesh,
            shape,
            matrix: Mat4::IDENTITY,
            flipped,
        });
        let meshes = shells.iter().map(|shell| {
            let sources = &shell.triangle_provenance;
            attach(&shell.mesh, &sides, |t| Origin::Source {
                operand: sources[t].winding_reversed.into(),
                triangle: sources[t].source_triangle,
            })
            .and_then(|mesh| {
                listening! {
                    let from = |t: usize| Some(sources[t].source_triangle);
                    reports::on_shape(self, Mat4::IDENTITY, &mesh, from)?;
                }
                Ok(mesh_data(&mesh))
            })
        });
        Ok(list(meshes.collect::<Result<Vec<_>>>()?))
    }

    /// Lines where `values`, one per vertex, reach each level.
    pub fn isolines(&self, values: &[f64], levels: &[f64], settings: &Value) -> Result<Contours> {
        let (shape, values) = self.scalar_field(values)?;
        let options = Settings(settings).slicing()?;
        let limits = Settings(settings).limits::<MultiContourLimits>()?;
        let found = scalar_multilevel_isocontours(shape, &values, levels, options, limits);
        let found = found.map_err(err)?;
        note!(&found, self.as_input()?);
        let mut contours = Contours::default();
        for level in &found.levels {
            contours.add(&level.contour, self.shape()?);
        }
        Ok(contours)
    }

    /// The surface between neighbouring levels, `null` where nothing is.
    pub fn isobands(&self, values: &[f64], levels: &[f64], settings: &Value) -> Result<Value> {
        let (shape, values) = self.scalar_field(values)?;
        // The slice options are for the lines in the engine's result, which
        // `isolines` returns. They do not change the bands.
        let limits = Settings(settings).limits::<MultiContourLimits>()?;
        let found = scalar_isobands(shape, &values, levels, Default::default(), limits);
        let found = found.map_err(err)?;
        note!(&found, self.as_input()?);
        let whole = self.shape()?;
        let bands = found.bands.iter().map(|band| {
            let Some(mesh) = &band.mesh else {
                listening!(reports::source(None));
                return Ok(Value::NULL);
            };
            let placed = Placed {
                source: &self.mesh,
                shape: whole,
                matrix: Mat4::IDENTITY,
                flipped: false,
            };
            attach(mesh, &[placed], |t| Origin::Source {
                operand: 0,
                triangle: band.triangle_provenance[t],
            })
            .and_then(|mesh| {
                listening! {
                    let from = |t: usize| Some(band.triangle_provenance[t]);
                    reports::on_shape(self, Mat4::IDENTITY, &mesh, from)?;
                }
                Ok(mesh_data(&mesh))
            })
        });
        Ok(list(bands.collect::<Result<Vec<_>>>()?))
    }
}

impl MeshHandle {
    fn scalar_field(&self, values: &[f64]) -> Result<(&Mesh, Vec<f64>)> {
        if values.len() != self.mesh.vertex_count() {
            return Err(err("there must be one value per vertex"));
        }
        let shape = &self.shape()?.mesh;
        let mut joined = vec![0.0; shape.vertex_count()];
        for (&to, &value) in self.joined_vertices()?.iter().zip(values) {
            if to != NONE {
                joined[to as usize] = value;
            }
        }
        Ok((shape, joined))
    }

    fn parts(&self, connected: ComponentConnectivity) -> Result<Vec<Mesh>> {
        let parts = MeshComponents::analyze(&self.shape()?.mesh, connected);
        self.parts_of(parts.triangle_components(), parts.component_count())
    }

    /// The part of each triangle of the shape is known.
    pub(crate) fn parts_of(&self, labels: &[u32], count: usize) -> Result<Vec<Mesh>> {
        let shape = self.shape()?;
        let mut ids = vec![Vec::new(); count];
        for (t, &part) in labels.iter().enumerate() {
            ids[part as usize].push(shape.source(t as u32));
        }
        let extract = |ids: &Vec<u32>| {
            let part = extract_mesh_triangles(&self.mesh, ids, MeshSubsetOptions::default());
            let part = part.map_err(err)?;
            listening!(self.subset(&part.maps));
            Ok(part.mesh)
        };
        ids.iter().map(extract).collect()
    }

    /// A part whose own surface cuts itself gets a new one, without UVs.
    fn without_crossings(self, options: OuterShellOptions) -> Result<Self> {
        if self
            .crossing_pairs(
                CollisionOptions::default(),
                SelfCollisionFilter::ExcludeSharedVertex,
            )?
            .is_empty()
        {
            return Ok(self);
        }
        let semantics = OuterShellSemantics {
            fill_rule: OuterShellFillRule::NonZeroWinding,
            boundary: OuterShellBoundarySelection::RegularizedBoundary,
        };
        // The arrangement of one crossing surface often rounds to flat
        // triangles, which it refuses.
        let shell = extract_outer_shell(&self.shape()?.mesh, semantics, options);
        let shell = shell.map_err(|_| {
            err("a connected part cuts through itself; only separate parts can be joined")
        })?;
        listening! {
            let faces = &shell.report.triangle_provenance;
            let own = |face: &crater::ShellTriangleProvenance| self.shape().map(|shape| shape.source(face.owner) as i32);
            let faces = faces.iter().map(own).collect::<Result<_>>()?;
            reports::source(Some(Source::of_triangles(faces)));
        }
        Ok(Self::from_mesh(shell.mesh))
    }

    pub(crate) fn crossing_pairs(
        &self,
        options: CollisionOptions,
        self_collision: SelfCollisionFilter,
    ) -> Result<Vec<(u32, u32)>> {
        let options = CollisionOptions {
            self_collision,
            ..options
        };
        let found = self
            .collider()?
            .self_contacts(Mat4::IDENTITY, options)
            .map_err(err)?;
        let pairs = found.contacts.iter();
        Ok(pairs
            .map(|c| (c.pair.triangle_a, c.pair.triangle_b))
            .collect())
    }

    pub(crate) fn deformation_handles(
        &self,
        vertices: &[u32],
        targets: &[f32],
    ) -> Result<Vec<DeformationHandle>> {
        let targets = cells(targets)?;
        if targets.len() != vertices.len() {
            return Err(err("every handle needs one target of three numbers"));
        }
        // The doubles of a vertex at a seam are one vertex here.
        let mut seen = std::collections::HashSet::new();
        let handles = self.joined_ids(vertices)?.into_iter().zip(targets);
        Ok(handles
            .filter(|(vertex, _)| seen.insert(*vertex))
            .map(|(vertex, target)| DeformationHandle { vertex, target })
            .collect())
    }

    /// The vertices of the joined shape in the setting `free`.
    pub(crate) fn free_vertices(
        &self,
        settings: &Settings,
        handles: &[DeformationHandle],
    ) -> Result<Option<Vec<u32>>> {
        let Some(free) = settings.uints("free")? else {
            return Ok(None);
        };
        let mut free = self.joined_ids(&free)?;
        free.retain(|v| handles.iter().all(|handle| handle.vertex != *v));
        free.sort_unstable();
        free.dedup();
        Ok(Some(free))
    }

    pub(crate) fn collider(&self) -> Result<MeshCollider> {
        Ok(MeshCollider::new(&self.shape()?.mesh))
    }
}

/// What this mesh is like.
#[wasm_bindgen]
impl MeshHandle {
    pub fn components(&self, settings: &Value) -> Result<Value> {
        let connected = Settings(settings).connectivity()?;
        let parts = MeshComponents::analyze(&self.shape()?.mesh, connected);
        self.labels(parts.triangle_components(), parts.component_count())
    }

    /// Areas between edges that are sharper than `angle` degrees.
    pub fn segment(&self, angle: f64, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let options = settings.segmentation(angle)?;
        let curvature = self.face_values(&settings)?;
        let groups = self.face_groups(&settings)?;
        let signals = FaceSegmentationSignals {
            curvature: curvature.as_deref(),
            feature_labels: groups.as_deref(),
        };
        let mesh = self.segmented_shape(&settings)?;
        let found = segment_mesh(&mesh, signals, options).map_err(err)?;
        note!(&found, self.as_input()?);
        let labels: Vec<u32> = found
            .faces
            .iter()
            .map(|f| f.region.unwrap_or(NONE))
            .collect();
        self.labels(&labels, found.regions.len())
    }

    pub fn curvature(&self, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let shape = &self.shape()?.mesh;
        let found = analyze_curvature(shape, settings.curvature()?).map_err(err)?;
        note!(&found, self.as_input()?);
        let details = settings.flag("details")? == Some(true);
        let details = details.then(|| self.curvature_details(&found));
        let (kinds, index, curved) = match details.transpose()? {
            Some((kinds, index, curved)) => (Some(kinds), Some(index), Some(curved)),
            None => (None, None, None),
        };
        let channel = |value: &dyn Fn(&VertexCurvature) -> Option<f64>| {
            let values = found.vertices.iter();
            let joined: Vec<f32> = values
                .map(|v| value(v).map_or(f32::NAN, |v| v as f32))
                .collect();
            Ok::<_, Error>(f32s(&self.per_vertex(&joined, f32::NAN)?))
        };
        Ok(Reply::new()
            .set("mean", channel(&|v| v.signed_mean_curvature)?)
            .set("gaussian", channel(&|v| v.gaussian_curvature)?)
            .set(
                "min",
                channel(&|v| v.principal_curvatures.map(|[a, b]| a.min(b)))?,
            )
            .set(
                "max",
                channel(&|v| v.principal_curvatures.map(|[a, b]| a.max(b)))?,
            )
            .some("kinds", kinds)
            .some("shapeIndex", index)
            .some("curvedness", curved)
            .done())
    }

    /// The way along the surface from the nearest of `sources` to every
    /// vertex. `Infinity` on parts without a source.
    pub fn geodesics(
        &self,
        sources: &[u32],
        exact: bool,
        settings: &Value,
    ) -> Result<Float32Array> {
        let surface = self.geodesic_surface(exact, &Settings(settings))?;
        note!(surface.topology(), self.as_input()?);
        let field = surface.distances(&self.joined_ids(sources)?).map_err(err)?;
        let joined: Vec<f32> = field.vertex_distances().iter().map(|&d| d as f32).collect();
        Ok(f32s(&self.per_vertex(&joined, f32::INFINITY)?))
    }

    /// The shortest way over the surface: x, y, z per point.
    #[wasm_bindgen(js_name = geodesicPath)]
    pub fn geodesic_path(
        &self,
        from: u32,
        to: u32,
        exact: bool,
        settings: &Value,
    ) -> Result<Value> {
        let ends = self.joined_ids(&[from, to])?;
        let surface = self.geodesic_surface(exact, &Settings(settings))?;
        let field = surface.distances(&ends[..1]).map_err(err)?;
        if !exact {
            return self.walked_path(&field, ends[1]);
        }
        let Some(path) = field.exact_path_to(ends[1]).map_err(err)? else {
            return Ok(Value::NULL);
        };
        note!(&path, self.as_input()?);
        let first = self.first_vertices()?;
        let points: Vec<_> = path.points.iter().map(|p| p.position).collect();
        let along: Vec<_> = path.points.iter().map(|p| p.distance_from_source).collect();
        let places = path.points.iter().map(|p| match p.location {
            ExactPathLocation::Vertex(v) => (0, [first[v as usize]; 2]),
            ExactPathLocation::Edge { vertices, .. } => (1, vertices.map(|v| first[v as usize])),
        });
        Ok(path_reply(&points, &along, path.distance, places))
    }

    /// Pairs of triangles that touch: one of this mesh, one of the other.
    pub fn collisions(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        settings: &Value,
    ) -> Result<Uint32Array> {
        let options = Settings(settings).collision()?;
        let (a, b) = (self.collider()?, other.collider()?);
        let (a, b) = (
            a.instance(matrix(matrix_a)?).map_err(err)?,
            b.instance(matrix(matrix_b)?).map_err(err)?,
        );
        let pairs = a.colliding_pairs(b, options);
        let pairs = pairs.iter().map(|p| (p.triangle_a, p.triangle_b));
        Ok(u32s(&self.source_pairs(other, pairs)?))
    }

    /// Where the triangles of two meshes touch or cut each other: the pairs,
    /// and the points of each pair's contact.
    pub fn contacts(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let mut options = settings.collision()?;
        if settings.flag("first")? == Some(true) {
            options.search = CollisionSearch::Any;
        }
        let (a, b) = (self.collider()?, other.collider()?);
        let found = a
            .instance(matrix(matrix_a)?)
            .map_err(err)?
            .collide(b.instance(matrix(matrix_b)?).map_err(err)?, options);
        note!(&found, self.as_input()?, other.as_input()?);
        let contacts = &found.contacts;
        let pairs = contacts
            .iter()
            .map(|c| (c.pair.triangle_a, c.pair.triangle_b));
        let places: Vec<Vec<[f32; 3]>> = contacts
            .iter()
            .map(|contact| {
                let points = match &contact.geometry {
                    ContactGeometry::Point(point) => std::slice::from_ref(point),
                    ContactGeometry::Segment(ends) => &ends[..],
                    ContactGeometry::Polygon(points) => &points[..],
                };
                points.iter().map(|p| p.position.to_array()).collect()
            })
            .collect();
        let flat = contacts.iter().map(|contact| {
            u8::from(matches!(
                contact.kind,
                TriangleContactKind::CoplanarTouch | TriangleContactKind::CoplanarOverlap
            ))
        });
        Ok(Reply::new()
            .set("triangles", u32s(&self.source_pairs(other, pairs)?))
            .set("offsets", u32s(&offsets(places.iter().map(Vec::len))))
            .set("points", f32s(places.concat().as_flattened()))
            .set(
                "flat",
                Uint8Array::from(flat.collect::<Vec<_>>().as_slice()),
            )
            .done())
    }

    /// Pairs of triangles of this mesh that cut each other. Neighbours that
    /// only share an edge or a corner do not count.
    #[wasm_bindgen(js_name = selfCollisions)]
    pub fn self_collisions(&self, settings: &Value) -> Result<Uint32Array> {
        let settings = Settings(settings);
        let pairs = self.crossing_pairs(settings.collision()?, settings.neighbors_skipped()?)?;
        let pairs = pairs.into_iter();
        Ok(u32s(&self.source_pairs(self, pairs)?))
    }

    /// The lines where two surfaces cut each other.
    #[wasm_bindgen(js_name = crossingLines)]
    pub fn crossing_lines(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        settings: &Value,
    ) -> Result<Contours> {
        let (a, b) = (self.collider()?, other.collider()?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let found = a
            .trace_intersection(b, Settings(settings).line_intersection()?)
            .map_err(err)?;
        lines_of(&found, self, other)
    }

    #[wasm_bindgen(js_name = selfCrossingLines)]
    pub fn self_crossing_lines(&self, settings: &Value) -> Result<Contours> {
        let settings = Settings(settings);
        let options = IntersectionOptions {
            self_collision: settings.neighbors_skipped()?,
            ..settings.line_intersection()?
        };
        let collider = self.collider()?;
        let found = collider
            .trace_self_intersection(Mat4::IDENTITY, options)
            .map_err(err)?;
        lines_of(&found, self, self)
    }

    /// Edges sharper than `angle` degrees: two points of three numbers each.
    #[wasm_bindgen(js_name = sharpEdges)]
    pub fn sharp_edges(&self, angle: f64) -> Result<Float32Array> {
        let shape = &self.shape()?.mesh;
        let edges = extract_crease_edges(shape, angle.to_radians()).map_err(err)?;
        let ends = edges.as_flattened().iter();
        let points: Vec<_> = ends.map(|&v| shape.vertices()[v as usize]).collect();
        Ok(f32s(points.as_flattened()))
    }

    /// The rims of holes and open surfaces, in the direction of the triangles
    /// along them. Closed ones start at the vertex with the lowest number.
    #[wasm_bindgen(js_name = openEdges)]
    pub fn open_edges(&self) -> Result<Contours> {
        let shape = &self.shape()?.mesh;
        let adjacency = MeshAdjacency::build(shape).map_err(err)?;
        let on_rim: HashSet<u32> = adjacency
            .boundary_paths()
            .flat_map(|path| path.vertices().to_vec())
            .collect();
        let along: HashSet<[u32; 2]> = shape
            .triangles()
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
            .filter(|edge| edge.iter().all(|v| on_rim.contains(v)))
            .collect();
        let mut contours = Contours::default();
        let mut count = 0;
        for path in adjacency.boundary_paths() {
            let vertices = path.vertices();
            let keep = match path.is_closed() && vertices.first() == vertices.last() {
                true => vertices.len() - 1,
                false => vertices.len(),
            };
            let mut vertices = vertices[..keep].to_vec();
            if !along.contains(&[vertices[0], vertices[1]]) {
                vertices.reverse();
            }
            if path.is_closed() {
                let lowest = (0..keep).min_by_key(|&i| vertices[i]);
                vertices.rotate_left(lowest.unwrap_or(0));
            }
            let points = vertices.iter();
            contours
                .points
                .extend(points.flat_map(|&v| shape.vertices()[v as usize].map(f64::from)));
            contours.sizes.push(keep as u32);
            contours.closed.push(path.is_closed().into());
            count += 1;
        }
        contours.layers.push(count);
        Ok(contours)
    }

    /// Smooth normals, also across UV seams. Larger triangles count more.
    #[wasm_bindgen(js_name = vertexNormals)]
    pub fn vertex_normals(&self, settings: &Value) -> Result<Float32Array> {
        let weights = Settings(settings).normal_weights()?;
        let joined = vertex_normals(&self.shape()?.mesh, weights);
        Ok(f32s(self.per_vertex(&joined, [0.0; 3])?.as_flattened()))
    }

    #[wasm_bindgen(js_name = faceNormals)]
    pub fn face_normals(&self) -> Float32Array {
        f32s(crater::face_normals(&self.mesh).as_flattened())
    }

    pub fn sample(&self, count: u32, seed: u32, settings: &Value) -> Result<Value> {
        let preparation = SurfaceSamplerPreparationOptions::default();
        let sampler = PreparedSurfaceSampler::new(&self.mesh, preparation).map_err(err)?;
        let options = Settings(settings).sampling(count, seed)?;
        let found = sampler.sample(options).map_err(err)?;
        note!(&found, Default::default());
        let samples = found.samples;
        let points: Vec<_> = samples.iter().map(|s| s.position).collect();
        let normals: Vec<_> = samples.iter().map(|s| s.geometric_normal).collect();
        let triangles: Vec<_> = samples.iter().map(|s| s.provenance.triangle).collect();
        Ok(Reply::new()
            .set("points", f32s(points.as_flattened()))
            .set("normals", f32s(normals.as_flattened()))
            .set("triangles", u32s(&triangles))
            .done())
    }

    /// The distance of each point, negative inside the closed mesh.
    #[wasm_bindgen(js_name = signedDistances)]
    pub fn signed_distances(&self, points: &[f32], settings: &Value) -> Result<Float32Array> {
        let fill = Settings(settings).fill()?;
        let query = MeshQuery::new(&self.shape()?.mesh);
        let found = query.signed_distances(&points_of(points)?, fill);
        Ok(f32s(&found))
    }

    /// Distances on a grid over the mesh and `padding` around it.
    #[wasm_bindgen(js_name = distanceField)]
    pub fn distance_field(
        &self,
        size: &[u32],
        padding: f64,
        sign: &str,
        settings: &Value,
    ) -> Result<Value> {
        let request = distance_request(size, padding, sign, &Settings(settings))?;
        let shape = self.shape()?;
        let map = PreparedDistanceMesh::new(&shape.mesh)
            .map_err(err)?
            .distance_map(request)
            .map_err(err)?;
        note!(&map.report, self.as_input()?);
        let nearest = map.closest_triangles.as_ref().map(|found| {
            let found = found.iter().map(|&t| shape.source(t));
            u32s(&found.collect::<Vec<_>>())
        });
        Ok(field_reply(&map.grid)
            .set("values", f32s(&map.values))
            .some("triangles", nearest)
            .done())
    }

    /// The smallest distance between two surfaces.
    pub fn distance(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let mut options = ProximityOptions::default();
        if let Some(tolerance) = settings.from_zero("tolerance")? {
            options.contact_tolerance = tolerance;
        }
        let (a, b) = (self.proximity(&settings)?, other.proximity(&settings)?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let found = if settings.flag("exact")? == Some(true) {
            a.minimum_distance_exact(b, options)
        } else {
            a.minimum_distance(b, options)
        };
        let found = found.map_err(err)?;
        // One solid inside another has a gap between the surfaces, too.
        note!(&found, self.as_input()?, other.as_input()?);
        let solid = self.shape()?.faults() == 0 && other.shape()?.faults() == 0;
        let overlapping = solid
            && match a.signed_separation(b, options) {
                Ok(separation) => {
                    note!(&separation, self.as_input()?, other.as_input()?);
                    matches!(separation, SignedSeparation::Determinate {
                        signed_distance, ..
                    } if signed_distance < 0.0)
                }
                _ => false,
            };
        Ok(proximity_reply(&found, self, other)?
            .set("overlapping", overlapping)
            .done())
    }

    /// How far this surface is from another one, measured at many points in
    /// both directions, or only from this one with `oneWay`.
    pub fn compare(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        detail: u32,
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let (a, b) = (self.proximity(&settings)?, other.proximity(&settings)?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let options = SurfaceFidelityOptions {
            subdivisions_per_edge: detail.max(1),
            ..settings.limits()?
        };
        if settings.flag("oneWay")? == Some(true) {
            let found = a.directed_fidelity_to(b, options).map_err(err)?;
            note!(&found, self.as_input()?, other.as_input()?);
            let max = &found.hausdorff;
            return Ok(one_way_reply(
                found.sampled_chamfer_mean_distance,
                found.sampled_chamfer_root_mean_square_distance,
                max.sampled_lower_bound,
                max.covering_upper_bound,
            ));
        }
        let found = a.symmetric_fidelity(b, options).map_err(err)?;
        note!(&found, self.as_input()?, other.as_input()?);
        Ok(Reply::new()
            .set("mean", found.sampled_symmetric_chamfer_mean_distance)
            .set(
                "rms",
                found.sampled_symmetric_chamfer_root_mean_square_distance,
            )
            .set("max", found.sampled_symmetric_hausdorff_lower_bound)
            .set("maxAtMost", found.covering_symmetric_hausdorff_upper_bound)
            .set(
                "rmsAToB",
                found.a_to_b.sampled_chamfer_root_mean_square_distance,
            )
            .set(
                "rmsBToA",
                found.b_to_a.sampled_chamfer_root_mean_square_distance,
            )
            .set("maxAToB", found.a_to_b.hausdorff.sampled_lower_bound)
            .set("maxBToA", found.b_to_a.hausdorff.sampled_lower_bound)
            .done())
    }

    /// The pose that moves `points` onto this surface.
    pub fn align(
        &self,
        points: &[f32],
        method: &str,
        initial: &[f32],
        iterations: u32,
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let surface = PreparedRegistrationSurface::new(&self.mesh).map_err(err)?;
        let points = points_of(points)?;
        match method {
            "points" => {
                let options = settings.icp(initial, iterations)?;
                let fit = register_points_to_prepared_surface(&points, &surface, options);
                let fit = fit.map_err(err)?;
                note!(&fit.report, Default::default());
                let report = &fit.report;
                Ok(pose_reply(
                    fit.transform,
                    report.iterations.len(),
                    1.0,
                    report.final_root_mean_square_error,
                    Some(report.termination),
                ))
            }
            "planes" => {
                let options = settings.planes(initial, iterations)?;
                let fit = register_points_point_to_plane_prepared(&points, &surface, options);
                let fit = fit.map_err(err)?;
                note!(&fit, Default::default());
                Ok(pose_reply(
                    fit.transform,
                    fit.iterations.len(),
                    1.0,
                    fit.final_root_mean_square_plane_error,
                    Some(fit.termination),
                ))
            }
            "scaled" => {
                let options = similarity_options(&settings, initial, iterations)?;
                let fit =
                    register_points_similarity_to_prepared_surface(&points, &surface, options)
                        .map_err(err)?;
                note!(&fit.report, Default::default());
                let report = &fit.report;
                Ok(pose_reply(
                    fit.transform,
                    report.iterations.len(),
                    report.final_scale,
                    report.final_root_mean_square_error,
                    Some(report.termination),
                ))
            }
            _ => Err(err("the method must be points, planes or scaled")),
        }
    }

    /// The vertices within `rings` edges of every vertex, or within
    /// `distance`. Vertices at one position count as one: the numbers are
    /// those of its first vertex, and its doubles have the same list.
    /// `only` leaves out the rings before the last.
    pub fn neighbors(
        &self,
        rings: u32,
        distance: Option<f64>,
        only: bool,
        settings: &Value,
    ) -> Result<Value> {
        let settings = Settings(settings);
        let limits = settings.limits::<NeighborhoodLimits>()?;
        let options = settings.neighborhood()?;
        let index = VertexNeighborhoodIndex::new(&self.shape()?.mesh, limits).map_err(err)?;
        let (starts, vertices, hops) = match distance {
            Some(distance) => {
                let found = index.all_euclidean_neighborhoods(distance, options, limits);
                let found = found.map_err(err)?;
                (
                    found.packed_offsets().to_vec(),
                    found.packed_neighbor_vertices().to_vec(),
                    Vec::new(),
                )
            }
            None => {
                let within = if only {
                    KRingSelection::Exact
                } else {
                    KRingSelection::Within
                };
                let found = index.all_k_ring_neighborhoods(rings, within, options, limits);
                let found = found.map_err(err)?;
                let centers = 0..found.packed_offsets().len() as u32 - 1;
                let hops = centers.flat_map(|v| found.hop_distances(v).unwrap_or(&[]));
                (
                    found.packed_offsets().to_vec(),
                    found.packed_neighbor_vertices().to_vec(),
                    hops.copied().collect(),
                )
            }
        };
        self.neighbor_reply(&starts, &vertices, &hops)
    }

    /// Every triangle on each ray, nearest first.
    #[wasm_bindgen(js_name = raycastAll)]
    pub fn raycast_all(&self, rays: &[f32], max_distance: f32) -> Result<Value> {
        let query = self.query();
        let rays: Vec<_> = rays_of(rays)?
            .into_iter()
            .map(|ray| (ray, max_distance))
            .collect();
        let hits = query.raycast_all_batch(&rays);
        note!(&hits, Default::default());
        let flat = || hits.iter().flatten();
        let points: Vec<_> = flat().map(|hit| hit.position.to_array()).collect();
        let normals: Vec<_> = flat().map(|hit| hit.geometric_normal.to_array()).collect();
        Ok(Reply::new()
            .set("offsets", u32s(&offsets(hits.iter().map(Vec::len))))
            .set(
                "distances",
                f32s(&flat().map(|hit| hit.distance).collect::<Vec<_>>()),
            )
            .set(
                "triangles",
                u32s(&flat().map(|hit| hit.triangle).collect::<Vec<_>>()),
            )
            .set("points", f32s(points.as_flattened()))
            .set("normals", f32s(normals.as_flattened()))
            .done())
    }

    /// New positions for all vertices. Rays and nearest points go on without
    /// preparing the mesh again.
    #[wasm_bindgen(js_name = moveVertices)]
    pub fn move_vertices(&mut self, positions: &[f32]) -> Result<()> {
        let mesh = self.with_positions(cells(positions)?)?;
        let mut moving = match self.moving.take() {
            Some(moving) => moving,
            None => RefittableMeshQuery::new(&self.mesh).map_err(err)?,
        };
        moving.update_positions(0, mesh.vertices()).map_err(err)?;
        *self = MeshHandle::from_mesh(mesh);
        self.moving = Some(moving);
        Ok(())
    }
}

impl MeshHandle {
    /// A copy with other positions. Rays and nearest points go on without
    /// preparing it again.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_moved_vertices(&self, positions: &[f32]) -> Result<MeshHandle> {
        let mesh = self.with_positions(cells(positions)?)?;
        let mut moving = match &self.moving {
            Some(moving) => moving.clone(),
            None => RefittableMeshQuery::new(&self.mesh).map_err(err)?,
        };
        moving.update_positions(0, mesh.vertices()).map_err(err)?;
        listening!(reports::same(self, &mesh)?);
        let mut moved = MeshHandle::from_mesh(mesh);
        moved.moving = Some(moving);
        Ok(moved)
    }

    pub(crate) fn with_positions(&self, positions: Vec<[f32; 3]>) -> Result<Mesh> {
        if positions.len() != self.mesh.vertex_count() {
            return Err(err("there must be one position per vertex"));
        }
        Mesh::new_with_attributes(
            positions,
            self.mesh.triangles().to_vec(),
            self.mesh.attributes().clone(),
            self.mesh.triangle_materials().map(<[u32]>::to_vec),
        )
        .map_err(err)
    }
}

impl MeshHandle {
    pub(crate) fn geodesic_surface(
        &self,
        exact: bool,
        settings: &Settings,
    ) -> Result<SurfaceGeodesic> {
        let options = settings.geodesic(exact)?;
        SurfaceGeodesic::new(&self.shape()?.mesh, options).map_err(err)
    }

    /// `hops` says how many edges away each neighbour is, where that is known.
    pub(crate) fn neighbor_reply(
        &self,
        starts: &[usize],
        vertices: &[u32],
        hops: &[u32],
    ) -> Result<Value> {
        let to = self.joined_vertices()?;
        let first = self.first_vertices()?;
        let range = |joined: u32| match joined {
            NONE => 0..0,
            v => starts[v as usize]..starts[v as usize + 1],
        };
        let row = |joined: u32| &vertices[range(joined)];
        let far = || to.iter().flat_map(|&v| &hops[range(v)]).copied();
        let all: Vec<u32> = to
            .iter()
            .flat_map(|&v| row(v).iter().map(|&v| first[v as usize]))
            .collect();
        Ok(Reply::new()
            .set("offsets", u32s(&offsets(to.iter().map(|&v| row(v).len()))))
            .set("vertices", u32s(&all))
            .some(
                "hops",
                (!hops.is_empty()).then(|| u32s(&far().collect::<Vec<_>>())),
            )
            .done())
    }
}

pub(crate) fn distance_request(
    size: &[u32],
    padding: f64,
    sign: &str,
    settings: &Settings,
) -> Result<DistanceMapRequest> {
    Ok(DistanceMapRequest {
        domain: DistanceMapDomain::MeshBounds { padding },
        dimensions: size
            .try_into()
            .map_err(|_| err("a grid size has three numbers"))?,
        sign: match sign {
            "none" => DistanceMapSign::Unsigned,
            "parity" => DistanceMapSign::EvenOdd,
            "winding" => DistanceMapSign::NonZero,
            "sheet" => DistanceMapSign::OrientedSheet,
            _ => return Err(err("signed must be true, false, winding or sheet")),
        },
        // The work counts every triangle for every value, but the tree skips
        // almost all of them.
        limits: DistanceMapLimits {
            max_work: u64::MAX,
            ..settings.limits()?
        },
        preparation_limits: settings.limits()?,
        provenance: if settings.flag("triangles")? == Some(true) {
            DistanceMapProvenance::ClosestTriangle
        } else {
            DistanceMapProvenance::Omit
        },
    })
}

/// Where the values of a grid are.
pub(crate) fn field_reply(grid: &crater::distance_map::DistanceGrid) -> Reply {
    let max: Vec<f64> = (0..3)
        .map(|i| grid.origin[i] + grid.step[i] * f64::from(grid.dimensions[i] - 1))
        .collect();
    Reply::new()
        .set("size", u32s(&grid.dimensions))
        .set("min", f64s(&grid.origin))
        .set("max", f64s(&max))
}

/// Puts several meshes into one.
#[wasm_bindgen]
#[derive(Default)]
pub struct Merger(pub(crate) Vec<(Mesh, Mat4)>);

#[wasm_bindgen]
impl Merger {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Merger {
        Merger::default()
    }
    pub fn add(&mut self, mesh: &MeshHandle, place: &[f32]) -> Result<()> {
        self.0.push((mesh.mesh.clone(), matrix(place)?));
        Ok(())
    }
    pub fn finish(mut self, settings: &Value) -> Result<Value> {
        self.match_channels()?;
        let placed = self.0.iter();
        let placed: Vec<_> = placed
            .map(|(mesh, matrix)| MeshInstance::with_transform(mesh, *matrix))
            .collect();
        let settings = Settings(settings);
        let options = MeshConcatenationOptions {
            limits: settings.limits()?,
        };
        let merged = concatenate_mesh_instances(&placed, options).map_err(err)?;
        listening! {
            reports::note(&merged.maps, vec![Default::default(); self.0.len()]);
            self.sources(&merged.mesh);
        }
        let [vertices, triangles] = self.starts();
        Ok(mesh_reply(&merged.mesh)
            .set("vertexStarts", u32s(&vertices))
            .set("triangleStarts", u32s(&triangles))
            .done())
    }
}

impl Merger {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn sources(&self, merged: &Mesh) {
        let [_, starts] = self.starts();
        let inputs: Vec<_> = self.0.iter().map(|(mesh, place)| (mesh, *place)).collect();
        let from = |t: usize| {
            let mesh = starts.partition_point(|&start| start as usize <= t) - 1;
            Some((mesh as u32, t as u32 - starts[mesh]))
        };
        reports::source(Some(Source::on_surface(merged, &inputs, from)));
    }

    /// The first vertex and the first triangle of each mesh in the result.
    pub(crate) fn starts(&self) -> [Vec<u32>; 2] {
        [Mesh::vertex_count, Mesh::triangle_count].map(|count| {
            let mut next = 0;
            let start = |(mesh, _): &(Mesh, Mat4)| {
                let own = next;
                next += count(mesh) as u32;
                own
            };
            self.0.iter().map(start).collect()
        })
    }

    /// A channel that only some meshes have gets plain values in the others.
    pub(crate) fn match_channels(&mut self) -> Result<()> {
        let any = |has: &dyn Fn(&Mesh) -> bool| self.0.iter().any(|(mesh, _)| has(mesh));
        let normals = any(&|m| m.attributes().normals.is_some());
        let uvs = any(&|m| m.attributes().tex_coords_0.is_some());
        let colors = any(&|m| m.attributes().colors_0.is_some());
        let materials = any(&|m| m.triangle_materials().is_some());
        let tangents = !any(&|m| m.attributes().tangents.is_none());
        for (mesh, _) in &mut self.0 {
            let count = mesh.vertex_count();
            let mut channels = mesh.attributes().clone();
            if normals && channels.normals.is_none() {
                channels.normals = Some(vertex_normals(mesh, VertexNormalWeighting::Area));
            }
            if uvs {
                channels
                    .tex_coords_0
                    .get_or_insert_with(|| vec![[0.0; 2]; count]);
            }
            if colors {
                channels
                    .colors_0
                    .get_or_insert_with(|| vec![[1.0; 4]; count]);
            }
            if !tangents {
                channels.tangents = None;
            }
            let ids = match mesh.triangle_materials() {
                None if materials => Some(vec![0; mesh.triangle_count()]),
                ids => ids.map(<[u32]>::to_vec),
            };
            let (vertices, triangles) = (mesh.vertices().to_vec(), mesh.triangles().to_vec());
            *mesh = Mesh::new_with_attributes(vertices, triangles, channels, ids).map_err(err)?;
        }
        Ok(())
    }
}

#[wasm_bindgen(js_name = convexHull)]
pub fn hull(points: &[f32], settings: &Value) -> Result<Value> {
    // The hull has its own answer to points that are not numbers.
    let points = rows::<_, 3>(points, "points")?;
    let hull = convex_hull_3d(&points, Settings(settings).hull()?).map_err(err)?;
    note!(&hull);
    Ok(mesh_data(hull_mesh(&hull.geometry)?))
}

/// The corners of the hull of x, y pairs, counterclockwise.
#[wasm_bindgen(js_name = convexHull2d)]
pub fn hull_2d(points: &[f32], settings: &Value) -> Result<Uint32Array> {
    let points = rows::<_, 2>(points, "points")?;
    let hull = convex_hull_2d(&points, Settings(settings).hull()?).map_err(err)?;
    note!(&hull);
    Ok(u32s(
        &hull
            .vertex_sources
            .iter()
            .map(|&v| v as u32)
            .collect::<Vec<_>>(),
    ))
}

/// The convex shape that `b` covers while it moves over `a`, or with
/// `difference` the shape of all `a - b`.
#[wasm_bindgen(js_name = minkowski)]
pub fn minkowski(a: &[f32], b: &[f32], difference: bool, settings: &Value) -> Result<Value> {
    let operation = if difference {
        ConvexMinkowskiOperation::Difference
    } else {
        ConvexMinkowskiOperation::Sum
    };
    let options = ConvexMinkowskiOptions {
        limits: Settings(settings).limits()?,
    };
    let result = convex_minkowski_points(&cells(a)?, &cells(b)?, operation, options);
    let result = result.map_err(err)?;
    note!(&result);
    Ok(mesh_data(hull_mesh(&result.candidate_hull.geometry)?))
}

/// The surface where a grid of numbers has the value `level`.
#[wasm_bindgen(js_name = levelSet)]
pub fn level_set(
    values: &[f64],
    size: &[u32],
    min: &[f64],
    max: &[f64],
    level: f64,
    settings: &Value,
) -> Result<Value> {
    let options = level_options(level, &Settings(settings))?;
    let grid = level_grid(size, min, max)?;
    let field = PreparedLevelSet::from_dense_samples(grid, values, options.limits).map_err(err)?;
    let surface = field.extract(options).map_err(err)?;
    note!(&surface);
    Ok(mesh_data(&surface.mesh))
}

pub(crate) fn level_options(level: f64, settings: &Settings) -> Result<LevelSetOptions> {
    Ok(LevelSetOptions {
        iso_value: level,
        limits: settings.limits()?,
        ..Default::default()
    })
}

pub(crate) fn level_grid(size: &[u32], min: &[f64], max: &[f64]) -> Result<LevelSetGrid> {
    let corner = |values| Ok::<_, Error>(Vec3::from(vector(values)?.map(|v| v as f32)));
    let bounds = Bounds {
        min: corner(min)?,
        max: corner(max)?,
    };
    let size = size
        .try_into()
        .map_err(|_| err("a grid size has three numbers"))?;
    LevelSetGrid::from_dimensions(bounds, size).map_err(err)
}

/// A closed surface through points that know which way is out.
#[wasm_bindgen(js_name = reconstruct)]
pub fn reconstruct(
    points: &[f32],
    normals: &[f32],
    resolution: u32,
    settings: &Value,
) -> Result<Value> {
    let (points, normals) = (points_of(points)?, points_of(normals)?);
    if points.len() != normals.len() {
        return Err(err("every point needs a normal"));
    }
    let samples: Vec<_> = points
        .into_iter()
        .zip(normals)
        .map(|(point, normal)| OrientedPoint::new(point, normal))
        .collect();
    let settings = Settings(settings);
    let mut options = PointCloudReconstructionOptions {
        resolution: [resolution; 3],
        support_radius: settings.number("radius")?,
        ..Default::default()
    };
    if let Some(neighbors) = settings.number("neighbors")? {
        options.neighbor_count = neighbors as usize;
    }
    if let Some(falloff) = settings.number("falloff")? {
        options.falloff = falloff;
    }
    if let Some(padding) = settings.number("padding")? {
        options.padding_cells = padding;
    }
    if let Some(level) = settings.number("level")? {
        options.iso_value = level;
    }
    if let Some(scale) = settings.number("degenerateScale")? {
        options.degenerate_scale = scale;
    }
    let duplicates = [
        ("merge", ExactDuplicatePolicy::Consolidate),
        ("keep", ExactDuplicatePolicy::Retain),
        ("stop", ExactDuplicatePolicy::Reject),
    ];
    options.duplicate_policy = settings
        .choice("duplicates", &duplicates)?
        .unwrap_or(ExactDuplicatePolicy::Consolidate);
    settings.grow(&mut options.limits)?;
    let result = reconstruct_oriented_point_cloud(&samples, options).map_err(err)?;
    note!(&result.report);
    note!(&result.provenance);
    let mesh = mesh_reply(&result.mesh);
    if settings.flag("details")? != Some(true) {
        return Ok(mesh.done());
    }
    let vertices = &result.provenance.vertices;
    let mut offsets = vec![0_u32];
    let (mut from, mut weights) = (Vec::new(), Vec::new());
    for vertex in vertices {
        from.extend(
            vertex
                .source_weights
                .iter()
                .map(|source| source.source_index),
        );
        weights.extend(vertex.source_weights.iter().map(|source| source.weight));
        offsets.push(from.len() as u32);
    }
    let fidelity = &result.report.fidelity;
    let sources = Reply::new()
        .set("offsets", u32s(&offsets))
        .set("points", u32s(&from))
        .set("weights", f64s(&weights));
    Ok(mesh
        .set("sources", sources.done())
        .set("rms", fidelity.source_root_mean_square_residual)
        .set("max", fidelity.source_maximum_absolute_residual)
        .done())
}

/// The smallest box around the points that is found along the hull's faces
/// (`tight`), or the one along their main directions.
#[wasm_bindgen(js_name = orientedBox)]
pub fn oriented_box(points: &[f32], tight: bool, settings: &Value) -> Result<Value> {
    let method = Settings(settings).box_method(tight)?;
    let found = oriented_bounds(&cells(points)?, method).map_err(err)?;
    note!(&found);
    Ok(box_reply(found.center, found.axes, found.half_extents))
}

/// What `compare` returns when nothing was measured in the other direction.
pub(crate) fn one_way_reply(mean: f64, rms: f64, max: f64, at_most: f64) -> Value {
    Reply::new()
        .set("mean", mean)
        .set("rms", rms)
        .set("max", max)
        .set("maxAtMost", at_most)
        .set("rmsAToB", rms)
        .set("rmsBToA", f64::NAN)
        .set("maxAToB", max)
        .set("maxBToA", f64::NAN)
        .done()
}

pub(crate) fn box_reply(center: [f64; 3], axes: [[f64; 3]; 3], half: [f64; 3]) -> Value {
    let axis = |i: usize| Value::from(f64s(&axes[i]));
    Reply::new()
        .set("center", f64s(&center))
        .set("axes", list((0..3).map(axis)))
        .set("size", f64s(&half.map(|h| h * 2.0)))
        .done()
}

fn caps_named(name: &str) -> Result<CapMode> {
    Ok(match name {
        "both" => CapMode::Both,
        "none" => CapMode::None,
        "start" => CapMode::Start,
        "end" => CapMode::End,
        _ => return Err(err("caps must be true, false, start or end")),
    })
}

const CHANNELS: GeneratorAttributes = GeneratorAttributes {
    normals: true,
    tex_coords_0: true,
    material: None,
};

/// Six sides with four vertices each, so that the edges stay sharp.
fn cuboid(size: Vec3) -> Result<Mesh> {
    if !(size.min_element() > 0.0 && size.is_finite()) {
        return Err(err("a box needs sizes above 0"));
    }
    let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    let mut triangles = Vec::new();
    for axis in 0..3 {
        for sign in [1.0, -1.0] {
            let mut normal = Vec3::ZERO;
            normal[axis] = sign;
            let mut u = Vec3::ZERO;
            u[(axis + 1) % 3] = 1.0;
            let v = normal.cross(u);
            let first = positions.len() as u32;
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let corner = normal + u * (x * 2.0 - 1.0) + v * (y * 2.0 - 1.0);
                positions.push((corner * size * 0.5).to_array());
                normals.push(normal.to_array());
                uvs.push([x, y]);
            }
            triangles.extend([[0, 1, 2], [0, 2, 3]].map(|t| t.map(|v: u32| first + v)));
        }
    }
    let attributes = MeshAttributes {
        normals: Some(normals),
        tex_coords_0: Some(uvs),
        ..Default::default()
    };
    Mesh::new_with_attributes(positions, triangles, attributes, None).map_err(err)
}

/// `sizes` and `segments` are what `sync.ts` lists for each shape.
#[wasm_bindgen(js_name = makeShape)]
pub fn make_shape(
    kind: &str,
    sizes: &[f32],
    segments: &[u32],
    path: &[f32],
    caps: &str,
) -> Result<Value> {
    let (s, n, attributes, caps) = (sizes, segments, CHANNELS, caps_named(caps)?);
    let mesh = match kind {
        "box" => cuboid(Vec3::new(s[0], s[1], s[2]))?,
        "sphere" => {
            let ball = crater::primitives::uv_sphere(s[0], n[0], n[1]).map_err(err)?;
            let out = |p: &[f32; 3]| Vec3::from(*p).normalize_or_zero().to_array();
            let attributes = MeshAttributes {
                normals: Some(ball.vertices().iter().map(out).collect()),
                ..Default::default()
            };
            let (vertices, triangles) = (ball.vertices().to_vec(), ball.triangles().to_vec());
            Mesh::new_with_attributes(vertices, triangles, attributes, None).map_err(err)?
        }
        "plane" => crater::generators::plane(PlaneOptions {
            width: s[0],
            depth: s[1],
            x_segments: n[0],
            z_segments: n[1],
            attributes,
        })
        .map_err(err)?,
        "cylinder" => crater::generators::cylinder(CylinderOptions {
            radius: s[0],
            height: s[1],
            radial_segments: n[0],
            height_segments: n[1],
            caps,
            attributes,
        })
        .map_err(err)?,
        "cone" => crater::generators::cone(ConeOptions {
            bottom_radius: s[0],
            top_radius: s[1],
            height: s[2],
            radial_segments: n[0],
            height_segments: n[1],
            caps,
            attributes,
        })
        .map_err(err)?,
        "capsule" => crater::generators::capsule(CapsuleOptions {
            radius: s[0],
            cylinder_height: s[1],
            radial_segments: n[0],
            hemisphere_segments: n[1],
            cylinder_segments: n[2],
            attributes,
        })
        .map_err(err)?,
        "torus" => crater::generators::torus(TorusOptions {
            major_radius: s[0],
            minor_radius: s[1],
            major_segments: n[0],
            minor_segments: n[1],
            attributes,
        })
        .map_err(err)?,
        "tube" => crater::generators::tube_along_polyline(
            &cells(path)?,
            TubeOptions {
                radius: s[0],
                radial_segments: n[0],
                closed_path: n[1] != 0,
                caps: if n[1] != 0 { CapMode::None } else { caps },
                attributes,
            },
        )
        .map_err(err)?,
        "extrude" => crater::generators::extrude_polygon(
            &rows::<_, 2>(path, "the outline")?,
            ExtrudeOptions {
                depth: s[0],
                caps,
                attributes,
            },
        )
        .map_err(err)?,
        "revolve" => crater::generators::revolve_profile(
            &rows::<_, 2>(path, "the profile")?,
            RevolveOptions {
                radial_segments: n[0],
                caps,
                attributes,
            },
        )
        .map_err(err)?,
        _ => return Err(err("unknown shape")),
    };
    Ok(mesh_data(&mesh))
}

/// The nearest `count` points of each query, or all within `distance`.
#[wasm_bindgen(js_name = pointNeighbors)]
pub fn point_neighbors(
    points: &[f32],
    queries: &[f32],
    count: u32,
    distance: Option<f64>,
) -> Result<Value> {
    let (cloud, queries) = (cloud(points)?, points_of(queries)?);
    let found = match distance {
        Some(distance) => cloud.within_radius_batch(&queries, distance),
        None => cloud.knn_batch(&queries, count as usize),
    }
    .map_err(err)?;
    let flat = || found.iter().flatten();
    Ok(Reply::new()
        .set("offsets", u32s(&offsets(found.iter().map(Vec::len))))
        .set("points", u32s(&flat().map(|n| n.index).collect::<Vec<_>>()))
        .set(
            "distances",
            f32s(
                &flat()
                    .map(|n| n.distance_squared.sqrt() as f32)
                    .collect::<Vec<_>>(),
            ),
        )
        .done())
}

pub(crate) fn normal_options(
    neighbors: u32,
    place: &[f32],
    towards: bool,
    settings: &Settings,
) -> Result<NormalEstimationOptions> {
    let raw = settings.flag("unoriented")? == Some(true);
    if raw && !place.is_empty() {
        return Err(err(
            "unoriented does not go together with awayFrom or towards",
        ));
    }
    Ok(NormalEstimationOptions {
        neighbor_count: neighbors as usize,
        orientation: match *place {
            _ if raw => NormalOrientation::Unoriented,
            [x, y, z] if towards => NormalOrientation::TowardPoint(Vec3::new(x, y, z)),
            [x, y, z] => NormalOrientation::AwayFromPoint(Vec3::new(x, y, z)),
            _ => NormalOrientation::Canonical,
        },
    })
}

#[wasm_bindgen(js_name = estimateNormals)]
pub fn estimate_normals(
    points: &[f32],
    neighbors: u32,
    place: &[f32],
    towards: bool,
    settings: &Value,
) -> Result<Float32Array> {
    let options = normal_options(neighbors, place, towards, &Settings(settings))?;
    let found = cloud(points)?.estimate_normals(options).map_err(err)?;
    note!(&found);
    let normals: Vec<_> = found.samples.iter().map(|s| s.normal.to_array()).collect();
    Ok(f32s(normals.as_flattened()))
}

/// One point, the average, for every cube of a grid that has points.
#[wasm_bindgen(js_name = downsample)]
pub fn downsample(points: &[f32], size: f64, settings: &Value) -> Result<Value> {
    let options = Settings(settings).voxels(size)?;
    let found = voxel_downsample(&points_of(points)?, options).map_err(err)?;
    note!(&found.samples);
    Ok(points_reply(&found.points, &found.source_to_output))
}

#[wasm_bindgen(js_name = uniquePoints)]
pub fn unique_points(points: &[f32], settings: &Value) -> Result<Value> {
    let points = points_of(points)?;
    let (normals, options) = Settings(settings).duplicates(points.len())?;
    let found = consolidate_exact_duplicates(&points, normals.as_deref(), options).map_err(err)?;
    note!(&found.samples);
    Ok(points_reply(&found.points, &found.source_to_output))
}

pub(crate) fn points_reply(points: &[Vec3], from: &[u32]) -> Value {
    let points: Vec<_> = points.iter().map(|p| p.to_array()).collect();
    Reply::new()
        .set("points", f32s(points.as_flattened()))
        .set("indices", u32s(from))
        .done()
}

/// Points with fewer than `count` others within `radius`, or, without a
/// radius, points whose `count` nearest others are unusually far away.
#[wasm_bindgen(js_name = outliers)]
pub fn outliers(
    points: &[f32],
    count: u32,
    radius: Option<f64>,
    deviations: f64,
    settings: &Value,
) -> Result<Uint32Array> {
    let limits = Settings(settings).limits()?;
    let (cloud, count) = (cloud(points)?, count as usize);
    let found = match radius {
        Some(radius) => {
            let options = RadiusOutlierOptions {
                radius,
                minimum_neighbors: count,
                limits,
            };
            let found = classify_radius_outliers(&cloud, options).map_err(err)?;
            note!(&found);
            found.outlier_indices
        }
        None => {
            let options = StatisticalOutlierOptions {
                neighbor_count: count,
                standard_deviation_multiplier: deviations,
                limits,
            };
            let found = classify_statistical_outliers(&cloud, options).map_err(err)?;
            note!(&found);
            found.outlier_indices
        }
    };
    Ok(u32s(&found))
}

/// Triangles for a flat outline with holes. With `min_angle` the triangles
/// also become even, which adds points.
#[wasm_bindgen(js_name = triangulate)]
pub fn triangulate(
    points: &[f64],
    rings: &[u32],
    min_angle: Option<f64>,
    max_area: Option<f64>,
    lines: &[f64],
    settings: &Value,
) -> Result<Value> {
    let settings = Settings(settings);
    let mut next = 0;
    let mut loops: Vec<Vec<u32>> = Vec::new();
    for &size in rings {
        loops.push((next..next + size).collect());
        next += size;
    }
    let mut vertices = rows::<_, 2>(points, "points")?;
    if loops.is_empty() || next as usize != vertices.len() {
        return Err(err("the rings must use every point once"));
    }
    let outer = loops.remove(0);
    // Edges that the triangles must have: x, y of both ends.
    let mut constraints = Vec::new();
    for line in rows::<_, 4>(lines, "lines")? {
        constraints.push([[line[0], line[1]], [line[2], line[3]]].map(|end| {
            let known = vertices.iter().position(|v| *v == end);
            known.unwrap_or_else(|| {
                vertices.push(end);
                vertices.len() - 1
            }) as u32
        }));
    }
    let polygon = PlanarPolygon {
        vertices,
        outer,
        holes: loops,
        constraints,
    };
    // The ring of an edge counts from 1, a line inside from -1 down.
    let ring = |ring: PlanarRingId| match ring {
        PlanarRingId::Outer => 1,
        PlanarRingId::Hole(hole) => hole as i32 + 2,
    };
    let (vertices, triangles, edges) = if min_angle.is_some() || max_area.is_some() {
        let mut options = PlanarRefinementOptions {
            validation: settings.limits()?,
            min_angle_degrees: min_angle.unwrap_or(20.0),
            max_triangle_area: max_area,
            require_quality_target: settings.flag("strict")? == Some(true),
            ..settings.limits()?
        };
        if let Some(points) = settings.number("maxPoints")? {
            options.max_additional_vertices = points as usize;
        }
        let found = refine_planar_polygon_with_options(&polygon, &options).map_err(err)?;
        note!(&found);
        let faces = found.triangle_provenance.iter();
        let edges: Vec<i32> = faces
            .flat_map(|face| face.edges)
            .map(|edge| match edge {
                RefinedPlanarEdgeProvenance::Interior => 0,
                RefinedPlanarEdgeProvenance::SourceSegment(source) => match source {
                    PlanarSegmentProvenance::RingEdge { ring: from, .. } => ring(from),
                    PlanarSegmentProvenance::Constraint(line) => -(line as i32) - 1,
                },
            })
            .collect();
        (found.vertices, found.triangles, edges)
    } else {
        let options = settings.limits::<PlanarTriangulationOptions>()?;
        let found = triangulate_planar_polygon_with_options(&polygon, &options).map_err(err)?;
        note!(&found);
        let faces = found.triangle_provenance.iter();
        let edges: Vec<i32> = faces
            .flat_map(|face| face.edges)
            .map(|edge| match edge {
                PlanarEdgeProvenance::Interior => 0,
                PlanarEdgeProvenance::RingEdge { ring: from, .. } => ring(from),
                PlanarEdgeProvenance::Constraint { input_constraint } => {
                    -(input_constraint as i32) - 1
                }
            })
            .collect();
        (found.vertices, found.triangles, edges)
    };
    Ok(Reply::new()
        .set("points", f64s(vertices.as_flattened()))
        .set("indices", u32s(triangles.as_flattened()))
        .set("edges", Int32Array::from(edges.as_slice()))
        .done())
}
