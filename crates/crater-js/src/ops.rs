//! The operations beyond Booleans, repair and rays. Each returns a plain
//! JavaScript object or typed array, so the TypeScript half has nothing to
//! free. Work that needs to know which triangles touch runs on the joined
//! shape; its results are put back onto the vertices and triangles that the
//! caller knows.
use crater::convex::{ConvexHull3dGeometry, ConvexHullOptions, convex_hull_2d, convex_hull_3d};
use crater::curvature::{CurvatureOptions, analyze_curvature};
use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, deform_mesh,
};
use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapRequest, DistanceMapSign, PreparedDistanceMesh,
};
use crater::features::extract_crease_edges;
use crater::generators::{
    CapMode, CapsuleOptions, ConeOptions, CylinderOptions, ExtrudeOptions, GeneratorAttributes,
    PlaneOptions, RevolveOptions, TorusOptions, TubeOptions,
};
use crater::geodesic::{GeodesicMode, GeodesicOptions, SurfaceGeodesic};
use crater::level_set::{LevelSetGrid, LevelSetOptions, PreparedLevelSet};
use crater::minkowski::{
    ConvexMinkowskiOperation, ConvexMinkowskiOptions, convex_minkowski_points,
};
use crater::offset::{
    MeshOffsetOptions, MeshOffsetResult, OffsetOperation, ShellPlacement, offset_mesh,
};
use crater::oriented_bounds::{BoundsMethod, oriented_bounds};
use crater::pointcloud::{NormalEstimationOptions, NormalOrientation, PointCloud};
use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, RadiusOutlierOptions, StatisticalOutlierOptions,
    VoxelDownsampleOptions, classify_radius_outliers, classify_statistical_outliers,
    consolidate_exact_duplicates, voxel_downsample,
};
use crater::pointcloud_reconstruction::{
    OrientedPoint, PointCloudReconstructionOptions, reconstruct_oriented_point_cloud,
};
use crater::proximity::{
    MeshProximity, PreparedProximityMesh, ProximityOptions, SignedSeparation,
    SurfaceFidelityOptions,
};
use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions,
    register_points_point_to_plane_prepared, register_points_to_prepared_surface,
};
use crater::sampling::{
    PreparedSurfaceSampler, SurfaceSamplerPreparationOptions, SurfaceSamplingOptions,
};
use crater::segmentation::{
    FaceSegmentationSignals, SegmentationCriteria, SegmentationOptions, segment_mesh,
};
use crater::similarity_registration::{
    SimilarityIcpOptions, register_points_similarity_to_prepared_surface,
};
use crater::triangulation::{
    PlanarPolygon, PlanarRefinementOptions, refine_planar_polygon_with_options,
    triangulate_planar_polygon,
};
use crater::{
    Bounds, CollisionOptions, ComponentConnectivity, IntersectionOptions, IsotropicRemeshOptions,
    KRingSelection, MeshAdjacency, MeshCollider, MeshComponents, MeshConcatenationOptions,
    MeshIntersection, MeshSmoothingOptions, MeshSubdivisionOptions, MeshSubsetOptions,
    MultiContourLimits, NeighborhoodLimits, NeighborhoodOptions, OuterShellBoundarySelection,
    OuterShellFillRule, OuterShellOptions, OuterShellSemantics, SelfCollisionFilter,
    SmoothingMethod, SubdivisionScheme, VertexNeighborhoodIndex, VertexNormalWeighting,
    concatenate_mesh_instances, decompose_mesh_domains, extract_mesh_triangles,
    extract_outer_shell, isotropic_remesh, scalar_isobands, scalar_multilevel_isocontours,
    signed_volume, smooth_mesh, subdivide_mesh, vertex_normals,
};
use js_sys::{Array, Int32Array, Object, Reflect};

use super::*;

/// "Nothing" in lists of indices.
pub(crate) const NONE: u32 = u32::MAX;

/// Builds a JavaScript object.
pub(crate) struct Reply(Object);

impl Reply {
    pub(crate) fn new() -> Self {
        Self(Object::new())
    }
    pub(crate) fn set(self, name: &str, value: impl Into<JsValue>) -> Self {
        self.put(name, value);
        self
    }
    pub(crate) fn put(&self, name: &str, value: impl Into<JsValue>) {
        // Setting a field of a fresh object cannot fail.
        let _ = Reflect::set(&self.0, &name.into(), &value.into());
    }
    pub(crate) fn some(self, name: &str, value: Option<impl Into<JsValue>>) -> Self {
        match value {
            Some(value) => self.set(name, value),
            None => self,
        }
    }
    pub(crate) fn done(self) -> JsValue {
        self.value()
    }
    pub(crate) fn value(&self) -> JsValue {
        self.0.clone().into()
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

/// The `MeshData` of the package.
pub(crate) fn mesh_data(mesh: &Mesh) -> JsValue {
    mesh_reply(mesh).done()
}

pub(crate) fn list(values: impl IntoIterator<Item = JsValue>) -> JsValue {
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

pub(crate) fn pose_reply(transform: Mat4, iterations: usize, scale: f64) -> JsValue {
    Reply::new()
        .set("matrix", f32s(&transform.to_cols_array()))
        .set("iterations", iterations as u32)
        .set("scale", scale)
        .done()
}

pub(crate) fn rigid_options(initial: &[f32], iterations: u32) -> Result<RigidIcpOptions> {
    Ok(RigidIcpOptions {
        initial_transform: matrix(initial)?,
        maximum_iterations: iterations.max(1) as usize,
        ..Default::default()
    })
}

pub(crate) fn similarity_options(initial: &[f32], iterations: u32) -> Result<SimilarityIcpOptions> {
    Ok(SimilarityIcpOptions {
        initial_transform: matrix(initial)?,
        maximum_iterations: iterations.max(1) as usize,
        capture_correspondence_provenance: false,
        ..Default::default()
    })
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

pub(crate) fn plate_reply(result: &MeshOffsetResult) -> JsValue {
    let found = result.report.embedding.intersections.iter();
    let pairs: Vec<_> = found.flat_map(|p| [p.triangle_a, p.triangle_b]).collect();
    mesh_reply(&result.mesh)
        .set("crossings", u32s(&pairs))
        .done()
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
    pub(crate) fn labels(&self, joined: &[u32], count: usize) -> Result<JsValue> {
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
    pub(crate) fn proximity(&self) -> Result<PreparedProximityMesh> {
        PreparedProximityMesh::new(&self.shape()?.mesh).map_err(err)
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

fn lines_of(found: &MeshIntersection) -> Contours {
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
    }
    contours.layers.push(found.paths.len() as u32);
    contours
}

/// New meshes from this one.
#[wasm_bindgen]
impl MeshHandle {
    pub fn remesh(&self, edge: f32, iterations: u32, angle: f32) -> Result<JsValue> {
        let options = remesh_options(edge, iterations, angle);
        let mesh = match self.plain_shape()? {
            Some(shape) => isotropic_remesh(shape, options),
            None => isotropic_remesh(&join_identical(&self.mesh)?, options),
        };
        Ok(mesh_data(
            &self.finish_new_surface(mesh.map_err(err)?.mesh)?,
        ))
    }

    pub fn smooth(&self, iterations: u32, keep_volume: bool) -> Result<JsValue> {
        let options = smoothing_options(iterations, keep_volume);
        let smooth = smooth_mesh(&self.shape()?.mesh, options).map_err(err)?;
        Ok(mesh_data(&self.moved(&smooth.mesh)?))
    }

    pub fn subdivide(&self, levels: u32, smooth: bool) -> Result<JsValue> {
        let options = |scheme| MeshSubdivisionOptions {
            scheme,
            ..Default::default()
        };
        let mut channels = self.channels()?;
        let mut shape = self.shape()?.mesh.clone();
        for _ in 0..levels {
            channels = subdivide_mesh(&channels, options(SubdivisionScheme::Midpoint))
                .map_err(err)?
                .mesh;
            if smooth {
                shape = subdivide_mesh(&shape, options(SubdivisionScheme::Loop))
                    .map_err(err)?
                    .mesh;
            }
        }
        // Midpoints lie on the old surface, so its normals still fit.
        Ok(mesh_data(&if smooth {
            on_positions(&channels, &shape)?
        } else {
            channels
        }))
    }

    /// Every vertex moves along its normal.
    pub fn offset(&self, distance: f64) -> Result<JsValue> {
        let operation = OffsetOperation::Surface { distance };
        let options = MeshOffsetOptions::default();
        let result = offset_mesh(&self.shape()?.mesh, operation, options).map_err(err)?;
        self.offset_reply(&result)
    }
}

impl MeshHandle {
    pub(crate) fn offset_reply(&self, result: &MeshOffsetResult) -> Result<JsValue> {
        let found = result.report.embedding.intersections.iter();
        let pairs = self.source_pairs(self, found.map(|p| (p.triangle_a, p.triangle_b)))?;
        Ok(mesh_reply(&self.moved(&result.mesh)?)
            .set("crossings", u32s(&pairs))
            .done())
    }
}

#[wasm_bindgen]
impl MeshHandle {
    /// An open surface becomes a closed plate.
    pub fn thicken(&self, thickness: f64, side: &str) -> Result<JsValue> {
        let options = MeshOffsetOptions::default();
        let result = offset_mesh(&self.shape()?.mesh, plate(thickness, side)?, options);
        Ok(plate_reply(&result.map_err(err)?))
    }

    /// Joins equal vertices and removes flat, double and unused elements.
    pub fn weld(&self, distance: f32) -> Result<JsValue> {
        let clean = cleanup_mesh(&self.mesh, weld_options(distance));
        Ok(mesh_data(&clean.map_err(err)?.mesh))
    }

    pub fn orient(&self) -> Result<JsValue> {
        let shape = self.shape()?;
        let result = orient_mesh(&shape.mesh, OrientationOptions::default()).map_err(err)?;
        self.turned(&result.report.flipped_triangles)
    }
}

impl MeshHandle {
    /// The mesh with these triangles of the joined shape turned around.
    pub(crate) fn turned(&self, flipped: &[u32]) -> Result<JsValue> {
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
        Ok(mesh_reply(&mesh)
            .set("flipped", flipped.len() as u32)
            .done())
    }
}

#[wasm_bindgen]
impl MeshHandle {
    pub fn extract(&self, triangles: &[u32]) -> Result<JsValue> {
        let subset = extract_mesh_triangles(&self.mesh, triangles, MeshSubsetOptions::default());
        Ok(mesh_data(&subset.map_err(err)?.mesh))
    }

    /// Handles are vertices of this mesh and where they go; the rest follows.
    pub fn deform(&self, vertices: &[u32], targets: &[f32]) -> Result<JsValue> {
        let handles = self.deformation_handles(vertices, targets)?;
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        };
        let options = deformation_options();
        let result = deform_mesh(&self.shape()?.mesh, constraints, options).map_err(err)?;
        Ok(mesh_reply(&self.moved(&result.mesh)?)
            .set("converged", result.report.converged)
            .done())
    }

    /// Only what can be seen from outside.
    #[wasm_bindgen(js_name = outerShell)]
    pub fn outer_shell(&self) -> Result<JsValue> {
        if self.shape()?.faults() != 0 {
            return Err(err("the mesh must be closed to have an outer shell"));
        }
        let mut solids = Vec::new();
        for part in self.parts()? {
            // The walls of a room face into it. As a solid, the room is hidden.
            let part = if signed_volume(&part) < 0.0 {
                part.reversed_winding().map_err(err)?
            } else {
                part
            };
            solids.push(MeshHandle::from_mesh(part).without_crossings()?);
        }
        // Two by two, so that no part is cut more often than needed.
        let engine = BooleanEngine::new();
        let still = Mat4::IDENTITY.to_cols_array();
        while solids.len() > 1 {
            let mut joined = Vec::with_capacity(solids.len().div_ceil(2));
            let mut rest = solids.into_iter();
            while let Some(a) = rest.next() {
                joined.push(match rest.next() {
                    Some(b) => engine
                        .compute("union", &a, &still, &b, &still)?
                        .take()
                        .ok_or_else(|| err("the parts could not be joined"))?,
                    None => a,
                });
            }
            solids = joined;
        }
        let Some(whole) = solids.pop() else {
            return Ok(mesh_data(&self.mesh));
        };
        // Together the parts can still enclose rooms.
        let meshes = whole.parts()?;
        if meshes.len() < 2 {
            return Ok(mesh_data(&whole.mesh));
        }
        let seen = |part: &&Mesh| signed_volume(part) > 0.0;
        let seen: Vec<_> = meshes.iter().filter(seen).map(MeshInstance::new).collect();
        let all = concatenate_mesh_instances(&seen, MeshConcatenationOptions::default());
        Ok(mesh_data(&all.map_err(err)?.mesh))
    }

    /// One mesh per connected part.
    pub fn separate(&self) -> Result<JsValue> {
        Ok(list(self.parts()?.iter().map(mesh_data)))
    }

    /// One closed mesh per enclosed volume.
    pub fn volumes(&self) -> Result<JsValue> {
        let options = crater::MeshDomainOptions {
            exclude_outer_domain: true,
            ..Default::default()
        };
        let domains = decompose_mesh_domains(&self.shape()?.mesh, options).map_err(err)?;
        let shells = domains.split().map_err(err)?;
        Ok(list(shells.iter().map(|shell| mesh_data(&shell.mesh))))
    }

    /// Lines where `values`, one per vertex, reach each level.
    pub fn isolines(&self, values: &[f64], levels: &[f64]) -> Result<Contours> {
        let (shape, values) = self.scalar_field(values)?;
        let options = SliceOptions::default();
        let limits = MultiContourLimits::default();
        let found = scalar_multilevel_isocontours(shape, &values, levels, options, limits);
        let mut contours = Contours::default();
        for level in &found.map_err(err)?.levels {
            contours.add(&level.contour);
        }
        Ok(contours)
    }

    /// The surface between neighbouring levels, `null` where nothing is.
    pub fn isobands(&self, values: &[f64], levels: &[f64]) -> Result<JsValue> {
        let (shape, values) = self.scalar_field(values)?;
        let options = SliceOptions::default();
        let limits = MultiContourLimits::default();
        let found = scalar_isobands(shape, &values, levels, options, limits).map_err(err)?;
        let bands = found.bands.iter();
        Ok(list(bands.map(|band| {
            band.mesh.as_ref().map_or(JsValue::NULL, mesh_data)
        })))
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

    fn parts(&self) -> Result<Vec<Mesh>> {
        let parts = MeshComponents::analyze(&self.shape()?.mesh, ComponentConnectivity::Edge);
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
            extract_mesh_triangles(&self.mesh, ids, MeshSubsetOptions::default())
                .map(|part| part.mesh)
                .map_err(err)
        };
        ids.iter().map(extract).collect()
    }

    /// A part whose own surface cuts itself gets a new one, without UVs.
    fn without_crossings(self) -> Result<Self> {
        if self.crossing_pairs()?.is_empty() {
            return Ok(self);
        }
        let semantics = OuterShellSemantics {
            fill_rule: OuterShellFillRule::NonZeroWinding,
            boundary: OuterShellBoundarySelection::RegularizedBoundary,
        };
        let options = OuterShellOptions::default();
        // The arrangement of one crossing surface often rounds to flat
        // triangles, which it refuses.
        let shell = extract_outer_shell(&self.shape()?.mesh, semantics, options);
        let shell = shell.map_err(|_| {
            err("a connected part cuts through itself; only separate parts can be joined")
        })?;
        Ok(Self::from_mesh(shell.mesh))
    }

    fn crossing_pairs(&self) -> Result<Vec<(u32, u32)>> {
        let options = CollisionOptions {
            self_collision: SelfCollisionFilter::ExcludeSharedVertex,
            ..Default::default()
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

    pub(crate) fn collider(&self) -> Result<MeshCollider> {
        Ok(MeshCollider::new(&self.shape()?.mesh))
    }
}

/// What this mesh is like.
#[wasm_bindgen]
impl MeshHandle {
    pub fn components(&self) -> Result<JsValue> {
        let parts = MeshComponents::analyze(&self.shape()?.mesh, ComponentConnectivity::Edge);
        self.labels(parts.triangle_components(), parts.component_count())
    }

    /// Areas between edges that are sharper than `angle` degrees.
    pub fn segment(&self, angle: f64) -> Result<JsValue> {
        let options = segmentation_options(angle);
        let signals = FaceSegmentationSignals::default();
        let found = segment_mesh(&self.shape()?.mesh, signals, options).map_err(err)?;
        let labels: Vec<u32> = found
            .faces
            .iter()
            .map(|f| f.region.unwrap_or(NONE))
            .collect();
        self.labels(&labels, found.regions.len())
    }

    pub fn curvature(&self) -> Result<JsValue> {
        let shape = &self.shape()?.mesh;
        let found = analyze_curvature(shape, CurvatureOptions::default()).map_err(err)?;
        let channel = |value: &dyn Fn(&crater::curvature::VertexCurvature) -> Option<f64>| {
            let values = found.vertices.iter();
            let joined: Vec<f32> = values
                .map(|v| value(v).map_or(f32::NAN, |v| v as f32))
                .collect();
            Ok::<_, JsError>(f32s(&self.per_vertex(&joined, f32::NAN)?))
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
            .done())
    }

    /// The way along the surface from the nearest of `sources` to every
    /// vertex. `Infinity` on parts without a source.
    pub fn geodesics(&self, sources: &[u32], exact: bool) -> Result<Float32Array> {
        let surface = self.geodesic_surface(exact)?;
        let field = surface.distances(&self.joined_ids(sources)?).map_err(err)?;
        let joined: Vec<f32> = field.vertex_distances().iter().map(|&d| d as f32).collect();
        Ok(f32s(&self.per_vertex(&joined, f32::INFINITY)?))
    }

    /// The shortest way over the surface: x, y, z per point.
    #[wasm_bindgen(js_name = geodesicPath)]
    pub fn geodesic_path(&self, from: u32, to: u32) -> Result<Option<Float64Array>> {
        let ends = self.joined_ids(&[from, to])?;
        let surface = self.geodesic_surface(true)?;
        let field = surface.distances(&ends[..1]).map_err(err)?;
        let path = field.exact_path_to(ends[1]).map_err(err)?;
        Ok(path.map(|path| {
            let points: Vec<_> = path.points.iter().map(|p| p.position).collect();
            f64s(points.as_flattened())
        }))
    }

    /// Pairs of triangles that touch: one of this mesh, one of the other.
    pub fn collisions(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
    ) -> Result<Uint32Array> {
        let (a, b) = (self.collider()?, other.collider()?);
        let (a, b) = (
            a.instance(matrix(matrix_a)?).map_err(err)?,
            b.instance(matrix(matrix_b)?).map_err(err)?,
        );
        let pairs = a.colliding_pairs(b, CollisionOptions::default());
        let pairs = pairs.iter().map(|p| (p.triangle_a, p.triangle_b));
        Ok(u32s(&self.source_pairs(other, pairs)?))
    }

    /// Pairs of triangles of this mesh that cut each other. Neighbours that
    /// only share an edge or a corner do not count.
    #[wasm_bindgen(js_name = selfCollisions)]
    pub fn self_collisions(&self) -> Result<Uint32Array> {
        let pairs = self.crossing_pairs()?.into_iter();
        Ok(u32s(&self.source_pairs(self, pairs)?))
    }

    /// The lines where two surfaces cut each other.
    #[wasm_bindgen(js_name = crossingLines)]
    pub fn crossing_lines(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
    ) -> Result<Contours> {
        let (a, b) = (self.collider()?, other.collider()?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let found = a
            .trace_intersection(b, IntersectionOptions::default())
            .map_err(err)?;
        Ok(lines_of(&found))
    }

    #[wasm_bindgen(js_name = selfCrossingLines)]
    pub fn self_crossing_lines(&self) -> Result<Contours> {
        let options = IntersectionOptions {
            self_collision: SelfCollisionFilter::ExcludeSharedVertex,
            ..Default::default()
        };
        let collider = self.collider()?;
        let found = collider
            .trace_self_intersection(Mat4::IDENTITY, options)
            .map_err(err)?;
        Ok(lines_of(&found))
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

    /// The rims of holes and open surfaces.
    #[wasm_bindgen(js_name = openEdges)]
    pub fn open_edges(&self) -> Result<Contours> {
        let shape = &self.shape()?.mesh;
        let adjacency = MeshAdjacency::build(shape).map_err(err)?;
        let mut contours = Contours::default();
        let mut count = 0;
        for path in adjacency.boundary_paths() {
            let vertices = path.vertices();
            let keep = match path.is_closed() && vertices.first() == vertices.last() {
                true => vertices.len() - 1,
                false => vertices.len(),
            };
            let points = vertices[..keep].iter();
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
    pub fn vertex_normals(&self) -> Result<Float32Array> {
        let joined = vertex_normals(&self.shape()?.mesh, VertexNormalWeighting::Area);
        Ok(f32s(self.per_vertex(&joined, [0.0; 3])?.as_flattened()))
    }

    #[wasm_bindgen(js_name = faceNormals)]
    pub fn face_normals(&self) -> Float32Array {
        f32s(crater::face_normals(&self.mesh).as_flattened())
    }

    pub fn sample(&self, count: u32, seed: u32) -> Result<JsValue> {
        let preparation = SurfaceSamplerPreparationOptions::default();
        let sampler = PreparedSurfaceSampler::new(&self.mesh, preparation).map_err(err)?;
        let options = SurfaceSamplingOptions {
            count: count as usize,
            seed: seed.into(),
            ..Default::default()
        };
        let samples = sampler.sample(options).map_err(err)?.samples;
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
    pub fn signed_distances(&self, points: &[f32]) -> Result<Float32Array> {
        let query = MeshQuery::new(&self.shape()?.mesh);
        let found = query.signed_distances(&points_of(points)?, FillRule::EvenOdd);
        Ok(f32s(&found))
    }

    /// Distances on a grid over the mesh and `padding` around it.
    #[wasm_bindgen(js_name = distanceField)]
    pub fn distance_field(&self, size: &[u32], padding: f64, signed: bool) -> Result<JsValue> {
        let map = PreparedDistanceMesh::new(&self.shape()?.mesh)
            .map_err(err)?
            .distance_map(distance_request(size, padding, signed)?)
            .map_err(err)?;
        Ok(field_reply(&map.grid)
            .set("values", f32s(&map.values))
            .done())
    }

    /// The smallest distance between two surfaces.
    pub fn distance(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
    ) -> Result<JsValue> {
        let (a, b) = (self.proximity()?, other.proximity()?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let found = a
            .minimum_distance(b, ProximityOptions::default())
            .map_err(err)?;
        // One solid inside another has a gap between the surfaces, too.
        let solid = self.shape()?.faults() == 0 && other.shape()?.faults() == 0;
        let overlapping = solid
            && match a.signed_separation(b, ProximityOptions::default()) {
                Ok(SignedSeparation::Determinate {
                    signed_distance, ..
                }) => signed_distance < 0.0,
                _ => false,
            };
        Ok(proximity_reply(&found, self, other)?
            .set("overlapping", overlapping)
            .done())
    }

    /// How far this surface is from another one, measured at many points in
    /// both directions.
    pub fn compare(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        detail: u32,
    ) -> Result<JsValue> {
        let (a, b) = (self.proximity()?, other.proximity()?);
        let a = a.instance(matrix(matrix_a)?).map_err(err)?;
        let b = b.instance(matrix(matrix_b)?).map_err(err)?;
        let options = SurfaceFidelityOptions {
            subdivisions_per_edge: detail.max(1),
            ..Default::default()
        };
        let found = a.symmetric_fidelity(b, options).map_err(err)?;
        Ok(Reply::new()
            .set("mean", found.sampled_symmetric_chamfer_mean_distance)
            .set(
                "rms",
                found.sampled_symmetric_chamfer_root_mean_square_distance,
            )
            .set("max", found.sampled_symmetric_hausdorff_lower_bound)
            .set("maxAtMost", found.covering_symmetric_hausdorff_upper_bound)
            .done())
    }

    /// The pose that moves `points` onto this surface.
    pub fn align(
        &self,
        points: &[f32],
        method: &str,
        initial: &[f32],
        iterations: u32,
    ) -> Result<JsValue> {
        let surface = PreparedRegistrationSurface::new(&self.mesh).map_err(err)?;
        let points = points_of(points)?;
        match method {
            "points" => {
                let options = rigid_options(initial, iterations)?;
                let fit = register_points_to_prepared_surface(&points, &surface, options);
                let fit = fit.map_err(err)?;
                Ok(pose_reply(fit.transform, fit.report.iterations.len(), 1.0))
            }
            "planes" => {
                let options = PointToPlaneIcpOptions {
                    rigid: rigid_options(initial, iterations)?,
                    ..Default::default()
                };
                let fit = register_points_point_to_plane_prepared(&points, &surface, options);
                let fit = fit.map_err(err)?;
                Ok(pose_reply(fit.transform, fit.iterations.len(), 1.0))
            }
            "scaled" => {
                let options = similarity_options(initial, iterations)?;
                let fit =
                    register_points_similarity_to_prepared_surface(&points, &surface, options)
                        .map_err(err)?;
                let report = &fit.report;
                Ok(pose_reply(
                    fit.transform,
                    report.iterations.len(),
                    report.final_scale,
                ))
            }
            _ => Err(err("the method must be points, planes or scaled")),
        }
    }

    /// The vertices within `rings` edges of every vertex, or within
    /// `distance`. Vertices at one position count as one: the numbers are
    /// those of its first vertex, and its doubles have the same list.
    pub fn neighbors(&self, rings: u32, distance: Option<f64>) -> Result<JsValue> {
        let limits = NeighborhoodLimits::default();
        let options = NeighborhoodOptions::default();
        let index = VertexNeighborhoodIndex::new(&self.shape()?.mesh, limits).map_err(err)?;
        let (starts, vertices) = match distance {
            Some(distance) => {
                let found = index.all_euclidean_neighborhoods(distance, options, limits);
                let found = found.map_err(err)?;
                (
                    found.packed_offsets().to_vec(),
                    found.packed_neighbor_vertices().to_vec(),
                )
            }
            None => {
                let within = KRingSelection::Within;
                let found = index.all_k_ring_neighborhoods(rings, within, options, limits);
                let found = found.map_err(err)?;
                (
                    found.packed_offsets().to_vec(),
                    found.packed_neighbor_vertices().to_vec(),
                )
            }
        };
        self.neighbor_reply(&starts, &vertices)
    }

    /// Every triangle on each ray, nearest first.
    #[wasm_bindgen(js_name = raycastAll)]
    pub fn raycast_all(&self, rays: &[f32], max_distance: f32) -> Result<JsValue> {
        let query = self.query();
        let rays: Vec<_> = rays_of(rays)?
            .into_iter()
            .map(|ray| (ray, max_distance))
            .collect();
        let hits = query.raycast_all_batch(&rays);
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
    pub(crate) fn geodesic_surface(&self, exact: bool) -> Result<SurfaceGeodesic> {
        let options = GeodesicOptions {
            mode: if exact {
                GeodesicMode::Exact
            } else {
                GeodesicMode::TriangleSteiner
            },
            ..Default::default()
        };
        SurfaceGeodesic::new(&self.shape()?.mesh, options).map_err(err)
    }

    pub(crate) fn neighbor_reply(&self, starts: &[usize], vertices: &[u32]) -> Result<JsValue> {
        let to = self.joined_vertices()?;
        let mut first = vec![NONE; self.shape()?.mesh.vertex_count()];
        for (own, &joined) in to.iter().enumerate().rev() {
            if joined != NONE {
                first[joined as usize] = own as u32;
            }
        }
        let row = |joined: u32| match joined {
            NONE => &[][..],
            v => &vertices[starts[v as usize]..starts[v as usize + 1]],
        };
        let all: Vec<u32> = to
            .iter()
            .flat_map(|&v| row(v).iter().map(|&v| first[v as usize]))
            .collect();
        Ok(Reply::new()
            .set("offsets", u32s(&offsets(to.iter().map(|&v| row(v).len()))))
            .set("vertices", u32s(&all))
            .done())
    }
}

pub(crate) fn distance_request(
    size: &[u32],
    padding: f64,
    signed: bool,
) -> Result<DistanceMapRequest> {
    Ok(DistanceMapRequest {
        domain: DistanceMapDomain::MeshBounds { padding },
        dimensions: size
            .try_into()
            .map_err(|_| err("a grid size has three numbers"))?,
        sign: if signed {
            DistanceMapSign::EvenOdd
        } else {
            DistanceMapSign::Unsigned
        },
        // The work counts every triangle for every value, but the tree skips
        // almost all of them.
        limits: DistanceMapLimits {
            max_work: u64::MAX,
            ..Default::default()
        },
        ..Default::default()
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
    pub fn finish(mut self) -> Result<JsValue> {
        self.match_channels()?;
        let placed = self.0.iter();
        let placed: Vec<_> = placed
            .map(|(mesh, matrix)| MeshInstance::with_transform(mesh, *matrix))
            .collect();
        let options = MeshConcatenationOptions::default();
        let merged = concatenate_mesh_instances(&placed, options).map_err(err)?;
        Ok(mesh_data(&merged.mesh))
    }
}

impl Merger {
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
pub fn hull(points: &[f32]) -> Result<JsValue> {
    let hull = convex_hull_3d(&cells(points)?, ConvexHullOptions::default()).map_err(err)?;
    Ok(mesh_data(hull_mesh(&hull.geometry)?))
}

/// The corners of the hull of x, y pairs, counterclockwise.
#[wasm_bindgen(js_name = convexHull2d)]
pub fn hull_2d(points: &[f32]) -> Result<Uint32Array> {
    let points = rows::<_, 2>(points, "points")?;
    let hull = convex_hull_2d(&points, ConvexHullOptions::default()).map_err(err)?;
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
pub fn minkowski(a: &[f32], b: &[f32], difference: bool) -> Result<JsValue> {
    let operation = if difference {
        ConvexMinkowskiOperation::Difference
    } else {
        ConvexMinkowskiOperation::Sum
    };
    let options = ConvexMinkowskiOptions::default();
    let result = convex_minkowski_points(&cells(a)?, &cells(b)?, operation, options);
    Ok(mesh_data(hull_mesh(
        &result.map_err(err)?.candidate_hull.geometry,
    )?))
}

/// The surface where a grid of numbers has the value `level`.
#[wasm_bindgen(js_name = levelSet)]
pub fn level_set(
    values: &[f64],
    size: &[u32],
    min: &[f64],
    max: &[f64],
    level: f64,
) -> Result<JsValue> {
    let options = level_options(level);
    let grid = level_grid(size, min, max)?;
    let field = PreparedLevelSet::from_dense_samples(grid, values, options.limits).map_err(err)?;
    Ok(mesh_data(&field.extract(options).map_err(err)?.mesh))
}

pub(crate) fn level_options(level: f64) -> LevelSetOptions {
    LevelSetOptions {
        iso_value: level,
        ..Default::default()
    }
}

pub(crate) fn level_grid(size: &[u32], min: &[f64], max: &[f64]) -> Result<LevelSetGrid> {
    let corner = |values| Ok::<_, JsError>(Vec3::from(vector(values)?.map(|v| v as f32)));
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
pub fn reconstruct(points: &[f32], normals: &[f32], resolution: u32) -> Result<JsValue> {
    let (points, normals) = (points_of(points)?, points_of(normals)?);
    if points.len() != normals.len() {
        return Err(err("every point needs a normal"));
    }
    let samples: Vec<_> = points
        .into_iter()
        .zip(normals)
        .map(|(point, normal)| OrientedPoint::new(point, normal))
        .collect();
    let options = PointCloudReconstructionOptions {
        resolution: [resolution; 3],
        ..Default::default()
    };
    let result = reconstruct_oriented_point_cloud(&samples, options).map_err(err)?;
    Ok(mesh_data(&result.mesh))
}

/// The smallest box around the points that is found along the hull's faces
/// (`tight`), or the one along their main directions.
#[wasm_bindgen(js_name = orientedBox)]
pub fn oriented_box(points: &[f32], tight: bool) -> Result<JsValue> {
    let method = if tight {
        BoundsMethod::HullFacetFrames(Default::default())
    } else {
        BoundsMethod::PrincipalAxes
    };
    let found = oriented_bounds(&cells(points)?, method).map_err(err)?;
    Ok(box_reply(found.center, found.axes, found.half_extents))
}

pub(crate) fn box_reply(center: [f64; 3], axes: [[f64; 3]; 3], half: [f64; 3]) -> JsValue {
    let axis = |i: usize| JsValue::from(f64s(&axes[i]));
    Reply::new()
        .set("center", f64s(&center))
        .set("axes", list((0..3).map(axis)))
        .set("size", f64s(&half.map(|h| h * 2.0)))
        .done()
}

fn both(caps: bool) -> CapMode {
    if caps { CapMode::Both } else { CapMode::None }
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
    caps: bool,
) -> Result<JsValue> {
    let (s, n, attributes, caps) = (sizes, segments, CHANNELS, both(caps));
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
) -> Result<JsValue> {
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

pub(crate) fn normal_options(neighbors: u32, away: &[f32]) -> Result<NormalEstimationOptions> {
    Ok(NormalEstimationOptions {
        neighbor_count: neighbors as usize,
        orientation: match *away {
            [x, y, z] => NormalOrientation::AwayFromPoint(Vec3::new(x, y, z)),
            _ => NormalOrientation::Canonical,
        },
    })
}

#[wasm_bindgen(js_name = estimateNormals)]
pub fn estimate_normals(points: &[f32], neighbors: u32, away: &[f32]) -> Result<Float32Array> {
    let found = cloud(points)?
        .estimate_normals(normal_options(neighbors, away)?)
        .map_err(err)?;
    let normals: Vec<_> = found.samples.iter().map(|s| s.normal.to_array()).collect();
    Ok(f32s(normals.as_flattened()))
}

/// One point, the average, for every cube of a grid that has points.
#[wasm_bindgen(js_name = downsample)]
pub fn downsample(points: &[f32], size: f64) -> Result<JsValue> {
    let found =
        voxel_downsample(&points_of(points)?, VoxelDownsampleOptions::new(size)).map_err(err)?;
    Ok(points_reply(&found.points, &found.source_to_output))
}

#[wasm_bindgen(js_name = uniquePoints)]
pub fn unique_points(points: &[f32]) -> Result<JsValue> {
    let options = DuplicateConsolidationOptions::default();
    let found = consolidate_exact_duplicates(&points_of(points)?, None, options).map_err(err)?;
    Ok(points_reply(&found.points, &found.source_to_output))
}

pub(crate) fn points_reply(points: &[Vec3], from: &[u32]) -> JsValue {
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
) -> Result<Uint32Array> {
    let (cloud, count) = (cloud(points)?, count as usize);
    let found = match radius {
        Some(radius) => {
            classify_radius_outliers(&cloud, RadiusOutlierOptions::new(radius, count))
                .map_err(err)?
                .outlier_indices
        }
        None => {
            classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(count, deviations))
                .map_err(err)?
                .outlier_indices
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
) -> Result<JsValue> {
    let mut next = 0;
    let mut loops: Vec<Vec<u32>> = Vec::new();
    for &size in rings {
        loops.push((next..next + size).collect());
        next += size;
    }
    let vertices = rows::<_, 2>(points, "points")?;
    if loops.is_empty() || next as usize != vertices.len() {
        return Err(err("the rings must use every point once"));
    }
    let outer = loops.remove(0);
    let polygon = PlanarPolygon {
        vertices,
        outer,
        holes: loops,
        constraints: Vec::new(),
    };
    let (vertices, triangles) = if min_angle.is_some() || max_area.is_some() {
        let options = PlanarRefinementOptions {
            min_angle_degrees: min_angle.unwrap_or(20.0),
            max_triangle_area: max_area,
            ..Default::default()
        };
        let found = refine_planar_polygon_with_options(&polygon, &options).map_err(err)?;
        (found.vertices, found.triangles)
    } else {
        let found = triangulate_planar_polygon(&polygon).map_err(err)?;
        (found.vertices, found.triangles)
    };
    Ok(Reply::new()
        .set("points", f64s(vertices.as_flattened()))
        .set("indices", u32s(triangles.as_flattened()))
        .done())
}
