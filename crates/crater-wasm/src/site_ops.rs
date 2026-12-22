//! CPU entry points for the site's live plates: one call per feature, each a
//! thin wrapper over the library function the docs page describes. The page
//! recomputes them per frame (or per animation cycle) on small meshes, and
//! measures the time around the call.
use std::f64::consts::PI;

use crater::distance_map::{DistanceMapDomain, DistanceMapRequest, PreparedDistanceMesh};
use crater::convex::ConvexHull3dGeometry;
use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, MeshDeformationResult, PreparedMeshDeformation,
};
use crater::features::extract_crease_edges;
use crater::generators::{
    self, CapMode, CapsuleOptions, ConeOptions, CylinderOptions, ExtrudeOptions, GeneratorAttributes, PlaneOptions, RevolveOptions,
    TorusOptions, TubeOptions,
};
use crater::geodesic::{GeodesicField, GeodesicMode, GeodesicOptions, SurfaceGeodesic};
use crater::level_set::{LevelSetGrid, LevelSetOptions, mesh_level_set_batched};
use crater::mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoLimits, export_mesh, import_mesh};
use crater::pointcloud_reconstruction::{OrientedPoint, PointCloudReconstructionOptions, reconstruct_oriented_point_cloud};
use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
use crater::oriented_bounds::{BoundsMethod, FacetFrameOptions, PreparedOrientedBounds, pca_box_geometry};
use crater::proximity::{MeshProximity, PreparedProximityMesh, ProximityInstance, ProximityOptions, SignedSeparation, SignedSolidRelation, SurfaceFidelityOptions};
use crater::similarity_registration::{SimilarityIcpOptions, register_points_similarity_to_prepared_surface};
use crater::triangulation::{
    PlanarPolygon, PlanarRefinementOptions, refine_planar_polygon_with_options, triangulate_planar_polygon,
};
use crater::minkowski::{ConvexMinkowskiOperation, ConvexMinkowskiOptions, convex_minkowski_points};
use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplerPreparationOptions, SurfaceSamplingOptions};
use crater::segmentation::{FaceSegmentationSignals, SegmentationOptions, segment_mesh};
use crater::curvature::{CurvatureOptions, PreparedInteriorAngleDefects, analyze_curvature};
use crater::pointcloud::{NormalEstimationOptions, NormalOrientation, PointCloud};
use crater::offset::{MeshOffsetOptions, OffsetOperation, PreparedMeshOffset};
use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions, register_points_point_to_plane_prepared,
    register_points_to_prepared_surface,
};
use crater::{
    Bounds, CollisionOptions, ComponentConnectivity, DuplicateFacePolicy, IsotropicRemeshOptions, Mat4, Mesh,
    FillRule, MeshAdjacency, MeshCleanupOptions, MeshCollider, MeshComponents, MeshQuery, OrientationOptions, Ray,
    MeshConcatenationOptions, MeshInstance, MeshSmoothingOptions, MeshSubdivisionOptions, MeshSubsetOptions, VertexIndexingPolicy,
    concatenate_mesh_instances, extract_mesh_triangles, PreparedMeshSmoothing, RefittableMeshQuery, SubdivisionScheme, Vec3, subdivide_mesh,
    VertexWeld, cleanup_mesh, isotropic_remesh, orient_mesh,
};
use crater::{PlaneSplit, PlaneSplitOptions, SplitMeshSide, split_mesh_by_plane};
use js_sys::{Float32Array, Float64Array, Object, Reflect, Uint32Array, Uint8Array};
use crater::primitives::uv_sphere;
use crater::{Backend, BooleanAlgorithm, BooleanOperand, BooleanRequest, Engine};
use wasm_bindgen::prelude::*;

use super::{js_error, mesh_from_flat_buffers, parse_operation};

fn err(error: impl ToString) -> JsValue {
    js_error(error.to_string())
}

/// `{ positions: Float32Array, indices: Uint32Array }` of a mesh.
fn mesh_object(mesh: &Mesh) -> Result<JsValue, JsValue> {
    let positions: Vec<f32> = mesh.vertices().iter().flatten().copied().collect();
    let indices: Vec<u32> = mesh.triangles().iter().flatten().copied().collect();
    let object = Object::new();
    Reflect::set(&object, &"positions".into(), &Float32Array::from(positions.as_slice()))?;
    Reflect::set(&object, &"indices".into(), &Uint32Array::from(indices.as_slice()))?;
    Ok(object.into())
}

/// Prepared binary or self intersection, with binary64 positions and indexed graph edges.
#[wasm_bindgen(js_name = traceSiteGraph)]
pub fn trace_site_graph(
    positions: Vec<f32>, indices: Vec<u32>, other_positions: Vec<f32>, other_indices: Vec<u32>,
) -> Result<JsValue, JsValue> {
    let first = mesh_from_flat_buffers(positions, indices, "graph input")?;
    let first = MeshCollider::new(&first);
    let graph = if other_positions.is_empty() && other_indices.is_empty() {
        first.trace_self_intersection(Mat4::IDENTITY, Default::default())
    } else {
        let second = mesh_from_flat_buffers(other_positions, other_indices, "second graph input")?;
        let second = MeshCollider::new(&second);
        first.identity().trace_intersection(second.identity(), Default::default())
    }.map_err(err)?;
    let positions: Vec<f64> = graph.points.iter().flat_map(|point| point.position).collect();
    let edges: Vec<u32> = graph.segments.iter().flat_map(|edge| edge.points).collect();
    let out = Object::new();
    Reflect::set(&out, &"positions".into(), &Float64Array::from(positions.as_slice()))?;
    Reflect::set(&out, &"edges".into(), &Uint32Array::from(edges.as_slice()))?;
    Reflect::set(&out, &"paths".into(), &(graph.paths.len() as u32).into())?;
    let closed = graph.paths.iter().filter(|path| path.closed).count() as u32;
    Reflect::set(&out, &"closed".into(), &closed.into())?;
    Ok(out.into())
}

/// Extract the shell incident to an oriented face of an embedded arrangement.
#[wasm_bindgen(js_name = siteDomainShell)]
pub fn site_domain_shell(positions: Vec<f32>, indices: Vec<u32>, face: u32, side: &str) -> Result<JsValue, JsValue> {
    use crater::{DomainFaceSide, MeshDomainOptions, decompose_mesh_domains};
    let mesh = mesh_from_flat_buffers(positions, indices, "domain arrangement")?;
    let domains = decompose_mesh_domains(&mesh, MeshDomainOptions::default()).map_err(err)?;
    let id = match side {
        "forward" => domains.domain_of(face, DomainFaceSide::Forward),
        "reversed" => domains.domain_of(face, DomainFaceSide::Reversed),
        "outer" => domains.outer_domain(),
        _ => return Err(err("expected forward, reversed or outer")),
    }.ok_or_else(|| err("the selected domain is unavailable"))?;
    let shell = domains.domain_shell(id).map_err(err)?;
    let out = mesh_object(&shell.mesh)?;
    Reflect::set(&out, &"domain".into(), &id.into())?;
    Reflect::set(&out, &"count".into(), &domains.domain_count().into())?;
    Ok(out)
}

fn points(flat: &[f32]) -> Vec<[f32; 3]> {
    flat.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()
}

/// One indexed mesh, prepared once, for the per-feature live calls.
#[wasm_bindgen(js_name = SiteMesh)]
pub struct WasmSiteMesh {
    mesh: Mesh,
    distance_grid: Option<PreparedDistanceMesh>,
    geodesic: Option<SurfaceGeodesic>,
    sampler: Option<PreparedSurfaceSampler>,
    query: Option<MeshQuery>,
    offset: Option<PreparedMeshOffset>,
    refit: Option<RefittableMeshQuery>,
    cloud: Option<PointCloud>,
    smoothing: Option<PreparedMeshSmoothing>,
    exact: Option<SurfaceGeodesic>,
    exact_field: Option<(u32, GeodesicField)>,
    plane: Option<PreparedRegistrationSurface>,
    proximity: Option<PreparedProximityMesh>,
    neighbours: Option<VertexNeighborhoodIndex>,
    deformation: Option<PreparedMeshDeformation>,
}

#[wasm_bindgen(js_class = SiteMesh)]
impl WasmSiteMesh {
    #[wasm_bindgen(constructor)]
    pub fn new(positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmSiteMesh, JsValue> {
        Ok(Self { mesh: mesh_from_flat_buffers(positions, indices, "site mesh")?, distance_grid: None, geodesic: None, sampler: None, query: None, offset: None, refit: None, cloud: None, smoothing: None, exact: None, exact_field: None, plane: None, proximity: None, neighbours: None, deformation: None })
    }

    /// Unit normals in triangle order, as packed xyz values.
    #[wasm_bindgen(js_name = faceNormals)]
    pub fn face_normals(&self) -> Float32Array {
        let normals = crater::face_normals(&self.mesh);
        Float32Array::from(normals.as_flattened())
    }

    /// Match the weighting names accepted by GpuMeshAsset.vertexNormals.
    #[wasm_bindgen(js_name = vertexNormals)]
    pub fn vertex_normals(&self, weighting: &str) -> Result<Float32Array, JsValue> {
        use crater::VertexNormalWeighting;
        let weighting = match weighting {
            "area" => VertexNormalWeighting::Area,
            "uniform" => VertexNormalWeighting::Uniform,
            "angle" => VertexNormalWeighting::Angle,
            _ => return Err(JsValue::from_str("weighting must be area, uniform or angle")),
        };
        let normals = crater::vertex_normals(&self.mesh, weighting);
        Ok(Float32Array::from(normals.as_flattened()))
    }

    /// The same vertices with another triangle list (a varied input).
    fn with_triangles(&self, indices: &[u32]) -> Result<Mesh, JsValue> {
        let triangles = indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        Mesh::new(self.mesh.vertices().to_vec(), triangles).map_err(err)
    }

    /// `segment_mesh` at a dihedral limit: the region per triangle
    /// (u32::MAX where a face stays unassigned).
    pub fn segment(&self, angle_degrees: f64) -> Result<Uint32Array, JsValue> {
        let mut options = SegmentationOptions::default();
        options.criteria.max_dihedral_angle_radians = Some(angle_degrees.to_radians());
        let result = segment_mesh(&self.mesh, FaceSegmentationSignals::default(), options).map_err(err)?;
        let regions: Vec<u32> = result.faces.iter().map(|f| f.region.unwrap_or(u32::MAX)).collect();
        Ok(Uint32Array::from(regions.as_slice()))
    }

    /// Sample a dense unsigned grid in world coordinates. X is the fastest axis.
    #[wasm_bindgen(js_name = unsignedDistanceGrid)]
    pub fn unsigned_distance_grid(
        &mut self,
        min: Vec<f64>,
        max: Vec<f64>,
        dimensions: Vec<u32>,
    ) -> Result<Float32Array, JsValue> {
        let (Ok(min), Ok(max), Ok(dimensions)) =
            (min.try_into(), max.try_into(), dimensions.try_into())
        else {
            return Err(js_error("grid bounds and dimensions need three entries"));
        };
        if self.distance_grid.is_none() {
            self.distance_grid = Some(PreparedDistanceMesh::new(&self.mesh).map_err(err)?);
        }
        let request = DistanceMapRequest {
            domain: DistanceMapDomain::Explicit { min, max },
            dimensions,
            ..Default::default()
        };
        let map = self.distance_grid.as_ref().unwrap().distance_map(request).map_err(err)?;
        Ok(Float32Array::from(map.values.as_slice()))
    }

    /// Edge-graph geodesic distances from `sources`, per vertex (f64 rounded
    /// to f32 for drawing). The graph is prepared on the first call.
    pub fn geodesic(&mut self, sources: Vec<u32>) -> Result<Float32Array, JsValue> {
        if self.geodesic.is_none() {
            self.geodesic = Some(SurfaceGeodesic::new(&self.mesh, GeodesicOptions::default()).map_err(err)?);
        }
        let field = self.geodesic.as_ref().unwrap().distances(&sources).map_err(err)?;
        let out: Vec<f32> = field.vertex_distances().iter().map(|&d| d as f32).collect();
        Ok(Float32Array::from(out.as_slice()))
    }

    /// Exact polyhedral geodesic (`GeodesicMode::Exact`) from `source`:
    /// `{ distances, path, length }`, the per-vertex distances (f32 for
    /// drawing), the exact shortest path to `target` as xyz points across
    /// facets, and its length. The field is solved again only when the
    /// source changes; a new target only traces its path.
    #[wasm_bindgen(js_name = exactGeodesic)]
    pub fn exact_geodesic(&mut self, source: u32, target: u32) -> Result<JsValue, JsValue> {
        if self.exact.is_none() {
            let options = GeodesicOptions { mode: GeodesicMode::Exact, ..GeodesicOptions::default() };
            self.exact = Some(SurfaceGeodesic::new(&self.mesh, options).map_err(err)?);
        }
        if self.exact_field.as_ref().map(|(s, _)| *s) != Some(source) {
            let field = self.exact.as_ref().unwrap().distances(&[source]).map_err(err)?;
            self.exact_field = Some((source, field));
        }
        let field = &self.exact_field.as_ref().unwrap().1;
        let distances: Vec<f32> = field.vertex_distances().iter().map(|&d| d as f32).collect();
        let path = field.exact_path_to(target).map_err(err)?;
        let points: Vec<f32> = path
            .as_ref()
            .map(|p| p.points.iter().flat_map(|q| q.position.map(|c| c as f32)).collect())
            .unwrap_or_default();
        let object = Object::new();
        set(&object, "distances", &Float32Array::from(distances.as_slice()))?;
        set(&object, "path", &Float32Array::from(points.as_slice()))?;
        set(&object, "length", &path.map_or(f64::NAN, |p| p.distance).into())?;
        Ok(object.into())
    }

    /// `extract_crease_edges`: vertex pairs, two indices per edge.
    #[wasm_bindgen(js_name = creaseEdges)]
    pub fn crease_edges(&self, angle_degrees: f64) -> Result<Uint32Array, JsValue> {
        let edges = extract_crease_edges(&self.mesh, angle_degrees.to_radians()).map_err(err)?;
        let flat: Vec<u32> = edges.iter().flatten().copied().collect();
        Ok(Uint32Array::from(flat.as_slice()))
    }

    /// Edge-connected component per triangle of the given triangle subset.
    pub fn components(&self, indices: Vec<u32>) -> Result<Uint32Array, JsValue> {
        let mesh = self.with_triangles(&indices)?;
        let components = MeshComponents::analyze(&mesh, ComponentConnectivity::Edge);
        Ok(Uint32Array::from(components.triangle_components()))
    }

    /// `MeshAdjacency` of the given triangle subset: the boundary edges
    /// (one incident face) as vertex pairs.
    #[wasm_bindgen(js_name = boundaryEdges)]
    pub fn boundary_edges(&self, indices: Vec<u32>) -> Result<Uint32Array, JsValue> {
        let mesh = self.with_triangles(&indices)?;
        let adjacency = MeshAdjacency::build(&mesh).map_err(err)?;
        let edges = adjacency.edges();
        let flat: Vec<u32> = adjacency.boundary_edges().iter().flat_map(|&e| edges[e as usize]).collect();
        Ok(Uint32Array::from(flat.as_slice()))
    }

    /// `orient_mesh` of the given (scrambled) triangle list: the triangles it
    /// flipped.
    pub fn orient(&self, indices: Vec<u32>) -> Result<Uint32Array, JsValue> {
        let mesh = self.with_triangles(&indices)?;
        let result = orient_mesh(&mesh, OrientationOptions::default()).map_err(err)?;
        Ok(Uint32Array::from(result.report.flipped_triangles.as_slice()))
    }

    /// Area-weighted surface samples: xyz per sample.
    pub fn sample(&mut self, count: u32, seed: f64) -> Result<Float32Array, JsValue> {
        if self.sampler.is_none() {
            self.sampler = Some(
                PreparedSurfaceSampler::new(&self.mesh, SurfaceSamplerPreparationOptions::default()).map_err(err)?,
            );
        }
        let options = SurfaceSamplingOptions { count: count as usize, seed: seed as u64, ..SurfaceSamplingOptions::default() };
        let set = self.sampler.as_ref().unwrap().sample(options).map_err(err)?;
        let flat: Vec<f32> = set.samples.iter().flat_map(|s| s.position).collect();
        Ok(Float32Array::from(flat.as_slice()))
    }

    /// Rigid point-to-surface ICP of `points` (xyz) onto this mesh from the
    /// column-major `initial` pose, at most `iterations` iterations. Returns
    /// the 16 floats of the final pose, then the iterations it ran.
    pub fn icp(&mut self, points: Vec<f32>, initial: Vec<f32>, iterations: u32) -> Result<Float32Array, JsValue> {
        if self.plane.is_none() {
            self.plane = Some(PreparedRegistrationSurface::new(&self.mesh).map_err(err)?);
        }
        let columns: [f32; 16] = initial.try_into().map_err(|_| js_error("initial pose must have 16 floats"))?;
        let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let options = RigidIcpOptions {
            initial_transform: Mat4::from_cols_array(&columns),
            maximum_iterations: iterations.max(1) as usize,
            ..RigidIcpOptions::default()
        };
        let fit = register_points_to_prepared_surface(&source, self.plane.as_ref().unwrap(), options).map_err(err)?;
        let mut out = fit.transform.to_cols_array().to_vec();
        out.push(fit.report.iterations.len() as f32);
        Ok(Float32Array::from(out.as_slice()))
    }

    /// Point-to-plane ICP (`register_points_point_to_plane_prepared`) of
    /// `points` onto this mesh from the column-major `initial` pose, at most
    /// `iterations` iterations; the certified surface is prepared on the
    /// first call. Returns the 16 floats of the final pose, then the
    /// iterations it ran.
    #[wasm_bindgen(js_name = icpPlane)]
    pub fn icp_plane(&mut self, points: Vec<f32>, initial: Vec<f32>, iterations: u32) -> Result<Float32Array, JsValue> {
        if self.plane.is_none() {
            self.plane = Some(PreparedRegistrationSurface::new(&self.mesh).map_err(err)?);
        }
        let columns: [f32; 16] = initial.try_into().map_err(|_| js_error("initial pose must have 16 floats"))?;
        let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let mut options = PointToPlaneIcpOptions::default();
        options.rigid.initial_transform = Mat4::from_cols_array(&columns);
        options.rigid.maximum_iterations = iterations.max(1) as usize;
        let fit = register_points_point_to_plane_prepared(&source, self.plane.as_ref().unwrap(), options).map_err(err)?;
        let mut out = fit.transform.to_cols_array().to_vec();
        out.push(fit.iterations.len() as f32);
        Ok(Float32Array::from(out.as_slice()))
    }

    /// `MeshQuery::closest_points`: per query point, the closest surface
    /// point (x, y, z) and its distance.
    #[wasm_bindgen(js_name = closest)]
    pub fn closest(&mut self, points: Vec<f32>) -> Float32Array {
        if self.query.is_none() {
            self.query = Some(MeshQuery::new(&self.mesh));
        }
        let queries: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let mut out = Vec::with_capacity(queries.len() * 4);
        for hit in self.query.as_ref().unwrap().closest_points(&queries) {
            out.extend_from_slice(&[hit.position.x, hit.position.y, hit.position.z, hit.distance_squared.sqrt()]);
        }
        Float32Array::from(out.as_slice())
    }

    /// `MeshQuery::signed_distances` with the even-odd fill rule: negative
    /// inside the closed part.
    #[wasm_bindgen(js_name = signedDistances)]
    pub fn signed_distances(&mut self, points: Vec<f32>) -> Float32Array {
        if self.query.is_none() {
            self.query = Some(MeshQuery::new(&self.mesh));
        }
        let queries: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        Float32Array::from(self.query.as_ref().unwrap().signed_distances(&queries, FillRule::EvenOdd).as_slice())
    }

    /// A moving mesh: `RefittableMeshQuery::update_positions` with every
    /// vertex's new position, then first-hit rays (origin and direction, six
    /// floats each) against the refitted tree. Per ray: hit x, y, z and
    /// distance, NaN for a miss.
    #[wasm_bindgen(js_name = refitRays)]
    pub fn refit_rays(&mut self, positions: Vec<f32>, rays: Vec<f32>) -> Result<Float32Array, JsValue> {
        if self.refit.is_none() {
            self.refit = Some(RefittableMeshQuery::new(&self.mesh).map_err(err)?);
        }
        let query = self.refit.as_mut().unwrap();
        let moved: Vec<[f32; 3]> = positions.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        query.update_positions(0, &moved).map_err(err)?;
        let mut out = vec![f32::NAN; rays.len() / 6 * 4];
        for (i, r) in rays.chunks_exact(6).enumerate() {
            let Ok(ray) = Ray::new(Vec3::new(r[0], r[1], r[2]), Vec3::new(r[3], r[4], r[5])) else { continue };
            if let Some(hit) = query.raycast(ray) {
                out[i * 4..i * 4 + 4].copy_from_slice(&[hit.position.x, hit.position.y, hit.position.z, hit.distance]);
            }
        }
        Ok(Float32Array::from(out.as_slice()))
    }

    /// The same triangles with other vertex positions (a deformed input).
    fn with_positions(&self, positions: &[f32]) -> Result<Mesh, JsValue> {
        Mesh::new(points(positions), self.mesh.triangles().to_vec()).map_err(err)
    }

    /// Prepare smoothing of this mesh's triangles at `positions` (a noisy
    /// copy) for the following `smooth` calls.
    #[wasm_bindgen(js_name = setSmoothing)]
    pub fn set_smoothing(&mut self, positions: Vec<f32>) -> Result<(), JsValue> {
        let source = self.with_positions(&positions)?;
        self.smoothing = Some(PreparedMeshSmoothing::new(&source));
        Ok(())
    }

    /// `PreparedMeshSmoothing::smooth_positions`, Laplacian with default
    /// options, `iterations` passes from the prepared source: xyz per vertex.
    pub fn smooth(&self, iterations: u32) -> Result<Float32Array, JsValue> {
        let prepared = self.smoothing.as_ref().ok_or_else(|| js_error("setSmoothing first"))?;
        let options = MeshSmoothingOptions { iterations, ..MeshSmoothingOptions::default() };
        let out: Vec<f32> = prepared.smooth_positions(options).map_err(err)?.into_iter().flatten().collect();
        Ok(Float32Array::from(out.as_slice()))
    }

    /// `analyze_curvature` of this mesh at `positions`: the signed mean
    /// curvature per vertex (NaN where it is undefined).
    pub fn curvature(&self, positions: Vec<f32>) -> Result<Float32Array, JsValue> {
        let mesh = self.with_positions(&positions)?;
        let analysis = analyze_curvature(&mesh, CurvatureOptions::default()).map_err(err)?;
        let out: Vec<f32> = analysis
            .vertices
            .iter()
            .map(|v| v.signed_mean_curvature.map_or(f32::NAN, |c| c as f32))
            .collect();
        Ok(Float32Array::from(out.as_slice()))
    }

    /// `PreparedInteriorAngleDefects` of this mesh at `positions`: prepared
    /// (with its topology validation) and sampled, 2π minus the angle sum per
    /// vertex.
    #[wasm_bindgen(js_name = angleDefects)]
    pub fn angle_defects(&self, positions: Vec<f32>) -> Result<Float32Array, JsValue> {
        let mesh = self.with_positions(&positions)?;
        let prepared = PreparedInteriorAngleDefects::new(&mesh).map_err(err)?;
        let out: Vec<f32> = prepared.sample().into_iter().map(|d| d as f32).collect();
        Ok(Float32Array::from(out.as_slice()))
    }

    /// `surface_area_f32` and `signed_volume_f32` of this mesh at
    /// `positions` (the CPU mode's measurement): `{ surfaceArea, signedVolume }`.
    pub fn measure(&self, positions: Vec<f32>) -> Result<JsValue, JsValue> {
        let mesh = self.with_positions(&positions)?;
        let object = Object::new();
        Reflect::set(&object, &"surfaceArea".into(), &crater::surface_area_f32(&mesh).into())?;
        Reflect::set(&object, &"signedVolume".into(), &crater::signed_volume_f32(&mesh).into())?;
        Ok(object.into())
    }

    /// `gpu_measure::reference_measurement` of this mesh at `positions`: the
    /// GPU measurement's CPU definition, which the GPU result equals bit for
    /// bit. `{ surfaceArea, signedVolume }`.
    #[wasm_bindgen(js_name = measureReference)]
    pub fn measure_reference(&self, positions: Vec<f32>) -> Result<JsValue, JsValue> {
        let mesh = self.with_positions(&positions)?;
        let reference = crater::gpu_measure::reference_measurement(&mesh);
        let object = Object::new();
        Reflect::set(&object, &"surfaceArea".into(), &reference.surface_area.into())?;
        Reflect::set(&object, &"signedVolume".into(), &reference.signed_volume.into())?;
        Ok(object.into())
    }

    /// `concatenate_mesh_instances` of this mesh under column-major 4x4
    /// transforms (16 floats each): the concatenated mesh.
    pub fn instances(&self, transforms: Vec<f32>) -> Result<JsValue, JsValue> {
        let instances: Vec<MeshInstance<'_>> = transforms
            .chunks_exact(16)
            .map(|c| {
                let mut columns = [0.0f32; 16];
                columns.copy_from_slice(c);
                MeshInstance { mesh: &self.mesh, transform: Mat4::from_cols_array(&columns) }
            })
            .collect();
        let out = concatenate_mesh_instances(&instances, MeshConcatenationOptions::default()).map_err(err)?;
        mesh_object(&out.mesh)
    }

    /// `simplify_mesh` to a retained triangle fraction (conservative
    /// options): the simplified mesh.
    pub fn simplify(&self, ratio: f32) -> Result<JsValue, JsValue> {
        let result = crater::simplify_mesh(&self.mesh, crater::MeshSimplifyOptions::triangle_ratio(ratio)).map_err(err)?;
        mesh_object(&result.mesh)
    }

    /// Simplify with the optional fitted placement and a retained triangle ratio.
    #[wasm_bindgen(js_name = simplifySurface)]
    pub fn simplify_surface(&self, ratio: f32) -> Result<JsValue, JsValue> {
        let target = crater::SimplifyTarget::TriangleRatio(ratio);
        let result = self.mesh.simplified_surface(target).map_err(err)?;
        mesh_object(&result.mesh)
    }

    /// `extract_mesh_triangles` with preserved vertex indexing (the screen's
    /// subset): the listed triangles, in order.
    pub fn subset(&self, triangles: Vec<u32>) -> Result<JsValue, JsValue> {
        let options = MeshSubsetOptions { vertex_indexing: VertexIndexingPolicy::Preserve, ..MeshSubsetOptions::default() };
        let out = extract_mesh_triangles(&self.mesh, &triangles, options).map_err(err)?;
        mesh_object(&out.mesh)
    }

    /// Index a point cloud (xyz per point) for the following `knn` calls.
    #[wasm_bindgen(js_name = setCloud)]
    pub fn set_cloud(&mut self, points: Vec<f32>) -> Result<(), JsValue> {
        let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        self.cloud = Some(PointCloud::new(source).map_err(err)?);
        Ok(())
    }

    /// `PointCloud::knn_batch` on the cloud from `setCloud`: per query, the
    /// indices of its `k` nearest samples, nearest first.
    pub fn knn(&self, queries: Vec<f32>, k: u32) -> Result<Uint32Array, JsValue> {
        let cloud = self.cloud.as_ref().ok_or_else(|| js_error("setCloud first"))?;
        let source: Vec<Vec3> = queries.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let rows = cloud.knn_batch(&source, k as usize).map_err(err)?;
        let mut out = Vec::with_capacity(rows.len() * k as usize);
        for row in rows {
            for i in 0..k as usize {
                out.push(row.get(i).map_or(u32::MAX, |n| n.index));
            }
        }
        Ok(Uint32Array::from(out.as_slice()))
    }

    /// Index `points` (xyz) and estimate one PCA normal per point from its
    /// `k` nearest other samples, canonical orientation: nx, ny, nz per point.
    pub fn normals(&self, points: Vec<f32>, k: u32) -> Result<Float32Array, JsValue> {
        let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let cloud = PointCloud::new(source).map_err(err)?;
        let options = NormalEstimationOptions { neighbor_count: k as usize, orientation: NormalOrientation::Canonical };
        let report = cloud.estimate_normals(options).map_err(err)?;
        let flat: Vec<f32> = report.samples.iter().flat_map(|s| s.normal.to_array()).collect();
        Ok(Float32Array::from(flat.as_slice()))
    }

    /// `PreparedMeshOffset::apply` of a surface offset by `distance`, with the
    /// conservative embedding check: the moved mesh and the triangle pairs
    /// the check reports as potential overlaps (two indices per pair).
    pub fn offset(&mut self, distance: f64) -> Result<JsValue, JsValue> {
        if self.offset.is_none() {
            self.offset = Some(PreparedMeshOffset::new(&self.mesh, MeshOffsetOptions::default()).map_err(err)?);
        }
        let result = self.offset.as_ref().unwrap().apply(OffsetOperation::Surface { distance }).map_err(err)?;
        let object = mesh_object(&result.mesh)?;
        // The exact embedding check (the default): every intersecting pair,
        // whether the output is embedded, and how many exact pair tests ran.
        let embedding = &result.report.embedding;
        let pairs: Vec<u32> = embedding.intersections.iter().flat_map(|p| [p.triangle_a, p.triangle_b]).collect();
        Reflect::set(&object, &"pairs".into(), &Uint32Array::from(pairs.as_slice()))?;
        let embedded = embedding.status == crater::offset::OffsetEmbeddingStatus::ExactlyEmbedded;
        Reflect::set(&object, &"embedded".into(), &embedded.into())?;
        Reflect::set(&object, &"tests".into(), &(embedding.candidate_pair_tests as f64).into())?;
        Reflect::set(&object, &"degenerate".into(), &(embedding.degenerate_triangles.len() as f64).into())?;
        Ok(object)
    }

    /// Final simultaneous vertex-move choices for the WebGPU remeshing preview.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = remeshPlan)]
    pub fn remesh_plan(&self, target_edge: f32, iterations: u32) -> Result<Vec<u32>, JsValue> {
        self.mesh.preview_remesh_plan(IsotropicRemeshOptions {
            target_edge_length: target_edge,
            iterations,
            feature_angle_radians: 40.0_f32.to_radians(),
            ..IsotropicRemeshOptions::default()
        }).map_err(err)
    }

    /// `isotropic_remesh` at a target edge length: the new mesh.
    pub fn remesh(&self, target_edge: f32, iterations: u32) -> Result<JsValue, JsValue> {
        let options = IsotropicRemeshOptions {
            target_edge_length: target_edge,
            iterations,
            feature_angle_radians: 40.0_f32.to_radians(),
            ..IsotropicRemeshOptions::default()
        };
        let result = isotropic_remesh(&self.mesh, options).map_err(err)?;
        mesh_object(&result.mesh)
    }
}

/// `cleanup_mesh` of a triangle soup (three vertices per face, as given):
/// exact weld and same-winding duplicate removal. Returns the welded mesh.
#[wasm_bindgen(js_name = cleanupSoup)]
pub fn cleanup_soup(positions: Vec<f32>) -> Result<JsValue, JsValue> {
    let soup = soup_mesh(&positions)?;
    mesh_object(&cleanup_mesh(&soup, soup_options()).map_err(err)?.mesh)
}

fn soup_mesh(positions: &[f32]) -> Result<Mesh, JsValue> {
    let vertices = points(positions);
    let triangles = (0..(vertices.len() / 3) as u32).map(|f| [f * 3, f * 3 + 1, f * 3 + 2]).collect();
    Mesh::new(vertices, triangles).map_err(err)
}

fn soup_options() -> MeshCleanupOptions {
    MeshCleanupOptions {
        weld: VertexWeld::Exact,
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        ..MeshCleanupOptions::default()
    }
}

/// `subdivide_mesh`, `levels` times, of an indexed mesh: Loop (default
/// rules) when `loop_scheme`, otherwise midpoint. Returns the refined mesh.
#[wasm_bindgen(js_name = subdivide)]
pub fn subdivide(positions: Vec<f32>, indices: Vec<u32>, levels: u32, loop_scheme: bool) -> Result<JsValue, JsValue> {
    let mut mesh = mesh_from_flat_buffers(positions, indices, "subdivision cage")?;
    let options = MeshSubdivisionOptions {
        scheme: if loop_scheme { SubdivisionScheme::Loop } else { SubdivisionScheme::Midpoint },
        ..MeshSubdivisionOptions::default()
    };
    for _ in 0..levels.min(4) {
        mesh = subdivide_mesh(&mesh, options).map_err(err)?.mesh;
    }
    mesh_object(&mesh)
}

/// `convex_minkowski_points` (sum) of two point sets: the hull mesh.
#[wasm_bindgen(js_name = minkowskiSum)]
pub fn minkowski_sum(left: Vec<f32>, right: Vec<f32>) -> Result<JsValue, JsValue> {
    let result = convex_minkowski_points(
        &points(&left),
        &points(&right),
        ConvexMinkowskiOperation::Sum,
        ConvexMinkowskiOptions::default(),
    )
    .map_err(err)?;
    match &result.candidate_hull.geometry {
        ConvexHull3dGeometry::Solid(mesh) | ConvexHull3dGeometry::Planar(mesh) => mesh_object(mesh),
        _ => Err(js_error("the Minkowski hull is degenerate")),
    }
}

#[cfg(target_arch = "wasm32")]
mod gpu_level_set;

fn gyroid_grid(n: u32) -> Result<LevelSetGrid, JsValue> {
    let bounds = Bounds { min: Vec3::splat(-1.04), max: Vec3::splat(1.04) };
    LevelSetGrid::from_dimensions(bounds, [n, n, n]).map_err(err)
}

fn gyroid_samples(thickness: f64, phase: f64) -> impl FnMut(&[[f64; 3]], &mut [f64]) {
    let k = 2.0 * PI * 1.35;
    move |points: &[[f64; 3]], values: &mut [f64]| {
        for (p, v) in points.iter().zip(values.iter_mut()) {
            let (x, y, z) = (p[0] * k + phase, p[1] * k, p[2] * k);
            let g = x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos();
            let shell = g.abs() - thickness;
            let ball = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0;
            let w = 0.05;
            *v = 0.5 * (shell + ball + ((shell - ball) * (shell - ball) + w * w).sqrt());
        }
    }
}

/// A gyroid shell clipped to a ball, extracted as a level set on an n³ grid
/// (the home plate's field, at a browser-sized grid). `thickness` breathes
/// the shell; `phase` shifts the gyroid.
#[wasm_bindgen(js_name = gyroidLevelSet)]
pub fn gyroid_level_set(n: u32, thickness: f64, phase: f64) -> Result<JsValue, JsValue> {
    let level = mesh_level_set_batched(
        gyroid_grid(n)?,
        LevelSetOptions::default(),
        gyroid_samples(thickness, phase),
    )
    .map_err(err)?;
    mesh_object(&level.mesh)
}

/// Two prepared colliders for the collision plate.
#[wasm_bindgen(js_name = SiteCollider)]
pub struct WasmSiteCollider {
    a: MeshCollider,
    b: MeshCollider,
}

#[wasm_bindgen(js_class = SiteCollider)]
impl WasmSiteCollider {
    #[wasm_bindgen(constructor)]
    pub fn new(a_positions: Vec<f32>, a_indices: Vec<u32>, b_positions: Vec<f32>, b_indices: Vec<u32>) -> Result<WasmSiteCollider, JsValue> {
        let a = mesh_from_flat_buffers(a_positions, a_indices, "collider A")?;
        let b = mesh_from_flat_buffers(b_positions, b_indices, "collider B")?;
        Ok(Self { a: MeshCollider::new(&a), b: MeshCollider::new(&b) })
    }

    /// Every colliding triangle pair with B at the column-major pose
    /// `b_transform` (A at rest): triangle of A, triangle of B, per pair.
    pub fn pairs(&self, b_transform: Vec<f32>) -> Result<Uint32Array, JsValue> {
        let columns: [f32; 16] = b_transform.try_into().map_err(|_| js_error("pose must have 16 floats"))?;
        let a = self.a.instance(Mat4::IDENTITY).map_err(err)?;
        let b = self.b.instance(Mat4::from_cols_array(&columns)).map_err(err)?;
        let pairs = a.colliding_pairs(b, CollisionOptions::default());
        let flat: Vec<u32> = pairs.iter().flat_map(|p| [p.triangle_a, p.triangle_b]).collect();
        Ok(Uint32Array::from(flat.as_slice()))
    }
}

/// The robust surface Boolean on the CPU, for browsers without WebGPU (and
/// for the CPU lane everywhere): a part, and a sphere tool of a chosen
/// tessellation that the page moves. One engine; the part's acceleration data
/// is built on the first call and reused.
#[wasm_bindgen(js_name = SiteBoolean)]
pub struct WasmSiteBoolean {
    engine: Engine,
    part: Mesh,
    tool: Mesh,
}

#[wasm_bindgen(js_class = SiteBoolean)]
impl WasmSiteBoolean {
    /// `positions`/`indices`: the part, used as given (the page's model space).
    /// The tool is a UV sphere of `radius` with `segments` x `rings`.
    #[wasm_bindgen(constructor)]
    pub fn new(positions: Vec<f32>, indices: Vec<u32>, radius: f32, segments: u32, rings: u32) -> Result<WasmSiteBoolean, JsValue> {
        let part = mesh_from_flat_buffers(positions, indices, "part")?;
        let tool = uv_sphere(radius, segments.max(8), rings.max(4)).map_err(err)?;
        Ok(WasmSiteBoolean { engine: Engine::default(), part, tool })
    }

    /// A new tool tessellation (the page lowers it when frames run long).
    #[wasm_bindgen(js_name = setTool)]
    pub fn set_tool(&mut self, radius: f32, segments: u32, rings: u32) -> Result<(), JsValue> {
        self.tool = uv_sphere(radius, segments.max(8), rings.max(4)).map_err(err)?;
        Ok(())
    }

    /// Any closed mesh as the tool, centred on the tool's origin, in the
    /// part's space.
    #[wasm_bindgen(js_name = setToolMesh)]
    pub fn set_tool_mesh(&mut self, positions: Vec<f32>, indices: Vec<u32>) -> Result<(), JsValue> {
        self.tool = mesh_from_flat_buffers(positions, indices, "tool")?;
        Ok(())
    }

    /// `Engine::boolean_instances` (robust surface Boolean, CPU) of the part and
    /// the tool translated to (x, y, z). Returns `{ positions, indices, tool }`;
    /// `tool` holds 1 for every output triangle that comes from the tool.
    pub fn compute(&self, operation: &str, x: f32, y: f32, z: f32) -> Result<JsValue, JsValue> {
        self.placed(operation, Mat4::from_translation(Vec3::new(x, y, z)))
    }

    /// The same with the tool placed by a column-major 4x4 matrix. What was
    /// prepared for the part and the tool is used again wherever the tool is.
    #[wasm_bindgen(js_name = computeAt)]
    pub fn compute_at(&self, operation: &str, matrix: &[f32]) -> Result<JsValue, JsValue> {
        let matrix: &[f32; 16] = matrix.try_into().map_err(|_| JsValue::from_str("a matrix has 16 numbers"))?;
        self.placed(operation, Mat4::from_cols_array(matrix))
    }

    fn placed(&self, operation: &str, tool: Mat4) -> Result<JsValue, JsValue> {
        let operation = parse_operation(operation)?;
        let result = self
            .engine
            .boolean_instances(
                MeshInstance::new(&self.part),
                MeshInstance::with_transform(&self.tool, tool),
                BooleanRequest {
                    algorithm: BooleanAlgorithm::Surface,
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .map_err(err)?;
        let object = mesh_object(&result.mesh)?;
        let mut from_tool = vec![0u8; result.mesh.triangle_count()];
        if let Some(provenance) = result.triangle_provenance.as_deref().filter(|p| p.len() == from_tool.len()) {
            for (flag, source) in from_tool.iter_mut().zip(provenance) {
                *flag = u8::from(source.operand == BooleanOperand::B);
            }
        }
        Reflect::set(&object, &"tool".into(), &Uint8Array::from(from_tool.as_slice()))?;
        Ok(object)
    }
}

pub(crate) fn set(object: &Object, key: &str, value: &JsValue) -> Result<(), JsValue> {
    Reflect::set(object, &key.into(), value).map(|_| ())
}

/// `diagnose_mesh_repair` with self-intersection diagnosis and default
/// limits: boundary edges and loops, non-manifold edges, the duplicate
/// triangles and the contact pairs (two triangle ids each).
#[wasm_bindgen(js_name = repairDiagnose)]
pub fn repair_diagnose(positions: Vec<f32>, indices: Vec<u32>) -> Result<JsValue, JsValue> {
    use crater::repair::{RepairResourceLimits, SelfIntersectionPolicy, diagnose_mesh_repair};
    let mesh = mesh_from_flat_buffers(positions, indices, "repair input")?;
    let d = diagnose_mesh_repair(&mesh, SelfIntersectionPolicy::Diagnose, RepairResourceLimits::default()).map_err(err)?;
    repair_diagnosis_object(&d)
}

fn repair_diagnosis_object(d: &crater::repair::MeshRepairDiagnostics) -> Result<JsValue, JsValue> {
    let duplicates: Vec<u32> = d.duplicate_facets.iter().map(|f| f.duplicate_triangle).collect();
    let contacts: Vec<u32> = d.self_intersections.contacts.iter().flat_map(|c| [c.triangle_a, c.triangle_b]).collect();
    let object = Object::new();
    set(&object, "boundaryEdges", &(d.topology.boundary_edges as u32).into())?;
    set(&object, "boundaryLoops", &(d.boundary_loops as u32).into())?;
    set(&object, "nonManifoldEdges", &(d.topology.non_manifold_edges as u32).into())?;
    set(&object, "duplicates", &Uint32Array::from(duplicates.as_slice()))?;
    set(&object, "contacts", &Uint32Array::from(contacts.as_slice()))?;
    Ok(object.into())
}

/// `repair_mesh` with the screen's options: certified duplicate removal,
/// exact stitching of coincident loops and planar ear-clipping hole fill.
/// The repaired mesh plus the counts of each action.
#[wasm_bindgen(js_name = repairMesh)]
pub fn repair_mesh_flat(positions: Vec<f32>, indices: Vec<u32>) -> Result<JsValue, JsValue> {
    let mesh = mesh_from_flat_buffers(positions, indices, "repair input")?;
    let result = crater::repair::repair_mesh(&mesh, repair_preview_options()).map_err(err)?;
    repair_object(&result)
}

fn repair_preview_options() -> crater::repair::MeshRepairOptions {
    use crater::repair::{
        BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillPolicy, HoleMaterialPolicy, MeshRepairOptions,
        SelfIntersectionPolicy, UnfillableHolePolicy,
    };
    MeshRepairOptions {
        boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
        hole_fill: HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole: 64,
            material: HoleMaterialPolicy::MajorityBoundary,
            unfillable: UnfillableHolePolicy::Preserve,
        },
        self_intersections: SelfIntersectionPolicy::Disabled,
        duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
        ..MeshRepairOptions::default()
    }
}

fn repair_object(result: &crater::repair::MeshRepairResult) -> Result<JsValue, JsValue> {
    let object: Object = mesh_object(&result.mesh)?.into();
    let filled = result
        .report
        .hole_fills
        .iter()
        .filter(|h| matches!(h.outcome, crater::repair::HoleFillOutcome::Filled { .. }))
        .count();
    set(&object, "holesFilled", &(filled as u32).into())?;
    set(&object, "stitches", &(result.report.boundary_stitches.len() as u32).into())?;
    set(&object, "duplicatesRemoved", &(result.report.removed_duplicate_facets.len() as u32).into())?;
    Ok(object.into())
}

/// `voxel_downsample` (centroid representatives, grid at the origin): the
/// output points, then per source sample its output index.
#[wasm_bindgen(js_name = siteVoxels)]
pub fn voxel_downsample_flat(points: Vec<f32>, voxel_size: f64) -> Result<JsValue, JsValue> {
    use crater::pointcloud_filters::{VoxelDownsampleOptions, voxel_downsample};
    let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    let result = voxel_downsample(&source, VoxelDownsampleOptions::new(voxel_size)).map_err(err)?;
    let out: Vec<f32> = result.points.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let object = Object::new();
    set(&object, "points", &Float32Array::from(out.as_slice()))?;
    set(&object, "sourceToOutput", &Uint32Array::from(result.source_to_output.as_slice()))?;
    Ok(object.into())
}

#[wasm_bindgen(js_name = siteDuplicates)]
pub fn duplicates_flat(points: Vec<f32>) -> Result<JsValue, JsValue> {
    use crater::pointcloud_filters::{DuplicateConsolidationOptions, consolidate_exact_duplicates};
    let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    let result = consolidate_exact_duplicates(&source, None, DuplicateConsolidationOptions::default()).map_err(err)?;
    let object = Object::new();
    set(&object, "unique", &(result.points.len() as u32).into())?;
    set(&object, "sourceToOutput", &Uint32Array::from(result.source_to_output.as_slice()))?;
    Ok(object.into())
}

/// `classify_radius_outliers` (radius, minimum neighbours): the outlier
/// sample indices.
#[wasm_bindgen(js_name = radiusOutliers)]
pub fn radius_outliers(points: Vec<f32>, radius: f64, minimum_neighbors: u32) -> Result<Uint32Array, JsValue> {
    use crater::pointcloud_filters::{RadiusOutlierOptions, classify_radius_outliers};
    let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    let cloud = PointCloud::new(source).map_err(err)?;
    let result = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(radius, minimum_neighbors as usize)).map_err(err)?;
    Ok(Uint32Array::from(result.outlier_indices.as_slice()))
}

/// `classify_statistical_outliers` (k neighbours, standard deviations):
/// the outlier sample indices.
#[wasm_bindgen(js_name = statisticalOutliers)]
pub fn statistical_outliers(points: Vec<f32>, k: u32, deviations: f64) -> Result<Uint32Array, JsValue> {
    use crater::pointcloud_filters::{StatisticalOutlierOptions, classify_statistical_outliers};
    let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    let cloud = PointCloud::new(source).map_err(err)?;
    let result = classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(k as usize, deviations)).map_err(err)?;
    Ok(Uint32Array::from(result.outlier_indices.as_slice()))
}

/// `convex_hull_3d` of a point set: the hull mesh.
#[wasm_bindgen(js_name = siteHull)]
pub fn site_hull(points: Vec<f32>) -> Result<JsValue, JsValue> {
    use crater::convex::{ConvexHullOptions, convex_hull_3d};
    let hull = convex_hull_3d(&self::points(&points), ConvexHullOptions::default()).map_err(err)?;
    match &hull.geometry {
        ConvexHull3dGeometry::Solid(mesh) | ConvexHull3dGeometry::Planar(mesh) => mesh_object(mesh),
        _ => Err(js_error("the hull is degenerate")),
    }
}

// ---------------------------------------------------------------------------
// Fidelity, plane splitting, similarity registration, Euclidean
// neighbourhoods, oriented bounds and harmonic deformation.

/// `{ positions, indices }` of one side of a split, or null when it is empty.
fn side_object(side: &SplitMeshSide) -> Result<JsValue, JsValue> {
    side.mesh.as_ref().map_or(Ok(JsValue::NULL), mesh_object)
}

/// A `PlaneSplit` for the page: `{ negative, positive, contour, capped }`,
/// each side a mesh (or null), the contour as segment endpoints.
pub(crate) fn split_object(split: &PlaneSplit) -> Result<JsValue, JsValue> {
    let object = Object::new();
    set(&object, "negative", &side_object(&split.negative)?)?;
    set(&object, "positive", &side_object(&split.positive)?)?;
    set(&object, "contour", &crate::slicing::segment_endpoints(&split.contour))?;
    set(&object, "capped", &split.capped.into())?;
    Ok(object.into())
}

/// A final pose for the page: its 16 column-major floats, then the
/// iterations that ran and the final uniform scale.
pub(crate) fn similarity_reply(transform: Mat4, iterations: usize, scale: f64) -> Float32Array {
    let mut out = transform.to_cols_array().to_vec();
    out.push(iterations as f32);
    out.push(scale as f32);
    Float32Array::from(out.as_slice())
}

/// The options of the similarity preview: defaults, from `initial`, at most
/// `iterations` iterations, without per-sample provenance.
pub(crate) fn similarity_options(initial: Vec<f32>, iterations: u32) -> Result<SimilarityIcpOptions, JsValue> {
    let columns: [f32; 16] = initial.try_into().map_err(|_| js_error("initial pose must have 16 floats"))?;
    Ok(SimilarityIcpOptions {
        initial_transform: Mat4::from_cols_array(&columns),
        maximum_iterations: iterations.max(1) as usize,
        capture_correspondence_provenance: false,
        ..SimilarityIcpOptions::default()
    })
}

/// Packed rows for the page: `{ offsets, neighbours }`, row `v` being
/// `neighbours[offsets[v]..offsets[v + 1]]`.
pub(crate) fn rows_object(offsets: &[usize], vertices: &[u32]) -> Result<JsValue, JsValue> {
    let offsets: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();
    let object = Object::new();
    set(&object, "offsets", &Uint32Array::from(offsets.as_slice()))?;
    set(&object, "neighbours", &Uint32Array::from(vertices))?;
    Ok(object.into())
}

/// Handles from flat buffers: one vertex and one xyz target each.
pub(crate) fn deformation_handles(vertices: &[u32], targets: &[f32]) -> Result<Vec<DeformationHandle>, JsValue> {
    if targets.len() != vertices.len() * 3 {
        return Err(js_error("handle targets must hold xyz per handle vertex"));
    }
    Ok(vertices
        .iter()
        .zip(targets.chunks_exact(3))
        .map(|(&vertex, t)| DeformationHandle { vertex, target: [t[0], t[1], t[2]] })
        .collect())
}

/// A deformation result for the page: `{ positions, iterations, converged }`.
pub(crate) fn deformation_object(result: &MeshDeformationResult) -> Result<JsValue, JsValue> {
    let positions: Vec<f32> = result.mesh.vertices().iter().flatten().copied().collect();
    let object = Object::new();
    set(&object, "positions", &Float32Array::from(positions.as_slice()))?;
    set(&object, "iterations", &result.report.completed_iterations.into())?;
    set(&object, "converged", &result.report.converged.into())?;
    Ok(object.into())
}

impl WasmSiteMesh {
    fn proximity_instances(&mut self, pose: &[f32]) -> Result<(ProximityInstance<'_>, ProximityInstance<'_>), JsValue> {
        let columns: [f32; 16] = pose.try_into().map_err(|_| err("expected a 4x4 pose"))?;
        if self.proximity.is_none() {
            self.proximity = Some(PreparedProximityMesh::new(&self.mesh).map_err(err)?);
        }
        let prepared = self.proximity.as_ref().unwrap();
        let a = prepared.instance(Mat4::IDENTITY).map_err(err)?;
        let b = prepared.instance(Mat4::from_cols_array(&columns)).map_err(err)?;
        Ok((a, b))
    }
}

fn set_proximity_witnesses(out: &Object, metric: &MeshProximity) -> Result<(), JsValue> {
    let mut endpoints = [0.0; 6];
    endpoints[..3].copy_from_slice(&metric.witness_a.position);
    endpoints[3..].copy_from_slice(&metric.witness_b.position);
    set(out, "gap", &metric.distance.into())?;
    set(out, "within", &metric.has_surface_contact().into())?;
    set(out, "witnesses", &Float64Array::from(endpoints.as_slice()).into())
}

#[wasm_bindgen(js_class = SiteMesh)]
impl WasmSiteMesh {
    /// A prepared mesh and a posed copy. Keep the metric separate from the
    /// contact decision and from the signed distance (zero within tolerance).
    #[wasm_bindgen(js_name = proximityToInstance)]
    pub fn proximity_to_instance(&mut self, pose: &[f32], tolerance: f64, signed: bool) -> Result<JsValue, JsValue> {
        let (a, b) = self.proximity_instances(pose)?;
        let options = ProximityOptions { contact_tolerance: tolerance, ..Default::default() };
        let out = Object::new();
        let metric = if signed {
            match a.signed_separation(b, options).map_err(err)? {
                SignedSeparation::Determinate { signed_distance, relation, unsigned } => {
                    let label = match relation {
                        SignedSolidRelation::ExteriorSeparated => "exterior",
                        SignedSolidRelation::SurfaceContact => "contact",
                        SignedSolidRelation::NestedOrSolidOverlap => "nested or overlapping",
                    };
                    set(&out, "solid", &label.into())?;
                    set(&out, "signedDistance", &signed_distance.into())?;
                    unsigned
                }
                SignedSeparation::Indeterminate { unsigned, .. } => {
                    set(&out, "solid", &"indeterminate".into())?;
                    unsigned
                }
            }
        } else {
            a.minimum_distance(b, options).map_err(err)?
        };
        set_proximity_witnesses(&out, &metric)?;
        Ok(out.into())
    }

    /// Closest source faces, positions and barycentric coordinates from the
    /// correctly rounded unsigned query, with the gap and its independent square.
    #[wasm_bindgen(js_name = exactMinimumToInstance)]
    pub fn exact_minimum_to_instance(&mut self, pose: &[f32], tolerance: f64) -> Result<JsValue, JsValue> {
        let (a, b) = self.proximity_instances(pose)?;
        let options = ProximityOptions { contact_tolerance: tolerance, ..Default::default() };
        let metric = a.minimum_distance_exact(b, options).map_err(err)?;
        let out = Object::new();
        set_proximity_witnesses(&out, &metric)?;
        set(&out, "squaredGap", &metric.squared_distance.into())?;
        let ids = [metric.witness_a.triangle, metric.witness_b.triangle];
        set(&out, "triangles", &Uint32Array::from(ids.as_slice()).into())?;
        let mut barycentric = [0.0; 6];
        barycentric[..3].copy_from_slice(&metric.witness_a.barycentric);
        barycentric[3..].copy_from_slice(&metric.witness_b.barycentric);
        set(&out, "barycentric", &Float64Array::from(barycentric.as_slice()).into())?;
        Ok(out.into())
    }

    /// `sampled_directed_surface_fidelity` from a source mesh onto this mesh
    /// (the target, prepared on the first call), with `subdivisions`² samples
    /// per source triangle: `{ mean, rms, hausdorff, upperBound, samples }`,
    /// the layout of `GpuFidelity.run()`.
    pub fn fidelity(&mut self, source_positions: Vec<f32>, source_indices: Vec<u32>, subdivisions: u32) -> Result<JsValue, JsValue> {
        if self.proximity.is_none() {
            self.proximity = Some(PreparedProximityMesh::new(&self.mesh).map_err(err)?);
        }
        let source = mesh_from_flat_buffers(source_positions, source_indices, "fidelity source")?;
        let source = PreparedProximityMesh::new(&source).map_err(err)?;
        let target = self.proximity.as_ref().unwrap();
        let options = SurfaceFidelityOptions { subdivisions_per_edge: subdivisions.max(1), ..SurfaceFidelityOptions::default() };
        let f = source
            .instance(Mat4::IDENTITY)
            .map_err(err)?
            .directed_fidelity_to(target.instance(Mat4::IDENTITY).map_err(err)?, options)
            .map_err(err)?;
        let object = Object::new();
        set(&object, "mean", &f.sampled_chamfer_mean_distance.into())?;
        set(&object, "rms", &f.sampled_chamfer_root_mean_square_distance.into())?;
        set(&object, "hausdorff", &f.hausdorff.sampled_lower_bound.into())?;
        set(&object, "upperBound", &f.hausdorff.covering_upper_bound.into())?;
        set(&object, "samples", &(f.sample_count as f64).into())?;
        Ok(object.into())
    }

    /// `split_mesh_by_plane` by the plane through (px, py, pz) with normal
    /// (nx, ny, nz), capped on request: `{ negative, positive, contour,
    /// capped }` (see `split_object`).
    #[wasm_bindgen(js_name = splitByPlane)]
    #[allow(clippy::too_many_arguments)]
    pub fn split_by_plane(&self, px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64, cap: bool) -> Result<JsValue, JsValue> {
        let plane = crate::slicing::plane([px, py, pz], [nx, ny, nz])?;
        let options = PlaneSplitOptions { cap, ..PlaneSplitOptions::default() };
        split_object(&split_mesh_by_plane(&self.mesh, plane, options).map_err(err)?)
    }

    /// Similarity ICP (`register_points_similarity_to_prepared_surface`, the
    /// loop of `register_points_similarity_to_surface`) of `points` onto this
    /// mesh from the column-major `initial` pose, at most `iterations`
    /// iterations; the certified surface is prepared on the first call.
    /// Returns the 16 floats of the final pose, then the iterations it ran
    /// and the final uniform scale.
    #[wasm_bindgen(js_name = similarityIcp)]
    pub fn similarity_icp(&mut self, points: Vec<f32>, initial: Vec<f32>, iterations: u32) -> Result<Float32Array, JsValue> {
        if self.plane.is_none() {
            self.plane = Some(PreparedRegistrationSurface::new(&self.mesh).map_err(err)?);
        }
        let source: Vec<Vec3> = points.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let options = similarity_options(initial, iterations)?;
        let fit = register_points_similarity_to_prepared_surface(&source, self.plane.as_ref().unwrap(), options).map_err(err)?;
        Ok(similarity_reply(fit.transform, fit.report.iterations.len(), fit.report.final_scale))
    }

    /// `VertexNeighborhoodIndex::all_euclidean_neighborhoods` at `radius`
    /// (the index is built on the first call): `{ offsets, neighbours }`, the
    /// sorted neighbour ids of every vertex as packed rows.
    #[wasm_bindgen(js_name = euclideanNeighbours)]
    pub fn euclidean_neighbours(&mut self, radius: f64) -> Result<JsValue, JsValue> {
        let limits = NeighborhoodLimits::default();
        if self.neighbours.is_none() {
            self.neighbours = Some(VertexNeighborhoodIndex::new(&self.mesh, limits).map_err(err)?);
        }
        let balls = self
            .neighbours
            .as_ref()
            .unwrap()
            .all_euclidean_neighborhoods(radius, NeighborhoodOptions::default(), limits)
            .map_err(err)?;
        rows_object(balls.packed_offsets(), balls.packed_neighbor_vertices())
    }

    /// Fit a box to the supplied vertices. Method 1 uses the geometry-only
    /// PCA fit. Methods 0 and 2 use the prepared axis-aligned or hull-frame fit.
    #[wasm_bindgen(js_name = orientedBounds)]
    pub fn oriented_bounds(&self, positions: Vec<f32>, method: u32) -> Result<JsValue, JsValue> {
        let positions = points(&positions);
        let (center, axes, half_extents, volume) = match method {
            1 => {
                let b = pca_box_geometry(&positions).map_err(err)?;
                let volume: f64 = b.half_extents.iter().map(|h| 2.0 * h).product();
                (b.center, b.axes, b.half_extents, volume)
            }
            0 | 2 => {
                let method = if method == 0 {
                    BoundsMethod::AxisAligned
                } else {
                    BoundsMethod::HullFacetFrames(FacetFrameOptions::default())
                };
                let prepared = PreparedOrientedBounds::from_points(&positions).map_err(err)?;
                let b = prepared.bounds(method).map_err(err)?;
                (b.center, b.axes, b.half_extents, b.volume)
            }
            _ => return Err(js_error("method must be 0 (axis-aligned), 1 (principal axes) or 2 (hull facet frames)")),
        };
        let axes: Vec<f64> = axes.iter().flatten().copied().collect();
        let object = Object::new();
        set(&object, "center", &Float64Array::from(center.as_slice()))?;
        set(&object, "axes", &Float64Array::from(axes.as_slice()))?;
        set(&object, "halfExtents", &Float64Array::from(half_extents.as_slice()))?;
        set(&object, "volume", &volume.into())?;
        Ok(object.into())
    }

    /// `PreparedMeshDeformation::deform` (default options; the edge graph is
    /// built on the first call) with one handle per entry of `handles`, its
    /// xyz target in `targets`, every other vertex free: `{ positions,
    /// iterations, converged }`.
    pub fn deform(&mut self, handles: Vec<u32>, targets: Vec<f32>) -> Result<JsValue, JsValue> {
        if self.deformation.is_none() {
            self.deformation = Some(PreparedMeshDeformation::new(&self.mesh, MeshDeformationOptions::default()).map_err(err)?);
        }
        let handles = deformation_handles(&handles, &targets)?;
        let constraints = DeformationConstraints { handles: &handles, free_vertices: None };
        deformation_object(&self.deformation.as_ref().unwrap().deform(constraints).map_err(err)?)
    }
}

// ---------------------------------------------------------------------------
// Construction: one function per generator the preview sweeps. Only
// positions and triangles are returned, so normals and texture coordinates
// are not generated.

const PLAIN: GeneratorAttributes = GeneratorAttributes { normals: false, tex_coords_0: false, material: None };

fn caps(both: bool) -> CapMode {
    if both { CapMode::Both } else { CapMode::None }
}

fn pairs(flat: &[f32]) -> Vec<[f32; 2]> {
    flat.chunks_exact(2).map(|p| [p[0], p[1]]).collect()
}

/// Indexed latitude rings of a UV sphere.
#[wasm_bindgen(js_name = generateUvSphere)]
pub fn generate_uv_sphere(radius: f32, segments: u32, rings: u32) -> Result<JsValue, JsValue> {
    mesh_object(&uv_sphere(radius, segments, rings).map_err(err)?)
}

/// `generators::cylinder`.
#[wasm_bindgen(js_name = generateCylinder)]
pub fn generate_cylinder(radius: f32, height: f32, radial_segments: u32, height_segments: u32, capped: bool) -> Result<JsValue, JsValue> {
    let options = CylinderOptions { radius, height, radial_segments, height_segments, caps: caps(capped), attributes: PLAIN };
    mesh_object(&generators::cylinder(options).map_err(err)?)
}

/// `generators::plane` in the XZ plane, with +Y winding.
#[wasm_bindgen(js_name = generatePlane)]
pub fn generate_plane(width: f32, depth: f32, x_segments: u32, z_segments: u32) -> Result<JsValue, JsValue> {
    let options = PlaneOptions { width, depth, x_segments, z_segments, attributes: PLAIN };
    mesh_object(&generators::plane(options).map_err(err)?)
}

/// `generators::cone`: a cone, or a frustum when `top_radius` is positive.
#[wasm_bindgen(js_name = generateCone)]
pub fn generate_cone(bottom_radius: f32, top_radius: f32, height: f32, radial_segments: u32, height_segments: u32, capped: bool) -> Result<JsValue, JsValue> {
    let options = ConeOptions { bottom_radius, top_radius, height, radial_segments, height_segments, caps: caps(capped), attributes: PLAIN };
    mesh_object(&generators::cone(options).map_err(err)?)
}

/// `generators::capsule`.
#[wasm_bindgen(js_name = generateCapsule)]
pub fn generate_capsule(radius: f32, cylinder_height: f32, radial_segments: u32, hemisphere_segments: u32) -> Result<JsValue, JsValue> {
    let options = CapsuleOptions { radius, cylinder_height, radial_segments, hemisphere_segments, attributes: PLAIN, ..CapsuleOptions::default() };
    mesh_object(&generators::capsule(options).map_err(err)?)
}

/// `generators::torus`.
#[wasm_bindgen(js_name = generateTorus)]
pub fn generate_torus(major_radius: f32, minor_radius: f32, major_segments: u32, minor_segments: u32) -> Result<JsValue, JsValue> {
    let options = TorusOptions { major_radius, minor_radius, major_segments, minor_segments, attributes: PLAIN };
    mesh_object(&generators::torus(options).map_err(err)?)
}

/// `generators::tube_along_polyline` along `path` (xyz per point). A closed
/// path has no ends, so `capped` applies to an open path only.
#[wasm_bindgen(js_name = generateTube)]
pub fn generate_tube(path: Vec<f32>, radius: f32, radial_segments: u32, closed_path: bool, capped: bool) -> Result<JsValue, JsValue> {
    let options = TubeOptions { radius, radial_segments, closed_path, caps: caps(capped && !closed_path), attributes: PLAIN };
    mesh_object(&generators::tube_along_polyline(&points(&path), options).map_err(err)?)
}

/// `generators::extrude_polygon` of a simple polygon (xz per point) by
/// `depth` along y.
#[wasm_bindgen(js_name = generateExtrusion)]
pub fn generate_extrusion(polygon: Vec<f32>, depth: f32, capped: bool) -> Result<JsValue, JsValue> {
    let options = ExtrudeOptions { depth, caps: caps(capped), attributes: PLAIN };
    mesh_object(&generators::extrude_polygon(&pairs(&polygon), options).map_err(err)?)
}

/// `generators::revolve_profile` of a profile (radius, y per point) around
/// the y axis.
#[wasm_bindgen(js_name = generateRevolution)]
pub fn generate_revolution(profile: Vec<f32>, radial_segments: u32, capped: bool) -> Result<JsValue, JsValue> {
    let options = RevolveOptions { radial_segments, caps: caps(capped), attributes: PLAIN };
    mesh_object(&generators::revolve_profile(&pairs(&profile), options).map_err(err)?)
}

// ---------------------------------------------------------------------------
// Interchange: export to bytes and import them again.

fn file_format(name: &str) -> Result<MeshFileFormat, JsValue> {
    Ok(match name {
        "obj" => MeshFileFormat::Obj,
        "ply-ascii" => MeshFileFormat::PlyAscii,
        "ply-binary" => MeshFileFormat::PlyBinaryLittleEndian,
        "ply-binary-be" => MeshFileFormat::PlyBinaryBigEndian,
        "stl-ascii" => MeshFileFormat::StlAscii,
        "stl-binary" => MeshFileFormat::StlBinary,
        "native" => MeshFileFormat::CraterBinary,
        _ => return Err(js_error("format must be obj, ply-ascii, ply-binary, ply-binary-be, stl-ascii, stl-binary or native")),
    })
}

fn format_name(format: MeshFileFormat) -> &'static str {
    match format {
        MeshFileFormat::Obj => "obj",
        MeshFileFormat::PlyAscii => "ply-ascii",
        MeshFileFormat::PlyBinaryLittleEndian => "ply-binary",
        MeshFileFormat::PlyBinaryBigEndian => "ply-binary-be",
        MeshFileFormat::StlAscii => "stl-ascii",
        MeshFileFormat::StlBinary => "stl-binary",
        MeshFileFormat::CraterBinary => "native",
    }
}

/// Files a visitor opens on purpose, in a worker of their own: room for an STL
/// of about five million triangles. The library's defaults for WebAssembly are
/// smaller, because it cannot know where a file comes from.
fn file_limits() -> MeshIoLimits {
    MeshIoLimits {
        max_input_bytes: 256 * 1024 * 1024,
        max_output_bytes: 512 * 1024 * 1024,
        max_working_bytes: 1024 * 1024 * 1024,
        max_vertices: 16_000_000,
        max_triangles: 5_500_000,
        ..MeshIoLimits::default()
    }
}

/// `mesh_io::export_mesh` of an indexed mesh in `format` (see
/// `file_format`): the file's bytes.
#[wasm_bindgen(js_name = exportMesh)]
pub fn export_mesh_bytes(positions: Vec<f32>, indices: Vec<u32>, format: &str) -> Result<Uint8Array, JsValue> {
    let mesh = mesh_from_flat_buffers(positions, indices, "export mesh")?;
    let export = export_mesh(&mesh, file_format(format)?, MeshExportOptions { limits: file_limits() }).map_err(err)?;
    Ok(Uint8Array::from(export.bytes.as_slice()))
}

/// `mesh_io::import_mesh` of a file's bytes, the format detected: the mesh, with `format`, `sourcePositions`, `sourceFaces`,
/// `boundaryEdges` and `warnings` from the import report.
#[wasm_bindgen(js_name = importMesh)]
pub fn import_mesh_bytes(bytes: Vec<u8>) -> Result<JsValue, JsValue> {
    let import = import_mesh(&bytes, None, MeshImportOptions { limits: file_limits(), ..Default::default() }).map_err(err)?;
    let object: Object = mesh_object(&import.mesh)?.into();
    set(&object, "format", &format_name(import.report.format).into())?;
    set(&object, "sourcePositions", &(import.report.source_positions as f64).into())?;
    set(&object, "sourceFaces", &(import.report.source_faces as f64).into())?;
    set(&object, "boundaryEdges", &(import.report.topology.boundary_edges as f64).into())?;
    set(&object, "warnings", &(import.report.warnings.len() as f64).into())?;
    Ok(object.into())
}

// ---------------------------------------------------------------------------
// Reconstruction.

/// Fit a surface to oriented XYZ samples and return the mesh and its audited boundary count.
#[wasm_bindgen(js_name = reconstructOrientedPoints)]
pub fn reconstruct_oriented_points(positions: Vec<f32>, normals: Vec<f32>, grid_size: u32) -> Result<JsValue, JsValue> {
    if positions.len() != normals.len() || positions.len() % 3 != 0 {
        return Err(js_error("expected one XYZ normal per XYZ position"));
    }
    let samples: Vec<_> = positions.chunks_exact(3).zip(normals.chunks_exact(3))
        .map(|(p, n)| OrientedPoint::new(Vec3::from_slice(p), Vec3::from_slice(n)))
        .collect();
    let options = PointCloudReconstructionOptions { resolution: [grid_size; 3], ..Default::default() };
    let result = reconstruct_oriented_point_cloud(&samples, options).map_err(err)?;
    let object: Object = mesh_object(&result.mesh)?.into();
    set(&object, "samples", &(result.report.input_sample_count as f64).into())?;
    set(&object, "gridSamples", &(result.report.grid_samples as f64).into())?;
    set(&object, "boundaryEdges", &(result.topology.boundary_edges as f64).into())?;
    Ok(object.into())
}

// Triangulation.

/// Triangulate independent f64 face rings in the preview's XY plane. Each
/// input corner owns one position; the output uses those original indices.
#[wasm_bindgen(js_name = triangulateNgonSoup)]
pub fn triangulate_ngon_soup(vertices: Vec<f64>, face_sizes: Vec<u32>) -> Result<Uint32Array, JsValue> {
    use crater::geometry64::{Geometry64Limits, PolygonSoup64};

    if !vertices.len().is_multiple_of(2) {
        return Err(js_error("expected xy pairs"));
    }
    let limits = Geometry64Limits::default();
    let count = vertices.len() / 2;
    if count > limits.max_vertices || face_sizes.len() > limits.max_faces {
        return Err(js_error("polygon soup exceeds preview limits"));
    }
    let mut offsets = Vec::with_capacity(face_sizes.len() + 1);
    offsets.push(0_u32);
    let mut end = 0_u32;
    for size in face_sizes {
        end = end.checked_add(size).filter(|&n| n as usize <= count)
            .ok_or_else(|| js_error("face sizes exceed the vertex count"))?;
        offsets.push(end);
    }
    if end as usize != count {
        return Err(js_error("face sizes must cover every vertex"));
    }
    let xyz = vertices.chunks_exact(2).map(|p| [p[0], p[1], 0.0]).collect();
    let soup = PolygonSoup64::new(xyz, offsets, (0..end).collect(), Default::default(), None, limits)
        .map_err(err)?;
    let result = soup.triangulate(Default::default()).map_err(err)?;
    let indices: Vec<u32> = result.mesh.triangles().iter().flatten().copied().collect();
    Ok(Uint32Array::from(indices.as_slice()))
}

#[cfg(target_arch = "wasm32")]
mod gpu_planar;

/// Most Steiner points a refinement of the preview may add.
const PREVIEW_STEINER_LIMIT: usize = 20_000;

/// `triangulate_planar_polygon` of a polygon with holes: `vertices` are xy
/// pairs, `ring_sizes` the vertex count of each ring in order, the outer
/// ring first. With `refine`, `refine_planar_polygon_with_options` at
/// `min_angle_degrees` and, when positive, `max_triangle_area`. Returns
/// `{ vertices, triangles, added, minAngle }`: xy pairs in f64, the Steiner
/// points added and the smallest angle of the refined output (0 and NaN
/// without `refine`).
#[wasm_bindgen(js_name = triangulatePolygon)]
pub fn triangulate_polygon(vertices: Vec<f64>, ring_sizes: Vec<u32>, refine: bool, min_angle_degrees: f64, max_triangle_area: f64) -> Result<JsValue, JsValue> {
    let polygon = site_polygon(&vertices, &ring_sizes)?;
    let (points, triangles, added, min_angle) = if refine {
        let options = site_refinement(min_angle_degrees, max_triangle_area);
        let refined = refine_planar_polygon_with_options(&polygon, &options).map_err(err)?;
        let added = refined.quality.segment_steiner_vertices + refined.quality.interior_steiner_vertices;
        (refined.vertices, refined.triangles, added, refined.quality.actual_min_angle_degrees)
    } else {
        let cdt = triangulate_planar_polygon(&polygon).map_err(err)?;
        (cdt.vertices, cdt.triangles, 0, f64::NAN)
    };
    site_polygon_result(points, triangles, added, min_angle)
}

fn site_polygon(vertices: &[f64], ring_sizes: &[u32]) -> Result<PlanarPolygon, JsValue> {
    let count = vertices.len() / 2;
    let mut rings = Vec::with_capacity(ring_sizes.len());
    let mut next = 0u32;
    for &size in ring_sizes {
        let end = next.checked_add(size).filter(|&end| end as usize <= count).ok_or_else(|| js_error("ring sizes exceed the vertex count"))?;
        rings.push((next..end).collect::<Vec<u32>>());
        next = end;
    }
    if rings.is_empty() {
        return Err(js_error("a polygon needs an outer ring"));
    }
    let outer = rings.remove(0);
    Ok(PlanarPolygon { vertices: vertices.chunks_exact(2).map(|p| [p[0], p[1]]).collect(), outer, holes: rings, constraints: Vec::new() })
}

fn site_refinement(min_angle_degrees: f64, max_triangle_area: f64) -> PlanarRefinementOptions {
    PlanarRefinementOptions {
        min_angle_degrees,
        max_triangle_area: (max_triangle_area > 0.0).then_some(max_triangle_area),
        max_additional_vertices: PREVIEW_STEINER_LIMIT,
        ..PlanarRefinementOptions::default()
    }
}

fn site_polygon_result(points: Vec<[f64; 2]>, triangles: Vec<[u32; 3]>, added: usize, min_angle: f64) -> Result<JsValue, JsValue> {
    let flat: Vec<f64> = points.iter().flatten().copied().collect();
    let indices: Vec<u32> = triangles.iter().flatten().copied().collect();
    let object = Object::new();
    set(&object, "vertices", &Float64Array::from(flat.as_slice()))?;
    set(&object, "triangles", &Uint32Array::from(indices.as_slice()))?;
    set(&object, "added", &(added as f64).into())?;
    set(&object, "minAngle", &min_angle.into())?;
    Ok(object.into())
}

#[cfg(target_arch = "wasm32")]
mod gpu_topology;

#[cfg(target_arch = "wasm32")]
mod fitted_preview {
    use super::{err, mesh_from_flat_buffers, mesh_object};
    use crate::gpu_queries::WasmGpuQueryDevice;
    use crater::{SimplifyTarget, gpu_asset::GpuMeshAsset, gpu_simplify::GpuPreparedSurfaceSimplifier};
    use wasm_bindgen::prelude::*;

    fn unsupported(message: &str) -> JsValue {
        let error = js_sys::Error::new(message);
        error.set_name("Unsupported");
        error.into()
    }

    /// A fixed closed mesh with reusable GPU ownership and link checks for surface fitting.
    #[wasm_bindgen(js_name = SurfaceSimplifier)]
    pub struct WasmSurfaceSimplifier {
        asset: GpuMeshAsset,
        plan: GpuPreparedSurfaceSimplifier,
    }

    #[wasm_bindgen(js_class = GpuQueryDevice)]
    impl WasmGpuQueryDevice {
        /// Upload the indexed geometry and prepare its surface partition once.
        #[wasm_bindgen(js_name = prepareSurfaceSimplifier)]
        pub fn prepare_surface_simplifier(
            &self,
            positions: Vec<f32>,
            indices: Vec<u32>,
        ) -> Result<WasmSurfaceSimplifier, JsValue> {
            let mesh = mesh_from_flat_buffers(positions, indices, "site mesh")?;
            let topology = mesh.topology_report();
            if !topology.is_closed_manifold() || topology.unreferenced_vertices != 0 {
                return Err(unsupported("GPU surface fitting needs a closed mesh without unused vertices"));
            }
            let device = self.device();
            let asset = device.prepare_mesh(&mesh).map_err(err)?;
            let plan = device.prepare_surface_simplifier(&asset, &mesh).map_err(err)?;
            Ok(WasmSurfaceSimplifier { asset, plan })
        }
    }

    #[wasm_bindgen(js_class = SurfaceSimplifier)]
    impl WasmSurfaceSimplifier {
        /// True when this ratio requests a GPU link pass. Invalid ratios retain the library error.
        #[wasm_bindgen(js_name = supportsRatio)]
        pub fn supports_ratio(&self, ratio: f32) -> Result<bool, JsValue> {
            self.plan.uses_gpu_links(SimplifyTarget::TriangleRatio(ratio)).map_err(err)
        }

        /// Check links on the device and finish the same fit as SiteMesh.simplifySurface.
        pub async fn simplify(&mut self, ratio: f32) -> Result<JsValue, JsValue> {
            if !self.supports_ratio(ratio)? {
                return Err(unsupported("This surface fit does not use GPU link checks"));
            }
            let target = SimplifyTarget::TriangleRatio(ratio);
            let result = self.plan.simplify_async(&self.asset, target).await.map_err(err)?;
            mesh_object(&result.mesh)
        }

        /// Return a fenced, packed WebGPU mesh. The solver preserves its normal
        /// CPU safety checks and fallback. Assembly runs on every valid target.
        pub async fn run(&mut self, ratio: f32) -> Result<WasmSurfaceOutput, JsValue> {
            let target = SimplifyTarget::TriangleRatio(ratio);
            let (device, positions, indices) =
                self.plan.simplify_packed_async(&self.asset, target).await.map_err(err)?;
            Ok(WasmSurfaceOutput { device, positions, indices })
        }
    }

    /// The assembled surface remains available until this object is freed.
    #[wasm_bindgen(js_name = SurfaceOutput)]
    pub struct WasmSurfaceOutput {
        device: wgpu::Device,
        positions: wgpu::Buffer,
        indices: wgpu::Buffer,
    }

    #[wasm_bindgen(js_class = SurfaceOutput)]
    impl WasmSurfaceOutput {
        #[wasm_bindgen(getter, js_name = gpuDevice)]
        pub fn gpu_device(&self) -> Result<JsValue, JsValue> {
            self.device.as_webgpu().map(|d| d.clone().into())
                .ok_or_else(|| err("surface output requires WebGPU"))
        }

        #[wasm_bindgen(getter, js_name = positionBuffer)]
        pub fn position_buffer(&self) -> Result<JsValue, JsValue> {
            self.positions.as_webgpu().map(|b| b.clone().into())
                .ok_or_else(|| err("surface output requires WebGPU"))
        }

        #[wasm_bindgen(getter, js_name = indexBuffer)]
        pub fn index_buffer(&self) -> Result<JsValue, JsValue> {
            self.indices.as_webgpu().map(|b| b.clone().into())
                .ok_or_else(|| err("surface output requires WebGPU"))
        }

        #[wasm_bindgen(getter, js_name = vertexCount)]
        pub fn vertex_count(&self) -> u32 {
            (self.positions.size() / 12) as u32
        }

        #[wasm_bindgen(getter, js_name = triangleCount)]
        pub fn triangle_count(&self) -> u32 {
            (self.indices.size() / 12) as u32
        }
    }
}
