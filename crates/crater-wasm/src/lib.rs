use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[cfg(target_arch = "wasm32")]
use crater::GpuResidentSurfaceMesh;
use crater::offset::{
    AmbiguousOffsetNormalPolicy, BoundaryWallSeamPolicy, MeshOffsetOptions, OffsetEmbeddingStatus,
    OffsetIntersectionKind, OffsetIntersectionPolicy, OffsetOperation, OffsetTopologyHandling,
    OffsetTopologyPolicy, OffsetTriangleRole, OffsetVertexRole, ShellPlacement, offset_mesh,
};
use crater::pointcloud::{
    NormalEstimationOptions, NormalOrientation, NormalQuality, PointCloud, PointNeighbor,
};
use crater::pointcloud_filters::{
    PointCloudFilterLimits, PreparedRadiusOutlierQuery, RadiusOutlierClassification,
    RadiusOutlierOptions, StatisticalOutlierOptions, VoxelDownsampleOptions,
    VoxelRepresentativePolicy, classify_radius_outliers, classify_statistical_outliers,
    voxel_downsample,
};
use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{
    Backend, BooleanOperand, BooleanOperation, BooleanRequest, BooleanResult, ClosestPoint,
    FillRule, GpuEngine, GpuReadbackPath, GpuResidentField, Mat4, Mesh, MeshAttributes,
    MeshInstance, MeshQuery, MeshQueryBuildStrategy, MeshQueryInstance, PointLocation, Ray, RayHit,
    Vec3,
};
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

#[cfg(all(target_arch = "wasm32", feature = "wasm-threads"))]
pub use wasm_bindgen_rayon::init_thread_pool;

mod gpu_assets;
mod gpu_geometry;
#[cfg(target_arch = "wasm32")]
mod gpu_hull;
#[cfg(target_arch = "wasm32")]
mod gpu_large_simplify;
#[cfg(target_arch = "wasm32")]
mod gpu_ply;
mod gpu_previews;
#[cfg(target_arch = "wasm32")]
mod gpu_primitives;
#[cfg(target_arch = "wasm32")]
mod gpu_small_harmonic;
#[cfg(target_arch = "wasm32")]
mod gpu_owned_minkowski;
mod gpu_queries;
#[cfg(target_arch = "wasm32")]
mod gpu_statistical;
#[cfg(target_arch = "wasm32")]
mod preview;
mod site_craters;
#[cfg(target_arch = "wasm32")]
mod gpu_alignment;
#[cfg(target_arch = "wasm32")]
mod gpu_cloud_previews;
#[cfg(target_arch = "wasm32")]
mod site_construction;
#[cfg(target_arch = "wasm32")]
mod site_domain;
#[cfg(target_arch = "wasm32")]
mod site_paths;
#[cfg(target_arch = "wasm32")]
mod site_reconstruction;
mod site_ops;
mod slicing;

#[derive(Clone)]
struct FixturePair {
    a: Rc<Mesh>,
    b: Rc<Mesh>,
    resolution: u32,
    cutter_radius: f32,
}

type FixtureCache = HashMap<String, FixturePair>;

#[cfg(target_arch = "wasm32")]
#[derive(Clone)]
struct VisualPreviewScene {
    a: Rc<Mesh>,
    b: Rc<Mesh>,
    operation: BooleanOperation,
    tool_position: Vec3,
    cutter_radius: f32,
    depth_layers_per_face: usize,
}

const DEFAULT_CUTTER_SEGMENTS: u32 = 160;
const DEFAULT_CUTTER_RINGS: u32 = 96;
const DEMO_MESH_A_COLOR: [f32; 3] = [1.0, 1.0, 1.0];
const DEMO_MESH_B_COLOR: [f32; 3] = [0.941, 0.298, 0.208];
const MAX_MESH_QUERY_POINTS: usize = 1_048_576;
const MAX_NON_ZERO_BATCH_POINT_TRIANGLE_RELATIONS: u64 = 268_435_456;
const MAX_MESH_QUERY_RAYS: usize = 1_048_576;
const MAX_RAYCAST_BATCH_RELATIONS: u64 = 16_000_000_000;
const MAX_RAYCAST_BATCH_ACTUAL_WORK: u64 = 268_435_456;
const MAX_RAYCAST_BATCH_HITS: usize = 1_048_576;
const MAX_MESH_QUERY_SOURCE_VERTICES: usize = 5_000_000;
const MAX_MESH_QUERY_SOURCE_TRIANGLES: usize = 3_000_000;
const MAX_MESH_QUERY_TRANSFER_BYTES: usize = 64 * 1024 * 1024;
const MAX_MESH_QUERY_RETAINED_BYTES: usize = 384 * 1024 * 1024;
const MAX_MESH_QUERY_WORKSPACE_BYTES: usize = 448 * 1024 * 1024;
const MAX_MESH_RESOURCE_SOURCE_VERTICES: usize = 5_000_000;
const MAX_MESH_RESOURCE_SOURCE_TRIANGLES: usize = 5_000_000;
const MAX_MESH_RESOURCE_TRANSFER_BYTES: usize = 256 * 1024 * 1024;
const MAX_MESH_RESOURCE_RETAINED_BYTES: usize = 256 * 1024 * 1024;
const MAX_MESH_RESOURCE_PEAK_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;
const MESH_CHANNEL_NORMALS: u32 = 1 << 0;
const MESH_CHANNEL_TANGENTS: u32 = 1 << 1;
const MESH_CHANNEL_TEX_COORDS_0: u32 = 1 << 2;
const MESH_CHANNEL_COLORS_0: u32 = 1 << 3;
const MESH_CHANNEL_TRIANGLE_MATERIALS: u32 = 1 << 4;
const MESH_CHANNEL_MASK: u32 = MESH_CHANNEL_NORMALS
    | MESH_CHANNEL_TANGENTS
    | MESH_CHANNEL_TEX_COORDS_0
    | MESH_CHANNEL_COLORS_0
    | MESH_CHANNEL_TRIANGLE_MATERIALS;
const ESTIMATED_QUERY_BVH_BYTES_PER_TRIANGLE: usize = 96;
const ESTIMATED_QUERY_SMALL_TRIANGLE_LIMIT: usize = 4_096;
const ESTIMATED_QUERY_SMALL_EXTRA_BYTES_PER_TRIANGLE: usize = 88;
const ESTIMATED_QUERY_SMALL_RAY_F64_BYTES_PER_TRIANGLE: usize =
    std::mem::size_of::<[[f64; 3]; 3]>();
const ESTIMATED_QUERY_PACKED_TRIANGLE_LIMIT: usize = 65_536;
const ESTIMATED_QUERY_PACKED_BYTES_PER_TRIANGLE: usize = std::mem::size_of::<[[f32; 3]; 3]>();
// Mirrors the current core BVH builder's triangle/bounds/centroid Primitive.
const ESTIMATED_QUERY_BUILD_BYTES_PER_TRIANGLE: usize = 40;
const NON_ZERO_WINDING_DIRECTIONS: [Vec3; 3] = [
    Vec3::from_array([0.770_154_06, 0.449_256_54, 0.451_771_05]),
    Vec3::from_array([0.321_982, 0.817_293, -0.478_127]),
    Vec3::from_array([-0.553_412, 0.274_931, 0.786_155]),
];
const NON_ZERO_DEGENERATE_BARYCENTRIC_EPSILON: f32 = 64.0 * f32::EPSILON;

fn make_default_cutter(radius: f32) -> crater::Result<Mesh> {
    uv_sphere(radius, DEFAULT_CUTTER_SEGMENTS, DEFAULT_CUTTER_RINGS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DemoScale {
    Small,
    Medium,
    Huge,
    Giant,
    RealRock,
}

/// Attribute-complete indexed mesh retained in Wasm memory. Browser worker
/// callers should keep this object behind an opaque resource ID and request a
/// [`MeshBuffers`] download only at an explicit CPU/JS ownership boundary.
#[wasm_bindgen(js_name = MeshResource)]
pub struct WasmMeshResource {
    mesh: Mesh,
    retained_bytes: usize,
    channel_mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshResourceSizes {
    retained_bytes: usize,
    create_peak_workspace_bytes: usize,
}

#[wasm_bindgen(js_class = MeshResource)]
impl WasmMeshResource {
    /// Counts-only admission estimate. `channelMask` uses bits 0..4 for
    /// normals, tangents, UV0, color0, and triangle materials respectively.
    #[wasm_bindgen(js_name = estimateRetainedBytes)]
    pub fn estimate_retained_bytes(
        vertex_count: f64,
        triangle_count: f64,
        channel_mask: u32,
    ) -> Result<f64, JsValue> {
        let vertex_count =
            browser_mesh_resource_count(vertex_count, "vertex", MAX_MESH_RESOURCE_SOURCE_VERTICES)?;
        let triangle_count = browser_mesh_resource_count(
            triangle_count,
            "triangle",
            MAX_MESH_RESOURCE_SOURCE_TRIANGLES,
        )?;
        Ok(
            validate_mesh_resource_counts(vertex_count, triangle_count, channel_mask)
                .map_err(js_error)?
                .retained_bytes as f64,
        )
    }

    #[wasm_bindgen(js_name = estimateCreatePeakWorkspaceBytes)]
    pub fn estimate_create_peak_workspace_bytes(
        vertex_count: f64,
        triangle_count: f64,
        channel_mask: u32,
    ) -> Result<f64, JsValue> {
        let vertex_count =
            browser_mesh_resource_count(vertex_count, "vertex", MAX_MESH_RESOURCE_SOURCE_VERTICES)?;
        let triangle_count = browser_mesh_resource_count(
            triangle_count,
            "triangle",
            MAX_MESH_RESOURCE_SOURCE_TRIANGLES,
        )?;
        Ok(
            validate_mesh_resource_counts(vertex_count, triangle_count, channel_mask)
                .map_err(js_error)?
                .create_peak_workspace_bytes as f64,
        )
    }

    /// Empty optional channel arrays mean that the channel is absent.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        positions: Vec<f32>,
        indices: Vec<u32>,
        normals: Vec<f32>,
        tangents: Vec<f32>,
        tex_coords_0: Vec<f32>,
        colors_0: Vec<f32>,
        triangle_materials: Vec<u32>,
    ) -> Result<WasmMeshResource, JsValue> {
        let (mesh, sizes, channel_mask) = mesh_from_complete_buffers(
            positions,
            indices,
            normals,
            tangents,
            tex_coords_0,
            colors_0,
            triangle_materials,
            "mesh resource",
        )?;
        Ok(Self {
            mesh,
            retained_bytes: sizes.retained_bytes,
            channel_mask,
        })
    }

    /// Creates another retained resource. The source stays valid and no
    /// browser-visible buffers are materialized.
    pub fn transformed(&self, transform: Vec<f32>) -> Result<WasmMeshResource, JsValue> {
        let transform = browser_mesh_resource_transform(transform)?;
        let mesh = self
            .mesh
            .transformed(transform)
            .map_err(|error| js_error(error.to_string()))?;
        let retained_bytes = logical_mesh_bytes(&mesh)?;
        if retained_bytes > MAX_MESH_RESOURCE_RETAINED_BYTES {
            return Err(js_error(format!(
                "transformed mesh retains {retained_bytes} bytes; the maximum is {MAX_MESH_RESOURCE_RETAINED_BYTES}"
            )));
        }
        Ok(Self {
            mesh,
            retained_bytes,
            channel_mask: self.channel_mask,
        })
    }

    /// Explicitly copies the retained mesh into transferable flat buffers.
    pub fn download(&self) -> Result<WasmMeshBuffers, JsValue> {
        WasmMeshBuffers::from_mesh(&self.mesh, self.channel_mask)
    }

    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> u32 {
        self.mesh
            .vertex_count()
            .try_into()
            .expect("mesh resource vertex count was prevalidated")
    }

    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> u32 {
        self.mesh
            .triangle_count()
            .try_into()
            .expect("mesh resource triangle count was prevalidated")
    }

    #[wasm_bindgen(getter, js_name = channelMask)]
    pub fn channel_mask(&self) -> u32 {
        self.channel_mask
    }

    #[wasm_bindgen(getter, js_name = retainedBytes)]
    pub fn retained_bytes(&self) -> f64 {
        self.retained_bytes as f64
    }

    /// Additional logical payload required by transform or download. The
    /// worker separately accounts all already-retained resources.
    #[wasm_bindgen(getter, js_name = peakWorkspaceBytes)]
    pub fn peak_workspace_bytes(&self) -> f64 {
        self.retained_bytes as f64
    }
}

/// Attribute-complete transfer object. Every `take*` method moves one buffer
/// out exactly once; a second call returns an empty typed array.
#[wasm_bindgen(js_name = MeshBuffers)]
pub struct WasmMeshBuffers {
    positions: Vec<f32>,
    indices: Vec<u32>,
    normals: Vec<f32>,
    tangents: Vec<f32>,
    tex_coords_0: Vec<f32>,
    colors_0: Vec<f32>,
    triangle_materials: Vec<u32>,
    channel_mask: u32,
}

impl WasmMeshBuffers {
    fn from_mesh(mesh: &Mesh, channel_mask: u32) -> Result<Self, JsValue> {
        let mut positions = reserved_flat_mesh_channel(mesh.vertex_count(), 3, "mesh positions")?;
        for value in mesh.vertices() {
            positions.extend_from_slice(value);
        }
        let mut indices = reserved_flat_mesh_channel(mesh.triangle_count(), 3, "mesh indices")?;
        for value in mesh.triangles() {
            indices.extend_from_slice(value);
        }
        let normals =
            flatten_optional_mesh_channel(mesh.attributes().normals.as_deref(), 3, "mesh normals")?;
        let tangents = flatten_optional_mesh_channel(
            mesh.attributes().tangents.as_deref(),
            4,
            "mesh tangents",
        )?;
        let tex_coords_0 = flatten_optional_mesh_channel(
            mesh.attributes().tex_coords_0.as_deref(),
            2,
            "mesh UV0",
        )?;
        let colors_0 =
            flatten_optional_mesh_channel(mesh.attributes().colors_0.as_deref(), 4, "mesh colors")?;
        let mut triangle_materials = Vec::new();
        if let Some(materials) = mesh.triangle_materials() {
            try_reserve_wasm(
                &mut triangle_materials,
                materials.len(),
                "mesh triangle materials",
            )?;
            triangle_materials.extend_from_slice(materials);
        }
        Ok(Self {
            positions,
            indices,
            normals,
            tangents,
            tex_coords_0,
            colors_0,
            triangle_materials,
            channel_mask,
        })
    }
}

#[wasm_bindgen(js_class = MeshBuffers)]
impl WasmMeshBuffers {
    #[wasm_bindgen(getter, js_name = channelMask)]
    pub fn channel_mask(&self) -> u32 {
        self.channel_mask
    }
    #[wasm_bindgen(js_name = takePositions)]
    pub fn take_positions(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.positions)
    }
    #[wasm_bindgen(js_name = takeIndices)]
    pub fn take_indices(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.indices)
    }
    #[wasm_bindgen(js_name = takeNormals)]
    pub fn take_normals(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.normals)
    }
    #[wasm_bindgen(js_name = takeTangents)]
    pub fn take_tangents(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.tangents)
    }
    #[wasm_bindgen(js_name = takeTexCoords0)]
    pub fn take_tex_coords_0(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.tex_coords_0)
    }
    #[wasm_bindgen(js_name = takeColors0)]
    pub fn take_colors_0(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.colors_0)
    }
    #[wasm_bindgen(js_name = takeTriangleMaterials)]
    pub fn take_triangle_materials(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.triangle_materials)
    }
}

/// Reusable browser-side BVH for picking and visibility queries. The source
/// may be a closed solid, open sheet, duplicate soup, or non-manifold mesh;
/// every stored triangle remains independently raycastable.
#[wasm_bindgen(js_name = MeshQuery)]
pub struct WasmMeshQuery {
    query: MeshQuery,
}

/// Interior convention for browser mesh queries. `EvenOdd` and
/// `OrientedSheet` preserve the native `MeshQuery` modes exactly. `NonZero` is
/// an explicit Wasm extension matching BoolCompute's distance-map winding
/// semantics: same-winding duplicates accumulate and reversed duplicates
/// cancel along deterministic rays. Edge/vertex-degenerate rays are retried
/// with two fixed alternate directions and fail explicitly if no unambiguous
/// event sequence exists. Non-zero also snaps closest distances within a
/// coordinate-scale-relative floating roundoff band to the boundary. None of
/// these modes silently repairs or rejects open, duplicate, or non-manifold
/// triangle soups. Even-odd and non-zero are solid interpretations only when
/// the caller considers the source topology suitable; oriented-sheet is
/// deliberately a local side test.
#[wasm_bindgen(js_name = MeshQueryFillRule)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmMeshQueryFillRule {
    EvenOdd = 0,
    NonZero = 1,
    OrientedSheet = 2,
}

/// Stable numeric representation returned by point classification. `Boundary`
/// means the signed distance is within the caller's surface tolerance.
#[wasm_bindgen(js_name = PointClassification)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmPointClassification {
    Outside = 0,
    Inside = 1,
    Boundary = 2,
}

/// Parses the stable kebab-case spelling used by serialized browser settings.
#[wasm_bindgen(js_name = parseMeshQueryFillRule)]
pub fn parse_mesh_query_fill_rule(value: &str) -> Result<WasmMeshQueryFillRule, JsValue> {
    match value {
        "even-odd" => Ok(WasmMeshQueryFillRule::EvenOdd),
        "non-zero" => Ok(WasmMeshQueryFillRule::NonZero),
        "oriented-sheet" => Ok(WasmMeshQueryFillRule::OrientedSheet),
        _ => Err(js_error(
            "mesh query fill rule must be even-odd, non-zero, or oriented-sheet",
        )),
    }
}

/// Returns the stable kebab-case spelling of an exported fill-rule enum.
#[wasm_bindgen(js_name = meshQueryFillRuleName)]
pub fn mesh_query_fill_rule_name(fill_rule: WasmMeshQueryFillRule) -> String {
    match fill_rule {
        WasmMeshQueryFillRule::EvenOdd => "even-odd",
        WasmMeshQueryFillRule::NonZero => "non-zero",
        WasmMeshQueryFillRule::OrientedSheet => "oriented-sheet",
    }
    .to_owned()
}

#[wasm_bindgen(js_class = MeshQuery)]
impl WasmMeshQuery {
    /// Conservative counts-only retained-memory estimate for admission control
    /// before transferring full mesh buffers. Both current build strategies
    /// use the same conservative estimate, including the trace-optimized
    /// Small-mesh f64 ray-vertex cache.
    #[wasm_bindgen(js_name = estimateRetainedBytes)]
    pub fn estimate_retained_bytes(
        vertex_count: f64,
        triangle_count: f64,
        strategy: String,
    ) -> Result<f64, JsValue> {
        let strategy = browser_mesh_query_strategy(&strategy)?;
        let vertex_count =
            browser_mesh_query_count(vertex_count, "vertex", MAX_MESH_QUERY_SOURCE_VERTICES)?;
        let triangle_count =
            browser_mesh_query_count(triangle_count, "triangle", MAX_MESH_QUERY_SOURCE_TRIANGLES)?;
        let sizes =
            validate_mesh_query_counts(vertex_count, triangle_count, strategy).map_err(js_error)?;
        Ok(sizes.estimated_retained_bytes as f64)
    }

    #[wasm_bindgen(constructor)]
    pub fn new(positions: Vec<f32>, indices: Vec<u32>) -> Result<WasmMeshQuery, JsValue> {
        validate_mesh_query_buffers(&positions, &indices, MeshQueryBuildStrategy::TraceOptimized)?;
        let mesh = mesh_from_flat_buffers(positions, indices, "mesh query")?;
        Ok(Self {
            query: MeshQuery::new(&mesh),
        })
    }

    /// Explicit construction/trace-time tradeoff without changing the default
    /// constructor. `strategy` is `trace-optimized` or `fast-build`.
    #[wasm_bindgen(js_name = withBuildStrategy)]
    pub fn with_build_strategy(
        positions: Vec<f32>,
        indices: Vec<u32>,
        strategy: String,
    ) -> Result<WasmMeshQuery, JsValue> {
        let strategy = browser_mesh_query_strategy(&strategy)?;
        validate_mesh_query_buffers(&positions, &indices, strategy)?;
        let mesh = mesh_from_flat_buffers(positions, indices, "mesh query")?;
        Ok(Self {
            query: MeshQuery::new_with_strategy(&mesh, strategy),
        })
    }

    #[wasm_bindgen(getter, js_name = buildStrategy)]
    pub fn build_strategy(&self) -> String {
        match self.query.build_strategy() {
            MeshQueryBuildStrategy::TraceOptimized => "trace-optimized",
            MeshQueryBuildStrategy::FastBuild => "fast-build",
        }
        .to_owned()
    }

    /// Closest surface point. Results use the same compact aligned typed-array
    /// transfer object as the batch API, with `pointCount === 1`.
    #[wasm_bindgen(js_name = closestPoint)]
    pub fn closest_point(&self, x: f32, y: f32, z: f32) -> Result<WasmClosestPoints, JsValue> {
        let point = browser_query_point(x, y, z)?;
        WasmClosestPoints::from_closest(vec![self.query.closest_point(point)])
    }

    /// Packed xyz closest-point batch. Native and threaded-Wasm builds use the
    /// native adaptive batch traversal, avoiding one JS/Wasm crossing per
    /// sample. Every output array is aligned by input point index.
    #[wasm_bindgen(js_name = closestPoints)]
    pub fn closest_points(&self, packed_points: Vec<f32>) -> Result<WasmClosestPoints, JsValue> {
        let points = browser_query_points(packed_points, "closest-point batch")?;
        let closest = self
            .query
            .try_closest_points(&points)
            .map_err(|error| js_error(error.to_string()))?;
        WasmClosestPoints::from_closest(closest)
    }

    /// Signed surface distance under an explicit triangle-soup fill rule.
    #[wasm_bindgen(js_name = signedDistance)]
    pub fn signed_distance(
        &self,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<f32, JsValue> {
        let point = browser_query_point(x, y, z)?;
        query_signed_distance(&self.query, point, fill_rule)
    }

    /// Packed xyz signed-distance batch. The returned `Float32Array` is in
    /// exactly the same order as the input points.
    #[wasm_bindgen(js_name = signedDistances)]
    pub fn signed_distances(
        &self,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<Vec<f32>, JsValue> {
        let points = browser_query_points(packed_points, "signed-distance batch")?;
        query_signed_distances(&self.query, &points, fill_rule)
    }

    /// Native interior predicate for even-odd and oriented-sheet, or negative
    /// non-zero distance for the Wasm extension. Use `classify` when boundary
    /// separation is required.
    pub fn contains(
        &self,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<bool, JsValue> {
        let point = browser_query_point(x, y, z)?;
        query_contains(&self.query, point, fill_rule)
    }

    /// Packed xyz containment batch. Values are zero or one and remain aligned
    /// with the input points. Even-odd preserves the native `contains`
    /// predicate even at exact boundary points rather than deriving a Boolean
    /// from the separate Boundary classification.
    #[wasm_bindgen(js_name = containsPoints)]
    pub fn contains_points(
        &self,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<Vec<u8>, JsValue> {
        let points = browser_query_points(packed_points, "point-containment batch")?;
        query_containments(&self.query, &points, fill_rule)
    }

    /// Classifies a point as Outside, Inside, or Boundary. A finite negative
    /// tolerance retains native MeshQuery behavior and is clamped to zero.
    pub fn classify(
        &self,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
        surface_tolerance: f32,
    ) -> Result<WasmPointClassification, JsValue> {
        let point = browser_query_point(x, y, z)?;
        validate_surface_tolerance(surface_tolerance)?;
        classify_query_point(&self.query, point, fill_rule, surface_tolerance)
    }

    /// Packed xyz point classification. Values are the stable numeric values
    /// of `PointClassification` and remain aligned with the input points.
    #[wasm_bindgen(js_name = classifyPoints)]
    pub fn classify_points(
        &self,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
        surface_tolerance: f32,
    ) -> Result<Vec<u8>, JsValue> {
        validate_surface_tolerance(surface_tolerance)?;
        let points = browser_query_points(packed_points, "point-classification batch")?;
        query_classifications(&self.query, &points, fill_rule, surface_tolerance)
    }

    /// Closest point against a rigid or uniformly scaled instance. The source
    /// mesh and prepared acceleration remain resident in local space.
    #[wasm_bindgen(js_name = closestPointTransformed)]
    pub fn closest_point_transformed(
        &self,
        transform: Vec<f32>,
        x: f32,
        y: f32,
        z: f32,
    ) -> Result<WasmClosestPoints, JsValue> {
        let point = browser_query_point(x, y, z)?;
        let instance = browser_query_instance(&self.query, transform)?;
        WasmClosestPoints::from_closest(vec![instance.closest_point(point)])
    }

    /// Packed xyz closest-point queries against one transformed instance.
    #[wasm_bindgen(js_name = closestPointsTransformed)]
    pub fn closest_points_transformed(
        &self,
        transform: Vec<f32>,
        packed_points: Vec<f32>,
    ) -> Result<WasmClosestPoints, JsValue> {
        let points = browser_query_points(packed_points, "transformed closest-point batch")?;
        let instance = browser_query_instance(&self.query, transform)?;
        let mut closest = Vec::new();
        try_reserve_wasm(
            &mut closest,
            points.len(),
            "transformed closest-point results",
        )?;
        closest.extend(
            points
                .into_iter()
                .map(|point| instance.closest_point(point)),
        );
        WasmClosestPoints::from_closest(closest)
    }

    #[wasm_bindgen(js_name = signedDistanceTransformed)]
    pub fn signed_distance_transformed(
        &self,
        transform: Vec<f32>,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<f32, JsValue> {
        let point = browser_query_point(x, y, z)?;
        let instance = browser_query_instance(&self.query, transform)?;
        instance_signed_distance(instance, point, fill_rule)
    }

    #[wasm_bindgen(js_name = signedDistancesTransformed)]
    pub fn signed_distances_transformed(
        &self,
        transform: Vec<f32>,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<Vec<f32>, JsValue> {
        let points = browser_query_points(packed_points, "transformed signed-distance batch")?;
        let instance = browser_query_instance(&self.query, transform)?;
        instance_signed_distances(instance, &points, fill_rule)
    }

    #[wasm_bindgen(js_name = containsTransformed)]
    pub fn contains_transformed(
        &self,
        transform: Vec<f32>,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<bool, JsValue> {
        let point = browser_query_point(x, y, z)?;
        let instance = browser_query_instance(&self.query, transform)?;
        instance_contains(instance, point, fill_rule)
    }

    /// Packed xyz containment against one transformed instance while retaining
    /// the parent mesh and acceleration structure in local space.
    #[wasm_bindgen(js_name = containsPointsTransformed)]
    pub fn contains_points_transformed(
        &self,
        transform: Vec<f32>,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
    ) -> Result<Vec<u8>, JsValue> {
        let points = browser_query_points(packed_points, "transformed containment batch")?;
        let instance = browser_query_instance(&self.query, transform)?;
        instance_containments(instance, &points, fill_rule)
    }

    #[wasm_bindgen(js_name = classifyTransformed)]
    #[allow(clippy::too_many_arguments)]
    pub fn classify_transformed(
        &self,
        transform: Vec<f32>,
        x: f32,
        y: f32,
        z: f32,
        fill_rule: WasmMeshQueryFillRule,
        surface_tolerance: f32,
    ) -> Result<WasmPointClassification, JsValue> {
        let point = browser_query_point(x, y, z)?;
        validate_surface_tolerance(surface_tolerance)?;
        let instance = browser_query_instance(&self.query, transform)?;
        classify_instance_point(instance, point, fill_rule, surface_tolerance)
    }

    #[wasm_bindgen(js_name = classifyPointsTransformed)]
    pub fn classify_points_transformed(
        &self,
        transform: Vec<f32>,
        packed_points: Vec<f32>,
        fill_rule: WasmMeshQueryFillRule,
        surface_tolerance: f32,
    ) -> Result<Vec<u8>, JsValue> {
        validate_surface_tolerance(surface_tolerance)?;
        let points = browser_query_points(packed_points, "transformed classification batch")?;
        let instance = browser_query_instance(&self.query, transform)?;
        instance_classifications(instance, &points, fill_rule, surface_tolerance)
    }

    /// Packed bounded-ray batch. Each ray occupies seven `f32` values:
    /// origin xyz, direction xyz, and maximum distance. Results stay grouped
    /// by input ray through `offsets`; `allHits=false` returns at most one hit
    /// per ray.
    #[wasm_bindgen(js_name = raycastBatch)]
    pub fn raycast_batch(
        &self,
        packed_rays: Vec<f32>,
        all_hits: bool,
    ) -> Result<WasmRaycastBatchHits, JsValue> {
        let ray_count =
            validate_raycast_batch_length(packed_rays.len(), "raycast batch").map_err(js_error)?;
        validate_raycast_batch_work(&self.query, ray_count)?;
        let rays = browser_raycast_batch(packed_rays, "raycast batch")?;
        if all_hits {
            let groups = self
                .query
                .raycast_all_batch_bounded(
                    &rays,
                    MAX_RAYCAST_BATCH_ACTUAL_WORK,
                    MAX_RAYCAST_BATCH_HITS,
                )
                .map_err(|error| js_error(error.to_string()))?;
            WasmRaycastBatchHits::from_groups(groups)
        } else {
            let groups = self
                .query
                .raycast_max_batch_bounded(&rays, MAX_RAYCAST_BATCH_ACTUAL_WORK)
                .map_err(|error| js_error(error.to_string()))?;
            WasmRaycastBatchHits::from_optional(groups)
        }
    }

    /// Packed bounded-ray batch against one rigid or uniformly scaled
    /// instance. Inputs use the same seven-float layout and outputs use the
    /// same offset-grouped DTO as `raycastBatch`; the source mesh and prepared
    /// acceleration remain resident in local space.
    #[wasm_bindgen(js_name = raycastBatchTransformed)]
    pub fn raycast_batch_transformed(
        &self,
        transform: Vec<f32>,
        packed_rays: Vec<f32>,
        all_hits: bool,
    ) -> Result<WasmRaycastBatchHits, JsValue> {
        let ray_count =
            validate_raycast_batch_length(packed_rays.len(), "transformed raycast batch")
                .map_err(js_error)?;
        validate_raycast_batch_work(&self.query, ray_count)?;
        let rays = browser_raycast_batch(packed_rays, "transformed raycast batch")?;
        let instance = browser_query_instance(&self.query, transform)?;
        if all_hits {
            let groups = instance
                .raycast_all_batch_bounded(
                    &rays,
                    MAX_RAYCAST_BATCH_ACTUAL_WORK,
                    MAX_RAYCAST_BATCH_HITS,
                )
                .map_err(|error| js_error(error.to_string()))?;
            WasmRaycastBatchHits::from_groups(groups)
        } else {
            let groups = instance
                .raycast_max_batch_bounded(&rays, MAX_RAYCAST_BATCH_ACTUAL_WORK)
                .map_err(|error| js_error(error.to_string()))?;
            WasmRaycastBatchHits::from_optional(groups)
        }
    }

    /// Bytes retained by the reusable acceleration structure, excluding the
    /// immutable source mesh. Returned as a JS number because wasm-bindgen
    /// does not expose `usize` directly.
    #[wasm_bindgen(getter, js_name = accelerationBytes)]
    pub fn acceleration_bytes(&self) -> f64 {
        self.query.acceleration_byte_size() as f64
    }

    /// Exact logical bytes retained by the immutable source positions and
    /// indices created by this positions/indices-only browser constructor.
    #[wasm_bindgen(getter, js_name = sourceBytes)]
    pub fn source_bytes(&self) -> f64 {
        mesh_query_source_bytes(self.query.mesh()) as f64
    }

    /// Exact logical source plus acceleration bytes retained by this query.
    #[wasm_bindgen(getter, js_name = retainedBytes)]
    pub fn retained_bytes(&self) -> f64 {
        mesh_query_source_bytes(self.query.mesh())
            .saturating_add(self.query.acceleration_byte_size()) as f64
    }

    /// Conservative retained-memory estimate used by pre-build admission.
    #[wasm_bindgen(getter, js_name = estimatedRetainedBytes)]
    pub fn estimated_retained_bytes(&self) -> f64 {
        estimate_query_sizes(
            self.query.mesh().vertex_count(),
            self.query.mesh().triangle_count(),
        )
        .map_or(f64::INFINITY, |sizes| sizes.estimated_retained_bytes as f64)
    }

    /// Returns zero or one hit. Use `hitCount` to distinguish a miss.
    #[wasm_bindgen(js_name = raycast)]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast(
        &self,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
    ) -> Result<WasmRaycastHits, JsValue> {
        let ray = browser_ray(
            origin_x,
            origin_y,
            origin_z,
            direction_x,
            direction_y,
            direction_z,
        )?;
        Ok(WasmRaycastHits::from_optional(self.query.raycast(ray)))
    }

    /// Closest hit at or before `maxDistance`. Positive infinity is accepted.
    #[wasm_bindgen(js_name = raycastMax)]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_max(
        &self,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        max_distance: f32,
    ) -> Result<WasmRaycastHits, JsValue> {
        validate_ray_limit(max_distance)?;
        let ray = browser_ray(
            origin_x,
            origin_y,
            origin_z,
            direction_x,
            direction_y,
            direction_z,
        )?;
        Ok(WasmRaycastHits::from_optional(
            self.query.raycast_max(ray, max_distance),
        ))
    }

    /// All intersections sorted by `(distance, source triangle)`. Coincident
    /// facets intentionally remain distinct.
    #[wasm_bindgen(js_name = raycastAll)]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_all(
        &self,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        max_distance: f32,
    ) -> Result<WasmRaycastHits, JsValue> {
        validate_ray_limit(max_distance)?;
        let ray = browser_ray(
            origin_x,
            origin_y,
            origin_z,
            direction_x,
            direction_y,
            direction_z,
        )?;
        Ok(WasmRaycastHits {
            hits: self.query.raycast_all(ray, max_distance),
        })
    }

    /// Closest hit against a rigid or uniformly scaled instance. `transform`
    /// is a 16-value column-major matrix matching WebGPU/glam conventions;
    /// geometry and the BVH stay resident in local space.
    #[wasm_bindgen(js_name = raycastTransformed)]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_transformed(
        &self,
        transform: Vec<f32>,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        max_distance: f32,
    ) -> Result<WasmRaycastHits, JsValue> {
        validate_ray_limit(max_distance)?;
        let ray = browser_ray(
            origin_x,
            origin_y,
            origin_z,
            direction_x,
            direction_y,
            direction_z,
        )?;
        let transform = browser_similarity_transform(transform)?;
        let instance = self
            .query
            .instance(transform)
            .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmRaycastHits::from_optional(
            instance.raycast_max(ray, max_distance),
        ))
    }

    /// All intersections against a rigid or uniformly scaled instance.
    #[wasm_bindgen(js_name = raycastAllTransformed)]
    #[allow(clippy::too_many_arguments)]
    pub fn raycast_all_transformed(
        &self,
        transform: Vec<f32>,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        max_distance: f32,
    ) -> Result<WasmRaycastHits, JsValue> {
        validate_ray_limit(max_distance)?;
        let ray = browser_ray(
            origin_x,
            origin_y,
            origin_z,
            direction_x,
            direction_y,
            direction_z,
        )?;
        let transform = browser_similarity_transform(transform)?;
        let instance = self
            .query
            .instance(transform)
            .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmRaycastHits {
            hits: instance.raycast_all(ray, max_distance),
        })
    }
}

/// Compact structure-of-arrays transfer object for one or many closest-point
/// results. Each buffer is aligned by input point index and can be moved out
/// exactly once without cloning the other buffers.
#[wasm_bindgen(js_name = ClosestPoints)]
pub struct WasmClosestPoints {
    point_count: u32,
    positions: Vec<f32>,
    geometric_normals: Vec<f32>,
    distances: Vec<f32>,
    triangle_ids: Vec<u32>,
    barycentrics: Vec<f32>,
}

impl WasmClosestPoints {
    fn from_closest(closest: Vec<ClosestPoint>) -> Result<Self, JsValue> {
        let point_count = u32::try_from(closest.len())
            .map_err(|_| js_error("closest-point result exceeds the u32 point limit"))?;
        let vector_values = checked_wasm_product(closest.len(), 3, "closest-point vectors")?;
        let mut positions = Vec::new();
        let mut geometric_normals = Vec::new();
        let mut distances = Vec::new();
        let mut triangle_ids = Vec::new();
        let mut barycentrics = Vec::new();
        try_reserve_wasm(&mut positions, vector_values, "closest-point positions")?;
        try_reserve_wasm(
            &mut geometric_normals,
            vector_values,
            "closest-point geometric normals",
        )?;
        try_reserve_wasm(&mut distances, closest.len(), "closest-point distances")?;
        try_reserve_wasm(
            &mut triangle_ids,
            closest.len(),
            "closest-point triangle ids",
        )?;
        try_reserve_wasm(
            &mut barycentrics,
            vector_values,
            "closest-point barycentrics",
        )?;
        for point in closest {
            positions.extend_from_slice(&point.position.to_array());
            geometric_normals.extend_from_slice(&point.geometric_normal.to_array());
            distances.push(point.distance());
            triangle_ids.push(point.triangle);
            barycentrics.extend_from_slice(&point.barycentric.to_array());
        }
        Ok(Self {
            point_count,
            positions,
            geometric_normals,
            distances,
            triangle_ids,
            barycentrics,
        })
    }
}

#[wasm_bindgen(js_class = ClosestPoints)]
impl WasmClosestPoints {
    #[wasm_bindgen(getter, js_name = pointCount)]
    pub fn point_count(&self) -> u32 {
        self.point_count
    }

    #[wasm_bindgen(js_name = takePositions)]
    pub fn take_positions(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.positions)
    }

    #[wasm_bindgen(js_name = takeGeometricNormals)]
    pub fn take_geometric_normals(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.geometric_normals)
    }

    #[wasm_bindgen(js_name = takeDistances)]
    pub fn take_distances(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.distances)
    }

    #[wasm_bindgen(js_name = takeTriangleIds)]
    pub fn take_triangle_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.triangle_ids)
    }

    #[wasm_bindgen(js_name = takeBarycentrics)]
    pub fn take_barycentrics(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.barycentrics)
    }
}

/// Structure-of-arrays transfer object for zero, one, or many ray hits.
#[wasm_bindgen(js_name = RaycastHits)]
pub struct WasmRaycastHits {
    hits: Vec<RayHit>,
}

impl WasmRaycastHits {
    fn from_optional(hit: Option<RayHit>) -> Self {
        let mut hits = Vec::new();
        if let Some(hit) = hit {
            hits.push(hit);
        }
        Self { hits }
    }
}

/// Flattened structure-of-arrays ray batch. `offsets[ray]..offsets[ray + 1]`
/// selects one ray's sorted hits in every aligned result array.
#[wasm_bindgen(js_name = RaycastBatchHits)]
pub struct WasmRaycastBatchHits {
    offsets: Vec<u32>,
    triangle_ids: Vec<u32>,
    distances: Vec<f32>,
    front_faces: Vec<u8>,
    positions: Vec<f32>,
    barycentrics: Vec<f32>,
    geometric_normals: Vec<f32>,
}

impl WasmRaycastBatchHits {
    fn from_optional(groups: Vec<Option<RayHit>>) -> Result<Self, JsValue> {
        let ray_count = groups.len();
        let total_hits = groups.iter().filter(|hit| hit.is_some()).count();
        let mut result = Self::with_capacity(ray_count, total_hits)?;
        for hit in groups {
            if let Some(hit) = hit {
                result.push_hit(hit);
            }
            result.offsets.push(
                u32::try_from(result.triangle_ids.len())
                    .map_err(|_| js_error("raycast batch exceeds the u32 hit limit"))?,
            );
        }
        Ok(result)
    }

    fn from_groups(groups: Vec<Vec<RayHit>>) -> Result<Self, JsValue> {
        let total_hits = groups.iter().try_fold(0_usize, |total, group| {
            total
                .checked_add(group.len())
                .ok_or_else(|| js_error("raycast batch hit count overflow"))
        })?;
        if total_hits > MAX_RAYCAST_BATCH_HITS {
            return Err(js_error(format!(
                "raycast batch produced {total_hits} hits; the maximum is {MAX_RAYCAST_BATCH_HITS}"
            )));
        }
        let mut result = Self::with_capacity(groups.len(), total_hits)?;
        for group in groups {
            for hit in group {
                result.push_hit(hit);
            }
            result.offsets.push(
                u32::try_from(result.triangle_ids.len())
                    .map_err(|_| js_error("raycast batch exceeds the u32 hit limit"))?,
            );
        }
        Ok(result)
    }

    fn empty(ray_count: usize) -> Result<Self, JsValue> {
        let offset_count = ray_count
            .checked_add(1)
            .ok_or_else(|| js_error("raycast batch offset count overflow"))?;
        let mut offsets = Vec::new();
        try_reserve_wasm(&mut offsets, offset_count, "raycast batch offsets")?;
        offsets.push(0);
        Ok(Self {
            offsets,
            triangle_ids: Vec::new(),
            distances: Vec::new(),
            front_faces: Vec::new(),
            positions: Vec::new(),
            barycentrics: Vec::new(),
            geometric_normals: Vec::new(),
        })
    }

    fn with_capacity(ray_count: usize, total_hits: usize) -> Result<Self, JsValue> {
        let mut result = Self::empty(ray_count)?;
        result.reserve_hits(total_hits)?;
        Ok(result)
    }

    fn reserve_hits(&mut self, additional: usize) -> Result<(), JsValue> {
        let vector_values = checked_wasm_product(additional, 3, "raycast batch vectors")?;
        try_reserve_wasm(
            &mut self.triangle_ids,
            additional,
            "raycast batch triangle ids",
        )?;
        try_reserve_wasm(&mut self.distances, additional, "raycast batch distances")?;
        try_reserve_wasm(
            &mut self.front_faces,
            additional,
            "raycast batch front faces",
        )?;
        try_reserve_wasm(
            &mut self.positions,
            vector_values,
            "raycast batch positions",
        )?;
        try_reserve_wasm(
            &mut self.barycentrics,
            vector_values,
            "raycast batch barycentrics",
        )?;
        try_reserve_wasm(
            &mut self.geometric_normals,
            vector_values,
            "raycast batch geometric normals",
        )
    }

    fn push_hit(&mut self, hit: RayHit) {
        self.triangle_ids.push(hit.triangle);
        self.distances.push(hit.distance);
        self.front_faces.push(u8::from(hit.front_face));
        self.positions.extend_from_slice(&hit.position.to_array());
        self.barycentrics
            .extend_from_slice(&hit.barycentric.to_array());
        self.geometric_normals
            .extend_from_slice(&hit.geometric_normal.to_array());
    }
}

#[wasm_bindgen(js_class = RaycastBatchHits)]
impl WasmRaycastBatchHits {
    #[wasm_bindgen(getter, js_name = rayCount)]
    pub fn ray_count(&self) -> u32 {
        saturating_u32(self.offsets.len().saturating_sub(1))
    }
    #[wasm_bindgen(getter, js_name = hitCount)]
    pub fn hit_count(&self) -> u32 {
        saturating_u32(self.triangle_ids.len())
    }
    pub fn offsets(&self) -> Vec<u32> {
        self.offsets.clone()
    }
    #[wasm_bindgen(js_name = triangleIds)]
    pub fn triangle_ids(&self) -> Vec<u32> {
        self.triangle_ids.clone()
    }
    pub fn distances(&self) -> Vec<f32> {
        self.distances.clone()
    }
    #[wasm_bindgen(js_name = frontFaces)]
    pub fn front_faces(&self) -> Vec<u8> {
        self.front_faces.clone()
    }
    pub fn positions(&self) -> Vec<f32> {
        self.positions.clone()
    }
    pub fn barycentrics(&self) -> Vec<f32> {
        self.barycentrics.clone()
    }
    #[wasm_bindgen(js_name = geometricNormals)]
    pub fn geometric_normals(&self) -> Vec<f32> {
        self.geometric_normals.clone()
    }

    #[wasm_bindgen(js_name = takeOffsets)]
    pub fn take_offsets(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.offsets)
    }
    #[wasm_bindgen(js_name = takeTriangleIds)]
    pub fn take_triangle_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.triangle_ids)
    }
    #[wasm_bindgen(js_name = takeDistances)]
    pub fn take_distances(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.distances)
    }
    #[wasm_bindgen(js_name = takeFrontFaces)]
    pub fn take_front_faces(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.front_faces)
    }
    #[wasm_bindgen(js_name = takePositions)]
    pub fn take_positions(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.positions)
    }
    #[wasm_bindgen(js_name = takeBarycentrics)]
    pub fn take_barycentrics(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.barycentrics)
    }
    #[wasm_bindgen(js_name = takeGeometricNormals)]
    pub fn take_geometric_normals(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.geometric_normals)
    }
}

#[wasm_bindgen(js_class = RaycastHits)]
impl WasmRaycastHits {
    #[wasm_bindgen(getter, js_name = hitCount)]
    pub fn hit_count(&self) -> u32 {
        u32::try_from(self.hits.len()).unwrap_or(u32::MAX)
    }

    #[wasm_bindgen(js_name = triangleIds)]
    pub fn triangle_ids(&self) -> Vec<u32> {
        self.hits.iter().map(|hit| hit.triangle).collect()
    }

    pub fn distances(&self) -> Vec<f32> {
        self.hits.iter().map(|hit| hit.distance).collect()
    }

    #[wasm_bindgen(js_name = frontFaces)]
    pub fn front_faces(&self) -> Vec<u8> {
        self.hits
            .iter()
            .map(|hit| u8::from(hit.front_face))
            .collect()
    }

    /// Packed xyz positions in hit order.
    pub fn positions(&self) -> Vec<f32> {
        flatten_hit_vectors(&self.hits, |hit| hit.position)
    }

    /// Packed barycentric xyz weights in hit order.
    pub fn barycentrics(&self) -> Vec<f32> {
        flatten_hit_vectors(&self.hits, |hit| hit.barycentric)
    }

    /// Packed xyz geometric normals in hit order.
    #[wasm_bindgen(js_name = geometricNormals)]
    pub fn geometric_normals(&self) -> Vec<f32> {
        flatten_hit_vectors(&self.hits, |hit| hit.geometric_normal)
    }
}

/// Reusable browser-side k-d tree for unstructured point samples. Exact
/// duplicates retain separate source indices; no mesh connectivity or
/// manifold topology is inferred.
#[wasm_bindgen(js_name = PointCloudQuery)]
pub struct WasmPointCloudQuery {
    cloud: PointCloud,
}

#[wasm_bindgen(js_class = PointCloudQuery)]
impl WasmPointCloudQuery {
    #[wasm_bindgen(constructor)]
    pub fn new(positions: Vec<f32>) -> Result<WasmPointCloudQuery, JsValue> {
        Ok(Self {
            cloud: PointCloud::new(point_positions(positions, "point cloud")?)
                .map_err(|error| js_error(error.to_string()))?,
        })
    }

    #[wasm_bindgen(getter, js_name = pointCount)]
    pub fn point_count(&self) -> u32 {
        self.cloud.len().try_into().unwrap_or(u32::MAX)
    }

    #[wasm_bindgen(getter, js_name = uniquePositionCount)]
    pub fn unique_position_count(&self) -> u32 {
        self.cloud
            .statistics()
            .unique_position_count
            .try_into()
            .unwrap_or(u32::MAX)
    }

    #[wasm_bindgen(getter, js_name = duplicateSampleCount)]
    pub fn duplicate_sample_count(&self) -> u32 {
        self.cloud
            .statistics()
            .duplicate_sample_count
            .try_into()
            .unwrap_or(u32::MAX)
    }

    #[wasm_bindgen(getter, js_name = accelerationBytes)]
    pub fn acceleration_bytes(&self) -> f64 {
        self.cloud.acceleration_byte_size() as f64
    }

    /// Returns at most `k` samples in stable `(distance, sourceIndex)` order.
    #[wasm_bindgen(js_name = kNearest)]
    pub fn k_nearest(&self, x: f32, y: f32, z: f32, k: u32) -> Result<WasmPointNeighbors, JsValue> {
        let neighbors = self
            .cloud
            .knn(Vec3::new(x, y, z), k as usize)
            .map_err(|error| js_error(error.to_string()))?;
        WasmPointNeighbors::from_batches(vec![neighbors])
    }

    /// Returns every indexed sample at or inside `radius`, including exact
    /// duplicates other than no implicitly excluded anchor.
    #[wasm_bindgen(js_name = withinRadius)]
    pub fn within_radius(
        &self,
        x: f32,
        y: f32,
        z: f32,
        radius: f64,
    ) -> Result<WasmPointNeighbors, JsValue> {
        let neighbors = self
            .cloud
            .within_radius(Vec3::new(x, y, z), radius)
            .map_err(|error| js_error(error.to_string()))?;
        WasmPointNeighbors::from_batches(vec![neighbors])
    }

    /// Batched k-nearest queries. `queries` is packed xyz and `offsets()`
    /// partitions the flattened result arrays by query.
    #[wasm_bindgen(js_name = kNearestBatch)]
    pub fn k_nearest_batch(
        &self,
        queries: Vec<f32>,
        k: u32,
    ) -> Result<WasmPointNeighbors, JsValue> {
        let queries = point_positions(queries, "point-cloud queries")?;
        let batches = self
            .cloud
            .knn_batch(&queries, k as usize)
            .map_err(|error| js_error(error.to_string()))?;
        WasmPointNeighbors::from_batches(batches)
    }

    /// Batched inclusive-radius queries with the same flattened layout.
    #[wasm_bindgen(js_name = withinRadiusBatch)]
    pub fn within_radius_batch(
        &self,
        queries: Vec<f32>,
        radius: f64,
    ) -> Result<WasmPointNeighbors, JsValue> {
        let queries = point_positions(queries, "point-cloud queries")?;
        let batches = self
            .cloud
            .within_radius_batch(&queries, radius)
            .map_err(|error| js_error(error.to_string()))?;
        WasmPointNeighbors::from_batches(batches)
    }

    /// PCA normals. `orientation` is `canonical`, `unoriented`, `toward`, or
    /// `away`; the target is used only by the latter two modes.
    #[wasm_bindgen(js_name = estimateNormals)]
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_normals(
        &self,
        neighbor_count: u32,
        orientation: String,
        target_x: f32,
        target_y: f32,
        target_z: f32,
    ) -> Result<WasmPointCloudNormals, JsValue> {
        let target = Vec3::new(target_x, target_y, target_z);
        let orientation = match orientation.as_str() {
            "canonical" => NormalOrientation::Canonical,
            "unoriented" => NormalOrientation::Unoriented,
            "toward" if target.is_finite() => NormalOrientation::TowardPoint(target),
            "away" if target.is_finite() => NormalOrientation::AwayFromPoint(target),
            "toward" | "away" => {
                return Err(js_error("normal-orientation target must be finite"));
            }
            _ => {
                return Err(js_error(
                    "normal orientation must be canonical, unoriented, toward, or away",
                ));
            }
        };
        let report = self
            .cloud
            .estimate_normals(NormalEstimationOptions {
                neighbor_count: neighbor_count as usize,
                orientation,
            })
            .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmPointCloudNormals::new(report))
    }

    /// Classifies radius outliers without removing or reordering samples.
    #[wasm_bindgen(js_name = classifyRadiusOutliers)]
    pub fn classify_radius_outliers(
        &self,
        radius: f64,
        minimum_neighbors: u32,
    ) -> Result<WasmPointCloudClassification, JsValue> {
        let result = classify_radius_outliers(
            &self.cloud,
            RadiusOutlierOptions::new(radius, minimum_neighbors as usize),
        )
        .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmPointCloudClassification::from_radius(result))
    }

    /// Builds a radius-specific cell index once for repeated classification
    /// with changing minimum-neighbor thresholds.
    #[wasm_bindgen(js_name = prepareRadiusOutliers)]
    pub fn prepare_radius_outliers(
        &self,
        radius: f64,
    ) -> Result<WasmPreparedRadiusOutliers, JsValue> {
        let prepared =
            PreparedRadiusOutlierQuery::new(&self.cloud, radius, PointCloudFilterLimits::default())
                .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmPreparedRadiusOutliers { prepared })
    }

    /// Statistical mean-neighbor-distance classification. Results retain
    /// source order and source indices.
    #[wasm_bindgen(js_name = classifyStatisticalOutliers)]
    pub fn classify_statistical_outliers(
        &self,
        neighbor_count: u32,
        standard_deviation_multiplier: f64,
    ) -> Result<WasmPointCloudClassification, JsValue> {
        let result = classify_statistical_outliers(
            &self.cloud,
            StatisticalOutlierOptions::new(neighbor_count as usize, standard_deviation_multiplier),
        )
        .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmPointCloudClassification {
            kind: "statistical",
            scores: result.mean_neighbor_distances,
            neighbor_counts: Vec::new(),
            inlier_indices: result.inlier_indices,
            outlier_indices: result.outlier_indices,
            minimum_neighbors: 0,
            requested_neighbors: result.requested_neighbors.try_into().unwrap_or(u32::MAX),
            effective_neighbors: result.effective_neighbors.try_into().unwrap_or(u32::MAX),
            mean: result.global_mean,
            standard_deviation: result.population_standard_deviation,
            threshold: result.threshold,
        })
    }
}

/// Radius-specific reusable filter preparation. This is a structural cache;
/// every `classify` call creates a fresh source-index classification.
#[wasm_bindgen(js_name = PreparedRadiusOutliers)]
pub struct WasmPreparedRadiusOutliers {
    prepared: PreparedRadiusOutlierQuery,
}

#[wasm_bindgen(js_class = PreparedRadiusOutliers)]
impl WasmPreparedRadiusOutliers {
    pub fn radius(&self) -> f64 {
        self.prepared.radius()
    }

    #[wasm_bindgen(getter, js_name = candidateRelations)]
    pub fn candidate_relations(&self) -> f64 {
        self.prepared.candidate_relations() as f64
    }

    #[wasm_bindgen(getter, js_name = accelerationBytes)]
    pub fn acceleration_bytes(&self) -> f64 {
        self.prepared.acceleration_byte_size() as f64
    }

    pub fn classify(
        &self,
        minimum_neighbors: u32,
    ) -> Result<WasmPointCloudClassification, JsValue> {
        let result = self
            .prepared
            .classify(minimum_neighbors as usize)
            .map_err(|error| js_error(error.to_string()))?;
        Ok(WasmPointCloudClassification::from_radius(result))
    }
}

/// Flattened one- or many-query neighbor result.
#[wasm_bindgen(js_name = PointNeighbors)]
pub struct WasmPointNeighbors {
    offsets: Vec<u32>,
    neighbors: Vec<PointNeighbor>,
}

impl WasmPointNeighbors {
    fn from_batches(batches: Vec<Vec<PointNeighbor>>) -> Result<Self, JsValue> {
        let total = batches.iter().try_fold(0_usize, |total, batch| {
            total
                .checked_add(batch.len())
                .ok_or_else(|| js_error("point-neighbor result count overflow"))
        })?;
        if total > u32::MAX as usize || batches.len() >= u32::MAX as usize {
            return Err(js_error("point-neighbor result exceeds u32 offsets"));
        }
        let mut offsets = Vec::with_capacity(batches.len() + 1);
        let mut neighbors = Vec::with_capacity(total);
        offsets.push(0);
        for batch in batches {
            neighbors.extend(batch);
            offsets.push(neighbors.len() as u32);
        }
        Ok(Self { offsets, neighbors })
    }
}

#[wasm_bindgen(js_class = PointNeighbors)]
impl WasmPointNeighbors {
    #[wasm_bindgen(getter, js_name = queryCount)]
    pub fn query_count(&self) -> u32 {
        self.offsets.len().saturating_sub(1) as u32
    }

    #[wasm_bindgen(getter, js_name = neighborCount)]
    pub fn neighbor_count(&self) -> u32 {
        self.neighbors.len().try_into().unwrap_or(u32::MAX)
    }

    pub fn offsets(&self) -> Vec<u32> {
        self.offsets.clone()
    }

    #[wasm_bindgen(js_name = sourceIndices)]
    pub fn source_indices(&self) -> Vec<u32> {
        self.neighbors
            .iter()
            .map(|neighbor| neighbor.index)
            .collect()
    }

    pub fn positions(&self) -> Vec<f64> {
        let mut output = Vec::with_capacity(self.neighbors.len().saturating_mul(3));
        for neighbor in &self.neighbors {
            output.extend_from_slice(&neighbor.position.to_array());
        }
        output
    }

    #[wasm_bindgen(js_name = distanceSquared)]
    pub fn distance_squared(&self) -> Vec<f64> {
        self.neighbors
            .iter()
            .map(|neighbor| neighbor.distance_squared)
            .collect()
    }

    pub fn distances(&self) -> Vec<f64> {
        self.neighbors
            .iter()
            .map(|neighbor| neighbor.distance())
            .collect()
    }
}

#[wasm_bindgen(js_name = PointCloudNormals)]
pub struct WasmPointCloudNormals {
    normals: Vec<f32>,
    eigenvalues: Vec<f64>,
    rms_plane_distances: Vec<f64>,
    qualities: Vec<u8>,
    requested_neighbors: u32,
    effective_neighbors: u32,
    counts: [u32; 5],
}

impl WasmPointCloudNormals {
    fn new(report: crater::pointcloud::NormalEstimationReport) -> Self {
        let mut normals = Vec::with_capacity(report.samples.len().saturating_mul(3));
        let mut eigenvalues = Vec::with_capacity(report.samples.len().saturating_mul(3));
        let mut rms_plane_distances = Vec::with_capacity(report.samples.len());
        let mut qualities = Vec::with_capacity(report.samples.len());
        for sample in report.samples {
            normals.extend_from_slice(&sample.normal.to_array());
            eigenvalues.extend_from_slice(&sample.eigenvalues);
            rms_plane_distances.push(sample.rms_plane_distance);
            qualities.push(match sample.quality {
                NormalQuality::Valid => 0,
                NormalQuality::InsufficientNeighbors => 1,
                NormalQuality::CoincidentNeighborhood => 2,
                NormalQuality::CollinearNeighborhood => 3,
                NormalQuality::AmbiguousNeighborhood => 4,
            });
        }
        Self {
            normals,
            eigenvalues,
            rms_plane_distances,
            qualities,
            requested_neighbors: report.requested_neighbors.try_into().unwrap_or(u32::MAX),
            effective_neighbors: report.effective_neighbors.try_into().unwrap_or(u32::MAX),
            counts: [
                report.valid_count.try_into().unwrap_or(u32::MAX),
                report.insufficient_count.try_into().unwrap_or(u32::MAX),
                report.coincident_count.try_into().unwrap_or(u32::MAX),
                report.collinear_count.try_into().unwrap_or(u32::MAX),
                report.ambiguous_count.try_into().unwrap_or(u32::MAX),
            ],
        }
    }
}

#[wasm_bindgen(js_class = PointCloudNormals)]
impl WasmPointCloudNormals {
    pub fn normals(&self) -> Vec<f32> {
        self.normals.clone()
    }
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.eigenvalues.clone()
    }
    #[wasm_bindgen(js_name = rmsPlaneDistances)]
    pub fn rms_plane_distances(&self) -> Vec<f64> {
        self.rms_plane_distances.clone()
    }
    /// `0=valid, 1=insufficient, 2=coincident, 3=collinear, 4=ambiguous`.
    pub fn qualities(&self) -> Vec<u8> {
        self.qualities.clone()
    }
    #[wasm_bindgen(getter, js_name = requestedNeighbors)]
    pub fn requested_neighbors(&self) -> u32 {
        self.requested_neighbors
    }
    #[wasm_bindgen(getter, js_name = effectiveNeighbors)]
    pub fn effective_neighbors(&self) -> u32 {
        self.effective_neighbors
    }
    pub fn counts(&self) -> Vec<u32> {
        self.counts.to_vec()
    }
}

#[wasm_bindgen(js_name = PointCloudClassification)]
pub struct WasmPointCloudClassification {
    kind: &'static str,
    scores: Vec<f64>,
    neighbor_counts: Vec<u32>,
    inlier_indices: Vec<u32>,
    outlier_indices: Vec<u32>,
    minimum_neighbors: u32,
    requested_neighbors: u32,
    effective_neighbors: u32,
    mean: f64,
    standard_deviation: f64,
    threshold: f64,
}

impl WasmPointCloudClassification {
    fn from_radius(result: RadiusOutlierClassification) -> Self {
        Self {
            kind: "radius",
            scores: Vec::new(),
            neighbor_counts: result.neighbor_counts,
            inlier_indices: result.inlier_indices,
            outlier_indices: result.outlier_indices,
            minimum_neighbors: result.minimum_neighbors.try_into().unwrap_or(u32::MAX),
            requested_neighbors: 0,
            effective_neighbors: 0,
            mean: f64::NAN,
            standard_deviation: f64::NAN,
            threshold: f64::NAN,
        }
    }
}

#[wasm_bindgen(js_class = PointCloudClassification)]
impl WasmPointCloudClassification {
    pub fn kind(&self) -> String {
        self.kind.to_owned()
    }
    pub fn scores(&self) -> Vec<f64> {
        self.scores.clone()
    }
    #[wasm_bindgen(js_name = neighborCounts)]
    pub fn neighbor_counts(&self) -> Vec<u32> {
        self.neighbor_counts.clone()
    }
    #[wasm_bindgen(js_name = inlierIndices)]
    pub fn inlier_indices(&self) -> Vec<u32> {
        self.inlier_indices.clone()
    }
    #[wasm_bindgen(js_name = outlierIndices)]
    pub fn outlier_indices(&self) -> Vec<u32> {
        self.outlier_indices.clone()
    }
    #[wasm_bindgen(getter, js_name = minimumNeighbors)]
    pub fn minimum_neighbors(&self) -> u32 {
        self.minimum_neighbors
    }
    #[wasm_bindgen(getter, js_name = requestedNeighbors)]
    pub fn requested_neighbors(&self) -> u32 {
        self.requested_neighbors
    }
    #[wasm_bindgen(getter, js_name = effectiveNeighbors)]
    pub fn effective_neighbors(&self) -> u32 {
        self.effective_neighbors
    }
    pub fn mean(&self) -> f64 {
        self.mean
    }
    #[wasm_bindgen(getter, js_name = standardDeviation)]
    pub fn standard_deviation(&self) -> f64 {
        self.standard_deviation
    }
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    #[wasm_bindgen(getter, js_name = hasScores)]
    pub fn has_scores(&self) -> bool {
        self.kind == "statistical"
    }
    #[wasm_bindgen(getter, js_name = hasThreshold)]
    pub fn has_threshold(&self) -> bool {
        self.kind == "statistical"
    }
}

/// Deterministic topology-neutral voxel reduction. `representative` is
/// `centroid`, `first`, or `nearest`.
#[wasm_bindgen(js_name = voxelDownsample)]
#[allow(clippy::too_many_arguments)]
pub fn wasm_voxel_downsample(
    positions: Vec<f32>,
    voxel_size: f64,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    representative: String,
) -> Result<WasmVoxelDownsample, JsValue> {
    let points = point_positions(positions, "voxel point cloud")?;
    let representative = match representative.as_str() {
        "centroid" => VoxelRepresentativePolicy::Centroid,
        "first" => VoxelRepresentativePolicy::FirstSource,
        "nearest" => VoxelRepresentativePolicy::NearestToCentroid,
        _ => {
            return Err(js_error(
                "voxel representative must be centroid, first, or nearest",
            ));
        }
    };
    let mut options = VoxelDownsampleOptions::new(voxel_size);
    options.grid_origin = glam::DVec3::new(origin_x, origin_y, origin_z);
    options.representative = representative;
    let result = voxel_downsample(&points, options).map_err(|error| js_error(error.to_string()))?;
    let mut flat_points = Vec::with_capacity(result.points.len().saturating_mul(3));
    let mut group_offsets = Vec::with_capacity(result.samples.len() + 1);
    let mut source_indices = Vec::with_capacity(points.len());
    let mut representative_sources = Vec::with_capacity(result.samples.len());
    let mut cells = Vec::with_capacity(result.samples.len().saturating_mul(3));
    group_offsets.push(0);
    for sample in result.samples {
        flat_points.extend_from_slice(&sample.position.to_array());
        source_indices.extend_from_slice(&sample.source_indices);
        group_offsets.push(source_indices.len().try_into().unwrap_or(u32::MAX));
        representative_sources.push(sample.representative_source.unwrap_or(u32::MAX));
        cells.extend(sample.cell.map(|coordinate| coordinate as f64));
    }
    Ok(WasmVoxelDownsample {
        points: flat_points,
        source_to_output: result.source_to_output,
        group_offsets,
        source_indices,
        representative_sources,
        cells,
    })
}

#[wasm_bindgen(js_name = VoxelDownsampleResult)]
pub struct WasmVoxelDownsample {
    points: Vec<f32>,
    source_to_output: Vec<u32>,
    group_offsets: Vec<u32>,
    source_indices: Vec<u32>,
    representative_sources: Vec<u32>,
    cells: Vec<f64>,
}

#[wasm_bindgen(js_class = VoxelDownsampleResult)]
impl WasmVoxelDownsample {
    pub fn points(&self) -> Vec<f32> {
        self.points.clone()
    }
    #[wasm_bindgen(js_name = sourceToOutput)]
    pub fn source_to_output(&self) -> Vec<u32> {
        self.source_to_output.clone()
    }
    #[wasm_bindgen(js_name = groupOffsets)]
    pub fn group_offsets(&self) -> Vec<u32> {
        self.group_offsets.clone()
    }
    #[wasm_bindgen(js_name = sourceIndices)]
    pub fn source_indices(&self) -> Vec<u32> {
        self.source_indices.clone()
    }
    #[wasm_bindgen(js_name = representativeSources)]
    pub fn representative_sources(&self) -> Vec<u32> {
        self.representative_sources.clone()
    }
    pub fn cells(&self) -> Vec<f64> {
        self.cells.clone()
    }
}

/// Applies a topology-explicit polygonal surface offset or open-sheet
/// thickening. `topology` is `default`, `preserve-soup`, or `strict`;
/// `preserve-soup` applies only to surface offsets because thickening has an
/// intrinsically oriented two-manifold-sheet contract.
#[wasm_bindgen(js_name = offsetMesh)]
#[allow(clippy::too_many_arguments)]
pub fn wasm_offset_mesh(
    positions: Vec<f32>,
    indices: Vec<u32>,
    operation: String,
    amount: f64,
    placement: String,
    topology: String,
    ambiguous_normals: String,
    boundary_seams: String,
    intersections: String,
) -> Result<WasmMeshOffsetResult, JsValue> {
    let mesh = mesh_from_flat_buffers(positions, indices, "offset mesh")?;
    let topology = match topology.as_str() {
        "default" => OffsetTopologyPolicy::default(),
        "preserve-soup" => OffsetTopologyPolicy {
            open_boundaries: OffsetTopologyHandling::Preserve,
            non_manifold_edges: OffsetTopologyHandling::Preserve,
            orientation_conflicts: OffsetTopologyHandling::Preserve,
            degenerate_triangles: OffsetTopologyHandling::Preserve,
            duplicate_facets: OffsetTopologyHandling::Preserve,
            disconnected_vertex_fans: OffsetTopologyHandling::Preserve,
            unreferenced_vertices: OffsetTopologyHandling::Preserve,
        },
        "strict" => OffsetTopologyPolicy {
            open_boundaries: OffsetTopologyHandling::Reject,
            non_manifold_edges: OffsetTopologyHandling::Reject,
            orientation_conflicts: OffsetTopologyHandling::Reject,
            degenerate_triangles: OffsetTopologyHandling::Reject,
            duplicate_facets: OffsetTopologyHandling::Reject,
            disconnected_vertex_fans: OffsetTopologyHandling::Reject,
            unreferenced_vertices: OffsetTopologyHandling::Reject,
        },
        _ => {
            return Err(js_error(
                "offset topology must be default, preserve-soup, or strict",
            ));
        }
    };
    let ambiguous_normals = match ambiguous_normals.as_str() {
        "reject" => AmbiguousOffsetNormalPolicy::Reject,
        "keep" => AmbiguousOffsetNormalPolicy::KeepVertex,
        _ => return Err(js_error("ambiguous normals must be reject or keep")),
    };
    let boundary_wall_seams = match boundary_seams.as_str() {
        "shared" => BoundaryWallSeamPolicy::ShareLayerVertices,
        "hard" => BoundaryWallSeamPolicy::DuplicateBoundaryVertices,
        _ => return Err(js_error("boundary seams must be shared or hard")),
    };
    let intersections = match intersections.as_str() {
        "unchecked" => OffsetIntersectionPolicy::Unchecked,
        "diagnose" => OffsetIntersectionPolicy::DiagnoseExact,
        "reject" => OffsetIntersectionPolicy::RejectExact,
        "diagnose-boxes" => OffsetIntersectionPolicy::DiagnosePotential,
        "reject-boxes" => OffsetIntersectionPolicy::RejectPotential,
        _ => {
            return Err(js_error(
                "offset intersections must be unchecked, diagnose, reject, diagnose-boxes, or reject-boxes",
            ));
        }
    };
    let placement = match placement.as_str() {
        "centered" => ShellPlacement::Centered,
        "positive" => ShellPlacement::Positive,
        "negative" => ShellPlacement::Negative,
        _ => {
            return Err(js_error(
                "shell placement must be centered, positive, or negative",
            ));
        }
    };
    let operation = match operation.as_str() {
        "surface" => OffsetOperation::Surface { distance: amount },
        "thicken" => OffsetOperation::ThickenOpenSheets {
            thickness: amount,
            placement,
        },
        _ => return Err(js_error("offset operation must be surface or thicken")),
    };
    let result = offset_mesh(
        &mesh,
        operation,
        MeshOffsetOptions {
            topology,
            ambiguous_normals,
            boundary_wall_seams,
            intersections,
            ..MeshOffsetOptions::default()
        },
    )
    .map_err(|error| js_error(error.to_string()))?;
    WasmMeshOffsetResult::new(result)
}

/// CPU-materialized offset mesh plus complete source-index provenance and
/// topology/embedding diagnostics.
#[wasm_bindgen(js_name = MeshOffsetResult)]
pub struct WasmMeshOffsetResult {
    positions: Vec<f32>,
    indices: Vec<u32>,
    vertex_sources: Vec<u32>,
    vertex_roles: Vec<u8>,
    triangle_sources: Vec<u32>,
    triangle_roles: Vec<u8>,
    wall_source_edges: Vec<u32>,
    ambiguous_normal_vertices: Vec<u32>,
    fixed_ambiguous_vertices: Vec<u32>,
    potential_pairs: Vec<u32>,
    exact_intersections: Vec<u32>,
    degenerate_triangles: Vec<u32>,
    embedding_status: &'static str,
    candidate_pair_tests: u32,
    ignored_index_adjacent_pairs: u32,
    f64_degenerate_triangles: u32,
    exact_coordinate_duplicate_facets: u32,
    disconnected_vertex_fans: u32,
    boundary_vertices: u32,
    boundary_junction_vertices: u32,
    referenced_components: u32,
    closed_referenced_components: u32,
    moved_vertices: u32,
    indexed_topology_preserved: bool,
    topology_before: crater::TopologyReport,
    topology_after: crater::TopologyReport,
}

impl WasmMeshOffsetResult {
    fn new(result: crater::offset::MeshOffsetResult) -> Result<Self, JsValue> {
        let report = result.report;
        let position_scalars = checked_wasm_product(result.mesh.vertex_count(), 3, "positions")?;
        let mut positions = Vec::new();
        try_reserve_wasm(&mut positions, position_scalars, "offset positions")?;
        for position in result.mesh.vertices() {
            positions.extend_from_slice(position);
        }
        let index_scalars = checked_wasm_product(result.mesh.triangle_count(), 3, "indices")?;
        let mut indices = Vec::new();
        try_reserve_wasm(&mut indices, index_scalars, "offset indices")?;
        for triangle in result.mesh.triangles() {
            indices.extend_from_slice(triangle);
        }
        let mut vertex_sources = Vec::new();
        let mut vertex_roles = Vec::new();
        try_reserve_wasm(
            &mut vertex_sources,
            report.vertex_provenance.len(),
            "offset vertex sources",
        )?;
        try_reserve_wasm(
            &mut vertex_roles,
            report.vertex_provenance.len(),
            "offset vertex roles",
        )?;
        for provenance in report.vertex_provenance {
            vertex_sources.push(provenance.source_vertex);
            vertex_roles.push(match provenance.role {
                OffsetVertexRole::Surface => 0,
                OffsetVertexRole::PositiveLayer => 1,
                OffsetVertexRole::NegativeLayer => 2,
                OffsetVertexRole::PositiveWallRail => 3,
                OffsetVertexRole::NegativeWallRail => 4,
            });
        }
        let mut triangle_sources = Vec::new();
        let mut triangle_roles = Vec::new();
        let mut wall_source_edges = Vec::new();
        try_reserve_wasm(
            &mut triangle_sources,
            report.triangle_provenance.len(),
            "offset triangle sources",
        )?;
        try_reserve_wasm(
            &mut triangle_roles,
            report.triangle_provenance.len(),
            "offset triangle roles",
        )?;
        let wall_source_scalars =
            checked_wasm_product(report.triangle_provenance.len(), 2, "wall source edges")?;
        try_reserve_wasm(
            &mut wall_source_edges,
            wall_source_scalars,
            "offset wall source edges",
        )?;
        for provenance in report.triangle_provenance {
            triangle_sources.push(provenance.source_triangle);
            let (role, edge) = match provenance.role {
                OffsetTriangleRole::Surface => (0, [u32::MAX; 2]),
                OffsetTriangleRole::PositiveLayer => (1, [u32::MAX; 2]),
                OffsetTriangleRole::NegativeLayer => (2, [u32::MAX; 2]),
                OffsetTriangleRole::BoundaryWallFirst { source_edge } => (3, source_edge),
                OffsetTriangleRole::BoundaryWallSecond { source_edge } => (4, source_edge),
            };
            triangle_roles.push(role);
            wall_source_edges.extend_from_slice(&edge);
        }
        let potential_pair_scalars = checked_wasm_product(
            report.embedding.potential_pairs.len(),
            2,
            "potential intersection pairs",
        )?;
        let mut potential_pairs = Vec::new();
        try_reserve_wasm(
            &mut potential_pairs,
            potential_pair_scalars,
            "offset potential intersection pairs",
        )?;
        for pair in report.embedding.potential_pairs {
            potential_pairs.extend_from_slice(&[pair.triangle_a, pair.triangle_b]);
        }
        let exact_scalars = checked_wasm_product(
            report.embedding.intersections.len(),
            3,
            "exact intersection pairs",
        )?;
        let mut exact_intersections = Vec::new();
        try_reserve_wasm(
            &mut exact_intersections,
            exact_scalars,
            "offset exact intersection pairs",
        )?;
        for contact in &report.embedding.intersections {
            exact_intersections.extend_from_slice(&[
                contact.triangle_a,
                contact.triangle_b,
                match contact.kind {
                    OffsetIntersectionKind::Crossing => 0,
                    OffsetIntersectionKind::DegenerateContact => 1,
                    OffsetIntersectionKind::SharedCornerOverlap => 2,
                    OffsetIntersectionKind::SharedEdgeFold => 3,
                    OffsetIntersectionKind::CoincidentFacets => 4,
                },
            ]);
        }
        let degenerate_triangles = report.embedding.degenerate_triangles.clone();
        Ok(Self {
            positions,
            indices,
            vertex_sources,
            vertex_roles,
            triangle_sources,
            triangle_roles,
            wall_source_edges,
            ambiguous_normal_vertices: report.input.ambiguous_normal_vertices,
            fixed_ambiguous_vertices: report.fixed_ambiguous_vertices,
            potential_pairs,
            exact_intersections,
            degenerate_triangles,
            embedding_status: match report.embedding.status {
                OffsetEmbeddingStatus::Unchecked => "unchecked",
                OffsetEmbeddingStatus::NonAdjacentAabbsDisjoint => "aabbs-disjoint",
                OffsetEmbeddingStatus::PotentialNonAdjacentIntersections => {
                    "potential-intersections"
                }
                OffsetEmbeddingStatus::ExactlyEmbedded => "embedded",
                OffsetEmbeddingStatus::NotEmbedded => "not-embedded",
            },
            candidate_pair_tests: saturating_u32(report.embedding.candidate_pair_tests),
            ignored_index_adjacent_pairs: saturating_u32(
                report.embedding.ignored_index_adjacent_pairs,
            ),
            f64_degenerate_triangles: saturating_u32(report.input.f64_degenerate_triangles),
            exact_coordinate_duplicate_facets: saturating_u32(
                report.input.exact_coordinate_duplicate_facets,
            ),
            disconnected_vertex_fans: saturating_u32(report.input.disconnected_vertex_fans),
            boundary_vertices: saturating_u32(report.input.boundary_vertices),
            boundary_junction_vertices: saturating_u32(report.input.boundary_junction_vertices),
            referenced_components: saturating_u32(report.input.referenced_components),
            closed_referenced_components: saturating_u32(report.input.closed_referenced_components),
            moved_vertices: report.moved_vertices.try_into().unwrap_or(u32::MAX),
            indexed_topology_preserved: report.indexed_topology_preserved,
            topology_before: report.topology_before,
            topology_after: report.topology_after,
        })
    }
}

#[wasm_bindgen(js_class = MeshOffsetResult)]
impl WasmMeshOffsetResult {
    pub fn positions(&self) -> Vec<f32> {
        self.positions.clone()
    }
    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }
    #[wasm_bindgen(js_name = vertexSources)]
    pub fn vertex_sources(&self) -> Vec<u32> {
        self.vertex_sources.clone()
    }
    /// `0=surface, 1=positive, 2=negative, 3=positive wall, 4=negative wall`.
    #[wasm_bindgen(js_name = vertexRoles)]
    pub fn vertex_roles(&self) -> Vec<u8> {
        self.vertex_roles.clone()
    }
    #[wasm_bindgen(js_name = triangleSources)]
    pub fn triangle_sources(&self) -> Vec<u32> {
        self.triangle_sources.clone()
    }
    /// `0=surface, 1=positive, 2=negative, 3/4=the two wall triangles`.
    #[wasm_bindgen(js_name = triangleRoles)]
    pub fn triangle_roles(&self) -> Vec<u8> {
        self.triangle_roles.clone()
    }
    /// Packed source edge per triangle; non-wall facets use `u32::MAX` twice.
    #[wasm_bindgen(js_name = wallSourceEdges)]
    pub fn wall_source_edges(&self) -> Vec<u32> {
        self.wall_source_edges.clone()
    }
    /// Source vertices whose indexed incident normals cancel or cannot be
    /// determined. Surface offsets may reject these or keep them fixed.
    #[wasm_bindgen(js_name = ambiguousNormalVertices)]
    pub fn ambiguous_normal_vertices(&self) -> Vec<u32> {
        self.ambiguous_normal_vertices.clone()
    }
    #[wasm_bindgen(js_name = fixedAmbiguousVertices)]
    pub fn fixed_ambiguous_vertices(&self) -> Vec<u32> {
        self.fixed_ambiguous_vertices.clone()
    }
    /// Packed conservative triangle pairs. These are AABB candidates, not an
    /// exact self-intersection claim.
    #[wasm_bindgen(js_name = potentialPairs)]
    pub fn potential_pairs(&self) -> Vec<u32> {
        self.potential_pairs.clone()
    }
    /// Packed exact contacts `[triangle_a, triangle_b, kind]` of the exact
    /// check, ascending. Kinds: 0 crossing, 1 degenerate contact (touching
    /// or coplanar), 2 shared-corner overlap, 3 shared-edge fold,
    /// 4 coincident facets.
    #[wasm_bindgen(js_name = exactIntersections)]
    pub fn exact_intersections(&self) -> Vec<u32> {
        self.exact_intersections.clone()
    }
    /// Exactly degenerate output triangles found by the exact check.
    #[wasm_bindgen(js_name = degenerateTriangles)]
    pub fn degenerate_triangles(&self) -> Vec<u32> {
        self.degenerate_triangles.clone()
    }
    #[wasm_bindgen(getter, js_name = embeddingStatus)]
    pub fn embedding_status(&self) -> String {
        self.embedding_status.to_owned()
    }
    #[wasm_bindgen(getter, js_name = candidatePairTests)]
    pub fn candidate_pair_tests(&self) -> u32 {
        self.candidate_pair_tests
    }
    #[wasm_bindgen(getter, js_name = ignoredIndexAdjacentPairs)]
    pub fn ignored_index_adjacent_pairs(&self) -> u32 {
        self.ignored_index_adjacent_pairs
    }
    #[wasm_bindgen(getter, js_name = f64DegenerateTriangles)]
    pub fn f64_degenerate_triangles(&self) -> u32 {
        self.f64_degenerate_triangles
    }
    #[wasm_bindgen(getter, js_name = exactCoordinateDuplicateFacets)]
    pub fn exact_coordinate_duplicate_facets(&self) -> u32 {
        self.exact_coordinate_duplicate_facets
    }
    #[wasm_bindgen(getter, js_name = disconnectedVertexFans)]
    pub fn disconnected_vertex_fans(&self) -> u32 {
        self.disconnected_vertex_fans
    }
    #[wasm_bindgen(getter, js_name = boundaryVertices)]
    pub fn boundary_vertices(&self) -> u32 {
        self.boundary_vertices
    }
    #[wasm_bindgen(getter, js_name = boundaryJunctionVertices)]
    pub fn boundary_junction_vertices(&self) -> u32 {
        self.boundary_junction_vertices
    }
    #[wasm_bindgen(getter, js_name = referencedComponents)]
    pub fn referenced_components(&self) -> u32 {
        self.referenced_components
    }
    #[wasm_bindgen(getter, js_name = closedReferencedComponents)]
    pub fn closed_referenced_components(&self) -> u32 {
        self.closed_referenced_components
    }
    #[wasm_bindgen(getter, js_name = movedVertices)]
    pub fn moved_vertices(&self) -> u32 {
        self.moved_vertices
    }
    #[wasm_bindgen(getter, js_name = indexedTopologyPreserved)]
    pub fn indexed_topology_preserved(&self) -> bool {
        self.indexed_topology_preserved
    }
    #[wasm_bindgen(getter, js_name = boundaryEdgesBefore)]
    pub fn boundary_edges_before(&self) -> u32 {
        saturating_u32(self.topology_before.boundary_edges)
    }
    #[wasm_bindgen(getter, js_name = boundaryEdgesAfter)]
    pub fn boundary_edges_after(&self) -> u32 {
        saturating_u32(self.topology_after.boundary_edges)
    }
    #[wasm_bindgen(getter, js_name = nonManifoldEdgesBefore)]
    pub fn non_manifold_edges_before(&self) -> u32 {
        saturating_u32(self.topology_before.non_manifold_edges)
    }
    #[wasm_bindgen(getter, js_name = nonManifoldEdgesAfter)]
    pub fn non_manifold_edges_after(&self) -> u32 {
        saturating_u32(self.topology_after.non_manifold_edges)
    }
    #[wasm_bindgen(getter, js_name = orientationConflictsBefore)]
    pub fn orientation_conflicts_before(&self) -> u32 {
        saturating_u32(self.topology_before.orientation_conflicts)
    }
    #[wasm_bindgen(getter, js_name = orientationConflictsAfter)]
    pub fn orientation_conflicts_after(&self) -> u32 {
        saturating_u32(self.topology_after.orientation_conflicts)
    }
    #[wasm_bindgen(getter, js_name = degenerateTrianglesBefore)]
    pub fn degenerate_triangles_before(&self) -> u32 {
        saturating_u32(self.topology_before.degenerate_triangles)
    }
    #[wasm_bindgen(getter, js_name = degenerateTrianglesAfter)]
    pub fn degenerate_triangles_after(&self) -> u32 {
        saturating_u32(self.topology_after.degenerate_triangles)
    }
    #[wasm_bindgen(getter, js_name = signedVolumeBefore)]
    pub fn signed_volume_before(&self) -> f64 {
        self.topology_before.signed_volume
    }
    #[wasm_bindgen(getter, js_name = signedVolumeAfter)]
    pub fn signed_volume_after(&self) -> f64 {
        self.topology_after.signed_volume
    }
}

impl DemoScale {
    fn parse(value: &str) -> Result<Self, JsValue> {
        match value {
            "small" => Ok(Self::Small),
            "medium" => Ok(Self::Medium),
            "huge" => Ok(Self::Huge),
            "giant" => Ok(Self::Giant),
            "real-rock" => Ok(Self::RealRock),
            _ => Err(js_error(format!("unknown scale '{value}'"))),
        }
    }

    fn parameters(self) -> (u32, u32, u32) {
        match self {
            Self::Small => (32, 16, 32),
            Self::Medium => (160, 96, 64),
            Self::Huge => (512, 512, 128),
            Self::Giant => (1_152, 1_152, 192),
            Self::RealRock => (128, 64, 96),
        }
    }

    fn cutter_radius(self) -> f32 {
        match self {
            Self::RealRock => 0.62,
            _ => 0.82,
        }
    }
}

fn parse_operation(value: &str) -> Result<BooleanOperation, JsValue> {
    match value {
        "union" => Ok(BooleanOperation::Union),
        "difference" => Ok(BooleanOperation::Difference),
        "intersection" => Ok(BooleanOperation::Intersection),
        _ => Err(js_error(format!("unknown operation '{value}'"))),
    }
}

fn parse_backend(value: &str) -> Result<Backend, JsValue> {
    match value {
        "auto" => Ok(Backend::Auto),
        "gpu" => Ok(Backend::Gpu),
        "cpu" => Ok(Backend::Cpu),
        _ => Err(js_error(format!("unknown backend '{value}'"))),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn visual_depth_layers_per_face(scale: &str) -> usize {
    if scale == "real-rock"
        || scale == "lion"
        || scale == "tyrannosaurus"
        || scale.starts_with("triceratops-frame-")
    {
        4
    } else {
        2
    }
}

/// Persistent worker-side engine. Meshes, BVHs, packed scenes, and invariant
/// fields survive across calls, which is the architecture used by the live UI.
#[wasm_bindgen]
pub struct DemoEngine {
    engine: GpuEngine,
    fixtures: RefCell<FixtureCache>,
    #[cfg(target_arch = "wasm32")]
    preview: RefCell<Option<preview::PreviewRenderer>>,
    #[cfg(target_arch = "wasm32")]
    preview_mesh: RefCell<Option<GpuResidentSurfaceMesh>>,
    #[cfg(target_arch = "wasm32")]
    visual_preview_scene: RefCell<Option<VisualPreviewScene>>,
}

#[wasm_bindgen]
impl DemoEngine {
    /// Creates the persistent demo engine. Optional controls are reserved for
    /// same-module browser A/B tests. Surface compaction and leaf-ordered BVH
    /// triangles default on; direct mapped extraction defaults off because it
    /// is a memory, not speed, mode.
    #[wasm_bindgen(js_name = create)]
    pub async fn create(
        gpu_surface_cell_mask: Option<bool>,
        gpu_direct_mapped_extraction: Option<bool>,
        gpu_compact_surface_readback: Option<bool>,
        gpu_bvh_leaf_triangle_packing: Option<bool>,
        gpu_preview_triangle_soup: Option<bool>,
        sorted_validation: Option<bool>,
    ) -> Result<DemoEngine, JsValue> {
        console_error_panic_hook::set_once();
        let engine = GpuEngine::builder()
            .cpu_threads(1)
            .gpu_surface_cell_mask(gpu_surface_cell_mask.unwrap_or(true))
            .gpu_direct_mapped_extraction(gpu_direct_mapped_extraction.unwrap_or(false))
            .gpu_compact_surface_readback(gpu_compact_surface_readback.unwrap_or(false))
            .gpu_bvh_leaf_triangle_packing(gpu_bvh_leaf_triangle_packing.unwrap_or(true))
            .gpu_preview_triangle_soup(gpu_preview_triangle_soup.unwrap_or(true))
            .sorted_validation(sorted_validation.unwrap_or(false))
            .build()
            .await
            .map_err(|error| js_error(error.to_string()))?;
        Ok(Self {
            engine,
            fixtures: RefCell::new(HashMap::new()),
            #[cfg(target_arch = "wasm32")]
            preview: RefCell::new(None),
            #[cfg(target_arch = "wasm32")]
            preview_mesh: RefCell::new(None),
            #[cfg(target_arch = "wasm32")]
            visual_preview_scene: RefCell::new(None),
        })
    }

    #[wasm_bindgen(getter, js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        self.engine.adapter_info().name.clone()
    }

    #[wasm_bindgen(getter, js_name = adapterBackend)]
    pub fn adapter_backend(&self) -> String {
        self.engine.adapter_info().backend.clone()
    }

    #[wasm_bindgen(js_name = clearCache)]
    pub fn clear_cache(&self) {
        self.engine.clear_cache();
    }

    #[wasm_bindgen(js_name = clearGpuCache)]
    pub fn clear_gpu_cache(&self) {
        self.engine.clear_gpu_cache();
    }

    #[wasm_bindgen(js_name = clearResultCache)]
    pub fn clear_result_cache(&self) {
        self.engine.clear_result_cache();
    }

    /// Re-establishes immutable CPU/GPU input residency for a fixture and
    /// reports that preparation independently from the following Boolean.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = prepareFixtureInputs)]
    pub fn prepare_fixture_inputs(&self, name: String) -> Result<f64, JsValue> {
        let started = Instant::now();
        let fixture = self.fixture(&name)?;
        self.engine
            .prepare_surface_inputs(&fixture.a, &fixture.b)
            .map_err(|error| js_error(error.to_string()))?;
        Ok(milliseconds(started.elapsed()))
    }

    /// Registers the pinned real-world demo mesh after the Worker has fetched
    /// its geometry asset. The source is centered and normalized exactly like
    /// the native real-mesh benchmark before the deterministic sphere is made.
    #[wasm_bindgen(js_name = registerRealRock)]
    pub fn register_real_rock(
        &self,
        positions: Vec<f32>,
        indices: Vec<u32>,
    ) -> Result<(), JsValue> {
        let (_, _, resolution) = DemoScale::RealRock.parameters();
        self.register_fixture(
            "real-rock".to_owned(),
            positions,
            indices,
            resolution,
            DemoScale::RealRock.cutter_radius(),
        )
    }

    /// Registers a named real-world fixture. Custom fixtures share the same
    /// persistent engine, BVH, packed-scene, field, and scratch caches as the
    /// generated benchmark scales.
    #[wasm_bindgen(js_name = registerFixture)]
    pub fn register_fixture(
        &self,
        name: String,
        positions: Vec<f32>,
        indices: Vec<u32>,
        resolution: u32,
        cutter_radius: f32,
    ) -> Result<(), JsValue> {
        if name.is_empty() {
            return Err(js_error("fixture name must not be empty"));
        }
        if matches!(name.as_str(), "small" | "medium" | "huge" | "giant") {
            return Err(js_error(format!(
                "fixture name '{name}' is reserved for a generated benchmark scale"
            )));
        }
        if !(16..=512).contains(&resolution) {
            return Err(js_error("fixture resolution must be between 16 and 512"));
        }
        if !cutter_radius.is_finite() || cutter_radius <= 0.0 {
            return Err(js_error(
                "fixture cutter radius must be finite and positive",
            ));
        }
        let vertices = positions
            .chunks_exact(3)
            .map(|position| [position[0], position[1], position[2]])
            .collect::<Vec<_>>();
        if vertices.len() * 3 != positions.len() {
            return Err(js_error("fixture positions must contain xyz triples"));
        }
        let triangles = indices
            .chunks_exact(3)
            .map(|triangle| [triangle[0], triangle[1], triangle[2]])
            .collect::<Vec<_>>();
        if triangles.len() * 3 != indices.len() {
            return Err(js_error("fixture indices must contain triangle triples"));
        }
        let source = Mesh::new(vertices, triangles).map_err(|error| js_error(error.to_string()))?;
        let cutter = make_default_cutter(cutter_radius).map_err(|error| js_error(error.to_string()))?;
        self.register_pair(name, source, resolution, cutter, cutter_radius)
    }

    /// `registerFixture` with any closed cutter mesh in place of the default
    /// sphere: `cutter_positions`/`cutter_indices` in the part's normalised
    /// space (longest extent 2), centred on the tool's origin. `wire_radius`
    /// sizes the preview's tool guide (0 hides it).
    #[wasm_bindgen(js_name = registerFixtureWithCutter)]
    #[allow(clippy::too_many_arguments)]
    pub fn register_fixture_with_cutter(
        &self,
        name: String,
        positions: Vec<f32>,
        indices: Vec<u32>,
        resolution: u32,
        cutter_positions: Vec<f32>,
        cutter_indices: Vec<u32>,
        wire_radius: f32,
    ) -> Result<(), JsValue> {
        if name.is_empty() {
            return Err(js_error("fixture name must not be empty"));
        }
        if matches!(name.as_str(), "small" | "medium" | "huge" | "giant") {
            return Err(js_error(format!(
                "fixture name '{name}' is reserved for a generated benchmark scale"
            )));
        }
        if !(16..=512).contains(&resolution) {
            return Err(js_error("fixture resolution must be between 16 and 512"));
        }
        let source = mesh_from_flat_buffers(positions, indices, "fixture")?;
        let cutter = mesh_from_flat_buffers(cutter_positions, cutter_indices, "cutter")?;
        let wire_radius = if wire_radius.is_finite() { wire_radius.max(0.0) } else { 0.0 };
        self.register_pair(name, source, resolution, cutter, wire_radius)
    }

    fn register_pair(
        &self,
        name: String,
        source: Mesh,
        resolution: u32,
        cutter: Mesh,
        cutter_radius: f32,
    ) -> Result<(), JsValue> {
        let a = Rc::new(
            normalize_longest_extent(&source, 2.0).map_err(|error| js_error(error.to_string()))?,
        );
        let b = Rc::new(cutter);
        // Registration is the import boundary. Build immutable acceleration
        // data in the Worker now so the first visible Boolean is a cold
        // operation over prepared inputs, not an import-time BVH build.
        self.engine
            .prepare_surface_inputs(&a, &b)
            .map_err(|error| js_error(error.to_string()))?;
        self.fixtures.borrow_mut().insert(
            name,
            FixturePair {
                a,
                b,
                resolution,
                cutter_radius,
            },
        );
        Ok(())
    }

    pub async fn compute(
        &self,
        scale: String,
        operation: String,
        backend: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
    ) -> Result<DemoOutput, JsValue> {
        let operation = parse_operation(&operation)?;
        let backend = parse_backend(&backend)?;
        let fixture = self.fixture(&scale)?;
        let tool_position = Vec3::new(tool_x, tool_y, tool_z);
        let result = self
            .engine
            .boolean_instances(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, tool_position),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Surface,
                    operation,
                    backend,
                    resolution: fixture.resolution,
                    ..BooleanRequest::default()
                },
            )
            .await
            .map_err(|error| js_error(error.to_string()))?;

        Ok(DemoOutput::from_result(
            result,
            tool_position,
            fixture.cutter_radius,
        ))
    }

    /// Compute the exact CPU-visible mesh and draw those same indexed arrays
    /// with the shared wgpu viewport renderer.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = computeAndRender)]
    pub async fn compute_and_render(
        &self,
        scale: String,
        operation: String,
        backend: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
    ) -> Result<DemoOutput, JsValue> {
        let operation = parse_operation(&operation)?;
        let backend = parse_backend(&backend)?;
        let fixture = self.fixture(&scale)?;
        let tool_position = Vec3::new(tool_x, tool_y, tool_z);
        let result = self
            .engine
            .boolean_instances(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, tool_position),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Surface,
                    operation,
                    backend,
                    resolution: fixture.resolution,
                    ..BooleanRequest::default()
                },
            )
            .await
            .map_err(|error| js_error(error.to_string()))?;
        self.preview_mesh.borrow_mut().take();
        self.visual_preview_scene.borrow_mut().take();
        if let Some(renderer) = self.preview.borrow_mut().as_mut() {
            renderer
                .render_cpu(
                    &self.engine,
                    &result.mesh,
                    result.triangle_provenance.as_deref(),
                    operation,
                    tool_position,
                    fixture.cutter_radius,
                )
                .map_err(js_error)?;
        }
        Ok(DemoOutput::from_rendered_result(result))
    }

    /// Submit one transform tick without reading the composed field back.
    /// The returned handle keeps the latest field resident until explicitly
    /// materialized or dropped by the worker.
    #[wasm_bindgen(js_name = dispatchResident)]
    pub async fn dispatch_resident(
        &self,
        scale: String,
        operation: String,
        backend: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
    ) -> Result<DemoResidentField, JsValue> {
        let operation = parse_operation(&operation)?;
        let backend = parse_backend(&backend)?;
        let fixture = self.fixture(&scale)?;
        let tool_position = Vec3::new(tool_x, tool_y, tool_z);
        let resident = self
            .engine
            .dispatch_resident_instances(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, tool_position),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Field,
                    operation,
                    backend,
                    resolution: fixture.resolution,
                    ..BooleanRequest::default()
                },
            )
            .await
            .map_err(|error| js_error(error.to_string()))?;

        Ok(DemoResidentField::new(
            resident,
            tool_position,
            fixture.cutter_radius,
        ))
    }

    /// Consume the retained GPU field and return the same validated indexed
    /// mesh payload used by the ordinary live Boolean path.
    #[wasm_bindgen(js_name = materializeResident)]
    pub async fn materialize_resident(
        &self,
        resident: &mut DemoResidentField,
    ) -> Result<DemoOutput, JsValue> {
        let field = resident
            .inner
            .take()
            .ok_or_else(|| js_error("resident field has already been materialized"))?;
        let result = self
            .engine
            .materialize_resident(field)
            .await
            .map_err(|error| js_error(error.to_string()))?;
        Ok(DemoOutput::from_result(
            result,
            resident.tool_position,
            resident.cutter_radius,
        ))
    }

    /// Consume a retained field, emit the final indexed mesh on the GPU, and
    /// read back those render buffers instead of the scalar field.
    #[wasm_bindgen(js_name = materializeRenderResident)]
    pub async fn materialize_render_resident(
        &self,
        resident: &mut DemoResidentField,
    ) -> Result<DemoOutput, JsValue> {
        let field = resident
            .inner
            .take()
            .ok_or_else(|| js_error("resident field has already been materialized"))?;
        let render = self
            .engine
            .prepare_render_mesh(field)
            .map_err(|error| js_error(error.to_string()))?;
        let result = self
            .engine
            .materialize_render_mesh(render)
            .await
            .map_err(|error| js_error(error.to_string()))?;
        Ok(DemoOutput::from_result(
            result,
            resident.tool_position,
            resident.cutter_radius,
        ))
    }

    /// Attach a Worker-owned OffscreenCanvas to the same wgpu device that owns
    /// Boolean buffers. The canvas never receives CPU mesh arrays.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = attachPreviewCanvas)]
    pub async fn attach_preview_canvas(
        &self,
        canvas: web_sys::OffscreenCanvas,
        width: u32,
        height: u32,
    ) -> Result<(), JsValue> {
        let validation_scope = self
            .engine
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer =
            preview::PreviewRenderer::new(&self.engine, canvas, width, height).map_err(js_error)?;
        if let Some(error) = validation_scope.pop().await {
            return Err(js_error(format!(
                "GPU preview pipeline validation failed: {error}"
            )));
        }
        self.preview.replace(Some(renderer));
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = resizePreview)]
    pub fn resize_preview(&self, width: u32, height: u32) -> Result<(), JsValue> {
        let mut preview = self.preview.borrow_mut();
        let renderer = preview
            .as_mut()
            .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
        renderer.resize(&self.engine, width, height);
        if let Some(scene) = self.visual_preview_scene.borrow().clone() {
            renderer
                .render_raster_csg(
                    &self.engine,
                    &scene.a,
                    &scene.b,
                    scene.operation,
                    scene.tool_position,
                    scene.cutter_radius,
                    scene.depth_layers_per_face,
                )
                .map_err(js_error)?;
        } else {
            let mesh = self.preview_mesh.borrow();
            renderer
                .redraw(&self.engine, mesh.as_ref())
                .map_err(js_error)?;
        }
        Ok(())
    }

    /// Sets the preview colours, RGB in 0..=1 as written to the canvas:
    /// `background`, `body` (operand A) and `tool` (operand B: the cutter
    /// and the surfaces it cuts). Takes effect on the next frame. Channels are
    /// 0..=1 (night shading), or 1..=2 for day plaster: colour = 1 + albedo.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = setPreviewStyle)]
    pub fn set_preview_style(
        &self,
        background: Vec<f32>,
        body: Vec<f32>,
        tool: Vec<f32>,
    ) -> Result<(), JsValue> {
        let rgb = |v: &[f32], label: &str| -> Result<[f32; 3], JsValue> {
            let c: [f32; 3] = v
                .try_into()
                .map_err(|_| js_error(format!("{label} must have 3 RGB values")))?;
            if c.iter().all(|x| x.is_finite() && (0.0..=2.0).contains(x)) {
                Ok(c)
            } else {
                Err(js_error(format!("{label} values must be in 0..=2")))
            }
        };
        let [r, g, b] = rgb(&background, "background")?;
        let a = rgb(&body, "body")?;
        let t = rgb(&tool, "tool")?;
        let mut preview = self.preview.borrow_mut();
        let renderer = preview
            .as_mut()
            .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
        renderer.set_style(preview::PreviewStyle {
            background: [r as f64, g as f64, b as f64],
            mesh_a: [a[0], a[1], a[2], 1.0],
            mesh_b: [t[0], t[1], t[2], 1.0],
        });
        Ok(())
    }

    /// Replaces the preview's tool guide (a unit wire sphere scaled by the
    /// cutter radius) with any wire: `segments` holds xyz endpoint pairs in
    /// the cutter's own space, scaled by the fixture's `wire_radius` (pass 1
    /// for segments already in model units). Empty restores the sphere.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = setPreviewToolWire)]
    pub fn set_preview_tool_wire(&self, segments: Vec<f32>) -> Result<(), JsValue> {
        if segments.len() % 6 != 0 || segments.iter().any(|v| !v.is_finite()) {
            return Err(js_error("tool wire must be finite xyz endpoint pairs"));
        }
        let mut preview = self.preview.borrow_mut();
        let renderer = preview
            .as_mut()
            .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
        let vertices = segments
            .chunks_exact(3)
            .map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<_>>();
        renderer.set_tool_wire(&self.engine, &vertices);
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = setPreviewCamera)]
    pub fn set_preview_camera(
        &self,
        eye_x: f32,
        eye_y: f32,
        eye_z: f32,
        target_x: f32,
        target_y: f32,
        target_z: f32,
    ) -> Result<(), JsValue> {
        let eye = Vec3::new(eye_x, eye_y, eye_z);
        let target = Vec3::new(target_x, target_y, target_z);
        if !eye.is_finite() || !target.is_finite() || eye.distance_squared(target) < 0.01 {
            return Err(js_error(
                "preview camera must contain finite, separated points",
            ));
        }
        let mut preview = self.preview.borrow_mut();
        let renderer = preview
            .as_mut()
            .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
        renderer.set_camera(eye, target);
        if let Some(scene) = self.visual_preview_scene.borrow().clone() {
            renderer
                .render_raster_csg(
                    &self.engine,
                    &scene.a,
                    &scene.b,
                    scene.operation,
                    scene.tool_position,
                    scene.cutter_radius,
                    scene.depth_layers_per_face,
                )
                .map_err(js_error)
        } else {
            let mesh = self.preview_mesh.borrow();
            renderer
                .redraw(&self.engine, mesh.as_ref())
                .map_err(js_error)
        }
    }

    /// Borrow the latest exact cut for a full readback without invalidating redraw.
    /// The caller must finish copying before submitting another cut.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = previewBuffers)]
    pub fn preview_buffers(&self) -> Result<JsValue, JsValue> {
        crate::surface_preview_buffers(
            &self.engine,
            self.preview_mesh.borrow().as_ref(),
        )
    }

    /// Let the website time a completed preview without reading the surface back.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = waitForPreview)]
    pub async fn wait_for_preview(&self) -> Result<(), JsValue> {
        let (sender, receiver) = futures_channel::oneshot::channel();
        self.engine.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        receiver.await.map_err(|_| js_error("GPU preview completion callback was dropped"))
    }

    /// Compute and draw the exact triangle-surface result from render-ready
    /// GPU buffers. The output mesh remains resident until a later frame
    /// replaces it; this path never reads output geometry back from the GPU.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = renderPreview)]
    pub async fn render_preview(
        &self,
        scale: String,
        operation: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
    ) -> Result<DemoPreviewOutput, JsValue> {
        let operation = parse_operation(&operation)?;
        let fixture = self.fixture(&scale)?;
        let tool_position = Vec3::new(tool_x, tool_y, tool_z);
        let render_mesh = self
            .engine
            .prepare_surface_preview_instances(
                MeshInstance::new(&fixture.a),
                MeshInstance::translated(&fixture.b, tool_position),
                BooleanRequest {
                    algorithm: crater::BooleanAlgorithm::Surface,
                    operation,
                    backend: Backend::Gpu,
                    resolution: fixture.resolution,
                    ..BooleanRequest::default()
                },
            )
            .await
            .map_err(|error| js_error(error.to_string()))?;
        {
            let mut preview = self.preview.borrow_mut();
            let renderer = preview
                .as_mut()
                .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
            renderer
                .render_surface(
                    &self.engine,
                    &render_mesh,
                    operation,
                    tool_position,
                    fixture.cutter_radius,
                )
                .map_err(js_error)?;
        }
        let output = DemoPreviewOutput::from_surface(&render_mesh);
        self.visual_preview_scene.borrow_mut().take();
        self.preview_mesh.replace(Some(render_mesh));
        Ok(output)
    }

    /// Draw a Boolean directly from operand depth intervals without creating
    /// an output triangle mesh. This experimental image-space lane keeps two
    /// ordered entry/exit intervals per procedural operand ray and adaptively
    /// raises that to four for scanned, multi-part fixtures. It stays separate
    /// from `renderPreview` because it does not materialize a surface result.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = renderVisualPreview)]
    pub async fn render_visual_preview(
        &self,
        scale: String,
        operation: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
    ) -> Result<DemoVisualPreviewOutput, JsValue> {
        let operation = parse_operation(&operation)?;
        let depth_layers_per_face = visual_depth_layers_per_face(&scale);
        let fixture = self.fixture(&scale)?;
        let tool_position = Vec3::new(tool_x, tool_y, tool_z);
        let started = Instant::now();
        {
            let mut preview = self.preview.borrow_mut();
            let renderer = preview
                .as_mut()
                .ok_or_else(|| js_error("GPU Preview canvas is not attached"))?;
            renderer
                .render_raster_csg(
                    &self.engine,
                    &fixture.a,
                    &fixture.b,
                    operation,
                    tool_position,
                    fixture.cutter_radius,
                    depth_layers_per_face,
                )
                .map_err(js_error)?;
        }
        let submit_ms = milliseconds(started.elapsed());
        let (completion_sender, completion_receiver) = futures_channel::oneshot::channel();
        self.engine.queue().on_submitted_work_done(move || {
            let _ = completion_sender.send(());
        });
        completion_receiver
            .await
            .map_err(|_| js_error("GPU visual preview completion callback was dropped"))?;
        self.preview_mesh.replace(None);
        self.visual_preview_scene.replace(Some(VisualPreviewScene {
            a: fixture.a.clone(),
            b: fixture.b.clone(),
            operation,
            tool_position,
            cutter_radius: fixture.cutter_radius,
            depth_layers_per_face,
        }));
        Ok(DemoVisualPreviewOutput {
            input_triangles: u32::try_from(fixture.a.triangle_count() + fixture.b.triangle_count())
                .unwrap_or(u32::MAX),
            total_ms: milliseconds(started.elapsed()),
            submit_ms,
            depth_layers_per_operand: (depth_layers_per_face * 2) as u32,
            view_convex_only: false,
        })
    }

    /// Runs a completed render-ready preview session without drawing or
    /// materializing intermediate ticks. One tiny count synchronization closes
    /// the timed session; full geometry readback happens afterward solely for
    /// A/B correctness validation.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(js_name = previewSession)]
    pub async fn preview_session(
        &self,
        scale: String,
        operation: String,
        tool_x: f32,
        tool_y: f32,
        tool_z: f32,
        ticks: u32,
    ) -> Result<DemoPreviewSessionOutput, JsValue> {
        let operation = parse_operation(&operation)?;
        let fixture = self.fixture(&scale)?;
        let origin = Vec3::new(tool_x, tool_y, tool_z);
        let ticks = ticks.clamp(1, 10_000);
        let request = BooleanRequest {
            algorithm: crater::BooleanAlgorithm::Field,
            operation,
            backend: Backend::Gpu,
            resolution: fixture.resolution,
            ..BooleanRequest::default()
        };
        let started = Instant::now();
        let mut latest = None;
        for tick in 1..=ticks {
            let phase = std::f32::consts::TAU * tick as f32 / (ticks + 1) as f32;
            let position = origin
                + Vec3::new(
                    phase.sin() * 0.08,
                    (phase.cos() - 1.0) * 0.04,
                    (phase * 2.0).sin() * 0.03,
                );
            let resident = self
                .engine
                .dispatch_resident_instances(
                    MeshInstance::new(&fixture.a),
                    MeshInstance::translated(&fixture.b, position),
                    request,
                )
                .await
                .map_err(|error| js_error(error.to_string()))?;
            latest = Some(
                self.engine
                    .prepare_render_mesh(resident)
                    .map_err(|error| js_error(error.to_string()))?,
            );
        }
        let latest = latest.expect("preview session has at least one tick");
        let triangle_soup = latest.stats().triangle_soup;
        let info = self
            .engine
            .inspect_render_mesh(&latest)
            .await
            .map_err(|error| js_error(error.to_string()))?;
        let completed_ms = milliseconds(started.elapsed());
        let mesh = self
            .engine
            .readback_render_mesh(latest)
            .await
            .map_err(|error| js_error(error.to_string()))?;
        Ok(DemoPreviewSessionOutput::new(
            mesh,
            completed_ms,
            ticks,
            triangle_soup,
            info,
        ))
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct DemoPreviewSessionOutput {
    positions: Vec<f32>,
    indices: Vec<u32>,
    completed_ms: f64,
    ticks: u32,
    triangle_soup: bool,
    raw_vertices: u32,
    active_surface_cells: u32,
    capacity_overflow: bool,
    output_triangles: u32,
    output_volume: f64,
    closed_manifold: bool,
}

#[cfg(target_arch = "wasm32")]
impl DemoPreviewSessionOutput {
    fn new(
        mesh: Mesh,
        completed_ms: f64,
        ticks: u32,
        triangle_soup: bool,
        info: crater::GpuResidentRenderInfo,
    ) -> Self {
        let topology = mesh.topology_report();
        let mut positions = Vec::with_capacity(mesh.vertex_count() * 3);
        for vertex in mesh.vertices() {
            positions.extend_from_slice(vertex);
        }
        let mut indices = Vec::with_capacity(mesh.triangle_count() * 3);
        for triangle in mesh.triangles() {
            indices.extend_from_slice(triangle);
        }
        Self {
            positions,
            indices,
            completed_ms,
            ticks,
            triangle_soup,
            raw_vertices: u32::try_from(info.vertices).unwrap_or(u32::MAX),
            active_surface_cells: u32::try_from(info.active_surface_cells).unwrap_or(u32::MAX),
            capacity_overflow: info.capacity_overflow,
            output_triangles: u32::try_from(mesh.triangle_count()).unwrap_or(u32::MAX),
            output_volume: topology.absolute_volume(),
            closed_manifold: topology.is_closed_manifold(),
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl DemoPreviewSessionOutput {
    pub fn positions(&self) -> Vec<f32> {
        self.positions.clone()
    }

    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }

    #[wasm_bindgen(getter, js_name = completedMs)]
    pub fn completed_ms(&self) -> f64 {
        self.completed_ms
    }

    #[wasm_bindgen(getter)]
    pub fn ticks(&self) -> u32 {
        self.ticks
    }

    #[wasm_bindgen(getter, js_name = triangleSoup)]
    pub fn triangle_soup(&self) -> bool {
        self.triangle_soup
    }

    #[wasm_bindgen(getter, js_name = rawVertices)]
    pub fn raw_vertices(&self) -> u32 {
        self.raw_vertices
    }

    #[wasm_bindgen(getter, js_name = activeSurfaceCells)]
    pub fn active_surface_cells(&self) -> u32 {
        self.active_surface_cells
    }

    #[wasm_bindgen(getter, js_name = capacityOverflow)]
    pub fn capacity_overflow(&self) -> bool {
        self.capacity_overflow
    }

    #[wasm_bindgen(getter, js_name = outputTriangles)]
    pub fn output_triangles(&self) -> u32 {
        self.output_triangles
    }

    #[wasm_bindgen(getter, js_name = outputVolume)]
    pub fn output_volume(&self) -> f64 {
        self.output_volume
    }

    #[wasm_bindgen(getter, js_name = closedManifold)]
    pub fn closed_manifold(&self) -> bool {
        self.closed_manifold
    }
}

/// CPU queue/submission metrics for a GPU-resident exact Surface frame. These
/// are not GPU-completion timings. The final geometry is not read back, while
/// `cpu_assisted` reports the current robust hybrid construction boundary.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct DemoPreviewOutput {
    input_triangles: u32,
    output_triangles: u32,
    output_volume: f64,
    closed_manifold: bool,
    topology_validated: bool,
    cpu_assisted: bool,
    total_ms: f64,
    render_submit_ms: f64,
    scene_cache_hit: bool,
    pose_cache_hit: bool,
    field_cache_hit: bool,
    scratch_cache_hit: bool,
    triangle_soup: bool,
    vertex_capacity: u32,
    index_capacity: u32,
}

/// Submission metrics for the experimental mesh-free image-space CSG lane.
/// No topology or volume is claimed because this path produces pixels/depth,
/// not a materialized boundary representation.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct DemoVisualPreviewOutput {
    input_triangles: u32,
    total_ms: f64,
    submit_ms: f64,
    depth_layers_per_operand: u32,
    view_convex_only: bool,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl DemoVisualPreviewOutput {
    #[wasm_bindgen(getter, js_name = inputTriangles)]
    pub fn input_triangles(&self) -> u32 {
        self.input_triangles
    }

    #[wasm_bindgen(getter, js_name = totalMs)]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    #[wasm_bindgen(getter, js_name = submitMs)]
    pub fn submit_ms(&self) -> f64 {
        self.submit_ms
    }

    #[wasm_bindgen(getter, js_name = depthLayersPerOperand)]
    pub fn depth_layers_per_operand(&self) -> u32 {
        self.depth_layers_per_operand
    }

    #[wasm_bindgen(getter, js_name = viewConvexOnly)]
    pub fn view_convex_only(&self) -> bool {
        self.view_convex_only
    }
}

#[cfg(target_arch = "wasm32")]
impl DemoPreviewOutput {
    fn from_surface(render: &crater::GpuResidentSurfaceMesh) -> Self {
        let stats = render.stats();
        Self {
            input_triangles: u32::try_from(stats.input_triangles).unwrap_or(u32::MAX),
            output_triangles: u32::try_from(render.triangle_count()).unwrap_or(u32::MAX),
            output_volume: render.diagnostics().output.absolute_volume(),
            closed_manifold: render.diagnostics().output.is_closed_manifold(),
            topology_validated: render.topology_validated(),
            cpu_assisted: render.cpu_assisted(),
            total_ms: milliseconds(stats.total_time),
            render_submit_ms: milliseconds(render.upload_time()),
            scene_cache_hit: stats.cache.gpu_scene_hits > 0,
            pose_cache_hit: stats.cache.surface_preview_plan_hits > 0,
            field_cache_hit: false,
            scratch_cache_hit: false,
            triangle_soup: false,
            vertex_capacity: u32::try_from(render.vertex_count()).unwrap_or(u32::MAX),
            index_capacity: u32::try_from(render.triangle_count().saturating_mul(3))
                .unwrap_or(u32::MAX),
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl DemoPreviewOutput {
    #[wasm_bindgen(getter, js_name = inputTriangles)]
    pub fn input_triangles(&self) -> u32 {
        self.input_triangles
    }

    #[wasm_bindgen(getter, js_name = outputTriangles)]
    pub fn output_triangles(&self) -> u32 {
        self.output_triangles
    }

    #[wasm_bindgen(getter, js_name = outputVolume)]
    pub fn output_volume(&self) -> f64 {
        self.output_volume
    }

    #[wasm_bindgen(getter, js_name = closedManifold)]
    pub fn closed_manifold(&self) -> bool {
        self.closed_manifold
    }

    #[wasm_bindgen(getter, js_name = topologyValidated)]
    pub fn topology_validated(&self) -> bool {
        self.topology_validated
    }

    #[wasm_bindgen(getter, js_name = cpuAssisted)]
    pub fn cpu_assisted(&self) -> bool {
        self.cpu_assisted
    }

    #[wasm_bindgen(getter, js_name = totalMs)]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    #[wasm_bindgen(getter, js_name = renderSubmitMs)]
    pub fn render_submit_ms(&self) -> f64 {
        self.render_submit_ms
    }

    #[wasm_bindgen(getter, js_name = sceneCacheHit)]
    pub fn scene_cache_hit(&self) -> bool {
        self.scene_cache_hit
    }

    #[wasm_bindgen(getter, js_name = poseCacheHit)]
    pub fn pose_cache_hit(&self) -> bool {
        self.pose_cache_hit
    }

    #[wasm_bindgen(getter, js_name = fieldCacheHit)]
    pub fn field_cache_hit(&self) -> bool {
        self.field_cache_hit
    }

    #[wasm_bindgen(getter, js_name = scratchCacheHit)]
    pub fn scratch_cache_hit(&self) -> bool {
        self.scratch_cache_hit
    }

    #[wasm_bindgen(getter, js_name = triangleSoup)]
    pub fn triangle_soup(&self) -> bool {
        self.triangle_soup
    }

    #[wasm_bindgen(getter, js_name = vertexCapacity)]
    pub fn vertex_capacity(&self) -> u32 {
        self.vertex_capacity
    }

    #[wasm_bindgen(getter, js_name = indexCapacity)]
    pub fn index_capacity(&self) -> u32 {
        self.index_capacity
    }
}

/// Opaque worker-owned handle to a composed field that has not crossed the
/// GPU/CPU boundary. Dropping the JavaScript wrapper releases its scratch lease.
#[wasm_bindgen]
pub struct DemoResidentField {
    inner: Option<GpuResidentField>,
    tool_position: Vec3,
    cutter_radius: f32,
    total_ms: f64,
    dispatch_ms: f64,
    profiled: bool,
    scene_cache_hit: bool,
    field_cache_hit: bool,
    scratch_cache_hit: bool,
    scratch_entries: u32,
    scene_bytes: u32,
    field_bytes: u32,
}

impl DemoResidentField {
    fn new(inner: GpuResidentField, tool_position: Vec3, cutter_radius: f32) -> Self {
        let stats = inner.stats();
        Self {
            total_ms: milliseconds(stats.total_time),
            dispatch_ms: milliseconds(stats.dispatch_time),
            profiled: stats.profiled,
            scene_cache_hit: stats.cache.gpu_scene_hits > 0,
            field_cache_hit: stats.cache.gpu_field_hits > 0 && stats.cache.gpu_field_misses == 0,
            scratch_cache_hit: stats.cache.gpu_scratch_hits > 0,
            scratch_entries: stats.cache.gpu_scratch_entry_count as u32,
            scene_bytes: u32::try_from(stats.cache.gpu_resident_bytes).unwrap_or(u32::MAX),
            field_bytes: u32::try_from(stats.cache.gpu_field_resident_bytes).unwrap_or(u32::MAX),
            inner: Some(inner),
            tool_position,
            cutter_radius,
        }
    }
}

#[wasm_bindgen]
impl DemoResidentField {
    #[wasm_bindgen(getter, js_name = totalMs)]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    #[wasm_bindgen(getter, js_name = dispatchMs)]
    pub fn dispatch_ms(&self) -> f64 {
        self.dispatch_ms
    }

    #[wasm_bindgen(getter)]
    pub fn profiled(&self) -> bool {
        self.profiled
    }

    #[wasm_bindgen(getter, js_name = sceneCacheHit)]
    pub fn scene_cache_hit(&self) -> bool {
        self.scene_cache_hit
    }

    #[wasm_bindgen(getter, js_name = fieldCacheHit)]
    pub fn field_cache_hit(&self) -> bool {
        self.field_cache_hit
    }

    #[wasm_bindgen(getter, js_name = scratchCacheHit)]
    pub fn scratch_cache_hit(&self) -> bool {
        self.scratch_cache_hit
    }

    #[wasm_bindgen(getter, js_name = scratchEntries)]
    pub fn scratch_entries(&self) -> u32 {
        self.scratch_entries
    }

    #[wasm_bindgen(getter, js_name = sceneBytes)]
    pub fn scene_bytes(&self) -> u32 {
        self.scene_bytes
    }

    #[wasm_bindgen(getter, js_name = fieldBytes)]
    pub fn field_bytes(&self) -> u32 {
        self.field_bytes
    }
}

impl DemoOutput {
    fn from_result(result: BooleanResult, _tool_position: Vec3, _cutter_radius: f32) -> Self {
        Self::from_result_with_mesh(result, true)
    }

    #[cfg(target_arch = "wasm32")]
    fn from_rendered_result(result: BooleanResult) -> Self {
        Self::from_result_with_mesh(result, false)
    }

    fn from_result_with_mesh(result: BooleanResult, materialize_mesh: bool) -> Self {
        let (positions, colors, indices) = if materialize_mesh {
            let mut positions = Vec::with_capacity(result.mesh.vertex_count() * 3);
            let mut colors = Vec::with_capacity(result.mesh.vertex_count() * 3);
            let mut vertex_from_b = vec![false; result.mesh.vertex_count()];
            if let Some(provenance) = result
                .triangle_provenance
                .as_deref()
                .filter(|provenance| provenance.len() == result.mesh.triangle_count())
            {
                for (triangle, source) in result.mesh.triangles().iter().zip(provenance) {
                    if source.operand == BooleanOperand::B {
                        for &vertex in triangle {
                            vertex_from_b[vertex as usize] = true;
                        }
                    }
                }
            }
            for (index, vertex) in result.mesh.vertices().iter().enumerate() {
                positions.extend_from_slice(vertex);
                let color = if vertex_from_b[index] {
                    DEMO_MESH_B_COLOR
                } else {
                    DEMO_MESH_A_COLOR
                };
                colors.extend_from_slice(&color);
            }
            let mut indices = Vec::with_capacity(result.mesh.triangle_count() * 3);
            for triangle in result.mesh.triangles() {
                indices.extend_from_slice(triangle);
            }
            (positions, colors, indices)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let topology = &result.diagnostics.output;
        let boundary_edges = u32::try_from(topology.boundary_edges).unwrap_or(u32::MAX);
        let non_manifold_edges = u32::try_from(topology.non_manifold_edges).unwrap_or(u32::MAX);
        let orientation_conflicts =
            u32::try_from(topology.orientation_conflicts).unwrap_or(u32::MAX);
        let stats = result.stats;
        let readback = stats.gpu_readback;
        DemoOutput {
            positions,
            colors,
            indices,
            input_triangles: stats.input_triangles as u32,
            output_triangles: stats.output_triangles as u32,
            output_volume: result.diagnostics.output.absolute_volume(),
            total_ms: milliseconds(stats.total_time),
            kernel_ms: milliseconds(stats.gpu_kernel_time.unwrap_or(stats.field_time)),
            readback_ms: readback.map_or(0.0, |stats| milliseconds(stats.duration)),
            extraction_ms: milliseconds(stats.extraction_time),
            validation_ms: milliseconds(stats.validation_time),
            scene_cache_hit: stats.cache.gpu_scene_hits > 0,
            pose_cache_hit: stats.cache.surface_preview_plan_hits > 0,
            materialized_result_hit: stats.cache.surface_materialized_hits > 0,
            field_cache_hit: stats.cache.gpu_field_hits > 0 && stats.cache.gpu_field_misses == 0,
            scratch_cache_hit: stats.cache.gpu_scratch_hits > 0,
            closed_manifold: topology.is_closed_manifold(),
            boundary_edges,
            non_manifold_edges,
            orientation_conflicts,
            readback_path: readback.map_or("unreported", |stats| readback_path(stats.path)),
            active_surface_cells: readback
                .and_then(|stats| stats.active_surface_cells)
                .and_then(|count| u32::try_from(count).ok())
                .unwrap_or(0),
            surface_capacity: readback
                .and_then(|stats| stats.surface_capacity)
                .and_then(|count| u32::try_from(count).ok())
                .unwrap_or(0),
            copied_bytes: readback
                .and_then(|stats| u32::try_from(stats.copied_bytes).ok())
                .unwrap_or(0),
        }
    }
}

impl DemoEngine {
    fn fixture(&self, name: &str) -> Result<FixturePair, JsValue> {
        if let Some(fixture) = self.fixtures.borrow().get(name) {
            return Ok(fixture.clone());
        }
        let scale = DemoScale::parse(name)?;
        let (_, _, resolution) = scale.parameters();
        if scale == DemoScale::RealRock {
            return Err(js_error(
                "real-rock geometry was not registered by the Web Worker",
            ));
        }
        let (segments, rings, _) = scale.parameters();
        let cutter_radius = scale.cutter_radius();
        let a = Rc::new(
            deformed_sphere(1.0, segments, rings).map_err(|error| js_error(error.to_string()))?,
        );
        let b = Rc::new(
            make_default_cutter(cutter_radius).map_err(|error| js_error(error.to_string()))?,
        );
        self.engine
            .prepare_surface_inputs(&a, &b)
            .map_err(|error| js_error(error.to_string()))?;
        let fixture = FixturePair {
            a,
            b,
            resolution,
            cutter_radius,
        };
        self.fixtures
            .borrow_mut()
            .insert(name.to_owned(), fixture.clone());
        Ok(fixture)
    }
}

fn normalize_longest_extent(mesh: &Mesh, extent: f32) -> crater::Result<Mesh> {
    let bounds = mesh.bounds();
    let longest = bounds.extent().max_element();
    if !extent.is_finite() || extent <= 0.0 || !longest.is_finite() || longest <= 0.0 {
        return Err(crater::Error::InvalidOutput(
            "cannot normalize a zero-sized or non-finite mesh".to_owned(),
        ));
    }
    let transform =
        Mat4::from_scale(Vec3::splat(extent / longest)) * Mat4::from_translation(-bounds.center());
    mesh.transformed(transform)
}

#[wasm_bindgen]
pub struct DemoOutput {
    positions: Vec<f32>,
    colors: Vec<f32>,
    indices: Vec<u32>,
    input_triangles: u32,
    output_triangles: u32,
    output_volume: f64,
    total_ms: f64,
    kernel_ms: f64,
    readback_ms: f64,
    extraction_ms: f64,
    validation_ms: f64,
    scene_cache_hit: bool,
    pose_cache_hit: bool,
    materialized_result_hit: bool,
    field_cache_hit: bool,
    scratch_cache_hit: bool,
    closed_manifold: bool,
    boundary_edges: u32,
    non_manifold_edges: u32,
    orientation_conflicts: u32,
    readback_path: &'static str,
    active_surface_cells: u32,
    surface_capacity: u32,
    copied_bytes: u32,
}

#[wasm_bindgen]
impl DemoOutput {
    pub fn positions(&self) -> Vec<f32> {
        self.positions.clone()
    }

    pub fn colors(&self) -> Vec<f32> {
        self.colors.clone()
    }

    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }

    #[wasm_bindgen(getter, js_name = inputTriangles)]
    pub fn input_triangles(&self) -> u32 {
        self.input_triangles
    }

    #[wasm_bindgen(getter, js_name = outputTriangles)]
    pub fn output_triangles(&self) -> u32 {
        self.output_triangles
    }

    #[wasm_bindgen(getter, js_name = outputVolume)]
    pub fn output_volume(&self) -> f64 {
        self.output_volume
    }

    #[wasm_bindgen(getter, js_name = totalMs)]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    #[wasm_bindgen(getter, js_name = kernelMs)]
    pub fn kernel_ms(&self) -> f64 {
        self.kernel_ms
    }

    #[wasm_bindgen(getter, js_name = readbackMs)]
    pub fn readback_ms(&self) -> f64 {
        self.readback_ms
    }

    #[wasm_bindgen(getter, js_name = extractionMs)]
    pub fn extraction_ms(&self) -> f64 {
        self.extraction_ms
    }

    #[wasm_bindgen(getter, js_name = validationMs)]
    pub fn validation_ms(&self) -> f64 {
        self.validation_ms
    }

    #[wasm_bindgen(getter, js_name = sceneCacheHit)]
    pub fn scene_cache_hit(&self) -> bool {
        self.scene_cache_hit
    }

    #[wasm_bindgen(getter, js_name = poseCacheHit)]
    pub fn pose_cache_hit(&self) -> bool {
        self.pose_cache_hit
    }

    #[wasm_bindgen(getter, js_name = materializedResultHit)]
    pub fn materialized_result_hit(&self) -> bool {
        self.materialized_result_hit
    }

    #[wasm_bindgen(getter, js_name = fieldCacheHit)]
    pub fn field_cache_hit(&self) -> bool {
        self.field_cache_hit
    }

    #[wasm_bindgen(getter, js_name = scratchCacheHit)]
    pub fn scratch_cache_hit(&self) -> bool {
        self.scratch_cache_hit
    }

    #[wasm_bindgen(getter, js_name = closedManifold)]
    pub fn closed_manifold(&self) -> bool {
        self.closed_manifold
    }

    #[wasm_bindgen(getter, js_name = boundaryEdges)]
    pub fn boundary_edges(&self) -> u32 {
        self.boundary_edges
    }

    #[wasm_bindgen(getter, js_name = nonManifoldEdges)]
    pub fn non_manifold_edges(&self) -> u32 {
        self.non_manifold_edges
    }

    #[wasm_bindgen(getter, js_name = orientationConflicts)]
    pub fn orientation_conflicts(&self) -> u32 {
        self.orientation_conflicts
    }

    #[wasm_bindgen(getter, js_name = readbackPath)]
    pub fn readback_path(&self) -> String {
        self.readback_path.to_owned()
    }

    #[wasm_bindgen(getter, js_name = activeSurfaceCells)]
    pub fn active_surface_cells(&self) -> u32 {
        self.active_surface_cells
    }

    #[wasm_bindgen(getter, js_name = surfaceCapacity)]
    pub fn surface_capacity(&self) -> u32 {
        self.surface_capacity
    }

    #[wasm_bindgen(getter, js_name = copiedBytes)]
    pub fn copied_bytes(&self) -> u32 {
        self.copied_bytes
    }
}

fn readback_path(path: GpuReadbackPath) -> &'static str {
    match path {
        GpuReadbackPath::FullField => "full-field",
        GpuReadbackPath::DirectMappedField => "direct-mapped-field",
        GpuReadbackPath::CompactSurface => "compact-surface",
        GpuReadbackPath::CompactOverflowFallback => "compact-overflow-fallback",
        GpuReadbackPath::RenderMesh => "render-mesh",
        GpuReadbackPath::SurfaceMesh => "surface-mesh",
    }
}

fn milliseconds(duration: std::time::Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn browser_mesh_resource_count(value: f64, label: &str, maximum: usize) -> Result<usize, JsValue> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > maximum as f64 {
        return Err(js_error(format!(
            "mesh resource {label} count must be a finite integer from 0 through {maximum}"
        )));
    }
    Ok(value as usize)
}

fn validate_mesh_resource_counts(
    vertex_count: usize,
    triangle_count: usize,
    channel_mask: u32,
) -> Result<MeshResourceSizes, String> {
    if channel_mask & !MESH_CHANNEL_MASK != 0 {
        return Err(format!(
            "mesh resource channel mask contains unknown bits 0x{:08x}",
            channel_mask & !MESH_CHANNEL_MASK
        ));
    }
    if vertex_count == 0 {
        return Err("mesh resource must contain at least one vertex".to_owned());
    }
    if triangle_count == 0 {
        return Err("mesh resource must contain at least one triangle".to_owned());
    }
    if vertex_count > MAX_MESH_RESOURCE_SOURCE_VERTICES {
        return Err(format!(
            "mesh resource contains {vertex_count} vertices; the maximum is {MAX_MESH_RESOURCE_SOURCE_VERTICES}"
        ));
    }
    if triangle_count > MAX_MESH_RESOURCE_SOURCE_TRIANGLES {
        return Err(format!(
            "mesh resource contains {triangle_count} triangles; the maximum is {MAX_MESH_RESOURCE_SOURCE_TRIANGLES}"
        ));
    }
    let vertex_stride = std::mem::size_of::<[f32; 3]>()
        + usize::from(channel_mask & MESH_CHANNEL_NORMALS != 0) * std::mem::size_of::<[f32; 3]>()
        + usize::from(channel_mask & MESH_CHANNEL_TANGENTS != 0) * std::mem::size_of::<[f32; 4]>()
        + usize::from(channel_mask & MESH_CHANNEL_TEX_COORDS_0 != 0)
            * std::mem::size_of::<[f32; 2]>()
        + usize::from(channel_mask & MESH_CHANNEL_COLORS_0 != 0) * std::mem::size_of::<[f32; 4]>();
    let triangle_stride = std::mem::size_of::<[u32; 3]>()
        + usize::from(channel_mask & MESH_CHANNEL_TRIANGLE_MATERIALS != 0)
            * std::mem::size_of::<u32>();
    let retained_bytes = vertex_count
        .checked_mul(vertex_stride)
        .and_then(|bytes| {
            triangle_count
                .checked_mul(triangle_stride)
                .and_then(|triangles| bytes.checked_add(triangles))
        })
        .ok_or_else(|| "mesh resource byte count overflow".to_owned())?;
    if retained_bytes > MAX_MESH_RESOURCE_TRANSFER_BYTES {
        return Err(format!(
            "mesh resource transfer requires {retained_bytes} bytes; the maximum is {MAX_MESH_RESOURCE_TRANSFER_BYTES}"
        ));
    }
    if retained_bytes > MAX_MESH_RESOURCE_RETAINED_BYTES {
        return Err(format!(
            "mesh resource retains {retained_bytes} bytes; the maximum is {MAX_MESH_RESOURCE_RETAINED_BYTES}"
        ));
    }
    // wasm-bindgen first materializes flat input vectors; checked Mesh
    // construction then owns shape-correct arrays with the same payload.
    let create_peak_workspace_bytes = retained_bytes
        .checked_mul(2)
        .ok_or_else(|| "mesh resource workspace byte count overflow".to_owned())?;
    if create_peak_workspace_bytes > MAX_MESH_RESOURCE_PEAK_WORKSPACE_BYTES {
        return Err(format!(
            "mesh resource creation needs {create_peak_workspace_bytes} peak workspace bytes; the maximum is {MAX_MESH_RESOURCE_PEAK_WORKSPACE_BYTES}"
        ));
    }
    Ok(MeshResourceSizes {
        retained_bytes,
        create_peak_workspace_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn mesh_from_complete_buffers(
    positions: Vec<f32>,
    indices: Vec<u32>,
    normals: Vec<f32>,
    tangents: Vec<f32>,
    tex_coords_0: Vec<f32>,
    colors_0: Vec<f32>,
    triangle_materials: Vec<u32>,
    label: &str,
) -> Result<(Mesh, MeshResourceSizes, u32), JsValue> {
    if !positions.len().is_multiple_of(3) {
        return Err(js_error(format!(
            "{label} positions must contain xyz triples"
        )));
    }
    if !indices.len().is_multiple_of(3) {
        return Err(js_error(format!(
            "{label} indices must contain triangle triples"
        )));
    }
    let vertex_count = positions.len() / 3;
    let triangle_count = indices.len() / 3;
    validate_optional_channel_length(&normals, vertex_count, 3, "normals", label)?;
    validate_optional_channel_length(&tangents, vertex_count, 4, "tangents", label)?;
    validate_optional_channel_length(&tex_coords_0, vertex_count, 2, "UV0", label)?;
    validate_optional_channel_length(&colors_0, vertex_count, 4, "colors", label)?;
    if !triangle_materials.is_empty() && triangle_materials.len() != triangle_count {
        return Err(js_error(format!(
            "{label} triangle materials contain {} values for {triangle_count} triangles",
            triangle_materials.len()
        )));
    }
    let channel_mask = (u32::from(!normals.is_empty()) * MESH_CHANNEL_NORMALS)
        | (u32::from(!tangents.is_empty()) * MESH_CHANNEL_TANGENTS)
        | (u32::from(!tex_coords_0.is_empty()) * MESH_CHANNEL_TEX_COORDS_0)
        | (u32::from(!colors_0.is_empty()) * MESH_CHANNEL_COLORS_0)
        | (u32::from(!triangle_materials.is_empty()) * MESH_CHANNEL_TRIANGLE_MATERIALS);
    let sizes = validate_mesh_resource_counts(vertex_count, triangle_count, channel_mask)
        .map_err(js_error)?;

    let vertices = collect_flat_mesh_channel::<f32, 3>(positions, "mesh resource vertices")?;
    let triangles = collect_flat_mesh_channel::<u32, 3>(indices, "mesh resource triangles")?;
    let attributes = MeshAttributes {
        normals: collect_optional_flat_mesh_channel::<3>(normals, "mesh resource normals")?,
        tangents: collect_optional_flat_mesh_channel::<4>(tangents, "mesh resource tangents")?,
        tex_coords_0: collect_optional_flat_mesh_channel::<2>(tex_coords_0, "mesh resource UV0")?,
        colors_0: collect_optional_flat_mesh_channel::<4>(colors_0, "mesh resource colors")?,
    };
    let triangle_materials = (!triangle_materials.is_empty()).then_some(triangle_materials);
    let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)
        .map_err(|error| js_error(error.to_string()))?;
    Ok((mesh, sizes, channel_mask))
}

fn validate_optional_channel_length<T>(
    values: &[T],
    item_count: usize,
    stride: usize,
    channel: &str,
    label: &str,
) -> Result<(), JsValue> {
    let expected = item_count
        .checked_mul(stride)
        .ok_or_else(|| js_error(format!("{label} {channel} length overflow")))?;
    if !values.is_empty() && values.len() != expected {
        return Err(js_error(format!(
            "{label} {channel} contains {} values; expected zero or {expected}",
            values.len()
        )));
    }
    Ok(())
}

fn collect_flat_mesh_channel<T: Copy, const N: usize>(
    values: Vec<T>,
    context: &str,
) -> Result<Vec<[T; N]>, JsValue> {
    debug_assert!(values.len().is_multiple_of(N));
    let mut output = Vec::new();
    try_reserve_wasm(&mut output, values.len() / N, context)?;
    for chunk in values.chunks_exact(N) {
        output.push(std::array::from_fn(|index| chunk[index]));
    }
    Ok(output)
}

fn collect_optional_flat_mesh_channel<const N: usize>(
    values: Vec<f32>,
    context: &str,
) -> Result<Option<Vec<[f32; N]>>, JsValue> {
    if values.is_empty() {
        Ok(None)
    } else {
        collect_flat_mesh_channel(values, context).map(Some)
    }
}

fn reserved_flat_mesh_channel<T>(
    item_count: usize,
    stride: usize,
    context: &str,
) -> Result<Vec<T>, JsValue> {
    let scalar_count = checked_wasm_product(item_count, stride, context)?;
    let mut values = Vec::new();
    try_reserve_wasm(&mut values, scalar_count, context)?;
    Ok(values)
}

fn flatten_optional_mesh_channel<const N: usize>(
    values: Option<&[[f32; N]]>,
    stride: usize,
    context: &str,
) -> Result<Vec<f32>, JsValue> {
    let Some(values) = values else {
        return Ok(Vec::new());
    };
    let mut output = reserved_flat_mesh_channel(values.len(), stride, context)?;
    for value in values {
        output.extend_from_slice(value);
    }
    Ok(output)
}

fn logical_mesh_bytes(mesh: &Mesh) -> Result<usize, JsValue> {
    let channel_mask = (u32::from(mesh.attributes().normals.is_some()) * MESH_CHANNEL_NORMALS)
        | (u32::from(mesh.attributes().tangents.is_some()) * MESH_CHANNEL_TANGENTS)
        | (u32::from(mesh.attributes().tex_coords_0.is_some()) * MESH_CHANNEL_TEX_COORDS_0)
        | (u32::from(mesh.attributes().colors_0.is_some()) * MESH_CHANNEL_COLORS_0)
        | (u32::from(mesh.triangle_materials().is_some()) * MESH_CHANNEL_TRIANGLE_MATERIALS);
    Ok(
        validate_mesh_resource_counts(mesh.vertex_count(), mesh.triangle_count(), channel_mask)
            .map_err(js_error)?
            .retained_bytes,
    )
}

fn browser_mesh_resource_transform(values: Vec<f32>) -> Result<Mat4, JsValue> {
    let columns: [f32; 16] = values
        .try_into()
        .map_err(|_| js_error("mesh resource transform must contain 16 column-major values"))?;
    if columns.iter().any(|value| !value.is_finite()) {
        return Err(js_error("mesh resource transform must be finite"));
    }
    Ok(Mat4::from_cols_array(&columns))
}

fn mesh_from_flat_buffers(
    positions: Vec<f32>,
    indices: Vec<u32>,
    label: &str,
) -> Result<Mesh, JsValue> {
    if !positions.len().is_multiple_of(3) {
        return Err(js_error(format!(
            "{label} positions must contain xyz triples"
        )));
    }
    if !indices.len().is_multiple_of(3) {
        return Err(js_error(format!(
            "{label} indices must contain triangle triples"
        )));
    }
    let mut vertices = Vec::new();
    try_reserve_wasm(
        &mut vertices,
        positions.len() / 3,
        "mesh query source vertices",
    )?;
    vertices.extend(
        positions
            .chunks_exact(3)
            .map(|position| [position[0], position[1], position[2]]),
    );
    let mut triangles = Vec::new();
    try_reserve_wasm(
        &mut triangles,
        indices.len() / 3,
        "mesh query source triangles",
    )?;
    triangles.extend(
        indices
            .chunks_exact(3)
            .map(|triangle| [triangle[0], triangle[1], triangle[2]]),
    );
    Mesh::new(vertices, triangles).map_err(|error| js_error(error.to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshQuerySizes {
    source_bytes: usize,
    estimated_retained_bytes: usize,
    estimated_workspace_bytes: usize,
}

fn browser_mesh_query_strategy(value: &str) -> Result<MeshQueryBuildStrategy, JsValue> {
    match value {
        "trace-optimized" => Ok(MeshQueryBuildStrategy::TraceOptimized),
        "fast-build" => Ok(MeshQueryBuildStrategy::FastBuild),
        _ => Err(js_error(
            "mesh query strategy must be trace-optimized or fast-build",
        )),
    }
}

fn browser_mesh_query_count(value: f64, label: &str, maximum: usize) -> Result<usize, JsValue> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > maximum as f64 {
        return Err(js_error(format!(
            "mesh query {label} count must be a finite integer from 0 through {maximum}"
        )));
    }
    Ok(value as usize)
}

fn validate_mesh_query_buffers(
    positions: &[f32],
    indices: &[u32],
    strategy: MeshQueryBuildStrategy,
) -> Result<MeshQuerySizes, JsValue> {
    if !positions.len().is_multiple_of(3) {
        return Err(js_error("mesh query positions must contain xyz triples"));
    }
    if !indices.len().is_multiple_of(3) {
        return Err(js_error("mesh query indices must contain triangle triples"));
    }
    let vertex_count = positions.len() / 3;
    let triangle_count = indices.len() / 3;
    let sizes =
        validate_mesh_query_counts(vertex_count, triangle_count, strategy).map_err(js_error)?;
    if positions.iter().any(|coordinate| !coordinate.is_finite()) {
        return Err(js_error("mesh query positions must be finite"));
    }
    if let Some(&index) = indices
        .iter()
        .find(|&&index| index as usize >= vertex_count)
    {
        return Err(js_error(format!(
            "mesh query index {index} is out of range for {vertex_count} vertices"
        )));
    }
    Ok(sizes)
}

fn validate_mesh_query_counts(
    vertex_count: usize,
    triangle_count: usize,
    _strategy: MeshQueryBuildStrategy,
) -> Result<MeshQuerySizes, String> {
    if vertex_count == 0 {
        return Err("mesh query must contain at least one vertex".to_owned());
    }
    if triangle_count == 0 {
        return Err("mesh query must contain at least one triangle".to_owned());
    }
    if vertex_count > MAX_MESH_QUERY_SOURCE_VERTICES {
        return Err(format!(
            "mesh query contains {vertex_count} vertices; the maximum is {MAX_MESH_QUERY_SOURCE_VERTICES}"
        ));
    }
    if triangle_count > MAX_MESH_QUERY_SOURCE_TRIANGLES {
        return Err(format!(
            "mesh query contains {triangle_count} triangles; the maximum is {MAX_MESH_QUERY_SOURCE_TRIANGLES}"
        ));
    }
    let sizes = estimate_query_sizes(vertex_count, triangle_count)?;
    if sizes.source_bytes > MAX_MESH_QUERY_TRANSFER_BYTES {
        return Err(format!(
            "mesh query source transfer requires {} bytes; the maximum is {MAX_MESH_QUERY_TRANSFER_BYTES}",
            sizes.source_bytes
        ));
    }
    if sizes.estimated_retained_bytes > MAX_MESH_QUERY_RETAINED_BYTES {
        return Err(format!(
            "mesh query may retain {} bytes; the maximum is {MAX_MESH_QUERY_RETAINED_BYTES}",
            sizes.estimated_retained_bytes
        ));
    }
    if sizes.estimated_workspace_bytes > MAX_MESH_QUERY_WORKSPACE_BYTES {
        return Err(format!(
            "mesh query construction may require {} bytes; the maximum is {MAX_MESH_QUERY_WORKSPACE_BYTES}",
            sizes.estimated_workspace_bytes
        ));
    }
    Ok(sizes)
}

fn estimate_query_sizes(
    vertex_count: usize,
    triangle_count: usize,
) -> Result<MeshQuerySizes, String> {
    let vertex_bytes = vertex_count
        .checked_mul(std::mem::size_of::<[f32; 3]>())
        .ok_or_else(|| "mesh query vertex byte count overflow".to_owned())?;
    let triangle_bytes = triangle_count
        .checked_mul(std::mem::size_of::<[u32; 3]>())
        .ok_or_else(|| "mesh query triangle byte count overflow".to_owned())?;
    let source_bytes = vertex_bytes
        .checked_add(triangle_bytes)
        .ok_or_else(|| "mesh query source byte count overflow".to_owned())?;
    let mut acceleration_bytes = triangle_count
        .checked_mul(ESTIMATED_QUERY_BVH_BYTES_PER_TRIANGLE)
        .ok_or_else(|| "mesh query acceleration estimate overflow".to_owned())?;
    if triangle_count <= ESTIMATED_QUERY_SMALL_TRIANGLE_LIMIT {
        acceleration_bytes = acceleration_bytes
            .checked_add(
                triangle_count
                    .checked_mul(ESTIMATED_QUERY_SMALL_EXTRA_BYTES_PER_TRIANGLE)
                    .ok_or_else(|| "mesh query small-tree estimate overflow".to_owned())?,
            )
            .ok_or_else(|| "mesh query acceleration estimate overflow".to_owned())?;
        acceleration_bytes = acceleration_bytes
            .checked_add(
                triangle_count
                    .checked_mul(ESTIMATED_QUERY_SMALL_RAY_F64_BYTES_PER_TRIANGLE)
                    .ok_or_else(|| "mesh query f64 ray cache estimate overflow".to_owned())?,
            )
            .ok_or_else(|| "mesh query acceleration estimate overflow".to_owned())?;
    } else if triangle_count <= ESTIMATED_QUERY_PACKED_TRIANGLE_LIMIT {
        acceleration_bytes = acceleration_bytes
            .checked_add(
                triangle_count
                    .checked_mul(ESTIMATED_QUERY_PACKED_BYTES_PER_TRIANGLE)
                    .ok_or_else(|| "mesh query packed-triangle estimate overflow".to_owned())?,
            )
            .ok_or_else(|| "mesh query acceleration estimate overflow".to_owned())?;
    }
    let estimated_retained_bytes = source_bytes
        .checked_add(acceleration_bytes)
        .ok_or_else(|| "mesh query retained byte estimate overflow".to_owned())?;
    let build_bytes = triangle_count
        .checked_mul(ESTIMATED_QUERY_BUILD_BYTES_PER_TRIANGLE)
        .ok_or_else(|| "mesh query build workspace estimate overflow".to_owned())?;
    let estimated_workspace_bytes = source_bytes
        .checked_add(estimated_retained_bytes)
        .and_then(|bytes| bytes.checked_add(build_bytes))
        .ok_or_else(|| "mesh query workspace byte estimate overflow".to_owned())?;
    Ok(MeshQuerySizes {
        source_bytes,
        estimated_retained_bytes,
        estimated_workspace_bytes,
    })
}

fn mesh_query_source_bytes(mesh: &Mesh) -> usize {
    mesh.vertex_count()
        .saturating_mul(std::mem::size_of::<[f32; 3]>())
        .saturating_add(
            mesh.triangle_count()
                .saturating_mul(std::mem::size_of::<[u32; 3]>()),
        )
}

fn point_positions(values: Vec<f32>, label: &str) -> Result<Vec<Vec3>, JsValue> {
    if !values.len().is_multiple_of(3) {
        return Err(js_error(format!("{label} must contain xyz triples")));
    }
    Ok(values
        .chunks_exact(3)
        .map(|position| Vec3::new(position[0], position[1], position[2]))
        .collect())
}

fn saturating_u32(value: usize) -> u32 {
    value.try_into().unwrap_or(u32::MAX)
}

fn checked_wasm_product(left: usize, right: usize, label: &str) -> Result<usize, JsValue> {
    left.checked_mul(right)
        .ok_or_else(|| js_error(format!("{label} length overflows this WebAssembly target")))
}

fn try_reserve_wasm<T>(values: &mut Vec<T>, additional: usize, label: &str) -> Result<(), JsValue> {
    values.try_reserve_exact(additional).map_err(|_| {
        js_error(format!(
            "could not reserve {additional} entries for {label}"
        ))
    })
}

fn browser_raycast_batch(packed_rays: Vec<f32>, label: &str) -> Result<Vec<(Ray, f32)>, JsValue> {
    let ray_count = validate_raycast_batch_length(packed_rays.len(), label).map_err(js_error)?;
    let mut rays = Vec::new();
    try_reserve_wasm(&mut rays, ray_count, label)?;
    for values in packed_rays.chunks_exact(7) {
        let ray = browser_ray(
            values[0], values[1], values[2], values[3], values[4], values[5],
        )?;
        validate_ray_limit(values[6])?;
        rays.push((ray, values[6]));
    }
    Ok(rays)
}

fn validate_raycast_batch_length(packed_len: usize, label: &str) -> Result<usize, String> {
    if !packed_len.is_multiple_of(7) {
        return Err(format!(
            "{label} must contain origin xyz, direction xyz, and max distance"
        ));
    }
    let ray_count = packed_len / 7;
    if ray_count > MAX_MESH_QUERY_RAYS {
        return Err(format!(
            "{label} contains {ray_count} rays; the maximum is {MAX_MESH_QUERY_RAYS}"
        ));
    }
    Ok(ray_count)
}

fn validate_raycast_batch_work(query: &MeshQuery, ray_count: usize) -> Result<(), JsValue> {
    validate_raycast_relation_counts(ray_count, query.mesh().triangle_count()).map_err(js_error)?;
    Ok(())
}

fn validate_raycast_relation_counts(
    ray_count: usize,
    triangle_count: usize,
) -> Result<u64, String> {
    let relations = (ray_count as u64)
        .checked_mul(triangle_count as u64)
        .ok_or_else(|| "raycast batch ray/triangle relation count overflow".to_owned())?;
    if relations > MAX_RAYCAST_BATCH_RELATIONS {
        return Err(format!(
            "raycast batch may visit {relations} ray/triangle relations; the maximum is {MAX_RAYCAST_BATCH_RELATIONS}"
        ));
    }
    Ok(relations)
}

fn browser_query_point(x: f32, y: f32, z: f32) -> Result<Vec3, JsValue> {
    let point = Vec3::new(x, y, z);
    if !point.is_finite() {
        return Err(js_error("mesh query point coordinates must be finite"));
    }
    Ok(point)
}

fn browser_query_points(values: Vec<f32>, label: &str) -> Result<Vec<Vec3>, JsValue> {
    validate_query_point_values(&values, label).map_err(js_error)?;
    let point_count = values.len() / 3;
    let mut points = Vec::new();
    try_reserve_wasm(&mut points, point_count, label)?;
    points.extend(
        values
            .chunks_exact(3)
            .map(|point| Vec3::new(point[0], point[1], point[2])),
    );
    Ok(points)
}

fn validate_query_point_values(values: &[f32], label: &str) -> Result<(), String> {
    if !values.len().is_multiple_of(3) {
        return Err(format!("{label} must contain xyz triples"));
    }
    let point_count = values.len() / 3;
    if point_count > MAX_MESH_QUERY_POINTS {
        return Err(format!(
            "{label} contains {point_count} points; the maximum is {MAX_MESH_QUERY_POINTS}"
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{label} coordinates must be finite"));
    }
    Ok(())
}

fn validate_surface_tolerance(surface_tolerance: f32) -> Result<(), JsValue> {
    if !surface_tolerance.is_finite() {
        Err(js_error("mesh query surface tolerance must be finite"))
    } else {
        Ok(())
    }
}

fn browser_query_instance(
    query: &MeshQuery,
    transform: Vec<f32>,
) -> Result<MeshQueryInstance<'_>, JsValue> {
    let transform = browser_similarity_transform(transform)?;
    query
        .instance(transform)
        .map_err(|error| js_error(error.to_string()))
}

fn native_fill_rule(fill_rule: WasmMeshQueryFillRule) -> Option<FillRule> {
    match fill_rule {
        WasmMeshQueryFillRule::EvenOdd => Some(FillRule::EvenOdd),
        WasmMeshQueryFillRule::NonZero => None,
        WasmMeshQueryFillRule::OrientedSheet => Some(FillRule::OrientedSheet),
    }
}

fn query_signed_distance(
    query: &MeshQuery,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
) -> Result<f32, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(query.signed_distance(point, fill_rule))
    } else {
        query_non_zero_signed_distances(query, &[point]).map(|distances| distances[0])
    }
}

fn query_signed_distances(
    query: &MeshQuery,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
) -> Result<Vec<f32>, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        return query
            .try_signed_distances(points, fill_rule)
            .map_err(|error| js_error(error.to_string()));
    }
    query_non_zero_signed_distances(query, points)
}

fn query_non_zero_signed_distances(
    query: &MeshQuery,
    points: &[Vec3],
) -> Result<Vec<f32>, JsValue> {
    validate_non_zero_point_work(query, points.len())?;
    let closest = query
        .try_closest_points(points)
        .map_err(|error| js_error(error.to_string()))?;
    let boundary_tolerance = non_zero_query_roundoff_tolerance(query);
    let mut distances = Vec::new();
    try_reserve_wasm(&mut distances, points.len(), "non-zero signed distances")?;
    distances.extend(points.iter().zip(&closest).map(|(&point, closest)| {
        snap_non_zero_boundary(
            stable_point_distance(point, closest.position),
            boundary_tolerance,
        )
    }));
    drop(closest);
    let mut unresolved = Vec::new();
    try_reserve_wasm(&mut unresolved, points.len(), "non-zero unresolved points")?;
    unresolved.extend(
        distances
            .iter()
            .enumerate()
            .filter_map(|(index, &distance)| (distance != 0.0).then_some(index)),
    );
    let work_per_attempt = MAX_RAYCAST_BATCH_ACTUAL_WORK
        .checked_div(NON_ZERO_WINDING_DIRECTIONS.len() as u64)
        .unwrap_or(MAX_RAYCAST_BATCH_ACTUAL_WORK);
    let hits_per_attempt = MAX_RAYCAST_BATCH_HITS
        .checked_div(NON_ZERO_WINDING_DIRECTIONS.len())
        .unwrap_or(MAX_RAYCAST_BATCH_HITS);
    for (attempt, &direction) in NON_ZERO_WINDING_DIRECTIONS.iter().enumerate() {
        if unresolved.is_empty() {
            break;
        }
        let mut rays = Vec::new();
        try_reserve_wasm(&mut rays, unresolved.len(), "non-zero winding rays")?;
        rays.extend(unresolved.iter().map(|&index| {
            (
                Ray::new(points[index], direction)
                    .expect("finite browser point and static non-zero direction"),
                f32::INFINITY,
            )
        }));
        let groups = query
            .raycast_all_batch_bounded(&rays, work_per_attempt, hits_per_attempt)
            .map_err(|error| js_error(error.to_string()))?;
        let mut retry = Vec::new();
        try_reserve_wasm(&mut retry, unresolved.len(), "non-zero retry points")?;
        let can_retry = attempt + 1 < NON_ZERO_WINDING_DIRECTIONS.len();
        for (&index, hits) in unresolved.iter().zip(groups) {
            if non_zero_hits_are_degenerate(&hits) {
                if !can_retry {
                    return Err(js_error(
                        "non-zero winding remained edge/vertex-degenerate after deterministic retries",
                    ));
                }
                retry.push(index);
            } else {
                distances[index] = non_zero_signed_distance(distances[index].abs(), &hits);
            }
        }
        unresolved = retry;
    }
    Ok(distances)
}

fn query_contains(
    query: &MeshQuery,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
) -> Result<bool, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(query.contains(point, fill_rule))
    } else {
        Ok(query_signed_distance(query, point, fill_rule)? < 0.0)
    }
}

fn query_containments(
    query: &MeshQuery,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
) -> Result<Vec<u8>, JsValue> {
    if fill_rule == WasmMeshQueryFillRule::EvenOdd {
        return collect_containments(
            points
                .iter()
                .map(|&point| query.contains(point, FillRule::EvenOdd)),
            points.len(),
        );
    }
    let distances = query_signed_distances(query, points, fill_rule)?;
    collect_containments(
        distances.into_iter().map(|distance| distance < 0.0),
        points.len(),
    )
}

fn classify_query_point(
    query: &MeshQuery,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
    surface_tolerance: f32,
) -> Result<WasmPointClassification, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(point_classification(query.classify(
            point,
            fill_rule,
            surface_tolerance,
        )))
    } else {
        Ok(classify_distance(
            query_signed_distance(query, point, fill_rule)?,
            surface_tolerance,
        ))
    }
}

fn query_classifications(
    query: &MeshQuery,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
    surface_tolerance: f32,
) -> Result<Vec<u8>, JsValue> {
    let distances = query_signed_distances(query, points, fill_rule)?;
    classifications_from_distances(&distances, surface_tolerance)
}

fn instance_signed_distance(
    instance: MeshQueryInstance<'_>,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
) -> Result<f32, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(instance.signed_distance(point, fill_rule))
    } else {
        instance_non_zero_signed_distances(instance, &[point]).map(|distances| distances[0])
    }
}

fn instance_signed_distances(
    instance: MeshQueryInstance<'_>,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
) -> Result<Vec<f32>, JsValue> {
    if fill_rule == WasmMeshQueryFillRule::NonZero {
        return instance_non_zero_signed_distances(instance, points);
    }
    let mut distances = Vec::new();
    try_reserve_wasm(&mut distances, points.len(), "transformed signed distances")?;
    let fill_rule = native_fill_rule(fill_rule).expect("non-zero handled above");
    distances.extend(
        points
            .iter()
            .map(|&point| instance.signed_distance(point, fill_rule)),
    );
    Ok(distances)
}

fn instance_non_zero_signed_distances(
    instance: MeshQueryInstance<'_>,
    points: &[Vec3],
) -> Result<Vec<f32>, JsValue> {
    validate_non_zero_point_work(instance.query(), points.len())?;
    let mut distances = Vec::new();
    try_reserve_wasm(
        &mut distances,
        points.len(),
        "transformed non-zero distances",
    )?;
    let boundary_tolerance = non_zero_instance_roundoff_tolerance(instance);
    distances.extend(points.iter().map(|&point| {
        let closest = instance.closest_point(point);
        snap_non_zero_boundary(
            stable_point_distance(point, closest.position),
            boundary_tolerance,
        )
    }));
    let mut unresolved = Vec::new();
    try_reserve_wasm(
        &mut unresolved,
        points.len(),
        "transformed non-zero unresolved points",
    )?;
    unresolved.extend(
        distances
            .iter()
            .enumerate()
            .filter_map(|(index, &distance)| (distance != 0.0).then_some(index)),
    );
    let work_per_attempt = MAX_RAYCAST_BATCH_ACTUAL_WORK
        .checked_div(NON_ZERO_WINDING_DIRECTIONS.len() as u64)
        .unwrap_or(MAX_RAYCAST_BATCH_ACTUAL_WORK);
    let hits_per_attempt = MAX_RAYCAST_BATCH_HITS
        .checked_div(NON_ZERO_WINDING_DIRECTIONS.len())
        .unwrap_or(MAX_RAYCAST_BATCH_HITS);
    for (attempt, &direction) in NON_ZERO_WINDING_DIRECTIONS.iter().enumerate() {
        if unresolved.is_empty() {
            break;
        }
        let mut rays = Vec::new();
        try_reserve_wasm(
            &mut rays,
            unresolved.len(),
            "transformed non-zero winding rays",
        )?;
        rays.extend(unresolved.iter().map(|&index| {
            (
                Ray::new(points[index], direction)
                    .expect("finite browser point and static non-zero direction"),
                f32::INFINITY,
            )
        }));
        let groups = instance
            .raycast_all_batch_bounded(&rays, work_per_attempt, hits_per_attempt)
            .map_err(|error| js_error(error.to_string()))?;
        let mut retry = Vec::new();
        try_reserve_wasm(
            &mut retry,
            unresolved.len(),
            "transformed non-zero retry points",
        )?;
        let can_retry = attempt + 1 < NON_ZERO_WINDING_DIRECTIONS.len();
        for (&index, hits) in unresolved.iter().zip(groups) {
            if non_zero_hits_are_degenerate(&hits) {
                if !can_retry {
                    return Err(js_error(
                        "non-zero winding remained edge/vertex-degenerate after deterministic retries",
                    ));
                }
                retry.push(index);
            } else {
                distances[index] = non_zero_signed_distance(distances[index].abs(), &hits);
            }
        }
        unresolved = retry;
    }
    Ok(distances)
}

fn instance_contains(
    instance: MeshQueryInstance<'_>,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
) -> Result<bool, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(instance.contains(point, fill_rule))
    } else {
        Ok(instance_signed_distance(instance, point, fill_rule)? < 0.0)
    }
}

fn instance_containments(
    instance: MeshQueryInstance<'_>,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
) -> Result<Vec<u8>, JsValue> {
    if fill_rule == WasmMeshQueryFillRule::EvenOdd {
        return collect_containments(
            points
                .iter()
                .map(|&point| instance.contains(point, FillRule::EvenOdd)),
            points.len(),
        );
    }
    let distances = instance_signed_distances(instance, points, fill_rule)?;
    collect_containments(
        distances.into_iter().map(|distance| distance < 0.0),
        points.len(),
    )
}

fn collect_containments(
    contained: impl Iterator<Item = bool>,
    point_count: usize,
) -> Result<Vec<u8>, JsValue> {
    let mut values = Vec::new();
    try_reserve_wasm(&mut values, point_count, "point containments")?;
    values.extend(contained.map(u8::from));
    Ok(values)
}

fn classify_instance_point(
    instance: MeshQueryInstance<'_>,
    point: Vec3,
    fill_rule: WasmMeshQueryFillRule,
    surface_tolerance: f32,
) -> Result<WasmPointClassification, JsValue> {
    if let Some(fill_rule) = native_fill_rule(fill_rule) {
        Ok(point_classification(instance.classify(
            point,
            fill_rule,
            surface_tolerance,
        )))
    } else {
        Ok(classify_distance(
            instance_signed_distance(instance, point, fill_rule)?,
            surface_tolerance,
        ))
    }
}

fn instance_classifications(
    instance: MeshQueryInstance<'_>,
    points: &[Vec3],
    fill_rule: WasmMeshQueryFillRule,
    surface_tolerance: f32,
) -> Result<Vec<u8>, JsValue> {
    let distances = instance_signed_distances(instance, points, fill_rule)?;
    classifications_from_distances(&distances, surface_tolerance)
}

fn non_zero_signed_distance(distance: f32, hits: &[RayHit]) -> f32 {
    if distance == 0.0 {
        return distance;
    }
    let winding = hits
        .iter()
        .fold(0_i64, |sum, hit| sum + if hit.front_face { 1 } else { -1 });
    if winding == 0 { distance } else { -distance }
}

fn non_zero_hits_are_degenerate(hits: &[RayHit]) -> bool {
    hits.iter().any(|hit| {
        hit.barycentric.min_element() <= NON_ZERO_DEGENERATE_BARYCENTRIC_EPSILON
            || hit.barycentric.max_element() >= 1.0 - NON_ZERO_DEGENERATE_BARYCENTRIC_EPSILON
    })
}

fn validate_non_zero_point_work(query: &MeshQuery, point_count: usize) -> Result<(), JsValue> {
    let relations = (point_count as u64)
        .checked_mul(query.mesh().triangle_count() as u64)
        .ok_or_else(|| js_error("non-zero point/triangle relation count overflow"))?;
    if relations > MAX_NON_ZERO_BATCH_POINT_TRIANGLE_RELATIONS {
        return Err(js_error(format!(
            "non-zero point batch has {relations} conservative point/triangle relations; the maximum is {MAX_NON_ZERO_BATCH_POINT_TRIANGLE_RELATIONS}"
        )));
    }
    Ok(())
}

fn stable_point_distance(a: Vec3, b: Vec3) -> f32 {
    (glam::DVec3::from(a) - glam::DVec3::from(b)).length() as f32
}

fn non_zero_query_roundoff_tolerance(query: &MeshQuery) -> f32 {
    let bounds = query.mesh().bounds();
    let coordinate_scale = bounds
        .min
        .abs()
        .max(bounds.max.abs())
        .max_element()
        .max(f32::MIN_POSITIVE);
    coordinate_scale * (16.0 * f32::EPSILON)
}

fn non_zero_instance_roundoff_tolerance(instance: MeshQueryInstance<'_>) -> f32 {
    let local = non_zero_query_roundoff_tolerance(instance.query()) * instance.uniform_scale();
    let translation = instance.transform().w_axis.truncate().abs().max_element();
    local + translation * (16.0 * f32::EPSILON)
}

fn snap_non_zero_boundary(distance: f32, tolerance: f32) -> f32 {
    if distance <= tolerance { 0.0 } else { distance }
}

fn point_classification(location: PointLocation) -> WasmPointClassification {
    match location {
        PointLocation::Outside => WasmPointClassification::Outside,
        PointLocation::Inside => WasmPointClassification::Inside,
        PointLocation::OnSurface => WasmPointClassification::Boundary,
    }
}

fn classify_distance(distance: f32, surface_tolerance: f32) -> WasmPointClassification {
    let tolerance = surface_tolerance.max(0.0);
    if distance.abs() <= tolerance {
        WasmPointClassification::Boundary
    } else if distance < 0.0 {
        WasmPointClassification::Inside
    } else {
        WasmPointClassification::Outside
    }
}

fn classifications_from_distances(
    distances: &[f32],
    surface_tolerance: f32,
) -> Result<Vec<u8>, JsValue> {
    let mut classifications = Vec::new();
    try_reserve_wasm(
        &mut classifications,
        distances.len(),
        "point classifications",
    )?;
    classifications.extend(
        distances
            .iter()
            .map(|&distance| classify_distance(distance, surface_tolerance) as u8),
    );
    Ok(classifications)
}

#[allow(clippy::too_many_arguments)]
fn browser_ray(
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    direction_x: f32,
    direction_y: f32,
    direction_z: f32,
) -> Result<Ray, JsValue> {
    Ray::new(
        Vec3::new(origin_x, origin_y, origin_z),
        Vec3::new(direction_x, direction_y, direction_z),
    )
    .map_err(|error| js_error(error.to_string()))
}

fn validate_ray_limit(max_distance: f32) -> Result<(), JsValue> {
    if max_distance.is_nan() || max_distance < 0.0 {
        Err(js_error(
            "ray maximum distance must be non-negative or positive infinity",
        ))
    } else {
        Ok(())
    }
}

fn browser_similarity_transform(values: Vec<f32>) -> Result<Mat4, JsValue> {
    let columns: [f32; 16] = values
        .try_into()
        .map_err(|_| js_error("mesh query transform must contain 16 column-major values"))?;
    Ok(Mat4::from_cols_array(&columns))
}

fn flatten_hit_vectors(hits: &[RayHit], select: impl Fn(RayHit) -> Vec3) -> Vec<f32> {
    let mut values = Vec::with_capacity(hits.len().saturating_mul(3));
    for &hit in hits {
        values.extend_from_slice(&select(hit).to_array());
    }
    values
}

fn js_error(message: impl AsRef<str>) -> JsValue {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    {
        let _ = message;
        JsValue::NULL
    }
    #[cfg(any(not(test), target_arch = "wasm32"))]
    {
        js_sys::Error::new(message.as_ref()).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_mesh(mesh: &Mesh) -> (Vec<f32>, Vec<u32>) {
        let positions = mesh
            .vertices()
            .iter()
            .flat_map(|position| position.iter().copied())
            .collect();
        let indices = mesh
            .triangles()
            .iter()
            .flat_map(|triangle| triangle.iter().copied())
            .collect();
        (positions, indices)
    }

    #[derive(Debug, PartialEq)]
    struct ClosestSnapshot {
        positions: Vec<f32>,
        normals: Vec<f32>,
        distances: Vec<f32>,
        triangles: Vec<u32>,
        barycentrics: Vec<f32>,
    }

    fn closest_snapshot(mut result: WasmClosestPoints) -> ClosestSnapshot {
        ClosestSnapshot {
            positions: result.take_positions(),
            normals: result.take_geometric_normals(),
            distances: result.take_distances(),
            triangles: result.take_triangle_ids(),
            barycentrics: result.take_barycentrics(),
        }
    }

    fn scalar_closest_snapshot(query: &WasmMeshQuery, points: &[f32]) -> ClosestSnapshot {
        let mut snapshot = ClosestSnapshot {
            positions: Vec::new(),
            normals: Vec::new(),
            distances: Vec::new(),
            triangles: Vec::new(),
            barycentrics: Vec::new(),
        };
        for point in points.chunks_exact(3) {
            let closest =
                closest_snapshot(query.closest_point(point[0], point[1], point[2]).unwrap());
            snapshot.positions.extend(closest.positions);
            snapshot.normals.extend(closest.normals);
            snapshot.distances.extend(closest.distances);
            snapshot.triangles.extend(closest.triangles);
            snapshot.barycentrics.extend(closest.barycentrics);
        }
        snapshot
    }

    #[test]
    fn live_fixtures_use_medium_detail_cutter() {
        let expected_triangles =
            2 * DEFAULT_CUTTER_SEGMENTS as usize * (DEFAULT_CUTTER_RINGS as usize - 1);
        let cutter = make_default_cutter(0.82).unwrap();
        assert_eq!(cutter.triangle_count(), expected_triangles);
    }

    #[test]
    fn scanned_visual_fixtures_receive_deeper_peeling() {
        assert_eq!(visual_depth_layers_per_face("small"), 2);
        assert_eq!(visual_depth_layers_per_face("giant"), 2);
        assert_eq!(visual_depth_layers_per_face("real-rock"), 4);
        assert_eq!(visual_depth_layers_per_face("lion"), 4);
        assert_eq!(visual_depth_layers_per_face("tyrannosaurus"), 4);
        assert_eq!(visual_depth_layers_per_face("triceratops-frame-3"), 4);
    }

    #[test]
    fn browser_raycast_reuses_local_bvh_for_transformed_instances() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let (positions, indices) = flat_mesh(&cube);
        let query = WasmMeshQuery::new(positions.clone(), indices.clone()).unwrap();
        let fast = WasmMeshQuery::with_build_strategy(positions, indices, "fast-build".to_owned())
            .unwrap();
        assert_eq!(query.build_strategy(), "trace-optimized");
        assert_eq!(fast.build_strategy(), "fast-build");
        assert!(query.acceleration_bytes() > 0.0);
        assert_eq!(query.source_bytes(), 8.0 * 12.0 + 12.0 * 12.0);
        assert_eq!(
            query.retained_bytes(),
            query.source_bytes() + query.acceleration_bytes()
        );
        assert!(
            query.estimated_retained_bytes() >= query.retained_bytes(),
            "estimated={} retained={}",
            query.estimated_retained_bytes(),
            query.retained_bytes()
        );

        let local = query
            .raycast_all(0.23, 0.11, 3.0, 0.0, 0.0, -1.0, 10.0)
            .unwrap();
        assert_eq!(local.hit_count(), 2);
        assert_eq!(local.distances(), vec![2.0, 4.0]);
        assert_eq!(local.front_faces(), vec![1, 0]);
        assert_eq!(local.positions().len(), 6);
        assert_eq!(local.barycentrics().len(), 6);
        assert_eq!(local.geometric_normals().len(), 6);
        let fast_local = fast
            .raycast_all(0.23, 0.11, 3.0, 0.0, 0.0, -1.0, 10.0)
            .unwrap();
        assert_eq!(fast_local.triangle_ids(), local.triangle_ids());
        assert_eq!(fast_local.distances(), local.distances());

        let batch = query
            .raycast_batch(
                vec![
                    0.23, 0.11, 3.0, 0.0, 0.0, -1.0, 10.0, // two hits
                    4.0, 4.0, 4.0, 1.0, 0.0, 0.0, 10.0, // miss
                ],
                true,
            )
            .unwrap();
        assert_eq!(batch.ray_count(), 2);
        assert_eq!(batch.hit_count(), 2);
        assert_eq!(batch.offsets(), vec![0, 2, 2]);
        assert_eq!(batch.distances(), vec![2.0, 4.0]);
        assert_eq!(batch.triangle_ids(), local.triangle_ids());
        assert_eq!(batch.positions().len(), 6);
        assert_eq!(batch.barycentrics().len(), 6);
        assert_eq!(batch.geometric_normals().len(), 6);

        let mut consumable = query
            .raycast_batch(vec![0.23, 0.11, 3.0, 0.0, 0.0, -1.0, 10.0], true)
            .unwrap();
        let expected_offsets = consumable.offsets();
        let expected_triangles = consumable.triangle_ids();
        let expected_distances = consumable.distances();
        let expected_faces = consumable.front_faces();
        let expected_positions = consumable.positions();
        let expected_barycentrics = consumable.barycentrics();
        let expected_normals = consumable.geometric_normals();
        assert_eq!(consumable.take_offsets(), expected_offsets);
        assert!(consumable.take_offsets().is_empty());
        assert_eq!(consumable.take_triangle_ids(), expected_triangles);
        assert_eq!(consumable.take_distances(), expected_distances);
        assert_eq!(consumable.take_front_faces(), expected_faces);
        assert_eq!(consumable.take_positions(), expected_positions);
        assert_eq!(consumable.take_barycentrics(), expected_barycentrics);
        assert_eq!(consumable.take_geometric_normals(), expected_normals);
        assert!(consumable.take_triangle_ids().is_empty());

        let nearest_batch = query
            .raycast_batch(vec![0.23, 0.11, 3.0, 0.0, 0.0, -1.0, 10.0], false)
            .unwrap();
        assert_eq!(nearest_batch.offsets(), vec![0, 1]);
        assert_eq!(nearest_batch.distances(), vec![2.0]);

        let transform = Mat4::from_translation(Vec3::new(5.0, -2.0, 1.0));
        let world = query
            .raycast_all_transformed(
                transform.to_cols_array().to_vec(),
                5.23,
                -1.89,
                4.0,
                0.0,
                0.0,
                -1.0,
                10.0,
            )
            .unwrap();
        assert_eq!(world.triangle_ids(), local.triangle_ids());
        assert_eq!(world.distances(), local.distances());
        assert_eq!(world.front_faces(), local.front_faces());
        for (world, local) in world
            .positions()
            .chunks_exact(3)
            .zip(local.positions().chunks_exact(3))
        {
            assert_eq!(world[0], local[0] + 5.0);
            assert_eq!(world[1], local[1] - 2.0);
            assert_eq!(world[2], local[2] + 1.0);
        }

        let transformed_rays = vec![
            5.23, -1.89, 4.0, 0.0, 0.0, -1.0, 10.0, // two hits
            20.0, 20.0, 20.0, 1.0, 0.0, 0.0, 10.0, // miss
        ];
        let transformed_batch = query
            .raycast_batch_transformed(
                transform.to_cols_array().to_vec(),
                transformed_rays.clone(),
                true,
            )
            .unwrap();
        assert_eq!(transformed_batch.offsets(), vec![0, 2, 2]);
        assert_eq!(transformed_batch.triangle_ids(), world.triangle_ids());
        assert_eq!(transformed_batch.distances(), world.distances());
        assert_eq!(transformed_batch.positions(), world.positions());
        assert_eq!(transformed_batch.barycentrics(), world.barycentrics());
        assert_eq!(
            transformed_batch.geometric_normals(),
            world.geometric_normals()
        );
        assert_eq!(transformed_batch.front_faces(), world.front_faces());

        let transformed_nearest = query
            .raycast_batch_transformed(transform.to_cols_array().to_vec(), transformed_rays, false)
            .unwrap();
        let scalar_nearest = query
            .raycast_transformed(
                transform.to_cols_array().to_vec(),
                5.23,
                -1.89,
                4.0,
                0.0,
                0.0,
                -1.0,
                10.0,
            )
            .unwrap();
        assert_eq!(transformed_nearest.offsets(), vec![0, 1, 1]);
        assert_eq!(
            transformed_nearest.triangle_ids(),
            scalar_nearest.triangle_ids()
        );
        assert_eq!(transformed_nearest.distances(), scalar_nearest.distances());
        assert_eq!(transformed_nearest.positions(), scalar_nearest.positions());
    }

    #[test]
    fn browser_raycast_retains_coincident_and_reversed_soup_facets() {
        let query = WasmMeshQuery::new(
            vec![-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0],
            vec![0, 1, 2, 0, 1, 2, 2, 1, 0],
        )
        .unwrap();

        let hits = query
            .raycast_all(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 2.0)
            .unwrap();
        assert_eq!(hits.hit_count(), 3);
        assert_eq!(hits.triangle_ids(), vec![0, 1, 2]);
        assert_eq!(hits.distances(), vec![1.0; 3]);
        assert_eq!(hits.front_faces(), vec![1, 1, 0]);

        let closest = query.raycast(0.0, 0.0, 1.0, 0.0, 0.0, -1.0).unwrap();
        assert_eq!(closest.hit_count(), 1);
        assert_eq!(closest.triangle_ids(), vec![0]);
        assert_eq!(
            query
                .raycast_max(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.5)
                .unwrap()
                .hit_count(),
            0
        );

        let transform = Mat4::from_translation(Vec3::new(-3.0, 2.0, 0.5));
        let transformed = query
            .raycast_batch_transformed(
                transform.to_cols_array().to_vec(),
                vec![-3.0, 2.0, 1.5, 0.0, 0.0, -1.0, 2.0],
                true,
            )
            .unwrap();
        let scalar = query
            .raycast_all_transformed(
                transform.to_cols_array().to_vec(),
                -3.0,
                2.0,
                1.5,
                0.0,
                0.0,
                -1.0,
                2.0,
            )
            .unwrap();
        assert_eq!(transformed.offsets(), vec![0, 3]);
        assert_eq!(transformed.triangle_ids(), scalar.triangle_ids());
        assert_eq!(transformed.front_faces(), scalar.front_faces());
        assert_eq!(transformed.distances(), scalar.distances());

        let native_ray = Ray::new(Vec3::Z, -Vec3::Z).unwrap();
        let duplicate_rays = vec![(native_ray, 2.0), (native_ray, 2.0)];
        assert!(
            query
                .query
                .raycast_all_batch_bounded(&duplicate_rays, 1_000, 5)
                .is_err()
        );
        let transformed_native_ray = Ray::new(Vec3::new(-3.0, 2.0, 1.5), -Vec3::Z).unwrap();
        let transformed_duplicate_rays = vec![(transformed_native_ray, 2.0); 2];
        assert!(
            query
                .query
                .instance(transform)
                .unwrap()
                .raycast_all_batch_bounded(&transformed_duplicate_rays, 1_000, 5)
                .is_err()
        );
    }

    #[test]
    fn browser_transformed_raycast_batch_rejects_malformed_inputs_and_limits() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let (positions, indices) = flat_mesh(&cube);
        let query = WasmMeshQuery::new(positions, indices).unwrap();
        let identity = Mat4::IDENTITY.to_cols_array().to_vec();

        assert!(
            query
                .raycast_batch_transformed(identity.clone(), vec![0.0; 6], false)
                .is_err()
        );
        assert!(
            query
                .raycast_batch_transformed(
                    identity.clone(),
                    vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    false,
                )
                .is_err()
        );
        assert!(
            query
                .raycast_batch_transformed(
                    identity.clone(),
                    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0],
                    false,
                )
                .is_err()
        );
        assert!(
            query
                .raycast_batch_transformed(
                    vec![0.0; 15],
                    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                    false,
                )
                .is_err()
        );
        for magnitude in [1.0e30, 1.0e-40] {
            let hits = query
                .raycast_batch_transformed(
                    identity.clone(),
                    vec![0.23, -0.17, 3.0, 0.0, 0.0, -magnitude, 10.0],
                    false,
                )
                .unwrap();
            assert_eq!(hits.offsets(), vec![0, 1]);
            assert_eq!(hits.distances(), vec![2.0]);
        }
        assert!(validate_raycast_batch_length((MAX_MESH_QUERY_RAYS + 1) * 7, "test rays").is_err());
        let excessive_relations =
            (MAX_RAYCAST_BATCH_RELATIONS / cube.triangle_count() as u64 + 1) as usize;
        assert!(validate_raycast_batch_work(&query.query, excessive_relations).is_err());
        assert_eq!(
            validate_raycast_relation_counts(4_096, 2_651_904).unwrap(),
            10_862_198_784
        );
        let extreme_distance = stable_point_distance(Vec3::splat(f32::MAX), Vec3::splat(-f32::MAX));
        assert!(extreme_distance.is_infinite() && extreme_distance.is_sign_positive());
        let extreme_query = WasmMeshQuery::new(
            vec![2.0e38, 0.0, 0.0, 0.0, 2.0e38, 0.0, 0.0, 0.0, 2.0e38],
            vec![0, 1, 2],
        )
        .unwrap();
        assert!(
            extreme_query
                .closest_point_transformed(
                    Mat4::from_scale(Vec3::splat(2.0)).to_cols_array().to_vec(),
                    0.0,
                    0.0,
                    0.0,
                )
                .is_err()
        );
    }

    #[test]
    fn browser_mesh_query_caps_admit_giant_and_sparse_five_million_vertex_counts() {
        const GIANT_VERTICES: usize = 1_325_954;
        const GIANT_TRIANGLES: usize = 2_651_904;
        let expected_source = 47_734_296;
        let giant = validate_mesh_query_counts(
            GIANT_VERTICES,
            GIANT_TRIANGLES,
            MeshQueryBuildStrategy::TraceOptimized,
        )
        .unwrap();
        assert_eq!(giant.source_bytes, expected_source);
        assert_eq!(
            giant.estimated_retained_bytes,
            expected_source + GIANT_TRIANGLES * ESTIMATED_QUERY_BVH_BYTES_PER_TRIANGLE
        );
        assert!(giant.estimated_workspace_bytes <= MAX_MESH_QUERY_WORKSPACE_BYTES);
        assert_eq!(
            WasmMeshQuery::estimate_retained_bytes(
                GIANT_VERTICES as f64,
                GIANT_TRIANGLES as f64,
                "trace-optimized".to_owned(),
            )
            .unwrap(),
            giant.estimated_retained_bytes as f64
        );
        assert!(
            validate_mesh_query_counts(5_000_000, 1, MeshQueryBuildStrategy::FastBuild,).is_ok()
        );
        assert!(
            validate_mesh_query_counts(
                MAX_MESH_QUERY_SOURCE_VERTICES + 1,
                1,
                MeshQueryBuildStrategy::TraceOptimized,
            )
            .is_err()
        );
        assert!(
            validate_mesh_query_counts(
                3,
                MAX_MESH_QUERY_SOURCE_TRIANGLES + 1,
                MeshQueryBuildStrategy::TraceOptimized,
            )
            .is_err()
        );
        assert!(validate_mesh_query_counts(0, 1, MeshQueryBuildStrategy::TraceOptimized).is_err());
        for (vertices, triangles) in [
            (3.9, 1.0),
            (f64::from(u32::MAX) + 4.0, 1.0),
            (f64::NAN, 1.0),
            (3.0, f64::INFINITY),
        ] {
            assert!(
                WasmMeshQuery::estimate_retained_bytes(
                    vertices,
                    triangles,
                    "trace-optimized".to_owned(),
                )
                .is_err()
            );
        }

        assert!(WasmMeshQuery::new(vec![0.0, f32::NAN, 0.0], vec![0, 0, 0]).is_err());
        assert!(
            WasmMeshQuery::new(
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, 3],
            )
            .is_err()
        );
    }

    #[test]
    fn browser_closest_distance_and_classification_batches_match_scalar_calls_exactly() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let native_query = MeshQuery::new(&cube);
        let (positions, indices) = flat_mesh(&cube);
        let query = WasmMeshQuery::new(positions, indices).unwrap();
        let points = vec![
            0.0, 0.0, 0.0, // inside
            2.0, 0.2, -0.3, // outside
            1.0, 0.2, -0.3, // boundary
            -0.4, 1.7, 0.6, // outside nearest another face
        ];

        let expected = scalar_closest_snapshot(&query, &points);
        let mut batch = query.closest_points(points.clone()).unwrap();
        assert_eq!(batch.point_count(), 4);
        assert_eq!(closest_snapshot(batch), expected);

        // Take methods transfer each allocation once rather than cloning it.
        batch = query.closest_points(Vec::new()).unwrap();
        assert!(batch.take_positions().is_empty());
        assert!(batch.take_positions().is_empty());

        for fill_rule in [
            WasmMeshQueryFillRule::EvenOdd,
            WasmMeshQueryFillRule::NonZero,
            WasmMeshQueryFillRule::OrientedSheet,
        ] {
            let scalar = points
                .chunks_exact(3)
                .map(|point| {
                    query
                        .signed_distance(point[0], point[1], point[2], fill_rule)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                query.signed_distances(points.clone(), fill_rule).unwrap(),
                scalar
            );

            let scalar_classifications = points
                .chunks_exact(3)
                .map(|point| {
                    query
                        .classify(point[0], point[1], point[2], fill_rule, 1.0e-6)
                        .unwrap() as u8
                })
                .collect::<Vec<_>>();
            assert_eq!(
                query
                    .classify_points(points.clone(), fill_rule, 1.0e-6)
                    .unwrap(),
                scalar_classifications
            );
            let scalar_containments = points
                .chunks_exact(3)
                .map(|point| {
                    u8::from(
                        query
                            .contains(point[0], point[1], point[2], fill_rule)
                            .unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(
                query.contains_points(points.clone(), fill_rule).unwrap(),
                scalar_containments
            );
        }

        for (browser_fill, native_fill) in [
            (WasmMeshQueryFillRule::EvenOdd, FillRule::EvenOdd),
            (
                WasmMeshQueryFillRule::OrientedSheet,
                FillRule::OrientedSheet,
            ),
        ] {
            for point in points.chunks_exact(3) {
                let point_vector = Vec3::new(point[0], point[1], point[2]);
                assert_eq!(
                    query
                        .signed_distance(point[0], point[1], point[2], browser_fill)
                        .unwrap(),
                    native_query.signed_distance(point_vector, native_fill)
                );
                assert_eq!(
                    query
                        .classify(point[0], point[1], point[2], browser_fill, 1.0e-6,)
                        .unwrap(),
                    point_classification(native_query.classify(point_vector, native_fill, 1.0e-6,))
                );
            }
        }

        assert!(
            query
                .contains(0.0, 0.0, 0.0, WasmMeshQueryFillRule::EvenOdd)
                .unwrap()
        );
        assert_eq!(
            query
                .classify(1.0, 0.2, -0.3, WasmMeshQueryFillRule::EvenOdd, 1.0e-6,)
                .unwrap(),
            WasmPointClassification::Boundary
        );
        let boundary_contains = query
            .contains(1.0, 0.2, -0.3, WasmMeshQueryFillRule::EvenOdd)
            .unwrap();
        assert_eq!(
            query
                .contains_points(vec![1.0, 0.2, -0.3], WasmMeshQueryFillRule::EvenOdd,)
                .unwrap(),
            vec![u8::from(boundary_contains)]
        );
        assert_eq!(
            mesh_query_fill_rule_name(WasmMeshQueryFillRule::NonZero),
            "non-zero"
        );
        assert_eq!(
            parse_mesh_query_fill_rule("even-odd").unwrap(),
            WasmMeshQueryFillRule::EvenOdd
        );
    }

    #[test]
    fn browser_non_zero_winding_preserves_duplicate_and_reversed_soup_semantics() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let mut duplicated_triangles = cube.triangles().to_vec();
        duplicated_triangles.extend_from_slice(cube.triangles());
        let duplicated = Mesh::new(cube.vertices().to_vec(), duplicated_triangles).unwrap();
        assert!(duplicated.topology_report().non_manifold_edges > 0);
        let (positions, indices) = flat_mesh(&duplicated);
        let duplicate_query = WasmMeshQuery::new(positions, indices).unwrap();
        let duplicate_distance = duplicate_query
            .signed_distance(0.0, 0.0, 0.0, WasmMeshQueryFillRule::NonZero)
            .unwrap();
        assert!(duplicate_distance < 0.0);
        assert_eq!(
            duplicate_query
                .signed_distances(vec![0.0, 0.0, 0.0], WasmMeshQueryFillRule::NonZero)
                .unwrap(),
            vec![duplicate_distance]
        );
        assert_eq!(
            duplicate_query
                .signed_distance_transformed(
                    Mat4::IDENTITY.to_cols_array().to_vec(),
                    0.0,
                    0.0,
                    0.0,
                    WasmMeshQueryFillRule::NonZero,
                )
                .unwrap(),
            duplicate_distance
        );

        let mut cancelling_triangles = cube.triangles().to_vec();
        cancelling_triangles.extend(
            cube.triangles()
                .iter()
                .map(|triangle| [triangle[0], triangle[2], triangle[1]]),
        );
        let cancelling = Mesh::new(cube.vertices().to_vec(), cancelling_triangles).unwrap();
        let (positions, indices) = flat_mesh(&cancelling);
        let cancelling_query = WasmMeshQuery::new(positions, indices).unwrap();
        let cancelling_distance = cancelling_query
            .signed_distance(0.0, 0.0, 0.0, WasmMeshQueryFillRule::NonZero)
            .unwrap();
        assert!(cancelling_distance > 0.0);
        assert_eq!(
            cancelling_query
                .signed_distances(vec![0.0, 0.0, 0.0], WasmMeshQueryFillRule::NonZero)
                .unwrap(),
            vec![cancelling_distance]
        );

        let (positions, indices) = flat_mesh(&cube);
        let cube_query = WasmMeshQuery::new(positions, indices).unwrap();
        let corner = Vec3::splat(-1.0);
        let edge = Vec3::new(-1.0, -1.0, 0.0);
        let outside_points = [
            corner - NON_ZERO_WINDING_DIRECTIONS[0] * 2.0,
            edge - NON_ZERO_WINDING_DIRECTIONS[0] * 2.0,
        ];
        let packed = outside_points
            .iter()
            .flat_map(|point| point.to_array())
            .collect::<Vec<_>>();
        let batch = cube_query
            .signed_distances(packed, WasmMeshQueryFillRule::NonZero)
            .unwrap();
        for (&point, &distance) in outside_points.iter().zip(&batch) {
            let scalar = cube_query
                .signed_distance(point.x, point.y, point.z, WasmMeshQueryFillRule::NonZero)
                .unwrap();
            assert_eq!(scalar, distance);
            assert!(
                distance > 0.0,
                "outside point {point:?} was classified inside"
            );
        }
        let transform_matrix = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.7),
            glam::Quat::from_rotation_y(0.31),
            Vec3::new(3.0, -2.0, 0.7),
        );
        let transformed_point = transform_matrix.transform_point3(outside_points[0]);
        let transformed_scalar = cube_query
            .signed_distance_transformed(
                transform_matrix.to_cols_array().to_vec(),
                transformed_point.x,
                transformed_point.y,
                transformed_point.z,
                WasmMeshQueryFillRule::NonZero,
            )
            .unwrap();
        let transformed_batch = cube_query
            .signed_distances_transformed(
                transform_matrix.to_cols_array().to_vec(),
                transformed_point.to_array().to_vec(),
                WasmMeshQueryFillRule::NonZero,
            )
            .unwrap();
        assert_eq!(transformed_batch, vec![transformed_scalar]);
        assert!(transformed_scalar > 0.0);

        let boundary_points = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::ONE,
        ];
        let packed_boundaries = boundary_points
            .iter()
            .flat_map(|point| point.to_array())
            .collect::<Vec<_>>();
        assert_eq!(
            cube_query
                .signed_distances(packed_boundaries.clone(), WasmMeshQueryFillRule::NonZero,)
                .unwrap(),
            vec![0.0; boundary_points.len()]
        );
        assert_eq!(
            cube_query
                .contains_points(packed_boundaries.clone(), WasmMeshQueryFillRule::NonZero,)
                .unwrap(),
            vec![0; boundary_points.len()]
        );
        assert_eq!(
            cube_query
                .classify_points(packed_boundaries, WasmMeshQueryFillRule::NonZero, 0.0,)
                .unwrap(),
            vec![WasmPointClassification::Boundary as u8; boundary_points.len()]
        );
        for point in boundary_points {
            assert_eq!(
                cube_query
                    .signed_distance(point.x, point.y, point.z, WasmMeshQueryFillRule::NonZero)
                    .unwrap(),
                0.0
            );
        }
        let transformed_boundaries = boundary_points
            .iter()
            .flat_map(|&point| transform_matrix.transform_point3(point).to_array())
            .collect::<Vec<_>>();
        assert_eq!(
            cube_query
                .signed_distances_transformed(
                    transform_matrix.to_cols_array().to_vec(),
                    transformed_boundaries,
                    WasmMeshQueryFillRule::NonZero,
                )
                .unwrap(),
            vec![0.0; boundary_points.len()]
        );

        let huge_transform = Mat4::from_scale(Vec3::splat(1.0e20));
        let huge_outside = huge_transform.transform_point3(Vec3::new(2.0, 0.2, -0.3));
        let huge_scalar = cube_query
            .signed_distance_transformed(
                huge_transform.to_cols_array().to_vec(),
                huge_outside.x,
                huge_outside.y,
                huge_outside.z,
                WasmMeshQueryFillRule::NonZero,
            )
            .unwrap();
        assert!(huge_scalar.is_finite());
        assert!((huge_scalar / 1.0e20 - 1.0).abs() <= 2.0e-6);
        assert_eq!(
            cube_query
                .signed_distances_transformed(
                    huge_transform.to_cols_array().to_vec(),
                    huge_outside.to_array().to_vec(),
                    WasmMeshQueryFillRule::NonZero,
                )
                .unwrap(),
            vec![huge_scalar]
        );

        let mut adversarial_vertices = Vec::new();
        let mut adversarial_triangles = Vec::new();
        for direction in NON_ZERO_WINDING_DIRECTIONS {
            let direction = Ray::new(Vec3::ZERO, direction).unwrap().direction();
            let helper = if direction.x.abs() < 0.8 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let tangent = direction.cross(helper).normalize() * 0.2;
            let bitangent = direction.cross(tangent).normalize() * 0.2;
            let first = adversarial_vertices.len() as u32;
            adversarial_vertices.extend([
                direction.to_array(),
                (direction + tangent).to_array(),
                (direction + bitangent).to_array(),
            ]);
            adversarial_triangles.push([first, first + 1, first + 2]);
        }
        let adversarial = Mesh::new(adversarial_vertices, adversarial_triangles).unwrap();
        let (positions, indices) = flat_mesh(&adversarial);
        let adversarial_query = WasmMeshQuery::new(positions, indices).unwrap();
        assert!(
            adversarial_query
                .signed_distance(0.0, 0.0, 0.0, WasmMeshQueryFillRule::NonZero)
                .is_err()
        );
        assert!(
            adversarial_query
                .signed_distances(vec![0.0, 0.0, 0.0], WasmMeshQueryFillRule::NonZero)
                .is_err()
        );
        assert!(
            adversarial_query
                .signed_distance_transformed(
                    Mat4::IDENTITY.to_cols_array().to_vec(),
                    0.0,
                    0.0,
                    0.0,
                    WasmMeshQueryFillRule::NonZero,
                )
                .is_err()
        );

        let sheet = crater::primitives::sheet(2.0).unwrap();
        let (positions, indices) = flat_mesh(&sheet);
        let sheet_query = WasmMeshQuery::new(positions, indices).unwrap();
        assert_ne!(
            sheet_query
                .contains(0.0, 0.2, 0.0, WasmMeshQueryFillRule::OrientedSheet)
                .unwrap(),
            sheet_query
                .contains(0.0, -0.2, 0.0, WasmMeshQueryFillRule::OrientedSheet)
                .unwrap()
        );
    }

    #[test]
    fn browser_transformed_point_queries_retain_the_prepared_source() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let (positions, indices) = flat_mesh(&cube);
        let query = WasmMeshQuery::new(positions, indices).unwrap();
        let transform_matrix = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.5),
            glam::Quat::from_rotation_z(0.31),
            Vec3::new(3.0, -2.0, 0.7),
        );
        let transform = transform_matrix.to_cols_array().to_vec();
        let boundary = transform_matrix.transform_point3(Vec3::new(1.0, 0.2, -0.3));
        let mut points = vec![
            3.0, -2.0, 0.7, // inside
            5.4, -1.7, 0.2, // outside
            2.8, -0.7, 1.1, // another interior/exterior sample
        ];
        points.extend_from_slice(&boundary.to_array());

        let scalar_closest = points
            .chunks_exact(3)
            .map(|point| {
                closest_snapshot(
                    query
                        .closest_point_transformed(transform.clone(), point[0], point[1], point[2])
                        .unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let batch = closest_snapshot(
            query
                .closest_points_transformed(transform.clone(), points.clone())
                .unwrap(),
        );
        assert_eq!(
            batch.positions,
            scalar_closest
                .iter()
                .flat_map(|sample| sample.positions.iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            batch.normals,
            scalar_closest
                .iter()
                .flat_map(|sample| sample.normals.iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            batch.distances,
            scalar_closest
                .iter()
                .flat_map(|sample| sample.distances.iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            batch.triangles,
            scalar_closest
                .iter()
                .flat_map(|sample| sample.triangles.iter().copied())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            batch.barycentrics,
            scalar_closest
                .iter()
                .flat_map(|sample| sample.barycentrics.iter().copied())
                .collect::<Vec<_>>()
        );

        for fill_rule in [
            WasmMeshQueryFillRule::EvenOdd,
            WasmMeshQueryFillRule::NonZero,
            WasmMeshQueryFillRule::OrientedSheet,
        ] {
            let scalar = points
                .chunks_exact(3)
                .map(|point| {
                    query
                        .signed_distance_transformed(
                            transform.clone(),
                            point[0],
                            point[1],
                            point[2],
                            fill_rule,
                        )
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                query
                    .signed_distances_transformed(transform.clone(), points.clone(), fill_rule)
                    .unwrap(),
                scalar
            );
            let classifications = query
                .classify_points_transformed(transform.clone(), points.clone(), fill_rule, 1.0e-6)
                .unwrap();
            let containments = query
                .contains_points_transformed(transform.clone(), points.clone(), fill_rule)
                .unwrap();
            assert_eq!(classifications[3], WasmPointClassification::Boundary as u8);
            for ((point, classification), containment) in points
                .chunks_exact(3)
                .zip(classifications)
                .zip(containments)
            {
                assert_eq!(
                    query
                        .classify_transformed(
                            transform.clone(),
                            point[0],
                            point[1],
                            point[2],
                            fill_rule,
                            1.0e-6,
                        )
                        .unwrap() as u8,
                    classification
                );
                assert_eq!(
                    query
                        .contains_transformed(
                            transform.clone(),
                            point[0],
                            point[1],
                            point[2],
                            fill_rule,
                        )
                        .unwrap(),
                    containment != 0
                );
            }
        }
    }

    #[test]
    fn browser_point_queries_reject_malformed_or_non_finite_inputs() {
        let cube = crater::primitives::cube(2.0).unwrap();
        let (positions, indices) = flat_mesh(&cube);
        let query = WasmMeshQuery::new(positions, indices).unwrap();

        assert!(query.closest_points(vec![0.0, 1.0]).is_err());
        assert!(query.closest_points(vec![0.0, f32::NAN, 1.0]).is_err());
        assert!(
            query
                .contains_points(vec![0.0, 1.0], WasmMeshQueryFillRule::EvenOdd)
                .is_err()
        );
        assert!(
            query
                .contains_points(
                    vec![0.0, f32::NEG_INFINITY, 1.0],
                    WasmMeshQueryFillRule::EvenOdd,
                )
                .is_err()
        );
        assert!(query.closest_point(f32::INFINITY, 0.0, 0.0).is_err());
        assert!(
            query
                .classify(0.0, 0.0, 0.0, WasmMeshQueryFillRule::EvenOdd, f32::NAN,)
                .is_err()
        );
        assert!(
            query
                .contains_points_transformed(
                    vec![0.0; 15],
                    vec![0.0, 0.0, 0.0],
                    WasmMeshQueryFillRule::EvenOdd,
                )
                .is_err()
        );
        assert!(
            query
                .closest_point_transformed(vec![0.0; 15], 0.0, 0.0, 0.0)
                .is_err()
        );
        assert!(
            query
                .closest_point_transformed(
                    Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0))
                        .to_cols_array()
                        .to_vec(),
                    0.0,
                    0.0,
                    0.0,
                )
                .is_err()
        );
        assert!(parse_mesh_query_fill_rule("winding-maybe").is_err());

        let over_limit = vec![0.0; (MAX_MESH_QUERY_POINTS + 1) * 3];
        assert!(validate_query_point_values(&over_limit, "test points").is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "manual release-mode packed/direct Wasm-wrapper A/B benchmark"]
    fn benchmark_packed_closest_points_against_direct_wrapper_calls() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        #[derive(Clone, Copy)]
        struct Distribution {
            median: Duration,
            p95: Duration,
            p99: Duration,
            mad: Duration,
        }

        fn percentile(sorted: &[Duration], percentile: usize) -> Duration {
            let index = sorted
                .len()
                .saturating_mul(percentile)
                .div_ceil(100)
                .saturating_sub(1)
                .min(sorted.len().saturating_sub(1));
            sorted[index]
        }

        fn distribution(mut samples: Vec<Duration>) -> Distribution {
            samples.sort_unstable();
            let median = samples[samples.len() / 2];
            let mut deviations = samples
                .iter()
                .map(|sample| sample.abs_diff(median))
                .collect::<Vec<_>>();
            deviations.sort_unstable();
            Distribution {
                median,
                p95: percentile(&samples, 95),
                p99: percentile(&samples, 99),
                mad: deviations[deviations.len() / 2],
            }
        }

        let mesh = crater::primitives::deformed_sphere(1.0, 160, 96).unwrap();
        let (positions, indices) = flat_mesh(&mesh);
        let query = WasmMeshQuery::new(positions, indices).unwrap();
        let points = (0..4_096)
            .flat_map(|index| {
                let phase = index as f32 * 0.618_034;
                [
                    phase.sin() * 1.7,
                    (phase * 1.37).cos() * 1.5,
                    (phase * 0.73).sin() * 1.6,
                ]
            })
            .collect::<Vec<_>>();

        let direct = || scalar_closest_snapshot(&query, black_box(&points));
        let packed = || closest_snapshot(query.closest_points(black_box(points.clone())).unwrap());
        assert_eq!(direct(), packed());

        let mut direct_times = Vec::with_capacity(11);
        let mut packed_times = Vec::with_capacity(11);
        for pair in 0..11 {
            let measure = |run: &dyn Fn() -> ClosestSnapshot| {
                let started = Instant::now();
                black_box(run());
                started.elapsed()
            };
            if pair & 1 == 0 {
                direct_times.push(measure(&direct));
                packed_times.push(measure(&packed));
            } else {
                packed_times.push(measure(&packed));
                direct_times.push(measure(&direct));
            }
        }

        let direct = distribution(direct_times);
        let packed = distribution(packed_times);
        let speedup = direct.median.as_secs_f64() / packed.median.as_secs_f64();
        let verdict = if speedup >= 1.05 {
            "material-win"
        } else {
            "no-material-win"
        };
        eprintln!(
            "closest-point wrapper A/B (4096 points, 11 order-balanced pairs; native proxy excludes JS/Wasm crossing): direct median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; packed median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; speedup={speedup:.2}x {verdict}",
            direct.median.as_secs_f64() * 1_000.0,
            direct.p95.as_secs_f64() * 1_000.0,
            direct.p99.as_secs_f64() * 1_000.0,
            direct.mad.as_secs_f64() * 1_000.0,
            packed.median.as_secs_f64() * 1_000.0,
            packed.p95.as_secs_f64() * 1_000.0,
            packed.p99.as_secs_f64() * 1_000.0,
            packed.mad.as_secs_f64() * 1_000.0,
        );
    }

    #[test]
    fn browser_point_cloud_queries_filters_and_provenance_are_aligned() {
        let cloud = WasmPointCloudQuery::new(vec![
            0.0, 0.0, 0.0, // 0
            0.0, 0.0, 0.0, // 1 exact duplicate
            1.0, 0.0, 0.0, // 2
            10.0, 0.0, 0.0, // 3 outlier
        ])
        .unwrap();
        assert_eq!(cloud.point_count(), 4);
        assert_eq!(cloud.unique_position_count(), 3);
        assert_eq!(cloud.duplicate_sample_count(), 1);
        assert!(cloud.acceleration_bytes() > 0.0);

        let nearest = cloud.k_nearest(0.0, 0.0, 0.0, 3).unwrap();
        assert_eq!(nearest.offsets(), vec![0, 3]);
        assert_eq!(nearest.source_indices(), vec![0, 1, 2]);
        assert_eq!(nearest.distance_squared(), vec![0.0, 0.0, 1.0]);
        assert_eq!(nearest.positions().len(), 9);

        let batches = cloud
            .within_radius_batch(vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0], 0.0)
            .unwrap();
        assert_eq!(batches.offsets(), vec![0, 2, 3]);
        assert_eq!(batches.source_indices(), vec![0, 1, 3]);

        let radius = cloud.classify_radius_outliers(1.0, 1).unwrap();
        assert_eq!(radius.kind(), "radius");
        assert_eq!(radius.outlier_indices(), vec![3]);
        assert_eq!(radius.neighbor_counts(), vec![2, 2, 2, 0]);
        assert!(!radius.has_scores());

        let prepared_radius = cloud.prepare_radius_outliers(1.0).unwrap();
        assert!(prepared_radius.acceleration_bytes() > 0.0);
        assert!(prepared_radius.candidate_relations() >= 4.0);
        assert_eq!(
            prepared_radius.classify(1).unwrap().outlier_indices(),
            vec![3]
        );

        let statistical = cloud.classify_statistical_outliers(2, 1.0).unwrap();
        assert_eq!(statistical.kind(), "statistical");
        assert_eq!(statistical.scores().len(), 4);
        assert!(statistical.threshold().is_finite());
        assert!(statistical.has_threshold());

        let voxel = wasm_voxel_downsample(
            vec![0.1, 0.0, 0.0, 0.2, 0.0, 0.0, 1.1, 0.0, 0.0],
            1.0,
            0.0,
            0.0,
            0.0,
            "first".to_owned(),
        )
        .unwrap();
        assert_eq!(voxel.points(), vec![0.1, 0.0, 0.0, 1.1, 0.0, 0.0]);
        assert_eq!(voxel.source_to_output(), vec![0, 0, 1]);
        assert_eq!(voxel.group_offsets(), vec![0, 2, 3]);
        assert_eq!(voxel.source_indices(), vec![0, 1, 2]);
        assert_eq!(voxel.representative_sources(), vec![0, 2]);
    }

    #[test]
    fn browser_offset_supports_preserved_soups_and_watertight_sheet_shells() {
        let surface = wasm_offset_mesh(
            vec![
                0.0, 0.0, 0.0, // 0
                1.0, 0.0, 0.0, // 1
                0.0, 1.0, 0.0, // 2
            ],
            vec![0, 1, 2, 0, 1, 2, 0, 1, 2],
            "surface".to_owned(),
            0.25,
            "centered".to_owned(),
            "preserve-soup".to_owned(),
            "reject".to_owned(),
            "shared".to_owned(),
            "unchecked".to_owned(),
        )
        .unwrap();
        assert_eq!(surface.positions().len(), 9);
        assert_eq!(surface.indices().len(), 9);
        assert_eq!(surface.non_manifold_edges_before(), 3);
        assert_eq!(surface.non_manifold_edges_after(), 3);
        assert!(surface.indexed_topology_preserved());
        assert_eq!(surface.vertex_sources(), vec![0, 1, 2]);
        assert_eq!(surface.triangle_sources(), vec![0, 1, 2]);
        assert_eq!(surface.embedding_status(), "unchecked");

        let shell = wasm_offset_mesh(
            vec![
                0.0, 0.0, 0.0, // 0
                1.0, 0.0, 0.0, // 1
                1.0, 1.0, 0.0, // 2
                0.0, 1.0, 0.0, // 3
            ],
            vec![0, 1, 2, 0, 2, 3],
            "thicken".to_owned(),
            0.2,
            "centered".to_owned(),
            "default".to_owned(),
            "reject".to_owned(),
            "shared".to_owned(),
            "unchecked".to_owned(),
        )
        .unwrap();
        assert_eq!(shell.boundary_edges_before(), 4);
        assert_eq!(shell.boundary_edges_after(), 0);
        assert_eq!(shell.non_manifold_edges_after(), 0);
        assert_eq!(shell.orientation_conflicts_after(), 0);
        assert_eq!(shell.positions().len(), 8 * 3);
        assert_eq!(shell.indices().len(), 12 * 3);
        assert_eq!(shell.vertex_sources().len(), 8);
        assert_eq!(shell.triangle_sources().len(), 12);
        assert!(
            shell
                .triangle_roles()
                .iter()
                .any(|&role| role == 3 || role == 4)
        );
    }

    #[test]
    fn retained_mesh_resource_round_trips_every_channel_and_transforms_attributes() {
        let resource = WasmMeshResource::new(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            vec![0, 1, 2],
            vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            vec![7],
        )
        .unwrap();
        assert_eq!(resource.vertex_count(), 3);
        assert_eq!(resource.triangle_count(), 1);
        assert_eq!(resource.channel_mask(), MESH_CHANNEL_MASK);
        assert_eq!(resource.retained_bytes(), 208.0);
        assert_eq!(
            WasmMeshResource::estimate_retained_bytes(3.0, 1.0, MESH_CHANNEL_MASK).unwrap(),
            208.0
        );
        assert_eq!(
            WasmMeshResource::estimate_create_peak_workspace_bytes(3.0, 1.0, MESH_CHANNEL_MASK,)
                .unwrap(),
            416.0
        );

        let transform = Mat4::from_scale_rotation_translation(
            Vec3::new(-1.0, 1.0, 1.0),
            glam::Quat::IDENTITY,
            Vec3::new(2.0, 3.0, 4.0),
        );
        let transformed = resource
            .transformed(transform.to_cols_array().to_vec())
            .unwrap();
        let mut buffers = transformed.download().unwrap();
        assert_eq!(
            buffers.take_positions(),
            vec![2.0, 3.0, 4.0, 1.0, 3.0, 4.0, 2.0, 4.0, 4.0]
        );
        assert!(buffers.take_positions().is_empty());
        assert_eq!(buffers.take_indices(), vec![0, 1, 2]);
        assert_eq!(
            buffers.take_normals(),
            vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            buffers.take_tangents(),
            vec![
                -1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -1.0,
            ]
        );
        assert_eq!(
            buffers.take_tex_coords_0(),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            buffers.take_colors_0(),
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,]
        );
        assert_eq!(buffers.take_triangle_materials(), vec![7]);
    }

    #[test]
    fn retained_mesh_resource_rejects_misaligned_channels_and_unknown_masks() {
        assert!(
            WasmMeshResource::new(
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                vec![0, 1, 2],
                vec![0.0, 1.0, 0.0],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .is_err()
        );
        assert!(WasmMeshResource::estimate_retained_bytes(3.0, 1.0, 1 << 31).is_err());
        assert!(
            WasmMeshResource::estimate_retained_bytes(
                MAX_MESH_RESOURCE_SOURCE_VERTICES as f64 + 1.0,
                1.0,
                0,
            )
            .is_err()
        );
    }
}

/// Both workers keep the drawable lease until the next cut. Only the
/// active ranges of its pooled buffers are part of the result.
#[cfg(target_arch = "wasm32")]
fn surface_preview_buffers(
    engine: &GpuEngine,
    mesh: Option<&GpuResidentSurfaceMesh>,
) -> Result<JsValue, JsValue> {
    let mesh = mesh.ok_or_else(|| js_error("no resident Boolean preview"))?;
    let out = js_sys::Object::new();
    let set = |name: &str, value: JsValue| js_sys::Reflect::set(&out, &name.into(), &value);
    set("vertexCount", (mesh.vertex_count() as u32).into())?;
    set("triangleCount", (mesh.triangle_count() as u32).into())?;
    if mesh.triangle_count() != 0 {
        let device = engine.device().as_webgpu().cloned().ok_or_else(|| js_error("WebGPU required"))?;
        set("device", device.into())?;
        for (name, buffer) in [("vertices", mesh.vertex_buffer()), ("indices", mesh.index_buffer())] {
            let handle = buffer.and_then(|b| b.as_webgpu().cloned())
                .ok_or_else(|| js_error("Boolean preview buffer unavailable"))?;
            set(name, handle.into())?;
        }
    }
    Ok(out.into())
}
