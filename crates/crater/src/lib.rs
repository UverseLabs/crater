//! A mesh geometry engine for games, CAD, 3D printing and simulation: exact
//! mesh Booleans, repair, simplification, remeshing, slicing, ray and distance
//! queries, on the CPU and on the GPU through [`wgpu`](https://docs.rs/wgpu)
//! (Metal, Vulkan, DirectX 12 and WebGPU).
//!
//! The package is `crater-mesh`; in code the library is `crater`:
//!
//! ```sh
//! cargo add crater-mesh
//! ```
//!
//! # Quick start
//!
//! Cut a sphere out of a cube:
//!
//! ```
//! use crater::{BooleanOperation, BooleanRequest, Engine, primitives};
//!
//! # fn main() -> crater::Result<()> {
//! let body = primitives::cube(2.0)?;
//! let tool = primitives::uv_sphere(1.2, 96, 48)?;
//!
//! let request = BooleanRequest {
//!     operation: BooleanOperation::Difference,
//!     ..BooleanRequest::default()
//! };
//! let result = Engine::default().boolean(&body, &tool, request)?;
//! assert!(result.mesh.topology_report().is_closed_oriented());
//! # Ok(())
//! # }
//! ```
//!
//! # Where to start
//!
//! | Task | Start with |
//! | --- | --- |
//! | Union, difference, intersection | [`Engine::boolean`], [`Engine::boolean_chain`] |
//! | The same on the GPU | `GpuEngine::prepare_surface_preview` |
//! | Read and write STL, OBJ, PLY | [`mesh_io::import_mesh`], [`mesh_io::export_mesh`] |
//! | Weld and clean up | [`cleanup_mesh`] |
//! | Repair holes and duplicates | [`repair::repair_mesh`] |
//! | Make the faces agree | [`orient_mesh`] |
//! | Reduce triangles, build LODs | [`simplify_mesh`] |
//! | Even triangles | [`isotropic_remesh`] |
//! | Slice with a plane | [`slice_plane`], [`PreparedPlaneSlicer`] |
//! | Rays, closest points, inside tests | [`MeshQuery`] |
//! | Collision pairs | [`collide_meshes`] |
//! | Area, volume, bounds | [`measure_mesh`] |
//! | Convex hulls | [`convex::convex_hull_3d`] |
//! | Generated shapes | [`primitives`], [`generators`] |
//!
//! Runnable programs for the common tasks are in the repository's
//! [`examples`](https://github.com/UverseLabs/crater/tree/dev/crates/crater/examples)
//! directory. Every operation has a page with its guarantees and measured
//! times at <https://crater.uverse.dev/docs/>.
//!
//! # Exactness
//!
//! The surface Boolean decides which triangles touch, where a cut runs and
//! which side a fragment lies on with exact predicates on the input
//! coordinates, and rounds each constructed point to `f32` once. Closed,
//! non-self-intersecting inputs give a closed, consistently oriented,
//! edge-manifold result ([`TopologyReport::is_closed_oriented`]); rounding can
//! leave a few zero-area triangles in it. It never falls back to voxels without being asked;
//! the voxel method is the separate [`BooleanAlgorithm::Field`].
//!
//! # Async GPU calls
//!
//! An `async` GPU function gives its thread back while the GPU works: it
//! checks for up to 2 ms, yielding between the checks, then a helper thread
//! waits and wakes it. It needs no particular runtime. Dropping such a future
//! cancels the wait, and the prepared objects stay usable. The `_blocking`
//! functions hold the thread until the result is there.
//!
//! Work on the CPU still runs on the calling thread, also inside `async`
//! functions: preparing a mesh, building a result and the CPU steps of a
//! hybrid operation. In a server or a user interface, run it on a worker
//! thread.
//!
//! A function that is not `async` and waits for the GPU has an async version
//! ending in `_async`, such as `prepare_plane_slicer_async`. The `_blocking`
//! functions have theirs without the ending, and `GpuPreparedSimplifier::simplify`
//! names its own in its documentation.
//!
//! # Features
//!
//! - `gpu` (default): the GPU operations. For a CPU-only build use
//!   `default-features = false`.

mod adjacency;
pub mod arrangement;
mod boolean_program;
mod bvh;
mod cleanup;
mod closing;
mod collision;
mod components;
pub mod convex;
pub mod curvature;
pub mod deformation;
pub mod distance_map;
pub mod domains;
mod engine;
mod exact;
mod exact_closest_tree;
mod error;
mod exact_containment;
pub mod exact_predicates;
mod fast_hash;
pub mod features;
mod field;
pub mod generators;
pub mod geodesic;
pub mod geometry64;
#[cfg(feature = "gpu-core")]
mod gpu;
pub mod gpu_asset;
#[cfg(feature = "gpu-core")]
mod gpu_kept;
#[cfg(all(test, feature = "gpu", not(target_arch = "wasm32")))]
mod gpu_kept_tests;
#[cfg(feature = "gpu-core")]
mod gpu_pending_map;
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
mod gpu_wait;
#[cfg(all(test, feature = "gpu-core", not(target_arch = "wasm32")))]
mod gpu_wait_tests;
#[cfg(feature = "gpu-core")]
pub mod gpu_adjacency;
#[cfg(feature = "gpu-core")]
pub mod gpu_cleanup;
#[cfg(feature = "gpu-core")]
pub mod gpu_collision;
#[cfg(feature = "gpu-core")]
pub mod gpu_components;
#[cfg(feature = "gpu-core")]
pub mod gpu_convex;
#[cfg(feature = "gpu-core")]
pub mod gpu_creases;
#[cfg(feature = "gpu-core")]
pub mod gpu_host_emit;
#[cfg(feature = "gpu-core")]
pub mod gpu_curvature;
#[cfg(feature = "gpu-core")]
pub mod gpu_curvature_field;
#[cfg(feature = "gpu-core")]
pub mod gpu_deformation;
#[cfg(feature = "gpu-core")]
pub mod gpu_euclidean_neighborhood;
#[cfg(feature = "gpu-core")]
pub mod gpu_geodesic;
#[cfg(feature = "gpu-core")]
pub mod gpu_fidelity;
#[cfg(feature = "gpu-core")]
pub mod gpu_level_set;
#[cfg(feature = "gpu-core")]
pub mod gpu_measure;
#[cfg(feature = "gpu-core")]
pub mod gpu_mesh_smoothing;
#[cfg(feature = "gpu-core")]
pub mod gpu_mesh_ops;
#[cfg(feature = "gpu-core")]
pub mod gpu_mesh_query;
#[cfg(feature = "gpu-core")]
pub mod gpu_minkowski;
#[cfg(feature = "gpu-core")]
pub mod gpu_neighborhood;
#[cfg(feature = "gpu-core")]
pub mod gpu_offset;
#[cfg(feature = "gpu-core")]
pub mod gpu_orientation;
#[cfg(feature = "gpu-core")]
pub mod gpu_oriented_bounds;
#[cfg(all(feature = "gpu-core", target_endian = "little"))]
pub mod gpu_ply_export;
#[cfg(feature = "gpu-core")]
pub mod gpu_point_filters;
#[cfg(feature = "gpu-core")]
pub mod gpu_registration;
#[cfg(feature = "gpu-core")]
pub mod gpu_repair;
#[cfg(feature = "gpu-core")]
pub mod gpu_repair_diagnose;
#[cfg(feature = "gpu-core")]
#[doc(hidden)]
pub mod gpu_resident_mesh;
#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
pub mod gpu_share;
#[cfg(feature = "gpu-core")]
pub mod gpu_sampling;
#[cfg(feature = "gpu-core")]
pub mod gpu_segmentation;
#[cfg(feature = "gpu-core")]
pub mod gpu_slice;
#[cfg(feature = "gpu-core")]
pub mod gpu_simplify;
#[cfg(feature = "gpu-core")]
pub mod gpu_split;
#[cfg(feature = "gpu-core")]
pub mod gpu_smoothing;
#[cfg(feature = "gpu-core")]
pub mod gpu_primitives;
pub mod intersection;
pub mod level_set;
mod measure;
mod mesh;
pub mod mesh_io;
pub mod mesh_ops;
pub mod minkowski;
pub mod nary_intersection;
pub mod neighborhood;
pub mod offset;
mod offset_exact;
mod offset_screen;
mod orientation;
pub mod oriented_bounds;
pub mod outer_shell;
pub mod pointcloud;
pub mod pointcloud_filters;
pub mod pointcloud_reconstruction;
pub mod primitives;
pub mod proximity;
mod query;
mod ray_triangle;
pub mod registration;
mod remesh;
pub mod repair;
pub mod sampling;
mod screen_env;
pub mod segmentation;
mod similarity;
pub mod similarity_registration;
mod simplify;
mod slice;
mod smoothing;
mod subdivision;
mod surface;
mod surface_split;
mod topology;
pub mod triangulation;

pub use adjacency::{
    AdjacencyBuildError, AdjacencyBuildStrategy, AdjacencyMemoryStats, BoundaryPath, EdgeDirection,
    EdgeIncidentFan, EulerCharacteristic, EulerInvalidity, EulerValidity, MeshAdjacency,
    NO_MANIFOLD_NEIGHBOR, VertexIncidentFan,
};
pub use arrangement::{
    ArrangedMesh, ArrangementDiagnostics, ArrangementError, ArrangementLimits, ArrangementOptions,
    ArrangementResultValue, ArrangementTriangleProvenance, ArrangementVertexOccurrence,
    BinaryMeshArrangement, EmbeddedIntersectionEdge, EmbeddedIntersectionPoint,
    EmbeddedIntersectionSource, SelfMeshArrangement, arrange_mesh_intersection,
};
pub use boolean_program::{
    ArrangedBooleanChainError, ArrangedBooleanChainOptions, ArrangedBooleanChainReport,
    ArrangedBooleanChainResult, BooleanChainFacetContribution, BooleanChainSourceTriangle,
    BooleanChainTriangleProvenance, BooleanChainVertexOccurrence,
};
pub use cleanup::{
    DegenerateFacePolicy, DuplicateFacePolicy, MeshCleanupOptions, MeshCleanupReport,
    MeshCleanupResult, TriangleRemoval, TriangleRemovalReason, VertexMerge, VertexRemoval,
    VertexRemovalReason, VertexWeld, WeldAttributePolicy, cleanup_mesh, cleanup_mesh_geometry,
};
pub use closing::{ClosedMesh, close_mesh};
pub use collision::{
    CollisionBroadPhase, CollisionOptions, CollisionResult, CollisionSearch, ContactGeometry,
    ContactPoint, CoplanarContactPolicy, MeshCollider, MeshColliderInstance, SelfCollisionFilter,
    TriangleContact, TriangleContactKind, TrianglePair, collide_meshes,
};
pub use components::{ComponentConnectivity, MeshComponents};
pub use domains::{
    DomainBuildStrategy, DomainFaceSide, DomainResourceLimits, DomainShell,
    DomainTriangleProvenance, FaceDomainLabels, MeshDomainDiagnostics, MeshDomainError,
    MeshDomainOptions, MeshDomainResult, MeshDomains, OpenDomainPolicy, decompose_mesh_domains,
    split_into_domain_shells,
};
pub use engine::{
    Backend, BooleanAlgorithm, BooleanDiagnostics, BooleanOperand, BooleanOperation,
    BooleanRequest, BooleanResult, BooleanStage, CacheMetrics, Engine, EngineBuilder,
    ExecutionStats, FillRule, GpuReadbackPath, GpuReadbackStats, MeshInstance,
    MeshPreparationStats, TriangleProvenance, TriangleProvenanceMap,
};
pub use error::{Error, Result};
pub use glam::{Mat4, Quat, Vec3};
/// The `wgpu` this crate is built against, re-exported because it is a public
/// dependency: GPU-resident outputs hand out `wgpu::Buffer`s, and
/// [`GpuEngine`] exposes its device, queue and render-pass hooks. Use this
/// path (`crater::wgpu` after the Crater rename) so your wgpu version always
/// matches; a wgpu major-version bump is a breaking change of this crate.
#[cfg(feature = "gpu-core")]
pub use wgpu;
#[cfg(feature = "gpu-core")]
pub use gpu::{
    GpuAdapterInfo, GpuEngine, GpuEngineBuilder, GpuFieldSamples, GpuMeshPatch,
    GpuMeshPatchSession, GpuMeshPatchStats, GpuResidentField, GpuResidentRenderInfo,
    GpuResidentRenderMesh, GpuResidentRenderStats, GpuResidentStats, GpuResidentSurfaceMesh,
    GpuSurfaceCellUpdate, GpuSurfaceInputPreparationStats, SurfaceSelection,
};
#[cfg(feature = "gpu-core")]
pub use gpu_mesh_ops::{
    GpuDownloadedMeshCopy, GpuDownloadedMidpointSubdivision, GpuHostMeshCopy, GpuMeshCopyEngine,
    GpuMeshCopyError,
    GpuMeshCopyInstance, GpuMeshCopyMaps, GpuMeshCopyOptions, GpuMeshCopyResult,
    GpuPreparedMidpointSubdivision, GpuReflectionWinding, GpuResidentMeshCopy,
    GpuResidentMidpointSubdivision, GpuTriangleSelection,
};
#[cfg(feature = "gpu-core")]
pub use gpu_mesh_query::{
    GpuFirstHitRayStream, GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch,
    GpuPreparedMeshQuery,
    GpuPreparedPointCloudClosestBatch, GpuPreparedPointCloudQuery, GpuRayHitProjection,
    GpuPreparedPointCloudKnnBatch, GpuEstimatedNormal, GpuPreparedNormalEstimation, GpuPreparedRadiusCounts, GpuPreparedRadiusNeighbors, GpuRadiusCandidates,
    GpuClassifiedStatisticalOutliers, GpuPreparedStatisticalClassifier,
    GpuPreparedStatisticalOutliers, GpuResidentEstimatedNormals,
    GpuRefittableMeshQuery, GpuResidentStatisticalOutliers, GpuStatisticalOutliers,
    GpuKnnRows, GpuResidentPointCloudKnn, GpuResidentPointCloudKnnGroup, GpuResidentRadiusCounts,
    GpuResidentClosestProjectionGroup, GpuResidentClosestProjections,
    GpuResidentPointCloudProjectionGroup, GpuResidentPointCloudProjections, GpuResidentRayHitGroup,
    GpuResidentRayHitProjections, validate_gpu_mesh_query_resource_limits,
    validate_gpu_mesh_raycast_resource_limits, validate_gpu_pointcloud_query_resource_limits,
};
#[cfg(feature = "gpu-core")]
pub use gpu_neighborhood::{
    GpuNeighborhoodError, GpuNeighborhoodOptions, GpuPreparedVertexNeighborhoods,
    GpuResidentVertexNeighborhoods, GpuVertexNeighborhoodSets,
};
#[cfg(feature = "gpu-core")]
pub use gpu_smoothing::{
    GpuPreparedUniformSmoothing, GpuResidentSmoothedGroup, GpuResidentSmoothedPositions,
};
pub use intersection::{
    CoplanarOverlap, IntersectionCoplanarPolicy, IntersectionDiagnostics, IntersectionError,
    IntersectionFeature, IntersectionJunction, IntersectionLimits, IntersectionOptions,
    IntersectionPath, IntersectionPoint, IntersectionPointContact, IntersectionPointOccurrence,
    IntersectionResultValue, IntersectionSegment, IntersectionSegmentKind, MeshIntersection,
    trace_mesh_intersection,
};
pub use measure::{
    EdgeLengthStatistics, MeshMeasurements, PointStatistics, PreparedVertexNormals,
    VertexNormalWeighting,
    VolumeProperties, VolumeValidity, area_and_volume, edge_length_statistics, face_normals,
    face_normals_into, measure_mesh, mesh_with_vertex_normals, point_statistics,
    prepare_vertex_normals_area, signed_volume, signed_volume_f32, surface_area, surface_area_f32,
    vertex_normals, vertex_normals_area_f32, volume_properties,
};
// Raw-array normals with the CPU's bits, for GPU assets (and the tests that
// compile `gpu_asset.rs` on their own).
#[doc(hidden)]
pub use measure::{
    face_normals_of_into, face_normals_of_into_cached, face_normals_of_into_cached_overlapped,
    vertex_normals_of_rows_into,
};
pub use mesh::{Bounds, Mesh, MeshAttributes, MeshFingerprint};
pub use mesh_ops::{
    ElementReindexMap, MeshConcatenation, MeshConcatenationMaps, MeshConcatenationOptions,
    MeshElementSource, MeshOpsError, MeshOpsLimits, MeshOpsResult, MeshReindexMaps, MeshSubset,
    MeshSubsetOptions, TriangleSelection, UniqueElementReindexMap, UniqueMeshReindexMaps,
    UniqueMeshSubset, VertexIndexingPolicy, concatenate_mesh_instances, extract_mesh_subset,
    extract_mesh_triangle_mask, extract_mesh_triangles, extract_unique_mesh_triangle_mask,
    extract_unique_mesh_triangles,
};
pub use nary_intersection::{
    NaryCoplanarOverlap, NaryIntersectionDiagnostics, NaryIntersectionError,
    NaryIntersectionOptions, NaryIntersectionPoint, NaryIntersectionPointContact,
    NaryIntersectionResult, NaryIntersectionSegment, NaryIntersectionSource, NaryMeshIntersection,
    NaryTriangle, NaryTrianglePair, trace_nary_mesh_intersection,
    trace_nary_mesh_intersection_rounded,
};
pub use neighborhood::{
    EuclideanNeighborhoodDiagnostics, EuclideanNeighborhoods, KRingDiagnostics, KRingNeighborhoods,
    KRingSelection, NeighborhoodError, NeighborhoodLimits, NeighborhoodOptions,
    NeighborhoodResource, NeighborhoodResult, VertexNeighborhoodIndex,
    all_vertex_euclidean_neighborhoods, all_vertex_k_ring_neighborhoods,
};
pub use orientation::{
    FaceOrientationProvenance, NonManifoldEdgePolicy, OrientationConflict, OrientationEdge,
    OrientationError, OrientationOptions, OrientationRegionReport, OrientationReport,
    OrientationResult, PositiveOrientationStatus, orient_consistently, orient_mesh,
    reverse_winding,
};
pub use outer_shell::{
    OuterShellBoundarySelection, OuterShellCertification, OuterShellClassificationStrategy,
    OuterShellError, OuterShellFillRule, OuterShellOptions, OuterShellReport, OuterShellResource,
    OuterShellResourceLimits, OuterShellResult, OuterShellSemantics, ShellFacetContribution,
    ShellTriangleProvenance, extract_outer_shell,
};
pub use query::{
    ClosestPoint, ClosestProjection, MeshQuery, MeshQueryBatchError, MeshQueryBuildStrategy,
    MeshQueryInstance, MeshQueryRebuildReason, MeshQueryRefitError, MeshQueryRefitMemory,
    MeshQueryRefitOptions, MeshQueryUpdateKind, MeshQueryUpdateReport, PointLocation,
    PreparedRayBatch, Ray, RayHit, RayProjection, RefittableMeshQuery, RefittableMeshQuerySnapshot,
};
pub use remesh::{
    IsotropicRemeshConstraints, IsotropicRemeshOptions, IsotropicRemeshReport,
    IsotropicRemeshResult, RemeshBoundaryPolicy, RemeshConstraintSummary, RemeshFeaturePolicy,
    RemeshFlipSurfacePolicy, RemeshIterationReport, RemeshMaterialPolicy, RemeshNonManifoldPolicy,
    RemeshOrientationPolicy,
    RemeshRejectionCounts, RemeshTriangleProvenance, RemeshVertexContribution,
    RemeshVertexProvenance, isotropic_remesh, isotropic_remesh_with_constraints,
};
pub use simplify::{
    MeshSimplifyOptions, MeshSimplifyReport, MeshSimplifyResult, SimplifyAttributePolicy,
    SimplifyBoundaryPolicy, SimplifyConstraintSummary, SimplifyNonManifoldPolicy,
    SimplifyOrientationConflictPolicy, SimplifyPlacement, SimplifyRejectionSummary,
    SimplifySeamPolicy, SimplifyStopReason, SimplifyStrategy, SimplifyTarget, SimplifyTriangleRemoval,
    SimplifyTriangleRemovalReason, SimplifyVertexContribution, SimplifyVertexProvenance,
    simplify_mesh,
};
#[doc(hidden)]
pub use simplify::{SimplifyPhaseTimes, simplify_mesh_profiled, simplify_reference_edge_costs};
pub use slice::{
    IsobandBoundary, IsobandDiagnostics, IsobandVertexSource, MultiContourDiagnostics,
    MultiContourLimits, MultiContourResource, MultiContourResult, OnContourEdge, PlaneSplit,
    PlaneSplitOptions, PreparedPlaneSlicer, ScalarContourLevel, ScalarIsoband,
    ScalarIsobandsResult, SliceDiagnostics, SliceError, SliceJunction, SliceOptions, SlicePlane,
    SlicePoint, SlicePointSource, SlicePolyline, SliceResult, SliceSegment, SliceSegmentKind,
    SliceTangent, SplitMeshSide,
    SplitTriangleSource, scalar_isobands, scalar_isocontours, scalar_multilevel_isocontours,
    plane_split_tolerance, slice_plane, split_mesh_by_plane, split_mesh_by_plane_keeping_flat,
};
pub use smoothing::{
    MeshSmoothingOptions, MeshSmoothingReport, MeshSmoothingResult, PreparedMeshSmoothing,
    SmoothingConstraint, SmoothingMethod, SmoothingVertexClasses, SmoothingWeighting, smooth_mesh,
};
pub use surface::SurfacePreviewPayload;
pub use subdivision::{
    LoopBoundaryRule, LoopIrregularRule, MeshSubdivisionOptions, MeshSubdivisionReport,
    MeshSubdivisionResult, SubdivisionEdgeClass, SubdivisionEdgeProvenance, SubdivisionScheme,
    SubdivisionTriangleProvenance, SubdivisionVertexContribution, SubdivisionVertexOrigin,
    SubdivisionVertexProvenance, subdivide_mesh,
};
pub use topology::TopologyReport;

/// Compiles the README's code samples as doctests.
#[cfg(all(doctest, feature = "gpu-core"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

/// Compiles and runs the code samples of `docs/guides`, which are not part of
/// the published package.
#[cfg(all(doctest, feature = "gpu-core"))]
pub mod guide_doctests {
    #[doc = include_str!("../../../docs/guides/mesh-boolean-rust.md")]
    pub struct Guide1;
    #[doc = include_str!("../../../docs/guides/repair-stl-rust.md")]
    pub struct Guide2;
    #[doc = include_str!("../../../docs/guides/watertight-mesh.md")]
    pub struct Guide3;
    #[doc = include_str!("../../../docs/guides/simplify-mesh-lod-rust.md")]
    pub struct Guide4;
    #[doc = include_str!("../../../docs/guides/convert-stl-obj-ply.md")]
    pub struct Guide5;
    #[doc = include_str!("../../../docs/guides/slice-stl-layers-rust.md")]
    pub struct Guide6;
    #[doc = include_str!("../../../docs/guides/gpu-mesh-processing-rust.md")]
    pub struct Guide7;
}
