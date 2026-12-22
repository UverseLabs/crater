use std::collections::HashMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crater::convex::{ConvexHull3dGeometry, ConvexHullOptions, convex_hull_geometry_3d};
use crater::gpu_adjacency::{GpuEdgeFaceCsr, GpuPreparedAdjacency};
use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh,
};
use crater::neighborhood::{
    KRingNeighborhoods, KRingSelection, NeighborhoodLimits, NeighborhoodOptions,
    VertexNeighborhoodIndex,
};
use crater::pointcloud::{PointCloud, PointProjection};
use crater::primitives;
use crater::{
    ClosestPoint, ClosestProjection, ComponentConnectivity, DegenerateFacePolicy,
    DuplicateFacePolicy, GpuDownloadedMeshCopy, GpuMeshCopyEngine, GpuMeshCopyInstance,
    GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch, GpuPreparedMidpointSubdivision,
    GpuPreparedPointCloudClosestBatch, GpuRayHitProjection, Mat4, Mesh, MeshAdjacency,
    MeshAttributes, MeshCleanupOptions, MeshComponents, MeshConcatenation, MeshInstance, MeshQuery,
    MeshQueryBuildStrategy, MeshSubdivisionOptions, PreparedRayBatch, Ray, RayHit, RayProjection,
    UniqueElementReindexMap, UniqueMeshSubset, Vec3, VertexNormalWeighting, VertexWeld,
    WeldAttributePolicy, area_and_volume, cleanup_mesh_geometry, concatenate_mesh_instances,
    extract_unique_mesh_triangle_mask, face_normals_into, prepare_vertex_normals_area,
    signed_volume, signed_volume_f32, subdivide_mesh, surface_area, surface_area_f32,
    vertex_normals, vertex_normals_area_f32,
};
use crater_bench::feature_validation_io::{
    EdgeFaceIncidenceValidation, INPUT_HASH_ALGORITHM, OrderedMeshCopyValidation,
    OrderedMeshSubsetValidation, OrderedMidpointSubdivisionValidation, QUERY_FORMAT,
    QUERY_HASH_ALGORITHM, RAY_QUERY_FORMAT, RAY_QUERY_HASH_ALGORITHM, VALIDATION_FORMAT,
    ValidationPayload, canonical_face_soup_sha256, certify_validation_payload, exact_input_sha256,
    generate_query_sidecar, generate_ray_query_sidecar, read_query_sidecar, read_ray_query_sidecar,
    write_query_sidecar, write_ray_query_sidecar,
};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scale {
    Small,
    Medium,
    Huge,
    Giant,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Cpu,
    GpuReadback,
    CpuResident,
    GpuResident,
}

impl Lane {
    fn parse(value: &str) -> AnyResult<Self> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "gpu-readback" => Ok(Self::GpuReadback),
            "cpu-resident" => Ok(Self::CpuResident),
            "gpu-resident" => Ok(Self::GpuResident),
            _ => Err(format!("unsupported lane '{value}'").into()),
        }
    }

    const fn id(self) -> &'static str {
        match self {
            Self::Cpu | Self::CpuResident => "boolcompute-cpu",
            Self::GpuReadback | Self::GpuResident => "boolcompute-gpu",
        }
    }

    const fn cpu_assisted(self) -> bool {
        matches!(self, Self::CpuResident)
    }
}

impl Scale {
    fn parse(value: &str) -> AnyResult<Self> {
        match value {
            "small" => Ok(Self::Small),
            "medium" => Ok(Self::Medium),
            "huge" => Ok(Self::Huge),
            "giant" => Ok(Self::Giant),
            "custom" => Ok(Self::Custom),
            _ => Err(format!("unsupported scale '{value}'").into()),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Huge => "huge",
            Self::Giant => "giant",
            Self::Custom => "custom",
        }
    }

    const fn resolution(self) -> Option<(u32, u32)> {
        match self {
            Self::Small => Some((32, 16)),
            Self::Medium => Some((160, 96)),
            Self::Huge => Some((512, 512)),
            Self::Giant => Some((1_152, 1_152)),
            Self::Custom => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Operation {
    AdjacencyBuildEdgeFaceCsr,
    AdjacencyBuildEdgeFaceCsrResident,
    NeighborhoodsWithin2,
    BvhBuild,
    ClosestPointScalar4096,
    ClosestPointParallel4096,
    ClosestPointParallel4096Resident,
    PointCloudClosestParallel4096,
    PointCloudClosestParallel4096Resident,
    RaycastFirstParallel4096,
    RaycastFirstParallel4096Resident,
    ComponentsEdge,
    ComponentsVertex,
    FaceNormals,
    FaceNormalsResident,
    VertexNormalsUniform,
    VertexNormalsUniformResident,
    VertexNormalsAngleResident,
    VertexNormalsArea,
    VertexNormalsAreaResident,
    MeshSubsetCompactMask25Pct,
    MeshCopyAffine2Resident,
    SurfaceArea,
    SignedVolume,
    AreaAndVolume,
    CleanExact,
    SubdivisionMidpointRefine2,
    SubdivisionMidpointResident,
    ConvexHull,
}

impl Operation {
    fn parse(value: &str) -> AnyResult<Self> {
        match value {
            "neighborhoods_within2" => Ok(Self::NeighborhoodsWithin2),
            "adjacency_build_edge_face_csr" => Ok(Self::AdjacencyBuildEdgeFaceCsr),
            "adjacency_build_edge_face_csr_resident" => Ok(Self::AdjacencyBuildEdgeFaceCsrResident),
            "bvh_build" => Ok(Self::BvhBuild),
            "closest_point_scalar_4096" => Ok(Self::ClosestPointScalar4096),
            "closest_point_parallel_4096" => Ok(Self::ClosestPointParallel4096),
            "closest_point_parallel_4096_resident" => Ok(Self::ClosestPointParallel4096Resident),
            "pointcloud_closest_parallel_4096" => Ok(Self::PointCloudClosestParallel4096),
            "pointcloud_closest_parallel_4096_resident" => {
                Ok(Self::PointCloudClosestParallel4096Resident)
            }
            "raycast_first_parallel_4096" => Ok(Self::RaycastFirstParallel4096),
            "raycast_first_parallel_4096_resident" => Ok(Self::RaycastFirstParallel4096Resident),
            "components_edge" => Ok(Self::ComponentsEdge),
            "components_vertex" => Ok(Self::ComponentsVertex),
            "face_normals" => Ok(Self::FaceNormals),
            "face_normals_resident" => Ok(Self::FaceNormalsResident),
            "vertex_normals_uniform" => Ok(Self::VertexNormalsUniform),
            "vertex_normals_uniform_resident" => Ok(Self::VertexNormalsUniformResident),
            "vertex_normals_angle_resident" => Ok(Self::VertexNormalsAngleResident),
            "vertex_normals_area" => Ok(Self::VertexNormalsArea),
            "vertex_normals_area_resident" => Ok(Self::VertexNormalsAreaResident),
            "mesh_subset_compact_mask_25pct" => Ok(Self::MeshSubsetCompactMask25Pct),
            "mesh_copy_affine2_resident" => Ok(Self::MeshCopyAffine2Resident),
            "surface_area" => Ok(Self::SurfaceArea),
            "signed_volume" => Ok(Self::SignedVolume),
            "area_and_volume" => Ok(Self::AreaAndVolume),
            "clean_exact" => Ok(Self::CleanExact),
            "subdivision_midpoint_refine2" => Ok(Self::SubdivisionMidpointRefine2),
            "subdivision_midpoint_resident" => Ok(Self::SubdivisionMidpointResident),
            "convex_hull" => Ok(Self::ConvexHull),
            _ => Err(format!("unsupported operation '{value}'").into()),
        }
    }

    const fn id(self) -> &'static str {
        match self {
            Self::NeighborhoodsWithin2 => "neighborhoods_within2",
            Self::AdjacencyBuildEdgeFaceCsr => "adjacency_build_edge_face_csr",
            Self::AdjacencyBuildEdgeFaceCsrResident => "adjacency_build_edge_face_csr_resident",
            Self::BvhBuild => "bvh_build",
            Self::ClosestPointScalar4096 => "closest_point_scalar_4096",
            Self::ClosestPointParallel4096 => "closest_point_parallel_4096",
            Self::ClosestPointParallel4096Resident => "closest_point_parallel_4096_resident",
            Self::PointCloudClosestParallel4096 => "pointcloud_closest_parallel_4096",
            Self::PointCloudClosestParallel4096Resident => {
                "pointcloud_closest_parallel_4096_resident"
            }
            Self::RaycastFirstParallel4096 => "raycast_first_parallel_4096",
            Self::RaycastFirstParallel4096Resident => "raycast_first_parallel_4096_resident",
            Self::ComponentsEdge => "components_edge",
            Self::ComponentsVertex => "components_vertex",
            Self::FaceNormals => "face_normals",
            Self::FaceNormalsResident => "face_normals_resident",
            Self::VertexNormalsUniform => "vertex_normals_uniform",
            Self::VertexNormalsUniformResident => "vertex_normals_uniform_resident",
            Self::VertexNormalsAngleResident => "vertex_normals_angle_resident",
            Self::VertexNormalsArea => "vertex_normals_area",
            Self::VertexNormalsAreaResident => "vertex_normals_area_resident",
            Self::MeshSubsetCompactMask25Pct => "mesh_subset_compact_mask_25pct",
            Self::MeshCopyAffine2Resident => "mesh_copy_affine2_resident",
            Self::SurfaceArea => "surface_area",
            Self::SignedVolume => "signed_volume",
            Self::AreaAndVolume => "area_and_volume",
            Self::CleanExact => "clean_exact",
            Self::SubdivisionMidpointRefine2 => "subdivision_midpoint_refine2",
            Self::SubdivisionMidpointResident => "subdivision_midpoint_resident",
            Self::ConvexHull => "convex_hull",
        }
    }

    const fn preparation(self) -> PreparationKind {
        match self {
            Self::ClosestPointScalar4096
            | Self::ClosestPointParallel4096
            | Self::ClosestPointParallel4096Resident
            | Self::RaycastFirstParallel4096
            | Self::RaycastFirstParallel4096Resident => PreparationKind::MeshQuery,
            Self::PointCloudClosestParallel4096 | Self::PointCloudClosestParallel4096Resident => {
                PreparationKind::PointCloud
            }
            _ => PreparationKind::None,
        }
    }

    const fn requires_query_sidecar(self) -> bool {
        matches!(
            self,
            Self::BvhBuild
                | Self::ClosestPointScalar4096
                | Self::ClosestPointParallel4096
                | Self::ClosestPointParallel4096Resident
                | Self::PointCloudClosestParallel4096
                | Self::PointCloudClosestParallel4096Resident
                | Self::RaycastFirstParallel4096
                | Self::RaycastFirstParallel4096Resident
        )
    }

    const fn uses_ray_sidecar(self) -> bool {
        matches!(
            self,
            Self::RaycastFirstParallel4096 | Self::RaycastFirstParallel4096Resident
        )
    }

    const fn output_hash_algorithm(self) -> &'static str {
        match self {
            Self::NeighborhoodsWithin2 => "fnv1a64-vertex-neighborhood-csr-u64-u32le-v1",
            Self::AdjacencyBuildEdgeFaceCsr | Self::AdjacencyBuildEdgeFaceCsrResident => {
                "fnv1a64-edge-face-incidence-csr-le-v1"
            }
            Self::BvhBuild
            | Self::ClosestPointScalar4096
            | Self::ClosestPointParallel4096
            | Self::ClosestPointParallel4096Resident
            | Self::PointCloudClosestParallel4096 => {
                "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1"
            }
            Self::PointCloudClosestParallel4096Resident => {
                "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1"
            }
            Self::RaycastFirstParallel4096 | Self::RaycastFirstParallel4096Resident => {
                "fnv1a64-ordered-hit-distance-xyz-q1e-6-le-v1"
            }
            Self::ComponentsEdge | Self::ComponentsVertex => {
                "fnv1a64-face-partition-first-occurrence-u32le-v1"
            }
            Self::FaceNormals
            | Self::FaceNormalsResident
            | Self::VertexNormalsUniform
            | Self::VertexNormalsUniformResident
            | Self::VertexNormalsAngleResident
            | Self::VertexNormalsArea
            | Self::VertexNormalsAreaResident => "fnv1a64-ordered-xyz-q1e-6-le-v1",
            Self::MeshCopyAffine2Resident => "fnv1a64-ordered-mesh-copy-q1e-6-u32-v1",
            Self::MeshSubsetCompactMask25Pct => "fnv1a64-ordered-mesh-subset-q1e-6-u32-v1",
            Self::SurfaceArea | Self::SignedVolume => "fnv1a64-scalar-q1e-6-le-v1",
            Self::AreaAndVolume => "fnv1a64-scalar-pair-q1e-6-le-v1",
            Self::CleanExact
            | Self::SubdivisionMidpointRefine2
            | Self::SubdivisionMidpointResident => "fnv1a64-oriented-face-soup-q1e-6-le-v1",
            Self::ConvexHull => "fnv1a64-point-set-q1e-6-le-v1",
        }
    }

    const fn output_exact_hash_algorithm(self) -> &'static str {
        match self {
            Self::NeighborhoodsWithin2 => "sha256-vertex-neighborhood-csr-u64-u32le-v1",
            Self::AdjacencyBuildEdgeFaceCsr | Self::AdjacencyBuildEdgeFaceCsrResident => {
                "sha256-edge-face-incidence-csr-le-v1"
            }
            Self::BvhBuild
            | Self::ClosestPointScalar4096
            | Self::ClosestPointParallel4096
            | Self::ClosestPointParallel4096Resident
            | Self::PointCloudClosestParallel4096 => "sha256-ordered-f32-distance2-xyz-v1",
            Self::PointCloudClosestParallel4096Resident => "sha256-ordered-f32-distance2-xyz-v1",
            Self::RaycastFirstParallel4096 | Self::RaycastFirstParallel4096Resident => {
                "sha256-ordered-hit-distance-xyz-f32-v1"
            }
            Self::ComponentsEdge | Self::ComponentsVertex => {
                "sha256-face-partition-first-occurrence-u32le-v1"
            }
            Self::FaceNormals
            | Self::FaceNormalsResident
            | Self::VertexNormalsUniform
            | Self::VertexNormalsUniformResident
            | Self::VertexNormalsAngleResident
            | Self::VertexNormalsArea
            | Self::VertexNormalsAreaResident => "sha256-ordered-f32xyz-v1",
            Self::MeshCopyAffine2Resident => "sha256-ordered-mesh-copy-digest-v1",
            Self::MeshSubsetCompactMask25Pct => "sha256-ordered-mesh-subset-digest-v1",
            Self::SurfaceArea | Self::SignedVolume | Self::AreaAndVolume => {
                "sha256-ordered-f64le-v1"
            }
            Self::CleanExact | Self::SubdivisionMidpointRefine2 => {
                "sha256-oriented-face-soup-exact-f32-v1"
            }
            Self::SubdivisionMidpointResident => "sha256-ordered-midpoint-subdivision-digest-v1",
            Self::ConvexHull => "sha256-point-set-exact-f32-v1",
        }
    }

    const fn output_order(self) -> &'static str {
        match self {
            Self::NeighborhoodsWithin2 => "source-vertex-then-neighbor-id",
            Self::AdjacencyBuildEdgeFaceCsr | Self::AdjacencyBuildEdgeFaceCsrResident => {
                "source-edge-then-source-face-id"
            }
            Self::BvhBuild
            | Self::ClosestPointScalar4096
            | Self::ClosestPointParallel4096
            | Self::ClosestPointParallel4096Resident
            | Self::PointCloudClosestParallel4096
            | Self::PointCloudClosestParallel4096Resident
            | Self::RaycastFirstParallel4096
            | Self::RaycastFirstParallel4096Resident => "query-sidecar-order",
            Self::ComponentsEdge
            | Self::ComponentsVertex
            | Self::FaceNormals
            | Self::FaceNormalsResident => "source-face-order",
            Self::VertexNormalsUniform
            | Self::VertexNormalsUniformResident
            | Self::VertexNormalsAngleResident
            | Self::VertexNormalsArea
            | Self::VertexNormalsAreaResident => "source-vertex-order",
            Self::MeshCopyAffine2Resident => {
                "vertices-then-triangles-with-input-element-provenance"
            }
            Self::MeshSubsetCompactMask25Pct => {
                "vertices-triangles-then-bidirectional-reindex-maps"
            }
            Self::SurfaceArea | Self::SignedVolume => "single-scalar",
            Self::AreaAndVolume => "surface-area-then-signed-volume",
            Self::CleanExact | Self::SubdivisionMidpointRefine2 => "canonical-oriented-face-order",
            Self::SubdivisionMidpointResident => {
                "source-ordered-mesh-with-vertex-origin-and-triangle-child-provenance"
            }
            Self::ConvexHull => "canonical-point-bit-order",
        }
    }

    const fn output_residency(self) -> &'static str {
        if matches!(
            self,
            Self::FaceNormalsResident
                | Self::AdjacencyBuildEdgeFaceCsrResident
                | Self::ClosestPointParallel4096Resident
                | Self::PointCloudClosestParallel4096Resident
                | Self::RaycastFirstParallel4096Resident
                | Self::VertexNormalsUniformResident
                | Self::VertexNormalsAngleResident
                | Self::VertexNormalsAreaResident
                | Self::MeshCopyAffine2Resident
                | Self::SubdivisionMidpointResident
        ) {
            "gpu"
        } else {
            "cpu"
        }
    }

    const fn residency_contract(self) -> &'static str {
        match self {
            Self::AdjacencyBuildEdgeFaceCsrResident => {
                "gpu-resident-source-edge-face-csr-u32-u64-u32-v1"
            }
            Self::ClosestPointParallel4096Resident => {
                "gpu-resident-ordered-closest-position-distance2-f32-v1"
            }
            Self::PointCloudClosestParallel4096Resident => {
                "gpu-resident-ordered-point-source-distance2-f32-v1"
            }
            Self::RaycastFirstParallel4096Resident => {
                "gpu-resident-ordered-first-hit-position-distance-f32-v1"
            }
            Self::FaceNormalsResident
            | Self::VertexNormalsUniformResident
            | Self::VertexNormalsAngleResident => "gpu-resident-ordered-f32xyz-v1",
            Self::VertexNormalsAreaResident => "gpu-resident-ordered-f32xyz-v1",
            Self::MeshCopyAffine2Resident => "gpu-resident-preserve-index-mesh-and-provenance-v1",
            Self::SubdivisionMidpointResident => {
                "gpu-resident-midpoint-subdivision-mesh-and-provenance-v1"
            }
            _ => "cpu-materialized-v1",
        }
    }

    const fn is_adjacency(self) -> bool {
        matches!(
            self,
            Self::AdjacencyBuildEdgeFaceCsr | Self::AdjacencyBuildEdgeFaceCsrResident
        )
    }

    const fn supports_adjacency_lane(self, lane: Lane) -> bool {
        matches!(
            (self, lane),
            (
                Self::AdjacencyBuildEdgeFaceCsr,
                Lane::Cpu | Lane::GpuReadback
            ) | (
                Self::AdjacencyBuildEdgeFaceCsrResident,
                Lane::CpuResident | Lane::GpuResident
            )
        )
    }
}

fn operation_contract(operation: Operation) -> OperationContract {
    match operation {
        Operation::AdjacencyBuildEdgeFaceCsrResident => OperationContract {
            canonical_id: "adjacency_build_edge_face_csr_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-source-index-undirected-edge-face-incidence-build-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::AdjacencyBuildEdgeFaceCsr => OperationContract {
            canonical_id: "adjacency_build_edge_face_csr",
            feature_id: "topology.adjacency",
            equivalence_contract: "source-index-undirected-edge-face-incidence-build-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::NeighborhoodsWithin2 => OperationContract {
            canonical_id: "neighborhoods_within2",
            feature_id: "neighborhood.vertex-rings-radius",
            equivalence_contract: "prepared-all-vertex-within2-neighbor-ids-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::BvhBuild => OperationContract {
            canonical_id: "bvh_build",
            feature_id: "spatial.mesh-query",
            equivalence_contract: "aabb-build-certified-by-ordered-nearest-4096-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::ClosestPointScalar4096 => OperationContract {
            canonical_id: "closest_point_scalar_4096",
            feature_id: "spatial.mesh-query",
            equivalence_contract: "prepared-scalar-closest-point-ordered-4096-v1",
            exactness_class: "deterministic-numeric",
            operations: 4_096,
            manifested: true,
        },
        Operation::ClosestPointParallel4096 => OperationContract {
            canonical_id: "closest_point_parallel_4096",
            feature_id: "spatial.mesh-query",
            equivalence_contract: "prepared-parallel-closest-point-ordered-4096-v1",
            exactness_class: "deterministic-numeric",
            operations: 4_096,
            manifested: true,
        },
        Operation::ClosestPointParallel4096Resident => OperationContract {
            canonical_id: "closest_point_parallel_4096_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-prepared-parallel-closest-point-ordered-4096-v1",
            exactness_class: "resource-semantics",
            operations: 4_096,
            manifested: true,
        },
        Operation::PointCloudClosestParallel4096 => OperationContract {
            canonical_id: "pointcloud_closest_parallel_4096",
            feature_id: "pointcloud.queries",
            equivalence_contract: "prepared-parallel-pointcloud-closest-ordered-4096-v1",
            exactness_class: "deterministic-numeric",
            operations: 4_096,
            manifested: true,
        },
        Operation::PointCloudClosestParallel4096Resident => OperationContract {
            canonical_id: "pointcloud_closest_parallel_4096_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-prepared-parallel-pointcloud-closest-ordered-4096-v1",
            exactness_class: "resource-semantics",
            operations: 4_096,
            manifested: true,
        },
        Operation::RaycastFirstParallel4096 => OperationContract {
            canonical_id: "raycast_first_parallel_4096",
            feature_id: "spatial.mesh-query",
            equivalence_contract: "prepared-parallel-first-ray-hit-ordered-4096-v1",
            exactness_class: "deterministic-numeric",
            operations: 4_096,
            manifested: true,
        },
        Operation::RaycastFirstParallel4096Resident => OperationContract {
            canonical_id: "raycast_first_parallel_4096_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-prepared-parallel-first-ray-hit-ordered-4096-v1",
            exactness_class: "resource-semantics",
            operations: 4_096,
            manifested: true,
        },
        Operation::ComponentsEdge => OperationContract {
            canonical_id: "components_manifold_edge",
            feature_id: "topology.connected-components",
            equivalence_contract: "face-components-exactly-two-use-edge-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::ComponentsVertex => OperationContract {
            canonical_id: "components_vertex",
            feature_id: "topology.connected-components",
            equivalence_contract: "face-components-shared-vertex-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::FaceNormals => OperationContract {
            canonical_id: "face_normals",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "ordered-oriented-unit-face-normals-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::FaceNormalsResident => OperationContract {
            canonical_id: "face_normals_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-ordered-oriented-unit-face-normals-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::VertexNormalsUniform => OperationContract {
            canonical_id: "vertex_normals_uniform",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "ordered-uniform-adjacent-face-unit-vertex-normals-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::VertexNormalsUniformResident => OperationContract {
            canonical_id: "vertex_normals_uniform_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-ordered-uniform-adjacent-face-unit-vertex-normals-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::VertexNormalsAngleResident => OperationContract {
            canonical_id: "vertex_normals_angle_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-ordered-corner-angle-weighted-unit-vertex-normals-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::SurfaceArea => OperationContract {
            canonical_id: "surface_area",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "triangle-surface-area-sum-f32-input-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::SignedVolume => OperationContract {
            canonical_id: "signed_volume",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "oriented-signed-volume-sum-f32-input-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::CleanExact => OperationContract {
            canonical_id: "clean_exact",
            feature_id: "cleanup.mesh-cleanup",
            equivalence_contract: "clean-attribute-free-indexed-triangles-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::VertexNormalsArea => OperationContract {
            canonical_id: "vertex_normals_area",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "ordered-area-weighted-adjacent-face-unit-vertex-normals-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::VertexNormalsAreaResident => OperationContract {
            canonical_id: "vertex_normals_area_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-ordered-area-weighted-unit-vertex-normals-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::MeshCopyAffine2Resident => OperationContract {
            canonical_id: "mesh_copy_affine2_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-preserve-index-two-affine-instance-mesh-provenance-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::MeshSubsetCompactMask25Pct => OperationContract {
            canonical_id: "mesh_subset_compact_mask_25pct",
            feature_id: "mesh-ops.subset-reindex-concatenate",
            equivalence_contract: "compact-every-fourth-face-subset-with-bidirectional-maps-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::AreaAndVolume => OperationContract {
            canonical_id: "area_and_volume",
            feature_id: "analysis.measurements-normals",
            equivalence_contract: "surface-area-and-oriented-volume-f32-input-v1",
            exactness_class: "deterministic-numeric",
            operations: 1,
            manifested: true,
        },
        Operation::SubdivisionMidpointRefine2 => OperationContract {
            canonical_id: "subdivision_midpoint_refine2",
            feature_id: "subdivision.mesh-subdivision",
            equivalence_contract: "midpoint-refine2-oriented-face-soup-v1",
            exactness_class: "topology-exact",
            operations: 1,
            manifested: true,
        },
        Operation::SubdivisionMidpointResident => OperationContract {
            canonical_id: "subdivision_midpoint_resident",
            feature_id: "resources.gpu-mesh-assets",
            equivalence_contract: "gpu-resident-midpoint-refine2-oriented-face-soup-v1",
            exactness_class: "resource-semantics",
            operations: 1,
            manifested: true,
        },
        Operation::ConvexHull => OperationContract {
            canonical_id: "convex_hull",
            feature_id: "convex.hull",
            equivalence_contract: "closed-convex-hull-oriented-face-soup-v1",
            exactness_class: "exact-predicate",
            operations: 1,
            manifested: true,
        },
    }
}

#[derive(Clone, Copy, Debug)]
enum PreparationKind {
    None,
    MeshQuery,
    PointCloud,
}

struct Cli {
    lane: Lane,
    operation: Operation,
    scale: Scale,
    warmup: usize,
    samples: usize,
    output: Option<PathBuf>,
    input: Option<PathBuf>,
    custom_fixture_id: Option<String>,
    export_input: Option<PathBuf>,
    queries: Option<PathBuf>,
    export_queries: Option<PathBuf>,
    validation_output: Option<PathBuf>,
    workloads: Option<PathBuf>,
}

impl Cli {
    fn case_id(&self, operation: &str) -> String {
        match &self.custom_fixture_id {
            Some(id) => format!("{operation}/custom/{id}"),
            None => format!("{operation}/{}", self.scale.name()),
        }
    }
}

struct Prepared {
    adjacency_result: Option<EdgeFaceIncidenceValidation>,
    gpu_adjacency: Option<GpuPreparedAdjacency>,
    neighborhoods: Option<VertexNeighborhoodIndex>,
    neighborhood_result: Option<KRingNeighborhoods>,
    query: Option<MeshQuery>,
    cloud: Option<PointCloud>,
    gpu_asset: Option<GpuMeshAsset>,
    gpu_mesh_copy_engine: Option<GpuMeshCopyEngine>,
    gpu_midpoint_subdivision: Option<GpuPreparedMidpointSubdivision>,
    gpu_closest_batch: Option<GpuPreparedClosestPointBatch>,
    gpu_pointcloud_batch: Option<GpuPreparedPointCloudClosestBatch>,
    gpu_first_hit_batch: Option<GpuPreparedFirstHitRayBatch>,
    mesh_copy_source: Option<Mesh>,
    subset_mask: Vec<bool>,
    subset_validation: Option<MeshSubsetValidationOracle>,
    subset_outcome: Option<Outcome>,
    resident_outcome: Option<Outcome>,
    queries: Vec<crater::Vec3>,
    rays: Vec<(Ray, f32)>,
    prepared_rays: PreparedRayBatch,
    ray_hits: Vec<Option<RayHit>>,
    ray_projections: Vec<Option<RayProjection>>,
    closest_projections: Vec<ClosestProjection>,
    pointcloud_projections: Vec<PointProjection>,
    face_normals: Vec<[f32; 3]>,
    query_sha256: Option<String>,
    query_evidence: Option<String>,
}

struct MeshSubsetValidationOracle {
    vertex_output_to_source: Vec<u32>,
    vertex_source_to_output: Vec<u32>,
    triangle_output_to_source: Vec<u32>,
    triangle_source_to_output: Vec<u32>,
    vertex_bits: Vec<[u32; 3]>,
    triangles: Vec<[u32; 3]>,
}

impl MeshSubsetValidationOracle {
    fn new(source: &Mesh, mask: &[bool]) -> AnyResult<Self> {
        if mask.len() != source.triangle_count() {
            return Err("mesh-subset validation mask length differs from source".into());
        }
        let mut used_vertices = vec![false; source.vertex_count()];
        let mut triangle_output_to_source = Vec::new();
        let mut triangle_source_to_output =
            vec![UniqueElementReindexMap::UNMAPPED; source.triangle_count()];
        for (source_triangle, (&selected, triangle)) in
            mask.iter().zip(source.triangles()).enumerate()
        {
            if !selected {
                continue;
            }
            let output_triangle = u32::try_from(triangle_output_to_source.len())?;
            triangle_output_to_source.push(u32::try_from(source_triangle)?);
            triangle_source_to_output[source_triangle] = output_triangle;
            for &vertex in triangle {
                used_vertices[vertex as usize] = true;
            }
        }
        let mut vertex_output_to_source = Vec::new();
        let mut vertex_source_to_output =
            vec![UniqueElementReindexMap::UNMAPPED; source.vertex_count()];
        for (source_vertex, used) in used_vertices.into_iter().enumerate() {
            if !used {
                continue;
            }
            let output_vertex = u32::try_from(vertex_output_to_source.len())?;
            vertex_output_to_source.push(u32::try_from(source_vertex)?);
            vertex_source_to_output[source_vertex] = output_vertex;
        }
        let vertex_bits = vertex_output_to_source
            .iter()
            .map(|&source_vertex| source.vertices()[source_vertex as usize].map(f32::to_bits))
            .collect();
        let triangles = triangle_output_to_source
            .iter()
            .map(|&source_triangle| {
                source.triangles()[source_triangle as usize]
                    .map(|vertex| vertex_source_to_output[vertex as usize])
            })
            .collect();
        Ok(Self {
            vertex_output_to_source,
            vertex_source_to_output,
            triangle_output_to_source,
            triangle_source_to_output,
            vertex_bits,
            triangles,
        })
    }

    fn validate(&self, subset: &UniqueMeshSubset) -> AnyResult<()> {
        let vertex_map = &subset.maps.vertices;
        let triangle_map = &subset.maps.triangles;
        if vertex_map.output_to_source() != self.vertex_output_to_source
            || vertex_map.source_to_output() != self.vertex_source_to_output
            || triangle_map.output_to_source() != self.triangle_output_to_source
            || triangle_map.source_to_output() != self.triangle_source_to_output
        {
            return Err(
                "mesh-subset direct bidirectional maps differ from the exact oracle".into(),
            );
        }
        if subset.mesh.vertex_count() != self.vertex_output_to_source.len()
            || subset.mesh.triangle_count() != self.triangle_output_to_source.len()
            || subset.mesh.attributes() != &MeshAttributes::default()
            || subset.mesh.triangle_materials().is_some()
        {
            return Err("mesh-subset geometry/channel counts differ from the exact oracle".into());
        }
        for (output, expected) in self.vertex_bits.iter().enumerate() {
            if subset.mesh.vertices()[output].map(f32::to_bits) != *expected {
                return Err(format!("mesh-subset vertex {output} differs bit-exactly").into());
            }
        }
        for (output, &expected) in self.triangles.iter().enumerate() {
            if subset.mesh.triangles()[output] != expected {
                return Err(format!("mesh-subset triangle {output} differs exactly").into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Outcome {
    checksum: u64,
    canonical_checksum: u64,
    count0: u64,
    count1: u64,
    value0_bits: u64,
    value1_bits: u64,
}

#[derive(Serialize)]
struct Report {
    schema: &'static str,
    lane: &'static str,
    status: &'static str,
    publishable: bool,
    publication_blockers: Vec<&'static str>,
    boolcompute_source_state: &'static str,
    operation: &'static str,
    scale: &'static str,
    input_vertices: usize,
    input_triangles: usize,
    input_sha256: String,
    input_validation: InputValidationReport,
    exactness_class: &'static str,
    output_residency: &'static str,
    cpu_assisted: bool,
    execution: ExecutionReport,
    input_preparation_ms: f64,
    validation_capture_ms: f64,
    one_shot_ms: f64,
    warm_operation_ms: Vec<f64>,
    summary: TimingSummary,
    validation: ValidationReport,
    matrix_identity: MatrixIdentity,
}

#[derive(Serialize)]
struct MatrixIdentity {
    protocol: &'static str,
    run_group_id: String,
    feature_id: &'static str,
    case_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    custom_fixture_id: Option<String>,
    operation_id: &'static str,
    input_exact_hash_algorithm: &'static str,
    input_exact_hash: String,
    input_canonical_exact_hash_algorithm: &'static str,
    input_canonical_exact_hash: String,
    input_hash_algorithm: &'static str,
    input_hash: String,
    input_scale_algorithm: &'static str,
    input_scale: f64,
    input_vertices: usize,
    input_triangles: usize,
    equivalence_contract: &'static str,
    exactness_class: &'static str,
    output_residency: &'static str,
    residency_contract: &'static str,
    output_exact_hash_algorithm: &'static str,
    output_exact_hash: String,
    output_count: usize,
    output_order: &'static str,
    output_hash_algorithm: &'static str,
    output_hash: String,
    query_hash_algorithm: Option<&'static str>,
    query_hash: Option<String>,
    query_evidence: Option<String>,
    workload_manifest_sha256: String,
    seed: u64,
    operations: usize,
    unique_operations: bool,
    exact_result_cache_allowed: bool,
}

#[derive(Serialize)]
struct InputValidationReport {
    exact_hash_algorithm: &'static str,
    exact_hash: String,
    canonical_exact_hash_algorithm: &'static str,
    canonical_exact_hash: String,
    scale_algorithm: &'static str,
    scale: f64,
    scale_bits: String,
}

#[derive(Clone, Copy)]
struct OperationContract {
    canonical_id: &'static str,
    feature_id: &'static str,
    equivalence_contract: &'static str,
    exactness_class: &'static str,
    operations: usize,
    manifested: bool,
}

#[derive(Serialize)]
struct ExecutionReport {
    serialized: bool,
    benchmark_processes: usize,
    benchmark_agents: usize,
    warmup: usize,
    measured_samples: usize,
    outlier_removal: &'static str,
}

#[derive(Serialize)]
struct TimingSummary {
    n: usize,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

#[derive(Serialize)]
struct ValidationReport {
    passed: bool,
    samples_checked: usize,
    deterministic_outcome: Outcome,
    exact_output_hash: String,
    exact_output_sha256: String,
    canonical_output_hash: String,
    canonical_quantum: f64,
    validation_output_format: &'static str,
    validation_output_kind: &'static str,
    validation_output_records: usize,
    validation_output_sha256: String,
    numeric_output: Vec<f64>,
    numeric_output_samples: Value,
    oracle_value: Option<f64>,
    oracle_values: Option<Vec<f64>>,
    oracle_value_bits: Value,
    partition_count: Option<usize>,
    output_vertices: Option<usize>,
    output_triangles: Option<usize>,
    output_closed: Option<bool>,
    output_edge_manifold: Option<bool>,
    output_consistently_oriented: Option<bool>,
    query_format: Option<&'static str>,
    query_sha256: Option<String>,
    input_closed: bool,
    input_edge_manifold: bool,
    input_consistently_oriented: bool,
    input_degenerate_triangles: usize,
}

fn main() -> AnyResult<()> {
    let cli = parse_cli()?;
    let mesh = if matches!(
        cli.operation,
        Operation::NeighborhoodsWithin2
            | Operation::AdjacencyBuildEdgeFaceCsr
            | Operation::AdjacencyBuildEdgeFaceCsrResident
    ) {
        if let Some(path) = &cli.input {
            crater_bench::feature_validation_io::topology_fixture_obj(&fs::read(path)?)?
        } else {
            load_input_mesh(cli.scale, None)?
        }
    } else {
        load_input_mesh(cli.scale, cli.input.as_ref())?
    };
    if let Some(path) = &cli.export_input {
        let exported = export_mesh(&mesh, MeshFileFormat::Obj, MeshExportOptions::default())?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, exported.bytes)?;
    }
    let topology = mesh.topology_report();
    let source_state = env!("CRATER_BINARY_SOURCE_STATE");
    let mut publication_blockers = Vec::new();
    if !source_state.ends_with("-clean") {
        publication_blockers.push("BoolCompute binary was built from a dirty source tree");
    }
    if cli.samples < 11 {
        publication_blockers.push("fewer than 11 measured samples");
    }
    if cli.warmup == 0 {
        publication_blockers.push("no warmup operation was executed");
    }
    if cli.export_queries.is_some() {
        publication_blockers.push("query sidecar was generated during the producer run");
    }
    let run_group_id = env::var("CRATER_MATRIX_RUN_GROUP_ID").unwrap_or_default();
    if run_group_id.is_empty() {
        publication_blockers.push("CRATER_MATRIX_RUN_GROUP_ID is unset");
    }
    let seed = env::var("CRATER_MATRIX_SEED")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?
        .unwrap_or(0);

    let prepare_started = Instant::now();
    let mut prepared = prepare(
        &mesh,
        cli.lane,
        cli.operation,
        cli.queries.as_ref(),
        cli.export_queries.as_ref(),
    )?;
    let input_preparation_ms = elapsed_ms(prepare_started);

    let (one_shot_ms, expected, _) =
        run_operation(&mesh, &mut prepared, cli.lane, cli.operation, false)?;
    validate_outcome(cli.operation, expected)?;
    let mut numeric_output_samples = numeric_sample(cli.operation, expected)
        .map(|sample| vec![sample])
        .unwrap_or_default();
    for _ in 0..cli.warmup {
        let (_, outcome, _) = run_operation(&mesh, &mut prepared, cli.lane, cli.operation, false)?;
        ensure_same(expected, outcome)?;
        validate_outcome(cli.operation, outcome)?;
    }

    let mut warm_operation_ms = Vec::with_capacity(cli.samples);
    let captures_measured_output = cli.operation.is_adjacency()
        || matches!(
            cli.operation,
            Operation::FaceNormals | Operation::FaceNormalsResident
        );
    let mut final_measured_capture = None;
    for sample in 0..cli.samples {
        let capture_measured = captures_measured_output && sample + 1 == cli.samples;
        let (milliseconds, outcome, payload) = run_operation(
            &mesh,
            &mut prepared,
            cli.lane,
            cli.operation,
            capture_measured,
        )?;
        if capture_measured {
            final_measured_capture = Some((outcome, payload));
        }
        ensure_same(expected, outcome)?;
        validate_outcome(cli.operation, outcome)?;
        if let Some(sample) = numeric_sample(cli.operation, outcome) {
            numeric_output_samples.push(sample);
        }
        warm_operation_ms.push(milliseconds);
    }

    let validation_started = Instant::now();
    // Adjacency and face normals certify the actual final measured output,
    // never a rerun of the operation.
    // Other operations retain their existing capture behavior.
    let (captured_outcome, payload) = if captures_measured_output {
        final_measured_capture.ok_or("missing final measured output capture")?
    } else {
        let (_, outcome, payload) =
            run_operation(&mesh, &mut prepared, cli.lane, cli.operation, true)?;
        (outcome, payload)
    };
    ensure_same(expected, captured_outcome)?;
    validate_outcome(cli.operation, captured_outcome)?;
    let payload = payload.ok_or("validation capture produced no payload")?;
    let numeric_output = payload.numeric_output();
    let validation_sidecar = certify_validation_payload(cli.validation_output.as_deref(), payload)?;
    let validation_capture_ms = elapsed_ms(validation_started);

    let operation_contract = operation_contract(cli.operation);
    if !operation_contract.manifested {
        publication_blockers.push("operation is absent from the cross-library workload manifest");
    }
    let canonical_output_hash = format!("{:016x}", expected.canonical_checksum);
    let exact_input_hash = exact_input_sha256(&mesh);
    let canonical_exact_input_hash = canonical_face_soup_sha256(&mesh)?;
    let canonical_input_hash = format!("{:016x}", canonical_mesh_checksum(&mesh));
    let input_scale = input_aabb_diagonal(&mesh)?;
    let oracles = scalar_oracles(&mesh, cli.operation);
    let (oracle_value, oracle_values, oracle_value_bits) = match oracles {
        Some(values) if values.len() == 1 => (
            Some(values[0]),
            None,
            json!(format!("{:016x}", values[0].to_bits())),
        ),
        Some(values) => {
            let bits = values
                .iter()
                .map(|value| format!("{:016x}", value.to_bits()))
                .collect::<Vec<_>>();
            (None, Some(values), json!(bits))
        }
        None => (None, None, Value::Null),
    };
    let numeric_output_samples = if matches!(cli.operation, Operation::AreaAndVolume) {
        json!(numeric_output_samples)
    } else if matches!(
        cli.operation,
        Operation::SurfaceArea | Operation::SignedVolume
    ) {
        json!(
            numeric_output_samples
                .into_iter()
                .map(|sample| sample[0])
                .collect::<Vec<_>>()
        )
    } else {
        Value::Null
    };
    let is_mesh_output = matches!(
        cli.operation,
        Operation::CleanExact
            | Operation::SubdivisionMidpointRefine2
            | Operation::SubdivisionMidpointResident
            | Operation::ConvexHull
            | Operation::MeshCopyAffine2Resident
    );
    let partition_count = matches!(
        cli.operation,
        Operation::ComponentsEdge | Operation::ComponentsVertex
    )
    .then_some(expected.count0 as usize);
    let report = Report {
        schema: "boolcompute-feature-lane-1",
        lane: cli.lane.id(),
        status: "measured-valid",
        // Producer rows are never publication-authoritative. The tracked
        // assembler is the only component allowed to promote a lane after it
        // validates cross-library identity and output equivalence.
        publishable: false,
        publication_blockers,
        boolcompute_source_state: source_state,
        operation: cli.operation.id(),
        scale: cli.scale.name(),
        input_vertices: mesh.vertex_count(),
        input_triangles: mesh.triangle_count(),
        input_sha256: exact_input_hash.clone(),
        input_validation: InputValidationReport {
            exact_hash_algorithm: INPUT_HASH_ALGORITHM,
            exact_hash: exact_input_hash.clone(),
            canonical_exact_hash_algorithm: "sha256-oriented-face-soup-exact-f32-v1",
            canonical_exact_hash: canonical_exact_input_hash.clone(),
            scale_algorithm: "aabb-diagonal-f64-v1",
            scale: input_scale,
            scale_bits: format!("{:016x}", input_scale.to_bits()),
        },
        exactness_class: operation_contract.exactness_class,
        output_residency: cli.operation.output_residency(),
        cpu_assisted: cli.lane.cpu_assisted(),
        execution: ExecutionReport {
            serialized: true,
            benchmark_processes: 1,
            benchmark_agents: 1,
            warmup: cli.warmup,
            measured_samples: cli.samples,
            outlier_removal: "none",
        },
        input_preparation_ms,
        validation_capture_ms,
        one_shot_ms,
        summary: summarize(&warm_operation_ms),
        warm_operation_ms,
        validation: ValidationReport {
            passed: true,
            samples_checked: cli.samples
                + cli.warmup
                + if captures_measured_output { 1 } else { 2 },
            deterministic_outcome: expected,
            exact_output_hash: format!("{:016x}", expected.checksum),
            exact_output_sha256: validation_sidecar.exact_output_sha256.clone(),
            canonical_output_hash: canonical_output_hash.clone(),
            canonical_quantum: CANONICAL_QUANTUM,
            validation_output_format: VALIDATION_FORMAT,
            validation_output_kind: validation_sidecar.kind.name(),
            validation_output_records: validation_sidecar.records,
            validation_output_sha256: validation_sidecar.sidecar_sha256.clone(),
            numeric_output,
            numeric_output_samples,
            oracle_value,
            oracle_values,
            oracle_value_bits,
            partition_count,
            output_vertices: is_mesh_output.then_some(expected.count0 as usize),
            output_triangles: is_mesh_output.then_some(expected.count1 as usize),
            output_closed: is_mesh_output.then_some(true),
            output_edge_manifold: is_mesh_output.then_some(true),
            output_consistently_oriented: is_mesh_output.then_some(true),
            query_format: prepared.query_sha256.as_ref().map(|_| {
                if cli.operation.uses_ray_sidecar() {
                    RAY_QUERY_FORMAT
                } else {
                    QUERY_FORMAT
                }
            }),
            query_sha256: prepared.query_sha256.clone(),
            input_closed: topology.boundary_edges == 0,
            input_edge_manifold: topology.non_manifold_edges == 0,
            input_consistently_oriented: topology.orientation_conflicts == 0,
            input_degenerate_triangles: topology.degenerate_triangles,
        },
        matrix_identity: MatrixIdentity {
            protocol: "boolcompute-cross-library-equivalence-1",
            run_group_id,
            feature_id: operation_contract.feature_id,
            case_id: cli.case_id(operation_contract.canonical_id),
            custom_fixture_id: cli.custom_fixture_id.clone(),
            operation_id: operation_contract.canonical_id,
            input_exact_hash_algorithm: INPUT_HASH_ALGORITHM,
            input_exact_hash: exact_input_hash,
            input_canonical_exact_hash_algorithm: "sha256-oriented-face-soup-exact-f32-v1",
            input_canonical_exact_hash: canonical_exact_input_hash,
            input_hash_algorithm: "fnv1a64-oriented-face-soup-q1e-6-le-v1",
            input_hash: canonical_input_hash,
            input_scale_algorithm: "aabb-diagonal-f64-v1",
            input_scale,
            input_vertices: mesh.vertex_count(),
            input_triangles: mesh.triangle_count(),
            equivalence_contract: operation_contract.equivalence_contract,
            exactness_class: operation_contract.exactness_class,
            output_residency: cli.operation.output_residency(),
            residency_contract: cli.operation.residency_contract(),
            output_exact_hash_algorithm: cli.operation.output_exact_hash_algorithm(),
            output_exact_hash: validation_sidecar.exact_output_sha256,
            output_count: validation_sidecar.records,
            output_order: cli.operation.output_order(),
            output_hash_algorithm: cli.operation.output_hash_algorithm(),
            output_hash: canonical_output_hash,
            query_hash_algorithm: prepared.query_sha256.as_ref().map(|_| {
                if cli.operation.uses_ray_sidecar() {
                    RAY_QUERY_HASH_ALGORITHM
                } else {
                    QUERY_HASH_ALGORITHM
                }
            }),
            query_hash: prepared.query_sha256.clone(),
            query_evidence: prepared.query_evidence,
            workload_manifest_sha256: workload_manifest_sha256(cli.workloads.as_deref())?,
            seed,
            operations: operation_contract.operations,
            unique_operations: false,
            exact_result_cache_allowed: false,
        },
    };

    let encoded = serde_json::to_string_pretty(&report)?;
    if let Some(output) = cli.output {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output, format!("{encoded}\n"))?;
    } else {
        println!("{encoded}");
    }
    Ok(())
}

fn parse_cli() -> AnyResult<Cli> {
    parse_cli_arguments(env::args().skip(1))
}

fn parse_cli_arguments(arguments: impl IntoIterator<Item = String>) -> AnyResult<Cli> {
    let mut lane = Lane::Cpu;
    let mut operation = None;
    let mut scale = None;
    let mut warmup = 1_usize;
    let mut samples = 11_usize;
    let mut output = None;
    let mut input = None;
    let mut custom_fixture_id = None;
    let mut export_input = None;
    let mut queries = None;
    let mut export_queries = None;
    let mut validation_output = None;
    let mut workloads = None;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let value = match argument.as_str() {
            "--lane"
            | "--operation"
            | "--scale"
            | "--warmup"
            | "--samples"
            | "--output"
            | "--input"
            | "--custom-fixture-id"
            | "--export-input"
            | "--queries"
            | "--export-queries"
            | "--workloads"
            | "--validation-output" => arguments
                .next()
                .ok_or_else(|| format!("{argument} requires a value"))?,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument '{argument}'").into()),
        };
        match argument.as_str() {
            "--lane" => lane = Lane::parse(&value)?,
            "--operation" => operation = Some(Operation::parse(&value)?),
            "--scale" => scale = Some(Scale::parse(&value)?),
            "--warmup" => warmup = value.parse()?,
            "--samples" => samples = value.parse()?,
            "--output" => output = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--custom-fixture-id" => custom_fixture_id = Some(value),
            "--export-input" => export_input = Some(PathBuf::from(value)),
            "--queries" => queries = Some(PathBuf::from(value)),
            "--export-queries" => export_queries = Some(PathBuf::from(value)),
            "--validation-output" => validation_output = Some(PathBuf::from(value)),
            "--workloads" => workloads = Some(PathBuf::from(value)),
            _ => unreachable!(),
        }
    }
    if samples == 0 {
        return Err("--samples must be positive".into());
    }
    let scale = scale.ok_or("--scale is required")?;
    if scale == Scale::Custom {
        if input.is_none() {
            return Err("--scale custom requires --input".into());
        }
        let id = custom_fixture_id
            .as_deref()
            .ok_or("--scale custom requires --custom-fixture-id")?;
        if !valid_custom_fixture_id(id) {
            return Err("--custom-fixture-id must match ^[a-z0-9][a-z0-9_-]{0,63}$".into());
        }
    } else if custom_fixture_id.is_some() {
        return Err("--custom-fixture-id requires --scale custom".into());
    }
    let operation = operation.ok_or("--operation is required")?;
    if lane == Lane::GpuReadback
        && !matches!(
            operation,
            Operation::VertexNormalsArea | Operation::AdjacencyBuildEdgeFaceCsr
        )
    {
        return Err(
            "--lane gpu-readback supports vertex_normals_area and adjacency_build_edge_face_csr"
                .into(),
        );
    }
    let resident_operation = matches!(
        operation,
        Operation::FaceNormalsResident
            | Operation::AdjacencyBuildEdgeFaceCsrResident
            | Operation::VertexNormalsUniformResident
            | Operation::VertexNormalsAngleResident
            | Operation::VertexNormalsAreaResident
            | Operation::MeshCopyAffine2Resident
            | Operation::SubdivisionMidpointResident
            | Operation::ClosestPointParallel4096Resident
            | Operation::PointCloudClosestParallel4096Resident
            | Operation::RaycastFirstParallel4096Resident
    );
    let resident_lane = matches!(lane, Lane::CpuResident | Lane::GpuResident);
    if resident_operation != resident_lane {
        return Err(
            "resident operations require --lane cpu-resident or gpu-resident, and those lanes support no non-resident operation"
                .into(),
        );
    }
    Ok(Cli {
        lane,
        operation,
        scale,
        warmup,
        samples,
        output,
        input,
        custom_fixture_id,
        export_input,
        queries,
        export_queries,
        validation_output,
        workloads,
    })
}

fn valid_custom_fixture_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    (1..=64).contains(&bytes.len())
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes.iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
        })
}

fn print_usage() {
    eprintln!(
        "crater-feature-matrix [--lane cpu|gpu-readback|cpu-resident|gpu-resident] --operation OP --scale small|medium|huge|giant|custom \
         [--input shared.obj] [--custom-fixture-id ID (required with custom)] [--export-input shared.obj] [--warmup N] [--samples N] \
         [--queries shared.bcq] [--export-queries shared.bcq] \
         [--workloads feature-workload-manifest.json] \
         [--validation-output result.bcv] [--output report.json]"
    );
}

fn load_input_mesh(scale: Scale, input: Option<&PathBuf>) -> AnyResult<Mesh> {
    if let Some(path) = input {
        let bytes = fs::read(path)?;
        let mut options = MeshImportOptions::default();
        // The frozen Giant OBJ is aligned-index geometry, but the bounded OBJ
        // parser correctly budgets for the adversarial split-index case where
        // every face corner becomes a distinct output vertex. Keep the
        // production default intact while granting this trusted native
        // benchmark fixture an explicit 8 GiB accounting ceiling.
        options.limits.max_working_bytes =
            usize::try_from(8_u64 * 1024 * 1024 * 1024).unwrap_or(usize::MAX);
        return Ok(import_mesh(&bytes, Some(MeshFileFormat::Obj), options)?.mesh);
    }
    let (segments, rings) = scale
        .resolution()
        .ok_or("--scale custom requires --input")?;
    Ok(primitives::deformed_sphere(1.0, segments, rings)?)
}

fn prepare(
    mesh: &Mesh,
    lane: Lane,
    operation: Operation,
    query_path: Option<&PathBuf>,
    export_query_path: Option<&PathBuf>,
) -> AnyResult<Prepared> {
    if matches!(operation, Operation::NeighborhoodsWithin2) && !matches!(lane, Lane::Cpu) {
        return Err("this topology operation currently supports CPU only".into());
    }
    if operation.is_adjacency() && !operation.supports_adjacency_lane(lane) {
        return Err("adjacency operation and output lane do not match".into());
    }
    if query_path.is_some() && export_query_path.is_some() {
        return Err("--queries and --export-queries are mutually exclusive".into());
    }
    if !operation.requires_query_sidecar() && (query_path.is_some() || export_query_path.is_some())
    {
        return Err(
            "query sidecars are accepted only for BVH/mesh closest-point/point-cloud/raycast operations"
                .into(),
        );
    }
    let (query, cloud) = match operation.preparation() {
        PreparationKind::None => (None, None),
        PreparationKind::MeshQuery => (Some(MeshQuery::new(mesh)), None),
        PreparationKind::PointCloud => (None, Some(PointCloud::from_mesh_vertices(mesh)?)),
    };
    if matches!(lane, Lane::Cpu | Lane::CpuResident)
        && matches!(
            operation,
            Operation::VertexNormalsArea | Operation::VertexNormalsAreaResident
        )
    {
        prepare_vertex_normals_area(mesh);
    }
    let (queries, rays, query_sha256, query_evidence) = if operation.requires_query_sidecar() {
        if let Some(path) = query_path {
            if operation.uses_ray_sidecar() {
                let sidecar = read_ray_query_sidecar(path)?;
                (
                    Vec::new(),
                    sidecar
                        .rays
                        .into_iter()
                        .map(|query| (query.ray, query.max_distance))
                        .collect(),
                    Some(sidecar.sha256),
                    Some(repository_evidence_path(path)?),
                )
            } else {
                let sidecar = read_query_sidecar(path)?;
                (
                    sidecar.points,
                    Vec::new(),
                    Some(sidecar.sha256),
                    Some(repository_evidence_path(path)?),
                )
            }
        } else if let Some(path) = export_query_path {
            if operation.uses_ray_sidecar() {
                let sidecar = generate_ray_query_sidecar(mesh)?;
                write_ray_query_sidecar(path, &sidecar)?;
                (
                    Vec::new(),
                    sidecar
                        .rays
                        .into_iter()
                        .map(|query| (query.ray, query.max_distance))
                        .collect(),
                    Some(sidecar.sha256),
                    Some(repository_evidence_path(path)?),
                )
            } else {
                let sidecar = generate_query_sidecar(mesh)?;
                write_query_sidecar(path, &sidecar)?;
                (
                    sidecar.points,
                    Vec::new(),
                    Some(sidecar.sha256),
                    Some(repository_evidence_path(path)?),
                )
            }
        } else {
            return Err(
                "BVH/mesh closest-point/point-cloud/raycast operations require --queries or --export-queries"
                    .into(),
            );
        }
    } else {
        (Vec::new(), Vec::new(), None, None)
    };
    let mesh_copy_source = matches!(operation, Operation::MeshCopyAffine2Resident)
        .then(|| attributed_mesh_copy_source(mesh))
        .transpose()?;
    let subset_mask = if matches!(operation, Operation::MeshSubsetCompactMask25Pct) {
        (0..mesh.triangle_count())
            .map(|triangle| triangle % 4 == 0)
            .collect()
    } else {
        Vec::new()
    };
    let gpu_source = mesh_copy_source.as_ref().unwrap_or(mesh);
    // Triangle-only preparation: no prepare_mesh/build_incidence or CPU
    // adjacency is hidden in either GPU adjacency lane's preparation.
    let gpu_adjacency = if operation.is_adjacency() && !matches!(lane, Lane::Cpu) {
        let device = pollster::block_on(GpuMeshDevice::request())?;
        let capacity = u32::try_from(mesh.triangle_count())?
            .checked_mul(3)
            .ok_or("adjacency incidence capacity exceeds u32")?;
        Some(pollster::block_on(device.prepare_adjacency(
            u32::try_from(mesh.vertex_count())?,
            mesh.triangles(),
            capacity,
        ))?)
    } else {
        None
    };
    let (
        gpu_asset,
        gpu_mesh_copy_engine,
        gpu_midpoint_subdivision,
        gpu_closest_batch,
        gpu_pointcloud_batch,
        gpu_first_hit_batch,
        resident_outcome,
    ) = if matches!(
        lane,
        Lane::GpuReadback | Lane::CpuResident | Lane::GpuResident
    ) && !operation.is_adjacency()
    {
        let device = pollster::block_on(GpuMeshDevice::request())?;
        let prepared_gpu_query = matches!(
            operation,
            Operation::ClosestPointParallel4096Resident
                | Operation::RaycastFirstParallel4096Resident
        )
        .then(|| device.prepare_mesh_query(mesh))
        .transpose()?;
        let closest_batch = if matches!(operation, Operation::ClosestPointParallel4096Resident) {
            Some(
                prepared_gpu_query
                    .as_ref()
                    .ok_or("missing prepared GPU mesh query")?
                    .prepare_closest_points(&queries)?,
            )
        } else {
            None
        };
        let first_hit_batch = if matches!(operation, Operation::RaycastFirstParallel4096Resident) {
            Some(
                prepared_gpu_query
                    .as_ref()
                    .ok_or("missing prepared GPU mesh query")?
                    .prepare_first_hit_rays(&rays)?,
            )
        } else {
            None
        };
        let pointcloud_batch =
            if matches!(operation, Operation::PointCloudClosestParallel4096Resident) {
                Some(
                    device
                        .prepare_point_cloud_query(
                            cloud.as_ref().ok_or("missing prepared point cloud")?,
                        )?
                        .prepare_nearest_points(&queries)?,
                )
            } else {
                None
            };
        let asset = if matches!(
            operation,
            Operation::ClosestPointParallel4096Resident
                | Operation::PointCloudClosestParallel4096Resident
                | Operation::RaycastFirstParallel4096Resident
        ) {
            None
        } else {
            Some(device.prepare_mesh(gpu_source)?)
        };
        let copy_engine = if matches!(
            operation,
            Operation::MeshCopyAffine2Resident | Operation::SubdivisionMidpointResident
        ) {
            Some(pollster::block_on(GpuMeshCopyEngine::new(device.clone()))?)
        } else {
            None
        };
        let midpoint_subdivision = if matches!(operation, Operation::SubdivisionMidpointResident) {
            Some(
                copy_engine
                    .as_ref()
                    .ok_or("missing prepared GPU mesh-operations engine")?
                    .prepare_midpoint_subdivision(
                        asset.as_ref().ok_or("missing prepared GPU mesh asset")?,
                        Default::default(),
                    )?,
            )
        } else {
            None
        };
        (
            asset,
            copy_engine,
            midpoint_subdivision,
            closest_batch,
            pointcloud_batch,
            first_hit_batch,
            None,
        )
    } else {
        (None, None, None, None, None, None, None)
    };
    let prepared_rays = PreparedRayBatch::new(&rays);
    Ok(Prepared {
        adjacency_result: None,
        gpu_adjacency,
        neighborhood_result: None,
        neighborhoods: if matches!(operation, Operation::NeighborhoodsWithin2) {
            Some(VertexNeighborhoodIndex::new(
                mesh,
                NeighborhoodLimits::default(),
            )?)
        } else {
            None
        },
        query,
        cloud,
        gpu_asset,
        gpu_mesh_copy_engine,
        gpu_midpoint_subdivision,
        gpu_closest_batch,
        gpu_pointcloud_batch,
        gpu_first_hit_batch,
        mesh_copy_source,
        subset_mask,
        subset_validation: None,
        subset_outcome: None,
        resident_outcome,
        queries,
        ray_hits: vec![None; rays.len()],
        ray_projections: Vec::with_capacity(rays.len()),
        closest_projections: if matches!(
            operation,
            Operation::ClosestPointScalar4096
                | Operation::ClosestPointParallel4096
                | Operation::ClosestPointParallel4096Resident
        ) {
            Vec::with_capacity(4_096)
        } else {
            Vec::new()
        },
        pointcloud_projections: if matches!(
            operation,
            Operation::PointCloudClosestParallel4096Resident
        ) {
            Vec::with_capacity(4_096)
        } else {
            Vec::new()
        },
        face_normals: Vec::new(),
        rays,
        prepared_rays,
        query_sha256,
        query_evidence,
    })
}

fn repository_evidence_path(path: &PathBuf) -> AnyResult<String> {
    let repository = env::current_dir()?.canonicalize()?;
    let absolute = if path.is_absolute() {
        path.canonicalize()?
    } else {
        repository.join(path).canonicalize()?
    };
    let relative = absolute
        .strip_prefix(&repository)
        .map_err(|_| "query evidence is outside the repository")?;
    Ok(relative.to_string_lossy().replace('\\', "/"))
}

// Preserve the CPU lane's native extraction, per-row sort and owned packing.
// Native adjacency is freshly constructed and disposed on every invocation.
fn build_adjacency_csr(mesh: &Mesh) -> AnyResult<GpuEdgeFaceCsr> {
    let adjacency = MeshAdjacency::build(mesh)?;
    let edges = adjacency.edges().to_vec();
    let mut offsets = Vec::with_capacity(edges.len() + 1);
    let mut face_ids = Vec::with_capacity(mesh.triangle_count() * 3);
    offsets.push(0);
    for edge in 0..edges.len() {
        let start = face_ids.len();
        face_ids.extend_from_slice(
            adjacency
                .edge_incidents(edge as u32)
                .ok_or("missing native edge")?
                .triangles(),
        );
        face_ids[start..].sort_unstable();
        offsets.push(face_ids.len() as u64);
    }
    drop(adjacency);
    Ok(GpuEdgeFaceCsr {
        edges,
        offsets,
        face_ids,
    })
}

fn adjacency_validation(mesh: &Mesh, csr: GpuEdgeFaceCsr) -> EdgeFaceIncidenceValidation {
    EdgeFaceIncidenceValidation {
        source_vertices: mesh.vertex_count() as u64,
        source_faces: mesh.triangle_count() as u64,
        edges: csr.edges,
        offsets: csr.offsets,
        face_ids: csr.face_ids,
    }
}

fn run_operation(
    mesh: &Mesh,
    prepared: &mut Prepared,
    lane: Lane,
    operation: Operation,
    capture_validation: bool,
) -> AnyResult<(f64, Outcome, Option<ValidationPayload>)> {
    let measured = match operation {
        Operation::AdjacencyBuildEdgeFaceCsr | Operation::AdjacencyBuildEdgeFaceCsrResident => {
            if !operation.supports_adjacency_lane(lane) {
                return Err("adjacency operation and output lane do not match".into());
            }
            let milliseconds = match lane {
                Lane::Cpu | Lane::GpuReadback => {
                    let (milliseconds, completion) = timed(|| -> AnyResult<()> {
                        let csr = if matches!(lane, Lane::Cpu) {
                            build_adjacency_csr(mesh)?
                        } else {
                            // Full download is inside the materialized timer.
                            pollster::block_on(
                                prepared
                                    .gpu_adjacency
                                    .as_mut()
                                    .ok_or("missing triangle-only GPU adjacency")?
                                    .compute_resident()?
                                    .download(),
                            )?
                        };
                        // Replacing the previous owned CPU output and dropping
                        // native CPU topology both remain inside this timer.
                        prepared.adjacency_result = Some(adjacency_validation(mesh, csr));
                        Ok(())
                    });
                    completion?;
                    milliseconds
                }
                Lane::CpuResident | Lane::GpuResident => {
                    let started = Instant::now();
                    let batch = prepared
                        .gpu_adjacency
                        .as_mut()
                        .ok_or("missing triangle-only GPU adjacency")?;
                    let mut resident = if matches!(lane, Lane::CpuResident) {
                        let csr = build_adjacency_csr(mesh)?;
                        let resident = batch.upload_cpu_csr_resident(
                            mesh.vertex_count() as u32,
                            mesh.triangle_count() as u32,
                            &csr,
                        )?;
                        // CPU build/packing/upload and temporary CSR disposal
                        // are all charged to the CPU-resident lane.
                        drop(csr);
                        resident
                    } else {
                        batch.compute_resident()?
                    };
                    pollster::block_on(resident.wait_retain())?;
                    black_box(resident.counts()?);
                    let milliseconds = elapsed_ms(started);
                    // Every actual timed result is downloaded and hashed below.
                    // Never use the generic resident_outcome caching shortcut.
                    let csr = pollster::block_on(resident.download())?;
                    prepared.adjacency_result = Some(adjacency_validation(mesh, csr));
                    milliseconds
                }
            };
            let result = prepared
                .adjacency_result
                .as_ref()
                .ok_or("missing adjacency output")?;
            let mut hash = Fnv1a64::new();
            hash.add_u64(result.edges.len() as u64);
            hash.add_u64(result.source_vertices);
            hash.add_u64(result.source_faces);
            for edge in &result.edges {
                for &id in edge {
                    hash.add_u32(id);
                }
            }
            for &offset in &result.offsets {
                hash.add_u64(offset);
            }
            for &id in &result.face_ids {
                hash.add_u32(id);
            }
            let hash = hash.finish();
            (
                milliseconds,
                Outcome::counts(
                    hash,
                    hash,
                    result.edges.len() as u64,
                    result.face_ids.len() as u64,
                ),
                capture_validation.then(|| ValidationPayload::EdgeFaceIncidence(result.clone())),
            )
        }
        Operation::NeighborhoodsWithin2 => {
            if !matches!(lane, Lane::Cpu) {
                return Err("neighborhoods_within2 currently supports CPU only".into());
            }
            let index = prepared
                .neighborhoods
                .as_ref()
                .ok_or("missing neighborhood index")?;
            let (milliseconds, completion) = timed(|| {
                let next = index.all_k_ring_neighborhoods(
                    2,
                    KRingSelection::Within,
                    NeighborhoodOptions::default(),
                    NeighborhoodLimits::default(),
                )?;
                // Match native output replacement: disposal of the previous
                // owned result is included in both operation timers.
                prepared.neighborhood_result = Some(next);
                Ok::<(), crater::neighborhood::NeighborhoodError>(())
            });
            completion?;
            let result = prepared
                .neighborhood_result
                .as_ref()
                .ok_or("missing neighborhood result")?;
            // Complete owned output exists when timing stops. Hashing and BCV
            // serialization are validation, not part of the operation timer.
            let mut checksum = Fnv1a64::new();
            checksum.add_u64(result.vertex_count() as u64);
            let mut offset = 0_u64;
            checksum.add_u64(offset);
            let mut offsets = capture_validation.then(|| vec![0_u64]);
            for center in 0..result.vertex_count() {
                offset += result
                    .neighbor_vertices(center as u32)
                    .ok_or("missing source center")?
                    .len() as u64;
                checksum.add_u64(offset);
                if let Some(offsets) = &mut offsets {
                    offsets.push(offset);
                }
            }
            let mut vertices = capture_validation.then(|| Vec::with_capacity(result.entry_count()));
            for center in 0..result.vertex_count() {
                let ids = result
                    .neighbor_vertices(center as u32)
                    .ok_or("missing source center")?;
                for &id in ids {
                    checksum.add_u32(id);
                }
                if let Some(vertices) = &mut vertices {
                    vertices.extend_from_slice(ids);
                }
            }
            let checksum = checksum.finish();
            let outcome = Outcome::counts(
                checksum,
                checksum,
                result.vertex_count() as u64,
                result.entry_count() as u64,
            );
            let payload = offsets.zip(vertices).map(|(offsets, vertices)| {
                ValidationPayload::VertexNeighborhoods { offsets, vertices }
            });
            (milliseconds, outcome, payload)
        }
        Operation::BvhBuild => {
            let (milliseconds, query) =
                timed(|| MeshQuery::new_with_strategy(mesh, MeshQueryBuildStrategy::FastBuild));
            let points = prepared
                .queries
                .iter()
                .map(|point| query.closest_point(*point))
                .collect::<Vec<_>>();
            let mut outcome = closest_outcome(points.iter().copied());
            outcome.count1 = query.acceleration_byte_size() as u64;
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::Nearest(points)),
            )
        }
        Operation::ClosestPointScalar4096 => {
            let query = prepared.query.as_ref().ok_or("missing prepared query")?;
            let (milliseconds, ()) = timed(|| {
                prepared.closest_projections.clear();
                prepared.closest_projections.extend(
                    prepared
                        .queries
                        .iter()
                        .map(|&point| query.closest_projection(point)),
                );
            });
            let projections = &prepared.closest_projections;
            let points = capture_validation.then(|| {
                projections
                    .iter()
                    .map(|projection| ClosestPoint {
                        triangle: u32::MAX,
                        position: projection.position,
                        barycentric: crater::Vec3::ZERO,
                        geometric_normal: crater::Vec3::ZERO,
                        distance_squared: projection.distance_squared,
                    })
                    .collect::<Vec<_>>()
            });
            let outcome = closest_projection_outcome(projections.iter().copied());
            (
                milliseconds,
                outcome,
                points.map(ValidationPayload::Nearest),
            )
        }
        Operation::ClosestPointParallel4096 => {
            let query = prepared.query.as_ref().ok_or("missing prepared query")?;
            let (milliseconds, ()) = timed(|| {
                query
                    .closest_projections_into(&prepared.queries, &mut prepared.closest_projections);
            });
            let projections = &prepared.closest_projections;
            let points = capture_validation.then(|| {
                projections
                    .iter()
                    .map(|projection| ClosestPoint {
                        triangle: u32::MAX,
                        position: projection.position,
                        barycentric: crater::Vec3::ZERO,
                        geometric_normal: crater::Vec3::ZERO,
                        distance_squared: projection.distance_squared,
                    })
                    .collect::<Vec<_>>()
            });
            let outcome = closest_projection_outcome(projections.iter().copied());
            (
                milliseconds,
                outcome,
                points.map(ValidationPayload::Nearest),
            )
        }
        Operation::ClosestPointParallel4096Resident => match lane {
            Lane::CpuResident => {
                let query = prepared.query.as_ref().ok_or("missing prepared query")?;
                let batch = prepared
                    .gpu_closest_batch
                    .as_mut()
                    .ok_or("missing prepared GPU closest-point batch")?;
                let projections = &mut prepared.closest_projections;
                let (milliseconds, result) = timed(|| {
                    query.closest_projections_into(&prepared.queries, projections);
                    let resident = batch.upload_cpu_projections_resident(projections)?;
                    pollster::block_on(resident.wait())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(())
                });
                result?;
                let outcome = closest_projection_outcome(projections.iter().copied());
                let payload = capture_validation.then(|| {
                    ValidationPayload::Nearest(projections_to_closest_points(projections))
                });
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let batch = prepared
                    .gpu_closest_batch
                    .as_mut()
                    .ok_or("missing prepared GPU closest-point batch")?;
                let (milliseconds, resident) = timed(|| {
                    let mut resident = batch.project_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let projections = pollster::block_on(resident.download())?;
                    let outcome = closest_projection_outcome(projections.iter().copied());
                    prepared.resident_outcome = Some(outcome);
                    let payload = capture_validation.then(|| {
                        ValidationPayload::Nearest(projections_to_closest_points(&projections))
                    });
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident closest-point output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident closest-point queries require a resident lane".into());
            }
        },
        Operation::PointCloudClosestParallel4096 => {
            let cloud = prepared
                .cloud
                .as_ref()
                .ok_or("missing prepared point cloud")?;
            let (milliseconds, projections) =
                timed(|| cloud.nearest_projection_batch(&prepared.queries));
            let points = projections?
                .into_iter()
                .map(|projection| ClosestPoint {
                    triangle: projection.index,
                    position: cloud.points()[projection.index as usize],
                    barycentric: crater::Vec3::ZERO,
                    geometric_normal: crater::Vec3::ZERO,
                    distance_squared: projection.distance_squared,
                })
                .collect::<Vec<_>>();
            let outcome = closest_outcome(points.iter().copied());
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::PointCloudNearest(points)),
            )
        }
        Operation::PointCloudClosestParallel4096Resident => match lane {
            Lane::CpuResident => {
                let cloud = prepared
                    .cloud
                    .as_ref()
                    .ok_or("missing prepared point cloud")?;
                let batch = prepared
                    .gpu_pointcloud_batch
                    .as_mut()
                    .ok_or("missing prepared GPU point-cloud batch")?;
                let projections = &mut prepared.pointcloud_projections;
                let (milliseconds, result) = timed(|| -> AnyResult<()> {
                    *projections = cloud.nearest_projection_batch(&prepared.queries)?;
                    let resident = batch.upload_cpu_projections_resident(projections)?;
                    pollster::block_on(resident.wait())?;
                    Ok(())
                });
                result?;
                let points = pointcloud_projections_to_closest_points(cloud, projections)?;
                let outcome = closest_outcome(points.iter().copied());
                let payload =
                    capture_validation.then_some(ValidationPayload::PointCloudNearest(points));
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let batch = prepared
                    .gpu_pointcloud_batch
                    .as_mut()
                    .ok_or("missing prepared GPU point-cloud batch")?;
                let (milliseconds, resident) = timed(|| {
                    let mut resident = batch.project_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let projections = pollster::block_on(resident.download())?;
                    let cloud = prepared
                        .cloud
                        .as_ref()
                        .ok_or("missing prepared point cloud")?;
                    let points = pointcloud_projections_to_closest_points(cloud, &projections)?;
                    let outcome = closest_outcome(points.iter().copied());
                    prepared.resident_outcome = Some(outcome);
                    let payload =
                        capture_validation.then_some(ValidationPayload::PointCloudNearest(points));
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident point-cloud output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident point-cloud queries require a resident lane".into());
            }
        },
        Operation::RaycastFirstParallel4096 => {
            let query = prepared.query.as_ref().ok_or("missing prepared query")?;
            let (milliseconds, ()) = timed(|| {
                query.raycast_prepared_projections_into(
                    &prepared.prepared_rays,
                    &mut prepared.ray_projections,
                );
            });
            let outcome = cpu_ray_projection_outcome(&prepared.ray_projections);
            (
                milliseconds,
                outcome,
                capture_validation.then(|| {
                    ValidationPayload::RayFirstHits(
                        prepared
                            .ray_projections
                            .iter()
                            .map(|projection| {
                                projection.map(|projection| RayHit {
                                    triangle: u32::MAX,
                                    position: projection.position,
                                    barycentric: Vec3::ZERO,
                                    geometric_normal: Vec3::ZERO,
                                    distance: projection.distance,
                                    front_face: false,
                                })
                            })
                            .collect(),
                    )
                }),
            )
        }
        Operation::RaycastFirstParallel4096Resident => match lane {
            Lane::CpuResident => {
                let query = prepared.query.as_ref().ok_or("missing prepared query")?;
                let batch = prepared
                    .gpu_first_hit_batch
                    .as_mut()
                    .ok_or("missing prepared GPU first-hit ray batch")?;
                let (milliseconds, result) = timed(|| {
                    query.raycast_max_batch_into(&prepared.rays, &mut prepared.ray_hits);
                    let resident = batch.upload_cpu_hits_resident(&prepared.ray_hits)?;
                    pollster::block_on(resident.wait())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(())
                });
                result?;
                let projections = ray_hit_projections_from_hits(&prepared.ray_hits);
                let outcome = ray_projection_outcome(&projections);
                let payload = capture_validation.then(|| {
                    ValidationPayload::RayFirstHits(ray_projections_to_hits(&projections))
                });
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let batch = prepared
                    .gpu_first_hit_batch
                    .as_mut()
                    .ok_or("missing prepared GPU first-hit ray batch")?;
                let (milliseconds, resident) = timed(|| {
                    let mut resident = batch.raycast_first_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let projections = pollster::block_on(resident.download())?;
                    let outcome = ray_projection_outcome(&projections);
                    prepared.resident_outcome = Some(outcome);
                    let payload = capture_validation.then(|| {
                        ValidationPayload::RayFirstHits(ray_projections_to_hits(&projections))
                    });
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident first-hit ray output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident first-hit rays require a resident lane".into());
            }
        },
        Operation::ComponentsEdge => {
            let (milliseconds, components) =
                timed(|| MeshComponents::analyze(mesh, ComponentConnectivity::Edge));
            let outcome = components_outcome(&components);
            let payload = capture_validation
                .then(|| ValidationPayload::Components(components.triangle_components().to_vec()));
            (milliseconds, outcome, payload)
        }
        Operation::ComponentsVertex => {
            let (milliseconds, components) =
                timed(|| MeshComponents::analyze(mesh, ComponentConnectivity::Vertex));
            let outcome = components_outcome(&components);
            let payload = capture_validation
                .then(|| ValidationPayload::Components(components.triangle_components().to_vec()));
            (milliseconds, outcome, payload)
        }
        Operation::FaceNormals => {
            let (milliseconds, ()) = timed(|| face_normals_into(mesh, &mut prepared.face_normals));
            let outcome = face_normals_outcome(mesh, &prepared.face_normals);
            (
                milliseconds,
                outcome,
                capture_validation
                    .then(|| ValidationPayload::Normals(prepared.face_normals.clone())),
            )
        }
        Operation::FaceNormalsResident => match lane {
            Lane::CpuResident => {
                let asset = prepared
                    .gpu_asset
                    .as_mut()
                    .ok_or("missing prepared GPU asset")?;
                let (milliseconds, resident) = timed(|| {
                    face_normals_into(mesh, &mut prepared.face_normals);
                    let mut resident = asset.upload_face_normals_resident(&prepared.face_normals)?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                // Certify the completed destination after the timed upload/wait,
                // rather than trusting the CPU source that was uploaded.
                let normals = pollster::block_on(resident?.download())?;
                let outcome = face_normals_outcome(mesh, &normals);
                let payload = capture_validation.then_some(ValidationPayload::Normals(normals));
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let asset = prepared
                    .gpu_asset
                    .as_mut()
                    .ok_or("missing prepared GPU asset")?;
                let (milliseconds, resident) = timed(|| {
                    let mut resident = asset.compute_face_normals_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                // Every first, warmup and retained sample checks the field from
                // that completed invocation. Download only packs/copies this
                // destination; it does not recompute the face normals.
                let normals = pollster::block_on(resident?.download())?;
                let outcome = face_normals_outcome(mesh, &normals);
                let payload = capture_validation.then_some(ValidationPayload::Normals(normals));
                (milliseconds, outcome, payload)
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident face normals require a resident lane".into());
            }
        },
        Operation::VertexNormalsUniform => {
            let (milliseconds, normals) =
                timed(|| vertex_normals(mesh, VertexNormalWeighting::Uniform));
            let outcome = normals_outcome(&normals);
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::Normals(normals)),
            )
        }
        Operation::VertexNormalsUniformResident | Operation::VertexNormalsAngleResident => {
            match lane {
                Lane::CpuResident => {
                    let asset = prepared
                        .gpu_asset
                        .as_mut()
                        .ok_or("missing prepared GPU asset")?;
                    let (milliseconds, result) = timed(|| {
                        let weighting = match operation {
                            Operation::VertexNormalsUniformResident => {
                                VertexNormalWeighting::Uniform
                            }
                            Operation::VertexNormalsAngleResident => VertexNormalWeighting::Angle,
                            _ => unreachable!(),
                        };
                        let normals = vertex_normals(mesh, weighting);
                        let resident = asset.upload_vertex_normals_resident(&normals)?;
                        pollster::block_on(resident.wait())?;
                        Ok::<_, crater::gpu_asset::GpuMeshAssetError>(normals)
                    });
                    let normals = result?;
                    let outcome = normals_outcome(&normals);
                    (
                        milliseconds,
                        outcome,
                        capture_validation.then_some(ValidationPayload::Normals(normals)),
                    )
                }
                Lane::GpuResident => {
                    let asset = prepared
                        .gpu_asset
                        .as_mut()
                        .ok_or("missing prepared GPU asset")?;
                    let (milliseconds, resident) = timed(|| {
                        let mut resident = match operation {
                            Operation::VertexNormalsUniformResident => {
                                asset.compute_uniform_vertex_normals_resident()?
                            }
                            Operation::VertexNormalsAngleResident => {
                                asset.compute_angle_weighted_vertex_normals_resident()?
                            }
                            _ => unreachable!(),
                        };
                        pollster::block_on(resident.wait_retain())?;
                        Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                    });
                    let resident = resident?;
                    if capture_validation || prepared.resident_outcome.is_none() {
                        let normals = pollster::block_on(resident.download())?;
                        let outcome = normals_outcome(&normals);
                        prepared.resident_outcome = Some(outcome);
                        let payload =
                            capture_validation.then_some(ValidationPayload::Normals(normals));
                        (milliseconds, outcome, payload)
                    } else {
                        (
                            milliseconds,
                            prepared
                                .resident_outcome
                                .ok_or("missing prepared resident output")?,
                            None,
                        )
                    }
                }
                Lane::Cpu | Lane::GpuReadback => {
                    return Err("resident weighted vertex normals require a resident lane".into());
                }
            }
        }
        Operation::VertexNormalsArea => {
            let (milliseconds, normals) = if lane == Lane::GpuReadback {
                let asset = prepared
                    .gpu_asset
                    .as_mut()
                    .ok_or("missing prepared GPU asset")?;
                let (milliseconds, result) = timed(|| {
                    let resident = asset.compute_vertex_normals_resident()?;
                    pollster::block_on(resident.download())
                });
                (milliseconds, result?)
            } else {
                timed(|| vertex_normals_area_f32(mesh))
            };
            let outcome = normals_outcome(&normals);
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::Normals(normals)),
            )
        }
        Operation::VertexNormalsAreaResident => match lane {
            Lane::CpuResident => {
                let asset = prepared
                    .gpu_asset
                    .as_mut()
                    .ok_or("missing prepared GPU asset")?;
                let (milliseconds, result) = timed(|| {
                    let normals = vertex_normals_area_f32(mesh);
                    let resident = asset.upload_vertex_normals_resident(&normals)?;
                    pollster::block_on(resident.wait())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(normals)
                });
                let normals = result?;
                let outcome = normals_outcome(&normals);
                (
                    milliseconds,
                    outcome,
                    capture_validation.then_some(ValidationPayload::Normals(normals)),
                )
            }
            Lane::GpuResident => {
                let asset = prepared
                    .gpu_asset
                    .as_mut()
                    .ok_or("missing prepared GPU asset")?;
                let (milliseconds, resident) = timed(|| {
                    let mut resident = asset.compute_vertex_normals_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok::<_, crater::gpu_asset::GpuMeshAssetError>(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let normals = pollster::block_on(resident.download())?;
                    let outcome = normals_outcome(&normals);
                    prepared.resident_outcome = Some(outcome);
                    let payload = capture_validation.then_some(ValidationPayload::Normals(normals));
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident vertex normals require a resident lane".into());
            }
        },
        Operation::MeshSubsetCompactMask25Pct => {
            if !matches!(lane, Lane::Cpu) {
                return Err("compact mesh subset currently supports the CPU lane".into());
            }
            let (milliseconds, subset) = timed(|| {
                extract_unique_mesh_triangle_mask(mesh, &prepared.subset_mask, Default::default())
            });
            let subset = subset?;
            if prepared.subset_validation.is_none() {
                // Construct the source-derived oracle after the true one-shot.
                // Discarded warmups absorb its allocation/cache disturbance.
                prepared.subset_validation = Some(MeshSubsetValidationOracle::new(
                    mesh,
                    &prepared.subset_mask,
                )?);
            }
            prepared
                .subset_validation
                .as_ref()
                .ok_or("missing exact mesh-subset validation oracle")?
                .validate(&subset)?;
            // Build the publication only once. Every subsequent call is checked
            // bit-exactly against the independent source-derived oracle, so
            // repeated CSR allocation, quantization and hashing cannot dwarf
            // the timed direct-map operation.
            let outcome = if let Some(outcome) = prepared.subset_outcome {
                outcome
            } else {
                let csr = subset.clone().into_csr()?;
                let outcome = mesh_subset_outcome(&csr, mesh.vertex_count(), mesh.triangle_count());
                prepared.subset_outcome = Some(outcome);
                outcome
            };
            let payload = if capture_validation {
                // The certificate retains the established repeat-capable CSR
                // payload; only the all-call validation path stays direct.
                let subset = subset.into_csr()?;
                Some(ValidationPayload::OrderedMeshSubsetDigest(
                    OrderedMeshSubsetValidation {
                        mesh: subset.mesh,
                        source_vertex_count: mesh.vertex_count(),
                        source_triangle_count: mesh.triangle_count(),
                        vertex_map: subset.maps.vertices,
                        triangle_map: subset.maps.triangles,
                    },
                ))
            } else {
                None
            };
            (milliseconds, outcome, payload)
        }
        Operation::MeshCopyAffine2Resident => match lane {
            Lane::CpuResident => {
                let source = prepared
                    .mesh_copy_source
                    .as_ref()
                    .ok_or("missing prepared attributed mesh-copy source")?;
                let engine = prepared
                    .gpu_mesh_copy_engine
                    .as_ref()
                    .ok_or("missing prepared GPU mesh-copy engine")?;
                let transforms = mesh_copy_transforms();
                let inputs = [
                    MeshInstance::with_transform(source, transforms[0]),
                    MeshInstance::with_transform(source, transforms[1]),
                ];
                let (milliseconds, copied) = timed(|| -> AnyResult<MeshConcatenation> {
                    let copied = concatenate_mesh_instances(&inputs, Default::default())?;
                    let mut resident = engine.upload_cpu_concatenation_resident(&copied)?;
                    pollster::block_on(resident.wait())?;
                    Ok(copied)
                });
                let copied = copied?;
                let outcome = if capture_validation || prepared.resident_outcome.is_none() {
                    let outcome = mesh_copy_outcome(
                        &copied.mesh,
                        &copied.maps.vertex_offsets,
                        &copied.maps.triangle_offsets,
                        &copied.maps.output_vertex_sources,
                        &copied.maps.output_triangle_sources,
                    );
                    prepared.resident_outcome = Some(outcome);
                    outcome
                } else {
                    prepared
                        .resident_outcome
                        .ok_or("missing prepared resident mesh-copy output")?
                };
                let payload = capture_validation.then(|| {
                    ValidationPayload::OrderedMeshCopyDigest(cpu_mesh_copy_validation(copied))
                });
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let source = prepared
                    .mesh_copy_source
                    .as_ref()
                    .ok_or("missing prepared attributed mesh-copy source")?;
                let engine = prepared
                    .gpu_mesh_copy_engine
                    .as_ref()
                    .ok_or("missing prepared GPU mesh-copy engine")?;
                let asset = prepared
                    .gpu_asset
                    .as_ref()
                    .ok_or("missing prepared GPU mesh asset")?;
                let transforms = mesh_copy_transforms();
                let inputs = [
                    GpuMeshCopyInstance::all(asset, transforms[0]),
                    GpuMeshCopyInstance::all(asset, transforms[1]),
                ];
                let (milliseconds, resident) = timed(|| -> AnyResult<_> {
                    let mut resident =
                        engine.copy_instances_resident(&inputs, Default::default())?;
                    pollster::block_on(resident.wait())?;
                    Ok(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let downloaded = pollster::block_on(resident.download())?;
                    validate_gpu_mesh_copy(source, &downloaded)?;
                    let outcome = mesh_copy_outcome(
                        &downloaded.mesh,
                        &downloaded.maps.vertex_offsets,
                        &downloaded.maps.triangle_offsets,
                        &downloaded.maps.output_vertex_sources,
                        &downloaded.maps.output_triangle_sources,
                    );
                    prepared.resident_outcome = Some(outcome);
                    let payload = capture_validation.then(|| {
                        ValidationPayload::OrderedMeshCopyDigest(gpu_mesh_copy_validation(
                            downloaded,
                        ))
                    });
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident mesh-copy output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident mesh copy requires a resident lane".into());
            }
        },
        Operation::SubdivisionMidpointResident => match lane {
            Lane::CpuResident => {
                let plan = prepared
                    .gpu_midpoint_subdivision
                    .as_mut()
                    .ok_or("missing prepared GPU midpoint-subdivision plan")?;
                let (milliseconds, subdivision) = timed(|| -> AnyResult<_> {
                    let subdivision = subdivide_mesh(mesh, MeshSubdivisionOptions::default())?;
                    let resident = plan.upload_cpu_result_resident(&subdivision)?;
                    pollster::block_on(resident.wait())?;
                    Ok(subdivision)
                });
                let subdivision = subdivision?;
                let outcome = if capture_validation || prepared.resident_outcome.is_none() {
                    let outcome = mesh_outcome(&subdivision.mesh);
                    prepared.resident_outcome = Some(outcome);
                    outcome
                } else {
                    prepared
                        .resident_outcome
                        .ok_or("missing prepared resident midpoint-subdivision output")?
                };
                let payload = capture_validation.then(|| {
                    ValidationPayload::OrderedMidpointSubdivisionDigest(
                        cpu_midpoint_subdivision_validation(subdivision),
                    )
                });
                (milliseconds, outcome, payload)
            }
            Lane::GpuResident => {
                let plan = prepared
                    .gpu_midpoint_subdivision
                    .as_mut()
                    .ok_or("missing prepared GPU midpoint-subdivision plan")?;
                let (milliseconds, resident) = timed(|| -> AnyResult<_> {
                    let mut resident = plan.subdivide_resident()?;
                    pollster::block_on(resident.wait_retain())?;
                    Ok(resident)
                });
                let resident = resident?;
                if capture_validation || prepared.resident_outcome.is_none() {
                    let downloaded = pollster::block_on(resident.download())?;
                    if downloaded.mesh.vertex_count() != plan.vertex_count()
                        || downloaded.mesh.triangle_count() != plan.triangle_count()
                    {
                        return Err("GPU midpoint subdivision violated its output counts".into());
                    }
                    let topology = downloaded.mesh.topology_report();
                    if topology.boundary_edges != 0
                        || topology.non_manifold_edges != 0
                        || topology.orientation_conflicts != 0
                    {
                        return Err(
                            "GPU midpoint subdivision violated the closed fixture topology".into(),
                        );
                    }
                    let outcome = mesh_outcome(&downloaded.mesh);
                    prepared.resident_outcome = Some(outcome);
                    let payload = capture_validation.then(|| {
                        ValidationPayload::OrderedMidpointSubdivisionDigest(
                            gpu_midpoint_subdivision_validation(downloaded),
                        )
                    });
                    (milliseconds, outcome, payload)
                } else {
                    (
                        milliseconds,
                        prepared
                            .resident_outcome
                            .ok_or("missing prepared resident midpoint-subdivision output")?,
                        None,
                    )
                }
            }
            Lane::Cpu | Lane::GpuReadback => {
                return Err("resident midpoint subdivision requires a resident lane".into());
            }
        },
        Operation::SurfaceArea => {
            let (milliseconds, area) = timed(|| surface_area_f32(mesh));
            (
                milliseconds,
                scalar_outcome(area),
                capture_validation.then_some(ValidationPayload::Scalars(vec![area])),
            )
        }
        Operation::SignedVolume => {
            let (milliseconds, volume) = timed(|| signed_volume_f32(mesh));
            (
                milliseconds,
                scalar_outcome(volume),
                capture_validation.then_some(ValidationPayload::Scalars(vec![volume])),
            )
        }
        Operation::AreaAndVolume => {
            let (milliseconds, (area, volume)) = timed(|| area_and_volume(mesh));
            (
                milliseconds,
                Outcome {
                    checksum: exact_scalar_pair_checksum(area, volume),
                    canonical_checksum: canonical_scalar_pair_checksum(area, volume),
                    count0: mesh.triangle_count() as u64,
                    count1: 0,
                    value0_bits: area.to_bits(),
                    value1_bits: volume.to_bits(),
                },
                capture_validation.then_some(ValidationPayload::Scalars(vec![area, volume])),
            )
        }
        Operation::CleanExact => {
            let (milliseconds, cleaned_result) = timed(|| {
                cleanup_mesh_geometry(
                    mesh,
                    MeshCleanupOptions {
                        weld: VertexWeld::Exact,
                        weld_attributes: WeldAttributePolicy::KeepRepresentative,
                        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                        duplicate_faces: DuplicateFacePolicy::SameWinding,
                        compact_unreferenced_vertices: true,
                    },
                )
            });
            let cleaned = cleaned_result?;
            let topology = cleaned.topology_report();
            if topology.boundary_edges != 0
                || topology.non_manifold_edges != 0
                || topology.orientation_conflicts != 0
            {
                return Err("clean_exact produced invalid topology".into());
            }
            let outcome = Outcome {
                checksum: mesh_checksum(&cleaned),
                canonical_checksum: canonical_mesh_checksum(&cleaned),
                count0: cleaned.vertex_count() as u64,
                count1: cleaned.triangle_count() as u64,
                value0_bits: surface_area(&cleaned).to_bits(),
                value1_bits: signed_volume(&cleaned).to_bits(),
            };
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::CanonicalFaceSoup(cleaned)),
            )
        }
        Operation::SubdivisionMidpointRefine2 => {
            let (milliseconds, subdivision_result) =
                timed(|| subdivide_mesh(mesh, MeshSubdivisionOptions::default()));
            let subdivision = subdivision_result?;
            if subdivision.mesh.triangle_count() != mesh.triangle_count().saturating_mul(4)
                || subdivision.report.topology_after.boundary_edges != 0
                || subdivision.report.topology_after.non_manifold_edges != 0
                || subdivision.report.topology_after.orientation_conflicts != 0
            {
                return Err("midpoint subdivision violated its exact topology contract".into());
            }
            let outcome = Outcome {
                checksum: mesh_checksum(&subdivision.mesh),
                canonical_checksum: canonical_mesh_checksum(&subdivision.mesh),
                count0: subdivision.mesh.vertex_count() as u64,
                count1: subdivision.mesh.triangle_count() as u64,
                value0_bits: surface_area(&subdivision.mesh).to_bits(),
                value1_bits: signed_volume(&subdivision.mesh).to_bits(),
            };
            (
                milliseconds,
                outcome,
                capture_validation
                    .then_some(ValidationPayload::CanonicalFaceSoup(subdivision.mesh)),
            )
        }
        Operation::ConvexHull => {
            let (milliseconds, hull_result) =
                timed(|| convex_hull_geometry_3d(mesh.vertices(), ConvexHullOptions::default()));
            let ConvexHull3dGeometry::Solid(hull_mesh) = hull_result? else {
                return Err("convex_hull did not produce a volumetric result".into());
            };
            let topology = hull_mesh.topology_report();
            if topology.boundary_edges != 0
                || topology.non_manifold_edges != 0
                || topology.orientation_conflicts != 0
                || signed_volume(&hull_mesh) <= 0.0
            {
                return Err("convex_hull violated its closed outward topology contract".into());
            }
            let outcome = Outcome {
                checksum: mesh_checksum(&hull_mesh),
                canonical_checksum: canonical_point_set_checksum(hull_mesh.vertices()),
                count0: hull_mesh.vertex_count() as u64,
                count1: hull_mesh.triangle_count() as u64,
                value0_bits: surface_area(&hull_mesh).to_bits(),
                value1_bits: signed_volume(&hull_mesh).to_bits(),
            };
            (
                milliseconds,
                outcome,
                capture_validation.then_some(ValidationPayload::CanonicalPointSet(
                    hull_mesh.vertices().to_vec(),
                )),
            )
        }
    };
    black_box(measured.1);
    Ok(measured)
}

impl Outcome {
    const fn counts(checksum: u64, canonical_checksum: u64, count0: u64, count1: u64) -> Self {
        Self {
            checksum,
            canonical_checksum,
            count0,
            count1,
            value0_bits: 0,
            value1_bits: 0,
        }
    }
}

fn closest_outcome(points: impl Iterator<Item = ClosestPoint>) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut count = 0_u64;
    let mut sum = 0.0_f64;
    let mut maximum = 0.0_f32;
    for point in points {
        exact.add_u32(point.triangle);
        exact.add_f32(point.distance_squared);
        for component in point.position.to_array() {
            exact.add_f32(component);
        }
        if point.distance_squared.is_finite()
            && point.distance_squared >= 0.0
            && point.position.is_finite()
        {
            canonical.add_i64(quantize_canonical(f64::from(point.distance_squared)));
            for component in point.position.to_array() {
                canonical.add_i64(quantize_canonical(f64::from(component)));
            }
        } else {
            canonical.add_u64(u64::MAX);
        }
        count += 1;
        sum += f64::from(point.distance_squared);
        maximum = maximum.max(point.distance_squared);
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: count,
        count1: 0,
        value0_bits: sum.to_bits(),
        value1_bits: f64::from(maximum).to_bits(),
    }
}

fn closest_projection_outcome(
    points: impl Iterator<Item = crater::ClosestProjection>,
) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut count = 0_u64;
    let mut sum = 0.0_f64;
    let mut maximum = 0.0_f32;
    for point in points {
        exact.add_f32(point.distance_squared);
        for component in point.position.to_array() {
            exact.add_f32(component);
        }
        if point.distance_squared.is_finite()
            && point.distance_squared >= 0.0
            && point.position.is_finite()
        {
            canonical.add_i64(quantize_canonical(f64::from(point.distance_squared)));
            for component in point.position.to_array() {
                canonical.add_i64(quantize_canonical(f64::from(component)));
            }
        } else {
            canonical.add_u64(u64::MAX);
        }
        count += 1;
        sum += f64::from(point.distance_squared);
        maximum = maximum.max(point.distance_squared);
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: count,
        count1: 0,
        value0_bits: sum.to_bits(),
        value1_bits: f64::from(maximum).to_bits(),
    }
}

fn projections_to_closest_points(projections: &[ClosestProjection]) -> Vec<ClosestPoint> {
    projections
        .iter()
        .map(|projection| ClosestPoint {
            triangle: u32::MAX,
            position: projection.position,
            barycentric: Vec3::ZERO,
            geometric_normal: Vec3::ZERO,
            distance_squared: projection.distance_squared,
        })
        .collect()
}

fn pointcloud_projections_to_closest_points(
    cloud: &PointCloud,
    projections: &[PointProjection],
) -> AnyResult<Vec<ClosestPoint>> {
    projections
        .iter()
        .map(|projection| {
            let position = cloud
                .points()
                .get(projection.index as usize)
                .copied()
                .ok_or_else(|| {
                    format!(
                        "point-cloud projection source {} exceeds {} samples",
                        projection.index,
                        cloud.len()
                    )
                })?;
            Ok(ClosestPoint {
                triangle: projection.index,
                position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance_squared: projection.distance_squared,
            })
        })
        .collect()
}

fn ray_hit_projections_from_hits(hits: &[Option<RayHit>]) -> Vec<Option<GpuRayHitProjection>> {
    hits.iter()
        .map(|hit| {
            hit.map(|hit| GpuRayHitProjection {
                position: hit.position,
                distance: hit.distance,
            })
        })
        .collect()
}

fn ray_projections_to_hits(projections: &[Option<GpuRayHitProjection>]) -> Vec<Option<RayHit>> {
    projections
        .iter()
        .map(|projection| {
            projection.map(|projection| RayHit {
                triangle: u32::MAX,
                position: projection.position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: projection.distance,
                front_face: false,
            })
        })
        .collect()
}

fn cpu_ray_projection_outcome(hits: &[Option<RayProjection>]) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut misses = 0_u64;
    let mut distance_sum = 0.0_f64;
    let mut maximum = 0.0_f32;
    for hit in hits {
        match hit {
            Some(hit) => {
                exact.add_u32(1);
                exact.add_f32(hit.distance);
                canonical.add_u32(1);
                canonical.add_i64(quantize_canonical(f64::from(hit.distance)));
                for component in hit.position.to_array() {
                    exact.add_f32(component);
                    canonical.add_i64(quantize_canonical(f64::from(component)));
                }
                distance_sum += f64::from(hit.distance);
                maximum = maximum.max(hit.distance);
            }
            None => {
                exact.add_u32(0);
                canonical.add_u32(0);
                misses += 1;
            }
        }
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: hits.len() as u64,
        count1: misses,
        value0_bits: distance_sum.to_bits(),
        value1_bits: f64::from(maximum).to_bits(),
    }
}

fn ray_projection_outcome(hits: &[Option<GpuRayHitProjection>]) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut misses = 0_u64;
    let mut distance_sum = 0.0_f64;
    let mut maximum = 0.0_f32;
    for hit in hits {
        match hit {
            Some(hit) => {
                exact.add_u32(1);
                exact.add_f32(hit.distance);
                canonical.add_u32(1);
                canonical.add_i64(quantize_canonical(f64::from(hit.distance)));
                for component in hit.position.to_array() {
                    exact.add_f32(component);
                    canonical.add_i64(quantize_canonical(f64::from(component)));
                }
                distance_sum += f64::from(hit.distance);
                maximum = maximum.max(hit.distance);
            }
            None => {
                exact.add_u32(0);
                canonical.add_u32(0);
                misses += 1;
            }
        }
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: hits.len() as u64,
        count1: misses,
        value0_bits: distance_sum.to_bits(),
        value1_bits: f64::from(maximum).to_bits(),
    }
}

fn components_outcome(components: &MeshComponents) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut normalized = HashMap::new();
    let mut next = 0_u32;
    for &label in components.triangle_components() {
        exact.add_u32(label);
        let normalized_label = *normalized.entry(label).or_insert_with(|| {
            let assigned = next;
            next += 1;
            assigned
        });
        canonical.add_u32(normalized_label);
    }
    Outcome::counts(
        exact.finish(),
        canonical.finish(),
        components.component_count() as u64,
        components.triangle_components().len() as u64,
    )
}

/// Independent source-order oracle for the face-normal contract. This does not
/// call the production normal implementation or consume its cached geometry.
/// Independently scaling the two f64 edges keeps even finite f32 subnormal and
/// maximum-magnitude inputs conditioned. The relative cutoff is the public face
/// normal rule in measure.rs and gpu_asset_normals.wgsl, not topology's different
/// longest-edge degeneracy rule.
fn reference_face_normal(mesh: &Mesh, [a, b, c]: [u32; 3]) -> Option<[f64; 3]> {
    if a == b || b == c || c == a {
        return None;
    }
    let origin = mesh.vertices()[a as usize].map(f64::from);
    let first = mesh.vertices()[b as usize].map(f64::from);
    let second = mesh.vertices()[c as usize].map(f64::from);
    let mut ab: [f64; 3] = std::array::from_fn(|axis| first[axis] - origin[axis]);
    let mut ac: [f64; 3] = std::array::from_fn(|axis| second[axis] - origin[axis]);
    let ab_scale = ab.iter().copied().map(f64::abs).fold(0.0, f64::max);
    let ac_scale = ac.iter().copied().map(f64::abs).fold(0.0, f64::max);
    if ab_scale == 0.0 || ac_scale == 0.0 {
        return None;
    }
    ab = ab.map(|component| component / ab_scale);
    ac = ac.map(|component| component / ac_scale);
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let squared_length = |vector: [f64; 3]| vector.iter().map(|value| value * value).sum::<f64>();
    let cross_squared = squared_length(cross);
    if cross_squared <= squared_length(ab) * squared_length(ac) * 1.0e-12 {
        return None;
    }
    let length = cross_squared.sqrt();
    Some(cross.map(|component| component / length))
}

fn face_normals_outcome(mesh: &Mesh, normals: &[[f32; 3]]) -> Outcome {
    let mut outcome = normals_outcome(normals);
    // Keep the existing exact and canonical hashes, but make validity depend on
    // the original triangle at each index, including missing/extra output slots.
    outcome.count1 = mesh.triangle_count().abs_diff(normals.len()) as u64;
    for (&triangle, &normal) in mesh.triangles().iter().zip(normals) {
        let valid = if normal.iter().all(|component| component.is_finite()) {
            match reference_face_normal(mesh, triangle) {
                None => normal == [0.0; 3],
                Some(expected) => {
                    let actual = normal.map(f64::from);
                    let length = actual.iter().map(|value| value * value).sum::<f64>().sqrt();
                    // Compare direction, not merely unit length: reversed or
                    // reordered faces can otherwise pass with perfect lengths.
                    (length - 1.0).abs() <= 1.0e-4
                        && actual
                            .iter()
                            .zip(expected)
                            .all(|(&value, reference)| (value - reference).abs() <= 1.0e-4)
                }
            }
        } else {
            false
        };
        outcome.count1 += u64::from(!valid);
    }
    outcome
}

fn normals_outcome(normals: &[[f32; 3]]) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    let mut invalid = 0_u64;
    for normal in normals {
        for component in normal {
            exact.add_f32(*component);
            if component.is_finite() {
                canonical.add_i64(quantize_canonical(f64::from(*component)));
            } else {
                canonical.add_u64(u64::MAX);
            }
        }
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        invalid += u64::from(!length.is_finite() || (length - 1.0).abs() > 1.0e-4);
    }
    Outcome::counts(
        exact.finish(),
        canonical.finish(),
        normals.len() as u64,
        invalid,
    )
}

fn scalar_outcome(value: f64) -> Outcome {
    let mut exact = Fnv1a64::new();
    exact.add_f64(value);
    let mut canonical = Fnv1a64::new();
    let invalid = !value.is_finite();
    if invalid {
        canonical.add_u64(u64::MAX);
    } else {
        canonical.add_i64(quantize_canonical(value));
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: 1,
        count1: u64::from(invalid),
        value0_bits: value.to_bits(),
        value1_bits: 0,
    }
}

fn ensure_same(expected: Outcome, actual: Outcome) -> AnyResult<()> {
    if expected != actual {
        return Err(format!(
            "deterministic output mismatch: expected {expected:?}, received {actual:?}"
        )
        .into());
    }
    Ok(())
}

fn attributed_mesh_copy_source(mesh: &Mesh) -> AnyResult<Mesh> {
    let mut normals = Vec::with_capacity(mesh.vertex_count());
    let mut tangents = Vec::with_capacity(mesh.vertex_count());
    let mut tex_coords_0 = Vec::with_capacity(mesh.vertex_count());
    let mut colors_0 = Vec::with_capacity(mesh.vertex_count());
    for index in 0..mesh.vertex_count() {
        let (normal, tangent) = match index % 3 {
            0 => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]),
            1 => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0, -1.0]),
            _ => ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]),
        };
        normals.push(normal);
        tangents.push(tangent);
        tex_coords_0.push([
            ((index.wrapping_mul(17) & 255) as f32) / 256.0,
            ((index.wrapping_mul(29) & 255) as f32) / 256.0,
        ]);
        colors_0.push([
            ((index.wrapping_mul(7) & 255) as f32) / 256.0,
            ((index.wrapping_mul(11) & 255) as f32) / 256.0,
            ((index.wrapping_mul(13) & 255) as f32) / 256.0,
            1.0,
        ]);
    }
    let materials = (0..mesh.triangle_count())
        .map(|index| (index % 17) as u32)
        .collect();
    Ok(Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(tex_coords_0),
            colors_0: Some(colors_0),
        },
        Some(materials),
    )?)
}

fn mesh_copy_transforms() -> [Mat4; 2] {
    [
        Mat4::from_scale(Vec3::new(2.0, 0.5, 1.0)),
        Mat4::from_scale(Vec3::new(-0.5, 2.0, 1.0)),
    ]
}

fn cpu_mesh_copy(mesh: &Mesh) -> AnyResult<MeshConcatenation> {
    let transforms = mesh_copy_transforms();
    Ok(concatenate_mesh_instances(
        &[
            MeshInstance::with_transform(mesh, transforms[0]),
            MeshInstance::with_transform(mesh, transforms[1]),
        ],
        Default::default(),
    )?)
}

fn validate_gpu_mesh_copy(mesh: &Mesh, actual: &GpuDownloadedMeshCopy) -> AnyResult<()> {
    let expected = cpu_mesh_copy(mesh)?;
    if expected.mesh.vertices() != actual.mesh.vertices()
        || expected.mesh.triangles() != actual.mesh.triangles()
        || expected.mesh.attributes().normals != actual.mesh.attributes().normals
        || expected.mesh.attributes().tangents != actual.mesh.attributes().tangents
        || expected.mesh.attributes().tex_coords_0 != actual.mesh.attributes().tex_coords_0
        || expected.mesh.attributes().colors_0 != actual.mesh.attributes().colors_0
        || expected.mesh.triangle_materials() != actual.mesh.triangle_materials()
        || expected.maps.vertex_offsets != actual.maps.vertex_offsets
        || expected.maps.triangle_offsets != actual.maps.triangle_offsets
        || expected.maps.output_vertex_sources != actual.maps.output_vertex_sources
        || expected.maps.output_triangle_sources != actual.maps.output_triangle_sources
    {
        return Err(
            "GPU-resident mesh copy differs from the exact CPU geometry/attribute/provenance result"
                .into(),
        );
    }
    Ok(())
}

fn cpu_mesh_copy_validation(copy: MeshConcatenation) -> OrderedMeshCopyValidation {
    OrderedMeshCopyValidation {
        mesh: copy.mesh,
        vertex_offsets: copy.maps.vertex_offsets,
        triangle_offsets: copy.maps.triangle_offsets,
        output_vertex_sources: copy.maps.output_vertex_sources,
        output_triangle_sources: copy.maps.output_triangle_sources,
    }
}

fn gpu_mesh_copy_validation(copy: GpuDownloadedMeshCopy) -> OrderedMeshCopyValidation {
    OrderedMeshCopyValidation {
        mesh: copy.mesh,
        vertex_offsets: copy.maps.vertex_offsets,
        triangle_offsets: copy.maps.triangle_offsets,
        output_vertex_sources: copy.maps.output_vertex_sources,
        output_triangle_sources: copy.maps.output_triangle_sources,
    }
}

fn cpu_midpoint_subdivision_validation(
    subdivision: crater::MeshSubdivisionResult,
) -> OrderedMidpointSubdivisionValidation {
    OrderedMidpointSubdivisionValidation {
        mesh: subdivision.mesh,
        vertex_origins: subdivision
            .report
            .vertex_provenance
            .into_iter()
            .map(|entry| entry.origin)
            .collect(),
        triangle_provenance: subdivision.report.triangle_provenance,
    }
}

fn gpu_midpoint_subdivision_validation(
    subdivision: crater::GpuDownloadedMidpointSubdivision,
) -> OrderedMidpointSubdivisionValidation {
    OrderedMidpointSubdivisionValidation {
        mesh: subdivision.mesh,
        vertex_origins: subdivision.vertex_origins,
        triangle_provenance: subdivision.triangle_provenance,
    }
}

fn mesh_copy_outcome(
    mesh: &Mesh,
    vertex_offsets: &[usize],
    triangle_offsets: &[usize],
    vertex_sources: &[crater::MeshElementSource],
    triangle_sources: &[crater::MeshElementSource],
) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    for value in [
        mesh.vertex_count() as u64,
        mesh.triangle_count() as u64,
        vertex_offsets.len() as u64,
        triangle_offsets.len() as u64,
    ] {
        exact.add_u64(value);
        canonical.add_u64(value);
    }
    for &offset in vertex_offsets.iter().chain(triangle_offsets) {
        exact.add_u64(offset as u64);
        canonical.add_u64(offset as u64);
    }
    for vertex in mesh.vertices() {
        for &component in vertex {
            exact.add_f32(component);
            canonical.add_i64(quantize_canonical(f64::from(component)));
        }
    }
    for triangle in mesh.triangles() {
        for &index in triangle {
            exact.add_u32(index);
            canonical.add_u32(index);
        }
    }
    let attributes = mesh.attributes();
    let layout = u32::from(attributes.normals.is_some())
        | (u32::from(attributes.tangents.is_some()) << 1)
        | (u32::from(attributes.tex_coords_0.is_some()) << 2)
        | (u32::from(attributes.colors_0.is_some()) << 3)
        | (u32::from(mesh.triangle_materials().is_some()) << 4);
    exact.add_u32(layout);
    canonical.add_u32(layout);
    if let Some(values) = &attributes.normals {
        add_mesh_copy_f32(&mut exact, &mut canonical, values);
    }
    if let Some(values) = &attributes.tangents {
        add_mesh_copy_f32(&mut exact, &mut canonical, values);
    }
    if let Some(values) = &attributes.tex_coords_0 {
        add_mesh_copy_f32(&mut exact, &mut canonical, values);
    }
    if let Some(values) = &attributes.colors_0 {
        add_mesh_copy_f32(&mut exact, &mut canonical, values);
    }
    if let Some(values) = mesh.triangle_materials() {
        for &material in values {
            exact.add_u32(material);
            canonical.add_u32(material);
        }
    }
    for source in vertex_sources.iter().chain(triangle_sources) {
        exact.add_u32(source.input);
        exact.add_u32(source.element);
        canonical.add_u32(source.input);
        canonical.add_u32(source.element);
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: mesh.vertex_count() as u64,
        count1: mesh.triangle_count() as u64,
        value0_bits: vertex_offsets.len() as u64,
        value1_bits: triangle_offsets.len() as u64,
    }
}

fn mesh_subset_outcome(
    subset: &crater::MeshSubset,
    source_vertex_count: usize,
    source_triangle_count: usize,
) -> Outcome {
    let mut exact = Fnv1a64::new();
    let mut canonical = Fnv1a64::new();
    for count in [
        source_vertex_count,
        source_triangle_count,
        subset.mesh.vertex_count(),
        subset.mesh.triangle_count(),
    ] {
        exact.add_u64(count as u64);
        canonical.add_u64(count as u64);
    }
    for vertex in subset.mesh.vertices() {
        for &component in vertex {
            exact.add_f32(component);
            canonical.add_i64(quantize_canonical(f64::from(component)));
        }
    }
    for triangle in subset.mesh.triangles() {
        for &index in triangle {
            exact.add_u32(index);
            canonical.add_u32(index);
        }
    }
    for map in [&subset.maps.vertices, &subset.maps.triangles] {
        for &source in &map.output_to_source {
            exact.add_u32(source);
            canonical.add_u32(source);
        }
        for &offset in &map.source_to_output_offsets {
            exact.add_u64(offset as u64);
            canonical.add_u64(offset as u64);
        }
        for &output in &map.source_to_output {
            exact.add_u32(output);
            canonical.add_u32(output);
        }
    }
    Outcome {
        checksum: exact.finish(),
        canonical_checksum: canonical.finish(),
        count0: subset.mesh.vertex_count() as u64,
        count1: subset.mesh.triangle_count() as u64,
        value0_bits: source_vertex_count as u64,
        value1_bits: source_triangle_count as u64,
    }
}

fn add_mesh_copy_f32<const N: usize>(
    exact: &mut Fnv1a64,
    canonical: &mut Fnv1a64,
    values: &[[f32; N]],
) {
    for value in values {
        for &component in value {
            exact.add_f32(component);
            canonical.add_i64(quantize_canonical(f64::from(component)));
        }
    }
}

fn validate_outcome(operation: Operation, outcome: Outcome) -> AnyResult<()> {
    if matches!(
        operation,
        Operation::FaceNormals
            | Operation::FaceNormalsResident
            | Operation::VertexNormalsUniform
            | Operation::VertexNormalsUniformResident
            | Operation::VertexNormalsAngleResident
            | Operation::VertexNormalsArea
            | Operation::VertexNormalsAreaResident
    ) && outcome.count1 != 0
    {
        return Err(format!(
            "normal operation produced {} invalid normals",
            outcome.count1
        )
        .into());
    }
    if matches!(
        operation,
        Operation::SurfaceArea | Operation::SignedVolume | Operation::AreaAndVolume
    ) && outcome.count1 != 0
    {
        return Err("scalar operation produced a non-finite value".into());
    }
    Ok(())
}

fn mesh_outcome(mesh: &Mesh) -> Outcome {
    Outcome {
        checksum: mesh_checksum(mesh),
        canonical_checksum: canonical_mesh_checksum(mesh),
        count0: mesh.vertex_count() as u64,
        count1: mesh.triangle_count() as u64,
        value0_bits: surface_area(mesh).to_bits(),
        value1_bits: signed_volume(mesh).to_bits(),
    }
}

fn mesh_checksum(mesh: &Mesh) -> u64 {
    let mut checksum = Fnv1a64::new();
    checksum.add_u64(mesh.vertex_count() as u64);
    checksum.add_u64(mesh.triangle_count() as u64);
    for vertex in mesh.vertices() {
        for component in vertex {
            checksum.add_f32(*component);
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            checksum.add_u32(*index);
        }
    }
    checksum.finish()
}

fn canonical_mesh_checksum(mesh: &Mesh) -> u64 {
    let mut faces = Vec::with_capacity(mesh.triangle_count());
    for triangle in mesh.triangles() {
        let points = triangle.map(|index| {
            mesh.vertices()[index as usize].map(|value| quantize_canonical(f64::from(value)))
        });
        let rotations = [
            [
                points[0][0],
                points[0][1],
                points[0][2],
                points[1][0],
                points[1][1],
                points[1][2],
                points[2][0],
                points[2][1],
                points[2][2],
            ],
            [
                points[1][0],
                points[1][1],
                points[1][2],
                points[2][0],
                points[2][1],
                points[2][2],
                points[0][0],
                points[0][1],
                points[0][2],
            ],
            [
                points[2][0],
                points[2][1],
                points[2][2],
                points[0][0],
                points[0][1],
                points[0][2],
                points[1][0],
                points[1][1],
                points[1][2],
            ],
        ];
        faces.push(*rotations.iter().min().expect("three canonical rotations"));
    }
    faces.sort_unstable();
    let mut checksum = Fnv1a64::new();
    checksum.add_u64(faces.len() as u64);
    for face in faces {
        for coordinate in face {
            checksum.add_i64(coordinate);
        }
    }
    checksum.finish()
}

fn canonical_point_set_checksum(points: &[[f32; 3]]) -> u64 {
    let mut points = points
        .iter()
        .map(|point| point.map(|value| quantize_canonical(f64::from(value))))
        .collect::<Vec<_>>();
    points.sort_unstable();
    points.dedup();
    let mut checksum = Fnv1a64::new();
    checksum.add_u64(points.len() as u64);
    for point in points {
        for coordinate in point {
            checksum.add_i64(coordinate);
        }
    }
    checksum.finish()
}

fn numeric_sample(operation: Operation, outcome: Outcome) -> Option<Vec<f64>> {
    match operation {
        Operation::SurfaceArea | Operation::SignedVolume => {
            Some(vec![f64::from_bits(outcome.value0_bits)])
        }
        Operation::AreaAndVolume => Some(vec![
            f64::from_bits(outcome.value0_bits),
            f64::from_bits(outcome.value1_bits),
        ]),
        _ => None,
    }
}

fn input_aabb_diagonal(mesh: &Mesh) -> AnyResult<f64> {
    let Some(first) = mesh.vertices().first().copied() else {
        return Err("input scale is undefined for an empty mesh".into());
    };
    if first.iter().any(|value| !value.is_finite()) {
        return Err("input scale requires finite vertices".into());
    }
    let mut minimum = first;
    let mut maximum = first;
    for vertex in &mesh.vertices()[1..] {
        if vertex.iter().any(|value| !value.is_finite()) {
            return Err("input scale requires finite vertices".into());
        }
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(vertex[axis]);
            maximum[axis] = maximum[axis].max(vertex[axis]);
        }
    }
    let dx = f64::from(maximum[0]) - f64::from(minimum[0]);
    let dy = f64::from(maximum[1]) - f64::from(minimum[1]);
    let dz = f64::from(maximum[2]) - f64::from(minimum[2]);
    let diagonal = (dx * dx + dy * dy + dz * dz).sqrt();
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return Err("input scale must be finite and positive".into());
    }
    Ok(diagonal)
}

fn scalar_oracles(mesh: &Mesh, operation: Operation) -> Option<Vec<f64>> {
    match operation {
        Operation::SurfaceArea => Some(vec![oracle_surface_area(mesh)]),
        Operation::SignedVolume => Some(vec![oracle_signed_volume(mesh)]),
        Operation::AreaAndVolume => {
            Some(vec![oracle_surface_area(mesh), oracle_signed_volume(mesh)])
        }
        _ => None,
    }
}

fn oracle_surface_area(mesh: &Mesh) -> f64 {
    let mut sum = NeumaierSum::default();
    for &[a, b, c] in mesh.triangles() {
        let pa = mesh.vertices()[a as usize].map(f64::from);
        let pb = mesh.vertices()[b as usize].map(f64::from);
        let pc = mesh.vertices()[c as usize].map(f64::from);
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        sum.add((cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt() * 0.5);
    }
    sum.total()
}

fn oracle_signed_volume(mesh: &Mesh) -> f64 {
    let mut sum = NeumaierSum::default();
    let reference = mesh
        .vertices()
        .first()
        .expect("non-empty benchmark fixture")
        .map(f64::from);
    for &[a, b, c] in mesh.triangles() {
        let mut pa = mesh.vertices()[a as usize].map(f64::from);
        let mut pb = mesh.vertices()[b as usize].map(f64::from);
        let mut pc = mesh.vertices()[c as usize].map(f64::from);
        for axis in 0..3 {
            pa[axis] -= reference[axis];
            pb[axis] -= reference[axis];
            pc[axis] -= reference[axis];
        }
        let cross = [
            pb[1] * pc[2] - pb[2] * pc[1],
            pb[2] * pc[0] - pb[0] * pc[2],
            pb[0] * pc[1] - pb[1] * pc[0],
        ];
        sum.add((pa[0] * cross[0] + pa[1] * cross[1] + pa[2] * cross[2]) / 6.0);
    }
    sum.total()
}

#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    correction: f64,
}

impl NeumaierSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn timed<T>(function: impl FnOnce() -> T) -> (f64, T) {
    let started = Instant::now();
    let output = function();
    (elapsed_ms(started), output)
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000.0
}

fn summarize(samples: &[f64]) -> TimingSummary {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median_ms = percentile(&sorted, 0.50);
    let mut deviations = sorted
        .iter()
        .map(|sample| (sample - median_ms).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    TimingSummary {
        n: sorted.len(),
        median_ms,
        p95_ms: percentile(&sorted, 0.95),
        p99_ms: percentile(&sorted, 0.99),
        mad_ms: percentile(&deviations, 0.50),
        min_ms: sorted[0],
        max_ms: sorted[sorted.len() - 1],
    }
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let rank = (quantile * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank.min(sorted.len()) - 1]
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const CANONICAL_QUANTUM: f64 = 1.0e-6;
const WORKLOAD_MANIFEST_BYTES: &[u8] =
    include_bytes!("../../../../benchmarks/feature-workload-manifest.json");

struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    const fn new() -> Self {
        Self { state: FNV_OFFSET }
    }

    fn add_byte(&mut self, value: u8) {
        self.state ^= u64::from(value);
        self.state = self.state.wrapping_mul(FNV_PRIME);
    }

    fn add_u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.add_byte(byte);
        }
    }

    fn add_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.add_byte(byte);
        }
    }

    fn add_i64(&mut self, value: i64) {
        self.add_u64(value as u64);
    }

    fn add_f32(&mut self, value: f32) {
        self.add_u32(value.to_bits());
    }

    fn add_f64(&mut self, value: f64) {
        self.add_u64(value.to_bits());
    }

    const fn finish(self) -> u64 {
        self.state
    }
}

fn quantize_canonical(value: f64) -> i64 {
    (value / CANONICAL_QUANTUM).round() as i64
}

fn exact_scalar_pair_checksum(first: f64, second: f64) -> u64 {
    let mut checksum = Fnv1a64::new();
    checksum.add_f64(first);
    checksum.add_f64(second);
    checksum.finish()
}

fn canonical_scalar_pair_checksum(first: f64, second: f64) -> u64 {
    let mut checksum = Fnv1a64::new();
    for value in [first, second] {
        if value.is_finite() {
            checksum.add_i64(quantize_canonical(value));
        } else {
            checksum.add_u64(u64::MAX);
        }
    }
    checksum.finish()
}

fn workload_manifest_sha256(path: Option<&Path>) -> AnyResult<String> {
    let manifest = match path {
        Some(path) => fs::read(path)?,
        None => WORKLOAD_MANIFEST_BYTES.to_vec(),
    };
    let mut digest = Sha256::new();
    let mut index = 0;
    while index < manifest.len() {
        if manifest[index] == b'\r' {
            digest.update([b'\n']);
            index += usize::from(manifest.get(index + 1).is_some_and(|byte| *byte == b'\n'));
        } else {
            digest.update([manifest[index]]);
        }
        index += 1;
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::{
        Lane, MeshSubsetValidationOracle, Operation, Scale, face_normals_outcome, load_input_mesh,
        operation_contract, parse_cli_arguments, reference_face_normal, valid_custom_fixture_id,
        validate_outcome,
    };
    use crater::{Mesh, extract_unique_mesh_triangle_mask, primitives};

    fn face_normal_validation_mesh() -> Mesh {
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [0, 3, 1]],
        )
        .unwrap()
    }

    #[test]
    fn face_normal_validation_checks_count_order_direction_and_length() {
        let mesh = face_normal_validation_mesh();
        let correct = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        let outcome = face_normals_outcome(&mesh, &correct);
        assert_eq!(outcome.count0, 2);
        assert_eq!(outcome.count1, 0);
        for operation in [Operation::FaceNormals, Operation::FaceNormalsResident] {
            validate_outcome(operation, outcome).unwrap();
        }
        for wrong in [
            vec![],
            vec![correct[0]],
            vec![correct[0], correct[1], correct[0]],
            vec![correct[1], correct[0]],
            vec![[0.0, 0.0, -1.0], correct[1]],
            vec![[1.0, 0.0, 0.0], correct[1]],
            vec![[0.0, 0.0, 2.0], correct[1]],
            vec![[0.0; 3], correct[1]],
        ] {
            let outcome = face_normals_outcome(&mesh, &wrong);
            assert_ne!(outcome.count1, 0, "accepted {wrong:?}");
            for operation in [Operation::FaceNormals, Operation::FaceNormalsResident] {
                assert!(validate_outcome(operation, outcome).is_err());
            }
        }
    }

    #[test]
    fn face_normal_validation_rejects_nonfinite_components() {
        let mesh = face_normal_validation_mesh();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..3 {
                let mut normals = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
                normals[0][axis] = value;
                assert_eq!(face_normals_outcome(&mesh, &normals).count1, 1);
            }
        }
    }

    #[test]
    fn face_normal_validation_preserves_source_degenerate_slots() {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.000_000_5, 0.0],
            ],
            vec![[0, 1, 2], [0, 0, 2], [0, 1, 3], [0, 4, 2], [0, 1, 5]],
        )
        .unwrap();
        let correct = [[0.0, 0.0, 1.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]];
        assert_eq!(face_normals_outcome(&mesh, &correct).count1, 0);
        for slot in 1..correct.len() {
            let mut wrong = correct;
            wrong[slot] = [0.0, 0.0, 1.0];
            assert_eq!(face_normals_outcome(&mesh, &wrong).count1, 1);
        }
        assert_eq!(face_normals_outcome(&mesh, &correct[..1]).count1, 4);
        let mut wrong = correct;
        wrong[1] = [f32::NAN, 0.0, 0.0];
        assert_eq!(face_normals_outcome(&mesh, &wrong).count1, 1);
    }

    #[test]
    fn face_normal_reference_respects_relative_cutoff_and_source_winding() {
        let mesh = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [1.0, 0.000_002, 0.0]],
            vec![[0, 1, 2], [0, 2, 1]],
        )
        .unwrap();
        let normals = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        assert_eq!(face_normals_outcome(&mesh, &normals).count1, 0);
        assert_eq!(face_normals_outcome(&mesh, &[[0.0; 3]; 2]).count1, 2);
    }

    #[test]
    fn face_normal_reference_conditions_extreme_finite_source_coordinates() {
        for scale in [f32::from_bits(1), 1.0e-30, 1.0e30, f32::MAX] {
            let mesh = Mesh::new(
                vec![[0.0; 3], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap();
            assert_eq!(reference_face_normal(&mesh, [0, 1, 2]), Some([0.0, 0.0, 1.0]));
            assert_eq!(face_normals_outcome(&mesh, &[[0.0, 0.0, 1.0]]).count1, 0);
        }
        let mesh = Mesh::new(
            vec![
                [-f32::MAX, 0.0, 0.0],
                [f32::MAX, 0.0, 0.0],
                [-f32::MAX, f32::MAX, 0.0],
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(face_normals_outcome(&mesh, &[[0.0, 0.0, 1.0]]).count1, 0);
    }

    #[test]
    fn custom_cli_requires_input_and_explicit_safe_fixture_identity() {
        let base = ["--operation", "face_normals", "--scale", "custom"];
        for extra in [
            vec![],
            vec!["--input", "lion.obj"],
            vec!["--custom-fixture-id", "lion-static"],
            vec!["--input", "lion.obj", "--custom-fixture-id", ""],
            vec!["--input", "lion.obj", "--custom-fixture-id", "lion/other"],
        ] {
            assert!(
                parse_cli_arguments(base.iter().copied().chain(extra).map(str::to_owned)).is_err()
            );
        }
        let cli = parse_cli_arguments(
            base.iter()
                .copied()
                .chain(["--input", "lion.obj", "--custom-fixture-id", "lion-static"])
                .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(cli.scale, Scale::Custom);
        assert_eq!(cli.custom_fixture_id.as_deref(), Some("lion-static"));
        assert_eq!(
            cli.case_id("face_normals"),
            "face_normals/custom/lion-static"
        );
    }

    #[test]
    fn standard_cli_rejects_custom_identity_and_preserves_case_names() {
        for scale in ["small", "medium", "huge", "giant"] {
            let base = ["--operation", "face_normals", "--scale", scale];
            let cli = parse_cli_arguments(base.into_iter().map(str::to_owned)).unwrap();
            assert_eq!(cli.case_id("face_normals"), format!("face_normals/{scale}"));
            assert!(cli.custom_fixture_id.is_none());
            for id in ["lion-static", ""] {
                assert!(
                    parse_cli_arguments(
                        base.into_iter()
                            .chain(["--custom-fixture-id", id])
                            .map(str::to_owned)
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn custom_fixture_ids_match_native_slug_limits() {
        for id in ["lion", "0", "lion_static-1", &"a".repeat(64)] {
            assert!(valid_custom_fixture_id(id));
        }
        for id in [
            "",
            "Lion",
            "-lion",
            "_lion",
            "lion.obj",
            "lion other",
            &"a".repeat(65),
        ] {
            assert!(!valid_custom_fixture_id(id));
        }
    }

    #[test]
    fn custom_input_never_falls_back_to_a_procedural_mesh() {
        assert!(Scale::Custom.resolution().is_none());
        assert!(load_input_mesh(Scale::Custom, None).is_err());
        assert_eq!(Scale::Small.resolution(), Some((32, 16)));
        assert_eq!(Scale::Medium.resolution(), Some((160, 96)));
        assert_eq!(Scale::Huge.resolution(), Some((512, 512)));
        assert_eq!(Scale::Giant.resolution(), Some((1_152, 1_152)));
    }

    #[test]
    fn adjacency_lanes_preserve_output_and_residency_contracts() {
        let materialized = Operation::AdjacencyBuildEdgeFaceCsr;
        let resident = Operation::AdjacencyBuildEdgeFaceCsrResident;
        for operation in [materialized, resident] {
            assert_eq!(
                Operation::parse(operation.id()).unwrap().id(),
                operation.id()
            );
            assert!(operation.is_adjacency());
            assert!(!operation.requires_query_sidecar());
            assert_eq!(
                operation.output_hash_algorithm(),
                "fnv1a64-edge-face-incidence-csr-le-v1"
            );
            assert_eq!(
                operation.output_exact_hash_algorithm(),
                "sha256-edge-face-incidence-csr-le-v1"
            );
            assert_eq!(operation.output_order(), "source-edge-then-source-face-id");
        }
        let cpu_contract = operation_contract(materialized);
        assert_eq!(cpu_contract.feature_id, "topology.adjacency");
        assert_eq!(cpu_contract.exactness_class, "topology-exact");
        assert_eq!(
            cpu_contract.equivalence_contract,
            "source-index-undirected-edge-face-incidence-build-v1"
        );
        assert_eq!(materialized.output_residency(), "cpu");
        assert_eq!(materialized.residency_contract(), "cpu-materialized-v1");
        let gpu_contract = operation_contract(resident);
        assert_eq!(
            gpu_contract.canonical_id,
            "adjacency_build_edge_face_csr_resident"
        );
        assert_eq!(gpu_contract.feature_id, "resources.gpu-mesh-assets");
        assert_eq!(gpu_contract.exactness_class, "resource-semantics");
        assert_eq!(
            gpu_contract.equivalence_contract,
            "gpu-resident-source-index-undirected-edge-face-incidence-build-v1"
        );
        assert_eq!(resident.output_residency(), "gpu");
        assert_eq!(
            resident.residency_contract(),
            "gpu-resident-source-edge-face-csr-u32-u64-u32-v1"
        );
        for lane in [Lane::Cpu, Lane::GpuReadback] {
            assert!(materialized.supports_adjacency_lane(lane));
            assert!(!resident.supports_adjacency_lane(lane));
        }
        for lane in [Lane::CpuResident, Lane::GpuResident] {
            assert!(!materialized.supports_adjacency_lane(lane));
            assert!(resident.supports_adjacency_lane(lane));
        }
        assert!(!Operation::FaceNormals.is_adjacency());
    }

    #[test]
    fn promoted_feature_lanes_advertise_their_schema_one_identity() {
        let subdivision = operation_contract(Operation::SubdivisionMidpointRefine2);
        assert!(subdivision.manifested);
        assert_eq!(
            subdivision.equivalence_contract,
            "midpoint-refine2-oriented-face-soup-v1"
        );
        assert_eq!(
            Operation::SubdivisionMidpointRefine2.output_order(),
            "canonical-oriented-face-order"
        );

        let convex_hull = operation_contract(Operation::ConvexHull);
        assert!(convex_hull.manifested);
        assert_eq!(
            convex_hull.equivalence_contract,
            "closed-convex-hull-oriented-face-soup-v1"
        );
        assert_eq!(
            Operation::ConvexHull.output_order(),
            "canonical-point-bit-order"
        );
        assert_eq!(
            Operation::ConvexHull.output_exact_hash_algorithm(),
            "sha256-point-set-exact-f32-v1"
        );

        let mesh_copy = operation_contract(Operation::MeshCopyAffine2Resident);
        assert!(mesh_copy.manifested);
        assert_eq!(mesh_copy.feature_id, "resources.gpu-mesh-assets");
        assert_eq!(Operation::MeshCopyAffine2Resident.output_residency(), "gpu");
        assert_eq!(
            Operation::MeshCopyAffine2Resident.residency_contract(),
            "gpu-resident-preserve-index-mesh-and-provenance-v1"
        );

        let subset = operation_contract(Operation::MeshSubsetCompactMask25Pct);
        assert!(subset.manifested);
        assert_eq!(subset.feature_id, "mesh-ops.subset-reindex-concatenate");
        assert_eq!(subset.exactness_class, "topology-exact");
        assert_eq!(
            subset.equivalence_contract,
            "compact-every-fourth-face-subset-with-bidirectional-maps-v1"
        );
        assert_eq!(
            Operation::parse(Operation::MeshSubsetCompactMask25Pct.id())
                .unwrap()
                .id(),
            Operation::MeshSubsetCompactMask25Pct.id()
        );
        assert_eq!(
            Operation::MeshSubsetCompactMask25Pct.output_exact_hash_algorithm(),
            "sha256-ordered-mesh-subset-digest-v1"
        );

        let midpoint_subdivision = operation_contract(Operation::SubdivisionMidpointResident);
        assert!(midpoint_subdivision.manifested);
        assert_eq!(midpoint_subdivision.feature_id, "resources.gpu-mesh-assets");
        assert_eq!(
            midpoint_subdivision.equivalence_contract,
            "gpu-resident-midpoint-refine2-oriented-face-soup-v1"
        );
        assert_eq!(
            Operation::SubdivisionMidpointResident.output_residency(),
            "gpu"
        );
        assert_eq!(
            Operation::SubdivisionMidpointResident.residency_contract(),
            "gpu-resident-midpoint-subdivision-mesh-and-provenance-v1"
        );
        assert_eq!(
            Operation::SubdivisionMidpointResident.output_exact_hash_algorithm(),
            "sha256-ordered-midpoint-subdivision-digest-v1"
        );
        assert_eq!(
            Operation::SubdivisionMidpointResident.output_order(),
            "source-ordered-mesh-with-vertex-origin-and-triangle-child-provenance"
        );

        let pointcloud = operation_contract(Operation::PointCloudClosestParallel4096Resident);
        assert!(pointcloud.manifested);
        assert_eq!(pointcloud.feature_id, "resources.gpu-mesh-assets");
        assert_eq!(
            pointcloud.equivalence_contract,
            "gpu-resident-prepared-parallel-pointcloud-closest-ordered-4096-v1"
        );
        assert_eq!(
            Operation::PointCloudClosestParallel4096Resident.residency_contract(),
            "gpu-resident-ordered-point-source-distance2-f32-v1"
        );
        assert_eq!(
            Operation::PointCloudClosestParallel4096Resident.output_order(),
            "query-sidecar-order"
        );
    }

    #[test]
    fn mesh_subset_oracle_checks_exact_geometry_and_both_direct_maps() {
        let source = primitives::uv_sphere(1.0, 16, 8).unwrap();
        let mask = (0..source.triangle_count())
            .map(|triangle| triangle % 4 == 0)
            .collect::<Vec<_>>();
        let oracle = MeshSubsetValidationOracle::new(&source, &mask).unwrap();
        let mut subset =
            extract_unique_mesh_triangle_mask(&source, &mask, Default::default()).unwrap();
        oracle.validate(&subset).unwrap();

        let other_mask = (0..source.triangle_count())
            .map(|triangle| triangle % 3 == 0)
            .collect::<Vec<_>>();
        let other =
            extract_unique_mesh_triangle_mask(&source, &other_mask, Default::default()).unwrap();
        subset.maps.vertices = other.maps.vertices;
        assert!(oracle.validate(&subset).is_err());

        let mut subset =
            extract_unique_mesh_triangle_mask(&source, &mask, Default::default()).unwrap();
        let mut vertices = subset.mesh.vertices().to_vec();
        vertices[0][0] = f32::from_bits(vertices[0][0].to_bits() ^ 1);
        subset.mesh = Mesh::new(vertices, subset.mesh.triangles().to_vec()).unwrap();
        assert!(oracle.validate(&subset).is_err());

        let mut subset =
            extract_unique_mesh_triangle_mask(&source, &mask, Default::default()).unwrap();
        let mut vertices = subset.mesh.vertices().to_vec();
        let (vertex, axis) = vertices
            .iter()
            .enumerate()
            .find_map(|(vertex, point)| {
                point
                    .iter()
                    .position(|coordinate| coordinate.to_bits() & 0x7fff_ffff == 0)
                    .map(|axis| (vertex, axis))
            })
            .expect("sphere subset should retain an exact zero component");
        vertices[vertex][axis] = f32::from_bits(vertices[vertex][axis].to_bits() ^ 0x8000_0000);
        subset.mesh = Mesh::new(vertices, subset.mesh.triangles().to_vec()).unwrap();
        assert!(oracle.validate(&subset).is_err());

        let mut subset =
            extract_unique_mesh_triangle_mask(&source, &mask, Default::default()).unwrap();
        let mut triangles = subset.mesh.triangles().to_vec();
        triangles[0].swap(0, 1);
        subset.mesh = Mesh::new(subset.mesh.vertices().to_vec(), triangles).unwrap();
        assert!(oracle.validate(&subset).is_err());
    }
}
