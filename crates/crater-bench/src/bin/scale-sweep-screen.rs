//! Development screen, not certified competitor-matrix evidence.
//!
//! `scale-sweep-screen FEATURE FIXTURE TRANSFORM`: runs one CPU operation
//! on the ICP screens' fixture (FIXTURE = small | medium) at unit scale and
//! on the same fixture with every coordinate transformed, in one process,
//! and compares the two.
//!
//! TRANSFORM is `s<factor>` (decimal scale, e.g. `s1e-3`), `p<exponent>`
//! (scale by 2^exponent, e.g. `p-10`) or `t<multiple>` (translation by
//! that multiple of the fixture's extent along a fixed direction). Every
//! length the caller passes to the operation (radii, distances,
//! tolerances) is scaled with the mesh, as a caller working in those units
//! would.
//!
//! Output, one JSON line: the times of both runs (best of three, runs
//! alternated), the page faults of each first run, the peak working set
//! after each first run, and the comparison of the transformed result
//! mapped back to unit coordinates with the unit result: integer outputs
//! equal, values bit-identical (expected for an exact operation at a
//! power-of-two scale), and the largest relative deviation.
//! `scale-sweep-screen list` prints the feature names. The `gpu-*` features
//! run a GPU lane (they need the GPU lock); each run includes its upload and
//! preparation.
use std::{error::Error, hint::black_box, time::Instant};

use crater::mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, ComponentConnectivity, Engine,
    FillRule, Mat4, Mesh, MeshAdjacency, MeshAttributes, MeshCollider, MeshComponents, MeshQuery,
    Quat, Ray, Vec3, primitives,
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const FEATURES: &[&str] = &[
    "closest", "signed-distance", "raycast", "distance-map", "icp-surface", "icp-plane",
    "similarity-icp", "chamfer", "soft-knn", "offset", "level-set", "smoothing", "deformation",
    "geodesic", "curvature", "sampler", "oriented-bounds", "measure", "neighborhood",
    "pointcloud-knn", "pointcloud-normals", "voxel-downsample", "radius-outliers",
    "statistical-outliers", "proximity", "collision", "simplify", "subdivision", "remesh",
    "cleanup", "slice", "hull", "repair-diagnose", "segmentation", "creases", "boolean-union",
    "ply-roundtrip", "topology", "gpu-closest", "gpu-icp-plane", "gpu-collision", "gpu-curvature",
];

/// What an operation returned, as numbers that transform with the mesh.
#[derive(Default)]
struct Outcome {
    /// Counts, indices and labels: must not change with scale.
    ints: Vec<i64>,
    /// Values with units of length^dimension.
    groups: Vec<(i32, Vec<f64>)>,
    /// Points in the mesh's coordinates.
    positions: Vec<[f64; 3]>,
}

impl Outcome {
    fn int(&mut self, value: usize) {
        self.ints.push(value as i64);
    }
    fn label(&mut self, text: &str) {
        self.ints.push(text.bytes().fold(17_i64, |hash, byte| hash.wrapping_mul(31).wrapping_add(i64::from(byte))));
    }
    fn values(&mut self, dimension: i32, values: impl IntoIterator<Item = f64>) {
        self.groups.push((dimension, values.into_iter().collect()));
    }
    fn points<'a>(&mut self, points: impl IntoIterator<Item = &'a [f32; 3]>) {
        self.positions.extend(points.into_iter().map(|p| p.map(f64::from)));
    }
    fn vec3s(&mut self, points: impl IntoIterator<Item = Vec3>) {
        self.positions.extend(points.into_iter().map(|p| p.to_array().map(f64::from)));
    }
}

/// One coordinate frame's inputs.
struct Input {
    mesh: Mesh,
    /// The mesh moved by 6 degrees and a small translation: a second
    /// surface that intersects the first.
    near: Mesh,
    /// The mesh moved clear of itself along x.
    far: Mesh,
    /// The vertices of `near`.
    points: Vec<Vec3>,
    center: Vec3,
    /// Scale factor of this frame (1 for the unit frame).
    s: f64,
    /// Longest extent of the unit fixture.
    e: f64,
}

struct Transform {
    s: f64,
    t: [f64; 3],
}

fn ellipsoid(segments: u32, rings: u32) -> Result<Mesh> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh.vertices().iter().map(|&p| (Vec3::from(p) * axes).to_array()).collect();
    let normals = vertices.iter().map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array()).collect();
    Ok(Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes { normals: Some(normals), ..MeshAttributes::default() },
        None,
    )?)
}

fn input(unit: &Mesh, transform: &Transform) -> Result<Input> {
    let bounds = unit.bounds();
    let e = f64::from(bounds.extent().max_element());
    let place = |p: [f64; 3]| -> [f32; 3] { std::array::from_fn(|axis| (p[axis] * transform.s + transform.t[axis]) as f32) };
    let build = |positions: Vec<[f64; 3]>| -> Result<Mesh> {
        Ok(Mesh::new_with_attributes(
            positions.into_iter().map(place).collect(),
            unit.triangles().to_vec(),
            MeshAttributes { normals: unit.attributes().normals.clone(), ..MeshAttributes::default() },
            None,
        )?)
    };
    let own: Vec<[f64; 3]> = unit.vertices().iter().map(|p| p.map(f64::from)).collect();
    let moved = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    // The moved copies are rounded to f32 in the unit frame first, so a
    // power-of-two scale maps them exactly.
    let near: Vec<[f64; 3]> = unit
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)).to_array().map(f64::from))
        .collect();
    let far: Vec<[f64; 3]> = unit
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) + Vec3::new(1.25 * e as f32, 0.0, 0.0)).to_array().map(f64::from))
        .collect();
    let mesh = build(own)?;
    let points = near.iter().map(|&p| Vec3::from(place(p))).collect();
    let center = mesh.bounds().center();
    Ok(Input { mesh, near: build(near)?, far: build(far)?, points, center, s: transform.s, e })
}

fn run_feature(feature: &str, input: &Input) -> Result<Outcome> {
    let Input { mesh, near, far, points, center, s, e } = input;
    let (s, e) = (*s, *e);
    // A length given as a fraction of the fixture's extent, in this frame.
    let len = |fraction: f64| fraction * e * s;
    let rigid = || crater::registration::RigidIcpOptions {
        robust_kernel: crater::registration::RobustKernel::Huber { delta: 0.05 * s },
        translation_tolerance: 1.0e-5 * s,
        root_mean_square_tolerance: 1.0e-7 * s,
        ..Default::default()
    };
    let sample = |count: usize| points.iter().step_by((points.len() / count).max(1)).copied().collect::<Vec<_>>();
    let mut out = Outcome::default();
    match feature {
        "closest" => {
            let query = MeshQuery::new(mesh);
            let closest = query.closest_points(points);
            out.vec3s(closest.iter().map(|c| c.position));
            out.values(2, closest.iter().map(|c| f64::from(c.distance_squared)));
            out.ints.extend(closest.iter().map(|c| i64::from(c.triangle)));
        }
        "signed-distance" => {
            let query = MeshQuery::new(mesh);
            out.values(1, query.signed_distances(points, FillRule::EvenOdd).into_iter().map(f64::from));
        }
        "raycast" => {
            let query = MeshQuery::new(mesh);
            let mut distances = Vec::new();
            for point in sample(2_048) {
                // From outside the surface toward its centre.
                let origin = *center + (point - *center) * 2.0;
                let hit = query.raycast(Ray::new(origin, *center - origin)?);
                out.ints.push(hit.map_or(-1, |hit| i64::from(hit.triangle)));
                distances.push(hit.map_or(-1.0, |hit| f64::from(hit.distance)));
            }
            out.values(1, distances);
        }
        "distance-map" => {
            use crater::distance_map::{DistanceMapDomain, DistanceMapRequest, DistanceMapSign, PreparedDistanceMesh};
            let map = PreparedDistanceMesh::new(mesh)?.distance_map(DistanceMapRequest {
                domain: DistanceMapDomain::MeshBounds { padding: len(0.1) },
                dimensions: [24; 3],
                sign: DistanceMapSign::EvenOdd,
                ..Default::default()
            })?;
            out.values(1, map.values.iter().map(|&value| f64::from(value)));
        }
        "icp-surface" => {
            use crater::registration::{PreparedRegistrationSurface, register_points_to_prepared_surface};
            let surface = PreparedRegistrationSurface::new(mesh)?;
            let result = register_points_to_prepared_surface(points, &surface, rigid())?;
            out.vec3s(sample(256).into_iter().map(|p| result.transform.transform_point3(p)));
            out.int(result.report.iterations.len());
            out.label(&format!("{:?}", result.report.termination));
            out.values(1, [result.report.final_root_mean_square_error]);
        }
        "icp-plane" => {
            use crater::registration::{PointToPlaneIcpOptions, register_points_point_to_plane};
            let result = register_points_point_to_plane(
                points,
                mesh,
                PointToPlaneIcpOptions { rigid: rigid(), ..Default::default() },
            )?;
            out.vec3s(sample(256).into_iter().map(|p| result.transform.transform_point3(p)));
            out.int(result.iterations.len());
            out.label(&format!("{:?}", result.termination));
            out.values(1, [result.final_root_mean_square_plane_error]);
        }
        "similarity-icp" => {
            use crater::registration::{PreparedRegistrationSurface, RobustKernel};
            use crater::similarity_registration::{SimilarityIcpOptions, register_points_similarity_to_prepared_surface};
            let surface = PreparedRegistrationSurface::new(mesh)?;
            let result = register_points_similarity_to_prepared_surface(
                points,
                &surface,
                SimilarityIcpOptions {
                    robust_kernel: RobustKernel::Huber { delta: 0.05 * s },
                    translation_tolerance: 1.0e-5 * s,
                    root_mean_square_tolerance: 1.0e-7 * s,
                    ..Default::default()
                },
            )?;
            out.vec3s(sample(256).into_iter().map(|p| result.transform.transform_point3(p)));
            out.int(result.report.iterations.len());
            out.label(&format!("{:?}", result.report.termination));
            out.values(0, [result.report.final_scale]);
            out.values(1, [result.report.final_root_mean_square_error]);
        }
        "chamfer" => {
            use crater::registration::{TrimmedChamferOptions, trimmed_point_cloud_chamfer};
            let target: Vec<Vec3> = mesh.vertices().iter().map(|&p| Vec3::from(p)).collect();
            let report = trimmed_point_cloud_chamfer(points, &target, TrimmedChamferOptions::default())?;
            out.values(1, [report.symmetric_root_mean_square_distance]);
            out.values(2, [report.symmetric_mean_squared_distance]);
        }
        "soft-knn" => {
            use crater::registration::{SoftKnnIcpOptions, register_points_soft_knn};
            let target: Vec<Vec3> = mesh.vertices().iter().map(|&p| Vec3::from(p)).collect();
            let result = register_points_soft_knn(
                &sample(1_024),
                &target,
                SoftKnnIcpOptions { gaussian_sigma: 0.05 * s, rigid: rigid(), ..Default::default() },
            )?;
            out.vec3s(sample(256).into_iter().map(|p| result.transform.transform_point3(p)));
            out.int(result.report.iterations.len());
            out.label(&format!("{:?}", result.report.termination));
        }
        "offset" => {
            use crater::offset::{MeshOffsetOptions, OffsetOperation, PreparedMeshOffset};
            let result = PreparedMeshOffset::new(mesh, MeshOffsetOptions::default())?
                .apply(OffsetOperation::Surface { distance: len(0.01) })?;
            out.points(result.mesh.vertices());
            out.int(result.report.moved_vertices);
        }
        "level-set" => {
            use crater::level_set::{LevelSetGrid, LevelSetOptions, mesh_level_set};
            let query = MeshQuery::new(mesh);
            let grid = LevelSetGrid::from_uniform_spacing(mesh.bounds().expanded(len(0.1) as f32), len(0.05))?;
            let result = mesh_level_set(grid, LevelSetOptions::default(), |p: [f64; 3]| {
                f64::from(query.signed_distance(Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32), FillRule::EvenOdd))
            })?;
            out.int(result.mesh.vertex_count());
            out.int(result.mesh.triangle_count());
            out.points(result.mesh.vertices());
        }
        "smoothing" => {
            use crater::{MeshSmoothingOptions, PreparedMeshSmoothing};
            let positions = PreparedMeshSmoothing::new(mesh)
                .smooth_positions(MeshSmoothingOptions { iterations: 5, ..Default::default() })?;
            out.points(positions.iter());
        }
        "deformation" => {
            use crater::deformation::{DeformationConstraints, DeformationHandle, MeshDeformationOptions, PreparedMeshDeformation};
            let vertices = mesh.vertices();
            let (first, second) = (vertices[0], vertices[vertices.len() / 2]);
            let handles = [
                DeformationHandle { vertex: 0, target: [first[0], first[1], first[2] + len(0.1) as f32] },
                DeformationHandle { vertex: (vertices.len() / 2) as u32, target: second },
            ];
            let result = PreparedMeshDeformation::new(mesh, MeshDeformationOptions::default())?
                .deform(DeformationConstraints { handles: &handles, free_vertices: None })?;
            out.points(result.mesh.vertices());
            out.int(result.report.completed_iterations as usize);
            out.int(usize::from(result.report.converged));
        }
        "geodesic" => {
            use crater::geodesic::{GeodesicOptions, SurfaceGeodesic};
            let field = SurfaceGeodesic::new(mesh, GeodesicOptions::default())?.distances(&[0u32])?;
            out.values(1, field.vertex_distances().iter().copied());
        }
        "curvature" => {
            use crater::curvature::{CurvatureOptions, analyze_curvature};
            let curvature = analyze_curvature(mesh, CurvatureOptions::default())?;
            out.values(-2, curvature.vertices.iter().map(|v| v.gaussian_curvature.unwrap_or(f64::NAN)));
            out.values(-1, curvature.vertices.iter().map(|v| v.signed_mean_curvature.unwrap_or(f64::NAN)));
            out.values(2, curvature.vertices.iter().map(|v| v.dual_area));
            for vertex in &curvature.vertices {
                out.label(&format!("{:?}", vertex.feature));
            }
        }
        "sampler" => {
            use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplingOptions};
            let set = PreparedSurfaceSampler::new(mesh, Default::default())?
                .sample(SurfaceSamplingOptions { count: 1_000, seed: 42, minimum_distance: None, ..Default::default() })?;
            out.points(set.samples.iter().map(|sample| &sample.position));
            out.ints.extend(set.samples.iter().map(|sample| i64::from(sample.provenance.triangle)));
        }
        "oriented-bounds" => {
            use crater::oriented_bounds::{BoundsMethod, PreparedOrientedBounds};
            let bounds = PreparedOrientedBounds::from_mesh(mesh)?.bounds(BoundsMethod::PrincipalAxes)?;
            out.positions.push(bounds.center);
            out.values(1, bounds.half_extents);
            out.values(3, [bounds.volume]);
            out.values(0, bounds.axes.iter().flatten().copied());
        }
        "measure" => {
            let measured = crater::measure_mesh(mesh);
            out.values(2, [measured.surface_area, crater::surface_area(mesh)]);
            out.values(3, [measured.volume.signed_volume, crater::signed_volume(mesh)]);
            out.positions.extend(measured.volume.centroid);
            out.positions.push(measured.points.centroid);
            out.values(1, [measured.edges.minimum, measured.edges.maximum, measured.edges.mean]);
        }
        "neighborhood" => {
            use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
            let index = VertexNeighborhoodIndex::new(mesh, NeighborhoodLimits::default())?;
            let found = index.all_euclidean_neighborhoods(len(0.05), NeighborhoodOptions::default(), NeighborhoodLimits::default())?;
            out.int(found.entry_count());
            let mut distances = Vec::new();
            for vertex in 0..mesh.vertex_count().min(256) as u32 {
                out.ints.extend(found.neighbor_vertices(vertex).unwrap_or(&[]).iter().map(|&v| i64::from(v)));
                distances.extend(found.distances(vertex).unwrap_or(&[]).iter().copied());
            }
            out.values(1, distances);
        }
        "pointcloud-knn" => {
            use crater::pointcloud::PointCloud;
            let cloud = PointCloud::new(points.clone())?;
            let mut distances = Vec::new();
            for query in mesh.vertices().iter().step_by((mesh.vertex_count() / 512).max(1)) {
                for neighbor in cloud.knn(Vec3::from(*query), 8)? {
                    out.ints.push(i64::from(neighbor.index));
                    distances.push(neighbor.distance_squared);
                }
            }
            out.values(2, distances);
        }
        "pointcloud-normals" => {
            use crater::pointcloud::{NormalEstimationOptions, PointCloud};
            let normals = PointCloud::new(points.clone())?.estimate_normals(NormalEstimationOptions::default())?;
            out.int(normals.valid_count);
            out.values(0, normals.samples.iter().flat_map(|sample| sample.normal.to_array().map(f64::from)));
            out.values(1, normals.samples.iter().map(|sample| sample.rms_plane_distance));
        }
        "voxel-downsample" => {
            use crater::pointcloud_filters::{VoxelDownsampleOptions, voxel_downsample};
            let result = voxel_downsample(points, VoxelDownsampleOptions::new(len(0.05)))?;
            out.int(result.output_count());
            out.vec3s(result.points.iter().copied());
        }
        "radius-outliers" => {
            use crater::pointcloud::PointCloud;
            use crater::pointcloud_filters::{RadiusOutlierOptions, classify_radius_outliers};
            let cloud = PointCloud::new(points.clone())?;
            let result = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(len(0.05), 4))?;
            out.ints.extend(result.neighbor_counts.iter().map(|&count| i64::from(count)));
        }
        "statistical-outliers" => {
            use crater::pointcloud::PointCloud;
            use crater::pointcloud_filters::{StatisticalOutlierOptions, classify_statistical_outliers};
            let cloud = PointCloud::new(points.clone())?;
            let result = classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(16, 2.0))?;
            out.values(1, [result.global_mean, result.population_standard_deviation, result.threshold]);
            out.ints.extend(result.outlier_indices.iter().map(|&index| i64::from(index)));
        }
        "proximity" => {
            use crater::proximity::{PreparedProximityMesh, ProximityOptions};
            let (a, b) = (PreparedProximityMesh::new(mesh)?, PreparedProximityMesh::new(far)?);
            let result = a.identity().minimum_distance(b.identity(), ProximityOptions::default())?;
            out.values(1, [result.distance]);
            out.positions.push(result.witness_a.position);
            out.positions.push(result.witness_b.position);
        }
        "collision" => {
            let (a, b) = (MeshCollider::new(mesh), MeshCollider::new(near));
            let pairs = a.identity().colliding_pairs(b.identity(), Default::default());
            out.int(pairs.len());
            let separated = a.identity().colliding_pairs(MeshCollider::new(far).identity(), Default::default());
            out.int(separated.len());
        }
        "simplify" => {
            let result = crater::simplify_mesh(mesh, crater::MeshSimplifyOptions::triangle_ratio(0.5))?;
            out.int(result.mesh.triangle_count());
            out.points(result.mesh.vertices());
            out.ints.extend(result.mesh.triangles().iter().flatten().map(|&index| i64::from(index)));
        }
        "subdivision" => {
            use crater::{MeshSubdivisionOptions, SubdivisionScheme, subdivide_mesh};
            let result = subdivide_mesh(mesh, MeshSubdivisionOptions { scheme: SubdivisionScheme::Loop, ..Default::default() })?;
            out.points(result.mesh.vertices());
        }
        "remesh" => {
            use crater::{IsotropicRemeshOptions, isotropic_remesh};
            let result = isotropic_remesh(
                mesh,
                IsotropicRemeshOptions { target_edge_length: len(0.06) as f32, ..Default::default() },
            )?;
            out.int(result.mesh.vertex_count());
            out.int(result.mesh.triangle_count());
            out.points(result.mesh.vertices());
        }
        "cleanup" => {
            use crater::{DegenerateFacePolicy, MeshCleanupOptions, VertexWeld, cleanup_mesh};
            let result = cleanup_mesh(
                mesh,
                MeshCleanupOptions {
                    weld: VertexWeld::Epsilon { distance: len(0.02) as f32 },
                    degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                    ..Default::default()
                },
            )?;
            out.int(result.mesh.vertex_count());
            out.int(result.mesh.triangle_count());
            out.points(result.mesh.vertices());
        }
        "slice" => {
            use crater::{SliceOptions, SlicePlane, slice_plane};
            let slice = slice_plane(mesh, SlicePlane::from_vec3(*center, Vec3::Z)?, SliceOptions::default())?;
            out.int(slice.segments.len());
            out.int(slice.polylines.len());
            out.positions.extend(slice.points.iter().map(|point| point.position));
        }
        "hull" => {
            use crater::convex::{ConvexHullOptions, convex_hull_3d};
            let hull = convex_hull_3d(near.vertices(), ConvexHullOptions::default())?;
            out.int(hull.facets.len());
            out.points(hull.vertices());
        }
        "repair-diagnose" => {
            use crater::repair::{RepairResourceLimits, SelfIntersectionPolicy, diagnose_mesh_repair};
            let diagnosis = diagnose_mesh_repair(mesh, SelfIntersectionPolicy::Diagnose, RepairResourceLimits::default())?;
            out.int(diagnosis.exact_degenerate_triangles);
            out.int(diagnosis.self_intersections.contacts.len());
            out.values(2, [diagnosis.geometry.surface_area, diagnosis.geometry.minimum_triangle_area]);
        }
        "segmentation" => {
            use crater::segmentation::{FaceSegmentationSignals, SegmentationOptions, segment_mesh};
            let segmentation = segment_mesh(mesh, FaceSegmentationSignals::default(), SegmentationOptions::default())?;
            out.int(segmentation.regions.len());
            out.int(segmentation.diagnostics.geometric_feature_edges);
        }
        "creases" => {
            let creases = crater::features::extract_crease_edges(mesh, 12f64.to_radians())?;
            out.int(creases.len());
            out.ints.extend(creases.iter().flatten().map(|&vertex| i64::from(vertex)));
        }
        "boolean-union" => {
            let result = Engine::builder().build().boolean(
                mesh,
                near,
                BooleanRequest {
                    algorithm: BooleanAlgorithm::Surface,
                    operation: BooleanOperation::Union,
                    backend: Backend::Cpu,
                    ..Default::default()
                },
            )?;
            out.int(result.mesh.vertex_count());
            out.int(result.mesh.triangle_count());
            out.points(result.mesh.vertices());
        }
        "ply-roundtrip" => {
            let format = MeshFileFormat::PlyAscii;
            let bytes = export_mesh(mesh, format, MeshExportOptions::default())?.bytes;
            let imported = import_mesh(&bytes, Some(format), MeshImportOptions::default())?;
            out.int(imported.mesh.triangle_count());
            out.points(imported.mesh.vertices());
        }
        "topology" => {
            let components = MeshComponents::analyze(mesh, ComponentConnectivity::Edge);
            let adjacency = MeshAdjacency::build(mesh)?;
            let topology = mesh.topology_report();
            out.int(components.component_count());
            out.int(adjacency.edge_count());
            out.int(topology.degenerate_triangles);
            out.int(topology.boundary_edges);
            out.int(topology.non_manifold_edges);
            out.values(3, [topology.signed_volume]);
        }
        "gpu-closest" => {
            let query = gpu_device()?.prepare_mesh_query(mesh)?;
            let mut closest = query.prepare_closest_points(points)?;
            let projections = pollster::block_on(closest.project_resident()?.download())?;
            out.vec3s(projections.iter().map(|p| p.position));
            out.values(2, projections.iter().map(|p| f64::from(p.distance_squared)));
        }
        "gpu-curvature" => {
            use crater::curvature::CurvatureOptions;
            let mut prepared = gpu_device()?.prepare_curvature(mesh, CurvatureOptions::default())?;
            let curvature = pollster::block_on(prepared.analyze_resident()?.download())?;
            out.values(-2, curvature.vertices.iter().map(|v| v.gaussian_curvature.unwrap_or(f64::NAN)));
            out.values(-1, curvature.vertices.iter().map(|v| v.signed_mean_curvature.unwrap_or(f64::NAN)));
            out.values(2, curvature.vertices.iter().map(|v| v.dual_area));
            out.ints.extend(curvature.vertices.iter().map(|v| i64::from(v.gaussian_curvature.is_some())));
        }
        "gpu-icp-plane" => {
            use crater::registration::PointToPlaneIcpOptions;
            let query = gpu_device()?.prepare_mesh_query(mesh)?;
            let mut icp = query.prepare_point_to_plane_icp(
                mesh.attributes().normals.as_deref(),
                points,
                PointToPlaneIcpOptions { rigid: rigid(), ..Default::default() },
            )?;
            let result = pollster::block_on(icp.run())?;
            out.vec3s(sample(256).into_iter().map(|p| result.transform.transform_point3(p)));
            out.int(result.iterations.len());
            out.label(&format!("{:?}", result.termination));
            out.values(1, [result.final_root_mean_square_plane_error]);
        }
        "gpu-collision" => {
            let (a, b, c) = (MeshCollider::new(mesh), MeshCollider::new(near), MeshCollider::new(far));
            let device = gpu_device()?;
            let mut prepared = device.prepare_collision(&a, &b)?;
            let pairs = pollster::block_on(prepared.colliding_pairs(a.identity(), b.identity(), Default::default()))?;
            out.int(pairs.len());
            let mut prepared = device.prepare_collision(&a, &c)?;
            let separated = pollster::block_on(prepared.colliding_pairs(a.identity(), c.identity(), Default::default()))?;
            out.int(separated.len());
        }
        _ => return Err(format!("unknown feature; one of: {}", FEATURES.join(" ")).into()),
    }
    Ok(out)
}

static GPU_DEVICE: std::sync::OnceLock<crater::gpu_asset::GpuMeshDevice> = std::sync::OnceLock::new();

/// The GPU lanes' device, requested once per process before any timed run.
fn gpu_device() -> Result<&'static crater::gpu_asset::GpuMeshDevice> {
    if let Some(device) = GPU_DEVICE.get() {
        return Ok(device);
    }
    let device = pollster::block_on(crater::gpu_asset::GpuMeshDevice::request())?;
    Ok(GPU_DEVICE.get_or_init(|| device))
}

/// The process's page-fault count and peak working set so far.
#[cfg(windows)]
fn memory_counters() -> Option<(u64, u64)> {
    #[repr(C)]
    struct Counters {
        size: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
    }
    let mut counters = std::mem::MaybeUninit::<Counters>::zeroed();
    // SAFETY: the pointer and size describe one writable `Counters`, which
    // the call fills when it returns nonzero; the handle is the pseudo
    // handle of this process.
    unsafe {
        let filled = K32GetProcessMemoryInfo(GetCurrentProcess(), counters.as_mut_ptr(), size_of::<Counters>() as u32);
        (filled != 0).then(|| {
            let counters = counters.assume_init();
            (u64::from(counters.page_fault_count), counters.peak_working_set_size as u64)
        })
    }
}

#[cfg(not(windows))]
fn memory_counters() -> Option<(u64, u64)> {
    None
}

fn compare(unit: &Outcome, scaled: &Outcome, transform: &Transform, extent: f64) -> Value {
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) || a == b;
    let mut bit_identical = unit.groups.len() == scaled.groups.len() && unit.positions.len() == scaled.positions.len();
    let mut shape_equal = bit_identical;
    let mut worst = 0.0_f64;
    let mut nonfinite_mismatch = 0_usize;
    for ((dimension, expected), (_, actual)) in unit.groups.iter().zip(&scaled.groups) {
        if expected.len() != actual.len() {
            shape_equal = false;
            bit_identical = false;
            continue;
        }
        let factor = transform.s.powi(*dimension);
        // Zeros and noise are judged against the group's own magnitude.
        let magnitude = expected.iter().filter(|v| v.is_finite()).fold(0.0_f64, |m, v| m.max(v.abs()));
        for (&e, &a) in expected.iter().zip(actual) {
            let a = a / factor;
            if !same(e, a) {
                bit_identical = false;
            }
            if e.is_finite() && a.is_finite() {
                if magnitude > 0.0 {
                    worst = worst.max((e - a).abs() / magnitude);
                }
            } else if !same(e, a) {
                nonfinite_mismatch += 1;
            }
        }
    }
    let mut worst_position = 0.0_f64;
    if unit.positions.len() == scaled.positions.len() {
        for (e, a) in unit.positions.iter().zip(&scaled.positions) {
            for axis in 0..3 {
                let a = (a[axis] - transform.t[axis]) / transform.s;
                if !same(e[axis], a) {
                    bit_identical = false;
                }
                if e[axis].is_finite() && a.is_finite() {
                    worst_position = worst_position.max((e[axis] - a).abs() / extent);
                } else if !same(e[axis], a) {
                    nonfinite_mismatch += 1;
                }
            }
        }
    }
    let differing_ints = if unit.ints.len() == scaled.ints.len() {
        unit.ints.iter().zip(&scaled.ints).filter(|(a, b)| a != b).count()
    } else {
        usize::MAX
    };
    json!({
        "shape_equal": shape_equal, "bit_identical": bit_identical && differing_ints == 0,
        "ints": unit.ints.len(), "ints_scaled": scaled.ints.len(),
        "differing_ints": if differing_ints == usize::MAX { Value::from("length differs") } else { Value::from(differing_ints) },
        "values": unit.groups.iter().map(|group| group.1.len()).sum::<usize>(),
        "positions": unit.positions.len(), "positions_scaled": scaled.positions.len(),
        "max_relative_value_error": worst, "max_position_error_over_extent": worst_position,
        "nonfinite_mismatches": nonfinite_mismatch,
    })
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.as_slice() == ["list"] {
        println!("{}", FEATURES.join(" "));
        return Ok(());
    }
    let [feature, fixture, spec] = args.as_slice() else {
        return Err("usage: scale-sweep-screen FEATURE small|medium s<factor>|p<exponent>|t<multiple> | list".into());
    };
    let (segments, rings) = match fixture.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        _ => return Err("fixture must be small|medium".into()),
    };
    rayon::ThreadPoolBuilder::new().num_threads(16).build_global()?;
    let unit_mesh = ellipsoid(segments, rings)?;
    let extent = f64::from(unit_mesh.bounds().extent().max_element());
    let transform = match spec.split_at(1) {
        ("s", factor) => Transform { s: factor.parse()?, t: [0.0; 3] },
        ("p", exponent) => Transform { s: 2f64.powi(exponent.parse()?), t: [0.0; 3] },
        ("t", multiple) => {
            let distance = multiple.parse::<f64>()? * extent;
            Transform { s: 1.0, t: [0.6 * distance, -0.48 * distance, 0.64 * distance] }
        }
        _ => return Err("transform must be s<factor>, p<exponent> or t<multiple>".into()),
    };
    let unit = input(&unit_mesh, &Transform { s: 1.0, t: [0.0; 3] })?;
    let scaled = input(&unit_mesh, &transform)?;
    if feature.starts_with("gpu-") {
        // The adapter request is not part of either timed run.
        gpu_device()?;
    }

    let timed = |input: &Input| -> (f64, std::result::Result<Outcome, String>) {
        let start = Instant::now();
        let outcome = run_feature(feature, input).map_err(|error| error.to_string());
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&outcome);
        (elapsed, outcome)
    };
    let before = memory_counters();
    let (mut unit_ms, unit_outcome) = timed(&unit);
    let after_unit = memory_counters();
    let (mut scaled_ms, scaled_outcome) = timed(&scaled);
    let after_scaled = memory_counters();
    // Two more of each, alternated; the best time of each side is reported.
    // Skipped when a run is slow, so one process stays short.
    if unit_ms.max(scaled_ms) < 5_000.0 {
        for _ in 0..2 {
            unit_ms = unit_ms.min(timed(&unit).0);
            scaled_ms = scaled_ms.min(timed(&scaled).0);
        }
    }
    let faults = |from: Option<(u64, u64)>, to: Option<(u64, u64)>| Some((to?.0 + (1 << 32) - from?.0) % (1 << 32));
    // SHA-256 of the unit-frame outcome (counts, value bits, position bits):
    // the receipt for "unit-scale output unchanged" across builds.
    let unit_sha256 = unit_outcome.as_ref().ok().map(|outcome| {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for value in &outcome.ints {
            hash.update(value.to_le_bytes());
        }
        for (dimension, values) in &outcome.groups {
            hash.update(dimension.to_le_bytes());
            for value in values {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        for position in &outcome.positions {
            for value in position {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>()
    });
    let comparison = match (&unit_outcome, &scaled_outcome) {
        (Ok(unit), Ok(scaled)) => compare(unit, scaled, &transform, extent),
        _ => Value::Null,
    };
    println!(
        "{}",
        serde_json::to_string(&json!({
            "kind": "development-screen-not-certified", "op": "scale-sweep",
            "feature": feature, "fixture": fixture, "transform": spec,
            "scale": transform.s, "translation": transform.t,
            "triangles": unit_mesh.triangle_count(), "extent": extent,
            "unit_ms": unit_ms, "scaled_ms": scaled_ms, "time_ratio": scaled_ms / unit_ms,
            "unit_page_faults": faults(before, after_unit), "scaled_page_faults": faults(after_unit, after_scaled),
            "peak_working_set_after_unit": after_unit.map(|counters| counters.1),
            "peak_working_set_after_scaled": after_scaled.map(|counters| counters.1),
            "unit_error": unit_outcome.as_ref().err(), "scaled_error": scaled_outcome.as_ref().err(),
            "unit_sha256": unit_sha256,
            "comparison": comparison,
        }))?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
