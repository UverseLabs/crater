// Docs prose and API sketches. Numbers never appear here: lane tables,
// recommendations and comparisons come from crater.json (see UPDATING.md).
// API names are checked against the library source (crates/*/src); GPU items
// need the crate's `gpu` feature. Samples name the crate `crater`: visitors
// never see the workspace's internal crate name. Every `code` and `cpuCode`
// sample is compiled by `npm run check:samples` (see UPDATING.md).

export interface ModeNote {
  /** What this mode is best at for this operation. */
  best: string;
  code: string;
}

export interface DocPage {
  id: string;
  title: string;
  group: 'Start' | 'Operations';
  /** Feature id in crater.json, when the page has benchmark numbers. */
  data?: string;
  /** Primary CPU measurements for an operation without a lane benchmark. Defaults to the page id. */
  measurement?: string;
  plate?: string;
  /** Interactive preview toggles shown under the plate. */
  states?: { label: string; state: 'oriented' | 'explode'; value: number }[];
  /** Live demo id in src/live/registry.ts. */
  live?: string;
  lede: string;
  body: string[];
  /** One note per mode; an operation without a resident result omits it. */
  modes?: { cpu: ModeNote; emit: ModeNote; resident?: ModeNote };
  /** The call of an operation that runs on the CPU only (no `modes`). */
  cpuCode?: string;
  notes?: string[];
  /** Replaces the generic GPU agreement line where it does not fit. */
  agreement?: string;
  /** Styles `agreement` as a same-answer line. */
  agreementSame?: boolean;
}

import { creditsPage } from './credits';

const device = `let device = GpuMeshDevice::request().await?;
let asset = device.prepare_mesh(&mesh)?;`;

export const pages: DocPage[] = [
  {
    id: 'overview',
    title: 'Overview',
    group: 'Start',
    plate: 'remesh',
    live: 'remesh',
    lede:
      'Crater is a Rust library for mesh processing. Choose per call among the CPU and GPU modes supported by each operation. Where a page says “same answer, any mode”, every available complete-result mode matches the CPU bit for bit.',
    body: [
      'GPU paths sit behind the `gpu` feature. Crater runs on Windows, macOS, Linux, iOS and Android through Vulkan, Metal and Direct3D 12, and in the browser through WebGPU and WebAssembly. It needs no CUDA and no vendor SDK: one code path on Nvidia, AMD, Intel and Apple GPUs.',
      'A GPU session starts with a device and a prepared mesh. Preparation uploads positions and topology for reuse.',
      'The pages on the left cover each operation: what it computes, its available calls and output scope, measured medians for four mesh sizes, and the recommended mode for each size.',
      'Where available, choose a model or switch on its original texture in the preview.',
    ],
    modes: {
      cpu: { best: 'Small meshes, tools without a GPU, and the reference result.', code: `use crater::Mesh;\n\nlet mesh = Mesh::new(vertices, triangles)?; // Vec<[f32; 3]>, Vec<[u32; 3]>` },
      emit: { best: 'Large meshes whose result feeds CPU code next.', code: `use crater::gpu_asset::GpuMeshDevice;\n\n${device}` },
      resident: { best: 'Previews, editors and viewers whose operation offers drawable resident output.', code: `// Supported complete outputs stay in GPU buffers:\n// regions_buffer(), distances_buffer(), vertex_buffer() …` },
    },
  },
  {
    id: 'modes',
    title: 'Choosing a mode',
    group: 'Start',
    plate: 'segmentation',
    live: 'segmentation',
    lede: 'Choose a mode by where you need the result.',
    body: [
      '**CPU** returns a result in host memory and works without a GPU.',
      '**GPU → CPU** downloads the result for export, simulation or another host operation.',
      '**GPU** keeps the same result on the device for drawing or further computation.',
    ],
  },
  {
    id: 'exactness',
    title: 'Exactness',
    group: 'Start',
    plate: 'csg',
    live: 'boolean',
    lede: 'Output guarantees depend on the operation and mode.',
    body: [
      '**Same answer, any mode.** This label means the supported output fields match the CPU result bit for bit. Each GPU call has its own input limits.',
      '**Containment and sign.** Inside and outside (`MeshQuery::contains`, `classify`) and the `EvenOdd` and `NonZero` signs of signed distances and distance maps are exact: a ray along +X from the point perturbed symbolically by (ε, ε², ε³), with each crossing decided by Shewchuk’s adaptive orient2d and orient3d. The GPU screens each crossing in f32 with a certified error bound, and queries it cannot certify go to the host’s exact predicates, so the GPU returns the CPU’s exact sign bit for bit. The `OrientedSheet` sign is not exact yet.',
      '**Point filters and bounds.** Both GPU modes match the CPU’s classification of outliers and choice of oriented box.',
      '**Crease edges.** The GPU returns exactly the CPU’s crease list: a certified f32 screen decides most edges, then the CPU’s normals and dot product are recomputed bit for bit in software f64, and the CPU’s own `acos` decides only the dot products within about 4e-12 of the threshold.',
      '**Area and volume.** Both GPU modes use `gpu_measure::reference_measurement` arithmetic. Subnormal values can round differently.',
      '**Within tolerance.** Distance values (distance fields, closest-point and signed-distance queries) and ray queries compute in f32 on the GPU. Their results agree with the CPU within the tolerance each page states, not bit for bit.',
      '**Booleans.** The surface Boolean decides which triangles touch, where a cut runs and which side a fragment lies on with exact predicates on the input f32 coordinates. It rounds each constructed point to f32 once. The triangles drawn on the GPU have the same winding and coordinate bits as the CPU result. Closed, non-self-intersecting operands give a closed, consistently oriented, edge-manifold result on success. The Booleans page describes the checks on finite sheet extent and retained vertex fields.',
      '**Offset check.** The offset’s embedding check is exact: Shewchuk’s adaptive predicates and no tolerance, the same report on CPU and GPU → CPU. The offset positions themselves follow the vertex normals, rounded to f32.',
      'Accuracy also depends on the method itself. Geodesics are edge-graph distances, not the polyhedral surface geodesic; plane slicing classifies vertices with rounded f64 arithmetic.',
    ],
  },
  {
    id: 'booleans',
    title: 'Booleans',
    group: 'Operations',
    data: 'boolean',
    plate: 'csg',
    live: 'boolean',
    lede: 'Cut, combine or intersect triangle meshes with exact predicates.',
    body: [
      'Difference subtracts the second mesh from the first. For closed, non-self-intersecting inputs, a successful result is closed, consistently oriented and edge-manifold.',
    ],
    agreement: '',
    notes: [
      '**Open cutters.** `FillRule::OrientedSheet` supports closed results for intersection and solid-minus-sheet. Incomplete cutter coverage can return `Error::UnsupportedSheetExtent`. Other sheet operations may leave open edges.',
      '**Vertex data.** Crater retains channels present at every output vertex. A split that cannot preserve field samples returns `Error::InvalidOutput`.',
      '**GPU output.** Both GPU modes use the same CPU-assisted cut. Readback drops unused vertex slots. GPU face order can differ from CPU. Use `materialize_surface_preview` to retain attributes.',
    ],
    modes: {
      cpu: {
        best: 'Return the mesh with diagnostics and provenance.',
        code: `use crater::{BooleanRequest, Engine};

let request = BooleanRequest::default();
let part = Engine::default().boolean(&block, &tool, request)?;`,
      },
      emit: {
        best: 'Download the indexed geometry.',
        code: `use crater::GpuEngine;

let gpu = GpuEngine::new().await?;
let preview = gpu.prepare_surface_preview(&block, &tool, request).await?;
let mesh = gpu.readback_surface_preview(preview).await?;`,
      },
      resident: {
        best: 'Draw the same geometry from device buffers.',
        code: `let preview = gpu.prepare_surface_preview(&block, &tool, request).await?;
preview.draw(&mut pass);`,
      },
    },
  },
  {
    id: 'segmentation',
    title: 'Segmentation',
    group: 'Operations',
    data: 'segmentation',
    plate: 'segmentation',
    live: 'segmentation',
    lede: 'Split a surface into regions bounded by sharp edges, seeded or unseeded.',
    body: [
      '`segment_mesh` grows regions across edges whose dihedral angle is below the limit (35° by default) and reports each region with its faces, area and boundary. Curvature or feature labels can be added as extra signals.',
      '`PreparedMeshSegmentation` prepares the edge incidence once per mesh; its `partition` returns the region labels alone, the same as `segment_mesh`’s. The GPU partition is identical to the CPU’s: the same region per triangle, numbered the same way.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and full region reports with `segment_mesh`.',
        code: `use crater::segmentation::{
    FaceSegmentationSignals, PreparedMeshSegmentation, SegmentationOptions,
};

let settings = SegmentationOptions::default();
let features = FaceSegmentationSignals::default();
let prepared = PreparedMeshSegmentation::new(&mesh, settings.limits)?;
let partition = prepared.partition(features, settings)?;
let region = partition.region(t);`,
      },
      emit: {
        best: 'The per-triangle partition in host memory.',
        code: `${device}
let mut seg = device.prepare_segmentation(&asset)?;
let partition = seg.segment_resident(&asset, features, settings)?
    .download().await?;
let region = partition.region(t);`,
      },
      resident: {
        best: 'Colouring regions in a viewer.',
        code: `let mut regions = seg.segment_resident(&asset, features, settings)?;
let count = regions.wait_retain().await?;
bind(regions.regions_buffer()); // one u32 per triangle`,
      },
    },
  },
  {
    id: 'geodesic',
    title: 'Edge-graph geodesics',
    group: 'Operations',
    data: 'geodesic',
    plate: 'geodesic',
    live: 'geodesic',
    lede: 'Edge-graph geodesic distances from any number of sources, bit-identical on CPU and GPU.',
    body: [
      '`SurfaceGeodesic` prepares the surface graph once; `distances` then returns, per vertex, the distance to the nearest source, which source that is, and the predecessor for path recovery.',
      'Distances are shortest paths on a graph built from the mesh: its edges by default (`GeodesicMode::Edge`), or edges plus triangle Steiner points (`GeodesicMode::TriangleSteiner`) for a closer fit to the surface. They are graph distances: an upper bound on the true surface geodesic. For the true surface distance and path, see Exact geodesic distance and path (`GeodesicMode::Exact`).',
      'The GPU computes the same edge-graph field in f64, bit-identical to the CPU field.',
    ],
    modes: {
      cpu: {
        best: 'Small and medium meshes, and shortest paths.',
        code: `use crater::geodesic::{GeodesicOptions, SurfaceGeodesic};

let graph = SurfaceGeodesic::new(&mesh, GeodesicOptions::default())?;
let field = graph.distances(&[seed_a, seed_b])?;`,
      },
      emit: {
        best: 'Whole fields on large meshes, consumed on the host.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device.prepare_geodesic(&graph)?;
let field = gpu.distances_to_host(&[seed_a, seed_b]).await?;`,
      },
      resident: {
        best: 'Isolines and heat maps drawn straight from the field.',
        code: `let mut field = gpu.distances_resident(&[seed_a, seed_b])?;
field.wait().await?;
bind(field.distances_buffer());`,
      },
    },
  },
  {
    id: 'slice',
    title: 'Plane slicing',
    group: 'Operations',
    data: 'slice',
    plate: 'slice',
    live: 'slice',
    lede: 'Cut a mesh with a plane and get closed contours with full topology.',
    body: [
      '`slice_plane` classifies every vertex against the plane in rounded f64 arithmetic, one consistent side per vertex, and returns crossing points, segments and contour loops in a `SliceResult`. `PreparedPlaneSlicer` builds a bounding hierarchy of the mesh once and returns the same `SliceResult`, bit for bit, for any number of planes.',
      'A one-shot CPU slice constructs segments and contours in source order. Both one-shot and prepared slices return `SliceError::IndexOverflow` if a source triangle index exceeds `u32::MAX`.',
      '`try_slice_closed_resident` returns the complete closed contours or `None` if the GPU cannot certify them. Use `slice_resident` and `download` for the general case.',
    ],
    modes: {
      cpu: {
        best: 'Repeated slices of small and medium meshes.',
        code: `use crater::{PreparedPlaneSlicer, SliceOptions, SlicePlane};

let mut slicer = PreparedPlaneSlicer::new(&mesh); // once per mesh
let plane = SlicePlane::from_vec3(point, normal)?;
let slice = slicer.slice(plane, SliceOptions::default())?;`,
      },
      emit: {
        best: 'Reading packed points, segments and contour loops on the host.',
        code: `${device}
let mut gpu = device.prepare_plane_slicer(&asset)?;
let settings = SliceOptions::default();
if let Some(cut) = gpu.try_slice_closed_resident(&asset, plane, settings).await? {
    let words = cut.read_words().await?;
}`,
      },
      resident: {
        best: 'Using closed contours directly on the GPU.',
        code: `if let Some(cut) = gpu.try_slice_closed_resident(&asset, plane, settings).await? {
    bind(cut.buffer());
}`,
      },
    },
  },
  {
    id: 'cleanup',
    title: 'Mesh cleanup',
    group: 'Operations',
    data: 'cleanup',
    plate: 'cleanup',
    states: [
      { label: 'Soup', state: 'explode', value: 1 },
      { label: 'Welded', state: 'explode', value: 0 },
    ],
    live: 'cleanup',
    lede: 'Weld exact duplicates, drop zero-area and duplicate faces, compact the result.',
    body: [
      '`cleanup_mesh` applies exact weld, degenerate and duplicate policies and keeps per-vertex channels and materials aligned with the output. Triangle soups, where every face has its own vertices, become indexed meshes.',
      'The GPU path certifies zero area in f32 and settles undecided triangles in f64 on the CPU, so its output equals `cleanup_mesh_geometry`.',
    ],
    modes: {
      cpu: {
        best: 'Cleaning geometry on the CPU.',
        code: `use crater::{
    cleanup_mesh_geometry, DegenerateFacePolicy, DuplicateFacePolicy,
    MeshCleanupOptions, VertexWeld, WeldAttributePolicy,
};

let settings = MeshCleanupOptions {
    weld: VertexWeld::Exact,
    weld_attributes: WeldAttributePolicy::KeepRepresentative,
    degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
    duplicate_faces: DuplicateFacePolicy::SameWinding,
    compact_unreferenced_vertices: true,
};
let cleaned = cleanup_mesh_geometry(&mesh, settings)?;`,
      },
      emit: {
        best: 'Returning the cleaned mesh to host code.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device.prepare_mesh_cleanup(&mesh)?;
let cleaned = gpu.cleanup_resident(settings)?.download().await?;`,
      },
      resident: {
        best: 'Drawing the cleaned mesh.',
        code: `let mut out = gpu.cleanup_resident(settings)?;
let counts = out.wait_retain().await?;
bind(out.vertex_buffer(), out.triangle_buffer());`,
      },
    },
  },
  {
    id: 'orientation',
    title: 'Orientation',
    group: 'Operations',
    data: 'orientation',
    plate: 'orientation',
    states: [
      { label: 'As imported', state: 'oriented', value: 0 },
      { label: 'Oriented', state: 'oriented', value: 1 },
    ],
    live: 'orientation',
    lede: 'Make every face of each shell agree, and closed shells face outward.',
    body: [
      '`orient_mesh` propagates a consistent winding across each connected component and, for closed shells, flips the component if its signed volume is negative.',
      'The GPU output carries the same triangles and the same per-face provenance as the CPU result.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off repairs.',
        code: `use crater::{orient_mesh, OrientationOptions};

let oriented = orient_mesh(&mesh, OrientationOptions::default())?;`,
      },
      emit: {
        best: 'Repairing large imports before export.',
        code: `${device}
let mut gpu = device.prepare_orientation(&asset, OrientationOptions::default())?;
let output = gpu.orient_resident()?.download().await?;`,
      },
      resident: {
        best: 'Showing a corrected mesh at once.',
        code: `let mut out = gpu.orient_resident()?;
let summary = out.wait_retain().await?;
bind(out.triangles_buffer());`,
      },
    },
  },
  {
    id: 'distance',
    title: 'Distance fields',
    group: 'Operations',
    data: 'distance',
    plate: 'distance',
    live: 'distance',
    lede: 'Sample the distance to a surface on a regular grid, unsigned or signed.',
    body: [
      '`distance_map` evaluates the distance from every grid point to the closest point on the mesh, with an optional sign: even-odd, non-zero winding or oriented sheet. The even-odd and non-zero signs are exact, from the same perturbed-ray predicates as containment queries.',
      'At each CPU grid point, Crater compares distances to the original source triangles. When floating-point bounds overlap, Crater recognizes a shared closest feature or compares the distances with integer arithmetic. Equal distances select the lowest source triangle index. The grid stores the correctly rounded f32 magnitude and can also return that triangle index.',
      'The preview runs a single layer of the dense grid. Change the slice axis or move the plane through the mesh to sample a different cross-section. The GPU returns f32 magnitudes checked within about 1e-5 of the mesh diagonal and can select another triangle near a tie. Its even-odd and non-zero signs use exact predicates on its grid coordinates. Normalization can move a CPU sign query across the surface at the rounding boundary.',
    ],
    modes: {
      cpu: {
        best: 'Correctly rounded f32 distance magnitudes and the nearest source triangle at each grid point.',
        code: `use crater::distance_map::{distance_map, DistanceMapRequest};

let map = distance_map(&mesh, request)?;`,
      },
      emit: {
        best: 'Fields for simulation or export, at every size.',
        code: `use crater::distance_map::DistanceMapSign;

let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&mesh)?;
let mut batch = query.prepare_distance_map(grid, DistanceMapSign::Unsigned)?;
let values: Vec<f32> = batch.project_resident()?
    .download_signed_distances().await?;`,
      },
      resident: {
        best: 'Volume rendering and GPU-side follow-up passes.',
        code: `let mut field = batch.project_resident()?;
field.wait_retain().await?;
bind(field.buffer());`,
      },
    },
  },
  {
    id: 'minkowski',
    title: 'Minkowski sums',
    group: 'Operations',
    data: 'minkowski',
    plate: 'minkowski',
    live: 'minkowski',
    lede: 'The convex Minkowski sum or difference of two point sets or meshes.',
    body: [
      '`convex_minkowski_points` returns the exact convex hull of all pairwise sums rounded to f32.',
      'Both GPU modes require a certified hull. `try_prepared` returns `None` outside the supported size or geometry.',
    ],
    modes: {
      cpu: {
        best: 'One-off sums.',
        code: `use crater::minkowski::{
    convex_minkowski_points, ConvexMinkowskiOperation::Sum, ConvexMinkowskiOptions,
};

let settings = ConvexMinkowskiOptions::default();
let sum = convex_minkowski_points(&a, &b, Sum, settings)?;`,
      },
      emit: {
        best: 'Returning the hull and its source pairs.',
        code: `use crater::gpu_minkowski::GpuConvexMinkowski;
use crater::minkowski::PreparedMinkowskiOperand;
use crater::minkowski::MinkowskiOperand::{Left, Right};

let device = GpuMeshDevice::request().await?;
let gpu = GpuConvexMinkowski::new_for_owned_reports(&device).await?;
let l = PreparedMinkowskiOperand::from_points(&a, Left, settings.limits)?;
let r = PreparedMinkowskiOperand::from_points(&b, Right, settings.limits)?;
let left = gpu.prepare_owned_operand(l).await?;
let right = gpu.prepare_owned_operand(r).await?;
let builder = gpu.resident_hull_builder_for_reports().await?;
let reports = builder.owned_reports().await?;
if let Some(r) = reports.try_prepared(&left, &right, Sum, settings).await? {
    let sum = r.materialize().await?;
}`,
      },
      resident: {
        best: 'Using the hull and provenance buffers in a GPU pipeline.',
        code: `if let Some(r) = reports.try_prepared(&left, &right, Sum, settings).await? {
    bind(r.hull().buffer(), r.provenance_records(), r.source_pairs());
}`,
      },
    },
  },
  {
    id: 'levelset',
    title: 'Level sets',
    group: 'Operations',
    data: 'levelset',
    plate: 'levelset',
    live: 'levelset',
    lede: 'Extract an isosurface from a dense scalar field.',
    body: [
      '`PreparedLevelSet::extract` triangulates the surface where the field crosses the iso value, using Freudenthal’s six-tetrahedra split. The result is watertight and free of the ambiguous cases of marching cubes, at about three times the triangle count.',
      'The GPU extraction returns exactly the CPU’s mesh: the same f32 vertex bits in the same order, the same triangles and counts.',
      'For many fields at once, `GpuPreparedLevelSet::extract_resident_group` extracts them all in one submission and `GpuResidentLevelSet::download_all` streams every mesh home, decoding one while the next is still on the way.',
    ],
    modes: {
      cpu: {
        best: 'Extracting a single mesh in host memory.',
        code: `use crater::level_set::LevelSetOptions;

let settings = LevelSetOptions::default();
let mesh = field.extract(settings)?;`,
      },
      emit: {
        best: 'Reading back an extracted mesh for editing or export.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device.prepare_level_set(field)?;
let mesh = gpu.extract_resident(settings)?.download().await?;`,
      },
      resident: {
        best: 'Interactive iso values: re-extract every frame.',
        code: `let mut surface = gpu.extract_resident(settings)?;
let counts = surface.wait_retain().await?;
bind(surface.vertex_buffer(), surface.triangle_buffer());`,
      },
    },
  },
  {
    id: 'crease',
    title: 'Crease edges',
    group: 'Operations',
    data: 'crease',
    plate: 'csg',
    live: 'crease',
    lede: 'Every edge where the surface folds by more than a given angle.',
    body: [
      '`extract_crease_edges` returns the vertex pairs of edges whose dihedral angle exceeds the limit, in a stable order.',
      'The GPU returns exactly the CPU’s list, on every input. A certified f32 screen, with no transcendental functions, decides almost every edge; the few it cannot decide get the CPU’s normals and dot product recomputed bit for bit in software f64, and a dot product within about 4e-12 of the threshold goes to the CPU’s own `acos`.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes.',
        code: `use crater::features::extract_crease_edges;

let edges = extract_crease_edges(&mesh, 30f64.to_radians())?;`,
      },
      emit: {
        best: 'Feature lines on medium and large meshes.',
        code: `${device}
let mut creases = device.prepare_creases(&asset)?;
let edges = creases.extract_resident(30f64.to_radians())?
    .download().await?;`,
      },
      resident: {
        best: 'Drawing feature lines in a viewer.',
        code: `let mut lines = creases.extract_resident(angle)?;
let count = lines.wait_retain().await?;
bind(lines.buffer());`,
      },
    },
  },
  {
    id: 'components',
    title: 'Connected components',
    group: 'Operations',
    data: 'components',
    plate: 'orientation',
    live: 'components',
    lede: 'Label which triangles belong together: by shared edges or by shared vertices.',
    body: [
      '`MeshComponents::analyze` labels every triangle with its component and reports component sizes. `ComponentConnectivity::Edge` (the default) treats shells that touch at a single vertex as separate; `Vertex` joins them.',
      'The GPU labels are identical to the CPU’s, numbered the same way.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and the full component report.',
        code: `use crater::{ComponentConnectivity, MeshComponents};

let components = MeshComponents::analyze(&mesh, ComponentConnectivity::Edge);`,
      },
      emit: {
        best: 'Splitting large imports into parts on the host.',
        code: `${device}
let mut gpu = device.prepare_components(&asset, ComponentConnectivity::Edge)?;
let labels = gpu.analyze_resident()?.download().await?;`,
      },
      resident: {
        best: 'Colouring parts in a viewer, picking by part.',
        code: `let mut parts = gpu.analyze_resident()?;
let count = parts.wait_retain().await?;
bind(parts.labels_buffer(), parts.sizes_buffer());`,
      },
    },
  },
  {
    id: 'adjacency',
    title: 'Adjacency',
    group: 'Operations',
    data: 'adjacency',
    plate: 'remesh',
    live: 'adjacency',
    lede: 'Which faces meet at each edge: the incidence every topology algorithm starts from.',
    body: [
      '`MeshAdjacency::build` derives edge, face and vertex incidence, manifold neighbours, boundary loops and the Euler characteristic.',
      'The GPU builds the canonical edge-to-face table in compressed rows (CSR). It keeps every face use, self edges and multiplicity, and matches the CPU’s table exactly; the richer queries of `MeshAdjacency` stay on the CPU.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and the full adjacency queries.',
        code: `use crater::MeshAdjacency;

let adjacency = MeshAdjacency::build(&mesh)?;`,
      },
      emit: {
        best: 'Reading the edge-to-face table on the host.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device
    .prepare_adjacency(vertex_count, mesh.triangles(), edge_capacity)
    .await?;
let csr = gpu.compute_resident()?.download().await?;`,
      },
      resident: {
        best: 'Smoothing or flood fills on the GPU.',
        code: `let mut table = gpu.compute_resident()?;
table.wait_retain().await?;
let (edges, offsets, faces) = table.buffers()?;
bind(edges, offsets, faces);`,
      },
    },
  },
  {
    id: 'sampling',
    title: 'Surface sampling',
    group: 'Operations',
    data: 'sampling',
    plate: 'remesh',
    live: 'sampling',
    lede: 'Scatter points over a surface, uniformly by area, reproducibly by seed.',
    body: [
      '`PreparedSurfaceSampler` builds the area distribution once. `sample` returns each point with its source triangle and barycentric coordinates. The same seed gives the same ordered samples across machines and thread counts.',
      'The GPU sampler returns the CPU’s sample set exactly. For repeated draws, `download_into` and `download_compact_into` refill host buffers you already own.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off sample sets.',
        code: `use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplingOptions};

let sampler = PreparedSurfaceSampler::new(&mesh, Default::default())?;
let mut samples = sampler.sample(options)?;`,
      },
      emit: {
        best: 'Point sets for large meshes, refreshed every frame or step.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device.prepare_surface_sampler(sampler)?;
gpu.sample_resident(options)?.download_into(&mut samples).await?; // reuses the set's storage`,
      },
      resident: {
        best: 'Particles, scattering and splats drawn on the GPU.',
        code: `let mut points = gpu.sample_resident(options)?;
points.wait_retain().await?;
// sample positions stay in GPU buffers`,
      },
    },
  },
  {
    id: 'rays',
    title: 'Ray queries',
    group: 'Operations',
    data: 'rays',
    plate: 'csg',
    live: 'rays',
    lede: 'First hits, all hits and closest points against a prepared mesh, one ray or millions.',
    body: [
      '`MeshQuery` builds a bounding-volume hierarchy once. Rays then return the hit triangle, barycentric coordinates, distance and facing; closest-point and signed-distance queries use the same structure.',
      'The GPU query keeps the hierarchy on the device and answers whole batches of bounded first-hit rays in one submission, returning each hit’s position and distance. Its triangle test is watertight: rays through shared edges and vertices hit, as on the CPU.',
      'GPU hits use f32 and agree with the CPU within 2e-5. You can group several ray batches into one submission.',
    ],
    modes: {
      cpu: {
        best: 'Picking and a few thousand rays.',
        code: `use crater::{MeshQuery, Ray};

let query = MeshQuery::new(&mesh);
let hit = query.raycast(Ray::new(origin, direction)?);`,
      },
      emit: {
        best: 'Large ray batches whose hits feed host code: baking, analysis.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&mesh)?;
let mut batch = query.prepare_first_hit_rays(&rays)?;
let hits = batch.raycast_first_download().await?;`,
      },
      resident: {
        best: 'Hits consumed by a shader: ray-traced previews, visibility.',
        code: `let mut hits = batch.raycast_first_resident()?;
hits.wait_retain().await?;
bind(hits.buffer());`,
      },
    },
  },
  {
    id: 'closest',
    title: 'Closest point',
    group: 'Operations',
    data: 'closest',
    plate: 'csg',
    live: 'closest',
    lede: 'The nearest surface point for every query point, with its triangle and barycentric coordinates.',
    body: [
      '`MeshQuery::closest_points` answers a whole batch against the prepared hierarchy: per point, the closest position, its triangle, barycentric weights, the geometric normal and the squared distance.',
      'The GPU answers the same batch in one submission. Positions and distances are f32 and agree with the CPU within 2e-5; on exact ties the triangle may differ.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and a few hundred points.',
        code: `use crater::MeshQuery;

let query = MeshQuery::new(&mesh);
let closest = query.closest_points(&points);`,
      },
      emit: {
        best: 'Large point batches whose projections feed host code: snapping, measurement.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&mesh)?;
let mut batch = query.prepare_closest_points(&points)?;
let closest = batch.project_resident()?.download().await?;`,
      },
      resident: {
        best: 'Projections a shader reads next: particles on a surface, previews.',
        code: `let mut projections = batch.project_resident()?;
projections.wait_retain().await?;
// positions and distances stay on the device`,
      },
    },
  },
  {
    id: 'signed',
    title: 'Signed distance',
    group: 'Operations',
    data: 'signed',
    plate: 'csg',
    live: 'signed',
    lede: 'Distance to a closed part, negative inside: containment and clearance in one query.',
    body: [
      '`MeshQuery::signed_distances` measures each point’s distance to the surface and signs it with the fill rule. `EvenOdd` (the default) and `NonZero` decide inside and outside exactly: a ray along +X from the point, perturbed symbolically, with every crossing decided by Shewchuk’s adaptive orient predicates. Rays through shared edges and vertices count once, points on the surface are classified consistently, and the rule works on non-manifold soups. `OrientedSheet` takes the side of the nearest oriented triangle.',
      'The GPU screens every crossing in f32 with a certified error bound and hands the few queries it cannot certify to the host’s exact predicates, so its `EvenOdd` and `NonZero` signs equal the CPU’s bit for bit. `MeshQuery::contains` and `classify` use the same exact rule. Distances are f32 on the GPU, within 1e-5 of the CPU.',
    ],
    agreementSame: true,
    agreement:
      '**Same sign, any mode.** CPU, GPU → CPU and GPU return the same exact `EvenOdd` and `NonZero` sign, bit for bit. Distance values agree within f32 error, and the `OrientedSheet` sign is not exact.',
    modes: {
      cpu: {
        best: 'Small meshes and inside tests for a few points.',
        code: `use crater::{FillRule, MeshQuery};

let query = MeshQuery::new(&mesh);
let d = query.signed_distances(&points, FillRule::EvenOdd);`,
      },
      emit: {
        best: 'Clearance checks and sampled fields on large parts, read by host code.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&mesh)?;
let mut batch = query.prepare_signed_distances(&points, FillRule::EvenOdd)?;
let d = batch.project_resident()?.download_signed_distances().await?;`,
      },
      resident: {
        best: 'Inside/outside masks a shader uses next.',
        code: `let mut signed = batch.project_resident()?;
signed.wait_retain().await?;
// negated squared distance inside, on the device`,
      },
    },
  },
  {
    id: 'refit',
    title: 'Moving-mesh queries',
    group: 'Operations',
    data: 'refit',
    plate: 'csg',
    live: 'refit',
    lede: 'Queries against a mesh that deforms every frame, without rebuilding the search tree.',
    body: [
      '`RefittableMeshQuery` keeps its hierarchy and refits the bounds when vertices move: `update_positions` takes the new positions, and closest-point, signed-distance and ray queries follow. The refitted tree answers like a freshly built one.',
      'On the GPU, `update_positions` uploads the positions and refits level by level; positions already on the device skip the upload with `update_positions_from_buffer`. GPU results are f32, within tolerance of the CPU.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and a few queries per frame.',
        code: `use crater::RefittableMeshQuery;

let mut query = RefittableMeshQuery::new(&mesh)?;
query.update_positions(0, &moved)?;
let hit = query.raycast(ray);`,
      },
      emit: {
        best: 'Simulation and animation loops whose query results feed host code.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = device.prepare_refittable_mesh_query(&mesh)?;
gpu.update_positions(&moved)?;
let mut rays = gpu.query().prepare_first_hit_rays(&batch)?;
let hits = rays.raycast_first_resident()?.download().await?;`,
      },
      resident: {
        best: 'Deformers that already run on the GPU: no upload, no readback.',
        code: `gpu.update_positions_from_buffer(&positions_buffer)?;
let mut hits = rays.raycast_first_resident()?;
hits.wait_retain().await?;`,
      },
    },
  },
  {
    id: 'knn',
    title: 'k nearest neighbours',
    group: 'Operations',
    data: 'knn',
    plate: 'csg',
    live: 'knn',
    lede: 'The k nearest samples of a point cloud for every query point, sorted by distance.',
    body: [
      '`PointCloud::new` indexes the samples once; `knn_batch` answers a whole batch of queries, each row sorted by (squared distance, index), so ties resolve the same way every time.',
      'The GPU answers k from 1 to 32 in one submission and can group many clouds into one command buffer. Distances are f32 on the GPU and f64 on the CPU; every rank agrees within 1e-5, and only neighbours within that tolerance of each other may swap places.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds and a few hundred queries.',
        code: `use crater::pointcloud::PointCloud;

let cloud = PointCloud::new(samples)?;
let rows = cloud.knn_batch(&queries, 8)?;`,
      },
      emit: {
        best: 'Large clouds whose neighbour rows feed host code: features, filters, matching.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_point_cloud_query(&cloud)?;
let mut batch = query.prepare_knn(&queries, 8)?;
let rows = batch.knn_resident()?.download_rows().await?;
let nearest = rows.row(0);`,
      },
      resident: {
        best: 'Neighbour rows a shader reads next: splatting, normals, previews.',
        code: `let mut rows = batch.knn_resident()?;
rows.wait_retain().await?;
// k (index, distance) pairs per query stay on the device`,
      },
    },
  },
  {
    id: 'normals',
    title: 'Point normals',
    group: 'Operations',
    data: 'normals',
    plate: 'csg',
    live: 'normals',
    lede: 'One PCA normal per sample of a point cloud, from its nearest neighbours.',
    body: [
      '`PointCloud::estimate_normals` fits a plane to each sample and its k nearest other samples and reports a quality per sample: valid, or why the neighbourhood is too small, coincident, collinear or ambiguous.',
      'Orientation is explicit: canonical (the largest component positive), toward or away from a point. The GPU computes the same estimator in f32, within tolerance of the CPU; small clouds are best on the CPU.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds, up to a few thousand samples.',
        code: `use crater::pointcloud::{NormalEstimationOptions, PointCloud};

let cloud = PointCloud::new(samples)?;
let report = cloud.estimate_normals(NormalEstimationOptions::default())?;`,
      },
      emit: {
        best: 'Large scans whose normals feed host code: reconstruction, export.',
        code: `use crater::pointcloud::NormalOrientation;

let device = GpuMeshDevice::request().await?;
let query = device.prepare_point_cloud_query(&cloud)?;
let mut normals = query.prepare_normal_estimation(&cloud, 16)?;
let estimated = normals
    .estimate_resident(NormalOrientation::Canonical)?
    .download()
    .await?;`,
      },
      resident: {
        best: 'Normals a shader reads next: splat rendering, lighting previews.',
        code: `let mut estimated = normals.estimate_on_gpu(NormalOrientation::Canonical)?;
estimated.wait_retain().await?;
// xyz and a quality code per sample stay on the device`,
      },
    },
  },
  {
    id: 'subdivision',
    title: 'Loop subdivision',
    group: 'Operations',
    data: 'subdivision',
    plate: 'csg',
    live: 'subdivision',
    lede: 'One Loop step: every triangle into four, every vertex moved by the Loop masks, with full provenance.',
    body: [
      '`subdivide_mesh` with `SubdivisionScheme::Loop` applies Warren’s β masks, with a rule for boundaries (smooth or preserved) and one for irregular vertices (preserve or reject). Every output vertex records its source stencil, and every triangle its parent.',
      'The GPU evaluates the prepared stencils and preserves materials. Positions, UVs, colours, normals and tangents match the CPU bit for bit, including normalisation.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off refinement.',
        code: `use crater::{subdivide_mesh, MeshSubdivisionOptions, SubdivisionScheme};

let options = MeshSubdivisionOptions {
    scheme: SubdivisionScheme::Loop,
    ..MeshSubdivisionOptions::default()
};
let refined = subdivide_mesh(&mesh, options)?.mesh;`,
      },
      emit: {
        best: 'Medium meshes and up whose refined mesh feeds host code: export, simulation.',
        code: `use crater::GpuMeshCopyEngine;

let device = GpuMeshDevice::request().await?;
let engine = GpuMeshCopyEngine::new(device.clone()).await?;
let asset = device.prepare_mesh(&mesh)?;
let mut plan = engine.prepare_subdivision(&asset, options, Default::default())?;
let refined = plan.subdivide_resident()?.download().await?.mesh;`,
      },
      resident: {
        best: 'Refined meshes drawn or processed on the GPU next: previews, displacement.',
        code: `let mut refined = plan.subdivide_resident()?;
refined.wait_retain().await?;
// positions, channels and provenance stay on the device`,
      },
    },
  },
  {
    id: 'midpoint',
    title: 'Midpoint subdivision',
    group: 'Operations',
    data: 'midpoint',
    plate: 'csg',
    live: 'midpoint',
    lede: 'Every edge split at its midpoint and every triangle into four, with the facets kept.',
    body: [
      '`subdivide_mesh` with `SubdivisionScheme::Midpoint` shares one midpoint per indexed edge, including edges with more than two faces, and keeps the winding of every child. Nothing is repaired or reoriented: the refined mesh has the same incidence as the input.',
      'The GPU plan returns the CPU’s mesh bit for bit, with the same vertex origins and triangle provenance.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off refinement.',
        code: `use crater::{subdivide_mesh, MeshSubdivisionOptions};

let refined = subdivide_mesh(&mesh, MeshSubdivisionOptions::default())?.mesh;`,
      },
      emit: {
        best: 'Medium meshes and up whose refined mesh feeds host code.',
        code: `use crater::GpuMeshCopyEngine;

let device = GpuMeshDevice::request().await?;
let engine = GpuMeshCopyEngine::new(device.clone()).await?;
let asset = device.prepare_mesh(&mesh)?;
let mut plan = engine.prepare_subdivision(&asset, MeshSubdivisionOptions::default(), Default::default())?;
let refined = plan.subdivide_resident()?.download().await?.mesh;`,
      },
      resident: {
        best: 'Refined meshes the GPU uses next: tessellated previews, displacement.',
        code: `let mut refined = plan.subdivide_resident()?;
refined.wait_retain().await?;
// the refined mesh and its provenance stay on the device`,
      },
    },
  },
  {
    id: 'meshops',
    title: 'Mesh copy and concatenation',
    group: 'Operations',
    data: 'meshops',
    plate: 'csg',
    live: 'meshops',
    lede: 'Transformed copies, ordered triangle subsets and concatenations, with every channel and provenance kept.',
    body: [
      '`concatenate_mesh_instances` joins transformed instances into one mesh, and `extract_mesh_triangles` takes an ordered subset with compact or preserved vertex indexing. Normals, tangents, UVs, colours and materials travel with the vertices, reflected instances retain source triangle order by default, and both provenance maps record where every output vertex and triangle came from.',
      'The GPU engine does the same in one dispatch per member and keeps the result on the device, ready to draw or to feed the next GPU operation: instancing, scene assembly, previews. Indices, UVs, colours and materials equal the CPU’s bit for bit; transformed positions, normals and tangents agree within 2e-5.',
      'Use `extract_unique_mesh_triangles` for a compact subset of unique triangles. The performance comparison covers positions, triangle indices and provenance.',
    ],
    modes: {
      cpu: {
        best: 'Results needed in host memory: export, editing, host-side pipelines.',
        code: `use crater::{concatenate_mesh_instances, MeshConcatenationOptions, MeshInstance};

let joined = concatenate_mesh_instances(
    &[MeshInstance::new(&part), MeshInstance::translated(&part, offset)],
    MeshConcatenationOptions::default(),
)?
.mesh;`,
      },
      emit: {
        best: 'Editing or exporting the mesh produced on the GPU.',
        code: `use crater::{GpuMeshCopyEngine, GpuMeshCopyInstance, Mat4};

let device = GpuMeshDevice::request().await?;
let engine = GpuMeshCopyEngine::new(device.clone()).await?;
let asset = device.prepare_mesh(&part)?;
let inputs = [
    GpuMeshCopyInstance::all(&asset, Mat4::IDENTITY),
    GpuMeshCopyInstance::all(&asset, Mat4::from_translation(offset)),
];
let copy = engine.copy_instances_resident(&inputs, Default::default())?;
let joined = copy.download().await?.mesh;`,
      },
      resident: {
        best: 'Drawing the combined mesh on the GPU.',
        code: `let mut joined = engine.copy_instances_resident(&inputs, Default::default())?;
joined.wait().await?;
bind(joined.position_buffer(), joined.index_buffer());`,
      },
    },
  },
  {
    id: 'smoothing',
    title: 'Mesh smoothing',
    group: 'Operations',
    data: 'smoothing',
    plate: 'csg',
    live: 'smoothing',
    lede: 'Laplacian and Taubin smoothing from a prepared source, any number of passes, with fixed or sliding features.',
    body: [
      '`PreparedMeshSmoothing` analyses the mesh once: sorted neighbour rows, feature rows and a class for every vertex (boundary, orientation conflict, non-manifold, degenerate). Each `smooth_positions` call then runs from the source with its options: Laplacian or Taubin passes, uniform or inverse-distance weights, each vertex class free, fixed or sliding along its feature, and an optional convergence threshold.',
      'The GPU reuses the uploaded stencil and source positions. It evaluates each pass in f32 in CPU operation order. Positions agree within 1e-6 of the mesh diagonal per twenty passes.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and a few passes.',
        code: `use crater::{MeshSmoothingOptions, PreparedMeshSmoothing};

let prepared = PreparedMeshSmoothing::new(&mesh);
let options = MeshSmoothingOptions { iterations: 10, ..Default::default() };
let positions = prepared.smooth_positions(options)?;`,
      },
      emit: {
        best: 'Many passes or large meshes whose smoothed positions feed host code.',
        code: `let device = GpuMeshDevice::request().await?;
let mut plan = device.prepare_mesh_smoothing(&prepared)?;
let positions = plan.smooth_resident(options)?.download().await?;`,
      },
      resident: {
        best: 'Smoothed surfaces drawn or processed on the GPU next: sculpting, previews, simulation.',
        code: `let run = plan.smooth_resident(options)?;
let buffer = run.buffer(); // positions stay on the device
run.wait().await?;`,
      },
    },
  },
  {
    id: 'curvature',
    title: 'Curvature',
    group: 'Operations',
    data: 'curvature',
    plate: 'csg',
    live: 'curvature',
    lede: 'Mean and Gaussian curvature, angle sums and principal directions of every vertex.',
    body: [
      '`analyze_curvature` computes, per vertex, the angle sum, the mixed Voronoi area, the mean curvature normal and its signed magnitude, the Gaussian curvature and the principal directions, and flags vertices where a quantity is undefined (boundaries, degenerate corners).',
      'A prepared GPU mesh accepts new positions on each call, so you can recompute curvature as the mesh deforms. GPU results agree with the CPU within 1e-5 relative on Vulkan and D3D12.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off analysis.',
        code: `use crater::curvature::{analyze_curvature, CurvatureOptions};

let analysis = analyze_curvature(&mesh, CurvatureOptions::default())?;
let h = analysis.vertices[0].signed_mean_curvature;`,
      },
      emit: {
        best: 'Medium meshes and up whose curvature feeds host code: feature detection, remeshing, inspection.',
        code: `let device = GpuMeshDevice::request().await?;
let mut plan = device.prepare_curvature(&mesh, CurvatureOptions::default())?;
let analysis = plan.analyze_resident()?.download().await?;`,
      },
      resident: {
        best: 'Deforming surfaces measured every frame and shaded on the GPU.',
        code: `plan.update_positions(&positions)?;
let run = plan.analyze_resident()?;
let buffer = run.buffer(); // per-vertex curvature stays on the device
run.wait().await?;`,
      },
    },
  },
  {
    id: 'angledefects',
    title: 'Angle defects',
    group: 'Operations',
    data: 'angledefects',
    plate: 'csg',
    live: 'angledefects',
    lede: 'The discrete Gaussian curvature of every vertex: 2π minus the sum of its corner angles.',
    body: [
      '`PreparedInteriorAngleDefects` validates the topology once and then samples 2π minus the angle sum of every interior vertex. On a closed surface the defects add up to 2π times the Euler characteristic, whatever the shape: 4π for a sphere, 0 for a torus.',
      'The GPU walks the corners of every vertex with compensated sums and a precise `atan2`, and agrees with the CPU within 1e-5 relative; prepared once, it reads only the positions on every call.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off checks.',
        code: `use crater::curvature::PreparedInteriorAngleDefects;

let prepared = PreparedInteriorAngleDefects::new(&mesh)?;
let defects = prepared.sample();`,
      },
      emit: {
        best: 'Medium meshes and up whose defects feed host code: Gauss–Bonnet checks, feature points.',
        code: `let device = GpuMeshDevice::request().await?;
let asset = device.prepare_mesh(&mesh)?;
let mut plan = device.prepare_angle_defects(&asset)?;
let defects = plan.compute_resident()?.download().await?;`,
      },
      resident: {
        best: 'Defects shaded or reduced on the GPU next.',
        code: `let mut run = plan.compute_resident()?;
run.wait_retain().await?;
let buffer = run.buffer(); // one f32 per vertex on the device`,
      },
    },
  },
  {
    id: 'measure',
    title: 'Area and volume',
    group: 'Operations',
    data: 'measure',
    plate: 'csg',
    live: 'measure',
    lede: 'Compute surface area and signed volume.',
    agreement: 'Both GPU modes use `reference_measurement` arithmetic. The timed CPU calls use f32 triangle contributions.',
    body: [
      '`surface_area` and `signed_volume` use compensated f64 accumulation. `surface_area_f32` and `signed_volume_f32` evaluate individual triangles in f32. `measure_mesh` also reports point and edge statistics and whether the mesh is closed and consistently oriented, as required for its signed volume to represent an enclosed volume.',
      '`prepare_measurement` reads positions and triangles from a `GpuMeshAsset`. Update the resident positions to measure a deforming mesh without another upload.',
      '`measure_resident_group` measures several meshes in one submission. `GpuMeasurementStream` keeps calls in flight and emits each result in submission order.',
    ],
    notes: [
      'Single, grouped and streamed GPU measurements use the same correctly rounded f32 operations. On a GPU that flushes subnormal intermediates to zero, a triangle’s contribution may differ from `reference_measurement` by up to 2^-120.',
    ],
    modes: {
      cpu: {
        best: 'Single meshes up to Huge, and one-off checks.',
        code: `use crater::{signed_volume_f32, surface_area_f32};

let area = surface_area_f32(&mesh);
let volume = signed_volume_f32(&mesh);`,
      },
      emit: {
        best: 'Giant meshes, batches, and deforming meshes measured on every update.',
        code: `let device = GpuMeshDevice::request().await?;
let asset = device.prepare_mesh(&mesh)?;
let mut plan = device.prepare_measurement(&asset)?;
let m = plan.measure_resident()?.download().await?;
// m.surface_area and m.signed_volume`,
      },
      resident: {
        best: 'Area and volume consumed on the GPU next: constraints, shading.',
        code: `let mut run = plan.measure_resident()?;
run.wait_retain().await?;
let totals = run.buffer(); // area and volume on the device`,
      },
    },
  },
  {
    id: 'facenormals',
    title: 'Face normals',
    group: 'Operations',
    data: 'facenormals',
    live: 'facenormals',
    plate: 'csg',
    lede: 'One unit normal per triangle, with the CPU’s bits in every mode.',
    body: [
      '`face_normals` returns one oriented unit normal per triangle in source order. A repeated vertex index yields zero. Normalisation uses f64 when the f32 cross product is poorly conditioned, so thin and tiny triangles can still produce a unit normal. Use `face_normals_into` to reuse an output buffer.',
      'Both GPU modes use `compute_face_normals_resident`. Call `download` to read the normals on the CPU.',
    ],
    modes: {
      cpu: {
        best: 'Normals in host memory, at every size.',
        code: `use crater::face_normals_into;

let mut normals = Vec::new();
face_normals_into(&mesh, &mut normals); // the output is reused between calls`,
      },
      emit: {
        best: 'Reading the GPU normals on the host.',
        code: `let device = GpuMeshDevice::request().await?;
device.prepare_normal_pipelines();
let mut asset = device.prepare_mesh(&mesh)?;
let normals = asset.compute_face_normals_resident()?.download().await?;`,
      },
      resident: {
        best: 'Shading and GPU pipelines: normals that stay on the device.',
        code: `let mut field = asset.compute_face_normals_resident()?;
field.wait_retain().await?;
bind(field.buffer()); // one normal per triangle, the CPU's bits`,
      },
    },
  },
  {
    id: 'vertexnormals',
    title: 'Vertex normals',
    group: 'Operations',
    data: 'vertexnormals',
    live: 'vertexnormals',
    plate: 'csg',
    lede: 'One normal per vertex, area-weighted, uniform or angle-weighted.',
    body: [
      '`vertex_normals(mesh, weighting)` sums the normals of each vertex’s incident triangles in f64, in triangle order, and normalises to f32. `VertexNormalWeighting::Area` (the default) adds each face’s cross product, `Uniform` its unit normal, and `Angle` its unit normal times the corner angle. `PreparedVertexNormals` builds the incidence rows once and returns the same bits on every call.',
      'The GPU uses area weighting by default. For uniform or angle weighting, use `compute_uniform_vertex_normals_resident` or `compute_angle_weighted_vertex_normals_resident`. Call `download` to read the same field on the CPU.',
    ],
    agreement: '**Area-weighted and uniform: the same answer, any mode.** CPU, GPU → CPU and GPU return the same normals, bit for bit. **Angle-weighted:** the GPU modes agree closely with the CPU but not bit for bit.',
    modes: {
      cpu: {
        best: 'Normals in host memory; prepare once to compute several weightings without rebuilding the incidence rows.',
        code: `use crater::{PreparedVertexNormals, VertexNormalWeighting};

let prepared = PreparedVertexNormals::new(&mesh); // incidence rows, once
let normals = prepared.normals(VertexNormalWeighting::Area);`,
      },
      emit: {
        best: 'Reading the GPU normals on the host.',
        code: `let device = GpuMeshDevice::request().await?;
device.prepare_normal_pipelines();
let mut asset = device.prepare_mesh(&mesh)?;
let normals = asset.compute_vertex_normals_resident()?.download().await?;`,
      },
      resident: {
        best: 'Smooth shading of large meshes on the GPU.',
        code: `let mut field = asset.compute_vertex_normals_resident()?; // area-weighted
field.wait_retain().await?;
bind(field.buffer()); // one normal per vertex, the CPU's bits`,
      },
    },
  },
  {
    id: 'exactgeodesic',
    title: 'Exact geodesic distance and path',
    group: 'Operations',
    plate: 'csg',
    live: 'exactgeodesic',
    lede: 'The true shortest distance over the surface, and the exact path, for measurement and inspection.',
    body: [
      '`GeodesicMode::Exact` computes, for every vertex, the length of the shortest path on the triangle surface itself: straight inside facets, crossing edges anywhere, turning only at saddle and boundary vertices. `GeodesicField::exact_path_to` returns that path as a polyline across facets, each point with the edge it crosses.',
      'The CPU uses continuous Dijkstra with vertex-distance trimming, evaluated in f64. Edge-graph and Steiner distances are upper bounds on this surface distance.',
      'Independent exact fields can run in parallel, one per CPU thread. For interactive fields on large meshes, the edge-graph mode also runs on the GPU.',
    ],
    notes: [
      'GPU preparation returns an error for `GeodesicMode::Exact`.',
    ],
  },
  {
    id: 'simplify',
    title: 'Mesh simplification',
    group: 'Operations',
    data: 'simplify',
    plate: 'csg',
    live: 'simplify',
    lede: 'Reduce a mesh to a target triangle count or ratio.',
    body: [
      'Greedy collapse removes one edge at a time. Both GPU modes use the same closed-mesh solver. For Giant, use `prepare_refined_large_resident_simplifier`.',
    ],
    modes: {
      cpu: {
        best: 'Simplify in host memory or set custom constraints.',
        code: `let options = crater::MeshSimplifyOptions::triangle_ratio(0.5);
let lod = crater::simplify_mesh(&mesh, options)?.mesh;`,
      },
      emit: {
        best: 'Download the mesh and collapse report.',
        code: `${device}
let mut reducer = device.prepare_large_resident_simplifier(&asset, &mesh, options).await?;
let result = reducer.run(&asset).await?.download().await?;
let lod = result.mesh;`,
      },
      resident: {
        best: 'Keep the simplified mesh on the GPU.',
        code: `let lod = reducer.run(&asset).await?;`,
      },
    },
    agreement: '',
  },
  {
    id: 'remesh',
    title: 'Remeshing',
    group: 'Operations',
    plate: 'remesh',
    live: 'remesh',
    lede: 'Rebuild a surface from triangles of nearly equal size, for simulation, sculpting and smooth deformation.',
    body: [
      '`isotropic_remesh` takes a target edge length in the units of the mesh. Each iteration splits long edges, collapses short ones, flips diagonals and moves the vertices towards the middle of their neighbours, back on the surface. Five iterations are the default.',
      'Sharp edges, open boundaries and borders between materials are kept: they can be split, but not moved or removed. `feature_angle_radians` sets how sharp an edge has to be, 30° by default. Each of these has a policy that keeps it, treats it like the rest of the surface or rejects the mesh.',
      'The triangles become even, not identical: next to kept edges they can stay smaller or thinner. The result follows the surface closely but isn’t an exact copy, and it isn’t checked for self-intersections.',
      'The report counts the splits, collapses, flips and moves of every iteration, and names the source vertices and triangles of each new one. `isotropic_remesh_with_constraints` also takes vertices that must stay in place and face regions whose borders must survive.',
      'Remeshing runs on the CPU. The GPU modes of the preview show the last step only, the moving of the vertices. The number of triangles grows with the square of the detail: half the edge length gives about four times as many.',
    ],
    cpuCode: `use crater::{isotropic_remesh, IsotropicRemeshOptions};

let options = IsotropicRemeshOptions {
    target_edge_length: 0.05,
    iterations: 3,
    ..Default::default()
};
let result = isotropic_remesh(&mesh, options)?;
let even = result.mesh;
let boundary_edges = result.report.topology_after.boundary_edges;`,
  },
  {
    id: 'repair',
    title: 'Mesh repair',
    group: 'Operations',
    data: 'repair',
    plate: 'csg',
    live: 'repair',
    lede: 'Diagnose and repair damaged meshes: open boundaries, non-manifold edges, duplicate faces, self-intersections.',
    body: [
      '`lean_repair_mesh` with `LeanRepairOptions::trueform_equivalent()` welds identical positions, removes faces with a repeated welded index or exact zero area, and keeps the first copy of each duplicate face regardless of winding. It compacts the mesh and returns its boundary edges and loops.',
      '`diagnose_mesh_repair` reports what is wrong with a mesh without building any output: boundary edges and their loops, non-manifold edges, duplicate faces, irregular vertex fans and, on request, every pair of intersecting triangles. `repair_mesh` then welds, removes duplicates, stitches and fills holes by exact planar ear clipping, and reports every action.',
      '`complete` returns the cleaned mesh and ordered boundary loops. It returns `Host` for inputs outside the device path.',
      'Full repair stitches and fills holes on the host and returns reports and provenance. From 60,000 triangles, `GpuMeshRepair` uses GPU diagnoses. Below that threshold, `repair` and `repair_flat` use the CPU pipeline. Use `repair_mesh_flat` or `GpuMeshRepair::repair_flat` for flat provenance. The performance table covers lean repair.',
    ],
    modes: {
      cpu: {
        best: 'Cleaning a mesh and finding its boundary loops.',
        code: `use crater::repair::{lean_repair_mesh, LeanRepairOptions};

let settings = LeanRepairOptions::trueform_equivalent();
let lean = lean_repair_mesh(&mesh, settings)?;`,
      },
      emit: {
        best: 'Inspecting the cleaned mesh and its boundary loops on the host.',
        code: `let device = GpuMeshDevice::request().await?;
let mut repair = device.mesh_repair()?;
let mut cleanup = device.prepare_mesh_cleanup(&mesh)?;
let result = repair.lean_repair_resident(&mut cleanup, settings).await?.complete().await?;
let lean = result.download().await?;`,
      },
      resident: {
        best: 'Drawing the mesh and its boundary loops.',
        code: `use crater::gpu_repair::GpuCompleteLeanRepair;

let result = repair.lean_repair_resident(&mut cleanup, settings).await?.complete().await?;
if let GpuCompleteLeanRepair::Resident(r) = result {
    bind(r.positions(), r.triangles(), r.boundary_paths());
}`,
      },
    },
  },
  {
    id: 'voxels',
    title: 'Voxel downsampling',
    group: 'Operations',
    data: 'voxels',
    plate: 'csg',
    live: 'voxels',
    lede: 'Thin a point cloud to one representative per voxel, with the source map of every sample.',
    body: [
      '`voxel_downsample` groups samples by voxel on a fixed grid and keeps one representative per occupied voxel (the centroid, or another policy), with the voxel of every source sample. Non-finite samples and invalid voxel sizes are reported, not skipped.',
      'The GPU forms the same groups and the same representatives as the CPU. A prepared cloud is uploaded once and downsampled again at any voxel size; the groups stay on the device for the next GPU step or come back as the CPU function’s own result.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds and single passes.',
        code: `use crater::pointcloud_filters::{voxel_downsample, VoxelDownsampleOptions};

let thin = voxel_downsample(&points, VoxelDownsampleOptions::new(0.01))?;`,
      },
      emit: {
        best: 'Large scans thinned for host-side processing.',
        code: `let device = GpuMeshDevice::request().await?;
let mut prepared = device.prepare_voxel_downsample(&points)?;
let thin = prepared.downsample_resident(VoxelDownsampleOptions::new(0.01))?.download_voxels().await?;`,
      },
      resident: {
        best: 'Point-cloud viewers and GPU pipelines: level-of-detail clouds drawn straight from the device.',
        code: `let mut groups = prepared.downsample_resident(VoxelDownsampleOptions::new(0.01))?;
groups.wait_retain().await?;
bind(groups.points_buffer()?);`,
      },
    },
  },
  {
    id: 'duplicates',
    title: 'Exact duplicate consolidation',
    group: 'Operations',
    data: 'duplicates',
    plate: 'csg',
    live: 'duplicates',
    lede: 'Merge exactly coincident samples, keeping a map from every source sample to its consolidated point.',
    body: [
      '`consolidate_exact_duplicates` merges samples with identical coordinates (normals optionally averaged, ignored or required to agree) and returns the unique points, their source lists and the output of every source sample. It is the clean-up step after merging overlapping scans or tiles.',
      '`consolidate_remap` writes the source map, lowest-index representatives and their positions into reusable host buffers. Its partition matches the CPU result.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds.',
        code: `use crater::pointcloud_filters::{consolidate_exact_duplicates, DuplicateConsolidationOptions};

let unique = consolidate_exact_duplicates(&points, None, DuplicateConsolidationOptions::default())?;`,
      },
      emit: {
        best: 'Merged scans and tiles cleaned for host code.',
        code: `use crater::gpu_point_filters::GpuDuplicateRemap;

let device = GpuMeshDevice::request().await?;
let mut prepared = device.prepare_duplicate_consolidation(&points, None)?;
let mut remap = GpuDuplicateRemap::default();
prepared.consolidate_remap(Default::default())?.download_remap_into(&mut remap).await?;`,
      },
      resident: {
        best: 'GPU pipelines that keep the cleaned cloud on the device.',
        code: `let mut groups = prepared.consolidate_resident(Default::default())?;
groups.wait_retain().await?;
bind(groups.source_to_output_buffer()?);`,
      },
    },
  },
  {
    id: 'outliers',
    title: 'Outlier removal',
    group: 'Operations',
    data: 'outliers',
    plate: 'csg',
    live: 'outliers',
    lede: 'Detect outliers by distance or by neighbour count.',
    agreement: 'Both GPU modes match the CPU’s inlier and outlier IDs. Per-sample mean distances are returned in f32.',
    body: [
      '`classify_statistical_outliers` scores each sample by its mean distance to its k nearest neighbours and flags those above the cloud’s mean plus a multiple of the standard deviation. `classify_radius_outliers` counts the other samples within a radius and flags those with too few. Both return the scores or counts with the inlier and outlier lists.',
      '`classify_resident` returns scores, the threshold and both index lists. If the GPU cannot certify the threshold, it uses the CPU result. Check `used_host_fallback()` to detect this.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds.',
        code: `use crater::pointcloud_filters::{classify_statistical_outliers, StatisticalOutlierOptions};

let result = classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(8, 1.0))?;
let keep = result.inlier_indices;`,
      },
      emit: {
        best: 'Reading scores and both index lists on the CPU.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_point_cloud_query(&cloud)?;
let mut classifier = query.prepare_statistical_outliers(&cloud, 8)?.into_classifier()?;
let result = classifier.classify_resident(1.0).await?.download().await?;`,
      },
      resident: {
        best: 'Hiding outliers in a scan viewer.',
        code: `let result = classifier.classify_resident(1.0).await?;
bind(result.inliers_buffer(), result.outliers_buffer());`,
      },
    },
  },
  {
    id: 'hull',
    title: 'Convex hull',
    group: 'Operations',
    data: 'hull',
    plate: 'csg',
    live: 'hull',
    lede: 'The exact 3D convex hull of a point cloud, with vertex provenance, facets and the disposition of every input point.',
    body: [
      '`convex_hull_3d` builds the closed, outward hull with exact predicates: its geometry, which input point each hull vertex came from, the facets, and whether every input point is on the hull, inside or a duplicate. `convex_hull_geometry_3d` returns the geometry alone.',
      'The GPU builds the complete hull and provenance. If it cannot certify a hull, `hull_3d` returns the exact CPU result in `Host`.',
    ],
    modes: {
      cpu: {
        best: 'Hull geometry at all measured sizes.',
        code: `use crater::convex::{convex_hull_3d, ConvexHullOptions};

let settings = ConvexHullOptions::default();
let hull = convex_hull_3d(&points, settings)?;`,
      },
      emit: {
        best: 'Reading the complete hull and provenance in host memory.',
        code: `use crater::gpu_convex::{GpuHullOutput, GpuResidentHullBuilder};

let device = GpuMeshDevice::request().await?;
let gpu = GpuResidentHullBuilder::new(&device)?.into_complete_resident();
let hull = match gpu.hull_3d(&points, settings).await? {
    GpuHullOutput::Resident(result) => result.materialize().await?,
    GpuHullOutput::Host(result) => result,
};`,
      },
      resident: {
        best: 'Using the complete hull on the GPU.',
        code: `if let GpuHullOutput::Resident(result) = gpu.hull_3d(&points, settings).await? {
    bind(result.buffer());
}`,
      },
    },
  },
  {
    id: 'icp',
    title: 'Rigid registration',
    group: 'Operations',
    data: 'icp',
    plate: 'csg',
    live: 'icp',
    lede: 'Align a scan or a point set to a surface: point-to-surface ICP with certified closest points.',
    body: [
      '`register_points_to_surface` iterates closest points on the target, trimmed selection and a rigid fit until the step or error converges, or the iteration limit is reached. The result is the transform and a report of every termination reason.',
      'A prepared CPU target reuses its search hierarchy across scans. Each iteration can start the closest-point search from the preceding correspondence.',
      'The GPU runs the same iteration in f32: its transform agrees with the CPU’s within 1e-4, with the same termination and iteration count. Natively the iterations go out in pipelined chunks, so the GPU starts while the host still encodes the rest. Batches register many poses against one prepared surface in the same dispatches.',
    ],
    modes: {
      cpu: {
        best: 'Single registrations of small point sets.',
        code: `use crater::registration::{register_points_to_surface, RigidIcpOptions};
use crater::MeshQuery;

let query = MeshQuery::new(&target);
let fit = register_points_to_surface(&scan, &query, RigidIcpOptions::default())?;
let pose = fit.transform;`,
      },
      emit: {
        best: 'Registrations whose pose drives host code, and batches of poses.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&target)?;
let mut icp = query.prepare_rigid_icp(&scan, RigidIcpOptions::default())?;
let fit = icp.run().await?;`,
      },
      resident: {
        best: 'Poses consumed on the GPU: tracking overlays, previews.',
        code: `let run = icp.submit_resident()?;
// the pose and report stay in GPU buffers`,
      },
    },
  },
  {
    id: 'reconstruction',
    measurement: 'reconstruction-current',
    title: 'Oriented point reconstruction',
    group: 'Operations',
    plate: 'csg',
    live: 'reconstruction',
    lede: 'Fit an implicit surface to points with normals and extract its triangle mesh on the CPU.',
    body: [
      'At each grid sample, Crater fits an f64 field from nearby oriented points, breaking equal-distance ties by source index. It extracts the isosurface from six tetrahedra per grid cell. The result approximates the sampled surface and depends on grid resolution, normal orientation and the available point support.',
      'A neighbour-visit limit can end reconstruction with a work-limit error. The result includes a topology audit and the source samples contributing to its vertices and triangles.',
      'Choose Sphere or Open sheet to change the input points and normals. The Grid control changes the number of field samples on each axis. The dots mark the supplied positions and the boundary-edge count comes from the reconstructed mesh.',
    ],
    cpuCode: `use crater::pointcloud_reconstruction::{reconstruct_oriented_point_cloud, PointCloudReconstructionOptions};

let options = PointCloudReconstructionOptions { resolution: [16; 3], ..Default::default() };
let result = reconstruct_oriented_point_cloud(&samples, options)?;
let boundary_edges = result.topology.boundary_edges;`,
  },
  {
    id: 'icpplane',
    title: 'Point-to-plane registration',
    group: 'Operations',
    data: 'icpplane',
    plate: 'csg',
    live: 'icpplane',
    lede: 'Align a scan to a surface by its tangent planes: point-to-plane ICP with certified closest points and exact tie decisions, on the CPU or the GPU.',
    body: [
      '`register_points_point_to_plane` pairs each sample with its closest point on the target and minimises the distance to that point’s tangent plane: damped 6×6 normal equations, trimmed selection, robust weights and a trust region, until the step or error converges. The plane comes from interpolated vertex normals where the target has them, and from the facet’s exact geometric normal otherwise.',
      'A prepared CPU target reuses the search hierarchy across scans and can start each closest-point search from the preceding correspondence.',
      '`PointToPlaneIcpOptions::solve` picks the system each update solves: `PointToPlaneSolve::V1WorldOrigin`, the default, or the opt-in `V2CentredRows`, which builds the rows about the weighted mean of the scan so that a scan far from the origin still converges, in every mode.',
      'On the GPU, natively, the loop goes out in pipelined chunks and stops encoding once the run has converged (in browsers it is one submission), with one readback of the result. Every closest-triangle decision is the CPU’s, ties included: f32 distances with rigorous error bounds decide where they separate, and the remaining near-ties replay the CPU’s f64 routine operation for operation. The transform agrees with the CPU’s within 1e-4, with the same termination and iteration count.',
      'Batches register many scans against one prepared surface in the same dispatches; each result equals its own single run, bit for bit.',
    ],
    notes: [
      'A one-shot CPU registration builds the target’s closest-triangle tree for each call. Prepare a target to reuse that tree across registrations. GPU modes use their own search structure.',
    ],
    modes: {
      cpu: {
        best: 'Single registrations of small scans, and the reference result.',
        code: `use crater::registration::{register_points_point_to_plane, PointToPlaneIcpOptions};

let fit = register_points_point_to_plane(&scan, &target, PointToPlaneIcpOptions::default())?;
let pose = fit.transform;`,
      },
      emit: {
        best: 'Registrations whose pose drives host code, and batches of scans.',
        code: `use crater::{vertex_normals, VertexNormalWeighting};

let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&target)?;
let normals = vertex_normals(&target, VertexNormalWeighting::Area); // one per target vertex
let mut icp = query.prepare_point_to_plane_icp(Some(&normals), &scan, PointToPlaneIcpOptions::default())?;
let fit = icp.run().await?;`,
      },
      resident: {
        best: 'Poses consumed on the GPU: tracking overlays, previews.',
        code: `let mut run = icp.submit_resident()?;
run.wait().await?;
// the pose stays in run.state_buffer()`,
      },
    },
  },
  {
    id: 'collision',
    title: 'Collision pairs',
    group: 'Operations',
    data: 'collision',
    plate: 'csg',
    live: 'collision',
    lede: 'Every pair of intersecting triangles between two posed meshes, complete and sorted.',
    body: [
      '`MeshCollider` prepares a mesh once. Its `colliding_pairs` query returns every colliding triangle pair between two posed meshes, using an f64 contact test with a tolerance relative to model size. The preview highlights these pairs.',
      '`colliding_pairs_resident` returns sorted pairs in a device buffer. If the GPU cannot certify every pair, the query returns the exact CPU list in `Cpu`.',
      'Use `trace_intersection` for two prepared instances or `trace_self_intersection` for one mesh. Each graph joins segments into paths and records the source triangle pair, features and barycentric coordinates at each point. With zero proximity tolerances and equal instance transforms, either incident triangle identifies the same transverse crossing on a shared edge. Coplanar and degenerate contacts use the tolerance path.',
      'Curve tracing and cutting meshes along the curves run on the CPU.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes and one-off checks.',
        code: `use crater::{CollisionOptions, MeshCollider};

let a = MeshCollider::new(&part);
let b = MeshCollider::new(&fixture);
let pairs = a.instance(pose_a)?.colliding_pairs(b.instance(pose_b)?, CollisionOptions::default());`,
      },
      emit: {
        best: 'Inspecting the complete pair list on the host.',
        code: `use crater::gpu_collision::CollisionPairOutput;

let device = GpuMeshDevice::request().await?;
let mut collision = device.prepare_collision(&a, &b)?;
let result = collision.colliding_pairs_resident(
    a.instance(pose_a)?, b.instance(pose_b)?, CollisionOptions::default(),
).await?;
let pairs = match result {
    CollisionPairOutput::Resident(r) => r.download().await?,
    CollisionPairOutput::Cpu(pairs) => pairs,
};`,
      },
      resident: {
        best: 'Highlighting the intersecting triangles.',
        code: `let result = collision.colliding_pairs_resident(
    a.instance(pose_a)?, b.instance(pose_b)?, CollisionOptions::default(),
).await?;
if let CollisionPairOutput::Resident(r) = result {
    bind(r.buffer());
}`,
      },
    },
  },
  {
    id: 'offset',
    title: 'Offset check',
    group: 'Operations',
    data: 'offset',
    plate: 'remesh',
    live: 'offset',
    lede: 'Move a surface along its normals, and know exactly whether the result runs into itself.',
    body: [
      '`PreparedMeshOffset::apply` moves every vertex along its area-weighted normal, a polygonal offset rather than the Euclidean one, then runs an exact embedding check: with Shewchuk’s adaptive predicates and no tolerance, it decides whether the output’s triangles meet only in the corners and edges they share. `DiagnoseExact` (the default) lists every crossing, touching contact, shared-corner overlap, fold and coincident facet; `RejectExact` returns the first as an error.',
      'Use `try_prepare_certified_surface_gpu` for contact-free results or `try_prepare_contact_surface_gpu` to include exact contacts. If preparation or the offset returns `None`, call `apply` on the CPU.',
    ],
    modes: {
      cpu: {
        best: 'The complete reference mesh and report.',
        code: `use crater::offset::{MeshOffsetOptions, OffsetOperation, PreparedMeshOffset};

let offset = PreparedMeshOffset::new(&mesh, MeshOffsetOptions::default())?;
let result = offset.apply(OffsetOperation::Surface { distance: 0.01 })?;`,
      },
      emit: {
        best: 'Reading the packed mesh and report on the host.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = offset.try_prepare_certified_surface_gpu(&device)?;
if let Some(plan) = &mut gpu
    && let Some(result) = plan.try_surface(0.01).await?
{
    let words = result.read_words().await?;
}`,
      },
      resident: {
        best: 'Using the offset and report on the GPU.',
        code: `if let Some(plan) = &mut gpu
    && let Some(result) = plan.try_surface(0.01).await?
{
    bind(result.buffer());
}`,
      },
    },
  },
  {
    id: 'similarity',
    title: 'Similarity registration',
    group: 'Operations',
    data: 'similarity',
    plate: 'remesh',
    live: 'similarity',
    lede: 'Align a scan to a surface when its size is unknown as well: point-to-surface ICP that solves for rotation, translation and one uniform scale.',
    body: [
      '`register_points_similarity_to_surface` iterates certified closest points on the target, trimmed selection with robust weights and a closed-form similarity fit, until the step or the error converges or the iteration limit is reached. The transform is a proper similarity: one strictly positive uniform scale, a rotation without reflection, and a translation. The result is that transform and a report with the final scale and the termination reason.',
      'Scale bounds apply to the composed transform, not to a single step. With `ScaleBoundHandling::Reject` (the default) a fit outside the bounds returns `ScaleOutsideBounds`; `Clamp` clamps to the nearest bound and records it. Step convergence also requires the scale step to settle, within `scale_tolerance`.',
      'The GPU runs the same loop in f32 against a prepared mesh query; validation, sampling and errors are the CPU’s. Its transform agrees with the CPU’s within 1e-4, and the scale bounds behave the same way. Each iteration’s closest-point search starts from the distance to the sample’s previous closest point, which only prunes the search: the closest points are the ones an unseeded search finds. The GPU report carries every iteration but no per-sample provenance.',
    ],
    modes: {
      cpu: {
        best: 'Single registrations of small point sets, and the reference report with per-sample provenance.',
        code: `use crater::similarity_registration::{register_points_similarity_to_surface, SimilarityIcpOptions};
use crater::MeshQuery;

let query = MeshQuery::new(&target);
let fit = register_points_similarity_to_surface(&scan, &query, SimilarityIcpOptions::default())?;
let (pose, scale) = (fit.transform, fit.report.final_scale);`,
      },
      emit: {
        best: 'Registrations whose pose and scale drive host code.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&target)?;
let mut icp = query.prepare_similarity_icp(&scan, SimilarityIcpOptions::default())?;
let fit = icp.run().await?;`,
      },
      resident: {
        best: 'Poses and scales consumed on the GPU: tracking overlays, previews.',
        code: `let mut run = icp.submit_resident()?;
run.wait().await?;
// rotation, translation and scale stay in run.state_buffer()`,
      },
    },
  },
  {
    id: 'proximity',
    title: 'Mesh proximity',
    group: 'Operations',
    plate: 'csg',
    live: 'proximity',
    lede: 'Measure the gap between two mesh surfaces, locate the closest points, or determine whether two closed solids touch or nest.',
    body: [
      'Prepare each mesh once with `PreparedProximityMesh` and reuse its search tree as the instances move, rotate or scale uniformly. `minimum_distance` returns an unsigned f64 distance and a witness on each surface, with its world position, source triangle and barycentric coordinates.',
      'Set `contact_tolerance` to classify gaps up to and including that distance as contact. A positive finite tolerance tests the original transformed triangles against the exact threshold. It leaves the reported distance and witnesses unchanged. The ordinary f64 minimum can differ from the correctly rounded value.',
      'Choose `minimum_distance_exact` when you need the correctly rounded minimum. It evaluates the original f32 vertices and coefficients of the validated similarity transforms, including reflections, then independently rounds the gap, squared gap, world positions and barycentric coordinates to f64. Equal minima choose the smallest source face ID on the first mesh, then on the second. At a large world offset, two distinct closest points can round to the same displayed position.',
      'For closed, consistently oriented solids, `signed_separation` returns a positive exterior gap, zero for surface contact within tolerance, or a negative gap for nesting. The result retains the unsigned witnesses. Open surfaces, invalid solid topology and ambiguous winding return an indeterminate signed result. The topology check alone cannot rule out geometric self-intersections.',
      'In the preview, move the small cube through the wire cube to see the closest points. Exact minimum also shows their source face IDs. All three queries run on the CPU through WebAssembly. The performance table covers `minimum_distance` and `signed_separation`.',
    ],
    cpuCode: `use crater::proximity::{PreparedProximityMesh, ProximityOptions};

let a = PreparedProximityMesh::new(&part)?;
let b = PreparedProximityMesh::new(&fixture)?;
a.prepare_signed_separation()?;
b.prepare_signed_separation()?;
let moving = a.instance(pose_a)?;
let fixed = b.instance(pose_b)?;
let options = ProximityOptions { contact_tolerance: clearance, ..Default::default() };
let nearest = moving.minimum_distance(fixed, options)?;
let within_clearance = nearest.has_surface_contact();
let exact = moving.minimum_distance_exact(fixed, options)?;
let faces = (exact.witness_a.triangle, exact.witness_b.triangle);
let solid = moving.signed_separation(fixed, options)?;`,
  },
  {
    id: 'fidelity',
    title: 'Sampled surface fidelity',
    group: 'Operations',
    data: 'fidelity',
    plate: 'distance',
    live: 'fidelity',
    lede: 'How far one surface is from another: sampled Chamfer mean and RMS distances, with lower and upper bounds on the directed Hausdorff distance.',
    body: [
      '`sampled_directed_surface_fidelity` splits each source triangle into n² equal-area strata, samples each centroid and measures its distance to the target. The Chamfer mean and RMS are area-weighted estimates of the surface integrals.',
      'The Hausdorff interval comes from the same samples: the largest sampled distance is the lower bound, and adding the source covering radius, the longest source edge over n, gives the upper bound. `sampled_symmetric_surface_fidelity` evaluates both directions and keeps each direction’s values.',
      'On the GPU, `prepare_sampled_fidelity` builds the CPU’s samples and weights once, in f64. Each evaluation is a closest-point pass over the samples and a reduction on the device, one direction per prepared pair. Sample counts equal the CPU’s; the area, mean, RMS and both Hausdorff bounds agree with the CPU within 2e-5 relative.',
    ],
    modes: {
      cpu: {
        best: 'Single comparisons of small meshes, both directions at once, and the f64 reference.',
        code: `use crater::proximity::{sampled_directed_surface_fidelity, SurfaceFidelityOptions};
use crater::MeshInstance;

let source = MeshInstance::new(&simplified);
let target = MeshInstance::new(&original);
let fidelity = sampled_directed_surface_fidelity(source, target, SurfaceFidelityOptions::default())?;
let mean = fidelity.sampled_chamfer_mean_distance;
let upper = fidelity.hausdorff.covering_upper_bound;`,
      },
      emit: {
        best: 'Checking large meshes against a reference, with the values read by host code: simplification, remeshing, reconstruction.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_mesh_query(&original)?;
let mut gpu = query.prepare_sampled_fidelity(&simplified, 1)?;
let fidelity = gpu.evaluate_resident()?.download().await?;
let rms = fidelity.sampled_chamfer_root_mean_square_distance;`,
      },
      resident: {
        best: 'Error totals a GPU pipeline reads next, and many pairs in one submission.',
        code: `let mut totals = gpu.evaluate_resident()?;
totals.wait_retain().await?;
bind(totals.buffer()); // weighted sums and the maximum distance`,
      },
    },
  },
  {
    id: 'split',
    title: 'Plane splitting',
    group: 'Operations',
    data: 'split',
    plate: 'slice',
    live: 'split',
    lede: 'Split a mesh by a plane into the part on each side, with the cut contour and, on request, caps.',
    body: [
      '`split_mesh_by_plane` returns a `PlaneSplit`: the negative and the positive side, each a mesh (or none when that side is empty) with the source of every triangle, and the contour the two sides share. Vertex attributes and materials follow the triangles. Open and non-manifold inputs are accepted and keep their topology.',
      'With `PlaneSplitOptions::cap` both sides are closed along the cut. Capping is strict: it needs a closed manifold source, simple closed contours that do not nest, no tangent or coplanar ambiguity, and a zero tolerance band; otherwise the call returns `SliceError::CannotCap`.',
      '`split_complete` keeps both meshes, triangle provenance and the contour on the GPU for certified uncapped cuts without attributes. It returns `Host` when it needs the CPU splitter.',
    ],
    modes: {
      cpu: {
        best: 'One-off splits, capped cuts and meshes with attributes.',
        code: `use crater::{split_mesh_by_plane, PlaneSplitOptions, SlicePlane};

let plane = SlicePlane::from_vec3(point, normal)?;
let split = split_mesh_by_plane(&mesh, plane, PlaneSplitOptions::default())?;
let (below, above) = (split.negative.mesh, split.positive.mesh);`,
      },
      emit: {
        best: 'Using both halves and the contour on the host.',
        code: `${device}
let mut splitter = device.prepare_split_meshes(&asset)?;
let settings = PlaneSplitOptions::default();
let split = splitter.split_complete(&asset, plane, settings).await?
    .download().await?;`,
      },
      resident: {
        best: 'Drawing the split meshes and their shared contour.',
        code: `use crater::gpu_split::GpuPlaneSplitOutput;

let split = splitter.split_complete(&asset, plane, settings).await?;
if let GpuPlaneSplitOutput::Resident(cut) = split {
    let [below, above] = cut.sides();
    bind(&below.positions, &below.triangles);
    bind(&above.positions, &above.triangles);
    bind(cut.contour_buffers());
}`,
      },
    },
  },
  {
    id: 'obb',
    title: 'Oriented bounds',
    group: 'Operations',
    data: 'obb',
    plate: 'remesh',
    live: 'obb',
    lede: 'An oriented bounding box of a point set or a mesh’s vertices: axis-aligned, principal axes, or the smallest box over every hull facet frame.',
    body: [
      '`PreparedOrientedBounds` prepares a point set once and answers three methods. `BoundsMethod::AxisAligned` is the world-axis box, `PrincipalAxes` the box in the covariance frame, and `HullFacetFrames` searches every frame whose third axis is a convex-hull facet normal and whose first axis is one of that facet’s edges. That search also evaluates the axis-aligned and principal-axes frames, so its box is never larger than either.',
      '**Principal axes (PCA).** For the box alone, call `pca_box_geometry(&points)` on the CPU. It fits the covariance axes and accounts for rounding in the returned centre, axes and half extents. The Principal axes option in the preview runs this fit.',
      'The prepared result is an `OrientedBox`: centre, three unit axes and half extents in f64, with volume, surface area and footprint area, the frame it came from, and the input point that attains each of the six support extremes. Triangle incidence is ignored, so open, non-manifold and degenerate meshes are bounded the same way.',
      'For solid point sets the GPU evaluates the prepared frames and returns the winning box, including its support points. Preparation returns `None` for lower-dimensional inputs.',
    ],
    modes: {
      cpu: {
        best: 'Small point sets, the axis-aligned and principal-axes boxes, and the reference result.',
        code: `use crater::oriented_bounds::{BoundsMethod, FacetFrameOptions, PreparedOrientedBounds};

let prepared = PreparedOrientedBounds::from_points(&points)?; // &[[f32; 3]]
let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
let obb = prepared.bounds(method)?;
let (center, axes, half) = (obb.center, obb.axes, obb.half_extents);`,
      },
      emit: {
        best: 'Reading the box and its six support points.',
        code: `let device = GpuMeshDevice::request().await?;
let gpu = prepared.prepare_solid_bounds_gpu(method, &device).await?;
let obb = match &gpu {
    Some(plan) => plan.submit()?.read().await?,
    None => prepared.bounds(method)?,
};`,
      },
      resident: {
        best: 'Testing or drawing the box on the GPU.',
        code: `if let Some(plan) = &gpu {
    let obb = plan.submit()?;
    obb.wait().await?;
    bind(obb.buffer());
}`,
      },
    },
  },
  {
    id: 'radius',
    title: 'Radius outliers',
    group: 'Operations',
    data: 'radius',
    plate: 'csg',
    live: 'radius',
    lede: 'Count, for every sample of a point cloud, the other samples within a radius; samples with too few neighbours are outliers.',
    body: [
      '`classify_radius_outliers` counts for each sample the other samples at or inside the radius and flags those below `minimum_neighbors`. It returns the count of every sample with the inlier and outlier index lists. Exact duplicates count as neighbours; the sample itself does not.',
      '`PreparedPointCloudFilters::prepare_radius` builds the index for one radius once; its `classify` then answers any neighbour threshold. `retain_radius_inliers` returns the filtered cloud in source order, with the indices it kept and removed.',
      'On the GPU, the cloud’s tree is already on the device and is its own query set, so a call uploads only the radius. Every pair is screened in f32 against two certified thresholds, and a pair between them is recomputed in software binary64 in the CPU’s operation order, so every count equals the CPU’s bit for bit. The GPU returns the counts, one per sample in source order; compare them with your minimum to get the outliers.',
    ],
    modes: {
      cpu: {
        best: 'Small clouds, and the inlier and outlier lists in one call.',
        code: `use crater::pointcloud_filters::{classify_radius_outliers, RadiusOutlierOptions};

let result = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(0.05, 4))?;
let keep = result.inlier_indices;`,
      },
      emit: {
        best: 'Large scans whose counts feed host code: filtering before reconstruction or registration.',
        code: `let device = GpuMeshDevice::request().await?;
let query = device.prepare_point_cloud_query(&cloud)?;
let mut counts = query.prepare_radius_counts()?;
let neighbors = counts.count_emit(0.05)?.download().await?; // Vec<u32>, one per sample`,
      },
      resident: {
        best: 'Scan viewers that hide sparse samples live, straight from the device.',
        code: `let mut run = counts.count_resident(0.05)?;
run.wait_retain().await?;
bind(run.buffer()); // one u32 per sample`,
      },
    },
  },
  {
    id: 'deformation',
    title: 'Harmonic deformation',
    group: 'Operations',
    data: 'deformation',
    plate: 'remesh',
    live: 'deformation',
    lede: 'Move a few handle vertices and let the rest of the mesh follow a harmonic displacement field.',
    body: [
      '`PreparedMeshDeformation` builds the mesh’s weighted edge graph once. `deform` then takes handles, each a vertex and its target position, and solves for the displacement of the free vertices that minimises the weighted sum of squared displacement differences across edges. Handles are hard constraints and land exactly on their targets.',
      'Connectivity, vertex order, vertex channels and materials are preserved exactly, and open, non-manifold or degenerate meshes are accepted as they are, or rejected by policy. This is harmonic deformation, not as-rigid-as-possible: translations and smooth pulls propagate naturally, while sparse handles under a large rotation can shear local detail.',
      'The CPU solve is a Jacobi-preconditioned conjugate gradient in f64, repeatable on any thread count. The GPU runs the same iteration in double-f32; the CPU builds the system and assembles the result with the same rounding to f32. For fewer than 2,048 active free vertices the standard solver uses CPU. The preview uses `small_harmonic_solver` on the GPU for these systems.',
    ],
    notes: [
      '**Iteration limit.** The solve stops at the residual tolerance or after `maximum_iterations`, whichever comes first. The report gives `converged`, `completed_iterations` and the final residual in every mode; raise the limit when a large mesh must converge fully.',
    ],
    agreement: '**GPU modes within tolerance.** The GPU solves in double-f32; positions agree with the CPU’s within 2e-6, with the same convergence.',
    modes: {
      cpu: {
        best: 'Small meshes and the reference result.',
        code: `use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, PreparedMeshDeformation,
};

let prepared = PreparedMeshDeformation::new(&mesh, MeshDeformationOptions::default())?;
let handles = [DeformationHandle { vertex: 12, target: [0.2, 1.0, 0.0] }];
let constraints = DeformationConstraints { handles: &handles, free_vertices: None };
let deformed = prepared.deform(constraints)?.mesh;`,
      },
      emit: {
        best: 'Large meshes whose deformed result feeds host code: export, simulation, the next operation.',
        code: `let device = GpuMeshDevice::request().await?;
let mut solver = device.prepare_deformation_solver()?;
let run = prepared.deform_resident(constraints, &mut solver).await?;
let deformed = run.download().await?.mesh;`,
      },
      resident: {
        best: 'GPU pipelines that read the displacement field on the device.',
        code: `let run = prepared.deform_resident(constraints, &mut solver).await?;
if let Some(displacements) = run.displacement_buffer() {
    bind(displacements); // one row per free vertex
}`,
      },
    },
  },
  {
    id: 'neighbourhoods',
    title: 'Euclidean vertex neighbourhoods',
    group: 'Operations',
    data: 'neighbourhoods',
    plate: 'remesh',
    live: 'neighbourhoods',
    lede: 'For every vertex of a mesh, the vertices within a Euclidean radius.',
    body: [
      '`VertexNeighborhoodIndex` is built once from a mesh, without welding or changing it. `all_euclidean_neighborhoods` then returns, for every vertex, the vertices within the radius, sorted by index, each with its f64 distance. Membership is by straight-line distance alone: a vertex inside the ball counts whether or not mesh edges connect it to the centre.',
      'Rows are packed: `neighbor_vertices` and `distances` return one vertex’s row without copying. `NeighborhoodLimits` bounds the output; a result over the limit is an error, never a partial result.',
      'The GPU packs rows of vertex IDs. The CPU checks pairs near the radius in f64. Long rows may be unsorted on the GPU. `download` returns sorted rows.',
    ],
    modes: {
      cpu: {
        best: 'Small meshes, and rows with their f64 distances.',
        code: `use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};

let limits = NeighborhoodLimits::default();
let index = VertexNeighborhoodIndex::new(&mesh, limits)?;
let settings = NeighborhoodOptions::default();
let balls = index.all_euclidean_neighborhoods(radius, settings, limits)?;
let (ids, distances) = (balls.neighbor_vertices(v), balls.distances(v));`,
      },
      emit: {
        best: 'Reading neighbour IDs on the host.',
        code: `let device = GpuMeshDevice::request().await?;
let mut gpu = index.prepare_gpu_euclidean(&device)?;
let rows = index
    .all_euclidean_neighbor_ids_gpu_resident(&mut gpu, radius, settings, limits)
    .await?
    .download().await?;
let ids = rows.neighbor_vertices(v);`,
      },
      resident: {
        best: 'Neighbour rows a GPU pass reads next, without a download.',
        code: `let resident = index
    .all_euclidean_neighbor_ids_gpu_resident(&mut gpu, radius, settings, limits)
    .await?;
if let Some((row_offsets, word_offsets, packed_rows)) = resident.buffers() {
    bind(row_offsets, word_offsets, packed_rows);
}`,
      },
    },
  },
  {
    id: 'domains',
    measurement: 'domains-current',
    title: 'Per-side domains',
    group: 'Operations',
    plate: 'csg',
    live: 'domains',
    lede: 'Identify the volume on either side of each triangle and extract its boundary shell.',
    body: [
      'Split intersecting surfaces along shared edges before labeling domains. `arrange_mesh_intersection` splits two meshes and records source vertices and faces. `arrange_self_intersection` preserves separate sheets and identifies coincident contacts.',
      'With identical transforms and zero proximity tolerances, transverse cuts use exact predicates and constrained triangulation. Verify that boundaries still match after coordinates round to f32.',
      '`forward` labels the domain behind a face and retains its winding. `reversed` labels the domain in front. Domain IDs are local to each result.',
    ],
    cpuCode: `use crater::{decompose_mesh_domains, MeshDomainOptions};

let domains = decompose_mesh_domains(&arrangement, MeshDomainOptions::default())?;
if let Some(sides) = domains.face_domains(face_id) {
    let shell = domains.domain_shell(sides.forward)?;
    let boundary = shell.mesh;
}`,
  },
  {
    id: 'construction',
    title: 'Construction',
    group: 'Operations',
    plate: 'remesh',
    live: 'construction',
    measurement: 'primitive-current',
    lede: 'Procedural meshes with validated parameters: cube, sphere, cylinder, cone, capsule, torus, plane, tube, extrusion and revolution.',
    body: [
      'Use `primitives::cube` and `primitives::uv_sphere` for plain indexed geometry. A UV sphere needs at least three longitude segments and two latitude rings.',
      'The `generators` module supports normals, texture coordinates and a material ID. Cylinders, cones, capsules and tori use the Y axis. Planes lie in XZ. `tube_along_polyline` follows a 3D path, `extrude_polygon` extrudes a simple polygon, and `revolve_profile` turns `[radius, y]` pairs around Y.',
      'Use `CapMode` to open or close the ends. Invalid parameters return a typed `GeneratorError`.',
    ],
    cpuCode: `use crater::generators::{cylinder, revolve_profile, tube_along_polyline, CylinderOptions, RevolveOptions, TubeOptions};
use crater::primitives;

let block = primitives::cube(2.0)?;
let rod = cylinder(CylinderOptions { radius: 0.2, height: 3.0, ..Default::default() })?;
let pipe = tube_along_polyline(&path, TubeOptions::default())?; // &[[f32; 3]]
let vase = revolve_profile(&profile, RevolveOptions::default())?; // [radius, y] pairs`,
  },
  {
    id: 'interchange',
    title: 'Interchange',
    group: 'Operations',
    plate: 'remesh',
    live: 'interchange',
    lede: 'Import and export OBJ, PLY (ASCII and binary), STL (ASCII and binary) and a lossless native container, with a report of everything kept, dropped or changed.',
    body: [
      '`import_mesh` reads a byte slice in a given `MeshFileFormat`, or detects the format itself (`detect_mesh_format`), and returns the mesh with a `MeshImportReport`: source and output counts, the channels it preserved, the topology of the result, materials, warnings, and provenance from every output vertex and triangle back to the file.',
      'For triangular OBJ files without UV or normal streams, the reader preserves source position order, unused vertices, vertex colours and the first source corner for each used vertex. With UVs or normals, it indexes each distinct combination of corner attributes.',
      'Import does not assume a closed manifold: open surfaces, duplicate facets and edges of any incidence are kept and described in the report. Parsing is strict about malformed numbers and references, and every lossy choice is an explicit policy: incomplete normal, texture-coordinate or colour channels are rejected or dropped with a warning; polygons are ear-clipped, fanned or rejected; STL facets stay a triangle soup or are welded where all three coordinates match bit for bit.',
      '`export_mesh` writes deterministically and reports which channels the format kept and which it dropped. OBJ and PLY carry normals, texture coordinates, colours and materials; STL carries triangles only; the checksummed native container keeps every channel without loss. Select it with `MeshFileFormat::CraterBinary`. The reader accepts both the original and current container headers. `MeshIoLimits` bounds input and output bytes, working memory and vertex and triangle counts before anything is allocated.',
    ],
    cpuCode: `use crater::mesh_io::{export_mesh, import_mesh, MeshExportOptions, MeshFileFormat, MeshImportOptions};

let imported = import_mesh(&bytes, None, MeshImportOptions::default())?; // format detected
let mesh = imported.mesh;
let ply = export_mesh(&mesh, MeshFileFormat::PlyBinaryLittleEndian, MeshExportOptions::default())?;
std::fs::write("part.ply", &ply.bytes)?;`,
  },
  {
    id: 'triangulation',
    title: 'Triangulation',
    group: 'Operations',
    plate: 'remesh',
    live: 'triangulation',
    lede: 'Triangulate polygons with holes and point sets on the CPU using exact predicates, or refine a mesh to meet angle and area bounds.',
    body: [
      '`triangulate_planar_polygon` takes one array of f64 positions. Index rings define the outer boundary and each hole, and pairs of vertex indices can specify additional constrained edges. The result preserves those edges and returns counter-clockwise triangles with source provenance for each vertex, triangle and edge. Choose Contour in the preview and change Holes to see the triangulated domain.',
      'For a polygon with holes, if adjacent triangles share an exact circumcircle, the lowest input vertex index anchors a fan within each tied cell. Ring edges and other constrained segments bound these cells. This gives the same diagonals across thread counts. Orientation and in-circle tests use adaptive exact predicates on the original f64 coordinates.',
      'Crater normalises ring winding and returns typed errors for self-intersections and degenerate rings. `PlanarTopologyDiagnostics` reports boundary and constraint counts, manifoldness and the difference between domain and triangle area.',
      '`triangulate_delaunay_points` builds the Delaunay triangulation of a 2D point set; exact duplicate sites are rejected, or merged with their source indices kept. `refine_planar_polygon` adds Steiner points until a minimum angle and an optional maximum triangle area are met, and returns a `PlanarQualityCertificate` measured on the output.',
      '`PolygonSoup64::triangulate` triangulates independent 3D faces with f64 positions on the CPU. Each output triangle retains its source face, corner indices and any supplied material ID. Choose N-gon soup in the preview to try separate concave faces.',
    ],
    cpuCode: `use crater::triangulation::{
    refine_planar_polygon, triangulate_delaunay_points, triangulate_planar_polygon, PlanarPolygon,
};

let polygon = PlanarPolygon {
    vertices: vec![[0., 0.], [4., 0.], [4., 4.], [0., 4.],
                   [1., 1.], [1., 3.], [3., 3.], [3., 1.]],
    outer: vec![0, 1, 2, 3],
    holes: vec![vec![4, 5, 6, 7]],
    constraints: vec![],
};
let cdt = triangulate_planar_polygon(&polygon)?;
assert_eq!(cdt.triangles.len(), 8);
let refined = refine_planar_polygon(&polygon)?;
let delaunay = triangulate_delaunay_points(&polygon.vertices)?;`,
  },
];

pages.push(creditsPage);

/** A separate method on the same page, with its own measurements and supported modes. */
export const fittedSimplification: DocPage = {
  ...pages.find(p => p.id === 'simplify')!,
  data: 'simplifySurface',
  body: [
    'Fit vertex positions to the original surface on eligible closed meshes. Both calls return a host mesh.',
  ],
  modes: {
    cpu: {
      best: 'Return a fitted mesh and its collapse report.',
      code: `let target = crater::SimplifyTarget::TriangleRatio(0.5);
let lod = mesh.simplified_surface(target)?.mesh;`,
    },
    emit: {
      best: 'Check vertex links on the GPU and finish the same fit on the CPU.',
      code: `let device = GpuMeshDevice::request().await?;
let asset = device.prepare_mesh(&mesh)?;
let mut fit = device.prepare_surface_simplifier(&asset, &mesh)?;
let lod = fit.simplify_async(&asset, target).await?.mesh;`,
    },
  },
};
