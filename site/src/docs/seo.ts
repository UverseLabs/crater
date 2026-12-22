// What a docs page is called in search results and tabs. The page itself keeps
// its short name; people search for the task ("fill holes in a mesh"), not for
// our menu label. Every operation needs an entry: `searchTitle` throws without.
const TITLES: Record<string, string> = {
  overview: 'Getting started with Crater, a Rust mesh library',
  modes: 'CPU or GPU? Choosing a mode for mesh processing',
  exactness: 'Exact predicates and what each mesh operation guarantees',
  credits: 'Credits: 3D models and references',
  booleans: 'Mesh Booleans in Rust: union, difference, intersection',
  segmentation: 'Mesh segmentation by sharp edges in Rust',
  geodesic: 'Geodesic distance on a mesh, from any number of sources',
  slice: 'Slice a mesh with a plane in Rust: closed contours',
  cleanup: 'Weld vertices and clean up a mesh in Rust',
  orientation: 'Fix flipped normals: orient mesh faces in Rust',
  distance: 'Mesh to distance field (SDF) on CPU and GPU',
  minkowski: 'Convex Minkowski sum and difference in Rust',
  levelset: 'Isosurface extraction from a scalar field in Rust',
  crease: 'Find sharp edges of a mesh by angle in Rust',
  components: 'Connected components of a mesh in Rust',
  adjacency: 'Mesh edge and face adjacency in Rust',
  sampling: 'Sample points on a mesh surface, uniformly by area',
  rays: 'Ray-mesh intersection in Rust, on CPU and GPU',
  closest: 'Closest point on a mesh in Rust, on CPU and GPU',
  signed: 'Signed distance to a mesh and point-in-mesh tests',
  refit: 'Ray queries on deforming meshes: BVH refit in Rust',
  knn: 'k nearest neighbours in a point cloud, CPU and GPU',
  normals: 'Estimate point cloud normals with PCA in Rust',
  subdivision: 'Loop subdivision in Rust, on CPU and GPU',
  midpoint: 'Midpoint mesh subdivision in Rust',
  meshops: 'Copy, extract and merge meshes in Rust',
  smoothing: 'Laplacian and Taubin mesh smoothing in Rust',
  curvature: 'Mean and Gaussian curvature of a mesh in Rust',
  angledefects: 'Discrete Gaussian curvature: angle defects',
  measure: 'Mesh volume and surface area in Rust',
  facenormals: 'Compute face normals of a mesh in Rust',
  vertexnormals: 'Compute smooth vertex normals in Rust',
  exactgeodesic: 'Exact geodesic distance and shortest path on a mesh',
  simplify: 'Mesh simplification and decimation in Rust',
  remesh: 'Isotropic remeshing in Rust: even triangles',
  repair: 'Mesh repair in Rust: fill holes, fix duplicates',
  voxels: 'Voxel grid downsampling of a point cloud in Rust',
  duplicates: 'Remove duplicate points from a point cloud',
  outliers: 'Statistical outlier removal for point clouds',
  hull: 'Exact 3D convex hull in Rust',
  icp: 'ICP registration in Rust: align a scan to a mesh',
  icpplane: 'Point-to-plane ICP in Rust',
  collision: 'Mesh-mesh collision detection: all triangle pairs',
  offset: 'Mesh offset and self-intersection check in Rust',
  similarity: 'Scale-aware ICP: similarity registration in Rust',
  proximity: 'Minimum distance between two meshes in Rust',
  fidelity: 'Compare two meshes: Chamfer and Hausdorff distance',
  split: 'Split a mesh by a plane and cap the cut in Rust',
  obb: 'Oriented bounding box (OBB) of a mesh in Rust',
  radius: 'Radius outlier removal for point clouds',
  deformation: 'Harmonic mesh deformation with handles in Rust',
  neighbourhoods: 'Radius neighbourhoods of mesh vertices',
  construction: 'Generate primitive meshes in Rust: sphere, torus, tube',
  interchange: 'Read and write STL, OBJ and PLY in Rust',
  reconstruction: 'Point cloud to mesh: surface reconstruction in Rust',
  domains: 'Find the enclosed volumes of a mesh in Rust',
  triangulation: 'Triangulate polygons with holes in Rust',
};

export function searchTitle(id: string, title: string): string {
  const known = TITLES[id];
  if (!known) {
    if (import.meta.env?.DEV || typeof document === 'undefined') throw new Error(`src/docs/seo.ts has no title for the docs page "${id}" (${title})`);
    return `${title} | Crater`;
  }
  return known.includes('Crater') ? known : `${known} | Crater`;
}
