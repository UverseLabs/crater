use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock};

use glam::{Mat4, Vec3};
use xxhash_rust::xxh3::Xxh3;

use crate::{Error, Result, TopologyReport};

/// Stable content identity for immutable mesh data.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshFingerprint(pub(crate) u128);

impl fmt::Debug for MeshFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MeshFingerprint({:032x})", self.0)
    }
}

impl fmt::Display for MeshFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Axis-aligned world-space bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    pub fn include_point(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    pub fn union(self, other: Self) -> Self {
        Self::new(self.min.min(other.min), self.max.max(other.max))
    }

    pub fn intersection(self, other: Self) -> Option<Self> {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        (min.cmple(max).all()).then_some(Self::new(min, max))
    }

    pub fn extent(self) -> Vec3 {
        self.max - self.min
    }

    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn expanded(self, amount: f32) -> Self {
        Self::new(
            self.min - Vec3::splat(amount),
            self.max + Vec3::splat(amount),
        )
    }

    pub fn transformed(self, transform: Mat4) -> Self {
        // Translation-only instances dominate interactive cutter motion and
        // preserve an AABB exactly. Avoid transforming and reducing all eight
        // corners for every BVH node-pair test in that common case.
        if transform.x_axis == glam::Vec4::X
            && transform.y_axis == glam::Vec4::Y
            && transform.z_axis == glam::Vec4::Z
            && transform.w_axis.w == 1.0
        {
            let translation = transform.w_axis.truncate();
            return Self::new(self.min + translation, self.max + translation);
        }
        let mut result = Self::empty();
        for x in [self.min.x, self.max.x] {
            for y in [self.min.y, self.max.y] {
                for z in [self.min.z, self.max.z] {
                    result.include_point(transform.transform_point3(Vec3::new(x, y, z)));
                }
            }
        }
        result
    }
}

/// An immutable indexed triangle mesh.
#[derive(Clone, Debug)]
pub struct Mesh {
    data: Arc<MeshData>,
}

#[derive(Debug)]
struct MeshData {
    vertices: Vec<[f32; 3]>,
    triangles: Cow<'static, [[u32; 3]]>,
    attributes: MeshAttributes,
    triangle_materials: Option<Vec<u32>>,
    fingerprint: OnceLock<MeshFingerprint>,
    bounds: OnceLock<Bounds>,
    sliver_margin: OnceLock<crate::topology::SliverMargin>,
    face_normals_fast_path: OnceLock<bool>,
    #[cfg(not(target_arch = "wasm32"))]
    packed_triangle_geometry: OnceLock<crate::measure::PackedTriangleGeometry>,
    #[cfg(not(target_arch = "wasm32"))]
    structured_triangle_runs: OnceLock<Option<crate::measure::StructuredTriangleRuns>>,
    #[cfg(not(target_arch = "wasm32"))]
    area_vertex_normal_routes: OnceLock<crate::measure::AreaTriangleRoutes>,
}

impl Mesh {
    /// Whether `self` and `other` are clones of one mesh (the same immutable
    /// data), which implies equal contents.
    #[allow(dead_code)]
    pub(crate) fn shares_data(&self, other: &Mesh) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }
}

impl PartialEq for Mesh {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
            || (self.data.vertices == other.data.vertices
                && self.data.triangles == other.data.triangles
                && self.data.attributes == other.data.attributes
                && self.data.triangle_materials == other.data.triangle_materials)
    }
}

/// Optional per-vertex channels retained and interpolated by Surface Boolean.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshAttributes {
    pub normals: Option<Vec<[f32; 3]>>,
    pub tangents: Option<Vec<[f32; 4]>>,
    pub tex_coords_0: Option<Vec<[f32; 2]>>,
    pub colors_0: Option<Vec<[f32; 4]>>,
}

impl Mesh {
    #[doc(hidden)]
    pub fn empty_internal() -> Self {
        let vertices = Vec::new();
        let triangles = Vec::new();
        let attributes = MeshAttributes::default();
        let triangle_materials = None;
        let fingerprint = fingerprint_mesh_data(
            &vertices,
            &triangles,
            &attributes,
            triangle_materials.as_deref(),
        );
        Self::from_data(MeshData {
            vertices,
            triangles: triangles.into(),
            attributes,
            triangle_materials,
            fingerprint: OnceLock::from(fingerprint),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        })
    }

    /// Validates and constructs an indexed triangle mesh.
    pub fn new(vertices: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Result<Self> {
        Self::new_with_attributes(vertices, triangles, MeshAttributes::default(), None)
    }

    /// Validates and constructs a mesh with optional per-vertex channels and
    /// per-triangle material IDs.
    pub fn new_with_attributes(
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        attributes: MeshAttributes,
        triangle_materials: Option<Vec<u32>>,
    ) -> Result<Self> {
        validate_parts(&vertices, &triangles, &attributes, triangle_materials.as_deref(), false)?;
        let fingerprint = fingerprint_mesh_data(
            &vertices,
            &triangles,
            &attributes,
            triangle_materials.as_deref(),
        );
        Ok(Self::from_data(MeshData {
            vertices,
            triangles: triangles.into(),
            attributes,
            triangle_materials,
            fingerprint: OnceLock::from(fingerprint),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        }))
    }

    /// [`Self::new_with_attributes`] with the same validation and errors
    /// (the position and index scans run in parallel on native targets) and
    /// the content hash deferred until [`Self::fingerprint`] is first
    /// called, as for [`Self::from_boolean_output`]. The fingerprint, once
    /// computed, is the same value. Internal (the repair pipeline and its
    /// standalone tests).
    #[doc(hidden)]
    pub fn new_with_attributes_deferred(
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        attributes: MeshAttributes,
        triangle_materials: Option<Vec<u32>>,
    ) -> Result<Self> {
        validate_parts(&vertices, &triangles, &attributes, triangle_materials.as_deref(), true)?;
        Ok(Self::from_data(MeshData {
            vertices,
            triangles: triangles.into(),
            attributes,
            triangle_materials,
            fingerprint: OnceLock::new(),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        }))
    }

    /// Constructs geometry emitted by BoolCompute's own checked builders.
    /// Public constructors validate eagerly; internal Boolean builders already
    /// guarantee finite positions, valid indices, and aligned channels. Their
    /// content hash is deferred until the result is actually reused as input.
    pub(crate) fn from_boolean_output(
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        attributes: MeshAttributes,
        triangle_materials: Option<Vec<u32>>,
    ) -> Self {
        debug_assert!(!vertices.is_empty());
        debug_assert!(!triangles.is_empty());
        debug_assert!(
            triangles
                .iter()
                .flatten()
                .all(|&index| (index as usize) < vertices.len())
        );
        debug_assert!(
            attributes
                .normals
                .as_ref()
                .is_none_or(|values| values.len() == vertices.len())
        );
        debug_assert!(
            attributes
                .tangents
                .as_ref()
                .is_none_or(|values| values.len() == vertices.len())
        );
        debug_assert!(
            attributes
                .tex_coords_0
                .as_ref()
                .is_none_or(|values| values.len() == vertices.len())
        );
        debug_assert!(
            attributes
                .colors_0
                .as_ref()
                .is_none_or(|values| values.len() == vertices.len())
        );
        debug_assert!(
            triangle_materials
                .as_ref()
                .is_none_or(|materials| materials.len() == triangles.len())
        );
        Self::from_data(MeshData {
            vertices,
            triangles: triangles.into(),
            attributes,
            triangle_materials,
            fingerprint: OnceLock::new(),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        })
    }

    /// Decodes device-certified geometry. Validate transferred word ranges
    /// and retain its on-device XXH3-128 content fingerprint eagerly.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn from_decoded_resident_geometry(vertices: Vec<[f32;3]>, triangles: Vec<[u32;3]>, fingerprint:MeshFingerprint)->Result<Self>{
        let attributes=MeshAttributes::default();
        validate_parts(&vertices,&triangles,&attributes,None,false)?;
        let mesh=Self::from_boolean_output(vertices,triangles,attributes,None);
        let _=mesh.data.fingerprint.set(fingerprint);
        Ok(mesh)
    }

    /// Constructs a procedurally generated mesh whose fixed topology and
    /// finite positions were checked by its builder. The fingerprint remains
    /// lazy, just as for internally generated Boolean output.
    pub(crate) fn from_verified_procedural_output(
        vertices: Vec<[f32; 3]>,
        triangles: &'static [[u32; 3]],
    ) -> Self {
        Self::from_data(MeshData {
            vertices,
            triangles: Cow::Borrowed(triangles),
            attributes: MeshAttributes::default(),
            triangle_materials: None,
            fingerprint: OnceLock::new(),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        })
    }

    /// Returns an owned copy with selected source faces reversed in place.
    ///
    /// This operation cannot change vertex/index validity or channel lengths:
    /// the source is already a Mesh and only two corners of each face may be
    /// exchanged. Retain all position/attribute bits and material IDs without
    /// revalidating immutable data. Like other internally generated outputs,
    /// calculate the exact content fingerprint lazily on its first request.
    /// Never inherit orientation-dependent caches or the source fingerprint.
    pub(crate) fn with_winding_flips(&self, flips: &[bool]) -> Self {
        assert_eq!(
            flips.len(),
            self.triangle_count(),
            "winding flip mask must cover every source triangle"
        );
        let triangles = self
            .triangles()
            .iter()
            .zip(flips)
            .map(|(&[a, b, c], &flip)| if flip { [a, c, b] } else { [a, b, c] })
            .collect::<Vec<_>>();
        Self::from_data(MeshData {
            vertices: self.data.vertices.clone(),
            triangles: triangles.into(),
            attributes: self.data.attributes.clone(),
            triangle_materials: self.data.triangle_materials.clone(),
            fingerprint: OnceLock::new(),
            bounds: OnceLock::new(),
            sliver_margin: OnceLock::new(),
            face_normals_fast_path: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            packed_triangle_geometry: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            structured_triangle_runs: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            area_vertex_normal_routes: OnceLock::new(),
        })
    }

    fn from_data(data: MeshData) -> Self {
        Self {
            data: Arc::new(data),
        }
    }

    pub fn vertices(&self) -> &[[f32; 3]] {
        &self.data.vertices
    }

    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.data.triangles
    }

    pub fn attributes(&self) -> &MeshAttributes {
        &self.data.attributes
    }

    pub fn triangle_materials(&self) -> Option<&[u32]> {
        self.data.triangle_materials.as_deref()
    }

    pub fn vertex_count(&self) -> usize {
        self.data.vertices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.data.triangles.len()
    }

    pub(crate) fn face_normals_fast_path(&self) -> Option<bool> {
        self.data.face_normals_fast_path.get().copied()
    }

    pub(crate) fn cache_face_normals_fast_path(&self, eligible: bool) {
        let _ = self.data.face_normals_fast_path.set(eligible);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn packed_triangle_geometry(&self) -> &crate::measure::PackedTriangleGeometry {
        self.data.packed_triangle_geometry.get_or_init(|| {
            crate::measure::PackedTriangleGeometry::new(&self.data.vertices, &self.data.triangles)
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn structured_triangle_runs(
        &self,
    ) -> Option<&crate::measure::StructuredTriangleRuns> {
        self.data
            .structured_triangle_runs
            .get_or_init(|| {
                crate::measure::StructuredTriangleRuns::new(
                    &self.data.vertices,
                    &self.data.triangles,
                )
            })
            .as_ref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn area_vertex_normal_routes(
        &self,
        build: impl FnOnce() -> crate::measure::AreaTriangleRoutes,
    ) -> &crate::measure::AreaTriangleRoutes {
        self.data.area_vertex_normal_routes.get_or_init(build)
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.data.vertices.len() * std::mem::size_of::<[f32; 3]>()
            + self.data.triangles.len() * std::mem::size_of::<[u32; 3]>()
            + attribute_byte_size(&self.data.attributes)
            + self
                .data
                .triangle_materials
                .as_ref()
                .map_or(0, |materials| materials.len() * std::mem::size_of::<u32>())
    }

    pub fn vertex(&self, index: u32) -> Vec3 {
        Vec3::from(self.data.vertices[index as usize])
    }

    pub fn triangle_vertices(&self, index: u32) -> [Vec3; 3] {
        let [a, b, c] = self.data.triangles[index as usize];
        [self.vertex(a), self.vertex(b), self.vertex(c)]
    }

    pub fn bounds(&self) -> Bounds {
        *self.data.bounds.get_or_init(|| {
            if self.data.vertices.is_empty() {
                return Bounds::new(Vec3::ZERO, Vec3::ZERO);
            }
            let mut bounds = Bounds::empty();
            for vertex in &self.data.vertices {
                bounds.include_point(Vec3::from(*vertex));
            }
            bounds
        })
    }

    /// The bounds that prove a transform keeps every triangle clear of the
    /// relative-area test (computed on first use, then kept).
    pub(crate) fn sliver_margin(&self) -> crate::topology::SliverMargin {
        *self
            .data
            .sliver_margin
            .get_or_init(|| crate::topology::SliverMargin::of(self))
    }

    /// Returns the mesh content identity. Publicly constructed inputs compute
    /// it eagerly; internally generated outputs defer it until first
    /// reuse. Every later cache lookup is constant-time.
    pub fn fingerprint(&self) -> MeshFingerprint {
        *self.data.fingerprint.get_or_init(|| {
            fingerprint_mesh_data(
                &self.data.vertices,
                &self.data.triangles,
                &self.data.attributes,
                self.data.triangle_materials.as_deref(),
            )
        })
    }

    /// Whether [`Self::topology_report`] counts `triangle` as degenerate,
    /// and its term of the report's signed volume (the report sums them in
    /// triangle order), for callers that analyze the edges themselves.
    #[doc(hidden)]
    pub fn topology_triangle_terms(&self, triangle: [u32; 3]) -> (bool, f64) {
        let [a, b, c] = triangle;
        (
            crate::topology::triangle_is_degenerate(self, triangle),
            crate::topology::triangle_volume_term(self, a, b, c),
        )
    }

    pub fn topology_report(&self) -> TopologyReport {
        // The same report; large meshes sort their edge uses in parallel.
        #[cfg(not(target_arch = "wasm32"))]
        if self.triangle_count() >= crate::topology::PARALLEL_REPORT_TRIANGLES {
            return TopologyReport::analyze_parallel_sorted(
                self,
                crate::topology::TopologyPool::Global,
            );
        }
        TopologyReport::analyze(self)
    }

    pub fn transformed(&self, transform: Mat4) -> Result<Self> {
        let vertices = self
            .data
            .vertices
            .iter()
            .map(|vertex| transform.transform_point3(Vec3::from(*vertex)).to_array())
            .collect();
        let mut attributes = self.data.attributes.clone();
        let normal_transform = transform.inverse().transpose();
        if let Some(normals) = &mut attributes.normals {
            for normal in normals {
                *normal = normal_transform
                    .transform_vector3(Vec3::from(*normal))
                    .normalize_or_zero()
                    .to_array();
            }
        }
        if let Some(tangents) = &mut attributes.tangents {
            let handedness = transform.determinant().signum();
            for tangent in tangents {
                let direction = transform
                    .transform_vector3(Vec3::new(tangent[0], tangent[1], tangent[2]))
                    .normalize_or_zero();
                *tangent = [
                    direction.x,
                    direction.y,
                    direction.z,
                    tangent[3] * handedness,
                ];
            }
        }
        Self::new_with_attributes(
            vertices,
            self.data.triangles.to_vec(),
            attributes,
            self.data.triangle_materials.clone(),
        )
    }
}

fn attribute_byte_size(attributes: &MeshAttributes) -> usize {
    attributes
        .normals
        .as_ref()
        .map_or(0, |values| values.len() * std::mem::size_of::<[f32; 3]>())
        + attributes
            .tangents
            .as_ref()
            .map_or(0, |values| values.len() * std::mem::size_of::<[f32; 4]>())
        + attributes
            .tex_coords_0
            .as_ref()
            .map_or(0, |values| values.len() * std::mem::size_of::<[f32; 2]>())
        + attributes
            .colors_0
            .as_ref()
            .map_or(0, |values| values.len() * std::mem::size_of::<[f32; 4]>())
}

/// The checks of [`Mesh::new_with_attributes`], in its order. With
/// `parallel` (native targets, large inputs) the position and index scans
/// run in parallel and still report the first offending item.
fn validate_parts(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    attributes: &MeshAttributes,
    triangle_materials: Option<&[u32]>,
    parallel: bool,
) -> Result<()> {
    if vertices.is_empty() {
        return Err(Error::EmptyVertices);
    }
    if triangles.is_empty() {
        return Err(Error::EmptyTriangles);
    }
    let vertex_count = vertices.len();
    let finite = |vertex: &[f32; 3]| Vec3::from(*vertex).is_finite();
    let in_range = |indices: &[u32; 3]| indices.iter().all(|&index| (index as usize) < vertex_count);
    #[cfg(not(target_arch = "wasm32"))]
    let parallel = parallel && vertices.len() + triangles.len() >= 1 << 16;
    #[cfg(target_arch = "wasm32")]
    let parallel = {
        let _ = parallel;
        false
    };
    let (bad_vertex, bad_triangle) = if parallel {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            // Whole blocks are tested without branches; the first failing
            // block is then scanned for its first failing item, which is
            // the index a sequential scan finds.
            const BLOCK: usize = 1 << 13;
            let bad_position = |block: &[[f32; 3]]| {
                block.iter().fold(false, |bad, vertex| {
                    bad | !(vertex[0].is_finite() & vertex[1].is_finite() & vertex[2].is_finite())
                })
            };
            let bad_indices = |block: &[[u32; 3]]| {
                block.iter().fold(false, |bad, indices| {
                    bad | (indices[0] as usize >= vertex_count)
                        | (indices[1] as usize >= vertex_count)
                        | (indices[2] as usize >= vertex_count)
                })
            };
            rayon::join(
                || {
                    vertices
                        .par_chunks(BLOCK)
                        .position_first(|block| bad_position(block))
                        .map(|block| {
                            let start = block * BLOCK;
                            start
                                + vertices[start..]
                                    .iter()
                                    .position(|vertex| !finite(vertex))
                                    .expect("a non-finite vertex in the block")
                        })
                },
                || {
                    triangles
                        .par_chunks(BLOCK)
                        .position_first(|block| bad_indices(block))
                        .map(|block| {
                            let start = block * BLOCK;
                            start
                                + triangles[start..]
                                    .iter()
                                    .position(|indices| !in_range(indices))
                                    .expect("an out-of-range index in the block")
                        })
                },
            )
        }
        #[cfg(target_arch = "wasm32")]
        unreachable!()
    } else {
        (
            vertices.iter().position(|vertex| !finite(vertex)),
            triangles.iter().position(|indices| !in_range(indices)),
        )
    };
    if let Some(index) = bad_vertex {
        return Err(Error::NonFiniteVertex { index });
    }
    if let Some(triangle) = bad_triangle {
        let index = triangles[triangle]
            .into_iter()
            .find(|&index| index as usize >= vertex_count)
            .expect("an out-of-range index");
        return Err(Error::InvalidIndex {
            triangle,
            index,
            vertex_count,
        });
    }
    validate_attribute("normal", attributes.normals.as_deref(), vertex_count)?;
    validate_attribute("tangent", attributes.tangents.as_deref(), vertex_count)?;
    validate_attribute("tex_coords_0", attributes.tex_coords_0.as_deref(), vertex_count)?;
    validate_attribute("color_0", attributes.colors_0.as_deref(), vertex_count)?;
    if let Some(materials) = triangle_materials
        && materials.len() != triangles.len()
    {
        return Err(Error::InvalidTriangleMaterialCount {
            count: materials.len(),
            triangle_count: triangles.len(),
        });
    }
    Ok(())
}

fn validate_attribute<const N: usize>(
    name: &'static str,
    values: Option<&[[f32; N]]>,
    vertex_count: usize,
) -> Result<()> {
    let Some(values) = values else {
        return Ok(());
    };
    if values.len() != vertex_count {
        return Err(Error::InvalidVertexAttributeCount {
            attribute: name,
            count: values.len(),
            vertex_count,
        });
    }
    for (index, value) in values.iter().enumerate() {
        if value.iter().any(|component| !component.is_finite()) {
            return Err(Error::NonFiniteVertexAttribute {
                attribute: name,
                index,
            });
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod plain_fingerprint;

#[cfg(target_arch = "x86_64")]
impl Mesh {
    /// The packed sphere writer has already verified these plain vertices,
    /// generated all indices, and consumed their ordered identity transcript.
    pub(crate) fn from_fingerprinted_sphere(
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        fingerprint: MeshFingerprint,
    ) -> Self {
        let mesh = Self::from_boolean_output(vertices, triangles, Default::default(), None);
        mesh.data
            .fingerprint
            .set(fingerprint)
            .expect("a new mesh has empty identity storage");
        mesh
    }

    /// Populate the same eager identity for the native packed sphere's three
    /// contiguous byte sections. Other representations use the general encoder.
    pub(crate) fn fingerprint_large_plain(&self) -> MeshFingerprint {
        if self.triangle_count() < 8192
            || !std::arch::is_x86_feature_detected!("avx2")
            || self.attributes() != &MeshAttributes::default()
            || self.triangle_materials().is_some()
        {
            return self.fingerprint();
        }
        *self.data.fingerprint.get_or_init(|| {
            let mut counts = [0u8; 16];
            counts[..8].copy_from_slice(&(self.vertex_count() as u64).to_le_bytes());
            counts[8..].copy_from_slice(&(self.triangle_count() as u64).to_le_bytes());
            let parts: [&[u8]; 3] = [
                &counts,
                bytemuck::cast_slice(self.vertices()),
                bytemuck::cast_slice(self.triangles()),
            ];
            // SAFETY: x86-64 stores these padding-free f32/u32 records in
            // little-endian order. The checked CPU provides AVX2 and the face
            // buffer alone exceeds XXH3's long-input threshold.
            MeshFingerprint(unsafe { plain_fingerprint::long128(parts) })
        })
    }
}

fn fingerprint_mesh_data(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    attributes: &MeshAttributes,
    triangle_materials: Option<&[u32]>,
) -> MeshFingerprint {
    let mut hash = Xxh3::new();
    hash.update(&(vertices.len() as u64).to_le_bytes());
    hash.update(&(triangles.len() as u64).to_le_bytes());
    hash_f32_words_le(&mut hash, vertices.as_flattened());
    hash_u32_words_le(&mut hash, triangles.as_flattened());
    if attributes != &MeshAttributes::default() || triangle_materials.is_some() {
        // Preserve fingerprints of position/index-only meshes created by
        // earlier versions while namespacing the extended representation.
        hash.update(b"boolcompute-mesh-attributes-v1");
        hash_attribute(&mut hash, attributes.normals.as_deref());
        hash_attribute(&mut hash, attributes.tangents.as_deref());
        hash_attribute(&mut hash, attributes.tex_coords_0.as_deref());
        hash_attribute(&mut hash, attributes.colors_0.as_deref());
        if let Some(materials) = triangle_materials {
            hash.update(&[1]);
            hash_u32_words_le(&mut hash, materials);
        } else {
            hash.update(&[0]);
        }
    }
    MeshFingerprint(hash.digest128())
}

fn hash_attribute<const N: usize>(hash: &mut Xxh3, values: Option<&[[f32; N]]>) {
    if let Some(values) = values {
        hash.update(&[1]);
        hash_f32_words_le(hash, values.as_flattened());
    } else {
        hash.update(&[0]);
    }
}

// These helpers change update granularity, never the fingerprint byte stream.
// On little-endian targets the initialized f32/u32 words already have exactly
// the scalar to_bits().to_le_bytes()/to_le_bytes() representation. Flattening
// arrays retains row/component order and avoids any generic-array Pod bound.
// The byte view is immutable, padding-free, allocation-free and alignment-safe.
fn hash_f32_words_le(hash: &mut Xxh3, values: &[f32]) {
    #[cfg(target_endian = "little")]
    hash.update(bytemuck::cast_slice(values));
    #[cfg(target_endian = "big")]
    for value in values {
        hash.update(&value.to_bits().to_le_bytes());
    }
}

fn hash_u32_words_le(hash: &mut Xxh3, values: &[u32]) {
    #[cfg(target_endian = "little")]
    hash.update(bytemuck::cast_slice(values));
    #[cfg(target_endian = "big")]
    for value in values {
        hash.update(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::cube;

    // Reference intentionally retains the original per-word streaming algorithm;
    // it must not call either new bulk helper or the production attribute hasher.
    fn scalar_mesh_fingerprint_for_compatibility(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        attributes: &MeshAttributes,
        materials: Option<&[u32]>,
    ) -> MeshFingerprint {
        fn attribute<const N: usize>(hash: &mut Xxh3, values: Option<&[[f32; N]]>) {
            if let Some(values) = values {
                hash.update(&[1]);
                for row in values {
                    for value in row {
                        hash.update(&value.to_bits().to_le_bytes());
                    }
                }
            } else {
                hash.update(&[0]);
            }
        }
        let mut hash = Xxh3::new();
        hash.update(&(vertices.len() as u64).to_le_bytes());
        hash.update(&(triangles.len() as u64).to_le_bytes());
        for row in vertices {
            for value in row {
                hash.update(&value.to_bits().to_le_bytes());
            }
        }
        for triangle in triangles {
            for index in triangle {
                hash.update(&index.to_le_bytes());
            }
        }
        if attributes != &MeshAttributes::default() || materials.is_some() {
            hash.update(b"boolcompute-mesh-attributes-v1");
            attribute(&mut hash, attributes.normals.as_deref());
            attribute(&mut hash, attributes.tangents.as_deref());
            attribute(&mut hash, attributes.tex_coords_0.as_deref());
            attribute(&mut hash, attributes.colors_0.as_deref());
            if let Some(materials) = materials {
                hash.update(&[1]);
                for material in materials {
                    hash.update(&material.to_le_bytes());
                }
            } else {
                hash.update(&[0]);
            }
        }
        MeshFingerprint(hash.digest128())
    }

    fn fingerprint_compatibility_word(index: usize) -> u32 {
        const EXTREMES: [u32; 12] = [
            0,
            0x8000_0000,
            1,
            0x8000_0001,
            0x007f_ffff,
            0x807f_ffff,
            0x0080_0000,
            0x8080_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
        ];
        if index % 17 < EXTREMES.len() {
            EXTREMES[index % 17]
        } else {
            // Keep a broad deterministic set of finite bit patterns, not merely a
            // short repeated byte string that could conceal an ordering mistake.
            (index as u32).wrapping_mul(0x9e37_79b9).rotate_left(11) & 0xff7f_ffff
        }
    }

    fn fingerprint_compatibility_rows<const N: usize>(
        count: usize,
        offset: usize,
    ) -> Vec<[f32; N]> {
        (0..count)
            .map(|row| {
                std::array::from_fn(|axis| {
                    f32::from_bits(fingerprint_compatibility_word(row * N + axis + offset))
                })
            })
            .collect()
    }

    fn fingerprint_compatibility_attributes(count: usize, mask: u32) -> MeshAttributes {
        MeshAttributes {
            normals: (mask & 1 != 0).then(|| fingerprint_compatibility_rows(count, 0)),
            tangents: (mask & 2 != 0).then(|| fingerprint_compatibility_rows(count, 1)),
            tex_coords_0: (mask & 4 != 0).then(|| fingerprint_compatibility_rows(count, 2)),
            colors_0: (mask & 8 != 0).then(|| fingerprint_compatibility_rows(count, 3)),
        }
    }

    #[test]
    fn fingerprint_bulk_words_match_scalar_at_every_stream_buffer_offset() {
        // XXH3's stripe is 64 bytes and stream buffer is 256 bytes. Exhaust all
        // prefix offsets and word counts through the short/buffer transition;
        // include +/-1 words around subsequent large-block boundaries as well.
        let prefix = (0..=255)
            .map(|i| (i as u8).wrapping_mul(29))
            .collect::<Vec<_>>();
        let mut lengths = (0..=80).collect::<Vec<usize>>();
        lengths.extend([
            127, 128, 129, 239, 240, 241, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095,
            4096, 4097,
        ]);
        let words = (0..4099)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect::<Vec<_>>();
        let floats = (0..4099)
            .map(|i| f32::from_bits(fingerprint_compatibility_word(i)))
            .collect::<Vec<_>>();
        for prefix_len in 0..=256 {
            for &count in &lengths {
                // Start one typed element into storage: the byte cast cannot rely
                // on the array's allocation beginning or stronger SIMD alignment.
                let mut actual = Xxh3::new();
                let mut expected = Xxh3::new();
                actual.update(&prefix[..prefix_len]);
                expected.update(&prefix[..prefix_len]);
                hash_f32_words_le(&mut actual, &floats[1..1 + count]);
                for value in &floats[1..1 + count] {
                    expected.update(&value.to_bits().to_le_bytes());
                }
                assert_eq!(
                    actual.digest128(),
                    expected.digest128(),
                    "f32 prefix={prefix_len} count={count}"
                );
                // Continue after a digest, insert one-byte namespace-like markers,
                // then append another bulk type and a short tail. Hashing state
                // must remain byte-stream-compatible across every update boundary.
                actual.update(&[0x01]);
                expected.update(&[0x01]);
                hash_u32_words_le(&mut actual, &words[1..1 + count]);
                for value in &words[1..1 + count] {
                    expected.update(&value.to_le_bytes());
                }
                actual.update(&[0, 0xff, 0x80]);
                expected.update(&[0, 0xff, 0x80]);
                assert_eq!(
                    actual.digest128(),
                    expected.digest128(),
                    "mixed prefix={prefix_len} count={count}"
                );
            }
        }
    }

    #[test]
    fn fingerprint_bulk_matches_original_for_all_payload_masks_and_boundary_sizes() {
        let mut counts = (0..=257).collect::<Vec<usize>>();
        counts.extend([511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097]);
        for count in counts {
            let vertices = fingerprint_compatibility_rows(count, 4);
            let triangle_count = if count == 0 { 0 } else { count + 1 };
            let triangles = (0..triangle_count)
                .map(|i| {
                    [
                        (i % count) as u32,
                        ((i + 1) % count) as u32,
                        ((i + 2) % count) as u32,
                    ]
                })
                .collect::<Vec<_>>();
            let materials = (0..triangle_count)
                .map(|i| {
                    if i % 7 == 0 {
                        u32::MAX
                    } else {
                        (i as u32).wrapping_mul(0xa5a5_0137)
                    }
                })
                .collect::<Vec<_>>();
            for mask in 0..32 {
                let attributes = fingerprint_compatibility_attributes(count, mask);
                let materials = (mask & 16 != 0).then_some(materials.as_slice());
                let actual = fingerprint_mesh_data(&vertices, &triangles, &attributes, materials);
                let expected = scalar_mesh_fingerprint_for_compatibility(
                    &vertices,
                    &triangles,
                    &attributes,
                    materials,
                );
                assert_eq!(actual, expected, "count={count} mask={mask}");
            }
        }
    }

    #[test]
    fn fingerprint_bulk_retains_empty_presence_namespaces_and_internal_empty_identity() {
        let mut identities = std::collections::HashSet::new();
        for mask in 0..32 {
            let attributes = fingerprint_compatibility_attributes(0, mask);
            let materials = (mask & 16 != 0).then_some(&[][..]);
            let actual = fingerprint_mesh_data(&[], &[], &attributes, materials);
            assert_eq!(
                actual,
                scalar_mesh_fingerprint_for_compatibility(&[], &[], &attributes, materials)
            );
            assert!(
                identities.insert(actual),
                "empty presence mask aliased: {mask}"
            );
        }
        let empty = Mesh::empty_internal();
        assert!(empty.data.fingerprint.get().is_some());
        assert_eq!(
            empty.fingerprint(),
            scalar_mesh_fingerprint_for_compatibility(&[], &[], &MeshAttributes::default(), None)
        );
    }

    #[test]
    fn fingerprint_bulk_retains_source_face_material_and_float_bit_order() {
        let vertices = vec![
            [0.0, -0.0, 0.0],
            [1.0, 0.0, -0.0],
            [1.0, 1.0, 0.0],
            [-0.0, 1.0, 0.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let attributes = fingerprint_compatibility_attributes(4, 15);
        let materials = vec![0x0123_4567, u32::MAX];
        let baseline = fingerprint_mesh_data(&vertices, &triangles, &attributes, Some(&materials));
        let check_changed = |v: &[[f32; 3]], t: &[[u32; 3]], a: &MeshAttributes, m: &[u32]| {
            let actual = fingerprint_mesh_data(v, t, a, Some(m));
            assert_eq!(
                actual,
                scalar_mesh_fingerprint_for_compatibility(v, t, a, Some(m))
            );
            assert_ne!(actual, baseline);
        };
        let mut changed_vertices = vertices.clone();
        changed_vertices.swap(0, 1);
        check_changed(&changed_vertices, &triangles, &attributes, &materials);
        let mut changed_vertices = vertices.clone();
        changed_vertices[0][1] = 0.0;
        check_changed(&changed_vertices, &triangles, &attributes, &materials);
        let mut changed_triangles = triangles.clone();
        changed_triangles.swap(0, 1);
        check_changed(&vertices, &changed_triangles, &attributes, &materials);
        let mut changed_triangles = triangles.clone();
        changed_triangles[0].swap(1, 2);
        check_changed(&vertices, &changed_triangles, &attributes, &materials);
        let mut changed_materials = materials.clone();
        changed_materials.reverse();
        check_changed(&vertices, &triangles, &attributes, &changed_materials);
        let mut changed_attributes = attributes.clone();
        changed_attributes.normals.as_mut().unwrap().swap(0, 1);
        check_changed(&vertices, &triangles, &changed_attributes, &materials);
        let mut changed_attributes = attributes.clone();
        changed_attributes.tangents.as_mut().unwrap()[0][0] = 0.0;
        check_changed(&vertices, &triangles, &changed_attributes, &materials);
        let mut changed_attributes = attributes.clone();
        changed_attributes.tex_coords_0.as_mut().unwrap()[0].swap(0, 1);
        check_changed(&vertices, &triangles, &changed_attributes, &materials);
        let mut changed_attributes = attributes.clone();
        changed_attributes.colors_0.as_mut().unwrap().reverse();
        check_changed(&vertices, &triangles, &changed_attributes, &materials);
    }

    #[test]
    fn fingerprint_bulk_keeps_public_eager_and_internal_lazy_identity_policy() {
        let primitive = cube(2.0).unwrap();
        assert!(primitive.data.fingerprint.get().is_none());
        let input = Mesh::new_with_attributes(
            primitive.vertices().to_vec(),
            primitive.triangles().to_vec(),
            fingerprint_compatibility_attributes(primitive.vertex_count(), 15),
            Some(
                (0..primitive.triangle_count())
                    .map(|i| (i as u32).wrapping_mul(0xffff_0001))
                    .collect(),
            ),
        )
        .unwrap();
        assert!(input.data.fingerprint.get().is_some());
        let expected = scalar_mesh_fingerprint_for_compatibility(
            input.vertices(),
            input.triangles(),
            input.attributes(),
            input.triangle_materials(),
        );
        assert_eq!(input.fingerprint(), expected);
        let generated = Mesh::from_boolean_output(
            input.vertices().to_vec(),
            input.triangles().to_vec(),
            input.attributes().clone(),
            input.triangle_materials().map(<[u32]>::to_vec),
        );
        let reversed = input.with_winding_flips(&vec![true; input.triangle_count()]);
        assert!(generated.data.fingerprint.get().is_none());
        assert!(reversed.data.fingerprint.get().is_none());
        assert_eq!(generated.fingerprint(), expected);
        assert_eq!(
            reversed.fingerprint(),
            scalar_mesh_fingerprint_for_compatibility(
                reversed.vertices(),
                reversed.triangles(),
                reversed.attributes(),
                reversed.triangle_materials()
            )
        );
        assert_eq!(input.fingerprint(), expected);
        assert_ne!(reversed.fingerprint(), expected);
        let plain_expected = scalar_mesh_fingerprint_for_compatibility(
            primitive.vertices(),
            primitive.triangles(),
            primitive.attributes(),
            primitive.triangle_materials(),
        );
        assert_eq!(primitive.fingerprint(), plain_expected);
    }

    fn winding_attribute_rows<const N: usize>(count: usize, offset: usize) -> Vec<[f32; N]> {
        const WORDS: [u32; 8] = [
            0,
            0x8000_0000, // negative zero
            1,           // positive minimum subnormal
            0x8000_0001, // negative minimum subnormal
            0x7f7f_ffff, // positive maximum finite
            0xff7f_ffff, // negative maximum finite
            0x0080_0000, // positive minimum normal
            0x8080_0000, // negative minimum normal
        ];
        (0..count)
            .map(|row| {
                std::array::from_fn(|axis| {
                    f32::from_bits(WORDS[(row * N + axis + offset) % WORDS.len()])
                })
            })
            .collect()
    }

    fn assert_winding_rows_bits<const N: usize>(actual: &[[f32; N]], expected: &[[f32; N]]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }

    fn assert_winding_payload_bits(actual: &Mesh, expected: &Mesh) {
        assert_winding_rows_bits(actual.vertices(), expected.vertices());
        fn optional<const N: usize>(actual: Option<&[[f32; N]]>, expected: Option<&[[f32; N]]>) {
            match (actual, expected) {
                (Some(actual), Some(expected)) => assert_winding_rows_bits(actual, expected),
                (None, None) => {}
                _ => panic!("winding output changed attribute presence"),
            }
        }
        optional(
            actual.attributes().normals.as_deref(),
            expected.attributes().normals.as_deref(),
        );
        optional(
            actual.attributes().tangents.as_deref(),
            expected.attributes().tangents.as_deref(),
        );
        optional(
            actual.attributes().tex_coords_0.as_deref(),
            expected.attributes().tex_coords_0.as_deref(),
        );
        optional(
            actual.attributes().colors_0.as_deref(),
            expected.attributes().colors_0.as_deref(),
        );
        assert_eq!(actual.triangle_materials(), expected.triangle_materials());
        assert_eq!(actual.triangles(), expected.triangles());
    }

    #[test]
    fn winding_output_owns_exact_payload_and_matches_checked_constructor_identity() {
        for channels in 0..32 {
            for flips in [[false, false], [true, false], [false, true], [true, true]] {
                let input = Mesh::new_with_attributes(
                    vec![
                        [0.0, -0.0, 0.0],
                        [1.0, 0.0, -0.0],
                        [1.0, 1.0, 0.0],
                        [-0.0, 1.0, -0.0],
                    ],
                    vec![[0, 1, 2], [0, 2, 3]],
                    MeshAttributes {
                        normals: (channels & 1 != 0).then(|| winding_attribute_rows(4, 0)),
                        tangents: (channels & 2 != 0).then(|| winding_attribute_rows(4, 1)),
                        tex_coords_0: (channels & 4 != 0).then(|| winding_attribute_rows(4, 2)),
                        colors_0: (channels & 8 != 0).then(|| winding_attribute_rows(4, 3)),
                    },
                    (channels & 16 != 0).then(|| vec![u32::MAX, 0]),
                )
                .unwrap();
                let snapshot = input.clone();
                let before_fingerprint = input.fingerprint();
                let mut expected_triangles = input.triangles().to_vec();
                for (triangle, flip) in expected_triangles.iter_mut().zip(flips) {
                    if flip {
                        triangle.swap(1, 2);
                    }
                }
                let expected = Mesh::new_with_attributes(
                    input.vertices().to_vec(),
                    expected_triangles,
                    input.attributes().clone(),
                    input.triangle_materials().map(<[u32]>::to_vec),
                )
                .unwrap();
                let output = input.with_winding_flips(&flips);
                assert!(!Arc::ptr_eq(&input.data, &output.data));
                assert_ne!(output.vertices().as_ptr(), input.vertices().as_ptr());
                assert_ne!(output.triangles().as_ptr(), input.triangles().as_ptr());
                if let (Some(a), Some(b)) =
                    (&output.attributes().normals, &input.attributes().normals)
                {
                    assert_ne!(a.as_ptr(), b.as_ptr());
                }
                if let (Some(a), Some(b)) =
                    (&output.attributes().tangents, &input.attributes().tangents)
                {
                    assert_ne!(a.as_ptr(), b.as_ptr());
                }
                if let (Some(a), Some(b)) = (
                    &output.attributes().tex_coords_0,
                    &input.attributes().tex_coords_0,
                ) {
                    assert_ne!(a.as_ptr(), b.as_ptr());
                }
                if let (Some(a), Some(b)) =
                    (&output.attributes().colors_0, &input.attributes().colors_0)
                {
                    assert_ne!(a.as_ptr(), b.as_ptr());
                }
                if let (Some(a), Some(b)) =
                    (output.triangle_materials(), input.triangle_materials())
                {
                    assert_ne!(a.as_ptr(), b.as_ptr());
                }
                assert!(output.data.fingerprint.get().is_none());
                assert_winding_payload_bits(&output, &expected);
                assert_eq!(output.fingerprint(), expected.fingerprint());
                if flips.iter().any(|&flip| flip) {
                    assert_ne!(output.fingerprint(), before_fingerprint);
                }
                assert_eq!(input.triangles(), &[[0, 1, 2], [0, 2, 3]]);
                assert_eq!(input.fingerprint(), before_fingerprint);
                assert_eq!(snapshot.fingerprint(), before_fingerprint);
                let restored = output.with_winding_flips(&flips);
                assert_winding_payload_bits(&restored, &snapshot);
                assert_eq!(restored.fingerprint(), before_fingerprint);
                drop(input);
                drop(snapshot);
                assert_winding_payload_bits(&output, &expected);
                assert_eq!(output.fingerprint(), expected.fingerprint());
            }
        }
    }

    #[test]
    #[should_panic(expected = "winding flip mask must cover every source triangle")]
    fn winding_output_rejects_short_mask_in_all_profiles() {
        let input = cube(1.0).unwrap();
        let _ = input.with_winding_flips(&vec![true; input.triangle_count() - 1]);
    }

    #[test]
    #[should_panic(expected = "winding flip mask must cover every source triangle")]
    fn winding_output_rejects_long_mask_in_all_profiles() {
        let input = cube(1.0).unwrap();
        let _ = input.with_winding_flips(&vec![true; input.triangle_count() + 1]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn winding_output_does_not_inherit_or_change_source_geometry_caches() {
        // At this size all production preparation paths can populate their caches.
        // Repeated triangles intentionally also cover valid Mesh storage that is
        // non-manifold; the helper must not silently change its domain or faces.
        let input = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            (0..65_536)
                .map(|i| if i & 1 == 0 { [0, 1, 2] } else { [0, 2, 3] })
                .collect(),
        )
        .unwrap();
        let snapshot = input.clone();
        let input_identity = input.fingerprint();
        let input_bounds = input.bounds();
        let input_normals = crate::face_normals(&input);
        let _ = input.packed_triangle_geometry();
        let _ = input.structured_triangle_runs();
        crate::prepare_vertex_normals_area(&input);
        assert!(input.data.fingerprint.get().is_some());
        assert!(input.data.bounds.get().is_some());
        assert!(input.data.face_normals_fast_path.get().is_some());
        assert!(input.data.packed_triangle_geometry.get().is_some());
        assert!(input.data.structured_triangle_runs.get().is_some());
        assert!(input.data.area_vertex_normal_routes.get().is_some());

        let output = input.with_winding_flips(&vec![true; input.triangle_count()]);
        assert!(output.data.fingerprint.get().is_none());
        assert!(output.data.bounds.get().is_none());
        assert!(output.data.face_normals_fast_path.get().is_none());
        assert!(output.data.packed_triangle_geometry.get().is_none());
        assert!(output.data.structured_triangle_runs.get().is_none());
        assert!(output.data.area_vertex_normal_routes.get().is_none());
        let expected = Mesh::new(
            input.vertices().to_vec(),
            input
                .triangles()
                .iter()
                .map(|&[a, b, c]| [a, c, b])
                .collect(),
        )
        .unwrap();
        assert_eq!(output.fingerprint(), expected.fingerprint());
        assert_ne!(output.fingerprint(), input_identity);
        assert_eq!(output.bounds(), input_bounds);
        // Check both first-use and prepared reuse, including packed face geometry.
        for _ in 0..2 {
            assert_winding_rows_bits(
                &crate::face_normals(&output),
                &crate::face_normals(&expected),
            );
            assert_winding_rows_bits(
                &crate::vertex_normals_area_f32(&output),
                &crate::vertex_normals_area_f32(&expected),
            );
        }
        assert_eq!(snapshot.fingerprint(), input_identity);
        assert_winding_rows_bits(&crate::face_normals(&snapshot), &input_normals);
        assert_eq!(snapshot.bounds(), input_bounds);
        assert!(snapshot.data.packed_triangle_geometry.get().is_some());
        assert!(snapshot.data.area_vertex_normal_routes.get().is_some());
    }

    #[test]
    fn orientation_empty_and_no_op_paths_keep_original_behavior() {
        let empty = Mesh::empty_internal();
        let result = crate::orient_mesh(&empty, crate::OrientationOptions::default()).unwrap();
        assert!(Arc::ptr_eq(&empty.data, &result.mesh.data));
        assert_eq!(result.report.triangle_count, 0);
        assert_eq!(result.report.region_count, 0);
        assert!(result.report.provenance.is_empty());
        assert!(result.report.flipped_triangles.is_empty());
        assert_eq!(result.mesh.fingerprint(), empty.fingerprint());
        assert!(matches!(
            crate::reverse_winding(&empty),
            Err(Error::EmptyVertices)
        ));

        let no_faces = Mesh::from_verified_procedural_output(vec![[0.0, -0.0, 0.0]], &[]);
        let result = crate::orient_mesh(&no_faces, crate::OrientationOptions::default()).unwrap();
        assert!(Arc::ptr_eq(&no_faces.data, &result.mesh.data));
        assert!(result.report.regions.is_empty());
        assert!(matches!(
            crate::reverse_winding(&no_faces),
            Err(Error::EmptyTriangles)
        ));

        let positive = cube(1.0).unwrap();
        let result = crate::orient_mesh(&positive, crate::OrientationOptions::default()).unwrap();
        assert!(Arc::ptr_eq(&positive.data, &result.mesh.data));
        assert!(result.report.flipped_triangles.is_empty());
        assert_eq!(result.mesh.fingerprint(), positive.fingerprint());
    }

    #[test]
    fn winding_output_preserves_degenerate_faces_without_validation_or_filtering() {
        let input = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![[0, 0, 1], [0, 1, 1], [1, 1, 1]],
        )
        .unwrap();
        let output = input.with_winding_flips(&[true, true, true]);
        assert_eq!(output.triangles(), &[[0, 1, 0], [0, 1, 1], [1, 1, 1]]);
        let checked = Mesh::new(input.vertices().to_vec(), output.triangles().to_vec()).unwrap();
        assert_eq!(output.fingerprint(), checked.fingerprint());
        assert_eq!(input.triangles(), &[[0, 0, 1], [0, 1, 1], [1, 1, 1]]);
    }

    #[test]
    fn attributes_and_materials_participate_in_mesh_identity() {
        let source = cube(2.0).unwrap();
        let normals = source
            .vertices()
            .iter()
            .map(|position| Vec3::from(*position).normalize().to_array())
            .collect();
        let attributed = Mesh::new_with_attributes(
            source.vertices().to_vec(),
            source.triangles().to_vec(),
            MeshAttributes {
                normals: Some(normals),
                tex_coords_0: Some(vec![[0.5, 0.5]; source.vertex_count()]),
                ..MeshAttributes::default()
            },
            Some(vec![7; source.triangle_count()]),
        )
        .unwrap();

        assert_ne!(attributed.fingerprint(), source.fingerprint());
        assert_eq!(attributed.triangle_materials(), Some(&[7; 12][..]));
        assert_eq!(
            attributed.attributes().normals.as_ref().unwrap().len(),
            attributed.vertex_count()
        );
    }

    #[test]
    fn attribute_lengths_are_validated() {
        let source = cube(1.0).unwrap();
        let error = Mesh::new_with_attributes(
            source.vertices().to_vec(),
            source.triangles().to_vec(),
            MeshAttributes {
                normals: Some(vec![[0.0, 1.0, 0.0]]),
                ..MeshAttributes::default()
            },
            None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidVertexAttributeCount { .. }));
    }

    #[test]
    fn boolean_output_defers_but_preserves_content_identity() {
        let source = cube(1.0).unwrap();
        let output = Mesh::from_boolean_output(
            source.vertices().to_vec(),
            source.triangles().to_vec(),
            MeshAttributes::default(),
            None,
        );

        assert!(output.data.fingerprint.get().is_none());
        assert_eq!(output, source);
        assert_eq!(output.fingerprint(), source.fingerprint());
        assert!(output.data.fingerprint.get().is_some());
    }

    #[test]
    fn transformed_mesh_updates_directional_attributes() {
        let source = Mesh::new_with_attributes(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
            MeshAttributes {
                normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
                tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]),
                ..MeshAttributes::default()
            },
            Some(vec![3]),
        )
        .unwrap();
        let transformed = source
            .transformed(Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .unwrap();
        let normal = Vec3::from(transformed.attributes().normals.as_ref().unwrap()[0]);
        let tangent = transformed.attributes().tangents.as_ref().unwrap()[0];
        assert!(normal.distance(Vec3::X) < 1.0e-6, "{normal:?}");
        assert!(Vec3::new(tangent[0], tangent[1], tangent[2]).distance(-Vec3::Z) < 1.0e-6);
        assert_eq!(transformed.triangle_materials(), Some(&[3][..]));
    }

    #[test]
    fn translating_bounds_offsets_both_corners_exactly() {
        let bounds = Bounds::new(Vec3::new(-2.0, 1.5, 4.0), Vec3::new(3.0, 7.0, 9.0));
        let translation = Vec3::new(10.0, -4.0, 0.25);

        assert_eq!(
            bounds.transformed(Mat4::from_translation(translation)),
            Bounds::new(bounds.min + translation, bounds.max + translation)
        );
    }
}
