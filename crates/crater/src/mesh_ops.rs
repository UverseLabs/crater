//! Lossless triangle-subset and mesh-concatenation operations.
//!
//! These operations only copy, reindex, and transform existing mesh elements.
//! They deliberately do not weld vertices, remove duplicate or degenerate
//! triangles, repair topology, or infer missing attribute values.

use std::mem::{MaybeUninit, size_of};

use glam::{Mat3, Mat4, Vec3};
// The parallel selection branch is compiled on wasm even though its task
// source is always None there; the trait must be in scope on both targets.
use rayon::prelude::*;
use thiserror::Error;

use crate::{Mesh, MeshAttributes, MeshInstance};

#[cfg(not(target_arch = "wasm32"))]
const UNIQUE_PARALLEL_JOBS: usize = 8;
/// Elements per chunk of an append, copy or fill pass (a chunk of every
/// channel fits the second-level cache), and the element count from which
/// the chunks of one pass run on the thread pool.
const PASS_CHUNK: usize = 16_384;
#[cfg(not(target_arch = "wasm32"))]
const PASS_PARALLEL_MIN: usize = 65_536;
/// IDs from which the selection check runs on the thread pool.
const ID_CHECK_PARALLEL_MIN: usize = 1 << 21;
#[cfg(not(target_arch = "wasm32"))]
const UNIQUE_BYTE_COMPACTION_JOBS: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const UNIQUE_DENSE_RUN_MAX_VERTICES: usize = 524_288;
#[cfg(not(target_arch = "wasm32"))]
const UNIQUE_CALLER_INVERSE_MAX_TRIANGLES: usize = 1_048_576;

/// Hard resource ceilings for mesh subset and concatenation operations.
///
/// `max_workspace_bytes` includes the returned mesh and provenance maps as
/// well as conservative temporary-map storage. It excludes immutable inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshOpsLimits {
    pub max_inputs: usize,
    pub max_output_vertices: usize,
    pub max_output_triangles: usize,
    pub max_workspace_bytes: usize,
}

impl Default for MeshOpsLimits {
    fn default() -> Self {
        Self {
            max_inputs: 1_000_000,
            max_output_vertices: 32_000_000,
            max_output_triangles: 64_000_000,
            #[cfg(any(target_arch = "wasm32", target_pointer_width = "32"))]
            max_workspace_bytes: 512 * 1024 * 1024,
            #[cfg(all(not(target_arch = "wasm32"), target_pointer_width = "64"))]
            max_workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

/// Whether subset extraction retains the source vertex index space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexIndexingPolicy {
    /// Copy only referenced vertices. Output vertices are ordered by ascending
    /// source vertex ID, independently of the triangle-selection order.
    #[default]
    Compact,
    /// Copy every source vertex so each output triangle keeps its original
    /// three vertex IDs. Unreferenced source vertices remain unreferenced.
    Preserve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSubsetOptions {
    pub vertex_indexing: VertexIndexingPolicy,
    pub limits: MeshOpsLimits,
}

impl Default for MeshSubsetOptions {
    fn default() -> Self {
        Self {
            vertex_indexing: VertexIndexingPolicy::Compact,
            limits: MeshOpsLimits::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshConcatenationOptions {
    pub limits: MeshOpsLimits,
}

/// A triangle selection accepted by [`extract_mesh_subset`].
#[derive(Clone, Copy, Debug)]
pub enum TriangleSelection<'a> {
    /// Triangle IDs in desired output order. Repeated IDs intentionally emit
    /// repeated triangles.
    Ids(&'a [u32]),
    /// One inclusion flag per source triangle. Selected triangles retain
    /// ascending source order.
    Mask(&'a [bool]),
}

/// Deterministic bidirectional mapping between one source element domain and
/// one output element domain.
///
/// `output_to_source[output]` performs the output-to-source lookup. The
/// source-to-output direction uses compressed rows so repeated triangle IDs
/// are represented without nested allocations. For a source ID `s`, its
/// outputs are
/// `source_to_output[source_to_output_offsets[s]..source_to_output_offsets[s + 1]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementReindexMap {
    pub output_to_source: Vec<u32>,
    pub source_to_output_offsets: Vec<usize>,
    pub source_to_output: Vec<u32>,
}

impl ElementReindexMap {
    /// Returns all output IDs originating at `source`, in ascending output
    /// order, or `None` when the source ID is outside the input domain.
    pub fn outputs_for_source(&self, source: u32) -> Option<&[u32]> {
        let source = source as usize;
        let start = *self.source_to_output_offsets.get(source)?;
        let end = *self.source_to_output_offsets.get(source.checked_add(1)?)?;
        Some(&self.source_to_output[start..end])
    }

    pub fn source_count(&self) -> usize {
        self.source_to_output_offsets.len().saturating_sub(1)
    }

    pub fn output_count(&self) -> usize {
        self.output_to_source.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshReindexMaps {
    pub vertices: ElementReindexMap,
    pub triangles: ElementReindexMap,
}

/// Direct bidirectional mapping for an output that cannot repeat a source ID.
///
/// This representation is smaller than [`ElementReindexMap`]'s repeat-capable
/// CSR. `output_to_source()[output]` maps in the forward direction, while
/// [`Self::output_for_source`] returns the optional inverse entry.
///
/// An extraction that does not need the source-to-output direction itself
/// (the parallel compact path's triangle map) leaves it to the first call
/// that reads it; the result is the same either way.
#[derive(Clone, Debug)]
pub struct UniqueElementReindexMap {
    output_to_source: Vec<u32>,
    source_to_output: std::sync::OnceLock<Vec<u32>>,
    source_count: usize,
}

impl PartialEq for UniqueElementReindexMap {
    fn eq(&self, other: &Self) -> bool {
        self.source_count == other.source_count
            && self.output_to_source == other.output_to_source
            && self.source_to_output() == other.source_to_output()
    }
}

impl Eq for UniqueElementReindexMap {}

impl UniqueElementReindexMap {
    /// Sentinel stored in [`Self::source_to_output`] for an omitted source.
    pub const UNMAPPED: u32 = u32::MAX;

    fn direct(output_to_source: Vec<u32>, source_to_output: Vec<u32>) -> Self {
        Self {
            output_to_source,
            source_count: source_to_output.len(),
            source_to_output: std::sync::OnceLock::from(source_to_output),
        }
    }

    /// `output_to_source` holds distinct source IDs below `source_count`.
    fn inverted_on_demand(output_to_source: Vec<u32>, source_count: usize) -> Self {
        debug_assert!(output_to_source.iter().all(|&source| (source as usize) < source_count));
        Self {
            output_to_source,
            source_to_output: std::sync::OnceLock::new(),
            source_count,
        }
    }

    pub fn output_to_source(&self) -> &[u32] {
        &self.output_to_source
    }

    /// One entry per source element: its output, or [`Self::UNMAPPED`].
    pub fn source_to_output(&self) -> &[u32] {
        self.source_to_output.get_or_init(|| {
            unique_inverse_map(
                Vec::with_capacity(self.source_count),
                self.source_count,
                &self.output_to_source,
            )
        })
    }

    pub fn source_for_output(&self, output: u32) -> Option<u32> {
        self.output_to_source.get(output as usize).copied()
    }

    /// Returns the single output originating at `source`, or `None` when the
    /// source is outside the input domain or absent from the subset.
    pub fn output_for_source(&self, source: u32) -> Option<u32> {
        self.source_to_output()
            .get(source as usize)
            .copied()
            .filter(|&output| output != Self::UNMAPPED)
    }

    pub fn source_count(&self) -> usize {
        self.source_count
    }

    pub fn output_count(&self) -> usize {
        self.output_to_source.len()
    }

    fn into_csr(self, resource: &'static str) -> MeshOpsResult<ElementReindexMap> {
        ElementReindexMap::new_ordered_unique(
            self.source_count,
            self.output_to_source,
            resource,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniqueMeshReindexMaps {
    pub vertices: UniqueElementReindexMap,
    pub triangles: UniqueElementReindexMap,
}

#[derive(Clone, Debug)]
pub struct UniqueMeshSubset {
    pub mesh: Mesh,
    pub maps: UniqueMeshReindexMaps,
}

impl UniqueMeshSubset {
    /// Expands the direct inverse maps into the repeat-capable CSR form.
    pub fn into_csr(self) -> MeshOpsResult<MeshSubset> {
        Ok(MeshSubset {
            mesh: self.mesh,
            maps: MeshReindexMaps {
                vertices: self.maps.vertices.into_csr("vertex reindex map")?,
                triangles: self.maps.triangles.into_csr("triangle reindex map")?,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct MeshSubset {
    pub mesh: Mesh,
    pub maps: MeshReindexMaps,
}

/// Source of one concatenated output element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshElementSource {
    pub input: u32,
    pub element: u32,
}

/// Deterministic concatenation maps.
///
/// Input `i`, local vertex `v` maps to `vertex_offsets[i] + v`; triangle IDs
/// use `triangle_offsets` in the same way. The `output_*_sources` vectors
/// provide the reverse direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshConcatenationMaps {
    pub vertex_offsets: Vec<usize>,
    pub triangle_offsets: Vec<usize>,
    pub output_vertex_sources: Vec<MeshElementSource>,
    pub output_triangle_sources: Vec<MeshElementSource>,
}

impl MeshConcatenationMaps {
    pub fn output_vertex(&self, input: u32, source_vertex: u32) -> Option<u32> {
        self.output_element(input, source_vertex, &self.vertex_offsets)
    }

    pub fn output_triangle(&self, input: u32, source_triangle: u32) -> Option<u32> {
        self.output_element(input, source_triangle, &self.triangle_offsets)
    }

    fn output_element(&self, input: u32, source: u32, offsets: &[usize]) -> Option<u32> {
        let input = input as usize;
        let start = *offsets.get(input)?;
        let end = *offsets.get(input.checked_add(1)?)?;
        let output = start.checked_add(source as usize)?;
        (output < end).then(|| u32::try_from(output).ok()).flatten()
    }
}

#[derive(Clone, Debug)]
pub struct MeshConcatenation {
    pub mesh: Mesh,
    pub maps: MeshConcatenationMaps,
}

#[derive(Debug, Error)]
pub enum MeshOpsError {
    #[error("triangle subset selection is empty")]
    EmptySelection,
    #[error("mesh concatenation requires at least one input")]
    EmptyInputs,
    #[error("triangle mask has {count} entries, but the mesh has {triangle_count} triangles")]
    InvalidMaskLength { count: usize, triangle_count: usize },
    #[error(
        "triangle selection entry {selection_index} refers to triangle {triangle}, but the mesh has {triangle_count} triangles"
    )]
    InvalidTriangleId {
        selection_index: usize,
        triangle: u32,
        triangle_count: usize,
    },
    #[error(
        "triangle selection entry {selection_index} repeats triangle {triangle}, which a unique subset cannot map"
    )]
    RepeatedTriangleId {
        selection_index: usize,
        triangle: u32,
    },
    #[error(
        "input {input} has an incompatible {channel} layout (expected present={expected}, found present={actual})"
    )]
    IncompatibleChannelLayout {
        input: usize,
        channel: &'static str,
        expected: bool,
        actual: bool,
    },
    #[error("input {input} transform is not a finite, invertible affine transform")]
    InvalidTransform { input: usize },
    #[error("input {input} transformed {channel} {element} is not finite")]
    UnrepresentableTransformedValue {
        input: usize,
        channel: &'static str,
        element: usize,
    },
    #[error("mesh operation {resource} count overflowed usize")]
    CountOverflow { resource: &'static str },
    #[error("mesh operation {entity} count {count} cannot be represented by 32-bit IDs")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error(
        "mesh operation requires {required} {resource}, exceeding its configured limit {limit}"
    )]
    ResourceLimit {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error("mesh operation could not allocate {requested_bytes} bytes for {resource}")]
    AllocationFailed {
        resource: &'static str,
        requested_bytes: usize,
    },
    #[error("mesh construction failed: {0}")]
    Mesh(#[from] crate::Error),
}

pub type MeshOpsResult<T> = Result<T, MeshOpsError>;

const UNMAPPED_VERTEX: usize = usize::MAX;
type CompactVertexMapping = (usize, Option<Vec<usize>>);

/// Extracts a triangle subset with explicit vertex-index handling.
pub fn extract_mesh_subset(
    mesh: &Mesh,
    selection: TriangleSelection<'_>,
    options: MeshSubsetOptions,
) -> MeshOpsResult<MeshSubset> {
    let selected = materialize_selection(mesh, selection, options.limits)?;
    extract_selected(mesh, selected, options)
}

/// Extracts triangle IDs in caller-provided order.
pub fn extract_mesh_triangles(
    mesh: &Mesh,
    triangle_ids: &[u32],
    options: MeshSubsetOptions,
) -> MeshOpsResult<MeshSubset> {
    extract_mesh_subset(mesh, TriangleSelection::Ids(triangle_ids), options)
}

/// Extracts every triangle whose corresponding mask entry is true.
pub fn extract_mesh_triangle_mask(
    mesh: &Mesh,
    triangle_mask: &[bool],
    options: MeshSubsetOptions,
) -> MeshOpsResult<MeshSubset> {
    extract_mesh_subset(mesh, TriangleSelection::Mask(triangle_mask), options)
}

/// Extracts a triangle mask using compact direct inverse maps.
///
/// A mask cannot repeat a source element, so callers that do not need the
/// repeat-capable CSR returned by [`extract_mesh_triangle_mask`] can avoid its
/// additional offsets and output-ID arrays. Use [`UniqueMeshSubset::into_csr`]
/// when a later consumer requires the general representation.
pub fn extract_unique_mesh_triangle_mask(
    mesh: &Mesh,
    triangle_mask: &[bool],
    options: MeshSubsetOptions,
) -> MeshOpsResult<UniqueMeshSubset> {
    let mark_compact_vertices = options.vertex_indexing == VertexIndexingPolicy::Compact;
    let materialized =
        materialize_unique_mask(mesh, triangle_mask, mark_compact_vertices, options.limits)?;
    extract_selected_unique(
        mesh,
        materialized.selected,
        materialized.compact_vertex_marks,
        options,
    )
}

/// Extracts distinct triangle IDs, in caller order, with compact direct
/// inverse maps.
///
/// The result equals [`extract_mesh_triangles`] for the same IDs, with the
/// maps in the direct form of [`extract_unique_mesh_triangle_mask`]: one
/// output per selected source, so no repeat-capable CSR is built. A
/// repeated ID is an error ([`MeshOpsError::RepeatedTriangleId`], the first
/// repeat in selection order); use [`extract_mesh_triangles`] for
/// selections that repeat triangles.
pub fn extract_unique_mesh_triangles(
    mesh: &Mesh,
    triangle_ids: &[u32],
    options: MeshSubsetOptions,
) -> MeshOpsResult<UniqueMeshSubset> {
    if matches!(options.vertex_indexing, VertexIndexingPolicy::Compact)
        && pass_is_large(mesh.vertex_count())
    {
        return extract_unique_compact_large(mesh, triangle_ids, options);
    }
    let selected = materialize_selection(mesh, TriangleSelection::Ids(triangle_ids), options.limits)?;
    check_unique_output_count("output triangles", selected.len())?;
    let triangle_inverse = unique_inverse_map_checked(mesh.triangle_count(), &selected)?;
    extract_selected_unique_inner(mesh, selected, None, Some(triangle_inverse), options)
}

/// [`unique_inverse_map`] for IDs that may repeat: the first repeated ID in
/// selection order is an error. Large selections scatter on the thread pool.
fn unique_inverse_map_checked(
    source_count: usize,
    output_to_source: &[u32],
) -> MeshOpsResult<Vec<u32>> {
    #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "32"))]
    if pass_is_parallel(output_to_source.len()) {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        const _: () = assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());

        let mut source_to_output = generated_vec(source_count, "triangle inverse map", |_| {
            || UniqueElementReindexMap::UNMAPPED
        })?;
        let repeated = AtomicBool::new(false);
        {
            // SAFETY: AtomicU32 has u32's size, alignment (asserted above) and
            // bit validity; `source_to_output` is exclusively borrowed and only
            // accessed through this view until the scatter has joined.
            let slots: &[AtomicU32] = unsafe {
                std::slice::from_raw_parts(
                    source_to_output.as_mut_ptr().cast::<AtomicU32>(),
                    source_count,
                )
            };
            output_to_source
                .par_chunks(PASS_CHUNK)
                .enumerate()
                .for_each(|(chunk, sources)| {
                    for (local, &source) in sources.iter().enumerate() {
                        let output = (chunk * PASS_CHUNK + local) as u32;
                        if slots[source as usize].swap(output, Ordering::Relaxed)
                            != UniqueElementReindexMap::UNMAPPED
                        {
                            repeated.store(true, Ordering::Relaxed);
                        }
                    }
                });
        }
        if repeated.into_inner() {
            return Err(first_repeated_id(source_count, output_to_source));
        }
        return Ok(source_to_output);
    }
    let mut source_to_output = filled_vec(
        source_count,
        UniqueElementReindexMap::UNMAPPED,
        "triangle inverse map",
    )?;
    for (output, &source) in output_to_source.iter().enumerate() {
        let slot = &mut source_to_output[source as usize];
        if *slot != UniqueElementReindexMap::UNMAPPED {
            return Err(MeshOpsError::RepeatedTriangleId {
                selection_index: output,
                triangle: source,
            });
        }
        *slot = output as u32;
    }
    Ok(source_to_output)
}

/// The first selection entry whose triangle an earlier entry selected.
fn first_repeated_id(source_count: usize, output_to_source: &[u32]) -> MeshOpsError {
    let mut seen = vec![false; source_count];
    for (selection_index, &triangle) in output_to_source.iter().enumerate() {
        if std::mem::replace(&mut seen[triangle as usize], true) {
            return MeshOpsError::RepeatedTriangleId {
                selection_index,
                triangle,
            };
        }
    }
    MeshOpsError::CountOverflow {
        resource: "triangle inverse map",
    }
}

/// Concatenates transformed instances without welding or topology changes.
///
/// Every optional vertex channel and the triangle-material channel must have
/// the same presence/absence layout across all inputs. Missing data is never
/// fabricated and present data is never silently dropped.
pub fn concatenate_mesh_instances(
    instances: &[MeshInstance<'_>],
    options: MeshConcatenationOptions,
) -> MeshOpsResult<MeshConcatenation> {
    if instances.is_empty() {
        return Err(MeshOpsError::EmptyInputs);
    }
    check_resource("inputs", instances.len(), options.limits.max_inputs)?;
    check_index_count("inputs", instances.len())?;
    let mut sources = vec_with_capacity(instances.len(), "inputs")?;
    sources.extend(instances.iter().map(|instance| ConcatenationSource {
        view: MeshSourceView::of(instance.mesh),
        transform: instance.transform,
        copied: false,
        triangle_ids: None,
        reversed: false,
    }));
    concatenate_sources(&sources, options.limits)
}

/// Host arrays of one concatenation source.
#[derive(Clone, Copy)]
pub(crate) struct MeshSourceView<'a> {
    pub(crate) vertices: &'a [[f32; 3]],
    pub(crate) triangles: &'a [[u32; 3]],
    pub(crate) attributes: &'a MeshAttributes,
    pub(crate) triangle_materials: Option<&'a [u32]>,
}

impl<'a> MeshSourceView<'a> {
    pub(crate) fn of(mesh: &'a Mesh) -> Self {
        Self {
            vertices: mesh.vertices(),
            triangles: mesh.triangles(),
            attributes: mesh.attributes(),
            triangle_materials: mesh.triangle_materials(),
        }
    }
}

/// One transformed source of [`concatenate_sources`].
#[derive(Clone, Copy)]
pub(crate) struct ConcatenationSource<'a> {
    pub(crate) view: MeshSourceView<'a>,
    pub(crate) transform: Mat4,
    /// The transform is the identity and positions, normals and tangents are
    /// block copies of the source (the semantics of a subset) instead of
    /// the transform arithmetic, which turns `-0.0` into `0.0` and
    /// renormalizes directions.
    pub(crate) copied: bool,
    /// `None`: every triangle in source order. `Some(ids)`: those triangle
    /// rows in caller order (they may repeat); every vertex is kept.
    pub(crate) triangle_ids: Option<&'a [u32]>,
    /// Swap the last two corners of every output triangle.
    pub(crate) reversed: bool,
}

impl ConcatenationSource<'_> {
    fn triangle_count(&self) -> usize {
        self.triangle_ids
            .map_or(self.view.triangles.len(), <[u32]>::len)
    }
}

/// [`concatenate_mesh_instances`] over host arrays, with an optional ordered
/// triangle selection and winding per source: the CPU kernel behind the
/// public function and behind the GPU engine's host result.
pub(crate) fn concatenate_sources(
    sources: &[ConcatenationSource<'_>],
    limits: MeshOpsLimits,
) -> MeshOpsResult<MeshConcatenation> {
    if sources.is_empty() {
        return Err(MeshOpsError::EmptyInputs);
    }
    check_resource("inputs", sources.len(), limits.max_inputs)?;
    check_index_count("inputs", sources.len())?;

    let layout = ChannelLayout::of_view(&sources[0].view);
    let mut vertex_count = 0_usize;
    let mut triangle_count = 0_usize;
    for (input, source) in sources.iter().enumerate() {
        layout.check_view(input, &source.view)?;
        validate_transform(input, source.transform)?;
        if let Some(ids) = source.triangle_ids
            && let Some(selection_index) = first_invalid_id(ids, source.view.triangles.len())
        {
            return Err(MeshOpsError::InvalidTriangleId {
                selection_index,
                triangle: ids[selection_index],
                triangle_count: source.view.triangles.len(),
            });
        }
        vertex_count = checked_add_count(
            "output vertices",
            vertex_count,
            source.view.vertices.len(),
        )?;
        triangle_count =
            checked_add_count("output triangles", triangle_count, source.triangle_count())?;
    }
    check_output_counts(vertex_count, triangle_count, limits)?;
    let required_bytes = concatenation_bytes(sources.len(), vertex_count, triangle_count, layout)?;
    check_resource("workspace bytes", required_bytes, limits.max_workspace_bytes)?;

    let mut vertices = vec_with_capacity(vertex_count, "output vertices")?;
    let mut triangles = vec_with_capacity(triangle_count, "output triangles")?;
    let mut attributes = empty_attributes(layout, vertex_count)?;
    let mut triangle_materials = optional_vec(
        layout.triangle_materials,
        triangle_count,
        "triangle materials",
    )?;
    let offset_count = sources
        .len()
        .checked_add(1)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "input offsets",
        })?;
    let mut vertex_offsets = vec_with_capacity(offset_count, "vertex offsets")?;
    let mut triangle_offsets = vec_with_capacity(offset_count, "triangle offsets")?;
    let mut output_vertex_sources = vec_with_capacity(vertex_count, "vertex provenance")?;
    let mut output_triangle_sources = vec_with_capacity(triangle_count, "triangle provenance")?;

    append_sources(
        sources,
        &mut vertices,
        &mut triangles,
        &mut attributes,
        &mut triangle_materials,
        &mut output_vertex_sources,
        &mut output_triangle_sources,
        &mut vertex_offsets,
        &mut triangle_offsets,
    )?;

    // Every output value is copied from a validated Mesh or checked while it
    // is transformed above. Defer the content fingerprint until this result
    // is actually reused as an input instead of rescanning it here.
    let mesh = Mesh::from_boolean_output(vertices, triangles, attributes, triangle_materials);
    Ok(MeshConcatenation {
        mesh,
        maps: MeshConcatenationMaps {
            vertex_offsets,
            triangle_offsets,
            output_vertex_sources,
            output_triangle_sources,
        },
    })
}

/// The compact-indexing subset of one source as a concatenation of one
/// input: the host result of a compact resident copy. The vertices that the
/// selected triangles reference, in ascending source order, with every
/// channel; the selected triangles in caller order (they may repeat),
/// reindexed. Equal to [`extract_mesh_triangles`] with
/// [`VertexIndexingPolicy::Compact`] when `source.copied` (an identity copy:
/// block gathers) and not reversed, and otherwise to
/// [`concatenate_mesh_instances`] of that subset with the source transform,
/// its maps composed back to the source elements.
pub(crate) fn compact_source(
    source: &ConcatenationSource<'_>,
    limits: MeshOpsLimits,
) -> MeshOpsResult<MeshConcatenation> {
    let view = &source.view;
    let triangle_count = view.triangles.len();
    let vertex_count = view.vertices.len();
    let selection = match source.triangle_ids {
        Some(ids) => CompactSelection::Ids(ids),
        None => CompactSelection::Every(triangle_count),
    };
    let selected_count = selection.len();
    // An empty selection has no invalid ID, so this order reports what the
    // ID check first would.
    if selected_count == 0 {
        return Err(MeshOpsError::EmptySelection);
    }
    check_index_count("source vertices", vertex_count)?;
    let direct = source.copied && !source.reversed;
    let layout = ChannelLayout::of_view(view);
    let request = CompactRequest {
        triangles: view.triangles,
        vertices: view.vertices,
        selection,
        copy_ids: false,
        repeats: false,
        provenance: direct,
    };
    let core = compact_subset(request, |_, referenced| {
        check_resource("output triangles", selected_count, limits.max_output_triangles)?;
        check_index_count("output triangles", selected_count)?;
        check_output_counts(referenced, selected_count, limits)?;
        let required_bytes = subset_bytes(
            vertex_count,
            triangle_count,
            referenced,
            selected_count,
            layout,
            true,
        )?;
        check_resource("workspace bytes", required_bytes, limits.max_workspace_bytes)
    })?;
    let referenced = core.output_to_source.len();
    let output_to_source = core.output_to_source;
    let attributes = MeshAttributes {
        normals: copy_optional_by_sources(view.attributes.normals.as_deref(), &output_to_source, "normals")?,
        tangents: copy_optional_by_sources(view.attributes.tangents.as_deref(), &output_to_source, "tangents")?,
        tex_coords_0: copy_optional_by_sources(
            view.attributes.tex_coords_0.as_deref(),
            &output_to_source,
            "texture coordinates",
        )?,
        colors_0: copy_optional_by_sources(view.attributes.colors_0.as_deref(), &output_to_source, "colors")?,
    };
    let triangle_materials = match (view.triangle_materials, selection) {
        (Some(materials), CompactSelection::Ids(ids)) => Some(copy_by_sources(materials, ids, "triangle materials")?),
        (Some(materials), CompactSelection::Every(_)) => Some(copied_vec(materials, "triangle materials")?),
        (None, _) => None,
    };
    let subset = Mesh::from_boolean_output(core.vertices, core.triangles, attributes, triangle_materials);

    if let (Some(output_vertex_sources), Some(output_triangle_sources)) =
        (core.vertex_sources, core.triangle_sources)
    {
        return Ok(MeshConcatenation {
            maps: MeshConcatenationMaps {
                vertex_offsets: vec![0, referenced],
                triangle_offsets: vec![0, selected_count],
                output_vertex_sources,
                output_triangle_sources,
            },
            mesh: subset,
        });
    }
    let mut result = concatenate_sources(
        &[ConcatenationSource {
            view: MeshSourceView::of(&subset),
            transform: source.transform,
            copied: source.copied,
            triangle_ids: None,
            reversed: source.reversed,
        }],
        limits,
    )?;
    for vertex in &mut result.maps.output_vertex_sources {
        vertex.element = output_to_source[vertex.element as usize];
    }
    for triangle in &mut result.maps.output_triangle_sources {
        triangle.element = selection.get(triangle.element as usize);
    }
    Ok(result)
}

/// The compact subset of distinct triangle IDs for large meshes: the
/// selection checks, marks, numbering and gathers of
/// [`extract_unique_mesh_triangles`] in one thread-pool region
/// ([`compact_subset`]). Same result and errors, in the same order, as the
/// general path.
fn extract_unique_compact_large(
    mesh: &Mesh,
    triangle_ids: &[u32],
    options: MeshSubsetOptions,
) -> MeshOpsResult<UniqueMeshSubset> {
    let limits = options.limits;
    let selected_count = triangle_ids.len();
    // `materialize_selection`'s checks, in its order.
    if selected_count == 0 {
        return Err(MeshOpsError::EmptySelection);
    }
    check_resource("output triangles", selected_count, limits.max_output_triangles)?;
    check_index_count("output triangles", selected_count)?;
    check_resource(
        "workspace bytes",
        checked_bytes::<u32>(selected_count)?,
        limits.max_workspace_bytes,
    )?;
    check_index_count("source vertices", mesh.vertex_count())?;
    let layout = ChannelLayout::of(mesh);
    let request = CompactRequest {
        triangles: mesh.triangles(),
        vertices: mesh.vertices(),
        selection: CompactSelection::Ids(triangle_ids),
        copy_ids: true,
        repeats: true,
        provenance: false,
    };
    let core = compact_subset(request, |repeated, referenced| {
        check_unique_output_count("output triangles", selected_count)?;
        if repeated {
            return Err(first_repeated_id(mesh.triangle_count(), triangle_ids));
        }
        check_unique_output_count("output vertices", referenced)?;
        // `compact_unique_vertex_maps`' and `extract_selected_unique_inner`'s
        // checks, in their order.
        let preliminary_bytes = checked_bytes::<u32>(mesh.vertex_count())?
            .checked_add(checked_bytes::<u32>(selected_count)?)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "workspace bytes",
            })?;
        check_resource("workspace bytes", preliminary_bytes, limits.max_workspace_bytes)?;
        check_resource("output vertices", referenced, limits.max_output_vertices)?;
        check_output_counts(referenced, selected_count, limits)?;
        let required_bytes = unique_subset_bytes(
            mesh.vertex_count(),
            mesh.triangle_count(),
            referenced,
            selected_count,
            layout,
        )?;
        check_resource("workspace bytes", required_bytes, limits.max_workspace_bytes)
    })?;
    let output_to_source = core.output_to_source;
    let source_attributes = mesh.attributes();
    let attributes = MeshAttributes {
        normals: copy_optional_by_sources(source_attributes.normals.as_deref(), &output_to_source, "normals")?,
        tangents: copy_optional_by_sources(source_attributes.tangents.as_deref(), &output_to_source, "tangents")?,
        tex_coords_0: copy_optional_by_sources(
            source_attributes.tex_coords_0.as_deref(),
            &output_to_source,
            "texture coordinates",
        )?,
        colors_0: copy_optional_by_sources(source_attributes.colors_0.as_deref(), &output_to_source, "colors")?,
    };
    let triangle_materials =
        copy_optional_by_sources(mesh.triangle_materials(), triangle_ids, "triangle materials")?;
    let Some(selected) = core.copied_ids else {
        unreachable!("compact_subset keeps the IDs when asked");
    };
    Ok(UniqueMeshSubset {
        mesh: Mesh::from_boolean_output(core.vertices, core.triangles, attributes, triangle_materials),
        maps: UniqueMeshReindexMaps {
            vertices: UniqueElementReindexMap::direct(output_to_source, core.vertex_inverse),
            // Validated and free of repeats: the inverse is built on first use.
            triangles: UniqueElementReindexMap::inverted_on_demand(selected, mesh.triangle_count()),
        },
    })
}

/// The triangles of a compact subset: caller IDs, or every triangle.
#[derive(Clone, Copy)]
enum CompactSelection<'a> {
    Ids(&'a [u32]),
    Every(usize),
}

impl CompactSelection<'_> {
    fn len(self) -> usize {
        match self {
            Self::Ids(ids) => ids.len(),
            Self::Every(count) => count,
        }
    }

    /// The source triangle of output `index` (`Every` counts are bounded to
    /// u32 by the caller's index checks).
    fn get(self, index: usize) -> u32 {
        match self {
            Self::Ids(ids) => ids[index],
            Self::Every(_) => index as u32,
        }
    }
}

/// Elements per item of a fill pass in [`compact_subset`].
const COMPACT_FILL_CHUNK: usize = 65_536;
/// Elements of the largest pass per participating thread of a
/// [`run_stages`] region (at least one).
const PHASE_PARTICIPANT_ELEMENTS: usize = 32_768;

/// Raw access to the slots of one vector from the items of a
/// [`run_stages`] region; every use states which item owns which slots.
struct SharedSlots<T>(*mut T);

impl<T> Clone for SharedSlots<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SharedSlots<T> {}

// SAFETY: the items of a region access disjoint slots (or atomics), and the
// phase order of `run_stages` orders the accesses of different phases.
unsafe impl<T: Send> Send for SharedSlots<T> {}
unsafe impl<T: Send> Sync for SharedSlots<T> {}

impl<T> SharedSlots<T> {
    fn of(values: &mut Vec<T>) -> Self {
        Self(values.as_mut_ptr())
    }

    /// # Safety
    /// `start + len` is within the allocation, and no other item accesses
    /// these slots in this phase.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slots<'a>(&self, start: usize, len: usize) -> &'a mut [MaybeUninit<T>] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start).cast::<MaybeUninit<T>>(), len) }
    }

    /// # Safety
    /// The first `len` slots are initialized and nobody writes them in this
    /// phase.
    unsafe fn read<'a>(&self, len: usize) -> &'a [T] {
        unsafe { std::slice::from_raw_parts(self.0, len) }
    }
}

impl SharedSlots<u32> {
    /// # Safety
    /// The first `len` slots are initialized, and in this phase they are
    /// accessed only through atomics.
    unsafe fn atomics<'a>(&self, len: usize) -> &'a [std::sync::atomic::AtomicU32] {
        const _: () = assert!(
            std::mem::align_of::<std::sync::atomic::AtomicU32>() == std::mem::align_of::<u32>()
        );
        unsafe { std::slice::from_raw_parts(self.0.cast::<std::sync::atomic::AtomicU32>(), len) }
    }

    /// One slot as an atomic, which may be uninitialized: a load returns
    /// the value of an earlier store.
    ///
    /// # Safety
    /// `index` is within the allocation, and in this phase the slot is
    /// accessed only through atomics.
    unsafe fn atomic<'a>(&self, index: usize) -> &'a std::sync::atomic::AtomicU32 {
        // SAFETY: the slot is in bounds and aligned (`atomics`' assertion).
        unsafe { std::sync::atomic::AtomicU32::from_ptr(self.0.add(index)) }
    }
}

/// The thread-pool participants of a region whose largest pass has
/// `elements` elements: 1 (the calling thread alone) below the parallel
/// threshold.
fn phase_participants(elements: usize) -> usize {
    if !pass_is_large(elements) {
        return 1;
    }
    #[cfg(not(target_arch = "wasm32"))]
    let threads = rayon::current_num_threads();
    #[cfg(target_arch = "wasm32")]
    let threads = 1;
    (elements / PHASE_PARTICIPANT_ELEMENTS).clamp(1, threads)
}

/// Runs two stages of dependent passes in one thread-pool region. Phase `p`
/// of a stage has `items[p]` independent items, and every item of a phase
/// completes before any item of the next phase starts. Between the stages
/// the calling thread alone runs `between`, which sees the first stage
/// complete and returns the second stage's items and shared state (`None`
/// ends the region). With more than one participant, the participants claim
/// items dynamically and wait only for items that a running participant has
/// claimed, so a phase never waits for a task the pool has not started (a
/// late task finds the claimed phases complete): the region costs one pool
/// wake-up instead of one per pass, and the calling thread spawns one helper,
/// which spawns the rest. A panicking item or `between` stops the waiting
/// participants and propagates. Otherwise every phase runs in order on the
/// calling thread.
fn run_stages<S: Send + Sync>(
    participants: usize,
    first: &[usize],
    first_work: impl Fn(usize, usize) + Sync,
    between: impl FnOnce() -> Option<(Vec<usize>, S)>,
    second_work: impl Fn(&S, usize, usize) + Sync,
) -> Option<S> {
    #[cfg(not(target_arch = "wasm32"))]
    if participants > 1 {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
        const RUNNING: u8 = 0;
        const SECOND: u8 = 1;
        const STOP: u8 = 2;
        struct Stop<'a>(&'a AtomicU8);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.store(STOP, Ordering::Release);
                }
            }
        }
        // Waits (spinning, then yielding) until `ready` or a stop; false on a stop.
        fn wait(state: &AtomicU8, ready: impl Fn() -> bool) -> bool {
            let mut spins = 0_u32;
            while !ready() {
                if state.load(Ordering::Acquire) == STOP {
                    return false;
                }
                if spins < 4096 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            true
        }
        // Runs the phases of one stage; false when the region stopped.
        fn stage(
            state: &AtomicU8,
            next: &[AtomicUsize],
            done: &[AtomicUsize],
            items: &[usize],
            work: impl Fn(usize, usize),
        ) -> bool {
            for (phase, &count) in items.iter().enumerate() {
                loop {
                    let item = next[phase].fetch_add(1, Ordering::Relaxed);
                    if item >= count {
                        break;
                    }
                    let stop = Stop(state);
                    work(phase, item);
                    drop(stop);
                    done[phase].fetch_add(1, Ordering::Release);
                }
                if !wait(state, || done[phase].load(Ordering::Acquire) >= count) {
                    return false;
                }
            }
            true
        }
        let counters = |count: usize| -> Vec<AtomicUsize> { (0..count).map(|_| AtomicUsize::new(0)).collect() };
        let (first_next, first_done) = (counters(first.len()), counters(first.len()));
        let state = AtomicU8::new(RUNNING);
        let second: OnceLock<(Vec<usize>, S, Vec<AtomicUsize>, Vec<AtomicUsize>)> = OnceLock::new();
        let run_second = || {
            if let Some((items, shared, next, done)) = second.get() {
                stage(&state, next, done, items, |phase, item| second_work(shared, phase, item));
            }
        };
        let helper = || {
            if stage(&state, &first_next, &first_done, first, &first_work)
                && wait(&state, || state.load(Ordering::Acquire) == SECOND)
            {
                run_second();
            }
        };
        let mut between = Some(between);
        rayon::in_place_scope(|scope| {
            // In place: the calling thread participates even outside the
            // pool (a plain scope would hand the region to a pool thread).
            let helper = &helper;
            scope.spawn(move |scope| {
                for _ in 2..participants {
                    scope.spawn(move |_| helper());
                }
                helper();
            });
            if !stage(&state, &first_next, &first_done, first, &first_work) {
                return;
            }
            let stop = Stop(&state);
            let next = between.take().and_then(|between| between());
            drop(stop);
            match next {
                Some((items, shared)) => {
                    let (next, done) = (counters(items.len()), counters(items.len()));
                    if second.set((items, shared, next, done)).is_err() {
                        unreachable!("the calling thread sets the second stage once");
                    }
                    state.store(SECOND, Ordering::Release);
                    run_second();
                }
                None => state.store(STOP, Ordering::Release),
            }
        });
        return second.into_inner().map(|(_, shared, _, _)| shared);
    }
    let _ = participants;
    for (phase, &count) in first.iter().enumerate() {
        for item in 0..count {
            first_work(phase, item);
        }
    }
    let (items, shared) = between()?;
    for (phase, &count) in items.iter().enumerate() {
        for item in 0..count {
            second_work(&shared, phase, item);
        }
    }
    Some(shared)
}

/// The inputs of [`compact_subset`].
struct CompactRequest<'a> {
    triangles: &'a [[u32; 3]],
    vertices: &'a [[f32; 3]],
    selection: CompactSelection<'a>,
    /// Return a copy of the validated IDs.
    copy_ids: bool,
    /// Check that no ID repeats.
    repeats: bool,
    /// Return the input-0 provenance of the vertices and the triangles.
    provenance: bool,
}

/// The outputs of [`compact_subset`].
struct CompactCore {
    copied_ids: Option<Vec<u32>>,
    vertex_inverse: Vec<u32>,
    output_to_source: Vec<u32>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    vertex_sources: Option<Vec<MeshElementSource>>,
    triangle_sources: Option<Vec<MeshElementSource>>,
}

/// The second stage's output slots (see [`compact_subset`]).
struct GatherSlots {
    chunk_firsts: Vec<usize>,
    referenced: usize,
    forward: SharedSlots<u32>,
    vertices: SharedSlots<[f32; 3]>,
    vertex_sources: Option<SharedSlots<MeshElementSource>>,
    triangle_sources: Option<SharedSlots<MeshElementSource>>,
}

/// A compact subset's maps, positions and triangles in one [`run_stages`]
/// region. Stage one: fill the vertex marks with UNMAPPED; scatter the
/// selection (validation, the ID copy, each ID's index into its slot of a
/// scratch triangle map, the selected source triangles into the output, the
/// vertex marks); count the marks per `PASS_CHUNK` chunk and, when repeats
/// are checked, check that every ID's slot holds its own index (it does
/// exactly when no ID repeats: of two equal IDs only one index survives;
/// slots of unselected triangles are never written or read, so the scratch
/// map needs no fill). Between the stages
/// the calling thread reports the first invalid ID, runs `check(repeated,
/// referenced vertices)` and reserves the outputs. Stage two: number the
/// marks in ascending source order (the marks become the vertex inverse
/// map); gather the positions, remap the output triangles in place and
/// write the provenance.
fn compact_subset(
    request: CompactRequest<'_>,
    check: impl FnOnce(bool, usize) -> MeshOpsResult<()>,
) -> MeshOpsResult<CompactCore> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let CompactRequest {
        triangles,
        vertices,
        selection,
        copy_ids,
        repeats,
        provenance,
    } = request;
    let triangle_count = triangles.len();
    let vertex_count = vertices.len();
    let selected_count = selection.len();
    let mut copied = if copy_ids {
        Some(vec_with_capacity::<u32>(selected_count, "triangle selection")?)
    } else {
        None
    };
    let mut scratch_inverse = if repeats {
        Some(vec_with_capacity::<u32>(triangle_count, "triangle inverse map")?)
    } else {
        None
    };
    let mut marks = vec_with_capacity::<u32>(vertex_count, "compact vertex inverse map")?;
    let mark_chunks = vertex_count.div_ceil(PASS_CHUNK);
    let selected_chunks = selected_count.div_ceil(PASS_CHUNK);
    let mut counts = vec_with_capacity::<usize>(mark_chunks, "compact vertex counts")?;
    // The scatter writes the selected source triangles here, and stage two
    // remaps them in place: one compact pass instead of a second strided
    // read of the source triangles.
    let mut output_triangles = vec_with_capacity::<[u32; 3]>(selected_count, "output triangles")?;
    let triangle_slots = SharedSlots::of(&mut output_triangles);
    let copied_slots = copied.as_mut().map(SharedSlots::of);
    // A strictly ordered selection cannot repeat an ID. Keep the original
    // reservation, but skip the inverse-map writes and reads in that case.
    // The scatter still checks the bounds of every selected triangle.
    let inverse_slots = scratch_inverse.as_mut().and_then(|inverse| match selection {
        CompactSelection::Ids(ids) if matches!(selection_order(ids), SelectionOrder::Unordered) => {
            Some(SharedSlots::of(inverse))
        }
        _ => None,
    });
    let mark_slots = SharedSlots::of(&mut marks);
    let count_slots = SharedSlots::of(&mut counts);
    let fills = vertex_count.div_ceil(COMPACT_FILL_CHUNK);
    let first_invalid = AtomicUsize::new(usize::MAX);
    let repeated = AtomicBool::new(false);
    let largest = selected_count.max(vertex_count).max(if repeats { triangle_count } else { 0 });

    let first_work = |phase: usize, item: usize| match phase {
        0 => {
            // Fill: UNMAPPED is all one bits.
            let start = item * COMPACT_FILL_CHUNK;
            let len = COMPACT_FILL_CHUNK.min(vertex_count - start);
            // SAFETY: fill item `item` owns these slots of the marks.
            let slots = unsafe { mark_slots.slots(start, len) };
            const _: () = assert!(UniqueElementReindexMap::UNMAPPED == u32::MAX);
            // SAFETY: the slots are valid for `len` writes of u32.
            unsafe { std::ptr::write_bytes(slots.as_mut_ptr(), 0xff, len) };
        }
        1 => {
            let start = item * PASS_CHUNK;
            let len = PASS_CHUNK.min(selected_count - start);
            // SAFETY: phase 0 initialized the marks; in this phase they are
            // accessed only through atomics.
            let mark_atomics = unsafe { mark_slots.atomics(vertex_count) };
            // SAFETY: scatter item `item` owns these slots of the copy and of
            // the output triangles.
            let mut copy = copied_slots.map(|slots| unsafe { slots.slots(start, len) });
            let output = unsafe { triangle_slots.slots(start, len) };
            for local in 0..len {
                let index = start + local;
                let triangle = selection.get(index);
                if triangle as usize >= triangle_count {
                    first_invalid.fetch_min(index, Ordering::Relaxed);
                    continue;
                }
                if let Some(copy) = copy.as_mut() {
                    copy[local].write(triangle);
                }
                if let Some(inverse) = inverse_slots {
                    // `check_index_count` bounds the selection to u32 outputs;
                    // phase 2 detects repeats.
                    // SAFETY: the ID is valid; in this phase the scratch map
                    // is accessed only through atomics.
                    unsafe { inverse.atomic(triangle as usize) }.store(index as u32, Ordering::Relaxed);
                }
                let source = triangles[triangle as usize];
                output[local].write(source);
                for vertex in source {
                    // Concurrent stores to one slot write the same value.
                    mark_atomics[vertex as usize].store(0, Ordering::Relaxed);
                }
            }
        }
        _ if item >= mark_chunks => {
            let start = (item - mark_chunks) * PASS_CHUNK;
            let len = PASS_CHUNK.min(selected_count - start);
            let Some(inverse) = inverse_slots else {
                unreachable!("check items exist only with the repeat check");
            };
            let intact = (start..start + len).all(|index| {
                let triangle = selection.get(index) as usize;
                // Invalid IDs are reported instead. SAFETY: phase 1 wrote the
                // slot of every valid selected ID.
                triangle >= triangle_count
                    || unsafe { inverse.atomic(triangle) }.load(Ordering::Relaxed) == index as u32
            });
            if !intact {
                repeated.store(true, Ordering::Relaxed);
            }
        }
        _ => {
            let start = item * PASS_CHUNK;
            let len = PASS_CHUNK.min(vertex_count - start);
            // SAFETY: phase 1 completed; nobody writes the marks now.
            let marks = unsafe { mark_slots.read(vertex_count) };
            let marked = marks[start..start + len]
                .iter()
                .filter(|&&mark| mark != UniqueElementReindexMap::UNMAPPED)
                .count();
            // SAFETY: count item `item` owns its slot.
            let slot = unsafe { count_slots.slots(item, 1) };
            slot[0].write(marked);
        }
    };

    // Owned by the calling thread; `between` reserves them.
    let mut error = None;
    let mut output_to_source = Vec::new();
    let mut output_vertices = Vec::new();
    let mut vertex_sources = None;
    let mut triangle_sources = None;
    let between = || -> Option<(Vec<usize>, GatherSlots)> {
        let reserve = || -> MeshOpsResult<(Vec<usize>, GatherSlots)> {
            // SAFETY: phase 0 filled the marks; phase 2 wrote every count.
            unsafe {
                marks.set_len(vertex_count);
                counts.set_len(mark_chunks);
            }
            let first_invalid = first_invalid.load(Ordering::Relaxed);
            if first_invalid != usize::MAX {
                return Err(MeshOpsError::InvalidTriangleId {
                    selection_index: first_invalid,
                    triangle: selection.get(first_invalid),
                    triangle_count,
                });
            }
            if let Some(copy) = copied.as_mut() {
                // SAFETY: every ID is valid, so phase 1 wrote every slot.
                unsafe { copy.set_len(selected_count) };
            }
            let mut chunk_firsts = vec_with_capacity(mark_chunks + 1, "compact vertex counts")?;
            let mut referenced = 0_usize;
            for &count in &counts {
                chunk_firsts.push(referenced);
                referenced += count;
            }
            chunk_firsts.push(referenced);
            check(repeated.load(Ordering::Relaxed), referenced)?;
            output_to_source = vec_with_capacity::<u32>(referenced, "vertex provenance")?;
            output_vertices = vec_with_capacity::<[f32; 3]>(referenced, "output vertices")?;
            if provenance {
                vertex_sources = Some(vec_with_capacity::<MeshElementSource>(referenced, "vertex provenance")?);
                triangle_sources =
                    Some(vec_with_capacity::<MeshElementSource>(selected_count, "triangle provenance")?);
            }
            let vertex_items = referenced.div_ceil(PASS_CHUNK);
            let provenance_items = if provenance { vertex_items + selected_chunks } else { 0 };
            let items = vec![mark_chunks, vertex_items + selected_chunks + provenance_items];
            Ok((
                items,
                GatherSlots {
                    chunk_firsts,
                    referenced,
                    forward: SharedSlots::of(&mut output_to_source),
                    vertices: SharedSlots::of(&mut output_vertices),
                    vertex_sources: vertex_sources.as_mut().map(SharedSlots::of),
                    triangle_sources: triangle_sources.as_mut().map(SharedSlots::of),
                },
            ))
        };
        reserve().map_err(|failure| error = Some(failure)).ok()
    };

    let second_work = |slots: &GatherSlots, phase: usize, item: usize| {
        let referenced = slots.referenced;
        if phase == 0 {
            let start = item * PASS_CHUNK;
            let len = PASS_CHUNK.min(vertex_count - start);
            let first = slots.chunk_firsts[item];
            let marked = slots.chunk_firsts[item + 1] - first;
            // SAFETY: number item `item` owns its chunk of the marks and its
            // range of the forward map (the chunk counts tile it).
            let (chunk, forward) = unsafe { (mark_slots.slots(start, len), slots.forward.slots(first, marked)) };
            let mut written = 0_usize;
            for (local, mark) in chunk.iter_mut().enumerate() {
                // SAFETY: stage one initialized the marks.
                let mark = unsafe { mark.assume_init_mut() };
                if *mark != UniqueElementReindexMap::UNMAPPED {
                    // `check_unique_output_count` or `check_output_counts`
                    // and the source-vertex index check bound both values
                    // to u32.
                    *mark = (first + written) as u32;
                    forward[written].write((start + local) as u32);
                    written += 1;
                }
            }
            assert_eq!(written, marked);
            return;
        }
        // SAFETY: phase 0 completed: the marks hold the inverse map and the
        // forward map is written; nobody writes either now.
        let (marks, forward) = unsafe { (mark_slots.read(vertex_count), slots.forward.read(referenced)) };
        let vertex_items = referenced.div_ceil(PASS_CHUNK);
        let (target, chunk) = match item {
            item if item < vertex_items => (0, item),
            item if item < vertex_items + selected_chunks => (1, item - vertex_items),
            item if item < 2 * vertex_items + selected_chunks => (2, item - vertex_items - selected_chunks),
            item => (3, item - 2 * vertex_items - selected_chunks),
        };
        let start = chunk * PASS_CHUNK;
        let count = if target % 2 == 0 { referenced } else { selected_count };
        let len = PASS_CHUNK.min(count - start);
        // SAFETY (each arm): item (`target`, `chunk`) owns these slots.
        match (target, slots.vertex_sources, slots.triangle_sources) {
            (0, _, _) => {
                let output = unsafe { slots.vertices.slots(start, len) };
                for (slot, &source) in output.iter_mut().zip(&forward[start..start + len]) {
                    slot.write(vertices[source as usize]);
                }
            }
            (1, _, _) => {
                let output = unsafe { triangle_slots.slots(start, len) };
                for slot in output {
                    // SAFETY: the scatter wrote every slot (every ID is valid).
                    let triangle = unsafe { slot.assume_init_mut() };
                    *triangle = triangle.map(|vertex| marks[vertex as usize]);
                }
            }
            (2, Some(sources), _) => {
                let output = unsafe { sources.slots(start, len) };
                for (slot, &element) in output.iter_mut().zip(&forward[start..start + len]) {
                    slot.write(MeshElementSource { input: 0, element });
                }
            }
            (_, _, Some(sources)) => {
                let output = unsafe { sources.slots(start, len) };
                for (local, slot) in output.iter_mut().enumerate() {
                    slot.write(MeshElementSource {
                        input: 0,
                        element: selection.get(start + local),
                    });
                }
            }
            _ => unreachable!("provenance items exist only with provenance outputs"),
        }
    };

    let check_chunks = if inverse_slots.is_some() { selected_chunks } else { 0 };
    let first = [fills, selected_chunks, mark_chunks + check_chunks];
    let gathered = run_stages(phase_participants(largest), &first, first_work, between, second_work);
    let Some(slots) = gathered else {
        return Err(error.unwrap_or(MeshOpsError::CountOverflow {
            resource: "compact subset",
        }));
    };
    let referenced = slots.referenced;
    // SAFETY: phase 0 of stage two wrote the forward map (counts asserted);
    // phase 1 wrote every output slot.
    unsafe {
        output_to_source.set_len(referenced);
        output_vertices.set_len(referenced);
        output_triangles.set_len(selected_count);
    }
    if let Some(sources) = vertex_sources.as_mut() {
        // SAFETY: as above.
        unsafe { sources.set_len(referenced) };
    }
    if let Some(sources) = triangle_sources.as_mut() {
        // SAFETY: as above.
        unsafe { sources.set_len(selected_count) };
    }
    Ok(CompactCore {
        copied_ids: copied,
        vertex_inverse: marks,
        output_to_source,
        vertices: output_vertices,
        triangles: output_triangles,
        vertex_sources,
        triangle_sources,
    })
}

/// The first ID of `ids` that is not below `count`. The maximum is one
/// branch-free pass (in chunks on the thread pool for large selections);
/// only an invalid selection is searched for its first invalid ID.
pub(crate) fn first_invalid_id(ids: &[u32], count: usize) -> Option<usize> {
    let chunk_max = |chunk: &[u32]| chunk.iter().fold(0_u32, |largest, &id| largest.max(id));
    #[cfg(not(target_arch = "wasm32"))]
    // A maximum is far cheaper than a pool wake-up below millions of IDs.
    let largest = if ids.len() >= ID_CHECK_PARALLEL_MIN && pass_is_parallel(ids.len()) {
        ids.par_chunks(PASS_CHUNK).map(chunk_max).max().unwrap_or(0)
    } else {
        chunk_max(ids)
    };
    #[cfg(target_arch = "wasm32")]
    let largest = chunk_max(ids);
    if ids.is_empty() || (largest as usize) < count {
        return None;
    }
    ids.iter().position(|&id| id as usize >= count)
}

fn materialize_selection(
    mesh: &Mesh,
    selection: TriangleSelection<'_>,
    limits: MeshOpsLimits,
) -> MeshOpsResult<Vec<u32>> {
    let selected_count = match selection {
        TriangleSelection::Ids(ids) => ids.len(),
        TriangleSelection::Mask(mask) => {
            if mask.len() != mesh.triangle_count() {
                return Err(MeshOpsError::InvalidMaskLength {
                    count: mask.len(),
                    triangle_count: mesh.triangle_count(),
                });
            }
            mask.iter().filter(|&&selected| selected).count()
        }
    };
    if selected_count == 0 {
        return Err(MeshOpsError::EmptySelection);
    }
    check_resource(
        "output triangles",
        selected_count,
        limits.max_output_triangles,
    )?;
    check_index_count("output triangles", selected_count)?;
    let selected_bytes = checked_bytes::<u32>(selected_count)?;
    check_resource(
        "workspace bytes",
        selected_bytes,
        limits.max_workspace_bytes,
    )?;
    if let TriangleSelection::Ids(ids) = selection {
        if let Some(selection_index) = first_invalid_id(ids, mesh.triangle_count()) {
            return Err(MeshOpsError::InvalidTriangleId {
                selection_index,
                triangle: ids[selection_index],
                triangle_count: mesh.triangle_count(),
            });
        }
        return copied_vec(ids, "triangle selection");
    }
    let mask = match selection {
        TriangleSelection::Mask(mask) => mask,
        TriangleSelection::Ids(_) => unreachable!("ID selections returned above"),
    };
    let mut selected = vec_with_capacity(selected_count, "triangle selection")?;
    for (triangle, &include) in mask.iter().enumerate() {
        if include {
            selected.push(u32::try_from(triangle).map_err(|_| MeshOpsError::IndexOverflow {
                entity: "source triangles",
                count: mesh.triangle_count(),
            })?);
        }
    }
    Ok(selected)
}

struct MaterializedUniqueMask {
    selected: Vec<u32>,
    compact_vertex_marks: Option<CompactVertexMarks>,
}

enum CompactVertexMarks {
    Direct(Vec<u32>),
    #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
    ParallelBytes(Vec<u8>),
}

fn materialize_unique_mask(
    mesh: &Mesh,
    mask: &[bool],
    mark_compact_vertices: bool,
    limits: MeshOpsLimits,
) -> MeshOpsResult<MaterializedUniqueMask> {
    if mask.len() != mesh.triangle_count() {
        return Err(MeshOpsError::InvalidMaskLength {
            count: mask.len(),
            triangle_count: mesh.triangle_count(),
        });
    }
    #[cfg(not(target_arch = "wasm32"))]
    let parallel_counts = if mask.len() >= 250_000 && rayon::current_num_threads() > 1 {
        let chunk_size = mask.len().div_ceil(UNIQUE_PARALLEL_JOBS);
        let counts = mask
            .par_chunks(chunk_size)
            .map(|chunk| chunk.iter().filter(|&&selected| selected).count())
            .collect::<Vec<_>>();
        Some((chunk_size, counts))
    } else {
        None
    };
    #[cfg(target_arch = "wasm32")]
    let parallel_counts: Option<(usize, Vec<usize>)> = None;
    let selected_count = parallel_counts
        .as_ref()
        .map(|(_, counts)| counts.iter().sum())
        .unwrap_or_else(|| mask.iter().filter(|&&selected| selected).count());
    #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
    let parallel_byte_marks = mark_compact_vertices && parallel_counts.is_some();
    #[cfg(any(target_arch = "wasm32", not(target_has_atomic = "8")))]
    let parallel_byte_marks = false;
    if selected_count == 0 {
        return Err(MeshOpsError::EmptySelection);
    }
    check_resource(
        "output triangles",
        selected_count,
        limits.max_output_triangles,
    )?;
    check_unique_output_count("output triangles", selected_count)?;
    let mut preliminary_bytes = checked_bytes::<u32>(selected_count)?
        .checked_add(checked_bytes::<u32>(mesh.triangle_count())?)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "workspace bytes",
        })?;
    if mark_compact_vertices {
        preliminary_bytes = preliminary_bytes
            .checked_add(checked_bytes::<u32>(mesh.vertex_count())?)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "workspace bytes",
            })?;
    }
    if parallel_byte_marks {
        preliminary_bytes = preliminary_bytes
            .checked_add(checked_bytes::<u8>(mesh.vertex_count())?)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "workspace bytes",
            })?;
    }
    check_resource(
        "workspace bytes",
        preliminary_bytes,
        limits.max_workspace_bytes,
    )?;
    let mut compact_vertex_marks = if mark_compact_vertices {
        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
        if parallel_byte_marks {
            Some(CompactVertexMarks::ParallelBytes(filled_vec(
                mesh.vertex_count(),
                0_u8,
                "compact vertex byte marks",
            )?))
        } else {
            Some(CompactVertexMarks::Direct(filled_vec(
                mesh.vertex_count(),
                UniqueElementReindexMap::UNMAPPED,
                "compact vertex inverse map",
            )?))
        }
        #[cfg(any(target_arch = "wasm32", not(target_has_atomic = "8")))]
        {
            Some(CompactVertexMarks::Direct(filled_vec(
                mesh.vertex_count(),
                UniqueElementReindexMap::UNMAPPED,
                "compact vertex inverse map",
            )?))
        }
    } else {
        None
    };

    if let Some((chunk_size, counts)) = parallel_counts {
        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "32"))]
        let atomic_marks_address = compact_vertex_marks.as_mut().and_then(|marks| {
            if let CompactVertexMarks::Direct(marks) = marks {
                (std::mem::align_of::<std::sync::atomic::AtomicU32>()
                    == std::mem::align_of::<u32>())
                .then_some(marks.as_mut_ptr() as usize)
            } else {
                None
            }
        });
        #[cfg(any(target_arch = "wasm32", not(target_has_atomic = "32")))]
        let atomic_marks_address: Option<usize> = None;
        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
        let atomic_byte_marks_address = compact_vertex_marks.as_mut().and_then(|marks| {
            if let CompactVertexMarks::ParallelBytes(marks) = marks {
                Some(marks.as_mut_ptr() as usize)
            } else {
                None
            }
        });
        #[cfg(any(target_arch = "wasm32", not(target_has_atomic = "8")))]
        let atomic_byte_marks_address: Option<usize> = None;
        let mut selected = uninit_vec(selected_count, "triangle selection")?;
        let mut output_tail = selected.as_mut_slice();
        let mut tasks = Vec::with_capacity(counts.len());
        for (chunk, count) in counts.into_iter().enumerate() {
            let source_start = chunk * chunk_size;
            let source_end = (source_start + chunk_size).min(mask.len());
            let (output_chunk, next_output) = output_tail.split_at_mut(count);
            tasks.push((source_start, &mask[source_start..source_end], output_chunk));
            output_tail = next_output;
        }
        debug_assert!(output_tail.is_empty());
        tasks
            .into_par_iter()
            .for_each(|(source_start, mask_chunk, output_chunk)| {
                let mut output = 0_usize;
                for (local_source, &include) in mask_chunk.iter().enumerate() {
                    if include {
                        let source = (source_start + local_source) as u32;
                        output_chunk[output].write(source);
                        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
                        if let Some(address) = atomic_byte_marks_address {
                            use std::sync::atomic::{AtomicU8, Ordering};

                            // SAFETY: the selected triangle and its vertex IDs
                            // are validated by Mesh construction. Concurrent
                            // stores are idempotent membership marks.
                            let triangle =
                                unsafe { *mesh.triangles().get_unchecked(source as usize) };
                            for vertex in triangle {
                                let slot = unsafe {
                                    AtomicU8::from_ptr((address as *mut u8).add(vertex as usize))
                                };
                                slot.store(1, Ordering::Relaxed);
                            }
                        }
                        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "32"))]
                        if atomic_byte_marks_address.is_none()
                            && let Some(address) = atomic_marks_address
                        {
                            use std::sync::atomic::{AtomicU32, Ordering};

                            // SAFETY: `source` came from this mesh's mask, so
                            // Mesh validation bounds all three indices to the
                            // mark map. The allocation has AtomicU32 alignment,
                            // and every concurrent access in this scope is an
                            // idempotent relaxed atomic store of zero.
                            let triangle =
                                unsafe { *mesh.triangles().get_unchecked(source as usize) };
                            for vertex in triangle {
                                let slot = unsafe {
                                    AtomicU32::from_ptr((address as *mut u32).add(vertex as usize))
                                };
                                slot.store(0, Ordering::Relaxed);
                            }
                        }
                        output += 1;
                    }
                }
                debug_assert_eq!(output, output_chunk.len());
            });
        let selected = unsafe { assume_init_vec(selected) };
        if atomic_marks_address.is_none()
            && atomic_byte_marks_address.is_none()
            && let Some(CompactVertexMarks::Direct(marks)) = compact_vertex_marks.as_mut()
        {
            mark_selected_unique_vertices(mesh, &selected, marks);
        }
        return Ok(MaterializedUniqueMask {
            selected,
            compact_vertex_marks,
        });
    }

    let mut selected = vec_with_capacity(selected_count, "triangle selection")?;
    for (source, &include) in mask.iter().enumerate() {
        if include {
            selected.push(source as u32);
            if let Some(CompactVertexMarks::Direct(marks)) = compact_vertex_marks.as_mut() {
                mark_unique_triangle_vertices(mesh, source as u32, marks);
            }
        }
    }
    Ok(MaterializedUniqueMask {
        selected,
        compact_vertex_marks,
    })
}

fn unique_inverse_map(
    mut source_to_output: Vec<u32>,
    source_count: usize,
    output_to_source: &[u32],
) -> Vec<u32> {
    source_to_output.resize(source_count, UniqueElementReindexMap::UNMAPPED);
    for (output, &source) in output_to_source.iter().enumerate() {
        // SAFETY: the callers supply IDs below `source_count`: materialized
        // from a mask whose length was checked against this source domain,
        // or validated selections (`UniqueElementReindexMap`).
        unsafe { *source_to_output.get_unchecked_mut(source as usize) = output as u32 };
    }
    source_to_output
}

fn extract_selected(
    mesh: &Mesh,
    selected: Vec<u32>,
    options: MeshSubsetOptions,
) -> MeshOpsResult<MeshSubset> {
    let triangle_count = selected.len();
    let (vertex_count, mut remap) = match options.vertex_indexing {
        VertexIndexingPolicy::Compact => compact_vertex_sources(mesh, &selected, options.limits)?,
        VertexIndexingPolicy::Preserve => {
            check_output_counts(mesh.vertex_count(), triangle_count, options.limits)?;
            (mesh.vertex_count(), None)
        }
    };
    check_output_counts(vertex_count, triangle_count, options.limits)?;
    let layout = ChannelLayout::of(mesh);
    let required_bytes = subset_bytes(
        mesh.vertex_count(),
        mesh.triangle_count(),
        vertex_count,
        triangle_count,
        layout,
        remap.is_some(),
    )?;
    check_resource(
        "workspace bytes",
        required_bytes,
        options.limits.max_workspace_bytes,
    )?;

    // Small compact subsets without vertex channels fill positions and
    // provenance in one sequential pass; large ones compact the provenance in
    // chunks and gather every channel through it.
    let (vertices, attributes, vertex_sources) = if let Some(remap) = &mut remap
        && !layout.has_vertex_channels()
        && !pass_is_large(mesh.vertex_count())
    {
        let (vertices, vertex_sources) = compact_geometry_sources(mesh, remap, vertex_count)?;
        (vertices, MeshAttributes::default(), vertex_sources)
    } else {
        let vertex_sources = if let Some(remap) = &mut remap {
            compact_sources_from_remap(remap, vertex_count, mesh.vertex_count())?
        } else {
            identity_sources(mesh.vertex_count(), "vertex provenance")?
        };
        // Preserve indexing keeps every vertex in order: block copies.
        let preserved = remap.is_none();
        let vertices =
            subset_channel(mesh.vertices(), &vertex_sources, preserved, "output vertices")?;
        let source_attributes = mesh.attributes();
        let attributes = MeshAttributes {
            normals: optional_subset_channel(
                source_attributes.normals.as_deref(),
                &vertex_sources,
                preserved,
                "normals",
            )?,
            tangents: optional_subset_channel(
                source_attributes.tangents.as_deref(),
                &vertex_sources,
                preserved,
                "tangents",
            )?,
            tex_coords_0: optional_subset_channel(
                source_attributes.tex_coords_0.as_deref(),
                &vertex_sources,
                preserved,
                "texture coordinates",
            )?,
            colors_0: optional_subset_channel(
                source_attributes.colors_0.as_deref(),
                &vertex_sources,
                preserved,
                "colors",
            )?,
        };
        (vertices, attributes, vertex_sources)
    };

    let triangles = remap_selected_triangles(mesh, &selected, remap.as_deref())?;
    let triangle_materials =
        copy_optional_by_sources(mesh.triangle_materials(), &selected, "triangle materials")?;

    let vertex_map = if let Some(offsets) = remap.take() {
        ElementReindexMap::new_ordered_unique_reusing_offsets(
            mesh.vertex_count(),
            vertex_sources,
            offsets,
            "vertex reindex map",
        )?
    } else {
        ElementReindexMap::identity(vertex_sources, "vertex reindex map")?
    };
    let triangle_map = match selection_order(&selected) {
        SelectionOrder::Ascending => ElementReindexMap::new_ordered_unique(
            mesh.triangle_count(),
            selected,
            "triangle reindex map",
        )?,
        SelectionOrder::Descending => ElementReindexMap::new_descending_unique(
            mesh.triangle_count(),
            selected,
            "triangle reindex map",
        )?,
        SelectionOrder::Unordered => {
            ElementReindexMap::new(mesh.triangle_count(), selected, "triangle reindex map")?
        }
    };
    // Every position and channel is copied from an already validated Mesh, and
    // every compact index is constructed above. Defer the content fingerprint
    // until this result is actually reused as an input instead of rescanning
    // and hashing the complete freshly materialized subset here.
    let mesh = Mesh::from_boolean_output(vertices, triangles, attributes, triangle_materials);
    Ok(MeshSubset {
        mesh,
        maps: MeshReindexMaps {
            vertices: vertex_map,
            triangles: triangle_map,
        },
    })
}

fn extract_selected_unique(
    mesh: &Mesh,
    selected: Vec<u32>,
    compact_vertex_marks: Option<CompactVertexMarks>,
    options: MeshSubsetOptions,
) -> MeshOpsResult<UniqueMeshSubset> {
    extract_selected_unique_inner(mesh, selected, compact_vertex_marks, None, options)
}

/// [`extract_selected_unique`]; `triangle_inverse` is the triangle inverse
/// map when the caller already built it.
fn extract_selected_unique_inner(
    mesh: &Mesh,
    selected: Vec<u32>,
    compact_vertex_marks: Option<CompactVertexMarks>,
    triangle_inverse: Option<Vec<u32>>,
    options: MeshSubsetOptions,
) -> MeshOpsResult<UniqueMeshSubset> {
    let triangle_count = selected.len();
    check_unique_output_count("output triangles", triangle_count)?;

    let prepare_vertices = || match options.vertex_indexing {
        VertexIndexingPolicy::Compact => {
            compact_unique_vertex_maps(mesh, &selected, compact_vertex_marks, options.limits)
        }
        VertexIndexingPolicy::Preserve => {
            check_output_counts(mesh.vertex_count(), triangle_count, options.limits)?;
            check_unique_output_count("output vertices", mesh.vertex_count())?;
            let output_to_source = identity_sources(mesh.vertex_count(), "vertex forward map")?;
            let source_to_output = copied_vec(&output_to_source, "vertex inverse map")?;
            let vertices = copied_vec(mesh.vertices(), "output vertices")?;
            Ok((
                mesh.vertex_count(),
                source_to_output,
                output_to_source,
                vertices,
            ))
        }
    };
    // For modest maps, reserve on the caller so allocator ownership and
    // eventual freeing do not depend on which Rayon worker wins the join.
    // Giant maps retain worker-side allocation because moving that much
    // reservation work ahead of the join delays vertex preparation.
    #[cfg(not(target_arch = "wasm32"))]
    let triangle_inverse_allocation = (triangle_inverse.is_none()
        && mesh.triangle_count() <= UNIQUE_CALLER_INVERSE_MAX_TRIANGLES)
        .then(|| vec_with_capacity(mesh.triangle_count(), "triangle inverse map"));
    #[cfg(target_arch = "wasm32")]
    let triangle_inverse_allocation: Option<MeshOpsResult<Vec<u32>>> = None;
    let prepare_triangles = || match (triangle_inverse, triangle_inverse_allocation) {
        (Some(inverse), _) => Ok(inverse),
        (None, Some(allocation)) => {
            allocation.map(|map| unique_inverse_map(map, mesh.triangle_count(), &selected))
        }
        (None, None) => vec_with_capacity(mesh.triangle_count(), "triangle inverse map")
            .map(|map| unique_inverse_map(map, mesh.triangle_count(), &selected)),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (vertex_data, triangle_source_to_output) =
        if selected.len() >= 50_000 && rayon::current_num_threads() > 1 {
            rayon::join(prepare_vertices, prepare_triangles)
        } else {
            (prepare_vertices(), prepare_triangles())
        };
    #[cfg(target_arch = "wasm32")]
    let (vertex_data, triangle_source_to_output) = (prepare_vertices(), prepare_triangles());
    let (vertex_count, vertex_source_to_output, vertex_output_to_source, vertices) = vertex_data?;
    let triangle_source_to_output = triangle_source_to_output?;
    check_output_counts(vertex_count, triangle_count, options.limits)?;

    let layout = ChannelLayout::of(mesh);
    let required_bytes = unique_subset_bytes(
        mesh.vertex_count(),
        mesh.triangle_count(),
        vertex_count,
        triangle_count,
        layout,
    )?;
    check_resource(
        "workspace bytes",
        required_bytes,
        options.limits.max_workspace_bytes,
    )?;

    let source_attributes = mesh.attributes();
    let attributes = MeshAttributes {
        normals: copy_optional_by_sources(
            source_attributes.normals.as_deref(),
            &vertex_output_to_source,
            "normals",
        )?,
        tangents: copy_optional_by_sources(
            source_attributes.tangents.as_deref(),
            &vertex_output_to_source,
            "tangents",
        )?,
        tex_coords_0: copy_optional_by_sources(
            source_attributes.tex_coords_0.as_deref(),
            &vertex_output_to_source,
            "texture coordinates",
        )?,
        colors_0: copy_optional_by_sources(
            source_attributes.colors_0.as_deref(),
            &vertex_output_to_source,
            "colors",
        )?,
    };
    let triangle_remap = match options.vertex_indexing {
        VertexIndexingPolicy::Compact => Some(vertex_source_to_output.as_slice()),
        VertexIndexingPolicy::Preserve => None,
    };
    let triangles = remap_selected_triangles_unique(mesh, &selected, triangle_remap);
    let triangle_materials =
        copy_optional_by_sources(mesh.triangle_materials(), &selected, "triangle materials")?;

    let mesh = Mesh::from_boolean_output(vertices, triangles, attributes, triangle_materials);
    Ok(UniqueMeshSubset {
        mesh,
        maps: UniqueMeshReindexMaps {
            vertices: UniqueElementReindexMap::direct(vertex_output_to_source, vertex_source_to_output),
            triangles: UniqueElementReindexMap::direct(selected, triangle_source_to_output),
        },
    })
}

type CompactUniqueVertexMaps = (usize, Vec<u32>, Vec<u32>, Vec<[f32; 3]>);

fn compact_unique_vertex_maps(
    mesh: &Mesh,
    selected: &[u32],
    compact_vertex_marks: Option<CompactVertexMarks>,
    limits: MeshOpsLimits,
) -> MeshOpsResult<CompactUniqueVertexMaps> {
    let preliminary_bytes = checked_bytes::<u32>(mesh.vertex_count())?
        .checked_add(checked_bytes::<u32>(selected.len())?)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "workspace bytes",
        })?;
    check_resource(
        "workspace bytes",
        preliminary_bytes,
        limits.max_workspace_bytes,
    )?;
    let premarked = compact_vertex_marks.is_some();
    let mut source_to_output = match compact_vertex_marks {
        Some(CompactVertexMarks::Direct(marks)) => marks,
        #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
        Some(CompactVertexMarks::ParallelBytes(marks)) => {
            let (referenced, source_to_output, output_to_source, vertices) =
                compact_unique_byte_outputs(mesh, marks, limits)?;
            return Ok((referenced, source_to_output, output_to_source, vertices));
        }
        None => filled_vec(
            mesh.vertex_count(),
            UniqueElementReindexMap::UNMAPPED,
            "compact vertex inverse map",
        )?,
    };

    #[cfg(not(target_arch = "wasm32"))]
    if premarked && source_to_output.len() >= 131_072 && rayon::current_num_threads() > 1 {
        let (referenced, output_to_source, vertices) =
            compact_unique_outputs_parallel(mesh, &mut source_to_output, limits)?;
        return Ok((referenced, source_to_output, output_to_source, vertices));
    }

    #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "32"))]
    if !premarked
        && source_to_output.len() >= 131_072
        && selected.len() >= 200_000
        && rayon::current_num_threads() > 1
        && std::mem::align_of::<std::sync::atomic::AtomicU32>() == std::mem::align_of::<u32>()
    {
        mark_unique_vertices_parallel(mesh, selected, &mut source_to_output);
        let (referenced, output_to_source, vertices) =
            compact_unique_outputs_parallel(mesh, &mut source_to_output, limits)?;
        return Ok((referenced, source_to_output, output_to_source, vertices));
    }

    let referenced = if premarked {
        source_to_output
            .iter()
            .filter(|&&output| output != UniqueElementReindexMap::UNMAPPED)
            .count()
    } else {
        let mut referenced = 0_usize;
        for &source_triangle in selected {
            // SAFETY: `selected` was produced from this mesh's validated mask
            // and every vertex index belongs to the validated source mesh.
            let source_vertices =
                unsafe { mesh.triangles().get_unchecked(source_triangle as usize) };
            for &source_vertex in source_vertices {
                let output = unsafe { source_to_output.get_unchecked_mut(source_vertex as usize) };
                if *output == UniqueElementReindexMap::UNMAPPED {
                    *output = 0;
                    referenced = referenced
                        .checked_add(1)
                        .ok_or(MeshOpsError::CountOverflow {
                            resource: "output vertices",
                        })?;
                }
            }
        }
        referenced
    };
    check_resource("output vertices", referenced, limits.max_output_vertices)?;
    check_unique_output_count("output vertices", referenced)?;

    #[cfg(not(target_arch = "wasm32"))]
    if source_to_output.len() >= 131_072 && rayon::current_num_threads() > 1 {
        let (parallel_referenced, output_to_source, vertices) =
            compact_unique_outputs_parallel(mesh, &mut source_to_output, limits)?;
        debug_assert_eq!(parallel_referenced, referenced);
        return Ok((referenced, source_to_output, output_to_source, vertices));
    }

    let mut output_to_source = vec_with_capacity(referenced, "vertex forward map")?;
    let mut vertices = vec_with_capacity(referenced, "output vertices")?;
    for (source, output) in source_to_output.iter_mut().enumerate() {
        if *output != UniqueElementReindexMap::UNMAPPED {
            *output = output_to_source.len() as u32;
            output_to_source.push(source as u32);
            vertices.push(mesh.vertices()[source]);
        }
    }
    Ok((referenced, source_to_output, output_to_source, vertices))
}

fn mark_selected_unique_vertices(mesh: &Mesh, selected: &[u32], marks: &mut [u32]) {
    for &source in selected {
        mark_unique_triangle_vertices(mesh, source, marks);
    }
}

fn mark_unique_triangle_vertices(mesh: &Mesh, source: u32, marks: &mut [u32]) {
    // SAFETY: mask materialization bounds `source` to the validated mesh, and
    // Mesh construction bounds each triangle vertex to `marks`.
    let triangle = unsafe { *mesh.triangles().get_unchecked(source as usize) };
    for vertex in triangle {
        unsafe { *marks.get_unchecked_mut(vertex as usize) = 0 };
    }
}

#[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "32"))]
fn mark_unique_vertices_parallel(mesh: &Mesh, selected: &[u32], remap: &mut [u32]) {
    use std::sync::atomic::{AtomicU32, Ordering};

    let remap_address = remap.as_mut_ptr() as usize;
    let minimum_job = selected.len().div_ceil(UNIQUE_PARALLEL_JOBS);
    selected
        .par_iter()
        .with_min_len(minimum_job)
        .for_each(|&source| {
            // SAFETY: `selected` was materialized from this mesh's mask.
            let triangle = unsafe { *mesh.triangles().get_unchecked(source as usize) };
            for vertex in triangle {
                // SAFETY: Mesh validation bounds `vertex` to `remap`. The
                // caller verifies AtomicU32/u32 alignment, and all concurrent
                // accesses during this scope are relaxed atomic stores of the
                // same idempotent marker. The Rayon join ends before remap is
                // accessed non-atomically again.
                let slot = unsafe {
                    AtomicU32::from_ptr((remap_address as *mut u32).add(vertex as usize))
                };
                slot.store(0, Ordering::Relaxed);
            }
        });
}

#[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "8"))]
fn compact_unique_byte_outputs(
    mesh: &Mesh,
    marks: Vec<u8>,
    limits: MeshOpsLimits,
) -> MeshOpsResult<CompactUniqueVertexMaps> {
    let chunk_size = marks.len().div_ceil(UNIQUE_BYTE_COMPACTION_JOBS);
    let counts = marks
        .par_chunks(chunk_size)
        .map(|chunk| chunk.iter().filter(|&&mark| mark != 0).count())
        .collect::<Vec<_>>();
    let referenced = counts.iter().sum::<usize>();
    check_resource("output vertices", referenced, limits.max_output_vertices)?;
    check_unique_output_count("output vertices", referenced)?;

    let mut source_to_output = uninit_vec(mesh.vertex_count(), "compact vertex inverse map")?;
    let mut output_to_source = uninit_vec(referenced, "vertex forward map")?;
    let mut vertices = uninit_vec(referenced, "output vertices")?;
    let mut source_tail = source_to_output.as_mut_slice();
    let mut output_tail = output_to_source.as_mut_slice();
    let mut vertex_tail = vertices.as_mut_slice();
    let mut source_start = 0_usize;
    let mut output_start = 0_usize;
    let dense_marks = marks.len() <= UNIQUE_DENSE_RUN_MAX_VERTICES
        && referenced >= marks.len().saturating_sub(marks.len() / 16);
    let mut tasks = Vec::with_capacity(counts.len());
    for (mark_chunk, count) in marks.chunks(chunk_size).zip(counts) {
        let source_len = mark_chunk.len();
        let (source_chunk, next_source) = source_tail.split_at_mut(source_len);
        let (output_chunk, next_output) = output_tail.split_at_mut(count);
        let (vertex_chunk, next_vertices) = vertex_tail.split_at_mut(count);
        tasks.push((
            source_start,
            output_start,
            mark_chunk,
            source_chunk,
            output_chunk,
            vertex_chunk,
        ));
        source_tail = next_source;
        output_tail = next_output;
        vertex_tail = next_vertices;
        source_start += source_len;
        output_start += count;
    }
    debug_assert!(source_tail.is_empty() && output_tail.is_empty() && vertex_tail.is_empty());

    tasks.into_par_iter().for_each(
        |(source_start, output_start, mark_chunk, source_chunk, output_chunk, vertex_chunk)| {
            if dense_marks {
                if output_chunk.len() == mark_chunk.len() {
                    for offset in 0..mark_chunk.len() {
                        // A chunk whose selected count equals its source
                        // length is entirely referenced, so both maps are
                        // affine and no mark scan is necessary.
                        unsafe {
                            source_chunk
                                .get_unchecked_mut(offset)
                                .write((output_start + offset) as u32);
                            output_chunk
                                .get_unchecked_mut(offset)
                                .write((source_start + offset) as u32);
                        }
                    }
                    // SAFETY: the complete source and destination chunks are
                    // disjoint, equally sized, and the destination is written
                    // exactly once before `assume_init_vec`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mesh.vertices().as_ptr().add(source_start),
                            vertex_chunk.as_mut_ptr().cast(),
                            mark_chunk.len(),
                        );
                    }
                    return;
                }
                let mut local_source = 0_usize;
                let mut local_output = 0_usize;
                while local_source < mark_chunk.len() {
                    if mark_chunk[local_source] == 0 {
                        source_chunk[local_source].write(UniqueElementReindexMap::UNMAPPED);
                        local_source += 1;
                        continue;
                    }
                    let run_start = local_source;
                    local_source += 1;
                    while local_source < mark_chunk.len() && mark_chunk[local_source] != 0 {
                        local_source += 1;
                    }
                    let run_len = local_source - run_start;
                    for offset in 0..run_len {
                        // SAFETY: `run_start + offset` belongs to the current
                        // mark chunk, while the precomputed selected count
                        // bounds `local_output + offset` to the output chunk.
                        unsafe {
                            source_chunk
                                .get_unchecked_mut(run_start + offset)
                                .write((output_start + local_output + offset) as u32);
                            output_chunk
                                .get_unchecked_mut(local_output + offset)
                                .write((source_start + run_start + offset) as u32);
                        }
                    }
                    // SAFETY: the source and destination ranges are disjoint,
                    // both contain `run_len` elements, and the destination is
                    // initialized exactly once before `assume_init_vec`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mesh.vertices().as_ptr().add(source_start + run_start),
                            vertex_chunk.as_mut_ptr().add(local_output).cast(),
                            run_len,
                        );
                    }
                    local_output += run_len;
                }
                debug_assert_eq!(local_output, output_chunk.len());
                return;
            }

            let mut local_output = 0_usize;
            for (local_source, (mark, output)) in mark_chunk.iter().zip(source_chunk).enumerate() {
                if *mark != 0 {
                    let source = source_start + local_source;
                    output.write((output_start + local_output) as u32);
                    output_chunk[local_output].write(source as u32);
                    vertex_chunk[local_output].write(mesh.vertices()[source]);
                    local_output += 1;
                } else {
                    output.write(UniqueElementReindexMap::UNMAPPED);
                }
            }
            debug_assert_eq!(local_output, output_chunk.len());
        },
    );
    let source_to_output = unsafe { assume_init_vec(source_to_output) };
    let output_to_source = unsafe { assume_init_vec(output_to_source) };
    let vertices = unsafe { assume_init_vec(vertices) };
    Ok((referenced, source_to_output, output_to_source, vertices))
}

#[cfg(not(target_arch = "wasm32"))]
fn compact_unique_outputs_parallel(
    mesh: &Mesh,
    source_to_output: &mut [u32],
    limits: MeshOpsLimits,
) -> MeshOpsResult<(usize, Vec<u32>, Vec<[f32; 3]>)> {
    let chunk_size = source_to_output.len().div_ceil(UNIQUE_PARALLEL_JOBS);
    let counts = source_to_output
        .par_chunks(chunk_size)
        .map(|chunk| {
            chunk
                .iter()
                .filter(|&&output| output != UniqueElementReindexMap::UNMAPPED)
                .count()
        })
        .collect::<Vec<_>>();
    let referenced = counts.iter().sum::<usize>();
    check_resource("output vertices", referenced, limits.max_output_vertices)?;
    check_unique_output_count("output vertices", referenced)?;

    let mut output_to_source = uninit_vec(referenced, "vertex forward map")?;
    let mut vertices = uninit_vec(referenced, "output vertices")?;
    let mut source_tail = source_to_output;
    let mut output_tail = output_to_source.as_mut_slice();
    let mut vertex_tail = vertices.as_mut_slice();
    let mut source_start = 0_usize;
    let mut output_start = 0_usize;
    let mut tasks = Vec::with_capacity(counts.len());
    for count in counts {
        let source_len = chunk_size.min(source_tail.len());
        let (source_chunk, next_source) = source_tail.split_at_mut(source_len);
        let (output_chunk, next_output) = output_tail.split_at_mut(count);
        let (vertex_chunk, next_vertices) = vertex_tail.split_at_mut(count);
        tasks.push((
            source_start,
            output_start,
            source_chunk,
            output_chunk,
            vertex_chunk,
        ));
        source_tail = next_source;
        output_tail = next_output;
        vertex_tail = next_vertices;
        source_start += source_len;
        output_start += count;
    }
    debug_assert!(source_tail.is_empty() && output_tail.is_empty() && vertex_tail.is_empty());

    tasks.into_par_iter().for_each(
        |(source_start, output_start, source_chunk, output_chunk, vertex_chunk)| {
            let mut local_output = 0_usize;
            for (local_source, output) in source_chunk.iter_mut().enumerate() {
                if *output != UniqueElementReindexMap::UNMAPPED {
                    *output = (output_start + local_output) as u32;
                    output_chunk[local_output].write((source_start + local_source) as u32);
                    vertex_chunk[local_output].write(mesh.vertices()[source_start + local_source]);
                    local_output += 1;
                }
            }
            debug_assert_eq!(local_output, output_chunk.len());
        },
    );
    let output_to_source = unsafe { assume_init_vec(output_to_source) };
    let vertices = unsafe { assume_init_vec(vertices) };
    Ok((referenced, output_to_source, vertices))
}

fn remap_selected_triangles_unique(
    mesh: &Mesh,
    selected: &[u32],
    remap: Option<&[u32]>,
) -> Vec<[u32; 3]> {
    #[cfg(not(target_arch = "wasm32"))]
    if selected.len() >= 100_000 && rayon::current_num_threads() > 1 {
        // Chunks of PASS_CHUNK triangles on the thread pool. The allocation
        // cannot fail for a count the selection already holds in memory.
        if let Ok(triangles) = generated_vec(selected.len(), "output triangles", |base| {
            let mut next = counting_from(base);
            move || {
                // SAFETY: mask materialization and Mesh validation establish
                // both the source-triangle and compact-remap index bounds.
                let triangle = unsafe { *mesh.triangles().get_unchecked(selected[next()] as usize) };
                remap_triangle_unique(triangle, remap)
            }
        }) {
            return triangles;
        }
    }

    selected
        .iter()
        .map(|&source| {
            // SAFETY: `source` was materialized from this mesh's mask.
            let triangle = unsafe { *mesh.triangles().get_unchecked(source as usize) };
            remap_triangle_unique(triangle, remap)
        })
        .collect()
}

fn remap_triangle_unique(source: [u32; 3], remap: Option<&[u32]>) -> [u32; 3] {
    let Some(remap) = remap else {
        return source;
    };
    // SAFETY: Mesh construction validated all three indices against the same
    // vertex domain used to construct `remap`.
    let target = unsafe {
        [
            *remap.get_unchecked(source[0] as usize),
            *remap.get_unchecked(source[1] as usize),
            *remap.get_unchecked(source[2] as usize),
        ]
    };
    debug_assert!(!target.contains(&UniqueElementReindexMap::UNMAPPED));
    target
}

fn compact_vertex_sources(
    mesh: &Mesh,
    selected: &[u32],
    limits: MeshOpsLimits,
) -> MeshOpsResult<CompactVertexMapping> {
    let remap_slots = mesh
        .vertex_count()
        .checked_add(1)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "compact vertex remap",
        })?;
    let remap_bytes = checked_bytes::<usize>(remap_slots)?;
    let preliminary_bytes = remap_bytes
        .checked_add(checked_bytes::<u32>(selected.len())?)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "workspace bytes",
        })?;
    check_resource(
        "workspace bytes",
        preliminary_bytes,
        limits.max_workspace_bytes,
    )?;
    let remap_capacity = mesh
        .vertex_count()
        .checked_add(1)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "compact vertex remap",
        })?;
    let mut remap = vec_with_capacity(remap_capacity, "compact vertex remap")?;
    #[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "ptr"))]
    if pass_is_parallel(mesh.vertex_count()) {
        let referenced = mark_vertices_parallel(mesh, selected, &mut remap);
        check_resource("output vertices", referenced, limits.max_output_vertices)?;
        check_index_count("output vertices", referenced)?;
        return Ok((referenced, Some(remap)));
    }
    remap.resize(mesh.vertex_count(), UNMAPPED_VERTEX);
    let mut referenced = 0_usize;
    for &source_triangle in selected {
        for &source_vertex in &mesh.triangles()[source_triangle as usize] {
            let target = &mut remap[source_vertex as usize];
            if *target == UNMAPPED_VERTEX {
                *target = 0;
                referenced = referenced
                    .checked_add(1)
                    .ok_or(MeshOpsError::CountOverflow {
                        resource: "output vertices",
                    })?;
            }
        }
    }
    check_resource("output vertices", referenced, limits.max_output_vertices)?;
    check_index_count("output vertices", referenced)?;
    Ok((referenced, Some(remap)))
}

fn remap_selected_triangles(
    mesh: &Mesh,
    selected: &[u32],
    remap: Option<&[usize]>,
) -> MeshOpsResult<Vec<[u32; 3]>> {
    let Some(remap) = remap else {
        // Preserved vertex indexing: the selected triangles as they are.
        return copy_by_sources(mesh.triangles(), selected, "output triangles");
    };
    // Every vertex of a selected triangle was marked and numbered, so an
    // unmapped one is an internal inconsistency; it is recorded and reported
    // after the pass instead of making the gather fallible.
    let unmapped = std::sync::atomic::AtomicBool::new(false);
    let triangles = generated_vec(selected.len(), "output triangles", |base| {
        let mut next = counting_from(base);
        let unmapped = &unmapped;
        move || {
            mesh.triangles()[selected[next()] as usize].map(|source_vertex| {
                let output = remap[source_vertex as usize];
                if output == UNMAPPED_VERTEX {
                    unmapped.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                debug_assert!(output == UNMAPPED_VERTEX || output <= u32::MAX as usize);
                output as u32
            })
        }
    })?;
    if unmapped.into_inner() {
        return Err(MeshOpsError::CountOverflow {
            resource: "compact vertex remap",
        });
    }
    Ok(triangles)
}

/// Whether a triangle selection is strictly ascending, strictly descending or
/// neither (a selection of fewer than two IDs counts as ascending).
enum SelectionOrder {
    Ascending,
    Descending,
    Unordered,
}

fn selection_order(ids: &[u32]) -> SelectionOrder {
    // Branch-free blocks of neighbour comparisons; an unordered selection
    // ends after the block that shows it.
    const BLOCK: usize = 4_096;
    let (mut ascending, mut descending) = (true, true);
    let pairs = ids.len().saturating_sub(1);
    let mut start = 0;
    while start < pairs && (ascending || descending) {
        let end = (start + BLOCK).min(pairs);
        for (&left, &right) in ids[start..end].iter().zip(&ids[start + 1..=end]) {
            ascending &= left < right;
            descending &= left > right;
        }
        start = end;
    }
    if ascending {
        SelectionOrder::Ascending
    } else if descending {
        SelectionOrder::Descending
    } else {
        SelectionOrder::Unordered
    }
}

/// The marks of [`compact_vertex_sources`] on the thread pool. Fills `remap`
/// (empty, its capacity reserved by the caller) with one slot per vertex: 0
/// for the vertices of the selected triangles, [`UNMAPPED_VERTEX`] for the
/// others. Returns the number of marked vertices.
#[cfg(all(not(target_arch = "wasm32"), target_has_atomic = "ptr"))]
fn mark_vertices_parallel(mesh: &Mesh, selected: &[u32], remap: &mut Vec<usize>) -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const _: () = assert!(std::mem::align_of::<AtomicUsize>() == std::mem::align_of::<usize>());

    let count = mesh.vertex_count();
    assert!(remap.is_empty() && remap.capacity() >= count);
    remap.spare_capacity_mut()[..count]
        .par_chunks_mut(PASS_CHUNK)
        .for_each(|slots| {
            for slot in slots {
                slot.write(UNMAPPED_VERTEX);
            }
        });
    // SAFETY: the pass above wrote the first `count` slots.
    unsafe { remap.set_len(count) };
    // SAFETY: AtomicUsize has the size, alignment (asserted above) and bit
    // validity of usize. `remap` is exclusively borrowed, and until the pass
    // below has joined it is accessed through this view only.
    let marks: &[AtomicUsize] =
        unsafe { std::slice::from_raw_parts(remap.as_mut_ptr().cast::<AtomicUsize>(), count) };
    let triangles = mesh.triangles();
    selected.par_chunks(PASS_CHUNK).for_each(|ids| {
        for &source in ids {
            for vertex in triangles[source as usize] {
                // Concurrent stores to one slot write the same value.
                marks[vertex as usize].store(0, Ordering::Relaxed);
            }
        }
    });
    remap
        .par_chunks(PASS_CHUNK)
        .map(|slots| slots.iter().filter(|&&slot| slot != UNMAPPED_VERTEX).count())
        .sum()
}

/// [`compact_sources_from_remap`] in chunks on the thread pool: every chunk
/// counts its marked vertices, and then numbers them from the count of the
/// chunks before it.
#[cfg(not(target_arch = "wasm32"))]
fn compact_sources_parallel(remap: &mut [usize], referenced: usize) -> MeshOpsResult<Vec<u32>> {
    let counts: Vec<usize> = remap
        .par_chunks(PASS_CHUNK)
        .map(|slots| slots.iter().filter(|&&slot| slot != UNMAPPED_VERTEX).count())
        .collect();
    if counts.iter().sum::<usize>() != referenced {
        return Err(MeshOpsError::CountOverflow {
            resource: "compact vertex remap",
        });
    }
    let mut sources = vec_with_capacity(referenced, "vertex provenance")?;
    let mut tasks = vec_with_capacity(counts.len(), "vertex provenance")?;
    let mut tail = &mut sources.spare_capacity_mut()[..referenced];
    let mut first_output = 0_usize;
    for (chunk, (slots, count)) in remap.chunks_mut(PASS_CHUNK).zip(counts).enumerate() {
        let (outputs, rest) = std::mem::take(&mut tail).split_at_mut(count);
        tail = rest;
        tasks.push((chunk * PASS_CHUNK, first_output, slots, outputs));
        first_output += count;
    }
    tasks
        .into_par_iter()
        .for_each(|(first_source, first_output, slots, outputs)| {
            let mut written = 0_usize;
            for (local, slot) in slots.iter_mut().enumerate() {
                if *slot != UNMAPPED_VERTEX {
                    *slot = first_output + written;
                    // The caller bounded the vertex count to u32.
                    outputs[written].write((first_source + local) as u32);
                    written += 1;
                }
            }
            assert_eq!(written, outputs.len());
        });
    // SAFETY: the chunk counts sum to `referenced`, the chunks' output ranges
    // tile the first `referenced` spare slots, and every chunk wrote all of
    // its range (asserted above).
    unsafe { sources.set_len(referenced) };
    Ok(sources)
}

fn compact_sources_from_remap(
    remap: &mut [usize],
    referenced: usize,
    source_count: usize,
) -> MeshOpsResult<Vec<u32>> {
    #[cfg(not(target_arch = "wasm32"))]
    if pass_is_parallel(remap.len()) {
        check_index_count("source vertices", source_count)?;
        return compact_sources_parallel(remap, referenced);
    }
    let mut sources = vec_with_capacity(referenced, "vertex provenance")?;
    for (source, target) in remap.iter_mut().enumerate() {
        if *target != UNMAPPED_VERTEX {
            let output = u32::try_from(sources.len()).map_err(|_| MeshOpsError::IndexOverflow {
                entity: "output vertices",
                count: referenced,
            })?;
            *target = output as usize;
            sources.push(
                u32::try_from(source).map_err(|_| MeshOpsError::IndexOverflow {
                    entity: "source vertices",
                    count: source_count,
                })?,
            );
        }
    }
    Ok(sources)
}

fn compact_geometry_sources(
    mesh: &Mesh,
    remap: &mut [usize],
    referenced: usize,
) -> MeshOpsResult<(Vec<[f32; 3]>, Vec<u32>)> {
    let source_count = mesh.vertex_count();
    let mut vertices = vec_with_capacity(referenced, "output vertices")?;
    let mut output_to_source = vec_with_capacity(referenced, "vertex reindex map")?;
    for (source, target) in remap.iter_mut().enumerate() {
        if *target != UNMAPPED_VERTEX {
            let output =
                u32::try_from(output_to_source.len()).map_err(|_| MeshOpsError::IndexOverflow {
                    entity: "output vertices",
                    count: referenced,
                })?;
            let source = u32::try_from(source).map_err(|_| MeshOpsError::IndexOverflow {
                entity: "source vertices",
                count: source_count,
            })?;
            *target = output as usize;
            vertices.push(mesh.vertices()[source as usize]);
            output_to_source.push(source);
        }
    }
    debug_assert_eq!(output_to_source.len(), referenced);
    Ok((vertices, output_to_source))
}

impl ElementReindexMap {
    fn new_ordered_unique_reusing_offsets(
        source_count: usize,
        output_to_source: Vec<u32>,
        mut offsets: Vec<usize>,
        resource: &'static str,
    ) -> MeshOpsResult<Self> {
        if offsets.len() != source_count || offsets.capacity() <= source_count {
            return Err(MeshOpsError::CountOverflow { resource });
        }
        offsets.push(0);
        fill_ordered_unique_offsets(&output_to_source, source_count, &mut offsets, resource)?;
        let source_to_output = identity_output_ids(output_to_source.len(), resource)?;
        Ok(Self {
            output_to_source,
            source_to_output_offsets: offsets,
            source_to_output,
        })
    }

    /// The map of the identity selection `0..count` (`output_to_source` is
    /// that sequence): the result of [`Self::new`], written directly.
    fn identity(output_to_source: Vec<u32>, resource: &'static str) -> MeshOpsResult<Self> {
        let count = output_to_source.len();
        let offset_count = count.checked_add(1).ok_or(MeshOpsError::CountOverflow {
            resource: "reindex offsets",
        })?;
        Ok(Self {
            source_to_output_offsets: generated_vec(offset_count, resource, counting_from)?,
            source_to_output: identity_output_ids(count, resource)?,
            output_to_source,
        })
    }

    /// The map of a strictly descending selection of valid sources: the
    /// result of [`Self::new`], written directly. The offset of a source is
    /// the number of selected sources below it, which a chunk finds for its
    /// first source by binary search and then counts along.
    fn new_descending_unique(
        source_count: usize,
        output_to_source: Vec<u32>,
        resource: &'static str,
    ) -> MeshOpsResult<Self> {
        let outputs = output_to_source.len();
        let offset_count = source_count
            .checked_add(1)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "reindex offsets",
            })?;
        let ids = output_to_source.as_slice();
        let source_to_output_offsets = generated_vec(offset_count, resource, |base| {
            let mut source = base;
            let mut below = outputs - ids.partition_point(|&id| id as usize >= base);
            move || {
                let offset = below;
                if below < outputs && ids[outputs - 1 - below] as usize == source {
                    below += 1;
                }
                source += 1;
                offset
            }
        })?;
        let source_to_output = generated_vec(outputs, resource, |base| {
            let mut next = counting_from(base);
            move || (outputs - 1 - next()) as u32
        })?;
        Ok(Self {
            output_to_source,
            source_to_output_offsets,
            source_to_output,
        })
    }

    fn new_ordered_unique(
        source_count: usize,
        output_to_source: Vec<u32>,
        resource: &'static str,
    ) -> MeshOpsResult<Self> {
        let offset_count = source_count
            .checked_add(1)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "reindex offsets",
            })?;
        let mut offsets = vec_with_capacity(offset_count, resource)?;
        offsets.resize(offset_count, 0);
        fill_ordered_unique_offsets(&output_to_source, source_count, &mut offsets, resource)?;
        let source_to_output = identity_output_ids(output_to_source.len(), resource)?;
        Ok(Self {
            output_to_source,
            source_to_output_offsets: offsets,
            source_to_output,
        })
    }

    fn new(
        source_count: usize,
        output_to_source: Vec<u32>,
        resource: &'static str,
    ) -> MeshOpsResult<Self> {
        let offset_count = source_count
            .checked_add(1)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "reindex offsets",
            })?;
        let mut offsets = vec_with_capacity(offset_count, resource)?;
        offsets.resize(offset_count, 0_usize);
        for &source in &output_to_source {
            let slot = (source as usize)
                .checked_add(1)
                .ok_or(MeshOpsError::CountOverflow {
                    resource: "reindex offsets",
                })?;
            debug_assert!(slot < offsets.len());
            offsets[slot] = offsets[slot]
                .checked_add(1)
                .ok_or(MeshOpsError::CountOverflow { resource })?;
        }
        for source in 0..source_count {
            offsets[source + 1] = offsets[source + 1]
                .checked_add(offsets[source])
                .ok_or(MeshOpsError::CountOverflow { resource })?;
        }
        let mut cursor = vec_with_capacity(source_count, resource)?;
        cursor.extend_from_slice(&offsets[..source_count]);
        let mut source_to_output = vec_with_capacity(output_to_source.len(), resource)?;
        source_to_output.resize(output_to_source.len(), 0_u32);
        for (output, &source) in output_to_source.iter().enumerate() {
            let source = source as usize;
            let destination = cursor[source];
            source_to_output[destination] =
                u32::try_from(output).map_err(|_| MeshOpsError::IndexOverflow {
                    entity: "output map IDs",
                    count: output_to_source.len(),
                })?;
            cursor[source] = destination
                .checked_add(1)
                .ok_or(MeshOpsError::CountOverflow { resource })?;
        }
        Ok(Self {
            output_to_source,
            source_to_output_offsets: offsets,
            source_to_output,
        })
    }
}

fn fill_ordered_unique_offsets(
    output_to_source: &[u32],
    source_count: usize,
    offsets: &mut [usize],
    resource: &'static str,
) -> MeshOpsResult<()> {
    if offsets.len() != source_count.saturating_add(1)
        || output_to_source
            .last()
            .is_some_and(|&source| source as usize >= source_count)
        || output_to_source.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(MeshOpsError::CountOverflow { resource });
    }

    #[cfg(not(target_arch = "wasm32"))]
    if source_count >= 262_144 && rayon::current_num_threads() > 1 {
        offsets
            .par_chunks_mut(16_384)
            .enumerate()
            .for_each(|(chunk, slots)| {
                let first_source = chunk * 16_384;
                let mut output =
                    output_to_source.partition_point(|&source| (source as usize) < first_source);
                for (local, slot) in slots.iter_mut().enumerate() {
                    let source = first_source + local;
                    while output < output_to_source.len()
                        && (output_to_source[output] as usize) < source
                    {
                        output += 1;
                    }
                    *slot = output;
                }
            });
        return Ok(());
    }

    let mut output = 0;
    for (source, slot) in offsets.iter_mut().enumerate() {
        while output < output_to_source.len() && (output_to_source[output] as usize) < source {
            output += 1;
        }
        *slot = output;
    }
    Ok(())
}

fn identity_output_ids(count: usize, resource: &'static str) -> MeshOpsResult<Vec<u32>> {
    check_index_count("output map IDs", count)?;
    generated_vec(count, resource, |base| {
        let mut next = counting_from(base);
        move || next().min(u32::MAX as usize) as u32
    })
}

#[derive(Clone, Copy)]
struct ChannelLayout {
    normals: bool,
    tangents: bool,
    tex_coords_0: bool,
    colors_0: bool,
    triangle_materials: bool,
}

impl ChannelLayout {
    fn has_vertex_channels(self) -> bool {
        self.normals || self.tangents || self.tex_coords_0 || self.colors_0
    }

    fn of(mesh: &Mesh) -> Self {
        Self::of_view(&MeshSourceView::of(mesh))
    }

    fn of_view(view: &MeshSourceView<'_>) -> Self {
        Self {
            normals: view.attributes.normals.is_some(),
            tangents: view.attributes.tangents.is_some(),
            tex_coords_0: view.attributes.tex_coords_0.is_some(),
            colors_0: view.attributes.colors_0.is_some(),
            triangle_materials: view.triangle_materials.is_some(),
        }
    }

    fn check_view(self, input: usize, view: &MeshSourceView<'_>) -> MeshOpsResult<()> {
        let actual = Self::of_view(view);
        for (channel, expected, actual) in [
            ("normal channel", self.normals, actual.normals),
            ("tangent channel", self.tangents, actual.tangents),
            (
                "texture-coordinate channel",
                self.tex_coords_0,
                actual.tex_coords_0,
            ),
            ("color channel", self.colors_0, actual.colors_0),
            (
                "triangle-material channel",
                self.triangle_materials,
                actual.triangle_materials,
            ),
        ] {
            if expected != actual {
                return Err(MeshOpsError::IncompatibleChannelLayout {
                    input,
                    channel,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }
}

type ChannelPair<'a, T> = (&'a [T], &'a mut [MaybeUninit<T>]);

/// One chunk of every vertex channel of an appended source.
struct VertexChunk<'a> {
    base: usize,
    positions: ChannelPair<'a, [f32; 3]>,
    sources: &'a mut [MaybeUninit<MeshElementSource>],
    normals: Option<ChannelPair<'a, [f32; 3]>>,
    tangents: Option<ChannelPair<'a, [f32; 4]>>,
    tex_coords_0: Option<ChannelPair<'a, [f32; 2]>>,
    colors_0: Option<ChannelPair<'a, [f32; 4]>>,
}

/// One chunk of every triangle channel of an appended source.
struct TriangleChunk<'a> {
    base: usize,
    triangles: &'a mut [MaybeUninit<[u32; 3]>],
    sources: &'a mut [MaybeUninit<MeshElementSource>],
    materials: Option<&'a mut [MaybeUninit<u32>]>,
}

fn pair_chunks<'a, T>(
    pair: Option<ChannelPair<'a, T>>,
) -> Option<impl Iterator<Item = ChannelPair<'a, T>>> {
    pair.map(|(source, output)| source.chunks(PASS_CHUNK).zip(output.chunks_mut(PASS_CHUNK)))
}

/// Writes a block copy of `source` into `output`.
fn write_copy<T: Copy>(source: &[T], output: &mut [MaybeUninit<T>]) {
    assert_eq!(source.len(), output.len());
    // SAFETY: both slices hold `source.len()` elements, they cannot overlap
    // (`output` is exclusively borrowed) and MaybeUninit<T> has T's layout.
    unsafe {
        std::ptr::copy_nonoverlapping(source.as_ptr(), output.as_mut_ptr().cast::<T>(), source.len());
    }
}

/// Grows `values` by `count` elements that were written into its spare capacity.
///
/// # Safety
/// The first `count` spare slots must be initialized.
unsafe fn commit_spare<T>(values: &mut Vec<T>, count: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe { values.set_len(values.len() + count) };
}

/// The earlier of two failures `(element, channel rank)`.
fn first_failure(left: Option<(usize, u8)>, right: Option<(usize, u8)>) -> Option<(usize, u8)> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (left, right) => left.or(right),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pass_is_parallel(elements: usize) -> bool {
    elements >= PASS_PARALLEL_MIN && rayon::current_num_threads() > 1
}

/// Whether a pass over `elements` runs on the thread pool (never on wasm32).
fn pass_is_large(elements: usize) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    let large = pass_is_parallel(elements);
    #[cfg(target_arch = "wasm32")]
    let large = {
        let _ = elements;
        false
    };
    large
}

/// Appends every source: every channel is written chunk by chunk into the
/// capacity the caller reserved, with the per-element arithmetic, the output
/// order and the first error of a sequential per-vertex loop (the lowest
/// input, then its lowest source vertex; its position before its normal
/// before its tangent). The vertex and triangle chunks of all sources run as
/// one pass, on the thread pool when a source has a large channel. Lengths
/// change only after every chunk succeeded.
#[allow(clippy::too_many_arguments)]
fn append_sources(
    sources: &[ConcatenationSource<'_>],
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<[u32; 3]>,
    attributes: &mut MeshAttributes,
    triangle_materials: &mut Option<Vec<u32>>,
    output_vertex_sources: &mut Vec<MeshElementSource>,
    output_triangle_sources: &mut Vec<MeshElementSource>,
    vertex_offsets: &mut Vec<usize>,
    triangle_offsets: &mut Vec<usize>,
) -> MeshOpsResult<()> {
    let vertex_total: usize = sources.iter().map(|source| source.view.vertices.len()).sum();
    let triangle_total: usize = sources.iter().map(ConcatenationSource::triangle_count).sum();
    let largest = sources
        .iter()
        .map(|source| source.view.vertices.len().max(source.triangle_count()))
        .max()
        .unwrap_or(0);
    let MeshAttributes {
        normals,
        tangents,
        tex_coords_0,
        colors_0,
    } = attributes;
    let mut position_spare = &mut vertices.spare_capacity_mut()[..vertex_total];
    let mut vertex_source_spare = &mut output_vertex_sources.spare_capacity_mut()[..vertex_total];
    let mut normal_spare = normals.as_mut().map(|output| &mut output.spare_capacity_mut()[..vertex_total]);
    let mut tangent_spare = tangents.as_mut().map(|output| &mut output.spare_capacity_mut()[..vertex_total]);
    let mut tex_coord_spare =
        tex_coords_0.as_mut().map(|output| &mut output.spare_capacity_mut()[..vertex_total]);
    let mut color_spare = colors_0.as_mut().map(|output| &mut output.spare_capacity_mut()[..vertex_total]);
    let mut triangle_spare = &mut triangles.spare_capacity_mut()[..triangle_total];
    let mut triangle_source_spare = &mut output_triangle_sources.spare_capacity_mut()[..triangle_total];
    let mut material_spare =
        triangle_materials.as_mut().map(|output| &mut output.spare_capacity_mut()[..triangle_total]);

    let mut jobs = Vec::new();
    let (mut vertex_offset, mut triangle_offset) = (0_usize, 0_usize);
    for (input, source) in sources.iter().enumerate() {
        vertex_offsets.push(vertex_offset);
        triangle_offsets.push(triangle_offset);
        let view = source.view;
        let vertex_count = view.vertices.len();
        let triangle_count = source.triangle_count();
        let positions = split_spare(&mut position_spare, vertex_count);
        let mut vertex_sources = split_spare(&mut vertex_source_spare, vertex_count).chunks_mut(PASS_CHUNK);
        let mut normal_chunks = pair_chunks(pair_spare(
            view.attributes.normals.as_deref(),
            &mut normal_spare,
            vertex_count,
        ));
        let mut tangent_chunks = pair_chunks(pair_spare(
            view.attributes.tangents.as_deref(),
            &mut tangent_spare,
            vertex_count,
        ));
        let mut tex_coord_chunks = pair_chunks(pair_spare(
            view.attributes.tex_coords_0.as_deref(),
            &mut tex_coord_spare,
            vertex_count,
        ));
        let mut color_chunks = pair_chunks(pair_spare(
            view.attributes.colors_0.as_deref(),
            &mut color_spare,
            vertex_count,
        ));
        for (index, positions) in view
            .vertices
            .chunks(PASS_CHUNK)
            .zip(positions.chunks_mut(PASS_CHUNK))
            .enumerate()
        {
            jobs.push(AppendJob::Vertices(
                input,
                VertexChunk {
                    base: index * PASS_CHUNK,
                    positions,
                    sources: vertex_sources.next().expect("one chunk per channel"),
                    normals: normal_chunks.as_mut().and_then(Iterator::next),
                    tangents: tangent_chunks.as_mut().and_then(Iterator::next),
                    tex_coords_0: tex_coord_chunks.as_mut().and_then(Iterator::next),
                    colors_0: color_chunks.as_mut().and_then(Iterator::next),
                },
            ));
        }
        let mut triangle_sources =
            split_spare(&mut triangle_source_spare, triangle_count).chunks_mut(PASS_CHUNK);
        let mut material_chunks = match (view.triangle_materials, material_spare.as_mut()) {
            (Some(_), Some(spare)) => Some(split_spare(spare, triangle_count).chunks_mut(PASS_CHUNK)),
            (None, None) => None,
            _ => unreachable!("check_view keeps every input's channel layout"),
        };
        // `check_output_counts` and the input-count check bound every
        // offset and index to u32.
        for (index, output) in split_spare(&mut triangle_spare, triangle_count)
            .chunks_mut(PASS_CHUNK)
            .enumerate()
        {
            jobs.push(AppendJob::Triangles(
                input,
                vertex_offset as u32,
                TriangleChunk {
                    base: index * PASS_CHUNK,
                    triangles: output,
                    sources: triangle_sources.next().expect("one chunk per channel"),
                    materials: material_chunks.as_mut().and_then(Iterator::next),
                },
            ));
        }
        vertex_offset += vertex_count;
        triangle_offset += triangle_count;
    }
    vertex_offsets.push(vertex_offset);
    triangle_offsets.push(triangle_offset);

    let transforms: Vec<_> = sources
        .iter()
        .map(|source| {
            let linear = Mat3::from_mat4(source.transform);
            (linear, linear.inverse().transpose(), linear.determinant().signum())
        })
        .collect();
    let work = |job: AppendJob<'_>| -> Option<(usize, usize, u8)> {
        match job {
            AppendJob::Vertices(input, chunk) => {
                let source = &sources[input];
                if source.copied {
                    write_copied_vertex_chunk(chunk, input as u32);
                    return None;
                }
                let (linear, normal_transform, orientation_sign) = transforms[input];
                write_vertex_chunk(
                    chunk,
                    input as u32,
                    source.transform,
                    linear,
                    normal_transform,
                    orientation_sign,
                )
                .map(|(element, rank)| (input, element, rank))
            }
            AppendJob::Triangles(input, vertex_offset, chunk) => {
                write_triangle_chunk(chunk, &sources[input], vertex_offset, input as u32);
                None
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let failure = if pass_is_parallel(largest) {
        jobs.into_par_iter().map(work).reduce(|| None, earliest)
    } else {
        jobs.into_iter().map(work).fold(None, earliest)
    };
    #[cfg(target_arch = "wasm32")]
    let failure = {
        let _ = largest;
        jobs.into_iter().map(work).fold(None, earliest)
    };
    if let Some((input, element, rank)) = failure {
        let channel = ["position", "normal", "tangent"][rank as usize];
        return ensure_finite(input, channel, element, false);
    }

    // SAFETY: the jobs tile every channel's first `vertex_total` or
    // `triangle_total` spare slots (every output channel has a source channel
    // in every input: `check_view`) and wrote them in full.
    unsafe {
        commit_spare(vertices, vertex_total);
        commit_spare(output_vertex_sources, vertex_total);
        if let Some(output) = normals.as_mut() {
            commit_spare(output, vertex_total);
        }
        if let Some(output) = tangents.as_mut() {
            commit_spare(output, vertex_total);
        }
        if let Some(output) = tex_coords_0.as_mut() {
            commit_spare(output, vertex_total);
        }
        if let Some(output) = colors_0.as_mut() {
            commit_spare(output, vertex_total);
        }
        commit_spare(triangles, triangle_total);
        commit_spare(output_triangle_sources, triangle_total);
        if let Some(output) = triangle_materials.as_mut() {
            commit_spare(output, triangle_total);
        }
    }
    Ok(())
}

/// One chunk of an append pass, with its input.
enum AppendJob<'a> {
    Vertices(usize, VertexChunk<'a>),
    /// The input, its first output vertex and the chunk.
    Triangles(usize, u32, TriangleChunk<'a>),
}

/// The earlier of two failures.
fn earliest<T: Ord>(left: Option<T>, right: Option<T>) -> Option<T> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (left, right) => left.or(right),
    }
}

/// The first `count` slots of `spare`, which keeps the rest.
fn split_spare<'a, T>(spare: &mut &'a mut [MaybeUninit<T>], count: usize) -> &'a mut [MaybeUninit<T>] {
    let (head, tail) = std::mem::take(spare).split_at_mut(count);
    *spare = tail;
    head
}

/// A source channel beside the next `count` slots of its output channel.
fn pair_spare<'a, T>(
    source: Option<&'a [T]>,
    spare: &mut Option<&'a mut [MaybeUninit<T>]>,
    count: usize,
) -> Option<ChannelPair<'a, T>> {
    match (source, spare.as_mut()) {
        (Some(source), Some(spare)) => Some((source, split_spare(spare, count))),
        (None, None) => None,
        _ => unreachable!("check_view keeps every input's channel layout"),
    }
}

/// Writes every vertex channel of one chunk and returns its first value that
/// is not finite as `(source vertex, channel rank)`.
fn write_vertex_chunk(
    chunk: VertexChunk<'_>,
    input_id: u32,
    transform: Mat4,
    linear: Mat3,
    normal_transform: Mat3,
    orientation_sign: f32,
) -> Option<(usize, u8)> {
    let base = chunk.base;
    let mut failure = None;

    let position = |position: [f32; 3]| transform.transform_point3(Vec3::from(position));
    let (source, output) = chunk.positions;
    let mut finite = true;
    for (slot, &value) in output.iter_mut().zip(source) {
        let transformed = position(value);
        finite &= transformed.is_finite();
        slot.write(transformed.to_array());
    }
    if !finite {
        let local = source.iter().position(|&value| !position(value).is_finite());
        failure = first_failure(failure, local.map(|local| (base + local, 0)));
    }

    if let Some((source, output)) = chunk.normals {
        let normal =
            |normal: [f32; 3]| (normal_transform * Vec3::from(normal)).normalize_or_zero();
        let mut finite = true;
        for (slot, &value) in output.iter_mut().zip(source) {
            let transformed = normal(value);
            finite &= transformed.is_finite();
            slot.write(transformed.to_array());
        }
        if !finite {
            let local = source.iter().position(|&value| !normal(value).is_finite());
            failure = first_failure(failure, local.map(|local| (base + local, 1)));
        }
    }

    if let Some((source, output)) = chunk.tangents {
        let tangent = |tangent: [f32; 4]| {
            let direction =
                (linear * Vec3::new(tangent[0], tangent[1], tangent[2])).normalize_or_zero();
            [
                direction.x,
                direction.y,
                direction.z,
                tangent[3] * orientation_sign,
            ]
        };
        let is_finite = |value: [f32; 4]| value.iter().all(|component| component.is_finite());
        let mut finite = true;
        for (slot, &value) in output.iter_mut().zip(source) {
            let transformed = tangent(value);
            finite &= is_finite(transformed);
            slot.write(transformed);
        }
        if !finite {
            let local = source.iter().position(|&value| !is_finite(tangent(value)));
            failure = first_failure(failure, local.map(|local| (base + local, 2)));
        }
    }

    if let Some((source, output)) = chunk.tex_coords_0 {
        write_copy(source, output);
    }
    if let Some((source, output)) = chunk.colors_0 {
        write_copy(source, output);
    }
    for (local, slot) in chunk.sources.iter_mut().enumerate() {
        slot.write(MeshElementSource {
            input: input_id,
            element: (base + local) as u32,
        });
    }
    failure
}

/// [`write_vertex_chunk`] for a source whose vertex channels are block copies.
fn write_copied_vertex_chunk(chunk: VertexChunk<'_>, input_id: u32) {
    let base = chunk.base;
    write_copy(chunk.positions.0, chunk.positions.1);
    if let Some((source, output)) = chunk.normals {
        write_copy(source, output);
    }
    if let Some((source, output)) = chunk.tangents {
        write_copy(source, output);
    }
    if let Some((source, output)) = chunk.tex_coords_0 {
        write_copy(source, output);
    }
    if let Some((source, output)) = chunk.colors_0 {
        write_copy(source, output);
    }
    for (local, slot) in chunk.sources.iter_mut().enumerate() {
        slot.write(MeshElementSource {
            input: input_id,
            element: (base + local) as u32,
        });
    }
}

/// Writes every triangle channel of one chunk.
fn write_triangle_chunk(
    chunk: TriangleChunk<'_>,
    source: &ConcatenationSource<'_>,
    vertex_offset: u32,
    input_id: u32,
) {
    let base = chunk.base;
    let len = chunk.triangles.len();
    let reversed = source.reversed;
    let place = |triangle: [u32; 3]| {
        let [a, b, c] = triangle.map(|vertex| vertex.wrapping_add(vertex_offset));
        if reversed { [a, c, b] } else { [a, b, c] }
    };
    let rows = source.view.triangles;
    match source.triangle_ids {
        None => {
            for (slot, &triangle) in chunk.triangles.iter_mut().zip(&rows[base..base + len]) {
                slot.write(place(triangle));
            }
            for (local, slot) in chunk.sources.iter_mut().enumerate() {
                slot.write(MeshElementSource {
                    input: input_id,
                    element: (base + local) as u32,
                });
            }
            if let (Some(output), Some(materials)) =
                (chunk.materials, source.view.triangle_materials)
            {
                write_copy(&materials[base..base + len], output);
            }
        }
        Some(ids) => {
            let ids = &ids[base..base + len];
            for (slot, &id) in chunk.triangles.iter_mut().zip(ids) {
                slot.write(place(rows[id as usize]));
            }
            for (slot, &id) in chunk.sources.iter_mut().zip(ids) {
                slot.write(MeshElementSource {
                    input: input_id,
                    element: id,
                });
            }
            if let (Some(output), Some(materials)) =
                (chunk.materials, source.view.triangle_materials)
            {
                for (slot, &id) in output.iter_mut().zip(ids) {
                    slot.write(materials[id as usize]);
                }
            }
        }
    }
}

/// A vector of `count` elements written chunk by chunk, on the thread pool
/// for large counts. `start(base)` returns the generator of the chunk whose
/// first element has index `base`; it is called once per element, in order.
fn generated_vec<T, G>(
    count: usize,
    resource: &'static str,
    start: impl Fn(usize) -> G + Sync,
) -> MeshOpsResult<Vec<T>>
where
    T: Send,
    G: FnMut() -> T,
{
    fn fill<T, G: FnMut() -> T>(
        start: &(impl Fn(usize) -> G + Sync),
        chunk: usize,
        slots: &mut [MaybeUninit<T>],
    ) {
        let mut next = start(chunk * PASS_CHUNK);
        for slot in slots {
            slot.write(next());
        }
    }
    let mut values = vec_with_capacity(count, resource)?;
    let spare = &mut values.spare_capacity_mut()[..count];
    #[cfg(not(target_arch = "wasm32"))]
    let parallel = pass_is_parallel(count);
    #[cfg(target_arch = "wasm32")]
    let parallel = false;
    if parallel {
        #[cfg(not(target_arch = "wasm32"))]
        spare
            .par_chunks_mut(PASS_CHUNK)
            .enumerate()
            .for_each(|(chunk, slots)| fill(&start, chunk, slots));
    } else {
        spare
            .chunks_mut(PASS_CHUNK)
            .enumerate()
            .for_each(|(chunk, slots)| fill(&start, chunk, slots));
    }
    // SAFETY: every chunk wrote each of its slots.
    unsafe { values.set_len(count) };
    Ok(values)
}

/// `0, 1, 2, ...` from `base`, as the generator of one chunk.
fn counting_from(base: usize) -> impl FnMut() -> usize {
    let mut next = base;
    move || {
        let value = next;
        next += 1;
        value
    }
}

/// A copy of `source`, written in parallel chunks for large slices.
fn copied_vec<T: Copy + Send + Sync>(
    source: &[T],
    resource: &'static str,
) -> MeshOpsResult<Vec<T>> {
    let mut values = vec_with_capacity(source.len(), resource)?;
    #[cfg(not(target_arch = "wasm32"))]
    if pass_is_parallel(source.len()) {
        values.spare_capacity_mut()[..source.len()]
            .par_chunks_mut(PASS_CHUNK)
            .zip(source.par_chunks(PASS_CHUNK))
            .for_each(|(output, source)| write_copy(source, output));
        // SAFETY: the chunks tile the first `source.len()` spare slots.
        unsafe { values.set_len(source.len()) };
        return Ok(values);
    }
    values.extend_from_slice(source);
    Ok(values)
}

/// The channel of a subset: a block copy when the output keeps every source
/// element in order, the gather by `output_sources` otherwise.
fn subset_channel<T: Copy + Send + Sync>(
    source: &[T],
    output_sources: &[u32],
    preserved: bool,
    resource: &'static str,
) -> MeshOpsResult<Vec<T>> {
    if preserved {
        copied_vec(source, resource)
    } else {
        copy_by_sources(source, output_sources, resource)
    }
}

fn optional_subset_channel<T: Copy + Send + Sync>(
    source: Option<&[T]>,
    output_sources: &[u32],
    preserved: bool,
    resource: &'static str,
) -> MeshOpsResult<Option<Vec<T>>> {
    source
        .map(|source| subset_channel(source, output_sources, preserved, resource))
        .transpose()
}

fn validate_transform(input: usize, transform: Mat4) -> MeshOpsResult<()> {
    let affine = transform.x_axis.w == 0.0
        && transform.y_axis.w == 0.0
        && transform.z_axis.w == 0.0
        && transform.w_axis.w == 1.0;
    let linear = Mat3::from_mat4(transform);
    let inverse = linear.inverse();
    if !transform.is_finite() || !affine || linear.determinant() == 0.0 || !inverse.is_finite() {
        return Err(MeshOpsError::InvalidTransform { input });
    }
    Ok(())
}

fn ensure_finite(
    input: usize,
    channel: &'static str,
    element: usize,
    finite: bool,
) -> MeshOpsResult<()> {
    if finite {
        Ok(())
    } else {
        Err(MeshOpsError::UnrepresentableTransformedValue {
            input,
            channel,
            element,
        })
    }
}

fn empty_attributes(layout: ChannelLayout, count: usize) -> MeshOpsResult<MeshAttributes> {
    Ok(MeshAttributes {
        normals: optional_vec(layout.normals, count, "normals")?,
        tangents: optional_vec(layout.tangents, count, "tangents")?,
        tex_coords_0: optional_vec(layout.tex_coords_0, count, "texture coordinates")?,
        colors_0: optional_vec(layout.colors_0, count, "colors")?,
    })
}

fn optional_vec<T>(
    present: bool,
    count: usize,
    resource: &'static str,
) -> MeshOpsResult<Option<Vec<T>>> {
    present
        .then(|| vec_with_capacity(count, resource))
        .transpose()
}

fn copy_optional_by_sources<T: Copy + Send + Sync>(
    source: Option<&[T]>,
    output_sources: &[u32],
    resource: &'static str,
) -> MeshOpsResult<Option<Vec<T>>> {
    source
        .map(|source| copy_by_sources(source, output_sources, resource))
        .transpose()
}

fn copy_by_sources<T: Copy + Send + Sync>(
    source: &[T],
    output_sources: &[u32],
    resource: &'static str,
) -> MeshOpsResult<Vec<T>> {
    generated_vec(output_sources.len(), resource, |base| {
        let mut next = counting_from(base);
        move || source[output_sources[next()] as usize]
    })
}

fn identity_sources(count: usize, resource: &'static str) -> MeshOpsResult<Vec<u32>> {
    // `check_index_count` bounds every source below to u32.
    check_index_count("source vertices", count)?;
    generated_vec(count, resource, |base| {
        let mut next = counting_from(base);
        move || next() as u32
    })
}

fn check_output_counts(
    vertices: usize,
    triangles: usize,
    limits: MeshOpsLimits,
) -> MeshOpsResult<()> {
    check_resource("output vertices", vertices, limits.max_output_vertices)?;
    check_resource("output triangles", triangles, limits.max_output_triangles)?;
    check_index_count("output vertices", vertices)?;
    check_index_count("output triangles", triangles)
}

fn check_index_count(entity: &'static str, count: usize) -> MeshOpsResult<()> {
    let maximum = (u32::MAX as usize).saturating_add(1);
    if count > maximum {
        Err(MeshOpsError::IndexOverflow { entity, count })
    } else {
        Ok(())
    }
}

fn check_unique_output_count(entity: &'static str, count: usize) -> MeshOpsResult<()> {
    if count > u32::MAX as usize {
        Err(MeshOpsError::IndexOverflow { entity, count })
    } else {
        Ok(())
    }
}

fn check_resource(resource: &'static str, required: usize, limit: usize) -> MeshOpsResult<()> {
    if required > limit {
        Err(MeshOpsError::ResourceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn checked_add_count(resource: &'static str, left: usize, right: usize) -> MeshOpsResult<usize> {
    left.checked_add(right)
        .ok_or(MeshOpsError::CountOverflow { resource })
}

fn checked_bytes<T>(count: usize) -> MeshOpsResult<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(MeshOpsError::CountOverflow {
            resource: "workspace bytes",
        })
}

fn add_bytes<T>(total: &mut usize, count: usize) -> MeshOpsResult<()> {
    *total = total
        .checked_add(checked_bytes::<T>(count)?)
        .ok_or(MeshOpsError::CountOverflow {
            resource: "workspace bytes",
        })?;
    Ok(())
}

fn add_mesh_bytes(
    total: &mut usize,
    vertices: usize,
    triangles: usize,
    layout: ChannelLayout,
) -> MeshOpsResult<()> {
    add_bytes::<[f32; 3]>(total, vertices)?;
    add_bytes::<[u32; 3]>(total, triangles)?;
    if layout.normals {
        add_bytes::<[f32; 3]>(total, vertices)?;
    }
    if layout.tangents {
        add_bytes::<[f32; 4]>(total, vertices)?;
    }
    if layout.tex_coords_0 {
        add_bytes::<[f32; 2]>(total, vertices)?;
    }
    if layout.colors_0 {
        add_bytes::<[f32; 4]>(total, vertices)?;
    }
    if layout.triangle_materials {
        add_bytes::<u32>(total, triangles)?;
    }
    Ok(())
}

fn subset_bytes(
    source_vertices: usize,
    source_triangles: usize,
    output_vertices: usize,
    output_triangles: usize,
    layout: ChannelLayout,
    compact: bool,
) -> MeshOpsResult<usize> {
    let mut bytes = 0;
    add_mesh_bytes(&mut bytes, output_vertices, output_triangles, layout)?;
    add_bytes::<u32>(&mut bytes, output_vertices)?;
    add_bytes::<usize>(
        &mut bytes,
        source_vertices
            .checked_add(1)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "vertex map offsets",
            })?,
    )?;
    add_bytes::<u32>(&mut bytes, output_vertices)?;
    add_bytes::<u32>(&mut bytes, output_triangles)?;
    add_bytes::<usize>(
        &mut bytes,
        source_triangles
            .checked_add(1)
            .ok_or(MeshOpsError::CountOverflow {
                resource: "triangle map offsets",
            })?,
    )?;
    add_bytes::<u32>(&mut bytes, output_triangles)?;
    // Cursors used while building both CSR reverse maps.
    add_bytes::<usize>(&mut bytes, source_vertices)?;
    add_bytes::<usize>(&mut bytes, source_triangles)?;
    if compact {
        add_bytes::<usize>(
            &mut bytes,
            source_vertices
                .checked_add(1)
                .ok_or(MeshOpsError::CountOverflow {
                    resource: "compact vertex remap",
                })?,
        )?;
    }
    Ok(bytes)
}

fn unique_subset_bytes(
    source_vertices: usize,
    source_triangles: usize,
    output_vertices: usize,
    output_triangles: usize,
    layout: ChannelLayout,
) -> MeshOpsResult<usize> {
    let mut bytes = 0;
    add_mesh_bytes(&mut bytes, output_vertices, output_triangles, layout)?;
    add_bytes::<u32>(&mut bytes, output_vertices)?;
    add_bytes::<u32>(&mut bytes, source_vertices)?;
    add_bytes::<u32>(&mut bytes, output_triangles)?;
    add_bytes::<u32>(&mut bytes, source_triangles)?;
    Ok(bytes)
}

fn concatenation_bytes(
    inputs: usize,
    vertices: usize,
    triangles: usize,
    layout: ChannelLayout,
) -> MeshOpsResult<usize> {
    let mut bytes = 0;
    add_mesh_bytes(&mut bytes, vertices, triangles, layout)?;
    let offsets = inputs.checked_add(1).ok_or(MeshOpsError::CountOverflow {
        resource: "input offsets",
    })?;
    add_bytes::<usize>(&mut bytes, offsets)?;
    add_bytes::<usize>(&mut bytes, offsets)?;
    add_bytes::<MeshElementSource>(&mut bytes, vertices)?;
    add_bytes::<MeshElementSource>(&mut bytes, triangles)?;
    Ok(bytes)
}

fn vec_with_capacity<T>(count: usize, resource: &'static str) -> MeshOpsResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| MeshOpsError::AllocationFailed {
            resource,
            requested_bytes: count.saturating_mul(size_of::<T>()),
        })?;
    Ok(values)
}

fn uninit_vec<T>(
    count: usize,
    resource: &'static str,
) -> MeshOpsResult<Vec<std::mem::MaybeUninit<T>>> {
    let mut values = vec_with_capacity(count, resource)?;
    // SAFETY: MaybeUninit<T> has no initialization invariant. Callers write
    // every slot before converting this allocation into Vec<T>.
    unsafe { values.set_len(count) };
    Ok(values)
}

unsafe fn assume_init_vec<T>(mut values: Vec<std::mem::MaybeUninit<T>>) -> Vec<T> {
    let pointer = values.as_mut_ptr().cast::<T>();
    let length = values.len();
    let capacity = values.capacity();
    std::mem::forget(values);
    // SAFETY: the caller guarantees that all `length` elements were written.
    // MaybeUninit<T> has the same layout as T, so the original allocation and
    // capacity can be transferred unchanged.
    unsafe { Vec::from_raw_parts(pointer, length, capacity) }
}

fn filled_vec<T: Clone>(count: usize, value: T, resource: &'static str) -> MeshOpsResult<Vec<T>> {
    let mut values = vec_with_capacity(count, resource)?;
    values.resize(count, value);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_direct_maps() {
        for source_count in [1_usize, 2, 7, 16_384, 16_385, 70_001, 300_007] {
            let identity: Vec<u32> = (0..source_count as u32).collect();
            assert_eq!(
                ElementReindexMap::identity(identity.clone(), "test").unwrap(),
                ElementReindexMap::new(source_count, identity, "test").unwrap(),
                "identity map of {source_count} sources"
            );
            for (first, step) in [(0_usize, 1_usize), (0, 4), (3, 4), (5, 977), (1, 16_384)] {
                let descending: Vec<u32> = (0..source_count as u32)
                    .rev()
                    .skip(first)
                    .step_by(step)
                    .collect();
                if descending.is_empty() {
                    continue;
                }
                assert_eq!(
                    ElementReindexMap::new_descending_unique(
                        source_count,
                        descending.clone(),
                        "test"
                    )
                    .unwrap(),
                    ElementReindexMap::new(source_count, descending, "test").unwrap(),
                    "descending map of {source_count} sources, first {first}, step {step}"
                );
            }
            // Irregular gaps.
            let mut irregular: Vec<u32> = (0..source_count as u32)
                .filter(|source| source.wrapping_mul(2_654_435_761) >> 30 == 0)
                .collect();
            irregular.reverse();
            if !irregular.is_empty() {
                assert_eq!(
                    ElementReindexMap::new_descending_unique(
                        source_count,
                        irregular.clone(),
                        "test"
                    )
                    .unwrap(),
                    ElementReindexMap::new(source_count, irregular, "test").unwrap(),
                    "irregular descending map of {source_count} sources"
                );
            }
        }
    }

    #[test]
    fn direct_reindex_maps_equal_the_general_map() {
        check_direct_maps();
        #[cfg(not(target_arch = "wasm32"))]
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(check_direct_maps);
    }

    #[test]
    fn generated_and_copied_vectors_are_complete_at_chunk_boundaries() {
        for count in [0_usize, 1, 16_383, 16_384, 16_385, 65_535, 65_536, 200_003] {
            let ids = identity_output_ids(count, "test").unwrap();
            assert_eq!(ids.len(), count);
            assert!(ids.iter().enumerate().all(|(index, &id)| id as usize == index));
            let copy = copied_vec(&ids, "test").unwrap();
            assert_eq!(copy, ids);
            let reversed: Vec<u32> = ids.iter().rev().copied().collect();
            let gathered = copy_by_sources(&ids, &reversed, "test").unwrap();
            assert_eq!(gathered, reversed);
        }
    }
}
