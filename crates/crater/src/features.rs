//! Deterministic feature extraction for indexed triangle soups.
//!
//! The extractor preserves all three directed edge incidences of every source
//! triangle. It does not weld coincident vertices, repair winding, discard
//! degenerate facets, or assume that the input is a two-manifold. Topological
//! edge classes and orthogonal seam/invalidity flags therefore remain useful on
//! open and malformed production assets as well as on closed solids.
//!
//! This implementation is deliberately CPU-side: [`Mesh`] inputs and the
//! topology-rich owned result are CPU-resident, while no equivalent GPU sort,
//! readback, and transfer lane has yet been measured. The ignored exact A/B
//! benchmark reports the optimized CPU path without claiming a GPU comparison.

use std::cmp::Ordering;
use std::mem::size_of;
use std::ops::Range;

use glam::DVec3;
use thiserror::Error;

use crate::Mesh;

const MAX_U32_INDEXED_COUNT: u64 = u32::MAX as u64 + 1;
const RELATIVE_AREA_SQUARED_LIMIT: f64 = 1.0e-12;

/// Whether an observed input condition is retained and reported or rejected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureInputPolicy {
    #[default]
    Classify,
    Reject,
}

/// Edge-incidence construction used by [`extract_mesh_features`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureBuildStrategy {
    /// Sorts the three edge events per triangle and scans equal-key runs.
    #[default]
    SortedEvents,
    /// Simple deterministic linear grouping intended as an exact A/B oracle.
    /// It is quadratic in the number of distinct edges and is not recommended
    /// for interactive workloads.
    ReferenceLinear,
}

/// Mutually exclusive topology/geometry class of one indexed source edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureEdgeClass {
    Boundary,
    ManifoldSmooth,
    Crease,
    /// Exactly two opposing incidences, but at least one face normal is
    /// undefined under the scale-relative degeneracy criterion.
    ManifoldDegenerate,
    OrientationConflict,
    NonManifold,
}

/// Which observations act as barriers for polylines and face patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSelection {
    pub boundary: bool,
    pub manifold_smooth: bool,
    pub crease: bool,
    pub orientation_conflict: bool,
    pub non_manifold: bool,
    pub duplicate_involvement: bool,
    pub degenerate_involvement: bool,
    pub material_seam: bool,
    pub normal_seam: bool,
    pub uv_seam: bool,
}

impl Default for FeatureSelection {
    fn default() -> Self {
        Self {
            boundary: true,
            manifold_smooth: false,
            crease: true,
            orientation_conflict: true,
            non_manifold: true,
            duplicate_involvement: true,
            degenerate_involvement: true,
            material_seam: true,
            normal_seam: true,
            uv_seam: true,
        }
    }
}

/// Feature extraction and segmentation settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshFeatureOptions {
    /// A consistently oriented, two-face edge is a crease when the unsigned
    /// angle between its f64 geometric normals is strictly greater than this
    /// threshold. The valid range is `[0, pi]`.
    pub crease_angle_radians: f64,
    pub detect_material_seams: bool,
    /// Detect exact per-vertex normal discontinuities across topologically
    /// split edges whose endpoint positions match exactly.
    pub detect_normal_seams: bool,
    /// Detect exact UV discontinuities across topologically split edges whose
    /// endpoint positions match exactly.
    pub detect_uv_seams: bool,
    pub selection: FeatureSelection,
    pub boundary_policy: FeatureInputPolicy,
    pub non_manifold_policy: FeatureInputPolicy,
    pub orientation_conflict_policy: FeatureInputPolicy,
    pub degenerate_policy: FeatureInputPolicy,
    pub duplicate_policy: FeatureInputPolicy,
    pub unreferenced_vertex_policy: FeatureInputPolicy,
    pub build_strategy: FeatureBuildStrategy,
}

impl Default for MeshFeatureOptions {
    fn default() -> Self {
        Self {
            crease_angle_radians: 30.0_f64.to_radians(),
            detect_material_seams: true,
            detect_normal_seams: true,
            detect_uv_seams: true,
            selection: FeatureSelection::default(),
            boundary_policy: FeatureInputPolicy::Classify,
            non_manifold_policy: FeatureInputPolicy::Classify,
            orientation_conflict_policy: FeatureInputPolicy::Classify,
            degenerate_policy: FeatureInputPolicy::Classify,
            duplicate_policy: FeatureInputPolicy::Classify,
            unreferenced_vertex_policy: FeatureInputPolicy::Classify,
            build_strategy: FeatureBuildStrategy::SortedEvents,
        }
    }
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum MeshFeatureError {
    #[error("crease angle must be finite and in [0, pi], got {value}")]
    InvalidCreaseAngle { value: f64 },
    #[error("{resource} count {count} exceeds the u32 index capacity of {maximum_count} items")]
    IndexCapacityExceeded {
        resource: &'static str,
        count: usize,
        maximum_count: u64,
    },
    #[error("{resource} count overflows this platform's address space")]
    CountOverflow { resource: &'static str },
    #[error("allocation failed for {resource}: {count} elements of {element_size} bytes each")]
    AllocationFailed {
        resource: &'static str,
        count: usize,
        element_size: usize,
    },
    #[error("open mesh rejected: found {count} boundary edges")]
    BoundaryRejected { count: usize },
    #[error("non-manifold mesh rejected: found {count} non-manifold edges")]
    NonManifoldRejected { count: usize },
    #[error("inconsistent orientation rejected: found {count} conflicting edges")]
    OrientationConflictRejected { count: usize },
    #[error("degenerate geometry rejected: found {triangle_count} involved triangles")]
    DegenerateRejected { triangle_count: usize },
    #[error("duplicate facets rejected: found {triangle_count} involved triangles")]
    DuplicateRejected { triangle_count: usize },
    #[error("unreferenced vertices rejected: found {count}")]
    UnreferencedVerticesRejected { count: usize },
}

pub type MeshFeatureResult<T> = std::result::Result<T, MeshFeatureError>;

/// One preserved directed triangle-side incidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureEdgeIncident {
    pub source_triangle: u32,
    pub local_edge: u8,
    /// Whether the source side follows `source_vertices[0] -> source_vertices[1]`.
    pub follows_canonical_direction: bool,
    pub material: Option<u32>,
    pub triangle_is_duplicate: bool,
    pub triangle_is_degenerate: bool,
}

/// One unique indexed source edge and every incident triangle side.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureEdge {
    /// Sorted indexed endpoints; these are direct source-vertex provenance.
    pub source_vertices: [u32; 2],
    pub class: FeatureEdgeClass,
    /// Unsigned f64 angle in `[0, pi]` for a valid opposing two-face edge.
    pub dihedral_angle_radians: Option<f64>,
    pub duplicate_involvement: bool,
    pub degenerate_involvement: bool,
    /// Directed incidence counts cannot be paired one-for-one. This can
    /// accompany either an orientation-conflict or non-manifold primary class.
    pub orientation_imbalance: bool,
    pub material_seam: bool,
    pub normal_seam: bool,
    pub uv_seam: bool,
    /// Range in [`MeshFeatures::incidents`]. Compact global storage avoids one
    /// heap allocation per unique edge on large meshes.
    pub incident_range: Range<usize>,
}

impl FeatureEdge {
    pub fn incident_count(&self) -> usize {
        self.incident_range.len()
    }

    pub fn is_selected(&self, selection: FeatureSelection) -> bool {
        let topology = match self.class {
            FeatureEdgeClass::Boundary => selection.boundary,
            FeatureEdgeClass::ManifoldSmooth => selection.manifold_smooth,
            FeatureEdgeClass::Crease => selection.crease,
            FeatureEdgeClass::ManifoldDegenerate => selection.degenerate_involvement,
            FeatureEdgeClass::OrientationConflict => selection.orientation_conflict,
            FeatureEdgeClass::NonManifold => selection.non_manifold,
        };
        topology
            || (selection.orientation_conflict && self.orientation_imbalance)
            || (selection.duplicate_involvement && self.duplicate_involvement)
            || (selection.degenerate_involvement && self.degenerate_involvement)
            || (selection.material_seam && self.material_seam)
            || (selection.normal_seam && self.normal_seam)
            || (selection.uv_seam && self.uv_seam)
    }
}

/// Source vertex plus the source channels needed to inspect a feature result
/// after the input mesh itself is no longer borrowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureVertex {
    pub source_vertex: u32,
    pub position: [f32; 3],
    pub normal: Option<[f32; 3]>,
    pub tangent: Option<[f32; 4]>,
    pub tex_coord_0: Option<[f32; 2]>,
    pub color_0: Option<[f32; 4]>,
}

/// A maximal deterministic chain of selected indexed edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeaturePolyline {
    /// Source vertices in path order. A closed chain repeats its first vertex.
    pub source_vertices: Vec<u32>,
    /// Indices into [`MeshFeatures::edges`] in traversal order.
    pub feature_edges: Vec<u32>,
    pub closed: bool,
}

/// A source vertex where more than two selected edge ends meet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureJunction {
    pub source_vertex: u32,
    /// Sorted indices into [`MeshFeatures::edges`]. Self-loops occur twice.
    pub feature_edges: Vec<u32>,
}

/// One face-connected patch after selected edges are treated as barriers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FacePatch {
    pub patch: u32,
    pub source_triangles: Vec<u32>,
    /// Sorted feature-edge indices touching this patch.
    pub boundary_feature_edges: Vec<u32>,
    /// Sorted, unique material IDs present in the patch.
    pub materials: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshFeatureSummary {
    pub boundary_edges: usize,
    pub manifold_smooth_edges: usize,
    pub crease_edges: usize,
    pub manifold_degenerate_edges: usize,
    pub orientation_conflict_edges: usize,
    pub non_manifold_edges: usize,
    pub duplicate_involved_edges: usize,
    pub degenerate_involved_edges: usize,
    pub material_seams: usize,
    pub normal_seams: usize,
    pub uv_seams: usize,
    pub duplicate_triangles: usize,
    pub degenerate_triangles: usize,
    pub unreferenced_vertices: usize,
}

/// Complete owned feature/topology analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshFeatures {
    pub options: MeshFeatureOptions,
    pub edges: Vec<FeatureEdge>,
    /// All directed triangle-side incidences, compact and grouped in edge
    /// order. Use [`Self::edge_incidents`] for a checked view.
    pub incidents: Vec<FeatureEdgeIncident>,
    pub featured_vertices: Vec<FeatureVertex>,
    pub unreferenced_vertices: Vec<u32>,
    pub polylines: Vec<FeaturePolyline>,
    pub junctions: Vec<FeatureJunction>,
    pub face_patches: Vec<FacePatch>,
    pub triangle_patch: Vec<u32>,
    pub summary: MeshFeatureSummary,
}

impl MeshFeatures {
    pub fn edge_incidents(&self, edge_index: usize) -> Option<&[FeatureEdgeIncident]> {
        let range = self.edges.get(edge_index)?.incident_range.clone();
        self.incidents.get(range)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey([u32; 2]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FaceKey([u32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EdgeEvent {
    key: EdgeKey,
    from: u32,
    triangle: u32,
    local_edge: u8,
}

impl Ord for EdgeEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.key, self.triangle, self.local_edge).cmp(&(
            other.key,
            other.triangle,
            other.local_edge,
        ))
    }
}

impl PartialOrd for EdgeEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PositionKey([u32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GeometricEdgeKey([PositionKey; 2]);

/// Extracts source-provenanced edge features, connected polylines, junctions,
/// and selected-feature-bounded face patches.
pub fn extract_mesh_features(
    mesh: &Mesh,
    options: MeshFeatureOptions,
) -> MeshFeatureResult<MeshFeatures> {
    validate_options(mesh, options)?;
    let triangle_count = mesh.triangle_count();
    let vertex_count = mesh.vertex_count();

    let edge_event_count =
        triangle_count
            .checked_mul(3)
            .ok_or(MeshFeatureError::CountOverflow {
                resource: "triangle edge incidences",
            })?;
    let mut referenced = fallible_filled("referenced vertex flags", vertex_count, false)?;
    let mut degenerate = fallible_filled("degenerate triangle flags", triangle_count, false)?;
    let mut duplicate = fallible_filled("duplicate triangle flags", triangle_count, false)?;
    let mut normals = fallible_vec("triangle normals", triangle_count)?;
    for triangle in mesh.triangles() {
        normals.push(triangle_normal(mesh, *triangle));
    }
    let mut face_keys = fallible_vec("duplicate face keys", triangle_count)?;
    for (index, &triangle) in mesh.triangles().iter().enumerate() {
        for &vertex in &triangle {
            referenced[vertex as usize] = true;
        }
        degenerate[index] = normals[index].is_none();
        let mut sorted = triangle;
        sorted.sort_unstable();
        face_keys.push((FaceKey(sorted), index));
    }
    face_keys.sort_unstable_by_key(|&(key, index)| (key, index));
    mark_duplicate_faces(&face_keys, &mut duplicate);

    let mut events = fallible_vec("triangle edge incidences", edge_event_count)?;
    for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        let source_triangle = checked_u32("source triangles", triangle_index)?;
        for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            events.push(EdgeEvent {
                key: EdgeKey(if from <= to { [from, to] } else { [to, from] }),
                from,
                triangle: source_triangle,
                local_edge: local_edge as u8,
            });
        }
    }

    let (mut edges, incidents) = match options.build_strategy {
        FeatureBuildStrategy::SortedEvents => {
            classify_sorted_events(mesh, options, events, &duplicate, &degenerate, &normals)?
        }
        FeatureBuildStrategy::ReferenceLinear => {
            let groups = reference_event_groups(events)?;
            classify_groups(mesh, options, &groups, &duplicate, &degenerate, &normals)?
        }
    };
    check_u32_count("feature edges", edges.len())?;
    mark_split_attribute_seams(mesh, options, &mut edges)?;
    let unreferenced_vertices = collect_unreferenced(&referenced)?;
    let summary = summarize(&edges, &duplicate, &degenerate, unreferenced_vertices.len());
    enforce_policies(options, &summary)?;

    let mut selected = fallible_vec("selected feature edge flags", edges.len())?;
    selected.extend(edges.iter().map(|edge| edge.is_selected(options.selection)));
    let featured_vertices =
        collect_feature_vertices(mesh, &edges, &selected, &unreferenced_vertices)?;
    let (polylines, junctions) = build_polylines(vertex_count, &edges, &selected)?;
    let (face_patches, triangle_patch) =
        build_face_patches(mesh, &edges, &incidents, &selected, triangle_count)?;

    Ok(MeshFeatures {
        options,
        edges,
        incidents,
        featured_vertices,
        unreferenced_vertices,
        polylines,
        junctions,
        face_patches,
        triangle_patch,
        summary,
    })
}

/// Return only consistently oriented, two-face source edges whose unsigned
/// f64 normal angle strictly exceeds `crease_angle_radians`.
///
/// This is the compact counterpart to [`extract_mesh_features`] when a caller
/// does not need seam, polyline, patch, or incidence diagnostics. Open and
/// non-manifold input is accepted: edges without exactly two opposing valid
/// face uses are not classified as creases. The output is sorted by canonical
/// source vertex IDs and never welds geometric duplicates.
pub fn extract_crease_edges(
    mesh: &Mesh,
    crease_angle_radians: f64,
) -> MeshFeatureResult<Vec<[u32; 2]>> {
    validate_options(
        mesh,
        MeshFeatureOptions {
            crease_angle_radians,
            ..MeshFeatureOptions::default()
        },
    )?;
    let mut normals = fallible_vec("triangle normals", mesh.triangle_count())?;
    normals.extend(
        mesh.triangles()
            .iter()
            .map(|&triangle| triangle_normal(mesh, triangle)),
    );
    let event_count =
        mesh.triangle_count()
            .checked_mul(3)
            .ok_or(MeshFeatureError::CountOverflow {
                resource: "triangle edge incidences",
            })?;
    let mut events = fallible_vec("triangle edge incidences", event_count)?;
    let mut creases = fallible_vec("crease source edges", event_count / 2)?;
    if mesh.vertex_count() <= event_count / 2
        && event_count <= u32::MAX as usize
        && collect_crease_chains(
            mesh,
            &normals,
            crease_angle_radians,
            &mut events,
            &mut creases,
        )
    {
        return Ok(creases);
    }

    // A sparse index space or long chains use the same reserved storage.
    events.clear();
    creases.clear();
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        let triangle = checked_u32("source triangles", triangle)?;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            events.push(CreaseEdge::new(from, to, triangle, u32::MAX));
        }
    }
    events.sort_unstable_by_key(|event| event.key);
    let mut start = 0;
    while start < events.len() {
        let mut end = start + 1;
        while end < events.len() && events[end].key == events[start].key {
            end += 1;
        }
        if end - start == 2
            && events[start].forms_crease(&events[start + 1], &normals, crease_angle_radians)
        {
            creases.push(events[start].key);
        }
        start = end;
    }
    Ok(creases)
}

#[derive(Clone, Copy, PartialEq)]
enum CreaseUse {
    Forward,
    Reverse,
    Selected,
    Excluded,
}

struct CreaseEdge {
    key: [u32; 2],
    triangle: u32,
    next: u32,
    usage: CreaseUse,
}

// Preserve the incidence reservation and its public AllocationFailed fields.
const _: () = assert!(
    size_of::<CreaseEdge>() == size_of::<EdgeEvent>()
        && std::mem::align_of::<CreaseEdge>() == std::mem::align_of::<EdgeEvent>()
);

impl CreaseEdge {
    fn new(from: u32, to: u32, triangle: u32, next: u32) -> Self {
        let (key, usage) = if from <= to {
            ([from, to], CreaseUse::Forward)
        } else {
            ([to, from], CreaseUse::Reverse)
        };
        Self {
            key,
            triangle,
            next,
            usage,
        }
    }

    fn forms_crease(&self, other: &Self, normals: &[Option<DVec3>], angle: f64) -> bool {
        matches!(
            (self.usage, other.usage),
            (CreaseUse::Forward, CreaseUse::Reverse) | (CreaseUse::Reverse, CreaseUse::Forward)
        ) && normals[self.triangle as usize]
            .zip(normals[other.triangle as usize])
            .is_some_and(|(a, b)| a.dot(b).clamp(-1.0, 1.0).acos() > angle)
    }
}

fn collect_crease_chains(
    mesh: &Mesh,
    normals: &[Option<DVec3>],
    angle: f64,
    edges: &mut Vec<CreaseEdge>,
    creases: &mut Vec<[u32; 2]>,
) -> bool {
    // The eventual output allocation also holds the temporary chain directory.
    // A chain of length d already cost d*(d-1)/2 visits to build. Stop a
    // single fan when its construction alone would exceed a pass over the faces.
    let chain_limit = mesh.triangle_count().saturating_mul(2).isqrt().max(32) as u32;
    creases.resize(mesh.vertex_count(), [u32::MAX, 0]);
    let mut remaining_visits = mesh.triangle_count().saturating_mul(24);
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let lower = from.min(to) as usize;
            let [head, length] = &mut creases[lower];
            let edge = CreaseEdge::new(from, to, triangle as u32, *head);
            let mut at = *head;
            loop {
                if at == u32::MAX {
                    if *length == chain_limit {
                        return false;
                    }
                    *length += 1;
                    *head = edges.len() as u32;
                    edges.push(edge);
                    break;
                }
                if remaining_visits == 0 {
                    return false;
                }
                remaining_visits -= 1;
                let found = &mut edges[at as usize];
                if found.key[1] == edge.key[1] {
                    // A third or later use always excludes the edge.
                    found.usage = if found.forms_crease(&edge, normals, angle) {
                        CreaseUse::Selected
                    } else {
                        CreaseUse::Excluded
                    };
                    break;
                }
                at = found.next;
            }
        }
    }
    creases.clear();
    creases.extend(
        edges
            .iter()
            .filter(|e| e.usage == CreaseUse::Selected)
            .map(|e| e.key),
    );
    creases.sort_unstable();
    true
}

fn validate_options(mesh: &Mesh, options: MeshFeatureOptions) -> MeshFeatureResult<()> {
    if !options.crease_angle_radians.is_finite()
        || !(0.0..=std::f64::consts::PI).contains(&options.crease_angle_radians)
    {
        return Err(MeshFeatureError::InvalidCreaseAngle {
            value: options.crease_angle_radians,
        });
    }
    check_u32_count("source vertices", mesh.vertex_count())?;
    check_u32_count("source triangles", mesh.triangle_count())?;
    Ok(())
}

fn check_u32_count(resource: &'static str, count: usize) -> MeshFeatureResult<()> {
    if count as u64 > MAX_U32_INDEXED_COUNT {
        return Err(MeshFeatureError::IndexCapacityExceeded {
            resource,
            count,
            maximum_count: MAX_U32_INDEXED_COUNT,
        });
    }
    Ok(())
}

fn checked_u32(resource: &'static str, index: usize) -> MeshFeatureResult<u32> {
    u32::try_from(index).map_err(|_| MeshFeatureError::IndexCapacityExceeded {
        resource,
        count: index.saturating_add(1),
        maximum_count: MAX_U32_INDEXED_COUNT,
    })
}

fn fallible_vec<T>(resource: &'static str, count: usize) -> MeshFeatureResult<Vec<T>> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(MeshFeatureError::CountOverflow { resource })?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| MeshFeatureError::AllocationFailed {
            resource,
            count,
            element_size: size_of::<T>(),
        })?;
    Ok(result)
}

fn fallible_filled<T: Clone>(
    resource: &'static str,
    count: usize,
    value: T,
) -> MeshFeatureResult<Vec<T>> {
    let mut result = fallible_vec(resource, count)?;
    result.resize(count, value);
    Ok(result)
}

fn fallible_clone<T: Clone>(resource: &'static str, values: &[T]) -> MeshFeatureResult<Vec<T>> {
    let mut result = fallible_vec(resource, values.len())?;
    result.extend_from_slice(values);
    Ok(result)
}

fn fallible_push<T>(
    values: &mut Vec<T>,
    value: T,
    resource: &'static str,
) -> MeshFeatureResult<()> {
    if values.len() == values.capacity() {
        values
            .try_reserve(1)
            .map_err(|_| MeshFeatureError::AllocationFailed {
                resource,
                count: values.len().saturating_add(1),
                element_size: size_of::<T>(),
            })?;
    }
    values.push(value);
    Ok(())
}

fn triangle_normal(mesh: &Mesh, triangle: [u32; 3]) -> Option<DVec3> {
    let [a, b, c] =
        triangle.map(|vertex| DVec3::from_array(mesh.vertices()[vertex as usize].map(f64::from)));
    let ab = b - a;
    let ac = c - a;
    let cross = ab.cross(ac);
    let longest_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max((c - b).length_squared());
    let cross_squared = cross.length_squared();
    if longest_squared == 0.0
        || !cross_squared.is_finite()
        || cross_squared <= longest_squared * longest_squared * RELATIVE_AREA_SQUARED_LIMIT
    {
        None
    } else {
        Some(cross / cross_squared.sqrt())
    }
}

fn mark_duplicate_faces(face_keys: &[(FaceKey, usize)], duplicate: &mut [bool]) {
    let mut start = 0;
    while start < face_keys.len() {
        let key = face_keys[start].0;
        let mut end = start + 1;
        while end < face_keys.len() && face_keys[end].0 == key {
            end += 1;
        }
        if end - start > 1 {
            for &(_, triangle) in &face_keys[start..end] {
                duplicate[triangle] = true;
            }
        }
        start = end;
    }
}

fn reference_event_groups(events: Vec<EdgeEvent>) -> MeshFeatureResult<Vec<Vec<EdgeEvent>>> {
    let mut groups: Vec<Vec<EdgeEvent>> = fallible_vec("reference edge groups", events.len())?;
    for event in events {
        if let Some(group) = groups.iter_mut().find(|group| group[0].key == event.key) {
            group
                .try_reserve(1)
                .map_err(|_| MeshFeatureError::AllocationFailed {
                    resource: "reference group incidence",
                    count: group.len().saturating_add(1),
                    element_size: size_of::<EdgeEvent>(),
                })?;
            group.push(event);
        } else {
            let mut group = fallible_vec("reference group incidence", 1)?;
            group.push(event);
            groups.push(group);
        }
    }
    for group in &mut groups {
        group.sort_unstable();
    }
    groups.sort_unstable_by_key(|group| group[0].key);
    Ok(groups)
}

fn classify_groups(
    mesh: &Mesh,
    options: MeshFeatureOptions,
    groups: &[Vec<EdgeEvent>],
    duplicate: &[bool],
    degenerate: &[bool],
    normals: &[Option<DVec3>],
) -> MeshFeatureResult<(Vec<FeatureEdge>, Vec<FeatureEdgeIncident>)> {
    let mut edges = fallible_vec("classified feature edges", groups.len())?;
    let incidence_count = groups.iter().try_fold(0_usize, |count, group| {
        count
            .checked_add(group.len())
            .ok_or(MeshFeatureError::CountOverflow {
                resource: "feature edge incidences",
            })
    })?;
    let mut incidents = fallible_vec("feature edge incidences", incidence_count)?;
    for group in groups {
        edges.push(classify_group(
            mesh,
            options,
            group,
            duplicate,
            degenerate,
            normals,
            &mut incidents,
        ));
    }
    Ok((edges, incidents))
}

fn classify_sorted_events(
    mesh: &Mesh,
    options: MeshFeatureOptions,
    mut events: Vec<EdgeEvent>,
    duplicate: &[bool],
    degenerate: &[bool],
    normals: &[Option<DVec3>],
) -> MeshFeatureResult<(Vec<FeatureEdge>, Vec<FeatureEdgeIncident>)> {
    events.sort_unstable();
    let unique_edge_count = usize::from(!events.is_empty())
        + events
            .windows(2)
            .filter(|pair| pair[0].key != pair[1].key)
            .count();
    let mut edges = fallible_vec("classified feature edges", unique_edge_count)?;
    let mut incidents = fallible_vec("feature edge incidences", events.len())?;
    let mut start = 0;
    while start < events.len() {
        let key = events[start].key;
        let mut end = start + 1;
        while end < events.len() && events[end].key == key {
            end += 1;
        }
        edges.push(classify_group(
            mesh,
            options,
            &events[start..end],
            duplicate,
            degenerate,
            normals,
            &mut incidents,
        ));
        start = end;
    }
    Ok((edges, incidents))
}

fn classify_group(
    mesh: &Mesh,
    options: MeshFeatureOptions,
    group: &[EdgeEvent],
    duplicate: &[bool],
    degenerate: &[bool],
    normals: &[Option<DVec3>],
    all_incidents: &mut Vec<FeatureEdgeIncident>,
) -> FeatureEdge {
    let key = group[0].key;
    let incident_start = all_incidents.len();
    for event in group {
        let triangle = event.triangle as usize;
        all_incidents.push(FeatureEdgeIncident {
            source_triangle: event.triangle,
            local_edge: event.local_edge,
            follows_canonical_direction: event.from == key.0[0],
            material: mesh.triangle_materials().map(|values| values[triangle]),
            triangle_is_duplicate: duplicate[triangle],
            triangle_is_degenerate: degenerate[triangle],
        });
    }
    let incident_range = incident_start..all_incidents.len();
    let incidents = &all_incidents[incident_range.clone()];
    let duplicate_involvement = incidents.iter().any(|value| value.triangle_is_duplicate);
    let degenerate_involvement = incidents.iter().any(|value| value.triangle_is_degenerate);
    let material_seam = options.detect_material_seams && {
        let first = incidents.first().and_then(|incident| incident.material);
        incidents.iter().any(|incident| incident.material != first)
    };
    let forward_count = incidents
        .iter()
        .filter(|incident| incident.follows_canonical_direction)
        .count();
    let orientation_imbalance =
        incidents.len() > 1 && forward_count != incidents.len() - forward_count;
    let opposing = incidents.len() == 2
        && incidents[0].follows_canonical_direction != incidents[1].follows_canonical_direction;
    let dihedral_angle_radians = if opposing {
        normals[incidents[0].source_triangle as usize]
            .zip(normals[incidents[1].source_triangle as usize])
            .map(|(a, b)| a.dot(b).clamp(-1.0, 1.0).acos())
    } else {
        None
    };
    let class = match incidents.len() {
        1 => FeatureEdgeClass::Boundary,
        2 if !opposing => FeatureEdgeClass::OrientationConflict,
        2 if dihedral_angle_radians.is_some_and(|angle| angle > options.crease_angle_radians) => {
            FeatureEdgeClass::Crease
        }
        2 if dihedral_angle_radians.is_some() => FeatureEdgeClass::ManifoldSmooth,
        2 => FeatureEdgeClass::ManifoldDegenerate,
        _ => FeatureEdgeClass::NonManifold,
    };
    FeatureEdge {
        source_vertices: key.0,
        class,
        dihedral_angle_radians,
        duplicate_involvement,
        degenerate_involvement,
        orientation_imbalance,
        material_seam,
        normal_seam: false,
        uv_seam: false,
        incident_range,
    }
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn float_array_bits_equal<const N: usize>(a: [f32; N], b: [f32; N]) -> bool {
    a.into_iter()
        .zip(b)
        .all(|(a, b)| canonical_f32_bits(a) == canonical_f32_bits(b))
}

fn position_key(position: [f32; 3]) -> PositionKey {
    PositionKey(position.map(canonical_f32_bits))
}

fn geometric_key(mesh: &Mesh, edge: &FeatureEdge) -> GeometricEdgeKey {
    let a = position_key(mesh.vertices()[edge.source_vertices[0] as usize]);
    let b = position_key(mesh.vertices()[edge.source_vertices[1] as usize]);
    GeometricEdgeKey(if a <= b { [a, b] } else { [b, a] })
}

fn endpoint_order(mesh: &Mesh, edge: &FeatureEdge) -> [u32; 2] {
    let a = position_key(mesh.vertices()[edge.source_vertices[0] as usize]);
    let b = position_key(mesh.vertices()[edge.source_vertices[1] as usize]);
    if a <= b {
        edge.source_vertices
    } else {
        [edge.source_vertices[1], edge.source_vertices[0]]
    }
}

fn mark_split_attribute_seams(
    mesh: &Mesh,
    options: MeshFeatureOptions,
    edges: &mut [FeatureEdge],
) -> MeshFeatureResult<()> {
    let detect_normals = options.detect_normal_seams && mesh.attributes().normals.is_some();
    let detect_uvs = options.detect_uv_seams && mesh.attributes().tex_coords_0.is_some();
    if !detect_normals && !detect_uvs {
        return Ok(());
    }
    let mut keys = fallible_vec("geometric seam edge keys", edges.len())?;
    for (edge_index, edge) in edges.iter().enumerate() {
        keys.push((geometric_key(mesh, edge), edge.source_vertices, edge_index));
    }
    keys.sort_unstable();
    let mut start = 0;
    while start < keys.len() {
        let key = keys[start].0;
        let mut end = start + 1;
        while end < keys.len() && keys[end].0 == key {
            end += 1;
        }
        if end - start > 1 {
            let distinct_topology = keys[start..end]
                .windows(2)
                .any(|pair| pair[0].1 != pair[1].1);
            if distinct_topology {
                let base_index = keys[start].2;
                let base_endpoints = endpoint_order(mesh, &edges[base_index]);
                let normal_seam = detect_normals
                    && mesh.attributes().normals.as_ref().is_some_and(|normals| {
                        keys[start + 1..end].iter().any(|entry| {
                            let endpoints = endpoint_order(mesh, &edges[entry.2]);
                            endpoints.into_iter().zip(base_endpoints).any(|(a, b)| {
                                !float_array_bits_equal(normals[a as usize], normals[b as usize])
                            })
                        })
                    });
                let uv_seam = detect_uvs
                    && mesh.attributes().tex_coords_0.as_ref().is_some_and(|uvs| {
                        keys[start + 1..end].iter().any(|entry| {
                            let endpoints = endpoint_order(mesh, &edges[entry.2]);
                            endpoints.into_iter().zip(base_endpoints).any(|(a, b)| {
                                !float_array_bits_equal(uvs[a as usize], uvs[b as usize])
                            })
                        })
                    });
                if normal_seam || uv_seam {
                    for entry in &keys[start..end] {
                        edges[entry.2].normal_seam |= normal_seam;
                        edges[entry.2].uv_seam |= uv_seam;
                    }
                }
            }
        }
        start = end;
    }
    Ok(())
}

fn collect_unreferenced(referenced: &[bool]) -> MeshFeatureResult<Vec<u32>> {
    let count = referenced.iter().filter(|&&value| !value).count();
    let mut result = fallible_vec("unreferenced source vertices", count)?;
    for (index, &value) in referenced.iter().enumerate() {
        if !value {
            result.push(checked_u32("source vertices", index)?);
        }
    }
    Ok(result)
}

fn summarize(
    edges: &[FeatureEdge],
    duplicate: &[bool],
    degenerate: &[bool],
    unreferenced_vertices: usize,
) -> MeshFeatureSummary {
    let mut summary = MeshFeatureSummary {
        duplicate_triangles: duplicate.iter().filter(|&&value| value).count(),
        degenerate_triangles: degenerate.iter().filter(|&&value| value).count(),
        unreferenced_vertices,
        ..MeshFeatureSummary::default()
    };
    for edge in edges {
        match edge.class {
            FeatureEdgeClass::Boundary => summary.boundary_edges += 1,
            FeatureEdgeClass::ManifoldSmooth => summary.manifold_smooth_edges += 1,
            FeatureEdgeClass::Crease => summary.crease_edges += 1,
            FeatureEdgeClass::ManifoldDegenerate => summary.manifold_degenerate_edges += 1,
            FeatureEdgeClass::OrientationConflict => {}
            FeatureEdgeClass::NonManifold => summary.non_manifold_edges += 1,
        }
        summary.orientation_conflict_edges += usize::from(edge.orientation_imbalance);
        summary.duplicate_involved_edges += usize::from(edge.duplicate_involvement);
        summary.degenerate_involved_edges += usize::from(edge.degenerate_involvement);
        summary.material_seams += usize::from(edge.material_seam);
        summary.normal_seams += usize::from(edge.normal_seam);
        summary.uv_seams += usize::from(edge.uv_seam);
    }
    summary
}

fn enforce_policies(
    options: MeshFeatureOptions,
    summary: &MeshFeatureSummary,
) -> MeshFeatureResult<()> {
    if options.boundary_policy == FeatureInputPolicy::Reject && summary.boundary_edges != 0 {
        return Err(MeshFeatureError::BoundaryRejected {
            count: summary.boundary_edges,
        });
    }
    if options.non_manifold_policy == FeatureInputPolicy::Reject && summary.non_manifold_edges != 0
    {
        return Err(MeshFeatureError::NonManifoldRejected {
            count: summary.non_manifold_edges,
        });
    }
    if options.orientation_conflict_policy == FeatureInputPolicy::Reject
        && summary.orientation_conflict_edges != 0
    {
        return Err(MeshFeatureError::OrientationConflictRejected {
            count: summary.orientation_conflict_edges,
        });
    }
    if options.degenerate_policy == FeatureInputPolicy::Reject && summary.degenerate_triangles != 0
    {
        return Err(MeshFeatureError::DegenerateRejected {
            triangle_count: summary.degenerate_triangles,
        });
    }
    if options.duplicate_policy == FeatureInputPolicy::Reject && summary.duplicate_triangles != 0 {
        return Err(MeshFeatureError::DuplicateRejected {
            triangle_count: summary.duplicate_triangles,
        });
    }
    if options.unreferenced_vertex_policy == FeatureInputPolicy::Reject
        && summary.unreferenced_vertices != 0
    {
        return Err(MeshFeatureError::UnreferencedVerticesRejected {
            count: summary.unreferenced_vertices,
        });
    }
    Ok(())
}

fn collect_feature_vertices(
    mesh: &Mesh,
    edges: &[FeatureEdge],
    selected: &[bool],
    unreferenced: &[u32],
) -> MeshFeatureResult<Vec<FeatureVertex>> {
    let mut included = fallible_filled("featured vertex flags", mesh.vertex_count(), false)?;
    for (edge, &is_selected) in edges.iter().zip(selected) {
        if is_selected {
            included[edge.source_vertices[0] as usize] = true;
            included[edge.source_vertices[1] as usize] = true;
        }
    }
    for &vertex in unreferenced {
        included[vertex as usize] = true;
    }
    let count = included.iter().filter(|&&value| value).count();
    let mut result = fallible_vec("featured source vertices", count)?;
    let attributes = mesh.attributes();
    for (index, &value) in included.iter().enumerate() {
        if value {
            result.push(FeatureVertex {
                source_vertex: checked_u32("source vertices", index)?,
                position: mesh.vertices()[index],
                normal: attributes.normals.as_ref().map(|values| values[index]),
                tangent: attributes.tangents.as_ref().map(|values| values[index]),
                tex_coord_0: attributes.tex_coords_0.as_ref().map(|values| values[index]),
                color_0: attributes.colors_0.as_ref().map(|values| values[index]),
            });
        }
    }
    Ok(result)
}

fn build_polylines(
    vertex_count: usize,
    edges: &[FeatureEdge],
    selected: &[bool],
) -> MeshFeatureResult<(Vec<FeaturePolyline>, Vec<FeatureJunction>)> {
    let selected_count = selected.iter().filter(|&&value| value).count();
    let endpoint_count = selected_count
        .checked_mul(2)
        .ok_or(MeshFeatureError::CountOverflow {
            resource: "selected edge endpoints",
        })?;
    let mut degrees = fallible_filled("feature vertex degrees", vertex_count, 0_usize)?;
    for (edge, &is_selected) in edges.iter().zip(selected) {
        if is_selected {
            for &vertex in &edge.source_vertices {
                degrees[vertex as usize] = degrees[vertex as usize].checked_add(1).ok_or(
                    MeshFeatureError::CountOverflow {
                        resource: "feature vertex degree",
                    },
                )?;
            }
        }
    }
    let offset_count = vertex_count
        .checked_add(1)
        .ok_or(MeshFeatureError::CountOverflow {
            resource: "feature vertex adjacency offsets",
        })?;
    let mut offsets = fallible_filled("feature vertex adjacency offsets", offset_count, 0_usize)?;
    for vertex in 0..vertex_count {
        offsets[vertex + 1] = offsets[vertex].checked_add(degrees[vertex]).ok_or(
            MeshFeatureError::CountOverflow {
                resource: "feature vertex adjacency entries",
            },
        )?;
    }
    debug_assert_eq!(offsets[vertex_count], endpoint_count);
    let mut adjacency = fallible_filled("feature vertex adjacency entries", endpoint_count, 0_u32)?;
    let mut cursors = fallible_clone("feature vertex adjacency cursors", &offsets[..vertex_count])?;
    for (edge_index, (edge, &is_selected)) in edges.iter().zip(selected).enumerate() {
        if is_selected {
            let id = checked_u32("feature edges", edge_index)?;
            for &vertex in &edge.source_vertices {
                let cursor = &mut cursors[vertex as usize];
                adjacency[*cursor] = id;
                *cursor += 1;
            }
        }
    }
    for vertex in 0..vertex_count {
        adjacency[offsets[vertex]..offsets[vertex + 1]].sort_unstable();
    }
    let mut junctions = fallible_vec("feature junctions", vertex_count)?;
    for vertex in 0..vertex_count {
        let adjacent = &adjacency[offsets[vertex]..offsets[vertex + 1]];
        if adjacent.len() > 2 {
            junctions.push(FeatureJunction {
                source_vertex: checked_u32("source vertices", vertex)?,
                feature_edges: fallible_clone("junction feature edges", adjacent)?,
            });
        }
    }

    let mut visited = fallible_filled("visited feature edges", edges.len(), false)?;
    let mut polylines = fallible_vec("feature polylines", selected_count)?;
    for vertex in 0..vertex_count {
        let adjacent = &adjacency[offsets[vertex]..offsets[vertex + 1]];
        if adjacent.len() != 2 {
            for &edge in adjacent {
                if !visited[edge as usize] {
                    polylines.push(trace_polyline(
                        checked_u32("source vertices", vertex)?,
                        edge,
                        edges,
                        &offsets,
                        &adjacency,
                        &mut visited,
                    )?);
                }
            }
        }
    }
    for edge_index in 0..edges.len() {
        if selected[edge_index] && !visited[edge_index] {
            let edge = &edges[edge_index];
            let start = edge.source_vertices[0].min(edge.source_vertices[1]);
            polylines.push(trace_polyline(
                start,
                checked_u32("feature edges", edge_index)?,
                edges,
                &offsets,
                &adjacency,
                &mut visited,
            )?);
        }
    }
    polylines.sort_unstable_by(|a, b| {
        a.source_vertices
            .cmp(&b.source_vertices)
            .then_with(|| a.feature_edges.cmp(&b.feature_edges))
    });
    Ok((polylines, junctions))
}

fn trace_polyline(
    start_vertex: u32,
    first_edge: u32,
    edges: &[FeatureEdge],
    offsets: &[usize],
    adjacency: &[u32],
    visited: &mut [bool],
) -> MeshFeatureResult<FeaturePolyline> {
    let initial_capacity = edges.len().min(32);
    let mut vertices = fallible_vec("polyline source vertices", initial_capacity)?;
    let mut chain = fallible_vec("polyline feature edges", initial_capacity)?;
    vertices.push(start_vertex);
    let mut current_vertex = start_vertex;
    let mut current_edge = first_edge;
    loop {
        if visited[current_edge as usize] {
            break;
        }
        visited[current_edge as usize] = true;
        fallible_push(&mut chain, current_edge, "polyline feature edges")?;
        let endpoints = edges[current_edge as usize].source_vertices;
        let next_vertex = if endpoints[0] == current_vertex {
            endpoints[1]
        } else {
            endpoints[0]
        };
        fallible_push(&mut vertices, next_vertex, "polyline source vertices")?;
        let adjacent = &adjacency[offsets[next_vertex as usize]..offsets[next_vertex as usize + 1]];
        if next_vertex == start_vertex || adjacent.len() != 2 {
            break;
        }
        let next_edge = adjacent
            .iter()
            .copied()
            .find(|&edge| !visited[edge as usize]);
        let Some(next_edge) = next_edge else { break };
        current_vertex = next_vertex;
        current_edge = next_edge;
    }
    Ok(FeaturePolyline {
        closed: vertices.len() > 1 && vertices.first() == vertices.last(),
        source_vertices: vertices,
        feature_edges: chain,
    })
}

#[derive(Debug)]
struct DisjointSet {
    parent: Vec<u32>,
}

impl DisjointSet {
    fn new(count: usize) -> MeshFeatureResult<Self> {
        let mut parent = fallible_vec("face patch disjoint set", count)?;
        for index in 0..count {
            parent.push(checked_u32("source triangles", index)?);
        }
        Ok(Self { parent })
    }

    fn find(&mut self, mut value: u32) -> u32 {
        let mut root = value;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[value as usize] != value {
            let next = self.parent[value as usize];
            self.parent[value as usize] = root;
            value = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let a = self.find(a);
        let b = self.find(b);
        if a != b {
            let (minimum, maximum) = if a < b { (a, b) } else { (b, a) };
            self.parent[maximum as usize] = minimum;
        }
    }
}

fn build_face_patches(
    mesh: &Mesh,
    edges: &[FeatureEdge],
    all_incidents: &[FeatureEdgeIncident],
    selected: &[bool],
    triangle_count: usize,
) -> MeshFeatureResult<(Vec<FacePatch>, Vec<u32>)> {
    let mut sets = DisjointSet::new(triangle_count)?;
    for (edge, &is_selected) in edges.iter().zip(selected) {
        let incidents = &all_incidents[edge.incident_range.clone()];
        if !is_selected && incidents.len() > 1 {
            let first = incidents[0].source_triangle;
            for incident in &incidents[1..] {
                sets.union(first, incident.source_triangle);
            }
        }
    }
    let mut roots = fallible_vec("face patch roots", triangle_count)?;
    for triangle in 0..triangle_count {
        roots.push((
            sets.find(checked_u32("source triangles", triangle)?),
            triangle as u32,
        ));
    }
    roots.sort_unstable();
    let mut patches = fallible_vec("face patches", triangle_count)?;
    let mut triangle_patch = fallible_filled("triangle patch map", triangle_count, 0_u32)?;
    let mut start = 0;
    while start < roots.len() {
        let root = roots[start].0;
        let mut end = start + 1;
        while end < roots.len() && roots[end].0 == root {
            end += 1;
        }
        let patch_id = checked_u32("face patches", patches.len())?;
        let mut triangles = fallible_vec("patch source triangles", end - start)?;
        let mut materials = fallible_vec("patch materials", end - start)?;
        for &(_, triangle) in &roots[start..end] {
            triangle_patch[triangle as usize] = patch_id;
            triangles.push(triangle);
            if let Some(values) = mesh.triangle_materials() {
                materials.push(values[triangle as usize]);
            }
        }
        materials.sort_unstable();
        materials.dedup();
        patches.push(FacePatch {
            patch: patch_id,
            source_triangles: triangles,
            boundary_feature_edges: Vec::new(),
            materials,
        });
        start = end;
    }
    for (edge_index, (edge, &is_selected)) in edges.iter().zip(selected).enumerate() {
        if is_selected {
            let id = checked_u32("feature edges", edge_index)?;
            let mut last_patch = None;
            for incident in &all_incidents[edge.incident_range.clone()] {
                let patch = triangle_patch[incident.source_triangle as usize];
                if last_patch != Some(patch) {
                    patches[patch as usize]
                        .boundary_feature_edges
                        .try_reserve(1)
                        .map_err(|_| MeshFeatureError::AllocationFailed {
                            resource: "patch boundary feature edges",
                            count: edges.len(),
                            element_size: size_of::<u32>(),
                        })?;
                    patches[patch as usize].boundary_feature_edges.push(id);
                    last_patch = Some(patch);
                }
            }
        }
    }
    for patch in &mut patches {
        patch.boundary_feature_edges.sort_unstable();
        patch.boundary_feature_edges.dedup();
    }
    Ok((patches, triangle_patch))
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn validate_feature_capacity_for_test(
    resource: &'static str,
    count: usize,
) -> MeshFeatureResult<()> {
    check_u32_count(resource, count)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn validate_feature_event_allocation_for_test(count: usize) -> MeshFeatureResult<()> {
    let events: Vec<EdgeEvent> = fallible_vec("synthetic edge events", count)?;
    drop(events);
    Ok(())
}
