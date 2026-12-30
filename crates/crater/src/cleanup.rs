use std::cell::RefCell;
use std::collections::HashMap;

use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::{Error, Mesh, MeshAttributes, Result, TopologyReport};

/// Vertex-position welding performed before face cleanup.
///
/// Both welding modes retain the lowest source-vertex index as the output
/// position. Epsilon welding is a deterministic greedy clustering operation:
/// each source vertex joins the lowest-index earlier representative within the
/// requested distance. It does not compute a transitive proximity closure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum VertexWeld {
    /// Preserve every distinct source vertex.
    #[default]
    Disabled,
    /// Weld positions that compare exactly equal. Positive and negative zero
    /// are treated as equal.
    Exact,
    /// Weld positions within `distance` of an earlier representative.
    Epsilon { distance: f32 },
}

/// How per-vertex channels are resolved when several vertices are welded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeldAttributePolicy {
    /// Copy every channel from the lowest-index source representative.
    ///
    /// This is the conservative default: it never invents new UVs, colors,
    /// tangent handedness, or normals.
    #[default]
    KeepRepresentative,
    /// Average every source value in a weld group. Normals and tangent
    /// directions are normalized; a tied tangent handedness keeps the
    /// representative's sign.
    Average,
}

/// Degenerate-facet handling after vertex welding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DegenerateFacePolicy {
    /// Preserve all source facets, including repeated-index and zero-area
    /// triangles.
    #[default]
    Keep,
    /// Remove repeated-index triangles and triangles whose area is less than
    /// or equal to `minimum_area`, in mesh coordinate units squared.
    Remove { minimum_area: f32 },
}

/// Duplicate-facet handling after vertex welding and degenerate removal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicateFacePolicy {
    /// Preserve all duplicates. This also preserves their edge incidence.
    #[default]
    Keep,
    /// Remove cyclic duplicates having the same winding, but retain a facet
    /// with reversed winding.
    SameWinding,
    /// Keep only the first facet for a vertex triplet, regardless of winding.
    AnyWinding,
}

/// Explicit, conservative mesh-cleanup configuration.
///
/// Defaults perform only lossless removal of unreferenced vertices. They do
/// not weld positions, delete facets, reorient faces, split edges, or otherwise
/// force manifoldness. In particular, all non-manifold incidence is preserved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshCleanupOptions {
    pub weld: VertexWeld,
    pub weld_attributes: WeldAttributePolicy,
    pub degenerate_faces: DegenerateFacePolicy,
    pub duplicate_faces: DuplicateFacePolicy,
    pub compact_unreferenced_vertices: bool,
}

impl Default for MeshCleanupOptions {
    fn default() -> Self {
        Self {
            weld: VertexWeld::Disabled,
            weld_attributes: WeldAttributePolicy::KeepRepresentative,
            degenerate_faces: DegenerateFacePolicy::Keep,
            duplicate_faces: DuplicateFacePolicy::Keep,
            compact_unreferenced_vertices: true,
        }
    }
}

/// One source vertex merged into a deterministic representative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexMerge {
    pub source_vertex: u32,
    pub representative_source_vertex: u32,
    /// `None` when the complete weld group was later removed as unreferenced.
    pub output_vertex: Option<u32>,
    pub distance: f32,
}

/// Why a source vertex did not survive output compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexRemovalReason {
    /// The vertex was not referenced by any source triangle.
    UnreferencedInSource,
    /// The vertex was referenced only by triangles removed by this cleanup.
    UnreferencedAfterFaceRemoval,
}

/// One source vertex omitted from the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexRemoval {
    pub source_vertex: u32,
    pub reason: VertexRemovalReason,
}

/// Why a source triangle did not survive cleanup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TriangleRemovalReason {
    /// Two or more indices are equal after welding.
    RepeatedVertex {
        /// Distinguishes a pre-existing repeated index from a collapse caused
        /// by an explicitly requested weld.
        caused_by_weld: bool,
    },
    /// The post-weld triangle is at or below the configured area threshold.
    AreaBelowMinimum { area: f64, minimum_area: f64 },
    /// A cyclic same-winding duplicate of an earlier retained source facet.
    DuplicateSameWinding { kept_source_triangle: u32 },
    /// A reverse-winding duplicate of an earlier retained source facet.
    DuplicateReversedWinding { kept_source_triangle: u32 },
}

/// Complete provenance for one deleted triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleRemoval {
    pub source_triangle: u32,
    pub source_indices: [u32; 3],
    pub welded_indices: [u32; 3],
    pub source_material: Option<u32>,
    pub reason: TriangleRemovalReason,
}

/// Auditable before/after record for a cleanup operation.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshCleanupReport {
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    /// Source vertex to compact output vertex. A removed weld group maps to
    /// `None`; merged vertices map to their shared output vertex.
    pub source_vertex_to_output: Vec<Option<u32>>,
    /// Every source vertex contributing to each output vertex, ordered by
    /// source index.
    pub output_vertex_sources: Vec<Vec<u32>>,
    /// Source triangle to output triangle. Deleted triangles map to `None`.
    pub source_triangle_to_output: Vec<Option<u32>>,
    /// Retained source triangle for each output triangle.
    pub output_triangle_sources: Vec<u32>,
    pub vertex_merges: Vec<VertexMerge>,
    pub vertex_removals: Vec<VertexRemoval>,
    pub triangle_removals: Vec<TriangleRemoval>,
}

impl MeshCleanupReport {
    pub fn changed(&self) -> bool {
        !self.vertex_merges.is_empty()
            || !self.vertex_removals.is_empty()
            || !self.triangle_removals.is_empty()
    }

    pub fn removed_vertex_count(&self) -> usize {
        self.vertex_removals.len()
    }

    pub fn removed_triangle_count(&self) -> usize {
        self.triangle_removals.len()
    }
}

/// Mesh and provenance produced by [`cleanup_mesh`].
#[derive(Clone, Debug)]
pub struct MeshCleanupResult {
    pub mesh: Mesh,
    pub report: MeshCleanupReport,
}

impl Mesh {
    /// Returns a cleaned immutable mesh and a complete mutation report.
    pub fn cleaned(&self, options: MeshCleanupOptions) -> Result<MeshCleanupResult> {
        cleanup_mesh(self, options)
    }

    /// Returns cleaned geometry without materializing mutation provenance.
    pub fn cleaned_geometry(&self, options: MeshCleanupOptions) -> Result<Mesh> {
        cleanup_mesh_geometry(self, options)
    }
}

/// Cleans and materializes geometry without constructing a mutation report.
///
/// This is the narrow geometry-only counterpart to [`cleanup_mesh`]. It
/// preserves all mesh channels but does not return topology audits or source
/// mappings. Clean exact-weld inputs are certified by deterministic scans and
/// reuse the immutable source mesh directly; changed inputs retain the full
/// cleanup semantics through the auditable implementation.
pub fn cleanup_mesh_geometry(mesh: &Mesh, options: MeshCleanupOptions) -> Result<Mesh> {
    validate_options(options)?;
    if clean_exact_geometry_is_identity(mesh, options) {
        return Ok(mesh.clone());
    }
    Ok(cleanup_mesh(mesh, options)?.mesh)
}

/// Cleans an indexed mesh without silently changing manifold policy.
///
/// The operation order is vertex welding, degenerate removal, duplicate
/// removal, then optional unreferenced-vertex compaction. Source triangle order
/// and the first occurrence of every retained duplicate class are stable.
pub fn cleanup_mesh(mesh: &Mesh, options: MeshCleanupOptions) -> Result<MeshCleanupResult> {
    validate_options(options)?;
    let topology_before = mesh.topology_report();
    let source_referenced = source_vertex_references(mesh);
    let representatives = weld_representatives(mesh.vertices(), options.weld);
    let vertex_merges = collect_vertex_merges(mesh.vertices(), &representatives);
    let (kept_triangles, triangle_removals) = filter_triangles(mesh, &representatives, options);

    if kept_triangles.is_empty() {
        return Err(Error::InvalidOutput(
            "mesh cleanup removed every source triangle".to_owned(),
        ));
    }

    let mut retained_representatives = vec![false; mesh.vertex_count()];
    for triangle in &kept_triangles {
        for &vertex in &triangle.indices {
            retained_representatives[vertex as usize] = true;
        }
    }

    let mut representative_sources = vec![Vec::new(); mesh.vertex_count()];
    for (source, &representative) in representatives.iter().enumerate() {
        representative_sources[representative as usize].push(source as u32);
    }

    let mut representative_to_output = vec![None; mesh.vertex_count()];
    let mut output_vertex_sources = Vec::new();
    for representative in 0..mesh.vertex_count() {
        if representatives[representative] != representative as u32 {
            continue;
        }
        let keep =
            !options.compact_unreferenced_vertices || retained_representatives[representative];
        if keep {
            let output = output_vertex_sources.len() as u32;
            representative_to_output[representative] = Some(output);
            output_vertex_sources.push(std::mem::take(&mut representative_sources[representative]));
        }
    }

    let source_vertex_to_output = representatives
        .iter()
        .map(|&representative| representative_to_output[representative as usize])
        .collect::<Vec<_>>();
    let vertex_removals = collect_vertex_removals(&source_vertex_to_output, &source_referenced);
    let vertex_merges = vertex_merges
        .into_iter()
        .map(|mut merge| {
            merge.output_vertex =
                representative_to_output[merge.representative_source_vertex as usize];
            merge
        })
        .collect::<Vec<_>>();

    let mut output_triangles = Vec::with_capacity(kept_triangles.len());
    let mut output_triangle_sources = Vec::with_capacity(kept_triangles.len());
    let mut source_triangle_to_output = vec![None; mesh.triangle_count()];
    for triangle in &kept_triangles {
        let output_triangle = output_triangles.len() as u32;
        output_triangles.push(triangle.indices.map(|representative| {
            representative_to_output[representative as usize]
                .expect("retained triangles mark all representative vertices")
        }));
        output_triangle_sources.push(triangle.source_triangle);
        source_triangle_to_output[triangle.source_triangle as usize] = Some(output_triangle);
    }

    let identity = is_identity_cleanup(
        mesh,
        &output_vertex_sources,
        &output_triangles,
        &output_triangle_sources,
    );
    let output = if identity {
        mesh.clone()
    } else {
        let vertices = output_vertex_sources
            .iter()
            .map(|sources| mesh.vertices()[sources[0] as usize])
            .collect();
        let attributes = remap_attributes(
            mesh.attributes(),
            &output_vertex_sources,
            options.weld_attributes,
        );
        let triangle_materials = mesh.triangle_materials().map(|materials| {
            output_triangle_sources
                .iter()
                .map(|&source| materials[source as usize])
                .collect()
        });
        Mesh::new_with_attributes(vertices, output_triangles, attributes, triangle_materials)?
    };
    let topology_after = if identity {
        topology_before.clone()
    } else {
        output.topology_report()
    };

    Ok(MeshCleanupResult {
        mesh: output,
        report: MeshCleanupReport {
            topology_before,
            topology_after,
            source_vertex_to_output,
            output_vertex_sources,
            source_triangle_to_output,
            output_triangle_sources,
            vertex_merges,
            vertex_removals,
            triangle_removals,
        },
    })
}

#[derive(Clone, Copy)]
struct KeptTriangle {
    source_triangle: u32,
    indices: [u32; 3],
}

pub(crate) fn validate_options(options: MeshCleanupOptions) -> Result<()> {
    if let VertexWeld::Epsilon { distance } = options.weld
        && (!distance.is_finite() || distance <= 0.0)
    {
        return Err(Error::InvalidOutput(format!(
            "mesh cleanup weld distance must be finite and positive, got {distance}"
        )));
    }
    if let DegenerateFacePolicy::Remove { minimum_area } = options.degenerate_faces
        && (!minimum_area.is_finite() || minimum_area < 0.0)
    {
        return Err(Error::InvalidOutput(format!(
            "mesh cleanup minimum area must be finite and non-negative, got {minimum_area}"
        )));
    }
    Ok(())
}

fn clean_exact_geometry_is_identity(mesh: &Mesh, options: MeshCleanupOptions) -> bool {
    if options.weld != VertexWeld::Exact
        || !matches!(
            options.degenerate_faces,
            DegenerateFacePolicy::Remove { minimum_area } if minimum_area == 0.0
        )
        || options.duplicate_faces != DuplicateFacePolicy::SameWinding
        || !options.compact_unreferenced_vertices
    {
        return false;
    }

    if mesh.vertex_count() < 131_072 && mesh.triangle_count() < 131_072 {
        return clean_exact_geometry_is_identity_compact(mesh);
    }

    let mut positions = cleanup_map(mesh.vertices(), |position| {
        position.map(canonical_float_bits)
    });
    sort_cleanup_keys(&mut positions);
    if positions.windows(2).any(|pair| pair[0] == pair[1]) {
        return false;
    }

    let all_faces_valid = cleanup_all(mesh.triangles(), |triangle| {
        !has_repeated_vertex(*triangle) && triangle_area_squared(mesh.vertices(), *triangle) > 0.0
    });
    if !all_faces_valid {
        return false;
    }

    let mut oriented_faces = cleanup_map(mesh.triangles(), |triangle| {
        canonical_oriented_triangle(*triangle)
    });
    sort_cleanup_keys(&mut oriented_faces);
    if oriented_faces.windows(2).any(|pair| pair[0] == pair[1]) {
        return false;
    }

    let mut referenced = vec![false; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &vertex in triangle {
            referenced[vertex as usize] = true;
        }
    }
    referenced.into_iter().all(|value| value)
}

#[derive(Default)]
struct CleanExactScratch {
    keys: Vec<u64>,
    exact_positions: Vec<u128>,
    referenced: Vec<bool>,
}

thread_local! {
    static CLEAN_EXACT_SCRATCH: RefCell<CleanExactScratch> = RefCell::new(CleanExactScratch::default());
}

fn clean_exact_geometry_is_identity_compact(mesh: &Mesh) -> bool {
    CLEAN_EXACT_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        clean_exact_geometry_is_identity_compact_with_scratch(mesh, &mut scratch)
    })
}

fn clean_exact_geometry_is_identity_compact_with_scratch(
    mesh: &Mesh,
    scratch: &mut CleanExactScratch,
) -> bool {
    scratch.keys.clear();
    scratch
        .keys
        .reserve(mesh.vertex_count().max(mesh.triangle_count()));
    scratch.keys.extend(
        mesh.vertices()
            .iter()
            .map(|position| triplet_fingerprint(position.map(canonical_float_bits))),
    );
    sort_cleanup_keys(&mut scratch.keys);
    if scratch.keys.windows(2).any(|pair| pair[0] == pair[1]) {
        scratch.exact_positions.clear();
        scratch.exact_positions.extend(
            mesh.vertices()
                .iter()
                .map(|position| pack_u32_triplet(position.map(canonical_float_bits))),
        );
        sort_cleanup_keys(&mut scratch.exact_positions);
        if scratch
            .exact_positions
            .windows(2)
            .any(|pair| pair[0] == pair[1])
        {
            return false;
        }
    }

    scratch.keys.clear();
    scratch.referenced.clear();
    scratch.referenced.resize(mesh.vertex_count(), false);
    for &triangle in mesh.triangles() {
        if has_repeated_vertex(triangle) || triangle_area_squared(mesh.vertices(), triangle) <= 0.0
        {
            return false;
        }
        let [first, second, third] = canonical_oriented_triangle(triangle);
        scratch
            .keys
            .push((u64::from(first) << 42) | (u64::from(second) << 21) | u64::from(third));
        for vertex in triangle {
            scratch.referenced[vertex as usize] = true;
        }
    }
    sort_cleanup_keys(&mut scratch.keys);
    if scratch.keys.windows(2).any(|pair| pair[0] == pair[1]) {
        return false;
    }

    scratch.referenced.iter().all(|&value| value)
}

fn pack_u32_triplet([first, second, third]: [u32; 3]) -> u128 {
    (u128::from(first) << 64) | (u128::from(second) << 32) | u128::from(third)
}

fn triplet_fingerprint([first, second, third]: [u32; 3]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for component in [first, second, third] {
        hash ^= u64::from(component);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn sort_cleanup_keys<T: Ord + Send>(keys: &mut [T]) {
    #[cfg(not(target_arch = "wasm32"))]
    if keys.len() >= 131_072 {
        keys.par_sort_unstable();
        return;
    }
    keys.sort_unstable();
}

fn cleanup_all<T: Sync>(values: &[T], predicate: impl Fn(&T) -> bool + Sync + Send) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if values.len() >= 131_072 {
        return values.par_iter().all(predicate);
    }
    values.iter().all(predicate)
}

fn cleanup_map<T: Sync, U: Send>(values: &[T], map: impl Fn(&T) -> U + Sync + Send) -> Vec<U> {
    #[cfg(not(target_arch = "wasm32"))]
    if values.len() >= 131_072 {
        return values.par_iter().map(map).collect();
    }
    values.iter().map(map).collect()
}

fn source_vertex_references(mesh: &Mesh) -> Vec<bool> {
    let mut referenced = vec![false; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &vertex in triangle {
            referenced[vertex as usize] = true;
        }
    }
    referenced
}

fn weld_representatives(vertices: &[[f32; 3]], weld: VertexWeld) -> Vec<u32> {
    match weld {
        VertexWeld::Disabled => (0..vertices.len() as u32).collect(),
        VertexWeld::Exact => exact_weld_representatives(vertices),
        VertexWeld::Epsilon { distance } => epsilon_weld_representatives(vertices, distance),
    }
}

fn exact_weld_representatives(vertices: &[[f32; 3]]) -> Vec<u32> {
    let mut first_by_position = HashMap::with_capacity(vertices.len());
    let mut representatives = Vec::with_capacity(vertices.len());
    for (source, &position) in vertices.iter().enumerate() {
        let key = position.map(canonical_float_bits);
        let representative = *first_by_position.entry(key).or_insert(source as u32);
        representatives.push(representative);
    }
    representatives
}

fn canonical_float_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SpatialCell([i64; 3]);

fn epsilon_weld_representatives(vertices: &[[f32; 3]], distance: f32) -> Vec<u32> {
    let inverse_distance = 1.0_f64 / f64::from(distance);
    let distance_squared = f64::from(distance) * f64::from(distance);
    let mut roots_by_cell: HashMap<SpatialCell, Vec<u32>> = HashMap::with_capacity(vertices.len());
    let mut representatives = Vec::with_capacity(vertices.len());

    for (source, &position) in vertices.iter().enumerate() {
        let cell = spatial_cell(position, inverse_distance);
        let mut best = None;
        for x in -1_i64..=1 {
            for y in -1_i64..=1 {
                for z in -1_i64..=1 {
                    let neighbor = SpatialCell([
                        cell.0[0].saturating_add(x),
                        cell.0[1].saturating_add(y),
                        cell.0[2].saturating_add(z),
                    ]);
                    let Some(candidates) = roots_by_cell.get(&neighbor) else {
                        continue;
                    };
                    for &candidate in candidates {
                        if best.is_some_and(|current| candidate >= current) {
                            continue;
                        }
                        if position_distance_squared(position, vertices[candidate as usize])
                            <= distance_squared
                        {
                            best = Some(candidate);
                        }
                    }
                }
            }
        }
        let representative = best.unwrap_or(source as u32);
        representatives.push(representative);
        if representative == source as u32 {
            roots_by_cell.entry(cell).or_default().push(representative);
        }
    }
    representatives
}

fn spatial_cell(position: [f32; 3], inverse_distance: f64) -> SpatialCell {
    SpatialCell(position.map(|component| (f64::from(component) * inverse_distance).floor() as i64))
}

fn position_distance_squared(left: [f32; 3], right: [f32; 3]) -> f64 {
    left.into_iter()
        .zip(right)
        .map(|(left, right)| {
            let difference = f64::from(left) - f64::from(right);
            difference * difference
        })
        .sum()
}

fn collect_vertex_merges(vertices: &[[f32; 3]], representatives: &[u32]) -> Vec<VertexMerge> {
    representatives
        .iter()
        .enumerate()
        .filter(|&(source, &representative)| representative != source as u32)
        .map(|(source, &representative)| VertexMerge {
            source_vertex: source as u32,
            representative_source_vertex: representative,
            output_vertex: None,
            distance: position_distance_squared(vertices[source], vertices[representative as usize])
                .sqrt() as f32,
        })
        .collect()
}

fn filter_triangles(
    mesh: &Mesh,
    representatives: &[u32],
    options: MeshCleanupOptions,
) -> (Vec<KeptTriangle>, Vec<TriangleRemoval>) {
    let mut kept = Vec::with_capacity(mesh.triangle_count());
    let mut removals = Vec::new();
    let mut duplicate_sources: HashMap<[u32; 3], u32> =
        HashMap::with_capacity(mesh.triangle_count());

    for (source_triangle, &source_indices) in mesh.triangles().iter().enumerate() {
        let indices = source_indices.map(|source| representatives[source as usize]);
        let material = mesh
            .triangle_materials()
            .map(|materials| materials[source_triangle]);

        if let DegenerateFacePolicy::Remove { minimum_area } = options.degenerate_faces {
            if has_repeated_vertex(indices) {
                removals.push(TriangleRemoval {
                    source_triangle: source_triangle as u32,
                    source_indices,
                    welded_indices: indices,
                    source_material: material,
                    reason: TriangleRemovalReason::RepeatedVertex {
                        caused_by_weld: !has_repeated_vertex(source_indices),
                    },
                });
                continue;
            }
            let area = triangle_area(mesh.vertices(), indices);
            if area <= f64::from(minimum_area) {
                removals.push(TriangleRemoval {
                    source_triangle: source_triangle as u32,
                    source_indices,
                    welded_indices: indices,
                    source_material: material,
                    reason: TriangleRemovalReason::AreaBelowMinimum {
                        area,
                        minimum_area: f64::from(minimum_area),
                    },
                });
                continue;
            }
        }

        if options.duplicate_faces != DuplicateFacePolicy::Keep {
            let oriented = canonical_oriented_triangle(indices);
            let key = match options.duplicate_faces {
                DuplicateFacePolicy::Keep => unreachable!(),
                DuplicateFacePolicy::SameWinding => oriented,
                DuplicateFacePolicy::AnyWinding => canonical_unoriented_triangle(indices),
            };
            if let Some(&kept_source_triangle) = duplicate_sources.get(&key) {
                let kept_indices = mesh.triangles()[kept_source_triangle as usize]
                    .map(|source| representatives[source as usize]);
                let reason = if canonical_oriented_triangle(kept_indices) == oriented {
                    TriangleRemovalReason::DuplicateSameWinding {
                        kept_source_triangle,
                    }
                } else {
                    TriangleRemovalReason::DuplicateReversedWinding {
                        kept_source_triangle,
                    }
                };
                removals.push(TriangleRemoval {
                    source_triangle: source_triangle as u32,
                    source_indices,
                    welded_indices: indices,
                    source_material: material,
                    reason,
                });
                continue;
            }
            duplicate_sources.insert(key, source_triangle as u32);
        }

        kept.push(KeptTriangle {
            source_triangle: source_triangle as u32,
            indices,
        });
    }
    (kept, removals)
}

fn has_repeated_vertex([a, b, c]: [u32; 3]) -> bool {
    a == b || b == c || c == a
}

pub(crate) fn triangle_area(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> f64 {
    let a = vertices[a as usize].map(f64::from);
    let b = vertices[b as usize].map(f64::from);
    let c = vertices[c as usize].map(f64::from);
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    0.5 * cross
        .into_iter()
        .map(|component| component * component)
        .sum::<f64>()
        .sqrt()
}

fn triangle_area_squared(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> f64 {
    let a = vertices[a as usize].map(f64::from);
    let b = vertices[b as usize].map(f64::from);
    let c = vertices[c as usize].map(f64::from);
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross
        .into_iter()
        .map(|component| component * component)
        .sum()
}

fn canonical_oriented_triangle([a, b, c]: [u32; 3]) -> [u32; 3] {
    [[a, b, c], [b, c, a], [c, a, b]]
        .into_iter()
        .min()
        .expect("three rotations are always present")
}

fn canonical_unoriented_triangle(mut triangle: [u32; 3]) -> [u32; 3] {
    triangle.sort_unstable();
    triangle
}

fn collect_vertex_removals(
    source_vertex_to_output: &[Option<u32>],
    source_referenced: &[bool],
) -> Vec<VertexRemoval> {
    source_vertex_to_output
        .iter()
        .enumerate()
        .filter_map(|(source, output)| {
            output.is_none().then_some(VertexRemoval {
                source_vertex: source as u32,
                reason: if source_referenced[source] {
                    VertexRemovalReason::UnreferencedAfterFaceRemoval
                } else {
                    VertexRemovalReason::UnreferencedInSource
                },
            })
        })
        .collect()
}

fn remap_attributes(
    attributes: &MeshAttributes,
    output_vertex_sources: &[Vec<u32>],
    policy: WeldAttributePolicy,
) -> MeshAttributes {
    MeshAttributes {
        normals: attributes.normals.as_ref().map(|values| match policy {
            WeldAttributePolicy::KeepRepresentative => {
                copy_representative_values(values, output_vertex_sources)
            }
            WeldAttributePolicy::Average => output_vertex_sources
                .iter()
                .map(|sources| {
                    let mut sum = Vec3::ZERO;
                    for &source in sources {
                        sum += Vec3::from(values[source as usize]);
                    }
                    sum.normalize_or_zero().to_array()
                })
                .collect(),
        }),
        tangents: attributes.tangents.as_ref().map(|values| match policy {
            WeldAttributePolicy::KeepRepresentative => {
                copy_representative_values(values, output_vertex_sources)
            }
            WeldAttributePolicy::Average => output_vertex_sources
                .iter()
                .map(|sources| {
                    let mut direction = Vec3::ZERO;
                    let mut handedness = 0.0_f32;
                    for &source in sources {
                        let value = values[source as usize];
                        direction += Vec3::new(value[0], value[1], value[2]);
                        handedness += value[3];
                    }
                    let direction = direction.normalize_or_zero();
                    let representative_sign = values[sources[0] as usize][3];
                    let handedness = if handedness == 0.0 {
                        representative_sign
                    } else {
                        handedness.signum()
                    };
                    [direction.x, direction.y, direction.z, handedness]
                })
                .collect(),
        }),
        tex_coords_0: attributes.tex_coords_0.as_ref().map(|values| match policy {
            WeldAttributePolicy::KeepRepresentative => {
                copy_representative_values(values, output_vertex_sources)
            }
            WeldAttributePolicy::Average => average_values(values, output_vertex_sources),
        }),
        colors_0: attributes.colors_0.as_ref().map(|values| match policy {
            WeldAttributePolicy::KeepRepresentative => {
                copy_representative_values(values, output_vertex_sources)
            }
            WeldAttributePolicy::Average => average_values(values, output_vertex_sources),
        }),
    }
}

/// Channels of output vertices with exactly one source vertex each (no
/// weld), under `policy`: the CPU's own remap, which for
/// [`WeldAttributePolicy::Average`] still normalizes normals and tangent
/// directions and replaces tangent handedness by its sign.
#[cfg(feature = "gpu-core")]
pub(crate) fn single_source_attributes(
    attributes: &MeshAttributes,
    sources: &[u32],
    policy: WeldAttributePolicy,
) -> MeshAttributes {
    match policy {
        WeldAttributePolicy::KeepRepresentative => representative_attributes(attributes, sources),
        WeldAttributePolicy::Average => {
            let sources: Vec<Vec<u32>> = sources.iter().map(|&source| vec![source]).collect();
            remap_attributes(attributes, &sources, policy)
        }
    }
}

/// [`WeldAttributePolicy::KeepRepresentative`] channels for output vertices
/// given only their representative (lowest) source vertex.
#[cfg(feature = "gpu-core")]
pub(crate) fn representative_attributes(
    attributes: &MeshAttributes,
    representatives: &[u32],
) -> MeshAttributes {
    fn gather<const N: usize>(values: &[[f32; N]], representatives: &[u32]) -> Vec<[f32; N]> {
        representatives
            .iter()
            .map(|&source| values[source as usize])
            .collect()
    }
    MeshAttributes {
        normals: attributes
            .normals
            .as_ref()
            .map(|values| gather(values, representatives)),
        tangents: attributes
            .tangents
            .as_ref()
            .map(|values| gather(values, representatives)),
        tex_coords_0: attributes
            .tex_coords_0
            .as_ref()
            .map(|values| gather(values, representatives)),
        colors_0: attributes
            .colors_0
            .as_ref()
            .map(|values| gather(values, representatives)),
    }
}

fn copy_representative_values<const N: usize>(
    values: &[[f32; N]],
    output_vertex_sources: &[Vec<u32>],
) -> Vec<[f32; N]> {
    output_vertex_sources
        .iter()
        .map(|sources| values[sources[0] as usize])
        .collect()
}

fn average_values<const N: usize>(
    values: &[[f32; N]],
    output_vertex_sources: &[Vec<u32>],
) -> Vec<[f32; N]> {
    output_vertex_sources
        .iter()
        .map(|sources| {
            let mut average = [0.0; N];
            for &source in sources {
                for (component, value) in average.iter_mut().zip(values[source as usize]) {
                    *component += value;
                }
            }
            let inverse_count = 1.0 / sources.len() as f32;
            for component in &mut average {
                *component *= inverse_count;
            }
            average
        })
        .collect()
}

fn is_identity_cleanup(
    mesh: &Mesh,
    output_vertex_sources: &[Vec<u32>],
    output_triangles: &[[u32; 3]],
    output_triangle_sources: &[u32],
) -> bool {
    output_vertex_sources.len() == mesh.vertex_count()
        && output_vertex_sources
            .iter()
            .enumerate()
            .all(|(vertex, sources)| sources.as_slice() == [vertex as u32])
        && output_triangles == mesh.triangles()
        && output_triangle_sources
            .iter()
            .enumerate()
            .all(|(triangle, &source)| source == triangle as u32)
}
