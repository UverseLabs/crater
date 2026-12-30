use glam::{DVec3, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use std::borrow::Cow;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(all(feature = "screen", not(target_arch = "wasm32")))]
use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::bvh::{Bvh, LEAF_SIZE, PackedBvhNode};
use crate::exact::sum::ExactSum;
use crate::fast_hash::{u64_map_with_capacity, unordered_edge_key};
use crate::similarity::decompose_uniform_similarity;
use crate::{
    BooleanOperand, BooleanOperation, Bounds, Error, FillRule, Mesh, MeshAttributes, MeshInstance,
    Result, TriangleProvenance,
};

#[path = "exact_clusters.rs"]
mod exact_clusters;
#[path = "exact_surface.rs"]
mod exact_surface;
pub(crate) use exact_surface::ExactReuseSlot;
use exact_surface::DeferredCertificate;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_ASSEMBLY_THRESHOLD: usize = 200_000;
// Overlapping source-mesh assembly with seam repair wins once the external
// output is multi-million-facet, but memory contention outweighs the short
// bake on Huge and smaller inputs. Keep this crossover independently tuned.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_CANDIDATE_THRESHOLD: usize = 200_000;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn surface_trace_enabled() -> bool {
    crate::screen_env::is_set("CRATER_SURFACE_TRACE")
}

#[cfg(not(target_arch = "wasm32"))]
fn surface_timing_enabled() -> bool {
    surface_trace_enabled() || crate::screen_env::is_set("CRATER_SURFACE_TIMINGS")
}

#[cfg(target_arch = "wasm32")]
pub(crate) const fn surface_trace_enabled() -> bool {
    false
}

#[cfg(target_arch = "wasm32")]
const fn surface_timing_enabled() -> bool {
    false
}

fn surface_trace_timer() -> Option<Instant> {
    surface_timing_enabled().then(Instant::now)
}

fn trace_surface_stage(timer: &mut Option<Instant>, stage: &str) {
    if let Some(started) = timer {
        eprintln!(
            "Surface trace: stage {stage} {:.3} ms",
            started.elapsed().as_secs_f64() * 1_000.0,
        );
        *started = Instant::now();
    }
}

/// Output of the triangle-surface broad phase and local fragment pass.
pub(crate) struct SurfaceOutput {
    pub mesh: Mesh,
    pub triangle_provenance: Vec<TriangleProvenance>,
    /// Geometry-dependent certificate accumulated while a preview plan is
    /// materialized. Edge topology was already certified by local repair, so
    /// carrying this value avoids a second full output-triangle traversal.
    pub certified_signed_volume: Option<f64>,
}

/// External source facets assembled while the serial seam patch is repaired.
/// The draft is consumed before a preview plan enters either motion cache, so
/// cached plans retain only compact selection and patch data.
#[derive(Clone)]
pub(crate) struct MaterializedSourceDraft {
    remap: Vec<u32>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    triangle_provenance: Vec<TriangleProvenance>,
    /// Exact sum of the kept source triangles' volume terms.
    signed_volume: ExactSum,
}

/// Exact Surface preview partition. Untouched triangles stay in their cached
/// operand buffers; only the bounded seam neighborhood is rebuilt on the CPU.
#[derive(Clone)]
pub(crate) struct SurfacePreviewPlan {
    pub keep_a: Vec<bool>,
    pub keep_b: Vec<bool>,
    /// Source-selection bitset and per-word exclusive prefix prepared while
    /// the serial local repair is running. GPU preview assembly can upload
    /// these directly instead of rescanning both multi-million-triangle masks
    /// on the latency-critical submit path.
    pub packed_selection_words: Vec<u32>,
    pub packed_selection_prefix: Vec<u32>,
    /// Source vertices referenced by the external keep masks or local patch.
    /// Materialized-plan callers prepare this beside serial seam repair so the
    /// later CPU bake does not rescan both multi-million-triangle operands.
    /// GPU-preview callers leave it empty and pay no extra preparation work.
    pub materialized_source_references: Vec<bool>,
    /// Ephemeral CPU-bake data prepared beside local seam repair. Callers take
    /// this before wrapping the plan in a shared cache entry.
    materialized_source_draft: Option<Box<MaterializedSourceDraft>>,
    pub kept_a: usize,
    pub kept_b: usize,
    pub affected_a: Vec<u32>,
    pub affected_b: Vec<u32>,
    pub reverse_a: bool,
    pub reverse_b: bool,
    pub patch_vertices: Vec<[f32; 3]>,
    pub patch_triangles: Vec<[u32; 3]>,
    pub patch_provenance: Vec<TriangleProvenance>,
    /// The channels of every patch vertex when an operand has vertex
    /// channels (empty otherwise): exact barycentric interpolation on the
    /// source triangle of the first fragment that emits the vertex.
    pub patch_channels: Vec<VertexChannels>,
    pub triangle_count: usize,
    /// Read through [`SurfacePreviewPlan::certified_topology`]: an
    /// exact plan with shared adjacency defers its certificate (`false`
    /// here).
    pub certified_local_topology: bool,
    deferred_certificate: Option<std::sync::Arc<DeferredCertificate>>,
}

impl SurfacePreviewPlan {
    /// The certificate with its sliver count: `Some(k)` when every output
    /// edge is matched by exactly one reverse edge and `k` patch triangles
    /// fail the audit's relative-area test, `None` when not certified. A
    /// plan without a deferred certificate reports `Some(0)` or `None`.
    pub(crate) fn certified_topology(&self, a: &Mesh, b: &Mesh) -> Option<usize> {
        match &self.deferred_certificate {
            Some(deferred) => deferred.certified(a, b, self),
            None => self.certified_local_topology.then_some(0),
        }
    }

    /// The certificate of the materialized output: [`Self::certified_topology`]
    /// with the kept source triangles accounted for. Those are emitted on
    /// world coordinates rounded to f32, where a triangle that passes the
    /// relative-area test locally can fail it (a far translation, a
    /// near-singular scale). `Some(0)` therefore also needs the proof of
    /// [`crate::topology::SliverMargin::transform_keeps_triangles`] for both
    /// operands; without it a certified plan without patch slivers reports
    /// `Some(1)`, so its report recounts the degenerate triangles of the
    /// whole output, as for `k > 0` patch slivers (Section 25 of
    /// `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`).
    pub(crate) fn output_certificate(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
    ) -> Option<usize> {
        self.certified_topology(a.mesh, b.mesh).map(|slivers| {
            if slivers > 0 || (source_triangles_stay_clear(a) && source_triangles_stay_clear(b)) {
                slivers
            } else {
                if surface_trace_enabled() {
                    eprintln!("Surface trace: source triangles not proven clear of slivers; recount");
                }
                1
            }
        })
    }

    /// Materializes the plan and, beside the bake, reads its output
    /// certificate ([`Self::output_certificate`]).
    pub(crate) fn materialize_with_certificate(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        source_draft: Option<MaterializedSourceDraft>,
    ) -> Result<(SurfaceOutput, Option<usize>)> {
        let bake = || materialize_preview_plan_with_draft(a, b, self, source_draft);
        #[cfg(not(target_arch = "wasm32"))]
        if self.deferred_certificate.is_some() {
            let (surface, certified) = rayon::join(bake, || self.output_certificate(a, b));
            return Ok((surface?, certified));
        }
        let certified = self.output_certificate(a, b);
        Ok((bake()?, certified))
    }

    pub(crate) fn take_materialized_source_draft(&mut self) -> Option<MaterializedSourceDraft> {
        self.materialized_source_draft.take().map(|draft| *draft)
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.keep_a.len().div_ceil(8)
            + self.keep_b.len().div_ceil(8)
            + (self.packed_selection_words.len() + self.packed_selection_prefix.len())
                * std::mem::size_of::<u32>()
            + self.materialized_source_references.len().div_ceil(8)
            + (self.affected_a.len() + self.affected_b.len()) * std::mem::size_of::<u32>()
            + self.patch_vertices.len() * std::mem::size_of::<[f32; 3]>()
            + self.patch_channels.len() * std::mem::size_of::<VertexChannels>()
            + self.patch_triangles.len() * std::mem::size_of::<[u32; 3]>()
            + self.patch_provenance.len() * std::mem::size_of::<TriangleProvenance>()
            + self
                .materialized_source_draft
                .as_deref()
                .map_or(0, |draft| {
                    draft.remap.len() * std::mem::size_of::<u32>()
                        + draft.vertices.len() * std::mem::size_of::<[f32; 3]>()
                        + draft.triangles.len() * std::mem::size_of::<[u32; 3]>()
                        + draft.triangle_provenance.len()
                            * std::mem::size_of::<TriangleProvenance>()
                })
    }
}

/// Whether every source triangle of `instance` provably passes the output
/// audit's relative-area test on the world coordinates the materializer
/// emits (see [`SurfacePreviewPlan::output_certificate`]).
pub(crate) fn source_triangles_stay_clear(instance: MeshInstance<'_>) -> bool {
    instance
        .mesh
        .sliver_margin()
        .transform_keeps_triangles(&instance.transform)
}

/// An exact Surface Boolean's result as a plan, packed into `u32` words so it
/// can cross a thread or worker boundary: which source triangles survive (a
/// bitset with per-word prefix), the generated seam patch and its
/// provenance. It holds no geometry of the untouched source triangles, so a
/// GPU that already has the operands resident can draw the exact result from
/// it ([`crate::GpuEngine::prepare_surface_preview_from_payload`]) without
/// computing anything itself. Made by
/// [`crate::Engine::surface_preview_payload_instances`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfacePreviewPayload {
    words: Vec<u32>,
}

const PAYLOAD_MAGIC: u32 = 0x4352_5050;
const PAYLOAD_GEOMETRY_VERSION: u32 = 2;
const PAYLOAD_CHANNEL_VERSION: u32 = 3;
/// Counts and flags (14 words), then the operands' identity
/// ([`payload_operand_words`], 40 words).
const PAYLOAD_COUNTS: usize = 14;
const PAYLOAD_OPERAND_WORDS: usize = 40;
const PAYLOAD_HEADER: usize = PAYLOAD_COUNTS + PAYLOAD_OPERAND_WORDS;

/// What a payload was planned for: both meshes' content fingerprints and
/// both transforms, bit for bit. A payload is drawn only with operands that
/// match all of them, so a plan for one tool pose is never drawn with a
/// moved tool of the same counts.
fn payload_operand_words(a: MeshInstance<'_>, b: MeshInstance<'_>) -> [u32; PAYLOAD_OPERAND_WORDS] {
    let mut out = [0_u32; PAYLOAD_OPERAND_WORDS];
    let fingerprint = |mesh: &Mesh| {
        let value = mesh.fingerprint().0;
        [0, 32, 64, 96].map(|shift| (value >> shift) as u32)
    };
    out[0..4].copy_from_slice(&fingerprint(a.mesh));
    out[4..8].copy_from_slice(&fingerprint(b.mesh));
    out[8..24].copy_from_slice(&a.transform.to_cols_array().map(f32::to_bits));
    out[24..40].copy_from_slice(&b.transform.to_cols_array().map(f32::to_bits));
    out
}

impl SurfacePreviewPayload {
    /// The packed words (for a transfer; see [`Self::from_words`]).
    pub fn as_words(&self) -> &[u32] {
        &self.words
    }

    pub fn into_words(self) -> Vec<u32> {
        self.words
    }

    /// Takes packed words back; they are validated when used.
    pub fn from_words(words: Vec<u32>) -> Self {
        Self { words }
    }

    /// Output triangle count.
    pub fn triangle_count(&self) -> usize {
        self.words.get(9).copied().unwrap_or(0) as usize
    }

    pub(crate) fn encode(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        plan: &SurfacePreviewPlan,
        inputs_closed: bool,
    ) -> Result<Self> {
        let count = |value: usize| {
            u32::try_from(value)
                .map_err(|_| Error::InvalidOutput("Surface payload exceeds u32 counts".into()))
        };
        let (words, prefix) = if plan.packed_selection_words.is_empty() {
            let (words, prefix, _) = packed_preview_selection(&plan.keep_a, &plan.keep_b);
            (Cow::Owned(words), Cow::Owned(prefix))
        } else {
            (
                Cow::Borrowed(plan.packed_selection_words.as_slice()),
                Cow::Borrowed(plan.packed_selection_prefix.as_slice()),
            )
        };
        let patch_vertices = plan.patch_vertices.len();
        let patch_triangles = plan.patch_triangles.len();
        let mut out = Vec::with_capacity(
            PAYLOAD_HEADER + 2 * words.len() + 3 * patch_vertices + 6 * patch_triangles,
        );
        out.extend([
            PAYLOAD_MAGIC,
            if plan.patch_channels.is_empty() { PAYLOAD_GEOMETRY_VERSION } else { PAYLOAD_CHANNEL_VERSION },
            count(a.mesh.vertex_count())?,
            count(a.mesh.triangle_count())?,
            count(b.mesh.vertex_count())?,
            count(b.mesh.triangle_count())?,
            u32::from(plan.reverse_a)
                | (u32::from(plan.reverse_b) << 1)
                // Certified only with both inputs closed: the payload's user
                // has no input topology of its own to check.
                // A deferred certificate is computed here; a plan with
                // sliver patch triangles or unproven source triangles
                // (`Some(k > 0)`) is not certified for the payload, so its
                // user runs the full audit.
                | (u32::from(inputs_closed && plan.output_certificate(a, b) == Some(0)) << 2),
            count(plan.kept_a)?,
            count(plan.kept_b)?,
            count(plan.triangle_count)?,
            count(words.len())?,
            count(patch_vertices)?,
            count(patch_triangles)?,
            0,
        ]);
        out.extend(payload_operand_words(a, b));
        out.extend_from_slice(&words);
        out.extend_from_slice(&prefix);
        out.extend(plan.patch_vertices.iter().flat_map(|v| v.map(f32::to_bits)));
        out.extend(plan.patch_triangles.iter().flatten().copied());
        for provenance in &plan.patch_provenance {
            out.extend([
                u32::from(provenance.operand == BooleanOperand::B)
                    | (u32::from(provenance.material_id.is_some()) << 1),
                provenance.source_triangle,
                provenance.material_id.unwrap_or(0),
            ]);
        }
        if !plan.patch_channels.is_empty() {
            if plan.patch_channels.len() != patch_vertices {
                return Err(Error::InvalidOutput("Surface payload patch channel count".into()));
            }
            let start = out.len();
            for channels in &plan.patch_channels {
                channels.encode(&mut out);
            }
            out[13] = count(out.len() - start)?;
        }
        Ok(Self { words: out })
    }

    /// The plan for these operands, checked against them: both meshes'
    /// fingerprints and transforms, counts, bitset length and prefix, and
    /// every patch index in range.
    pub(crate) fn decode(&self, a: MeshInstance<'_>, b: MeshInstance<'_>) -> Result<SurfacePreviewPlan> {
        let bad = |what: &str| Error::InvalidOutput(format!("Surface payload: {what}"));
        let w = &self.words;
        if w.len() < PAYLOAD_HEADER || w[0] != PAYLOAD_MAGIC
            || !matches!(w[1], PAYLOAD_GEOMETRY_VERSION | PAYLOAD_CHANNEL_VERSION)
        {
            return Err(bad("not a payload of this version"));
        }
        let (a_vertices, a_triangles) = (a.mesh.vertex_count(), a.mesh.triangle_count());
        let (b_vertices, b_triangles) = (b.mesh.vertex_count(), b.mesh.triangle_count());
        if [w[2], w[3], w[4], w[5]].map(|v| v as usize) != [a_vertices, a_triangles, b_vertices, b_triangles]
        {
            return Err(bad("made for other operands"));
        }
        if w[PAYLOAD_COUNTS..PAYLOAD_HEADER] != payload_operand_words(a, b) {
            return Err(bad("made for other operands or poses"));
        }
        let flags = w[6];
        let (kept_a, kept_b, triangle_count) = (w[7] as usize, w[8] as usize, w[9] as usize);
        let (word_count, patch_vertices, patch_triangles) =
            (w[10] as usize, w[11] as usize, w[12] as usize);
        let channel_words = w[13] as usize;
        let attributed = has_vertex_channels(a.mesh) || has_vertex_channels(b.mesh);
        if (w[1] == PAYLOAD_GEOMETRY_VERSION && channel_words != 0)
            || (w[1] == PAYLOAD_CHANNEL_VERSION && (!attributed || channel_words < patch_vertices))
        {
            return Err(bad("patch channel length"));
        }
        let source_triangles = a_triangles + b_triangles;
        if word_count != source_triangles.div_ceil(32) {
            return Err(bad("selection length"));
        }
        let expected = PAYLOAD_HEADER
            .checked_add(2 * word_count)
            .and_then(|n| n.checked_add(patch_vertices.checked_mul(3)?))
            .and_then(|n| n.checked_add(patch_triangles.checked_mul(6)?))
            .and_then(|n| n.checked_add(channel_words))
            .ok_or_else(|| bad("size overflow"))?;
        if w.len() != expected {
            return Err(bad("truncated"));
        }
        let mut at = PAYLOAD_HEADER;
        let mut take = |n: usize| {
            let slice = &w[at..at + n];
            at += n;
            slice
        };
        let words = take(word_count).to_vec();
        let prefix = take(word_count).to_vec();
        let vertices: Vec<[f32; 3]> = take(3 * patch_vertices)
            .chunks_exact(3)
            .map(|v| [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2])])
            .collect();
        let triangles: Vec<[u32; 3]> = take(3 * patch_triangles)
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let provenance: Vec<TriangleProvenance> = take(3 * patch_triangles)
            .chunks_exact(3)
            .map(|p| TriangleProvenance {
                operand: if p[0] & 1 != 0 { BooleanOperand::B } else { BooleanOperand::A },
                source_triangle: p[1],
                material_id: (p[0] & 2 != 0).then_some(p[2]),
            })
            .collect();
        let patch_channels = if w[1] == PAYLOAD_CHANNEL_VERSION {
            let mut tail = take(channel_words);
            let values = (0..patch_vertices)
                .map(|_| VertexChannels::decode(&mut tail).ok_or_else(|| bad("invalid patch channels")))
                .collect::<Result<Vec<_>>>()?;
            if !tail.is_empty() {
                return Err(bad("trailing patch channels"));
            }
            values
        } else if attributed {
            // Version 2 preserved the geometry of attributed operands but
            // carried no interpolated values for generated vertices.
            vec![VertexChannels::default(); patch_vertices]
        } else {
            Vec::new()
        };
        // Bits past the last source triangle stay clear; the prefix is the
        // exclusive running count the GPU assembly relies on.
        if source_triangles % 32 != 0
            && words.last().is_some_and(|last| last >> (source_triangles % 32) != 0)
        {
            return Err(bad("selection bits past the operands"));
        }
        let mut selected = 0_usize;
        for (word, &start) in words.iter().zip(&prefix) {
            if start as usize != selected {
                return Err(bad("selection prefix"));
            }
            selected += word.count_ones() as usize;
        }
        let bit = |triangle: usize| words[triangle / 32] >> (triangle % 32) & 1 != 0;
        let keep_a: Vec<bool> = (0..a_triangles).map(bit).collect();
        let keep_b: Vec<bool> = (a_triangles..source_triangles).map(bit).collect();
        let counted_a = keep_a.iter().filter(|&&keep| keep).count();
        if counted_a != kept_a
            || selected - counted_a != kept_b
            || selected + patch_triangles != triangle_count
        {
            return Err(bad("selection counts"));
        }
        let index_limit = a_vertices + b_vertices + patch_vertices;
        if triangles.iter().flatten().any(|&index| index as usize >= index_limit) {
            return Err(bad("patch index out of range"));
        }
        if provenance.iter().any(|p| {
            p.source_triangle as usize
                >= match p.operand {
                    BooleanOperand::A => a_triangles,
                    BooleanOperand::B => b_triangles,
                }
        }) {
            return Err(bad("patch provenance out of range"));
        }
        Ok(SurfacePreviewPlan {
            keep_a,
            keep_b,
            packed_selection_words: words,
            packed_selection_prefix: prefix,
            materialized_source_references: Vec::new(),
            materialized_source_draft: None,
            kept_a,
            kept_b,
            affected_a: Vec::new(),
            affected_b: Vec::new(),
            reverse_a: flags & 1 != 0,
            reverse_b: flags & 2 != 0,
            patch_vertices: vertices,
            patch_triangles: triangles,
            patch_provenance: provenance,
            patch_channels,
            triangle_count,
            certified_local_topology: flags & 4 != 0,
            deferred_certificate: None,
        })
    }
}

/// Packs the two source keep arrays into source-triangle order and records the
/// exclusive selected-triangle count at the beginning of every 32-bit word.
/// The preview builder schedules this beside local seam repair so the GPU
/// submission path only performs bounded buffer uploads.
pub(crate) fn packed_preview_selection(
    keep_a: &[bool],
    keep_b: &[bool],
) -> (Vec<u32>, Vec<u32>, usize) {
    let triangle_count = keep_a.len().saturating_add(keep_b.len());
    let mut words = vec![0_u32; triangle_count.div_ceil(32)];
    let pack_word = |word_index: usize| {
        let first = word_index * 32;
        let end = (first + 32).min(triangle_count);
        let mut word = 0_u32;
        for triangle in first..end {
            let keep = if triangle < keep_a.len() {
                keep_a[triangle]
            } else {
                keep_b[triangle - keep_a.len()]
            };
            word |= u32::from(keep) << (triangle - first);
        }
        word
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if words.len() >= 4_096 {
        words
            .par_iter_mut()
            .enumerate()
            .for_each(|(word_index, word)| *word = pack_word(word_index));
    } else {
        for (word_index, word) in words.iter_mut().enumerate() {
            *word = pack_word(word_index);
        }
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    for (word_index, word) in words.iter_mut().enumerate() {
        *word = pack_word(word_index);
    }
    let mut selected = 0_u32;
    let mut prefix = Vec::with_capacity(words.len());
    for &word in &words {
        prefix.push(selected);
        selected = selected.saturating_add(word.count_ones());
    }
    (words, prefix, selected as usize)
}

fn materialized_source_references(
    a: &Mesh,
    keep_a: &[bool],
    b: &Mesh,
    keep_b: &[bool],
) -> Vec<bool> {
    let vertex_offset_b = a.vertex_count();
    let mut referenced = vec![false; vertex_offset_b.saturating_add(b.vertex_count())];
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if referenced.len() >= PARALLEL_ASSEMBLY_THRESHOLD {
        let (referenced_a, referenced_b) = referenced.split_at_mut(vertex_offset_b);
        rayon::join(
            || mark_selected_vertices(a, keep_a, 0, referenced_a),
            || mark_selected_vertices(b, keep_b, 0, referenced_b),
        );
    } else {
        mark_selected_vertices(a, keep_a, 0, &mut referenced);
        mark_selected_vertices(b, keep_b, vertex_offset_b, &mut referenced);
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    {
        mark_selected_vertices(a, keep_a, 0, &mut referenced);
        mark_selected_vertices(b, keep_b, vertex_offset_b, &mut referenced);
    }
    referenced
}

/// Materializes an exact preview plan directly from immutable source meshes.
/// This is the CPU bake/export path for a resident Surface preview: the plan
/// already contains every local split and stitch, so reading the GPU render
/// buffers back would only reconstruct data that is still available here.
pub(crate) fn materialize_preview_plan(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: &SurfacePreviewPlan,
) -> Result<SurfaceOutput> {
    materialize_compact_surface(a, b, plan, None)
}

/// Compact output fields retained beside the uploaded positions and indices.
/// Source directions are transformed when a caller requests a host mesh.
#[cfg(feature = "gpu-core")]
pub(crate) struct DeferredSurfaceChannels {
    attributes: MeshAttributes,
    source_counts: [usize; 2],
    transforms: [ChannelTransform; 2],
}

#[cfg(feature = "gpu-core")]
impl DeferredSurfaceChannels {
    fn new(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        referenced: &[bool],
        patch: &[VertexChannels],
    ) -> Self {
        let (left, right) = referenced.split_at(a.mesh.vertex_count());
        let masks = [left, right];
        let source_counts = masks.map(|mask| mask.iter().filter(|&&used| used).count());
        let total = source_counts[0] + source_counts[1] + patch.len();
        let attrs = [a.mesh.attributes(), b.mesh.attributes()];
        // Allocate only channels present on every output vertex. Each Vec has
        // exactly one slot per compact vertex, including the generated patch.
        fn gather<const N: usize>(
            masks: [&[bool]; 2],
            counts: [usize; 2],
            total: usize,
            source: [Option<&[[f32; N]]>; 2],
            patch: &[VertexChannels],
            field: impl Fn(VertexChannels) -> Option<[f32; N]>,
        ) -> Option<Vec<[f32; N]>> {
            if (0..2).any(|i| counts[i] != 0 && source[i].is_none())
                || patch.iter().any(|v| field(*v).is_none())
            {
                return None;
            }
            let mut out = Vec::with_capacity(total);
            for (values, mask) in source.into_iter().zip(masks) {
                if let Some(values) = values {
                    out.extend(
                        values
                            .iter()
                            .zip(mask)
                            .filter_map(|(&v, &used)| used.then_some(v)),
                    );
                }
            }
            out.extend(
                patch
                    .iter()
                    .map(|v| field(*v).expect("retained patch channel")),
            );
            Some(out)
        }
        Self {
            attributes: MeshAttributes {
                normals: gather(
                    masks,
                    source_counts,
                    total,
                    attrs.map(|v| v.normals.as_deref()),
                    patch,
                    |v| v.normal,
                ),
                tangents: gather(
                    masks,
                    source_counts,
                    total,
                    attrs.map(|v| v.tangents.as_deref()),
                    patch,
                    |v| v.tangent,
                ),
                tex_coords_0: gather(
                    masks,
                    source_counts,
                    total,
                    attrs.map(|v| v.tex_coords_0.as_deref()),
                    patch,
                    |v| v.tex_coord_0,
                ),
                colors_0: gather(
                    masks,
                    source_counts,
                    total,
                    attrs.map(|v| v.colors_0.as_deref()),
                    patch,
                    |v| v.color_0,
                ),
            },
            source_counts,
            transforms: [ChannelTransform::of(a), ChannelTransform::of(b)],
        }
    }

    pub(crate) fn materialize(mut self) -> MeshAttributes {
        // Generated patch fields have already been transformed and rounded.
        // Apply the original source operation only to the two compact source ranges.
        let mut begin = 0;
        for (count, transform) in self.source_counts.into_iter().zip(self.transforms) {
            let end = begin + count;
            if let Some(values) = &mut self.attributes.normals {
                for n in &mut values[begin..end] {
                    *n = transform.normal(*n);
                }
            }
            if let Some(values) = &mut self.attributes.tangents {
                for t in &mut values[begin..end] {
                    *t = transform.tangent(*t);
                }
            }
            begin = end;
        }
        self.attributes
    }
}

#[cfg(feature = "gpu-core")]
pub(crate) fn materialize_compact_draw(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: SurfacePreviewPlan,
) -> Result<(SurfaceOutput, Option<DeferredSurfaceChannels>)> {
    let mut referenced = Vec::new();
    let surface = materialize_compact_surface(a, b, &plan, Some(&mut referenced))?;
    let channels = (surface.mesh.vertex_count() != 0
        && (has_vertex_channels(a.mesh) || has_vertex_channels(b.mesh)))
    .then(|| DeferredSurfaceChannels::new(a, b, &referenced, &plan.patch_channels));
    Ok((surface, channels))
}

fn materialize_compact_surface(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: &SurfacePreviewPlan,
    deferred_references: Option<&mut Vec<bool>>,
) -> Result<SurfaceOutput> {
    let mut trace_timer = surface_trace_timer();
    if plan.triangle_count == 0 {
        return Ok(SurfaceOutput {
            mesh: Mesh::empty_internal(),
            triangle_provenance: Vec::new(),
            certified_signed_volume: Some(0.0),
        });
    }
    if plan.keep_a.len() != a.mesh.triangle_count()
        || plan.keep_b.len() != b.mesh.triangle_count()
        || plan.patch_triangles.len() != plan.patch_provenance.len()
    {
        return Err(Error::InvalidOutput(
            "Surface preview plan does not match its source meshes".into(),
        ));
    }

    let vertex_offset_b = a.mesh.vertex_count();
    let source_vertex_count = vertex_offset_b
        .checked_add(b.mesh.vertex_count())
        .ok_or_else(|| Error::InvalidOutput("Surface bake vertex count overflow".into()))?;
    let has_precomputed_references =
        plan.materialized_source_references.len() == source_vertex_count;
    let mut computed_references = (!has_precomputed_references)
        .then(|| materialized_source_references(a.mesh, &plan.keep_a, b.mesh, &plan.keep_b));
    for triangle in &plan.patch_triangles {
        for &vertex in triangle {
            if (vertex as usize) < source_vertex_count {
                if let Some(referenced) = computed_references.as_mut() {
                    referenced[vertex as usize] = true;
                }
            } else if (vertex as usize) - source_vertex_count >= plan.patch_vertices.len() {
                return Err(Error::InvalidOutput(
                    "Surface preview patch index exceeds its vertices".into(),
                ));
            }
        }
    }
    let referenced = computed_references
        .as_deref()
        .unwrap_or(&plan.materialized_source_references);
    trace_surface_stage(&mut trace_timer, "bake mark referenced vertices");

    let kept_a = plan.kept_a;
    let kept_b = plan.kept_b;
    if kept_a + kept_b + plan.patch_triangles.len() != plan.triangle_count {
        return Err(Error::InvalidOutput(
            "Surface preview plan triangle count is inconsistent".into(),
        ));
    }
    trace_surface_stage(&mut trace_timer, "bake count selected triangles");
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let (remap, mut vertices, compact_source_count) = if source_vertex_count
        >= PARALLEL_ASSEMBLY_THRESHOLD
    {
        let chunks = materialized_selection_chunks(referenced);
        let compact_source_count = chunks.last().map_or(0, |chunk| chunk.output_end);
        let compact_source_count_u32 = u32::try_from(compact_source_count)
            .map_err(|_| Error::InvalidOutput("Surface bake exceeds u32 vertex indexing".into()))?;
        let mut remap = vec![u32::MAX; source_vertex_count];
        let mut vertices = Vec::with_capacity(compact_source_count + plan.patch_vertices.len());
        fill_transformed_vertex_chunks(
            &chunks,
            &mut vertices.spare_capacity_mut()[..compact_source_count],
            &mut remap,
            a,
            b,
            vertex_offset_b,
            referenced,
        );
        // SAFETY: the chunk partition covers each selected source vertex
        // exactly once, and the recursive fill completed above.
        unsafe {
            vertices.set_len(compact_source_count);
        }
        (remap, vertices, compact_source_count_u32)
    } else {
        let (remap, compact_source_count) = source_vertex_remap(referenced)?;
        let vertices = transformed_referenced_vertices(a, b, vertex_offset_b, referenced);
        (remap, vertices, compact_source_count)
    };
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let (remap, mut vertices, compact_source_count) = {
        let (remap, compact_source_count) = source_vertex_remap(referenced)?;
        let vertices = transformed_referenced_vertices(a, b, vertex_offset_b, referenced);
        (remap, vertices, compact_source_count)
    };
    debug_assert_eq!(vertices.len(), compact_source_count as usize);
    vertices.extend_from_slice(&plan.patch_vertices);
    trace_surface_stage(
        &mut trace_timer,
        "bake build vertex remap and transform selected vertices",
    );

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let (mut triangles, mut triangle_provenance, mut signed_volume) = if plan.triangle_count
        >= PARALLEL_ASSEMBLY_THRESHOLD
    {
        let chunks_a = materialized_selection_chunks(&plan.keep_a);
        let chunks_b = materialized_selection_chunks(&plan.keep_b);
        debug_assert_eq!(chunks_a.last().map_or(0, |chunk| chunk.output_end), kept_a);
        debug_assert_eq!(chunks_b.last().map_or(0, |chunk| chunk.output_end), kept_b);
        let source_count = kept_a + kept_b;
        let mut triangles = Vec::with_capacity(plan.triangle_count);
        let mut triangle_provenance = Vec::with_capacity(plan.triangle_count);
        let signed_volume = {
            let triangle_slots = &mut triangles.spare_capacity_mut()[..source_count];
            let provenance_slots = &mut triangle_provenance.spare_capacity_mut()[..source_count];
            let (triangles_a, triangles_b) = triangle_slots.split_at_mut(kept_a);
            let (provenance_a, provenance_b) = provenance_slots.split_at_mut(kept_a);
            let (volume_a, volume_b) = rayon::join(
                || {
                    fill_materialized_selection_chunks(
                        &chunks_a,
                        triangles_a,
                        provenance_a,
                        BooleanOperand::A,
                        a.mesh,
                        &plan.keep_a,
                        plan.reverse_a,
                        0,
                        &remap,
                        &vertices,
                    )
                },
                || {
                    fill_materialized_selection_chunks(
                        &chunks_b,
                        triangles_b,
                        provenance_b,
                        BooleanOperand::B,
                        b.mesh,
                        &plan.keep_b,
                        plan.reverse_b,
                        vertex_offset_b,
                        &remap,
                        &vertices,
                    )
                },
            );
            let mut volume = volume_a;
            volume.merge(&volume_b);
            volume
        };
        // SAFETY: the chunk partition covers every slot in both operand
        // ranges exactly once, and both fill branches completed above.
        unsafe {
            triangles.set_len(source_count);
            triangle_provenance.set_len(source_count);
        }
        (triangles, triangle_provenance, signed_volume)
    } else {
        materialize_selections_sequential(a, b, plan, vertex_offset_b, &remap, &vertices)
    };
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let (mut triangles, mut triangle_provenance, mut signed_volume) =
        materialize_selections_sequential(a, b, plan, vertex_offset_b, &remap, &vertices);
    trace_surface_stage(&mut trace_timer, "bake append source operands");
    let generated_offset = compact_source_count;
    for triangle in &plan.patch_triangles {
        let triangle = triangle.map(|vertex| {
            if (vertex as usize) < source_vertex_count {
                remap[vertex as usize]
            } else {
                generated_offset + (vertex as usize - source_vertex_count) as u32
            }
        });
        signed_volume.add(materialized_triangle_volume(&vertices, triangle));
        triangles.push(triangle);
    }
    triangle_provenance.extend_from_slice(&plan.patch_provenance);
    trace_surface_stage(&mut trace_timer, "bake append generated patch");
    if (has_vertex_channels(a.mesh) || has_vertex_channels(b.mesh))
        && plan.patch_channels.len() != plan.patch_vertices.len()
    {
        return Err(Error::InvalidOutput(
            "Surface plan lacks the channels of its patch vertices".into(),
        ));
    }
    let triangle_materials = if deferred_references.is_none() {
        triangle_provenance.iter().map(|source| source.material_id).collect()
    } else {
        None
    };
    trace_surface_stage(&mut trace_timer, "bake collect materials");
    let attributes = if let Some(destination) = deferred_references {
        destination.extend_from_slice(referenced);
        MeshAttributes::default()
    } else {
        materialized_channels(a, b, referenced, &plan.patch_channels)
    };
    Ok(SurfaceOutput {
        mesh: Mesh::from_boolean_output(vertices, triangles, attributes, triangle_materials),
        triangle_provenance,
        certified_signed_volume: Some(signed_volume.value()),
    })
}

/// The vertex channels of a materialized plan (none when neither operand
/// has any). Output vertices are the referenced source vertices of A, then
/// of B, in index order, then the patch vertices: source vertices take
/// their operand's transformed channels, patch vertices the plan's exact
/// interpolation. A channel is kept when every output vertex has it: a
/// channel only one operand carries survives only while the output holds no
/// vertex of the other.
fn materialized_channels(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    referenced: &[bool],
    patch_channels: &[VertexChannels],
) -> MeshAttributes {
    if !has_vertex_channels(a.mesh) && !has_vertex_channels(b.mesh) {
        return MeshAttributes::default();
    }
    let vertex_offset_b = a.mesh.vertex_count();
    let transforms = [ChannelTransform::of(a), ChannelTransform::of(b)];
    let source = |index: usize| {
        if index < vertex_offset_b {
            source_channels(a.mesh, index as u32, transforms[0])
        } else {
            source_channels(b.mesh, (index - vertex_offset_b) as u32, transforms[1])
        }
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let mut channels: Vec<VertexChannels> = if referenced.len() >= PARALLEL_ASSEMBLY_THRESHOLD {
        referenced
            .par_iter()
            .enumerate()
            .filter(|(_, referenced)| **referenced)
            .map(|(index, _)| source(index))
            .collect()
    } else {
        referenced
            .iter()
            .enumerate()
            .filter(|(_, referenced)| **referenced)
            .map(|(index, _)| source(index))
            .collect()
    };
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let mut channels: Vec<VertexChannels> = referenced
        .iter()
        .enumerate()
        .filter(|(_, referenced)| **referenced)
        .map(|(index, _)| source(index))
        .collect();
    channels.extend_from_slice(patch_channels);
    MeshAttributes {
        normals: collect_channel(&channels, |channels| channels.normal),
        tangents: collect_channel(&channels, |channels| channels.tangent),
        tex_coords_0: collect_channel(&channels, |channels| channels.tex_coord_0),
        colors_0: collect_channel(&channels, |channels| channels.color_0),
    }
}

pub(crate) fn materialize_preview_plan_with_draft(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: &SurfacePreviewPlan,
    source_draft: Option<MaterializedSourceDraft>,
) -> Result<SurfaceOutput> {
    let Some(source_draft) = source_draft else {
        return materialize_preview_plan(a, b, plan);
    };
    if has_vertex_channels(a.mesh) || has_vertex_channels(b.mesh) {
        // The draft carries no channels.
        return materialize_preview_plan(a, b, plan);
    }
    if plan.triangle_count == 0 {
        return materialize_preview_plan(a, b, plan);
    }
    if plan.keep_a.len() != a.mesh.triangle_count()
        || plan.keep_b.len() != b.mesh.triangle_count()
        || plan.patch_triangles.len() != plan.patch_provenance.len()
    {
        return Err(Error::InvalidOutput(
            "Surface preview plan does not match its source meshes".into(),
        ));
    }
    materialize_preview_plan_from_draft(a, b, plan, source_draft, surface_trace_timer())
}

fn materialize_preview_plan_from_draft(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: &SurfacePreviewPlan,
    mut draft: MaterializedSourceDraft,
    mut trace_timer: Option<Instant>,
) -> Result<SurfaceOutput> {
    let vertex_offset_b = a.mesh.vertex_count();
    let source_vertex_count = vertex_offset_b
        .checked_add(b.mesh.vertex_count())
        .ok_or_else(|| Error::InvalidOutput("Surface bake vertex count overflow".into()))?;
    let source_triangle_count = plan.kept_a.saturating_add(plan.kept_b);
    if draft.remap.len() != source_vertex_count
        || draft.triangles.len() != source_triangle_count
        || draft.triangle_provenance.len() != source_triangle_count
        || source_triangle_count + plan.patch_triangles.len() != plan.triangle_count
    {
        return Err(Error::InvalidOutput(
            "Surface materialization draft does not match its preview plan".into(),
        ));
    }

    // Repair can discard some local facets, so prebuilding every local source
    // vertex would leave unreferenced output. Add only the final patch's small
    // source-only suffix after repair; the multi-million-facet external body
    // has already been transformed and indexed in the draft.
    let mut missing_sources = Vec::new();
    for triangle in &plan.patch_triangles {
        for &vertex in triangle {
            if (vertex as usize) < source_vertex_count && draft.remap[vertex as usize] == u32::MAX {
                missing_sources.push(vertex);
            }
        }
    }
    missing_sources.sort_unstable();
    missing_sources.dedup();
    draft
        .vertices
        .reserve(missing_sources.len() + plan.patch_vertices.len());
    for source in missing_sources {
        let output = u32::try_from(draft.vertices.len())
            .map_err(|_| Error::InvalidOutput("Surface bake exceeds u32 vertices".into()))?;
        draft.remap[source as usize] = output;
        draft.vertices.push(transformed_source_vertex(
            a,
            b,
            vertex_offset_b,
            source as usize,
        ));
    }
    trace_surface_stage(
        &mut trace_timer,
        "bake append final patch-only source vertices",
    );

    let generated_offset = u32::try_from(draft.vertices.len())
        .map_err(|_| Error::InvalidOutput("Surface bake exceeds u32 vertices".into()))?;
    draft.vertices.extend_from_slice(&plan.patch_vertices);
    draft.triangles.reserve(plan.patch_triangles.len());
    let mut signed_volume = std::mem::take(&mut draft.signed_volume);
    for triangle in &plan.patch_triangles {
        let triangle = triangle.map(|vertex| {
            if (vertex as usize) < source_vertex_count {
                draft.remap[vertex as usize]
            } else {
                generated_offset + (vertex as usize - source_vertex_count) as u32
            }
        });
        signed_volume.add(materialized_triangle_volume(&draft.vertices, triangle));
        draft.triangles.push(triangle);
    }
    draft
        .triangle_provenance
        .extend_from_slice(&plan.patch_provenance);
    trace_surface_stage(&mut trace_timer, "bake append generated patch");
    let triangle_materials = draft
        .triangle_provenance
        .iter()
        .map(|source| source.material_id)
        .collect::<Option<Vec<_>>>();
    trace_surface_stage(&mut trace_timer, "bake collect materials");
    Ok(SurfaceOutput {
        mesh: Mesh::from_boolean_output(
            draft.vertices,
            draft.triangles,
            MeshAttributes::default(),
            triangle_materials,
        ),
        triangle_provenance: draft.triangle_provenance,
        certified_signed_volume: Some(signed_volume.value()),
    })
}

fn transformed_source_vertex(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    vertex_offset_b: usize,
    source: usize,
) -> [f32; 3] {
    let (instance, local) = if source < vertex_offset_b {
        (a, source)
    } else {
        (b, source - vertex_offset_b)
    };
    instance
        .transform
        .transform_point3(instance.mesh.vertex(local as u32))
        .to_array()
}

fn mark_selected_vertices(
    mesh: &Mesh,
    selected: &[bool],
    vertex_offset: usize,
    referenced: &mut [bool],
) {
    for (triangle, &keep) in mesh.triangles().iter().zip(selected) {
        if keep {
            for &vertex in triangle {
                referenced[vertex_offset + vertex as usize] = true;
            }
        }
    }
}

fn source_vertex_remap(referenced: &[bool]) -> Result<(Vec<u32>, u32)> {
    let mut remap = vec![u32::MAX; referenced.len()];
    let mut compact_source_count = 0_u32;
    for (source, &keep) in referenced.iter().enumerate() {
        if keep {
            remap[source] = compact_source_count;
            compact_source_count = compact_source_count.checked_add(1).ok_or_else(|| {
                Error::InvalidOutput("Surface bake exceeds u32 vertex indexing".into())
            })?;
        }
    }
    Ok((remap, compact_source_count))
}

fn transformed_referenced_vertices(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    vertex_offset_b: usize,
    referenced: &[bool],
) -> Vec<[f32; 3]> {
    referenced
        .iter()
        .enumerate()
        .filter(|&(_, &keep)| keep)
        .map(|(source, _)| {
            let (instance, local) = if source < vertex_offset_b {
                (a, source)
            } else {
                (b, source - vertex_offset_b)
            };
            instance
                .transform
                .transform_point3(instance.mesh.vertex(local as u32))
                .to_array()
        })
        .collect()
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[derive(Clone, Copy)]
struct MaterializedSelectionChunk {
    source_start: usize,
    source_end: usize,
    output_start: usize,
    output_end: usize,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn materialized_selection_chunks(selected: &[bool]) -> Vec<MaterializedSelectionChunk> {
    const CHUNK_TRIANGLES: usize = 65_536;
    materialized_selection_chunks_with_size(selected, CHUNK_TRIANGLES)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn materialized_selection_chunks_with_size(
    selected: &[bool],
    chunk_triangles: usize,
) -> Vec<MaterializedSelectionChunk> {
    let mut output_end = 0;
    selected
        .chunks(chunk_triangles)
        .enumerate()
        .map(|(chunk, selected)| {
            let source_start = chunk * chunk_triangles;
            let output_start = output_end;
            output_end += selected.iter().filter(|&&keep| keep).count();
            MaterializedSelectionChunk {
                source_start,
                source_end: source_start + selected.len(),
                output_start,
                output_end,
            }
        })
        .collect()
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn fill_transformed_vertex_chunks(
    chunks: &[MaterializedSelectionChunk],
    vertices: &mut [std::mem::MaybeUninit<[f32; 3]>],
    remap: &mut [u32],
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    vertex_offset_b: usize,
    referenced: &[bool],
) {
    if chunks.len() <= 1 {
        let Some(chunk) = chunks.first() else {
            debug_assert!(vertices.is_empty());
            debug_assert!(remap.is_empty());
            return;
        };
        debug_assert_eq!(remap.len(), chunk.source_end - chunk.source_start);
        let mut output = 0;
        for (local_vertex, &keep) in referenced[chunk.source_start..chunk.source_end]
            .iter()
            .enumerate()
        {
            if !keep {
                continue;
            }
            let source = chunk.source_start + local_vertex;
            remap[local_vertex] = (chunk.output_start + output) as u32;
            let (instance, local) = if source < vertex_offset_b {
                (a, source)
            } else {
                (b, source - vertex_offset_b)
            };
            vertices[output].write(
                instance
                    .transform
                    .transform_point3(instance.mesh.vertex(local as u32))
                    .to_array(),
            );
            output += 1;
        }
        debug_assert_eq!(output, vertices.len());
        return;
    }
    let middle = chunks.len() / 2;
    let left_output = chunks[middle].output_start - chunks[0].output_start;
    let left_source = chunks[middle].source_start - chunks[0].source_start;
    let (left_vertices, right_vertices) = vertices.split_at_mut(left_output);
    let (left_remap, right_remap) = remap.split_at_mut(left_source);
    let (left_chunks, right_chunks) = chunks.split_at(middle);
    rayon::join(
        || {
            fill_transformed_vertex_chunks(
                left_chunks,
                left_vertices,
                left_remap,
                a,
                b,
                vertex_offset_b,
                referenced,
            )
        },
        || {
            fill_transformed_vertex_chunks(
                right_chunks,
                right_vertices,
                right_remap,
                a,
                b,
                vertex_offset_b,
                referenced,
            )
        },
    );
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[allow(clippy::too_many_arguments)]
fn fill_materialized_selection_chunks(
    chunks: &[MaterializedSelectionChunk],
    triangles: &mut [std::mem::MaybeUninit<[u32; 3]>],
    triangle_provenance: &mut [std::mem::MaybeUninit<TriangleProvenance>],
    operand: BooleanOperand,
    mesh: &Mesh,
    selected: &[bool],
    reverse: bool,
    vertex_offset: usize,
    remap: &[u32],
    vertices: &[[f32; 3]],
) -> ExactSum {
    if chunks.len() <= 1 {
        let Some(chunk) = chunks.first() else {
            debug_assert!(triangles.is_empty());
            return ExactSum::new();
        };
        let mut output = 0;
        let mut signed_volume = ExactSum::new();
        for (local_triangle, &keep) in selected[chunk.source_start..chunk.source_end]
            .iter()
            .enumerate()
        {
            if !keep {
                continue;
            }
            let source_triangle = chunk.source_start + local_triangle;
            let mut triangle = mesh.triangles()[source_triangle]
                .map(|vertex| remap[vertex_offset + vertex as usize]);
            if reverse {
                triangle.swap(1, 2);
            }
            triangles[output].write(triangle);
            triangle_provenance[output].write(provenance(operand, mesh, source_triangle as u32));
            signed_volume.add(materialized_triangle_volume(vertices, triangle));
            output += 1;
        }
        debug_assert_eq!(output, triangles.len());
        return signed_volume;
    }
    let middle = chunks.len() / 2;
    let left_output = chunks[middle].output_start - chunks[0].output_start;
    let (left_triangles, right_triangles) = triangles.split_at_mut(left_output);
    let (left_provenance, right_provenance) = triangle_provenance.split_at_mut(left_output);
    let (left_chunks, right_chunks) = chunks.split_at(middle);
    let (left_volume, right_volume) = rayon::join(
        || {
            fill_materialized_selection_chunks(
                left_chunks,
                left_triangles,
                left_provenance,
                operand,
                mesh,
                selected,
                reverse,
                vertex_offset,
                remap,
                vertices,
            )
        },
        || {
            fill_materialized_selection_chunks(
                right_chunks,
                right_triangles,
                right_provenance,
                operand,
                mesh,
                selected,
                reverse,
                vertex_offset,
                remap,
                vertices,
            )
        },
    );
    let mut volume = left_volume;
    volume.merge(&right_volume);
    volume
}

fn materialize_selections_sequential(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    plan: &SurfacePreviewPlan,
    vertex_offset_b: usize,
    remap: &[u32],
    vertices: &[[f32; 3]],
) -> (Vec<[u32; 3]>, Vec<TriangleProvenance>, ExactSum) {
    let mut triangles = Vec::with_capacity(plan.triangle_count);
    let mut triangle_provenance = Vec::with_capacity(plan.triangle_count);
    let mut signed_volume = ExactSum::new();
    append_materialized_selection(
        &mut triangles,
        &mut triangle_provenance,
        &mut signed_volume,
        BooleanOperand::A,
        a.mesh,
        &plan.keep_a,
        plan.reverse_a,
        0,
        remap,
        vertices,
    );
    append_materialized_selection(
        &mut triangles,
        &mut triangle_provenance,
        &mut signed_volume,
        BooleanOperand::B,
        b.mesh,
        &plan.keep_b,
        plan.reverse_b,
        vertex_offset_b,
        remap,
        vertices,
    );
    (triangles, triangle_provenance, signed_volume)
}

#[allow(clippy::too_many_arguments)]
fn append_materialized_selection(
    triangles: &mut Vec<[u32; 3]>,
    triangle_provenance: &mut Vec<TriangleProvenance>,
    signed_volume: &mut ExactSum,
    operand: BooleanOperand,
    mesh: &Mesh,
    selected: &[bool],
    reverse: bool,
    vertex_offset: usize,
    remap: &[u32],
    vertices: &[[f32; 3]],
) {
    for (source_triangle, (&triangle, &keep)) in mesh.triangles().iter().zip(selected).enumerate() {
        if !keep {
            continue;
        }
        let mut triangle = triangle.map(|vertex| remap[vertex_offset + vertex as usize]);
        if reverse {
            triangle.swap(1, 2);
        }
        signed_volume.add(materialized_triangle_volume(vertices, triangle));
        triangles.push(triangle);
        triangle_provenance.push(provenance(operand, mesh, source_triangle as u32));
    }
}

fn materialized_triangle_volume(vertices: &[[f32; 3]], [a, b, c]: [u32; 3]) -> f64 {
    // Match TopologyReport's cyclic canonicalization so a harmless index
    // rotation does not perturb reported volume.
    let [a, b, c] = if a <= b && a <= c {
        [a, b, c]
    } else if b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    let pa = Vec3::from(vertices[a as usize]).as_dvec3();
    let pb = Vec3::from(vertices[b as usize]).as_dvec3();
    let pc = Vec3::from(vertices[c as usize]).as_dvec3();
    pa.dot(pb.cross(pc)) / 6.0
}

/// Cached triangle-to-triangle connectivity for indexed surfaces.
/// Intersection ticks only mask the locally cut triangles; every remaining
/// connected region can then be classified with one robust BVH query.
pub(crate) struct TriangleAdjacency {
    neighbors: Vec<[u32; 3]>,
    stitch_offsets: Option<Vec<u32>>,
    stitch_neighbors: Option<Vec<u32>>,
    connected: bool,
    complete: bool,
    /// Cluster graph of the exact classification (large meshes only).
    pub(crate) exact_clusters: Option<exact_clusters::ExactClusters>,
}

impl TriangleAdjacency {
    pub(crate) fn build(mesh: &Mesh) -> Option<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        if mesh.triangle_count() >= exact_clusters::EXACT_CLUSTER_MIN_TRIANGLES {
            let (adjacency, clusters) = rayon::join(
                || Self::build_sorted(mesh),
                || exact_clusters::ExactClusters::build(mesh),
            );
            return adjacency.map(|mut adjacency| {
                adjacency.exact_clusters = clusters;
                adjacency
            });
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if mesh.triangle_count() >= 4_096 {
            let mut adjacency = Self::build_sorted(mesh)?;
            adjacency.exact_clusters = exact_clusters::ExactClusters::build(mesh);
            return Some(adjacency);
        }
        let mut adjacency = Self::build_hash(mesh)?;
        adjacency.exact_clusters = exact_clusters::ExactClusters::build(mesh);
        Some(adjacency)
    }

    fn build_hash(mesh: &Mesh) -> Option<Self> {
        #[derive(Clone, Copy)]
        struct EdgeIncident {
            triangles: [u32; 2],
            triangle_edges: [u8; 2],
            count: u32,
        }

        u32::try_from(mesh.triangle_count()).ok()?;
        let mut incidents = u64_map_with_capacity(mesh.triangle_count().saturating_mul(3) / 2);
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            for (triangle_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                let entry = incidents
                    .entry(unordered_edge_key(from, to))
                    .or_insert(EdgeIncident {
                        triangles: [u32::MAX; 2],
                        triangle_edges: [u8::MAX; 2],
                        count: 0,
                    });
                if entry.count < 2 {
                    entry.triangles[entry.count as usize] = triangle as u32;
                    entry.triangle_edges[entry.count as usize] = triangle_edge as u8;
                }
                entry.count = entry.count.checked_add(1)?;
            }
        }

        let mut pairs = Vec::with_capacity(incidents.len());
        let mut neighbors = vec![[u32::MAX; 3]; mesh.triangle_count()];
        for incident in incidents.values() {
            if incident.count != 2 || incident.triangles[0] == incident.triangles[1] {
                continue;
            }
            let [a, b] = incident.triangles;
            let [edge_a, edge_b] = incident.triangle_edges;
            neighbors[a as usize][edge_a as usize] = b;
            neighbors[b as usize][edge_b as usize] = a;
            pairs.push((a, b));
        }

        let has_non_manifold_edges = incidents.values().any(|incident| incident.count > 2);
        let (stitch_offsets, stitch_neighbors) = if has_non_manifold_edges {
            let mut stitch_pairs = Vec::with_capacity(pairs.len());
            for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    let incident = incidents.get(&unordered_edge_key(from, to))?;
                    let first = incident.triangles[0];
                    if incident.count > 1 && first != triangle as u32 {
                        stitch_pairs.push((first, triangle as u32));
                    }
                }
            }
            let (offsets, neighbors) = adjacency_csr(mesh.triangle_count(), &stitch_pairs)?;
            (Some(offsets), Some(neighbors))
        } else {
            (None, None)
        };
        let connected = triangle_adjacency_is_connected(&neighbors);
        let complete = neighbors
            .iter()
            .all(|neighbors| !neighbors.contains(&u32::MAX));
        Some(Self {
            neighbors,
            stitch_offsets,
            stitch_neighbors,
            connected,
            complete,
            exact_clusters: None,
        })
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_sorted(mesh: &Mesh) -> Option<Self> {
        Self::build_sorted_with_edges::<false>(mesh).map(|(adjacency, _)| adjacency)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn build_with_topology_edges(
        mesh: &Mesh,
        use_vertex_rows: bool,
    ) -> Option<(Self, crate::TopologyReport)> {
        let (adjacency, clusters) = rayon::join(
            || {
                if use_vertex_rows && CompactIncidenceRows::suits(mesh) {
                    Self::build_audited_rows(mesh)
                } else {
                    Self::build_sorted_with_edges::<true>(mesh)
                }
            },
            || exact_clusters::ExactClusters::build(mesh),
        );
        let (mut adjacency, edges) = adjacency?;
        adjacency.exact_clusters = clusters;
        Some((adjacency, edges))
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_sorted_with_edges<const AUDIT: bool>(mesh: &Mesh) -> Option<(Self, crate::TopologyReport)> {
        // Keep the unordered edge key and source incidence in one sortable
        // scalar. Sorting by the incidence after the key makes equal-edge runs
        // deterministic and selects the same earliest source triangle as the
        // serial hash builder for non-manifold stitch stars.
        u32::try_from(mesh.triangle_count()).ok()?;
        let mut events = vec![0_u128; mesh.triangle_count().checked_mul(3)?];
        events
            .par_chunks_mut(3)
            .zip(mesh.triangles().par_iter().enumerate())
            .for_each(|(slots, (triangle, &[a, b, c]))| {
                for ((from, to), (triangle_edge, slot)) in [(a, b), (b, c), (c, a)]
                    .into_iter()
                    .zip(slots.iter_mut().enumerate())
                {
                    let key = unordered_edge_key(from, to);
                    let incidence = ((triangle as u64) << 2) | triangle_edge as u64;
                    let incidence = if AUDIT {
                        (incidence << 1) | u64::from(from > to)
                    } else {
                        incidence
                    };
                    *slot = (u128::from(key) << u64::BITS) | u128::from(incidence);
                }
            });
        events.par_sort_unstable();

        let incidence = |event: u128| (event as u64) >> u32::from(AUDIT);
        let mut report = crate::TopologyReport::default();
        let mut referenced = if AUDIT {
            vec![0u64; mesh.vertex_count().div_ceil(64)]
        } else {
            Vec::new()
        };
        let mut neighbors = vec![[u32::MAX; 3]; mesh.triangle_count()];
        let mut pairs = Vec::with_capacity(events.len() / 2);
        let mut has_non_manifold_edges = false;
        let mut offset = 0;
        while offset < events.len() {
            let key = events[offset] >> u64::BITS;
            let mut end = offset + 1;
            while end < events.len() && events[end] >> u64::BITS == key {
                end += 1;
            }
            if AUDIT {
                match end - offset {
                    1 => report.boundary_edges += 1,
                    2 if (events[offset] ^ events[offset + 1]) & 1 == 0 => {
                        report.orientation_conflicts += 1;
                    }
                    2 => {}
                    _ => report.non_manifold_edges += 1,
                }
                for vertex in [(key >> 32) as u32, key as u32] {
                    referenced[vertex as usize / 64] |= 1u64 << (vertex % 64);
                }
            }
            if end - offset == 2 {
                let incidence_a = incidence(events[offset]);
                let incidence_b = incidence(events[offset + 1]);
                let triangle_a = (incidence_a >> 2) as u32;
                let triangle_b = (incidence_b >> 2) as u32;
                if triangle_a != triangle_b {
                    let edge_a = incidence_a as usize & 3;
                    let edge_b = incidence_b as usize & 3;
                    neighbors[triangle_a as usize][edge_a] = triangle_b;
                    neighbors[triangle_b as usize][edge_b] = triangle_a;
                    pairs.push((triangle_a, triangle_b));
                }
            } else if end - offset > 2 {
                has_non_manifold_edges = true;
            }
            offset = end;
        }

        let (stitch_offsets, stitch_neighbors) = if has_non_manifold_edges {
            offset = 0;
            while offset < events.len() {
                let key = events[offset] >> u64::BITS;
                let mut end = offset + 1;
                while end < events.len() && events[end] >> u64::BITS == key {
                    end += 1;
                }
                if end - offset > 2 {
                    let first_triangle = (incidence(events[offset]) >> 2) as u32;
                    for &event in &events[offset + 1..end] {
                        let triangle = (incidence(event) >> 2) as u32;
                        if triangle != first_triangle {
                            pairs.push((first_triangle, triangle));
                        }
                    }
                }
                offset = end;
            }
            let (offsets, neighbors) = adjacency_csr(mesh.triangle_count(), &pairs)?;
            (Some(offsets), Some(neighbors))
        } else {
            (None, None)
        };
        let connected = triangle_adjacency_is_connected(&neighbors);
        let complete = neighbors
            .iter()
            .all(|neighbors| !neighbors.contains(&u32::MAX));
        if AUDIT {
            report.vertex_count = mesh.vertex_count();
            report.triangle_count = mesh.triangle_count();
            let used: usize = referenced.iter().map(|word| word.count_ones() as usize).sum();
            report.unreferenced_vertices = mesh.vertex_count() - used;
        }
        Some((Self {
            neighbors,
            stitch_offsets,
            stitch_neighbors,
            connected,
            complete,
            exact_clusters: None,
        }, report))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_audited_rows(mesh: &Mesh) -> Option<(Self, crate::TopologyReport)> {
        let rows = CompactIncidenceRows::build(mesh.triangles(), mesh.vertex_count());
        let mut neighbors = vec![[u32::MAX; 3]; mesh.triangle_count()];
        let mut referenced = vec![0u64; mesh.vertex_count().div_ceil(64)];
        let mut report = crate::TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..Default::default()
        };
        let face = |x: u64| (x as u32) >> 3;
        let corner = |x: u64| ((x >> 1) & 3) as usize;
        rows.for_each_edge(|low, high, uses| {
            for v in [low, high] {
                referenced[v as usize / 64] |= 1u64 << (v % 64);
            }
            match uses {
                [_] => report.boundary_edges += 1,
                &[a, b] => {
                    if (a ^ b) & 1 == 0 {
                        report.orientation_conflicts += 1;
                    }
                    let (left, right) = (face(a), face(b));
                    if left != right {
                        neighbors[left as usize][corner(a)] = right;
                        neighbors[right as usize][corner(b)] = left;
                    }
                }
                _ => report.non_manifold_edges += 1,
            }
        });
        report.unreferenced_vertices = mesh.vertex_count()
            - referenced
                .iter()
                .map(|v| v.count_ones() as usize)
                .sum::<usize>();
        let (stitch_offsets, stitch_neighbors) = if report.non_manifold_edges > 0 {
            // Stitch CSR uses manifold pairs first, then ordered non-manifold stars.
            let mut pairs = Vec::new();
            rows.for_each_edge(|_, _, uses| {
                if let &[a, b] = uses {
                    if face(a) != face(b) {
                        pairs.push((face(a), face(b)));
                    }
                }
            });
            rows.for_each_edge(|_, _, uses| {
                if uses.len() > 2 {
                    let first = face(uses[0]);
                    for &other in &uses[1..] {
                        let next = face(other);
                        if first != next {
                            pairs.push((first, next));
                        }
                    }
                }
            });
            let (offsets, other) = adjacency_csr(mesh.triangle_count(), &pairs)?;
            (Some(offsets), Some(other))
        } else {
            (None, None)
        };
        let connected = triangle_adjacency_is_connected(&neighbors);
        let complete = neighbors.iter().all(|row| !row.contains(&u32::MAX));
        Some((
            Self {
                neighbors,
                stitch_offsets,
                stitch_neighbors,
                connected,
                complete,
                exact_clusters: None,
            },
            report,
        ))
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.neighbors.len() * std::mem::size_of::<[u32; 3]>()
            + (self.stitch_offsets.as_ref().map_or(0, Vec::len)
                + self.stitch_neighbors.as_ref().map_or(0, Vec::len))
                * std::mem::size_of::<u32>()
            + self
                .exact_clusters
                .as_ref()
                .map_or(0, exact_clusters::ExactClusters::byte_size)
    }

    pub(crate) fn component_labels(&self) -> Vec<u32> {
        if self.connected {
            return vec![0; self.neighbors.len()];
        }
        let mut labels = vec![u32::MAX; self.neighbors.len()];
        let mut pending = Vec::new();
        let mut component = 0_u32;
        for start in 0..self.neighbors.len() as u32 {
            if labels[start as usize] != u32::MAX {
                continue;
            }
            labels[start as usize] = component;
            pending.push(start);
            while let Some(triangle) = pending.pop() {
                for neighbor in self.stitch_neighbors(triangle) {
                    if labels[neighbor as usize] == u32::MAX {
                        labels[neighbor as usize] = component;
                        pending.push(neighbor);
                    }
                }
            }
            component += 1;
        }
        labels
    }

    fn stitch_neighbors(&self, triangle: u32) -> impl Iterator<Item = u32> + '_ {
        let neighbors: &[u32] = match (&self.stitch_offsets, &self.stitch_neighbors) {
            (Some(offsets), Some(neighbors)) => adjacency_slice(offsets, neighbors, triangle),
            _ => &self.neighbors[triangle as usize],
        };
        neighbors
            .iter()
            .copied()
            .filter(|&neighbor| neighbor != u32::MAX)
    }

}

#[cfg(not(target_arch = "wasm32"))]
struct CompactIncidenceRows {
    ends: Vec<u32>,
    records: Vec<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
impl CompactIncidenceRows {
    /// Unordered face or vertex IDs can turn the row scatter into random writes.
    /// Sample consecutive faces throughout the mesh to estimate cursor locality.
    fn suits(mesh: &Mesh) -> bool {
        const SAMPLES: usize = 64;
        const LOCAL_VERTICES: u32 = 4096; // A 16 KiB span of u32 write cursors.
        let faces = mesh.triangles();
        if !(1_000_000..=(1_usize << 29)).contains(&faces.len())
            || mesh.vertex_count() > faces.len()
        {
            return false;
        }
        let stride = (faces.len() - 1) / SAMPLES;
        let mut local = 0;
        for pair in faces.windows(2).step_by(stride).take(SAMPLES) {
            let [a, b, c] = pair[0];
            let [d, e, f] = pair[1];
            let low = a.min(b).min(c).min(d).min(e).min(f);
            let high = a.max(b).max(c).max(d).max(e).max(f);
            local += usize::from(high - low <= LOCAL_VERTICES);
        }
        local >= 3 * SAMPLES / 4
    }

    fn build(triangles: &[[u32; 3]], vertex_count: usize) -> Self {
        let mut ends = vec![0u32; vertex_count + 1];
        for &[a, b, c] in triangles {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                ends[from.min(to) as usize + 1] += 1;
            }
        }
        for i in 0..vertex_count {
            ends[i + 1] += ends[i];
        }
        let mut records = vec![0u64; triangles.len() * 3];
        for (face, &[a, b, c]) in triangles.iter().enumerate() {
            for (corner, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                let low = from.min(to);
                let high = from.max(to);
                // The dispatch admits at most 2^29 faces. Three low bits encode the corner and direction.
                let incidence = (face as u32) << 3 | (corner as u32) << 1 | u32::from(from > to);
                let cursor = &mut ends[low as usize];
                records[*cursor as usize] = (u64::from(high) << 32) | u64::from(incidence);
                *cursor += 1;
            }
        }
        ends.copy_within(..vertex_count, 1);
        ends[0] = 0;
        const BLOCK: usize = 2048;
        let mut blocks = Vec::with_capacity(vertex_count.div_ceil(BLOCK));
        let mut tail = records.as_mut_slice();
        for low in (0..vertex_count).step_by(BLOCK) {
            let high = (low + BLOCK).min(vertex_count);
            let limits = &ends[low..=high];
            let (rows, rest) = tail.split_at_mut((limits[high - low] - limits[0]) as usize);
            blocks.push((limits, rows));
            tail = rest;
        }
        blocks.into_par_iter().for_each(|(limits, rows)| {
            let origin = limits[0];
            for s in limits.windows(2) {
                let row = &mut rows[(s[0] - origin) as usize..(s[1] - origin) as usize];
                if row.len() > 8192 {
                    row.par_sort_unstable();
                } else {
                    row.sort_unstable();
                }
            }
        });
        Self { ends, records }
    }

    fn for_each_edge(&self, mut visit: impl FnMut(u32, u32, &[u64])) {
        for (low, bounds) in self.ends.windows(2).enumerate() {
            let mut row = &self.records[bounds[0] as usize..bounds[1] as usize];
            while let Some(&first) = row.first() {
                let high = first >> 32;
                let mut n = 1;
                while n < row.len() && row[n] >> 32 == high {
                    n += 1;
                }
                visit(low as u32, high as u32, &row[..n]);
                row = &row[n..];
            }
        }
    }
}

fn triangle_adjacency_is_connected(neighbors: &[[u32; 3]]) -> bool {
    if neighbors.is_empty() {
        return true;
    }
    let mut visited = vec![false; neighbors.len()];
    let mut stack = vec![0_u32];
    visited[0] = true;
    let mut visited_count = 0;
    while let Some(triangle) = stack.pop() {
        visited_count += 1;
        for &neighbor in neighbors[triangle as usize]
            .iter()
            .filter(|&&neighbor| neighbor != u32::MAX)
        {
            if !visited[neighbor as usize] {
                visited[neighbor as usize] = true;
                stack.push(neighbor);
            }
        }
    }
    visited_count == neighbors.len()
}

fn adjacency_csr(triangle_count: usize, pairs: &[(u32, u32)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut degrees = vec![0_u32; triangle_count];
    for &(a, b) in pairs {
        degrees[a as usize] = degrees[a as usize].checked_add(1)?;
        degrees[b as usize] = degrees[b as usize].checked_add(1)?;
    }
    let mut offsets = Vec::with_capacity(triangle_count + 1);
    offsets.push(0_u32);
    for degree in degrees {
        offsets.push(offsets.last().copied()?.checked_add(degree)?);
    }
    let mut cursors = offsets[..triangle_count].to_vec();
    let mut neighbors = vec![0_u32; *offsets.last()? as usize];
    for &(a, b) in pairs {
        neighbors[cursors[a as usize] as usize] = b;
        cursors[a as usize] += 1;
        neighbors[cursors[b as usize] as usize] = a;
        cursors[b as usize] += 1;
    }
    Some((offsets, neighbors))
}

fn adjacency_slice<'a>(offsets: &[u32], neighbors: &'a [u32], triangle: u32) -> &'a [u32] {
    let start = offsets[triangle as usize] as usize;
    let end = offsets[triangle as usize + 1] as usize;
    &neighbors[start..end]
}

#[derive(Clone, Copy)]
pub(crate) struct SurfaceOptimization<'a> {
    pub prepare_gpu_selection: bool,
    pub adjacency_a: Option<&'a TriangleAdjacency>,
    pub adjacency_b: Option<&'a TriangleAdjacency>,
    /// The shared handles of `adjacency_a` and `adjacency_b`, when known.
    pub shared_adjacency_a: Option<&'a std::sync::Arc<TriangleAdjacency>>,
    pub shared_adjacency_b: Option<&'a std::sync::Arc<TriangleAdjacency>>,
    /// The engine's exact selection reuse slot (moving cutter, fixed body).
    pub exact_reuse: Option<&'a ExactReuseSlot>,
    /// Whether the corresponding source winding points into its volume in
    /// world space. Valid only for the closed, consistently oriented fast path.
    pub reverse_a: bool,
    pub reverse_b: bool,
    pub closed_a: bool,
    pub closed_b: bool,
}

impl SurfaceOptimization<'_> {
    #[cfg(test)]
    pub(crate) const fn reference() -> Self {
        Self {
            prepare_gpu_selection: false,
            adjacency_a: None,
            adjacency_b: None,
            shared_adjacency_a: None,
            shared_adjacency_b: None,
            exact_reuse: None,
            reverse_a: false,
            reverse_b: false,
            closed_a: false,
            closed_b: false,
        }
    }
}

/// An open EvenOdd source does not enclose a volume whose boundary can own a
/// cutter wall. Difference therefore trims A against B without inventing B
/// facets. Callers that intentionally model an open half-space can opt into
/// that volume interpretation with [`FillRule::OrientedSheet`].
fn trims_open_even_odd_difference(
    operation: BooleanOperation,
    fill_rule_a: FillRule,
    optimization: SurfaceOptimization<'_>,
) -> bool {
    operation == BooleanOperation::Difference
        && fill_rule_a == FillRule::EvenOdd
        && !optimization.closed_a
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn boolean(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    operation: BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    optimization: SurfaceOptimization<'_>,
) -> Result<SurfaceOutput> {
    let mut candidate_pairs = overlapping_triangle_pairs(a, b, bvh_a, bvh_b);
    candidate_pairs.sort_unstable();
    exact_surface_boolean(
        a,
        b,
        bvh_a,
        bvh_b,
        operation,
        fill_rule_a,
        fill_rule_b,
        &candidate_pairs,
        optimization,
    )
}

#[allow(clippy::too_many_arguments)]
fn exact_surface_plan_for(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    operation: BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    contact_pairs: &[(u32, u32)],
    optimization: SurfaceOptimization<'_>,
) -> Result<SurfacePreviewPlan> {
    exact_surface::exact_surface_plan(&exact_surface::ExactSurfaceRequest {
        a,
        b,
        bvh_a,
        bvh_b,
        operation,
        fill_rule_a,
        fill_rule_b,
        contact_pairs,
        closed_a: optimization.closed_a,
        closed_b: optimization.closed_b,
        reverse_a: optimization.reverse_a,
        reverse_b_source: optimization.reverse_b,
        trim_open_difference: trims_open_even_odd_difference(operation, fill_rule_a, optimization),
        prepare_gpu_selection: optimization.prepare_gpu_selection,
        adjacency_a: optimization.adjacency_a,
        adjacency_b: optimization.adjacency_b,
        shared_adjacency: [optimization.shared_adjacency_a, optimization.shared_adjacency_b],
        reuse: optimization.exact_reuse,
    })
}

/// The exact Surface Boolean (`exact_surface.rs`) of `a` and `b`,
/// materialised, from sorted candidate triangle pairs.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_surface_boolean(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    operation: BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    contact_pairs: &[(u32, u32)],
    optimization: SurfaceOptimization<'_>,
) -> Result<SurfaceOutput> {
    let plan = exact_surface_plan_for(
        a,
        b,
        bvh_a,
        bvh_b,
        operation,
        fill_rule_a,
        fill_rule_b,
        contact_pairs,
        optimization,
    )?;
    materialize_preview_plan(a, b, &plan)
}

/// The exact local Surface patch, leaving untouched source facets as compact
/// selection masks for GPU assembly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_surface_preview(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    operation: BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    contact_pairs: &[(u32, u32)],
    optimization: SurfaceOptimization<'_>,
) -> Result<SurfacePreviewPlan> {
    exact_surface_plan_for(
        a,
        b,
        bvh_a,
        bvh_b,
        operation,
        fill_rule_a,
        fill_rule_b,
        contact_pairs,
        optimization,
    )
}




#[cfg(not(target_arch = "wasm32"))]
fn atomic_component_root(parents: &[AtomicU32], mut triangle: u32) -> u32 {
    loop {
        let parent = parents[triangle as usize].load(Ordering::Relaxed);
        if parent == triangle {
            return triangle;
        }
        let grandparent = parents[parent as usize].load(Ordering::Relaxed);
        if grandparent != parent {
            let _ = parents[triangle as usize].compare_exchange_weak(
                parent,
                grandparent,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        triangle = parent;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn union_triangle_components(parents: &[AtomicU32], a: u32, b: u32) {
    loop {
        let root_a = atomic_component_root(parents, a);
        let root_b = atomic_component_root(parents, b);
        if root_a == root_b {
            return;
        }
        let (minimum, maximum) = if root_a < root_b {
            (root_a, root_b)
        } else {
            (root_b, root_a)
        };
        if parents[maximum as usize]
            .compare_exchange(maximum, minimum, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
    }
}

fn keep_for_operand(
    operand: BooleanOperand,
    operation: BooleanOperation,
    inside_other: bool,
) -> bool {
    match (operand, operation) {
        (BooleanOperand::A, BooleanOperation::Union | BooleanOperation::Difference)
        | (BooleanOperand::B, BooleanOperation::Union) => !inside_other,
        (BooleanOperand::A, BooleanOperation::Intersection)
        | (BooleanOperand::B, BooleanOperation::Difference | BooleanOperation::Intersection) => {
            inside_other
        }
    }
}

fn dmat3_from_mat3(matrix: glam::Mat3) -> glam::DMat3 {
    glam::DMat3::from_cols(
        DVec3::from_array(matrix.x_axis.to_array().map(f64::from)),
        DVec3::from_array(matrix.y_axis.to_array().map(f64::from)),
        DVec3::from_array(matrix.z_axis.to_array().map(f64::from)),
    )
}

/// Candidate pairs of an earlier call, gathered with a wider slack, so a
/// cutter that only translates relative to the body (the moving-cutter
/// case) can filter them instead of traversing both BVHs again
/// (`EXACT_BOOLEAN_DESIGN.md`, Section 12).
pub(crate) struct CandidateEnvelope {
    fingerprints: (crate::MeshFingerprint, crate::MeshFingerprint),
    translation: Vec3,
    /// Total slack of the wide traversal (the call's own slack plus the
    /// envelope radius). Zero for a marker that holds no pairs.
    slack: f32,
    pairs: Vec<(u32, u32)>,
    /// Candidate pairs of the last call of this pair of meshes (its own
    /// slack, no radius): the measure of the wide traversal's budget.
    plain: usize,
    /// Wide traversals refused in a row, and the calls that take the plain
    /// traversal before the next attempt.
    refused: u32,
    skip: u32,
}

impl CandidateEnvelope {
    /// `(pairs of the last call, pairs the envelope holds)`.
    pub(crate) fn pair_counts(&self) -> (usize, usize) {
        (self.plain, self.pairs.len())
    }
}

/// Radius of a candidate envelope as a fraction of the operands' extent.
pub(crate) const CANDIDATE_ENVELOPE_RADIUS_FRACTION: f32 = 0.002;

/// Radius of a candidate envelope for operand bounds given in one frame:
/// 1/500 of the scene, where the scene is the union of both bounds but never
/// more than both extents side by side (operands far apart do not widen it).
/// Purely relative: scaling every coordinate scales the radius, so the
/// envelope holds the same pairs at every model scale. There is no absolute
/// floor; a floor of one unit made the envelope of a model authored in
/// millimetres (extent 0.001) hold nearly every pair of triangles
/// (`EXACT_BOOLEAN_DESIGN.md`, Section 23).
pub(crate) fn candidate_envelope_radius(bounds_a: Bounds, bounds_b: Bounds) -> f32 {
    let scene = bounds_a.union(bounds_b).extent().max_element();
    let own = bounds_a.extent().max_element() + bounds_b.extent().max_element();
    scene.min(own) * CANDIDATE_ENVELOPE_RADIUS_FRACTION
}

/// The most pairs a candidate envelope may hold: eight times the pairs of a
/// plain call, with a floor of a quarter pair per input triangle. A wide
/// traversal stops when it passes the budget and the call takes the plain
/// traversal, so no input makes the envelope allocate memory in proportion
/// to |A| x |B| (at unit scale an envelope holds 1.2 to 3.7 times the plain
/// pairs).
pub(crate) fn candidate_envelope_pair_budget(plain_pairs: usize, triangles: usize) -> usize {
    plain_pairs.saturating_mul(8).max(triangles / 4).max(4_096)
}

/// Counts the pairs of one budgeted traversal across its workers.
struct PairBudget {
    limit: usize,
    used: std::sync::atomic::AtomicUsize,
}

impl PairBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            used: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Books `pairs` more; `false` once the traversal is over its budget.
    fn charge(&self, pairs: usize) -> bool {
        self.used
            .fetch_add(pairs, std::sync::atomic::Ordering::Relaxed)
            .saturating_add(pairs)
            <= self.limit
    }
}

/// Operand sizes from which the exact path keeps a candidate envelope and
/// traverses in parallel (its pairs are sorted, so the traversal order does
/// not matter).
const CANDIDATE_ENVELOPE_MIN_TRIANGLES: usize = 16_384;

/// The outcome of one wide traversal.
pub(crate) enum Gathered {
    Envelope(CandidateEnvelope),
    /// The call's own rounding slack swallows the radius (operands far from
    /// their origin): an envelope could never be reused.
    Useless,
    /// The traversal passed its pair budget and stopped.
    OverBudget(usize),
}

impl CandidateEnvelope {
    /// The wide traversal at the pose of `a` and `b` (relative translation
    /// `translation`): every pair whose bounds overlap with the pose's slack
    /// widened by the envelope radius, within the pair budget of a pose
    /// whose plain traversal found `plain` pairs.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        bvh_a: &Bvh,
        bvh_b: &Bvh,
        b_from_a: CandidateTransform,
        translation: Vec3,
        fingerprints: (crate::MeshFingerprint, crate::MeshFingerprint),
        plain: usize,
        refused: u32,
    ) -> Gathered {
        // A radius of 1/500 of the scene, as the GPU lanes' envelope.
        // B's bounds are in A's frame up to this translation.
        let bounds_b = b.mesh.bounds();
        let radius = candidate_envelope_radius(
            a.mesh.bounds(),
            Bounds::new(bounds_b.min + translation, bounds_b.max + translation),
        );
        // An envelope covers a pose that moved by `d` only while
        // `d + slack <= radius`: a radius the slack swallows is of no use.
        if !(radius.is_finite() && radius >= 4.0 * b_from_a.slack) {
            return Gathered::Useless;
        }
        let wide = CandidateTransform {
            kind: b_from_a.kind,
            slack: b_from_a.slack + radius,
            local_extent: b_from_a.local_extent,
        };
        let triangles = a.mesh.triangle_count() + b.mesh.triangle_count();
        let budget = PairBudget::new(candidate_envelope_pair_budget(plain, triangles));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let gathered =
            overlapping_triangle_pairs_parallel_within(a, b, wide, bvh_a, bvh_b, Some(&budget));
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let gathered = {
            let mut pairs = Vec::new();
            append_overlapping_triangle_pairs(
                &mut pairs,
                a.mesh,
                b.mesh,
                wide,
                bvh_a,
                bvh_b,
                (0, 0),
                Some(&budget),
            )
            .then_some(pairs)
        };
        let Some(mut pairs) = gathered else {
            return Gathered::OverBudget(budget.limit);
        };
        pairs.sort_unstable();
        Gathered::Envelope(Self {
            fingerprints,
            translation,
            slack: wide.slack,
            pairs,
            plain,
            refused,
            skip: 0,
        })
    }

    /// Whether the envelope holds every candidate pair of the pose with
    /// relative translation `translation` and slack `slack` (the coverage
    /// test documented on [`overlapping_triangle_pairs_reusing`]).
    fn covers(
        &self,
        fingerprints: (crate::MeshFingerprint, crate::MeshFingerprint),
        translation: Vec3,
        slack: f32,
    ) -> bool {
        let reach = (translation - self.translation).abs().max_element() + 2.0 * slack;
        self.fingerprints == fingerprints && reach.is_finite() && reach <= self.slack
    }
}

/// Building the next envelope before the current one runs out (native: the
/// engine does it on its pool, beside the calls that still filter the
/// current envelope, so no call pays the wide traversal).
#[cfg(not(target_arch = "wasm32"))]
impl CandidateEnvelope {
    /// Whether the envelope covers the pose of `a` and `b`.
    pub(crate) fn covers_pose(&self, a: MeshInstance<'_>, b: MeshInstance<'_>) -> bool {
        let b_from_a = relative_candidate_transform(a, b);
        let CandidateKind::Translation(translation) = b_from_a.kind else {
            return false;
        };
        self.covers(
            (a.mesh.fingerprint(), b.mesh.fingerprint()),
            translation,
            b_from_a.slack,
        )
    }

    /// Once the cutter has used more than half of the envelope's reach: its
    /// world transform moved half a reach further along the drift since the
    /// envelope was gathered. An envelope gathered there covers the current
    /// pose and three times as far ahead as behind. `None` before that, for
    /// a cutter that has not moved, or when the envelope does not cover the
    /// pose.
    pub(crate) fn pose_ahead(&self, a: MeshInstance<'_>, b: MeshInstance<'_>) -> Option<glam::Mat4> {
        let b_from_a = relative_candidate_transform(a, b);
        let CandidateKind::Translation(translation) = b_from_a.kind else {
            return None;
        };
        let drift = translation - self.translation;
        let distance = drift.abs().max_element();
        let reach = distance + 2.0 * b_from_a.slack;
        if !(distance > 0.0 && reach.is_finite() && reach > 0.5 * self.slack && reach <= self.slack) {
            return None;
        }
        // The relative translation lives in A's local frame.
        let ahead = a
            .transform
            .transform_vector3(drift * (0.5 * self.slack / distance));
        let pose = glam::Mat4::from_translation(ahead) * b.transform;
        pose.is_finite().then_some(pose)
    }

    /// The envelope [`overlapping_triangle_pairs_reusing`] would gather at
    /// the pose of `a` and `b`, with the pair budget of this envelope's last
    /// call; `None` where it would keep no envelope.
    pub(crate) fn gather_at(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        bvh_a: &Bvh,
        bvh_b: &Bvh,
    ) -> Option<Self> {
        if !candidate_envelope_applies(a, b) {
            return None;
        }
        let b_from_a = relative_candidate_transform(a, b);
        let CandidateKind::Translation(translation) = b_from_a.kind else {
            return None;
        };
        match Self::gather(
            a,
            b,
            bvh_a,
            bvh_b,
            b_from_a,
            translation,
            (a.mesh.fingerprint(), b.mesh.fingerprint()),
            self.plain,
            0,
        ) {
            Gathered::Envelope(envelope) => Some(envelope),
            Gathered::Useless | Gathered::OverBudget(_) => None,
        }
    }

    /// What [`Self::gather_at`] needs of this envelope, without its pairs.
    pub(crate) fn budget_seed(&self) -> Self {
        Self {
            fingerprints: self.fingerprints,
            translation: self.translation,
            slack: 0.0,
            pairs: Vec::new(),
            plain: self.plain,
            refused: 0,
            skip: 0,
        }
    }
}

#[cfg(all(feature = "screen", not(target_arch = "wasm32")))]
fn candidate_envelope_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !crate::screen_env::var("CRATER_EXACT_CANDIDATE_ENVELOPE")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "disabled"))
    })
}

#[cfg(not(all(feature = "screen", not(target_arch = "wasm32"))))]
const fn candidate_envelope_enabled() -> bool {
    true
}

/// Whether [`overlapping_triangle_pairs_reusing`] keeps a candidate envelope
/// for this pair: a cutter that differs from the body by a translation, and
/// operands large enough for the parallel traversal. Read by the native GPU
/// lanes' choice of candidate source.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn candidate_envelope_applies(a: MeshInstance<'_>, b: MeshInstance<'_>) -> bool {
    if !candidate_envelope_enabled()
        || a.mesh.triangle_count() + b.mesh.triangle_count() < CANDIDATE_ENVELOPE_MIN_TRIANGLES
    {
        return false;
    }
    let transform = relative_candidate_transform(a, b);
    matches!(transform.kind, CandidateKind::Translation(_))
        && !candidate_traversal_in_world_space(transform)
}

/// Sorts candidate pairs (in parallel when there are many; the pairs are
/// distinct, so the order is the serial sort's).
fn sort_candidate_pairs(pairs: &mut [(u32, u32)]) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if pairs.len() >= 1 << 16 {
        pairs.par_sort_unstable();
        return;
    }
    pairs.sort_unstable();
}

/// Candidate pairs of `a` and `b`, sorted (the CPU broad phase without an
/// envelope).
#[cfg(test)]
pub(crate) fn overlapping_triangle_pairs(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
) -> Vec<(u32, u32)> {
    overlapping_triangle_pairs_reusing(a, b, bvh_a, bvh_b, None).0
}

/// The sorted candidate pairs of `overlapping_triangle_pairs`, for the exact
/// surface Boolean only, reusing `previous` when it still covers this pose.
///
/// The envelope holds every pair whose triangle bounds overlap with the
/// slack widened by a radius, at the translation it was built for. A pose
/// whose relative translation moved by `d` (max norm), with its own slack
/// `s`, satisfies `d + 2 s <= envelope slack`: every pair its own
/// traversal would test positive is in the envelope (the extra `s` covers
/// f32 rounding of the translated bounds by a wide margin). The envelope is
/// filtered with the traversal's own leaf test and stays sorted. The result
/// may contain a pair the traversal's node bounds would have culled, but
/// never misses one it emits, and the exact plan depends only on the pairs
/// that touch (every touching pair passes both tests, Section 5), so the
/// plan is unchanged. Rotating or scaling cutters take the plain traversal.
///
/// The radius is relative to the operands' extent
/// ([`candidate_envelope_radius`]) and the wide traversal has a pair budget
/// ([`candidate_envelope_pair_budget`]). A wide traversal that passes its
/// budget, an envelope far larger than the pairs it filters to, and a radius
/// the call's own rounding slack swallows (operands far from their origin)
/// all leave the call on the plain traversal; after a refusal the next
/// attempts are spaced out (1, 3, 7, ... calls, at most 1,023).
pub(crate) fn overlapping_triangle_pairs_reusing(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    previous: Option<CandidateEnvelope>,
) -> (Vec<(u32, u32)>, Option<CandidateEnvelope>) {
    let b_from_a = relative_candidate_transform(a, b);
    if candidate_traversal_in_world_space(b_from_a) {
        // Far from the origin an envelope is of no use (its radius is below
        // the A-local slack), and the world-space traversal needs no slack.
        let mut pairs = overlapping_triangle_pairs_world(a, b, bvh_a, bvh_b);
        sort_candidate_pairs(&mut pairs);
        return (pairs, None);
    }
    let large = a.mesh.triangle_count() + b.mesh.triangle_count() >= CANDIDATE_ENVELOPE_MIN_TRIANGLES;
    let traverse = |transform: CandidateTransform| {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if large {
            return overlapping_triangle_pairs_parallel(a, b, transform, bvh_a, bvh_b);
        }
        overlapping_triangle_pairs_with(a, b, transform, bvh_a, bvh_b)
    };
    let CandidateKind::Translation(translation) = b_from_a.kind else {
        let mut pairs = traverse(b_from_a);
        pairs.sort_unstable();
        return (pairs, None);
    };
    if !candidate_envelope_enabled() || !large {
        let mut pairs = overlapping_triangle_pairs_with(a, b, b_from_a, bvh_a, bvh_b);
        pairs.sort_unstable();
        return (pairs, None);
    }
    let fingerprints = (a.mesh.fingerprint(), b.mesh.fingerprint());
    let started = surface_trace_enabled().then(Instant::now);
    let covered =
        |envelope: &CandidateEnvelope| envelope.covers(fingerprints, translation, b_from_a.slack);
    let previous = match previous {
        Some(envelope) if envelope.fingerprints == fingerprints => envelope,
        _ => {
            // The first call of a body and cutter pair traverses as usual
            // and only records the pair; the wide traversal starts with the
            // second call, so a single Boolean pays nothing extra.
            let mut pairs = traverse(b_from_a);
            pairs.sort_unstable();
            let marker = CandidateEnvelope {
                fingerprints,
                translation,
                slack: 0.0,
                pairs: Vec::new(),
                plain: pairs.len(),
                refused: 0,
                skip: 0,
            };
            return (pairs, Some(marker));
        }
    };
    let triangles = a.mesh.triangle_count() + b.mesh.triangle_count();
    // The plain traversal of a call that keeps no envelope; `refused` and
    // `skip` space out the next wide attempt.
    let plain = |refused: u32, skip: u32| {
        let mut pairs = traverse(b_from_a);
        pairs.sort_unstable();
        let marker = CandidateEnvelope {
            fingerprints,
            translation,
            slack: 0.0,
            pairs: Vec::new(),
            plain: pairs.len(),
            refused,
            skip,
        };
        (pairs, Some(marker))
    };
    let refuse = |refused: u32| {
        let refused = refused.saturating_add(1);
        (refused, (1_u32 << refused.min(10)) - 1)
    };
    let (previous_plain, previous_refused, previous_skip) =
        (previous.plain, previous.refused, previous.skip);
    let (mut envelope, rebuilt) = match Some(previous).filter(covered) {
        Some(envelope) => (envelope, false),
        None => {
            if previous_skip > 0 {
                return plain(previous_refused, previous_skip - 1);
            }
            match CandidateEnvelope::gather(
                a,
                b,
                bvh_a,
                bvh_b,
                b_from_a,
                translation,
                fingerprints,
                previous_plain,
                previous_refused,
            ) {
                Gathered::Envelope(envelope) => (envelope, true),
                Gathered::Useless => return plain(previous_refused, 0),
                Gathered::OverBudget(limit) => {
                    if let Some(started) = started {
                        eprintln!(
                            "Surface trace: exact candidate envelope refused (over {limit} pairs) {:.3} ms",
                            started.elapsed().as_secs_f64() * 1_000.0,
                        );
                    }
                    let (refused, skip) = refuse(previous_refused);
                    return plain(refused, skip);
                }
            }
        }
    };
    let test = |&(triangle_a, triangle_b): &(u32, u32)| {
        b_from_a
            .triangle_bounds(b.mesh, triangle_b)
            .overlaps(triangle_bounds(a.mesh.triangle_vertices(triangle_a)))
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let pairs: Vec<(u32, u32)> = envelope
        .pairs
        .par_iter()
        .with_min_len(2_048)
        .filter(|pair| test(pair))
        .copied()
        .collect();
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let pairs: Vec<(u32, u32)> = envelope.pairs.iter().filter(|pair| test(pair)).copied().collect();
    envelope.plain = pairs.len();
    if rebuilt {
        // Within the budget of the previous call, but far more than this
        // pose needs: filtering it would cost more than traversing.
        if envelope.pairs.len() > candidate_envelope_pair_budget(pairs.len(), triangles) {
            if let Some(started) = started {
                eprintln!(
                    "Surface trace: exact candidate envelope refused (pairs={} envelope={}) {:.3} ms",
                    pairs.len(),
                    envelope.pairs.len(),
                    started.elapsed().as_secs_f64() * 1_000.0,
                );
            }
            let (refused, skip) = refuse(envelope.refused);
            let marker = CandidateEnvelope {
                fingerprints,
                translation,
                slack: 0.0,
                pairs: Vec::new(),
                plain: pairs.len(),
                refused,
                skip,
            };
            return (pairs, Some(marker));
        }
        envelope.refused = 0;
    }
    if let Some(started) = started {
        eprintln!(
            "Surface trace: exact candidate envelope {} pairs={} envelope={} {:.3} ms",
            if rebuilt { "rebuilt" } else { "reused" },
            pairs.len(),
            envelope.pairs.len(),
            started.elapsed().as_secs_f64() * 1_000.0,
        );
    }
    (pairs, Some(envelope))
}

fn overlapping_triangle_pairs_with(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    b_from_a: CandidateTransform,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
) -> Vec<(u32, u32)> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if a.mesh.triangle_count() + b.mesh.triangle_count() >= PARALLEL_CANDIDATE_THRESHOLD {
        return overlapping_triangle_pairs_parallel(a, b, b_from_a, bvh_a, bvh_b);
    }

    let mut pairs = Vec::new();
    append_overlapping_triangle_pairs(
        &mut pairs,
        a.mesh,
        b.mesh,
        b_from_a,
        bvh_a,
        bvh_b,
        (0, 0),
        None,
    );
    pairs
}

/// Whether the candidate traversal runs in world space
/// ([`overlapping_triangle_pairs_world`]): the operands sit so far from their
/// origin (by their transforms or by their own coordinates), relative to
/// their size, that the A-local traversal's rounding slack (proportional to
/// the coordinates' magnitude) passes 1/4096 of the operands' extent. That slack is a sound but wide bound: at an offset of
/// 1e5 for a unit model it was about 1.5 units, wider than the model, so
/// every pair of triangles was a candidate (Section 26 of
/// `EXACT_BOOLEAN_DESIGN.md`).
fn candidate_traversal_in_world_space(transform: CandidateTransform) -> bool {
    !(f64::from(transform.slack) <= transform.local_extent * 2.0_f64.powi(-12))
}

/// Exact world-space bounds of `instance`'s triangles: from the world f32
/// positions the exact plan takes as its input (`transform_point3`, the
/// same values as `exact_surface::world_vertex`), with no slack. Returns the
/// world positions and the bounds of every BVH node (the union of its
/// triangles' bounds, so no node box needs a rounding allowance).
fn world_candidate_bounds(instance: MeshInstance<'_>, bvh: &Bvh) -> (Vec<[f32; 3]>, Vec<Bounds>) {
    let transform = instance.transform;
    let local = instance.mesh.vertices();
    let world_vertex = |vertex: &[f32; 3]| transform.transform_point3(Vec3::from(*vertex)).to_array();
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let world: Vec<[f32; 3]> = local.par_iter().with_min_len(4_096).map(world_vertex).collect();
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let world: Vec<[f32; 3]> = local.iter().map(world_vertex).collect();
    let mut nodes = vec![Bounds::empty(); bvh.nodes.len()];
    if bvh.nodes.is_empty() {
        return (world, nodes);
    }
    // Post-order without relying on the node layout: children first.
    let mut stack = vec![(0_u32, false)];
    while let Some((index, children_done)) = stack.pop() {
        let node = bvh.nodes[index as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let mut bounds = Bounds::empty();
            for &triangle in &bvh.triangle_order[first..first + node.count() as usize] {
                for vertex in instance.mesh.triangles()[triangle as usize] {
                    bounds.include_point(Vec3::from(world[vertex as usize]));
                }
            }
            nodes[index as usize] = bounds;
        } else if children_done {
            nodes[index as usize] =
                nodes[node.left_or_first as usize].union(nodes[node.right_or_count as usize]);
        } else {
            stack.push((index, true));
            stack.push((node.left_or_first, false));
            stack.push((node.right_or_count, false));
        }
    }
    (world, nodes)
}

/// Closed overlap of two world boxes (exact on f32 values).
#[inline]
fn world_bounds_overlap(left: Bounds, right: Bounds) -> bool {
    left.min.cmple(right.max).all() && right.min.cmple(left.max).all()
}

/// Candidate pairs of operands far from their origin: every pair whose exact
/// world-space triangle bounds (closed boxes of the world f32 positions)
/// overlap. A pair that touches exactly shares a point, so its boxes overlap;
/// no slack is involved anywhere, so the pairs do not grow with the
/// operands' distance from the origin. Unsorted.
fn overlapping_triangle_pairs_world(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
) -> Vec<(u32, u32)> {
    if bvh_a.nodes.is_empty() || bvh_b.nodes.is_empty() {
        return Vec::new();
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let ((world_a, nodes_a), (world_b, nodes_b)) = rayon::join(
        || world_candidate_bounds(a, bvh_a),
        || world_candidate_bounds(b, bvh_b),
    );
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let ((world_a, nodes_a), (world_b, nodes_b)) =
        (world_candidate_bounds(a, bvh_a), world_candidate_bounds(b, bvh_b));
    let triangle_box = |mesh: &Mesh, world: &[[f32; 3]], triangle: u32| {
        let mut bounds = Bounds::empty();
        for vertex in mesh.triangles()[triangle as usize] {
            bounds.include_point(Vec3::from(world[vertex as usize]));
        }
        bounds
    };
    let traverse = |pairs: &mut Vec<(u32, u32)>, root: (u32, u32)| {
        let mut stack = vec![root];
        let mut boxes_b = [Bounds::empty(); LEAF_SIZE];
        while let Some((index_a, index_b)) = stack.pop() {
            let (box_a, box_b) = (nodes_a[index_a as usize], nodes_b[index_b as usize]);
            if !world_bounds_overlap(box_a, box_b) {
                continue;
            }
            let (node_a, node_b) = (bvh_a.nodes[index_a as usize], bvh_b.nodes[index_b as usize]);
            match (node_a.is_leaf(), node_b.is_leaf()) {
                (true, true) => {
                    let first_a = node_a.left_or_first as usize;
                    let first_b = node_b.left_or_first as usize;
                    let triangles_a = &bvh_a.triangle_order[first_a..first_a + node_a.count() as usize];
                    let triangles_b = &bvh_b.triangle_order[first_b..first_b + node_b.count() as usize];
                    for (slot, &triangle_b) in boxes_b.iter_mut().zip(triangles_b) {
                        *slot = triangle_box(b.mesh, &world_b, triangle_b);
                    }
                    for &triangle_a in triangles_a {
                        let bounds_a = triangle_box(a.mesh, &world_a, triangle_a);
                        if !world_bounds_overlap(bounds_a, box_b) {
                            continue;
                        }
                        for (&triangle_b, &bounds_b) in triangles_b.iter().zip(&boxes_b) {
                            if world_bounds_overlap(bounds_a, bounds_b) {
                                pairs.push((triangle_a, triangle_b));
                            }
                        }
                    }
                }
                (true, false) => {
                    stack.push((index_a, node_b.left_or_first));
                    stack.push((index_a, node_b.right_or_count));
                }
                (false, true) => {
                    stack.push((node_a.left_or_first, index_b));
                    stack.push((node_a.right_or_count, index_b));
                }
                (false, false) => {
                    if bounds_volume(box_a) >= bounds_volume(box_b) {
                        stack.push((node_a.left_or_first, index_b));
                        stack.push((node_a.right_or_count, index_b));
                    } else {
                        stack.push((index_a, node_b.left_or_first));
                        stack.push((index_a, node_b.right_or_count));
                    }
                }
            }
        }
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if a.mesh.triangle_count() + b.mesh.triangle_count() >= CANDIDATE_ENVELOPE_MIN_TRIANGLES {
        // Disjoint subtree pairs of a breadth-first seed, one task each.
        let target_roots = rayon::current_num_threads().saturating_mul(4).max(1);
        let mut frontier = vec![(0_u32, 0_u32)];
        let mut leaves = Vec::new();
        while !frontier.is_empty() && frontier.len() < target_roots {
            let mut next = Vec::with_capacity(frontier.len() * 2);
            for (index_a, index_b) in frontier {
                let (box_a, box_b) = (nodes_a[index_a as usize], nodes_b[index_b as usize]);
                if !world_bounds_overlap(box_a, box_b) {
                    continue;
                }
                let (node_a, node_b) =
                    (bvh_a.nodes[index_a as usize], bvh_b.nodes[index_b as usize]);
                match (node_a.is_leaf(), node_b.is_leaf()) {
                    (true, true) => leaves.push((index_a, index_b)),
                    (false, true) => {
                        next.push((node_a.left_or_first, index_b));
                        next.push((node_a.right_or_count, index_b));
                    }
                    (true, false) => {
                        next.push((index_a, node_b.left_or_first));
                        next.push((index_a, node_b.right_or_count));
                    }
                    (false, false) => {
                        if bounds_volume(box_a) >= bounds_volume(box_b) {
                            next.push((node_a.left_or_first, index_b));
                            next.push((node_a.right_or_count, index_b));
                        } else {
                            next.push((index_a, node_b.left_or_first));
                            next.push((index_a, node_b.right_or_count));
                        }
                    }
                }
            }
            frontier = next;
        }
        frontier.extend(leaves);
        return frontier
            .into_par_iter()
            .map(|root| {
                let mut pairs = Vec::new();
                traverse(&mut pairs, root);
                pairs
            })
            .reduce(Vec::new, |mut left, right| {
                left.extend(right);
                left
            });
    }
    let mut pairs = Vec::new();
    traverse(&mut pairs, (0, 0));
    pairs
}

fn relative_candidate_transform(a: MeshInstance<'_>, b: MeshInstance<'_>) -> CandidateTransform {
    let a_similarity = decompose_uniform_similarity(a.transform)
        .expect("Surface instances are validated before candidate traversal");
    let b_similarity = decompose_uniform_similarity(b.transform)
        .expect("Surface instances are validated before candidate traversal");
    let inverse_a = dmat3_from_mat3(a_similarity.normal_from_local.transpose());
    let linear_b = dmat3_from_mat3(b_similarity.normalized_linear);
    let relative_linear = inverse_a
        * linear_b
        * (f64::from(b_similarity.uniform_scale) / f64::from(a_similarity.uniform_scale));
    let translation_a = DVec3::from_array(a.transform.w_axis.truncate().to_array().map(f64::from));
    let translation_b = DVec3::from_array(b.transform.w_axis.truncate().to_array().map(f64::from));
    let relative_translation =
        inverse_a * ((translation_b - translation_a) / f64::from(a_similarity.uniform_scale));
    let relative_f32 = glam::Mat4::from_cols(
        relative_linear.x_axis.as_vec3().extend(0.0),
        relative_linear.y_axis.as_vec3().extend(0.0),
        relative_linear.z_axis.as_vec3().extend(0.0),
        relative_translation.as_vec3().extend(1.0),
    );
    let maximum_linear = relative_linear
        .abs()
        .to_cols_array()
        .into_iter()
        .fold(0.0_f64, f64::max);
    let minimum_nonzero_linear = relative_linear
        .abs()
        .to_cols_array()
        .into_iter()
        .filter(|&component| component > 0.0)
        .fold(f64::INFINITY, f64::min);
    let kind = if relative_f32.is_finite()
        && maximum_linear <= 1.0e10
        && minimum_nonzero_linear >= 1.0e-10
        && relative_translation.abs().max_element() <= 1.0e10
    {
        CandidateKind::new(relative_f32)
    } else {
        CandidateKind::GeneralF64 {
            linear: relative_linear,
            translation: relative_translation,
        }
    };
    // Every position involved (A local, B local mapped into A local, both
    // world translations seen from A local) is bounded by `extent`; the
    // world f32 transforms and this f32/f64 relative transform each err by
    // at most 39 unit roundoffs of it in total (EXACT_BOOLEAN_DESIGN.md
    // section 5), a third of 2^-17.
    let scale_a = f64::from(a_similarity.uniform_scale);
    let magnitude =
        |bounds: Bounds| f64::from(bounds.min.abs().max(bounds.max.abs()).max_element());
    // Scale-invariant: no absolute term except one f32 subnormal-range
    // floor, so tiny models do not turn every pair into a candidate.
    let extent: f64 = magnitude(a.mesh.bounds())
        + magnitude(b.mesh.bounds()) * f64::from(b_similarity.uniform_scale) / scale_a
        + (translation_a.abs().max_element() + translation_b.abs().max_element()) / scale_a
        + relative_translation.abs().max_element();
    CandidateTransform {
        kind,
        slack: (extent * 2.0_f64.powi(-17) + f64::from(f32::MIN_POSITIVE)) as f32,
        local_extent: f64::from(a.mesh.bounds().extent().max_element())
            + f64::from(b.mesh.bounds().extent().max_element())
                * f64::from(b_similarity.uniform_scale)
                / scale_a,
    }
}

#[allow(clippy::too_many_arguments)]
fn append_overlapping_triangle_pairs(
    pairs: &mut Vec<(u32, u32)>,
    a: &Mesh,
    b: &Mesh,
    b_from_a: CandidateTransform,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    root: (u32, u32),
    budget: Option<&PairBudget>,
) -> bool {
    // Pairs are booked against the budget in blocks, so workers do not
    // contend for the counter on every leaf.
    const BLOCK: usize = 1_024;
    let mut booked = pairs.len();
    let mut stack = vec![root];
    while let Some((index_a, index_b)) = stack.pop() {
        let node_a = bvh_a.nodes[index_a as usize];
        let node_b = bvh_b.nodes[index_b as usize];
        let bounds_a = node_a.bounds();
        let bounds_b = b_from_a.bounds(node_b.bounds());
        if !bounds_b.overlaps(bounds_a) {
            continue;
        }
        match (node_a.is_leaf(), node_b.is_leaf()) {
            (true, true) => {
                append_leaf_pairs(pairs, a, b, b_from_a, bvh_a, bvh_b, node_a, node_b);
                if let Some(budget) = budget
                    && pairs.len() - booked >= BLOCK
                {
                    if !budget.charge(pairs.len() - booked) {
                        return false;
                    }
                    booked = pairs.len();
                }
            }
            (true, false) => {
                stack.push((index_a, node_b.left_or_first));
                stack.push((index_a, node_b.right_or_count));
            }
            (false, true) => {
                stack.push((node_a.left_or_first, index_b));
                stack.push((node_a.right_or_count, index_b));
            }
            (false, false) => {
                if bounds_volume(bounds_a) >= bounds_b.volume() {
                    stack.push((node_a.left_or_first, index_b));
                    stack.push((node_a.right_or_count, index_b));
                } else {
                    stack.push((index_a, node_b.left_or_first));
                    stack.push((index_a, node_b.right_or_count));
                }
            }
        }
    }
    budget.is_none_or(|budget| budget.charge(pairs.len() - booked))
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn overlapping_triangle_pairs_parallel(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    b_from_a: CandidateTransform,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
) -> Vec<(u32, u32)> {
    overlapping_triangle_pairs_parallel_within(a, b, b_from_a, bvh_a, bvh_b, None)
        .expect("a traversal without a budget completes")
}

/// [`overlapping_triangle_pairs_parallel`] that gives up (`None`) once it has
/// gathered more pairs than `budget` allows.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn overlapping_triangle_pairs_parallel_within(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    b_from_a: CandidateTransform,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    budget: Option<&PairBudget>,
) -> Option<Vec<(u32, u32)>> {
    // Give each Rayon worker a handful of substantial, disjoint subtrees.
    // A breadth-first seed avoids the scheduling overhead of thousands of
    // tiny BVH tasks while retaining enough work stealing for uneven overlap.
    let target_roots = rayon::current_num_threads().saturating_mul(4).max(1);
    let mut frontier = vec![(0_u32, 0_u32)];
    let mut pairs = Vec::new();
    while frontier.len() < target_roots {
        let roots = std::mem::take(&mut frontier);
        let mut expanded = false;
        for (index_a, index_b) in roots {
            let node_a = bvh_a.nodes[index_a as usize];
            let node_b = bvh_b.nodes[index_b as usize];
            let bounds_a = node_a.bounds();
            let bounds_b = b_from_a.bounds(node_b.bounds());
            if !bounds_b.overlaps(bounds_a) {
                continue;
            }
            match (node_a.is_leaf(), node_b.is_leaf()) {
                (true, true) => append_leaf_pairs(
                    &mut pairs, a.mesh, b.mesh, b_from_a, bvh_a, bvh_b, node_a, node_b,
                ),
                (true, false) => {
                    frontier.push((index_a, node_b.left_or_first));
                    frontier.push((index_a, node_b.right_or_count));
                    expanded = true;
                }
                (false, true) => {
                    frontier.push((node_a.left_or_first, index_b));
                    frontier.push((node_a.right_or_count, index_b));
                    expanded = true;
                }
                (false, false) => {
                    if bounds_volume(bounds_a) >= bounds_b.volume() {
                        frontier.push((node_a.left_or_first, index_b));
                        frontier.push((node_a.right_or_count, index_b));
                    } else {
                        frontier.push((index_a, node_b.left_or_first));
                        frontier.push((index_a, node_b.right_or_count));
                    }
                    expanded = true;
                }
            }
        }
        if !expanded {
            return budget
                .is_none_or(|budget| budget.charge(pairs.len()))
                .then_some(pairs);
        }
    }
    if !budget.is_none_or(|budget| budget.charge(pairs.len())) {
        return None;
    }

    let subtree_pairs = frontier
        .into_par_iter()
        .map(|root| {
            let mut local_pairs = Vec::new();
            append_overlapping_triangle_pairs(
                &mut local_pairs,
                a.mesh,
                b.mesh,
                b_from_a,
                bvh_a,
                bvh_b,
                root,
                budget,
            )
            .then_some(local_pairs)
        })
        .collect::<Option<Vec<_>>>()?;
    pairs.extend(subtree_pairs.into_iter().flatten());
    Some(pairs)
}

/// Relative transform used by the candidate traversal, plus a conservative
/// slack (in A-local units) that covers every rounding difference between
/// this approximate relative transform and the exact predicates' input (the
/// world f32 positions `transform_point3` produces). With the slack, a pair
/// that touches exactly is never culled; see `EXACT_BOOLEAN_DESIGN.md` §5.
#[derive(Clone, Copy)]
struct CandidateTransform {
    kind: CandidateKind,
    slack: f32,
    /// Sum of both operands' extents (sizes, not coordinate magnitudes) in
    /// A-local units.
    local_extent: f64,
}

impl CandidateTransform {
    fn bounds(self, bounds: Bounds) -> CandidateBounds {
        self.kind.bounds(bounds).inflated(self.slack)
    }

    fn triangle_bounds(self, mesh: &Mesh, triangle: u32) -> CandidateBounds {
        self.kind.triangle_bounds(mesh, triangle).inflated(self.slack)
    }
}

#[derive(Clone, Copy)]
enum CandidateKind {
    Translation(Vec3),
    General(glam::Mat4),
    GeneralF64 {
        linear: glam::DMat3,
        translation: DVec3,
    },
}

#[derive(Clone, Copy)]
enum CandidateBounds {
    F32(Bounds),
    F64 { min: DVec3, max: DVec3 },
}

impl CandidateBounds {
    fn inflated(self, slack: f32) -> Self {
        match self {
            Self::F32(bounds) => {
                let slack = Vec3::splat(slack);
                // Rounding of `min - slack` may lose at most half an ulp of
                // the slack, which is itself a generous bound.
                Self::F32(Bounds::new(bounds.min - slack, bounds.max + slack))
            }
            Self::F64 { min, max } => {
                let slack = DVec3::splat(f64::from(slack));
                Self::F64 {
                    min: min - slack,
                    max: max + slack,
                }
            }
        }
    }

    fn overlaps(self, other: Bounds) -> bool {
        match self {
            Self::F32(bounds) => bounds.intersection(other).is_some(),
            Self::F64 { min, max } => {
                let other_min = DVec3::from_array(other.min.to_array().map(f64::from));
                let other_max = DVec3::from_array(other.max.to_array().map(f64::from));
                min.cmple(other_max).all() && other_min.cmple(max).all()
            }
        }
    }

    fn volume(self) -> f64 {
        match self {
            Self::F32(bounds) => bounds_volume(bounds),
            Self::F64 { min, max } => {
                let extent = (max - min).max(DVec3::ZERO);
                extent.x * extent.y * extent.z
            }
        }
    }
}

impl CandidateKind {
    fn new(transform: glam::Mat4) -> Self {
        if let Some(translation) = translation_only(transform) {
            Self::Translation(translation)
        } else {
            Self::General(transform)
        }
    }

    fn bounds(self, bounds: Bounds) -> CandidateBounds {
        match self {
            Self::Translation(translation) => {
                return CandidateBounds::F32(Bounds::new(
                    bounds.min + translation,
                    bounds.max + translation,
                ));
            }
            Self::General(transform) => {
                return CandidateBounds::F32(bounds.transformed(transform));
            }
            Self::GeneralF64 { .. } => {}
        }
        let minimum = DVec3::from_array(bounds.min.to_array().map(f64::from));
        let maximum = DVec3::from_array(bounds.max.to_array().map(f64::from));
        let center = minimum / 2.0 + maximum / 2.0;
        let extent = (maximum - minimum) * 0.5;
        let (linear, translation) = match self {
            Self::GeneralF64 {
                linear,
                translation,
            } => (linear, translation),
            Self::Translation(_) | Self::General(_) => unreachable!(),
        };
        let transformed_center = linear * center + translation;
        let transformed_extent = linear.x_axis.abs() * extent.x
            + linear.y_axis.abs() * extent.y
            + linear.z_axis.abs() * extent.z;
        CandidateBounds::F64 {
            min: transformed_center - transformed_extent,
            max: transformed_center + transformed_extent,
        }
    }

    fn triangle_bounds(self, mesh: &Mesh, triangle: u32) -> CandidateBounds {
        match self {
            Self::Translation(translation) => {
                return CandidateBounds::F32(triangle_bounds(
                    mesh.triangle_vertices(triangle)
                        .map(|vertex| vertex + translation),
                ));
            }
            Self::General(transform) => {
                return CandidateBounds::F32(triangle_bounds(
                    mesh.triangle_vertices(triangle)
                        .map(|vertex| transform.transform_point3(vertex)),
                ));
            }
            Self::GeneralF64 { .. } => {}
        }
        let (linear, translation) = match self {
            Self::GeneralF64 {
                linear,
                translation,
            } => (linear, translation),
            Self::Translation(_) | Self::General(_) => unreachable!(),
        };
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for vertex in mesh.triangle_vertices(triangle) {
            let vertex = linear * DVec3::from_array(vertex.to_array().map(f64::from)) + translation;
            min = min.min(vertex);
            max = max.max(vertex);
        }
        CandidateBounds::F64 { min, max }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_leaf_pairs(
    pairs: &mut Vec<(u32, u32)>,
    a: &Mesh,
    b: &Mesh,
    b_from_a: CandidateTransform,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    node_a: PackedBvhNode,
    node_b: PackedBvhNode,
) {
    let first_a = node_a.left_or_first as usize;
    let first_b = node_b.left_or_first as usize;
    let triangles_a = &bvh_a.triangle_order[first_a..first_a + node_a.count() as usize];
    let triangles_b = &bvh_b.triangle_order[first_b..first_b + node_b.count() as usize];
    let mut bounds_b = [CandidateBounds::F32(Bounds::new(Vec3::ZERO, Vec3::ZERO)); LEAF_SIZE];
    for (slot, &triangle_b) in bounds_b.iter_mut().zip(triangles_b) {
        *slot = b_from_a.triangle_bounds(b, triangle_b);
    }
    for &triangle_a in triangles_a {
        let bounds_a = triangle_bounds(a.triangle_vertices(triangle_a));
        for (&triangle_b, &bounds_b) in triangles_b.iter().zip(&bounds_b) {
            if bounds_b.overlaps(bounds_a) {
                pairs.push((triangle_a, triangle_b));
            }
        }
    }
}

fn bounds_volume(bounds: Bounds) -> f64 {
    let extent = DVec3::from_array(bounds.extent().max(Vec3::ZERO).to_array().map(f64::from));
    extent.x * extent.y * extent.z
}

fn triangle_bounds(triangle: [Vec3; 3]) -> Bounds {
    let mut bounds = Bounds::empty();
    for vertex in triangle {
        bounds.include_point(vertex);
    }
    bounds
}

fn translation_only(transform: glam::Mat4) -> Option<Vec3> {
    (transform.x_axis == glam::Vec4::X
        && transform.y_axis == glam::Vec4::Y
        && transform.z_axis == glam::Vec4::Z
        && transform.w_axis.w == 1.0)
        .then(|| transform.w_axis.truncate())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct VertexChannels {
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 4]>,
    tex_coord_0: Option<[f32; 2]>,
    color_0: Option<[f32; 4]>,
}

impl VertexChannels {
    // A record carries only the channels that its contributing operand has.
    // Two patch vertices can have different masks in the same payload.
    fn encode(self, out: &mut Vec<u32>) {
        out.push(u32::from(self.normal.is_some())
            | (u32::from(self.tangent.is_some()) << 1)
            | (u32::from(self.tex_coord_0.is_some()) << 2)
            | (u32::from(self.color_0.is_some()) << 3));
        out.extend(self.normal.into_iter().flatten().map(f32::to_bits));
        out.extend(self.tangent.into_iter().flatten().map(f32::to_bits));
        out.extend(self.tex_coord_0.into_iter().flatten().map(f32::to_bits));
        out.extend(self.color_0.into_iter().flatten().map(f32::to_bits));
    }

    fn decode(words: &mut &[u32]) -> Option<Self> {
        fn channel<const N: usize>(words: &mut &[u32], present: bool) -> Option<Option<[f32; N]>> {
            if !present {
                return Some(None);
            }
            let (bits, rest) = words.split_first_chunk::<N>()?;
            let values = bits.map(f32::from_bits);
            *words = rest;
            values.iter().all(|v| v.is_finite()).then_some(Some(values))
        }
        let (&mask, rest) = words.split_first()?;
        if mask & !15 != 0 {
            return None;
        }
        *words = rest;
        Some(Self {
            normal: channel(words, mask & 1 != 0)?,
            tangent: channel(words, mask & 2 != 0)?,
            tex_coord_0: channel(words, mask & 4 != 0)?,
            color_0: channel(words, mask & 8 != 0)?,
        })
    }
}

fn provenance(operand: BooleanOperand, mesh: &Mesh, source_triangle: u32) -> TriangleProvenance {
    TriangleProvenance {
        operand,
        source_triangle,
        material_id: mesh
            .triangle_materials()
            .map(|materials| materials[source_triangle as usize]),
    }
}

fn has_vertex_channels(mesh: &Mesh) -> bool {
    let attributes = mesh.attributes();
    attributes.normals.is_some()
        || attributes.tangents.is_some()
        || attributes.tex_coords_0.is_some()
        || attributes.colors_0.is_some()
}

#[derive(Clone, Copy)]
struct ChannelTransform {
    normal_from_local: glam::Mat3,
    direction_from_local: glam::Mat3,
    orientation_sign: f32,
}

impl ChannelTransform {
    /// The channel transform of a validated Surface instance.
    fn of(instance: MeshInstance<'_>) -> Self {
        let similarity = decompose_uniform_similarity(instance.transform)
            .expect("Surface instances are validated before channel materialization");
        Self {
            normal_from_local: similarity.normal_from_local,
            direction_from_local: similarity.normalized_linear,
            orientation_sign: similarity.orientation_sign,
        }
    }
    fn normal(self, normal: [f32; 3]) -> [f32; 3] {
        normalize_direction_scale_safe(self.normal_from_local * Vec3::from(normal)).to_array()
    }
    fn tangent(self, tangent: [f32; 4]) -> [f32; 4] {
        let direction = normalize_direction_scale_safe(
            self.direction_from_local * Vec3::new(tangent[0], tangent[1], tangent[2]),
        );
        [
            direction.x,
            direction.y,
            direction.z,
            tangent[3] * self.orientation_sign,
        ]
    }
}

fn source_channels(
    mesh: &Mesh,
    source_vertex: u32,
    channel_transform: ChannelTransform,
) -> VertexChannels {
    let attributes = mesh.attributes();
    let index = source_vertex as usize;
    transform_channels(
        VertexChannels {
            normal: attributes.normals.as_ref().map(|values| values[index]),
            tangent: attributes.tangents.as_ref().map(|values| values[index]),
            tex_coord_0: attributes.tex_coords_0.as_ref().map(|values| values[index]),
            color_0: attributes.colors_0.as_ref().map(|values| values[index]),
        },
        channel_transform,
    )
}

fn transform_channels(
    mut channels: VertexChannels,
    channel_transform: ChannelTransform,
) -> VertexChannels {
    channels.normal = channels.normal.map(|v| channel_transform.normal(v));
    channels.tangent = channels.tangent.map(|v| channel_transform.tangent(v));
    channels
}

fn normalize_direction_scale_safe(direction: Vec3) -> Vec3 {
    let scale = direction.abs().max_element();
    if scale == 0.0 || !scale.is_finite() {
        Vec3::ZERO
    } else {
        (direction / scale).normalize_or_zero()
    }
}

fn collect_channel<const N: usize>(
    channels: &[VertexChannels],
    select: impl Fn(VertexChannels) -> Option<[f32; N]>,
) -> Option<Vec<[f32; N]>> {
    channels.iter().copied().map(select).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, sheet, uv_sphere};

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn parallel_materialization_chunks_match_sequential_order() {
        let source_count = 65_538;
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]; source_count],
        )
        .unwrap();
        let selected = (0..source_count)
            .map(|triangle| triangle % 3 != 1)
            .collect::<Vec<_>>();
        let remap = [0, 1, 2];
        let mut expected_triangles = Vec::new();
        let mut expected_provenance = Vec::new();
        let mut expected_volume = ExactSum::new();
        append_materialized_selection(
            &mut expected_triangles,
            &mut expected_provenance,
            &mut expected_volume,
            BooleanOperand::A,
            &mesh,
            &selected,
            false,
            0,
            &remap,
            mesh.vertices(),
        );
        let chunks = materialized_selection_chunks(&selected);
        let mut triangle_slots = vec![std::mem::MaybeUninit::uninit(); expected_triangles.len()];
        let mut provenance_slots = vec![std::mem::MaybeUninit::uninit(); expected_provenance.len()];
        let actual_volume = fill_materialized_selection_chunks(
            &chunks,
            &mut triangle_slots,
            &mut provenance_slots,
            BooleanOperand::A,
            &mesh,
            &selected,
            false,
            0,
            &remap,
            mesh.vertices(),
        );
        // SAFETY: the helper filled every selected slot, asserted per chunk.
        let actual_triangles = triangle_slots
            .into_iter()
            .map(|triangle| unsafe { triangle.assume_init() })
            .collect::<Vec<_>>();
        // SAFETY: the helper fills provenance beside every triangle slot.
        let actual_provenance = provenance_slots
            .into_iter()
            .map(|provenance| unsafe { provenance.assume_init() })
            .collect::<Vec<_>>();
        assert_eq!(actual_triangles, expected_triangles);
        assert_eq!(actual_volume.value().to_bits(), expected_volume.value().to_bits());
        assert_eq!(actual_provenance, expected_provenance);

        let vertex_mesh = Mesh::new(
            (0..source_count)
                .map(|vertex| [vertex as f32, 1.0, -1.0])
                .collect(),
            (0..source_count as u32)
                .collect::<Vec<_>>()
                .chunks_exact(3)
                .map(|triangle| [triangle[0], triangle[1], triangle[2]])
                .collect(),
        )
        .unwrap();
        let empty = Mesh::empty_internal();
        let referenced = (0..source_count)
            .map(|vertex| vertex % 5 != 2)
            .collect::<Vec<_>>();
        let expected_vertices = transformed_referenced_vertices(
            MeshInstance::new(&vertex_mesh),
            MeshInstance::new(&empty),
            source_count,
            &referenced,
        );
        let chunks = materialized_selection_chunks(&referenced);
        let mut vertex_slots = vec![std::mem::MaybeUninit::uninit(); expected_vertices.len()];
        let (expected_remap, _) = source_vertex_remap(&referenced).unwrap();
        let mut actual_remap = vec![u32::MAX; source_count];
        fill_transformed_vertex_chunks(
            &chunks,
            &mut vertex_slots,
            &mut actual_remap,
            MeshInstance::new(&vertex_mesh),
            MeshInstance::new(&empty),
            source_count,
            &referenced,
        );
        // SAFETY: the helper filled every referenced vertex slot.
        let actual_vertices = vertex_slots
            .into_iter()
            .map(|vertex| unsafe { vertex.assume_init() })
            .collect::<Vec<_>>();
        assert_eq!(actual_vertices, expected_vertices);
        assert_eq!(actual_remap, expected_remap);
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn sorted_triangle_adjacency_matches_hash_for_manifold_and_non_manifold_meshes() {
        let manifold = crate::primitives::deformed_sphere(1.0, 96, 32).unwrap();
        let non_manifold = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        )
        .unwrap();

        for mesh in [&manifold, &non_manifold] {
            let expected = TriangleAdjacency::build_hash(mesh).unwrap();
            let actual = TriangleAdjacency::build_sorted(mesh).unwrap();
            assert_eq!(actual.neighbors, expected.neighbors);
            assert_eq!(actual.stitch_offsets, expected.stitch_offsets);
            assert_eq!(actual.stitch_neighbors, expected.stitch_neighbors);
            assert_eq!(actual.connected, expected.connected);
            assert_eq!(actual.complete, expected.complete);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn atomic_triangle_components_retain_the_lowest_root() {
        let parents = (0..6_u32).map(AtomicU32::new).collect::<Vec<_>>();
        for (a, b) in [(5, 4), (3, 2), (4, 3), (1, 0), (2, 1)] {
            union_triangle_components(&parents, a, b);
        }

        assert!((0..6_u32).all(|triangle| atomic_component_root(&parents, triangle) == 0));
    }

    #[test]
    fn disjoint_union_preserves_both_sources_exactly() {
        let a = cube(1.0).unwrap();
        let b = cube(1.0).unwrap();
        let bvh_a = Bvh::build(&a);
        let bvh_b = Bvh::build(&b);
        let output = boolean(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::splat(4.0)),
            &bvh_a,
            &bvh_b,
            BooleanOperation::Union,
            FillRule::EvenOdd,
            FillRule::EvenOdd,
            SurfaceOptimization::reference(),
        )
        .unwrap();
        assert_eq!(output.mesh.triangle_count(), 24);
        assert_eq!(&output.mesh.vertices()[..a.vertex_count()], a.vertices());
    }

    #[test]
    fn open_even_odd_difference_trims_without_inventing_cutter_facets() {
        let a = sheet(2.0).unwrap();
        let b = uv_sphere(0.75, 24, 12).unwrap();
        let bvh_a = Bvh::build(&a);
        let bvh_b = Bvh::build(&b);
        let adjacency_a = TriangleAdjacency::build(&a).unwrap();
        let adjacency_b = TriangleAdjacency::build(&b).unwrap();
        let output = boolean(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            &bvh_a,
            &bvh_b,
            BooleanOperation::Difference,
            FillRule::EvenOdd,
            FillRule::EvenOdd,
            SurfaceOptimization {
                prepare_gpu_selection: false,
                adjacency_a: Some(&adjacency_a),
                adjacency_b: Some(&adjacency_b),
                shared_adjacency_a: None,
                shared_adjacency_b: None,
                exact_reuse: None,
                reverse_a: false,
                reverse_b: false,
                closed_a: false,
                closed_b: true,
            },
        )
        .unwrap();

        assert!(!output.triangle_provenance.is_empty());
        assert!(
            output
                .triangle_provenance
                .iter()
                .all(|provenance| provenance.operand == BooleanOperand::A)
        );
    }

    #[test]
    fn closed_even_odd_difference_retains_cutter_cavity_facets() {
        let a = cube(2.0).unwrap();
        let b = uv_sphere(0.75, 24, 12).unwrap();
        let bvh_a = Bvh::build(&a);
        let bvh_b = Bvh::build(&b);
        let output = boolean(
            MeshInstance::new(&a),
            MeshInstance::new(&b),
            &bvh_a,
            &bvh_b,
            BooleanOperation::Difference,
            FillRule::EvenOdd,
            FillRule::EvenOdd,
            SurfaceOptimization {
                closed_a: true,
                closed_b: true,
                ..SurfaceOptimization::reference()
            },
        )
        .unwrap();

        assert!(
            output
                .triangle_provenance
                .iter()
                .any(|provenance| provenance.operand == BooleanOperand::B)
        );
    }

    #[test]
    fn candidate_envelope_radius_is_relative_to_the_operands() {
        let a = Bounds::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        let b = Bounds::new(Vec3::new(-0.3, -0.8, -0.8), Vec3::new(1.4, 0.8, 0.8));
        let unit = candidate_envelope_radius(a, b);
        assert!((unit - 2.4 * CANDIDATE_ENVELOPE_RADIUS_FRACTION).abs() < 1.0e-6);
        // Scaling by a power of two is exact, and so is the radius.
        for power in [-20, -10, 10, 20] {
            let scale = 2.0_f32.powi(power);
            let scaled = |bounds: Bounds| Bounds::new(bounds.min * scale, bounds.max * scale);
            assert_eq!(candidate_envelope_radius(scaled(a), scaled(b)), unit * scale);
        }
        // Operands a million units apart: both extents side by side, not the
        // distance between them.
        let far = Bounds::new(b.min + Vec3::splat(1.0e6), b.max + Vec3::splat(1.0e6));
        assert!(candidate_envelope_radius(a, far) <= 3.8 * CANDIDATE_ENVELOPE_RADIUS_FRACTION);
        assert_eq!(candidate_envelope_pair_budget(0, 20_000), 5_000);
        assert_eq!(candidate_envelope_pair_budget(0, 100), 4_096);
        assert_eq!(candidate_envelope_pair_budget(10_000, 20_000), 80_000);
    }

    /// Appends a flat `cells` x `cells` grid of unit side at height `z`.
    fn append_grid_sheet(cells: u32, z: f32, vertices: &mut Vec<[f32; 3]>, triangles: &mut Vec<[u32; 3]>) {
        let base = vertices.len() as u32;
        for row in 0..=cells {
            for column in 0..=cells {
                vertices.push([column as f32 / cells as f32, row as f32 / cells as f32, z]);
            }
        }
        for row in 0..cells {
            for column in 0..cells {
                let corner = base + row * (cells + 1) + column;
                triangles.push([corner, corner + 1, corner + cells + 2]);
                triangles.push([corner, corner + cells + 2, corner + cells + 1]);
            }
        }
    }

    #[test]
    fn candidate_envelope_wide_traversal_stops_at_its_budget() {
        // Forty sheets stacked within one envelope radius (0.002 of the unit
        // extent) and a cutter sheet just above them: the cutter's own slack
        // reaches at most the top sheet, the envelope radius reaches all
        // forty, far more pairs than the budget of this pose.
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for layer in 0..40 {
            append_grid_sheet(16, layer as f32 * 5.0e-5, &mut vertices, &mut triangles);
        }
        let a = Mesh::new(vertices, triangles).unwrap();
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        append_grid_sheet(16, 40.0 * 5.0e-5, &mut vertices, &mut triangles);
        let b = Mesh::new(vertices, triangles).unwrap();
        assert!(a.triangle_count() + b.triangle_count() >= CANDIDATE_ENVELOPE_MIN_TRIANGLES);
        let (bvh_a, bvh_b) = (Bvh::build(&a), Bvh::build(&b));
        let instance_a = MeshInstance::new(&a);
        let triangles = a.triangle_count() + b.triangle_count();
        let mut envelope = None;
        let mut refusals = Vec::new();
        for step in 0..12 {
            let instance_b = MeshInstance::translated(&b, Vec3::new(1.0e-4 * step as f32, 0.0, 0.0));
            let (pairs, next) =
                overlapping_triangle_pairs_reusing(instance_a, instance_b, &bvh_a, &bvh_b, envelope.take());
            let mut plain = overlapping_triangle_pairs(instance_a, instance_b, &bvh_a, &bvh_b);
            plain.sort_unstable();
            // Every call is the plain traversal, and no envelope is kept.
            assert_eq!(pairs, plain, "step {step}");
            let next = next.expect("a translating cutter keeps its marker");
            assert_eq!(next.pair_counts(), (plain.len(), 0), "step {step}");
            assert!(plain.len() <= triangles, "step {step}: {} plain pairs", plain.len());
            refusals.push(next.refused);
            envelope = Some(next);
        }
        // The first call only records the pair; the wide traversal is tried
        // on the second call and then after 1 and 3 further calls.
        assert_eq!(refusals, [0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]);
        // The traversal itself gives up at its budget.
        let wide = CandidateTransform {
            kind: CandidateKind::Translation(Vec3::ZERO),
            slack: 0.002,
            local_extent: 1.0,
        };
        let budget = PairBudget::new(candidate_envelope_pair_budget(0, triangles));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        assert!(
            overlapping_triangle_pairs_parallel_within(
                instance_a,
                MeshInstance::new(&b),
                wide,
                &bvh_a,
                &bvh_b,
                Some(&budget)
            )
            .is_none()
        );
        let mut gathered = Vec::new();
        assert!(!append_overlapping_triangle_pairs(
            &mut gathered,
            &a,
            &b,
            wide,
            &bvh_a,
            &bvh_b,
            (0, 0),
            Some(&PairBudget::new(budget.limit)),
        ));
        // It stopped within one block of the budget, far below all the pairs
        // the radius reaches.
        assert!(gathered.len() <= budget.limit + 1_024 + 64, "{} pairs gathered", gathered.len());
    }
}
