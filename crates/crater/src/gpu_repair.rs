//! GPU-accelerated exact mesh-repair diagnosis and repair with the result of
//! [`crate::repair::diagnose_mesh_repair`] and [`crate::repair::repair_mesh`]
//! (`gpu_mesh_repair.wgsl`).
//!
//! The GPU builds the indexed edge incidence (boundary, non-manifold and
//! orientation counts and the boundary uses), the unreferenced-vertex count,
//! the disconnected-fan count, the position-exact duplicate facets and the
//! self-intersection broad and narrow phase. Only compact results are read
//! back. The host keeps the inherently sequential parts: the f64 sums in
//! source order (surface area, signed volume), tracing the few boundary uses
//! into loops, the rare irregular fans and undecided predicate pairs (with
//! the CPU's own exact code), and every repair mutation. The repair pipeline
//! is the CPU one, run over this diagnoser; whole-mesh diagnoses of the
//! unchanged pre-cap states of hole filling are reused rather than repeated.
//! Uploads after the first only send the changed suffix of the mesh.
//!
//! Every value equals the CPU, including the errors; the rare inputs the GPU
//! tables cannot represent (probe or list overflow) are diagnosed by the CPU.
mod complete;
pub use complete::{GpuCompleteLeanRepair, GpuLeanRepairBuffers};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_channel::oneshot;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_cleanup::{
    GpuMeshCleanupCounts, GpuMeshCleanupError, GpuPreparedMeshCleanup, GpuResidentMeshCleanup,
};
use crate::repair::{
    BoundaryAnalysis, BoundaryIndexStrategy, CpuRepairDiagnoser, DuplicateFacet, EdgeEvent,
    LeanRepairOptions, LeanRepairResult, boundary_uses_sorted, cleanup_error, lean_limits,
    lean_repair_mesh, lean_result,
    MeshRepairDiagnostics, MeshRepairFlatResult, MeshRepairOptions, MeshRepairResult,
    CertificateCounts, RepairDiagnoser, RepairError, RepairGeometryDiagnostics,
    RepairResourceLimits,
    SelfContactKind, SelfIntersectionContact, SelfIntersectionDiagnosisStatus,
    SelfIntersectionDiagnostics, SelfIntersectionPolicy, analyze_boundaries, canonical_edge,
    NotDerived, checked_u32, collinear3, derive_counts_after_removal, derive_counts_after_stitch,
    diagnose_duplicates,
    diagnose_mesh_with_boundaries,
    diagnose_self_intersections, disconnected_vertex_fans, exact_triangle_contact, limit,
    repair_mesh, repair_mesh_flat, repair_mesh_flat_with, repair_mesh_with, trace_boundary_uses,
    triangle_area,
};
use crate::gpu_repair_diagnose::exact_triangle_is_degenerate;
use crate::topology::{triangle_is_degenerate, triangle_volume_term};
use crate::{Mesh, TopologyReport};

const WORKGROUP: usize = 256;
const SCAN_BLOCK: usize = 1024;
/// Entries of each output list read back with the status words; longer
/// lists take a second readback.
const HEAD: usize = 4096;
/// Largest output list kept on the GPU; a longer one is decided by the CPU.
const LIST_CAPACITY: usize = 1 << 22;
const STATUS_WORDS: usize = 320;
const CLASSES_PER_WORD: usize = 16;
const FAN_SCAN_CHUNK: usize = 1 << 15;
const CLASS_DEGENERATE: u32 = 1;
const CLASS_UNDECIDED: u32 = 2;

const C_BOUNDARY: usize = 0;
const C_NON_MANIFOLD: usize = 1;
const C_ORIENTATION: usize = 2;
const C_BOUNDARY_USES: usize = 3;
const C_DUPLICATES: usize = 4;
const C_IRREGULAR: usize = 5;
const C_FANS: usize = 6;
const C_UNREFERENCED: usize = 7;
const C_OVERFLOW: usize = 8;
const C_CANDIDATES_LO: usize = 9;
const C_CANDIDATES_HI: usize = 10;
const C_NARROW_LO: usize = 11;
const C_NARROW_HI: usize = 12;
const C_IGNORED: usize = 13;
const C_CONTACTS: usize = 14;
const C_AMBIGUOUS: usize = 15;
const C_SI_OVERFLOW: usize = 16;
const C_ENTRIES: usize = 18;
/// Largest self-intersection contact or undecided-pair list kept on the GPU.
const PAIR_CAPACITY: usize = 1 << 20;
/// The diagnosis after duplicate removal is derived on the host only while
/// the triangles that touch a removed one are at most
/// `max(DERIVE_NEAR_FLOOR, triangles / DERIVE_NEAR_DIVISOR)`; past that the
/// serial recount costs more than the whole-mesh GPU diagnosis it replaces.
/// Measured (`benchmarks/reports/GPU_REPAIR_SCREEN.md`, hold `rv1`): the recount
/// takes about 0.2 us per such triangle on top of a scan of 0.8 ns per
/// triangle; the GPU diagnosis takes about 0.35-0.5 ms plus 5 ns per
/// triangle. They meet near `2400 + triangles / 44`; the cutoff stays
/// below that at every size.
const DERIVE_NEAR_DIVISOR: usize = 64;
const DERIVE_NEAR_FLOOR: usize = 1024;
/// Triangle uploads of at least this many triangles are packed.
const PACK_MIN_TRIANGLES: usize = 1 << 16;
/// `repair` and `repair_flat` run meshes with fewer triangles than this on
/// the CPU pipeline: the same result, without the GPU round trips, which
/// cost more than such a mesh's whole diagnosis on the host (measured in
/// `benchmarks/reports/GPU_REPAIR_SCREEN.md`, holds `w15p6` and `w15p7`: the CPU
/// pipeline is ahead or level up to 57k triangles, level with the GPU near
/// 65k, and behind above that). The gpu-cpu lane of the full repair therefore
/// computes on the CPU below this size.
const CPU_BELOW_TRIANGLES: usize = 60_000;
/// Bits per vertex index of a packed triangle (three in two words).
const PACK_INDEX_BITS: u32 = 21;

#[derive(Debug, thiserror::Error)]
pub enum GpuMeshRepairError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    /// The error the CPU repair reports for the same mesh and options.
    #[error(transparent)]
    Repair(#[from] RepairError),
}

pub type GpuMeshRepairResult<T> = std::result::Result<T, GpuMeshRepairError>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    vertex_count: u32,
    triangle_count: u32,
    corner_count: u32,
    edge_slots: u32,
    weld_mask: u32,
    triangle_mask: u32,
    list_capacity: u32,
    sort_count: u32,
    grid_mask: u32,
    entry_capacity: u32,
    pair_capacity: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanParams {
    base: u32,
    parent: u32,
    count: u32,
    pad: u32,
}

/// Every entry point and the bindings it uses.
pub(crate) const ENTRIES: [(&str, &[u32]); 15] = [
    ("corner_insert", &[0, 2, 3, 4, 5, 6, 8]),
    ("edge_classify", &[0, 2, 3, 4, 5, 6, 15]),
    ("scan_local", &[7, 18]),
    ("scan_add", &[7, 18]),
    ("fan_scatter", &[0, 2, 7, 9, 10]),
    ("fan_check", &[0, 2, 3, 4, 5, 6, 7, 9, 17]),
    ("weld_insert", &[0, 1, 6, 11, 12]),
    ("weld_resolve", &[0, 11, 12]),
    ("duplicate_insert", &[0, 2, 6, 12, 13, 14]),
    ("duplicate_resolve", &[0, 2, 6, 12, 13, 14, 16]),
    ("si_bounds", &[0, 1, 2, 6, 19]),
    ("si_cell", &[0, 6]),
    ("grid_count", &[0, 6, 8, 19]),
    ("grid_scatter", &[0, 6, 7, 10, 19, 22]),
    ("grid_pairs", &[0, 1, 2, 6, 7, 19, 22, 23]),
];

struct Pass {
    pipeline: usize,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

struct Buffers {
    params: wgpu::Buffer,
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    edge_pairs: wgpu::Buffer,
    edge_counts: wgpu::Buffer,
    corner_slot: wgpu::Buffer,
    counters: wgpu::Buffer,
    scan: wgpu::Buffer,
    incident: wgpu::Buffer,
    fill: wgpu::Buffer,
    weld_table: wgpu::Buffer,
    reps: wgpu::Buffer,
    triangle_table: wgpu::Buffer,
    triangle_slot: wgpu::Buffer,
    boundary_out: wgpu::Buffer,
    duplicate_out: wgpu::Buffer,
    irregular_out: wgpu::Buffer,
    bounds: wgpu::Buffer,
    entries: wgpu::Buffer,
    pair_out: wgpu::Buffer,
    /// Exact zero-area classes, 2 bits per triangle (16 per word).
    classes: wgpu::Buffer,
    classify_params: wgpu::Buffer,
    /// One readback per diagnosis: the head layout, then the class words.
    staging: wgpu::Buffer,
}

impl Buffers {
    fn binding(&self, binding: u32) -> &wgpu::Buffer {
        match binding {
            0 => &self.params,
            1 => &self.positions,
            2 => &self.triangles,
            3 => &self.edge_pairs,
            4 => &self.edge_counts,
            5 => &self.corner_slot,
            6 => &self.counters,
            7 | 8 => &self.scan,
            9 => &self.incident,
            10 => &self.fill,
            11 => &self.weld_table,
            12 => &self.reps,
            13 => &self.triangle_table,
            14 => &self.triangle_slot,
            15 => &self.boundary_out,
            16 => &self.duplicate_out,
            17 => &self.irregular_out,
            19 => &self.bounds,
            22 => &self.entries,
            23 => &self.pair_out,
            _ => unreachable!("repair binding {binding}"),
        }
    }
}

/// Buffers and passes sized for one vertex/triangle capacity.
struct Resources {
    vertex_capacity: usize,
    triangle_capacity: usize,
    buffers: Buffers,
    /// Diagnosis, self-intersection bounds and grid passes for the
    /// current counts (rebuilt when the counts change).
    passes: Option<(usize, usize, [Vec<Pass>; 3])>,
    /// The exact zero-area class pass (`degenerate_classify`) for the
    /// current triangle count: bind group, dispatch and packed word count.
    classify: Option<(wgpu::BindGroup, (u32, u32), usize)>,
    /// The mesh whose positions and triangles are resident.
    resident: Option<Mesh>,
    /// The stitch remap's vertex map and parameter buffers (created on
    /// first use).
    remap: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// The packed triangles of an upload (two words per triangle) and the
    /// parameters of their unpack pass (created on first use).
    packed: Option<(wgpu::Buffer, wgpu::Buffer)>,
}

/// A pass an upload leaves for the next submission, to run before anything
/// reads the resident triangles: the stitch renumbering or the unpacking of
/// packed triangles (`gpu_repair_remap.wgsl`).
struct BeforePass {
    unpack: bool,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Three vertex indices below 2^21 as the two little-endian words
/// `a | b << 21` and `b >> 11 | c << 10` (the layout `unpack_triangles`
/// reads).
fn pack_triangle([a, b, c]: [u32; 3]) -> [u8; 8] {
    let low = a | b << PACK_INDEX_BITS;
    let high = b >> 11 | c << 10;
    (u64::from(low) | u64::from(high) << 32).to_le_bytes()
}

/// Layout of the readback staging buffer (in words).
#[derive(Clone, Copy)]
struct HeadLayout {
    boundary: usize,
    duplicates: usize,
    irregular: usize,
    contacts: usize,
    ambiguous: usize,
    words: usize,
}

fn head_layout() -> HeadLayout {
    let boundary = STATUS_WORDS;
    let duplicates = boundary + 3 * HEAD;
    let irregular = duplicates + 2 * HEAD;
    let contacts = irregular + HEAD;
    let ambiguous = contacts + 3 * HEAD;
    HeadLayout {
        boundary,
        duplicates,
        irregular,
        contacts,
        ambiguous,
        words: ambiguous + 2 * HEAD,
    }
}

/// Self-intersection sizes for `triangles` triangles.
#[derive(Clone, Copy)]
struct SiSizes {
    /// Uniform-grid hash slots.
    grid_slots: usize,
    /// Grid entries (triangle, cell) kept.
    entry_capacity: usize,
    /// Contacts and undecided pairs kept.
    pair_capacity: usize,
}

fn si_sizes(triangles: usize, binding_limit: u64) -> SiSizes {
    let entry_limit = (binding_limit / 8) as usize;
    SiSizes {
        grid_slots: table_slots(triangles),
        entry_capacity: (8 * triangles + 4096).min(entry_limit),
        pair_capacity: triangles.clamp(HEAD, PAIR_CAPACITY),
    }
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> Result<(u32, u32), GpuMeshAssetError> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "repair dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

/// Hash-table slots: a power of two at least twice the key count.
/// Packed exact zero-area class words (2 bits per triangle).
fn class_words(triangles: usize) -> usize {
    triangles.div_ceil(CLASSES_PER_WORD).max(1)
}

fn table_slots(keys: usize) -> usize {
    (2 * keys.max(1)).next_power_of_two()
}

/// Edge hash slots: 5/4 of the corner count (at most one key per corner).
fn edge_slots(corners: usize) -> usize {
    (corners + corners / 4).max(16)
}

/// `(base, parent, count)` per scan level over `count` words at word 0, and
/// the total scratch words.
fn scan_levels(count: usize) -> (Vec<(usize, usize, usize)>, usize) {
    let mut levels = Vec::new();
    let mut count = count.max(1);
    let mut base = 0;
    loop {
        let parent = base + count;
        levels.push((base, parent, count));
        let blocks = count.div_ceil(SCAN_BLOCK);
        base = parent;
        if count <= SCAN_BLOCK {
            return (levels, parent + 1);
        }
        count = blocks;
    }
}

/// One cached whole-mesh diagnosis.
struct Cached {
    mesh: Mesh,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    diagnostics: MeshRepairDiagnostics,
    boundary: BoundaryAnalysis,
    /// The host scalar fields of `diagnostics` are set (a counts-only
    /// diagnosis leaves them for a later full request of the same mesh).
    scalars: bool,
    /// The boundary uses read back from the GPU (`None` when the host
    /// computed the boundary).
    boundary_uses: Option<Vec<EdgeEvent>>,
    /// Derived on the host from another entry
    /// ([`derive_counts_after_removal`], [`derive_counts_after_stitch`]):
    /// only the certificate counts, the edge totals and the boundary table
    /// are set, so it answers counts-only requests alone. Its
    /// `boundary_uses` are the derived ones.
    derived: bool,
}

/// What the repair pipeline states about the next mesh to upload, relative
/// to the resident one (`RepairDiagnoser::remap_hint`, `append_hint`).
struct UploadHint {
    previous: Mesh,
    next: Mesh,
    /// Leading positions of `next` equal to those of `previous`, bitwise.
    equal_vertices: usize,
    /// Leading triangles of `next` equal to those of `previous`.
    equal_triangles: usize,
    /// Triangle `i` of `next` is triangle `i` of `previous` with every
    /// index mapped through this.
    old_to_new: Option<Vec<u32>>,
}

impl UploadHint {
    /// The counts are consistent with both meshes.
    fn fits(&self, resident: &Mesh, mesh: &Mesh) -> bool {
        self.equal_vertices <= resident.vertex_count().min(mesh.vertex_count())
            && self.equal_triangles <= resident.triangle_count().min(mesh.triangle_count())
            && self.old_to_new.as_ref().is_none_or(|old_to_new| {
                resident.triangle_count() == mesh.triangle_count()
                    && old_to_new.len() == resident.vertex_count()
            })
    }

    /// The exact check of the statement against both meshes (hint
    /// verification and debug builds).
    fn holds(&self, resident: &Mesh, mesh: &Mesh) -> bool {
        let vertices = common_prefix(
            bytemuck::cast_slice::<[f32; 3], [u32; 3]>(resident.vertices()),
            bytemuck::cast_slice::<[f32; 3], [u32; 3]>(mesh.vertices()),
        );
        if vertices < self.equal_vertices {
            return false;
        }
        if common_prefix(resident.triangles(), mesh.triangles()) < self.equal_triangles {
            return false;
        }
        match &self.old_to_new {
            None => true,
            Some(old_to_new) => resident
                .triangles()
                .iter()
                .zip(mesh.triangles())
                .all(|(old, new)| {
                    old.iter()
                        .zip(new)
                        .all(|(&old, &new)| old_to_new.get(old as usize) == Some(&new))
                }),
        }
    }
}

fn same_boundary(left: &BoundaryAnalysis, right: &BoundaryAnalysis) -> bool {
    left.open_trails == right.open_trails
        && left.loops.len() == right.loops.len()
        && left
            .loops
            .iter()
            .zip(&right.loops)
            .all(|(a, b)| a.vertices == b.vertices && a.triangles == b.triangles)
}

/// Reusable GPU repair diagnoser for one device. Buffers grow with the
/// largest mesh seen and are reused.
pub struct GpuMeshRepair {
    device: GpuMeshDevice,
    pipelines: Vec<wgpu::ComputePipeline>,
    resources: Option<Resources>,
    cache: Vec<Cached>,
    /// Whole-mesh diagnoses performed on the GPU (for tests and screens).
    gpu_diagnoses: usize,
    #[cfg(target_arch = "wasm32")]
    cpu_diagnoses: usize,
    /// Diagnoses answered from the cache.
    cached_diagnoses: usize,
    /// Host-side work items of the last diagnosis (irregular fans).
    host_fans: usize,
    /// Self-intersection pairs of the last diagnosis decided by the host
    /// (`usize::MAX`: the CPU diagnosis ran).
    host_pairs: usize,
    /// Readback of lean-repair output meshes (grows, reused).
    lean_readback: Option<wgpu::Buffer>,
    lean_paths: Option<wgpu::ComputePipeline>,
    /// The exact zero-area triangle classes (`gpu_repair_diagnose.wgsl`),
    /// run on the resident mesh of every diagnosis.
    classify: wgpu::ComputePipeline,
    /// Per-triangle (volume, area) terms of the host's f64 sums (reused).
    scalar_terms: Vec<[f64; 2]>,
    /// Phase timings on stderr (`CRATER_TRACE_REPAIR`).
    trace: bool,
    /// In-place triangle renumbering after a stitch
    /// (`gpu_repair_remap.wgsl`).
    remap: wgpu::ComputePipeline,
    /// Unpacking of packed triangle uploads (`gpu_repair_remap.wgsl`).
    unpack: wgpu::ComputePipeline,
    /// Triangle uploads of at least this many triangles are packed.
    pack_min_triangles: usize,
    /// See [`CPU_BELOW_TRIANGLES`].
    cpu_below_triangles: usize,
    /// Repairs run on the CPU pipeline for that reason.
    cpu_repairs: usize,
    /// Triangle uploads sent packed (for tests and screens).
    packed_uploads: usize,
    /// The pipeline's statement about the next mesh to upload.
    pending_hint: Option<UploadHint>,
    /// Uploads that renumbered the resident triangles on the GPU (for
    /// tests and screens).
    gpu_remaps: usize,
    /// The boundary uses of the last GPU diagnosis (`None` when the host
    /// computed its boundary), taken by the cache.
    last_boundary_uses: Option<Vec<EdgeEvent>>,
    /// Counts-only diagnoses derived on the host from a cached one (for
    /// tests and screens).
    derived_diagnoses: usize,
    /// Derivations declined by the cutoff (too many triangles near the
    /// removed or stitched ones): the whole-mesh diagnosis ran instead.
    declined_derivations: usize,
    /// Of `derived_diagnoses`, those after a stitch.
    derived_stitch_diagnoses: usize,
    /// See [`DERIVE_NEAR_DIVISOR`]; 0 lifts the cutoff (tests).
    derive_near_divisor: usize,
    /// See [`DERIVE_NEAR_FLOOR`].
    derive_near_floor: usize,
    /// Check every pipeline hint and every derived diagnosis against the
    /// exact comparison or the whole-mesh GPU diagnosis (tests).
    verify_hints: bool,
    /// Hints or derived diagnoses that failed that check.
    hint_mismatches: usize,
}

impl GpuMeshDevice {
    /// Creates a reusable repair diagnoser (compiles its pipelines).
    pub fn mesh_repair(&self) -> GpuMeshRepairResult<GpuMeshRepair> {
        self.check_device()?;
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU mesh repair shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_mesh_repair.wgsl").into()),
        });
        let pipelines = ENTRIES
            .iter()
            .map(|(entry, _)| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let classify_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU repair degenerate classes"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_repair_diagnose.wgsl").into(),
            ),
        });
        let classify = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("degenerate_classify"),
            layout: None,
            module: &classify_shader,
            entry_point: Some("degenerate_classify"),
            compilation_options: Default::default(),
            cache: None,
        });
        let remap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU repair stitch remap"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_repair_remap.wgsl").into()),
        });
        let remap = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("remap_corners"),
            layout: None,
            module: &remap_shader,
            entry_point: Some("remap_corners"),
            compilation_options: Default::default(),
            cache: None,
        });
        let unpack = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unpack_triangles"),
            layout: None,
            module: &remap_shader,
            entry_point: Some("unpack_triangles"),
            compilation_options: Default::default(),
            cache: None,
        });
        self.check_device()?;
        Ok(GpuMeshRepair {
            device: self.clone(),
            pipelines,
            resources: None,
            cache: Vec::new(),
            gpu_diagnoses: 0,
            #[cfg(target_arch = "wasm32")]
            cpu_diagnoses: 0,
            cached_diagnoses: 0,
            host_fans: 0,
            host_pairs: 0,
            lean_readback: None,
            lean_paths: None,
            classify,
            scalar_terms: Vec::new(),
            trace: crate::screen_env::is_set("CRATER_TRACE_REPAIR"),
            remap,
            unpack,
            pack_min_triangles: PACK_MIN_TRIANGLES,
            cpu_below_triangles: CPU_BELOW_TRIANGLES,
            cpu_repairs: 0,
            packed_uploads: 0,
            pending_hint: None,
            gpu_remaps: 0,
            last_boundary_uses: None,
            derived_diagnoses: 0,
            declined_derivations: 0,
            derived_stitch_diagnoses: 0,
            derive_near_divisor: DERIVE_NEAR_DIVISOR,
            derive_near_floor: DERIVE_NEAR_FLOOR,
            verify_hints: false,
            hint_mismatches: 0,
        })
    }
}

fn entry_index(name: &str) -> usize {
    ENTRIES
        .iter()
        .position(|(entry, _)| *entry == name)
        .expect("known repair entry point")
}

/// Per-triangle f64 scalars the CPU computes while the GPU runs.
struct Scalars {
    degenerate_triangles: usize,
    signed_volume: f64,
    geometry: RepairGeometryDiagnostics,
}

/// The f64 area and volume terms, the f32-area degenerate count and the
/// area extremes. The exact zero-area triangles come from the GPU classes
/// ([`count_exact_degenerate`]). `terms` is reused scratch.
fn host_scalars(mesh: &Mesh, terms: &mut Vec<[f64; 2]>) -> Scalars {
    const CHUNK: usize = 8192;
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    terms.resize(triangles.len(), [0.0; 2]);
    // Per chunk: the (volume, area) terms into `terms`, and the area minimum
    // and maximum (areas are never -0.0, so f64 min/max are order free) and
    // the f32-area degenerate count.
    let evaluate = |(chunk, out): (&[[u32; 3]], &mut [[f64; 2]])| {
        let mut minimum = f64::INFINITY;
        let mut maximum = 0.0_f64;
        let mut degenerate = 0usize;
        for (&[a, b, c], slot) in chunk.iter().zip(out.iter_mut()) {
            let area = triangle_area(
                vertices[a as usize],
                vertices[b as usize],
                vertices[c as usize],
            );
            *slot = [triangle_volume_term(mesh, a, b, c), area];
            minimum = minimum.min(area);
            maximum = maximum.max(area);
            degenerate += usize::from(triangle_is_degenerate(mesh, [a, b, c]));
        }
        (minimum, maximum, degenerate)
    };
    let combine = |left: (f64, f64, usize), right: (f64, f64, usize)| {
        (left.0.min(right.0), left.1.max(right.1), left.2 + right.2)
    };
    let identity = (f64::INFINITY, 0.0_f64, 0usize);
    #[cfg(not(target_arch = "wasm32"))]
    let (minimum_triangle_area, maximum_triangle_area, degenerate_triangles) = {
        use rayon::prelude::*;
        triangles
            .par_chunks(CHUNK)
            .zip(terms.par_chunks_mut(CHUNK))
            .map(evaluate)
            .reduce(|| identity, combine)
    };
    #[cfg(target_arch = "wasm32")]
    let (minimum_triangle_area, maximum_triangle_area, degenerate_triangles) = triangles
        .chunks(CHUNK)
        .zip(terms.chunks_mut(CHUNK))
        .map(evaluate)
        .fold(identity, combine);
    // The CPU's sequential f64 accumulations, in source order.
    let mut signed_volume = 0.0_f64;
    let mut surface_area = 0.0_f64;
    for &[volume, area] in terms.iter() {
        signed_volume += volume;
        surface_area += area;
    }
    let bounds = mesh.bounds();
    Scalars {
        degenerate_triangles,
        signed_volume,
        geometry: RepairGeometryDiagnostics {
            surface_area,
            minimum_triangle_area: if minimum_triangle_area.is_finite() {
                minimum_triangle_area
            } else {
                0.0
            },
            maximum_triangle_area,
            bounds_min: bounds.min.to_array(),
            bounds_max: bounds.max.to_array(),
        },
    }
}

impl Scalars {
    /// Placeholder values of a counts-only diagnosis (never reported).
    fn unset() -> Self {
        Scalars {
            degenerate_triangles: 0,
            signed_volume: 0.0,
            geometry: RepairGeometryDiagnostics::default(),
        }
    }
}

/// Writes the host scalar fields into `diagnostics`.
fn set_scalars(diagnostics: &mut MeshRepairDiagnostics, scalars: Scalars) {
    diagnostics.topology.degenerate_triangles = scalars.degenerate_triangles;
    diagnostics.topology.signed_volume = scalars.signed_volume;
    diagnostics.geometry = scalars.geometry;
}

/// The exact zero-area triangle count (`a == b || b == c || c == a ||
/// collinear3`, the CPU's `exact_degenerate_triangles`) from the GPU's
/// packed classes (2 bits per triangle, 16 per word): certified classes
/// are counted, undecided triangles are decided by the CPU's own predicate.
/// Lanes past the last triangle are 0.
fn count_exact_degenerate(mesh: &Mesh, words: &[u32]) -> (usize, usize) {
    const LOW: u32 = 0x5555_5555;
    let count_word = |(index, &word): (usize, &u32)| -> (usize, usize) {
        if word == 0 {
            return (0, 0);
        }
        let mut count = (word & !(word >> 1) & LOW).count_ones() as usize;
        let mut undecided = (word >> 1) & !word & LOW;
        let host = undecided.count_ones() as usize;
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize / 2;
            undecided &= undecided - 1;
            let triangle = index * CLASSES_PER_WORD + lane;
            count += usize::from(exact_triangle_is_degenerate(mesh, triangle));
        }
        (count, host)
    };
    let add = |left: (usize, usize), right: (usize, usize)| (left.0 + right.0, left.1 + right.1);
    #[cfg(not(target_arch = "wasm32"))]
    let counts = {
        use rayon::prelude::*;
        words.par_iter().enumerate().with_min_len(4096).map(count_word).reduce(|| (0, 0), add)
    };
    #[cfg(target_arch = "wasm32")]
    let counts = words.iter().enumerate().map(count_word).fold((0, 0), add);
    debug_assert!(CLASS_DEGENERATE == 1 && CLASS_UNDECIDED == 2);
    counts
}

/// The CPU `disconnected_vertex_fans` test for the listed vertices only.
fn host_disconnected_fans(mesh: &Mesh, vertices: &[u32]) -> usize {
    if vertices.is_empty() {
        return 0;
    }
    // A bit per vertex marks the listed ones (`vertices` is ascending, so
    // a hit finds its index by binary search).
    debug_assert!(vertices.windows(2).all(|pair| pair[0] <= pair[1]));
    let mut listed = vec![0_u64; mesh.vertex_count().div_ceil(64)];
    for &vertex in vertices {
        listed[vertex as usize / 64] |= 1 << (vertex % 64);
    }
    // The incident triangles of the listed vertices, ascending (chunks of
    // the scan concatenate in triangle order).
    let scan = |(chunk, triangles): (usize, &[[u32; 3]])| {
        let mut hits = Vec::new();
        for (offset, indices) in triangles.iter().enumerate() {
            for &vertex in indices {
                if listed[vertex as usize / 64] >> (vertex % 64) & 1 != 0 {
                    let index = vertices.partition_point(|&other| other < vertex) as u32;
                    hits.push((index, (chunk * FAN_SCAN_CHUNK + offset) as u32));
                }
            }
        }
        hits
    };
    #[cfg(not(target_arch = "wasm32"))]
    let parts: Vec<Vec<(u32, u32)>> = {
        use rayon::prelude::*;
        mesh.triangles().par_chunks(FAN_SCAN_CHUNK).enumerate().map(scan).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let parts: Vec<Vec<(u32, u32)>> =
        mesh.triangles().chunks(FAN_SCAN_CHUNK).enumerate().map(scan).collect();
    let mut incidents = vec![Vec::<u32>::new(); vertices.len()];
    for (index, triangle) in parts.into_iter().flatten() {
        incidents[index as usize].push(triangle);
    }
    let mut disconnected = 0;
    for (&vertex, triangles) in vertices.iter().zip(&incidents) {
        if triangles.len() <= 1 {
            continue;
        }
        // Two incident triangles are adjacent across edge (vertex, other)
        // exactly when both contain `other`.
        let mut set = triangles.clone();
        set.sort_unstable();
        set.dedup();
        let mut by_other = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for &triangle in &set {
            for other in mesh.triangles()[triangle as usize] {
                if other != vertex {
                    let list = by_other.entry(other).or_default();
                    if list.last() != Some(&triangle) {
                        list.push(triangle);
                    }
                }
            }
        }
        let mut reached = std::collections::BTreeSet::new();
        let mut stack = vec![triangles[0]];
        while let Some(triangle) = stack.pop() {
            if !reached.insert(triangle) {
                continue;
            }
            for other in mesh.triangles()[triangle as usize] {
                if other == vertex {
                    continue;
                }
                for &neighbor in &by_other[&other] {
                    if !reached.contains(&neighbor) {
                        stack.push(neighbor);
                    }
                }
            }
        }
        disconnected += usize::from(reached.len() != set.len());
    }
    disconnected
}

/// Phase timings of one diagnosis on stderr when `CRATER_TRACE_REPAIR`
/// is set (native only).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct Trace {
    #[cfg(not(target_arch = "wasm32"))]
    clock: Option<(std::time::Instant, std::time::Instant)>,
    line: String,
}

impl Trace {
    fn new(enabled: bool) -> Self {
        #[cfg(target_arch = "wasm32")]
        let _ = enabled;
        Trace {
            #[cfg(not(target_arch = "wasm32"))]
            clock: enabled.then(|| (std::time::Instant::now(), std::time::Instant::now())),
            line: String::new(),
        }
    }

    fn mark(&mut self, phase: &str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, last)) = &mut self.clock {
            let now = std::time::Instant::now();
            self.line += &format!(" {phase} {:.3}", (now - *last).as_secs_f64() * 1e3);
            *last = now;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = phase;
    }

    fn print(self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((start, _)) = self.clock {
            eprintln!(
                "repair trace:{} total {:.3}",
                self.line,
                start.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}

/// Clears a mapping on drop unless the map callback reported a failure, so
/// no error path leaves the staging buffer mapped or with a pending map.
struct MapGuard<'a> {
    buffer: &'a wgpu::Buffer,
    armed: bool,
}

impl Drop for MapGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.buffer.unmap();
        }
    }
}

/// Maps `size` bytes of `buffer` after `submission`, decodes them and
/// unmaps on every path.
async fn map_read<R>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    decode: impl FnOnce(&[u8]) -> R,
) -> Result<R, GpuMeshAssetError> {
    let size = size.max(4);
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    let fired = Arc::new(AtomicBool::new(false));
    let flag = fired.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        flag.store(true, Ordering::Release);
        let _ = sender.send(result);
    });
    let mut guard = MapGuard {
        buffer,
        armed: true,
    };
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled_until(submission, || fired.load(Ordering::Acquire)).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, &fired);
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("repair map callback dropped".into()))?;
    if let Err(error) = mapped {
        guard.armed = false;
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let view = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    let result = decode(&view[..size as usize]);
    drop(view);
    drop(guard);
    device.check_device()?;
    Ok(result)
}

/// Copies `words` u32 of `source` starting at word `offset` to the host.
async fn read_words(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    offset: usize,
    words: usize,
) -> Result<Vec<u32>, GpuMeshAssetError> {
    if words == 0 {
        return Ok(Vec::new());
    }
    let bytes = words as u64 * 4;
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute repair list readback"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, offset as u64 * 4, &readback, 0, bytes);
    let submission = device.raw_queue().submit([encoder.finish()]);
    map_read(device, &readback, bytes, Some(submission), |bytes| {
        bytemuck::pod_collect_to_vec(bytes)
    })
    .await
}

/// A submitted GPU diagnosis. [`Self::wait_resident`] stops at the fence
/// with every result still on the GPU; [`Self::download`] emits the complete
/// [`MeshRepairDiagnostics`] to the host.
pub struct GpuRepairDiagnosis<'a> {
    repair: &'a mut GpuMeshRepair,
    mesh: Mesh,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    submission: Option<wgpu::SubmissionIndex>,
    trace: Trace,
}

impl GpuMeshRepair {
    pub fn device(&self) -> &GpuMeshDevice {
        &self.device
    }

    /// Whole-mesh diagnoses run on the GPU and answered from the cache.
    pub fn diagnosis_counts(&self) -> (usize, usize) {
        (self.gpu_diagnoses, self.cached_diagnoses)
    }

    /// Complete host diagnoses from empty input or GPU table overflow.
    #[cfg(target_arch = "wasm32")]
    #[doc(hidden)]
    pub fn cpu_diagnosis_count(&self) -> usize {
        self.cpu_diagnoses
    }

    /// Irregular fans of the last diagnosis decided by the host.
    pub fn host_fan_decisions(&self) -> usize {
        self.host_fans
    }

    /// Self-intersection pairs of the last diagnosis decided by the host's
    /// exact predicates (`usize::MAX` when the CPU diagnosis ran instead).
    pub fn host_pair_decisions(&self) -> usize {
        self.host_pairs
    }

    /// Forgets the resident input so the next call uploads its whole mesh
    /// (for host-facing timings).
    pub fn forget_resident(&mut self) {
        if let Some(resources) = &mut self.resources {
            resources.resident = None;
        }
    }

    /// Uploads `mesh` (only the changed suffix when a mesh is resident) so a
    /// later diagnosis of it starts at the GPU work.
    pub fn prepare(&mut self, mesh: &Mesh) -> GpuMeshRepairResult<()> {
        self.device.check_device()?;
        self.ensure_resources(mesh.vertex_count(), mesh.triangle_count())?;
        if let Some(before) = self.upload(mesh, &mut Trace::new(false)) {
            let mut encoder = self
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute repair upload"),
                });
            self.encode_before(&mut encoder, &before);
            self.device.raw_queue().submit([encoder.finish()]);
        }
        Ok(())
    }

    fn ensure_resources(&mut self, vertices: usize, triangles: usize) -> GpuMeshRepairResult<()> {
        if let Some(resources) = &self.resources
            && resources.vertex_capacity >= vertices
            && resources.triangle_capacity >= triangles
        {
            return Ok(());
        }
        // Grow with headroom for appended hole caps.
        let vertex_capacity = vertices.max(16) + vertices / 64;
        let triangle_capacity = triangles.max(16) + triangles / 64;
        if vertex_capacity >= i32::MAX as usize || 3 * triangle_capacity >= i32::MAX as usize {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let corners = 3 * triangle_capacity;
        let list_capacity = corners.max(vertex_capacity).min(LIST_CAPACITY);
        let limits = self.device.raw_limits();
        let binding_limit =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let si = si_sizes(triangle_capacity, binding_limit);
        let scan_words = scan_levels(vertex_capacity).1.max(scan_levels(si.grid_slots).1);
        let fill_words = vertex_capacity.max(si.grid_slots);
        let sizes = [
            ("repair positions", vertex_capacity as u64 * 12),
            ("repair triangles", triangle_capacity as u64 * 12),
            ("repair edge table", edge_slots(corners) as u64 * 8),
            ("repair corner slots", corners as u64 * 4),
            ("repair incidence", corners as u64 * 4),
            ("repair weld table", table_slots(vertex_capacity) as u64 * 4),
            ("repair triangle table", table_slots(triangle_capacity) as u64 * 4),
            ("repair boundary list", list_capacity.max(HEAD) as u64 * 12),
            ("repair triangle bounds", triangle_capacity as u64 * 32),
            ("repair grid entries", si.entry_capacity as u64 * 8),
            ("repair contact pairs", si.pair_capacity as u64 * 20),
            ("repair scan", scan_words as u64 * 4),
            ("repair fill", fill_words as u64 * 4),
        ];
        for (resource, bytes) in sizes {
            if bytes > binding_limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit: binding_limit,
                }
                .into());
            }
        }
        let device = self.device.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let buffers = Buffers {
            params: buffer(
                "BoolCompute repair parameters",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            positions: buffer("BoolCompute repair positions", sizes[0].1, storage | copy),
            triangles: buffer("BoolCompute repair triangles", sizes[1].1, storage | copy),
            edge_pairs: buffer("BoolCompute repair edge pairs", sizes[2].1, storage | copy),
            edge_counts: buffer("BoolCompute repair edge counts", sizes[2].1, storage | copy),
            corner_slot: buffer("BoolCompute repair corner slots", sizes[3].1, storage | copy),
            counters: buffer(
                "BoolCompute repair status",
                STATUS_WORDS as u64 * 4,
                storage | copy,
            ),
            scan: buffer("BoolCompute repair scan", sizes[11].1, storage | copy),
            incident: buffer("BoolCompute repair incidence", sizes[4].1, storage | copy),
            fill: buffer("BoolCompute repair incidence fill", sizes[12].1, storage | copy),
            weld_table: buffer("BoolCompute repair weld table", sizes[5].1, storage | copy),
            reps: buffer(
                "BoolCompute repair representatives",
                vertex_capacity as u64 * 4,
                storage | copy,
            ),
            triangle_table: buffer("BoolCompute repair triangle table", sizes[6].1, storage | copy),
            triangle_slot: buffer(
                "BoolCompute repair triangle slots",
                triangle_capacity as u64 * 4,
                storage | copy,
            ),
            boundary_out: buffer("BoolCompute repair boundary uses", sizes[7].1, storage | copy),
            duplicate_out: buffer(
                "BoolCompute repair duplicates",
                list_capacity.max(HEAD) as u64 * 8,
                storage | copy,
            ),
            irregular_out: buffer(
                "BoolCompute repair irregular fans",
                list_capacity.max(HEAD) as u64 * 4,
                storage | copy,
            ),
            bounds: buffer("BoolCompute repair triangle bounds", sizes[8].1, storage | copy),
            entries: buffer("BoolCompute repair grid entries", sizes[9].1, storage | copy),
            pair_out: buffer("BoolCompute repair contact pairs", sizes[10].1, storage | copy),
            classes: buffer(
                "BoolCompute repair degenerate classes",
                class_words(triangle_capacity) as u64 * 4,
                storage | copy,
            ),
            classify_params: buffer(
                "BoolCompute repair class parameters",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            staging: buffer(
                "BoolCompute repair status readback",
                (head_layout().words + class_words(triangle_capacity)) as u64 * 4,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
        };
        self.resources = Some(Resources {
            vertex_capacity,
            triangle_capacity,
            buffers,
            passes: None,
            classify: None,
            resident: None,
            remap: None,
            packed: None,
        });
        Ok(())
    }

    /// Writes the positions and triangles of `mesh`, skipping an unchanged
    /// prefix of the resident mesh. The prefix comes from the pipeline's
    /// statement about `mesh` when it made one for exactly these two meshes
    /// (see [`UploadHint`]), otherwise from comparing them. Returns a pass
    /// that must run in the next submission, before anything reads the
    /// resident triangles.
    fn upload(&mut self, mesh: &Mesh, trace: &mut Trace) -> Option<BeforePass> {
        let hint = self.pending_hint.take();
        let resources = self.resources.as_mut().expect("resources allocated");
        let queue = self.device.raw_queue();
        let resident = match &resources.resident {
            Some(resident) if resident.same_data(mesh) => return None,
            resident => resident.clone(),
        };
        let mut before = None;
        let hint = hint.filter(|hint| {
            resident.as_ref().is_some_and(|resident| {
                resident.same_data(&hint.previous)
                    && mesh.same_data(&hint.next)
                    && hint.fits(resident, mesh)
            })
        });
        // Positions compare by their bits (-0.0 and 0.0 differ).
        let compared = |resident: &Mesh| {
            (
                common_prefix(
                    bytemuck::cast_slice::<[f32; 3], [u32; 3]>(resident.vertices()),
                    bytemuck::cast_slice::<[f32; 3], [u32; 3]>(mesh.vertices()),
                ),
                common_prefix(resident.triangles(), mesh.triangles()),
            )
        };
        let (vertex_start, mut triangle_start, old_to_new) = match (&resident, hint) {
            (Some(resident), Some(hint)) => {
                debug_assert!(hint.holds(resident, mesh));
                if self.verify_hints && !hint.holds(resident, mesh) {
                    self.hint_mismatches += 1;
                    let (vertices, triangles) = compared(resident);
                    (vertices, triangles, None)
                } else {
                    (hint.equal_vertices, hint.equal_triangles, hint.old_to_new)
                }
            }
            (Some(resident), None) => {
                let (vertices, triangles) = compared(resident);
                (vertices, triangles, None)
            }
            (None, _) => (0, 0, None),
        };
        trace.mark("up:prefix");
        if vertex_start < mesh.vertex_count() {
            queue.write_buffer(
                &resources.buffers.positions,
                vertex_start as u64 * 12,
                bytemuck::cast_slice(&mesh.vertices()[vertex_start..]),
            );
        }
        trace.mark("up:positions");
        // After a stitch: send the vertex map and renumber the resident
        // triangles on the GPU when that moves fewer bytes than the
        // triangles; otherwise compare and send them.
        let mut renumbered = false;
        if let (Some(old_to_new), Some(resident)) = (&old_to_new, &resident) {
            let corners = (mesh.triangle_count() - triangle_start) as u64 * 3;
            let base = old_to_new
                .iter()
                .enumerate()
                .position(|(vertex, &mapped)| vertex as u64 != u64::from(mapped));
            match base {
                // The identity map: the triangles are unchanged.
                None => renumbered = true,
                // Bytes: 4 per mapped vertex against 4 per corner (u64,
                // wasm32 safe).
                Some(base) if ((old_to_new.len() - base) as u64) < corners => {
                    if let Ok((x, y)) =
                        dispatch(self.device.raw_limits(), corners.div_ceil(256) as usize)
                    {
                        let device = self.device.raw_device();
                        let (map, params) = resources.remap.get_or_insert_with(|| {
                            // The map never exceeds the resident vertex count.
                            let map = device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("BoolCompute repair stitch vertex map"),
                                size: (resources.vertex_capacity.max(1) as u64) * 4,
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                            let params = device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("BoolCompute repair stitch remap parameters"),
                                size: 16,
                                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                            (map, params)
                        });
                        queue.write_buffer(map, 0, bytemuck::cast_slice(&old_to_new[base..]));
                        // Corners fit u32: the triangle buffer holds them as
                        // u32 words within the device's buffer size.
                        let first = triangle_start as u64 * 3;
                        let words = [first as u32, corners as u32, base as u32, x];
                        queue.write_buffer(params, 0, bytemuck::cast_slice(&words));
                        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("BoolCompute repair stitch remap bind group"),
                            layout: &self.remap.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: params.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: resources.buffers.triangles.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: map.as_entire_binding(),
                                },
                            ],
                        });
                        before = Some(BeforePass {
                            unpack: false,
                            bind_group,
                            dispatch: (x, y),
                        });
                        self.gpu_remaps += 1;
                        renumbered = true;
                    }
                }
                Some(_) => {}
            }
            if !renumbered {
                triangle_start = common_prefix(resident.triangles(), mesh.triangles());
            }
        }
        if !renumbered && triangle_start < mesh.triangle_count() {
            // Three 21-bit indices in two words instead of three: a third
            // fewer bytes over the link, unpacked on the GPU.
            let count = mesh.triangle_count() - triangle_start;
            let mut packed = false;
            if count >= self.pack_min_triangles
                && mesh.vertex_count() <= 1 << PACK_INDEX_BITS
                && let Ok((x, y)) = dispatch(self.device.raw_limits(), count.div_ceil(256))
                && let Some(size) = wgpu::BufferSize::new(count as u64 * 8)
            {
                let device = self.device.raw_device();
                let (words, params) = resources.packed.get_or_insert_with(|| {
                    let words = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute repair packed triangles"),
                        size: (resources.triangle_capacity.max(1) as u64) * 8,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let params = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute repair unpack parameters"),
                        size: 16,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    (words, params)
                });
                // Packed straight into the staging memory of the write, on
                // this thread (the host's other work has the pool).
                if let Some(mut view) = queue.write_buffer_with(words, 0, size) {
                    let (packed_words, _) = view.slice(..).into_chunks::<8>();
                    packed_words.write_iter(
                        mesh.triangles()[triangle_start..]
                            .iter()
                            .map(|&triangle| pack_triangle(triangle)),
                    );
                    drop(view);
                    let parameters = [triangle_start as u32, count as u32, 0, x];
                    queue.write_buffer(params, 0, bytemuck::cast_slice(&parameters));
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("BoolCompute repair unpack bind group"),
                        layout: &self.unpack.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: resources.buffers.triangles.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: words.as_entire_binding(),
                            },
                        ],
                    });
                    before = Some(BeforePass {
                        unpack: true,
                        bind_group,
                        dispatch: (x, y),
                    });
                    self.packed_uploads += 1;
                    packed = true;
                }
            }
            if !packed {
                queue.write_buffer(
                    &resources.buffers.triangles,
                    triangle_start as u64 * 12,
                    bytemuck::cast_slice(&mesh.triangles()[triangle_start..]),
                );
            }
        }
        resources.resident = Some(mesh.clone());
        before
    }

    /// Encodes the pass an upload left to run before anything reads the
    /// resident triangles.
    fn encode_before(&self, encoder: &mut wgpu::CommandEncoder, before: &BeforePass) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if before.unpack { "unpack_triangles" } else { "remap_corners" }),
            timestamp_writes: None,
        });
        pass.set_pipeline(if before.unpack { &self.unpack } else { &self.remap });
        pass.set_bind_group(0, &before.bind_group, &[]);
        pass.dispatch_workgroups(before.dispatch.0, before.dispatch.1, 1);
    }

    /// Uploads that renumbered the resident triangles on the GPU after a
    /// stitch instead of re-sending them.
    pub fn gpu_remap_count(&self) -> usize {
        self.gpu_remaps
    }

    /// Triangle uploads sent as two words per triangle and unpacked on the
    /// GPU.
    pub fn packed_upload_count(&self) -> usize {
        self.packed_uploads
    }

    /// `repair` and `repair_flat` run meshes with fewer triangles than this
    /// on the CPU pipeline (0: every repair diagnoses on the GPU).
    #[doc(hidden)]
    pub fn set_cpu_below_triangles(&mut self, triangles: usize) {
        self.cpu_below_triangles = triangles;
    }

    /// The triangle count below which a repair runs on the CPU pipeline.
    #[doc(hidden)]
    pub fn cpu_below_triangles(&self) -> usize {
        self.cpu_below_triangles
    }

    /// Repairs that ran on the CPU pipeline because the mesh was small.
    pub fn cpu_repair_count(&self) -> usize {
        self.cpu_repairs
    }

    /// The least number of triangles of an upload that is sent packed (for
    /// tests: 1 packs every upload whose vertex indices fit).
    #[doc(hidden)]
    pub fn set_pack_min_triangles(&mut self, triangles: usize) {
        self.pack_min_triangles = triangles.max(1);
    }

    /// Counts-only diagnoses that a repair derived on the host from the
    /// diagnosis before its duplicate removal, instead of a whole-mesh GPU
    /// diagnosis.
    pub fn derived_diagnosis_count(&self) -> usize {
        self.derived_diagnoses
    }

    /// Of [`Self::derived_diagnosis_count`], the diagnoses of a stitched
    /// candidate derived from the diagnosis before the stitch.
    pub fn derived_stitch_diagnosis_count(&self) -> usize {
        self.derived_stitch_diagnoses
    }

    /// Derivations of the diagnosis after duplicate removal that were
    /// declined, so that the whole-mesh GPU diagnosis ran instead (too many
    /// triangles touch a removed one, see [`Self::set_derive_cutoff`]).
    pub fn declined_derivation_count(&self) -> usize {
        self.declined_derivations
    }

    /// The diagnosis after duplicate removal is derived only while at most
    /// `max(floor, triangles / divisor)` triangles touch a removed one; a
    /// `divisor` of 0 lifts the cutoff (for tests and screens).
    #[doc(hidden)]
    pub fn set_derive_cutoff(&mut self, divisor: usize, floor: usize) {
        self.derive_near_divisor = divisor;
        self.derive_near_floor = floor;
    }

    /// The cutoff of [`Self::set_derive_cutoff`] as (divisor, floor).
    #[doc(hidden)]
    pub fn derive_cutoff(&self) -> (usize, usize) {
        (self.derive_near_divisor, self.derive_near_floor)
    }

    /// Checks every upload hint of the repair pipeline against the exact
    /// comparison of both meshes, and every derived diagnosis against the
    /// whole-mesh GPU diagnosis, counting failures in
    /// [`Self::hint_mismatch_count`] (and using the checked value). For
    /// tests: it costs what the hints save.
    #[doc(hidden)]
    pub fn set_hint_verification(&mut self, verify: bool) {
        self.verify_hints = verify;
    }

    /// Hints and derived diagnoses that failed the check of
    /// [`Self::set_hint_verification`].
    #[doc(hidden)]
    pub fn hint_mismatch_count(&self) -> usize {
        self.hint_mismatches
    }

    fn build_passes(&mut self, vertex_count: usize, triangle_count: usize) -> GpuMeshRepairResult<()> {
        let resources = self.resources.as_mut().expect("resources allocated");
        if let Some((v, t, _)) = &resources.passes
            && *v == vertex_count
            && *t == triangle_count
        {
            return Ok(());
        }
        let limits = self.device.raw_limits().clone();
        let device = self.device.raw_device();
        let corners = 3 * triangle_count;
        let bind = |entry: usize, buffers: &Buffers, uniform: Option<&wgpu::Buffer>| {
            let (_, bindings) = ENTRIES[entry];
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: if binding == 18 {
                        uniform.expect("pass parameters").as_entire_binding()
                    } else {
                        buffers.binding(binding).as_entire_binding()
                    },
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute GPU mesh repair bind group"),
                layout: &self.pipelines[entry].get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let buffers = &resources.buffers;
        let corner_groups = dispatch(&limits, corners.div_ceil(WORKGROUP))?;
        let vertex_groups = dispatch(&limits, vertex_count.div_ceil(WORKGROUP))?;
        let triangle_groups = dispatch(&limits, triangle_count.div_ceil(WORKGROUP))?;
        let uniform = |bytes: &[u8]| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute repair pass parameters"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.device.raw_queue().write_buffer(&buffer, 0, bytes);
            buffer
        };
        let scan_uniforms = |count: usize| -> Vec<((usize, usize, usize), wgpu::Buffer)> {
            scan_levels(count)
                .0
                .into_iter()
                .map(|level| {
                    let (base, parent, count) = level;
                    let buffer = uniform(bytemuck::bytes_of(&ScanParams {
                        base: base as u32,
                        parent: parent as u32,
                        count: count as u32,
                        pad: 0,
                    }));
                    (level, buffer)
                })
                .collect()
        };
        let mut passes = Vec::new();
        let mut si_passes = Vec::new();
        let mut grid_passes = Vec::new();
        let pass = |list: &mut Vec<Pass>, name: &str, params: Option<&wgpu::Buffer>, groups| {
            let pipeline = entry_index(name);
            list.push(Pass {
                pipeline,
                bind_group: bind(pipeline, buffers, params),
                dispatch: groups,
            });
        };
        let scan = |list: &mut Vec<Pass>, count: usize| -> GpuMeshRepairResult<()> {
            let levels = scan_uniforms(count);
            for ((_, _, count), params) in &levels {
                pass(list, "scan_local", Some(params), dispatch(&limits, count.div_ceil(SCAN_BLOCK))?);
            }
            for ((_, _, count), params) in levels.iter().rev().skip(1) {
                pass(list, "scan_add", Some(params), dispatch(&limits, count.div_ceil(WORKGROUP))?);
            }
            Ok(())
        };
        pass(&mut passes, "corner_insert", None, corner_groups);
        pass(&mut passes, "edge_classify", None, corner_groups);
        scan(&mut passes, vertex_count)?;
        pass(&mut passes, "fan_scatter", None, corner_groups);
        pass(&mut passes, "fan_check", None, vertex_groups);
        pass(&mut passes, "weld_insert", None, vertex_groups);
        pass(&mut passes, "weld_resolve", None, vertex_groups);
        pass(&mut passes, "duplicate_insert", None, triangle_groups);
        pass(&mut passes, "duplicate_resolve", None, triangle_groups);
        // Self-intersections: bounds, then the hash grid.
        let binding_limit =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let si = si_sizes(triangle_count, binding_limit);
        pass(&mut si_passes, "si_bounds", None, triangle_groups);
        pass(&mut grid_passes, "si_cell", None, (1, 1));
        pass(&mut grid_passes, "grid_count", None, triangle_groups);
        scan(&mut grid_passes, si.grid_slots)?;
        pass(&mut grid_passes, "grid_scatter", None, triangle_groups);
        pass(
            &mut grid_passes,
            "grid_pairs",
            None,
            dispatch(&limits, si.entry_capacity.div_ceil(WORKGROUP))?,
        );
        // The exact zero-area classes, 16 triangles per invocation, on the
        // resident positions (read as raw bits) and triangles.
        let words = class_words(triangle_count);
        let class_groups = dispatch(&limits, words.div_ceil(WORKGROUP))?;
        let class_params: [u32; 4] = [triangle_count as u32, words as u32, 0, 0];
        self.device.raw_queue().write_buffer(
            &buffers.classify_params,
            0,
            bytemuck::cast_slice(&class_params),
        );
        let classify_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute repair degenerate classes"),
            layout: &self.classify.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffers.classify_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffers.positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers.triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buffers.classes.as_entire_binding(),
                },
            ],
        });
        let resources = self.resources.as_mut().expect("resources allocated");
        resources.passes = Some((vertex_count, triangle_count, [passes, si_passes, grid_passes]));
        resources.classify = Some((classify_group, class_groups, words));
        Ok(())
    }

    fn params(&self, mesh: &Mesh) -> Params {
        self.params_for(mesh.vertex_count(), mesh.triangle_count())
    }

    fn params_for(&self, vertex_count: usize, triangle_count: usize) -> Params {
        let resources = self.resources.as_ref().expect("resources allocated");
        let corners = 3 * triangle_count;
        let si = self.si_sizes(triangle_count);
        Params {
            vertex_count: vertex_count as u32,
            triangle_count: triangle_count as u32,
            corner_count: corners as u32,
            edge_slots: edge_slots(corners) as u32,
            weld_mask: table_slots(vertex_count) as u32 - 1,
            triangle_mask: table_slots(triangle_count) as u32 - 1,
            list_capacity: (3 * resources.triangle_capacity)
                .max(resources.vertex_capacity)
                .min(LIST_CAPACITY) as u32,
            sort_count: triangle_count as u32,
            grid_mask: si.grid_slots as u32 - 1,
            entry_capacity: si.entry_capacity as u32,
            pair_capacity: si.pair_capacity as u32,
            pad1: 0,
        }
    }

    fn si_sizes(&self, triangles: usize) -> SiSizes {
        let limits = self.device.raw_limits();
        si_sizes(
            triangles,
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size),
        )
    }

    /// Uploads (when changed) and submits the GPU diagnosis of `mesh`, after
    /// the size checks of `diagnose_mesh_repair`.
    pub fn submit_diagnosis(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<GpuRepairDiagnosis<'_>> {
        limit("vertices", mesh.vertex_count(), limits.max_vertices)?;
        limit("triangles", mesh.triangle_count(), limits.max_triangles)?;
        checked_u32(mesh.vertex_count())?;
        checked_u32(mesh.triangle_count())?;
        self.submit_unchecked(mesh, policy, limits)
    }

    fn submit_unchecked(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<GpuRepairDiagnosis<'_>> {
        self.device.check_device()?;
        let mut trace = Trace::new(self.trace);
        let submission = if mesh.triangle_count() == 0 {
            None
        } else {
            self.ensure_resources(mesh.vertex_count(), mesh.triangle_count())?;
            let before = self.upload(mesh, &mut trace);
            trace.mark("upload");
            if let Err(error) = self.build_passes(mesh.vertex_count(), mesh.triangle_count()) {
                // The pass the upload left will not run, so the triangles
                // on the GPU are not those of `mesh`.
                if before.is_some() {
                    self.forget_resident();
                }
                return Err(error);
            }
            trace.mark("passes");
            let params = self.params(mesh);
            let resources = self.resources.as_ref().expect("resources allocated");
            let b = &resources.buffers;
            let queue = self.device.raw_queue();
            queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&params));
            let mut encoder =
                self.device
                    .raw_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU mesh repair diagnosis"),
                    });
            if let Some(before) = &before {
                self.encode_before(&mut encoder, before);
            }
            let corners = 3 * mesh.triangle_count() as u64;
            let vertices = mesh.vertex_count() as u64;
            encoder.clear_buffer(&b.edge_pairs, 0, Some(u64::from(params.edge_slots) * 8));
            encoder.clear_buffer(&b.edge_counts, 0, Some(u64::from(params.edge_slots) * 8));
            encoder.clear_buffer(&b.counters, 0, None);
            encoder.clear_buffer(&b.scan, 0, Some(vertices * 4));
            encoder.clear_buffer(&b.fill, 0, Some(vertices * 4));
            encoder.clear_buffer(
                &b.weld_table,
                0,
                Some((u64::from(params.weld_mask) + 1) * 4),
            );
            encoder.clear_buffer(
                &b.triangle_table,
                0,
                Some((u64::from(params.triangle_mask) + 1) * 4),
            );
            let _ = corners;
            let (_, _, [passes, si_passes, grid_passes]) =
                resources.passes.as_ref().expect("passes built");
            let run = |encoder: &mut wgpu::CommandEncoder, steps: &[Pass]| {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU mesh repair"),
                    timestamp_writes: None,
                });
                for step in steps {
                    pass.set_pipeline(&self.pipelines[step.pipeline]);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            };
            run(&mut encoder, passes);
            let layout = head_layout();
            // The exact zero-area classes ride in the same readback, after
            // the head layout.
            let (classify_group, class_groups, words) =
                resources.classify.as_ref().expect("passes built");
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU repair degenerate classes"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.classify);
                pass.set_bind_group(0, classify_group, &[]);
                pass.dispatch_workgroups(class_groups.0, class_groups.1, 1);
            }
            encoder.copy_buffer_to_buffer(
                &b.classes,
                0,
                &b.staging,
                layout.words as u64 * 4,
                *words as u64 * 4,
            );
            let self_intersections = policy != SelfIntersectionPolicy::Disabled;
            if self_intersections {
                // The grid reuses the vertex scan and fill words.
                let slots = u64::from(params.grid_mask) + 1;
                run(&mut encoder, si_passes);
                encoder.clear_buffer(&b.scan, 0, Some(slots * 4));
                encoder.clear_buffer(&b.fill, 0, Some(slots * 4));
                run(&mut encoder, grid_passes);
                encoder.copy_buffer_to_buffer(
                    &b.pair_out,
                    0,
                    &b.staging,
                    layout.contacts as u64 * 4,
                    3 * HEAD as u64 * 4,
                );
                encoder.copy_buffer_to_buffer(
                    &b.pair_out,
                    3 * u64::from(params.pair_capacity) * 4,
                    &b.staging,
                    layout.ambiguous as u64 * 4,
                    2 * HEAD as u64 * 4,
                );
            }
            encoder.copy_buffer_to_buffer(&b.counters, 0, &b.staging, 0, STATUS_WORDS as u64 * 4);
            encoder.copy_buffer_to_buffer(
                &b.boundary_out,
                0,
                &b.staging,
                layout.boundary as u64 * 4,
                3 * HEAD as u64 * 4,
            );
            encoder.copy_buffer_to_buffer(
                &b.duplicate_out,
                0,
                &b.staging,
                layout.duplicates as u64 * 4,
                2 * HEAD as u64 * 4,
            );
            encoder.copy_buffer_to_buffer(
                &b.irregular_out,
                0,
                &b.staging,
                layout.irregular as u64 * 4,
                HEAD as u64 * 4,
            );
            Some(queue.submit([encoder.finish()]))
        };
        trace.mark("encode");
        Ok(GpuRepairDiagnosis {
            repair: self,
            mesh: mesh.clone(),
            policy,
            limits,
            submission,
            trace,
        })
    }

    /// The complete diagnosis (`diagnose_mesh_repair`) of `mesh`.
    pub async fn diagnose(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<MeshRepairDiagnostics> {
        self.submit_diagnosis(mesh, policy, limits)?.download().await
    }

    async fn diagnose_with_boundaries(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
        self.diagnose_with_boundaries_and(mesh, policy, limits, true, || ())
            .await
            .0
    }

    /// `diagnose_with_boundaries`, with the host work `host` run while the
    /// GPU diagnosis is in flight (after the submission, before the wait).
    /// With `scalars` false the host scalar fields (signed volume, geometry,
    /// f32-area degenerate count) are not computed and must not be read;
    /// every other field is exact.
    async fn diagnose_with_boundaries_and<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        scalars: bool,
        host: impl FnOnce() -> R + Send,
    ) -> (
        GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)>,
        R,
    ) {
        // A derived entry answers counts-only requests (and none while its
        // values are being verified).
        let verify = self.verify_hints;
        let usable = |entry: &Cached| !(entry.derived && (scalars || verify));
        if let Some(index) = self.cache.iter().position(|entry| {
            entry.policy == policy
                && entry.limits == limits
                && usable(entry)
                && entry.mesh.same_geometry(mesh)
        }) {
            self.cached_diagnoses += 1;
            // Equal geometry in other storage: the pipeline's later hints
            // name this mesh.
            if !self.cache[index].mesh.same_data(mesh) {
                self.cache[index].mesh = mesh.clone();
            }
            let host = if scalars && !self.cache[index].scalars {
                // A counts-only diagnosis of the same geometry: its scalar
                // fields depend on the mesh alone and are completed now.
                let mut terms = std::mem::take(&mut self.scalar_terms);
                let (values, host) = join_host(mesh.triangle_count(), || host_scalars(mesh, &mut terms), host);
                self.scalar_terms = terms;
                let entry = &mut self.cache[index];
                set_scalars(&mut entry.diagnostics, values);
                entry.scalars = true;
                host
            } else {
                host()
            };
            let entry = &self.cache[index];
            let result = Ok((entry.diagnostics.clone(), entry.boundary.clone()));
            return (result, host);
        }
        // The host's share (the f64 sums, serial in source order inside
        // `host_scalars`, and the caller's work) runs beside the upload and
        // the submission, and on while the GPU works.
        let with_scalars = scalars && mesh.triangle_count() != 0;
        let mut terms = std::mem::take(&mut self.scalar_terms);
        let host_side = || {
            if with_scalars {
                let (values, host) =
                    join_host(mesh.triangle_count(), || host_scalars(mesh, &mut terms), host);
                (Some(values), host)
            } else {
                (None, host())
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (pending, (values, host)) = {
            let this = &mut *self;
            join_host(
                mesh.triangle_count(),
                move || this.submit_unchecked(mesh, policy, limits),
                host_side,
            )
        };
        // No threads (and the GPU handles are not `Send`): one after the
        // other, the submission first.
        #[cfg(target_arch = "wasm32")]
        let (pending, (values, host)) = {
            let pending = self.submit_unchecked(mesh, policy, limits);
            (pending, host_side())
        };
        let pending = match pending {
            Ok(pending) => pending,
            Err(error) => {
                self.scalar_terms = terms;
                return (Err(error), host);
            }
        };
        pending.repair.scalar_terms = terms;
        let finished = pending.finish_submitted(values).await;
        (self.cache_finished(mesh, policy, limits, scalars, finished), host)
    }

    fn cache_finished(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        scalars: bool,
        finished: GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)>,
    ) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
        let boundary_uses = self.last_boundary_uses.take();
        let (diagnostics, boundary) = finished?;
        if self.verify_hints
            && let Some(index) = self
                .cache
                .iter()
                .position(|entry| entry.derived && entry.limits == limits && entry.mesh.same_data(mesh))
        {
            // The whole-mesh diagnosis of a mesh with a derived entry.
            let derived = self.cache.remove(index);
            if CertificateCounts::of(&derived.diagnostics) != CertificateCounts::of(&diagnostics)
                || !same_boundary(&derived.boundary, &boundary)
            {
                self.hint_mismatches += 1;
            }
        }
        if self.cache.len() >= 2 {
            self.cache.remove(0);
        }
        self.cache.push(Cached {
            mesh: mesh.clone(),
            policy,
            limits,
            diagnostics: diagnostics.clone(),
            boundary: boundary.clone(),
            scalars,
            boundary_uses,
            derived: false,
        });
        Ok((diagnostics, boundary))
    }

    /// [`crate::repair::repair_mesh`] with every whole-mesh diagnosis on the
    /// GPU; returns the same mesh and report, or the same error. A mesh with
    /// fewer triangles than [`Self::cpu_below_triangles`] (60,000 by
    /// default) runs the CPU pipeline instead, with the same result.
    pub async fn repair(
        &mut self,
        mesh: &Mesh,
        options: MeshRepairOptions,
    ) -> GpuMeshRepairResult<MeshRepairResult> {
        if mesh.triangle_count() < self.cpu_below_triangles {
            self.cpu_repairs += 1;
            return repair_mesh(mesh, options).map_err(GpuMeshRepairError::Repair);
        }
        self.cache.clear();
        self.pending_hint = None;
        let result = repair_mesh_with(mesh, options, self).await;
        self.cache.clear();
        self.pending_hint = None;
        result
    }

    /// [`crate::repair::repair_mesh_flat`] with every whole-mesh diagnosis
    /// on the GPU; returns the same mesh and flat report, or the same error.
    /// Small meshes run the CPU pipeline, as in [`Self::repair`].
    pub async fn repair_flat(
        &mut self,
        mesh: &Mesh,
        options: MeshRepairOptions,
    ) -> GpuMeshRepairResult<MeshRepairFlatResult> {
        if mesh.triangle_count() < self.cpu_below_triangles {
            self.cpu_repairs += 1;
            return repair_mesh_flat(mesh, options).map_err(GpuMeshRepairError::Repair);
        }
        self.cache.clear();
        self.pending_hint = None;
        let result = repair_mesh_flat_with(mesh, options, self).await;
        self.cache.clear();
        self.pending_hint = None;
        result
    }
}

fn si_sizes_for(device: &GpuMeshDevice, triangles: usize) -> SiSizes {
    let limits = device.raw_limits();
    si_sizes(
        triangles,
        u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size),
    )
}

fn common_prefix<T: PartialEq + Sync>(left: &[T], right: &[T]) -> usize {
    const CHUNK: usize = 16384;
    let length = left.len().min(right.len());
    let (left, right) = (&left[..length], &right[..length]);
    // The first differing chunk (in parallel on native targets), then the
    // exact element inside it.
    #[cfg(not(target_arch = "wasm32"))]
    let chunk = if length >= HOST_PARALLEL_MIN {
        use rayon::prelude::*;
        left.par_chunks(CHUNK)
            .zip(right.par_chunks(CHUNK))
            .position_first(|(a, b)| a != b)
    } else {
        left.chunks(CHUNK)
            .zip(right.chunks(CHUNK))
            .position(|(a, b)| a != b)
    };
    #[cfg(target_arch = "wasm32")]
    let chunk = left
        .chunks(CHUNK)
        .zip(right.chunks(CHUNK))
        .position(|(a, b)| a != b);
    match chunk {
        None => length,
        Some(chunk) => {
            let start = chunk * CHUNK;
            let end = (start + CHUNK).min(length);
            start
                + left[start..end]
                    .iter()
                    .zip(&right[start..end])
                    .position(|(a, b)| a != b)
                    .unwrap_or(end - start)
        }
    }
}

impl Mesh {
    /// Both meshes share their vertex and triangle storage.
    pub(crate) fn same_data(&self, other: &Mesh) -> bool {
        std::ptr::eq(self.vertices().as_ptr(), other.vertices().as_ptr())
            && std::ptr::eq(self.triangles().as_ptr(), other.triangles().as_ptr())
            && self.vertex_count() == other.vertex_count()
            && self.triangle_count() == other.triangle_count()
    }

    /// Same positions (bitwise) and triangles.
    pub(crate) fn same_geometry(&self, other: &Mesh) -> bool {
        self.same_data(other)
            || (self.vertex_count() == other.vertex_count()
                && self.triangle_count() == other.triangle_count()
                && self.triangles() == other.triangles()
                && bytemuck::cast_slice::<[f32; 3], u32>(self.vertices())
                    == bytemuck::cast_slice::<[f32; 3], u32>(other.vertices()))
    }
}

impl GpuRepairDiagnosis<'_> {
    /// Waits for the GPU work (the GPU-only preview: every count and list
    /// stays resident). This blocks the thread, and in the browser it returns
    /// at once; [`Self::wait_resident_async`] waits without blocking on both.
    pub fn wait_resident(&self) -> GpuMeshRepairResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(submission) = &self.submission {
            self.repair.device.finish_polled_blocking(submission.clone())?;
        }
        Ok(())
    }

    /// [`Self::wait_resident`] that gives its thread back while the GPU works.
    pub async fn wait_resident_async(&self) -> GpuMeshRepairResult<()> {
        if let Some(submission) = &self.submission {
            self.repair.device.finish_submitted(submission.clone()).await?;
        }
        Ok(())
    }

    /// Emits the complete diagnosis to the host.
    pub async fn download(self) -> GpuMeshRepairResult<MeshRepairDiagnostics> {
        Ok(self.finish().await?.0)
    }

    /// The standalone diagnosis: the host scalars run while the GPU works.
    async fn finish(self) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
        let scalars = self.submission.is_some().then(|| {
            let mut terms = std::mem::take(&mut self.repair.scalar_terms);
            let scalars = host_scalars(&self.mesh, &mut terms);
            self.repair.scalar_terms = terms;
            scalars
        });
        self.finish_submitted(scalars).await
    }

    /// The rest of a submitted diagnosis: the wait, the readback and the
    /// host decisions. `scalars` are the host scalar fields, `None` for a
    /// counts-only diagnosis (they are then not set and must not be read).
    async fn finish_submitted(
        self,
        scalars: Option<Scalars>,
    ) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
        let GpuRepairDiagnosis {
            repair,
            mesh,
            policy,
            limits,
            submission,
            mut trace,
        } = self;
        repair.last_boundary_uses = None;
        let Some(submission) = submission else {
            #[cfg(target_arch = "wasm32")]
            {
                repair.cpu_diagnoses = repair.cpu_diagnoses.saturating_add(1);
            }
            let strategy = BoundaryIndexStrategy::SortedEvents;
            return diagnose_mesh_with_boundaries(&mesh, policy, limits, strategy)
                .map_err(Into::into);
        };
        repair.gpu_diagnoses += 1;
        trace.mark("scalars");
        let scalars = scalars.unwrap_or_else(Scalars::unset);
        finish_resident(repair, mesh, policy, limits, submission, trace, scalars).await
    }
}

/// Meshes below this many triangles (or elements, for prefix compares) do
/// their host work on the calling thread: a rayon round trip from outside
/// the pool costs more than it saves there.
#[cfg(not(target_arch = "wasm32"))]
const HOST_PARALLEL_MIN: usize = 1 << 16;

/// `(left(), right())`, run beside each other on native targets when the
/// mesh has `triangles >= HOST_PARALLEL_MIN`.
#[cfg(not(target_arch = "wasm32"))]
fn join_host<A: Send, B: Send>(
    triangles: usize,
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    if triangles >= HOST_PARALLEL_MIN {
        rayon::join(left, right)
    } else {
        (left(), right())
    }
}

#[cfg(target_arch = "wasm32")]
fn join_host<A: Send, B: Send>(
    _triangles: usize,
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    (left(), right())
}

/// The rest of a GPU diagnosis after its host scalars: the wait, the
/// readback of counts and lists and the host decisions.
async fn finish_resident(
    repair: &mut GpuMeshRepair,
    mesh: Mesh,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    submission: wgpu::SubmissionIndex,
    mut trace: Trace,
    scalars: Scalars,
) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
    {
        let strategy = BoundaryIndexStrategy::SortedEvents;
        let layout = head_layout();
        let device = repair.device.clone();
        let resources = repair.resources.as_ref().expect("resources allocated");
        let b = &resources.buffers;
        let class_count = class_words(mesh.triangle_count());
        // One readback: status, list heads and the exact zero-area classes.
        let words: Vec<u32> = map_read(
            &device,
            &b.staging,
            (layout.words + class_count) as u64 * 4,
            Some(submission),
            |bytes| bytemuck::pod_collect_to_vec(bytes),
        )
        .await?;
        trace.mark("wait");
        let (exact_degenerate_triangles, _host_classes) =
            count_exact_degenerate(&mesh, &words[layout.words..layout.words + class_count]);
        trace.mark("classes");
        let status = |index: usize| words[index] as usize;
        let list_capacity = (3 * resources.triangle_capacity)
            .max(resources.vertex_capacity)
            .min(LIST_CAPACITY);
        if status(C_OVERFLOW) != 0 {
            #[cfg(target_arch = "wasm32")]
            {
                repair.cpu_diagnoses = repair.cpu_diagnoses.saturating_add(1);
            }
            return Ok(diagnose_mesh_with_boundaries(&mesh, policy, limits, strategy)?);
        }
        let list = async |buffer: &wgpu::Buffer, head: usize, count: usize, width: usize| {
            if count <= HEAD {
                Ok::<_, GpuMeshAssetError>(words[head..head + width * count].to_vec())
            } else {
                read_words(&device, buffer, 0, width * count).await
            }
        };
        // Boundary uses and loops (the CPU's limit check comes first).
        let boundary_uses = status(C_BOUNDARY_USES);
        let boundary = if boundary_uses > list_capacity {
            limit("boundary edges", boundary_uses, limits.max_boundary_edges)?;
            analyze_boundaries(mesh.triangles(), limits, strategy)?
        } else {
            limit("boundary edges", boundary_uses, limits.max_boundary_edges)?;
            let raw = list(&b.boundary_out, layout.boundary, boundary_uses, 3).await?;
            let uses: Vec<EdgeEvent> = raw
                .chunks_exact(3)
                .map(|use_| EdgeEvent {
                    vertices: canonical_edge(use_[0], use_[1]),
                    triangle: use_[2],
                    from: use_[0],
                    to: use_[1],
                })
                .collect();
            repair.last_boundary_uses = Some(uses.clone());
            trace_boundary_uses(uses)?
        };
        trace.mark("boundary");
        // Duplicates in source order.
        let duplicate_count = status(C_DUPLICATES);
        let duplicate_facets = if duplicate_count > list_capacity {
            diagnose_duplicates(&mesh)?
        } else {
            let raw = list(&b.duplicate_out, layout.duplicates, duplicate_count, 2).await?;
            let mut duplicates: Vec<DuplicateFacet> = raw
                .chunks_exact(2)
                .map(|pair| DuplicateFacet {
                    kept_triangle: pair[1] & 0x7fff_ffff,
                    duplicate_triangle: pair[0],
                    same_winding: pair[1] >> 31 == 1,
                })
                .collect();
            duplicates.sort_unstable_by_key(|duplicate| duplicate.duplicate_triangle);
            duplicates
        };
        let irregular = status(C_IRREGULAR);
        let (disconnected_vertex_fans, host_fans) = if irregular > list_capacity {
            (disconnected_vertex_fans(&mesh)?, mesh.vertex_count())
        } else {
            let mut vertices = list(&b.irregular_out, layout.irregular, irregular, 1).await?;
            vertices.sort_unstable();
            (
                status(C_FANS) + host_disconnected_fans(&mesh, &vertices),
                vertices.len(),
            )
        };
        trace.mark("duplicates+fans");
        let self_intersections = if policy == SelfIntersectionPolicy::Disabled {
            diagnose_self_intersections(&mesh, policy, limits)?
        } else {
            let si = si_sizes_for(&device, mesh.triangle_count());
            let contacts = status(C_CONTACTS);
            let ambiguous = status(C_AMBIGUOUS);
            if status(C_SI_OVERFLOW) != 0
                || status(C_ENTRIES) > si.entry_capacity
                || contacts > si.pair_capacity
                || ambiguous > si.pair_capacity
            {
                repair.host_pairs = usize::MAX;
                diagnose_self_intersections(&mesh, policy, limits)?
            } else {
                let wide = |lo: usize, hi: usize| (words[hi] as u64) << 32 | u64::from(words[lo]);
                // The CPU counts every candidate before any exact test.
                let candidates = wide(C_CANDIDATES_LO, C_CANDIDATES_HI);
                if candidates > limits.max_candidate_pairs as u64 {
                    limit(
                        "self-intersection candidate pairs",
                        limits.max_candidate_pairs.saturating_add(1),
                        limits.max_candidate_pairs,
                    )?;
                }
                let mut narrow = wide(C_NARROW_LO, C_NARROW_HI);
                let mut ignored = status(C_IGNORED);
                let raw = list(&b.pair_out, layout.contacts, contacts, 3).await?;
                let mut found: Vec<SelfIntersectionContact> = raw
                    .chunks_exact(3)
                    .map(|contact| SelfIntersectionContact {
                        triangle_a: contact[0],
                        triangle_b: contact[1],
                        kind: match contact[2] & 0xff {
                            0 => SelfContactKind::ProperCrossing,
                            1 => SelfContactKind::CoplanarAreaOverlap,
                            _ => SelfContactKind::BoundaryOnlyContact,
                        },
                        shared_vertices: (contact[2] >> 8) as u8,
                    })
                    .collect();
                // Pairs the GPU filters could not decide, with the CPU's
                // exact predicates.
                let undecided = if ambiguous <= HEAD {
                    words[layout.ambiguous..layout.ambiguous + 2 * ambiguous].to_vec()
                } else {
                    read_words(&device, &b.pair_out, 3 * si.pair_capacity, 2 * ambiguous).await?
                };
                let vertices = mesh.vertices();
                let exact_degenerate = |triangle: u32| {
                    let [a, b, c] = mesh.triangles()[triangle as usize];
                    collinear3(
                        vertices[a as usize].map(f64::from),
                        vertices[b as usize].map(f64::from),
                        vertices[c as usize].map(f64::from),
                    )
                };
                // (tested, contact) per pair; the pairs are independent.
                let decide = |pair: &[u32]| {
                    if exact_degenerate(pair[0]) || exact_degenerate(pair[1]) {
                        return (false, None);
                    }
                    (true, exact_triangle_contact(&mesh, pair[0], pair[1]))
                };
                #[cfg(not(target_arch = "wasm32"))]
                let decisions: Vec<_> = {
                    use rayon::prelude::*;
                    undecided.par_chunks_exact(2).with_min_len(16).map(decide).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let decisions: Vec<_> = undecided.chunks_exact(2).map(decide).collect();
                for (tested, decision) in decisions {
                    narrow += u64::from(tested);
                    if let Some((contact, actionable)) = decision {
                        if actionable {
                            found.push(contact);
                        } else {
                            ignored += 1;
                        }
                    }
                }
                repair.host_pairs = ambiguous;
                if found.len() > limits.max_self_intersections {
                    limit(
                        "self-intersection contacts",
                        limits.max_self_intersections.saturating_add(1),
                        limits.max_self_intersections,
                    )?;
                }
                found.sort_unstable_by_key(|contact| (contact.triangle_a, contact.triangle_b));
                found.dedup();
                SelfIntersectionDiagnostics {
                    status: if exact_degenerate_triangles > 0 {
                        SelfIntersectionDiagnosisStatus::IncompleteDegenerateFacets
                    } else {
                        SelfIntersectionDiagnosisStatus::Complete
                    },
                    broad_phase_candidates: candidates as usize,
                    exact_narrow_phase_tests: narrow as usize,
                    shared_topology_contacts_ignored: ignored,
                    contacts: found,
                }
            }
        };
        let topology = TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            degenerate_triangles: scalars.degenerate_triangles,
            boundary_edges: status(C_BOUNDARY),
            non_manifold_edges: status(C_NON_MANIFOLD),
            orientation_conflicts: status(C_ORIENTATION),
            unreferenced_vertices: status(C_UNREFERENCED),
            signed_volume: scalars.signed_volume,
        };
        let diagnostics = MeshRepairDiagnostics {
            topology,
            geometry: scalars.geometry,
            exact_degenerate_triangles,
            boundary_loops: boundary.loops.len(),
            open_boundary_trails: boundary.open_trails,
            disconnected_vertex_fans,
            duplicate_facets,
            self_intersections,
        };
        repair.host_fans = host_fans;
        trace.mark("si+result");
        trace.print();
        Ok((diagnostics, boundary))
    }
}

/// A lean repair ([`crate::repair::lean_repair_mesh`]) on the GPU whose
/// exact cleanup has been submitted; [`Self::resolve`] continues with the
/// boundary pass. Created by [`GpuMeshRepair::lean_repair_submit`]. Several
/// submissions (one repair and cleanup per mesh) overlap their GPU work.
pub struct GpuLeanSubmission<'a> {
    state: SubmitState<'a>,
    limits: RepairResourceLimits,
}

enum SubmitState<'a> {
    Gpu {
        cleanup: GpuResidentMeshCleanup<'a>,
        repair: &'a mut GpuMeshRepair,
        source: Mesh,
        options: LeanRepairOptions,
    },
    Host(Result<LeanRepairResult, RepairError>),
}

/// A lean repair on the GPU after its boundary pass was submitted: the
/// cleaned mesh and its boundary uses are resident. Created by
/// [`GpuLeanSubmission::resolve`] or [`GpuMeshRepair::lean_repair_resident`].
pub struct GpuLeanRepair<'a> {
    state: LeanState<'a>,
    limits: RepairResourceLimits,
}

enum LeanState<'a> {
    Gpu {
        cleanup: GpuResidentMeshCleanup<'a>,
        repair: &'a mut GpuMeshRepair,
        source: Mesh,
        counts: GpuMeshCleanupCounts,
        submission: wgpu::SubmissionIndex,
    },
    /// Options the GPU cleanup does not support, or a CPU error: the CPU
    /// result.
    Host(Result<LeanRepairResult, RepairError>),
}

/// The repair error of a cleanup error; `Err` for unsupported options.
fn lean_cleanup_error(
    error: GpuMeshCleanupError,
) -> Result<GpuMeshRepairError, GpuMeshCleanupError> {
    match error {
        GpuMeshCleanupError::Gpu(error) => Ok(GpuMeshRepairError::Gpu(error)),
        GpuMeshCleanupError::Cleanup(error) => {
            Ok(GpuMeshRepairError::Repair(cleanup_error(error)))
        }
        unsupported => Err(unsupported),
    }
}

/// The host state of a cleanup error: the repair error, the GPU error, or
/// (unsupported options) the CPU result.
fn lean_host(
    error: GpuMeshCleanupError,
    source: &Mesh,
    options: LeanRepairOptions,
) -> GpuMeshRepairResult<Result<LeanRepairResult, RepairError>> {
    match lean_cleanup_error(error) {
        Ok(GpuMeshRepairError::Repair(error)) => Ok(Err(error)),
        Ok(error) => Err(error),
        Err(_) => Ok(lean_repair_mesh(source, options)),
    }
}

impl GpuMeshRepair {
    /// Submits the exact cleanup of [`crate::repair::lean_repair_mesh`] for
    /// the prepared cleanup's source mesh. `cleanup` must come from this
    /// repair's device.
    pub fn lean_repair_submit<'a>(
        &'a mut self,
        cleanup: &'a mut GpuPreparedMeshCleanup,
        options: LeanRepairOptions,
    ) -> GpuMeshRepairResult<GpuLeanSubmission<'a>> {
        let limits = options.limits;
        let host = |result| GpuLeanSubmission {
            state: SubmitState::Host(result),
            limits,
        };
        if let Err(error) = lean_limits(cleanup.source_mesh(), limits) {
            return Ok(host(Err(error)));
        }
        let source = cleanup.source_mesh().clone();
        match cleanup.cleanup_resident(options.cleanup) {
            Ok(resident) => Ok(GpuLeanSubmission {
                state: SubmitState::Gpu {
                    cleanup: resident,
                    repair: self,
                    source,
                    options,
                },
                limits,
            }),
            Err(error) => Ok(host(lean_host(error, &source, options)?)),
        }
    }

    /// Runs [`crate::repair::lean_repair_mesh`] of the prepared cleanup's
    /// source mesh: the exact cleanup, its 16-byte count readback, then the
    /// boundary edges of the resident cleaned mesh. `cleanup` must come from
    /// this repair's device. The cleaned mesh and the boundary uses stay
    /// resident until [`GpuLeanRepair::download`].
    pub async fn lean_repair_resident<'a>(
        &'a mut self,
        cleanup: &'a mut GpuPreparedMeshCleanup,
        options: LeanRepairOptions,
    ) -> GpuMeshRepairResult<GpuLeanRepair<'a>> {
        self.lean_repair_submit(cleanup, options)?.resolve().await
    }
}

impl<'a> GpuLeanSubmission<'a> {
    /// Waits for the cleanup counts, then submits the boundary pass over
    /// the resident cleaned mesh.
    pub async fn resolve(self) -> GpuMeshRepairResult<GpuLeanRepair<'a>> {
        let limits = self.limits;
        let host = |result| GpuLeanRepair {
            state: LeanState::Host(result),
            limits,
        };
        let (mut resident, repair, source, options) = match self.state {
            SubmitState::Host(result) => return Ok(host(result)),
            SubmitState::Gpu {
                cleanup,
                repair,
                source,
                options,
            } => (cleanup, repair, source, options),
        };
        let counts = match resident.wait_retain().await {
            Ok(counts) => counts,
            Err(error) => return Ok(host(lean_host(error, &source, options)?)),
        };
        let (vertices, triangles) = (counts.vertex_count, counts.triangle_count);
        repair.device.check_device()?;
        repair.ensure_resources(vertices, triangles)?;
        repair.build_passes(vertices, triangles)?;
        let params = repair.params_for(vertices, triangles);
        // The triangle buffer is about to hold the cleaned mesh.
        repair.forget_resident();
        let resources = repair.resources.as_ref().expect("resources allocated");
        let b = &resources.buffers;
        let queue = repair.device.raw_queue();
        queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&params));
        let mut encoder =
            repair
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU lean repair boundary"),
                });
        encoder.copy_buffer_to_buffer(
            resident.triangle_buffer(),
            0,
            &b.triangles,
            0,
            triangles as u64 * 12,
        );
        encoder.clear_buffer(&b.edge_pairs, 0, Some(u64::from(params.edge_slots) * 8));
        encoder.clear_buffer(&b.edge_counts, 0, Some(u64::from(params.edge_slots) * 8));
        encoder.clear_buffer(&b.counters, 0, None);
        encoder.clear_buffer(&b.scan, 0, Some(vertices as u64 * 4));
        let (_, _, [passes, _, _]) = resources.passes.as_ref().expect("passes built");
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU lean repair boundary"),
                timestamp_writes: None,
            });
            // corner_insert and edge_classify.
            for step in &passes[..2] {
                pass.set_pipeline(&repair.pipelines[step.pipeline]);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        let layout = head_layout();
        encoder.copy_buffer_to_buffer(&b.counters, 0, &b.staging, 0, STATUS_WORDS as u64 * 4);
        encoder.copy_buffer_to_buffer(
            &b.boundary_out,
            0,
            &b.staging,
            layout.boundary as u64 * 4,
            3 * HEAD as u64 * 4,
        );
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuLeanRepair {
            state: LeanState::Gpu {
                cleanup: resident,
                repair,
                source,
                counts,
                submission,
            },
            limits,
        })
    }
}

impl GpuLeanRepair<'_> {
    /// Waits for the GPU work (the GPU-only preview: the cleaned mesh and
    /// its boundary uses stay resident). This blocks the thread, and in the
    /// browser it returns at once; [`Self::wait_resident_async`] waits without
    /// blocking on both.
    pub fn wait_resident(&self) -> GpuMeshRepairResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let LeanState::Gpu {
            repair, submission, ..
        } = &self.state
        {
            repair.device.finish_polled_blocking(submission.clone())?;
        }
        Ok(())
    }

    /// [`Self::wait_resident`] that gives its thread back while the GPU works.
    pub async fn wait_resident_async(&self) -> GpuMeshRepairResult<()> {
        if let LeanState::Gpu {
            repair, submission, ..
        } = &self.state
        {
            repair.device.finish_submitted(submission.clone()).await?;
        }
        Ok(())
    }

    /// Emits the complete result to the host: the cleaned mesh and the
    /// traced boundary loops. The cleaned mesh is copied out in the same
    /// wait as the boundary counts.
    pub async fn download(self) -> GpuMeshRepairResult<LeanRepairResult> {
        let limits = self.limits;
        let (cleanup, repair, source, counts, submission) = match self.state {
            LeanState::Host(result) => return Ok(result?),
            LeanState::Gpu {
                cleanup,
                repair,
                source,
                counts,
                submission,
            } => (cleanup, repair, source, counts, submission),
        };
        let device = repair.device.clone();
        let attributes = source.attributes();
        let materials = source.triangle_materials();
        // The cleaned mesh as indices into the source mesh, copied behind
        // the boundary pass: the representative of every source vertex, and
        // the source vertex and source triangle of every output element.
        // The host gathers positions and remapped triangles from the source
        // (the GPU's cleaned buffers are exactly these gathers), moving less
        // than half the bytes of the cleaned mesh.
        let sections = if counts.identity {
            [0u64; 3]
        } else {
            [
                source.vertex_count() as u64 * 4,
                counts.vertex_count as u64 * 4,
                counts.triangle_count as u64 * 4,
            ]
        };
        let total: u64 = sections.iter().sum();
        let mut last = submission;
        if total > 0 {
            if repair
                .lean_readback
                .as_ref()
                .is_none_or(|buffer| buffer.size() < total)
            {
                repair.lean_readback = Some(device.raw_device().create_buffer(
                    &wgpu::BufferDescriptor {
                        label: Some("BoolCompute lean repair mesh readback"),
                        size: total,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    },
                ));
            }
            let readback = repair.lean_readback.as_ref().expect("readback allocated");
            let mut encoder = device
                .raw_device()
                .create_command_encoder(&Default::default());
            let mut offset = 0;
            for (buffer, bytes) in [
                cleanup.representative_buffer(),
                cleanup.vertex_source_buffer(),
                cleanup.triangle_source_buffer(),
            ]
            .into_iter()
            .zip(sections)
            {
                encoder.copy_buffer_to_buffer(buffer, 0, readback, offset, bytes);
                offset += bytes;
            }
            last = device.raw_queue().submit([encoder.finish()]);
        }
        let resources = repair.resources.as_ref().expect("resources allocated");
        let layout = head_layout();
        let words: Vec<u32> = map_read(
            &device,
            &resources.buffers.staging,
            (layout.boundary + 3 * HEAD) as u64 * 4,
            Some(last.clone()),
            |bytes| bytemuck::pod_collect_to_vec(bytes),
        )
        .await?;
        let mesh = if total == 0 {
            source.clone()
        } else {
            let readback = repair.lean_readback.as_ref().expect("readback allocated");
            // Gathered straight from the mapped readback (no host copy of
            // the index arrays).
            let (vertices, triangles, attributes, materials) =
                map_read(&device, readback, total, Some(last), |bytes| {
                    let (representatives, rest) = bytes.split_at(sections[0] as usize);
                    let (vertex_sources, rest) = rest.split_at(sections[1] as usize);
                    let (representatives, vertex_sources, triangle_sources) = (
                        mapped_words(representatives),
                        mapped_words(vertex_sources),
                        mapped_words(&rest[..sections[2] as usize]),
                    );
                    let (vertices, triangles) = gather_cleaned(
                        &source,
                        &representatives,
                        &vertex_sources,
                        &triangle_sources,
                    );
                    let attributes =
                        crate::cleanup::representative_attributes(attributes, &vertex_sources);
                    let materials = materials.map(|materials| {
                        triangle_sources
                            .iter()
                            .map(|&source| materials[source as usize])
                            .collect::<Vec<_>>()
                    });
                    (vertices, triangles, attributes, materials)
                })
                .await?;
            Mesh::new_with_attributes(vertices, triangles, attributes, materials)
                .map_err(|error| GpuMeshRepairError::Repair(cleanup_error(error)))?
        };
        drop(cleanup);
        let uses = words[C_BOUNDARY_USES] as usize;
        let list_capacity = (3 * resources.triangle_capacity)
            .max(resources.vertex_capacity)
            .min(LIST_CAPACITY);
        let raw = if words[C_OVERFLOW] != 0 || uses > list_capacity {
            None
        } else if uses <= HEAD {
            Some(words[layout.boundary..layout.boundary + 3 * uses].to_vec())
        } else {
            Some(read_words(&device, &resources.buffers.boundary_out, 0, 3 * uses).await?)
        };
        let uses = match raw {
            Some(raw) => raw
                .chunks_exact(3)
                .map(|use_| EdgeEvent {
                    vertices: canonical_edge(use_[0], use_[1]),
                    triangle: use_[2],
                    from: use_[0],
                    to: use_[1],
                })
                .collect(),
            None => boundary_uses_sorted(mesh.triangles())?,
        };
        Ok(lean_result(mesh, uses, limits)?)
    }
}

/// `u32` words of mapped bytes, without a copy when they are aligned.
fn mapped_words(bytes: &[u8]) -> std::borrow::Cow<'_, [u32]> {
    match bytemuck::try_cast_slice(bytes) {
        Ok(words) => std::borrow::Cow::Borrowed(words),
        Err(_) => std::borrow::Cow::Owned(bytemuck::pod_collect_to_vec(bytes)),
    }
}

/// The cleaned positions and triangles from the source mesh: output vertex
/// `i` is source vertex `vertex_sources[i]`; output triangle `j` is source
/// triangle `triangle_sources[j]` with every corner welded to its
/// representative and renumbered to that representative's output vertex.
fn gather_cleaned(
    source: &Mesh,
    representatives: &[u32],
    vertex_sources: &[u32],
    triangle_sources: &[u32],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let positions = source.vertices();
    let corners = source.triangles();
    let mut output_of = vec![0u32; positions.len()];
    for (output, &vertex) in vertex_sources.iter().enumerate() {
        output_of[vertex as usize] = output as u32;
    }
    let vertex = |&vertex: &u32| positions[vertex as usize];
    let triangle = |&triangle: &u32| {
        corners[triangle as usize]
            .map(|corner| output_of[representatives[corner as usize] as usize])
    };
    // Small outputs: waking the thread pool costs more than the gather.
    #[cfg(not(target_arch = "wasm32"))]
    if triangle_sources.len() >= 1 << 16 {
        use rayon::prelude::*;
        return (
            vertex_sources.par_iter().map(vertex).collect(),
            triangle_sources.par_iter().map(triangle).collect(),
        );
    }
    (
        vertex_sources.iter().map(vertex).collect(),
        triangle_sources.iter().map(triangle).collect(),
    )
}

impl GpuMeshRepair {
    /// Derives the counts-only diagnosis of the stitched candidate `next`
    /// from the diagnosis of `previous` in the cache
    /// ([`derive_counts_after_stitch`]); whether it did.
    fn derive_after_stitch(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        old_to_new: &[u32],
        limits: RepairResourceLimits,
    ) -> bool {
        let Some(entry) = self
            .cache
            .iter()
            .find(|entry| entry.limits == limits && entry.mesh.same_data(previous))
        else {
            return false;
        };
        let Some(uses) = &entry.boundary_uses else {
            return false;
        };
        let max_near = match self.derive_near_divisor {
            0 => usize::MAX,
            divisor => (previous.triangle_count() / divisor).max(self.derive_near_floor),
        };
        let (counts, boundary, uses) = match derive_counts_after_stitch(
            previous,
            CertificateCounts::of(&entry.diagnostics),
            uses,
            next,
            old_to_new,
            max_near,
            limits,
        ) {
            Ok(derived) => derived,
            Err(why) => {
                self.declined_derivations += usize::from(why == NotDerived::TooManyNear);
                return false;
            }
        };
        // Only the fields a counts-only request reads are meaningful (the
        // duplicate list keeps its length: a stitch that keeps every
        // position keeps the duplicate count).
        let mut diagnostics = entry.diagnostics.clone();
        diagnostics.topology.vertex_count = next.vertex_count();
        diagnostics.topology.triangle_count = next.triangle_count();
        diagnostics.topology.boundary_edges = counts.boundary_edges;
        diagnostics.topology.non_manifold_edges = counts.non_manifold_edges;
        diagnostics.topology.orientation_conflicts = counts.orientation_conflicts;
        diagnostics.exact_degenerate_triangles = counts.exact_degenerate_triangles;
        diagnostics.disconnected_vertex_fans = counts.disconnected_vertex_fans;
        diagnostics.boundary_loops = boundary.loops.len();
        diagnostics.open_boundary_trails = boundary.open_trails;
        if self.cache.len() >= 2 {
            self.cache.remove(0);
        }
        self.cache.push(Cached {
            mesh: next.clone(),
            policy: SelfIntersectionPolicy::Disabled,
            limits,
            diagnostics,
            boundary,
            scalars: false,
            boundary_uses: Some(uses),
            derived: true,
        });
        self.derived_diagnoses += 1;
        self.derived_stitch_diagnoses += 1;
        true
    }
}

impl RepairDiagnoser for GpuMeshRepair {
    type Error = GpuMeshRepairError;

    fn remap_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        old_to_new: Vec<u32>,
        equal_vertices: usize,
        limits: RepairResourceLimits,
    ) {
        let derived = self.derive_after_stitch(previous, next, &old_to_new, limits);
        self.pending_hint = Some(UploadHint {
            previous: previous.clone(),
            next: next.clone(),
            equal_vertices,
            equal_triangles: 0,
            old_to_new: Some(old_to_new),
        });
        // No diagnosis will upload `next` when its counts are derived, so
        // the resident copy follows now (the positions after the first
        // merged vertex and the vertex map; the triangles are renumbered on
        // the GPU). A failure is left to the next diagnosis.
        if derived
            && self.resources.as_ref().is_some_and(|resources| {
                resources
                    .resident
                    .as_ref()
                    .is_some_and(|resident| resident.same_data(previous))
            })
        {
            let _ = self.prepare(next);
        }
    }

    fn append_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
    ) {
        self.pending_hint = Some(UploadHint {
            previous: previous.clone(),
            next: next.clone(),
            equal_vertices,
            equal_triangles,
            old_to_new: None,
        });
    }

    fn removal_hint(
        &mut self,
        previous: &Mesh,
        removed: &[u32],
        current: &Mesh,
        limits: RepairResourceLimits,
    ) {
        if current.vertex_count() != previous.vertex_count()
            || current.triangle_count() + removed.len() != previous.triangle_count()
        {
            return;
        }
        let Some(entry) = self
            .cache
            .iter()
            .find(|entry| !entry.derived && entry.limits == limits && entry.mesh.same_data(previous))
        else {
            return;
        };
        let Some(uses) = &entry.boundary_uses else {
            return;
        };
        let max_near = match self.derive_near_divisor {
            0 => usize::MAX,
            divisor => (previous.triangle_count() / divisor).max(self.derive_near_floor),
        };
        // Every removed triangle is near itself: past the cutoff before
        // any work per removed triangle.
        if removed.len() > max_near {
            self.declined_derivations += 1;
            return;
        }
        // Every removed triangle is a duplicate facet of that diagnosis
        // (its list is ascending by duplicate triangle).
        let duplicates = &entry.diagnostics.duplicate_facets;
        if !removed.iter().all(|&triangle| {
            duplicates
                .binary_search_by_key(&triangle, |duplicate| duplicate.duplicate_triangle)
                .is_ok()
        }) {
            return;
        }
        let (counts, boundary, uses) = match derive_counts_after_removal(
            previous,
            CertificateCounts::of(&entry.diagnostics),
            uses,
            removed,
            max_near,
            limits,
        ) {
            Ok(derived) => derived,
            Err(why) => {
                self.declined_derivations += usize::from(why == NotDerived::TooManyNear);
                return;
            }
        };
        // Only the fields a counts-only request reads are meaningful.
        let mut diagnostics = entry.diagnostics.clone();
        diagnostics.topology.vertex_count = current.vertex_count();
        diagnostics.topology.triangle_count = current.triangle_count();
        diagnostics.topology.boundary_edges = counts.boundary_edges;
        diagnostics.topology.non_manifold_edges = counts.non_manifold_edges;
        diagnostics.topology.orientation_conflicts = counts.orientation_conflicts;
        diagnostics.exact_degenerate_triangles = counts.exact_degenerate_triangles;
        diagnostics.disconnected_vertex_fans = counts.disconnected_vertex_fans;
        diagnostics.boundary_loops = boundary.loops.len();
        diagnostics.open_boundary_trails = boundary.open_trails;
        diagnostics.duplicate_facets.retain(|duplicate| {
            removed.binary_search(&duplicate.duplicate_triangle).is_err()
        });
        // The resident triangles follow: nothing before the first removed
        // triangle moved, and the positions are the same.
        if let Some(resources) = &mut self.resources
            && resources
                .resident
                .as_ref()
                .is_some_and(|resident| resident.same_data(previous))
        {
            let start = removed
                .first()
                .map_or(current.triangle_count(), |&first| first as usize);
            if start < current.triangle_count() {
                self.device.raw_queue().write_buffer(
                    &resources.buffers.triangles,
                    start as u64 * 12,
                    bytemuck::cast_slice(&current.triangles()[start..]),
                );
            }
            resources.resident = Some(current.clone());
        }
        if self.cache.len() >= 2 {
            self.cache.remove(0);
        }
        self.cache.push(Cached {
            mesh: current.clone(),
            policy: SelfIntersectionPolicy::Disabled,
            limits,
            diagnostics,
            boundary,
            scalars: false,
            boundary_uses: Some(uses),
            derived: true,
        });
        self.derived_diagnoses += 1;
    }

    async fn diagnose_counts_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (GpuMeshRepairResult<CertificateCounts>, R) {
        let (result, host) = self
            .diagnose_with_boundaries_and(mesh, policy, limits, false, host)
            .await;
        (result.map(|(diagnostics, _)| CertificateCounts::of(&diagnostics)), host)
    }

    async fn diagnose(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)> {
        self.diagnose_with_boundaries(mesh, policy, limits).await
    }

    async fn diagnose_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (
        GpuMeshRepairResult<(MeshRepairDiagnostics, BoundaryAnalysis)>,
        R,
    ) {
        self.diagnose_with_boundaries_and(mesh, policy, limits, true, host).await
    }

    async fn diagnose_counts(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<CertificateCounts> {
        let (result, ()) = self
            .diagnose_with_boundaries_and(mesh, policy, limits, false, || ())
            .await;
        Ok(CertificateCounts::of(&result?.0))
    }

    async fn boundaries(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<BoundaryAnalysis> {
        Ok(self
            .diagnose_with_boundaries_and(
                mesh,
                SelfIntersectionPolicy::Disabled,
                limits,
                false,
                || (),
            )
            .await
            .0?
            .1)
    }

    async fn boundaries_with_totals(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> GpuMeshRepairResult<(BoundaryAnalysis, Option<[usize; 3]>)> {
        let (diagnostics, boundary) = self
            .diagnose_with_boundaries_and(
                mesh,
                SelfIntersectionPolicy::Disabled,
                limits,
                false,
                || (),
            )
            .await
            .0?;
        let topology = &diagnostics.topology;
        Ok((
            boundary,
            Some([
                topology.boundary_edges,
                topology.orientation_conflicts,
                topology.non_manifold_edges,
            ]),
        ))
    }
}

#[allow(dead_code)]
fn _cpu_diagnoser_is_used(_: CpuRepairDiagnoser) {}
