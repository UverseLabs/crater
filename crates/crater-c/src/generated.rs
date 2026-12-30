//! Written by `cargo run -p crater-c-gen` from its table. Change that instead.
#![allow(non_camel_case_types, unused_unsafe)]
#![allow(
    clippy::doc_lazy_continuation,
    clippy::too_many_arguments,
    clippy::useless_conversion
)]
use bytemuck::Zeroable;
use crater_bind::Result;
use crater_bind::host::Value;

use crate::ask::{Arg, Ask, Settings, choice};
use crate::gpu::{
    CraterGpu, CraterGpuBatch, CraterGpuMesh, CraterGpuPreview, CraterGpuResult, Left,
};
use crate::mesh::CraterMesh;
use crate::status::{CraterStatus, call, give, object, place};
use crate::value::CraterResult;

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFormat {
    CRATER_FORMAT_STL = 0,
    CRATER_FORMAT_STL_ASCII = 1,
    CRATER_FORMAT_OBJ = 2,
    CRATER_FORMAT_PLY = 3,
    CRATER_FORMAT_PLY_ASCII = 4,
    CRATER_FORMAT_PLY_BIG_ENDIAN = 5,
    CRATER_FORMAT_CRATER = 6,
}
impl CraterFormat {
    pub(crate) const NAMES: &[&'static str] = &[
        "stl",
        "stl-ascii",
        "obj",
        "ply",
        "ply-ascii",
        "ply-big-endian",
        "crater",
    ];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFacePolygons {
    CRATER_FACE_POLYGONS_CUT = 0,
    CRATER_FACE_POLYGONS_FAN = 1,
    CRATER_FACE_POLYGONS_STOP = 2,
}
impl CraterFacePolygons {
    pub(crate) const NAMES: &[&'static str] = &["cut", "fan", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFlatRule {
    CRATER_FLAT_RULE_IGNORE = 0,
    CRATER_FLAT_RULE_AREAS = 1,
    CRATER_FLAT_RULE_ALL = 2,
}
impl CraterFlatRule {
    pub(crate) const NAMES: &[&'static str] = &["ignore", "areas", "all"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterSheets {
    CRATER_SHEETS_FIRST = 0,
    CRATER_SHEETS_OTHERS = 1,
}
impl CraterSheets {
    pub(crate) const NAMES: &[&'static str] = &["first", "others"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterConstraint {
    CRATER_CONSTRAINT_FIXED = 0,
    CRATER_CONSTRAINT_FREE = 1,
    CRATER_CONSTRAINT_SLIDE = 2,
}
impl CraterConstraint {
    pub(crate) const NAMES: &[&'static str] = &["fixed", "free", "slide"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFlatContact {
    CRATER_FLAT_CONTACT_IGNORE = 0,
    CRATER_FLAT_CONTACT_OVERLAP = 1,
    CRATER_FLAT_CONTACT_TOUCH = 2,
}
impl CraterFlatContact {
    pub(crate) const NAMES: &[&'static str] = &["ignore", "overlap", "touch"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterEqualPoints {
    CRATER_EQUAL_POINTS_MERGE = 0,
    CRATER_EQUAL_POINTS_STOP = 1,
}
impl CraterEqualPoints {
    pub(crate) const NAMES: &[&'static str] = &["merge", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFlatEdges {
    CRATER_FLAT_EDGES_KEEP = 0,
    CRATER_FLAT_EDGES_SKIP = 1,
}
impl CraterFlatEdges {
    pub(crate) const NAMES: &[&'static str] = &["keep", "skip"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterSkipNeighbors {
    CRATER_SKIP_NEIGHBORS_CORNER = 0,
    CRATER_SKIP_NEIGHBORS_EDGE = 1,
    CRATER_SKIP_NEIGHBORS_NONE = 2,
}
impl CraterSkipNeighbors {
    pub(crate) const NAMES: &[&'static str] = &["corner", "edge", "none"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterRobust {
    CRATER_ROBUST_NONE = 0,
    CRATER_ROBUST_HUBER = 1,
    CRATER_ROBUST_CAUCHY = 2,
    CRATER_ROBUST_TUKEY = 3,
}
impl CraterRobust {
    pub(crate) const NAMES: &[&'static str] = &["none", "huber", "cauchy", "tukey"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterScaleLimit {
    CRATER_SCALE_LIMIT_STOP = 0,
    CRATER_SCALE_LIMIT_CLAMP = 1,
}
impl CraterScaleLimit {
    pub(crate) const NAMES: &[&'static str] = &["stop", "clamp"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterConnectedBy {
    CRATER_CONNECTED_BY_EDGES = 0,
    CRATER_CONNECTED_BY_CORNERS = 1,
}
impl CraterConnectedBy {
    pub(crate) const NAMES: &[&'static str] = &["edges", "corners"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterInvalidPoints {
    CRATER_INVALID_POINTS_STOP = 0,
    CRATER_INVALID_POINTS_SKIP = 1,
}
impl CraterInvalidPoints {
    pub(crate) const NAMES: &[&'static str] = &["stop", "skip"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterVertexAreas {
    CRATER_VERTEX_AREAS_VORONOI = 0,
    CRATER_VERTEX_AREAS_BARYCENTRIC = 1,
}
impl CraterVertexAreas {
    pub(crate) const NAMES: &[&'static str] = &["voronoi", "barycentric"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFlatTouch {
    CRATER_FLAT_TOUCH_IGNORE = 0,
    CRATER_FLAT_TOUCH_ALL = 1,
}
impl CraterFlatTouch {
    pub(crate) const NAMES: &[&'static str] = &["ignore", "all"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterCrossingSearch {
    CRATER_CROSSING_SEARCH_EXACT = 0,
    CRATER_CROSSING_SEARCH_BOXES = 1,
    CRATER_CROSSING_SEARCH_NONE = 2,
}
impl CraterCrossingSearch {
    pub(crate) const NAMES: &[&'static str] = &["exact", "boxes", "none"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterOffsetNormals {
    CRATER_OFFSET_NORMALS_LAYERS = 0,
    CRATER_OFFSET_NORMALS_SOURCE = 1,
    CRATER_OFFSET_NORMALS_NONE = 2,
}
impl CraterOffsetNormals {
    pub(crate) const NAMES: &[&'static str] = &["layers", "source", "none"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterPolicy {
    CRATER_POLICY_FIXED = 0,
    CRATER_POLICY_FREE = 1,
    CRATER_POLICY_STOP = 2,
}
impl CraterPolicy {
    pub(crate) const NAMES: &[&'static str] = &["fixed", "free", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterAlignMethod {
    CRATER_ALIGN_METHOD_PLANES = 0,
    CRATER_ALIGN_METHOD_POINTS = 1,
    CRATER_ALIGN_METHOD_SCALED = 2,
}
impl CraterAlignMethod {
    pub(crate) const NAMES: &[&'static str] = &["planes", "points", "scaled"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterAlignNormals {
    CRATER_ALIGN_NORMALS_FLAT = 0,
    CRATER_ALIGN_NORMALS_SMOOTH = 1,
    CRATER_ALIGN_NORMALS_EITHER = 2,
}
impl CraterAlignNormals {
    pub(crate) const NAMES: &[&'static str] = &["flat", "smooth", "either"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterCloudMethod {
    CRATER_CLOUD_METHOD_BOXES = 0,
    CRATER_CLOUD_METHOD_SOFT = 1,
    CRATER_CLOUD_METHOD_BOTH = 2,
}
impl CraterCloudMethod {
    pub(crate) const NAMES: &[&'static str] = &["boxes", "soft", "both"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterDeformWeights {
    CRATER_DEFORM_WEIGHTS_EQUAL = 0,
    CRATER_DEFORM_WEIGHTS_LENGTH = 1,
}
impl CraterDeformWeights {
    pub(crate) const NAMES: &[&'static str] = &["equal", "length"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterKeepPoint {
    CRATER_KEEP_POINT_AVERAGE = 0,
    CRATER_KEEP_POINT_NEAREST = 1,
    CRATER_KEEP_POINT_FIRST = 2,
}
impl CraterKeepPoint {
    pub(crate) const NAMES: &[&'static str] = &["average", "nearest", "first"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFeatureKind {
    CRATER_FEATURE_KIND_SHARP = 0,
    CRATER_FEATURE_KIND_MATERIALS = 1,
    CRATER_FEATURE_KIND_UVS = 2,
    CRATER_FEATURE_KIND_NORMALS = 3,
}
impl CraterFeatureKind {
    pub(crate) const NAMES: &[&'static str] = &["sharp", "materials", "uvs", "normals"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterBooleanOperation {
    CRATER_BOOLEAN_OPERATION_UNION = 0,
    CRATER_BOOLEAN_OPERATION_SUBTRACT = 1,
    CRATER_BOOLEAN_OPERATION_INTERSECT = 2,
}
impl CraterBooleanOperation {
    pub(crate) const NAMES: &[&'static str] = &["union", "subtract", "intersect"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterPolygonMethod {
    CRATER_POLYGON_METHOD_BEST = 0,
    CRATER_POLYGON_METHOD_FAN = 1,
}
impl CraterPolygonMethod {
    pub(crate) const NAMES: &[&'static str] = &["best", "fan"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterUnclearVertices {
    CRATER_UNCLEAR_VERTICES_STOP = 0,
    CRATER_UNCLEAR_VERTICES_STAY = 1,
}
impl CraterUnclearVertices {
    pub(crate) const NAMES: &[&'static str] = &["stop", "stay"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterFillRule {
    CRATER_FILL_RULE_WINDING = 0,
    CRATER_FILL_RULE_PARITY = 1,
}
impl CraterFillRule {
    pub(crate) const NAMES: &[&'static str] = &["winding", "parity"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterRepeatedPoints {
    CRATER_REPEATED_POINTS_MERGE = 0,
    CRATER_REPEATED_POINTS_KEEP = 1,
    CRATER_REPEATED_POINTS_STOP = 2,
}
impl CraterRepeatedPoints {
    pub(crate) const NAMES: &[&'static str] = &["merge", "keep", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterCreases {
    CRATER_CREASES_KEEP = 0,
    CRATER_CREASES_IGNORE = 1,
}
impl CraterCreases {
    pub(crate) const NAMES: &[&'static str] = &["keep", "ignore"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterEdgeFlips {
    CRATER_EDGE_FLIPS_CLOSE = 0,
    CRATER_EDGE_FLIPS_FREE = 1,
}
impl CraterEdgeFlips {
    pub(crate) const NAMES: &[&'static str] = &["close", "free"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterHoles {
    CRATER_HOLES_ALL = 0,
    CRATER_HOLES_FLAT = 1,
    CRATER_HOLES_NONE = 2,
}
impl CraterHoles {
    pub(crate) const NAMES: &[&'static str] = &["all", "flat", "none"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterHoleMaterial {
    CRATER_HOLE_MATERIAL_COMMON = 0,
    CRATER_HOLE_MATERIAL_LOWEST = 1,
    CRATER_HOLE_MATERIAL_SAME = 2,
}
impl CraterHoleMaterial {
    pub(crate) const NAMES: &[&'static str] = &["common", "lowest", "same"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterDuplicateTriangles {
    CRATER_DUPLICATE_TRIANGLES_REMOVE = 0,
    CRATER_DUPLICATE_TRIANGLES_KEEP = 1,
    CRATER_DUPLICATE_TRIANGLES_STOP = 2,
}
impl CraterDuplicateTriangles {
    pub(crate) const NAMES: &[&'static str] = &["remove", "keep", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterSamplePattern {
    CRATER_SAMPLE_PATTERN_STRATA = 0,
    CRATER_SAMPLE_PATTERN_HALTON = 1,
}
impl CraterSamplePattern {
    pub(crate) const NAMES: &[&'static str] = &["strata", "halton"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterSmoothWeights {
    CRATER_SMOOTH_WEIGHTS_EQUAL = 0,
    CRATER_SMOOTH_WEIGHTS_DISTANCE = 1,
}
impl CraterSmoothWeights {
    pub(crate) const NAMES: &[&'static str] = &["equal", "distance"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterIrregularVertices {
    CRATER_IRREGULAR_VERTICES_KEEP = 0,
    CRATER_IRREGULAR_VERTICES_STOP = 1,
}
impl CraterIrregularVertices {
    pub(crate) const NAMES: &[&'static str] = &["keep", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterThickenSide {
    CRATER_THICKEN_SIDE_BOTH = 0,
    CRATER_THICKEN_SIDE_FRONT = 1,
    CRATER_THICKEN_SIDE_BACK = 2,
}
impl CraterThickenSide {
    pub(crate) const NAMES: &[&'static str] = &["both", "front", "back"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterWalls {
    CRATER_WALLS_SHARP = 0,
    CRATER_WALLS_SHARED = 1,
}
impl CraterWalls {
    pub(crate) const NAMES: &[&'static str] = &["sharp", "shared"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterNormalWeights {
    CRATER_NORMAL_WEIGHTS_AREA = 0,
    CRATER_NORMAL_WEIGHTS_ANGLE = 1,
    CRATER_NORMAL_WEIGHTS_EQUAL = 2,
}
impl CraterNormalWeights {
    pub(crate) const NAMES: &[&'static str] = &["area", "angle", "equal"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterOpenPieces {
    CRATER_OPEN_PIECES_CONNECT = 0,
    CRATER_OPEN_PIECES_IGNORE = 1,
    CRATER_OPEN_PIECES_STOP = 2,
}
impl CraterOpenPieces {
    pub(crate) const NAMES: &[&'static str] = &["connect", "ignore", "stop"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterWeldDuplicates {
    CRATER_WELD_DUPLICATES_KEEP = 0,
    CRATER_WELD_DUPLICATES_SAME = 1,
    CRATER_WELD_DUPLICATES_ANY = 2,
}
impl CraterWeldDuplicates {
    pub(crate) const NAMES: &[&'static str] = &["keep", "same", "any"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterCaps {
    CRATER_CAPS_BOTH = 0,
    CRATER_CAPS_NONE = 1,
    CRATER_CAPS_START = 2,
    CRATER_CAPS_END = 3,
}
impl CraterCaps {
    pub(crate) const NAMES: &[&'static str] = &["both", "none", "start", "end"];
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterSign {
    CRATER_SIGN_PARITY = 0,
    CRATER_SIGN_NONE = 1,
    CRATER_SIGN_WINDING = 2,
    CRATER_SIGN_SHEET = 3,
}
impl CraterSign {
    pub(crate) const NAMES: &[&'static str] = &["parity", "none", "winding", "sheet"];
}

/// What `reject` can refuse. Add them together.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterDefect {
    /// Edges with only one triangle.
    CRATER_DEFECT_OPEN = 1,
    /// Edges with more than two triangles.
    CRATER_DEFECT_BRANCHING = 2,
    /// Edges whose two triangles disagree about the outside.
    CRATER_DEFECT_CONFLICTING = 4,
    /// Triangles without area.
    CRATER_DEFECT_FLAT = 8,
    /// Triangles that are there twice.
    CRATER_DEFECT_DUPLICATE = 16,
    /// Vertices where the surface touches itself in a point.
    CRATER_DEFECT_PINCHED = 32,
    /// Vertices that no triangle uses.
    CRATER_DEFECT_UNUSED = 64,
    /// More than one connected part.
    CRATER_DEFECT_SEPARATE = 128,
    /// Triangles that cut each other.
    CRATER_DEFECT_CROSSING = 256,
    /// Edges sharper than `crease_angle`.
    CRATER_DEFECT_CREASES = 512,
    /// Neighbours with different materials.
    CRATER_DEFECT_MATERIALS = 1024,
}

/// One cut of `crater_boolean_chain`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterStep {
    pub mesh: *const CraterMesh,
    /// Where the mesh is: 16 numbers, column after column. NULL is no movement.
    pub place: *const f32,
    /// A `CraterBooleanOperation`.
    pub operation: i32,
    /// 1 when the mesh is an open surface, and the space behind it counts as its inside.
    pub sheet: u8,
}

/// Settings of `crater_align`. Begin with `CRATER_ALIGN_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterAlignSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ALIGN_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// `planes` slides along the surface and is the fastest, `points` is the classic ICP, and
    /// `scaled` also finds the size. Default: `planes`.
    pub method: i32,
    /// Where to start. Aligning needs a start that is roughly right. Default: no movement.
    pub start: [f32; 16],
    /// Default: 50.
    pub iterations: u32,
    /// Use only this share of the points, the nearest ones. Less is good for scans that overlap
    /// in part. Default: 0.9.
    pub share: f64,
    /// Ignore points that are farther away.
    pub max_distance: f64,
    /// Use at most this many points per round, or `math.inf` for all. Default: 4096.
    pub samples: f64,
    /// How to weaken points that do not fit. Default: `huber`.
    pub robust: i32,
    /// The distance from which `robust` weakens points. Default: 0.05.
    pub robust_size: f64,
    /// For `planes`: flat normals, the mesh's own smooth ones, or `either` (default): smooth
    /// ones where the mesh has them.
    pub normals: i32,
    /// For `planes`: larger values take smaller, safer steps.
    pub damping: f64,
    /// For `scaled`: the smallest size to try.
    pub min_scale: f64,
    /// For `scaled`: the largest size to try.
    pub max_scale: f64,
    /// For `scaled`: whether a size outside of these limits is an error (`stop`, default) or is
    /// set to the limit (`clamp`).
    pub scale_limit: i32,
    /// For `scaled`: like `min_move`, the smallest change of size that counts, as a share.
    /// Default: 0.00001.
    pub min_scale_step: f64,
    /// For `scaled`: how alike both shapes must be for a size to make sense.
    pub min_correlation: f64,
    /// For `planes`: give an error when one step would turn by more than this many degrees.
    /// Default: about 29.
    pub max_turn_step: f64,
    /// For `planes`: give an error when one step would move by more than this.
    pub max_move_step: f64,
    /// For `planes`: give an error when the surface holds the points in some direction by less
    /// than this share, as a plane does sideways. Default: 1e-12.
    pub rank: f64,
    /// Give an error when fewer points than this find a partner.
    pub min_points: u32,
    /// Stop when a step moves by no more than this and turns by no more than `min_turn`.
    /// Default: 0.00001.
    pub min_move: f64,
    /// In degrees. Default: 0.0006.
    pub min_turn: f64,
    /// Stop when the distance that is left is at most this. Default: 0.0000001.
    pub stop_below: f64,
    /// From which share on points on a line or in one place are refused.
    pub degenerate: f64,
    /// Return the best turn for mirrored points instead of an error. Default: false.
    pub allow_mirrored: u8,
    pub limits: f64,
}
pub const CRATER_ALIGN_REJECT: u64 = 0x1;
pub const CRATER_ALIGN_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_ALIGN_METHOD: u64 = 0x4;
pub const CRATER_ALIGN_START: u64 = 0x8;
pub const CRATER_ALIGN_ITERATIONS: u64 = 0x10;
pub const CRATER_ALIGN_SHARE: u64 = 0x20;
pub const CRATER_ALIGN_MAX_DISTANCE: u64 = 0x40;
pub const CRATER_ALIGN_SAMPLES: u64 = 0x80;
pub const CRATER_ALIGN_ROBUST: u64 = 0x100;
pub const CRATER_ALIGN_ROBUST_SIZE: u64 = 0x200;
pub const CRATER_ALIGN_NORMALS: u64 = 0x400;
pub const CRATER_ALIGN_DAMPING: u64 = 0x800;
pub const CRATER_ALIGN_MIN_SCALE: u64 = 0x1000;
pub const CRATER_ALIGN_MAX_SCALE: u64 = 0x2000;
pub const CRATER_ALIGN_SCALE_LIMIT: u64 = 0x4000;
pub const CRATER_ALIGN_MIN_SCALE_STEP: u64 = 0x8000;
pub const CRATER_ALIGN_MIN_CORRELATION: u64 = 0x10000;
pub const CRATER_ALIGN_MAX_TURN_STEP: u64 = 0x20000;
pub const CRATER_ALIGN_MAX_MOVE_STEP: u64 = 0x40000;
pub const CRATER_ALIGN_RANK: u64 = 0x80000;
pub const CRATER_ALIGN_MIN_POINTS: u64 = 0x100000;
pub const CRATER_ALIGN_MIN_MOVE: u64 = 0x200000;
pub const CRATER_ALIGN_MIN_TURN: u64 = 0x400000;
pub const CRATER_ALIGN_STOP_BELOW: u64 = 0x800000;
pub const CRATER_ALIGN_DEGENERATE: u64 = 0x1000000;
pub const CRATER_ALIGN_ALLOW_MIRRORED: u64 = 0x2000000;
pub const CRATER_ALIGN_LIMITS: u64 = 0x4000000;

// All zeros are no settings.
unsafe impl Zeroable for CraterAlignSettings {}
impl Settings for CraterAlignSettings {
    const ALL: u64 = 0x7ffffff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_align_points`. Begin with `CRATER_ALIGN_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterAlignPointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ALIGN_POINTS_METHOD`.
    pub set: u64,
    /// `boxes` finds a rough place from the boxes around both clouds, and with `scale` the size,
    /// too. `soft` is an exact fit where every point follows several others; it needs a `start`
    /// that is roughly right. `both` does one after the other, and with `scale` only the first.
    /// Default: `both`.
    pub method: i32,
    /// For `soft`: where to start. Default: no movement.
    pub start: [f32; 16],
    /// Default: 50.
    pub iterations: u32,
    /// For `boxes` and `both`: also find the size. Default: false.
    pub scale: u8,
    /// For `soft`: how many points each one follows. Default: 4.
    pub neighbors: u32,
    /// For `soft`: from which distance on they count less. Default: 0.05.
    pub softness: f64,
    pub share: f64,
    pub max_distance: f64,
    pub samples: f64,
    pub robust: i32,
    pub robust_size: f64,
    /// With `scale`: the smallest size to try.
    pub min_scale: f64,
    /// With `scale`: the largest size to try. For the other settings see `align`.
    pub max_scale: f64,
    pub min_points: u32,
    pub min_move: f64,
    pub min_turn: f64,
    pub stop_below: f64,
    pub degenerate: f64,
    pub allow_mirrored: u8,
    pub limits: f64,
}
pub const CRATER_ALIGN_POINTS_METHOD: u64 = 0x1;
pub const CRATER_ALIGN_POINTS_START: u64 = 0x2;
pub const CRATER_ALIGN_POINTS_ITERATIONS: u64 = 0x4;
pub const CRATER_ALIGN_POINTS_SCALE: u64 = 0x8;
pub const CRATER_ALIGN_POINTS_NEIGHBORS: u64 = 0x10;
pub const CRATER_ALIGN_POINTS_SOFTNESS: u64 = 0x20;
pub const CRATER_ALIGN_POINTS_SHARE: u64 = 0x40;
pub const CRATER_ALIGN_POINTS_MAX_DISTANCE: u64 = 0x80;
pub const CRATER_ALIGN_POINTS_SAMPLES: u64 = 0x100;
pub const CRATER_ALIGN_POINTS_ROBUST: u64 = 0x200;
pub const CRATER_ALIGN_POINTS_ROBUST_SIZE: u64 = 0x400;
pub const CRATER_ALIGN_POINTS_MIN_SCALE: u64 = 0x800;
pub const CRATER_ALIGN_POINTS_MAX_SCALE: u64 = 0x1000;
pub const CRATER_ALIGN_POINTS_MIN_POINTS: u64 = 0x2000;
pub const CRATER_ALIGN_POINTS_MIN_MOVE: u64 = 0x4000;
pub const CRATER_ALIGN_POINTS_MIN_TURN: u64 = 0x8000;
pub const CRATER_ALIGN_POINTS_STOP_BELOW: u64 = 0x10000;
pub const CRATER_ALIGN_POINTS_DEGENERATE: u64 = 0x20000;
pub const CRATER_ALIGN_POINTS_ALLOW_MIRRORED: u64 = 0x40000;
pub const CRATER_ALIGN_POINTS_LIMITS: u64 = 0x80000;

// All zeros are no settings.
unsafe impl Zeroable for CraterAlignPointsSettings {}
impl Settings for CraterAlignPointsSettings {
    const ALL: u64 = 0xfffff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_boolean_chain`. Begin with `CRATER_BOOLEAN_CHAIN_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterBooleanChainSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_BOOLEAN_CHAIN_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the first mesh is: 16 numbers, column after column.
    pub place: [f32; 16],
    /// Default: false.
    pub allow_open: u8,
    /// Triangles this close count as touching. Default: 0.
    pub tolerance: f64,
    /// The same as a share of the size of the triangles. Default: 0.
    pub relative_tolerance: f64,
    /// Triangles in one plane give no lines (`ignore`), the outline of the area they share
    /// (`areas`, default), or `all`: also the points and lines where they only touch.
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_BOOLEAN_CHAIN_REJECT: u64 = 0x1;
pub const CRATER_BOOLEAN_CHAIN_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_BOOLEAN_CHAIN_PLACE: u64 = 0x4;
pub const CRATER_BOOLEAN_CHAIN_ALLOW_OPEN: u64 = 0x8;
pub const CRATER_BOOLEAN_CHAIN_TOLERANCE: u64 = 0x10;
pub const CRATER_BOOLEAN_CHAIN_RELATIVE_TOLERANCE: u64 = 0x20;
pub const CRATER_BOOLEAN_CHAIN_FLAT: u64 = 0x40;
pub const CRATER_BOOLEAN_CHAIN_LIMITS: u64 = 0x80;

// All zeros are no settings.
unsafe impl Zeroable for CraterBooleanChainSettings {}
impl Settings for CraterBooleanChainSettings {
    const ALL: u64 = 0xff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_closest_points`. Begin with `CRATER_CLOSEST_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterClosestPointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CLOSEST_POINTS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_CLOSEST_POINTS_REJECT: u64 = 0x1;
pub const CRATER_CLOSEST_POINTS_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterClosestPointsSettings {}
impl Settings for CraterClosestPointsSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_collisions`. Begin with `CRATER_COLLISIONS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterCollisionsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_COLLISIONS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Triangles this close count as touching. Default: 0.
    pub tolerance: f64,
    /// The same as a share of the size of the triangles. Default: 1e-9.
    pub relative_tolerance: f64,
    /// Triangles in one plane count never (`ignore`), when they share area (`overlap`, default),
    /// or already when they `touch`.
    pub flat: i32,
}
pub const CRATER_COLLISIONS_REJECT: u64 = 0x1;
pub const CRATER_COLLISIONS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_COLLISIONS_PLACES: u64 = 0x4;
pub const CRATER_COLLISIONS_TOLERANCE: u64 = 0x8;
pub const CRATER_COLLISIONS_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_COLLISIONS_FLAT: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterCollisionsSettings {}
impl Settings for CraterCollisionsSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_compare`. Begin with `CRATER_COMPARE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterCompareSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_COMPARE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// The number of points to measure on every triangle is the square of this. Default: 2.
    pub detail: u32,
    /// Measure only from the first mesh to the second. The numbers for the way back are NaN.
    /// Default: false.
    pub one_way: u8,
    pub limits: f64,
}
pub const CRATER_COMPARE_REJECT: u64 = 0x1;
pub const CRATER_COMPARE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_COMPARE_PLACES: u64 = 0x4;
pub const CRATER_COMPARE_DETAIL: u64 = 0x8;
pub const CRATER_COMPARE_ONE_WAY: u64 = 0x10;
pub const CRATER_COMPARE_LIMITS: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterCompareSettings {}
impl Settings for CraterCompareSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_compare_points`. Begin with `CRATER_COMPARE_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterComparePointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_COMPARE_POINTS_SHARE`.
    pub set: u64,
    /// Count only this share of the points, the nearest ones. Default: 1.
    pub share: f64,
    /// Count only points that are no farther.
    pub max_distance: f64,
    /// Look at no more than this many points of each cloud. Default: all.
    pub samples: u32,
    /// Also return which points belong together. Default: false.
    pub pairs: u8,
    pub limits: f64,
}
pub const CRATER_COMPARE_POINTS_SHARE: u64 = 0x1;
pub const CRATER_COMPARE_POINTS_MAX_DISTANCE: u64 = 0x2;
pub const CRATER_COMPARE_POINTS_SAMPLES: u64 = 0x4;
pub const CRATER_COMPARE_POINTS_PAIRS: u64 = 0x8;
pub const CRATER_COMPARE_POINTS_LIMITS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterComparePointsSettings {}
impl Settings for CraterComparePointsSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_components`. Begin with `CRATER_COMPONENTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterComponentsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_COMPONENTS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub connected_by: i32,
}
pub const CRATER_COMPONENTS_REJECT: u64 = 0x1;
pub const CRATER_COMPONENTS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_COMPONENTS_CONNECTED_BY: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterComponentsSettings {}
impl Settings for CraterComponentsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_contacts`. Begin with `CRATER_CONTACTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterContactsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CONTACTS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Stop at the first contact, to learn quickly whether two meshes touch. Default: false.
    pub only_first: u8,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
}
pub const CRATER_CONTACTS_REJECT: u64 = 0x1;
pub const CRATER_CONTACTS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_CONTACTS_PLACES: u64 = 0x4;
pub const CRATER_CONTACTS_ONLY_FIRST: u64 = 0x8;
pub const CRATER_CONTACTS_TOLERANCE: u64 = 0x10;
pub const CRATER_CONTACTS_RELATIVE_TOLERANCE: u64 = 0x20;
pub const CRATER_CONTACTS_FLAT: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterContactsSettings {}
impl Settings for CraterContactsSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_contains`. Begin with `CRATER_CONTAINS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterContainsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CONTAINS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// The mesh is an open surface, and the space behind it counts as its inside. Default:
    /// false.
    pub sheet: u8,
}
pub const CRATER_CONTAINS_REJECT: u64 = 0x1;
pub const CRATER_CONTAINS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_CONTAINS_SHEET: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterContainsSettings {}
impl Settings for CraterContainsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_convex_hull`. Begin with `CRATER_CONVEX_HULL_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterConvexHullSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CONVEX_HULL_INVALID`.
    pub set: u64,
    /// Points that are not finite numbers are an error (`stop`, default) or left out (`skip`).
    pub invalid: i32,
    /// Whether repeated points count once (`merge`, default) or are an error (`stop`).
    pub duplicates: i32,
}
pub const CRATER_CONVEX_HULL_INVALID: u64 = 0x1;
pub const CRATER_CONVEX_HULL_DUPLICATES: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterConvexHullSettings {}
impl Settings for CraterConvexHullSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_convex_hull_2d`. Begin with `CRATER_CONVEX_HULL_2D_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterConvexHull2dSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CONVEX_HULL_2D_INVALID`.
    pub set: u64,
    pub invalid: i32,
    pub duplicates: i32,
}
pub const CRATER_CONVEX_HULL_2D_INVALID: u64 = 0x1;
pub const CRATER_CONVEX_HULL_2D_DUPLICATES: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterConvexHull2dSettings {}
impl Settings for CraterConvexHull2dSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_curvature`. Begin with `CRATER_CURVATURE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterCurvatureSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CURVATURE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// How the surface is shared out among the vertices. Default: `voronoi`.
    pub areas: i32,
    /// Also return `kinds`, `shape_index` and `curvedness`. Default: false.
    pub details: u8,
    /// Places that bend less than this count as flat in `kinds`. Default: 1e-9. Needs `details`.
    pub flat_below: f64,
}
pub const CRATER_CURVATURE_REJECT: u64 = 0x1;
pub const CRATER_CURVATURE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_CURVATURE_AREAS: u64 = 0x4;
pub const CRATER_CURVATURE_DETAILS: u64 = 0x8;
pub const CRATER_CURVATURE_FLAT_BELOW: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterCurvatureSettings {}
impl Settings for CraterCurvatureSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_curvature_directions`. Begin with `CRATER_CURVATURE_DIRECTIONS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterCurvatureDirectionsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_CURVATURE_DIRECTIONS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Look at the vertices within this many edges. Default: 1.
    pub rings: u32,
    /// As in `curvature`.
    pub areas: i32,
    /// Places whose two curvatures are nearly equal, up to this share, have no direction.
    /// Default: 0.000001.
    pub round_below: f64,
    pub limits: f64,
}
pub const CRATER_CURVATURE_DIRECTIONS_REJECT: u64 = 0x1;
pub const CRATER_CURVATURE_DIRECTIONS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_CURVATURE_DIRECTIONS_RINGS: u64 = 0x4;
pub const CRATER_CURVATURE_DIRECTIONS_AREAS: u64 = 0x8;
pub const CRATER_CURVATURE_DIRECTIONS_ROUND_BELOW: u64 = 0x10;
pub const CRATER_CURVATURE_DIRECTIONS_LIMITS: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterCurvatureDirectionsSettings {}
impl Settings for CraterCurvatureDirectionsSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_deform`. Begin with `CRATER_DEFORM_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterDeformSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_DEFORM_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Only these vertices may follow. Default: all.
    pub free: *const u32,
    /// How many numbers there are.
    pub free_count: usize,
    /// Whether short edges hold tighter (`length`). Default: `equal`.
    pub weights: i32,
    /// The most steps of the solver. Default: 1024.
    pub iterations: u32,
    /// Stop when the error is at most this share of the first one. Default: 1e-10.
    pub tolerance: f64,
    /// Stop when the error is at most this. Default: 1e-12.
    pub absolute_tolerance: f64,
    pub limits: f64,
}
pub const CRATER_DEFORM_REJECT: u64 = 0x1;
pub const CRATER_DEFORM_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_DEFORM_FREE: u64 = 0x4;
pub const CRATER_DEFORM_WEIGHTS: u64 = 0x8;
pub const CRATER_DEFORM_ITERATIONS: u64 = 0x10;
pub const CRATER_DEFORM_TOLERANCE: u64 = 0x20;
pub const CRATER_DEFORM_ABSOLUTE_TOLERANCE: u64 = 0x40;
pub const CRATER_DEFORM_LIMITS: u64 = 0x80;

// All zeros are no settings.
unsafe impl Zeroable for CraterDeformSettings {}
impl Settings for CraterDeformSettings {
    const ALL: u64 = 0xff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_distance`. Begin with `CRATER_DISTANCE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterDistanceSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_DISTANCE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Meshes this close count as touching. Default: 0.
    pub tolerance: f64,
    /// Look for the nearest place without rounding on the way, and round only the result.
    /// Slower. Default: false.
    pub exact: u8,
    pub limits: f64,
}
pub const CRATER_DISTANCE_REJECT: u64 = 0x1;
pub const CRATER_DISTANCE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_DISTANCE_PLACES: u64 = 0x4;
pub const CRATER_DISTANCE_TOLERANCE: u64 = 0x8;
pub const CRATER_DISTANCE_EXACT: u64 = 0x10;
pub const CRATER_DISTANCE_LIMITS: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterDistanceSettings {}
impl Settings for CraterDistanceSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_distance_field`. Begin with `CRATER_DISTANCE_FIELD_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterDistanceFieldSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_DISTANCE_FIELD_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// The number of values along x, y and z, or one number for all three. Default: 64.
    pub size: [u32; 3],
    /// The space around the mesh. Default: a tenth of its largest side.
    pub padding: f64,
    /// Negative inside the mesh, which must be closed. `winding` also counts places where parts
    /// overlap as inside, and `sheet` takes the back of an open surface as the inside. Default:
    /// `parity`.
    pub signed: i32,
    /// Also return the nearest triangle for each value. Default: false.
    pub triangles: u8,
    pub limits: f64,
}
pub const CRATER_DISTANCE_FIELD_REJECT: u64 = 0x1;
pub const CRATER_DISTANCE_FIELD_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_DISTANCE_FIELD_SIZE: u64 = 0x4;
pub const CRATER_DISTANCE_FIELD_PADDING: u64 = 0x8;
pub const CRATER_DISTANCE_FIELD_SIGNED: u64 = 0x10;
pub const CRATER_DISTANCE_FIELD_TRIANGLES: u64 = 0x20;
pub const CRATER_DISTANCE_FIELD_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterDistanceFieldSettings {}
impl Settings for CraterDistanceFieldSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_downsample`. Begin with `CRATER_DOWNSAMPLE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterDownsampleSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_DOWNSAMPLE_KEEP_POINT`.
    pub set: u64,
    /// What stays of each cube: the `average` (default), the point `nearest` to it, or the
    /// `first` one.
    pub keep_point: i32,
    /// A corner of the grid. Default: 0, 0, 0.
    pub origin: [f64; 3],
    pub limits: f64,
}
pub const CRATER_DOWNSAMPLE_KEEP_POINT: u64 = 0x1;
pub const CRATER_DOWNSAMPLE_ORIGIN: u64 = 0x2;
pub const CRATER_DOWNSAMPLE_LIMITS: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterDownsampleSettings {}
impl Settings for CraterDownsampleSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_edges`. Begin with `CRATER_EDGES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterEdgesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_EDGES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_EDGES_REJECT: u64 = 0x1;
pub const CRATER_EDGES_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterEdgesSettings {}
impl Settings for CraterEdgesSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_estimate_normals`. Begin with `CRATER_ESTIMATE_NORMALS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterEstimateNormalsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ESTIMATE_NORMALS_NEIGHBORS`.
    pub set: u64,
    /// Default: 16.
    pub neighbors: u32,
    /// All normals point away from this place, for example one inside the shape.
    pub away_from: [f64; 3],
    /// All normals point to this place, for example the scanner.
    pub towards: [f64; 3],
    /// Leave each normal on the side where it falls, which can differ between neighbours.
    /// Default: false.
    pub unoriented: u8,
}
pub const CRATER_ESTIMATE_NORMALS_NEIGHBORS: u64 = 0x1;
pub const CRATER_ESTIMATE_NORMALS_AWAY_FROM: u64 = 0x2;
pub const CRATER_ESTIMATE_NORMALS_TOWARDS: u64 = 0x4;
pub const CRATER_ESTIMATE_NORMALS_UNORIENTED: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterEstimateNormalsSettings {}
impl Settings for CraterEstimateNormalsSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_extract`. Begin with `CRATER_EXTRACT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterExtractSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_EXTRACT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Keep all vertices, so that their numbers stay the same. Default: false.
    pub keep_vertices: u8,
    pub limits: f64,
}
pub const CRATER_EXTRACT_REJECT: u64 = 0x1;
pub const CRATER_EXTRACT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_EXTRACT_KEEP_VERTICES: u64 = 0x4;
pub const CRATER_EXTRACT_LIMITS: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterExtractSettings {}
impl Settings for CraterExtractSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_face_normals`. Begin with `CRATER_FACE_NORMALS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFaceNormalsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FACE_NORMALS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_FACE_NORMALS_REJECT: u64 = 0x1;
pub const CRATER_FACE_NORMALS_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterFaceNormalsSettings {}
impl Settings for CraterFaceNormalsSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_feature_lines`. Begin with `CRATER_FEATURE_LINES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFeatureLinesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FEATURE_LINES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: `sharp`.
    pub kind: i32,
    /// Default: 30.0.
    pub angle: f64,
}
pub const CRATER_FEATURE_LINES_REJECT: u64 = 0x1;
pub const CRATER_FEATURE_LINES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_FEATURE_LINES_KIND: u64 = 0x4;
pub const CRATER_FEATURE_LINES_ANGLE: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterFeatureLinesSettings {}
impl Settings for CraterFeatureLinesSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_field_boolean`. Begin with `CRATER_FIELD_BOOLEAN_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFieldBooleanSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FIELD_BOOLEAN_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Grid steps along the longest side, 8 to 512. Default: 64.
    pub resolution: u32,
    /// Default: false.
    pub allow_open: u8,
    pub sheets: i32,
}
pub const CRATER_FIELD_BOOLEAN_REJECT: u64 = 0x1;
pub const CRATER_FIELD_BOOLEAN_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_FIELD_BOOLEAN_PLACES: u64 = 0x4;
pub const CRATER_FIELD_BOOLEAN_RESOLUTION: u64 = 0x8;
pub const CRATER_FIELD_BOOLEAN_ALLOW_OPEN: u64 = 0x10;
pub const CRATER_FIELD_BOOLEAN_SHEETS: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterFieldBooleanSettings {}
impl Settings for CraterFieldBooleanSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_fit_points`. Begin with `CRATER_FIT_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFitPointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FIT_POINTS_WEIGHTS`.
    pub set: u64,
    /// One number per pair: how much it counts.
    pub weights: *const f32,
    /// How many numbers there are.
    pub weights_count: usize,
    /// Also find the size. Default: false.
    pub scale: u8,
    /// The smallest size that counts. Needs `scale`, like the next three and `limits`.
    pub min_scale: f64,
    /// The largest size that counts.
    pub max_scale: f64,
    /// Whether a size outside of these limits is an error (`stop`, default) or is set to the
    /// limit (`clamp`).
    pub scale_limit: i32,
    /// How alike both shapes must be for a size to make sense.
    pub min_correlation: f64,
    /// From which share on points on a line or in one place are refused.
    pub degenerate: f64,
    /// Return the best turn for mirrored points instead of an error. Default: false.
    pub allow_mirrored: u8,
    pub limits: f64,
}
pub const CRATER_FIT_POINTS_WEIGHTS: u64 = 0x1;
pub const CRATER_FIT_POINTS_SCALE: u64 = 0x2;
pub const CRATER_FIT_POINTS_MIN_SCALE: u64 = 0x4;
pub const CRATER_FIT_POINTS_MAX_SCALE: u64 = 0x8;
pub const CRATER_FIT_POINTS_SCALE_LIMIT: u64 = 0x10;
pub const CRATER_FIT_POINTS_MIN_CORRELATION: u64 = 0x20;
pub const CRATER_FIT_POINTS_DEGENERATE: u64 = 0x40;
pub const CRATER_FIT_POINTS_ALLOW_MIRRORED: u64 = 0x80;
pub const CRATER_FIT_POINTS_LIMITS: u64 = 0x100;

// All zeros are no settings.
unsafe impl Zeroable for CraterFitPointsSettings {}
impl Settings for CraterFitPointsSettings {
    const ALL: u64 = 0x1ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_flip`. Begin with `CRATER_FLIP_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFlipSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FLIP_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_FLIP_REJECT: u64 = 0x1;
pub const CRATER_FLIP_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterFlipSettings {}
impl Settings for CraterFlipSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_from_polygons`. Begin with `CRATER_FROM_POLYGONS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterFromPolygonsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_FROM_POLYGONS_METHOD`.
    pub set: u64,
    /// `best` (default) also works for faces with dents; `fan` is only right for faces without.
    pub method: i32,
    /// Accept faces that are not quite flat. Default: true.
    pub bent: u8,
    /// With `bent=false`: faces whose corners are no farther than this from one plane still
    /// count as flat.
    pub max_dent: f64,
    /// Move the mesh to the origin and scale it, for places far away such as map coordinates.
    /// Default: false.
    pub recenter: u8,
    pub limits: f64,
}
pub const CRATER_FROM_POLYGONS_METHOD: u64 = 0x1;
pub const CRATER_FROM_POLYGONS_BENT: u64 = 0x2;
pub const CRATER_FROM_POLYGONS_MAX_DENT: u64 = 0x4;
pub const CRATER_FROM_POLYGONS_RECENTER: u64 = 0x8;
pub const CRATER_FROM_POLYGONS_LIMITS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterFromPolygonsSettings {}
impl Settings for CraterFromPolygonsSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_geodesic_distances`. Begin with `CRATER_GEODESIC_DISTANCES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGeodesicDistancesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_GEODESIC_DISTANCES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// The shortest way of all, and slower. Without it, up to a few percent longer. Default:
    /// false.
    pub exact: u8,
    /// Only walk along the edges of the mesh. Default: false.
    pub edges_only: u8,
    /// Whether the edges of triangles without area count (`keep`, default) or not (`skip`).
    pub flat: i32,
}
pub const CRATER_GEODESIC_DISTANCES_REJECT: u64 = 0x1;
pub const CRATER_GEODESIC_DISTANCES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_GEODESIC_DISTANCES_EXACT: u64 = 0x4;
pub const CRATER_GEODESIC_DISTANCES_EDGES_ONLY: u64 = 0x8;
pub const CRATER_GEODESIC_DISTANCES_FLAT: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterGeodesicDistancesSettings {}
impl Settings for CraterGeodesicDistancesSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_geodesic_path`. Begin with `CRATER_GEODESIC_PATH_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGeodesicPathSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_GEODESIC_PATH_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: true.
    pub exact: u8,
    pub edges_only: u8,
    pub flat: i32,
}
pub const CRATER_GEODESIC_PATH_REJECT: u64 = 0x1;
pub const CRATER_GEODESIC_PATH_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_GEODESIC_PATH_EXACT: u64 = 0x4;
pub const CRATER_GEODESIC_PATH_EDGES_ONLY: u64 = 0x8;
pub const CRATER_GEODESIC_PATH_FLAT: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterGeodesicPathSettings {}
impl Settings for CraterGeodesicPathSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_imprint`. Begin with `CRATER_IMPRINT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterImprintSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_IMPRINT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_IMPRINT_REJECT: u64 = 0x1;
pub const CRATER_IMPRINT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_IMPRINT_PLACES: u64 = 0x4;
pub const CRATER_IMPRINT_TOLERANCE: u64 = 0x8;
pub const CRATER_IMPRINT_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_IMPRINT_FLAT: u64 = 0x20;
pub const CRATER_IMPRINT_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterImprintSettings {}
impl Settings for CraterImprintSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_intersect`. Begin with `CRATER_INTERSECT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterIntersectSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_INTERSECT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Default: false.
    pub allow_open: u8,
    pub sheets: i32,
}
pub const CRATER_INTERSECT_REJECT: u64 = 0x1;
pub const CRATER_INTERSECT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_INTERSECT_PLACES: u64 = 0x4;
pub const CRATER_INTERSECT_ALLOW_OPEN: u64 = 0x8;
pub const CRATER_INTERSECT_SHEETS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterIntersectSettings {}
impl Settings for CraterIntersectSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_intersection_lines`. Begin with `CRATER_INTERSECTION_LINES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterIntersectionLinesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_INTERSECTION_LINES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Triangles this close count as touching. Default: 0.
    pub tolerance: f64,
    /// The same as a share of the size of the triangles. Default: 0.
    pub relative_tolerance: f64,
    /// With `all`, also the lines where two triangles in one plane only touch. Default:
    /// `ignore`. For the areas that flat parts share, see `contacts`.
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_INTERSECTION_LINES_REJECT: u64 = 0x1;
pub const CRATER_INTERSECTION_LINES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_INTERSECTION_LINES_PLACES: u64 = 0x4;
pub const CRATER_INTERSECTION_LINES_TOLERANCE: u64 = 0x8;
pub const CRATER_INTERSECTION_LINES_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_INTERSECTION_LINES_FLAT: u64 = 0x20;
pub const CRATER_INTERSECTION_LINES_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterIntersectionLinesSettings {}
impl Settings for CraterIntersectionLinesSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_intersection_network`. Begin with `CRATER_INTERSECTION_NETWORK_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterIntersectionNetworkSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_INTERSECTION_NETWORK_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_INTERSECTION_NETWORK_REJECT: u64 = 0x1;
pub const CRATER_INTERSECTION_NETWORK_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_INTERSECTION_NETWORK_PLACES: u64 = 0x4;
pub const CRATER_INTERSECTION_NETWORK_TOLERANCE: u64 = 0x8;
pub const CRATER_INTERSECTION_NETWORK_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_INTERSECTION_NETWORK_FLAT: u64 = 0x20;
pub const CRATER_INTERSECTION_NETWORK_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterIntersectionNetworkSettings {}
impl Settings for CraterIntersectionNetworkSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_isobands`. Begin with `CRATER_ISOBANDS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterIsobandsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ISOBANDS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub limits: f64,
}
pub const CRATER_ISOBANDS_REJECT: u64 = 0x1;
pub const CRATER_ISOBANDS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_ISOBANDS_LIMITS: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterIsobandsSettings {}
impl Settings for CraterIsobandsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_isolines`. Begin with `CRATER_ISOLINES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterIsolinesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ISOLINES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Vertices this close to a level count as on it. Default: 0.
    pub tolerance: f64,
    /// Also return the edges inside of faces that are on a level as a whole. Default: false.
    pub flat_edges: u8,
    pub limits: f64,
}
pub const CRATER_ISOLINES_REJECT: u64 = 0x1;
pub const CRATER_ISOLINES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_ISOLINES_TOLERANCE: u64 = 0x4;
pub const CRATER_ISOLINES_FLAT_EDGES: u64 = 0x8;
pub const CRATER_ISOLINES_LIMITS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterIsolinesSettings {}
impl Settings for CraterIsolinesSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_level_set`. Begin with `CRATER_LEVEL_SET_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterLevelSetSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_LEVEL_SET_LEVEL`.
    pub set: u64,
    /// Default: 0.0.
    pub level: f64,
    pub limits: f64,
}
pub const CRATER_LEVEL_SET_LEVEL: u64 = 0x1;
pub const CRATER_LEVEL_SET_LIMITS: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterLevelSetSettings {}
impl Settings for CraterLevelSetSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_locate`. Begin with `CRATER_LOCATE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterLocateSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_LOCATE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// As in `contains`.
    pub sheet: u8,
}
pub const CRATER_LOCATE_REJECT: u64 = 0x1;
pub const CRATER_LOCATE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_LOCATE_SHEET: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterLocateSettings {}
impl Settings for CraterLocateSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_measure`. Begin with `CRATER_MEASURE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMeasureSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_MEASURE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Also look for places where the mesh cuts or touches itself. Default: false.
    pub crossings: u8,
    pub limits: f64,
}
pub const CRATER_MEASURE_REJECT: u64 = 0x1;
pub const CRATER_MEASURE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_MEASURE_CROSSINGS: u64 = 0x4;
pub const CRATER_MEASURE_LIMITS: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterMeasureSettings {}
impl Settings for CraterMeasureSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_merge`. Begin with `CRATER_MERGE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMergeSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_MERGE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    pub limits: f64,
}
pub const CRATER_MERGE_REJECT: u64 = 0x1;
pub const CRATER_MERGE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_MERGE_PLACES: u64 = 0x4;
pub const CRATER_MERGE_LIMITS: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterMergeSettings {}
impl Settings for CraterMergeSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_minkowski_difference`. Begin with `CRATER_MINKOWSKI_DIFFERENCE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMinkowskiDifferenceSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_MINKOWSKI_DIFFERENCE_LIMITS`.
    pub set: u64,
    pub limits: f64,
}
pub const CRATER_MINKOWSKI_DIFFERENCE_LIMITS: u64 = 0x1;

// All zeros are no settings.
unsafe impl Zeroable for CraterMinkowskiDifferenceSettings {}
impl Settings for CraterMinkowskiDifferenceSettings {
    const ALL: u64 = 0x1;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_minkowski_sum`. Begin with `CRATER_MINKOWSKI_SUM_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMinkowskiSumSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_MINKOWSKI_SUM_LIMITS`.
    pub set: u64,
    pub limits: f64,
}
pub const CRATER_MINKOWSKI_SUM_LIMITS: u64 = 0x1;

// All zeros are no settings.
unsafe impl Zeroable for CraterMinkowskiSumSettings {}
impl Settings for CraterMinkowskiSumSettings {
    const ALL: u64 = 0x1;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_nearest_sources`. Begin with `CRATER_NEAREST_SOURCES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterNearestSourcesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_NEAREST_SOURCES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub exact: u8,
    pub edges_only: u8,
    pub flat: i32,
}
pub const CRATER_NEAREST_SOURCES_REJECT: u64 = 0x1;
pub const CRATER_NEAREST_SOURCES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_NEAREST_SOURCES_EXACT: u64 = 0x4;
pub const CRATER_NEAREST_SOURCES_EDGES_ONLY: u64 = 0x8;
pub const CRATER_NEAREST_SOURCES_FLAT: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterNearestSourcesSettings {}
impl Settings for CraterNearestSourcesSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_offset`. Begin with `CRATER_OFFSET_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOffsetSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_OFFSET_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Vertices whose faces point in opposite directions have no clear way to go: `stop` with an
    /// error (default), or let them `stay`.
    pub unclear: i32,
    /// How to look for places where the result cuts itself: `exact` (default), only by the
    /// `boxes` around the triangles, which finds too many and leaves out neighbours, or not at
    /// all (`none`).
    pub crossings: i32,
    /// Give an error when the result cuts itself. Default: false.
    pub stop_on_crossing: u8,
    /// The normals of the result: new ones for each of its `layers` (default), those of the
    /// `source`, or `none`.
    pub normals: i32,
    pub limits: f64,
}
pub const CRATER_OFFSET_REJECT: u64 = 0x1;
pub const CRATER_OFFSET_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_OFFSET_UNCLEAR: u64 = 0x4;
pub const CRATER_OFFSET_CROSSINGS: u64 = 0x8;
pub const CRATER_OFFSET_STOP_ON_CROSSING: u64 = 0x10;
pub const CRATER_OFFSET_NORMALS: u64 = 0x20;
pub const CRATER_OFFSET_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterOffsetSettings {}
impl Settings for CraterOffsetSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_open_edges`. Begin with `CRATER_OPEN_EDGES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOpenEdgesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_OPEN_EDGES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_OPEN_EDGES_REJECT: u64 = 0x1;
pub const CRATER_OPEN_EDGES_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterOpenEdgesSettings {}
impl Settings for CraterOpenEdgesSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_orient`. Begin with `CRATER_ORIENT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOrientSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ORIENT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// With `false`, faces only turn to the same side as their neighbours. Default: true.
    pub outwards: u8,
}
pub const CRATER_ORIENT_REJECT: u64 = 0x1;
pub const CRATER_ORIENT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_ORIENT_OUTWARDS: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterOrientSettings {}
impl Settings for CraterOrientSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_oriented_box`. Begin with `CRATER_ORIENTED_BOX_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOrientedBoxSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_ORIENTED_BOX_TIGHT`.
    pub set: u64,
    /// Look along every face of the convex hull. It takes longer and finds a smaller box.
    /// Default: false.
    pub tight: u8,
    /// Needs `tight`.
    pub limits: f64,
}
pub const CRATER_ORIENTED_BOX_TIGHT: u64 = 0x1;
pub const CRATER_ORIENTED_BOX_LIMITS: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterOrientedBoxSettings {}
impl Settings for CraterOrientedBoxSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_outer_shell`. Begin with `CRATER_OUTER_SHELL_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOuterShellSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_OUTER_SHELL_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// What counts as inside. Without it, every closed part counts as solid on its own.
    /// `winding` takes the parts together as their triangles face, and `parity` everything with
    /// an odd number of walls around it.
    pub fill: i32,
    /// As in `boolean_chain`, like the settings after it. They need `fill`.
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_OUTER_SHELL_REJECT: u64 = 0x1;
pub const CRATER_OUTER_SHELL_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_OUTER_SHELL_FILL: u64 = 0x4;
pub const CRATER_OUTER_SHELL_TOLERANCE: u64 = 0x8;
pub const CRATER_OUTER_SHELL_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_OUTER_SHELL_FLAT: u64 = 0x20;
pub const CRATER_OUTER_SHELL_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterOuterShellSettings {}
impl Settings for CraterOuterShellSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_outliers`. Begin with `CRATER_OUTLIERS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterOutliersSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_OUTLIERS_NEIGHBORS`.
    pub set: u64,
    /// How many neighbours count. Default: 16.
    pub neighbors: u32,
    /// Points whose neighbours are this many standard deviations farther away than usual are
    /// outliers. Default: 2.0.
    pub deviations: f64,
    /// Instead: points with fewer than `neighbors` others within this distance are outliers.
    pub distance: f64,
    pub limits: f64,
}
pub const CRATER_OUTLIERS_NEIGHBORS: u64 = 0x1;
pub const CRATER_OUTLIERS_DEVIATIONS: u64 = 0x2;
pub const CRATER_OUTLIERS_DISTANCE: u64 = 0x4;
pub const CRATER_OUTLIERS_LIMITS: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterOutliersSettings {}
impl Settings for CraterOutliersSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_point_neighbors`. Begin with `CRATER_POINT_NEIGHBORS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterPointNeighborsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_POINT_NEIGHBORS_QUERIES`.
    pub set: u64,
    /// Default: the points themselves.
    pub queries: *const f32,
    /// How many of them there are, with three numbers each.
    pub queries_count: usize,
    /// How many. Default: 1.
    pub count: u32,
    /// Instead: all within this distance.
    pub distance: f64,
}
pub const CRATER_POINT_NEIGHBORS_QUERIES: u64 = 0x1;
pub const CRATER_POINT_NEIGHBORS_COUNT: u64 = 0x2;
pub const CRATER_POINT_NEIGHBORS_DISTANCE: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterPointNeighborsSettings {}
impl Settings for CraterPointNeighborsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_raycast`. Begin with `CRATER_RAYCAST_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterRaycastSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_RAYCAST_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: no limit.
    pub max_distance: f64,
}
pub const CRATER_RAYCAST_REJECT: u64 = 0x1;
pub const CRATER_RAYCAST_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_RAYCAST_MAX_DISTANCE: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterRaycastSettings {}
impl Settings for CraterRaycastSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_raycast_all`. Begin with `CRATER_RAYCAST_ALL_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterRaycastAllSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_RAYCAST_ALL_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: no limit.
    pub max_distance: f64,
}
pub const CRATER_RAYCAST_ALL_REJECT: u64 = 0x1;
pub const CRATER_RAYCAST_ALL_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_RAYCAST_ALL_MAX_DISTANCE: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterRaycastAllSettings {}
impl Settings for CraterRaycastAllSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_reconstruct`. Begin with `CRATER_RECONSTRUCT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterReconstructSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_RECONSTRUCT_RESOLUTION`.
    pub set: u64,
    /// The number of grid steps per side. Default: 64.
    pub resolution: u32,
    /// How many points shape each place. Default: 12.
    pub neighbors: u32,
    /// Points that are farther away than this do not count. Default: found from the cloud.
    pub radius: f64,
    /// How fast the influence of a point fades with its distance. Default: 0.15.
    pub falloff: f64,
    /// Grid steps of free space around the cloud. Default: 2.5.
    pub padding: f64,
    /// Repeated points count once (`merge`, default), all count (`keep`), or they are an error
    /// (`stop`).
    pub duplicates: i32,
    /// Take the surface at this signed distance from the points. Default: 0.
    pub level: f64,
    /// The size to work with when all points are at one place. Default: 1.
    pub degenerate_scale: f64,
    pub limits: f64,
    /// Return a `ReconstructResult`: also which points shape each vertex. Default: false.
    pub details: u8,
}
pub const CRATER_RECONSTRUCT_RESOLUTION: u64 = 0x1;
pub const CRATER_RECONSTRUCT_NEIGHBORS: u64 = 0x2;
pub const CRATER_RECONSTRUCT_RADIUS: u64 = 0x4;
pub const CRATER_RECONSTRUCT_FALLOFF: u64 = 0x8;
pub const CRATER_RECONSTRUCT_PADDING: u64 = 0x10;
pub const CRATER_RECONSTRUCT_DUPLICATES: u64 = 0x20;
pub const CRATER_RECONSTRUCT_LEVEL: u64 = 0x40;
pub const CRATER_RECONSTRUCT_DEGENERATE_SCALE: u64 = 0x80;
pub const CRATER_RECONSTRUCT_LIMITS: u64 = 0x100;
pub const CRATER_RECONSTRUCT_DETAILS: u64 = 0x200;

// All zeros are no settings.
unsafe impl Zeroable for CraterReconstructSettings {}
impl Settings for CraterReconstructSettings {
    const ALL: u64 = 0x3ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_remesh`. Begin with `CRATER_REMESH_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterRemeshSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_REMESH_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// More rounds make the triangles more even. Default: 5.
    pub iterations: u32,
    /// Edges sharper than this many degrees stay where they are. Default: 30.0.
    pub sharp_angle: f64,
    /// Open rims keep their shape and all their vertices, and only long edges get new ones. With
    /// `false`, vertices on rims may also move along or disappear. Default: true.
    pub keep_borders: u8,
    /// Vertices that stay exactly where they are.
    pub protect: *const u32,
    /// How many numbers there are.
    pub protect_count: usize,
    /// One number per triangle. The borders between different numbers stay.
    pub regions: *const u32,
    /// How many numbers there are.
    pub regions_count: usize,
    /// Whether sharp edges stay (`keep`, default) or are rounded (`ignore`).
    pub creases: i32,
    /// Edges change direction only where the surface stays `close` to the old one (default), or
    /// wherever it helps (`free`).
    pub flips: i32,
    /// Edges longer than this many times `edge_length` are split. Default: 4/3.
    pub split_above: f64,
    /// Edges shorter than this many times `edge_length` go. Default: 4/5.
    pub collapse_below: f64,
    /// No triangle may turn by this many degrees or more in one step. Default: 90.
    pub max_turn: f64,
    /// How far each round moves a vertex, from 0 to 1. Default: 0.2.
    pub strength: f64,
    /// Needs `protect` or `regions`.
    pub limits: f64,
}
pub const CRATER_REMESH_REJECT: u64 = 0x1;
pub const CRATER_REMESH_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_REMESH_ITERATIONS: u64 = 0x4;
pub const CRATER_REMESH_SHARP_ANGLE: u64 = 0x8;
pub const CRATER_REMESH_KEEP_BORDERS: u64 = 0x10;
pub const CRATER_REMESH_PROTECT: u64 = 0x20;
pub const CRATER_REMESH_REGIONS: u64 = 0x40;
pub const CRATER_REMESH_CREASES: u64 = 0x80;
pub const CRATER_REMESH_FLIPS: u64 = 0x100;
pub const CRATER_REMESH_SPLIT_ABOVE: u64 = 0x200;
pub const CRATER_REMESH_COLLAPSE_BELOW: u64 = 0x400;
pub const CRATER_REMESH_MAX_TURN: u64 = 0x800;
pub const CRATER_REMESH_STRENGTH: u64 = 0x1000;
pub const CRATER_REMESH_LIMITS: u64 = 0x2000;

// All zeros are no settings.
unsafe impl Zeroable for CraterRemeshSettings {}
impl Settings for CraterRemeshSettings {
    const ALL: u64 = 0x3fff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_repair`. Begin with `CRATER_REPAIR_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterRepairSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_REPAIR_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Which holes to fill: `all` of them, only the `flat` ones, or `none`. Default: `all`.
    pub holes: i32,
    /// Join open rims that run along each other, at most this far apart. This works for whole
    /// rims, not for single triangles. Default: only equal ones.
    pub stitch: f64,
    /// `false` leaves out the step that joins rims. Vertices at the same position count as one
    /// either way.
    pub join: u8,
    /// The most edges a hole can have to count as flat. Default: 256. Needs `holes="flat"`.
    pub max_hole_edges: u32,
    /// Which material new triangles get: the most `common` one at the rim (default), the one
    /// with the `lowest` number, or that of the rim if it is the `same` all around; otherwise
    /// the hole stays open. Needs `holes="flat"`; with `all`, new triangles get that of their
    /// neighbours.
    pub hole_material: i32,
    /// Give an error when a hole cannot be filled, instead of leaving it open. Needs
    /// `holes="flat"`.
    pub strict: u8,
    /// Double triangles go (`remove`, default), stay (`keep`), or are an error (`stop`). `keep`
    /// needs `holes="flat"` or `"none"`.
    pub duplicates: i32,
    /// `4` allows meshes four times as large as usual.
    pub limits: f64,
}
pub const CRATER_REPAIR_REJECT: u64 = 0x1;
pub const CRATER_REPAIR_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_REPAIR_HOLES: u64 = 0x4;
pub const CRATER_REPAIR_STITCH: u64 = 0x8;
pub const CRATER_REPAIR_JOIN: u64 = 0x10;
pub const CRATER_REPAIR_MAX_HOLE_EDGES: u64 = 0x20;
pub const CRATER_REPAIR_HOLE_MATERIAL: u64 = 0x40;
pub const CRATER_REPAIR_STRICT: u64 = 0x80;
pub const CRATER_REPAIR_DUPLICATES: u64 = 0x100;
pub const CRATER_REPAIR_LIMITS: u64 = 0x200;

// All zeros are no settings.
unsafe impl Zeroable for CraterRepairSettings {}
impl Settings for CraterRepairSettings {
    const ALL: u64 = 0x3ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_sample_surface`. Begin with `CRATER_SAMPLE_SURFACE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSampleSurfaceSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SAMPLE_SURFACE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: 0.
    pub seed: u32,
    /// Which numbers place the points: one from each of many equal parts of the surface
    /// (`strata`, default), or the `halton` sequence.
    pub pattern: i32,
    /// No two samples are closer. There can then be fewer than asked for.
    pub min_distance: f64,
    /// How often to look for a place for each sample. Default: 32. Needs `min_distance`.
    pub attempts: u32,
    /// Give an error when not all samples find a place. Default: false. Needs `min_distance`.
    pub exact_count: u8,
}
pub const CRATER_SAMPLE_SURFACE_REJECT: u64 = 0x1;
pub const CRATER_SAMPLE_SURFACE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SAMPLE_SURFACE_SEED: u64 = 0x4;
pub const CRATER_SAMPLE_SURFACE_PATTERN: u64 = 0x8;
pub const CRATER_SAMPLE_SURFACE_MIN_DISTANCE: u64 = 0x10;
pub const CRATER_SAMPLE_SURFACE_ATTEMPTS: u64 = 0x20;
pub const CRATER_SAMPLE_SURFACE_EXACT_COUNT: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterSampleSurfaceSettings {}
impl Settings for CraterSampleSurfaceSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_segment`. Begin with `CRATER_SEGMENT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSegmentSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SEGMENT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: 30.0.
    pub angle: f64,
    /// Divide where the material changes, too. Default: false.
    pub materials: u8,
    /// One number per triangle. Regions do not cross from one number to another.
    pub groups: *const u32,
    /// How many numbers there are.
    pub groups_count: usize,
    /// One value per triangle, for `curvature_step`.
    pub curvature: *const f64,
    /// How many numbers there are.
    pub curvature_count: usize,
    /// Divide where `curvature` changes by more than this.
    pub curvature_step: f64,
    /// Divide where the mean vertex normals of two neighbours differ by more than this many
    /// degrees. Vertices at one place count with the mean of their normals.
    pub normal_angle: f64,
    pub limits: f64,
}
pub const CRATER_SEGMENT_REJECT: u64 = 0x1;
pub const CRATER_SEGMENT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SEGMENT_ANGLE: u64 = 0x4;
pub const CRATER_SEGMENT_MATERIALS: u64 = 0x8;
pub const CRATER_SEGMENT_GROUPS: u64 = 0x10;
pub const CRATER_SEGMENT_CURVATURE: u64 = 0x20;
pub const CRATER_SEGMENT_CURVATURE_STEP: u64 = 0x40;
pub const CRATER_SEGMENT_NORMAL_ANGLE: u64 = 0x80;
pub const CRATER_SEGMENT_LIMITS: u64 = 0x100;

// All zeros are no settings.
unsafe impl Zeroable for CraterSegmentSettings {}
impl Settings for CraterSegmentSettings {
    const ALL: u64 = 0x1ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_segment_from`. Begin with `CRATER_SEGMENT_FROM_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSegmentFromSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SEGMENT_FROM_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// A number for each start triangle. Default: 0, 1, 2 and so on.
    pub labels: *const u32,
    /// How many numbers there are.
    pub labels_count: usize,
    /// Triangles that no region reaches get regions of their own. Default: false.
    pub rest: u8,
    /// Default: 30.0.
    pub angle: f64,
    pub materials: u8,
    pub groups: *const u32,
    /// How many numbers there are.
    pub groups_count: usize,
    pub curvature: *const f64,
    /// How many numbers there are.
    pub curvature_count: usize,
    pub curvature_step: f64,
    pub normal_angle: f64,
    pub limits: f64,
}
pub const CRATER_SEGMENT_FROM_REJECT: u64 = 0x1;
pub const CRATER_SEGMENT_FROM_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SEGMENT_FROM_LABELS: u64 = 0x4;
pub const CRATER_SEGMENT_FROM_REST: u64 = 0x8;
pub const CRATER_SEGMENT_FROM_ANGLE: u64 = 0x10;
pub const CRATER_SEGMENT_FROM_MATERIALS: u64 = 0x20;
pub const CRATER_SEGMENT_FROM_GROUPS: u64 = 0x40;
pub const CRATER_SEGMENT_FROM_CURVATURE: u64 = 0x80;
pub const CRATER_SEGMENT_FROM_CURVATURE_STEP: u64 = 0x100;
pub const CRATER_SEGMENT_FROM_NORMAL_ANGLE: u64 = 0x200;
pub const CRATER_SEGMENT_FROM_LIMITS: u64 = 0x400;

// All zeros are no settings.
unsafe impl Zeroable for CraterSegmentFromSettings {}
impl Settings for CraterSegmentFromSettings {
    const ALL: u64 = 0x7ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_self_collisions`. Begin with `CRATER_SELF_COLLISIONS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSelfCollisionsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SELF_COLLISIONS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Which neighbours do not count: those that share a `corner` (default), those that share an
    /// `edge`, or `none`.
    pub skip: i32,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
}
pub const CRATER_SELF_COLLISIONS_REJECT: u64 = 0x1;
pub const CRATER_SELF_COLLISIONS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SELF_COLLISIONS_SKIP: u64 = 0x4;
pub const CRATER_SELF_COLLISIONS_TOLERANCE: u64 = 0x8;
pub const CRATER_SELF_COLLISIONS_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_SELF_COLLISIONS_FLAT: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterSelfCollisionsSettings {}
impl Settings for CraterSelfCollisionsSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_self_imprint`. Begin with `CRATER_SELF_IMPRINT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSelfImprintSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SELF_IMPRINT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Which neighbours do not count: those that share a `corner` (default), those that share an
    /// `edge`, or `none`.
    pub skip: i32,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_SELF_IMPRINT_REJECT: u64 = 0x1;
pub const CRATER_SELF_IMPRINT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SELF_IMPRINT_SKIP: u64 = 0x4;
pub const CRATER_SELF_IMPRINT_TOLERANCE: u64 = 0x8;
pub const CRATER_SELF_IMPRINT_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_SELF_IMPRINT_FLAT: u64 = 0x20;
pub const CRATER_SELF_IMPRINT_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterSelfImprintSettings {}
impl Settings for CraterSelfImprintSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_self_intersection_lines`. Begin with `CRATER_SELF_INTERSECTION_LINES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSelfIntersectionLinesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SELF_INTERSECTION_LINES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub skip: i32,
    pub tolerance: f64,
    pub relative_tolerance: f64,
    pub flat: i32,
    pub limits: f64,
}
pub const CRATER_SELF_INTERSECTION_LINES_REJECT: u64 = 0x1;
pub const CRATER_SELF_INTERSECTION_LINES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SELF_INTERSECTION_LINES_SKIP: u64 = 0x4;
pub const CRATER_SELF_INTERSECTION_LINES_TOLERANCE: u64 = 0x8;
pub const CRATER_SELF_INTERSECTION_LINES_RELATIVE_TOLERANCE: u64 = 0x10;
pub const CRATER_SELF_INTERSECTION_LINES_FLAT: u64 = 0x20;
pub const CRATER_SELF_INTERSECTION_LINES_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterSelfIntersectionLinesSettings {}
impl Settings for CraterSelfIntersectionLinesSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_separate`. Begin with `CRATER_SEPARATE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSeparateSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SEPARATE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Whether parts that share only a corner are one part (`corners`). Default: `edges`.
    pub connected_by: i32,
}
pub const CRATER_SEPARATE_REJECT: u64 = 0x1;
pub const CRATER_SEPARATE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SEPARATE_CONNECTED_BY: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterSeparateSettings {}
impl Settings for CraterSeparateSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_sharp_edges`. Begin with `CRATER_SHARP_EDGES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSharpEdgesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SHARP_EDGES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: 30.0.
    pub angle: f64,
}
pub const CRATER_SHARP_EDGES_REJECT: u64 = 0x1;
pub const CRATER_SHARP_EDGES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SHARP_EDGES_ANGLE: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterSharpEdgesSettings {}
impl Settings for CraterSharpEdgesSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_signed_distances`. Begin with `CRATER_SIGNED_DISTANCES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSignedDistancesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SIGNED_DISTANCES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub sheet: u8,
}
pub const CRATER_SIGNED_DISTANCES_REJECT: u64 = 0x1;
pub const CRATER_SIGNED_DISTANCES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SIGNED_DISTANCES_SHEET: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterSignedDistancesSettings {}
impl Settings for CraterSignedDistancesSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_simplify`. Begin with `CRATER_SIMPLIFY_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSimplifySettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SIMPLIFY_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// The share of triangles to keep, above 0 and up to 1.
    pub ratio: f64,
    /// The number of triangles to aim for, instead of `ratio`.
    pub triangles: u32,
    /// Keep the rims of open surfaces. Default: true.
    pub keep_borders: u8,
    /// Keep the lines where UVs, colours or materials change. Default: true.
    pub keep_seams: u8,
    /// Stop before one step costs more than this: squared distance times area.
    pub max_error: f64,
    /// No triangle may turn by more than this many degrees, 0 to 180, in one step.
    pub max_turn: f64,
    /// Take many steps at once. The triangles become less even.
    pub fast: u8,
    /// Put new vertices only on the edges they replace.
    pub on_edges: u8,
    /// Where more than two triangles share an edge, or parts touch in one point only, vertices
    /// stay (`fixed`, default), take part like the others (`free`), or are an error (`stop`).
    pub branching: i32,
    /// The same for edges whose two triangles disagree about the outside.
    pub conflicting: i32,
    /// Leave out steps after which a triangle would have no more than this area.
    pub min_area: f64,
    /// Two vertices that become one mix their UVs and colours. Default: true.
    pub blend: u8,
    /// Keep vertices that no triangle uses.
    pub keep_unused: u8,
}
pub const CRATER_SIMPLIFY_REJECT: u64 = 0x1;
pub const CRATER_SIMPLIFY_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SIMPLIFY_RATIO: u64 = 0x4;
pub const CRATER_SIMPLIFY_TRIANGLES: u64 = 0x8;
pub const CRATER_SIMPLIFY_KEEP_BORDERS: u64 = 0x10;
pub const CRATER_SIMPLIFY_KEEP_SEAMS: u64 = 0x20;
pub const CRATER_SIMPLIFY_MAX_ERROR: u64 = 0x40;
pub const CRATER_SIMPLIFY_MAX_TURN: u64 = 0x80;
pub const CRATER_SIMPLIFY_FAST: u64 = 0x100;
pub const CRATER_SIMPLIFY_ON_EDGES: u64 = 0x200;
pub const CRATER_SIMPLIFY_BRANCHING: u64 = 0x400;
pub const CRATER_SIMPLIFY_CONFLICTING: u64 = 0x800;
pub const CRATER_SIMPLIFY_MIN_AREA: u64 = 0x1000;
pub const CRATER_SIMPLIFY_BLEND: u64 = 0x2000;
pub const CRATER_SIMPLIFY_KEEP_UNUSED: u64 = 0x4000;

// All zeros are no settings.
unsafe impl Zeroable for CraterSimplifySettings {}
impl Settings for CraterSimplifySettings {
    const ALL: u64 = 0x7fff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_slice`. Begin with `CRATER_SLICE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSliceSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SLICE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Vertices this close to the plane count as on it. Default: 0.
    pub tolerance: f64,
    /// Also return the edges inside of faces that lie flat in the plane. Default: false.
    pub flat_edges: u8,
}
pub const CRATER_SLICE_REJECT: u64 = 0x1;
pub const CRATER_SLICE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SLICE_TOLERANCE: u64 = 0x4;
pub const CRATER_SLICE_FLAT_EDGES: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterSliceSettings {}
impl Settings for CraterSliceSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_slice_layers`. Begin with `CRATER_SLICE_LAYERS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSliceLayersSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SLICE_LAYERS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    pub tolerance: f64,
    pub flat_edges: u8,
}
pub const CRATER_SLICE_LAYERS_REJECT: u64 = 0x1;
pub const CRATER_SLICE_LAYERS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SLICE_LAYERS_TOLERANCE: u64 = 0x4;
pub const CRATER_SLICE_LAYERS_FLAT_EDGES: u64 = 0x8;

// All zeros are no settings.
unsafe impl Zeroable for CraterSliceLayersSettings {}
impl Settings for CraterSliceLayersSettings {
    const ALL: u64 = 0xf;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_smooth`. Begin with `CRATER_SMOOTH_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSmoothSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SMOOTH_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Default: 10.
    pub iterations: u32,
    /// Do not let the mesh shrink. Default: true.
    pub keep_volume: u8,
    /// How far each round moves a vertex, above 0 and up to 1. Default: 0.5.
    pub strength: f64,
    /// What open rims do: stay `fixed` (default), move like the rest (`free`), or `slide` along
    /// the rim.
    pub borders: i32,
    /// Whether near neighbours count more (`distance`). Default: `equal`.
    pub weights: i32,
    /// What vertices do at edges with more than two triangles.
    pub branching: i32,
    /// What vertices do where neighbours disagree about the outside.
    pub conflicting: i32,
    /// What vertices of triangles without area do.
    pub flat: i32,
    /// For `slide`: vertices stay where the line bends by more than this many degrees, 0 to 90.
    /// Default: 60.
    pub max_bend: f64,
    /// Stop when no vertex moves by more than this in a round.
    pub stop_below: f64,
}
pub const CRATER_SMOOTH_REJECT: u64 = 0x1;
pub const CRATER_SMOOTH_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SMOOTH_ITERATIONS: u64 = 0x4;
pub const CRATER_SMOOTH_KEEP_VOLUME: u64 = 0x8;
pub const CRATER_SMOOTH_STRENGTH: u64 = 0x10;
pub const CRATER_SMOOTH_BORDERS: u64 = 0x20;
pub const CRATER_SMOOTH_WEIGHTS: u64 = 0x40;
pub const CRATER_SMOOTH_BRANCHING: u64 = 0x80;
pub const CRATER_SMOOTH_CONFLICTING: u64 = 0x100;
pub const CRATER_SMOOTH_FLAT: u64 = 0x200;
pub const CRATER_SMOOTH_MAX_BEND: u64 = 0x400;
pub const CRATER_SMOOTH_STOP_BELOW: u64 = 0x800;

// All zeros are no settings.
unsafe impl Zeroable for CraterSmoothSettings {}
impl Settings for CraterSmoothSettings {
    const ALL: u64 = 0xfff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_split`. Begin with `CRATER_SPLIT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSplitSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SPLIT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Close both halves with a flat face. The mesh must be closed. Default: true.
    pub cap: u8,
    /// The number the new faces get in `materials`, when the mesh has materials. Default: 0.
    pub cap_material: u32,
    /// Vertices this close to the plane count as on it. Default: 0.
    pub tolerance: f64,
}
pub const CRATER_SPLIT_REJECT: u64 = 0x1;
pub const CRATER_SPLIT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SPLIT_CAP: u64 = 0x4;
pub const CRATER_SPLIT_CAP_MATERIAL: u64 = 0x8;
pub const CRATER_SPLIT_TOLERANCE: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterSplitSettings {}
impl Settings for CraterSplitSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_subdivide`. Begin with `CRATER_SUBDIVIDE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSubdivideSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SUBDIVIDE_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Each level makes four triangles out of one. Default: 1.
    pub levels: u32,
    /// Round the shape (Loop subdivision) instead of only adding triangles. Default: true.
    pub smooth: u8,
    /// Leave open rims where they are instead of rounding them. Default: false.
    pub keep_borders: u8,
    /// Vertices where the surface is not a simple one stay in place (`keep`, default) or are an
    /// error (`stop`).
    pub irregular: i32,
    pub limits: f64,
}
pub const CRATER_SUBDIVIDE_REJECT: u64 = 0x1;
pub const CRATER_SUBDIVIDE_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SUBDIVIDE_LEVELS: u64 = 0x4;
pub const CRATER_SUBDIVIDE_SMOOTH: u64 = 0x8;
pub const CRATER_SUBDIVIDE_KEEP_BORDERS: u64 = 0x10;
pub const CRATER_SUBDIVIDE_IRREGULAR: u64 = 0x20;
pub const CRATER_SUBDIVIDE_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterSubdivideSettings {}
impl Settings for CraterSubdivideSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_subtract`. Begin with `CRATER_SUBTRACT_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterSubtractSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_SUBTRACT_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Accept meshes that are not closed. The result can then have holes or miss parts, because
    /// an open surface has no clear inside. Default: false.
    pub allow_open: u8,
    /// These meshes are open surfaces, like a cutting plane, and the space behind them counts as
    /// their inside. A sheet has to reach past the other mesh on every side.
    pub sheets: i32,
}
pub const CRATER_SUBTRACT_REJECT: u64 = 0x1;
pub const CRATER_SUBTRACT_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_SUBTRACT_PLACES: u64 = 0x4;
pub const CRATER_SUBTRACT_ALLOW_OPEN: u64 = 0x8;
pub const CRATER_SUBTRACT_SHEETS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterSubtractSettings {}
impl Settings for CraterSubtractSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_thicken`. Begin with `CRATER_THICKEN_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterThickenSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_THICKEN_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the new material goes. Default: `both`.
    pub side: i32,
    /// The number the new side walls get in `materials`. Default: that of the triangle at the
    /// rim.
    pub wall_material: u32,
    /// Whether the side walls have `sharp` edges (default) or vertices `shared` with the plate.
    pub walls: i32,
    pub crossings: i32,
    pub stop_on_crossing: u8,
    pub normals: i32,
    pub limits: f64,
}
pub const CRATER_THICKEN_REJECT: u64 = 0x1;
pub const CRATER_THICKEN_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_THICKEN_SIDE: u64 = 0x4;
pub const CRATER_THICKEN_WALL_MATERIAL: u64 = 0x8;
pub const CRATER_THICKEN_WALLS: u64 = 0x10;
pub const CRATER_THICKEN_CROSSINGS: u64 = 0x20;
pub const CRATER_THICKEN_STOP_ON_CROSSING: u64 = 0x40;
pub const CRATER_THICKEN_NORMALS: u64 = 0x80;
pub const CRATER_THICKEN_LIMITS: u64 = 0x100;

// All zeros are no settings.
unsafe impl Zeroable for CraterThickenSettings {}
impl Settings for CraterThickenSettings {
    const ALL: u64 = 0x1ff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_triangle_neighbors`. Begin with `CRATER_TRIANGLE_NEIGHBORS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterTriangleNeighborsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_TRIANGLE_NEIGHBORS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_TRIANGLE_NEIGHBORS_REJECT: u64 = 0x1;
pub const CRATER_TRIANGLE_NEIGHBORS_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterTriangleNeighborsSettings {}
impl Settings for CraterTriangleNeighborsSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_triangulate`. Begin with `CRATER_TRIANGULATE_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterTriangulateSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_TRIANGULATE_HOLES`.
    pub set: u64,
    /// The corners of all holes, one after the other.
    pub holes: *const f64,
    /// How many of them there are, with two numbers each.
    pub holes_count: usize,
    /// How many corners each hole has.
    pub hole_sizes: *const u32,
    /// How many numbers there are.
    pub hole_sizes_count: usize,
    /// Add points until no angle is smaller than this many degrees.
    pub min_angle: f64,
    /// Add points until no triangle is larger.
    pub max_area: f64,
    /// Lines inside the outline that must become edges: both ends of each, (n, 2, 2).
    pub lines: *const f64,
    /// How many of them there are, with two numbers each.
    pub lines_count: usize,
    /// The most points to add. Needs `min_angle` or `max_area`.
    pub max_points: u32,
    /// Give an error when the angle or area cannot be reached. Default: false. Needs `min_angle`
    /// or `max_area`.
    pub strict: u8,
    pub limits: f64,
}
pub const CRATER_TRIANGULATE_HOLES: u64 = 0x1;
pub const CRATER_TRIANGULATE_HOLE_SIZES: u64 = 0x2;
pub const CRATER_TRIANGULATE_MIN_ANGLE: u64 = 0x4;
pub const CRATER_TRIANGULATE_MAX_AREA: u64 = 0x8;
pub const CRATER_TRIANGULATE_LINES: u64 = 0x10;
pub const CRATER_TRIANGULATE_MAX_POINTS: u64 = 0x20;
pub const CRATER_TRIANGULATE_STRICT: u64 = 0x40;
pub const CRATER_TRIANGULATE_LIMITS: u64 = 0x80;

// All zeros are no settings.
unsafe impl Zeroable for CraterTriangulateSettings {}
impl Settings for CraterTriangulateSettings {
    const ALL: u64 = 0xff;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_triangulate_points`. Begin with `CRATER_TRIANGULATE_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterTriangulatePointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_TRIANGULATE_POINTS_DUPLICATES`.
    pub set: u64,
    pub duplicates: i32,
    pub limits: f64,
}
pub const CRATER_TRIANGULATE_POINTS_DUPLICATES: u64 = 0x1;
pub const CRATER_TRIANGULATE_POINTS_LIMITS: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterTriangulatePointsSettings {}
impl Settings for CraterTriangulatePointsSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_union`. Begin with `CRATER_UNION_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterUnionSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_UNION_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
    pub places: *const f32,
    /// How many matrices there are.
    pub places_count: usize,
    /// Default: false.
    pub allow_open: u8,
    pub sheets: i32,
}
pub const CRATER_UNION_REJECT: u64 = 0x1;
pub const CRATER_UNION_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_UNION_PLACES: u64 = 0x4;
pub const CRATER_UNION_ALLOW_OPEN: u64 = 0x8;
pub const CRATER_UNION_SHEETS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterUnionSettings {}
impl Settings for CraterUnionSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_unique_points`. Begin with `CRATER_UNIQUE_POINTS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterUniquePointsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_UNIQUE_POINTS_NORMALS`.
    pub set: u64,
    /// One per point. Points at one place then only count as repeated when their normals are
    /// equal, too.
    pub normals: *const f64,
    /// How many of them there are, with three numbers each.
    pub normals_count: usize,
    /// Normals up to this many degrees apart count as equal. Default: only the same numbers.
    pub normal_angle: f64,
    pub limits: f64,
}
pub const CRATER_UNIQUE_POINTS_NORMALS: u64 = 0x1;
pub const CRATER_UNIQUE_POINTS_NORMAL_ANGLE: u64 = 0x2;
pub const CRATER_UNIQUE_POINTS_LIMITS: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterUniquePointsSettings {}
impl Settings for CraterUniquePointsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_vertex_neighbors`. Begin with `CRATER_VERTEX_NEIGHBORS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterVertexNeighborsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_VERTEX_NEIGHBORS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Within this many edges. Default: 1.
    pub rings: u32,
    /// Instead: how far away.
    pub distance: f64,
    /// Only the last ring, not the ones before it. Default: false.
    pub only: u8,
    /// The vertex itself is in its own list, too. Default: false.
    pub include_self: u8,
    pub limits: f64,
}
pub const CRATER_VERTEX_NEIGHBORS_REJECT: u64 = 0x1;
pub const CRATER_VERTEX_NEIGHBORS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_VERTEX_NEIGHBORS_RINGS: u64 = 0x4;
pub const CRATER_VERTEX_NEIGHBORS_DISTANCE: u64 = 0x8;
pub const CRATER_VERTEX_NEIGHBORS_ONLY: u64 = 0x10;
pub const CRATER_VERTEX_NEIGHBORS_INCLUDE_SELF: u64 = 0x20;
pub const CRATER_VERTEX_NEIGHBORS_LIMITS: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterVertexNeighborsSettings {}
impl Settings for CraterVertexNeighborsSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_vertex_normals`. Begin with `CRATER_VERTEX_NORMALS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterVertexNormalsSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_VERTEX_NORMALS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Which faces count more: large ones (`area`, default), wide corners (`angle`), or none
    /// (`equal`).
    pub weights: i32,
}
pub const CRATER_VERTEX_NORMALS_REJECT: u64 = 0x1;
pub const CRATER_VERTEX_NORMALS_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_VERTEX_NORMALS_WEIGHTS: u64 = 0x4;

// All zeros are no settings.
unsafe impl Zeroable for CraterVertexNormalsSettings {}
impl Settings for CraterVertexNormalsSettings {
    const ALL: u64 = 0x7;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_volumes`. Begin with `CRATER_VOLUMES_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterVolumesSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_VOLUMES_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Loose open pieces go into the space around them (`connect`, default), are left out
    /// (`ignore`), or are an error (`stop`).
    pub open: i32,
    /// Also return the space around everything, as a mesh that faces inwards. Default: false.
    pub outside: u8,
    /// Faces that lie exactly on each other stay as many walls instead of one. Default: false.
    pub keep_stacks: u8,
    pub limits: f64,
}
pub const CRATER_VOLUMES_REJECT: u64 = 0x1;
pub const CRATER_VOLUMES_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_VOLUMES_OPEN: u64 = 0x4;
pub const CRATER_VOLUMES_OUTSIDE: u64 = 0x8;
pub const CRATER_VOLUMES_KEEP_STACKS: u64 = 0x10;
pub const CRATER_VOLUMES_LIMITS: u64 = 0x20;

// All zeros are no settings.
unsafe impl Zeroable for CraterVolumesSettings {}
impl Settings for CraterVolumesSettings {
    const ALL: u64 = 0x3f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_weld`. Begin with `CRATER_WELD_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterWeldSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_WELD_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Join all vertices that are closer than this. Default: 0.0.
    pub distance: f64,
    /// All vertices at one place give their normal, UV and colour, and not only the first.
    /// Default: false.
    pub average: u8,
    /// Which double triangles stay: all (`keep`), or not those with the `same` side outside
    /// (default), or none with `any` side.
    pub duplicates: i32,
    /// Triangles go when their area is not above this. -1 keeps even those without any. Default:
    /// 0.
    pub flat_below: f64,
    /// Keep vertices that no triangle uses. Default: false.
    pub keep_unused: u8,
}
pub const CRATER_WELD_REJECT: u64 = 0x1;
pub const CRATER_WELD_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_WELD_DISTANCE: u64 = 0x4;
pub const CRATER_WELD_AVERAGE: u64 = 0x8;
pub const CRATER_WELD_DUPLICATES: u64 = 0x10;
pub const CRATER_WELD_FLAT_BELOW: u64 = 0x20;
pub const CRATER_WELD_KEEP_UNUSED: u64 = 0x40;

// All zeros are no settings.
unsafe impl Zeroable for CraterWeldSettings {}
impl Settings for CraterWeldSettings {
    const ALL: u64 = 0x7f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_winding_numbers`. Begin with `CRATER_WINDING_NUMBERS_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterWindingNumbersSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_WINDING_NUMBERS_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
}
pub const CRATER_WINDING_NUMBERS_REJECT: u64 = 0x1;
pub const CRATER_WINDING_NUMBERS_CREASE_ANGLE: u64 = 0x2;

// All zeros are no settings.
unsafe impl Zeroable for CraterWindingNumbersSettings {}
impl Settings for CraterWindingNumbersSettings {
    const ALL: u64 = 0x3;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_read_file`. Begin with `CRATER_READ_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterReadSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_READ_POLYGONS`.
    pub set: u64,
    /// Faces with more than three corners in OBJ and PLY files: `cut` them well (default), make
    /// a `fan`, which is only right for faces without dents, or `stop`.
    pub polygons: i32,
    /// Join equal vertices of an STL file.
    pub weld: u8,
    /// Give an error where only some vertices have a normal, UV or colour, or a UV has a third
    /// number, instead of leaving them out.
    pub strict: u8,
    /// Accept bytes after the end of the mesh.
    pub ignore_trailing: u8,
    /// 4 allows files four times as large as usual.
    pub limits: f64,
}
pub const CRATER_READ_POLYGONS: u64 = 0x1;
pub const CRATER_READ_WELD: u64 = 0x2;
pub const CRATER_READ_STRICT: u64 = 0x4;
pub const CRATER_READ_IGNORE_TRAILING: u64 = 0x8;
pub const CRATER_READ_LIMITS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterReadSettings {}
impl Settings for CraterReadSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

/// Settings of `crater_preview`. Begin with `CRATER_PREVIEW_SETTINGS_INIT`, and add the bit of
/// every setting that you change to `set`. All others keep their default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterPreviewSettings {
    /// The size of this struct.
    pub struct_size: u32,
    pub reserved: u32,
    /// Which settings are there, as bits such as `CRATER_PREVIEW_REJECT`.
    pub set: u64,
    /// The defects that are an error, as bits of `CraterDefect`.
    pub reject: u32,
    /// For creases in `reject`, in degrees. Default: 30.
    pub crease_angle: f64,
    /// Where the first mesh is: 16 numbers, column after column.
    pub place: [f32; 16],
    /// Accept meshes that are not closed. The result can then have holes or miss parts, because
    /// an open surface has no clear inside. Default: false.
    pub allow_open: u8,
    /// These meshes are open surfaces, like a cutting plane, and the space behind them counts as
    /// their inside. A sheet has to reach past the other mesh on every side.
    pub sheets: i32,
}
pub const CRATER_PREVIEW_REJECT: u64 = 0x1;
pub const CRATER_PREVIEW_CREASE_ANGLE: u64 = 0x2;
pub const CRATER_PREVIEW_PLACE: u64 = 0x4;
pub const CRATER_PREVIEW_ALLOW_OPEN: u64 = 0x8;
pub const CRATER_PREVIEW_SHEETS: u64 = 0x10;

// All zeros are no settings.
unsafe impl Zeroable for CraterPreviewSettings {}
impl Settings for CraterPreviewSettings {
    const ALL: u64 = 0x1f;
    fn set(&self) -> u64 {
        self.set
    }
}

impl CraterReadSettings {
    pub(crate) fn options(&self) -> Result<crater_bind::host::Fields> {
        let own = self;
        let mut ask = Ask::new("read_mesh", "read_mesh");
        if own.has(CRATER_READ_POLYGONS) {
            ask.option(
                "polygons",
                choice(CraterFacePolygons::NAMES, own.polygons, "polygons")?,
            );
        }
        if own.has(CRATER_READ_WELD) {
            ask.option("weld", own.weld != 0);
        }
        if own.has(CRATER_READ_STRICT) {
            ask.option("strict", own.strict != 0);
        }
        if own.has(CRATER_READ_IGNORE_TRAILING) {
            ask.option("ignoreTrailing", own.ignore_trailing != 0);
        }
        if own.has(CRATER_READ_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask.options())
    }
}

unsafe fn ask_align<'a>(
    target: *const CraterMesh,
    source: *const f32,
    source_count: usize,
    settings: *const CraterAlignSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("align", "align");
        ask.maybe_mesh(target, "target");
        ask.floats("source", source, source_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ALIGN_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_ALIGN_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_ALIGN_METHOD) {
            ask.arg(
                "method",
                Arg::Text(choice(CraterAlignMethod::NAMES, own.method, "method")?),
            );
        } else {
            ask.arg("method", Arg::Text("planes"));
        }
        if own.has(CRATER_ALIGN_START) {
            ask.matrix_arg("start", own.start.as_ptr())?;
        }
        if own.has(CRATER_ALIGN_ITERATIONS) {
            ask.arg("iterations", Arg::Count(own.iterations));
        } else {
            ask.arg("iterations", Arg::Count(50));
        }
        if own.has(CRATER_ALIGN_SHARE) {
            ask.option("share", own.share);
        }
        if own.has(CRATER_ALIGN_MAX_DISTANCE) {
            ask.option("maxDistance", own.max_distance);
        }
        if own.has(CRATER_ALIGN_SAMPLES) {
            ask.option("samples", own.samples);
        }
        if own.has(CRATER_ALIGN_ROBUST) {
            ask.option("robust", choice(CraterRobust::NAMES, own.robust, "robust")?);
        }
        if own.has(CRATER_ALIGN_ROBUST_SIZE) {
            ask.option("robustSize", own.robust_size);
        }
        if own.has(CRATER_ALIGN_NORMALS) {
            ask.option(
                "normals",
                choice(CraterAlignNormals::NAMES, own.normals, "normals")?,
            );
        }
        if own.has(CRATER_ALIGN_DAMPING) {
            ask.option("damping", own.damping);
        }
        if own.has(CRATER_ALIGN_MIN_SCALE) {
            ask.option("minScale", own.min_scale);
        }
        if own.has(CRATER_ALIGN_MAX_SCALE) {
            ask.option("maxScale", own.max_scale);
        }
        if own.has(CRATER_ALIGN_SCALE_LIMIT) {
            ask.option(
                "scaleLimit",
                choice(CraterScaleLimit::NAMES, own.scale_limit, "scale_limit")?,
            );
        }
        if own.has(CRATER_ALIGN_MIN_SCALE_STEP) {
            ask.option("minScaleStep", own.min_scale_step);
        }
        if own.has(CRATER_ALIGN_MIN_CORRELATION) {
            ask.option("minCorrelation", own.min_correlation);
        }
        if own.has(CRATER_ALIGN_MAX_TURN_STEP) {
            ask.option("maxTurnStep", own.max_turn_step);
        }
        if own.has(CRATER_ALIGN_MAX_MOVE_STEP) {
            ask.option("maxMoveStep", own.max_move_step);
        }
        if own.has(CRATER_ALIGN_RANK) {
            ask.option("rank", own.rank);
        }
        if own.has(CRATER_ALIGN_MIN_POINTS) {
            ask.option("minPoints", own.min_points);
        }
        if own.has(CRATER_ALIGN_MIN_MOVE) {
            ask.option("minMove", own.min_move);
        }
        if own.has(CRATER_ALIGN_MIN_TURN) {
            ask.option("minTurn", own.min_turn);
        }
        if own.has(CRATER_ALIGN_STOP_BELOW) {
            ask.option("stopBelow", own.stop_below);
        }
        if own.has(CRATER_ALIGN_DEGENERATE) {
            ask.option("degenerate", own.degenerate);
        }
        if own.has(CRATER_ALIGN_ALLOW_MIRRORED) {
            ask.option("allowMirrored", own.allow_mirrored != 0);
        }
        if own.has(CRATER_ALIGN_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
///
/// `source`: 3 numbers each.
///
/// The result is an object:
/// - `matrix`
/// - `iterations`
/// - `scale`
/// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
/// surface.
/// - `converged`: false when it stopped only because of `iterations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_align(
    target: *const CraterMesh,
    source: *const f32,
    source_count: usize,
    settings: *const CraterAlignSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_align(target, source, source_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
///
/// `source`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `matrix`
/// - `iterations`
/// - `scale`
/// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
/// surface.
/// - `converged`: false when it stopped only because of `iterations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_align(
    gpu: *const CraterGpu,
    target: *const CraterMesh,
    source: *const f32,
    source_count: usize,
    settings: *const CraterAlignSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_align(target, source, source_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
///
/// `source`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_align(
    gpu: *const CraterGpu,
    target: *const CraterMesh,
    source: *const f32,
    source_count: usize,
    settings: *const CraterAlignSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_align(target, source, source_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_align_points<'a>(
    source: *const f32,
    source_count: usize,
    target: *const f32,
    target_count: usize,
    settings: *const CraterAlignPointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("align_points", "align_points");
        ask.floats("source", source, source_count, 3)?;
        ask.floats("target", target, target_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ALIGN_POINTS_METHOD) {
            ask.arg(
                "method",
                Arg::Text(choice(CraterCloudMethod::NAMES, own.method, "method")?),
            );
        } else {
            ask.arg("method", Arg::Text("both"));
        }
        if own.has(CRATER_ALIGN_POINTS_START) {
            ask.matrix_arg("start", own.start.as_ptr())?;
        }
        if own.has(CRATER_ALIGN_POINTS_ITERATIONS) {
            ask.arg("iterations", Arg::Count(own.iterations));
        } else {
            ask.arg("iterations", Arg::Count(50));
        }
        if own.has(CRATER_ALIGN_POINTS_SCALE) {
            ask.option("scale", own.scale != 0);
        }
        if own.has(CRATER_ALIGN_POINTS_NEIGHBORS) {
            ask.option("neighbors", own.neighbors);
        }
        if own.has(CRATER_ALIGN_POINTS_SOFTNESS) {
            ask.option("softness", own.softness);
        }
        if own.has(CRATER_ALIGN_POINTS_SHARE) {
            ask.option("share", own.share);
        }
        if own.has(CRATER_ALIGN_POINTS_MAX_DISTANCE) {
            ask.option("maxDistance", own.max_distance);
        }
        if own.has(CRATER_ALIGN_POINTS_SAMPLES) {
            ask.option("samples", own.samples);
        }
        if own.has(CRATER_ALIGN_POINTS_ROBUST) {
            ask.option("robust", choice(CraterRobust::NAMES, own.robust, "robust")?);
        }
        if own.has(CRATER_ALIGN_POINTS_ROBUST_SIZE) {
            ask.option("robustSize", own.robust_size);
        }
        if own.has(CRATER_ALIGN_POINTS_MIN_SCALE) {
            ask.option("minScale", own.min_scale);
        }
        if own.has(CRATER_ALIGN_POINTS_MAX_SCALE) {
            ask.option("maxScale", own.max_scale);
        }
        if own.has(CRATER_ALIGN_POINTS_MIN_POINTS) {
            ask.option("minPoints", own.min_points);
        }
        if own.has(CRATER_ALIGN_POINTS_MIN_MOVE) {
            ask.option("minMove", own.min_move);
        }
        if own.has(CRATER_ALIGN_POINTS_MIN_TURN) {
            ask.option("minTurn", own.min_turn);
        }
        if own.has(CRATER_ALIGN_POINTS_STOP_BELOW) {
            ask.option("stopBelow", own.stop_below);
        }
        if own.has(CRATER_ALIGN_POINTS_DEGENERATE) {
            ask.option("degenerate", own.degenerate);
        }
        if own.has(CRATER_ALIGN_POINTS_ALLOW_MIRRORED) {
            ask.option("allowMirrored", own.allow_mirrored != 0);
        }
        if own.has(CRATER_ALIGN_POINTS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The movement that lays one point cloud onto another, without a mesh.
///
/// `source`: 3 numbers each.
///
/// `target`: 3 numbers each.
///
/// The result is an object:
/// - `matrix`
/// - `iterations`
/// - `scale`
/// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
/// surface.
/// - `converged`: false when it stopped only because of `iterations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_align_points(
    source: *const f32,
    source_count: usize,
    target: *const f32,
    target_count: usize,
    settings: *const CraterAlignPointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_align_points(source, source_count, target, target_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_boolean_chain<'a>(
    mesh: *const CraterMesh,
    steps: *const CraterStep,
    count: usize,
    settings: *const CraterBooleanChainSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("boolean_chain", "boolean_chain");
        ask.mesh(mesh, "mesh")?;
        ask.steps(steps, count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_BOOLEAN_CHAIN_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_BOOLEAN_CHAIN_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_BOOLEAN_CHAIN_PLACE) {
            ask.first_place(&own.place)?;
        }
        if own.has(CRATER_BOOLEAN_CHAIN_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_BOOLEAN_CHAIN_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_BOOLEAN_CHAIN_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_BOOLEAN_CHAIN_FLAT) {
            ask.option("flat", choice(CraterFlatRule::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_BOOLEAN_CHAIN_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
/// surfaces are cut at once where that works, and one after the other where it does not. With
/// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_boolean_chain(
    mesh: *const CraterMesh,
    steps: *const CraterStep,
    count: usize,
    settings: *const CraterBooleanChainSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_boolean_chain(mesh, steps, count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
/// surfaces are cut at once where that works, and one after the other where it does not. With
/// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_boolean_chain(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    steps: *const CraterStep,
    count: usize,
    settings: *const CraterBooleanChainSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_boolean_chain(mesh, steps, count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
/// surfaces are cut at once where that works, and one after the other where it does not. With
/// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_boolean_chain(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    steps: *const CraterStep,
    count: usize,
    settings: *const CraterBooleanChainSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_boolean_chain(mesh, steps, count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_box<'a>(width: f64, height: f64, depth: f64) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("box", "shape");
        ask.arg("width", Arg::Number(width));
        ask.arg("height", Arg::Number(height));
        ask.arg("depth", Arg::Number(depth));
        Ok(ask)
    }
}

/// A box around the origin, with normals and UVs, like all shapes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_box(
    width: f64,
    height: f64,
    depth: f64,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_box(width, height, depth)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_capsule<'a>(
    radius: f64,
    height: f64,
    segments: u32,
    rings: u32,
    height_segments: u32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("capsule", "shape");
        ask.arg("radius", Arg::Number(radius));
        ask.arg("height", Arg::Number(height));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("rings", Arg::Count(rings));
        ask.arg("height_segments", Arg::Count(height_segments));
        Ok(ask)
    }
}

/// A cylinder with round ends. `height` is that of the straight part.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_capsule(
    radius: f64,
    height: f64,
    segments: u32,
    rings: u32,
    height_segments: u32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_capsule(radius, height, segments, rings, height_segments)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_closest_points<'a>(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("closest_points", "closest_points");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_CLOSEST_POINTS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_CLOSEST_POINTS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// The nearest place on the surface for each point.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `distances`
/// - `triangles`
/// - `points`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_closest_points(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_closest_points(mesh, points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The nearest place on the surface for each point.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `distances`
/// - `triangles`
/// - `points`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_closest_points(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_closest_points(mesh, points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The nearest place on the surface for each point.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_closest_points(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_closest_points(mesh, points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// The nearest place on the surface for each point.
///
/// `points`: 3 numbers each.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an object:
/// - `distances`
/// - `triangles`
/// - `points`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_closest_points(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_closest_points(std::ptr::null(), points, points_count, settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// The nearest place on the surface for each point.
///
/// `points`: 3 numbers each.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_closest_points(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_closest_points(std::ptr::null(), points, points_count, settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_closest_points` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_closest_points<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterClosestPointsSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(
            batch,
            ask_closest_points(mesh, points, points_count, settings)?,
        )?;
        Ok(())
    })
}

unsafe fn ask_collisions<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCollisionsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("collisions", "collisions");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_COLLISIONS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_COLLISIONS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_COLLISIONS_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_COLLISIONS_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_COLLISIONS_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_COLLISIONS_FLAT) {
            ask.option("flat", choice(CraterFlatContact::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_collisions(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCollisionsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_collisions(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_collisions(
    gpu: *const CraterGpu,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCollisionsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_collisions(first, second, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_collisions(
    gpu: *const CraterGpu,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCollisionsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_collisions(first, second, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_compare<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCompareSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("compare", "compare");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_COMPARE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_COMPARE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_COMPARE_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_COMPARE_DETAIL) {
            ask.arg("detail", Arg::Count(own.detail));
        } else {
            ask.arg("detail", Arg::Count(2));
        }
        if own.has(CRATER_COMPARE_ONE_WAY) {
            ask.option("oneWay", own.one_way != 0);
        }
        if own.has(CRATER_COMPARE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// How different two surfaces are, for example before and after `simplify`.
///
/// The result is an object:
/// - `mean`
/// - `rms`: The root mean square distance.
/// - `max`: The largest distance that was measured (Hausdorff distance).
/// - `max_at_most`: The largest distance cannot be above this.
/// - `rms_a_to_b`
/// - `rms_b_to_a`
/// - `max_a_to_b`
/// - `max_b_to_a`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_compare(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCompareSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_compare(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// How different two surfaces are, for example before and after `simplify`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mean`
/// - `rms`: The root mean square distance.
/// - `max`: The largest distance that was measured (Hausdorff distance).
/// - `max_at_most`: The largest distance cannot be above this.
/// - `rms_a_to_b`
/// - `rms_b_to_a`
/// - `max_a_to_b`
/// - `max_b_to_a`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_compare(
    gpu: *const CraterGpu,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCompareSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_compare(first, second, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// How different two surfaces are, for example before and after `simplify`.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_compare(
    gpu: *const CraterGpu,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterCompareSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_compare(first, second, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_compare_points<'a>(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterComparePointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("compare_points", "compare_points");
        ask.floats("first", first, first_count, 3)?;
        ask.floats("second", second, second_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_COMPARE_POINTS_SHARE) {
            ask.option("share", own.share);
        }
        if own.has(CRATER_COMPARE_POINTS_MAX_DISTANCE) {
            ask.option("maxDistance", own.max_distance);
        }
        if own.has(CRATER_COMPARE_POINTS_SAMPLES) {
            ask.option("samples", own.samples);
        }
        if own.has(CRATER_COMPARE_POINTS_PAIRS) {
            ask.option("pairs", own.pairs != 0);
        }
        if own.has(CRATER_COMPARE_POINTS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// How far two clouds are from each other.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
///
/// The result is an object:
/// - `rms`: The root mean square distance in both directions.
/// - `max`
/// - `rms_a_to_b`
/// - `rms_b_to_a`
/// - `used_a`: How many points of the first cloud counted.
/// - `used_b`
/// - `pairs_a_to_b`
/// - `pairs_b_to_a`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_compare_points(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterComparePointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_compare_points(first, first_count, second, second_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_components<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterComponentsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("components", "components");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_COMPONENTS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_COMPONENTS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_COMPONENTS_CONNECTED_BY) {
            ask.option(
                "connectedBy",
                choice(CraterConnectedBy::NAMES, own.connected_by, "connected_by")?,
            );
        }
        Ok(ask)
    }
}

/// The connected part that each triangle belongs to. For `connected_by` see `separate`.
///
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_components(
    mesh: *const CraterMesh,
    settings: *const CraterComponentsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_components(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The connected part that each triangle belongs to. For `connected_by` see `separate`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_components(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterComponentsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_components(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The connected part that each triangle belongs to. For `connected_by` see `separate`.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_components(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterComponentsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_components(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// The connected part that each triangle belongs to. For `connected_by` see `separate`.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_components(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterComponentsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_components(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// The connected part that each triangle belongs to. For `connected_by` see `separate`.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_components(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterComponentsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_components(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_components` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_components<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterComponentsSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_components(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_cone<'a>(
    radius: f64,
    top_radius: f64,
    height: f64,
    segments: u32,
    height_segments: u32,
    caps: i32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("cone", "shape");
        ask.arg("radius", Arg::Number(radius));
        ask.arg("top_radius", Arg::Number(top_radius));
        ask.arg("height", Arg::Number(height));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("height_segments", Arg::Count(height_segments));
        ask.arg("caps", Arg::Text(choice(CraterCaps::NAMES, caps, "caps")?));
        Ok(ask)
    }
}

/// A cone. A `top_radius` above 0 cuts the tip off.
///
/// `caps`: a `CraterCaps`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_cone(
    radius: f64,
    top_radius: f64,
    height: f64,
    segments: u32,
    height_segments: u32,
    caps: i32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_cone(radius, top_radius, height, segments, height_segments, caps)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_contacts<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterContactsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("contacts", "contacts");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_CONTACTS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_CONTACTS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_CONTACTS_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_CONTACTS_ONLY_FIRST) {
            ask.option("first", own.only_first != 0);
        }
        if own.has(CRATER_CONTACTS_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_CONTACTS_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_CONTACTS_FLAT) {
            ask.option("flat", choice(CraterFlatContact::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// Like `collisions`, with the points where each pair meets.
///
/// The result is an object:
/// - `triangles`: Pairs of triangles, two numbers each: first mesh, second mesh.
/// - `offsets`: The points of contact i are `offsets[i]` to `offsets[i + 1]`: one point, the two
/// ends of a line, or the corners of a shared area.
/// - `points`
/// - `flat`: Both triangles lie in one plane.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_contacts(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterContactsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_contacts(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_contains<'a>(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterContainsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("contains", "contains");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_CONTAINS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_CONTAINS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_CONTAINS_SHEET) {
            ask.option("sheet", own.sheet != 0);
        }
        Ok(ask)
    }
}

/// Which points are inside the closed mesh.
///
/// `points`: 3 numbers each.
///
/// The result is an array of bytes, 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_contains(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterContainsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_contains(mesh, points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Which points are inside the closed mesh.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array of bytes, 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_contains(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterContainsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_contains(mesh, points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Which points are inside the closed mesh.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_contains(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterContainsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_contains(mesh, points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_contains` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_contains<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterContainsSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_contains(mesh, points, points_count, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_convex_hull<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHullSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("convex_hull", "convex_hull");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_CONVEX_HULL_INVALID) {
            ask.option(
                "invalid",
                choice(CraterInvalidPoints::NAMES, own.invalid, "invalid")?,
            );
        }
        if own.has(CRATER_CONVEX_HULL_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(CraterEqualPoints::NAMES, own.duplicates, "duplicates")?,
            );
        }
        Ok(ask)
    }
}

/// The smallest convex mesh around points or around a mesh.
///
/// `points`: 3 numbers each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_convex_hull(
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHullSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_convex_hull(points, points_count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// The smallest convex mesh around points or around a mesh.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_convex_hull(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHullSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_convex_hull(points, points_count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// The smallest convex mesh around points or around a mesh.
///
/// `points`: 3 numbers each.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_convex_hull(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHullSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_convex_hull(points, points_count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_convex_hull_2d<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHull2dSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("convex_hull_2d", "convex_hull_2d");
        ask.floats("points", points, points_count, 2)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_CONVEX_HULL_2D_INVALID) {
            ask.option(
                "invalid",
                choice(CraterInvalidPoints::NAMES, own.invalid, "invalid")?,
            );
        }
        if own.has(CRATER_CONVEX_HULL_2D_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(CraterEqualPoints::NAMES, own.duplicates, "duplicates")?,
            );
        }
        Ok(ask)
    }
}

/// The corners of the convex outline around flat points, two numbers each, counterclockwise.
/// They are the numbers of the points. For the settings see `convex_hull`.
///
/// `points`: 2 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_convex_hull_2d(
    points: *const f32,
    points_count: usize,
    settings: *const CraterConvexHull2dSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_convex_hull_2d(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_curvature<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("curvature", "curvature");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_CURVATURE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_CURVATURE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_CURVATURE_AREAS) {
            ask.option(
                "areas",
                choice(CraterVertexAreas::NAMES, own.areas, "areas")?,
            );
        }
        if own.has(CRATER_CURVATURE_DETAILS) {
            ask.option("details", own.details != 0);
        }
        if own.has(CRATER_CURVATURE_FLAT_BELOW) {
            ask.option("flatBelow", own.flat_below);
        }
        Ok(ask)
    }
}

/// How strongly the surface bends at each vertex.
///
/// The result is an object:
/// - `mean`: Positive where the surface bulges outwards.
/// - `gaussian`
/// - `min`: The smaller of the two main curvatures.
/// - `max`
/// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
/// 6 a valley.
/// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
/// - `curvedness`: With `details`: how strongly the place bends in all.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_curvature(
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// How strongly the surface bends at each vertex.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mean`: Positive where the surface bulges outwards.
/// - `gaussian`
/// - `min`: The smaller of the two main curvatures.
/// - `max`
/// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
/// 6 a valley.
/// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
/// - `curvedness`: With `details`: how strongly the place bends in all.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_curvature(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// How strongly the surface bends at each vertex.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_curvature(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// How strongly the surface bends at each vertex.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an object:
/// - `mean`: Positive where the surface bulges outwards.
/// - `gaussian`
/// - `min`: The smaller of the two main curvatures.
/// - `max`
/// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
/// 6 a valley.
/// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
/// - `curvedness`: With `details`: how strongly the place bends in all.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_curvature(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterCurvatureSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// How strongly the surface bends at each vertex.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_curvature(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterCurvatureSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_curvature` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_curvature<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_curvature(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_curvature_directions<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureDirectionsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("curvature_directions", "curvature_directions");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_CURVATURE_DIRECTIONS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_CURVATURE_DIRECTIONS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_CURVATURE_DIRECTIONS_RINGS) {
            ask.arg("rings", Arg::Count(own.rings));
        } else {
            ask.arg("rings", Arg::Count(1));
        }
        if own.has(CRATER_CURVATURE_DIRECTIONS_AREAS) {
            ask.option(
                "areas",
                choice(CraterVertexAreas::NAMES, own.areas, "areas")?,
            );
        }
        if own.has(CRATER_CURVATURE_DIRECTIONS_ROUND_BELOW) {
            ask.option("roundBelow", own.round_below);
        }
        if own.has(CRATER_CURVATURE_DIRECTIONS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The directions in which the surface bends least and most at each vertex.
///
/// The result is an object:
/// - `min`: Along the smaller curvature.
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_curvature_directions(
    mesh: *const CraterMesh,
    settings: *const CraterCurvatureDirectionsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_curvature_directions(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_cylinder<'a>(
    radius: f64,
    height: f64,
    segments: u32,
    height_segments: u32,
    caps: i32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("cylinder", "shape");
        ask.arg("radius", Arg::Number(radius));
        ask.arg("height", Arg::Number(height));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("height_segments", Arg::Count(height_segments));
        ask.arg("caps", Arg::Text(choice(CraterCaps::NAMES, caps, "caps")?));
        Ok(ask)
    }
}

/// A cylinder. `caps` closes both ends, none, or only the `start` (bottom) or `end`.
///
/// `caps`: a `CraterCaps`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_cylinder(
    radius: f64,
    height: f64,
    segments: u32,
    height_segments: u32,
    caps: i32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_cylinder(radius, height, segments, height_segments, caps)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_deform<'a>(
    mesh: *const CraterMesh,
    vertices: *const u32,
    vertices_count: usize,
    targets: *const f32,
    targets_count: usize,
    settings: *const CraterDeformSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("deform", "deform");
        ask.maybe_mesh(mesh, "mesh");
        ask.uints("vertices", vertices, vertices_count)?;
        ask.floats("targets", targets, targets_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_DEFORM_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_DEFORM_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_DEFORM_FREE) {
            ask.option_uints("free", own.free, own.free_count)?;
        }
        if own.has(CRATER_DEFORM_WEIGHTS) {
            ask.option(
                "weights",
                choice(CraterDeformWeights::NAMES, own.weights, "weights")?,
            );
        }
        if own.has(CRATER_DEFORM_ITERATIONS) {
            ask.option("iterations", own.iterations);
        }
        if own.has(CRATER_DEFORM_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_DEFORM_ABSOLUTE_TOLERANCE) {
            ask.option("absoluteTolerance", own.absolute_tolerance);
        }
        if own.has(CRATER_DEFORM_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
/// that should not move need a target, too.
///
/// `targets`: 3 numbers each.
///
/// The result is an object:
/// - `mesh`
/// - `converged`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_deform(
    mesh: *const CraterMesh,
    vertices: *const u32,
    vertices_count: usize,
    targets: *const f32,
    targets_count: usize,
    settings: *const CraterDeformSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_deform(
            mesh,
            vertices,
            vertices_count,
            targets,
            targets_count,
            settings,
        )?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
/// that should not move need a target, too.
///
/// `targets`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`
/// - `converged`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_deform(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    vertices: *const u32,
    vertices_count: usize,
    targets: *const f32,
    targets_count: usize,
    settings: *const CraterDeformSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_deform(
            mesh,
            vertices,
            vertices_count,
            targets,
            targets_count,
            settings,
        )?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
/// that should not move need a target, too.
///
/// `targets`: 3 numbers each.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`
/// - `converged`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_deform(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    vertices: *const u32,
    vertices_count: usize,
    targets: *const f32,
    targets_count: usize,
    settings: *const CraterDeformSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_deform(
            mesh,
            vertices,
            vertices_count,
            targets,
            targets_count,
            settings,
        )?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_distance<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterDistanceSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("distance", "distance");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_DISTANCE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_DISTANCE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_DISTANCE_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_DISTANCE_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_DISTANCE_EXACT) {
            ask.option("exact", own.exact != 0);
        }
        if own.has(CRATER_DISTANCE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The smallest distance between two meshes, and where it is.
///
/// The result is an object:
/// - `distance`: Between the two surfaces, 0 where they touch.
/// - `touching`
/// - `overlapping`: Both meshes are closed and share some volume, even if their surfaces do not
/// touch.
/// - `point_a`
/// - `point_b`
/// - `triangle_a`
/// - `triangle_b`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_distance(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterDistanceSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_distance(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_distance_field<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterDistanceFieldSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("distance_field", "distance_field");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_DISTANCE_FIELD_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_DISTANCE_FIELD_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_DISTANCE_FIELD_SIZE) {
            ask.arg("size", Arg::Uints(own.size.to_vec().into()));
        } else {
            ask.arg("size", Arg::Uints(vec![64; 3].into()));
        }
        if own.has(CRATER_DISTANCE_FIELD_PADDING) {
            ask.arg("padding", Arg::Number(own.padding));
        }
        if own.has(CRATER_DISTANCE_FIELD_SIGNED) {
            ask.arg(
                "sign",
                Arg::Text(choice(CraterSign::NAMES, own.signed, "signed")?),
            );
        } else {
            ask.arg("sign", Arg::Text("parity"));
        }
        if own.has(CRATER_DISTANCE_FIELD_TRIANGLES) {
            ask.option("triangles", own.triangles != 0);
        }
        if own.has(CRATER_DISTANCE_FIELD_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The distance to the mesh on a grid around it.
///
/// The result is an object:
/// - `values`: `values[x, y, z]`.
/// - `size`: How many numbers there are along x, y and z.
/// - `min`: Where the first value is.
/// - `max`: Where the last value is.
/// - `triangles`: From `distance_field` with `triangles`: the nearest triangle for each value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_distance_field(
    mesh: *const CraterMesh,
    settings: *const CraterDistanceFieldSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_distance_field(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The distance to the mesh on a grid around it.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `values`: `values[x, y, z]`.
/// - `size`: How many numbers there are along x, y and z.
/// - `min`: Where the first value is.
/// - `max`: Where the last value is.
/// - `triangles`: From `distance_field` with `triangles`: the nearest triangle for each value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_distance_field(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterDistanceFieldSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_distance_field(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The distance to the mesh on a grid around it.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_distance_field(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterDistanceFieldSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_distance_field(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_downsample<'a>(
    points: *const f32,
    points_count: usize,
    size: f64,
    settings: *const CraterDownsampleSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("downsample", "downsample");
        ask.floats("points", points, points_count, 3)?;
        ask.arg("size", Arg::Number(size));
        let own = Settings::read(settings)?;
        if own.has(CRATER_DOWNSAMPLE_KEEP_POINT) {
            ask.option(
                "keep",
                choice(CraterKeepPoint::NAMES, own.keep_point, "keep_point")?,
            );
        }
        if own.has(CRATER_DOWNSAMPLE_ORIGIN) {
            ask.option("origin", Value::Float64(own.origin.to_vec()));
        }
        if own.has(CRATER_DOWNSAMPLE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// One point for every cube of this size.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `points`
/// - `indices`: Where each of the old points went.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_downsample(
    points: *const f32,
    points_count: usize,
    size: f64,
    settings: *const CraterDownsampleSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_downsample(points, points_count, size, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// One point for every cube of this size.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `points`
/// - `indices`: Where each of the old points went.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_downsample(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    size: f64,
    settings: *const CraterDownsampleSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_downsample(points, points_count, size, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// One point for every cube of this size.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_downsample(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    size: f64,
    settings: *const CraterDownsampleSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_downsample(points, points_count, size, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_edges<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterEdgesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("edges", "edges");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_EDGES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_EDGES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// Both ends of every edge, each edge once, three numbers for each end.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_edges(
    mesh: *const CraterMesh,
    settings: *const CraterEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_edges(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Both ends of every edge, each edge once, three numbers for each end.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_edges(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Both ends of every edge, each edge once, three numbers for each end.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterEdgesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_edges(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Both ends of every edge, each edge once, three numbers for each end.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_edges(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// Both ends of every edge, each edge once, three numbers for each end.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterEdgesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_edges(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_estimate_normals<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterEstimateNormalsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("estimate_normals", "estimate_normals");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ESTIMATE_NORMALS_NEIGHBORS) {
            ask.arg("neighbors", Arg::Count(own.neighbors));
        } else {
            ask.arg("neighbors", Arg::Count(16));
        }
        if own.has(CRATER_ESTIMATE_NORMALS_AWAY_FROM) {
            ask.arg("away_from", Arg::Doubles(own.away_from.to_vec().into()));
        }
        if own.has(CRATER_ESTIMATE_NORMALS_TOWARDS) {
            ask.arg("towards", Arg::Doubles(own.towards.to_vec().into()));
        }
        if own.has(CRATER_ESTIMATE_NORMALS_UNORIENTED) {
            ask.option("unoriented", own.unoriented != 0);
        }
        Ok(ask)
    }
}

/// A normal for every point, from its neighbours, three numbers each.
///
/// `points`: 3 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_estimate_normals(
    points: *const f32,
    points_count: usize,
    settings: *const CraterEstimateNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_estimate_normals(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// A normal for every point, from its neighbours, three numbers each.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_estimate_normals(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterEstimateNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_estimate_normals(points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// A normal for every point, from its neighbours, three numbers each.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_estimate_normals(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterEstimateNormalsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_estimate_normals(points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_extract<'a>(
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterExtractSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("extract", "extract");
        ask.maybe_mesh(mesh, "mesh");
        ask.uints("triangles", triangles, triangles_count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_EXTRACT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_EXTRACT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_EXTRACT_KEEP_VERTICES) {
            ask.option("keepVertices", own.keep_vertices != 0);
        }
        if own.has(CRATER_EXTRACT_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Only the triangles with these numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_extract(
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterExtractSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_extract(mesh, triangles, triangles_count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// Only the triangles with these numbers.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_extract(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterExtractSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_extract(mesh, triangles, triangles_count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// Only the triangles with these numbers.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_extract(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterExtractSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_extract(mesh, triangles, triangles_count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_extrude<'a>(
    outline: *const f32,
    outline_count: usize,
    height: f64,
    caps: i32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("extrude", "shape");
        ask.floats("outline", outline, outline_count, 2)?;
        ask.arg("height", Arg::Number(height));
        ask.arg("caps", Arg::Text(choice(CraterCaps::NAMES, caps, "caps")?));
        Ok(ask)
    }
}

/// A flat outline, x and z per corner, pulled up along y.
///
/// `outline`: 2 numbers each.
///
/// `caps`: a `CraterCaps`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_extrude(
    outline: *const f32,
    outline_count: usize,
    height: f64,
    caps: i32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_extrude(outline, outline_count, height, caps)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_face_normals<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterFaceNormalsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("face_normals", "face_normals");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_FACE_NORMALS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_FACE_NORMALS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// The flat normal of every triangle, three numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_face_normals(
    mesh: *const CraterMesh,
    settings: *const CraterFaceNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_face_normals(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The flat normal of every triangle, three numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_face_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterFaceNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_face_normals(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The flat normal of every triangle, three numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_face_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterFaceNormalsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_face_normals(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// The flat normal of every triangle, three numbers each.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_face_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterFaceNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_face_normals(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// The flat normal of every triangle, three numbers each.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_face_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterFaceNormalsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_face_normals(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_face_normals` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_face_normals<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterFaceNormalsSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_face_normals(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_feature_lines<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterFeatureLinesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("feature_lines", "feature_lines");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_FEATURE_LINES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_FEATURE_LINES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_FEATURE_LINES_KIND) {
            ask.arg(
                "kind",
                Arg::Text(choice(CraterFeatureKind::NAMES, own.kind, "kind")?),
            );
        } else {
            ask.arg("kind", Arg::Text("sharp"));
        }
        if own.has(CRATER_FEATURE_LINES_ANGLE) {
            ask.arg("angle", Arg::Number(own.angle));
        } else {
            ask.arg("angle", Arg::Number(30.0));
        }
        Ok(ask)
    }
}

/// Lines along `sharp` and open edges, or along the borders of `materials`, `uvs` or `normals`.
/// With the corners where they meet and the patches of surface between them.
///
/// The result is an object:
/// - `lines`
/// - `corners`: The places where lines meet or end.
/// - `patches`: The patch of surface between the lines that each triangle is in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_feature_lines(
    mesh: *const CraterMesh,
    settings: *const CraterFeatureLinesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_feature_lines(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_field_boolean<'a>(
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterFieldBooleanSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("field_boolean", "field_boolean");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        ask.arg(
            "operation",
            Arg::Text(choice(
                CraterBooleanOperation::NAMES,
                operation,
                "operation",
            )?),
        );
        let own = Settings::read(settings)?;
        if own.has(CRATER_FIELD_BOOLEAN_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_FIELD_BOOLEAN_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_FIELD_BOOLEAN_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_FIELD_BOOLEAN_RESOLUTION) {
            ask.arg("resolution", Arg::Count(own.resolution));
        } else {
            ask.arg("resolution", Arg::Count(64));
        }
        if own.has(CRATER_FIELD_BOOLEAN_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_FIELD_BOOLEAN_SHEETS) {
            ask.arg(
                "sheets",
                Arg::Text(choice(CraterSheets::NAMES, own.sheets, "sheets")?),
            );
        }
        Ok(ask)
    }
}

/// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
/// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
/// below one grid step are lost.
///
/// `operation`: a `CraterBooleanOperation`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_field_boolean(
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterFieldBooleanSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_field_boolean(operation, first, second, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
/// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
/// below one grid step are lost.
///
/// `operation`: a `CraterBooleanOperation`.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_field_boolean(
    gpu: *const CraterGpu,
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterFieldBooleanSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_field_boolean(operation, first, second, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
/// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
/// below one grid step are lost.
///
/// `operation`: a `CraterBooleanOperation`.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_field_boolean(
    gpu: *const CraterGpu,
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterFieldBooleanSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_field_boolean(operation, first, second, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_fit_points<'a>(
    source: *const f32,
    source_count: usize,
    target: *const f32,
    target_count: usize,
    settings: *const CraterFitPointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("fit_points", "fit_points");
        ask.floats("source", source, source_count, 3)?;
        ask.floats("target", target, target_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_FIT_POINTS_WEIGHTS) {
            ask.floats("weights", own.weights, own.weights_count, 1)?;
        }
        if own.has(CRATER_FIT_POINTS_SCALE) {
            ask.arg("scale", Arg::Flag(own.scale != 0));
        } else {
            ask.arg("scale", Arg::Flag(false));
        }
        if own.has(CRATER_FIT_POINTS_MIN_SCALE) {
            ask.option("minScale", own.min_scale);
        }
        if own.has(CRATER_FIT_POINTS_MAX_SCALE) {
            ask.option("maxScale", own.max_scale);
        }
        if own.has(CRATER_FIT_POINTS_SCALE_LIMIT) {
            ask.option(
                "scaleLimit",
                choice(CraterScaleLimit::NAMES, own.scale_limit, "scale_limit")?,
            );
        }
        if own.has(CRATER_FIT_POINTS_MIN_CORRELATION) {
            ask.option("minCorrelation", own.min_correlation);
        }
        if own.has(CRATER_FIT_POINTS_DEGENERATE) {
            ask.option("degenerate", own.degenerate);
        }
        if own.has(CRATER_FIT_POINTS_ALLOW_MIRRORED) {
            ask.option("allowMirrored", own.allow_mirrored != 0);
        }
        if own.has(CRATER_FIT_POINTS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on.
///
/// `source`: 3 numbers each.
///
/// `target`: 3 numbers each.
///
/// The result is an object:
/// - `matrix`: Moves the first points onto the second ones.
/// - `scale`
/// - `rms`: The root mean square distance that is left.
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_fit_points(
    source: *const f32,
    source_count: usize,
    target: *const f32,
    target_count: usize,
    settings: *const CraterFitPointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_fit_points(source, source_count, target, target_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_flip<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterFlipSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("flip", "flip");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_FLIP_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_FLIP_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// Turns every triangle around, so that inside and outside change places. Normals turn, too.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_flip(
    mesh: *const CraterMesh,
    settings: *const CraterFlipSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_flip(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_from_polygons<'a>(
    points: *const f64,
    points_count: usize,
    sizes: *const u32,
    sizes_count: usize,
    corners: *const u32,
    corners_count: usize,
    settings: *const CraterFromPolygonsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("from_polygons", "from_polygons");
        ask.doubles("points", points, points_count, 3)?;
        ask.uints("sizes", sizes, sizes_count)?;
        ask.uints("corners", corners, corners_count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_FROM_POLYGONS_METHOD) {
            ask.option(
                "method",
                choice(CraterPolygonMethod::NAMES, own.method, "method")?,
            );
        }
        if own.has(CRATER_FROM_POLYGONS_BENT) {
            ask.option("bent", own.bent != 0);
        }
        if own.has(CRATER_FROM_POLYGONS_MAX_DENT) {
            ask.option("maxDent", own.max_dent);
        }
        if own.has(CRATER_FROM_POLYGONS_RECENTER) {
            ask.option("recenter", own.recenter != 0);
        }
        if own.has(CRATER_FROM_POLYGONS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// A mesh from flat faces with any number of corners, as other programs export them.
///
/// `points`: 3 numbers each. three numbers each, also as 64-bit numbers.
///
/// `sizes`: The number of corners of each face.
///
/// `corners`: The vertices of all faces in a row, counterclockwise seen from outside.
///
/// The result is an object:
/// - `mesh`
/// - `faces`: The face of each triangle.
/// - `origin`: The old position is `origin + position * scale`.
/// - `scale`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_from_polygons(
    points: *const f64,
    points_count: usize,
    sizes: *const u32,
    sizes_count: usize,
    corners: *const u32,
    corners_count: usize,
    settings: *const CraterFromPolygonsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_from_polygons(
            points,
            points_count,
            sizes,
            sizes_count,
            corners,
            corners_count,
            settings,
        )?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_geodesic_distances<'a>(
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterGeodesicDistancesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("geodesic_distances", "geodesic_distances");
        ask.maybe_mesh(mesh, "mesh");
        ask.uints("sources", sources, sources_count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_GEODESIC_DISTANCES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_GEODESIC_DISTANCES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_GEODESIC_DISTANCES_EXACT) {
            ask.arg("exact", Arg::Flag(own.exact != 0));
        } else {
            ask.arg("exact", Arg::Flag(false));
        }
        if own.has(CRATER_GEODESIC_DISTANCES_EDGES_ONLY) {
            ask.option("edgesOnly", own.edges_only != 0);
        }
        if own.has(CRATER_GEODESIC_DISTANCES_FLAT) {
            ask.option("flat", choice(CraterFlatEdges::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_geodesic_distances(
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterGeodesicDistancesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_distances(mesh, sources, sources_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_geodesic_distances(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterGeodesicDistancesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_distances(mesh, sources, sources_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_geodesic_distances(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterGeodesicDistancesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_distances(mesh, sources, sources_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_geodesic_distances` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_geodesic_distances<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterGeodesicDistancesSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(
            batch,
            ask_geodesic_distances(mesh, sources, sources_count, settings)?,
        )?;
        Ok(())
    })
}

unsafe fn ask_geodesic_path<'a>(
    mesh: *const CraterMesh,
    start: u32,
    end: u32,
    settings: *const CraterGeodesicPathSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("geodesic_path", "geodesic_path");
        ask.maybe_mesh(mesh, "mesh");
        ask.arg("start", Arg::Count(start));
        ask.arg("end", Arg::Count(end));
        let own = Settings::read(settings)?;
        if own.has(CRATER_GEODESIC_PATH_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_GEODESIC_PATH_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_GEODESIC_PATH_EXACT) {
            ask.arg("exact", Arg::Flag(own.exact != 0));
        } else {
            ask.arg("exact", Arg::Flag(true));
        }
        if own.has(CRATER_GEODESIC_PATH_EDGES_ONLY) {
            ask.option("edgesOnly", own.edges_only != 0);
        }
        if own.has(CRATER_GEODESIC_PATH_FLAT) {
            ask.option("flat", choice(CraterFlatEdges::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// The shortest way along the surface between two vertices. There is none when they are not
/// connected. For the settings see `geodesic_distances`.
///
/// The result is an object, or nothing:
/// - `points`
/// - `along`: How far each point is from the start.
/// - `distance`
/// - `kinds`: Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3
/// in the middle of a triangle.
/// - `places`: two numbers each: both ends of the edge, or twice the vertex or triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_geodesic_path(
    mesh: *const CraterMesh,
    start: u32,
    end: u32,
    settings: *const CraterGeodesicPathSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_path(mesh, start, end, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The shortest way along the surface between two vertices. There is none when they are not
/// connected. For the settings see `geodesic_distances`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object, or nothing:
/// - `points`
/// - `along`: How far each point is from the start.
/// - `distance`
/// - `kinds`: Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3
/// in the middle of a triangle.
/// - `places`: two numbers each: both ends of the edge, or twice the vertex or triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_geodesic_path(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    start: u32,
    end: u32,
    settings: *const CraterGeodesicPathSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_path(mesh, start, end, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The shortest way along the surface between two vertices. There is none when they are not
/// connected. For the settings see `geodesic_distances`.
///
/// The result stays on the GPU. `out` is NULL when there is none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_geodesic_path(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    start: u32,
    end: u32,
    settings: *const CraterGeodesicPathSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_geodesic_path(mesh, start, end, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_imprint<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterImprintSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("imprint", "imprint");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_IMPRINT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_IMPRINT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_IMPRINT_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_IMPRINT_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_IMPRINT_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_IMPRINT_FLAT) {
            ask.option("flat", choice(CraterFlatRule::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_IMPRINT_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Cuts the lines where two meshes cross into the triangles of both, and removes nothing.
/// Rounding can leave new triangles without area. Both results stand where the meshes are
/// placed. For the settings see `boolean_chain`.
///
/// The result is a list with two objects, one for each mesh, with `mesh`, `sources` and `edges`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_imprint(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterImprintSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_imprint(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_inspect<'a>(mesh: *const CraterMesh) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("inspect", "inspect");
        ask.maybe_mesh(mesh, "mesh");
        Ok(ask)
    }
}

/// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
/// as one.
///
/// The result is an object:
/// - `triangles`
/// - `closed`: Closed, and every triangle agrees with its neighbours about the outside.
/// - `open_edges`: Edges with one triangle.
/// - `non_manifold_edges`: Edges with more than two triangles.
/// - `flipped_edges`: Edges whose two triangles disagree about which side is outside.
/// - `area`
/// - `volume`: Meaningful when `closed`.
/// - `min`
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_inspect(
    mesh: *const CraterMesh,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_inspect(mesh)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
/// as one.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `triangles`
/// - `closed`: Closed, and every triangle agrees with its neighbours about the outside.
/// - `open_edges`: Edges with one triangle.
/// - `non_manifold_edges`: Edges with more than two triangles.
/// - `flipped_edges`: Edges whose two triangles disagree about which side is outside.
/// - `area`
/// - `volume`: Meaningful when `closed`.
/// - `min`
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_inspect(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_inspect(mesh)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
/// as one.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_inspect(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_inspect(mesh)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_intersect<'a>(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("intersect", "intersect");
        ask.mesh(mesh, "mesh")?;
        ask.meshes(others, count, "others")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_INTERSECT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_INTERSECT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_INTERSECT_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_INTERSECT_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_INTERSECT_SHEETS) {
            ask.arg(
                "sheets",
                Arg::Text(choice(CraterSheets::NAMES, own.sheets, "sheets")?),
            );
        }
        Ok(ask)
    }
}

/// The volume that all meshes share. For the settings see `subtract`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_intersect(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_intersect(mesh, others, count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// The volume that all meshes share. For the settings see `subtract`.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_intersect(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_intersect(mesh, others, count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// The volume that all meshes share. For the settings see `subtract`.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_intersect(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_intersect(mesh, others, count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_intersection_lines<'a>(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterIntersectionLinesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("intersection_lines", "intersection_lines");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_INTERSECTION_LINES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_INTERSECTION_LINES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_INTERSECTION_LINES_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_INTERSECTION_LINES_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_INTERSECTION_LINES_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_INTERSECTION_LINES_FLAT) {
            ask.option("flat", choice(CraterFlatTouch::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_INTERSECTION_LINES_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The lines where two meshes cut each other.
///
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_intersection_lines(
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterIntersectionLinesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_intersection_lines(first, second, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_intersection_network<'a>(
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectionNetworkSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("intersection_network", "intersection_network");
        ask.meshes(meshes, count, "meshes")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_INTERSECTION_NETWORK_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_INTERSECTION_NETWORK_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_INTERSECTION_NETWORK_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_INTERSECTION_NETWORK_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_INTERSECTION_NETWORK_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_INTERSECTION_NETWORK_FLAT) {
            ask.option("flat", choice(CraterFlatRule::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_INTERSECTION_NETWORK_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The lines where any two of several meshes cut each other, joined into one net. For the
/// settings see `boolean_chain`.
///
/// The result is an object:
/// - `lines`
/// - `corners`: The places where lines meet.
/// - `areas`
/// - `touches`: The places where triangles meet in a point only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_intersection_network(
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterIntersectionNetworkSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_intersection_network(meshes, count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_isobands<'a>(
    mesh: *const CraterMesh,
    values: *const f64,
    values_count: usize,
    levels: *const f64,
    levels_count: usize,
    settings: *const CraterIsobandsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("isobands", "isobands");
        ask.maybe_mesh(mesh, "mesh");
        ask.doubles("values", values, values_count, 1)?;
        ask.doubles("levels", levels, levels_count, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ISOBANDS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_ISOBANDS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_ISOBANDS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The parts of the surface between neighbouring levels of `values`, one value per vertex.
///
/// The result is a list of meshes. Where one is missing it has nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_isobands(
    mesh: *const CraterMesh,
    values: *const f64,
    values_count: usize,
    levels: *const f64,
    levels_count: usize,
    settings: *const CraterIsobandsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_isobands(mesh, values, values_count, levels, levels_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_isolines<'a>(
    mesh: *const CraterMesh,
    values: *const f64,
    values_count: usize,
    levels: *const f64,
    levels_count: usize,
    settings: *const CraterIsolinesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("isolines", "isolines");
        ask.maybe_mesh(mesh, "mesh");
        ask.doubles("values", values, values_count, 1)?;
        ask.doubles("levels", levels, levels_count, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ISOLINES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_ISOLINES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_ISOLINES_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_ISOLINES_FLAT_EDGES) {
            ask.option("flatEdges", own.flat_edges != 0);
        }
        if own.has(CRATER_ISOLINES_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The lines where `values`, one per vertex, reach each of the levels.
///
/// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
/// `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_isolines(
    mesh: *const CraterMesh,
    values: *const f64,
    values_count: usize,
    levels: *const f64,
    levels_count: usize,
    settings: *const CraterIsolinesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_isolines(mesh, values, values_count, levels, levels_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_level_set<'a>(
    values: *const f64,
    values_count: usize,
    size: *const u32,
    min: *const f64,
    max: *const f64,
    settings: *const CraterLevelSetSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("level_set", "level_set");
        ask.doubles("values", values, values_count, 1)?;
        ask.uints("size", size, 3)?;
        ask.doubles("min", min, 3, 1)?;
        ask.doubles("max", max, 3, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_LEVEL_SET_LEVEL) {
            ask.arg("level", Arg::Number(own.level));
        } else {
            ask.arg("level", Arg::Number(0.0));
        }
        if own.has(CRATER_LEVEL_SET_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The surface where a field has the value `level`. Smaller values are inside.
///
/// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
/// + size[1] * z)`.
///
/// `size`: three counts. How many numbers there are along x, y and z.
///
/// `min`: three numbers. Where the first number is.
///
/// `max`: three numbers. Where the last number is.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_level_set(
    values: *const f64,
    values_count: usize,
    size: *const u32,
    min: *const f64,
    max: *const f64,
    settings: *const CraterLevelSetSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_level_set(values, values_count, size, min, max, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// The surface where a field has the value `level`. Smaller values are inside.
///
/// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
/// + size[1] * z)`.
///
/// `size`: three counts. How many numbers there are along x, y and z.
///
/// `min`: three numbers. Where the first number is.
///
/// `max`: three numbers. Where the last number is.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_level_set(
    gpu: *const CraterGpu,
    values: *const f64,
    values_count: usize,
    size: *const u32,
    min: *const f64,
    max: *const f64,
    settings: *const CraterLevelSetSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_level_set(values, values_count, size, min, max, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// The surface where a field has the value `level`. Smaller values are inside.
///
/// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
/// + size[1] * z)`.
///
/// `size`: three counts. How many numbers there are along x, y and z.
///
/// `min`: three numbers. Where the first number is.
///
/// `max`: three numbers. Where the last number is.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_level_set(
    gpu: *const CraterGpu,
    values: *const f64,
    values_count: usize,
    size: *const u32,
    min: *const f64,
    max: *const f64,
    settings: *const CraterLevelSetSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_level_set(values, values_count, size, min, max, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_locate<'a>(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    on_surface: f64,
    settings: *const CraterLocateSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("locate", "locate");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("points", points, points_count, 3)?;
        ask.option("onSurface", on_surface);
        let own = Settings::read(settings)?;
        if own.has(CRATER_LOCATE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_LOCATE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_LOCATE_SHEET) {
            ask.option("sheet", own.sheet != 0);
        }
        Ok(ask)
    }
}

/// Where each point is: 0 outside the closed mesh, 1 inside, 2 on its surface.
///
/// `points`: 3 numbers each.
///
/// `on_surface`: Points this close to the surface count as on it.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_locate(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    on_surface: f64,
    settings: *const CraterLocateSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_locate(mesh, points, points_count, on_surface, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_measure<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterMeasureSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("measure", "measure");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_MEASURE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_MEASURE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_MEASURE_CROSSINGS) {
            ask.option("crossings", own.crossings != 0);
        }
        if own.has(CRATER_MEASURE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// More numbers than `inspect`: centre of mass, edge lengths, parts, tunnels and faults.
///
/// The result is an object:
/// - `center_of_mass`: Missing when the mesh is not closed.
/// - `vertex_center`: The average of all vertices.
/// - `vertex_covariance`: Three rows with three numbers each: how the vertices spread along and
/// between the axes.
/// - `vertices`
/// - `edges`
/// - `shortest_edge`
/// - `longest_edge`
/// - `average_edge`
/// - `edge_length`: All edges together.
/// - `smallest_triangle`: The area of the smallest triangle.
/// - `largest_triangle`
/// - `parts`: Connected parts.
/// - `rims`: Closed or open lines of open edges.
/// - `tunnels`: Ways through the shape: 1 for a ring, 0 for a ball. Missing for a surface that
/// has none by definition.
/// - `pinched_vertices`: Vertices where the surface touches itself in a point.
/// - `double_triangles`: Pairs of triangles with the same corners, two numbers each.
/// - `crossings`: With `crossings`: pairs of triangles that meet where they should not, two
/// numbers each.
/// - `crossing_kinds`: For each of these pairs: 0 they cross, 1 they share area in one plane, 2
/// they only touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_measure(
    mesh: *const CraterMesh,
    settings: *const CraterMeasureSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_measure(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_measure_points<'a>(points: *const f32, points_count: usize) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("measure_points", "measure_points");
        ask.floats("points", points, points_count, 3)?;
        Ok(ask)
    }
}

/// The centre, box and spread of a cloud, and how many places its points have.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `points`
/// - `places`: Different positions.
/// - `center`
/// - `covariance`: Three rows with three numbers each: how the points spread along and between
/// the axes.
/// - `min`
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_measure_points(
    points: *const f32,
    points_count: usize,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_measure_points(points, points_count)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_merge<'a>(
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterMergeSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("merge", "merge");
        ask.meshes(meshes, count, "meshes")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_MERGE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_MERGE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_MERGE_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_MERGE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Puts several meshes into one, without cutting them.
///
/// The result is an object:
/// - `mesh`
/// - `vertex_starts`: The first vertex of each of the old meshes.
/// - `triangle_starts`: The first triangle of each of the old meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_merge(
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterMergeSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_merge(meshes, count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Puts several meshes into one, without cutting them.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`
/// - `vertex_starts`: The first vertex of each of the old meshes.
/// - `triangle_starts`: The first triangle of each of the old meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_merge(
    gpu: *const CraterGpu,
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterMergeSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_merge(meshes, count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Puts several meshes into one, without cutting them.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`
/// - `vertex_starts`: The first vertex of each of the old meshes.
/// - `triangle_starts`: The first triangle of each of the old meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_merge(
    gpu: *const CraterGpu,
    meshes: *const *const CraterMesh,
    count: usize,
    settings: *const CraterMergeSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_merge(meshes, count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_minkowski_difference<'a>(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiDifferenceSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("minkowski_difference", "minkowski");
        ask.floats("first", first, first_count, 3)?;
        ask.floats("second", second, second_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_MINKOWSKI_DIFFERENCE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// All differences between points of two convex shapes. It contains the origin exactly when the
/// shapes touch.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_minkowski_difference(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiDifferenceSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_difference(first, first_count, second, second_count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// All differences between points of two convex shapes. It contains the origin exactly when the
/// shapes touch.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_minkowski_difference(
    gpu: *const CraterGpu,
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiDifferenceSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_difference(first, first_count, second, second_count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// All differences between points of two convex shapes. It contains the origin exactly when the
/// shapes touch.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_minkowski_difference(
    gpu: *const CraterGpu,
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiDifferenceSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_difference(first, first_count, second, second_count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_minkowski_sum<'a>(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiSumSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("minkowski_sum", "minkowski");
        ask.floats("first", first, first_count, 3)?;
        ask.floats("second", second, second_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_MINKOWSKI_SUM_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The space that one convex shape covers while it moves over another. Shapes that are not
/// convex count as their hull.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_minkowski_sum(
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiSumSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_sum(first, first_count, second, second_count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// The space that one convex shape covers while it moves over another. Shapes that are not
/// convex count as their hull.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_minkowski_sum(
    gpu: *const CraterGpu,
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiSumSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_sum(first, first_count, second, second_count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// The space that one convex shape covers while it moves over another. Shapes that are not
/// convex count as their hull.
///
/// `first`: 3 numbers each.
///
/// `second`: 3 numbers each.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_minkowski_sum(
    gpu: *const CraterGpu,
    first: *const f32,
    first_count: usize,
    second: *const f32,
    second_count: usize,
    settings: *const CraterMinkowskiSumSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_minkowski_sum(first, first_count, second, second_count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_move_vertices<'a>(
    mesh: *const CraterMesh,
    positions: *const f32,
    positions_count: usize,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("move_vertices", "move_vertices");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("positions", positions, positions_count, 3)?;
        Ok(ask)
    }
}

/// A copy with other positions, for animated meshes. Rays and nearest points then go on without
/// preparing the mesh again.
///
/// `positions`: 3 numbers each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_move_vertices(
    mesh: *const CraterMesh,
    positions: *const f32,
    positions_count: usize,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_move_vertices(mesh, positions, positions_count)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_nearest_sources<'a>(
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterNearestSourcesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("nearest_sources", "nearest_sources");
        ask.maybe_mesh(mesh, "mesh");
        ask.uints("sources", sources, sources_count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_NEAREST_SOURCES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_NEAREST_SOURCES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_NEAREST_SOURCES_EXACT) {
            ask.option("exact", own.exact != 0);
        }
        if own.has(CRATER_NEAREST_SOURCES_EDGES_ONLY) {
            ask.option("edgesOnly", own.edges_only != 0);
        }
        if own.has(CRATER_NEAREST_SOURCES_FLAT) {
            ask.option("flat", choice(CraterFlatEdges::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
/// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_nearest_sources(
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterNearestSourcesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_nearest_sources(mesh, sources, sources_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
/// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_nearest_sources(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterNearestSourcesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_nearest_sources(mesh, sources, sources_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
/// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_nearest_sources(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    sources: *const u32,
    sources_count: usize,
    settings: *const CraterNearestSourcesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_nearest_sources(mesh, sources, sources_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_offset<'a>(
    mesh: *const CraterMesh,
    distance: f64,
    settings: *const CraterOffsetSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("offset", "offset");
        ask.maybe_mesh(mesh, "mesh");
        ask.arg("distance", Arg::Number(distance));
        let own = Settings::read(settings)?;
        if own.has(CRATER_OFFSET_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_OFFSET_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_OFFSET_UNCLEAR) {
            ask.option(
                "unclear",
                choice(CraterUnclearVertices::NAMES, own.unclear, "unclear")?,
            );
        }
        if own.has(CRATER_OFFSET_CROSSINGS) {
            ask.option(
                "crossings",
                choice(CraterCrossingSearch::NAMES, own.crossings, "crossings")?,
            );
        }
        if own.has(CRATER_OFFSET_STOP_ON_CROSSING) {
            ask.option("stopOnCrossing", own.stop_on_crossing != 0);
        }
        if own.has(CRATER_OFFSET_NORMALS) {
            ask.option(
                "normals",
                choice(CraterOffsetNormals::NAMES, own.normals, "normals")?,
            );
        }
        if own.has(CRATER_OFFSET_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Moves the surface outwards, or inwards with a negative distance.
///
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_offset(
    mesh: *const CraterMesh,
    distance: f64,
    settings: *const CraterOffsetSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_offset(mesh, distance, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Moves the surface outwards, or inwards with a negative distance.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_offset(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    distance: f64,
    settings: *const CraterOffsetSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_offset(mesh, distance, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Moves the surface outwards, or inwards with a negative distance.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_offset(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    distance: f64,
    settings: *const CraterOffsetSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_offset(mesh, distance, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_open_edges<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterOpenEdgesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("open_edges", "open_edges");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_OPEN_EDGES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_OPEN_EDGES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// The rims of holes and of open surfaces, in the direction of the triangles along them.
///
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_open_edges(
    mesh: *const CraterMesh,
    settings: *const CraterOpenEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_open_edges(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The rims of holes and of open surfaces, in the direction of the triangles along them.
///
/// It runs on the GPU, and the result comes back.
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_open_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterOpenEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_open_edges(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The rims of holes and of open surfaces, in the direction of the triangles along them.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_open_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterOpenEdgesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_open_edges(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_orient<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterOrientSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("orient", "orient");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_ORIENT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_ORIENT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_ORIENT_OUTWARDS) {
            ask.option("outwards", own.outwards != 0);
        }
        Ok(ask)
    }
}

/// Turns all faces outwards.
///
/// The result is an object:
/// - `mesh`
/// - `flipped`: How many triangles were turned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_orient(
    mesh: *const CraterMesh,
    settings: *const CraterOrientSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_orient(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Turns all faces outwards.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`
/// - `flipped`: How many triangles were turned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_orient(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterOrientSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_orient(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Turns all faces outwards.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`
/// - `flipped`: How many triangles were turned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_orient(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterOrientSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_orient(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_oriented_box<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterOrientedBoxSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("oriented_box", "oriented_box");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_ORIENTED_BOX_TIGHT) {
            ask.arg("tight", Arg::Flag(own.tight != 0));
        } else {
            ask.arg("tight", Arg::Flag(false));
        }
        if own.has(CRATER_ORIENTED_BOX_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The box that fits points or a mesh best.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `center`
/// - `axes`: Three rows: directions of length 1.
/// - `size`: The full length along each axis.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_oriented_box(
    points: *const f32,
    points_count: usize,
    settings: *const CraterOrientedBoxSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_oriented_box(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The box that fits points or a mesh best.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `center`
/// - `axes`: Three rows: directions of length 1.
/// - `size`: The full length along each axis.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_oriented_box(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterOrientedBoxSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_oriented_box(points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The box that fits points or a mesh best.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_oriented_box(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterOrientedBoxSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_oriented_box(points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_outer_shell<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterOuterShellSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("outer_shell", "outer_shell");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_OUTER_SHELL_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_OUTER_SHELL_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_OUTER_SHELL_FILL) {
            ask.option("fill", choice(CraterFillRule::NAMES, own.fill, "fill")?);
        }
        if own.has(CRATER_OUTER_SHELL_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_OUTER_SHELL_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_OUTER_SHELL_FLAT) {
            ask.option("flat", choice(CraterFlatRule::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_OUTER_SHELL_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Only what can be seen from outside: joins parts that overlap and removes everything within.
/// The mesh must be closed, and no connected part may cut through itself.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_outer_shell(
    mesh: *const CraterMesh,
    settings: *const CraterOuterShellSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_outer_shell(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_outliers<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterOutliersSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("outliers", "outliers");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_OUTLIERS_NEIGHBORS) {
            ask.arg("neighbors", Arg::Count(own.neighbors));
        } else {
            ask.arg("neighbors", Arg::Count(16));
        }
        if own.has(CRATER_OUTLIERS_DEVIATIONS) {
            ask.arg("deviations", Arg::Number(own.deviations));
        } else {
            ask.arg("deviations", Arg::Number(2.0));
        }
        if own.has(CRATER_OUTLIERS_DISTANCE) {
            ask.arg("distance", Arg::Number(own.distance));
        }
        if own.has(CRATER_OUTLIERS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The numbers of the points that are far away from the others.
///
/// `points`: 3 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_outliers(
    points: *const f32,
    points_count: usize,
    settings: *const CraterOutliersSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_outliers(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The numbers of the points that are far away from the others.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_outliers(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterOutliersSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_outliers(points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The numbers of the points that are far away from the others.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_outliers(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterOutliersSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_outliers(points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_plane<'a>(
    width: f64,
    depth: f64,
    segments: u32,
    depth_segments: u32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("plane", "shape");
        ask.arg("width", Arg::Number(width));
        ask.arg("depth", Arg::Number(depth));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("depth_segments", Arg::Count(depth_segments));
        Ok(ask)
    }
}

/// A flat rectangle that faces up.
///
/// `segments`: Parts along the width, and along the depth unless `depth_segments` says
/// otherwise.
///
/// `depth_segments`: Along the depth. 0 is the same as `segments`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_plane(
    width: f64,
    depth: f64,
    segments: u32,
    depth_segments: u32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_plane(width, depth, segments, depth_segments)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_point_neighbors<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterPointNeighborsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("point_neighbors", "point_neighbors");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_POINT_NEIGHBORS_QUERIES) {
            ask.floats("queries", own.queries, own.queries_count, 3)?;
        }
        if own.has(CRATER_POINT_NEIGHBORS_COUNT) {
            ask.arg("count", Arg::Count(own.count));
        } else {
            ask.arg("count", Arg::Count(1));
        }
        if own.has(CRATER_POINT_NEIGHBORS_DISTANCE) {
            ask.arg("distance", Arg::Number(own.distance));
        }
        Ok(ask)
    }
}

/// The nearest points of the cloud for each query.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `offsets`
/// - `points`
/// - `distances`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_point_neighbors(
    points: *const f32,
    points_count: usize,
    settings: *const CraterPointNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_point_neighbors(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The nearest points of the cloud for each query.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `offsets`
/// - `points`
/// - `distances`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_point_neighbors(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterPointNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_point_neighbors(points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The nearest points of the cloud for each query.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_point_neighbors(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterPointNeighborsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_point_neighbors(points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_raycast<'a>(
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("raycast", "raycast");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("origins", origins, origins_count, 3)?;
        ask.floats("directions", directions, directions_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_RAYCAST_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_RAYCAST_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_RAYCAST_MAX_DISTANCE) {
            ask.arg("max_distance", Arg::Number(own.max_distance));
        } else {
            ask.arg("max_distance", Arg::Number(f64::INFINITY));
        }
        Ok(ask)
    }
}

/// The first triangle on each ray.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// The result is an object:
/// - `distances`: Infinite for a miss.
/// - `triangles`: -1 for a miss.
/// - `points`
/// - `normals`: The flat normal of the triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_raycast(
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast(
            mesh,
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The first triangle on each ray.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `distances`: Infinite for a miss.
/// - `triangles`: -1 for a miss.
/// - `points`
/// - `normals`: The flat normal of the triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_raycast(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast(
            mesh,
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The first triangle on each ray.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_raycast(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast(
            mesh,
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// The first triangle on each ray.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an object:
/// - `distances`: Infinite for a miss.
/// - `triangles`: -1 for a miss.
/// - `points`
/// - `normals`: The flat normal of the triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_raycast(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast(
            std::ptr::null(),
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// The first triangle on each ray.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_raycast(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast(
            std::ptr::null(),
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_raycast` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_raycast<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(
            batch,
            ask_raycast(
                mesh,
                origins,
                origins_count,
                directions,
                directions_count,
                settings,
            )?,
        )?;
        Ok(())
    })
}

unsafe fn ask_raycast_all<'a>(
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastAllSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("raycast_all", "raycast_all");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("origins", origins, origins_count, 3)?;
        ask.floats("directions", directions, directions_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_RAYCAST_ALL_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_RAYCAST_ALL_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_RAYCAST_ALL_MAX_DISTANCE) {
            ask.arg("max_distance", Arg::Number(own.max_distance));
        } else {
            ask.arg("max_distance", Arg::Number(f64::INFINITY));
        }
        Ok(ask)
    }
}

/// Every triangle on each ray. A ray through an edge hits the triangles on both sides.
///
/// `origins`: 3 numbers each.
///
/// `directions`: 3 numbers each.
///
/// The result is an object:
/// - `offsets`
/// - `distances`
/// - `triangles`
/// - `points`
/// - `normals`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_raycast_all(
    mesh: *const CraterMesh,
    origins: *const f32,
    origins_count: usize,
    directions: *const f32,
    directions_count: usize,
    settings: *const CraterRaycastAllSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_raycast_all(
            mesh,
            origins,
            origins_count,
            directions,
            directions_count,
            settings,
        )?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_reconstruct<'a>(
    points: *const f32,
    points_count: usize,
    normals: *const f32,
    normals_count: usize,
    settings: *const CraterReconstructSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("reconstruct", "reconstruct");
        ask.floats("points", points, points_count, 3)?;
        ask.floats("normals", normals, normals_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_RECONSTRUCT_RESOLUTION) {
            ask.arg("resolution", Arg::Count(own.resolution));
        } else {
            ask.arg("resolution", Arg::Count(64));
        }
        if own.has(CRATER_RECONSTRUCT_NEIGHBORS) {
            ask.option("neighbors", own.neighbors);
        }
        if own.has(CRATER_RECONSTRUCT_RADIUS) {
            ask.option("radius", own.radius);
        }
        if own.has(CRATER_RECONSTRUCT_FALLOFF) {
            ask.option("falloff", own.falloff);
        }
        if own.has(CRATER_RECONSTRUCT_PADDING) {
            ask.option("padding", own.padding);
        }
        if own.has(CRATER_RECONSTRUCT_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(CraterRepeatedPoints::NAMES, own.duplicates, "duplicates")?,
            );
        }
        if own.has(CRATER_RECONSTRUCT_LEVEL) {
            ask.option("level", own.level);
        }
        if own.has(CRATER_RECONSTRUCT_DEGENERATE_SCALE) {
            ask.option("degenerateScale", own.degenerate_scale);
        }
        if own.has(CRATER_RECONSTRUCT_LIMITS) {
            ask.option("limits", own.limits);
        }
        if own.has(CRATER_RECONSTRUCT_DETAILS) {
            ask.option("details", own.details != 0);
        }
        Ok(ask)
    }
}

/// A surface through scanned points.
///
/// `points`: 3 numbers each.
///
/// `normals`: 3 numbers each. One per point. They point outwards, as `estimate_normals` can
/// return them.
///
/// The result is an object:
/// - `mesh`
/// - `sources`
/// - `rms`: How far the points are from the surface: the root mean square.
/// - `max`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_reconstruct(
    points: *const f32,
    points_count: usize,
    normals: *const f32,
    normals_count: usize,
    settings: *const CraterReconstructSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_reconstruct(points, points_count, normals, normals_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_remesh<'a>(
    mesh: *const CraterMesh,
    edge_length: f64,
    settings: *const CraterRemeshSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("remesh", "remesh");
        ask.maybe_mesh(mesh, "mesh");
        ask.arg("edge_length", Arg::Number(edge_length));
        let own = Settings::read(settings)?;
        if own.has(CRATER_REMESH_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_REMESH_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_REMESH_ITERATIONS) {
            ask.arg("iterations", Arg::Count(own.iterations));
        } else {
            ask.arg("iterations", Arg::Count(5));
        }
        if own.has(CRATER_REMESH_SHARP_ANGLE) {
            ask.arg("sharp_angle", Arg::Number(own.sharp_angle));
        } else {
            ask.arg("sharp_angle", Arg::Number(30.0));
        }
        if own.has(CRATER_REMESH_KEEP_BORDERS) {
            ask.option("keepBorders", own.keep_borders != 0);
        }
        if own.has(CRATER_REMESH_PROTECT) {
            ask.option_uints("protect", own.protect, own.protect_count)?;
        }
        if own.has(CRATER_REMESH_REGIONS) {
            ask.option_uints("regions", own.regions, own.regions_count)?;
        }
        if own.has(CRATER_REMESH_CREASES) {
            ask.option(
                "creases",
                choice(CraterCreases::NAMES, own.creases, "creases")?,
            );
        }
        if own.has(CRATER_REMESH_FLIPS) {
            ask.option("flips", choice(CraterEdgeFlips::NAMES, own.flips, "flips")?);
        }
        if own.has(CRATER_REMESH_SPLIT_ABOVE) {
            ask.option("splitAbove", own.split_above);
        }
        if own.has(CRATER_REMESH_COLLAPSE_BELOW) {
            ask.option("collapseBelow", own.collapse_below);
        }
        if own.has(CRATER_REMESH_MAX_TURN) {
            ask.option("maxTurn", own.max_turn);
        }
        if own.has(CRATER_REMESH_STRENGTH) {
            ask.option("strength", own.strength);
        }
        if own.has(CRATER_REMESH_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay.
///
/// `edge_length`: The length every edge should have.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_remesh(
    mesh: *const CraterMesh,
    edge_length: f64,
    settings: *const CraterRemeshSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_remesh(mesh, edge_length, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_repair<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterRepairSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("repair", "repair");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_REPAIR_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_REPAIR_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_REPAIR_HOLES) {
            ask.arg(
                "holes",
                Arg::Text(choice(CraterHoles::NAMES, own.holes, "holes")?),
            );
        } else {
            ask.arg("holes", Arg::Text("all"));
        }
        if own.has(CRATER_REPAIR_STITCH) {
            ask.arg("stitch", Arg::Number(own.stitch));
        }
        if own.has(CRATER_REPAIR_JOIN) {
            ask.option("join", own.join != 0);
        }
        if own.has(CRATER_REPAIR_MAX_HOLE_EDGES) {
            ask.option("maxHoleEdges", own.max_hole_edges);
        }
        if own.has(CRATER_REPAIR_HOLE_MATERIAL) {
            ask.option(
                "holeMaterial",
                choice(
                    CraterHoleMaterial::NAMES,
                    own.hole_material,
                    "hole_material",
                )?,
            );
        }
        if own.has(CRATER_REPAIR_STRICT) {
            ask.option("strict", own.strict != 0);
        }
        if own.has(CRATER_REPAIR_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(
                    CraterDuplicateTriangles::NAMES,
                    own.duplicates,
                    "duplicates",
                )?,
            );
        }
        if own.has(CRATER_REPAIR_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
///
/// The result is an object:
/// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
/// - `closed`
/// - `holes_filled`
/// - `triangles_removed`
/// - `triangles_flipped`
/// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
/// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_repair(
    mesh: *const CraterMesh,
    settings: *const CraterRepairSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_repair(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
/// - `closed`
/// - `holes_filled`
/// - `triangles_removed`
/// - `triangles_flipped`
/// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
/// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_repair(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterRepairSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_repair(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
/// - `closed`
/// - `holes_filled`
/// - `triangles_removed`
/// - `triangles_flipped`
/// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
/// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_repair(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterRepairSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_repair(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_revolve<'a>(
    profile: *const f32,
    profile_count: usize,
    segments: u32,
    caps: i32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("revolve", "shape");
        ask.floats("profile", profile, profile_count, 2)?;
        ask.arg("segments", Arg::Count(segments));
        ask.arg("caps", Arg::Text(choice(CraterCaps::NAMES, caps, "caps")?));
        Ok(ask)
    }
}

/// A profile turned around the y axis.
///
/// `profile`: 2 numbers each. The distance from the axis and y per corner. Each y has to be
/// above the one before.
///
/// `caps`: a `CraterCaps`. Close the ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_revolve(
    profile: *const f32,
    profile_count: usize,
    segments: u32,
    caps: i32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_revolve(profile, profile_count, segments, caps)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_sample_surface<'a>(
    mesh: *const CraterMesh,
    count: u32,
    settings: *const CraterSampleSurfaceSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("sample_surface", "sample_surface");
        ask.maybe_mesh(mesh, "mesh");
        ask.arg("count", Arg::Count(count));
        let own = Settings::read(settings)?;
        if own.has(CRATER_SAMPLE_SURFACE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SAMPLE_SURFACE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SAMPLE_SURFACE_SEED) {
            ask.arg("seed", Arg::Count(own.seed));
        } else {
            ask.arg("seed", Arg::Count(0));
        }
        if own.has(CRATER_SAMPLE_SURFACE_PATTERN) {
            ask.option(
                "pattern",
                choice(CraterSamplePattern::NAMES, own.pattern, "pattern")?,
            );
        }
        if own.has(CRATER_SAMPLE_SURFACE_MIN_DISTANCE) {
            ask.option("minDistance", own.min_distance);
        }
        if own.has(CRATER_SAMPLE_SURFACE_ATTEMPTS) {
            ask.option("attempts", own.attempts);
        }
        if own.has(CRATER_SAMPLE_SURFACE_EXACT_COUNT) {
            ask.option("exactCount", own.exact_count != 0);
        }
        Ok(ask)
    }
}

/// Points spread evenly over the surface. The same `seed` gives the same points.
///
/// The result is an object:
/// - `points`
/// - `normals`
/// - `triangles`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_sample_surface(
    mesh: *const CraterMesh,
    count: u32,
    settings: *const CraterSampleSurfaceSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sample_surface(mesh, count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Points spread evenly over the surface. The same `seed` gives the same points.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `points`
/// - `normals`
/// - `triangles`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_sample_surface(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    count: u32,
    settings: *const CraterSampleSurfaceSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sample_surface(mesh, count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Points spread evenly over the surface. The same `seed` gives the same points.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_sample_surface(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    count: u32,
    settings: *const CraterSampleSurfaceSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sample_surface(mesh, count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_sample_surface` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_sample_surface<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    count: u32,
    settings: *const CraterSampleSurfaceSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_sample_surface(mesh, count, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_segment<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSegmentSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("segment", "segment");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SEGMENT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SEGMENT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SEGMENT_ANGLE) {
            ask.arg("angle", Arg::Number(own.angle));
        } else {
            ask.arg("angle", Arg::Number(30.0));
        }
        if own.has(CRATER_SEGMENT_MATERIALS) {
            ask.option("materials", own.materials != 0);
        }
        if own.has(CRATER_SEGMENT_GROUPS) {
            ask.option_uints("groups", own.groups, own.groups_count)?;
        }
        if own.has(CRATER_SEGMENT_CURVATURE) {
            ask.option_doubles("curvature", own.curvature, own.curvature_count, 1)?;
        }
        if own.has(CRATER_SEGMENT_CURVATURE_STEP) {
            ask.option("curvatureStep", own.curvature_step);
        }
        if own.has(CRATER_SEGMENT_NORMAL_ANGLE) {
            ask.option("normalAngle", own.normal_angle);
        }
        if own.has(CRATER_SEGMENT_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Divides the surface along edges that are sharper than an angle in degrees, and where the
/// settings say.
///
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_segment(
    mesh: *const CraterMesh,
    settings: *const CraterSegmentSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Divides the surface along edges that are sharper than an angle in degrees, and where the
/// settings say.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_segment(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSegmentSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Divides the surface along edges that are sharper than an angle in degrees, and where the
/// settings say.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_segment(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSegmentSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_segment` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_segment<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterSegmentSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_segment(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_segment_from<'a>(
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterSegmentFromSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("segment_from", "segment_from");
        ask.maybe_mesh(mesh, "mesh");
        ask.uints("triangles", triangles, triangles_count)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SEGMENT_FROM_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SEGMENT_FROM_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SEGMENT_FROM_LABELS) {
            ask.uints("labels", own.labels, own.labels_count)?;
        }
        if own.has(CRATER_SEGMENT_FROM_REST) {
            ask.arg("rest", Arg::Flag(own.rest != 0));
        } else {
            ask.arg("rest", Arg::Flag(false));
        }
        if own.has(CRATER_SEGMENT_FROM_ANGLE) {
            ask.arg("angle", Arg::Number(own.angle));
        } else {
            ask.arg("angle", Arg::Number(30.0));
        }
        if own.has(CRATER_SEGMENT_FROM_MATERIALS) {
            ask.option("materials", own.materials != 0);
        }
        if own.has(CRATER_SEGMENT_FROM_GROUPS) {
            ask.option_uints("groups", own.groups, own.groups_count)?;
        }
        if own.has(CRATER_SEGMENT_FROM_CURVATURE) {
            ask.option_doubles("curvature", own.curvature, own.curvature_count, 1)?;
        }
        if own.has(CRATER_SEGMENT_FROM_CURVATURE_STEP) {
            ask.option("curvatureStep", own.curvature_step);
        }
        if own.has(CRATER_SEGMENT_FROM_NORMAL_ANGLE) {
            ask.option("normalAngle", own.normal_angle);
        }
        if own.has(CRATER_SEGMENT_FROM_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
/// no region reaches get -1. For the other settings see `segment`.
///
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_segment_from(
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterSegmentFromSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment_from(mesh, triangles, triangles_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
/// no region reaches get -1. For the other settings see `segment`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `count`
/// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_segment_from(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterSegmentFromSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment_from(mesh, triangles, triangles_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
/// no region reaches get -1. For the other settings see `segment`.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_segment_from(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    triangles: *const u32,
    triangles_count: usize,
    settings: *const CraterSegmentFromSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_segment_from(mesh, triangles, triangles_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_self_collisions<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSelfCollisionsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("self_collisions", "self_collisions");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SELF_COLLISIONS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SELF_COLLISIONS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SELF_COLLISIONS_SKIP) {
            ask.option(
                "skip",
                choice(CraterSkipNeighbors::NAMES, own.skip, "skip")?,
            );
        }
        if own.has(CRATER_SELF_COLLISIONS_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_SELF_COLLISIONS_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_SELF_COLLISIONS_FLAT) {
            ask.option("flat", choice(CraterFlatContact::NAMES, own.flat, "flat")?);
        }
        Ok(ask)
    }
}

/// The triangles of one mesh that cut each other, as pairs, two numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_self_collisions(
    mesh: *const CraterMesh,
    settings: *const CraterSelfCollisionsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_self_collisions(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_self_imprint<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSelfImprintSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("self_imprint", "self_imprint");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SELF_IMPRINT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SELF_IMPRINT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SELF_IMPRINT_SKIP) {
            ask.option(
                "skip",
                choice(CraterSkipNeighbors::NAMES, own.skip, "skip")?,
            );
        }
        if own.has(CRATER_SELF_IMPRINT_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_SELF_IMPRINT_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_SELF_IMPRINT_FLAT) {
            ask.option("flat", choice(CraterFlatRule::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_SELF_IMPRINT_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The same as `imprint` for a mesh that cuts itself.
///
/// The result is an object:
/// - `mesh`
/// - `sources`: The triangle of the old mesh that each new one is a piece of.
/// - `edges`: Both ends of the new edges, three numbers for each end.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_self_imprint(
    mesh: *const CraterMesh,
    settings: *const CraterSelfImprintSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_self_imprint(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_self_intersection_lines<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSelfIntersectionLinesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("self_intersection_lines", "self_intersection_lines");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SELF_INTERSECTION_LINES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_SKIP) {
            ask.option(
                "skip",
                choice(CraterSkipNeighbors::NAMES, own.skip, "skip")?,
            );
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_RELATIVE_TOLERANCE) {
            ask.option("relativeTolerance", own.relative_tolerance);
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_FLAT) {
            ask.option("flat", choice(CraterFlatTouch::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_SELF_INTERSECTION_LINES_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The lines where a mesh cuts itself. For `skip` see `self_collisions`, and for the rest
/// `intersection_lines`.
///
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_self_intersection_lines(
    mesh: *const CraterMesh,
    settings: *const CraterSelfIntersectionLinesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_self_intersection_lines(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_separate<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSeparateSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("separate", "separate");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SEPARATE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SEPARATE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SEPARATE_CONNECTED_BY) {
            ask.option(
                "connectedBy",
                choice(CraterConnectedBy::NAMES, own.connected_by, "connected_by")?,
            );
        }
        Ok(ask)
    }
}

/// One mesh for each connected part.
///
/// The result is a list of meshes. Where one is missing it has nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_separate(
    mesh: *const CraterMesh,
    settings: *const CraterSeparateSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_separate(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// One mesh for each connected part.
///
/// It runs on the GPU, and the result comes back.
/// The result is a list of meshes. Where one is missing it has nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_separate(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSeparateSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_separate(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// One mesh for each connected part.
///
/// The meshes stay on the GPU.
/// The result is a list of meshes. Where one is missing it has nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_separate(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSeparateSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_separate(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_sharp_edges<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSharpEdgesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("sharp_edges", "sharp_edges");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SHARP_EDGES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SHARP_EDGES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SHARP_EDGES_ANGLE) {
            ask.arg("angle", Arg::Number(own.angle));
        } else {
            ask.arg("angle", Arg::Number(30.0));
        }
        Ok(ask)
    }
}

/// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_sharp_edges(
    mesh: *const CraterMesh,
    settings: *const CraterSharpEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sharp_edges(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_sharp_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSharpEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sharp_edges(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_sharp_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSharpEdgesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sharp_edges(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_sharp_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterSharpEdgesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sharp_edges(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_sharp_edges(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterSharpEdgesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sharp_edges(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_sharp_edges` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_sharp_edges<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterSharpEdgesSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_sharp_edges(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_signed_distances<'a>(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterSignedDistancesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("signed_distances", "signed_distances");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SIGNED_DISTANCES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SIGNED_DISTANCES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SIGNED_DISTANCES_SHEET) {
            ask.option("sheet", own.sheet != 0);
        }
        Ok(ask)
    }
}

/// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
///
/// `points`: 3 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_signed_distances(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterSignedDistancesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_signed_distances(mesh, points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_signed_distances(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterSignedDistancesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_signed_distances(mesh, points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_signed_distances(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterSignedDistancesSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_signed_distances(mesh, points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_signed_distances` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_signed_distances<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterSignedDistancesSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(
            batch,
            ask_signed_distances(mesh, points, points_count, settings)?,
        )?;
        Ok(())
    })
}

unsafe fn ask_simplify<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSimplifySettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("simplify", "simplify");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SIMPLIFY_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SIMPLIFY_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SIMPLIFY_RATIO) {
            ask.arg("ratio", Arg::Number(own.ratio));
        }
        if own.has(CRATER_SIMPLIFY_TRIANGLES) {
            ask.arg("triangles", Arg::Count(own.triangles));
        }
        if own.has(CRATER_SIMPLIFY_KEEP_BORDERS) {
            ask.option("keepBorders", own.keep_borders != 0);
        }
        if own.has(CRATER_SIMPLIFY_KEEP_SEAMS) {
            ask.option("keepSeams", own.keep_seams != 0);
        }
        if own.has(CRATER_SIMPLIFY_MAX_ERROR) {
            ask.option("maxError", own.max_error);
        }
        if own.has(CRATER_SIMPLIFY_MAX_TURN) {
            ask.option("maxTurn", own.max_turn);
        }
        if own.has(CRATER_SIMPLIFY_FAST) {
            ask.option("fast", own.fast != 0);
        }
        if own.has(CRATER_SIMPLIFY_ON_EDGES) {
            ask.option("onEdges", own.on_edges != 0);
        }
        if own.has(CRATER_SIMPLIFY_BRANCHING) {
            ask.option(
                "branching",
                choice(CraterPolicy::NAMES, own.branching, "branching")?,
            );
        }
        if own.has(CRATER_SIMPLIFY_CONFLICTING) {
            ask.option(
                "conflicting",
                choice(CraterPolicy::NAMES, own.conflicting, "conflicting")?,
            );
        }
        if own.has(CRATER_SIMPLIFY_MIN_AREA) {
            ask.option("minArea", own.min_area);
        }
        if own.has(CRATER_SIMPLIFY_BLEND) {
            ask.option("blend", own.blend != 0);
        }
        if own.has(CRATER_SIMPLIFY_KEEP_UNUSED) {
            ask.option("keepUnused", own.keep_unused != 0);
        }
        Ok(ask)
    }
}

/// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
/// surface that would cut through itself is refused. The mesh can come back as it was then. That
/// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
/// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
/// left out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_simplify(
    mesh: *const CraterMesh,
    settings: *const CraterSimplifySettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_simplify(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
/// surface that would cut through itself is refused. The mesh can come back as it was then. That
/// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
/// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
/// left out.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_simplify(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSimplifySettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_simplify(mesh, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
/// surface that would cut through itself is refused. The mesh can come back as it was then. That
/// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
/// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
/// left out.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_simplify(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSimplifySettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_simplify(mesh, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_slice<'a>(
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSliceSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("slice", "slice");
        ask.maybe_mesh(mesh, "mesh");
        ask.doubles("point", point, 3, 1)?;
        ask.doubles("normal", normal, 3, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SLICE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SLICE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SLICE_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_SLICE_FLAT_EDGES) {
            ask.option("flatEdges", own.flat_edges != 0);
        }
        Ok(ask)
    }
}

/// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_slice(
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSliceSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice(mesh, point, normal, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// It runs on the GPU, and the result comes back.
/// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_slice(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSliceSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice(mesh, point, normal, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_slice(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSliceSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice(mesh, point, normal, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_slice_layers<'a>(
    mesh: *const CraterMesh,
    points: *const f64,
    points_count: usize,
    normal: *const f64,
    settings: *const CraterSliceLayersSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("slice_layers", "slice");
        ask.maybe_mesh(mesh, "mesh");
        ask.doubles("points", points, points_count, 3)?;
        ask.doubles("normal", normal, 3, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SLICE_LAYERS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SLICE_LAYERS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SLICE_LAYERS_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        if own.has(CRATER_SLICE_LAYERS_FLAT_EDGES) {
            ask.option("flatEdges", own.flat_edges != 0);
        }
        Ok(ask)
    }
}

/// The outlines for many planes with one normal, one list for each of the `points`, three
/// numbers each.
///
/// `points`: 3 numbers each.
///
/// `normal`: three numbers.
///
/// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
/// `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_slice_layers(
    mesh: *const CraterMesh,
    points: *const f64,
    points_count: usize,
    normal: *const f64,
    settings: *const CraterSliceLayersSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice_layers(mesh, points, points_count, normal, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The outlines for many planes with one normal, one list for each of the `points`, three
/// numbers each.
///
/// `points`: 3 numbers each.
///
/// `normal`: three numbers.
///
/// It runs on the GPU, and the result comes back.
/// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
/// `kinds` and `triangles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_slice_layers(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f64,
    points_count: usize,
    normal: *const f64,
    settings: *const CraterSliceLayersSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice_layers(mesh, points, points_count, normal, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The outlines for many planes with one normal, one list for each of the `points`, three
/// numbers each.
///
/// `points`: 3 numbers each.
///
/// `normal`: three numbers.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_slice_layers(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    points: *const f64,
    points_count: usize,
    normal: *const f64,
    settings: *const CraterSliceLayersSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_slice_layers(mesh, points, points_count, normal, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_smooth<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSmoothSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("smooth", "smooth");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SMOOTH_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SMOOTH_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SMOOTH_ITERATIONS) {
            ask.arg("iterations", Arg::Count(own.iterations));
        } else {
            ask.arg("iterations", Arg::Count(10));
        }
        if own.has(CRATER_SMOOTH_KEEP_VOLUME) {
            ask.arg("keep_volume", Arg::Flag(own.keep_volume != 0));
        } else {
            ask.arg("keep_volume", Arg::Flag(true));
        }
        if own.has(CRATER_SMOOTH_STRENGTH) {
            ask.option("strength", own.strength);
        }
        if own.has(CRATER_SMOOTH_BORDERS) {
            ask.option(
                "borders",
                choice(CraterConstraint::NAMES, own.borders, "borders")?,
            );
        }
        if own.has(CRATER_SMOOTH_WEIGHTS) {
            ask.option(
                "weights",
                choice(CraterSmoothWeights::NAMES, own.weights, "weights")?,
            );
        }
        if own.has(CRATER_SMOOTH_BRANCHING) {
            ask.option(
                "branching",
                choice(CraterConstraint::NAMES, own.branching, "branching")?,
            );
        }
        if own.has(CRATER_SMOOTH_CONFLICTING) {
            ask.option(
                "conflicting",
                choice(CraterConstraint::NAMES, own.conflicting, "conflicting")?,
            );
        }
        if own.has(CRATER_SMOOTH_FLAT) {
            ask.option("flat", choice(CraterConstraint::NAMES, own.flat, "flat")?);
        }
        if own.has(CRATER_SMOOTH_MAX_BEND) {
            ask.option("maxBend", own.max_bend);
        }
        if own.has(CRATER_SMOOTH_STOP_BELOW) {
            ask.option("stopBelow", own.stop_below);
        }
        Ok(ask)
    }
}

/// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
/// normals again. Tangents are left out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_smooth(
    mesh: *const CraterMesh,
    settings: *const CraterSmoothSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_smooth(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
/// normals again. Tangents are left out.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_smooth(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSmoothSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_smooth(mesh, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
/// normals again. Tangents are left out.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_smooth(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSmoothSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_smooth(mesh, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

/// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
/// normals again. Tangents are left out.
///
/// This one takes a mesh that is only on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_smooth(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterSmoothSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_smooth(std::ptr::null(), settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                .mesh()?,
        );
        Ok(())
    })
}

/// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
/// normals again. Tangents are left out.
///
/// This one takes a mesh that is only on the GPU. The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_smooth(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterSmoothSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_smooth(std::ptr::null(), settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
                .gpu_mesh()?,
        );
        Ok(())
    })
}

/// Adds a `crater_gpu_smooth` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_smooth<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterSmoothSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_smooth(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_sphere<'a>(radius: f64, segments: u32, rings: u32) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("sphere", "sphere");
        ask.arg("radius", Arg::Number(radius));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("rings", Arg::Count(rings));
        Ok(ask)
    }
}

/// A sphere, with normals and without UVs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_sphere(
    radius: f64,
    segments: u32,
    rings: u32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sphere(radius, segments, rings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// A sphere, with normals and without UVs.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_sphere(
    gpu: *const CraterGpu,
    radius: f64,
    segments: u32,
    rings: u32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sphere(radius, segments, rings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// A sphere, with normals and without UVs.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_sphere(
    gpu: *const CraterGpu,
    radius: f64,
    segments: u32,
    rings: u32,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_sphere(radius, segments, rings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_split<'a>(
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("split", "split");
        ask.maybe_mesh(mesh, "mesh");
        ask.doubles("point", point, 3, 1)?;
        ask.doubles("normal", normal, 3, 1)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SPLIT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SPLIT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SPLIT_CAP) {
            ask.arg("cap", Arg::Flag(own.cap != 0));
        } else {
            ask.arg("cap", Arg::Flag(true));
        }
        if own.has(CRATER_SPLIT_CAP_MATERIAL) {
            ask.arg("cap_material", Arg::Count(own.cap_material));
        } else {
            ask.arg("cap_material", Arg::Count(0));
        }
        if own.has(CRATER_SPLIT_TOLERANCE) {
            ask.option("tolerance", own.tolerance);
        }
        Ok(ask)
    }
}

/// Cuts the mesh in two along a plane.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// The result is an object:
/// - `front`: The part that the normal points to.
/// - `back`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_split(
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_split(mesh, point, normal, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Cuts the mesh in two along a plane.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `front`: The part that the normal points to.
/// - `back`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_split(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_split(mesh, point, normal, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Cuts the mesh in two along a plane.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `front`: The part that the normal points to.
/// - `back`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_split(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_split(mesh, point, normal, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

/// Cuts the mesh in two along a plane.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an object:
/// - `front`: The part that the normal points to.
/// - `back`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_split(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_split(std::ptr::null(), point, normal, settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// Cuts the mesh in two along a plane.
///
/// `point`: three numbers.
///
/// `normal`: three numbers.
///
/// This one takes a mesh that is only on the GPU. The meshes stay on the GPU.
/// The result is an object:
/// - `front`: The part that the normal points to.
/// - `back`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_split(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    point: *const f64,
    normal: *const f64,
    settings: *const CraterSplitSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_split(std::ptr::null(), point, normal, settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

unsafe fn ask_subdivide<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterSubdivideSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("subdivide", "subdivide");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_SUBDIVIDE_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SUBDIVIDE_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SUBDIVIDE_LEVELS) {
            ask.arg("levels", Arg::Count(own.levels));
        } else {
            ask.arg("levels", Arg::Count(1));
        }
        if own.has(CRATER_SUBDIVIDE_SMOOTH) {
            ask.arg("smooth", Arg::Flag(own.smooth != 0));
        } else {
            ask.arg("smooth", Arg::Flag(true));
        }
        if own.has(CRATER_SUBDIVIDE_KEEP_BORDERS) {
            ask.option("keepBorders", own.keep_borders != 0);
        }
        if own.has(CRATER_SUBDIVIDE_IRREGULAR) {
            ask.option(
                "irregular",
                choice(CraterIrregularVertices::NAMES, own.irregular, "irregular")?,
            );
        }
        if own.has(CRATER_SUBDIVIDE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// More triangles, and a rounder shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_subdivide(
    mesh: *const CraterMesh,
    settings: *const CraterSubdivideSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subdivide(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// More triangles, and a rounder shape.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_subdivide(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSubdivideSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subdivide(mesh, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// More triangles, and a rounder shape.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_subdivide(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterSubdivideSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subdivide(mesh, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_subtract<'a>(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterSubtractSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("subtract", "subtract");
        ask.mesh(mesh, "mesh")?;
        ask.meshes(others, count, "others")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_SUBTRACT_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_SUBTRACT_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_SUBTRACT_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_SUBTRACT_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_SUBTRACT_SHEETS) {
            ask.arg(
                "sheets",
                Arg::Text(choice(CraterSheets::NAMES, own.sheets, "sheets")?),
            );
        }
        Ok(ask)
    }
}

/// `mesh` without the volume of the others.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_subtract(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterSubtractSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subtract(mesh, others, count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// `mesh` without the volume of the others.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_subtract(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterSubtractSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subtract(mesh, others, count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// `mesh` without the volume of the others.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_subtract(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterSubtractSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_subtract(mesh, others, count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_thicken<'a>(
    mesh: *const CraterMesh,
    thickness: f64,
    settings: *const CraterThickenSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("thicken", "thicken");
        ask.maybe_mesh(mesh, "mesh");
        ask.arg("thickness", Arg::Number(thickness));
        let own = Settings::read(settings)?;
        if own.has(CRATER_THICKEN_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_THICKEN_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_THICKEN_SIDE) {
            ask.arg(
                "side",
                Arg::Text(choice(CraterThickenSide::NAMES, own.side, "side")?),
            );
        } else {
            ask.arg("side", Arg::Text("both"));
        }
        if own.has(CRATER_THICKEN_WALL_MATERIAL) {
            ask.option("wallMaterial", own.wall_material);
        }
        if own.has(CRATER_THICKEN_WALLS) {
            ask.option("walls", choice(CraterWalls::NAMES, own.walls, "walls")?);
        }
        if own.has(CRATER_THICKEN_CROSSINGS) {
            ask.option(
                "crossings",
                choice(CraterCrossingSearch::NAMES, own.crossings, "crossings")?,
            );
        }
        if own.has(CRATER_THICKEN_STOP_ON_CROSSING) {
            ask.option("stopOnCrossing", own.stop_on_crossing != 0);
        }
        if own.has(CRATER_THICKEN_NORMALS) {
            ask.option(
                "normals",
                choice(CraterOffsetNormals::NAMES, own.normals, "normals")?,
            );
        }
        if own.has(CRATER_THICKEN_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Makes a closed plate out of an open surface. For the other settings see `offset`.
///
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_thicken(
    mesh: *const CraterMesh,
    thickness: f64,
    settings: *const CraterThickenSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_thicken(mesh, thickness, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// Makes a closed plate out of an open surface. For the other settings see `offset`.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_thicken(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    thickness: f64,
    settings: *const CraterThickenSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_thicken(mesh, thickness, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// Makes a closed plate out of an open surface. For the other settings see `offset`.
///
/// The meshes stay on the GPU.
/// The result is an object:
/// - `mesh`
/// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
/// when it is clean.
/// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
/// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
/// 255 only their boxes touch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_thicken(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    thickness: f64,
    settings: *const CraterThickenSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_thicken(mesh, thickness, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, true)?.node()?),
        );
        Ok(())
    })
}

unsafe fn ask_torus<'a>(
    radius: f64,
    tube: f64,
    segments: u32,
    tube_segments: u32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("torus", "shape");
        ask.arg("radius", Arg::Number(radius));
        ask.arg("tube", Arg::Number(tube));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("tube_segments", Arg::Count(tube_segments));
        Ok(ask)
    }
}

/// A ring. `tube` is the radius of the pipe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_torus(
    radius: f64,
    tube: f64,
    segments: u32,
    tube_segments: u32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_torus(radius, tube, segments, tube_segments)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_triangle_neighbors<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterTriangleNeighborsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("triangle_neighbors", "triangle_neighbors");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_TRIANGLE_NEIGHBORS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_TRIANGLE_NEIGHBORS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// The neighbours of every triangle across its first, second and third edge, three numbers each.
/// -1 where there is none or more than one.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_triangle_neighbors(
    mesh: *const CraterMesh,
    settings: *const CraterTriangleNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangle_neighbors(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The neighbours of every triangle across its first, second and third edge, three numbers each.
/// -1 where there is none or more than one.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_triangle_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterTriangleNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangle_neighbors(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The neighbours of every triangle across its first, second and third edge, three numbers each.
/// -1 where there is none or more than one.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_triangle_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterTriangleNeighborsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangle_neighbors(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// The neighbours of every triangle across its first, second and third edge, three numbers each.
/// -1 where there is none or more than one.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_triangle_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterTriangleNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangle_neighbors(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// The neighbours of every triangle across its first, second and third edge, three numbers each.
/// -1 where there is none or more than one.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_triangle_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterTriangleNeighborsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangle_neighbors(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_triangulate<'a>(
    outline: *const f64,
    outline_count: usize,
    settings: *const CraterTriangulateSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("triangulate", "triangulate");
        ask.doubles("outline", outline, outline_count, 2)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_TRIANGULATE_HOLES) {
            ask.doubles("holes", own.holes, own.holes_count, 2)?;
        }
        if own.has(CRATER_TRIANGULATE_HOLE_SIZES) {
            ask.uints("hole_sizes", own.hole_sizes, own.hole_sizes_count)?;
        }
        if own.has(CRATER_TRIANGULATE_MIN_ANGLE) {
            ask.arg("min_angle", Arg::Number(own.min_angle));
        }
        if own.has(CRATER_TRIANGULATE_MAX_AREA) {
            ask.arg("max_area", Arg::Number(own.max_area));
        }
        if own.has(CRATER_TRIANGULATE_LINES) {
            ask.doubles("lines", own.lines, own.lines_count, 2)?;
        }
        if own.has(CRATER_TRIANGULATE_MAX_POINTS) {
            ask.option("maxPoints", own.max_points);
        }
        if own.has(CRATER_TRIANGULATE_STRICT) {
            ask.option("strict", own.strict != 0);
        }
        if own.has(CRATER_TRIANGULATE_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Triangles for a flat outline, two numbers each, with holes.
///
/// `outline`: 2 numbers each.
///
/// The result is an object:
/// - `points`: two numbers each.
/// - `indices`: three numbers each.
/// - `edges`: For each edge of each triangle, from corner to corner, three numbers each: 0
/// inside, 1 on the outline, 2 on the first hole and so on, -1 on the first of the `lines` and
/// so on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_triangulate(
    outline: *const f64,
    outline_count: usize,
    settings: *const CraterTriangulateSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangulate(outline, outline_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_triangulate_points<'a>(
    points: *const f64,
    points_count: usize,
    settings: *const CraterTriangulatePointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("triangulate_points", "triangulate_points");
        ask.doubles("points", points, points_count, 2)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_TRIANGULATE_POINTS_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(CraterEqualPoints::NAMES, own.duplicates, "duplicates")?,
            );
        }
        if own.has(CRATER_TRIANGULATE_POINTS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// Triangles between loose flat points, two numbers each, as few narrow ones as possible
/// (Delaunay). Returns numbers of points, three numbers each. For `duplicates` see
/// `convex_hull`.
///
/// `points`: 2 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_triangulate_points(
    points: *const f64,
    points_count: usize,
    settings: *const CraterTriangulatePointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_triangulate_points(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_tube<'a>(
    path: *const f32,
    path_count: usize,
    radius: f64,
    segments: u32,
    closed: u8,
    caps: i32,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("tube", "shape");
        ask.floats("path", path, path_count, 3)?;
        ask.arg("radius", Arg::Number(radius));
        ask.arg("segments", Arg::Count(segments));
        ask.arg("closed", Arg::Flag(closed != 0));
        ask.arg("caps", Arg::Text(choice(CraterCaps::NAMES, caps, "caps")?));
        Ok(ask)
    }
}

/// A pipe along points, three numbers each.
///
/// `path`: 3 numbers each.
///
/// `caps`: a `CraterCaps`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_tube(
    path: *const f32,
    path_count: usize,
    radius: f64,
    segments: u32,
    closed: u8,
    caps: i32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_tube(path, path_count, radius, segments, closed, caps)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

unsafe fn ask_union<'a>(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterUnionSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("union", "union");
        ask.mesh(mesh, "mesh")?;
        ask.meshes(others, count, "others")?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_UNION_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_UNION_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_UNION_PLACES) {
            ask.places(own.places, own.places_count)?;
        }
        if own.has(CRATER_UNION_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_UNION_SHEETS) {
            ask.arg(
                "sheets",
                Arg::Text(choice(CraterSheets::NAMES, own.sheets, "sheets")?),
            );
        }
        Ok(ask)
    }
}

/// The volume of all meshes together. For the settings see `subtract`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_union(
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterUnionSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_union(mesh, others, count, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// The volume of all meshes together. For the settings see `subtract`.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_union(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterUnionSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_union(mesh, others, count, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// The volume of all meshes together. For the settings see `subtract`.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_union(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    others: *const *const CraterMesh,
    count: usize,
    settings: *const CraterUnionSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_union(mesh, others, count, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_unique_points<'a>(
    points: *const f32,
    points_count: usize,
    settings: *const CraterUniquePointsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("unique_points", "unique_points");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_UNIQUE_POINTS_NORMALS) {
            ask.option_doubles("normals", own.normals, own.normals_count, 3)?;
        }
        if own.has(CRATER_UNIQUE_POINTS_NORMAL_ANGLE) {
            ask.option("normalAngle", own.normal_angle);
        }
        if own.has(CRATER_UNIQUE_POINTS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The cloud without repeated points.
///
/// `points`: 3 numbers each.
///
/// The result is an object:
/// - `points`
/// - `indices`: Where each of the old points went.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_unique_points(
    points: *const f32,
    points_count: usize,
    settings: *const CraterUniquePointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_unique_points(points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The cloud without repeated points.
///
/// `points`: 3 numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `points`
/// - `indices`: Where each of the old points went.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_unique_points(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterUniquePointsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_unique_points(points, points_count, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The cloud without repeated points.
///
/// `points`: 3 numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_unique_points(
    gpu: *const CraterGpu,
    points: *const f32,
    points_count: usize,
    settings: *const CraterUniquePointsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_unique_points(points, points_count, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_vertex_neighbors<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterVertexNeighborsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("vertex_neighbors", "vertex_neighbors");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_VERTEX_NEIGHBORS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_RINGS) {
            ask.arg("rings", Arg::Count(own.rings));
        } else {
            ask.arg("rings", Arg::Count(1));
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_DISTANCE) {
            ask.arg("distance", Arg::Number(own.distance));
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_ONLY) {
            ask.arg("only", Arg::Flag(own.only != 0));
        } else {
            ask.arg("only", Arg::Flag(false));
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_INCLUDE_SELF) {
            ask.option("self", own.include_self != 0);
        }
        if own.has(CRATER_VERTEX_NEIGHBORS_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// The vertices near each vertex.
///
/// The result is an object:
/// - `offsets`
/// - `vertices`
/// - `hops`: How many edges away each of them is. Not there with a `distance`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_vertex_neighbors(
    mesh: *const CraterMesh,
    settings: *const CraterVertexNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_neighbors(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// The vertices near each vertex.
///
/// It runs on the GPU, and the result comes back.
/// The result is an object:
/// - `offsets`
/// - `vertices`
/// - `hops`: How many edges away each of them is. Not there with a `distance`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_vertex_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterVertexNeighborsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_neighbors(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The vertices near each vertex.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_vertex_neighbors(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterVertexNeighborsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_neighbors(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

unsafe fn ask_vertex_normals<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterVertexNormalsSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("vertex_normals", "vertex_normals");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_VERTEX_NORMALS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_VERTEX_NORMALS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_VERTEX_NORMALS_WEIGHTS) {
            ask.option(
                "weights",
                choice(CraterNormalWeights::NAMES, own.weights, "weights")?,
            );
        }
        Ok(ask)
    }
}

/// A smooth normal for every vertex, three numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_vertex_normals(
    mesh: *const CraterMesh,
    settings: *const CraterVertexNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_normals(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

/// A smooth normal for every vertex, three numbers each.
///
/// It runs on the GPU, and the result comes back.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_vertex_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterVertexNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_normals(mesh, settings)?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// A smooth normal for every vertex, three numbers each.
///
/// The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_vertex_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterVertexNormalsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_normals(mesh, settings)?;
        if let Some(kept) = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()? {
            give(out, kept);
        }
        Ok(())
    })
}

/// A smooth normal for every vertex, three numbers each.
///
/// This one takes a mesh that is only on the GPU.
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_vertex_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterVertexNormalsSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_normals(std::ptr::null(), settings)?;
        give(
            out,
            CraterResult::new(
                ask.gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), false)?
                    .node()?,
            ),
        );
        Ok(())
    })
}

/// A smooth normal for every vertex, three numbers each.
///
/// This one takes a mesh that is only on the GPU. The result stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_vertex_normals(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    settings: *const CraterVertexNormalsSettings,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_vertex_normals(std::ptr::null(), settings)?;
        if let Some(kept) = ask
            .gpu(&object(gpu, "gpu")?.0, Some(object(mesh, "mesh")?), true)?
            .kept()?
        {
            give(out, kept);
        }
        Ok(())
    })
}

/// Adds a `crater_gpu_vertex_normals` to a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_vertex_normals<'a>(
    batch: *mut CraterGpuBatch<'a>,
    mesh: *const CraterMesh,
    settings: *const CraterVertexNormalsSettings,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuBatch::add(batch, ask_vertex_normals(mesh, settings)?)?;
        Ok(())
    })
}

unsafe fn ask_volumes<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterVolumesSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("volumes", "volumes");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_VOLUMES_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_VOLUMES_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_VOLUMES_OPEN) {
            ask.option("open", choice(CraterOpenPieces::NAMES, own.open, "open")?);
        }
        if own.has(CRATER_VOLUMES_OUTSIDE) {
            ask.option("outside", own.outside != 0);
        }
        if own.has(CRATER_VOLUMES_KEEP_STACKS) {
            ask.option("keepStacks", own.keep_stacks != 0);
        }
        if own.has(CRATER_VOLUMES_LIMITS) {
            ask.option("limits", own.limits);
        }
        Ok(ask)
    }
}

/// One closed mesh for each space that the surface encloses.
///
/// The result is a list of meshes. Where one is missing it has nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_volumes(
    mesh: *const CraterMesh,
    settings: *const CraterVolumesSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_volumes(mesh, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_weld<'a>(
    mesh: *const CraterMesh,
    settings: *const CraterWeldSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("weld", "weld");
        ask.maybe_mesh(mesh, "mesh");
        let own = Settings::read(settings)?;
        if own.has(CRATER_WELD_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_WELD_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_WELD_DISTANCE) {
            ask.arg("distance", Arg::Number(own.distance));
        } else {
            ask.arg("distance", Arg::Number(0.0));
        }
        if own.has(CRATER_WELD_AVERAGE) {
            ask.option("average", own.average != 0);
        }
        if own.has(CRATER_WELD_DUPLICATES) {
            ask.option(
                "duplicates",
                choice(CraterWeldDuplicates::NAMES, own.duplicates, "duplicates")?,
            );
        }
        if own.has(CRATER_WELD_FLAT_BELOW) {
            ask.option("flatBelow", own.flat_below);
        }
        if own.has(CRATER_WELD_KEEP_UNUSED) {
            ask.option("keepUnused", own.keep_unused != 0);
        }
        Ok(ask)
    }
}

/// Joins equal vertices, and removes flat and double triangles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_weld(
    mesh: *const CraterMesh,
    settings: *const CraterWeldSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_weld(mesh, settings)?;
        give(out, Left::Here(ask.cpu()?).mesh()?);
        Ok(())
    })
}

/// Joins equal vertices, and removes flat and double triangles.
///
/// It runs on the GPU, and the result comes back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_weld(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterWeldSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_weld(mesh, settings)?;
        give(out, ask.gpu(&object(gpu, "gpu")?.0, None, false)?.mesh()?);
        Ok(())
    })
}

/// Joins equal vertices, and removes flat and double triangles.
///
/// The mesh stays on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_weld(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    settings: *const CraterWeldSettings,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_weld(mesh, settings)?;
        give(
            out,
            ask.gpu(&object(gpu, "gpu")?.0, None, true)?.gpu_mesh()?,
        );
        Ok(())
    })
}

unsafe fn ask_winding_numbers<'a>(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterWindingNumbersSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("winding_numbers", "winding_numbers");
        ask.maybe_mesh(mesh, "mesh");
        ask.floats("points", points, points_count, 3)?;
        let own = Settings::read(settings)?;
        if own.has(CRATER_WINDING_NUMBERS_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_WINDING_NUMBERS_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        Ok(ask)
    }
}

/// How often the closed surface goes around each point. 0 outside, 1 inside, 2 where two parts
/// overlap, -1 where the faces point inwards.
///
/// `points`: 3 numbers each.
///
/// The result is an array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_winding_numbers(
    mesh: *const CraterMesh,
    points: *const f32,
    points_count: usize,
    settings: *const CraterWindingNumbersSettings,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let ask = ask_winding_numbers(mesh, points, points_count, settings)?;
        give(out, CraterResult::new(ask.cpu()?));
        Ok(())
    })
}

unsafe fn ask_preview<'a>(
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterPreviewSettings,
) -> Result<Ask<'a>> {
    unsafe {
        let mut ask = Ask::new("preview", "preview");
        ask.mesh(first, "first")?;
        ask.mesh(second, "second")?;
        ask.arg(
            "operation",
            Arg::Text(choice(
                CraterBooleanOperation::NAMES,
                operation,
                "operation",
            )?),
        );
        let own = Settings::read(settings)?;
        if own.has(CRATER_PREVIEW_REJECT) {
            ask.reject(own.reject)?;
        }
        if own.has(CRATER_PREVIEW_CREASE_ANGLE) {
            ask.crease_angle(own.crease_angle)?;
        }
        if own.has(CRATER_PREVIEW_PLACE) {
            ask.first_place(&own.place)?;
        }
        if own.has(CRATER_PREVIEW_ALLOW_OPEN) {
            ask.arg("allow_open", Arg::Flag(own.allow_open != 0));
        } else {
            ask.arg("allow_open", Arg::Flag(false));
        }
        if own.has(CRATER_PREVIEW_SHEETS) {
            ask.arg(
                "sheets",
                Arg::Text(choice(CraterSheets::NAMES, own.sheets, "sheets")?),
            );
        }
        Ok(ask)
    }
}

/// Prepares a Boolean of two meshes that runs again whenever the second one
/// moves. Both stay on the GPU. `operation` is a `CraterBooleanOperation`. Call
/// `crater_gpu_preview_move` for the first result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_new(
    gpu: *const CraterGpu,
    operation: i32,
    first: *const CraterMesh,
    second: *const CraterMesh,
    settings: *const CraterPreviewSettings,
    out: *mut *mut CraterGpuPreview,
) -> CraterStatus {
    call(|| unsafe {
        CraterGpuPreview::start(gpu, ask_preview(operation, first, second, settings)?, out)?;
        Ok(())
    })
}
