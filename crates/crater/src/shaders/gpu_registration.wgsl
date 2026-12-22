// GPU-resident point-to-surface rigid ICP, the `register_points_to_prepared_surface`
// loop with every iteration in one submission. Per iteration:
//   transform_points  source samples by the current rigid transform (queries)
//   (closest-point batch kernels: closest target point and d² per query)
//   gate_keys         distance gate; key = d² bits, or ~0 when rejected
//   select_init/hist/pick  exact radix select of the trimmed count's
//                     (d², sample) key, 8-bit digits, ties by sample index
//   moments_a         retained robust weights: Σw, Σw·p, Σw·(q-p), Σw·d²
//   reduce_a          weighted means, robust RMS before the update
//   moments_b         centered scatter of p and q and the cross-covariance
//   solve             rank and reflection checks, Horn quaternion (Jacobi)
//   residual_c        Σw·|fit(p) - q|² on the fixed pairs
//   finish            RMS after, steps, compose, record, convergence
// Up to `FUSED_MAX_SAMPLES` (host) samples, one `iteration_fused` workgroup
// replaces everything after the closest points, and every dispatch is
// direct (finished runs park their queries instead).
// Converged or failed runs zero the indirect dispatch arguments, so the
// remaining encoded iterations launch no workgroups. f32 throughout, with
// compensated double-f32 sums; the rank, eigengap and reflection tolerances
// have an f32 floor (see `gpu_registration.rs`).
// PLANE (point-to-plane ICP) adds `plane_normals` after the closest points
// and replaces gate, moments_b, solve, residual and the fused kernel with
// their `_plane` versions (see the point-to-plane section at the end).

struct Params {
    count: u32,
    groups: u32,
    trim_mantissa: u32,
    trim_shift: u32,
    maximum_distance: f32,
    kernel: u32,
    kernel_scale: f32,
    minimum_correspondences: u32,
    translation_tolerance: f32,
    rotation_tolerance: f32,
    rms_tolerance: f32,
    degeneracy_tolerance: f32,
    reject_reflections: u32,
    slot_count: u32,
    final_pass: u32,
    // Iteration records per registration (`maximum_iterations`).
    record_stride: u32,
    // SIMILARITY only: scale bounds, the scale step tolerance on
    // |ln(step)|, clamping (1) or rejection (0) outside the bounds, and the
    // positive scale-correlation tolerance.
    minimum_scale: f32,
    maximum_scale: f32,
    scale_tolerance: f32,
    clamp_scale: u32,
    correlation_tolerance: f32,
    // Always 0: the XOR operand of `opaque` (a uniform no compiler can
    // fold; `arrayLength(..) >> 31` is folded by drivers that bound the
    // length).
    zero: u32,
    _pad2: u32,
    _pad3: u32,
    // PLANE only: the normal policy (POLICY_ constants), whether vertex
    // normals were uploaded, the solve version (0: `V1WorldOrigin`, 1:
    // `V2CentredRows`), the Levenberg damping, the trust region, the rank
    // tolerance and 1/u for the CPU's length unit u (a power of two;
    // `point_to_plane_length_unit`; version 1 only).
    normal_policy: u32,
    has_vertex_normals: u32,
    plane_solve: u32,
    damping: f32,
    maximum_rotation_step: f32,
    maximum_translation_step: f32,
    rank_tolerance: f32,
    inverse_length_unit: f32,
}

// v: 0 rotation (xyzw), 1 translation, 2 fit rotation, 3 fit translation,
//    4 mean p (w: total weight), 5 mean q - p (w: Σw·d²).
// u: see the U_ constants. f: see the F_ constants.
struct State {
    v: array<vec4<f32>, 8>,
    u: array<u32, 32>,
    f: array<f32, 16>,
    candidates: atomic<u32>,
    // PLANE: gated samples without a usable target normal.
    missing: atomic<u32>,
}

const U_DONE: u32 = 0u;
const U_ERROR: u32 = 1u;
const U_ERROR_DETAIL: u32 = 2u;
const U_ITERATION: u32 = 3u;
const U_TERMINATION: u32 = 4u;
const U_RETAINED: u32 = 5u;
const U_ZERO_WEIGHT: u32 = 6u;
const U_CANDIDATES: u32 = 7u;
const U_REMAINING: u32 = 8u;
const U_RESOLVED: u32 = 9u;
const U_HI: u32 = 10u;
const U_BIN_COUNT: u32 = 11u;
const U_LO: u32 = 12u;
const U_MODE: u32 = 13u;
const U_REFLECTION_ANY: u32 = 14u;
const U_INDETERMINATE_ANY: u32 = 15u;
// 16..22: selected (hi, lo) keys per mode.
const U_SELECTED: u32 = 16u;
const U_REFLECTION: u32 = 22u;
const U_INDETERMINATE: u32 = 23u;
const U_POSITIVE: u32 = 24u;
const U_SCALE_CLAMPED: u32 = 25u;
const U_SCALE_CLAMP_ANY: u32 = 26u;
const U_MISSING: u32 = 27u;
// The registration's samples: first global sample index and count (host).
const U_BASE: u32 = 28u;
const U_COUNT: u32 = 29u;

const F_RMS_BEFORE: u32 = 0u;
const F_RMS_AFTER: u32 = 1u;
const F_TRANSLATION_STEP: u32 = 2u;
const F_ROTATION_STEP: u32 = 3u;
const F_INITIAL_RMS: u32 = 4u;
const F_FINAL_RMS: u32 = 5u;
const F_MEDIAN: u32 = 6u;
const F_MAXIMUM: u32 = 7u;

const ERROR_NO_USABLE: u32 = 1u;
const ERROR_INSUFFICIENT: u32 = 2u;
const ERROR_DEGENERATE_SOURCE: u32 = 3u;
const ERROR_DEGENERATE_TARGET: u32 = 4u;
const ERROR_DEGENERATE_COVARIANCE: u32 = 5u;
const ERROR_REFLECTED: u32 = 6u;
const ERROR_INDETERMINATE: u32 = 7u;
const ERROR_SOLVE: u32 = 8u;
const ERROR_NONPOSITIVE_SCALE: u32 = 9u;
// Detail: the out-of-bounds composed scale as f32 bits.
const ERROR_SCALE_BOUNDS: u32 = 10u;
const ERROR_MISSING_NORMALS: u32 = 11u;
const ERROR_DEGENERATE_PLANE: u32 = 12u;
const ERROR_TRUST_REGION: u32 = 13u;
const ERROR_UNREPRESENTABLE: u32 = 14u;

const POLICY_REQUIRE_VERTEX: u32 = 0u;
const POLICY_GEOMETRIC: u32 = 1u;

const TERMINATION_STEP: u32 = 1u;
const TERMINATION_ERROR: u32 = 2u;

const REJECTED: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: Params;
// One State per registration of a batch (fused runs); multi-dispatch runs
// have one registration.
@group(0) @binding(1) var<storage, read_write> states: array<State>;
@group(0) @binding(2) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> projections: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> keys: array<u32>;
@group(0) @binding(6) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(7) var<storage, read_write> partials: array<f32>;
@group(0) @binding(8) var<storage, read_write> records: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> arguments: array<u32>;
// PLANE: per sample (target normal, signed plane distance); a zero normal
// marks a sample without a usable normal.
@group(0) @binding(10) var<storage, read_write> plane: array<vec4<f32>>;
// PLANE `plane_normals` only: the BVH-ordered closest triangle per sample,
// the prepared query's live positions and ordered triangles (w: source
// index), and the vertex normals (w: 1 usable, 0 missing; a one-entry dummy
// without them).
@group(0) @binding(11) var<storage, read> closest_triangles: array<u32>;
@group(0) @binding(12) var<storage, read> mesh_positions: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read> mesh_triangles: array<vec4<u32>>;
@group(0) @binding(14) var<storage, read> normal_data: array<vec4<f32>>;

override PASS: u32 = 0u;
// 1: point-to-plane ICP (`register_points_point_to_plane_prepared`): keys are
// |signed plane distance|, the update solves the 6x6 normal equations.
override PLANE: u32 = 0u;
// 1: proper similarity ICP (`register_points_similarity_to_prepared_surface`):
// the transform carries a uniform scale, v[6] = (scale, fit scale,
// unconstrained fit scale, 0).
override SIMILARITY: u32 = 0u;
override MODE: u32 = 0u;

fn linear_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

// The current registration of a batch and its global sample range
// [reg_base, reg_end). Sample indices are global everywhere, including the
// tie-breaking index of the trimmed selection: within one registration they
// are the local indices plus a constant, which orders them the same way.
var<private> reg: u32;
var<private> reg_base: u32;
var<private> reg_end: u32;

fn enter(registration: u32) {
    reg = registration;
    reg_base = states[registration].u[U_BASE];
    reg_end = reg_base + states[registration].u[U_COUNT];
}

// The current scale (1 for rigid runs).
fn current_scale() -> f32 {
    return select(1.0, states[reg].v[6].x, SIMILARITY != 0u);
}

fn rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, p);
    return p + q.w * t + cross(q.xyz, t);
}

// R·p - p for a unit quaternion, without cancellation for small rotations.
fn rotate_delta(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, p);
    return q.w * t + cross(q.xyz, t);
}

fn quaternion_multiply(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn robust_weight(distance: f32) -> f32 {
    let scale = params.kernel_scale;
    switch params.kernel {
        case 1u: {
            return select(1.0, scale / distance, distance > scale);
        }
        case 2u: {
            let ratio = distance / scale;
            return 1.0 / fma(ratio, ratio, 1.0);
        }
        case 3u: {
            if distance < scale {
                let ratio = distance / scale;
                let residual = 1.0 - ratio * ratio;
                return residual * residual;
            }
            return 0.0;
        }
        default: {
            return 1.0;
        }
    }
}

fn is_retained(key: u32, index: u32) -> bool {
    let hi = states[reg].u[U_SELECTED];
    let lo = states[reg].u[U_SELECTED + 1u];
    return key != REJECTED && (key < hi || (key == hi && index <= lo));
}

fn fail(code: u32, detail: u32) {
    if states[reg].u[U_ERROR] == 0u {
        states[reg].u[U_ERROR] = code;
        states[reg].u[U_ERROR_DETAIL] = detail;
    }
    states[reg].u[U_DONE] = 1u;
}

// Kernels that write the indirect arguments are launched directly (an
// indirect buffer cannot also be bound as storage) and return here instead.
fn halted() -> bool {
    return states[reg].u[U_ERROR] != 0u || (params.final_pass == 0u && states[reg].u[U_DONE] != 0u);
}

// The remaining iterations launch nothing once the run is done.
fn stop_dispatches() {
    for (var slot = 0u; slot < params.slot_count; slot += 1u) {
        arguments[slot * 3u] = 0u;
    }
}

// ---------------------------------------------------------------- sums

var<workgroup> scratch_hi: array<f32, 256>;
var<workgroup> scratch_lo: array<f32, 256>;

// An integer XOR with a zero the compiler cannot fold (`params.zero`). At
// least one driver treats float addition as
// associative and rewrites `(a + b) - a` as `b`, which makes the textbook
// TwoSum error term exactly zero; opaque intermediates keep it IEEE.
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    return vec2<f32>(s, opaque(opaque(a - opaque(s - v)) + opaque(b - v)));
}

fn add_compensated(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let lo = opaque(opaque(s.y + a.y) + b.y);
    return two_sum(s.x, lo);
}

// Workgroup sum of one f32 per thread (uniform control flow).
fn workgroup_sum(value: f32, local: u32) -> f32 {
    workgroupBarrier();
    scratch_hi[local] = value;
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if local < stride {
            scratch_hi[local] += scratch_hi[local + stride];
        }
    }
    workgroupBarrier();
    return scratch_hi[0];
}

var<workgroup> wide: array<vec4<f32>, 256>;

// Workgroup sum of four values per thread (uniform control flow).
fn workgroup_sum4(value: vec4<f32>, local: u32) -> vec4<f32> {
    workgroupBarrier();
    wide[local] = value;
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if local < stride {
            wide[local] += wide[local + stride];
        }
    }
    workgroupBarrier();
    return wide[0];
}

// Sums eight per-thread values as two vec4 trees. The previous eight-way
// scheme over a 2048-entry workgroup array took FXC (D3D12, browsers on
// Windows) 4-6 times longer to compile (about 2 minutes per fused kernel).
fn workgroup_sum8(values: array<f32, 8>, local: u32) -> array<f32, 8> {
    var own = values;
    let low = workgroup_sum4(vec4<f32>(own[0], own[1], own[2], own[3]), local);
    let high = workgroup_sum4(vec4<f32>(own[4], own[5], own[6], own[7]), local);
    return array<f32, 8>(low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w);
}

// Workgroup sums of the moment columns: `a` (9) or `b` (21) per thread.
fn workgroup_sum_a(a: array<f32, 9>, local: u32) -> array<f32, 9> {
    var own = a;
    let low = workgroup_sum8(array<f32, 8>(own[0], own[1], own[2], own[3], own[4], own[5],
                                           own[6], own[7]), local);
    let last = workgroup_sum(own[8], local);
    return array<f32, 9>(low[0], low[1], low[2], low[3], low[4], low[5], low[6], low[7], last);
}

fn workgroup_sum_b(b: array<f32, 21>, local: u32) -> array<f32, 21> {
    var own = b;
    let x = workgroup_sum8(array<f32, 8>(own[0], own[1], own[2], own[3], own[4], own[5],
                                         own[6], own[7]), local);
    let y = workgroup_sum8(array<f32, 8>(own[8], own[9], own[10], own[11], own[12], own[13],
                                         own[14], own[15]), local);
    let z = workgroup_sum8(array<f32, 8>(own[16], own[17], own[18], own[19], own[20], 0.0,
                                         0.0, 0.0), local);
    return array<f32, 21>(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], y[0], y[1], y[2],
                          y[3], y[4], y[5], y[6], y[7], z[0], z[1], z[2], z[3], z[4]);
}

// Compensated sum of one partial column over every workgroup's partials.
fn reduce_column(column: u32, stride: u32, local: u32) -> f32 {
    var sum = vec2<f32>(0.0);
    for (var group = local; group < params.groups; group += 256u) {
        sum = add_compensated(sum, vec2<f32>(partials[group * stride + column], 0.0));
    }
    workgroupBarrier();
    scratch_hi[local] = sum.x;
    scratch_lo[local] = sum.y;
    for (var step = 128u; step > 0u; step >>= 1u) {
        workgroupBarrier();
        if local < step {
            let merged = add_compensated(
                vec2<f32>(scratch_hi[local], scratch_lo[local]),
                vec2<f32>(scratch_hi[local + step], scratch_lo[local + step]),
            );
            scratch_hi[local] = merged.x;
            scratch_lo[local] = merged.y;
        }
    }
    workgroupBarrier();
    let total = scratch_hi[0] + scratch_lo[0];
    workgroupBarrier();
    return total;
}

// Differences of large coordinates through an XOR with a zero no compiler
// can fold (`params.zero`). FXC (D3D12, browsers on Windows)
// compiles without IEEE strictness and may otherwise rewrite, e.g.,
// dot(q - p, n) as dot(q, n) - dot(p, n), which cancels catastrophically
// far from the origin.
fn exact_difference(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(a - b) ^ vec3<u32>(params.zero));
}

// ------------------------------------------------------------- eigen

// Generated by an unrolled cyclic Jacobi generator: named entries only,
// because dynamic indexing of private arrays miscompiled on a driver.
struct Eigen4 {
    values: vec4<f32>,
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
}

fn eigenvalues3(m00: f32, m01: f32, m02: f32, m11: f32, m12: f32, m22: f32) -> vec3<f32> {
    var a00 = m00;
    var a01 = m01;
    var a02 = m02;
    var a11 = m11;
    var a12 = m12;
    var a22 = m22;
    for (var sweep = 0u; sweep < 10u; sweep += 1u) {
        if a01 != 0.0 {
            let theta = (a11 - a00) / (2.0 * a01);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a01;
            a11 += t * a01;
            a01 = 0.0;
            let r2p = a02;
            let r2q = a12;
            a02 = c * r2p - s * r2q;
            a12 = s * r2p + c * r2q;
        }
        if a02 != 0.0 {
            let theta = (a22 - a00) / (2.0 * a02);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a02;
            a22 += t * a02;
            a02 = 0.0;
            let r1p = a01;
            let r1q = a12;
            a01 = c * r1p - s * r1q;
            a12 = s * r1p + c * r1q;
        }
        if a12 != 0.0 {
            let theta = (a22 - a11) / (2.0 * a12);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a11 -= t * a12;
            a22 += t * a12;
            a12 = 0.0;
            let r0p = a01;
            let r0q = a02;
            a01 = c * r0p - s * r0q;
            a02 = s * r0p + c * r0q;
        }
    }
    return vec3<f32>(a00, a11, a22);
}

fn eigen4(m00: f32, m01: f32, m02: f32, m03: f32, m11: f32, m12: f32, m13: f32, m22: f32, m23: f32, m33: f32) -> Eigen4 {
    var a00 = m00;
    var a01 = m01;
    var a02 = m02;
    var a03 = m03;
    var a11 = m11;
    var a12 = m12;
    var a13 = m13;
    var a22 = m22;
    var a23 = m23;
    var a33 = m33;
    var v0 = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    var v1 = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    var v2 = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    var v3 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    for (var sweep = 0u; sweep < 10u; sweep += 1u) {
        if a01 != 0.0 {
            let theta = (a11 - a00) / (2.0 * a01);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a01;
            a11 += t * a01;
            a01 = 0.0;
            let r2p = a02;
            let r2q = a12;
            a02 = c * r2p - s * r2q;
            a12 = s * r2p + c * r2q;
            let r3p = a03;
            let r3q = a13;
            a03 = c * r3p - s * r3q;
            a13 = s * r3p + c * r3q;
            let wp = v0;
            let wq = v1;
            v0 = c * wp - s * wq;
            v1 = s * wp + c * wq;
        }
        if a02 != 0.0 {
            let theta = (a22 - a00) / (2.0 * a02);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a02;
            a22 += t * a02;
            a02 = 0.0;
            let r1p = a01;
            let r1q = a12;
            a01 = c * r1p - s * r1q;
            a12 = s * r1p + c * r1q;
            let r3p = a03;
            let r3q = a23;
            a03 = c * r3p - s * r3q;
            a23 = s * r3p + c * r3q;
            let wp = v0;
            let wq = v2;
            v0 = c * wp - s * wq;
            v2 = s * wp + c * wq;
        }
        if a03 != 0.0 {
            let theta = (a33 - a00) / (2.0 * a03);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a03;
            a33 += t * a03;
            a03 = 0.0;
            let r1p = a01;
            let r1q = a13;
            a01 = c * r1p - s * r1q;
            a13 = s * r1p + c * r1q;
            let r2p = a02;
            let r2q = a23;
            a02 = c * r2p - s * r2q;
            a23 = s * r2p + c * r2q;
            let wp = v0;
            let wq = v3;
            v0 = c * wp - s * wq;
            v3 = s * wp + c * wq;
        }
        if a12 != 0.0 {
            let theta = (a22 - a11) / (2.0 * a12);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a11 -= t * a12;
            a22 += t * a12;
            a12 = 0.0;
            let r0p = a01;
            let r0q = a02;
            a01 = c * r0p - s * r0q;
            a02 = s * r0p + c * r0q;
            let r3p = a13;
            let r3q = a23;
            a13 = c * r3p - s * r3q;
            a23 = s * r3p + c * r3q;
            let wp = v1;
            let wq = v2;
            v1 = c * wp - s * wq;
            v2 = s * wp + c * wq;
        }
        if a13 != 0.0 {
            let theta = (a33 - a11) / (2.0 * a13);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a11 -= t * a13;
            a33 += t * a13;
            a13 = 0.0;
            let r0p = a01;
            let r0q = a03;
            a01 = c * r0p - s * r0q;
            a03 = s * r0p + c * r0q;
            let r2p = a12;
            let r2q = a23;
            a12 = c * r2p - s * r2q;
            a23 = s * r2p + c * r2q;
            let wp = v1;
            let wq = v3;
            v1 = c * wp - s * wq;
            v3 = s * wp + c * wq;
        }
        if a23 != 0.0 {
            let theta = (a33 - a22) / (2.0 * a23);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a22 -= t * a23;
            a33 += t * a23;
            a23 = 0.0;
            let r0p = a02;
            let r0q = a03;
            a02 = c * r0p - s * r0q;
            a03 = s * r0p + c * r0q;
            let r1p = a12;
            let r1q = a13;
            a12 = c * r1p - s * r1q;
            a13 = s * r1p + c * r1q;
            let wp = v2;
            let wq = v3;
            v2 = c * wp - s * wq;
            v3 = s * wp + c * wq;
        }
    }
    return Eigen4(vec4<f32>(a00, a11, a22, a33), v0, v1, v2, v3);
}

// ------------------------------------------------------- shared logic

var<workgroup> uniform_flag: u32;

// `value` as seen by thread 0, uniformly, so barriers may follow (call in
// uniform control flow). Storage writes of other threads become visible.
fn uniform_flag_of(local: u32, value: bool) -> bool {
    storageBarrier();
    if local == 0u {
        uniform_flag = select(0u, 1u, value);
    }
    return workgroupUniformLoad(&uniform_flag) != 0u;
}

var<workgroup> bin_sums: array<u32, 256>;

fn workgroup_inclusive_scan(value: u32, local: u32) -> u32 {
    workgroupBarrier();
    bin_sums[local] = value;
    for (var stride = 1u; stride < 256u; stride <<= 1u) {
        workgroupBarrier();
        var sum = bin_sums[local];
        if local >= stride {
            sum += bin_sums[local - stride];
        }
        workgroupBarrier();
        bin_sums[local] = sum;
    }
    workgroupBarrier();
    return bin_sums[local];
}

fn workgroup_sum_u32(value: u32, local: u32) -> u32 {
    let _inclusive = workgroup_inclusive_scan(value, local);
    return workgroupUniformLoad(&bin_sums[255]);
}

// 32 x 32 -> 64-bit product as (lo, hi).
fn multiply_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let middle = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (middle << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (middle >> 16u);
    return vec2<u32>(lo, hi);
}

// ceil(candidates * trim) exactly, trim = mantissa * 2^-shift (shift >= 23).
fn trimmed_count(candidates: u32) -> u32 {
    let product = multiply_wide(candidates, params.trim_mantissa);
    let shift = params.trim_shift;
    if shift >= 64u {
        return select(0u, 1u, product.x != 0u || product.y != 0u);
    }
    var quotient: u32;
    var remainder: bool;
    if shift >= 32u {
        let s = shift - 32u;
        quotient = product.y >> s;
        remainder = product.x != 0u || (product.y & ((1u << s) - 1u)) != 0u;
    } else {
        quotient = (product.x >> shift) | (product.y << (32u - shift));
        remainder = (product.x & ((1u << shift) - 1u)) != 0u;
    }
    return min(quotient + select(0u, 1u, remainder), candidates);
}

// Thread 0: starts selection `mode` (0 the trimmed count with the CPU's
// error checks, 1 and 2 the lower and upper median ranks); false on failure.
fn begin_selection(mode: u32) -> bool {
    var rank: u32;
    if mode == 0u {
        let candidates = states[reg].u[U_CANDIDATES];
        if candidates == 0u && (PLANE == 0u || states[reg].u[U_MISSING] != 0u) {
            // Point-to-plane without candidates and without missing normals
            // reports the trimmed count (0) below, as the CPU does.
            fail(select(ERROR_NO_USABLE, ERROR_MISSING_NORMALS, PLANE != 0u),
                 states[reg].u[U_ITERATION]);
            stop_dispatches();
            return false;
        }
        let retained = trimmed_count(candidates);
        if retained < params.minimum_correspondences {
            fail(ERROR_INSUFFICIENT, retained);
            stop_dispatches();
            return false;
        }
        states[reg].u[U_RETAINED] = retained;
        rank = retained;
    } else if mode == 1u {
        rank = (states[reg].u[U_RETAINED] + 1u) / 2u;
    } else {
        rank = states[reg].u[U_RETAINED] / 2u + 1u;
    }
    states[reg].u[U_REMAINING] = rank;
    states[reg].u[U_MODE] = mode;
    states[reg].u[U_HI] = 0u;
    states[reg].u[U_LO] = 0u;
    states[reg].u[U_RESOLVED] = 0u;
    return true;
}

// Byte `digit_pass` (0 = most significant) of the 64-bit key (d² bits, index).
fn key_digit(digit_pass: u32, key: u32, index: u32) -> u32 {
    let shift = 24u - 8u * (digit_pass & 3u);
    return (select(index, key, digit_pass < 4u) >> shift) & 0xffu;
}

// Mask of the leading `bytes` (0..4) bytes; shifts stay below 32 because
// override expressions are evaluated in every branch.
fn leading_mask(bytes: u32) -> u32 {
    let partial = ~(0xffffffffu >> (8u * clamp(bytes, 1u, 3u)));
    return select(select(partial, 0xffffffffu, bytes >= 4u), 0u, bytes == 0u);
}

fn matches_prefix(digit_pass: u32, key: u32, index: u32) -> bool {
    let hi_mask = leading_mask(min(digit_pass, 4u));
    let lo_mask = leading_mask(max(digit_pass, 4u) - 4u);
    return ((key ^ states[reg].u[U_HI]) & hi_mask) == 0u && ((index ^ states[reg].u[U_LO]) & lo_mask) == 0u;
}

// The thread whose bin holds rank `remaining` (read before any thread can
// write it) narrows the prefix and rank, and stores a finished selection.
fn pick_bin(digit_pass: u32, bin: u32, count: u32, inclusive: u32, remaining: u32) {
    let exclusive = inclusive - count;
    if exclusive < remaining && remaining <= inclusive {
        let rank = remaining - exclusive;
        states[reg].u[U_REMAINING] = rank;
        let shift = 24u - 8u * (digit_pass & 3u);
        if digit_pass < 4u {
            states[reg].u[U_HI] = (states[reg].u[U_HI] & ~(0xffu << shift)) | (bin << shift);
        } else {
            states[reg].u[U_LO] = (states[reg].u[U_LO] & ~(0xffu << shift)) | (bin << shift);
        }
        var resolved = digit_pass == 7u;
        if digit_pass == 3u && rank == count {
            // Every key tied at this d² is retained: no index bytes needed.
            states[reg].u[U_LO] = 0xffffffffu;
            states[reg].u[U_RESOLVED] = 1u;
            resolved = true;
        }
        if resolved {
            let slot = U_SELECTED + 2u * states[reg].u[U_MODE];
            states[reg].u[slot] = states[reg].u[U_HI];
            states[reg].u[slot + 1u] = states[reg].u[U_LO];
        }
    }
}

fn accumulate_a(sums: ptr<function, array<f32, 9>>, i: u32, key: u32) {
    // The key is d² (point-to-surface) or |signed plane distance| (PLANE).
    let value = bitcast<f32>(key);
    let distance_squared = select(value, value * value, PLANE != 0u);
    let w = robust_weight(select(sqrt(value), value, PLANE != 0u));
    let p = queries[i].xyz;
    let d = exact_difference(projections[i].xyz, p);
    (*sums)[0] += w;
    (*sums)[1] += w * p.x;
    (*sums)[2] += w * p.y;
    (*sums)[3] += w * p.z;
    (*sums)[4] += w * d.x;
    (*sums)[5] += w * d.y;
    (*sums)[6] += w * d.z;
    (*sums)[7] += w * distance_squared;
    (*sums)[8] += select(0.0, 1.0, w == 0.0);
}

// Thread 0: weighted means and the RMS before the update; false on failure.
fn conclude_a(sums: array<f32, 9>) -> bool {
    let weight = sums[0];
    let zero = u32(sums[8]);
    let positive = states[reg].u[U_RETAINED] - zero;
    states[reg].u[U_ZERO_WEIGHT] = zero;
    states[reg].u[U_POSITIVE] = positive;
    if positive < params.minimum_correspondences || !(weight > 0.0) {
        fail(ERROR_INSUFFICIENT, positive);
        stop_dispatches();
        return false;
    }
    states[reg].v[4] = vec4<f32>(vec3<f32>(sums[1], sums[2], sums[3]) / weight, weight);
    states[reg].v[5] = vec4<f32>(vec3<f32>(sums[4], sums[5], sums[6]) / weight, sums[7]);
    let rms = sqrt(max(sums[7] / weight, 0.0));
    states[reg].f[F_RMS_BEFORE] = rms;
    if params.final_pass == 0u && states[reg].u[U_ITERATION] == 0u {
        states[reg].f[F_INITIAL_RMS] = rms;
    }
    return true;
}

fn accumulate_b(sums: ptr<function, array<f32, 21>>, i: u32, key: u32, mean_p: vec3<f32>,
                mean_d: vec3<f32>) {
    let w = robust_weight(sqrt(bitcast<f32>(key)));
    let p = queries[i].xyz;
    let a = exact_difference(p, mean_p);
    // q - mean q = (q - p) - mean(q - p) + (p - mean p).
    let b = exact_difference(projections[i].xyz, p) - mean_d + a;
    (*sums)[0] += w * a.x * a.x;
    (*sums)[1] += w * a.x * a.y;
    (*sums)[2] += w * a.x * a.z;
    (*sums)[3] += w * a.y * a.y;
    (*sums)[4] += w * a.y * a.z;
    (*sums)[5] += w * a.z * a.z;
    (*sums)[6] += w * b.x * b.x;
    (*sums)[7] += w * b.x * b.y;
    (*sums)[8] += w * b.x * b.z;
    (*sums)[9] += w * b.y * b.y;
    (*sums)[10] += w * b.y * b.z;
    (*sums)[11] += w * b.z * b.z;
    // Row r of the cross-covariance: w * a[r] * b.
    let c0 = (w * a.x) * b;
    let c1 = (w * a.y) * b;
    let c2 = (w * a.z) * b;
    (*sums)[12] += c0.x;
    (*sums)[13] += c0.y;
    (*sums)[14] += c0.z;
    (*sums)[15] += c1.x;
    (*sums)[16] += c1.y;
    (*sums)[17] += c1.z;
    (*sums)[18] += c2.x;
    (*sums)[19] += c2.y;
    (*sums)[20] += c2.z;
}

// Descending eigenvalues.
fn sorted_descending(e: vec3<f32>) -> vec3<f32> {
    let high = max(max(e.x, e.y), e.z);
    let low = min(min(e.x, e.y), e.z);
    return vec3<f32>(high, e.x + e.y + e.z - high - low, low);
}

// Rank two: e0 > 0 and e1 > e0 * tolerance.
fn symmetric_rank_two(m00: f32, m01: f32, m02: f32, m11: f32, m12: f32, m22: f32) -> bool {
    let e = sorted_descending(eigenvalues3(m00, m01, m02, m11, m12, m22));
    return e.x > 0.0 && e.y > e.x * params.degeneracy_tolerance;
}

// Thread 0: the rigid fit from the centered moments; false on failure.
fn solve_moments(s: array<f32, 21>) -> bool {
    if !symmetric_rank_two(s[0], s[1], s[2], s[3], s[4], s[5]) {
        fail(ERROR_DEGENERATE_SOURCE, 0u);
        stop_dispatches();
        return false;
    }
    if !symmetric_rank_two(s[6], s[7], s[8], s[9], s[10], s[11]) {
        fail(ERROR_DEGENERATE_TARGET, 0u);
        stop_dispatches();
        return false;
    }
    // covariance[row][column] = Σ w a[row] b[column].
    let r0 = vec3<f32>(s[12], s[13], s[14]);
    let r1 = vec3<f32>(s[15], s[16], s[17]);
    let r2 = vec3<f32>(s[18], s[19], s[20]);
    let scale = max(max(max(abs(r0.x), abs(r0.y)), max(abs(r0.z), abs(r1.x))),
                    max(max(max(abs(r1.y), abs(r1.z)), max(abs(r2.x), abs(r2.y))), abs(r2.z)));
    if !(scale > 0.0) {
        fail(ERROR_DEGENERATE_COVARIANCE, 0u);
        stop_dispatches();
        return false;
    }
    let n0 = r0 / scale;
    let n1 = r1 / scale;
    let n2 = r2 / scale;
    // Gram matrix of the normalized covariance (rows dotted).
    let gram = sorted_descending(eigenvalues3(dot(n0, n0), dot(n0, n1), dot(n0, n2),
                                              dot(n1, n1), dot(n1, n2), dot(n2, n2)));
    let tolerance = params.degeneracy_tolerance;
    if !(gram.x > 0.0 && gram.y > gram.x * tolerance) {
        fail(ERROR_DEGENERATE_COVARIANCE, 0u);
        stop_dispatches();
        return false;
    }
    let determinant = dot(n0, cross(n1, n2));
    let negative = determinant < -256.0 * 1.1920929e-7;
    let full_rank = gram.z > gram.x * tolerance;
    let reflection = negative && full_rank;
    let indeterminate = negative && !full_rank;
    states[reg].u[U_REFLECTION] = select(0u, 1u, reflection);
    states[reg].u[U_INDETERMINATE] = select(0u, 1u, indeterminate);
    if params.reject_reflections != 0u && (reflection || indeterminate) {
        fail(select(ERROR_INDETERMINATE, ERROR_REFLECTED, reflection), 0u);
        stop_dispatches();
        return false;
    }
    // Horn's symmetric 4x4 matrix of the normalized covariance.
    let eigen = eigen4(
        n0.x + n1.y + n2.z, n1.z - n2.y, n2.x - n0.z, n0.y - n1.x,
        n0.x - n1.y - n2.z, n0.y + n1.x, n2.x + n0.z,
        -n0.x + n1.y - n2.z, n1.z + n2.y,
        -n0.x - n1.y + n2.z,
    );
    let e = eigen.values;
    var best = eigen.v0;
    var best_index = 0u;
    var largest = e.x;
    if e.y > largest {
        largest = e.y;
        best = eigen.v1;
        best_index = 1u;
    }
    if e.z > largest {
        largest = e.z;
        best = eigen.v2;
        best_index = 2u;
    }
    if e.w > largest {
        largest = e.w;
        best = eigen.v3;
        best_index = 3u;
    }
    let lowest = -3.402823466e+38;
    let runner_up = max(
        max(select(e.x, lowest, best_index == 0u), select(e.y, lowest, best_index == 1u)),
        max(select(e.z, lowest, best_index == 2u), select(e.w, lowest, best_index == 3u)),
    );
    let eigen_scale = max(max(abs(e.x), abs(e.y)), max(abs(e.z), abs(e.w)));
    if largest - runner_up <= eigen_scale * tolerance {
        fail(ERROR_DEGENERATE_COVARIANCE, 0u);
        stop_dispatches();
        return false;
    }
    let length = sqrt(dot(best, best));
    if !(length > 0.0) {
        fail(ERROR_SOLVE, 0u);
        stop_dispatches();
        return false;
    }
    // (w, x, y, z) components; canonical non-negative scalar part.
    var components = best / length;
    if components.x < 0.0 {
        components = -components;
    }
    let rotation = normalize(vec4<f32>(components.y, components.z, components.w, components.x));
    var fit_scale = 1.0;
    if SIMILARITY != 0u {
        // numerator = sum w (R a) . b = tr(R C); scatters are the traces.
        let rx = rotate(rotation, vec3<f32>(1.0, 0.0, 0.0));
        let ry = rotate(rotation, vec3<f32>(0.0, 1.0, 0.0));
        let rz = rotate(rotation, vec3<f32>(0.0, 0.0, 1.0));
        // (R a) . b = sum_j a_j (R e_j) . b over the covariance rows.
        let numerator = dot(rx, r0) + dot(ry, r1) + dot(rz, r2);
        let source_scatter = s[0] + s[3] + s[5];
        let target_scatter = s[6] + s[9] + s[11];
        let correlation = sqrt(source_scatter * target_scatter);
        if !(numerator > params.correlation_tolerance * correlation) {
            fail(ERROR_NONPOSITIVE_SCALE, 0u);
            stop_dispatches();
            return false;
        }
        let unconstrained = numerator / source_scatter;
        let current = states[reg].v[6].x;
        let minimum_step = params.minimum_scale / current;
        let maximum_step = params.maximum_scale / current;
        let outside = unconstrained < minimum_step || unconstrained > maximum_step;
        if outside && params.clamp_scale == 0u {
            fail(ERROR_SCALE_BOUNDS, bitcast<u32>(unconstrained * current));
            stop_dispatches();
            return false;
        }
        fit_scale = clamp(unconstrained, minimum_step, maximum_step);
        states[reg].v[6] = vec4<f32>(current, fit_scale, unconstrained, 0.0);
        states[reg].u[U_SCALE_CLAMPED] = select(0u, 1u, outside);
    }
    // t = mean q - s R mean p = mean(q - p) - (s (R mean p - mean p) + (s - 1) mean p).
    let mean_p = states[reg].v[4].xyz;
    let translation = states[reg].v[5].xyz
        - (fit_scale * rotate_delta(rotation, mean_p) + (fit_scale - 1.0) * mean_p);
    states[reg].v[2] = rotation;
    states[reg].v[3] = vec4<f32>(translation, 0.0);
    return true;
}

fn residual_term(i: u32, key: u32, rotation: vec4<f32>, translation: vec3<f32>) -> f32 {
    let w = robust_weight(sqrt(bitcast<f32>(key)));
    let p = queries[i].xyz;
    // fit(p) - q = s (R p - p) + (s - 1) p + t - (q - p).
    let s = select(1.0, states[reg].v[6].y, SIMILARITY != 0u);
    let r = s * rotate_delta(rotation, p) + (s - 1.0) * p + translation
        - exact_difference(projections[i].xyz, p);
    return w * dot(r, r);
}

// Thread 0: RMS after, steps, the composed transform, the iteration record
// and the convergence test.
// atan2 from plain f32 arithmetic, within a few ulps on every backend. FXC
// (DXBC has no atan instruction) and WARP expand the built-in atan2 to an
// approximation off by about 1e-4, and the rotation step it measures
// decides convergence. Octant reduction to t = min / max in [0, 1], then
// for t > tan(pi/8) the identity atan(t) = pi/4 + atan((t - 1) / (t + 1))
// leaves |u| <= tan(pi/8), where ten terms of the alternating series
// atan(u) = u - u^3/3 + ... are below 1e-9 relative.
fn precise_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let largest = max(ax, ay);
    if largest == 0.0 {
        return 0.0;
    }
    let t = min(ax, ay) / largest;
    var u = t;
    var base = 0.0;
    if t > 0.41421356 {
        u = (t - 1.0) / (t + 1.0);
        base = 0.78539816339745;
    }
    let u2 = u * u;
    var s = -1.0 / 19.0;
    s = 1.0 / 17.0 + u2 * s;
    s = -1.0 / 15.0 + u2 * s;
    s = 1.0 / 13.0 + u2 * s;
    s = -1.0 / 11.0 + u2 * s;
    s = 1.0 / 9.0 + u2 * s;
    s = -1.0 / 7.0 + u2 * s;
    s = 1.0 / 5.0 + u2 * s;
    s = -1.0 / 3.0 + u2 * s;
    s = 1.0 + u2 * s;
    var angle = base + u * s;
    if ay > ax {
        angle = 1.57079632679490 - angle;
    }
    if x < 0.0 {
        angle = 3.14159265358979 - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }
    return angle;
}

// |ln s| for the similarity scale step (compared with the scale tolerance):
// near 1, where that comparison is decided, ln s = 2 atanh(t) with
// t = (s - 1) / (s + 1) (s - 1 exact by Sterbenz on [0.5, 2]) and the odd
// series to t^25, below 1e-12 relative for |t| <= 1/3; the built-in `log`
// (an FXC/DXBC approximation) carries an absolute error that is large
// against a small step.
fn precise_log_step(s: f32) -> f32 {
    if !(s >= 0.5 && s <= 2.0) {
        return abs(log(s));
    }
    let t = (s - 1.0) / (s + 1.0);
    let t2 = t * t;
    var series = 1.0 / 25.0;
    series = 1.0 / 23.0 + t2 * series;
    series = 1.0 / 21.0 + t2 * series;
    series = 1.0 / 19.0 + t2 * series;
    series = 1.0 / 17.0 + t2 * series;
    series = 1.0 / 15.0 + t2 * series;
    series = 1.0 / 13.0 + t2 * series;
    series = 1.0 / 11.0 + t2 * series;
    series = 1.0 / 9.0 + t2 * series;
    series = 1.0 / 7.0 + t2 * series;
    series = 1.0 / 5.0 + t2 * series;
    series = 1.0 / 3.0 + t2 * series;
    series = 1.0 + t2 * series;
    return abs(2.0 * t * series);
}

// (sin h, cos h) for |h| <= pi/2 by Taylor series to h^17 / h^18 (below
// 1e-12 there); FXC's sincos is an approximation. Larger |h| (beyond any
// trust region) keeps the built-ins.
fn precise_sin_cos(h: f32) -> vec2<f32> {
    if !(abs(h) <= 1.5707964) {
        return vec2<f32>(sin(h), cos(h));
    }
    let h2 = h * h;
    var sine = -1.0 / 355687428096000.0;
    sine = 1.0 / 1307674368000.0 + h2 * sine;
    sine = -1.0 / 6227020800.0 + h2 * sine;
    sine = 1.0 / 39916800.0 + h2 * sine;
    sine = -1.0 / 362880.0 + h2 * sine;
    sine = 1.0 / 5040.0 + h2 * sine;
    sine = -1.0 / 120.0 + h2 * sine;
    sine = 1.0 / 6.0 + h2 * sine;
    sine = h - h * h2 * sine;
    var cosine = 1.0 / 6402373705728000.0;
    cosine = -1.0 / 20922789888000.0 + h2 * cosine;
    cosine = 1.0 / 87178291200.0 + h2 * cosine;
    cosine = -1.0 / 479001600.0 + h2 * cosine;
    cosine = 1.0 / 3628800.0 + h2 * cosine;
    cosine = -1.0 / 40320.0 + h2 * cosine;
    cosine = 1.0 / 720.0 + h2 * cosine;
    cosine = -1.0 / 24.0 + h2 * cosine;
    cosine = 1.0 / 2.0 + h2 * cosine;
    cosine = 1.0 - h2 * cosine;
    return vec2<f32>(sine, cosine);
}

fn conclude_iteration(residual: f32) {
    let weight = states[reg].v[4].w;
    let rms_after = sqrt(max(residual / weight, 0.0));
    let fit_rotation = states[reg].v[2];
    let fit_translation = states[reg].v[3].xyz;
    let translation_step = length(fit_translation);
    // PLANE: the CPU's step is the twist length |ω| (`solve_plane`, in w).
    var rotation_step = select(2.0 * precise_atan2(length(fit_rotation.xyz), abs(fit_rotation.w)),
                               states[reg].v[3].w, PLANE != 0u);
    let rotation = states[reg].v[0];
    let translation = states[reg].v[1].xyz;
    var fit_scale = 1.0;
    var scale_step = 0.0;
    if SIMILARITY != 0u {
        // The rotation step stays the accurate 2 atan2(|v|, |w|). The CPU's
        // similarity step is 2 acos(|w|) of an f32 quaternion taken back from
        // the step matrix, which is quantized by the f32 spacing below 1 and
        // reads 0 under about 5e-4 rad, so a rotation-bound step convergence
        // can stop there earlier than here (never later).
        fit_scale = states[reg].v[6].y;
        scale_step = precise_log_step(fit_scale);
        let composed = clamp(states[reg].v[6].x * fit_scale, params.minimum_scale, params.maximum_scale);
        states[reg].v[6].x = composed;
        states[reg].u[U_SCALE_CLAMP_ANY] |= states[reg].u[U_SCALE_CLAMPED];
    }
    states[reg].v[0] = normalize(quaternion_multiply(fit_rotation, rotation));
    states[reg].v[1] = vec4<f32>(fit_scale * rotate(fit_rotation, translation) + fit_translation, 0.0);
    let iteration = states[reg].u[U_ITERATION];
    let candidates = states[reg].u[U_CANDIDATES];
    let retained = states[reg].u[U_RETAINED];
    let reflection = states[reg].u[U_REFLECTION];
    let indeterminate = states[reg].u[U_INDETERMINATE];
    states[reg].u[U_REFLECTION_ANY] |= reflection;
    states[reg].u[U_INDETERMINATE_ANY] |= indeterminate;
    let base = (reg * params.record_stride + iteration) * 4u;
    records[base] = vec4<u32>(candidates, retained, reg_end - reg_base - candidates,
                              candidates - retained);
    records[base + 1u] = vec4<u32>(states[reg].u[U_ZERO_WEIGHT], states[reg].u[U_POSITIVE],
                                   bitcast<u32>(states[reg].f[F_RMS_BEFORE]), bitcast<u32>(rms_after));
    records[base + 2u] = vec4<u32>(bitcast<u32>(translation_step), bitcast<u32>(rotation_step),
                                   reflection, indeterminate);
    records[base + 3u] = vec4<u32>(bitcast<u32>(states[reg].v[6].z), bitcast<u32>(fit_scale),
                                   bitcast<u32>(states[reg].v[6].x), states[reg].u[U_SCALE_CLAMPED]);
    states[reg].f[F_RMS_AFTER] = rms_after;
    states[reg].f[F_TRANSLATION_STEP] = translation_step;
    states[reg].f[F_ROTATION_STEP] = rotation_step;
    states[reg].u[U_ITERATION] = iteration + 1u;
    atomicStore(&states[reg].candidates, 0u);
    atomicStore(&states[reg].missing, 0u);
    let converged_step = translation_step <= params.translation_tolerance
        && rotation_step <= params.rotation_tolerance
        && (SIMILARITY == 0u || scale_step <= params.scale_tolerance);
    let converged_error = rms_after <= params.rms_tolerance;
    if converged_step || converged_error {
        states[reg].u[U_TERMINATION] = select(TERMINATION_ERROR, TERMINATION_STEP, converged_step);
        states[reg].u[U_DONE] = 1u;
        stop_dispatches();
    }
}

// ------------------------------------------------- multi-dispatch kernels

@compute @workgroup_size(256)
fn transform_points(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    enter(workgroup_id.z);
    let i = reg_base + linear_index(workgroup_id, workgroups, local);
    if i >= reg_end || states[reg].u[U_ERROR] != 0u {
        return;
    }
    let p = current_scale() * rotate(states[reg].v[0], source[i].xyz) + states[reg].v[1].xyz;
    queries[i] = vec4<f32>(p, 0.0);
}

var<workgroup> gate_count: atomic<u32>;

@compute @workgroup_size(256)
fn gate_keys(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    enter(0u);
    let i = linear_index(workgroup_id, workgroups, local);
    if local == 0u {
        atomicStore(&gate_count, 0u);
    }
    workgroupBarrier();
    if i < reg_end {
        let distance_squared = max(projections[i].w, 0.0);
        var key = REJECTED;
        if sqrt(distance_squared) <= params.maximum_distance {
            key = bitcast<u32>(distance_squared);
            atomicAdd(&gate_count, 1u);
        }
        keys[i] = key;
    }
    workgroupBarrier();
    if local == 0u {
        let count = atomicLoad(&gate_count);
        if count != 0u {
            atomicAdd(&states[reg].candidates, count);
        }
    }
}

@compute @workgroup_size(1)
fn select_init() {
    enter(0u);
    if halted() {
        return;
    }
    if MODE == 0u {
        states[reg].u[U_CANDIDATES] = atomicLoad(&states[reg].candidates);
        states[reg].u[U_MISSING] = atomicLoad(&states[reg].missing);
    }
    let _started = begin_selection(MODE);
}

var<workgroup> local_bins: array<atomic<u32>, 256>;

// Grid-stride byte histogram of the keys matching the prefix: workgroup
// bins, then one global add per nonzero bin. Index bytes are skipped when
// the d² threshold has no tie to break.
@compute @workgroup_size(256)
fn histogram_pass(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u
            || (PASS >= 4u && states[reg].u[U_RESOLVED] != 0u)) {
        return;
    }
    atomicStore(&local_bins[local], 0u);
    workgroupBarrier();
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if key != REJECTED && matches_prefix(PASS, key, i) {
            atomicAdd(&local_bins[key_digit(PASS, key, i)], 1u);
        }
    }
    workgroupBarrier();
    let count = atomicLoad(&local_bins[local]);
    if count != 0u {
        atomicAdd(&histogram[local], count);
    }
}

// One workgroup, one bin per thread; clears the histogram for the next pass.
@compute @workgroup_size(256)
fn pick_pass(@builtin(local_invocation_index) local: u32) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u
            || (PASS >= 4u && states[reg].u[U_RESOLVED] != 0u)) {
        return;
    }
    let remaining = states[reg].u[U_REMAINING];
    let count = atomicLoad(&histogram[local]);
    atomicStore(&histogram[local], 0u);
    let inclusive = workgroup_inclusive_scan(count, local);
    pick_bin(PASS, local, count, inclusive, remaining);
}

// Partial sums per workgroup (point-to-plane moments use 27).
const STRIDE: u32 = 32u;

@compute @workgroup_size(256)
fn moments_a(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u) {
        return;
    }
    var sums = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_a(&sums, i, key);
        }
    }
    var totals = workgroup_sum_a(sums, local);
    if local == 0u {
        for (var column = 0u; column < 9u; column += 1u) {
            partials[workgroup_id.x * STRIDE + column] = totals[column];
        }
    }
}

@compute @workgroup_size(256)
fn reduce_a(@builtin(local_invocation_index) local: u32) {
    enter(0u);
    if uniform_flag_of(local, halted()) {
        return;
    }
    var sums: array<f32, 9>;
    for (var column = 0u; column < 9u; column += 1u) {
        sums[column] = reduce_column(column, STRIDE, local);
    }
    if local == 0u {
        let _concluded = conclude_a(sums);
    }
}

@compute @workgroup_size(256)
fn moments_b(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u) {
        return;
    }
    let mean_p = states[reg].v[4].xyz;
    let mean_d = states[reg].v[5].xyz;
    var sums: array<f32, 21>;
    for (var column = 0u; column < 21u; column += 1u) {
        sums[column] = 0.0;
    }
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_b(&sums, i, key, mean_p, mean_d);
        }
    }
    var totals = workgroup_sum_b(sums, local);
    if local == 0u {
        for (var column = 0u; column < 21u; column += 1u) {
            partials[workgroup_id.x * STRIDE + column] = totals[column];
        }
    }
}

@compute @workgroup_size(256)
fn solve(@builtin(local_invocation_index) local: u32) {
    enter(0u);
    if uniform_flag_of(local, halted()) {
        return;
    }
    var sums: array<f32, 21>;
    for (var column = 0u; column < 21u; column += 1u) {
        sums[column] = reduce_column(column, STRIDE, local);
    }
    if local == 0u {
        let _solved = solve_moments(sums);
    }
}

@compute @workgroup_size(256)
fn residual_c(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u) {
        return;
    }
    let rotation = states[reg].v[2];
    let translation = states[reg].v[3].xyz;
    var sum = 0.0;
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            sum += residual_term(i, key, rotation, translation);
        }
    }
    let total = workgroup_sum(sum, local);
    if local == 0u {
        partials[workgroup_id.x * STRIDE] = total;
    }
}

@compute @workgroup_size(256)
fn finish(@builtin(local_invocation_index) local: u32) {
    enter(0u);
    if uniform_flag_of(local, halted()) {
        return;
    }
    let residual = reduce_column(0u, STRIDE, local);
    if local == 0u {
        conclude_iteration(residual);
    }
}

// After the final correspondence pass and both median selections.
@compute @workgroup_size(1)
fn final_stats() {
    enter(0u);
    conclude_final();
}

// Thread 0: the final RMS, median and maximum.
fn conclude_final() {
    if states[reg].u[U_ERROR] != 0u {
        return;
    }
    states[reg].f[F_FINAL_RMS] = states[reg].f[F_RMS_BEFORE];
    if PLANE != 0u {
        // Point-to-plane reports only the final RMS (no median selections).
        return;
    }
    let lower = sqrt(bitcast<f32>(states[reg].u[U_SELECTED + 2u]));
    let upper = sqrt(bitcast<f32>(states[reg].u[U_SELECTED + 4u]));
    states[reg].f[F_MEDIAN] = (lower + upper) * 0.5;
    states[reg].f[F_MAXIMUM] = sqrt(bitcast<f32>(states[reg].u[U_SELECTED]));
}

// ------------------------------------------------------ fused iteration

// The workgroup's exact radix select of the rank `begin_selection` set up
// (call in uniform control flow).
fn fused_select(local: u32) {
    for (var digit_pass = 0u; digit_pass < 8u; digit_pass += 1u) {
        if uniform_flag_of(local, digit_pass >= 4u && states[reg].u[U_RESOLVED] != 0u) {
            break;
        }
        let remaining = states[reg].u[U_REMAINING];
        atomicStore(&local_bins[local], 0u);
        workgroupBarrier();
        for (var i = reg_base + local; i < reg_end; i += 256u) {
            let key = keys[i];
            if key != REJECTED && matches_prefix(digit_pass, key, i) {
                atomicAdd(&local_bins[key_digit(digit_pass, key, i)], 1u);
            }
        }
        workgroupBarrier();
        let bin_count = atomicLoad(&local_bins[local]);
        let inclusive = workgroup_inclusive_scan(bin_count, local);
        pick_bin(digit_pass, local, bin_count, inclusive, remaining);
    }
    storageBarrier();
    workgroupBarrier();
}

// `w` of the queries a fused iteration writes for the next one: the
// closest-point pipelines seed each search with the distance to the row's
// previous projection (WARM_START of `gpu_mesh_query.wgsl`). Initial, final
// and multi-dispatch queries keep `w = 0`.
const WARM_QUERY: f32 = 2.0;

// Everything after the closest points of one iteration, for sample counts
// one workgroup handles faster than a chain of dispatches: gate, the
// trimmed selection, moments, solve, residual, compose, and the next
// iteration's queries. Launched directly; returns at once when halted.
// Parked queries: the closest-point kernels of the remaining encoded
// iterations prune at once, so fused runs need no indirect dispatch, whose
// validation costs browsers an extra pass per dispatch. The final pass
// rewrites the queries. The coordinate is a huge finite value (1.7e38), not
// NaN: every bound distance overflows to +inf and fails the `<= best` test
// at the root, whereas `max(NaN, 0)` may return 0 (it does on Vulkan here),
// which made NaN queries traverse the whole tree in every parked iteration.
fn park_queries(local: u32) {
    let parked = vec4<f32>(bitcast<f32>(0x7f000000u | (local & 0u)));
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        queries[i] = parked;
    }
}

@compute @workgroup_size(256)
fn iteration_fused(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    // One workgroup per registration of the batch.
    enter(workgroup_id.x);
    if uniform_flag_of(local, halted()) {
        park_queries(local);
        return;
    }
    var count = 0u;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let distance_squared = max(projections[i].w, 0.0);
        var key = REJECTED;
        if sqrt(distance_squared) <= params.maximum_distance {
            key = bitcast<u32>(distance_squared);
            count += 1u;
        }
        keys[i] = key;
    }
    let candidates = workgroup_sum_u32(count, local);
    var failed = false;
    if local == 0u {
        states[reg].u[U_CANDIDATES] = candidates;
        failed = !begin_selection(0u);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    fused_select(local);
    var a = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_a(&a, i, key);
        }
    }
    let sums_a = workgroup_sum_a(a, local);
    if local == 0u {
        failed = !conclude_a(sums_a);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    let mean_p = states[reg].v[4].xyz;
    let mean_d = states[reg].v[5].xyz;
    var b: array<f32, 21>;
    for (var column = 0u; column < 21u; column += 1u) {
        b[column] = 0.0;
    }
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_b(&b, i, key, mean_p, mean_d);
        }
    }
    let sums_b = workgroup_sum_b(b, local);
    if local == 0u {
        failed = !solve_moments(sums_b);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    let fit_rotation = states[reg].v[2];
    let fit_translation = states[reg].v[3].xyz;
    var residual = 0.0;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            residual += residual_term(i, key, fit_rotation, fit_translation);
        }
    }
    let total = workgroup_sum(residual, local);
    if local == 0u {
        conclude_iteration(total);
    }
    if uniform_flag_of(local, states[reg].u[U_DONE] != 0u) {
        park_queries(local);
        return;
    }
    let rotation = states[reg].v[0];
    let translation = states[reg].v[1].xyz;
    let scale = current_scale();
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        queries[i] = vec4<f32>(scale * rotate(rotation, source[i].xyz) + translation, WARM_QUERY);
    }
}

// ------------------------------------------------------- point-to-plane

// `register_points_point_to_plane_prepared` per iteration: after the closest
// points, `plane_normals` stores each sample's target normal (the CPU's
// `PointToPlaneNormalPolicy`) and signed plane distance; the gate keys
// |distance| of the samples with a normal, the exact trimmed selection and
// robust weights follow as above, and the update solves the damped 6x6
// normal equations of the (p × n, n) rows. The rows are accumulated about
// the weighted source mean c and mapped back exactly: the CPU's rows about
// the origin are N·r' with N = [[I, [c]×], [0, I]], so the CPU matrix is
// A = N A' Nᵀ (its scale, rank test and damping use A), and the damped
// solve (A + λI) x = b is (A' + λ N⁻¹N⁻ᵀ) x' = b' with x = N⁻ᵀ x'.

// The same opaque XOR as `opaque`, kept as its own name for the plane
// kernels.
fn plane_opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}

// (sum, error) of a + b exactly (TwoSum on opaque intermediates).
fn plane_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = plane_opaque(a + b);
    let v = plane_opaque(s - a);
    return vec2<f32>(s, plane_opaque(plane_opaque(a - plane_opaque(s - v)) + plane_opaque(b - v)));
}

// x·y as (product, exact error) without fma: naga lowers WGSL `fma` to HLSL
// `mad`, which D3D need not fuse, so the error term would be lost there.
// Veltkamp's split (12-bit halves, whose products are exact) and Dekker's
// error, on opaque intermediates so no driver can reassociate them.
fn plane_split(a: f32) -> vec2<f32> {
    let c = plane_opaque(4097.0 * a);
    let high = plane_opaque(c - plane_opaque(c - a));
    return vec2<f32>(high, plane_opaque(a - high));
}

fn plane_two_product(x: f32, y: f32) -> vec2<f32> {
    let p = plane_opaque(x * y);
    let a = plane_split(x);
    let b = plane_split(y);
    let error = plane_opaque(plane_opaque(plane_opaque(a.x * b.x - p) + a.x * b.y)
        + a.y * b.x) + a.y * b.y;
    return vec2<f32>(p, plane_opaque(error));
}

// Whether the twelve terms (the six exact products of one cross component
// as (product, error)) sum to exactly zero: Shewchuk's grow-expansion, an
// error-free nonoverlapping expansion, is zero only if every component is.
// Also returns the expansion's sum (accurate) in y.
fn plane_expansion(terms: array<f32, 12>) -> vec2<f32> {
    var t = terms;
    var e: array<f32, 12>;
    for (var k = 0u; k < 12u; k += 1u) {
        var q = t[k];
        for (var i = 0u; i < k; i += 1u) {
            let sum = plane_two_sum(q, e[i]);
            q = sum.x;
            e[i] = sum.y;
        }
        e[k] = q;
    }
    var zero = true;
    var total = 0.0;
    for (var i = 0u; i < 12u; i += 1u) {
        zero = zero && e[i] == 0.0;
        total += e[i];
    }
    return vec2<f32>(select(1.0, 0.0, zero), total);
}

// u0·v1 - v0·u1 + u1·v2 - v1·u2 + u2·v0 - v2·u0 (one component of
// a × b + b × c + c × a) from exact products, summed in double-f32. Where
// that sum is within its error bound of zero, the exact expansion decides,
// so an exactly zero-area triangle (repeated vertices included) has an
// exactly zero cross, as the CPU's f64 cross of f32 vertices.
fn plane_cross_component(u0: f32, v0: f32, u1: f32, v1: f32, u2: f32, v2: f32) -> f32 {
    let p0 = plane_two_product(u0, v1);
    let p1 = plane_two_product(-v0, u1);
    let p2 = plane_two_product(u1, v2);
    let p3 = plane_two_product(-v1, u2);
    let p4 = plane_two_product(u2, v0);
    let p5 = plane_two_product(-v2, u0);
    var high = vec2<f32>(0.0);
    var low = vec2<f32>(0.0);
    var magnitude = 0.0;
    for (var k = 0u; k < 6u; k += 1u) {
        var product = p0;
        switch k {
            case 1u: { product = p1; }
            case 2u: { product = p2; }
            case 3u: { product = p3; }
            case 4u: { product = p4; }
            case 5u: { product = p5; }
            default: {}
        }
        let sum = plane_two_sum(high.x, product.x);
        high = vec2<f32>(sum.x, high.y + sum.y);
        low.x += product.y;
        magnitude += abs(product.x);
    }
    let approximate = plane_two_sum(high.x, high.y + low.x);
    let value = approximate.x + approximate.y;
    // The double-f32 sum errs by far less than 2^-36 of the magnitude.
    if abs(value) > magnitude * 1.4551915e-11 {
        return value;
    }
    let exact = plane_expansion(array<f32, 12>(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                               p4.x, p4.y, p5.x, p5.y));
    return select(exact.y, 0.0, exact.x == 0.0);
}

// (b - a) × (c - a) = a × b + b × c + c × a of f32 vertices: as the CPU's
// f64 cross, accurate for slender and far-from-origin triangles and exactly
// zero for exactly zero-area ones.
fn plane_cross(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        plane_cross_component(a.y, a.z, b.y, b.z, c.y, c.z),
        plane_cross_component(a.z, a.x, b.z, b.x, c.z, c.x),
        plane_cross_component(a.x, a.y, b.x, b.y, c.x, c.y),
    );
}

// Exactly the largest finite f32 (0x7f7fffff). The decimal 3.40282347e+38 is
// above it: naga rounds that down, Tint rejects it as not representable.
const F32_MAXIMUM: f32 = 0x1.fffffep+127f;

// `normalized3`: zero for a zero or non-finite vector. Scaled by the
// largest component first, so tiny crosses do not underflow in f32.
fn plane_normalized(v: vec3<f32>) -> vec3<f32> {
    let largest = max(max(abs(v.x), abs(v.y)), abs(v.z));
    if !(largest > 0.0 && largest <= F32_MAXIMUM) {
        return vec3<f32>(0.0);
    }
    let scaled = v / largest;
    return scaled / sqrt(dot(scaled, scaled));
}

// The CPU's `closest_segment_barycentric_f64`.
fn plane_segment_barycentric(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, wa: vec3<f32>,
                             wb: vec3<f32>) -> vec3<f32> {
    let edge = exact_difference(b, a);
    let denominator = dot(edge, edge);
    if denominator == 0.0 {
        return wa;
    }
    let interpolation = clamp(dot(exact_difference(p, a), edge) / denominator, 0.0, 1.0);
    return wa + (wb - wa) * interpolation;
}

fn plane_barycentric_distance(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
                              w: vec3<f32>) -> f32 {
    let d = exact_difference(p, a * w.x + b * w.y + c * w.z);
    return dot(d, d);
}

// Barycentric coordinates of the closest point of triangle (a, b, c) to the
// sample p: the CPU's `closest_triangle_barycentric_f64` (Voronoi regions,
// the nearest-edge rule for a zero-area facet) in f32, for vertex-normal
// interpolation. `cross` is the triangle's `plane_cross`.
fn plane_barycentric(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
                     cross: vec3<f32>) -> vec3<f32> {
    let ea = vec3<f32>(1.0, 0.0, 0.0);
    let eb = vec3<f32>(0.0, 1.0, 0.0);
    let ec = vec3<f32>(0.0, 0.0, 1.0);
    if all(cross == vec3<f32>(0.0)) {
        var best = plane_segment_barycentric(p, a, b, ea, eb);
        var best_distance = plane_barycentric_distance(p, a, b, c, best);
        let second = plane_segment_barycentric(p, b, c, eb, ec);
        let second_distance = plane_barycentric_distance(p, a, b, c, second);
        if second_distance < best_distance {
            best = second;
            best_distance = second_distance;
        }
        let third = plane_segment_barycentric(p, c, a, ec, ea);
        if plane_barycentric_distance(p, a, b, c, third) < best_distance {
            best = third;
        }
        return best;
    }
    let ab = exact_difference(b, a);
    let ac = exact_difference(c, a);
    let ap = exact_difference(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ea;
    }
    let bp = exact_difference(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return eb;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return vec3<f32>(1.0 - t, t, 0.0);
    }
    let cp = exact_difference(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ec;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return vec3<f32>(1.0 - t, 0.0, t);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec3<f32>(0.0, 1.0 - t, t);
    }
    let denominator = va + vb + vc;
    if denominator == 0.0 || !(abs(denominator) <= F32_MAXIMUM) {
        let pa = exact_difference(p, a);
        let pb = exact_difference(p, b);
        let pc = exact_difference(p, c);
        let da = dot(pa, pa);
        let db = dot(pb, pb);
        let dc = dot(pc, pc);
        if da <= db && da <= dc {
            return ea;
        }
        return select(ec, eb, db <= dc);
    }
    let second = vb / denominator;
    let third = vc / denominator;
    return vec3<f32>(1.0 - second - third, second, third);
}

// The target normal of sample i under the normal policy, from the query's
// live positions (refits included) and the uploaded vertex normals; zero
// when the policy finds no usable normal.
// Sample i's (normal, signed plane distance) on the triangle the CPU picks
// (`cpu_closest_triangle_lanes`: closest-point ties decided by the CPU's f64
// rule). The CPU's distance is n · (q - x) with x its f64 closest point;
// an f32 projection is rounded to the coordinates' ulp, which far from the
// origin (scale 1000) is a large share of a small plane distance, and the
// robust weights and the trimming order depend on exactly those small
// distances. Since x lies in the triangle's plane, n · (q - x) =
// n · (q - a) - n · t with t the in-plane part of x - a: small vectors
// only, accurate to the triangle's own ulp. For the face normal t is x - a
// itself; for interpolated normals t is x - a less its component along
// the unit face normal.
fn sample_plane(i: u32, ordered: u32) -> vec4<f32> {
    let triangle = mesh_triangles[ordered];
    let a = mesh_positions[triangle.x].xyz;
    let b = mesh_positions[triangle.y].xyz;
    let c = mesh_positions[triangle.z].xyz;
    let q = queries[i].xyz;
    let cross = plane_cross(a, b, c);
    let face = plane_normalized(cross);
    let weights = plane_barycentric(q, a, b, c, cross);
    // x - a from the closest point's barycentric coordinates.
    let offset = exact_difference(b, a) * weights.y + exact_difference(c, a) * weights.z;
    var normal = vec3<f32>(0.0);
    var interpolated = false;
    if params.normal_policy != POLICY_GEOMETRIC && params.has_vertex_normals != 0u {
        let na = normal_data[triangle.x];
        let nb = normal_data[triangle.y];
        let nc = normal_data[triangle.z];
        if na.w != 0.0 && nb.w != 0.0 && nc.w != 0.0 {
            normal = plane_normalized(na.xyz * weights.x + nb.xyz * weights.y + nc.xyz * weights.z);
            interpolated = any(normal != vec3<f32>(0.0));
        }
    }
    if all(normal == vec3<f32>(0.0)) && params.normal_policy != POLICY_REQUIRE_VERTEX {
        normal = face;
    }
    if all(normal == vec3<f32>(0.0)) {
        return vec4<f32>(0.0);
    }
    // n · (q - x) = n · (q - a) - n · (x - a). For the face normal the
    // second term is zero but for rounding; it is kept so that a sample on
    // a vertex or edge (x = q, the offset exactly q - a) has distance
    // exactly zero, as on the CPU.
    var distance = dot(exact_difference(q, a), normal);
    if interpolated && any(face != vec3<f32>(0.0)) {
        distance -= dot(offset - face * dot(offset, face), normal);
    } else {
        distance -= dot(offset, normal);
    }
    return vec4<f32>(normal, distance);
}

// After the closest points: (normal, signed plane distance) per sample,
// TIE_SLOTS samples per workgroup with TIE_LANES threads each (the
// closest-triangle ties spread a sample's candidates over its lanes).
@compute @workgroup_size(256)
fn plane_normals(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    enter(workgroup_id.z);
    let slot = local / TIE_LANES;
    let lane = local % TIE_LANES;
    let i = reg_base + (workgroup_id.x + workgroup_id.y * workgroups.x) * TIE_SLOTS + slot;
    let live = i < reg_end && !halted();
    let triangle = cpu_closest_triangle_lanes(i, live, slot, lane);
    if live && lane == 0u {
        plane[i] = sample_plane(i, triangle);
    }
}

// Sample i's key (|signed plane distance| bits, or REJECTED) and whether
// it has no usable normal (checked before the distance gate, as on the CPU).
fn plane_key(i: u32) -> vec2<u32> {
    let entry = plane[i];
    if all(entry.xyz == vec3<f32>(0.0)) {
        return vec2<u32>(REJECTED, 1u);
    }
    if sqrt(max(projections[i].w, 0.0)) <= params.maximum_distance {
        return vec2<u32>(bitcast<u32>(abs(entry.w)), 0u);
    }
    return vec2<u32>(REJECTED, 0u);
}

var<workgroup> gate_missing: atomic<u32>;

@compute @workgroup_size(256)
fn gate_keys_plane(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    enter(0u);
    let i = linear_index(workgroup_id, workgroups, local);
    if local == 0u {
        atomicStore(&gate_count, 0u);
        atomicStore(&gate_missing, 0u);
    }
    workgroupBarrier();
    if i < reg_end {
        let key = plane_key(i);
        keys[i] = key.x;
        if key.x != REJECTED {
            atomicAdd(&gate_count, 1u);
        }
        if key.y != 0u {
            atomicAdd(&gate_missing, 1u);
        }
    }
    workgroupBarrier();
    if local == 0u {
        let count = atomicLoad(&gate_count);
        if count != 0u {
            atomicAdd(&states[reg].candidates, count);
        }
        let missing = atomicLoad(&gate_missing);
        if missing != 0u {
            atomicAdd(&states[reg].missing, missing);
        }
    }
}

// Σ w r'r'ᵀ (upper triangle, row-major) and Σ -w r' d of the centered rows
// r' = ((p - c) × n, n).
fn accumulate_plane(sums: ptr<function, array<f32, 27>>, i: u32, key: u32, mean_p: vec3<f32>) {
    let w = robust_weight(bitcast<f32>(key));
    let entry = plane[i];
    let n = entry.xyz;
    let ra = cross(exact_difference(queries[i].xyz, mean_p), n);
    let wa = w * ra;
    let wb = w * n;
    (*sums)[0] += wa.x * ra.x;
    (*sums)[1] += wa.x * ra.y;
    (*sums)[2] += wa.x * ra.z;
    (*sums)[3] += wa.x * n.x;
    (*sums)[4] += wa.x * n.y;
    (*sums)[5] += wa.x * n.z;
    (*sums)[6] += wa.y * ra.y;
    (*sums)[7] += wa.y * ra.z;
    (*sums)[8] += wa.y * n.x;
    (*sums)[9] += wa.y * n.y;
    (*sums)[10] += wa.y * n.z;
    (*sums)[11] += wa.z * ra.z;
    (*sums)[12] += wa.z * n.x;
    (*sums)[13] += wa.z * n.y;
    (*sums)[14] += wa.z * n.z;
    (*sums)[15] += wb.x * n.x;
    (*sums)[16] += wb.x * n.y;
    (*sums)[17] += wb.x * n.z;
    (*sums)[18] += wb.y * n.y;
    (*sums)[19] += wb.y * n.z;
    (*sums)[20] += wb.z * n.z;
    let d = entry.w;
    (*sums)[21] -= wa.x * d;
    (*sums)[22] -= wa.y * d;
    (*sums)[23] -= wa.z * d;
    (*sums)[24] -= wb.x * d;
    (*sums)[25] -= wb.y * d;
    (*sums)[26] -= wb.z * d;
}

fn workgroup_sum_plane(b: array<f32, 27>, local: u32) -> array<f32, 27> {
    var own = b;
    let x = workgroup_sum8(array<f32, 8>(own[0], own[1], own[2], own[3], own[4], own[5],
                                         own[6], own[7]), local);
    let y = workgroup_sum8(array<f32, 8>(own[8], own[9], own[10], own[11], own[12], own[13],
                                         own[14], own[15]), local);
    let z = workgroup_sum8(array<f32, 8>(own[16], own[17], own[18], own[19], own[20], own[21],
                                         own[22], own[23]), local);
    let t = workgroup_sum8(array<f32, 8>(own[24], own[25], own[26], 0.0, 0.0, 0.0, 0.0, 0.0),
                           local);
    return array<f32, 27>(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], y[0], y[1], y[2],
                          y[3], y[4], y[5], y[6], y[7], z[0], z[1], z[2], z[3], z[4], z[5],
                          z[6], z[7], t[0], t[1], t[2]);
}

// Unrolled 6x6 symmetric helpers (generated: named registers only, no
// dynamically indexed private arrays, which one driver miscompiled).
struct Sym6 {
    m00: f32,
    m01: f32,
    m02: f32,
    m03: f32,
    m04: f32,
    m05: f32,
    m11: f32,
    m12: f32,
    m13: f32,
    m14: f32,
    m15: f32,
    m22: f32,
    m23: f32,
    m24: f32,
    m25: f32,
    m33: f32,
    m34: f32,
    m35: f32,
    m44: f32,
    m45: f32,
    m55: f32,
}

struct Sym6Inverse {
    ok: bool,
    inverse: Sym6,
}

struct Sym6Solve {
    ok: bool,
    low: vec3<f32>,
    high: vec3<f32>,
}

fn sym6_trace(m: Sym6) -> f32 {
    return ((m.m00 + m.m11) + (m.m22 + m.m33)) + (m.m44 + m.m55);
}

fn sym6_largest_diagonal(m: Sym6) -> f32 {
    return max(max(max(m.m00, m.m11), max(m.m22, m.m33)), max(m.m44, m.m55));
}

fn sym6_scale(m: Sym6) -> f32 {
    var scale = 0.0;
    scale = max(scale, abs(m.m00));
    scale = max(scale, abs(m.m01));
    scale = max(scale, abs(m.m02));
    scale = max(scale, abs(m.m03));
    scale = max(scale, abs(m.m04));
    scale = max(scale, abs(m.m05));
    scale = max(scale, abs(m.m11));
    scale = max(scale, abs(m.m12));
    scale = max(scale, abs(m.m13));
    scale = max(scale, abs(m.m14));
    scale = max(scale, abs(m.m15));
    scale = max(scale, abs(m.m22));
    scale = max(scale, abs(m.m23));
    scale = max(scale, abs(m.m24));
    scale = max(scale, abs(m.m25));
    scale = max(scale, abs(m.m33));
    scale = max(scale, abs(m.m34));
    scale = max(scale, abs(m.m35));
    scale = max(scale, abs(m.m44));
    scale = max(scale, abs(m.m45));
    scale = max(scale, abs(m.m55));
    return scale;
}

// The largest eigenvalue by the CPU's cyclic Jacobi rotations after scaling
// by the largest entry; negative when the sweeps do not converge, 0 for a
// zero matrix.
fn sym6_largest_eigenvalue(input: Sym6) -> f32 {
    let scale = sym6_scale(input);
    if !(scale > 0.0) {
        return 0.0;
    }
    var m00 = input.m00 / scale;
    var m01 = input.m01 / scale;
    var m02 = input.m02 / scale;
    var m03 = input.m03 / scale;
    var m04 = input.m04 / scale;
    var m05 = input.m05 / scale;
    var m11 = input.m11 / scale;
    var m12 = input.m12 / scale;
    var m13 = input.m13 / scale;
    var m14 = input.m14 / scale;
    var m15 = input.m15 / scale;
    var m22 = input.m22 / scale;
    var m23 = input.m23 / scale;
    var m24 = input.m24 / scale;
    var m25 = input.m25 / scale;
    var m33 = input.m33 / scale;
    var m34 = input.m34 / scale;
    var m35 = input.m35 / scale;
    var m44 = input.m44 / scale;
    var m45 = input.m45 / scale;
    var m55 = input.m55 / scale;
    for (var sweep = 0u; sweep < 32u; sweep += 1u) {
        if m01 != 0.0 {
            let tau = (m11 - m00) / (2.0 * m01);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m00 -= t * m01;
            m11 += t * m01;
            m01 = 0.0;
            let old_2p = m02;
            m02 = cs * old_2p - sn * m12;
            m12 = sn * old_2p + cs * m12;
            let old_3p = m03;
            m03 = cs * old_3p - sn * m13;
            m13 = sn * old_3p + cs * m13;
            let old_4p = m04;
            m04 = cs * old_4p - sn * m14;
            m14 = sn * old_4p + cs * m14;
            let old_5p = m05;
            m05 = cs * old_5p - sn * m15;
            m15 = sn * old_5p + cs * m15;
        }
        if m02 != 0.0 {
            let tau = (m22 - m00) / (2.0 * m02);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m00 -= t * m02;
            m22 += t * m02;
            m02 = 0.0;
            let old_1p = m01;
            m01 = cs * old_1p - sn * m12;
            m12 = sn * old_1p + cs * m12;
            let old_3p = m03;
            m03 = cs * old_3p - sn * m23;
            m23 = sn * old_3p + cs * m23;
            let old_4p = m04;
            m04 = cs * old_4p - sn * m24;
            m24 = sn * old_4p + cs * m24;
            let old_5p = m05;
            m05 = cs * old_5p - sn * m25;
            m25 = sn * old_5p + cs * m25;
        }
        if m03 != 0.0 {
            let tau = (m33 - m00) / (2.0 * m03);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m00 -= t * m03;
            m33 += t * m03;
            m03 = 0.0;
            let old_1p = m01;
            m01 = cs * old_1p - sn * m13;
            m13 = sn * old_1p + cs * m13;
            let old_2p = m02;
            m02 = cs * old_2p - sn * m23;
            m23 = sn * old_2p + cs * m23;
            let old_4p = m04;
            m04 = cs * old_4p - sn * m34;
            m34 = sn * old_4p + cs * m34;
            let old_5p = m05;
            m05 = cs * old_5p - sn * m35;
            m35 = sn * old_5p + cs * m35;
        }
        if m04 != 0.0 {
            let tau = (m44 - m00) / (2.0 * m04);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m00 -= t * m04;
            m44 += t * m04;
            m04 = 0.0;
            let old_1p = m01;
            m01 = cs * old_1p - sn * m14;
            m14 = sn * old_1p + cs * m14;
            let old_2p = m02;
            m02 = cs * old_2p - sn * m24;
            m24 = sn * old_2p + cs * m24;
            let old_3p = m03;
            m03 = cs * old_3p - sn * m34;
            m34 = sn * old_3p + cs * m34;
            let old_5p = m05;
            m05 = cs * old_5p - sn * m45;
            m45 = sn * old_5p + cs * m45;
        }
        if m05 != 0.0 {
            let tau = (m55 - m00) / (2.0 * m05);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m00 -= t * m05;
            m55 += t * m05;
            m05 = 0.0;
            let old_1p = m01;
            m01 = cs * old_1p - sn * m15;
            m15 = sn * old_1p + cs * m15;
            let old_2p = m02;
            m02 = cs * old_2p - sn * m25;
            m25 = sn * old_2p + cs * m25;
            let old_3p = m03;
            m03 = cs * old_3p - sn * m35;
            m35 = sn * old_3p + cs * m35;
            let old_4p = m04;
            m04 = cs * old_4p - sn * m45;
            m45 = sn * old_4p + cs * m45;
        }
        if m12 != 0.0 {
            let tau = (m22 - m11) / (2.0 * m12);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m11 -= t * m12;
            m22 += t * m12;
            m12 = 0.0;
            let old_0p = m01;
            m01 = cs * old_0p - sn * m02;
            m02 = sn * old_0p + cs * m02;
            let old_3p = m13;
            m13 = cs * old_3p - sn * m23;
            m23 = sn * old_3p + cs * m23;
            let old_4p = m14;
            m14 = cs * old_4p - sn * m24;
            m24 = sn * old_4p + cs * m24;
            let old_5p = m15;
            m15 = cs * old_5p - sn * m25;
            m25 = sn * old_5p + cs * m25;
        }
        if m13 != 0.0 {
            let tau = (m33 - m11) / (2.0 * m13);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m11 -= t * m13;
            m33 += t * m13;
            m13 = 0.0;
            let old_0p = m01;
            m01 = cs * old_0p - sn * m03;
            m03 = sn * old_0p + cs * m03;
            let old_2p = m12;
            m12 = cs * old_2p - sn * m23;
            m23 = sn * old_2p + cs * m23;
            let old_4p = m14;
            m14 = cs * old_4p - sn * m34;
            m34 = sn * old_4p + cs * m34;
            let old_5p = m15;
            m15 = cs * old_5p - sn * m35;
            m35 = sn * old_5p + cs * m35;
        }
        if m14 != 0.0 {
            let tau = (m44 - m11) / (2.0 * m14);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m11 -= t * m14;
            m44 += t * m14;
            m14 = 0.0;
            let old_0p = m01;
            m01 = cs * old_0p - sn * m04;
            m04 = sn * old_0p + cs * m04;
            let old_2p = m12;
            m12 = cs * old_2p - sn * m24;
            m24 = sn * old_2p + cs * m24;
            let old_3p = m13;
            m13 = cs * old_3p - sn * m34;
            m34 = sn * old_3p + cs * m34;
            let old_5p = m15;
            m15 = cs * old_5p - sn * m45;
            m45 = sn * old_5p + cs * m45;
        }
        if m15 != 0.0 {
            let tau = (m55 - m11) / (2.0 * m15);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m11 -= t * m15;
            m55 += t * m15;
            m15 = 0.0;
            let old_0p = m01;
            m01 = cs * old_0p - sn * m05;
            m05 = sn * old_0p + cs * m05;
            let old_2p = m12;
            m12 = cs * old_2p - sn * m25;
            m25 = sn * old_2p + cs * m25;
            let old_3p = m13;
            m13 = cs * old_3p - sn * m35;
            m35 = sn * old_3p + cs * m35;
            let old_4p = m14;
            m14 = cs * old_4p - sn * m45;
            m45 = sn * old_4p + cs * m45;
        }
        if m23 != 0.0 {
            let tau = (m33 - m22) / (2.0 * m23);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m22 -= t * m23;
            m33 += t * m23;
            m23 = 0.0;
            let old_0p = m02;
            m02 = cs * old_0p - sn * m03;
            m03 = sn * old_0p + cs * m03;
            let old_1p = m12;
            m12 = cs * old_1p - sn * m13;
            m13 = sn * old_1p + cs * m13;
            let old_4p = m24;
            m24 = cs * old_4p - sn * m34;
            m34 = sn * old_4p + cs * m34;
            let old_5p = m25;
            m25 = cs * old_5p - sn * m35;
            m35 = sn * old_5p + cs * m35;
        }
        if m24 != 0.0 {
            let tau = (m44 - m22) / (2.0 * m24);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m22 -= t * m24;
            m44 += t * m24;
            m24 = 0.0;
            let old_0p = m02;
            m02 = cs * old_0p - sn * m04;
            m04 = sn * old_0p + cs * m04;
            let old_1p = m12;
            m12 = cs * old_1p - sn * m14;
            m14 = sn * old_1p + cs * m14;
            let old_3p = m23;
            m23 = cs * old_3p - sn * m34;
            m34 = sn * old_3p + cs * m34;
            let old_5p = m25;
            m25 = cs * old_5p - sn * m45;
            m45 = sn * old_5p + cs * m45;
        }
        if m25 != 0.0 {
            let tau = (m55 - m22) / (2.0 * m25);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m22 -= t * m25;
            m55 += t * m25;
            m25 = 0.0;
            let old_0p = m02;
            m02 = cs * old_0p - sn * m05;
            m05 = sn * old_0p + cs * m05;
            let old_1p = m12;
            m12 = cs * old_1p - sn * m15;
            m15 = sn * old_1p + cs * m15;
            let old_3p = m23;
            m23 = cs * old_3p - sn * m35;
            m35 = sn * old_3p + cs * m35;
            let old_4p = m24;
            m24 = cs * old_4p - sn * m45;
            m45 = sn * old_4p + cs * m45;
        }
        if m34 != 0.0 {
            let tau = (m44 - m33) / (2.0 * m34);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m33 -= t * m34;
            m44 += t * m34;
            m34 = 0.0;
            let old_0p = m03;
            m03 = cs * old_0p - sn * m04;
            m04 = sn * old_0p + cs * m04;
            let old_1p = m13;
            m13 = cs * old_1p - sn * m14;
            m14 = sn * old_1p + cs * m14;
            let old_2p = m23;
            m23 = cs * old_2p - sn * m24;
            m24 = sn * old_2p + cs * m24;
            let old_5p = m35;
            m35 = cs * old_5p - sn * m45;
            m45 = sn * old_5p + cs * m45;
        }
        if m35 != 0.0 {
            let tau = (m55 - m33) / (2.0 * m35);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m33 -= t * m35;
            m55 += t * m35;
            m35 = 0.0;
            let old_0p = m03;
            m03 = cs * old_0p - sn * m05;
            m05 = sn * old_0p + cs * m05;
            let old_1p = m13;
            m13 = cs * old_1p - sn * m15;
            m15 = sn * old_1p + cs * m15;
            let old_2p = m23;
            m23 = cs * old_2p - sn * m25;
            m25 = sn * old_2p + cs * m25;
            let old_4p = m34;
            m34 = cs * old_4p - sn * m45;
            m45 = sn * old_4p + cs * m45;
        }
        if m45 != 0.0 {
            let tau = (m55 - m44) / (2.0 * m45);
            let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(fma(tau, tau, 1.0)));
            let cs = 1.0 / sqrt(fma(t, t, 1.0));
            let sn = t * cs;
            m44 -= t * m45;
            m55 += t * m45;
            m45 = 0.0;
            let old_0p = m04;
            m04 = cs * old_0p - sn * m05;
            m05 = sn * old_0p + cs * m05;
            let old_1p = m14;
            m14 = cs * old_1p - sn * m15;
            m15 = sn * old_1p + cs * m15;
            let old_2p = m24;
            m24 = cs * old_2p - sn * m25;
            m25 = sn * old_2p + cs * m25;
            let old_3p = m34;
            m34 = cs * old_3p - sn * m35;
            m35 = sn * old_3p + cs * m35;
        }
        let off = max(max(max(abs(m01), abs(m02)), max(abs(m03), abs(m04))),
                      max(max(max(abs(m05), abs(m12)), max(abs(m13), abs(m14))),
                          max(max(max(abs(m15), abs(m23)), max(abs(m24), abs(m25))),
                              max(max(abs(m34), abs(m35)), abs(m45)))));
        let largest = max(max(max(m00, m11), max(m22, m33)), max(m44, m55));
        let diagonal = max(max(max(max(abs(m00), abs(m11)), max(abs(m22), abs(m33))),
                               max(abs(m44), abs(m55))), 1.0);
        if off <= 16.0 * 1.1920929e-7 * diagonal {
            return largest * scale;
        }
    }
    return -1.0;
}

// The inverse of a symmetric positive definite matrix by Cholesky, failing
// when a pivot is not above `floor`.
fn sym6_inverse(m: Sym6, floor: f32) -> Sym6Inverse {
    var failed: Sym6Inverse;
    failed.ok = false;
    let d0 = m.m00;
    if !(d0 > floor) {
        return failed;
    }
    let l00 = sqrt(d0);
    let l10 = (m.m01) / l00;
    let l20 = (m.m02) / l00;
    let l30 = (m.m03) / l00;
    let l40 = (m.m04) / l00;
    let l50 = (m.m05) / l00;
    let d1 = m.m11 - l10 * l10;
    if !(d1 > floor) {
        return failed;
    }
    let l11 = sqrt(d1);
    let l21 = (m.m12 - l20 * l10) / l11;
    let l31 = (m.m13 - l30 * l10) / l11;
    let l41 = (m.m14 - l40 * l10) / l11;
    let l51 = (m.m15 - l50 * l10) / l11;
    let d2 = m.m22 - l20 * l20 - l21 * l21;
    if !(d2 > floor) {
        return failed;
    }
    let l22 = sqrt(d2);
    let l32 = (m.m23 - l30 * l20 - l31 * l21) / l22;
    let l42 = (m.m24 - l40 * l20 - l41 * l21) / l22;
    let l52 = (m.m25 - l50 * l20 - l51 * l21) / l22;
    let d3 = m.m33 - l30 * l30 - l31 * l31 - l32 * l32;
    if !(d3 > floor) {
        return failed;
    }
    let l33 = sqrt(d3);
    let l43 = (m.m34 - l40 * l30 - l41 * l31 - l42 * l32) / l33;
    let l53 = (m.m35 - l50 * l30 - l51 * l31 - l52 * l32) / l33;
    let d4 = m.m44 - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43;
    if !(d4 > floor) {
        return failed;
    }
    let l44 = sqrt(d4);
    let l54 = (m.m45 - l50 * l40 - l51 * l41 - l52 * l42 - l53 * l43) / l44;
    let d5 = m.m55 - l50 * l50 - l51 * l51 - l52 * l52 - l53 * l53 - l54 * l54;
    if !(d5 > floor) {
        return failed;
    }
    let l55 = sqrt(d5);
    let w00 = 1.0 / l00;
    let w11 = 1.0 / l11;
    let w22 = 1.0 / l22;
    let w33 = 1.0 / l33;
    let w44 = 1.0 / l44;
    let w55 = 1.0 / l55;
    let w10 = -(l10 * w00) * w11;
    let w20 = -(l20 * w00 + l21 * w10) * w22;
    let w30 = -(l30 * w00 + l31 * w10 + l32 * w20) * w33;
    let w40 = -(l40 * w00 + l41 * w10 + l42 * w20 + l43 * w30) * w44;
    let w50 = -(l50 * w00 + l51 * w10 + l52 * w20 + l53 * w30 + l54 * w40) * w55;
    let w21 = -(l21 * w11) * w22;
    let w31 = -(l31 * w11 + l32 * w21) * w33;
    let w41 = -(l41 * w11 + l42 * w21 + l43 * w31) * w44;
    let w51 = -(l51 * w11 + l52 * w21 + l53 * w31 + l54 * w41) * w55;
    let w32 = -(l32 * w22) * w33;
    let w42 = -(l42 * w22 + l43 * w32) * w44;
    let w52 = -(l52 * w22 + l53 * w32 + l54 * w42) * w55;
    let w43 = -(l43 * w33) * w44;
    let w53 = -(l53 * w33 + l54 * w43) * w55;
    let w54 = -(l54 * w44) * w55;
    var result: Sym6Inverse;
    result.ok = true;
    result.inverse.m00 = w00 * w00 + w10 * w10 + w20 * w20 + w30 * w30 + w40 * w40 + w50 * w50;
    result.inverse.m01 = w10 * w11 + w20 * w21 + w30 * w31 + w40 * w41 + w50 * w51;
    result.inverse.m02 = w20 * w22 + w30 * w32 + w40 * w42 + w50 * w52;
    result.inverse.m03 = w30 * w33 + w40 * w43 + w50 * w53;
    result.inverse.m04 = w40 * w44 + w50 * w54;
    result.inverse.m05 = w50 * w55;
    result.inverse.m11 = w11 * w11 + w21 * w21 + w31 * w31 + w41 * w41 + w51 * w51;
    result.inverse.m12 = w21 * w22 + w31 * w32 + w41 * w42 + w51 * w52;
    result.inverse.m13 = w31 * w33 + w41 * w43 + w51 * w53;
    result.inverse.m14 = w41 * w44 + w51 * w54;
    result.inverse.m15 = w51 * w55;
    result.inverse.m22 = w22 * w22 + w32 * w32 + w42 * w42 + w52 * w52;
    result.inverse.m23 = w32 * w33 + w42 * w43 + w52 * w53;
    result.inverse.m24 = w42 * w44 + w52 * w54;
    result.inverse.m25 = w52 * w55;
    result.inverse.m33 = w33 * w33 + w43 * w43 + w53 * w53;
    result.inverse.m34 = w43 * w44 + w53 * w54;
    result.inverse.m35 = w53 * w55;
    result.inverse.m44 = w44 * w44 + w54 * w54;
    result.inverse.m45 = w54 * w55;
    result.inverse.m55 = w55 * w55;
    return result;
}

// Solves m x = (low, high) by Cholesky, failing when a pivot is not above
// `floor`.
fn sym6_solve(m: Sym6, low: vec3<f32>, high: vec3<f32>, floor: f32) -> Sym6Solve {
    var failed: Sym6Solve;
    failed.ok = false;
    let d0 = m.m00;
    if !(d0 > floor) {
        return failed;
    }
    let l00 = sqrt(d0);
    let l10 = (m.m01) / l00;
    let l20 = (m.m02) / l00;
    let l30 = (m.m03) / l00;
    let l40 = (m.m04) / l00;
    let l50 = (m.m05) / l00;
    let d1 = m.m11 - l10 * l10;
    if !(d1 > floor) {
        return failed;
    }
    let l11 = sqrt(d1);
    let l21 = (m.m12 - l20 * l10) / l11;
    let l31 = (m.m13 - l30 * l10) / l11;
    let l41 = (m.m14 - l40 * l10) / l11;
    let l51 = (m.m15 - l50 * l10) / l11;
    let d2 = m.m22 - l20 * l20 - l21 * l21;
    if !(d2 > floor) {
        return failed;
    }
    let l22 = sqrt(d2);
    let l32 = (m.m23 - l30 * l20 - l31 * l21) / l22;
    let l42 = (m.m24 - l40 * l20 - l41 * l21) / l22;
    let l52 = (m.m25 - l50 * l20 - l51 * l21) / l22;
    let d3 = m.m33 - l30 * l30 - l31 * l31 - l32 * l32;
    if !(d3 > floor) {
        return failed;
    }
    let l33 = sqrt(d3);
    let l43 = (m.m34 - l40 * l30 - l41 * l31 - l42 * l32) / l33;
    let l53 = (m.m35 - l50 * l30 - l51 * l31 - l52 * l32) / l33;
    let d4 = m.m44 - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43;
    if !(d4 > floor) {
        return failed;
    }
    let l44 = sqrt(d4);
    let l54 = (m.m45 - l50 * l40 - l51 * l41 - l52 * l42 - l53 * l43) / l44;
    let d5 = m.m55 - l50 * l50 - l51 * l51 - l52 * l52 - l53 * l53 - l54 * l54;
    if !(d5 > floor) {
        return failed;
    }
    let l55 = sqrt(d5);
    let y0 = (low.x) / l00;
    let y1 = (low.y - l10 * y0) / l11;
    let y2 = (low.z - l20 * y0 - l21 * y1) / l22;
    let y3 = (high.x - l30 * y0 - l31 * y1 - l32 * y2) / l33;
    let y4 = (high.y - l40 * y0 - l41 * y1 - l42 * y2 - l43 * y3) / l44;
    let y5 = (high.z - l50 * y0 - l51 * y1 - l52 * y2 - l53 * y3 - l54 * y4) / l55;
    let x5 = (y5) / l55;
    let x4 = (y4 - l54 * x5) / l44;
    let x3 = (y3 - l43 * x4 - l53 * x5) / l33;
    let x2 = (y2 - l32 * x3 - l42 * x4 - l52 * x5) / l22;
    let x1 = (y1 - l21 * x2 - l31 * x3 - l41 * x4 - l51 * x5) / l11;
    let x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4 - l50 * x5) / l00;
    var result: Sym6Solve;
    result.ok = true;
    result.low = vec3<f32>(x0, x1, x2);
    result.high = vec3<f32>(x3, x4, x5);
    return result;
}

// Row-major 3x3 blocks: [[a, b], [bᵀ, c]] with a and c symmetric.
// 3x3 blocks as explicit columns (c0, c1, c2): entry [row][column] is
// c{column}[row]. Plain vector arithmetic instead of WGSL matrix types, whose
// D3D12 lowering (naga to HLSL, FXC) gave different block congruences.
struct M3 {
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
}

fn m3_mul(a: M3, b: M3) -> M3 {
    return M3(a.c0 * b.c0.x + a.c1 * b.c0.y + a.c2 * b.c0.z,
              a.c0 * b.c1.x + a.c1 * b.c1.y + a.c2 * b.c1.z,
              a.c0 * b.c2.x + a.c1 * b.c2.y + a.c2 * b.c2.z);
}

fn m3_transpose(a: M3) -> M3 {
    return M3(vec3<f32>(a.c0.x, a.c1.x, a.c2.x), vec3<f32>(a.c0.y, a.c1.y, a.c2.y),
              vec3<f32>(a.c0.z, a.c1.z, a.c2.z));
}

fn m3_add(a: M3, b: M3) -> M3 {
    return M3(a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2);
}

fn m3_sub(a: M3, b: M3) -> M3 {
    return M3(a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2);
}

fn m3_scale(s: f32, a: M3) -> M3 {
    return M3(s * a.c0, s * a.c1, s * a.c2);
}

fn sym6_from_blocks(a: M3, b: M3, c: M3) -> Sym6 {
    var m: Sym6;
    m.m00 = a.c0.x;
    m.m01 = a.c1.x;
    m.m02 = a.c2.x;
    m.m03 = b.c0.x;
    m.m04 = b.c1.x;
    m.m05 = b.c2.x;
    m.m11 = a.c1.y;
    m.m12 = a.c2.y;
    m.m13 = b.c0.y;
    m.m14 = b.c1.y;
    m.m15 = b.c2.y;
    m.m22 = a.c2.z;
    m.m23 = b.c0.z;
    m.m24 = b.c1.z;
    m.m25 = b.c2.z;
    m.m33 = c.c0.x;
    m.m34 = c.c1.x;
    m.m35 = c.c2.x;
    m.m44 = c.c1.y;
    m.m45 = c.c2.y;
    m.m55 = c.c2.z;
    return m;
}

fn sym6_block_rotation(m: Sym6) -> M3 {
    return M3(vec3<f32>(m.m00, m.m01, m.m02), vec3<f32>(m.m01, m.m11, m.m12),
              vec3<f32>(m.m02, m.m12, m.m22));
}

fn sym6_block_cross(m: Sym6) -> M3 {
    return M3(vec3<f32>(m.m03, m.m13, m.m23), vec3<f32>(m.m04, m.m14, m.m24),
              vec3<f32>(m.m05, m.m15, m.m25));
}

fn sym6_block_translation(m: Sym6) -> M3 {
    return M3(vec3<f32>(m.m33, m.m34, m.m35), vec3<f32>(m.m34, m.m44, m.m45),
              vec3<f32>(m.m35, m.m45, m.m55));
}

// Every entry divided by root[row] · root[column] (low: 0..3, high: 3..6).
fn sym6_equilibrate(m: Sym6, low: vec3<f32>, high: vec3<f32>) -> Sym6 {
    var e: Sym6;
    e.m00 = m.m00 / (low.x * low.x);
    e.m01 = m.m01 / (low.x * low.y);
    e.m02 = m.m02 / (low.x * low.z);
    e.m03 = m.m03 / (low.x * high.x);
    e.m04 = m.m04 / (low.x * high.y);
    e.m05 = m.m05 / (low.x * high.z);
    e.m11 = m.m11 / (low.y * low.y);
    e.m12 = m.m12 / (low.y * low.z);
    e.m13 = m.m13 / (low.y * high.x);
    e.m14 = m.m14 / (low.y * high.y);
    e.m15 = m.m15 / (low.y * high.z);
    e.m22 = m.m22 / (low.z * low.z);
    e.m23 = m.m23 / (low.z * high.x);
    e.m24 = m.m24 / (low.z * high.y);
    e.m25 = m.m25 / (low.z * high.z);
    e.m33 = m.m33 / (high.x * high.x);
    e.m34 = m.m34 / (high.x * high.y);
    e.m35 = m.m35 / (high.x * high.z);
    e.m44 = m.m44 / (high.y * high.y);
    e.m45 = m.m45 / (high.y * high.z);
    e.m55 = m.m55 / (high.z * high.z);
    return e;
}

// The packed upper-triangle sums (row-major) as a matrix.
fn sym6_from_sums(s: array<f32, 27>) -> Sym6 {
    var sums = s;
    var m: Sym6;
    m.m00 = sums[0];
    m.m01 = sums[1];
    m.m02 = sums[2];
    m.m03 = sums[3];
    m.m04 = sums[4];
    m.m05 = sums[5];
    m.m11 = sums[6];
    m.m12 = sums[7];
    m.m13 = sums[8];
    m.m14 = sums[9];
    m.m15 = sums[10];
    m.m22 = sums[11];
    m.m23 = sums[12];
    m.m24 = sums[13];
    m.m25 = sums[14];
    m.m33 = sums[15];
    m.m34 = sums[16];
    m.m35 = sums[17];
    m.m44 = sums[18];
    m.m45 = sums[19];
    m.m55 = sums[20];
    return m;
}

// The pivots of the centered system, equilibrated to a unit diagonal (so the
// guard is independent of the object's size), must exceed this f32
// resolution (`GPU_DEGENERACY_TOLERANCE_FLOOR`).
const PLANE_PIVOT_FLOOR: f32 = 1.0e-6;

fn plane_fail(code: u32) -> bool {
    fail(code, 0u);
    stop_dispatches();
    return false;
}

// [c]× as columns.
fn cross_matrix(c: vec3<f32>) -> M3 {
    return M3(vec3<f32>(0.0, c.z, -c.y), vec3<f32>(-c.z, 0.0, c.x),
                       vec3<f32>(c.y, -c.x, 0.0));
}

// Thread 0: the damped point-to-plane update from the centered sums (see
// above); writes the update quaternion and translation, and |ω| in v[3].w.
// The CPU's rank test compares the extreme eigenvalues of A = N A' Nᵀ. Its
// largest is computed from A; its smallest as 1 / the largest of
// A⁻¹ = N⁻ᵀ A'⁻¹ N⁻¹, which f32 resolves even where A (far from the
// origin) is too ill-conditioned for a direct f32 eigensolve. Everything
// runs in registers (unrolled `Sym6` helpers).
fn solve_plane(s: array<f32, 27>) -> bool {
    if params.plane_solve != 0u {
        return solve_plane_centred(s);
    }
    var sums = s;
    // The CPU's rows are (p × n / u, n) with unknowns (u ω, t): the
    // rotation-rotation sums scale by 1/u², the mixed sums, the rotation
    // right-hand side and the mean by 1/u. Powers of two, so exact (u = 1
    // leaves every value as it was).
    let unit = params.inverse_length_unit;
    sums[0u] = plane_opaque(plane_opaque(sums[0u] * unit) * unit);
    sums[1u] = plane_opaque(plane_opaque(sums[1u] * unit) * unit);
    sums[2u] = plane_opaque(plane_opaque(sums[2u] * unit) * unit);
    sums[6u] = plane_opaque(plane_opaque(sums[6u] * unit) * unit);
    sums[7u] = plane_opaque(plane_opaque(sums[7u] * unit) * unit);
    sums[11u] = plane_opaque(plane_opaque(sums[11u] * unit) * unit);
    sums[3u] = plane_opaque(sums[3u] * unit);
    sums[4u] = plane_opaque(sums[4u] * unit);
    sums[5u] = plane_opaque(sums[5u] * unit);
    sums[8u] = plane_opaque(sums[8u] * unit);
    sums[9u] = plane_opaque(sums[9u] * unit);
    sums[10u] = plane_opaque(sums[10u] * unit);
    sums[12u] = plane_opaque(sums[12u] * unit);
    sums[13u] = plane_opaque(sums[13u] * unit);
    sums[14u] = plane_opaque(sums[14u] * unit);
    sums[21u] = plane_opaque(sums[21u] * unit);
    sums[22u] = plane_opaque(sums[22u] * unit);
    sums[23u] = plane_opaque(sums[23u] * unit);
    let mean = states[reg].v[4].xyz;
    let c = vec3<f32>(plane_opaque(mean.x * unit), plane_opaque(mean.y * unit),
                      plane_opaque(mean.z * unit));
    let centered = sym6_from_sums(sums);
    let right_low = vec3<f32>(sums[21], sums[22], sums[23]);
    let right_high = vec3<f32>(sums[24], sums[25], sums[26]);
    let centered_scale = sym6_scale(centered);
    if !(centered_scale > 0.0 && centered_scale <= F32_MAXIMUM) {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    // D = diag(√A'ᵢᵢ); a zero diagonal entry leaves a direction
    // unconstrained, which the CPU's rank test rejects as well.
    let diagonal_low = vec3<f32>(centered.m00, centered.m11, centered.m22);
    let diagonal_high = vec3<f32>(centered.m33, centered.m44, centered.m55);
    if !(all(diagonal_low > vec3<f32>(0.0)) && all(diagonal_high > vec3<f32>(0.0))) {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    let root_low = sqrt(diagonal_low);
    let root_high = sqrt(diagonal_high);
    // A'⁻¹ = D⁻¹ E⁻¹ D⁻¹, E = D⁻¹ A' D⁻¹ (unit diagonal), with the f32
    // pivot floor on E.
    let equilibrated = sym6_inverse(sym6_equilibrate(centered, root_low, root_high),
                                    PLANE_PIVOT_FLOOR);
    if !equilibrated.ok {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    let inverse = sym6_equilibrate(equilibrated.inverse, root_low, root_high);
    // K = N⁻ᵀ A'⁻¹ N⁻¹ with N⁻¹ = [[I, -C], [0, I]], C = [c]×, and A'⁻¹ =
    // [[X, Y], [Yᵀ, Z]]: K = [[X, Y - X C], [C X + Yᵀ, -(C X + Yᵀ) C + C Y + Z]].
    let cm = cross_matrix(c);
    let x = sym6_block_rotation(inverse);
    let y = sym6_block_cross(inverse);
    let z = sym6_block_translation(inverse);
    let lower = m3_add(m3_mul(cm, x), m3_transpose(y));
    let k = sym6_from_blocks(x, m3_sub(y, m3_mul(x, cm)),
                             m3_sub(m3_add(m3_mul(cm, y), z), m3_mul(lower, cm)));
    // A = N A' Nᵀ with N = [[I, C], [0, I]] and A' = [[P, Q], [Qᵀ, S]]:
    // A = [[P + C Qᵀ + Q Cᵀ + C S Cᵀ, Q + C S], [., S]] (Cᵀ = -C).
    let p = sym6_block_rotation(centered);
    let q = sym6_block_cross(centered);
    let t = sym6_block_translation(centered);
    let cq = m3_mul(cm, m3_transpose(q));
    let a = sym6_from_blocks(
        m3_sub(m3_add(m3_add(p, cq), m3_transpose(cq)), m3_mul(m3_mul(cm, t), cm)),
        m3_add(q, m3_mul(cm, t)),
        t,
    );
    let scale = sym6_scale(a);
    if !(scale > 0.0 && scale <= F32_MAXIMUM) {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    // The test: smallest <= largest * tolerance with smallest = 1 / the
    // largest eigenvalue of K, i.e. 1 <= λmax(A) λmax(K) tolerance. Both
    // matrices are positive semidefinite, so each λmax lies between its
    // largest diagonal entry and its trace: the eigensolves only run when
    // those bounds leave the outcome open.
    let tolerance = params.rank_tolerance;
    let upper = sym6_trace(a) * sym6_trace(k) * tolerance;
    // A K flushed to zero takes the eigensolve path (and fails there).
    if !(upper < 1.0 && sym6_trace(k) > 0.0) {
        if 1.0 <= sym6_largest_diagonal(a) * sym6_largest_diagonal(k) * tolerance {
            return plane_fail(ERROR_DEGENERATE_PLANE);
        }
        let largest = sym6_largest_eigenvalue(a);
        let inverse_largest = sym6_largest_eigenvalue(k);
        if largest < 0.0 || inverse_largest < 0.0 {
            return plane_fail(ERROR_SOLVE);
        }
        if !(inverse_largest > 0.0) || 1.0 <= inverse_largest * largest * tolerance {
            return plane_fail(ERROR_DEGENERATE_PLANE);
        }
    }
    // The damped centered system G = A' + λ N⁻¹N⁻ᵀ, with
    // N⁻¹N⁻ᵀ = [[(1 + |c|²) I - c cᵀ, -C], [C, I]] (upper right -C).
    let damping = params.damping * scale;
    let identity = M3(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
                      vec3<f32>(0.0, 0.0, 1.0));
    let outer = M3(c * c.x, c * c.y, c * c.z);
    let g = sym6_from_blocks(
        m3_add(p, m3_scale(damping, m3_sub(m3_scale(1.0 + dot(c, c), identity), outer))),
        m3_sub(q, m3_scale(damping, cm)),
        m3_add(t, m3_scale(damping, identity)),
    );
    // Solved equilibrated, (D⁻¹ G D⁻¹) u = D⁻¹ b' with x' = D⁻¹ u, and the
    // CPU's relative pivot floor. (The CPU checks the pivots of A + λI;
    // once the rank test passed, neither floor is reached.)
    let system = sym6_equilibrate(g, root_low, root_high);
    let solved = sym6_solve(system, right_low / root_low, right_high / root_high,
                            tolerance * sym6_scale(system));
    if !solved.ok {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    // x = N⁻ᵀ x': u ω = ω', t = c × ω' + t' (c and ω' both in the scaled
    // frame, so their product is unscaled), then ω = ω' / u.
    let scaled_omega = solved.low / root_low;
    let translation = cross(c, scaled_omega) + solved.high / root_high;
    let omega = vec3<f32>(plane_opaque(scaled_omega.x * unit), plane_opaque(scaled_omega.y * unit),
                          plane_opaque(scaled_omega.z * unit));
    let magnitude = max(max(abs(omega.x), abs(omega.y)), max(max(abs(omega.z), abs(translation.x)),
                        max(abs(translation.y), abs(translation.z))));
    if !(magnitude <= F32_MAXIMUM) {
        return plane_fail(ERROR_UNREPRESENTABLE);
    }
    let angle = length(omega);
    if length(translation) > params.maximum_translation_step
        || angle > params.maximum_rotation_step {
        return plane_fail(ERROR_TRUST_REGION);
    }
    // The CPU's `Quat::from_axis_angle(ω / |ω|, |ω|)`.
    var rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if angle > 0.0 {
        let half = 0.5 * angle;
        let trig = precise_sin_cos(half);
        rotation = vec4<f32>(normalize(omega) * trig.x, trig.y);
    }
    states[reg].v[2] = rotation;
    states[reg].v[3] = vec4<f32>(translation, angle);
    return true;
}

// 2^k with 4^k <= d < 4^(k+1), for a positive normal f32 d (the caller
// rejects zero; subnormal sums flush to zero on the GPU).
fn power_of_two_root(d: f32) -> f32 {
    let exponent = i32((bitcast<u32>(d) >> 23u) & 0xffu) - 127;
    // An arithmetic shift: floor(exponent / 2) in [-63, 63].
    return bitcast<f32>(u32(127 + (exponent >> 1u)) << 23u);
}

// Thread 0, `PointToPlaneSolve::V2CentredRows`: the system of the rows
// ((p - c) × n, n) about the weighted mean c, its columns divided by the
// powers of two s_j with s_j² <= A'_jj < 4 s_j² (exact), E = S⁻¹ A' S⁻¹. The
// rank test, the damping λ max|E| and the pivot floor act on E, as on the
// CPU; the solution maps back as ω = ω' / s and the update rotates about c:
// t = t' / s - (R c - c), with R the update's quaternion.
fn solve_plane_centred(s: array<f32, 27>) -> bool {
    var sums = s;
    let c = states[reg].v[4].xyz;
    let centered = sym6_from_sums(s);
    let right_low = vec3<f32>(sums[21], sums[22], sums[23]);
    let right_high = vec3<f32>(sums[24], sums[25], sums[26]);
    let diagonal_low = vec3<f32>(centered.m00, centered.m11, centered.m22);
    let diagonal_high = vec3<f32>(centered.m33, centered.m44, centered.m55);
    if !(all(diagonal_low > vec3<f32>(0.0)) && all(diagonal_high > vec3<f32>(0.0))
        && all(diagonal_low <= vec3<f32>(F32_MAXIMUM))
        && all(diagonal_high <= vec3<f32>(F32_MAXIMUM))) {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    let root_low = vec3<f32>(power_of_two_root(diagonal_low.x),
                             power_of_two_root(diagonal_low.y),
                             power_of_two_root(diagonal_low.z));
    let root_high = vec3<f32>(power_of_two_root(diagonal_high.x),
                              power_of_two_root(diagonal_high.y),
                              power_of_two_root(diagonal_high.z));
    let e = sym6_equilibrate(centered, root_low, root_high);
    let scale = sym6_scale(e);
    if !(scale > 0.0 && scale <= F32_MAXIMUM) {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    // The CPU's test smallest <= largest * tolerance on the eigenvalues of
    // E, with smallest = 1 / λmax(E⁻¹) (see `solve_plane`).
    let inverted = sym6_inverse(e, PLANE_PIVOT_FLOOR);
    if !inverted.ok {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    let k = inverted.inverse;
    let tolerance = params.rank_tolerance;
    let upper = sym6_trace(e) * sym6_trace(k) * tolerance;
    if !(upper < 1.0 && sym6_trace(k) > 0.0) {
        if 1.0 <= sym6_largest_diagonal(e) * sym6_largest_diagonal(k) * tolerance {
            return plane_fail(ERROR_DEGENERATE_PLANE);
        }
        let largest = sym6_largest_eigenvalue(e);
        let inverse_largest = sym6_largest_eigenvalue(k);
        if largest < 0.0 || inverse_largest < 0.0 {
            return plane_fail(ERROR_SOLVE);
        }
        if !(inverse_largest > 0.0) || 1.0 <= inverse_largest * largest * tolerance {
            return plane_fail(ERROR_DEGENERATE_PLANE);
        }
    }
    let damping = params.damping * scale;
    var g = e;
    g.m00 += damping;
    g.m11 += damping;
    g.m22 += damping;
    g.m33 += damping;
    g.m44 += damping;
    g.m55 += damping;
    let solved = sym6_solve(g, right_low / root_low, right_high / root_high,
                            tolerance * scale);
    if !solved.ok {
        return plane_fail(ERROR_DEGENERATE_PLANE);
    }
    let omega = solved.low / root_low;
    let centred_translation = solved.high / root_high;
    let magnitude = max(max(abs(omega.x), abs(omega.y)),
                        max(max(abs(omega.z), abs(centred_translation.x)),
                            max(abs(centred_translation.y), abs(centred_translation.z))));
    if !(magnitude <= F32_MAXIMUM) {
        return plane_fail(ERROR_UNREPRESENTABLE);
    }
    let angle = length(omega);
    var rotation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if angle > 0.0 {
        let half = 0.5 * angle;
        let trig = precise_sin_cos(half);
        rotation = vec4<f32>(normalize(omega) * trig.x, trig.y);
    }
    let translation = centred_translation - rotate_delta(rotation, c);
    let translation_magnitude = max(max(abs(translation.x), abs(translation.y)),
                                    abs(translation.z));
    if !(translation_magnitude <= F32_MAXIMUM) {
        return plane_fail(ERROR_UNREPRESENTABLE);
    }
    if length(translation) > params.maximum_translation_step
        || angle > params.maximum_rotation_step {
        return plane_fail(ERROR_TRUST_REGION);
    }
    states[reg].v[2] = rotation;
    states[reg].v[3] = vec4<f32>(translation, angle);
    return true;
}

// w · (n · (update(p) - q))² on the fixed pairs, with
// n · (R p + t - q) = n · (R p - p) + n · t + d.
fn plane_residual_term(i: u32, key: u32, rotation: vec4<f32>, translation: vec3<f32>) -> f32 {
    let w = robust_weight(bitcast<f32>(key));
    let entry = plane[i];
    let p = queries[i].xyz;
    let r = dot(rotate_delta(rotation, p), entry.xyz) + dot(translation, entry.xyz) + entry.w;
    return w * r * r;
}

@compute @workgroup_size(256)
fn moments_b_plane(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u) {
        return;
    }
    let mean_p = states[reg].v[4].xyz;
    var sums: array<f32, 27>;
    for (var column = 0u; column < 27u; column += 1u) {
        sums[column] = 0.0;
    }
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_plane(&sums, i, key, mean_p);
        }
    }
    var totals = workgroup_sum_plane(sums, local);
    if local == 0u {
        for (var column = 0u; column < 27u; column += 1u) {
            partials[workgroup_id.x * STRIDE + column] = totals[column];
        }
    }
}

@compute @workgroup_size(256)
fn solve_plane_pass(@builtin(local_invocation_index) local: u32) {
    enter(0u);
    if uniform_flag_of(local, halted()) {
        return;
    }
    var sums: array<f32, 27>;
    for (var column = 0u; column < 27u; column += 1u) {
        sums[column] = reduce_column(column, STRIDE, local);
    }
    if local == 0u {
        let _solved = solve_plane(sums);
    }
}

@compute @workgroup_size(256)
fn residual_plane(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(0u);
    if uniform_flag_of(local, states[reg].u[U_ERROR] != 0u) {
        return;
    }
    let rotation = states[reg].v[2];
    let translation = states[reg].v[3].xyz;
    var sum = 0.0;
    for (var i = workgroup_id.x * 256u + local; i < reg_end; i += params.groups * 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            sum += plane_residual_term(i, key, rotation, translation);
        }
    }
    let total = workgroup_sum(sum, local);
    if local == 0u {
        partials[workgroup_id.x * STRIDE] = total;
    }
}

// `iteration_fused` for point-to-plane (after `plane_normals`).
@compute @workgroup_size(256)
fn iteration_fused_plane(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    // One workgroup per registration of the batch.
    enter(workgroup_id.x);
    if uniform_flag_of(local, halted()) {
        park_queries(local);
        return;
    }
    // All samples are either accepted or rejected. Count only rejections and
    // missing normals, using two histogram bins before rank selection resets them.
    if local < 2u {
        atomicStore(&local_bins[local], 0u);
    }
    workgroupBarrier();
    var rejected = 0u;
    var missing = 0u;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = plane_key(i);
        keys[i] = key.x;
        rejected += select(0u, 1u, key.x == REJECTED);
        missing += key.y;
    }
    if rejected != 0u {
        atomicAdd(&local_bins[0], rejected);
    }
    if missing != 0u {
        atomicAdd(&local_bins[1], missing);
    }
    workgroupBarrier();
    var failed = false;
    if local == 0u {
        states[reg].u[U_CANDIDATES] = (reg_end - reg_base) - atomicLoad(&local_bins[0]);
        states[reg].u[U_MISSING] = atomicLoad(&local_bins[1]);
        failed = !begin_selection(0u);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    fused_select(local);
    var a = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_a(&a, i, key);
        }
    }
    let sums_a = workgroup_sum_a(a, local);
    if local == 0u {
        failed = !conclude_a(sums_a);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    let mean_p = states[reg].v[4].xyz;
    var b: array<f32, 27>;
    for (var column = 0u; column < 27u; column += 1u) {
        b[column] = 0.0;
    }
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_plane(&b, i, key, mean_p);
        }
    }
    let sums_b = workgroup_sum_plane(b, local);
    if local == 0u {
        failed = !solve_plane(sums_b);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    let fit_rotation = states[reg].v[2];
    let fit_translation = states[reg].v[3].xyz;
    var residual = 0.0;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            residual += plane_residual_term(i, key, fit_rotation, fit_translation);
        }
    }
    let total = workgroup_sum(residual, local);
    if local == 0u {
        conclude_iteration(total);
    }
    if uniform_flag_of(local, states[reg].u[U_DONE] != 0u) {
        park_queries(local);
        return;
    }
    let rotation = states[reg].v[0];
    let translation = states[reg].v[1].xyz;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        queries[i] = vec4<f32>(rotate(rotation, source[i].xyz) + translation, WARM_QUERY);
    }
}

// The rigid gate of sample i: (d² bits, or REJECTED; 0 missing normals).
fn rigid_key(i: u32) -> vec2<u32> {
    let distance_squared = max(projections[i].w, 0.0);
    if sqrt(distance_squared) <= params.maximum_distance {
        return vec2<u32>(bitcast<u32>(distance_squared), 0u);
    }
    return vec2<u32>(REJECTED, 0u);
}

// The final pass of fused runs, one workgroup per registration of the
// batch, after the closest points (and `plane_normals`), bound with the
// final-pass parameters: the gate, the trimmed selection, the robust
// moments and RMS, the two median ranks (point-to-surface runs), and the
// final statistics. It replaces the multi-dispatch final pass (about 60
// dependent dispatches) with one.
@compute @workgroup_size(256)
fn final_fused(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    enter(workgroup_id.x);
    if uniform_flag_of(local, halted()) {
        return;
    }
    var count = 0u;
    var missing = 0u;
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        var key: vec2<u32>;
        if PLANE != 0u {
            key = plane_key(i);
        } else {
            key = rigid_key(i);
        }
        keys[i] = key.x;
        count += select(0u, 1u, key.x != REJECTED);
        missing += key.y;
    }
    let candidates = workgroup_sum_u32(count, local);
    let missing_total = workgroup_sum_u32(missing, local);
    var failed = false;
    if local == 0u {
        states[reg].u[U_CANDIDATES] = candidates;
        states[reg].u[U_MISSING] = missing_total;
        failed = !begin_selection(0u);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    fused_select(local);
    var a = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i = reg_base + local; i < reg_end; i += 256u) {
        let key = keys[i];
        if is_retained(key, i) {
            accumulate_a(&a, i, key);
        }
    }
    let sums_a = workgroup_sum_a(a, local);
    if local == 0u {
        failed = !conclude_a(sums_a);
    }
    if uniform_flag_of(local, failed) {
        return;
    }
    if PLANE == 0u {
        // The median's two ranks (point-to-plane reports only the RMS).
        for (var mode = 1u; mode < 3u; mode += 1u) {
            if local == 0u {
                let _started = begin_selection(mode);
            }
            fused_select(local);
        }
    }
    if local == 0u {
        conclude_final();
    }
}
