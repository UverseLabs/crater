// Exact zero-area (collinear) triangle screen for the repair diagnosis
// (`MeshRepairDiagnostics::exact_degenerate_triangles`).
//
// One invocation classifies 16 consecutive triangles and writes one packed
// word, 2 bits per triangle:
//   0 = certainly not degenerate (one projection has a certified f32 sign),
//   1 = certainly degenerate (a repeated index, two equal positions, or all
//       three projections exactly zero by structure),
//   2 = undecided: the host runs the CPU's exact `collinear3`.
// The f32 filters are the ones of `gpu_mesh_repair.wgsl` (`si_bounds`), with
// the coordinate range checked on the raw bits so that a D3D12 subnormal
// flush can never turn a nonzero coordinate into a certified zero.

struct Params {
    triangle_count: u32,
    word_count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// f32 positions bound as raw bits.
@group(0) @binding(1) var<storage, read> positions: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read_write> classes: array<u32>;

const NONDEGENERATE: u32 = 0u;
const DEGENERATE: u32 = 1u;
const UNDECIDED: u32 = 2u;

var<private> undecided: bool;

fn point_bits(vertex: u32) -> vec3<u32> {
    return vec3<u32>(
        positions[3u * vertex],
        positions[3u * vertex + 1u],
        positions[3u * vertex + 2u],
    );
}

// Zero, or a magnitude in [2^-100, 2^30], decided on the bits: differences
// of such values are zero or normal, and every filter product stays finite.
fn in_range(bits: vec3<u32>) -> bool {
    let m = bits & vec3<u32>(0x7fffffffu);
    let ok = (m == vec3<u32>(0u)) | ((m >= vec3<u32>(0x0d800000u)) & (m <= vec3<u32>(0x4e800000u)));
    return all(ok);
}

// Sign of the CPU `orient2` (the exact sign of (a - c) x (b - c)). Exact
// zeros are recognized from equal coordinates; anything else the f32 error
// bound cannot decide sets `undecided`.
fn orient2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> i32 {
    if all(a == b) || all(a == c) || all(b == c) {
        return 0;
    }
    let zac = a == c;
    let zbc = b == c;
    if (zac.x || zbc.y) && (zac.y || zbc.x) {
        return 0;
    }
    let ac = a - c;
    let bc = b - c;
    let left = ac.x * bc.y;
    let right = ac.y * bc.x;
    let determinant = left - right;
    let permanent = abs(left) + abs(right);
    if permanent < 8.673617379884035e-19 {
        undecided = true;
        return 0;
    }
    let bound = permanent * 9.5367431640625e-7;
    if determinant > bound {
        return 1;
    }
    if determinant < -bound {
        return -1;
    }
    undecided = true;
    return 0;
}

fn classify(t: u32) -> u32 {
    let ia = triangles[3u * t];
    let ib = triangles[3u * t + 1u];
    let ic = triangles[3u * t + 2u];
    if ia == ib || ib == ic || ic == ia {
        return DEGENERATE;
    }
    let ab = point_bits(ia);
    let bb = point_bits(ib);
    let cb = point_bits(ic);
    if !(in_range(ab) && in_range(bb) && in_range(cb)) {
        return UNDECIDED;
    }
    let a = bitcast<vec3<f32>>(ab);
    let b = bitcast<vec3<f32>>(bb);
    let c = bitcast<vec3<f32>>(cb);
    if all(a == b) || all(b == c) || all(c == a) {
        return DEGENERATE;
    }
    undecided = false;
    // Not collinear as soon as one projection is certainly not.
    let s0 = orient2(a.xy, b.xy, c.xy);
    let s1 = orient2(a.xz, b.xz, c.xz);
    let s2 = orient2(a.yz, b.yz, c.yz);
    if s0 != 0 || s1 != 0 || s2 != 0 {
        return NONDEGENERATE;
    }
    return select(DEGENERATE, UNDECIDED, undecided);
}

@compute @workgroup_size(256)
fn degenerate_classify(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let word = (workgroup_id.y * workgroups.x + workgroup_id.x) * 256u + local;
    if word >= params.word_count {
        return;
    }
    let first = 16u * word;
    let end = min(first + 16u, params.triangle_count);
    var packed = 0u;
    for (var t = first; t < end; t = t + 1u) {
        packed = packed | (classify(t) << (2u * (t - first)));
    }
    classes[word] = packed;
}
