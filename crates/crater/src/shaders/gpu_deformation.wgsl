// Jacobi-preconditioned conjugate gradient for the harmonic deformation
// system of `PreparedMeshDeformation::deform`, in double-f32 so it reaches
// the CPU's f64 relative tolerance (1e-10 by default). Rows are the active
// free vertices; A = D - W over active neighbors. Per iteration:
//   spmv_dot    Ap and partial p . Ap
//   alpha_step  alpha = (r . z) / (p . Ap)
//   update      x += alpha p, r -= alpha Ap, partial |r|^2 and r . z
//   beta_step   convergence (|r|^2 <= tol^2), beta = (r . z)' / (r . z)
//   direction   p = z + beta p, with z = r / diag
// Up to 2048 row workgroups, `update_fused` and `direction_fused` instead
// reduce the previous stage's partials redundantly in every workgroup, so
// an iteration is three dispatches. A finished or failed run makes every
// later dispatch return at once.
struct Params {
    count: u32,
    groups: u32,
    zero: u32,
    _pad: u32,
    // tol^2 as double-f32.
    tolerance_squared: vec2<f32>,
    _pad2: vec2<f32>,
}

// Scalars as double-f32: rz, pap, alpha, beta, rr (xy each), flags.
struct State {
    rz: vec2<f32>,
    pap: vec2<f32>,
    alpha: vec2<f32>,
    beta: vec2<f32>,
    rr: vec2<f32>,
    done: u32,
    error: u32,
    iterations: u32,
    converged: u32,
    // r . z of the previous iteration, stable while `direction_fused` writes
    // the new one.
    rz_previous: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> columns: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> diagonal: array<vec2<f32>>;
// Double-f32 vec3 per row: [hi.xyz, lo.xyz] as two vec4.
@group(0) @binding(6) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> r: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> p: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> ap: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> partials: array<vec4<f32>>;
// Partials of the update stage in the fused iteration.
@group(0) @binding(11) var<storage, read_write> update_partials: array<vec4<f32>>;

// ---------------------------------------------------------- double-f32

// Intermediates pass through an XOR with a uniform zero: at least one
// driver reassociates float addition and otherwise zeroes TwoSum errors.
fn opaque(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    return vec2<f32>(s, opaque(opaque(a - opaque(s - v)) + opaque(b - v)));
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    return vec2<f32>(s, opaque(b - opaque(s - a)));
}

// a·b and its exact error without fma: naga lowers WGSL `fma` to HLSL
// `mad`, which D3D need not fuse (the error would be lost in browsers on
// Windows). Veltkamp's split into 12-bit halves, whose products are exact,
// and Dekker's error, on opaque intermediates.
fn split(a: f32) -> vec2<f32> {
    let c = opaque(4097.0 * a);
    let high = opaque(c - opaque(c - a));
    return vec2<f32>(high, opaque(a - high));
}

fn two_product(a: f32, b: f32) -> vec2<f32> {
    let product = opaque(a * b);
    let x = split(a);
    let y = split(b);
    let error = opaque(opaque(opaque(x.x * y.x - product) + x.x * y.y) + x.y * y.x)
        + x.y * y.y;
    return vec2<f32>(product, opaque(error));
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    return quick_two_sum(s.x, s.y + a.y + b.y);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let product = two_product(a.x, b.x);
    return quick_two_sum(product.x, product.y + (a.x * b.y + a.y * b.x));
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q = a.x / b.x;
    let remainder = df_add(a, -df_mul(vec2<f32>(q, 0.0), b));
    return quick_two_sum(q, (remainder.x + remainder.y) / b.x);
}

fn df_less_equal(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y <= b.y);
}

struct V {
    x: vec2<f32>,
    y: vec2<f32>,
    z: vec2<f32>,
}

fn load(buffer_hi: vec4<f32>, buffer_lo: vec4<f32>) -> V {
    return V(vec2<f32>(buffer_hi.x, buffer_lo.x), vec2<f32>(buffer_hi.y, buffer_lo.y),
             vec2<f32>(buffer_hi.z, buffer_lo.z));
}

fn v_hi(v: V) -> vec4<f32> {
    return vec4<f32>(v.x.x, v.y.x, v.z.x, 0.0);
}

fn v_lo(v: V) -> vec4<f32> {
    return vec4<f32>(v.x.y, v.y.y, v.z.y, 0.0);
}

fn v_add(a: V, b: V) -> V {
    return V(df_add(a.x, b.x), df_add(a.y, b.y), df_add(a.z, b.z));
}

fn v_scale(a: V, s: vec2<f32>) -> V {
    return V(df_mul(a.x, s), df_mul(a.y, s), df_mul(a.z, s));
}

fn v_dot(a: V, b: V) -> vec2<f32> {
    return df_add(df_add(df_mul(a.x, b.x), df_mul(a.y, b.y)), df_mul(a.z, b.z));
}

fn row(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

// ---------------------------------------------------------- reductions

var<workgroup> scratch: array<vec4<f32>, 256>;
var<workgroup> halted_flag: u32;

// Whether the run stopped, uniformly (call in uniform control flow).
fn uniform_halted(local: u32) -> bool {
    if local == 0u {
        halted_flag = state.done | state.error;
    }
    return workgroupUniformLoad(&halted_flag) != 0u;
}

var<workgroup> total_sum: vec4<f32>;

// Sums two double-f32 values per thread over the workgroup. The total is
// read uniformly, so callers may branch on it before later barriers (FXC
// rejects barriers after a branch on a plain workgroup-memory read).
fn workgroup_sum(value: vec4<f32>, local: u32) -> vec4<f32> {
    scratch[local] = value;
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if local < stride {
            let a = scratch[local];
            let b = scratch[local + stride];
            scratch[local] = vec4<f32>(df_add(a.xy, b.xy), df_add(a.zw, b.zw));
        }
    }
    workgroupBarrier();
    if local == 0u {
        total_sum = scratch[0];
    }
    return workgroupUniformLoad(&total_sum);
}

// Sums every workgroup's partial (two double-f32 values) in one workgroup.
fn reduce_partials(local: u32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var group = local; group < params.groups; group += 256u) {
        let value = partials[group];
        sum = vec4<f32>(df_add(sum.xy, value.xy), df_add(sum.zw, value.zw));
    }
    return workgroup_sum(sum, local);
}

// ---------------------------------------------------------- kernels

@compute @workgroup_size(256)
fn spmv_dot(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if uniform_halted(local) {
        return;
    }
    let i = row(workgroup_id, workgroups, local);
    var dot = vec2<f32>(0.0);
    if i < params.count {
        let pi = load(p[2u * i], p[2u * i + 1u]);
        var value = v_scale(pi, diagonal[i]);
        for (var k = offsets[i]; k < offsets[i + 1u]; k += 1u) {
            let j = columns[k];
            let pj = load(p[2u * j], p[2u * j + 1u]);
            value = v_add(value, v_scale(pj, -weights[k]));
        }
        ap[2u * i] = v_hi(value);
        ap[2u * i + 1u] = v_lo(value);
        dot = v_dot(pi, value);
    }
    let total = workgroup_sum(vec4<f32>(dot, 0.0, 0.0), local);
    if local == 0u {
        partials[workgroup_id.x + workgroup_id.y * workgroups.x] = total;
    }
}

@compute @workgroup_size(256)
fn alpha_step(@builtin(local_invocation_index) local: u32) {
    if uniform_halted(local) {
        return;
    }
    let total = reduce_partials(local);
    if local == 0u {
        let pap = total.xy;
        if !(pap.x > 0.0) {
            state.error = 1u;
            return;
        }
        state.pap = pap;
        state.alpha = df_div(state.rz, pap);
    }
}

@compute @workgroup_size(256)
fn update(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if uniform_halted(local) {
        return;
    }
    let i = row(workgroup_id, workgroups, local);
    var sums = vec4<f32>(0.0);
    if i < params.count {
        let alpha = state.alpha;
        let pi = load(p[2u * i], p[2u * i + 1u]);
        let api = load(ap[2u * i], ap[2u * i + 1u]);
        let xi = v_add(load(x[2u * i], x[2u * i + 1u]), v_scale(pi, alpha));
        let ri = v_add(load(r[2u * i], r[2u * i + 1u]), v_scale(api, -alpha));
        x[2u * i] = v_hi(xi);
        x[2u * i + 1u] = v_lo(xi);
        r[2u * i] = v_hi(ri);
        r[2u * i + 1u] = v_lo(ri);
        let d = diagonal[i];
        let zi = V(df_div(ri.x, d), df_div(ri.y, d), df_div(ri.z, d));
        sums = vec4<f32>(v_dot(ri, ri), v_dot(ri, zi));
    }
    let total = workgroup_sum(sums, local);
    if local == 0u {
        partials[workgroup_id.x + workgroup_id.y * workgroups.x] = total;
    }
}

@compute @workgroup_size(256)
fn beta_step(@builtin(local_invocation_index) local: u32) {
    if uniform_halted(local) {
        return;
    }
    let total = reduce_partials(local);
    if local == 0u {
        state.iterations += 1u;
        state.rr = total.xy;
        if df_less_equal(total.xy, params.tolerance_squared) {
            state.done = 1u;
            state.converged = 1u;
            return;
        }
        let rz = total.zw;
        if !(rz.x > 0.0) {
            state.error = 1u;
            return;
        }
        state.beta = df_div(rz, state.rz);
        state.rz = rz;
    }
}

@compute @workgroup_size(256)
fn direction(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if uniform_halted(local) {
        return;
    }
    let i = row(workgroup_id, workgroups, local);
    if i < params.count {
        let d = diagonal[i];
        let ri = load(r[2u * i], r[2u * i + 1u]);
        let zi = V(df_div(ri.x, d), df_div(ri.y, d), df_div(ri.z, d));
        let pi = v_add(zi, v_scale(load(p[2u * i], p[2u * i + 1u]), state.beta));
        p[2u * i] = v_hi(pi);
        p[2u * i + 1u] = v_lo(pi);
    }
}

// ------------------------------------------------------ fused iteration

fn reduce_update_partials(local: u32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var group = local; group < params.groups; group += 256u) {
        let value = update_partials[group];
        sum = vec4<f32>(df_add(sum.xy, value.xy), df_add(sum.zw, value.zw));
    }
    return workgroup_sum(sum, local);
}

var<workgroup> stage_flag: u32;

// alpha from the spmv partials (every workgroup the same), then `update`.
@compute @workgroup_size(256)
fn update_fused(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if uniform_halted(local) {
        return;
    }
    let pap = reduce_partials(local).xy;
    let first = workgroup_id.x == 0u && workgroup_id.y == 0u;
    if !(pap.x > 0.0) {
        if first && local == 0u {
            state.error = 1u;
        }
        return;
    }
    let alpha = df_div(state.rz, pap);
    if first && local == 0u {
        state.pap = pap;
        state.alpha = alpha;
        state.rz_previous = state.rz;
    }
    let i = row(workgroup_id, workgroups, local);
    var sums = vec4<f32>(0.0);
    if i < params.count {
        let pi = load(p[2u * i], p[2u * i + 1u]);
        let api = load(ap[2u * i], ap[2u * i + 1u]);
        let xi = v_add(load(x[2u * i], x[2u * i + 1u]), v_scale(pi, alpha));
        let ri = v_add(load(r[2u * i], r[2u * i + 1u]), v_scale(api, -alpha));
        x[2u * i] = v_hi(xi);
        x[2u * i + 1u] = v_lo(xi);
        r[2u * i] = v_hi(ri);
        r[2u * i + 1u] = v_lo(ri);
        let d = diagonal[i];
        let zi = V(df_div(ri.x, d), df_div(ri.y, d), df_div(ri.z, d));
        sums = vec4<f32>(v_dot(ri, ri), v_dot(ri, zi));
    }
    let total = workgroup_sum(sums, local);
    if local == 0u {
        update_partials[workgroup_id.x + workgroup_id.y * workgroups.x] = total;
    }
}

// Convergence and beta from the update partials (every workgroup the same;
// workgroup 0 records them), then `direction`.
@compute @workgroup_size(256)
fn direction_fused(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if uniform_halted(local) {
        return;
    }
    let total = reduce_update_partials(local);
    let first = workgroup_id.x == 0u && workgroup_id.y == 0u;
    let converged = df_less_equal(total.xy, params.tolerance_squared);
    let rz = total.zw;
    if first && local == 0u {
        state.iterations += 1u;
        state.rr = total.xy;
        if converged {
            state.done = 1u;
            state.converged = 1u;
        } else if !(rz.x > 0.0) {
            state.error = 1u;
        } else {
            state.beta = df_div(rz, state.rz_previous);
            state.rz = rz;
        }
    }
    if converged || !(rz.x > 0.0) {
        return;
    }
    let beta = df_div(rz, state.rz_previous);
    let i = row(workgroup_id, workgroups, local);
    if i < params.count {
        let d = diagonal[i];
        let ri = load(r[2u * i], r[2u * i + 1u]);
        let zi = V(df_div(ri.x, d), df_div(ri.y, d), df_div(ri.z, d));
        let pi = v_add(zi, v_scale(load(p[2u * i], p[2u * i + 1u]), beta));
        p[2u * i] = v_hi(pi);
        p[2u * i + 1u] = v_lo(pi);
    }
}
