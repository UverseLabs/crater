// One smoothing pass of `PreparedMeshSmoothing::smooth_positions` per
// dispatch, with every policy: Laplacian or Taubin relaxation (REVERSE picks
// the Taubin reverse relaxation), uniform or inverse-distance targets over
// the sorted neighbor rows, and per-vertex Free / Fixed / FeatureTangent
// constraints. f32 arithmetic in the CPU's operation order.
//
// With a convergence threshold, each pass records its largest vertex step
// and `check_iteration` ends the run once an iteration's step is at most the
// threshold; later passes then copy positions through, so the ping-pong
// buffers stay consistent and the final positions are always in the last
// pass's output.
struct Params {
    count: u32,
    measure: u32,
    passes_per_iteration: u32,
    weighting_inverse: u32,
    forward_relaxation: f32,
    reverse_relaxation: f32,
    minimum_opposition: f32,
    threshold: f32,
    // The end of row v is at v + row_ends in the offsets: 1 when rows follow
    // each other, and the vertex count when their ends are a list of their own.
    row_ends: u32,
}

// done, completed iterations, completed passes, converged, step bits,
// maximum step bits.
struct State {
    done: u32,
    iterations: u32,
    passes: u32,
    converged: u32,
    step: atomic<u32>,
    maximum_step: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> current: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> next: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> neighbors: array<u32>;
@group(0) @binding(5) var<storage, read> feature_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> feature_neighbors: array<u32>;
// 0 free, 1 fixed, 2 feature tangent.
@group(0) @binding(7) var<storage, read> constraints: array<u32>;
@group(0) @binding(8) var<storage, read_write> state: State;

// Tight xyz copy of the final positions for the download.
@group(0) @binding(9) var<storage, read_write> packed: array<f32>;


override REVERSE: u32 = 0u;

// glam's normalize_or_zero: multiply by the reciprocal length when finite.
fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let reciprocal = 1.0 / sqrt(dot(v, v));
    if reciprocal > 0.0 && reciprocal <= 3.402823466e+38 {
        return v * reciprocal;
    }
    return vec3<f32>(0.0);
}

fn feature_tangent(position: vec3<f32>, vertex: u32) -> vec3<f32> {
    let first = feature_offsets[vertex];
    let end = feature_offsets[vertex + params.row_ends];
    if end - first == 1u {
        return normalize_or_zero(current[feature_neighbors[first]].xyz - position);
    }
    if end - first == 2u {
        let a = current[feature_neighbors[first]].xyz;
        let b = current[feature_neighbors[first + 1u]].xyz;
        let first_direction = normalize_or_zero(a - position);
        let second_direction = normalize_or_zero(b - position);
        if all(first_direction == vec3<f32>(0.0)) || all(second_direction == vec3<f32>(0.0))
            || -dot(first_direction, second_direction) < params.minimum_opposition {
            return vec3<f32>(0.0);
        }
        return normalize_or_zero(b - a);
    }
    return vec3<f32>(0.0);
}

fn smoothed(vertex: u32) -> vec3<f32> {
    let position = current[vertex].xyz;
    let first = offsets[vertex];
    let end = offsets[vertex + params.row_ends];
    if first == end {
        return position;
    }
    var goal = vec3<f32>(0.0);
    if params.weighting_inverse == 0u {
        var sum = vec3<f32>(0.0);
        // Four independent gathers in flight; additions stay in row order.
        var i = first;
        for (; i + 4u <= end; i += 4u) {
            let a = current[neighbors[i]].xyz;
            let b = current[neighbors[i + 1u]].xyz;
            let c = current[neighbors[i + 2u]].xyz;
            let d = current[neighbors[i + 3u]].xyz;
            sum = sum + a;
            sum = sum + b;
            sum = sum + c;
            sum = sum + d;
        }
        for (; i < end; i += 1u) {
            sum = sum + current[neighbors[i]].xyz;
        }
        goal = sum / f32(end - first);
    } else {
        var weighted = vec3<f32>(0.0);
        var weights = 0.0;
        for (var i = first; i < end; i += 1u) {
            let neighbor = current[neighbors[i]].xyz;
            let delta = neighbor - position;
            let distance = sqrt(dot(delta, delta));
            if distance == 0.0 {
                return position;
            }
            let weight = 1.0 / distance;
            weighted = weighted + neighbor * weight;
            weights = weights + weight;
        }
        goal = weighted / weights;
    }
    let relaxation = select(params.forward_relaxation, params.reverse_relaxation, REVERSE != 0u);
    let displacement = (goal - position) * relaxation;
    switch constraints[vertex] {
        case 1u: {
            return position;
        }
        case 2u: {
            let tangent = feature_tangent(position, vertex);
            return position + tangent * dot(displacement, tangent);
        }
        default: {
            return position + displacement;
        }
    }
}

@compute @workgroup_size(256)
fn smooth_pass(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if vertex >= params.count {
        return;
    }
    // The run state is only read when measuring: without a threshold every
    // pass runs, and an unconditional read of the shared state word costs a
    // contended coherent load per vertex.
    if params.measure != 0u && state.done != 0u {
        next[vertex] = current[vertex];
        return;
    }
    let position = smoothed(vertex);
    next[vertex] = vec4<f32>(position, 0.0);
    if params.measure != 0u {
        let step = position - current[vertex].xyz;
        atomicMax(&state.step, bitcast<u32>(sqrt(dot(step, step))));
    }
}

// After each iteration's passes when measuring.
@compute @workgroup_size(1)
fn check_iteration() {
    if state.done != 0u {
        return;
    }
    let step = atomicLoad(&state.step);
    atomicStore(&state.step, 0u);
    state.iterations += 1u;
    state.passes += params.passes_per_iteration;
    state.maximum_step = max(state.maximum_step, step);
    if bitcast<f32>(step) <= params.threshold {
        state.done = 1u;
        state.converged = 1u;
    }
}

@compute @workgroup_size(256)
fn pack_positions(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if vertex >= params.count {
        return;
    }
    let position = current[vertex].xyz;
    packed[3u * vertex] = position.x;
    packed[3u * vertex + 1u] = position.y;
    packed[3u * vertex + 2u] = position.z;
}
