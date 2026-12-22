const LEAF_BIT: u32 = 0x80000000u;
const STACK_CAPACITY: u32 = 64u;
const WORKGROUP_SIZE: u32 = 128u;
const F32_EPSILON: f32 = 1.1920928955078125e-7;
const F32_MIN_POSITIVE: f32 = 1.1754943508222875e-38;
const F32_MAX: f32 = 3.402823466e+38;
// Sheared coordinates within [2^-40, 2^40] are used unscaled: their edge
// products stay far from the f32 subnormal and overflow ranges.
const PROJECTED_SCALE_MIN: f32 = 9.094947017729282e-13;
const PROJECTED_SCALE_MAX: f32 = 1.099511627776e12;

struct BvhNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct RayQuery {
    origin_max: vec4<f32>,
    direction: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> ordered_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> rays: array<RayQuery>;
@group(0) @binding(4) var<storage, read_write> output_hits: array<vec4<f32>>;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
}

fn leaf_count(node: BvhNode) -> u32 {
    return node.right_or_count & ~LEAF_BIT;
}

fn ray_bounds_near(
    origin: vec3<f32>,
    direction: vec3<f32>,
    maximum: f32,
    node: BvhNode,
) -> f32 {
    var near = 0.0;
    var far = maximum;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let axis_origin = origin[axis];
        let axis_direction = direction[axis];
        if abs(axis_direction) <= F32_MIN_POSITIVE {
            if axis_origin < node.min[axis] || axis_origin > node.max[axis] {
                return -1.0;
            }
            continue;
        }
        let inverse = 1.0 / axis_direction;
        var a = (node.min[axis] - axis_origin) * inverse;
        var b = (node.max[axis] - axis_origin) * inverse;
        if a > b {
            let temporary = a;
            a = b;
            b = temporary;
        }
        // Each slab distance has a few roundings: widen the exit slightly
        // (as PBRT's 1 + 2 gamma(3)) so a ray through a box face, edge or
        // corner that holds a hit is never culled.
        near = max(near, a);
        far = min(far, b + abs(b) * (4.0 * F32_EPSILON));
        if far < near {
            return -1.0;
        }
    }
    return near;
}

// Kahan's difference of products a * b - c * d (about one rounding error).
fn difference_of_products(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    let error = fma(-c, d, cd);
    return fma(a, b, -cd) + error;
}

// Per-ray constants of the projected-edge test (as the CPU `PreparedRay`):
// the dominant direction axis `major`, the other two axes and the shear that
// maps the ray onto that axis.
struct RayFrame {
    major: u32,
    x: u32,
    y: u32,
    shear: vec2<f32>,
};

fn ray_frame(direction: vec3<f32>) -> RayFrame {
    var major = 0u;
    if abs(direction.y) > abs(direction[major]) {
        major = 1u;
    }
    if abs(direction.z) > abs(direction[major]) {
        major = 2u;
    }
    let x = (major + 1u) % 3u;
    let y = (major + 2u) % 3u;
    return RayFrame(major, x, y, vec2<f32>(direction[x], direction[y]) / direction[major]);
}

// A vertex relative to the origin, sheared onto the ray: (x, y) in the plane
// across the ray, z its depth along the dominant axis. Every triangle that
// shares the vertex computes the same values.
fn sheared(frame: RayFrame, origin: vec3<f32>, vertex: vec3<f32>) -> vec3<f32> {
    let p = vertex - origin;
    return vec3<f32>(fma(-frame.shear.x, p[frame.major], p[frame.x]),
                     fma(-frame.shear.y, p[frame.major], p[frame.y]),
                     p[frame.major]);
}

// Projected edge function of the directed edge p -> q (twice the signed area
// of the origin and the edge across the ray). It is evaluated with the
// lexicographically smaller projected vertex first and negated for the other
// direction, so the two triangles that share an edge (equal vertex
// positions, whatever their indices) see exactly opposite values: a ray that
// crosses the edge cannot fail both triangles' sign tests (watertight).
fn edge_function(p: vec2<f32>, q: vec2<f32>) -> f32 {
    if p.x < q.x || (p.x == q.x && p.y < q.y) {
        return difference_of_products(p.x, q.y, p.y, q.x);
    }
    return -difference_of_products(q.x, p.y, q.y, p.x);
}

// Watertight ray/triangle distance with the projected-edge rule of the CPU
// query (`ray_triangle.rs`): the sign of the three edge functions decides
// the hit (zeros count as inside), their sum the determinant, and the
// barycentric depths the distance. f32 arithmetic, not exact predicates, but
// the hit decision of a shared edge is consistent between its triangles.
fn ray_triangle_distance(
    frame: RayFrame,
    origin: vec3<f32>,
    direction: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> f32 {
    let pa = sheared(frame, origin, a);
    let pb = sheared(frame, origin, b);
    let pc = sheared(frame, origin, c);
    var qa = pa.xy;
    var qb = pb.xy;
    var qc = pc.xy;
    let scale = max(max(max(abs(qa.x), abs(qa.y)), max(abs(qb.x), abs(qb.y))),
                    max(abs(qc.x), abs(qc.y)));
    if !(scale > 0.0) {
        return -1.0;
    }
    // Tiny or huge projections are scaled by a power of two first, so the
    // edge products neither underflow nor overflow. That scales every
    // product of the triangle exactly: the edge signs, the vertex order and a
    // shared edge's opposite values are unchanged.
    if scale < PROJECTED_SCALE_MIN || scale > PROJECTED_SCALE_MAX {
        let projected_exponent = vec2<i32>(-frexp(scale).exp);
        qa = ldexp(qa, projected_exponent);
        qb = ldexp(qb, projected_exponent);
        qc = ldexp(qc, projected_exponent);
    }
    let edges = vec3<f32>(
        edge_function(qb, qc),
        edge_function(qc, qa),
        edge_function(qa, qb),
    );
    if any(edges < vec3<f32>(0.0)) && any(edges > vec3<f32>(0.0)) {
        return -1.0;
    }
    let determinant = edges.x + edges.y + edges.z;
    if determinant == 0.0 {
        return -1.0;
    }
    // Only candidates get here. Reject zero area: rounding a degenerate
    // triangle's sheared coordinates must not manufacture a surface. Scale
    // the edges first to avoid overflowing their cross products or
    // underflowing a squared normal; powers of two preserve component ratios
    // without a rounded common division manufacturing a normal for exactly
    // collinear source edges.
    let e1 = b - a;
    let e2 = c - a;
    let edge_scale = max(max(max(abs(e1.x), abs(e1.y)), abs(e1.z)),
                         max(max(abs(e2.x), abs(e2.y)), abs(e2.z)));
    if !(edge_scale > 0.0) {
        return -1.0;
    }
    let edge_exponent = vec3<i32>(-frexp(max(edge_scale, F32_MIN_POSITIVE)).exp);
    let n1 = ldexp(e1, edge_exponent);
    let n2 = ldexp(e2, edge_exponent);
    let normal = vec3<f32>(
        difference_of_products(n1.y, n2.z, n1.z, n2.y),
        difference_of_products(n1.z, n2.x, n1.x, n2.z),
        difference_of_products(n1.x, n2.y, n1.y, n2.x),
    );
    if all(normal == vec3<f32>(0.0)) {
        return -1.0;
    }
    // Same-sign edge weights are bounded by one. Divide before multiplying
    // depths, so the scaled determinant cannot overflow the distance numerator.
    let weights = edges / determinant;
    let distance = dot(weights, vec3<f32>(pa.z, pb.z, pc.z)) / direction[frame.major];
    if !(distance >= 0.0) || distance > F32_MAX {
        return -1.0;
    }
    return distance;
}

@compute @workgroup_size(128)
fn first_hits(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let ray_index = global_id.x + global_id.y * workgroups.x * WORKGROUP_SIZE;
    if ray_index >= arrayLength(&rays) {
        return;
    }
    let ray = rays[ray_index];
    let origin = ray.origin_max.xyz;
    let direction = ray.direction.xyz;
    let requested_maximum = ray.origin_max.w;
    if !(requested_maximum >= 0.0) {
        output_hits[ray_index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }

    let frame = ray_frame(direction);
    var best_distance = requested_maximum;
    var best_triangle = 0xffffffffu;
    var stack_nodes: array<u32, 64>;
    var stack_near: array<f32, 64>;
    let root_near = ray_bounds_near(origin, direction, best_distance, nodes[0]);
    if root_near < 0.0 {
        output_hits[ray_index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }
    var stack_size = 1u;
    stack_nodes[0] = 0u;
    stack_near[0] = root_near;

    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node_near = stack_near[stack_size];
        if node_near > best_distance {
            continue;
        }
        let node = nodes[stack_nodes[stack_size]];
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + leaf_count(node);
            // Two triangles' vertices are loaded before either is tested; the
            // (distance, triangle) rule makes the result independent of order.
            var ordered_index = first;
            for (; ordered_index + 2u <= end; ordered_index += 2u) {
                let t0 = ordered_triangles[ordered_index];
                let t1 = ordered_triangles[ordered_index + 1u];
                let a0 = positions[t0.x].xyz;
                let b0 = positions[t0.y].xyz;
                let c0 = positions[t0.z].xyz;
                let a1 = positions[t1.x].xyz;
                let b1 = positions[t1.y].xyz;
                let c1 = positions[t1.z].xyz;
                let d0 = ray_triangle_distance(frame, origin, direction, a0, b0, c0);
                if !(d0 < 0.0 || d0 > best_distance) && (d0 < best_distance || t0.w < best_triangle) {
                    best_distance = d0;
                    best_triangle = t0.w;
                }
                let d1 = ray_triangle_distance(frame, origin, direction, a1, b1, c1);
                if !(d1 < 0.0 || d1 > best_distance) && (d1 < best_distance || t1.w < best_triangle) {
                    best_distance = d1;
                    best_triangle = t1.w;
                }
            }
            if ordered_index < end {
                let t0 = ordered_triangles[ordered_index];
                let d0 = ray_triangle_distance(
                    frame,
                    origin,
                    direction,
                    positions[t0.x].xyz,
                    positions[t0.y].xyz,
                    positions[t0.z].xyz,
                );
                if !(d0 < 0.0 || d0 > best_distance) && (d0 < best_distance || t0.w < best_triangle) {
                    best_distance = d0;
                    best_triangle = t0.w;
                }
            }
        } else {
            let left = node.left_or_first;
            let right = node.right_or_count;
            let left_near = ray_bounds_near(origin, direction, best_distance, nodes[left]);
            let right_near = ray_bounds_near(origin, direction, best_distance, nodes[right]);
            if left_near >= 0.0 && right_near >= 0.0 {
                if left_near <= right_near {
                    stack_nodes[stack_size] = right;
                    stack_near[stack_size] = right_near;
                    stack_size += 1u;
                    stack_nodes[stack_size] = left;
                    stack_near[stack_size] = left_near;
                    stack_size += 1u;
                } else {
                    stack_nodes[stack_size] = left;
                    stack_near[stack_size] = left_near;
                    stack_size += 1u;
                    stack_nodes[stack_size] = right;
                    stack_near[stack_size] = right_near;
                    stack_size += 1u;
                }
            } else if left_near >= 0.0 {
                stack_nodes[stack_size] = left;
                stack_near[stack_size] = left_near;
                stack_size += 1u;
            } else if right_near >= 0.0 {
                stack_nodes[stack_size] = right;
                stack_near[stack_size] = right_near;
                stack_size += 1u;
            }
        }
    }

    if best_triangle == 0xffffffffu {
        output_hits[ray_index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    } else {
        output_hits[ray_index] = vec4<f32>(origin + direction * best_distance, best_distance);
    }
}

// Split variant: eight threads cooperate on each ray, one per subtree three
// levels below the root; a 64-thread workgroup holds eight rays. Used for
// single-batch dispatch, where one thread per ray leaves the GPU latency-bound.
const LANES: u32 = 8u;
const RAYS_PER_GROUP: u32 = 8u;

var<workgroup> shared_best: array<atomic<u32>, 8>;
var<workgroup> lane_distance: array<f32, 64>;
var<workgroup> lane_triangle: array<u32, 64>;

// Each lane traverses one subtree. Lanes of the same ray share the nearest hit
// distance found so far (nonnegative f32 bits order like u32) and use it only
// as the box-test bound, which can never cull the nearest hit. Each lane keeps
// its exact (distance, triangle) best; the final lexicographic minimum equals
// the single-thread result.
@compute @workgroup_size(64)
fn first_hits_split(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let slot = local / LANES;
    let lane = local % LANES;
    let ray_index = group * RAYS_PER_GROUP + slot;
    let in_range = ray_index < arrayLength(&rays);
    var requested_maximum = -1.0;
    var origin = vec3<f32>(0.0);
    var direction = vec3<f32>(0.0);
    if in_range {
        let ray = rays[ray_index];
        origin = ray.origin_max.xyz;
        direction = ray.direction.xyz;
        requested_maximum = ray.origin_max.w;
    }
    let valid = in_range && requested_maximum >= 0.0;
    if lane == 0u {
        atomicStore(&shared_best[slot], bitcast<u32>(select(0.0, requested_maximum, valid)));
    }
    workgroupBarrier();

    var best_distance = select(0.0, requested_maximum, valid);
    var best_triangle = 0xffffffffu;
    if valid {
        let frame = ray_frame(direction);
        // Follow the three lane bits from the root (high bit first). A leaf
        // above that depth is owned only by the lane whose remaining bits are 0.
        var root = 0u;
        var owned = true;
        for (var level = 0u; level < 3u; level += 1u) {
            let node = nodes[root];
            if is_leaf(node) {
                let rest = 3u - level;
                owned = (lane & ((1u << rest) - 1u)) == 0u;
                break;
            }
            if ((lane >> (2u - level)) & 1u) == 0u {
                root = node.left_or_first;
            } else {
                root = node.right_or_count;
            }
        }
        var stack_nodes: array<u32, 64>;
        var stack_near: array<f32, 64>;
        var stack_size = 0u;
        if owned {
            let root_near = ray_bounds_near(origin, direction, best_distance, nodes[root]);
            if root_near >= 0.0 {
                stack_nodes[0] = root;
                stack_near[0] = root_near;
                stack_size = 1u;
            }
        }
        loop {
            if stack_size == 0u {
                break;
            }
            stack_size -= 1u;
            let bound = min(best_distance, bitcast<f32>(atomicLoad(&shared_best[slot])));
            let node_near = stack_near[stack_size];
            if node_near > bound {
                continue;
            }
            let node = nodes[stack_nodes[stack_size]];
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + leaf_count(node);
                // Two triangles' vertices are loaded before either is tested; the
                // (distance, triangle) rule makes the result independent of order.
                var ordered_index = first;
                for (; ordered_index + 2u <= end; ordered_index += 2u) {
                    let t0 = ordered_triangles[ordered_index];
                    let t1 = ordered_triangles[ordered_index + 1u];
                    let a0 = positions[t0.x].xyz;
                    let b0 = positions[t0.y].xyz;
                    let c0 = positions[t0.z].xyz;
                    let a1 = positions[t1.x].xyz;
                    let b1 = positions[t1.y].xyz;
                    let c1 = positions[t1.z].xyz;
                    let d0 = ray_triangle_distance(frame, origin, direction, a0, b0, c0);
                    if !(d0 < 0.0 || d0 > best_distance) && (d0 < best_distance || t0.w < best_triangle) {
                        best_distance = d0;
                        best_triangle = t0.w;
                        atomicMin(&shared_best[slot], bitcast<u32>(d0));
                    }
                    let d1 = ray_triangle_distance(frame, origin, direction, a1, b1, c1);
                    if !(d1 < 0.0 || d1 > best_distance) && (d1 < best_distance || t1.w < best_triangle) {
                        best_distance = d1;
                        best_triangle = t1.w;
                        atomicMin(&shared_best[slot], bitcast<u32>(d1));
                    }
                }
                if ordered_index < end {
                    let t0 = ordered_triangles[ordered_index];
                    let d0 = ray_triangle_distance(
                        frame,
                        origin,
                        direction,
                        positions[t0.x].xyz,
                        positions[t0.y].xyz,
                        positions[t0.z].xyz,
                    );
                    if !(d0 < 0.0 || d0 > best_distance) && (d0 < best_distance || t0.w < best_triangle) {
                        best_distance = d0;
                        best_triangle = t0.w;
                        atomicMin(&shared_best[slot], bitcast<u32>(d0));
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_near = ray_bounds_near(origin, direction, bound, nodes[left]);
                let right_near = ray_bounds_near(origin, direction, bound, nodes[right]);
                if left_near >= 0.0 && right_near >= 0.0 {
                    if left_near <= right_near {
                        stack_nodes[stack_size] = right;
                        stack_near[stack_size] = right_near;
                        stack_size += 1u;
                        stack_nodes[stack_size] = left;
                        stack_near[stack_size] = left_near;
                        stack_size += 1u;
                    } else {
                        stack_nodes[stack_size] = left;
                        stack_near[stack_size] = left_near;
                        stack_size += 1u;
                        stack_nodes[stack_size] = right;
                        stack_near[stack_size] = right_near;
                        stack_size += 1u;
                    }
                } else if left_near >= 0.0 {
                    stack_nodes[stack_size] = left;
                    stack_near[stack_size] = left_near;
                    stack_size += 1u;
                } else if right_near >= 0.0 {
                    stack_nodes[stack_size] = right;
                    stack_near[stack_size] = right_near;
                    stack_size += 1u;
                }
            }
        }
    }
    lane_distance[local] = best_distance;
    lane_triangle[local] = best_triangle;
    workgroupBarrier();
    if in_range && lane == 0u {
        var distance = lane_distance[local];
        var triangle = lane_triangle[local];
        for (var other = 1u; other < LANES; other += 1u) {
            let d = lane_distance[local + other];
            let t = lane_triangle[local + other];
            if t != 0xffffffffu && (triangle == 0xffffffffu || d < distance || (d == distance && t < triangle)) {
                distance = d;
                triangle = t;
            }
        }
        if !valid || triangle == 0xffffffffu {
            output_hits[ray_index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        } else {
            output_hits[ray_index] = vec4<f32>(origin + direction * distance, distance);
        }
    }
}
