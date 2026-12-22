const LEAF_BIT: u32 = 0x80000000u;
const STACK_CAPACITY: u32 = 64u;
const RAY_DIRECTION: vec3<f32> = vec3<f32>(0.77015406, 0.44925654, 0.45177105);
const RAY_INVERSE_DIRECTION: vec3<f32> = vec3<f32>(
    1.0 / RAY_DIRECTION.x,
    1.0 / RAY_DIRECTION.y,
    1.0 / RAY_DIRECTION.z,
);
override LEAF_PACKED_TRIANGLES: u32 = 0u;

struct Params {
    dimensions_operation: vec4<u32>,
    dispatch_base: vec4<u32>,
    dispatch_region_dimensions: vec4<u32>,
    grid_min: vec4<f32>,
    grid_step: vec4<f32>,
    roots_fill: vec4<u32>,
    local_b_grid_min: vec4<f32>,
    local_b_grid_step: vec4<f32>,
    local_from_world_a: mat4x4<f32>,
    local_from_world_b: mat4x4<f32>,
    scales: vec4<f32>,
};

struct BvhNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct NearestSample {
    distance: f32,
    oriented_sign: f32,
};

struct SurfaceCellSample {
    distance_0: f32,
    distance_1: f32,
    distance_2: f32,
    distance_3: f32,
    distance_4: f32,
    distance_5: f32,
    distance_6: f32,
    distance_7: f32,
};

struct SurfaceCellRecord {
    cell_index: u32,
    sample: SurfaceCellSample,
};

struct SurfaceEmissionState {
    count: atomic<u32>,
    capacity: u32,
    _padding_0: u32,
    _padding_1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> triangle_order: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_field: array<f32>;
@group(0) @binding(6) var<storage, read> cached_a_field: array<f32>;
@group(0) @binding(7) var<storage, read> cached_b_field: array<f32>;
@group(0) @binding(8) var<storage, read_write> cache_completed_workgroups: atomic<u32>;
@group(0) @binding(9) var<storage, read_write> surface_cell_words: array<u32>;
@group(0) @binding(10) var<storage, read_write> surface_cell_records: array<SurfaceCellRecord>;
@group(0) @binding(11) var<storage, read_write> surface_emission_state: SurfaceEmissionState;
@group(0) @binding(13) var<storage, read_write> surface_word_offsets: array<u32>;
@group(0) @binding(14) var<storage, read_write> surface_block_offsets: array<u32>;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
}

fn leaf_count(node: BvhNode) -> u32 {
    return node.right_or_count & ~LEAF_BIT;
}

fn leaf_triangle(order_index: u32) -> vec4<u32> {
    if LEAF_PACKED_TRIANGLES != 0u {
        return triangles[order_index];
    }
    return triangles[triangle_order[order_index]];
}

fn distance_squared_to_bounds(point: vec3<f32>, node: BvhNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

fn ray_intersects_bounds(origin: vec3<f32>, node: BvhNode) -> bool {
    let t0 = (node.min - origin) * RAY_INVERSE_DIRECTION;
    let t1 = (node.max - origin) * RAY_INVERSE_DIRECTION;
    let near3 = min(t0, t1);
    let far3 = max(t0, t1);
    let near = max(max(near3.x, near3.y), max(near3.z, 0.0));
    let far = min(min(far3.x, far3.y), far3.z);
    return far >= near;
}

fn closest_point_on_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = point - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }

    let cp = point - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let edge = c - b;
        return b + edge * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }

    let denominator = 1.0 / (va + vb + vc);
    let v = vb * denominator;
    let w = vc * denominator;
    return a + ab * v + ac * w;
}

fn ray_intersects_triangle(
    origin: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> bool {
    let edge1 = b - a;
    let edge2 = c - a;
    let p = cross(RAY_DIRECTION, edge2);
    let determinant = dot(edge1, p);
    if abs(determinant) < 1.0e-8 {
        return false;
    }
    let inverse_determinant = 1.0 / determinant;
    let t = origin - a;
    let u = dot(t, p) * inverse_determinant;
    if u < 0.0 || u > 1.0 {
        return false;
    }
    let q = cross(t, edge1);
    let v = dot(RAY_DIRECTION, q) * inverse_determinant;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    return dot(edge2, q) * inverse_determinant > 1.0e-7;
}

fn nearest_sample(point: vec3<f32>, root: u32) -> NearestSample {
    var best_distance_squared = 3.402823466e+38;
    var best_oriented_sign = 1.0;
    var stack: array<u32, 64>;
    var stack_size = 1u;
    stack[0] = root;

    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if distance_squared_to_bounds(point, node) > best_distance_squared {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + leaf_count(node);
            for (var order_index = first; order_index < end; order_index += 1u) {
                let triangle = leaf_triangle(order_index);
                let a = vertices[triangle.x].xyz;
                let b = vertices[triangle.y].xyz;
                let c = vertices[triangle.z].xyz;
                let closest = closest_point_on_triangle(point, a, b, c);
                let delta = point - closest;
                let distance_squared = dot(delta, delta);
                if distance_squared < best_distance_squared {
                    best_distance_squared = distance_squared;
                    let normal = cross(b - a, c - a);
                    best_oriented_sign = select(1.0, -1.0, dot(normal, delta) < 0.0);
                }
            }
        } else {
            let left = node.left_or_first;
            let right = node.right_or_count;
            let left_distance = distance_squared_to_bounds(point, nodes[left]);
            let right_distance = distance_squared_to_bounds(point, nodes[right]);

            // Push the farther child first so LIFO traversal visits the nearer
            // child immediately. A close hit then prunes more of the far side.
            if left_distance < right_distance {
                if right_distance <= best_distance_squared && stack_size < STACK_CAPACITY {
                    stack[stack_size] = right;
                    stack_size += 1u;
                }
                if left_distance <= best_distance_squared && stack_size < STACK_CAPACITY {
                    stack[stack_size] = left;
                    stack_size += 1u;
                }
            } else {
                if left_distance <= best_distance_squared && stack_size < STACK_CAPACITY {
                    stack[stack_size] = left;
                    stack_size += 1u;
                }
                if right_distance <= best_distance_squared && stack_size < STACK_CAPACITY {
                    stack[stack_size] = right;
                    stack_size += 1u;
                }
            }
        }
    }
    return NearestSample(sqrt(best_distance_squared), best_oriented_sign);
}

fn ray_intersection_count(point: vec3<f32>, root: u32) -> u32 {
    let origin = point + RAY_DIRECTION * 1.0e-6;
    var count = 0u;
    var stack: array<u32, 64>;
    var stack_size = 1u;
    stack[0] = root;

    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if !ray_intersects_bounds(origin, node) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + leaf_count(node);
            for (var order_index = first; order_index < end; order_index += 1u) {
                let triangle = leaf_triangle(order_index);
                if ray_intersects_triangle(
                    origin,
                    vertices[triangle.x].xyz,
                    vertices[triangle.y].xyz,
                    vertices[triangle.z].xyz,
                ) {
                    count += 1u;
                }
            }
        } else if stack_size + 2u <= STACK_CAPACITY {
            stack[stack_size] = node.left_or_first;
            stack[stack_size + 1u] = node.right_or_count;
            stack_size += 2u;
        }
    }
    return count;
}

fn signed_distance(point: vec3<f32>, root: u32, fill_rule: u32, scale: f32) -> f32 {
    let nearest = nearest_sample(point, root);
    var inside = nearest.oriented_sign < 0.0;
    if fill_rule == 0u {
        // A bounded triangle soup cannot contain a point outside its root
        // bounds. Besides being exact, this prevents fixed-ray edge ties from
        // leaking negative samples onto the padded extraction boundary.
        inside = distance_squared_to_bounds(point, nodes[root]) == 0.0
            && (ray_intersection_count(point, root) & 1u) == 1u;
    }
    return select(nearest.distance, -nearest.distance, inside) * scale;
}

fn sample_count() -> u32 {
    let dimensions = params.dimensions_operation.xyz;
    return dimensions.x * dimensions.y * dimensions.z;
}

fn dispatch_linear_index(invocation: vec3<u32>) -> u32 {
    return params.dispatch_base.x + invocation.x;
}

fn world_point(linear_index: u32) -> vec3<f32> {
    let dimensions = params.dimensions_operation.xyz;
    let x = linear_index % dimensions.x;
    let y = (linear_index / dimensions.x) % dimensions.y;
    let z = linear_index / (dimensions.x * dimensions.y);
    return params.grid_min.xyz
        + vec3<f32>(f32(x), f32(y), f32(z)) * params.grid_step.xyz;
}

fn local_b_cache_point(linear_index: u32) -> vec3<f32> {
    let dimensions = params.dimensions_operation.xyz;
    let x = linear_index % dimensions.x;
    let y = (linear_index / dimensions.x) % dimensions.y;
    let z = linear_index / (dimensions.x * dimensions.y);
    return params.local_b_grid_min.xyz
        + vec3<f32>(f32(x), f32(y), f32(z)) * params.local_b_grid_step.xyz;
}

fn field_index(coordinate: vec3<u32>) -> u32 {
    let dimensions = params.dimensions_operation.xyz;
    return coordinate.z * dimensions.x * dimensions.y
        + coordinate.y * dimensions.x
        + coordinate.x;
}

fn dispatch_region_linear_index(invocation: vec3<u32>) -> u32 {
    let dimensions = params.dispatch_region_dimensions.xyz;
    let region_sample_count = dimensions.x * dimensions.y * dimensions.z;
    let region_index = invocation.x;
    if region_index >= region_sample_count {
        return sample_count();
    }
    let x = region_index % dimensions.x;
    let y = (region_index / dimensions.x) % dimensions.y;
    let z = region_index / (dimensions.x * dimensions.y);
    let coordinate = params.dispatch_base.yzw + vec3<u32>(x, y, z);
    return field_index(coordinate);
}

fn sample_cached_b(local_point: vec3<f32>) -> f32 {
    let dimensions = params.dimensions_operation.xyz;
    let coordinate = (local_point - params.local_b_grid_min.xyz)
        / params.local_b_grid_step.xyz;
    let maximum = vec3<f32>(dimensions - vec3<u32>(1u));
    if any(coordinate < vec3<f32>(0.0)) || any(coordinate > maximum) {
        return signed_distance(
            local_point,
            params.roots_fill.y,
            params.roots_fill.w,
            params.scales.y,
        );
    }

    let base_float = min(floor(coordinate), maximum - vec3<f32>(1.0));
    let fraction = coordinate - base_float;
    let base = vec3<u32>(base_float);
    let next = base + vec3<u32>(1u);
    let v000 = cached_b_field[field_index(base)];
    let v100 = cached_b_field[field_index(vec3<u32>(next.x, base.y, base.z))];
    let v010 = cached_b_field[field_index(vec3<u32>(base.x, next.y, base.z))];
    let v110 = cached_b_field[field_index(vec3<u32>(next.x, next.y, base.z))];
    let v001 = cached_b_field[field_index(vec3<u32>(base.x, base.y, next.z))];
    let v101 = cached_b_field[field_index(vec3<u32>(next.x, base.y, next.z))];
    let v011 = cached_b_field[field_index(vec3<u32>(base.x, next.y, next.z))];
    let v111 = cached_b_field[field_index(next)];
    let z0 = mix(mix(v000, v100, fraction.x), mix(v010, v110, fraction.x), fraction.y);
    let z1 = mix(mix(v001, v101, fraction.x), mix(v011, v111, fraction.x), fraction.y);
    return mix(z0, z1, fraction.z) * params.scales.y;
}

fn combine_fields(a: f32, b: f32) -> f32 {
    let operation = params.dimensions_operation.w;
    var result = min(a, b);
    if operation == 1u {
        result = max(a, -b);
    } else if operation == 2u {
        result = max(a, b);
    }
    return result;
}

// For an even/odd solid, a point outside the root bounds is guaranteed to be
// outside the mesh, and its distance to those bounds is a lower bound on its
// distance to the surface. In A - B, max(a, -b) is therefore exactly `a` when
// that lower bound is already greater than -a. This skips both BVH traversals
// for samples that cannot possibly be changed by the moving cutter.
fn difference_cannot_change(a: f32, local_b: vec3<f32>) -> bool {
    if params.dimensions_operation.w != 1u || params.roots_fill.w != 0u {
        return false;
    }
    let lower_bound_squared = distance_squared_to_bounds(
        local_b,
        nodes[params.roots_fill.y],
    ) * params.scales.y * params.scales.y;
    if lower_bound_squared == 0.0 {
        return false;
    }
    return a >= 0.0 || lower_bound_squared >= a * a;
}

@compute @workgroup_size(256)
fn cache_a(
    @builtin(global_invocation_id) invocation: vec3<u32>,
    @builtin(local_invocation_id) local_invocation: vec3<u32>,
) {
    let linear_index = dispatch_linear_index(invocation);
    if linear_index < sample_count() {
        let point = world_point(linear_index);
        let local_a = (params.local_from_world_a * vec4<f32>(point, 1.0)).xyz;
        output_field[linear_index] = signed_distance(
            local_a,
            params.roots_fill.x,
            params.roots_fill.z,
            params.scales.x,
        );
    }
    storageBarrier();
    if local_invocation.x == 0u {
        atomicAdd(&cache_completed_workgroups, 1u);
    }
}

@compute @workgroup_size(256)
fn cache_b_local(
    @builtin(global_invocation_id) invocation: vec3<u32>,
    @builtin(local_invocation_id) local_invocation: vec3<u32>,
) {
    let linear_index = dispatch_linear_index(invocation);
    if linear_index < sample_count() {
        output_field[linear_index] = signed_distance(
            local_b_cache_point(linear_index),
            params.roots_fill.y,
            params.roots_fill.w,
            1.0,
        );
    }
    storageBarrier();
    if local_invocation.x == 0u {
        atomicAdd(&cache_completed_workgroups, 1u);
    }
}

@compute @workgroup_size(256)
fn main_full(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let linear_index = dispatch_linear_index(invocation);
    if linear_index >= sample_count() {
        return;
    }
    let point = world_point(linear_index);
    let local_a = (params.local_from_world_a * vec4<f32>(point, 1.0)).xyz;
    let local_b = (params.local_from_world_b * vec4<f32>(point, 1.0)).xyz;
    let a = signed_distance(local_a, params.roots_fill.x, params.roots_fill.z, params.scales.x);
    if difference_cannot_change(a, local_b) {
        output_field[linear_index] = a;
        return;
    }
    let b = signed_distance(local_b, params.roots_fill.y, params.roots_fill.w, params.scales.y);
    output_field[linear_index] = combine_fields(a, b);
}

@compute @workgroup_size(256)
fn main_cached_a(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let linear_index = dispatch_linear_index(invocation);
    if linear_index >= sample_count() {
        return;
    }
    let point = world_point(linear_index);
    let local_b = (params.local_from_world_b * vec4<f32>(point, 1.0)).xyz;
    let a = cached_a_field[linear_index];
    if difference_cannot_change(a, local_b) {
        output_field[linear_index] = a;
        return;
    }
    let b = signed_distance(local_b, params.roots_fill.y, params.roots_fill.w, params.scales.y);
    output_field[linear_index] = combine_fields(a, b);
}

@compute @workgroup_size(256)
fn main_cached_ab(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let linear_index = dispatch_region_linear_index(invocation);
    if linear_index >= sample_count() {
        return;
    }
    let point = world_point(linear_index);
    let local_b = (params.local_from_world_b * vec4<f32>(point, 1.0)).xyz;
    let a = cached_a_field[linear_index];
    if difference_cannot_change(a, local_b) {
        output_field[linear_index] = a;
        return;
    }
    output_field[linear_index] = max(a, -sample_cached_b(local_b));
}

@compute @workgroup_size(256)
fn classify_surface_cells(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = params.dimensions_operation.xyz;
    let cell_dimensions = dimensions - vec3<u32>(1u);
    let cell_count = cell_dimensions.x * cell_dimensions.y * cell_dimensions.z;
    let word_index = invocation.x;
    let first_cell = word_index * 32u;
    if first_cell >= cell_count {
        return;
    }

    let layer_stride = dimensions.x * dimensions.y;
    var packed = 0u;
    for (var bit = 0u; bit < 32u; bit += 1u) {
        let cell_index = first_cell + bit;
        if cell_index >= cell_count {
            break;
        }
        let x = cell_index % cell_dimensions.x;
        let y = (cell_index / cell_dimensions.x) % cell_dimensions.y;
        let z = cell_index / (cell_dimensions.x * cell_dimensions.y);
        let base = z * layer_stride + y * dimensions.x + x;
        let first_inside = output_field[base] < 0.0;
        let mixed = (output_field[base + 1u] < 0.0) != first_inside
            || (output_field[base + dimensions.x] < 0.0) != first_inside
            || (output_field[base + dimensions.x + 1u] < 0.0) != first_inside
            || (output_field[base + layer_stride] < 0.0) != first_inside
            || (output_field[base + layer_stride + 1u] < 0.0) != first_inside
            || (output_field[base + layer_stride + dimensions.x] < 0.0) != first_inside
            || (output_field[base + layer_stride + dimensions.x + 1u] < 0.0) != first_inside;
        if mixed {
            packed |= 1u << bit;
        }
    }
    surface_cell_words[word_index] = packed;
}

// Each invocation scans one 256-word block serially. Blocks remain parallel,
// while their per-word offsets retain stable grid order without global atomics.
@compute @workgroup_size(1)
fn scan_surface_word_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let block_index = invocation.x;
    let first_word = block_index * 256u;
    if first_word >= arrayLength(&surface_cell_words) {
        return;
    }
    var running = 0u;
    for (var local_word = 0u; local_word < 256u; local_word += 1u) {
        let word_index = first_word + local_word;
        if word_index >= arrayLength(&surface_cell_words) {
            break;
        }
        surface_word_offsets[word_index] = running;
        running += countOneBits(surface_cell_words[word_index]);
    }
    surface_block_offsets[block_index] = running;
}

// The supported materialization grids contain at most a few thousand blocks;
// one deterministic scan is cheaper than another hierarchical level and writes
// the exact emitted count used for overflow detection.
@compute @workgroup_size(1)
fn scan_surface_block_offsets(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    var running = 0u;
    for (var block_index = 0u; block_index < arrayLength(&surface_block_offsets); block_index += 1u) {
        let block_count = surface_block_offsets[block_index];
        surface_block_offsets[block_index] = running;
        running += block_count;
    }
    atomicStore(&surface_emission_state.count, running);
}

// Emits records in deterministic cell-index order using the two-level prefix.
// The count may exceed capacity, but guarded writes and the host fallback keep
// arbitrarily dense fields exact.
@compute @workgroup_size(256)
fn emit_ordered_surface_cell_records(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let word_index = invocation.x;
    if word_index >= arrayLength(&surface_cell_words) {
        return;
    }
    let packed = surface_cell_words[word_index];
    if packed == 0u {
        return;
    }
    let dimensions = params.dimensions_operation.xyz;
    let cell_dimensions = dimensions - vec3<u32>(1u);
    let first_cell = word_index * 32u;
    let layer_stride = dimensions.x * dimensions.y;
    let block_index = word_index / 256u;
    var slot = surface_block_offsets[block_index] + surface_word_offsets[word_index];
    for (var bit = 0u; bit < 32u; bit += 1u) {
        if (packed & (1u << bit)) == 0u {
            continue;
        }
        let cell_index = first_cell + bit;
        if slot < surface_emission_state.capacity {
            let x = cell_index % cell_dimensions.x;
            let y = (cell_index / cell_dimensions.x) % cell_dimensions.y;
            let z = cell_index / (cell_dimensions.x * cell_dimensions.y);
            let base = z * layer_stride + y * dimensions.x + x;
            surface_cell_records[slot] = SurfaceCellRecord(
                cell_index,
                SurfaceCellSample(
                    output_field[base],
                    output_field[base + 1u],
                    output_field[base + dimensions.x],
                    output_field[base + dimensions.x + 1u],
                    output_field[base + layer_stride],
                    output_field[base + layer_stride + 1u],
                    output_field[base + layer_stride + dimensions.x],
                    output_field[base + layer_stride + dimensions.x + 1u],
                ),
            );
        }
        slot += 1u;
    }
}
