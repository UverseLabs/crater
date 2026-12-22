@group(0) @binding(0)
var<storage, read> positions: array<vec4<f32>>;

@group(0) @binding(1)
var<storage, read> triangles: array<vec4<u32>>;

@group(0) @binding(2)
var<storage, read> vertex_incident_offsets: array<u32>;

@group(0) @binding(3)
var<storage, read> vertex_incident_triangles: array<u32>;

@group(0) @binding(4)
var<storage, read_write> output_normals: array<vec4<f32>>;

const WORKGROUP_SIZE: u32 = 128u;
const NORMAL_WEIGHT_BIN_COUNT: u32 = 10u;
const NORMAL_WEIGHT_MIN_LOG2: f32 = -320.0;
const NORMAL_WEIGHT_BIN_WIDTH: f32 = 64.0;
const NORMAL_DIRECT_WEIGHT_RATIO: f32 = 1.0e12;

struct ConditionedCross {
    direction: vec3<f32>,
    log_weight: f32,
    valid: u32,
}

struct CompensatedVector {
    sum: vec3<f32>,
    correction: vec3<f32>,
}

fn max_component(value: vec3<f32>) -> f32 {
    return max(value.x, max(value.y, value.z));
}

fn finite_scalar(value: f32) -> bool {
    // Finite values subtract from themselves to exactly zero; infinities
    // produce NaN, and NaN never compares equal.
    return value - value == 0.0;
}

fn finite_vec3(value: vec3<f32>) -> bool {
    return finite_scalar(value.x) && finite_scalar(value.y) && finite_scalar(value.z);
}

fn normal_weight_bin(log_weight: f32) -> u32 {
    let unbounded = i32(floor(
        (log_weight - NORMAL_WEIGHT_MIN_LOG2) / NORMAL_WEIGHT_BIN_WIDTH,
    ));
    return u32(clamp(unbounded, 0, i32(NORMAL_WEIGHT_BIN_COUNT) - 1));
}

fn normal_weight_bin_reference(bin: u32) -> f32 {
    return NORMAL_WEIGHT_MIN_LOG2 + f32(bin + 1u) * NORMAL_WEIGHT_BIN_WIDTH;
}

fn compensated_scalar_add(sum: f32, correction: f32, value: f32) -> vec2<f32> {
    let next = sum + value;
    var correction_delta = (value - next) + sum;
    if (abs(sum) >= abs(value)) {
        correction_delta = (sum - next) + value;
    }
    return vec2<f32>(next, correction + correction_delta);
}

fn compensated_add(state: CompensatedVector, value: vec3<f32>) -> CompensatedVector {
    let x = compensated_scalar_add(state.sum.x, state.correction.x, value.x);
    let y = compensated_scalar_add(state.sum.y, state.correction.y, value.y);
    let z = compensated_scalar_add(state.sum.z, state.correction.z, value.z);
    return CompensatedVector(vec3<f32>(x.x, y.x, z.x), vec3<f32>(x.y, y.y, z.y));
}

fn conditioned_triangle_cross(
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> ConditionedCross {
    var ab = b - a;
    var ac = c - a;
    var base_log_scale = 0.0;
    let coordinate_scale = max(
        max(max_component(abs(a)), max_component(abs(b))),
        max_component(abs(c)),
    );
    if (!finite_vec3(ab) || !finite_vec3(ac) || coordinate_scale > 1.0e30) {
        if (!(coordinate_scale > 0.0) || !finite_scalar(coordinate_scale)) {
            return ConditionedCross(vec3<f32>(0.0), 0.0, 0u);
        }
        ab = b / coordinate_scale - a / coordinate_scale;
        ac = c / coordinate_scale - a / coordinate_scale;
        base_log_scale = log2(coordinate_scale);
    }

    let edge_scale = max(max_component(abs(ab)), max_component(abs(ac)));
    if (!(edge_scale > 0.0) || !finite_scalar(edge_scale)) {
        return ConditionedCross(vec3<f32>(0.0), 0.0, 0u);
    }
    let triangle_cross = cross(ab / edge_scale, ac / edge_scale);
    let cross_scale = max_component(abs(triangle_cross));
    if (!(cross_scale > 0.0) || !finite_scalar(cross_scale)) {
        return ConditionedCross(vec3<f32>(0.0), 0.0, 0u);
    }
    let direction = triangle_cross / cross_scale;
    let log_weight =
        2.0 * (base_log_scale + log2(edge_scale)) + log2(cross_scale);
    if (!finite_vec3(direction) || !finite_scalar(log_weight)) {
        return ConditionedCross(vec3<f32>(0.0), 0.0, 0u);
    }
    return ConditionedCross(direction, log_weight, 1u);
}

fn conditioned_triangle_unit_normal(
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    var ab = b - a;
    var ac = c - a;
    let coordinate_scale = max(
        max(max_component(abs(a)), max_component(abs(b))),
        max_component(abs(c)),
    );
    if (!finite_vec3(ab) || !finite_vec3(ac)) {
        if (!(coordinate_scale > 0.0) || !finite_scalar(coordinate_scale)) {
            return vec3<f32>(0.0);
        }
        ab = b / coordinate_scale - a / coordinate_scale;
        ac = c / coordinate_scale - a / coordinate_scale;
    }

    // Scale each edge independently. This preserves the face-normal direction
    // and the relative-collinearity test while avoiding overflow/underflow for
    // finite f32 triangles spanning very small or very large coordinate scales.
    let ab_scale = max_component(abs(ab));
    let ac_scale = max_component(abs(ac));
    if (
        !(ab_scale > 0.0) || !(ac_scale > 0.0) ||
        !finite_scalar(ab_scale) || !finite_scalar(ac_scale)
    ) {
        return vec3<f32>(0.0);
    }
    let scaled_ab = ab / ab_scale;
    let scaled_ac = ac / ac_scale;
    let triangle_cross = cross(scaled_ab, scaled_ac);
    let normal_squared = dot(triangle_cross, triangle_cross);
    let edge_product = dot(scaled_ab, scaled_ab) * dot(scaled_ac, scaled_ac);
    if (
        !finite_vec3(triangle_cross) || !finite_scalar(normal_squared) ||
        !finite_scalar(edge_product) || normal_squared <= edge_product * 1.0e-12
    ) {
        return vec3<f32>(0.0);
    }
    let cross_scale = max_component(abs(triangle_cross));
    let scaled_normal = triangle_cross / cross_scale;
    let normal_length = length(scaled_normal);
    if (!(normal_length > 0.0) || !finite_scalar(normal_length)) {
        return vec3<f32>(0.0);
    }
    return scaled_normal / normal_length;
}

fn conditioned_unit_direction(start: vec3<f32>, end: vec3<f32>) -> vec3<f32> {
    var direction = end - start;
    if (!finite_vec3(direction)) {
        let coordinate_scale = max(max_component(abs(start)), max_component(abs(end)));
        if (!(coordinate_scale > 0.0) || !finite_scalar(coordinate_scale)) {
            return vec3<f32>(0.0);
        }
        direction = end / coordinate_scale - start / coordinate_scale;
    }
    let direction_scale = max_component(abs(direction));
    if (!(direction_scale > 0.0) || !finite_scalar(direction_scale)) {
        return vec3<f32>(0.0);
    }
    let scaled = direction / direction_scale;
    let direction_length = length(scaled);
    if (!(direction_length > 0.0) || !finite_scalar(direction_length)) {
        return vec3<f32>(0.0);
    }
    return scaled / direction_length;
}

@compute @workgroup_size(128)
fn face_normals(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let row_width = workgroup_count.x * WORKGROUP_SIZE;
    let face = global_id.x + global_id.y * row_width;
    if (face >= arrayLength(&triangles)) {
        return;
    }
    let triangle = triangles[face].xyz;
    var normal = vec3<f32>(0.0);
    if (
        triangle.x != triangle.y && triangle.y != triangle.z &&
        triangle.z != triangle.x
    ) {
        normal = conditioned_triangle_unit_normal(
            positions[triangle.x].xyz,
            positions[triangle.y].xyz,
            positions[triangle.z].xyz,
        );
    }
    output_normals[face] = vec4<f32>(normal, 0.0);
}

@compute @workgroup_size(128)
fn vertex_normals(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let row_width = workgroup_count.x * WORKGROUP_SIZE;
    let vertex = global_id.x + global_id.y * row_width;
    if (vertex >= arrayLength(&positions)) {
        return;
    }

    let begin = vertex_incident_offsets[vertex];
    let end = vertex_incident_offsets[vertex + 1u];
    var accumulated = vec3<f32>(0.0);
    var minimum_cross_scale = 3.402823466e+38;
    var maximum_cross_scale = 0.0;
    var positive_axes = 0u;
    var negative_axes = 0u;
    var direct_safe = true;
    for (var incident = begin; incident < end; incident += 1u) {
        let triangle = triangles[vertex_incident_triangles[incident]].xyz;
        let a = positions[triangle.x].xyz;
        let b = positions[triangle.y].xyz;
        let c = positions[triangle.z].xyz;
        let ab = b - a;
        let ac = c - a;
        let edge_scale = max(max_component(abs(ab)), max_component(abs(ac)));
        if (
            !finite_vec3(ab) || !finite_vec3(ac) ||
            edge_scale < 1.0e-12 || edge_scale > 1.0e12
        ) {
            direct_safe = false;
            break;
        }
        let triangle_cross = cross(ab, ac);
        let cross_scale = max_component(abs(triangle_cross));
        if (!finite_vec3(triangle_cross) || cross_scale == 0.0) {
            direct_safe = false;
            break;
        }
        minimum_cross_scale = min(minimum_cross_scale, cross_scale);
        maximum_cross_scale = max(maximum_cross_scale, cross_scale);
        if (triangle_cross.x > 0.0) { positive_axes |= 1u; }
        if (triangle_cross.y > 0.0) { positive_axes |= 2u; }
        if (triangle_cross.z > 0.0) { positive_axes |= 4u; }
        if (triangle_cross.x < 0.0) { negative_axes |= 1u; }
        if (triangle_cross.y < 0.0) { negative_axes |= 2u; }
        if (triangle_cross.z < 0.0) { negative_axes |= 4u; }
        if ((positive_axes & negative_axes) != 0u) {
            direct_safe = false;
            break;
        }
        accumulated += triangle_cross;
    }
    direct_safe = direct_safe &&
        maximum_cross_scale <= minimum_cross_scale * NORMAL_DIRECT_WEIGHT_RATIO;

    if (!direct_safe) {
        var bins: array<CompensatedVector, 10>;
        for (var bin = 0u; bin < NORMAL_WEIGHT_BIN_COUNT; bin += 1u) {
            bins[bin] = CompensatedVector(vec3<f32>(0.0), vec3<f32>(0.0));
        }
        for (var incident = begin; incident < end; incident += 1u) {
            let triangle = triangles[vertex_incident_triangles[incident]].xyz;
            let a = positions[triangle.x].xyz;
            let b = positions[triangle.y].xyz;
            let c = positions[triangle.z].xyz;
            let term = conditioned_triangle_cross(a, b, c);
            if (term.valid != 0u) {
                let bin = normal_weight_bin(term.log_weight);
                let reference_log = normal_weight_bin_reference(bin);
                let value = term.direction * exp2(term.log_weight - reference_log);
                bins[bin] = compensated_add(bins[bin], value);
            }
        }

        accumulated = vec3<f32>(0.0);
        var maximum_log_weight = -3.402823466e+38;
        var has_weight = false;
        for (var bin = 0u; bin < NORMAL_WEIGHT_BIN_COUNT; bin += 1u) {
            let total = bins[bin].sum + bins[bin].correction;
            let total_scale = max_component(abs(total));
            if (total_scale > 0.0 && finite_scalar(total_scale)) {
                let direction = total / total_scale;
                let log_weight = normal_weight_bin_reference(bin) + log2(total_scale);
                if (!has_weight) {
                    accumulated = direction;
                    maximum_log_weight = log_weight;
                    has_weight = true;
                } else if (log_weight > maximum_log_weight) {
                    accumulated *= exp2(maximum_log_weight - log_weight);
                    accumulated += direction;
                    maximum_log_weight = log_weight;
                } else {
                    accumulated += direction * exp2(log_weight - maximum_log_weight);
                }
            }
        }
    }

    var normal = vec3<f32>(0.0);
    let normal_scale = max_component(abs(accumulated));
    if (normal_scale > 0.0 && finite_scalar(normal_scale)) {
        let scaled = accumulated / normal_scale;
        let scaled_length = length(scaled);
        if (scaled_length > 0.0 && finite_scalar(scaled_length)) {
            normal = scaled / scaled_length;
        }
    }
    output_normals[vertex] = vec4<f32>(normal, 0.0);
}

@compute @workgroup_size(128)
fn vertex_normals_uniform(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let row_width = workgroup_count.x * WORKGROUP_SIZE;
    let vertex = global_id.x + global_id.y * row_width;
    if (vertex >= arrayLength(&positions)) {
        return;
    }

    let begin = vertex_incident_offsets[vertex];
    let end = vertex_incident_offsets[vertex + 1u];
    var accumulated = CompensatedVector(vec3<f32>(0.0), vec3<f32>(0.0));
    for (var incident = begin; incident < end; incident += 1u) {
        let triangle = triangles[vertex_incident_triangles[incident]].xyz;
        if (
            triangle.x == triangle.y || triangle.y == triangle.z ||
            triangle.z == triangle.x
        ) {
            continue;
        }
        let unit_normal = conditioned_triangle_unit_normal(
            positions[triangle.x].xyz,
            positions[triangle.y].xyz,
            positions[triangle.z].xyz,
        );
        accumulated = compensated_add(accumulated, unit_normal);
    }

    var normal = vec3<f32>(0.0);
    let total = accumulated.sum + accumulated.correction;
    let normal_scale = max_component(abs(total));
    if (normal_scale > 0.0 && finite_scalar(normal_scale)) {
        let scaled = total / normal_scale;
        let scaled_length = length(scaled);
        if (scaled_length > 0.0 && finite_scalar(scaled_length)) {
            normal = scaled / scaled_length;
        }
    }
    output_normals[vertex] = vec4<f32>(normal, 0.0);
}

@compute @workgroup_size(128)
fn vertex_normals_angle(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let row_width = workgroup_count.x * WORKGROUP_SIZE;
    let vertex = global_id.x + global_id.y * row_width;
    if (vertex >= arrayLength(&positions)) {
        return;
    }

    let begin = vertex_incident_offsets[vertex];
    let end = vertex_incident_offsets[vertex + 1u];
    var accumulated = CompensatedVector(vec3<f32>(0.0), vec3<f32>(0.0));
    for (var incident = begin; incident < end; incident += 1u) {
        let triangle = triangles[vertex_incident_triangles[incident]].xyz;
        if (
            triangle.x == triangle.y || triangle.y == triangle.z ||
            triangle.z == triangle.x
        ) {
            continue;
        }
        let a = positions[triangle.x].xyz;
        let b = positions[triangle.y].xyz;
        let c = positions[triangle.z].xyz;
        let unit_normal = conditioned_triangle_unit_normal(a, b, c);
        if (all(unit_normal == vec3<f32>(0.0))) {
            continue;
        }

        var first = vec3<f32>(0.0);
        var second = vec3<f32>(0.0);
        if (vertex == triangle.x) {
            first = conditioned_unit_direction(a, b);
            second = conditioned_unit_direction(a, c);
        } else if (vertex == triangle.y) {
            first = conditioned_unit_direction(b, c);
            second = conditioned_unit_direction(b, a);
        } else {
            first = conditioned_unit_direction(c, a);
            second = conditioned_unit_direction(c, b);
        }
        let sine = length(cross(first, second));
        let cosine = dot(first, second);
        if (!finite_scalar(sine) || !finite_scalar(cosine)) {
            continue;
        }
        let angle = atan2(sine, cosine);
        if (angle > 0.0 && finite_scalar(angle)) {
            accumulated = compensated_add(accumulated, unit_normal * angle);
        }
    }

    var normal = vec3<f32>(0.0);
    let total = accumulated.sum + accumulated.correction;
    let normal_scale = max_component(abs(total));
    if (normal_scale > 0.0 && finite_scalar(normal_scale)) {
        let scaled = total / normal_scale;
        let scaled_length = length(scaled);
        if (scaled_length > 0.0 && finite_scalar(scaled_length)) {
            normal = scaled / scaled_length;
        }
    }
    output_normals[vertex] = vec4<f32>(normal, 0.0);
}
