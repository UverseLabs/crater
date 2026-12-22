const PREFIX_BLOCK_WORDS: u32 = 256u;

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

struct SurfaceState {
    count: atomic<u32>,
    capacity: u32,
    _padding_0: u32,
    _padding_1: u32,
};

// The first five fields exactly match DrawIndexedIndirectArgs. Remaining
// fields are compute-only diagnostics and fail-closed capacity guards.
struct RenderState {
    index_count: atomic<u32>,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    vertex_count: atomic<u32>,
    active_cell_count: atomic<u32>,
    overflow: atomic<u32>,
    vertex_capacity: u32,
    index_capacity: u32,
    _padding_0: u32,
    _padding_1: u32,
};

struct DispatchState {
    x: u32,
    y: u32,
    z: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> output_field: array<f32>;
@group(0) @binding(2) var<storage, read> surface_cell_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> cell_word_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_block_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> surface_state: SurfaceState;
@group(0) @binding(6) var<storage, read_write> edge_words: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> edge_word_offsets: array<u32>;
@group(0) @binding(8) var<storage, read_write> edge_block_offsets: array<u32>;
@group(0) @binding(9) var<storage, read_write> triangle_counts: array<u32>;
@group(0) @binding(10) var<storage, read_write> triangle_offsets: array<u32>;
@group(0) @binding(11) var<storage, read_write> triangle_block_offsets: array<u32>;
@group(0) @binding(12) var<storage, read_write> render_vertices: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> render_indices: array<u32>;
@group(0) @binding(14) var<storage, read_write> render_state: RenderState;
@group(0) @binding(15) var<storage, read_write> remap_dispatch: DispatchState;
@group(0) @binding(16) var<storage, read_write> soup_edge_ids: array<u32>;

const CUBE_CORNERS: array<vec3<u32>, 8> = array<vec3<u32>, 8>(
    vec3<u32>(0u, 0u, 0u),
    vec3<u32>(1u, 0u, 0u),
    vec3<u32>(0u, 1u, 0u),
    vec3<u32>(1u, 1u, 0u),
    vec3<u32>(0u, 0u, 1u),
    vec3<u32>(1u, 0u, 1u),
    vec3<u32>(0u, 1u, 1u),
    vec3<u32>(1u, 1u, 1u),
);

const TETRAHEDRA: array<vec4<u32>, 6> = array<vec4<u32>, 6>(
    vec4<u32>(0u, 1u, 3u, 7u),
    vec4<u32>(0u, 1u, 5u, 7u),
    vec4<u32>(0u, 2u, 3u, 7u),
    vec4<u32>(0u, 2u, 6u, 7u),
    vec4<u32>(0u, 4u, 5u, 7u),
    vec4<u32>(0u, 4u, 6u, 7u),
);

const TETRAHEDRON_EDGES: array<vec2<u32>, 6> = array<vec2<u32>, 6>(
    vec2<u32>(0u, 1u),
    vec2<u32>(0u, 2u),
    vec2<u32>(0u, 3u),
    vec2<u32>(1u, 2u),
    vec2<u32>(1u, 3u),
    vec2<u32>(2u, 3u),
);

fn lower_bit_mask(bit: u32) -> u32 {
    if bit == 0u {
        return 0u;
    }
    return (1u << bit) - 1u;
}

fn cell_coordinates(cell_index: u32, dimensions: vec3<u32>) -> vec3<u32> {
    let cell_dimensions = dimensions - vec3<u32>(1u);
    return vec3<u32>(
        cell_index % cell_dimensions.x,
        (cell_index / cell_dimensions.x) % cell_dimensions.y,
        cell_index / (cell_dimensions.x * cell_dimensions.y),
    );
}

fn cell_corner_ids(cell: vec3<u32>, dimensions: vec3<u32>) -> array<u32, 8> {
    var ids: array<u32, 8>;
    let layer_stride = dimensions.x * dimensions.y;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        let point = cell + CUBE_CORNERS[corner];
        ids[corner] = point.z * layer_stride + point.y * dimensions.x + point.x;
    }
    return ids;
}

fn cell_distances(ids: array<u32, 8>) -> array<f32, 8> {
    var distances: array<f32, 8>;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        distances[corner] = output_field[ids[corner]];
    }
    return distances;
}

fn regularized_distance(distance: f32) -> f32 {
    let epsilon = max(min(min(abs(params.grid_step.x), abs(params.grid_step.y)), abs(params.grid_step.z)), 1.0e-8) * 5.0e-3;
    if distance == 0.0 {
        return epsilon;
    }
    if abs(distance) < epsilon {
        return sign(distance) * epsilon;
    }
    return distance;
}

// Freudenthal tetrahedra use exactly seven monotone lattice-edge families.
// A dense family-local ID makes global welding a bitset/prefix problem rather
// than a contended hash-table problem.
fn lattice_edge_id(
    cell: vec3<u32>,
    cube_a: u32,
    cube_b: u32,
    dimensions: vec3<u32>,
) -> u32 {
    let endpoint_a = cell + CUBE_CORNERS[cube_a];
    let endpoint_b = cell + CUBE_CORNERS[cube_b];
    let start = min(endpoint_a, endpoint_b);
    let delta = max(endpoint_a, endpoint_b) - start;
    let width = dimensions.x;
    let height = dimensions.y;
    let depth = dimensions.z;
    let x_count = (width - 1u) * height * depth;
    let y_count = width * (height - 1u) * depth;
    let z_count = width * height * (depth - 1u);
    let xy_count = (width - 1u) * (height - 1u) * depth;
    let xz_count = (width - 1u) * height * (depth - 1u);
    let yz_count = width * (height - 1u) * (depth - 1u);

    if all(delta == vec3<u32>(1u, 0u, 0u)) {
        return (start.z * height + start.y) * (width - 1u) + start.x;
    }
    if all(delta == vec3<u32>(0u, 1u, 0u)) {
        return x_count + (start.z * (height - 1u) + start.y) * width + start.x;
    }
    if all(delta == vec3<u32>(0u, 0u, 1u)) {
        return x_count + y_count + (start.z * height + start.y) * width + start.x;
    }
    if all(delta == vec3<u32>(1u, 1u, 0u)) {
        return x_count + y_count + z_count
            + (start.z * (height - 1u) + start.y) * (width - 1u) + start.x;
    }
    if all(delta == vec3<u32>(1u, 0u, 1u)) {
        return x_count + y_count + z_count + xy_count
            + (start.z * height + start.y) * (width - 1u) + start.x;
    }
    if all(delta == vec3<u32>(0u, 1u, 1u)) {
        return x_count + y_count + z_count + xy_count + xz_count
            + (start.z * (height - 1u) + start.y) * width + start.x;
    }
    return x_count + y_count + z_count + xy_count + xz_count + yz_count
        + (start.z * (height - 1u) + start.y) * (width - 1u) + start.x;
}

fn lattice_edge_endpoints(edge_id: u32, dimensions: vec3<u32>) -> array<vec3<u32>, 2> {
    let width = dimensions.x;
    let height = dimensions.y;
    let depth = dimensions.z;
    let x_count = (width - 1u) * height * depth;
    let y_count = width * (height - 1u) * depth;
    let z_count = width * height * (depth - 1u);
    let xy_count = (width - 1u) * (height - 1u) * depth;
    let xz_count = (width - 1u) * height * (depth - 1u);
    let yz_count = width * (height - 1u) * (depth - 1u);
    var local = edge_id;
    var start = vec3<u32>(0u);
    var delta = vec3<u32>(0u);

    if local < x_count {
        start.x = local % (width - 1u);
        start.y = (local / (width - 1u)) % height;
        start.z = local / ((width - 1u) * height);
        delta = vec3<u32>(1u, 0u, 0u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= x_count;
    if local < y_count {
        start.x = local % width;
        start.y = (local / width) % (height - 1u);
        start.z = local / (width * (height - 1u));
        delta = vec3<u32>(0u, 1u, 0u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= y_count;
    if local < z_count {
        start.x = local % width;
        start.y = (local / width) % height;
        start.z = local / (width * height);
        delta = vec3<u32>(0u, 0u, 1u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= z_count;
    if local < xy_count {
        start.x = local % (width - 1u);
        start.y = (local / (width - 1u)) % (height - 1u);
        start.z = local / ((width - 1u) * (height - 1u));
        delta = vec3<u32>(1u, 1u, 0u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= xy_count;
    if local < xz_count {
        start.x = local % (width - 1u);
        start.y = (local / (width - 1u)) % height;
        start.z = local / ((width - 1u) * height);
        delta = vec3<u32>(1u, 0u, 1u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= xz_count;
    if local < yz_count {
        start.x = local % width;
        start.y = (local / width) % (height - 1u);
        start.z = local / (width * (height - 1u));
        delta = vec3<u32>(0u, 1u, 1u);
        return array<vec3<u32>, 2>(start, start + delta);
    }
    local -= yz_count;
    start.x = local % (width - 1u);
    start.y = (local / (width - 1u)) % (height - 1u);
    start.z = local / ((width - 1u) * (height - 1u));
    delta = vec3<u32>(1u, 1u, 1u);
    return array<vec3<u32>, 2>(start, start + delta);
}

fn edge_vertex_index(edge_id: u32) -> u32 {
    let word_index = edge_id / 32u;
    let bit = edge_id % 32u;
    let block_index = word_index / PREFIX_BLOCK_WORDS;
    return edge_block_offsets[block_index]
        + edge_word_offsets[word_index]
        + countOneBits(atomicLoad(&edge_words[word_index]) & lower_bit_mask(bit));
}

fn lattice_position(point: vec3<u32>) -> vec3<f32> {
    return params.grid_min.xyz + vec3<f32>(point) * params.grid_step.xyz;
}

@compute @workgroup_size(1)
fn scan_cell_word_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let block_index = invocation.x;
    let first_word = block_index * PREFIX_BLOCK_WORDS;
    if first_word >= arrayLength(&surface_cell_words) {
        return;
    }
    var running = 0u;
    for (var local_word = 0u; local_word < PREFIX_BLOCK_WORDS; local_word += 1u) {
        let word_index = first_word + local_word;
        if word_index >= arrayLength(&surface_cell_words) {
            break;
        }
        cell_word_offsets[word_index] = running;
        running += countOneBits(surface_cell_words[word_index]);
    }
    cell_block_offsets[block_index] = running;
}

@compute @workgroup_size(1)
fn scan_cell_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    var running = 0u;
    for (var block_index = 0u; block_index < arrayLength(&cell_block_offsets); block_index += 1u) {
        let block_count = cell_block_offsets[block_index];
        cell_block_offsets[block_index] = running;
        running += block_count;
    }
    atomicStore(&surface_state.count, running);
    atomicStore(&render_state.active_cell_count, running);
    if running > surface_state.capacity {
        atomicStore(&render_state.overflow, 1u);
    }
}

@compute @workgroup_size(256)
fn mark_edges_and_count_triangles(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let word_index = invocation.x;
    if word_index >= arrayLength(&surface_cell_words) {
        return;
    }
    let packed = surface_cell_words[word_index];
    if packed == 0u {
        return;
    }
    let dimensions = params.dimensions_operation.xyz;
    let first_cell = word_index * 32u;
    let block_index = word_index / PREFIX_BLOCK_WORDS;
    for (var bit = 0u; bit < 32u; bit += 1u) {
        if (packed & (1u << bit)) == 0u {
            continue;
        }
        let slot = cell_block_offsets[block_index]
            + cell_word_offsets[word_index]
            + countOneBits(packed & lower_bit_mask(bit));
        if slot >= surface_state.capacity {
            atomicStore(&render_state.overflow, 1u);
            continue;
        }
        let cell = cell_coordinates(first_cell + bit, dimensions);
        let ids = cell_corner_ids(cell, dimensions);
        let distances = cell_distances(ids);
        var emitted_indices = 0u;
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                if (distances[cube_a] < 0.0) == (distances[cube_b] < 0.0) {
                    continue;
                }
                let dense_edge = lattice_edge_id(cell, cube_a, cube_b, dimensions);
                atomicOr(&edge_words[dense_edge / 32u], 1u << (dense_edge % 32u));
                crossing_count += 1u;
            }
            if crossing_count == 3u {
                emitted_indices += 3u;
            } else if crossing_count == 4u {
                emitted_indices += 6u;
            }
        }
        triangle_counts[slot] = emitted_indices;
    }
}

// Preview mode trades stable triangle ordering for fewer passes: each active
// cell allocates one contiguous index batch in a combined mark/emit dispatch.
// Vertex IDs remain deterministic; the later remap converts each dense edge ID
// in place after the edge prefix.
@compute @workgroup_size(256)
fn mark_edges_and_emit_triangle_edges(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let word_index = invocation.x;
    if word_index >= arrayLength(&surface_cell_words) {
        return;
    }
    let packed = surface_cell_words[word_index];
    if packed == 0u {
        return;
    }
    let dimensions = params.dimensions_operation.xyz;
    let first_cell = word_index * 32u;
    for (var bit = 0u; bit < 32u; bit += 1u) {
        if (packed & (1u << bit)) == 0u {
            continue;
        }
        let active_slot = atomicAdd(&surface_state.count, 1u);
        if active_slot >= surface_state.capacity {
            atomicStore(&render_state.overflow, 1u);
            continue;
        }
        let cell = cell_coordinates(first_cell + bit, dimensions);
        let ids = cell_corner_ids(cell, dimensions);
        var distances = cell_distances(ids);
        for (var corner = 0u; corner < 8u; corner += 1u) {
            distances[corner] = regularized_distance(distances[corner]);
        }
        var local_index_count = 0u;
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                if (distances[cube_a] < 0.0) == (distances[cube_b] < 0.0) {
                    continue;
                }
                let dense_edge = lattice_edge_id(cell, cube_a, cube_b, dimensions);
                atomicOr(&edge_words[dense_edge / 32u], 1u << (dense_edge % 32u));
                crossing_count += 1u;
            }
            if crossing_count == 3u {
                local_index_count += 3u;
            } else if crossing_count == 4u {
                local_index_count += 6u;
            }
        }
        let output_base = atomicAdd(&render_state.index_count, local_index_count);
        if output_base + local_index_count > render_state.index_capacity {
            atomicStore(&render_state.overflow, 1u);
            continue;
        }

        var output_offset = output_base;
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_edges: array<u32, 4>;
            var crossing_positions: array<vec3<f32>, 4>;
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                let distance_a = distances[cube_a];
                let distance_b = distances[cube_b];
                if (distance_a < 0.0) == (distance_b < 0.0) {
                    continue;
                }
                let dense_edge = lattice_edge_id(cell, cube_a, cube_b, dimensions);
                let interpolation = clamp(distance_a / (distance_a - distance_b), 0.0, 1.0);
                crossing_edges[crossing_count] = dense_edge;
                crossing_positions[crossing_count] = mix(
                    lattice_position(cell + CUBE_CORNERS[cube_a]),
                    lattice_position(cell + CUBE_CORNERS[cube_b]),
                    interpolation,
                );
                crossing_count += 1u;
            }
            if crossing_count < 3u {
                continue;
            }

            var inside_sum = vec3<f32>(0.0);
            var outside_sum = vec3<f32>(0.0);
            var inside_count = 0u;
            var outside_count = 0u;
            var sign_mask = 0u;
            for (var local_corner = 0u; local_corner < 4u; local_corner += 1u) {
                let cube_corner = tetrahedron[local_corner];
                let position = lattice_position(cell + CUBE_CORNERS[cube_corner]);
                if distances[cube_corner] < 0.0 {
                    inside_sum += position;
                    inside_count += 1u;
                    sign_mask |= 1u << local_corner;
                } else {
                    outside_sum += position;
                    outside_count += 1u;
                }
            }
            let outward = outside_sum / f32(outside_count) - inside_sum / f32(inside_count);
            if crossing_count == 3u {
                var second = 1u;
                var third = 2u;
                if dot(
                    cross(
                        crossing_positions[1] - crossing_positions[0],
                        crossing_positions[2] - crossing_positions[0],
                    ),
                    outward,
                ) < 0.0 {
                    second = 2u;
                    third = 1u;
                }
                render_indices[output_offset] = crossing_edges[0];
                render_indices[output_offset + 1u] = crossing_edges[second];
                render_indices[output_offset + 2u] = crossing_edges[third];
                output_offset += 3u;
                continue;
            }

            var c0 = 0u;
            var c1 = 0u;
            var c2 = 0u;
            var c3 = 0u;
            if (sign_mask & 1u) != 0u {
                c0 = 0u; c1 = 1u; c2 = 3u; c3 = 2u;
            } else {
                c0 = 0u; c1 = 2u; c2 = 3u; c3 = 1u;
            }
            var first_second = c1;
            var first_third = c2;
            if dot(
                cross(
                    crossing_positions[c1] - crossing_positions[c0],
                    crossing_positions[c2] - crossing_positions[c0],
                ),
                outward,
            ) < 0.0 {
                first_second = c2;
                first_third = c1;
            }
            var second_second = c2;
            var second_third = c3;
            if dot(
                cross(
                    crossing_positions[c2] - crossing_positions[c0],
                    crossing_positions[c3] - crossing_positions[c0],
                ),
                outward,
            ) < 0.0 {
                second_second = c3;
                second_third = c2;
            }
            render_indices[output_offset] = crossing_edges[c0];
            render_indices[output_offset + 1u] = crossing_edges[first_second];
            render_indices[output_offset + 2u] = crossing_edges[first_third];
            render_indices[output_offset + 3u] = crossing_edges[c0];
            render_indices[output_offset + 4u] = crossing_edges[second_second];
            render_indices[output_offset + 5u] = crossing_edges[second_third];
            output_offset += 6u;
        }
    }
}

fn write_soup_vertex(slot: u32, edge_id: u32, position: vec3<f32>) {
    render_vertices[slot] = vec4<f32>(position, 1.0);
    render_indices[slot] = slot;
    soup_edge_ids[slot] = edge_id;
}

fn write_soup_triangle(
    output_offset: u32,
    edge_a: u32,
    edge_b: u32,
    edge_c: u32,
    position_a: vec3<f32>,
    position_b: vec3<f32>,
    position_c: vec3<f32>,
    outward: vec3<f32>,
) {
    var second_edge = edge_b;
    var third_edge = edge_c;
    var second_position = position_b;
    var third_position = position_c;
    if dot(cross(position_b - position_a, position_c - position_a), outward) < 0.0 {
        second_edge = edge_c;
        third_edge = edge_b;
        second_position = position_c;
        third_position = position_b;
    }
    write_soup_vertex(output_offset, edge_a, position_a);
    write_soup_vertex(output_offset + 1u, second_edge, second_position);
    write_soup_vertex(output_offset + 2u, third_edge, third_position);
}

// Small/Medium live preview mode deliberately emits one render vertex per
// triangle corner. It eliminates surface classification, global edge marking,
// two prefix scans, vertex emission, and index remapping. The duplicated stream
// remains real oriented Boolean geometry and can be welded exactly on explicit
// diagnostic readback using the dense edge ID stored above.
@compute @workgroup_size(256)
fn emit_triangle_soup(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let word_index = invocation.x;
    let dimensions = params.dimensions_operation.xyz;
    let cell_dimensions = dimensions - vec3<u32>(1u);
    let cell_count = cell_dimensions.x * cell_dimensions.y * cell_dimensions.z;
    let first_cell = word_index * 32u;
    if first_cell >= cell_count {
        return;
    }

    for (var bit = 0u; bit < 32u; bit += 1u) {
        let cell_index = first_cell + bit;
        if cell_index >= cell_count {
            break;
        }
        let cell = cell_coordinates(cell_index, dimensions);
        let ids = cell_corner_ids(cell, dimensions);
        var distances = cell_distances(ids);
        var has_inside = false;
        var has_outside = false;
        for (var corner = 0u; corner < 8u; corner += 1u) {
            distances[corner] = regularized_distance(distances[corner]);
            has_inside = has_inside || distances[corner] < 0.0;
            has_outside = has_outside || distances[corner] >= 0.0;
        }
        if !has_inside || !has_outside {
            continue;
        }

        let active_slot = atomicAdd(&render_state.active_cell_count, 1u);
        if active_slot >= render_state.index_capacity / 36u {
            atomicStore(&render_state.overflow, 1u);
            continue;
        }

        var local_index_count = 0u;
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                if (distances[cube_a] < 0.0) != (distances[cube_b] < 0.0) {
                    crossing_count += 1u;
                }
            }
            if crossing_count == 3u {
                local_index_count += 3u;
            } else if crossing_count == 4u {
                local_index_count += 6u;
            }
        }

        let output_base = atomicAdd(&render_state.index_count, local_index_count);
        if output_base + local_index_count > render_state.index_capacity
            || output_base + local_index_count > render_state.vertex_capacity {
            atomicStore(&render_state.overflow, 1u);
            continue;
        }

        var output_offset = output_base;
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_edges: array<u32, 4>;
            var crossing_positions: array<vec3<f32>, 4>;
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                let distance_a = distances[cube_a];
                let distance_b = distances[cube_b];
                if (distance_a < 0.0) == (distance_b < 0.0) {
                    continue;
                }
                let interpolation = clamp(distance_a / (distance_a - distance_b), 0.0, 1.0);
                crossing_edges[crossing_count] = lattice_edge_id(
                    cell,
                    cube_a,
                    cube_b,
                    dimensions,
                );
                crossing_positions[crossing_count] = mix(
                    lattice_position(cell + CUBE_CORNERS[cube_a]),
                    lattice_position(cell + CUBE_CORNERS[cube_b]),
                    interpolation,
                );
                crossing_count += 1u;
            }
            if crossing_count < 3u {
                continue;
            }

            var inside_sum = vec3<f32>(0.0);
            var outside_sum = vec3<f32>(0.0);
            var inside_count = 0u;
            var outside_count = 0u;
            var sign_mask = 0u;
            for (var local_corner = 0u; local_corner < 4u; local_corner += 1u) {
                let cube_corner = tetrahedron[local_corner];
                let position = lattice_position(cell + CUBE_CORNERS[cube_corner]);
                if distances[cube_corner] < 0.0 {
                    inside_sum += position;
                    inside_count += 1u;
                    sign_mask |= 1u << local_corner;
                } else {
                    outside_sum += position;
                    outside_count += 1u;
                }
            }
            let outward = outside_sum / f32(outside_count) - inside_sum / f32(inside_count);
            if crossing_count == 3u {
                write_soup_triangle(
                    output_offset,
                    crossing_edges[0],
                    crossing_edges[1],
                    crossing_edges[2],
                    crossing_positions[0],
                    crossing_positions[1],
                    crossing_positions[2],
                    outward,
                );
                output_offset += 3u;
                continue;
            }

            var c0 = 0u;
            var c1 = 0u;
            var c2 = 0u;
            var c3 = 0u;
            if (sign_mask & 1u) != 0u {
                c0 = 0u; c1 = 1u; c2 = 3u; c3 = 2u;
            } else {
                c0 = 0u; c1 = 2u; c2 = 3u; c3 = 1u;
            }
            write_soup_triangle(
                output_offset,
                crossing_edges[c0],
                crossing_edges[c1],
                crossing_edges[c2],
                crossing_positions[c0],
                crossing_positions[c1],
                crossing_positions[c2],
                outward,
            );
            write_soup_triangle(
                output_offset + 3u,
                crossing_edges[c0],
                crossing_edges[c2],
                crossing_edges[c3],
                crossing_positions[c0],
                crossing_positions[c2],
                crossing_positions[c3],
                outward,
            );
            output_offset += 6u;
        }
    }
}

@compute @workgroup_size(1)
fn finalize_triangle_soup(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    let index_count = atomicLoad(&render_state.index_count);
    if atomicLoad(&render_state.overflow) != 0u
        || index_count > render_state.index_capacity
        || index_count > render_state.vertex_capacity {
        atomicStore(&render_state.index_count, 0u);
        atomicStore(&render_state.vertex_count, 0u);
        return;
    }
    atomicStore(&render_state.vertex_count, index_count);
}

@compute @workgroup_size(1)
fn scan_edge_word_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let block_index = invocation.x;
    let first_word = block_index * PREFIX_BLOCK_WORDS;
    if first_word >= arrayLength(&edge_words) {
        return;
    }
    var running = 0u;
    for (var local_word = 0u; local_word < PREFIX_BLOCK_WORDS; local_word += 1u) {
        let word_index = first_word + local_word;
        if word_index >= arrayLength(&edge_words) {
            break;
        }
        edge_word_offsets[word_index] = running;
        running += countOneBits(atomicLoad(&edge_words[word_index]));
    }
    edge_block_offsets[block_index] = running;
}

@compute @workgroup_size(1)
fn scan_edge_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    var running = 0u;
    for (var block_index = 0u; block_index < arrayLength(&edge_block_offsets); block_index += 1u) {
        let block_count = edge_block_offsets[block_index];
        edge_block_offsets[block_index] = running;
        running += block_count;
    }
    atomicStore(&render_state.vertex_count, running);
    if running > render_state.vertex_capacity {
        atomicStore(&render_state.overflow, 1u);
    }
    let active_count = atomicLoad(&surface_state.count);
    atomicStore(&render_state.active_cell_count, active_count);
    if active_count > surface_state.capacity
        || atomicLoad(&render_state.index_count) > render_state.index_capacity {
        atomicStore(&render_state.overflow, 1u);
    }
    remap_dispatch.x = (atomicLoad(&render_state.index_count) + 255u) / 256u;
    remap_dispatch.y = 1u;
    remap_dispatch.z = 1u;
}

@compute @workgroup_size(256)
fn emit_vertices(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let word_index = invocation.x;
    if word_index >= arrayLength(&edge_words) {
        return;
    }
    let packed = atomicLoad(&edge_words[word_index]);
    if packed == 0u {
        return;
    }
    let dimensions = params.dimensions_operation.xyz;
    let block_index = word_index / PREFIX_BLOCK_WORDS;
    var slot = edge_block_offsets[block_index] + edge_word_offsets[word_index];
    for (var bit = 0u; bit < 32u; bit += 1u) {
        if (packed & (1u << bit)) == 0u {
            continue;
        }
        if slot < render_state.vertex_capacity {
            let dense_edge = word_index * 32u + bit;
            let endpoints = lattice_edge_endpoints(dense_edge, dimensions);
            let layer_stride = dimensions.x * dimensions.y;
            let id_a = endpoints[0].z * layer_stride + endpoints[0].y * dimensions.x + endpoints[0].x;
            let id_b = endpoints[1].z * layer_stride + endpoints[1].y * dimensions.x + endpoints[1].x;
            let distance_a = regularized_distance(output_field[id_a]);
            let distance_b = regularized_distance(output_field[id_b]);
            let interpolation = clamp(distance_a / (distance_a - distance_b), 0.0, 1.0);
            let position = mix(lattice_position(endpoints[0]), lattice_position(endpoints[1]), interpolation);
            render_vertices[slot] = vec4<f32>(position, 1.0);
        }
        slot += 1u;
    }
}

@compute @workgroup_size(256)
fn remap_triangle_edge_ids(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if atomicLoad(&render_state.overflow) != 0u {
        if invocation.x == 0u {
            atomicStore(&render_state.index_count, 0u);
        }
        return;
    }
    let index = invocation.x;
    let index_count = atomicLoad(&render_state.index_count);
    if index >= index_count {
        return;
    }
    render_indices[index] = edge_vertex_index(render_indices[index]);
}

@compute @workgroup_size(1)
fn scan_triangle_blocks(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let block_index = invocation.x;
    let first_slot = block_index * PREFIX_BLOCK_WORDS;
    if first_slot >= arrayLength(&triangle_counts) {
        return;
    }
    let active_count = atomicLoad(&surface_state.count);
    var running = 0u;
    for (var local_slot = 0u; local_slot < PREFIX_BLOCK_WORDS; local_slot += 1u) {
        let slot = first_slot + local_slot;
        if slot >= arrayLength(&triangle_counts) {
            break;
        }
        triangle_offsets[slot] = running;
        if slot < active_count {
            running += triangle_counts[slot];
        }
    }
    triangle_block_offsets[block_index] = running;
}

@compute @workgroup_size(1)
fn scan_triangle_block_offsets(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    var running = 0u;
    for (var block_index = 0u; block_index < arrayLength(&triangle_block_offsets); block_index += 1u) {
        let block_count = triangle_block_offsets[block_index];
        triangle_block_offsets[block_index] = running;
        running += block_count;
    }
    if running > render_state.index_capacity {
        atomicStore(&render_state.overflow, 1u);
    }
    if atomicLoad(&render_state.overflow) == 0u {
        atomicStore(&render_state.index_count, running);
    } else {
        atomicStore(&render_state.index_count, 0u);
    }
}

fn emit_oriented_triangle(
    output_offset: u32,
    index_a: u32,
    index_b: u32,
    index_c: u32,
    position_a: vec3<f32>,
    position_b: vec3<f32>,
    position_c: vec3<f32>,
    outward: vec3<f32>,
) {
    var second = index_b;
    var third = index_c;
    if dot(cross(position_b - position_a, position_c - position_a), outward) < 0.0 {
        second = index_c;
        third = index_b;
    }
    render_indices[output_offset] = index_a;
    render_indices[output_offset + 1u] = second;
    render_indices[output_offset + 2u] = third;
}

@compute @workgroup_size(256)
fn emit_triangle_indices(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if atomicLoad(&render_state.overflow) != 0u {
        return;
    }
    let word_index = invocation.x;
    if word_index >= arrayLength(&surface_cell_words) {
        return;
    }
    let packed = surface_cell_words[word_index];
    if packed == 0u {
        return;
    }
    let dimensions = params.dimensions_operation.xyz;
    let first_cell = word_index * 32u;
    let cell_block = word_index / PREFIX_BLOCK_WORDS;
    for (var bit = 0u; bit < 32u; bit += 1u) {
        if (packed & (1u << bit)) == 0u {
            continue;
        }
        let slot = cell_block_offsets[cell_block]
            + cell_word_offsets[word_index]
            + countOneBits(packed & lower_bit_mask(bit));
        if slot >= surface_state.capacity {
            continue;
        }
        let triangle_block = slot / PREFIX_BLOCK_WORDS;
        var output_offset = triangle_block_offsets[triangle_block] + triangle_offsets[slot];
        let cell = cell_coordinates(first_cell + bit, dimensions);
        let ids = cell_corner_ids(cell, dimensions);
        var distances = cell_distances(ids);
        for (var corner = 0u; corner < 8u; corner += 1u) {
            distances[corner] = regularized_distance(distances[corner]);
        }
        for (var tetra_index = 0u; tetra_index < 6u; tetra_index += 1u) {
            let tetrahedron = TETRAHEDRA[tetra_index];
            var crossing_indices: array<u32, 4>;
            var crossing_positions: array<vec3<f32>, 4>;
            var crossing_count = 0u;
            for (var edge_index = 0u; edge_index < 6u; edge_index += 1u) {
                let tetra_edge = TETRAHEDRON_EDGES[edge_index];
                let cube_a = tetrahedron[tetra_edge.x];
                let cube_b = tetrahedron[tetra_edge.y];
                let distance_a = distances[cube_a];
                let distance_b = distances[cube_b];
                if (distance_a < 0.0) == (distance_b < 0.0) {
                    continue;
                }
                let dense_edge = lattice_edge_id(cell, cube_a, cube_b, dimensions);
                let interpolation = clamp(distance_a / (distance_a - distance_b), 0.0, 1.0);
                crossing_indices[crossing_count] = edge_vertex_index(dense_edge);
                crossing_positions[crossing_count] = mix(
                    lattice_position(cell + CUBE_CORNERS[cube_a]),
                    lattice_position(cell + CUBE_CORNERS[cube_b]),
                    interpolation,
                );
                crossing_count += 1u;
            }
            if crossing_count < 3u {
                continue;
            }

            var inside_sum = vec3<f32>(0.0);
            var outside_sum = vec3<f32>(0.0);
            var inside_count = 0u;
            var outside_count = 0u;
            var sign_mask = 0u;
            for (var local_corner = 0u; local_corner < 4u; local_corner += 1u) {
                let cube_corner = tetrahedron[local_corner];
                let position = lattice_position(cell + CUBE_CORNERS[cube_corner]);
                if distances[cube_corner] < 0.0 {
                    inside_sum += position;
                    inside_count += 1u;
                    sign_mask |= 1u << local_corner;
                } else {
                    outside_sum += position;
                    outside_count += 1u;
                }
            }
            let outward = outside_sum / f32(outside_count) - inside_sum / f32(inside_count);
            if crossing_count == 3u {
                emit_oriented_triangle(
                    output_offset,
                    crossing_indices[0], crossing_indices[1], crossing_indices[2],
                    crossing_positions[0], crossing_positions[1], crossing_positions[2],
                    outward,
                );
                output_offset += 3u;
                continue;
            }

            var c0 = 0u;
            var c1 = 0u;
            var c2 = 0u;
            var c3 = 0u;
            if (sign_mask & 1u) != 0u {
                c0 = 0u; c1 = 1u; c2 = 3u; c3 = 2u;
            } else {
                c0 = 0u; c1 = 2u; c2 = 3u; c3 = 1u;
            }
            emit_oriented_triangle(
                output_offset,
                crossing_indices[c0], crossing_indices[c1], crossing_indices[c2],
                crossing_positions[c0], crossing_positions[c1], crossing_positions[c2],
                outward,
            );
            emit_oriented_triangle(
                output_offset + 3u,
                crossing_indices[c0], crossing_indices[c2], crossing_indices[c3],
                crossing_positions[c0], crossing_positions[c2], crossing_positions[c3],
                outward,
            );
            output_offset += 6u;
        }
    }
}
