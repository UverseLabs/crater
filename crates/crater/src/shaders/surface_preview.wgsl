struct SurfacePreviewParams {
    // A vertices, total source vertices, A triangles, selected source triangles.
    counts0: vec4<u32>,
    // Patch vertices, patch triangles, selected source vertices, reversal flags.
    counts1: vec4<u32>,
    world_from_local_a: mat4x4<f32>,
    world_from_local_b: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> params: SurfacePreviewParams;
@group(0) @binding(1) var<storage, read> source_vertices: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> source_triangles: array<vec4<u32>>;
// Compact mode: selected source triangle IDs / source vertex remap.
// Direct mode:  source selection bitset / per-word exclusive triangle prefix.
@group(0) @binding(3) var<storage, read> source_selection: array<u32>;
@group(0) @binding(4) var<storage, read> source_mapping: array<u32>;
@group(0) @binding(5) var<storage, read> patch_vertices: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> patch_triangles: array<vec4<u32>>;
// Original source triangle ID -> leaf-packed triangle slot. The buffer is a
// one-word placeholder when the resident scene retains original ordering.
@group(0) @binding(7) var<storage, read> source_triangle_mapping: array<u32>;
@group(0) @binding(8) var<storage, read_write> output_vertices: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> output_indices: array<u32>;

// Source vertices must match the CPU's `glam::Mat4::transform_point3`
// bit for bit: the exact surface Boolean takes those world f32 positions as
// its input, and the preview must equal the CPU result. glam evaluates
// ((X*x + Y*y) + Z*z) + W without fused multiply-adds; every intermediate is
// passed through an integer XOR with a zero the compiler cannot fold, so
// drivers neither contract nor reassociate it. The zero is bit 31 of the
// uniform flags word, which the host never sets. (A zero derived from
// `arrayLength(...) >> 31` is folded by known-bits analysis: a byte size
// divided by four is below 2^30. The NVIDIA DX12 and Vulkan compilers then
// fuse the transform, which `gpu_surface_preview_dx12` detects.)
fn opaque(value: vec4<f32>) -> vec4<f32> {
    let zero = params.counts1.w & 0x80000000u;
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(value) ^ vec4<u32>(zero));
}

fn transform_point(matrix: mat4x4<f32>, point: vec3<f32>) -> vec4<f32> {
    var result = opaque(matrix[0] * point.x);
    result = opaque(opaque(matrix[1] * point.y) + result);
    result = opaque(opaque(matrix[2] * point.z) + result);
    return opaque(matrix[3] + result);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let item = invocation.x;
    let vertex_count_a = params.counts0.x;
    let source_vertex_count = params.counts0.y;
    let selected_vertex_count = params.counts1.z;
    let patch_vertex_count = params.counts1.x;
    let direct_source = (params.counts1.w & 4u) != 0u;
    let packed_source_triangles = (params.counts1.w & 8u) != 0u;
    if item < source_vertex_count {
        var output_vertex = item;
        if !direct_source {
            output_vertex = source_mapping[item];
        }
        if direct_source || output_vertex != 0xffffffffu {
            if item < vertex_count_a {
                output_vertices[output_vertex] =
                    transform_point(params.world_from_local_a, source_vertices[item].xyz);
            } else {
                output_vertices[output_vertex] =
                    transform_point(params.world_from_local_b, source_vertices[item].xyz);
            }
        }
    } else if item < source_vertex_count + patch_vertex_count {
        output_vertices[params.counts1.z + item - source_vertex_count] =
            patch_vertices[item - source_vertex_count];
    }

    let triangle_count_a = params.counts0.z;
    let selected_count = params.counts0.w;
    let patch_triangle_count = params.counts1.y;
    let source_triangle_count = arrayLength(&source_triangles);
    let compact_source_item = !direct_source && item < selected_count;
    var source_selected = compact_source_item;
    var source_id = item;
    var output_triangle = item;
    if compact_source_item {
        source_id = source_selection[item];
    } else if direct_source && item < source_triangle_count {
        let word_id = item >> 5u;
        let bit_id = item & 31u;
        let word = source_selection[word_id];
        source_selected = (word & (1u << bit_id)) != 0u;
        let lower_bits = (1u << bit_id) - 1u;
        output_triangle = source_mapping[word_id] + countOneBits(word & lower_bits);
    }
    if source_selected {
        let triangle_slot = select(
            source_id,
            source_triangle_mapping[source_id],
            packed_source_triangles,
        );
        let source = source_triangles[triangle_slot];
        let reverse_a = params.counts1.w & 1u;
        let reverse_b = (params.counts1.w >> 1u) & 1u;
        let reverse = select(reverse_b, reverse_a, source_id < triangle_count_a);
        let output = output_triangle * 3u;
        var index_a = source.x;
        var index_b = source.y;
        var index_c = source.z;
        if !direct_source {
            index_a = source_mapping[source.x];
            index_b = source_mapping[source.y];
            index_c = source_mapping[source.z];
        }
        output_indices[output] = index_a;
        if reverse == 0u {
            output_indices[output + 1u] = index_b;
            output_indices[output + 2u] = index_c;
        } else {
            output_indices[output + 1u] = index_c;
            output_indices[output + 2u] = index_b;
        }
    }

    if item < patch_triangle_count {
        let patch_id = item;
        let triangle = patch_triangles[patch_id];
        let output_triangle = selected_count + patch_id;
        let output = output_triangle * 3u;
        var a: u32;
        var b: u32;
        var c: u32;
        if triangle.x < source_vertex_count {
            a = triangle.x;
            if !direct_source {
                a = source_mapping[triangle.x];
            }
        } else {
            a = selected_vertex_count + triangle.x - source_vertex_count;
        }
        if triangle.y < source_vertex_count {
            b = triangle.y;
            if !direct_source {
                b = source_mapping[triangle.y];
            }
        } else {
            b = selected_vertex_count + triangle.y - source_vertex_count;
        }
        if triangle.z < source_vertex_count {
            c = triangle.z;
            if !direct_source {
                c = source_mapping[triangle.z];
            }
        } else {
            c = selected_vertex_count + triangle.z - source_vertex_count;
        }
        output_indices[output] = a;
        output_indices[output + 1u] = b;
        output_indices[output + 2u] = c;
    }
}
