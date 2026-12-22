struct PreviewUniforms {
    view_projection: mat4x4<f32>,
    model: mat4x4<f32>,
    color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: PreviewUniforms;

struct RasterCompositeUniforms {
    inverse_view_projection: mat4x4<f32>,
    camera_position: vec4<f32>,
    viewport_and_operation: vec4<u32>,
};

struct FullscreenOutput {
    @builtin(position) position: vec4<f32>,
};

struct RasterCsgOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@group(0) @binding(5) var<uniform> raster: RasterCompositeUniforms;
@group(0) @binding(6) var a_front_depth: texture_2d_array<f32>;
@group(0) @binding(7) var a_back_depth: texture_2d_array<f32>;
@group(0) @binding(8) var b_front_depth: texture_2d_array<f32>;
@group(0) @binding(9) var b_back_depth: texture_2d_array<f32>;

struct RasterDepthEvent {
    depth: f32,
    operand: u32,
    delta: i32,
    padding: u32,
};

@vertex
fn vertex_main(@location(0) position: vec3<f32>) -> VertexOutput {
    let world_position = uniforms.model * vec4<f32>(position, 1.0);
    var output: VertexOutput;
    output.clip_position = uniforms.view_projection * world_position;
    output.world_position = world_position.xyz;
    output.color = uniforms.color;
    return output;
}

@vertex
fn fullscreen_vertex(@builtin(vertex_index) vertex_index: u32) -> FullscreenOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(3.0, 1.0),
    );
    var output: FullscreenOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    return output;
}

fn valid_depth(depth: f32) -> bool {
    return depth >= 0.0 && depth < 0.999999;
}

fn raster_boolean_contains(operation: u32, inside_a: bool, inside_b: bool) -> bool {
    if operation == 0u {
        return inside_a || inside_b;
    }
    if operation == 2u {
        return inside_a && inside_b;
    }
    return inside_a && !inside_b;
}

// `facing`: the visible surface's normal, always towards the camera
// (cross(dpdy, dpdx) of the world position: framebuffer y points down).
fn shade_surface(normal: vec3<f32>, facing: vec3<f32>, base_color: vec3<f32>) -> vec3<f32> {
    let light_direction = normalize(vec3<f32>(0.48, 0.78, 0.39));
    // Day plaster (the marketing site): a colour with a channel above 1.0 is
    // 1 + albedo and gets a high ambient term, so no face turns dark grey.
    // It lights the visible side, whatever the winding or cut state.
    let peak = max(base_color.r, max(base_color.g, base_color.b));
    if peak > 1.0 {
        let n = normalize(facing);
        let day = max(dot(n, light_direction), 0.0);
        let sky = 0.5 + 0.5 * n.y;
        return (base_color - vec3<f32>(1.0)) * (0.5 + day * 0.42 + sky * 0.16);
    }
    let diffuse = max(dot(normalize(normal), light_direction), 0.0);
    let rim = pow(1.0 - abs(normalize(normal).z), 2.0);
    let illumination = 0.24 + diffuse * 0.68 + rim * 0.18;
    return base_color * illumination;
}

fn sort_raster_depth_events(
    events: ptr<function, array<RasterDepthEvent, 16>>,
    event_count: u32,
) {
    for (var index = 1u; index < event_count; index += 1u) {
        let event = (*events)[index];
        var insertion_index = index;
        loop {
            if insertion_index == 0u ||
                (*events)[insertion_index - 1u].depth <= event.depth {
                break;
            }
            (*events)[insertion_index] = (*events)[insertion_index - 1u];
            insertion_index -= 1u;
        }
        (*events)[insertion_index] = event;
    }
}

@fragment
fn raster_csg_fragment(input: FullscreenOutput) -> RasterCsgOutput {
    let texel = vec2<i32>(i32(input.position.x), i32(input.position.y));
    let a_front = textureLoad(a_front_depth, texel, 0, 0).x;
    let a_back = textureLoad(a_back_depth, texel, 0, 0).x;
    let b_front = textureLoad(b_front_depth, texel, 0, 0).x;
    let b_back = textureLoad(b_back_depth, texel, 0, 0).x;
    let a_front_1 = textureLoad(a_front_depth, texel, 1, 0).x;
    let a_back_1 = textureLoad(a_back_depth, texel, 1, 0).x;
    let b_front_1 = textureLoad(b_front_depth, texel, 1, 0).x;
    let b_back_1 = textureLoad(b_back_depth, texel, 1, 0).x;
    let operation = raster.viewport_and_operation.z;
    let depth_layers = clamp(raster.viewport_and_operation.w, 1u, 4u);
    let event_count = depth_layers * 2u + 2u;
    var a_front_2 = 1.0;
    var a_back_2 = 1.0;
    var b_front_2 = 1.0;
    var b_back_2 = 1.0;
    var a_front_3 = 1.0;
    var a_back_3 = 1.0;
    var b_front_3 = 1.0;
    var b_back_3 = 1.0;
    if depth_layers > 2u {
        a_front_2 = textureLoad(a_front_depth, texel, 2, 0).x;
        a_back_2 = textureLoad(a_back_depth, texel, 2, 0).x;
        b_front_2 = textureLoad(b_front_depth, texel, 2, 0).x;
        b_back_2 = textureLoad(b_back_depth, texel, 2, 0).x;
    }
    if depth_layers > 3u {
        a_front_3 = textureLoad(a_front_depth, texel, 3, 0).x;
        a_back_3 = textureLoad(a_back_depth, texel, 3, 0).x;
        b_front_3 = textureLoad(b_front_depth, texel, 3, 0).x;
        b_back_3 = textureLoad(b_back_depth, texel, 3, 0).x;
    }
    let b_depths = array<f32, 8>(
        b_front, b_back, b_front_1, b_back_1,
        b_front_2, b_back_2, b_front_3, b_back_3,
    );
    var b_near = 1.0;
    var b_far = 1.0;
    var b_found = false;
    for (var b_index = 0u; b_index < 8u; b_index += 1u) {
        if valid_depth(b_depths[b_index]) {
            if !b_found {
                b_near = b_depths[b_index];
                b_far = b_depths[b_index];
                b_found = true;
            } else {
                b_near = min(b_near, b_depths[b_index]);
                b_far = max(b_far, b_depths[b_index]);
            }
        }
    }
    var events = array<RasterDepthEvent, 16>(
        RasterDepthEvent(b_near, 1u, 1, 0u),
        RasterDepthEvent(b_far, 1u, -1, 0u),
        RasterDepthEvent(a_front, 0u, 1, 0u),
        RasterDepthEvent(a_back, 0u, -1, 0u),
        RasterDepthEvent(a_front_1, 0u, 1, 0u),
        RasterDepthEvent(a_back_1, 0u, -1, 0u),
        RasterDepthEvent(a_front_2, 0u, 1, 0u),
        RasterDepthEvent(a_back_2, 0u, -1, 0u),
        RasterDepthEvent(a_front_3, 0u, 1, 0u),
        RasterDepthEvent(a_back_3, 0u, -1, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
        RasterDepthEvent(1.0, 0u, 0, 0u),
    );
    sort_raster_depth_events(&events, event_count);
    var selected_depth = 1.0;
    var cut_surface = false;
    var selected_from_b = false;
    var inside_count_a = 0;
    var inside_count_b = 0;
    var event_index = 0u;
    loop {
        if event_index >= event_count || !valid_depth(events[event_index].depth) {
            break;
        }
        let event_depth = events[event_index].depth;
        let inside_before = raster_boolean_contains(
            operation,
            inside_count_a != 0,
            inside_count_b != 0,
        );
        var group_contains_b = false;
        var group_end = event_index;
        loop {
            if group_end >= event_count || !valid_depth(events[group_end].depth) ||
                abs(events[group_end].depth - event_depth) > 0.000002 {
                break;
            }
            if events[group_end].operand == 0u {
                inside_count_a += events[group_end].delta;
            } else {
                inside_count_b += events[group_end].delta;
                group_contains_b = true;
            }
            group_end += 1u;
        }
        let inside_after = raster_boolean_contains(
            operation,
            inside_count_a != 0,
            inside_count_b != 0,
        );
        if inside_before != inside_after {
            selected_depth = event_depth;
            selected_from_b = group_contains_b;
            cut_surface = operation == 1u && selected_from_b;
            break;
        }
        event_index = group_end;
    }

    if !valid_depth(selected_depth) {
        discard;
    }

    let viewport = vec2<f32>(raster.viewport_and_operation.xy);
    let ndc = vec2<f32>(
        input.position.x / viewport.x * 2.0 - 1.0,
        1.0 - input.position.y / viewport.y * 2.0,
    );
    let homogeneous =
        raster.inverse_view_projection * vec4<f32>(ndc, selected_depth, 1.0);
    let world_position = homogeneous.xyz / homogeneous.w;
    var normal = normalize(cross(dpdx(world_position), dpdy(world_position)));
    let facing = -normal;
    if cut_surface {
        normal = -normal;
    }
    var base_color = vec3<f32>(1.0);
    if selected_from_b {
        base_color = vec3<f32>(0.941, 0.298, 0.208);
    }
    var output: RasterCsgOutput;
    output.color = vec4<f32>(shade_surface(normal, facing, base_color), 1.0);
    output.depth = selected_depth;
    return output;
}

@fragment
fn surface_fragment(
    input: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    var normal = normalize(cross(dpdx(input.world_position), dpdy(input.world_position)));
    let facing = -normal;
    if !front_facing {
        normal = -normal;
    }
    if input.color.a < 0.0 {
        normal = -normal;
    }
    return vec4<f32>(shade_surface(normal, facing, input.color.rgb), 1.0);
}

@fragment
fn line_fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    // Day plaster (colour = 1 + albedo): the tool guide is a subtle ink
    // wire that fades with depth, so it never hides the result.
    if (input.color.r > 1.0) {
        let depth = (uniforms.view_projection * vec4<f32>(input.world_position, 1.0)).w;
        let fade = 1.0 - 0.7 * smoothstep(3.4, 5.6, depth);
        return vec4<f32>(0.0, 0.0, 0.0, 0.15 * fade);
    }
    return vec4<f32>(input.color.rgb, 0.92);
}
