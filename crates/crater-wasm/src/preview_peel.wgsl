struct PreviewUniforms {
    view_projection: mat4x4<f32>,
    model: mat4x4<f32>,
    color: vec4<f32>,
};

struct PeelVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: PreviewUniforms;
@group(0) @binding(1) var previous_peel_depth: texture_2d<f32>;

@vertex
fn vertex_main(@location(0) position: vec3<f32>) -> PeelVertexOutput {
    var output: PeelVertexOutput;
    output.clip_position = uniforms.view_projection * uniforms.model * vec4<f32>(position, 1.0);
    return output;
}

struct DepthCaptureOutput {
    @location(0) value: f32,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn depth_capture_fragment(input: PeelVertexOutput) -> DepthCaptureOutput {
    var output: DepthCaptureOutput;
    output.value = input.clip_position.z;
    output.depth = input.clip_position.z;
    return output;
}

@fragment
fn depth_peel_fragment(input: PeelVertexOutput) -> DepthCaptureOutput {
    let texel = vec2<i32>(i32(input.clip_position.x), i32(input.clip_position.y));
    let previous_depth = textureLoad(previous_peel_depth, texel, 0).x;
    let depth = input.clip_position.z;
    let depth_epsilon = max(0.000001, abs(previous_depth) * 0.000002);
    if previous_depth >= 0.999999 || depth <= previous_depth + depth_epsilon {
        discard;
    }
    var output: DepthCaptureOutput;
    output.value = depth;
    output.depth = depth;
    return output;
}
