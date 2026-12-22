// Compact host emit of `gpu_curvature_field.wgsl`: per vertex the signed
// mean curvature and the interior Gaussian curvature, two words instead of
// the sixteen of the full analysis. The words are copied as u32 bits, never
// through f32, so no backend can change a value on the way (the same bits
// the full download reads). A value the analysis left undefined (its flag
// is clear) becomes the quiet NaN 0x7fc00000.
@group(0) @binding(0) var<storage, read> field: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> scalars: array<vec2<u32>>;

// Flag bits of the fourth vec4's second word, as in gpu_curvature_field.wgsl.
const FLAG_SIGNED: u32 = 16u;
const FLAG_GAUSSIAN: u32 = 32u;
const UNDEFINED: u32 = 0x7fc00000u;

@compute @workgroup_size(256)
fn pack_scalars(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if vertex >= arrayLength(&scalars) {
        return;
    }
    let values = field[vertex * 4u + 2u];
    let flags = field[vertex * 4u + 3u].y;
    scalars[vertex] = vec2<u32>(
        select(UNDEFINED, values.x, (flags & FLAG_SIGNED) != 0u),
        select(UNDEFINED, values.y, (flags & FLAG_GAUSSIAN) != 0u),
    );
}
