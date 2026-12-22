// Packs the (signed) squared distance `w` of every closest projection into a
// dense f32 array, so a distance download reads 4 instead of 16 bytes per
// query; the CPU takes the square root and sign exactly as before.
@group(0) @binding(0) var<storage, read> projections: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> packed: array<f32>;

@compute @workgroup_size(256)
fn pack_squared_distances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if index < arrayLength(&packed) {
        packed[index] = projections[index].w;
    }
}
