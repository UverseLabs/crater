// The matrix of a registration, from the state that the engine leaves: a
// rotation as a quaternion, a translation and, for one of the methods, a size.
struct Parameters {
    count: u32,
    scaled: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> matrix: array<f32>;

@compute @workgroup_size(1)
fn main() {
    let q = vec4f(state[0], state[1], state[2], state[3]);
    let size = select(1.0, state[24], p.scaled == 1u);
    let twice = q.xyz * 2.0;
    let columns = array(
        vec3f(1.0 - q.y * twice.y - q.z * twice.z, q.x * twice.y + q.w * twice.z, q.x * twice.z - q.w * twice.y),
        vec3f(q.x * twice.y - q.w * twice.z, 1.0 - q.x * twice.x - q.z * twice.z, q.y * twice.z + q.w * twice.x),
        vec3f(q.x * twice.z + q.w * twice.y, q.y * twice.z - q.w * twice.x, 1.0 - q.x * twice.x - q.y * twice.y),
    );
    for (var k = 0u; k < 3u; k++) {
        matrix[k] = columns[0][k] * size;
        matrix[4u + k] = columns[1][k] * size;
        matrix[8u + k] = columns[2][k] * size;
        matrix[12u + k] = state[4u + k];
    }
    matrix[3] = 0.0;
    matrix[7] = 0.0;
    matrix[11] = 0.0;
    matrix[15] = 1.0;
}
