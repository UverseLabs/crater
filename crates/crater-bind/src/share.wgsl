// Copies rows between a tightly packed array of Crater and memory that has the
// layout of another program.
struct Parameters {
    count: u32,
    components: u32,
    // Words from one row to the next in the other program's memory, and the
    // first word there.
    stride: u32,
    first: u32,
    format: u32,
    // 1 from the other program to Crater.
    inwards: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

const ROW = 65535u * 128u;
// Two numbers of 16 bits in each word, without gaps.
const SHORTS = 1u;
// Four numbers from 0 to 1 in one word.
const BYTES = 2u;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let item = id.x + id.y * ROW;
    if p.format == SHORTS {
        if item >= p.count { return; }
        if p.inwards == 1u {
            result[item] = (source[p.first + item / 2u] >> ((item & 1u) * 16u)) & 0xffffu;
            return;
        }
        // One thread writes both halves of a word.
        if (item & 1u) == 1u { return; }
        let at = p.first + item / 2u;
        var high = result[at] >> 16u;
        if item + 1u < p.count { high = source[item + 1u]; }
        result[at] = (source[item] & 0xffffu) | (high << 16u);
        return;
    }
    if item >= p.count { return; }
    let own = item * p.components;
    let other = p.first + item * p.stride;
    if p.format == BYTES {
        if p.inwards == 1u {
            let color = bitcast<vec4u>(unpack4x8unorm(source[other]));
            for (var c = 0u; c < 4u; c++) { result[own + c] = color[c]; }
        } else {
            let color = vec4u(source[own], source[own + 1u], source[own + 2u], source[own + 3u]);
            result[other] = pack4x8unorm(bitcast<vec4f>(color));
        }
        return;
    }
    for (var c = 0u; c < p.components; c++) {
        if p.inwards == 1u {
            result[own + c] = source[other + c];
        } else {
            result[other + c] = source[own + c];
        }
    }
}
