// Writes one item per row from a buffer of the engine into a tightly packed
// buffer of its own, in the order that the caller knows.
struct Parameters {
    count: u32,
    components: u32,
    // Words from one source item to the next, and the first word to read.
    stride: u32,
    first: u32,
    // Where the output starts, in items.
    start: u32,
    mapped: u32,
    mode: u32,
    // For mode 3: a word with flags, and the one that must be set.
    flag_word: u32,
    flag: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> target_words: array<u32>;
@group(0) @binding(3) var<storage, read> source_of: array<u32>;

const NONE = 0xffffffffu;
const ROW = 65535u * 128u;
const COPY = 0u;
const FROM_F64 = 1u;
// A signed squared distance.
const SIGNED_ROOT = 2u;
const FLAGGED = 3u;
// A vector of three, with a length of one.
const DIRECTION = 4u;

fn from_f64(low: u32, high: u32) -> u32 {
    let sign = high & 0x80000000u;
    let exponent = (high >> 20u) & 0x7ffu;
    if exponent >= 1151u { return sign | 0x7f800000u; }
    if exponent <= 896u { return sign; }
    let mantissa = ((high & 0xfffffu) << 3u) | (low >> 29u);
    let rest = low & 0x1fffffffu;
    let up = rest > 0x10000000u || (rest == 0x10000000u && (mantissa & 1u) == 1u);
    return sign | ((((exponent - 896u) << 23u) | mantissa) + select(0u, 1u, up));
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let item = id.x + id.y * ROW;
    if item >= p.count { return; }
    var from_item = item;
    if p.mapped == 1u {
        from_item = source_of[item];
        // What the buffer already holds stays.
        if from_item == NONE { return; }
    }
    let at = from_item * p.stride + p.first;
    let to = (p.start + item) * p.components;
    for (var c = 0u; c < p.components; c++) {
        var word: u32;
        switch p.mode {
            case FROM_F64: { word = from_f64(source[at + c * 2u], source[at + c * 2u + 1u]); }
            case SIGNED_ROOT: {
                let bits = source[at + c];
                word = bitcast<u32>(sqrt(bitcast<f32>(bits & 0x7fffffffu))) | (bits & 0x80000000u);
            }
            case FLAGGED: {
                word = source[at + c];
                if (source[from_item * p.stride + p.flag_word] & p.flag) == 0u { return; }
            }
            case DIRECTION: {
                let v = vec3f(bitcast<f32>(source[at]), bitcast<f32>(source[at + 1u]), bitcast<f32>(source[at + 2u]));
                let size = length(v);
                word = bitcast<u32>(select(0.0, v[c] / size, size > 0.0));
            }
            default: { word = source[at + c]; }
        }
        target_words[to + c] = word;
    }
}
