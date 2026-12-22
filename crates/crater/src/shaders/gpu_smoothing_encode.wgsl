// Lossless compressed download of smoothed positions (see
// `gpu_smoothing_encoded.rs`).
struct EncodeParams {
    count: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
}

@group(0) @binding(0) var<uniform> params: EncodeParams;
// Positions are read as raw bits (u32), so no backend can canonicalize NaN
// payloads or flush subnormals.
@group(0) @binding(1) var<storage, read> current_bits: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> source_bits: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> encoded: array<u32>;
@group(0) @binding(4) var<storage, read_write> chunk_words: array<u32>;

// Each coordinate is sent as the zigzag of
// the wrapping difference of its f32 bits from the source's (the host keeps
// the source and adds it back). Blocks of 32 vertices store each component
// with the block's widest difference width w (0..=32), as 32 w-bit values
// in exactly w words. One workgroup encodes a chunk of 256 blocks into its
// own region of CHUNK_WORDS words: 256 block headers (the three widths as
// bytes), then the blocks' words in order; `chunk_words` gets the region's
// used length, so the host copies only the used words.
const ENCODE_BLOCKS: u32 = 256u;
const CHUNK_WORDS: u32 = 256u + 256u * 96u;

var<workgroup> encode_scan: array<u32, 256>;

fn coordinate_delta(vertex: u32, component: u32) -> u32 {
    if vertex >= params.count {
        return 0u;
    }
    // Zigzag of the wrapping difference, in u32 arithmetic throughout.
    let difference = current_bits[vertex][component] - source_bits[vertex][component];
    return (difference << 1u) ^ (0u - (difference >> 31u));
}

@compute @workgroup_size(256)
fn encode_positions(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let chunk = workgroup_id.x + workgroup_id.y * workgroups.x;
    let first = (chunk * ENCODE_BLOCKS + local) * 32u;
    var widths = vec3<u32>(0u);
    for (var component = 0u; component < 3u; component += 1u) {
        var bits = 0u;
        for (var i = 0u; i < 32u; i += 1u) {
            bits = bits | coordinate_delta(first + i, component);
        }
        widths[component] = 32u - countLeadingZeros(bits);
    }
    let words = widths.x + widths.y + widths.z;
    // Inclusive scan of the blocks' word counts (constant bounds and
    // barriers in uniform control flow for every backend).
    encode_scan[local] = words;
    workgroupBarrier();
    for (var step = 1u; step < ENCODE_BLOCKS; step = step << 1u) {
        let add = select(0u, encode_scan[select(0u, local - step, local >= step)], local >= step);
        workgroupBarrier();
        encode_scan[local] = encode_scan[local] + add;
        workgroupBarrier();
    }
    let chunks = (params.count + ENCODE_BLOCKS * 32u - 1u) / (ENCODE_BLOCKS * 32u);
    if chunk >= chunks {
        return;
    }
    let base = chunk * CHUNK_WORDS;
    encoded[base + local] = widths.x | (widths.y << 8u) | (widths.z << 16u);
    if local == ENCODE_BLOCKS - 1u {
        chunk_words[chunk] = ENCODE_BLOCKS + encode_scan[local];
    }
    var out = base + ENCODE_BLOCKS + encode_scan[local] - words;
    for (var component = 0u; component < 3u; component += 1u) {
        let width = widths[component];
        if width == 0u {
            continue;
        }
        // Value i occupies bits [i * width, (i + 1) * width); 32 values
        // fill exactly `width` words.
        var word = 0u;
        var filled = 0u;
        for (var i = 0u; i < 32u; i += 1u) {
            let value = coordinate_delta(first + i, component);
            word = word | (value << filled);
            filled += width;
            if filled >= 32u {
                encoded[out] = word;
                out += 1u;
                filled -= 32u;
                word = select(0u, value >> (width - filled), filled > 0u);
            }
        }
    }
}
