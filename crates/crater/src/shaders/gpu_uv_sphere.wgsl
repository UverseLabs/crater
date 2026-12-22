// Direction tables use the same host trigonometry as primitives::uv_sphere.
// All vertices and triangle triples are constructed by this dispatch.
struct Sphere { segments: u32, surface: u32, radius_bits: u32, groups_x: u32 }
@group(0) @binding(0) var<uniform> sphere: Sphere;
@group(0) @binding(1) var<storage, read> factors: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> position_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;

fn product_bits(a: u32, b: u32) -> u32 {
    let ea = (a >> 23u) & 255u;
    let eb = (b >> 23u) & 255u;
    // For finite normal factors with a normal result, hardware multiplication
    // has one f32 rounding. Use integer arithmetic wherever FTZ could matter.
    if ea != 0u && eb != 0u && ea + eb >= 129u {
        return bitcast<u32>(bitcast<f32>(a) * bitcast<f32>(b));
    }
    return f32_bits_from_f64(f64_mul(f64_from_f32_bits(a), f64_from_f32_bits(b)));
}

@compute @workgroup_size(128)
fn build_uv_sphere(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let id = (group.y * sphere.groups_x + group.x) * 128u + lane;
    let stride = sphere.segments;
    let bottom = sphere.surface + 1u;
    if id <= bottom {
        var p = vec3<u32>(0u, sphere.radius_bits, 0u);
        if id == bottom {
            p.y = p.y ^ 0x80000000u;
        } else if id != 0u {
            let offset = id - 1u;
            let dir = factors[offset % stride];
            let ring = factors[stride + offset / stride];
            p = vec3<u32>(product_bits(ring.y, dir.x), ring.x, product_bits(ring.y, dir.y));
        }
        position_words[3u * id] = p.x;
        position_words[3u * id + 1u] = p.y;
        position_words[3u * id + 2u] = p.z;
    }
    if id >= sphere.surface * 2u { return; }
    let cap_start = sphere.surface * 2u - stride;
    var tri: vec3<u32>;
    if id < stride {
        tri = vec3<u32>(0u, 1u + (id + 1u) % stride, 1u + id);
    } else if id >= cap_start {
        let col = id - cap_start;
        let last = bottom - stride;
        tri = vec3<u32>(last + col, last + (col + 1u) % stride, bottom);
    } else {
        let cell = (id - stride) / 2u;
        let a = 1u + cell;
        let b = select(a + 1u, a + 1u - stride, cell % stride == stride - 1u);
        tri = select(vec3<u32>(a, b, b + stride), vec3<u32>(a, b + stride, a + stride), ((id - stride) & 1u) != 0u);
    }
    indices[3u * id] = tri.x;
    indices[3u * id + 1u] = tri.y;
    indices[3u * id + 2u] = tri.z;
}
