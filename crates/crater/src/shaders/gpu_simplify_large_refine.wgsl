// Retry an uncertain face in the ordered transition before any mutation.
// The inputs are finite binary32 words. Cross products and their dot product
// fit in the binary64 exponent range, even for binary32 subnormals.
fn refine_geometry(face: vec3<u32>, low: u32, high: u32, placed: vec3<u32>) -> u32 {
    var prior: array<vec2<u32>, 3>;
    var scale = vec2<u32>(0u);
    for (var pass_index = 0u; pass_index < 2u; pass_index++) {
        var point: array<vec3<u32>, 3>;
        for (var j = 0u; j < 3u; j++) {
            let v = face[j];
            let moved = pass_index != 0u && (v == low || v == high);
            point[j] = select(pos[v].xyz, placed, moved);
        }
        var u: array<vec2<u32>, 3>;
        var v: array<vec2<u32>, 3>;
        var span = vec2<u32>(0u);
        for (var j = 0u; j < 3u; j++) {
            let a = f64_from_f32_bits(point[0][j]);
            let b = f64_from_f32_bits(point[1][j]);
            let c = f64_from_f32_bits(point[2][j]);
            u[j] = f64_sub(b, a);
            v[j] = f64_sub(c, a);
            let x = f64_magnitude(u[j]);
            let y = f64_magnitude(v[j]);
            let z = f64_magnitude(f64_sub(c, b));
            span = select(span, x, u64_lt(span, x));
            span = select(span, y, u64_lt(span, y));
            span = select(span, z, u64_lt(span, z));
        }
        let square = f64_mul(span, span);
        var peak = vec2<u32>(0u);
        var product = vec2<u32>(0u);
        for (var j = 0u; j < 3u; j++) {
            let a = (j + 1u) % 3u;
            let b = (j + 2u) % 3u;
            let n = f64_sub(f64_mul(u[a], v[b]), f64_mul(u[b], v[a]));
            let m = f64_magnitude(n);
            peak = select(peak, m, u64_lt(peak, m));
            if pass_index == 0u {
                prior[j] = n;
            } else {
                product = f64_add(product, f64_mul(prior[j], n));
            }
        }
        // Longest edge squared <= 3 span². Above 2^-18 span² the
        // squared cross / longest^4 exceeds 2^-36 / 9 > 1e-12.
        let floor_area = f64_mul(square, vec2<u32>(0x3ed00000u, 0u));
        if !u64_lt(floor_area, peak) { return 3u; }
        if pass_index == 0u {
            scale = square;
        } else {
            // Both normal lengths are bounded by 3 span². Require a
            // margin above the normal-rotation cutoff and roundoff.
            let limit = f64_mul(f64_mul(scale, square), vec2<u32>(0x3db00000u, 0u));
            if !u64_lt(limit, f64_magnitude(product)) { return 3u; }
            return product.x >> 31u;
        }
    }
    return 3u;
}
