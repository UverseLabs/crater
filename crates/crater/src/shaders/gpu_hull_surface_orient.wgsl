
// The CPU's exact orient3(a, b, c, d) sign, or UNSUPPORTED.
fn orient3(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>, d: vec3<u32>) -> i32 {
    if !(tiny3(a) || tiny3(b) || tiny3(c) || tiny3(d)) {
        let value = shewchuk_value(
            bitcast<vec3<f32>>(a),
            bitcast<vec3<f32>>(b),
            bitcast<vec3<f32>>(c),
            bitcast<vec3<f32>>(d),
        );
        if value.x > value.y {
            return -1;
        }
        if value.x < -value.y {
            return 1;
        }
    }
    var range = vec2<u32>(255u, 0u);
    range = exponent_range(range, a);
    range = exponent_range(range, b);
    range = exponent_range(range, c);
    range = exponent_range(range, d);
    if range.x > range.y {
        // Every coordinate is zero: four equal points.
        return 0;
    }
    if range.x == 0u || range.y - range.x > MAX_SPREAD {
        return UNSUPPORTED;
    }
    return -big_sign(exact_shewchuk(a, b, c, d, range.x));
}
