// For a folded fan the angle-weighted normals may almost cancel.
// Evaluate atan2(|cross|, dot) with the same double-f32 arithmetic as
// the cotangent Laplacian. Reduction to |t| <= tan(pi/8) bounds the
// truncation after t^27/27 by 3e-13 in radians.
fn fan_angle(z: vec4<f32>) -> vec2<f32> {
    var x = z.xy;
    if x.x < 0.0 { x = -x; }
    let y = z.zw;
    var a = y;
    var b = x;
    if y.x > x.x {
        a = x;
        b = y;
    }
    let reduced = a.x > 0.41421356237 * b.x;
    if reduced {
        let numerator = df_add(a, -b);
        b = df_add(a, b);
        a = numerator;
    }
    let t = df_div(a, b);
    let t2 = df_mul(t, t);
    var series = vec2<f32>(0.0);
    for (var k = 27i; k > 0i; k -= 2i) {
        let coefficient = df_div(vec2<f32>(1.0, 0.0), vec2<f32>(f32(k), 0.0));
        series = df_add(coefficient, -df_mul(t2, series));
    }
    let pi_pair = vec2<f32>(3.141592653589793, -8.742277657347586e-8);
    var angle = df_mul(t, series);
    if reduced { angle = df_add(pi_pair * 0.25, angle); }
    if y.x > x.x { angle = df_add(pi_pair * 0.5, -angle); }
    if z.x < 0.0 { angle = df_add(pi_pair, -angle); }
    return angle;
}

fn fan_dot(a: DfVector, b: DfVector) -> vec2<f32> {
    return df_add(df_add(df_mul(a.x, b.x), df_mul(a.y, b.y)), df_mul(a.z, b.z));
}

// Called only for a defined signed estimate. Every incident face has
// already passed the same validity tests as in the main pass.
fn fan_normal(vertex: u32, p: vec3<f32>) -> DfVector {
    let zero = DfVector(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    var sum = zero;
    for (var i = offsets[vertex]; i < offsets[vertex + 1u]; i += 1u) {
        let tri = triangles[incident[i]];
        var a = tri.x;
        var b = tri.y;
        if tri.x == vertex { a = tri.y; b = tri.z; }
        else if tri.y == vertex { a = tri.z; b = tri.x; }
        let u = exact_difference(positions[a].xyz, p);
        let v = exact_difference(positions[b].xyz, p);
        let n = DfVector(
            df_add(df_mul(u.y, v.z), -df_mul(u.z, v.y)),
            df_add(df_mul(u.z, v.x), -df_mul(u.x, v.z)),
            df_add(df_mul(u.x, v.y), -df_mul(u.y, v.x)),
        );
        let norm = df_sqrt(fan_dot(n, n));
        if !(norm.x > 0.0) { return zero; }
        let weight = df_div(fan_angle(vec4<f32>(fan_dot(u, v), norm)), norm);
        sum = df_add_vector(sum, df_scale_vector(n, weight));
    }
    return sum;
}
