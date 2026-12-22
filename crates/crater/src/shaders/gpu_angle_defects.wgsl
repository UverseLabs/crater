// Interior Gaussian angle defect per vertex, 2*pi minus the sum of its
// incident corner angles atan2(|e1 x e2|, e1 . e2), the quantity of
// `PreparedInteriorAngleDefects::sample` (and MeshLib's
// `discreteGaussianCurvature`). One thread per vertex walks the asset's
// vertex-triangle incidence; the corner sum and the subtraction from 2*pi are
// compensated (TwoSum, double-f32), leaving the f32 corner angles as the
// error. The value is meaningful for interior manifold vertices only; the
// caller validates topology (as the CPU preparation does).
@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> vertex_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> vertex_triangles: array<u32>;
@group(0) @binding(4) var<storage, read_write> defects: array<f32>;

// 2*pi as f32 (hi) plus its f32 remainder.
const TAU_HI: f32 = 6.2831854820251465;
const TAU_LO: f32 = -1.7484556e-7;

// An integer XOR with a zero the compiler cannot fold (no bindable buffer
// has 2^31 elements). At least one driver treats float addition as
// associative and rewrites `(a + b) - a` as `b`, which makes the textbook
// TwoSum error term exactly zero; opaque intermediates keep it IEEE.
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ (arrayLength(&defects) >> 31u));
}

// atan2 from plain f32 arithmetic, within a few ulps on every backend. FXC
// (DXBC has no atan instruction) and WARP expand the built-in atan2 to an
// approximation off by about 1e-4. Octant reduction to t = min / max in
// [0, 1], then for t > tan(pi/8) the identity atan(t) = pi/4 +
// atan((t - 1) / (t + 1)) leaves |u| <= tan(pi/8), where ten terms of the
// alternating series atan(u) = u - u^3/3 + ... are below 1e-9 relative.
fn precise_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let largest = max(ax, ay);
    if largest == 0.0 {
        return 0.0;
    }
    let t = min(ax, ay) / largest;
    var u = t;
    var base = 0.0;
    if t > 0.41421356 {
        u = (t - 1.0) / (t + 1.0);
        base = 0.78539816339745;
    }
    let u2 = u * u;
    var s = -1.0 / 19.0;
    s = 1.0 / 17.0 + u2 * s;
    s = -1.0 / 15.0 + u2 * s;
    s = 1.0 / 13.0 + u2 * s;
    s = -1.0 / 11.0 + u2 * s;
    s = 1.0 / 9.0 + u2 * s;
    s = -1.0 / 7.0 + u2 * s;
    s = 1.0 / 5.0 + u2 * s;
    s = -1.0 / 3.0 + u2 * s;
    s = 1.0 + u2 * s;
    var angle = base + u * s;
    if ay > ax {
        angle = 1.57079632679490 - angle;
    }
    if x < 0.0 {
        angle = 3.14159265358979 - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }
    return angle;
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    return vec2<f32>(s, opaque(opaque(a - opaque(s - v)) + opaque(b - v)));
}

@compute @workgroup_size(256)
fn angle_defects(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if vertex >= arrayLength(&defects) {
        return;
    }
    let origin = positions[vertex].xyz;
    var sum = vec2<f32>(0.0);
    for (var i = vertex_offsets[vertex]; i < vertex_offsets[vertex + 1u]; i += 1u) {
        let t = triangles[vertex_triangles[i]];
        // The two other corners, in winding order after this one.
        var a = t.y;
        var b = t.z;
        if t.y == vertex {
            a = t.z;
            b = t.x;
        } else if t.z == vertex {
            a = t.x;
            b = t.y;
        }
        let first = positions[a].xyz - origin;
        let second = positions[b].xyz - origin;
        let angle = precise_atan2(length(cross(first, second)), dot(first, second));
        let s = two_sum(sum.x, angle);
        sum = vec2<f32>(s.x, s.y + sum.y);
    }
    let d = two_sum(TAU_HI, -sum.x);
    defects[vertex] = d.x + (d.y + (TAU_LO - sum.y));
}
