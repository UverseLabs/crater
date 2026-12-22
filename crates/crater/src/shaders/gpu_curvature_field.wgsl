// Per-vertex discrete curvature, the scalar part of `analyze_curvature`.
// One thread per vertex walks its incident triangles (triangle order, as
// the CPU accumulates) and rebuilds each triangle's data from positions:
// validity ((2A)^2 / longest^4 above the relative limit), the most stable
// oriented cross and unit normal, corner angles and cotangents, and the
// mixed-Voronoi or barycentric dual area. It sums the dual area, the angle
// sum, the angle-weighted normal, and the cotangent Laplace vector
// (p_a - p) cot_b + (p_b - p) cot_a per triangle, in double-f32 from exact
// edge differences because its terms cancel strongly.
//
// The angle defect 2*pi - sum (pi - sum at boundaries) cancels badly in f32
// on fine meshes, so it is taken as the phase of the product of the corner
// complex numbers (e1 . e2, |e1 x e2|) evaluated in double-f32 from exact
// edge differences: the phase of
// a near-real product keeps relative precision without an extended-precision
// arctangent.
struct Params {
    count: u32,
    barycentric: u32,
    area_limit: f32,
    // 0, opaque to the compiler: see `opaque`.
    zero: u32,
    // The power of two u the host divided the positions by (1 for
    // coordinates in [2^-8, 2^8)) and 1/u: outputs are scaled back by
    // u^dimension before they are written, exactly.
    unit: f32,
    inverse_unit: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> incident: array<u32>;
// 1 interior manifold, 2 boundary manifold, 4 orientation conflict.
@group(0) @binding(5) var<storage, read> classes: array<u32>;
// Four vec4 per vertex: (normal, dual area), (angle sum, mean-curvature
// normal), (signed mean, defect density, k_min, k_max), (mean magnitude,
// flags, contributing, degenerate), the floats as bits. The words are u32:
// small integers bitcast to f32 are subnormals, which D3D12 may flush to
// zero (it did for the flags), so integers never pass through f32.
@group(0) @binding(6) var<storage, read_write> output: array<vec4<u32>>;

const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;
const TAU: f32 = 6.28318530717959;
const NORMAL_CANCELLATION: f32 = 1.4210855e-14;
const FLAG_POSITIVE_AREA: u32 = 1u;
const FLAG_USABLE_NORMAL: u32 = 2u;
const FLAG_CLAMPED: u32 = 4u;
const FLAG_MEAN: u32 = 8u;
const FLAG_SIGNED: u32 = 16u;
const FLAG_GAUSSIAN: u32 = 32u;
const FLAG_BOUNDARY_DEFECT: u32 = 64u;
const FLAG_PRINCIPAL: u32 = 128u;

// ---------------------------------------------------------- double-f32

// Error-free sums. At least one driver treats float addition as
// associative and rewrites `(a + b) - a` as `b`, so the textbook TwoSum
// error term comes out exactly zero (measured). Every intermediate passes
// through an integer XOR with a uniform zero, which float algebra cannot
// see through; the error terms are then the IEEE ones.
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    return vec2<f32>(s, opaque(opaque(a - opaque(s - v)) + opaque(b - v)));
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    return vec2<f32>(s, opaque(b - opaque(s - a)));
}

// Veltkamp split into 12-bit halves, hi + lo == a exactly (|a| < 8e34).
fn split(a: f32) -> vec2<f32> {
    let t = opaque(4097.0 * a);
    let hi = opaque(t - opaque(t - a));
    return vec2<f32>(hi, opaque(a - hi));
}

// Dekker's exact product. No fma: D3D lowers it to mad, which is not fused
// on every device (WARP), and the error term would then be zero.
fn two_product(a: f32, b: f32) -> vec2<f32> {
    let p = opaque(a * b);
    let x = split(a);
    let y = split(b);
    let e = opaque(opaque(opaque(x.x * y.x) - p) + opaque(x.x * y.y));
    return vec2<f32>(p, opaque(opaque(e + opaque(x.y * y.x)) + opaque(x.y * y.y)));
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    return quick_two_sum(s.x, s.y + a.y + b.y);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_product(a.x, b.x);
    return quick_two_sum(p.x, p.y + (a.x * b.y + a.y * b.x));
}

fn df_scale(a: vec2<f32>, s: f32) -> vec2<f32> {
    return a * s;
}

fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
    if a.x <= 0.0 {
        return vec2<f32>(0.0);
    }
    let s = sqrt(a.x);
    let residual = df_add(a, -two_product(s, s));
    return quick_two_sum(s, (residual.x + residual.y) / (2.0 * s));
}

// Exact difference a - b of f32 vectors, per component as double-f32.
struct DfVector {
    x: vec2<f32>,
    y: vec2<f32>,
    z: vec2<f32>,
}

fn exact_difference(a: vec3<f32>, b: vec3<f32>) -> DfVector {
    return DfVector(two_sum(a.x, -b.x), two_sum(a.y, -b.y), two_sum(a.z, -b.z));
}

// Corner complex number (e1 . e2, |e1 x e2|) in double-f32 from exact edge
// differences: (re hi, re lo, im hi, im lo).
fn corner_complex(e1: DfVector, e2: DfVector) -> vec4<f32> {
    let dot = df_add(df_add(df_mul(e1.x, e2.x), df_mul(e1.y, e2.y)), df_mul(e1.z, e2.z));
    let cx = df_add(df_mul(e1.y, e2.z), -df_mul(e1.z, e2.y));
    let cy = df_add(df_mul(e1.z, e2.x), -df_mul(e1.x, e2.z));
    let cz = df_add(df_mul(e1.x, e2.y), -df_mul(e1.y, e2.x));
    let length = df_sqrt(df_add(df_add(df_mul(cx, cx), df_mul(cy, cy)), df_mul(cz, cz)));
    return vec4<f32>(dot, length);
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q = a.x / b.x;
    let r = df_add(a, -df_mul(vec2<f32>(q, 0.0), b));
    return quick_two_sum(q, (r.x + r.y) / b.x);
}

// Cotangent of the corner between e1 and e2, in double-f32.
fn corner_cotangent(e1: DfVector, e2: DfVector) -> vec2<f32> {
    let z = corner_complex(e1, e2);
    return df_div(z.xy, z.zw);
}

fn df_scale_vector(v: DfVector, s: vec2<f32>) -> DfVector {
    return DfVector(df_mul(v.x, s), df_mul(v.y, s), df_mul(v.z, s));
}

fn df_add_vector(a: DfVector, b: DfVector) -> DfVector {
    return DfVector(df_add(a.x, b.x), df_add(a.y, b.y), df_add(a.z, b.z));
}

fn complex_multiply(p: vec4<f32>, z: vec4<f32>) -> vec4<f32> {
    let re = df_add(df_mul(p.xy, z.xy), -df_mul(p.zw, z.zw));
    let im = df_add(df_mul(p.xy, z.zw), df_mul(p.zw, z.xy));
    // Exact power-of-two renormalization keeps long fans in range.
    let magnitude = max(abs(re.x), abs(im.x));
    if magnitude > 0.0 {
        let scale = ldexp(1.0, -frexp(magnitude).exp);
        return vec4<f32>(re * scale, im * scale);
    }
    return vec4<f32>(re, im);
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

// atan2 keeping relative precision for near-real arguments.
fn phase(re: f32, im: f32) -> f32 {
    if re > 0.0 && abs(im) < 1.0e-2 * re {
        let t = im / re;
        let t2 = t * t;
        return t * (1.0 - t2 * (1.0 / 3.0 - t2 * (0.2 - t2 / 7.0)));
    }
    return precise_atan2(im, re);
}

// ------------------------------------------------------------- vertex

@compute @workgroup_size(256)
fn curvature_field(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if vertex >= params.count {
        return;
    }
    let p = positions[vertex].xyz;
    var area = 0.0;
    var angle_sum = 0.0;
    var normal_sum = vec3<f32>(0.0);
    var laplace = DfVector(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    var contributing = 0u;
    var degenerate = 0u;
    var product = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    for (var i = offsets[vertex]; i < offsets[vertex + 1u]; i += 1u) {
        let t = triangles[incident[i]];
        if t.x == t.y || t.y == t.z || t.z == t.x {
            degenerate += 1u;
            continue;
        }
        let p0 = positions[t.x].xyz;
        let p1 = positions[t.y].xyz;
        let p2 = positions[t.z].xyz;
        let ab = p1 - p0;
        let ac = p2 - p0;
        let bc = p2 - p1;
        // The most stable oriented cross, ties by source index.
        var cross_value = cross(ab, ac);
        var cross_squared = dot(cross_value, cross_value);
        var anchor = t.x;
        let c1 = cross(p2 - p1, p0 - p1);
        let l1 = dot(c1, c1);
        if l1 > cross_squared || (l1 == cross_squared && t.y < anchor) {
            cross_value = c1;
            cross_squared = l1;
            anchor = t.y;
        }
        let c2 = cross(p0 - p2, p1 - p2);
        let l2 = dot(c2, c2);
        if l2 > cross_squared || (l2 == cross_squared && t.z < anchor) {
            cross_value = c2;
            cross_squared = l2;
        }
        let longest = max(max(dot(ab, ab), dot(ac, ac)), dot(bc, bc));
        if !(cross_squared > longest * longest * params.area_limit) {
            degenerate += 1u;
            continue;
        }
        let cross_length = sqrt(cross_squared);
        let face_area = cross_length * 0.5;
        let unit_normal = cross_value / cross_length;
        // Corner edges in winding order and their angles and cotangents.
        let f0 = p1 - p0;
        let s0 = p2 - p0;
        let f1 = p2 - p1;
        let s1 = p0 - p1;
        let f2 = p0 - p2;
        let s2 = p1 - p2;
        let x0 = length(cross(f0, s0));
        let x1 = length(cross(f1, s1));
        let x2 = length(cross(f2, s2));
        let angles = vec3<f32>(
            precise_atan2(x0, dot(f0, s0)),
            precise_atan2(x1, dot(f1, s1)),
            precise_atan2(x2, dot(f2, s2)),
        );
        let cotangents = vec3<f32>(dot(f0, s0) / x0, dot(f1, s1) / x1, dot(f2, s2) / x2);
        var dual = vec3<f32>(face_area / 3.0);
        if params.barycentric == 0u {
            if angles.x > HALF_PI || angles.y > HALF_PI || angles.z > HALF_PI {
                dual = vec3<f32>(face_area * 0.25);
                if angles.x > HALF_PI {
                    dual.x = face_area * 0.5;
                } else if angles.y > HALF_PI {
                    dual.y = face_area * 0.5;
                } else {
                    dual.z = face_area * 0.5;
                }
            } else {
                let squared = vec3<f32>(dot(bc, bc), dot(ac, ac), dot(ab, ab));
                var voronoi = vec3<f32>(
                    (squared.y * cotangents.y + squared.z * cotangents.z) * 0.125,
                    (squared.z * cotangents.z + squared.x * cotangents.x) * 0.125,
                    (squared.x * cotangents.x + squared.y * cotangents.y) * 0.125,
                );
                let sum = voronoi.x + voronoi.y + voronoi.z;
                if voronoi.x > 0.0 && voronoi.y > 0.0 && voronoi.z > 0.0 && sum > 0.0 {
                    dual = voronoi * (face_area / sum);
                }
            }
        }
        // This vertex's corner and the other two (in winding order).
        var corner = 2u;
        var a = p0;
        var b = p1;
        if t.x == vertex {
            corner = 0u;
            a = p1;
            b = p2;
        } else if t.y == vertex {
            corner = 1u;
            a = p2;
            b = p0;
        }
        let corner_angle = angles[corner];
        area += dual[corner];
        angle_sum += corner_angle;
        normal_sum += unit_normal * corner_angle;
        contributing += 1u;
        // Edge (p, a) is opposite corner b, edge (p, b) opposite corner a;
        // the Laplace terms cancel strongly, so they are double-f32 from
        // exact edge differences and double-f32 cotangents.
        let to_a = exact_difference(a, p);
        let to_b = exact_difference(b, p);
        let df_cot_a = corner_cotangent(exact_difference(b, a), exact_difference(p, a));
        let df_cot_b = corner_cotangent(exact_difference(p, b), exact_difference(a, b));
        laplace = df_add_vector(
            laplace,
            df_add_vector(df_scale_vector(to_a, df_cot_b), df_scale_vector(to_b, df_cot_a)),
        );
        product = complex_multiply(product, corner_complex(to_a, to_b));
    }
    let vertex_class = classes[vertex];
    let interior = (vertex_class & 1u) != 0u;
    let boundary = (vertex_class & 2u) != 0u;
    let conflict = (vertex_class & 4u) != 0u;
    var flags = 0u;
    let positive_area = area > 0.0;
    if positive_area {
        flags |= FLAG_POSITIVE_AREA;
    }
    let minimum_length = angle_sum * NORMAL_CANCELLATION;
    let usable = angle_sum > 0.0 && dot(normal_sum, normal_sum) > minimum_length * minimum_length;
    var normal = vec3<f32>(0.0);
    if usable {
        flags |= FLAG_USABLE_NORMAL;
        normal = normalize(normal_sum);
    }
    // The CPU's negated half Laplacian, -L / (4A).
    var mean_normal = vec3<f32>(0.0);
    if positive_area {
        let sum = vec3<f32>(laplace.x.x + laplace.x.y, laplace.y.x + laplace.y.y,
                            laplace.z.x + laplace.z.y);
        mean_normal = -sum / (4.0 * area);
    }
    let intrinsic = positive_area && degenerate == 0u && (interior || boundary);
    let mean_defined = intrinsic && interior;
    let signed_defined = mean_defined && usable && !conflict;
    var mean_magnitude = 0.0;
    var signed_mean = 0.0;
    var density = 0.0;
    if mean_defined {
        flags |= FLAG_MEAN;
        mean_magnitude = length(mean_normal);
    }
    if signed_defined {
        flags |= FLAG_SIGNED;
        signed_mean = dot(mean_normal, normal);
    }
    if intrinsic {
        // Defect from the corner-product phase; far from flat the plain f32
        // sum is accurate enough and the phase would wrap.
        var defect = 0.0;
        if interior {
            defect = select(-phase(product.x + product.y, product.z + product.w),
                            TAU - angle_sum, abs(TAU - angle_sum) > 3.0);
            flags |= FLAG_GAUSSIAN;
        } else {
            defect = select(-phase(-(product.x + product.y), -(product.z + product.w)),
                            PI - angle_sum, abs(PI - angle_sum) > 3.0);
            flags |= FLAG_BOUNDARY_DEFECT;
        }
        density = defect / area;
    }
    var principal = vec2<f32>(0.0);
    if signed_defined && interior {
        flags |= FLAG_PRINCIPAL;
        let discriminant = fma(signed_mean, signed_mean, -density);
        if discriminant < 0.0 {
            flags |= FLAG_CLAMPED;
        }
        let root = sqrt(max(discriminant, 0.0));
        principal = vec2<f32>(signed_mean - root, signed_mean + root);
    }
    // Back to the caller's units: areas by u^2, curvatures by 1/u and
    // densities by 1/u^2, one power-of-two factor at a time.
    let unit = params.unit;
    let inverse = params.inverse_unit;
    let base = vertex * 4u;
    output[base] = bitcast<vec4<u32>>(vec4<f32>(normal, opaque(opaque(area * unit) * unit)));
    // Each product through `opaque`, so no compiler fuses it with the
    // operation that produced its operand.
    let scaled_mean_normal = vec3<f32>(opaque(mean_normal.x * inverse),
                                       opaque(mean_normal.y * inverse),
                                       opaque(mean_normal.z * inverse));
    output[base + 1u] = bitcast<vec4<u32>>(vec4<f32>(angle_sum, scaled_mean_normal));
    output[base + 2u] = bitcast<vec4<u32>>(vec4<f32>(opaque(signed_mean * inverse),
                                                     opaque(opaque(density * inverse) * inverse),
                                                     opaque(principal.x * inverse),
                                                     opaque(principal.y * inverse)));
    output[base + 3u] = vec4<u32>(bitcast<u32>(opaque(mean_magnitude * inverse)), flags,
                                  contributing, degenerate);
}
