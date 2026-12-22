// PCA normal per sample, the CPU `PointCloud::estimate_normals` rule: the
// covariance of the sample and its first `neighbors` nearest other samples
// (rows of a kNN batch over the cloud's own samples, K + 1 entries with the
// sample itself skipped), its smallest eigenvector by the same largest-pivot
// Jacobi iteration (24 rotations), quality classes, then the orientation.
// f32 here: the covariance is centered on the sample first (differences of
// nearby f32 positions), and the rank and eigengap tolerances are the f32
// ones (1e-6, 1e-5) instead of the CPU's f64 1e-10 and 1e-6, so only
// near-degenerate neighborhoods may classify differently.
struct Params {
    neighbors: u32,
    row: u32,
    // 0 canonical, 1 toward `point`, 2 away from `point`.
    orientation: u32,
    _pad: u32,
    point: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> rows: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
// xyz normal, w the quality code as a float (0 valid, 2 coincident,
// 3 collinear, 4 ambiguous; a bit-cast integer would be a denormal that some
// GPUs flush to zero).
@group(0) @binding(2) var<storage, read_write> normals: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

const RANK_TOLERANCE: f32 = 1.0e-6;
const EIGENGAP_TOLERANCE: f32 = 1.0e-5;

fn canonical(n: vec3<f32>) -> vec3<f32> {
    let a = abs(n);
    var c = n.z;
    if a.x >= a.y && a.x >= a.z {
        c = n.x;
    } else if a.y >= a.z {
        c = n.y;
    }
    return select(n, -n, c < 0.0);
}

@compute @workgroup_size(64)
fn estimate_normals(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if i >= arrayLength(&normals) {
        return;
    }
    let anchor = positions[i].xyz;
    // Offsets from the sample; the sample itself contributes zero.
    var offsets: array<vec3<f32>, 32>;
    var count = 1u;
    var skipped = false;
    var mean = vec3<f32>(0.0);
    for (var j = 0u; j < params.row; j += 1u) {
        let entry = rows[i * params.row + j];
        if entry.x == i && !skipped {
            skipped = true;
            continue;
        }
        if count <= params.neighbors {
            let d = positions[entry.x].xyz - anchor;
            offsets[count] = d;
            mean += d;
            count += 1u;
        }
    }
    offsets[0] = vec3<f32>(0.0);
    let inverse = 1.0 / f32(count);
    mean *= inverse;
    var m = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var j = 0u; j < count; j += 1u) {
        let d = offsets[j] - mean;
        m[0] += d * d.x;
        m[1] += d * d.y;
        m[2] += d * d.z;
    }
    m[0] *= inverse;
    m[1] *= inverse;
    m[2] *= inverse;
    // Largest-pivot Jacobi as on the CPU (24 rotations), written with named
    // entries and one explicit block per pivot: dynamic indexing into
    // private nested arrays produced wrong rotations on at least one driver.
    var a00 = m[0].x;
    var a11 = m[1].y;
    var a22 = m[2].z;
    var a01 = m[1].x;
    var a02 = m[2].x;
    var a12 = m[2].y;
    var v0 = vec3<f32>(1.0, 0.0, 0.0);
    var v1 = vec3<f32>(0.0, 1.0, 0.0);
    var v2 = vec3<f32>(0.0, 0.0, 1.0);
    for (var iteration = 0u; iteration < 24u; iteration += 1u) {
        var pivot = 0u;
        var magnitude = abs(a01);
        if abs(a02) > magnitude {
            pivot = 1u;
            magnitude = abs(a02);
        }
        if abs(a12) > magnitude {
            pivot = 2u;
            magnitude = abs(a12);
        }
        if magnitude == 0.0 {
            break;
        }
        if pivot == 0u {
            let theta = (a11 - a00) / (2.0 * a01);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a01;
            a11 += t * a01;
            a01 = 0.0;
            let r0 = a02;
            let r1 = a12;
            a02 = c * r0 - s * r1;
            a12 = s * r0 + c * r1;
            let w0 = v0;
            let w1 = v1;
            v0 = c * w0 - s * w1;
            v1 = s * w0 + c * w1;
        } else if pivot == 1u {
            let theta = (a22 - a00) / (2.0 * a02);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a00 -= t * a02;
            a22 += t * a02;
            a02 = 0.0;
            let r0 = a01;
            let r1 = a12;
            a01 = c * r0 - s * r1;
            a12 = s * r0 + c * r1;
            let w0 = v0;
            let w2 = v2;
            v0 = c * w0 - s * w2;
            v2 = s * w0 + c * w2;
        } else {
            let theta = (a22 - a11) / (2.0 * a12);
            let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            a11 -= t * a12;
            a22 += t * a12;
            a12 = 0.0;
            let r0 = a01;
            let r1 = a02;
            a01 = c * r0 - s * r1;
            a02 = s * r0 + c * r1;
            let w1 = v1;
            let w2 = v2;
            v1 = c * w1 - s * w2;
            v2 = s * w1 + c * w2;
        }
    }
    // Ascending eigenvalues; keep the smallest one's vector.
    let e = vec3<f32>(a00, a11, a22);
    var smallest = 0u;
    var axis = v0;
    if e.y < e.x {
        smallest = 1u;
        axis = v1;
    }
    if e.z < e[smallest] {
        smallest = 2u;
        axis = v2;
    }
    let largest = max(max(max(e.x, e.y), e.z), 0.0);
    let low = max(e[smallest], 0.0);
    let middle = max(e.x + e.y + e.z - e[smallest] - max(max(e.x, e.y), e.z), 0.0);
    var quality = 0u;
    if largest == 0.0 {
        quality = 2u;
    } else if middle <= largest * RANK_TOLERANCE {
        quality = 3u;
    } else if middle - low <= largest * EIGENGAP_TOLERANCE {
        quality = 4u;
    }
    var normal = vec3<f32>(0.0);
    if quality == 0u {
        normal = normalize(axis);
        if params.orientation == 0u {
            normal = canonical(normal);
        } else {
            let alignment = dot(normal, params.point.xyz - anchor);
            if alignment < 0.0 {
                normal = -normal;
            } else if alignment == 0.0 {
                normal = canonical(normal);
            }
            if params.orientation == 2u {
                normal = -normal;
            }
        }
    }
    normals[i] = vec4<f32>(normal, f32(quality));
}
