// Compact row and column inputs from generators::gpu_preview::parameters.
// One invocation per packed vertex or face. No generated mesh is uploaded.
struct Shape {
  kind: u32,
  cols: u32,
  rows: u32,
  flags: u32,
  vertices: u32,
  triangles: u32,
  boundary: u32,
  sizeBits: u32,
  firstY: u32,
  lastY: u32,
  table: array<u32>,
}
@group(0) @binding(0) var<storage, read> s: Shape;
@group(0) @binding(1) var<storage, read_write> xyz: array<u32>;
@group(0) @binding(2) var<storage, read_write> faces: array<u32>;

const GRID = 1u;
const TORUS = 2u;
const TUBE = 3u;
const EXTRUSION = 4u;
const FIRST_POLE = 1u;
const LAST_POLE = 2u;
const FIRST_CAP = 4u;

fn triple(i: u32) -> vec3u {
  return vec3u(s.table[i], s.table[i + 1u], s.table[i + 2u]);
}

// Tube frame products must round before each addition. Use the exact
// 24 x 24 bit significand product to prevent a driver's fused multiply-add.
// The viewer's bounded helix uses only normal f32 products and zeros.
fn product(x: u32, y: u32) -> f32 {
  let sign = (x ^ y) & 0x80000000u;
  let ex = (x >> 23u) & 255u;
  let ey = (y >> 23u) & 255u;
  if ex == 0u || ey == 0u { return bitcast<f32>(sign); }
  let xl = x & 65535u;
  let yl = y & 65535u;
  let xh = ((x >> 16u) & 127u) | 128u;
  let yh = ((y >> 16u) & 127u) | 128u;
  let l = xl * yl;
  let mid = xh * yl + xl * yh + (l >> 16u);
  let lo = (mid << 16u) | (l & 65535u);
  let hi = xh * yh + (mid >> 16u);
  let carry = hi >> 15u;
  let drop = 23u + carry;
  let q = (lo >> drop) | (hi << (32u - drop));
  let tail = lo & ((1u << drop) - 1u);
  let halfway = 1u << (drop - 1u);
  let rounded = q + select(0u, 1u, tail > halfway || (tail == halfway && (q & 1u) != 0u));
  return bitcast<f32>(sign | (((ex + ey + carry - 128u) << 23u) + rounded));
}

fn position(i: u32) -> vec3u {
  let n = s.cols;
  let row = i / n;
  let col = i % n;
  if s.kind == GRID {
    return vec3u(s.table[col], 0u, s.table[n + row]);
  }
  if s.kind == EXTRUSION {
    let y = select(s.sizeBits ^ 0x80000000u, s.sizeBits, row != 0u);
    return vec3u(s.table[col * 2u], y, s.table[col * 2u + 1u]);
  }
  if s.kind == TUBE {
    let base = 2u * n;
    if row >= s.rows {
      let end = select(0u, s.rows - 1u, i > n * s.rows);
      return triple(base + 9u * end);
    }
    let k = base + row * 9u;
    var result: vec3u;
    for (var j = 0u; j < 3u; j++) {
      let x = product(s.table[k + 3u + j], s.table[col * 2u]);
      let z = product(s.table[k + 6u + j], s.table[col * 2u + 1u]);
      let displacement = product(bitcast<u32>(x + z), s.sizeBits);
      result[j] = bitcast<u32>(bitcast<f32>(s.table[k + j]) + displacement);
    }
    return result;
  }

  // Revolved profile. For a torus the major angle is the outer loop.
  let first = s.flags & FIRST_POLE;
  let end = first + s.rows * n;
  if i < first { return vec3u(0u, s.firstY, 0u); }
  if i >= end {
    let bottom = (s.flags & FIRST_CAP) != 0u && i == end + ((s.flags & LAST_POLE) >> 1u);
    return vec3u(0u, select(s.lastY, s.firstY, bottom), 0u);
  }
  let k = i - first;
  let a = 2u * select(k % n, row, s.kind == TORUS);
  let r = 2u * select(n + k / n, s.rows + col, s.kind == TORUS);
  let radius = bitcast<f32>(s.table[r]);
  let x = bitcast<f32>(s.table[a]) * radius;
  let z = bitcast<f32>(s.table[a + 1u]) * radius;
  return vec3u(bitcast<u32>(x), s.table[r + 1u], bitcast<u32>(z));
}

fn triangle(i: u32) -> vec3u {
  let n = s.cols;
  let first = s.flags & FIRST_POLE;
  let last = (s.flags & LAST_POLE) >> 1u;
  if i < first * n {
    return vec3u(0u, i + 1u, (i + 1u) % n + 1u);
  }
  let f = i - first * n;
  let width = select(n, n - 1u, s.kind == GRID);
  let bands = select(s.rows - 1u, s.rows, s.kind == TORUS);
  let sides = 2u * width * bands;
  if f < sides {
    let cell = f / 2u;
    let row = cell / width;
    let col = cell % width;
    let base = first + row * n;
    let above = first + ((row + 1u) % s.rows) * n;
    let next = (col + 1u) % n;
    let a = base + col;
    let b = base + next;
    let c = above + col;
    let d = above + next;
    let odd = (f & 1u) != 0u;
    if s.kind == TUBE { return select(vec3u(a, b, d), vec3u(a, d, c), odd); }
    if s.kind == TORUS { return select(vec3u(a, d, c), vec3u(a, b, d), odd); }
    return select(vec3u(a, d, b), vec3u(a, c, d), odd);
  }

  let extra = f - sides;
  if s.kind == EXTRUSION {
    let ear = triple(2u * n + 3u * (extra % (n - 2u)));
    return select(ear, ear.xzy + vec3u(n), extra >= n - 2u);
  }
  let rim = first + (s.rows - 1u) * n;
  let col = extra % n;
  let next = (col + 1u) % n;
  let end = rim + n;
  if extra < last * n {
    return vec3u(rim + col, end, rim + next);
  }
  let cap = (extra - last * n) / n;
  let center = end + last + cap;
  let bottom = cap == 0u && (s.flags & FIRST_CAP) != 0u;
  let start = select(rim, first, bottom);
  let reverse = bottom == (s.kind == TUBE);
  return vec3u(center, start + select(col, next, reverse), start + select(next, col, reverse));
}

@compute @workgroup_size(64)
fn construct(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let k = 3u * i;
  if i < s.vertices {
    let p = position(i);
    xyz[k] = p.x;
    xyz[k + 1u] = p.y;
    xyz[k + 2u] = p.z;
  }
  if i < s.triangles {
    let t = triangle(i);
    faces[k] = t.x;
    faces[k + 1u] = t.y;
    faces[k + 2u] = t.z;
  }
}
