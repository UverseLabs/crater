// Exact continuous radial component only. NOT a full surface certificate.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0n);
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = 1n << 149n;
function f32Units(value) {
  assert.ok(Number.isFinite(value) && Math.fround(value) === value, 'finite exact f32 coordinates required');
  const bytes = Buffer.alloc(4); bytes.writeFloatLE(value);
  const bits = bytes.readUInt32LE(), exponent = (bits >>> 23) & 255;
  const fraction = BigInt(bits & 0x7fffff);
  const magnitude = exponent === 0 ? fraction : (fraction + 0x800000n) << BigInt(exponent - 1);
  return bits >>> 31 ? -magnitude : magnitude;
}

export function auditExactLevelSetAnnulus(mesh, field) {
  assert.ok(['offset-sphere', 'offset-ellipsoid'].includes(field));
  assert.ok(Array.isArray(mesh.positions) && mesh.positions.length >= 3 && mesh.positions.length <= 200000);
  assert.ok(Array.isArray(mesh.triangles) && mesh.triangles.length > 0 && mesh.triangles.length <= 400000);
  const sphere = field === 'offset-sphere';
  const multipliers = sphere ? [8n, 8n, 8n] : [6n, 8n, 10n];
  const denominator = (sphere ? 320n : 192n) * unit;
  const points = mesh.positions.map(p => {
    assert.ok(Array.isArray(p) && p.length === 3);
    return p.map((value, axis) => (64n * f32Units(value) - [4n, -2n, 3n][axis] * unit) * multipliers[axis]);
  });
  // min distance >=31/32, max distance <=33/32, exactly squared.
  const lower = 31n ** 2n * denominator ** 2n;
  const upper = 33n ** 2n * denominator ** 2n;
  const factor = 1024n;
  const failures = [];
  const hash = createHash('sha256');
  hash.update(`level-set-annulus-1:${field}:${points.length}:${mesh.triangles.length}:`);
  for (const p of mesh.positions) for (const value of p) { const bytes = Buffer.alloc(4); bytes.writeFloatLE(value); hash.update(bytes); }
  let checked = 0;
  for (const [face, triangle] of mesh.triangles.entries()) {
    assert.ok(Array.isArray(triangle) && triangle.length === 3 && new Set(triangle).size === 3);
    for (const index of triangle) {
      assert.ok(Number.isSafeInteger(index) && index >= 0 && index < points.length);
      const bytes = Buffer.alloc(4); bytes.writeUInt32LE(index); hash.update(bytes);
    }
    const [a,b,c] = triangle.map(i => points[i]);
    const u = sub(b,a), v = sub(c,a), normal = cross(u,v), nn = dot(normal,normal);
    assert.ok(nn > 0n, 'nondegenerate triangles required');
    let reason = null;
    if ([a,b,c].some(p => factor * dot(p,p) > upper)) reason = 'upper-radius';
    // Exact unconstrained projection barycentrics for the origin.
    const uu = dot(u,u), vv = dot(v,v), uv = dot(u,v);
    const wu = -dot(a,u), wv = -dot(a,v), det = uu*vv-uv*uv;
    const s = wu*vv-wv*uv, t = wv*uu-wu*uv;
    if (s >= 0n && t >= 0n && s+t <= det) {
      const signed = dot(a,normal);
      if (factor*signed*signed < lower*nn) reason ??= 'lower-radius-interior';
    } else {
      for (const [start,end] of [[a,b],[b,c],[c,a]]) {
        const edge = sub(end,start), dd = dot(edge,edge), wd = -dot(start,edge);
        let numerator, divisor;
        if (wd <= 0n) { numerator = dot(start,start); divisor = 1n; }
        else if (wd >= dd) { numerator = dot(end,end); divisor = 1n; }
        else { numerator = dot(start,start)*dd-wd*wd; divisor = dd; }
        if (factor*numerator < lower*divisor) reason ??= 'lower-radius-edge';
      }
    }
    if (dot(a,normal) <= 0n) reason ??= 'non-outward-radial-facet';
    if (reason && failures.length < 32) failures.push({ face, reason });
    checked++;
  }
  return { schema: 'photonmesh-exact-level-set-annulus-1', field,
    geometry_sha256: hash.digest('hex'), triangles_checked: checked,
    proved: failures.length === 0, failures,
    lower_radius: '31/32', upper_radius: '33/32',
    full_quality_admitted: false, timing_permitted: false };
}
