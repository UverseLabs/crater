// Repair, a looping before → after: a model arrives broken with a shard
// driven through its wall. A real scan (data/models.json: a horse head whose
// neck is cut flat and left open) is repaired as loaded; without one, a
// turned vase is cut open at the foot and the mouth. Some faces are doubled.
// Each loop Crater diagnoses the broken model (the open rims drawn in ink,
// every triangle in contact outlined, the doubled faces outlined faintly),
// then repairs it: duplicates removed, the holes filled by exact planar ear
// clipping. Self-intersections are diagnosed, not removed, so the shard's
// contacts stay reported. Its options are the damage it is given: the share
// of faces doubled, whether the shard goes through the wall and (vase only)
// how many holes. Each loop breaks the model again with a new seed and puts
// the shard in elsewhere; a changed value breaks and repairs it again at once.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { Cycle, LiveLines, LiveSurface, rng, takeOver } from './kit';
import { useMesh } from './models';
import { Builder, fit, lathe, vertexNormals, type V2 } from './models/geometry';

/** The procedural fallback: a turned vase, cut open here. */
export const TURNED_VASE = 'turned-vase';

interface Flat {
  positions: Float32Array;
  indices: Uint32Array;
}

/** A plain turned vase, axis-aligned so every ring is exactly planar. */
function turnedVase(): Flat {
  const profile: V2[] = [[0, -1]];
  for (let i = 0; i <= 9; i++) {
    const u = i / 9;
    profile.push([0.38 + 0.26 * Math.sin(u * Math.PI * 0.95 + 0.25) - 0.1 * Math.max(0, (u - 0.75) * 4), -1 + u * 2]);
  }
  profile.push([0, 1]);
  return fit(lathe(profile, 20), 1.8);
}

/** A small box from its centre and its long axis (unit), turned `roll` about it. */
function shard(c: [number, number, number], axis: [number, number, number], roll: number): Flat {
  const b = new Builder();
  const [hx, hy, hz] = [0.42, 0.05, 0.09];
  // A frame with x along the axis.
  const up: [number, number, number] = Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const cross = (a: number[], d: number[]): [number, number, number] => [a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]];
  const norm = (a: number[]): [number, number, number] => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  };
  const e1 = norm(cross(axis, up));
  const e2 = cross(axis, e1);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  const ey = [e1[0] * cr + e2[0] * sr, e1[1] * cr + e2[1] * sr, e1[2] * cr + e2[2] * sr];
  const ez = [e2[0] * cr - e1[0] * sr, e2[1] * cr - e1[1] * sr, e2[2] * cr - e1[2] * sr];
  const v: number[] = [];
  for (const x of [-hx, hx]) for (const y of [-hy, hy]) for (const z of [-hz, hz]) {
    v.push(b.vertex(c[0] + axis[0] * x + ey[0] * y + ez[0] * z, c[1] + axis[1] * x + ey[1] * y + ez[1] * z, c[2] + axis[2] * x + ey[2] * y + ez[2] * z));
  }
  // Corners: index = 4x + 2y + z.
  b.quad(v[0], v[1], v[3], v[2]);
  b.quad(v[4], v[6], v[7], v[5]);
  b.quad(v[0], v[4], v[5], v[1]);
  b.quad(v[2], v[3], v[7], v[6]);
  b.quad(v[0], v[2], v[6], v[4]);
  b.quad(v[1], v[5], v[7], v[3]);
  return b.done();
}

/** Edges used by exactly one triangle, as segment endpoints. */
function rims(m: Flat): Float32Array {
  const uses = new Map<string, number>();
  for (let f = 0; f < m.indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = m.indices[f + k];
      const b = m.indices[f + ((k + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  const out: number[] = [];
  for (const [key, n] of uses) {
    if (n !== 1) continue;
    const [a, b] = key.split(',').map(Number);
    out.push(...m.positions.subarray(a * 3, a * 3 + 3), ...m.positions.subarray(b * 3, b * 3 + 3));
  }
  return new Float32Array(out);
}

/** The edges of the listed triangles, as segment endpoints. */
function outline(m: Flat, faces: Iterable<number>): Float32Array {
  const out: number[] = [];
  for (const f of faces) {
    const [a, b, c] = [m.indices[f * 3], m.indices[f * 3 + 1], m.indices[f * 3 + 2]].map((v) => [...m.positions.subarray(v * 3, v * 3 + 3)]);
    out.push(...a, ...b, ...b, ...c, ...c, ...a);
  }
  return new Float32Array(out);
}

export function repairDriver(meshName = TURNED_VASE): LiveDriver {
  const procedural = meshName === TURNED_VASE;
  let surface: LiveSurface | undefined;
  let rimLines: LiveLines | undefined;
  let contactLines: LiveLines | undefined;
  let doubleLines: LiveLines | undefined;
  let restore = () => {};
  const cycle = new Cycle(7, 0.45);
  /** The loop and damage the broken vase was made for. */
  let made = '';
  let withShardOn = true;
  let vase: Flat = { positions: new Float32Array(0), indices: new Uint32Array(0) };
  let normals: Float32Array = new Float32Array(0);
  /** Vertices on the model's own open rims: faces there are not doubled, so the hole stays a hole. */
  let rimVertices = new Set<number>();
  let broken: Flat = vase;
  let repaired: Flat | undefined;
  let report = '';
  let found = '';
  let showing = '';
  let ms: number | null = null;
  let rimSegments: Float32Array = new Float32Array(0);
  let contactSegments: Float32Array = new Float32Array(0);
  let doubleSegments: Float32Array = new Float32Array(0);
  let repairedRims: Float32Array = new Float32Array(0);

  /** The model with a `doubled` share of its faces doubled; the vase also
   * without `holes` of its two pole fans (mouth first). */
  function breakVase(seed: number, holes: number, doubled: number): Flat {
    const r = rng(seed);
    const n = vase.positions.length / 3;
    const poles = new Set(procedural ? [n - 1, n - 2].slice(0, holes) : []);
    const faces: number[] = [];
    for (let f = 0; f < vase.indices.length; f += 3) {
      const tri = [vase.indices[f], vase.indices[f + 1], vase.indices[f + 2]];
      if (tri.some((v) => poles.has(v))) continue;
      faces.push(...tri);
      if (!tri.some((v) => rimVertices.has(v)) && r() < doubled) faces.push(...tri);
    }
    return { positions: vase.positions, indices: new Uint32Array(faces) };
  }

  /** The broken vase plus the shard at time t, as one mesh (without the
   * shard when it is off). */
  function withShard(base: Flat, t: number): Flat {
    if (!withShardOn) return base;
    // Through the wall where the surface faces a direction that travels round.
    const dx = Math.cos(t * 0.8), dy = 0.25 * Math.sin(t * 0.6), dz = Math.sin(t * 0.8);
    let at = 0;
    let best = -Infinity;
    for (let v = 0; v < vase.positions.length; v += 3) {
      const d = vase.positions[v] * dx + vase.positions[v + 1] * dy + vase.positions[v + 2] * dz;
      if (d > best) {
        best = d;
        at = v;
      }
    }
    const p = vase.positions;
    const box = shard([p[at], p[at + 1], p[at + 2]], [normals[at], normals[at + 1], normals[at + 2]], t * 0.8);
    const offset = base.positions.length / 3;
    const positions = new Float32Array(base.positions.length + box.positions.length);
    positions.set(base.positions);
    positions.set(box.positions, base.positions.length);
    const indices = new Uint32Array(base.indices.length + box.indices.length);
    indices.set(base.indices);
    indices.set(box.indices.map((i) => i + offset), base.indices.length);
    return { positions, indices };
  }

  return {
    lanes: ['cpu', 'emit'],
    cadence: 'cycle',
    preferred: 'cpu',
    budget: 70,
    params: [
      ...(procedural
        ? [{ kind: 'stepper' as const, key: 'holes', label: 'Holes', hint: 'Pole fans cut away (mouth, then foot); each one is filled.', min: 0, max: 2, value: 2, period: 7 }]
        : []),
      { kind: 'range', key: 'doubled', label: 'Doubled faces', hint: 'Share of faces given a duplicate; each one is removed.', min: 0, max: 30, value: 10, step: 1, unit: '%', period: 16 },
      { kind: 'toggle', key: 'shard', label: 'Shard', hint: 'A box through the wall: its contacts are reported, not cut.', value: true, period: 11 },
    ],
    async open(ctx: LiveContext) {
      made = '';
      if (procedural) vase = turnedVase();
      else {
        const mesh = await useMesh(meshName, ctx.meshBase);
        vase = { positions: mesh.positions, indices: mesh.indices };
      }
      normals = vertexNormals(vase.positions, vase.indices);
      const uses = new Map<number, number>();
      const n = vase.positions.length / 3;
      for (let f = 0; f < vase.indices.length; f += 3) {
        for (let k = 0; k < 3; k++) {
          const a = vase.indices[f + k];
          const b = vase.indices[f + ((k + 1) % 3)];
          const e = Math.min(a, b) * n + Math.max(a, b);
          uses.set(e, (uses.get(e) ?? 0) + 1);
        }
      }
      rimVertices = new Set();
      for (const [e, count] of uses) {
        if (count !== 1) continue;
        rimVertices.add(Math.floor(e / n));
        rimVertices.add(e % n);
      }
      surface = new LiveSurface(ctx.plate, ctx.model);
      rimLines = new LiveLines(ctx.model, 0.95);
      contactLines = new LiveLines(ctx.model, 0.9);
      doubleLines = new LiveLines(ctx.model, 0.25, 'mesh');
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, _pointer, params) {
      const phase = cycle.phase(t, null);
      const damage = `${lane}:${phase.loop}:${params.holes}:${params.doubled}:${params.shard}`;
      if (damage !== made) {
        // A new broken model (each loop, or new damage): the shard goes in
        // at a new place, and Crater diagnoses and repairs it once.
        // Commit only after both calls succeed, so a lane change or GPU
        // refusal can never reuse a timing from the previous result.
        made = '';
        withShardOn = params.shard as boolean;
        broken = withShard(breakVase(phase.loop + 5, (params.holes as number) ?? 0, (params.doubled as number) / 100), phase.loop * 2.3 + 1);
        type Diagnosis = { boundaryLoops: number; duplicates: Uint32Array; contacts: Uint32Array };
        const reply = lane === 'emit'
          ? await crater().call<Diagnosis>({ op: 'topology', call: 'repairDiagnose', ...broken })
          : await crater().siteFn<Diagnosis>('repairDiagnose', broken.positions, broken.indices);
        const d = reply.value;
        rimSegments = rims(broken);
        // Contacts between a face and its own duplicate are the doubling, not the shard.
        const key = (f: number) => [broken.indices[f * 3], broken.indices[f * 3 + 1], broken.indices[f * 3 + 2]].sort((a, b) => a - b).join(',');
        const touching = new Set<number>();
        let contacts = 0;
        for (let i = 0; i < d.contacts.length; i += 2) {
          if (key(d.contacts[i]) === key(d.contacts[i + 1])) continue;
          contacts++;
          touching.add(d.contacts[i]).add(d.contacts[i + 1]);
        }
        contactSegments = outline(broken, touching);
        doubleSegments = outline(broken, d.duplicates);
        found = `${d.boundaryLoops} ${d.boundaryLoops === 1 ? 'hole' : 'holes'} · ${d.duplicates.length} doubled faces · ${contacts} contacts`;
        type Repaired = Flat & { holesFilled: number; duplicatesRemoved: number };
        const fixed = lane === 'emit'
          ? await crater().call<Repaired>({ op: 'topology', call: 'repairMesh', ...broken })
          : await crater().siteFn<Repaired>('repairMesh', broken.positions, broken.indices);
        made = damage;
        cycle.markRan(phase.loop);
        repaired = fixed.value;
        repairedRims = rims(repaired);
        report = `${fixed.value.holesFilled} ${fixed.value.holesFilled === 1 ? 'hole' : 'holes'} filled · ${fixed.value.duplicatesRemoved} doubled faces removed · ${contacts} contacts reported`;
        showing = '';
        ms = reply.ms + fixed.ms;
      }
      // Before: the broken model with its diagnosis; after: the repair.
      const after = phase.progress >= 0.5 && repaired;
      const want = after ? 'after' : 'before';
      if (want !== showing) {
        showing = want;
        if (after) {
          surface?.setFaces(repaired!.positions, repaired!.indices);
          rimLines?.setSegments(repairedRims);
          doubleLines?.setSegments(new Float32Array(0));
        } else {
          surface?.setFaces(broken.positions, broken.indices);
          rimLines?.setSegments(rimSegments);
          contactLines?.setSegments(contactSegments);
          doubleLines?.setSegments(doubleSegments);
        }
      }
      const out = ms;
      ms = null;
      return out;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => (showing === 'after' ? report : found),
    close() {
      surface?.dispose();
      surface = undefined;
      rimLines?.dispose();
      contactLines?.dispose();
      doubleLines?.dispose();
      rimLines = contactLines = doubleLines = undefined;
      restore();
    },
  };
}
