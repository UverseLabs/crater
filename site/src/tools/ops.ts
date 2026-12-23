// What each operation of the catalog does: its settings for a model of a
// given size, and the calls to Crater. The editor and the tool pages both run
// these, so they always give the same result.
import type { ParamSpec, ParamValues } from '../live/params';
import { Cancelled, engine } from './engine';
import { boxOf, extent, partsOf, segments, subset } from './mesh';
import { isClosed, triangles, type Facts, type MeshData } from './types';
import { UNITS, type Unit } from './units';

export interface Input {
  mesh: MeshData;
  facts: Facts;
  /** The second model, in the frame of the first. */
  other?: { mesh: MeshData; facts: Facts; /** The same before `matrix` moved it into place. */ source?: MeshData; matrix?: number[] };
  /** Around everything that is placed together, when that is more than the mesh. */
  box?: { min: number[]; max: number[] };
  /** What one unit of the model is, where that is known. */
  unit?: Unit;
}

export interface Outcome {
  /** The new shape. Without one the operation only shows something. */
  mesh?: MeshData;
  /** What to draw instead of `mesh` (hollow's view of the inside). */
  preview?: MeshData;
  /** The outlines of each layer (slice). */
  layers?: Float32Array[];
  /** Several objects instead of one. */
  parts?: MeshData[];
  /** The mesh is only the model at another size and place: p · factor + shift. */
  place?: Place;
  /** A rigid move of the first model (column-major). */
  pose?: Float32Array;
  /** Shade per face, 0 dark to 1 plaster. */
  tone?: Float32Array;
  /** Ink on the model, six floats per segment. */
  lines?: Float32Array;
  /** The page's answer in rows. */
  rows?: [string, string][];
  /** One short line about the result, or why it is limited. */
  note?: string;
  ms: number;
}

export interface Place {
  factor: number;
  shift: number[];
}

export interface Plane {
  point: [number, number, number];
  normal: [number, number, number];
}

export interface Op {
  params: (input: Input) => ParamSpec[];
  /** Settings that follow from others: what else changes when `key` did. */
  link?: (input: Input) => (values: ParamValues, key: string) => ParamValues;
  run: (input: Input, values: ParamValues) => Promise<Outcome>;
  /** The models that must be watertight. */
  closed?: 'first' | 'both';
  /** The cutting plane to draw while its settings change. */
  plane?: (input: Input, values: ParamValues) => Plane;
  /** The word on the button that keeps the result. */
  verb?: string;
  /** Runs on a button, not on every change of a setting. */
  manual?: boolean;
}

/** The operations that the editor keeps as modifiers. The others make several objects, move one, or only show something. */
export const MODIFIERS = new Set(['repair', 'watertight', 'simplify', 'remesh', 'subdivide', 'smooth', 'offset', 'hollow', 'boolean', 'hull', 'minkowski']);

/** Settings that are lengths: they grow with the model when its unit changes. */
export const LENGTHS = new Set(['distance', 'thickness', 'edge']);

export const number = (n: number) => n.toLocaleString('en-US');
export const plural = (n: number, one: string, many = `${one}s`) => `${number(n)} ${n === 1 ? one : many}`;
/** Four significant digits, for sizes in the file's units. */
export const figure = (n: number) => Number(n.toPrecision(4)).toLocaleString('en-US', { maximumFractionDigits: 6 });
export const duration = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`);

/** A step and range that fit a model of this size: `share` of its longest side at most. */
function lengthRange(size: number, share: number, start: number) {
  const step = 10 ** Math.floor(Math.log10(size * share) - 1.7);
  const round = (v: number) => Number((Math.max(1, Math.round(v / step)) * step).toPrecision(6));
  return { min: step, max: round(size * share), value: round(size * start), step, digits: Math.max(0, Math.round(-Math.log10(step))) };
}

const AXES = [
  { value: 'x', label: 'X' },
  { value: 'y', label: 'Y' },
  { value: 'z', label: 'Z' },
];

function planeAt({ mesh }: Input, axis: string, position: number): Plane {
  const { min, max } = boxOf(mesh);
  const k = 'xyz'.indexOf(axis);
  const point = min.map((v, i) => (v + max[i]) / 2) as Plane['point'];
  // Never exactly on the end faces, where there is nothing to cut.
  point[k] = min[k] + (max[k] - min[k]) * Math.min(0.9995, Math.max(0.0005, position / 100));
  return { point, normal: [k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0] };
}

/** Both sides of a plane across axis `k`, closed. */
async function halves(mesh: MeshData, k: number, point: Plane['point']) {
  const { min, max } = boxOf(mesh);
  const room = extent(mesh);
  const low = min.map((v) => v - room);
  const high = max.map((v) => v + room);
  low[k] = point[k];
  const box: MeshData = {
    positions: Float32Array.from({ length: 24 }, (_, i) => ((Math.floor(i / 3) >> i % 3) & 1 ? high : low)[i % 3]),
    indices: Uint32Array.from([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]),
  };
  const positive = await engine.call('boolean', { mesh, tool: box, operation: 'intersection' });
  const negative = await engine.call('boolean', { mesh, tool: box, operation: 'difference' });
  return { value: { positive: positive.value, negative: negative.value }, ms: positive.ms + negative.ms };
}

/** Neighbouring ids get clearly different shades (the docs' segmentation tones). */
export const toneOf = (id: number) => 0.15 + 0.85 * ((id * 0.6180339) % 1);

/** Vertex values as a shade per face; `shade` maps a value to 0..1. */
function faceTone(mesh: MeshData, values: Float32Array, shade: (v: number) => number) {
  const tone = new Float32Array(triangles(mesh));
  for (let f = 0; f < tone.length; f++) {
    let sum = 0;
    let n = 0;
    for (let k = 0; k < 3; k++) {
      const v = values[mesh.indices[f * 3 + k]];
      if (Number.isFinite(v)) (sum += v), n++;
    }
    tone[f] = n ? shade(sum / n) : 1;
  }
  return tone;
}

/** The value below which `share` of all finite entries lie. */
function percentile(values: Float32Array, share: number) {
  const sorted = values.filter(Number.isFinite).sort();
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * share))] : 0;
}

/** The edges between faces with different ids. */
function borders(mesh: MeshData, ids: Uint32Array): Float32Array {
  const n = mesh.positions.length / 3;
  const first = new Map<number, number>();
  const out: number[] = [];
  for (let i = 0; i < mesh.indices.length; i++) {
    const t = i - (i % 3);
    const [a, b] = [mesh.indices[i], mesh.indices[t + ((i + 1) % 3)]];
    const key = a < b ? a * n + b : b * n + a;
    const id = first.get(key);
    if (id === undefined) first.set(key, ids[t / 3]);
    else if (id !== ids[t / 3]) out.push(a, b);
  }
  return segments(mesh, new Uint32Array(out));
}

const units = (['mm', 'cm', 'm', 'in', 'ft'] as const).map((value) => ({ value, label: { mm: 'mm', cm: 'cm', m: 'm', in: 'inch', ft: 'foot' }[value] }));

const factorOf = ({ from, to, scale }: ParamValues) => (from === to ? 1 : UNITS[from as Unit] / UNITS[to as Unit]) * (scale as number[])[0];

/** From one unit to another, with zero at the point the settings hold (in the new unit). */
export function placeOf(values: ParamValues): Place {
  return { factor: factorOf(values), shift: (values.point as number[]).map((v) => 0 - v) };
}

/** Where a ready choice puts the origin, in the numbers of the file. */
function zeroOf({ min, max }: { min: number[]; max: number[] }, origin: string) {
  const middle = min.map((v, k) => (v + max[k]) / 2);
  return origin === 'middle' ? middle : origin === 'bottom' ? [middle[0], middle[1], min[2]] : [0, 0, 0];
}

const change = (before: MeshData, after: MeshData) => `${number(triangles(before))} → ${plural(triangles(after), 'triangle')}`;

export const ops: Record<string, Op> = {
  units: {
    params: (input) => {
      const box = input.box ?? boxOf(input.mesh);
      // The usual surprise: a part drawn in inches or metres that opens tiny.
      const size = Math.max(...box.max.map((v, k) => v - box.min[k]));
      const from = input.unit ?? (size < 1 ? 'm' : size < 12 ? 'in' : 'mm');
      const values: ParamValues = { from, to: 'mm', scale: [1] };
      const factor = factorOf(values);
      return [
        { kind: 'choice', key: 'from', label: 'Drawn in', hint: 'The unit the model was made in. STL and OBJ files do not say; this is a guess from its size.', value: from, options: units },
        { kind: 'choice', key: 'to', label: 'Change to', hint: 'The unit your next program expects. Slicers and most CAD programs read millimetres.', value: 'mm', options: units },
        { kind: 'numbers', key: 'size', label: 'Size', hint: 'Width, depth and height afterwards, in the new unit. Type one and the others follow.', marks: ['X', 'Y', 'Z'], signed: true, value: box.max.map((v, k) => (v - box.min[k]) * factor) },
        { kind: 'numbers', key: 'scale', label: 'Scale', hint: 'Makes the model larger or smaller, on top of the change of unit. 1 leaves it.', marks: ['×'], signed: true, value: [1] },
        {
          kind: 'choice', key: 'origin', label: 'Origin', hint: 'Where zero is afterwards: as in the file, in the middle of the model, in the middle of its underside, so that it stands on the ground, or anywhere. Drag the arrows in the view.', value: 'bottom',
          options: [{ value: 'keep', label: 'Keep' }, { value: 'middle', label: 'Middle' }, { value: 'bottom', label: 'Bottom' }, { value: 'custom', label: 'Custom' }],
        },
        { kind: 'numbers', key: 'point', label: 'Origin at', hint: 'The place of the new origin, measured from the old one, in the new unit.', marks: ['X', 'Y', 'Z'], like: 'size', value: zeroOf(box, 'bottom').map((v) => v * factor) },
      ];
    },
    link: (input) => {
      const box = input.box ?? boxOf(input.mesh);
      const raw = box.max.map((v, k) => v - box.min[k]);
      let last: { size: number[]; factor: number } | undefined;
      return (values, key) => {
        let scale = (values.scale as number[])[0];
        if (!(scale > 0)) scale = 1;
        if (key === 'size' && last) {
          // The side that was typed sets the scale; a flat one has none to set.
          const size = values.size as number[];
          const k = size.findIndex((v, i) => v !== last!.size[i]);
          if (k >= 0 && size[k] > 0 && raw[k] > 0) scale *= size[k] / last.size[k];
        }
        const factor = factorOf({ ...values, scale: [scale] });
        const origin = key === 'point' ? 'custom' : (values.origin as string);
        const point = key === 'point' ? (values.point as number[]) : origin === 'custom' ? (values.point as number[]).map((v) => (v * factor) / (last?.factor ?? factor)) : zeroOf(box, origin).map((v) => v * factor);
        last = { size: raw.map((v) => v * factor), factor };
        return { scale: [scale], size: last.size, origin, point };
      };
    },
    run: async (input, values) => {
      const { mesh } = input;
      const box = input.box ?? boxOf(mesh);
      const place = placeOf(values);
      const { factor, shift } = place;
      const same = factor === 1 && shift.every((v) => !v);
      const at = (v: number[]) => v.map((n) => figure(Math.abs(n) < 1e-9 ? 0 : n)).join(', ');
      return {
        mesh: same ? mesh : { positions: mesh.positions.map((v, i) => v * factor + shift[i % 3]), indices: mesh.indices },
        place,
        rows: [['Size before', `${box.max.map((v, k) => figure(v - box.min[k])).join(' × ')} ${values.from}`], ['Lowest corner', at(box.min.map((v, k) => v * factor + shift[k]))]],
        note: same ? 'Nothing to change with these settings.' : undefined,
        ms: 0,
      };
    },
  },
  repair: {
    params: () => [],
    run: async ({ mesh }) => {
      const { value, ms } = await engine.call('repair', { mesh });
      const done = [
        value.holesFilled && `closed ${plural(value.holesFilled, 'hole')}`,
        value.flipped && `turned ${plural(value.flipped, 'face')}`,
        value.duplicatesRemoved && `removed ${plural(value.duplicatesRemoved, 'duplicate')}`,
      ].filter(Boolean) as string[];
      const note = done.length ? `${done.join(', ').replace(/^./, (c) => c.toUpperCase())}.` : 'Nothing left that can be fixed.';
      return { mesh: { positions: value.positions, indices: value.indices }, note, ms };
    },
  },
  watertight: {
    params: () => [
      { kind: 'toggle', key: 'rims', label: 'Show closed holes', hint: 'Draws the rim of every hole that was closed.', value: true },
    ],
    run: async ({ mesh, facts }, { rims }) => {
      const { value, ms } = await engine.call('seal', { mesh });
      const out = { positions: value.positions, indices: value.indices };
      if (!out.indices.length) throw new Error('This model is a flat sheet with no inside, so there is nothing to close. Give it a thickness first.');
      const after = (await engine.call('facts', { mesh: out })).value;
      const closed = isClosed(after);
      const done = [
        value.holes && `closed ${plural(value.holes, 'hole')}`,
        value.flipped && `turned ${plural(value.flipped, 'face')}`,
        value.removed && `removed ${plural(value.removed, 'loose or extra face')}`,
      ].filter(Boolean) as string[];
      const was = isClosed(facts);
      const note = !closed ? 'Some edges are still open or have extra faces. They need a hand in the editor.' : was && !done.length ? 'It was watertight already.' : done.length ? `${done.join(', ').replace(/^./, (c) => c.toUpperCase())}.` : undefined;
      const rows: [string, string][] = [['Before', was ? 'Watertight' : 'Not watertight'], ['Now', closed ? 'Watertight' : 'Not watertight']];
      if (closed) rows.push(['Size', after.max.map((v, i) => figure(v - after.min[i])).join(' × ')], ['Volume', figure(Math.abs(after.volume))]);
      return { mesh: out, rows, lines: rims ? segments(out, value.rims) : undefined, note, ms };
    },
  },
  check: {
    params: () => [
      {
        kind: 'choice', key: 'material', label: 'Material', hint: 'For the weight of a solid part, with the file in millimetres.', value: '1.24',
        options: [
          { value: '1.24', label: 'PLA' },
          { value: '1.27', label: 'PETG' },
          { value: '1.04', label: 'ABS' },
          { value: '1.12', label: 'Resin' },
          { value: '2.7', label: 'Aluminium' },
          { value: '7.85', label: 'Steel' },
        ],
      },
    ],
    run: async ({ mesh, facts }, { material }) => {
      const { value, ms } = await engine.call('problems', { mesh });
      const closed = isClosed(facts);
      const size = facts.max.map((v, i) => figure(v - facts.min[i])).join(' × ');
      const volume = Math.abs(facts.volume);
      const rows: [string, string][] = [['Watertight', closed ? 'Yes' : 'No']];
      if (facts.openEdges) rows.push(['Open edges', number(facts.openEdges)]);
      if (facts.nonManifoldEdges) rows.push(['Edges with extra faces', number(facts.nonManifoldEdges)]);
      if (facts.flippedEdges) rows.push(['Edges with flipped faces', number(facts.flippedEdges)]);
      rows.push(['Size', size], ['Surface area', figure(facts.area)]);
      if (closed) rows.push(['Volume', figure(volume)], ['Weight', `${figure((volume / 1000) * Number(material))} g`]);
      return { rows, lines: segments(mesh, value.edges), note: closed ? undefined : 'The ink marks the edges that keep it from being closed.', ms };
    },
  },
  simplify: {
    params: () => [
      { kind: 'range', key: 'keep', label: 'Keep', hint: 'The share of triangles that stays.', min: 1, max: 100, value: 25, step: 1, unit: '%' },
      { kind: 'toggle', key: 'fitted', label: 'Closer fit', hint: 'Places the new corners to stay nearer to the original.', value: false },
    ],
    run: async ({ mesh }, { keep, fitted }) => {
      if (keep === 100) return { mesh, ms: 0 };
      const ratio = (keep as number) / 100;
      const { value, ms } = await engine.call('simplify', { mesh, ratio, fitted: fitted as boolean });
      // Surface fitting returns the mesh unchanged when it finds no safe way to reduce it.
      if (fitted && triangles(value) === triangles(mesh)) {
        const plain = await engine.call('simplify', { mesh, ratio, fitted: false });
        if (triangles(plain.value) < triangles(mesh)) return { mesh: plain.value, note: `${change(mesh, plain.value)}. Closer fit does not work on this model, so this is the normal result.`, ms: ms + plain.ms };
      }
      return { mesh: value, note: change(mesh, value), ms };
    },
  },
  remesh: {
    params: ({ mesh, facts }) => {
      // The edge of an even triangle when the count stays the same.
      const even = Math.sqrt((facts.area / Math.max(1, triangles(mesh))) * (4 / Math.sqrt(3)));
      const step = 10 ** Math.floor(Math.log10(even) - 1);
      const round = (v: number) => Number((Math.max(1, Math.round(v / step)) * step).toPrecision(6));
      return [
        { kind: 'range', key: 'edge', label: 'Edge length', hint: 'The side of a typical triangle, in the units of the file.', min: round(even * 0.5), max: round(even * 5), value: round(even * 1.5), step, digits: Math.max(0, Math.round(-Math.log10(step))) },
        { kind: 'stepper', key: 'iterations', label: 'Passes', hint: 'More passes make the triangles more even.', min: 1, max: 6, value: 3 },
      ];
    },
    run: async ({ mesh }, { edge, iterations }) => {
      const { value, ms } = await engine.call('remesh', { mesh, edge: edge as number, iterations: iterations as number });
      return { mesh: value, note: change(mesh, value), ms };
    },
  },
  subdivide: {
    params: ({ mesh }) => [
      { kind: 'stepper', key: 'levels', label: 'Steps', hint: 'Every step multiplies the triangles by four.', min: 1, max: Math.max(1, Math.min(4, Math.floor(Math.log(2_000_000 / triangles(mesh)) / Math.log(4)))), value: 1 },
      {
        kind: 'choice', key: 'scheme', label: 'Shape', hint: 'Round smooths the model as it divides it (Loop subdivision).', value: 'round',
        options: [{ value: 'round', label: 'Round' }, { value: 'keep', label: 'Keep' }],
      },
    ],
    run: async ({ mesh }, { levels, scheme }) => {
      const { value, ms } = await engine.call('subdivide', { mesh, levels: levels as number, smooth: scheme === 'round' });
      return { mesh: value, note: change(mesh, value), ms };
    },
  },
  smooth: {
    params: () => [{ kind: 'range', key: 'iterations', label: 'Strength', hint: 'Smoothing passes. Many passes also shrink the model a little.', min: 1, max: 60, value: 8, step: 1 }],
    run: async ({ mesh }, { iterations }) => {
      const { value, ms } = await engine.call('smooth', { mesh, iterations: iterations as number });
      return { mesh: value, ms };
    },
  },
  offset: {
    params: ({ mesh }) => {
      const r = lengthRange(extent(mesh), 0.1, 0.008);
      return [{ kind: 'range', key: 'distance', label: 'Distance', hint: 'In the units of the file. Above zero grows the model, below shrinks it.', ...r, min: -r.max }];
    },
    run: async ({ mesh }, { distance }) => {
      if (Math.abs(distance as number) < 1e-9) return { mesh, ms: 0 };
      const { value, ms } = await engine.call('offset', { mesh, distance: distance as number });
      return { mesh: { positions: value.positions, indices: value.indices }, note: value.embedded ? undefined : 'Some walls cross at this distance. A smaller one avoids it.', ms };
    },
  },
  hollow: {
    closed: 'first',
    params: ({ mesh }) => [
      { kind: 'range', key: 'thickness', label: 'Wall', hint: 'Thickness of the wall, in the units of the file.', ...lengthRange(extent(mesh), 0.08, 0.012) },
      { kind: 'toggle', key: 'open', label: 'Look inside', hint: 'Shows the model cut open. The saved model stays whole.', value: true },
    ],
    run: async (input, { thickness, open }) => {
      const { value, ms } = await engine.call('hollow', { mesh: input.mesh, thickness: thickness as number });
      const mesh = { positions: value.positions, indices: value.indices };
      let preview: MeshData | undefined;
      if (open) {
        const { min, max } = input.facts;
        const middle = min.map((v, i) => (v + max[i]) / 2);
        const cut = (cap: boolean) => engine.call('split', { mesh, point: middle, normal: [0, 1, 0], cap });
        // Walls that cross cannot be closed at the cut; then it stays open.
        const half = await cut(true).catch(() => cut(false)).catch(() => undefined);
        preview = half?.value.positive ?? subset(mesh, (f) => [0, 1, 2].some((k) => mesh.positions[mesh.indices[f * 3 + k] * 3 + 1] >= middle[1]));
      }
      return { mesh, preview, note: value.embedded ? undefined : 'The inner wall crosses itself in thin places. A thinner wall avoids it.', ms };
    },
  },
  split: {
    params: () => [
      { kind: 'choice', key: 'axis', label: 'Direction', hint: 'The axis the plane cuts across.', value: 'z', options: AXES },
      { kind: 'range', key: 'position', label: 'Position', hint: 'Where the plane sits, from one end to the other.', min: 0, max: 100, value: 50, step: 0.5, digits: 1, unit: '%' },
      { kind: 'toggle', key: 'cap', label: 'Close the cut', hint: 'Fills both cut faces. Needs a watertight model.', value: true },
    ],
    plane: (input, { axis, position }) => planeAt(input, axis as string, position as number),
    run: async (input, { axis, position, cap }) => {
      const plane = planeAt(input, axis as string, position as number);
      const closed = (cap as boolean) && isClosed(input.facts);
      const quick = (close: boolean) => engine.call('split', { mesh: input.mesh, ...plane, cap: close });
      // The quick cut closes simple outlines. For the others (round shapes, a tube, a hollow part) the exact Boolean cuts with a box.
      const { value, ms } = await quick(closed).catch((error) => {
        if (!closed || error instanceof Cancelled) throw error;
        return halves(input.mesh, 'xyz'.indexOf(axis as string), plane.point);
      });
      const parts = [value.positive, value.negative].filter((m) => m.indices.length);
      return { parts, note: cap && !isClosed(input.facts) ? 'The model is open, so the cut stays open too.' : undefined, ms };
    },
  },
  separate: {
    params: () => [],
    run: async ({ mesh }) => {
      const { value, ms } = await engine.call('components', { mesh });
      if (value.count > 2000) throw new Error(`This model has ${number(value.count)} loose pieces. Repair it first, so that they are connected.`);
      const parts = partsOf(mesh, value.ids, value.count);
      return { parts: parts.length > 1 ? parts : undefined, mesh: parts.length > 1 ? undefined : mesh, note: parts.length > 1 ? plural(parts.length, 'part') : 'This model is one connected part.', ms };
    },
  },
  segment: {
    verb: 'Separate',
    params: () => [{ kind: 'range', key: 'angle', label: 'Angle', hint: 'A region grows across edges that bend less than this.', min: 2, max: 90, value: 33, step: 1, unit: '°' }],
    run: async ({ mesh }, { angle }) => {
      const { value, ms } = await engine.call('segment', { mesh, angle: angle as number });
      const tone = Float32Array.from(value.ids, toneOf);
      return { parts: value.count > 1 && value.count <= 2000 ? partsOf(mesh, value.ids, value.count) : undefined, tone, lines: borders(mesh, value.ids), note: plural(value.count, 'region'), ms };
    },
  },
  boolean: {
    closed: 'both',
    params: () => [
      {
        kind: 'choice', key: 'operation', label: 'Result', hint: 'Cut takes the tool out of the model, Join makes one closed body, Overlap keeps what both share.', value: 'difference',
        options: [{ value: 'difference', label: 'Cut' }, { value: 'union', label: 'Join' }, { value: 'intersection', label: 'Overlap' }],
      },
    ],
    run: async ({ mesh, other }, { operation }) => {
      const { value, ms } = await engine.call('boolean', { mesh, ...(other!.source ? { tool: other!.source, matrix: other!.matrix } : { tool: other!.mesh }), operation: operation as string });
      if (!value.indices.length) throw new Error('Nothing is left. Move the models so that they overlap.');
      return { mesh: { positions: value.positions, indices: value.indices }, tone: Float32Array.from(value.tool, (t) => (t ? 0.35 : 1)), note: plural(triangles({ positions: value.positions, indices: value.indices }), 'triangle'), ms };
    },
  },
  hull: {
    params: () => [],
    run: async ({ mesh }) => {
      const { value, ms } = await engine.call('hull', { mesh });
      return { mesh: value, note: change(mesh, value), ms };
    },
  },
  minkowski: {
    params: () => [],
    run: async ({ mesh, other }) => {
      // Around the second shape's own middle, so the result stays in place.
      const { min, max } = boxOf(other!.mesh);
      const middle = min.map((v, i) => (v + max[i]) / 2);
      const hulls = await Promise.all([engine.call('hull', { mesh }), engine.call('hull', { mesh: { positions: other!.mesh.positions.map((v, i) => v - middle[i % 3]), indices: other!.mesh.indices } })]);
      const { value, ms } = await engine.call('minkowski', { mesh: hulls[0].value, tool: hulls[1].value });
      return { mesh: value, note: plural(triangles(value), 'triangle'), ms };
    },
  },
  align: {
    verb: 'Align',
    manual: true,
    params: () => [{ kind: 'range', key: 'iterations', label: 'Steps', hint: 'The most steps the fit may take. It stops earlier when nothing improves.', min: 10, max: 200, value: 100, step: 10 }],
    run: async ({ mesh, other }, { iterations }) => {
      const { value, ms } = await engine.call('align', { mesh, target: other!.mesh, iterations: iterations as number });
      return { pose: value.pose, note: `Fitted in ${plural(value.iterations, 'step')}.`, ms };
    },
  },
  compare: {
    params: () => [],
    run: async ({ mesh, other }) => {
      const { value, ms } = await engine.call('compare', { mesh, target: other!.mesh });
      const most = value.values.reduce((a, b) => Math.max(a, b), 0);
      const mean = value.values.reduce((a, b) => a + b, 0) / value.values.length;
      const scale = percentile(value.values, 0.98) || most || 1;
      return {
        tone: faceTone(mesh, value.values, (v) => 1 - Math.min(1, v / scale)),
        rows: [['Largest distance', figure(most)], ['Average distance', figure(mean)]],
        note: 'Measured at every corner of the model.',
        ms,
      };
    },
  },
  curvature: {
    params: () => [{ kind: 'range', key: 'contrast', label: 'Contrast', hint: 'Higher shows finer changes.', min: 1, max: 10, value: 4, step: 0.5 }],
    run: async ({ mesh }, { contrast }) => {
      const { value, ms } = await engine.call('curvature', { mesh });
      const scale = percentile(value.values.map(Math.abs), 1 - 0.02 * (contrast as number) ** 1.4) || 1;
      return { tone: faceTone(mesh, value.values, (v) => 0.5 + 0.5 * Math.max(-1, Math.min(1, v / scale))), ms };
    },
  },
  slice: {
    params: () => [
      { kind: 'choice', key: 'axis', label: 'Direction', hint: 'The axis the plane cuts across.', value: 'z', options: AXES },
      { kind: 'range', key: 'position', label: 'Height', hint: 'Where the first layer sits.', min: 0, max: 100, value: 50, step: 0.5, digits: 1, unit: '%' },
      { kind: 'range', key: 'layers', label: 'Layers', hint: 'More than one: evenly spaced from the first layer to the end.', min: 1, max: 60, value: 1, step: 1 },
    ],
    plane: (input, { axis, position }) => planeAt(input, axis as string, position as number),
    run: async (input, { axis, position, layers }) => {
      const cuts: Float32Array[] = [];
      let total = 0;
      for (let i = 0; i < (layers as number); i++) {
        const at = (position as number) + ((100 - (position as number)) * i) / (layers as number);
        const { value, ms } = await engine.call('slice', { mesh: input.mesh, ...planeAt(input, axis as string, at) });
        total += ms;
        cuts.push(value.segments);
      }
      const lines = new Float32Array(cuts.reduce((n, c) => n + c.length, 0));
      let at = 0;
      for (const c of cuts) lines.set(c, at), (at += c.length);
      return { lines, layers: cuts, note: lines.length ? undefined : 'The plane misses the model.', ms: total };
    },
  },
};

/** The slices as an SVG at true size, one unit one millimetre, one group per layer. */
export function toSvg(layers: Float32Array[], axis: string): string {
  const k = 'xyz'.indexOf(axis);
  // Seen from the end of the axis: right-handed, with up on the page as −v.
  const [u, v] = [[1, 2], [2, 0], [0, 1]][k];
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  const f = (n: number) => Number(n.toFixed(4)).toString();
  const groups = layers.map((s, layer) => {
    const next = new Map<string, number[]>();
    const point = (i: number) => {
      const p = [s[i + u], -s[i + v]];
      box[0] = Math.min(box[0], p[0]);
      box[1] = Math.min(box[1], p[1]);
      box[2] = Math.max(box[2], p[0]);
      box[3] = Math.max(box[3], p[1]);
      return p;
    };
    const ends: [number[], number[]][] = [];
    for (let i = 0; i < s.length; i += 6) ends.push([point(i), point(i + 3)]);
    const key = (p: number[]) => `${f(p[0])},${f(p[1])}`;
    const add = (p: number[], i: number) => {
      const list = next.get(key(p));
      if (list) list.push(i);
      else next.set(key(p), [i]);
    };
    ends.forEach(([a, b], i) => (add(a, i), add(b, i)));
    const used = new Uint8Array(ends.length);
    let d = '';
    for (let i = 0; i < ends.length; i++) {
      if (used[i]) continue;
      used[i] = 1;
      const start = key(ends[i][0]);
      let at = ends[i][1];
      d += `M${start}L${key(at)}`;
      for (;;) {
        const j = next.get(key(at))?.find((n) => !used[n]);
        if (j === undefined) break;
        used[j] = 1;
        at = key(ends[j][0]) === key(at) ? ends[j][1] : ends[j][0];
        if (key(at) === start) break;
        d += `L${key(at)}`;
      }
      if (key(at) === start) d += 'Z';
    }
    return `<g id="layer-${layer + 1}"><path d="${d}"/></g>`;
  });
  if (!Number.isFinite(box[0])) box.splice(0, 4, 0, 0, 1, 1);
  const [w, h] = [box[2] - box[0], box[3] - box[1]];
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${f(w)}mm" height="${f(h)}mm" viewBox="${f(box[0])} ${f(box[1])} ${f(w)} ${f(h)}" fill="none" stroke="#000" stroke-width="${f(Math.max(w, h) / 500)}">${groups.join('')}</svg>`;
}
