// Collision pairs, live every frame: a second solid passes through the part
// and Crater finds every colliding triangle pair; the part's colliding faces
// are hatched in ink. Its options set the second solid's pose: its size and
// how far its path runs from the part's centre. Position is the point here: the
// pointer moves the second solid.
import { aimAt, onFacingPlane } from './aim';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import { LiveLines, LiveSurface, LiveWire, pose, takeOver, wireEdges } from './kit';
import { useMesh } from './models';

// Separately indexed shells. The second tetrahedron points in the opposite direction.
const GRAPH_VERTICES = Float32Array.of(.68,.68,.68, -.68,-.68,.68, -.68,.68,-.68, .68,-.68,-.68);
const GRAPH_FACES = Uint32Array.of(0,2,1, 0,1,3, 0,3,2, 1,2,3);
const OTHER_FACES = Uint32Array.of(0,1,2, 0,3,1, 0,2,3, 1,3,2);

interface TracedGraph {
  positions: Float64Array;
  edges: Uint32Array;
  paths: number;
  closed: number;
}

export function collisionDriver(meshName = 'csg', toolName = 'minkowski'): LiveDriver {
  let part: LiveSurface | undefined;
  let tool: LiveSurface | undefined;
  /** The tool's wire: where it passes inside the part, it still shows, faintly. */
  let wire: LiveWire | undefined;
  let faces = 0;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let pairs = 0;
  let graphEdges: LiveLines | undefined;
  let shells: LiveLines | undefined;
  let graphKey = '';
  let graphStatus = '';
  let directShown = false;
  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    gpuBlocked: (params) => params.query === 'pairs' ? undefined : 'Graph tracing uses the CPU.',
    preferred: 'cpu',
    budget: 30,
    pointer: true,
    params: [
      { kind: 'choice', key: 'query', label: 'Query', hint: 'Find colliding pairs on the selected models, or trace the intersecting tetrahedra.', value: 'pairs', options: [{ value: 'pairs', label: 'Collision pairs' }, { value: 'binary', label: 'Binary graph' }, { value: 'self', label: 'Self graph' }], period: 0 },
      { kind: 'range', key: 'size', label: 'Solid size', hint: 'Scale of the second solid in its pose.', min: 0.2, max: 0.65, value: 0.42, step: 0.01, unit: '×', sweep: [0.05, 0.95] },
      { kind: 'range', key: 'depth', label: 'Path offset', hint: 'How far in front of the part’s centre the solid passes.', min: 0, max: 0.9, value: 0.4, step: 0.01, period: 12 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const a = await useMesh(meshName, ctx.meshBase);
      const b = await useMesh(toolName, ctx.meshBase);
      faces = a.indices.length / 3;
      part = new LiveSurface(ctx.plate, ctx.model, { flipped: true });
      part.setFaces(a.positions, a.indices, { flipped: new Float32Array(faces) });
      tool = new LiveSurface(ctx.plate, ctx.model);
      tool.setFaces(b.positions, b.indices);
      wire = new LiveWire(ctx.model, wireEdges(b.positions, b.indices, 1500));
      shells = new LiveLines(ctx.model, 0.35, 'mesh');
      graphEdges = new LiveLines(ctx.model, 1, 'result', { overlay: true });
      restore = takeOver(ctx.plate);
    },
    async step(t: number, lane, pointer: PointerInput | null, params) {
      const tracing = params.query !== 'pairs';
      if (lane !== 'resident') {
        direct?.hide();
        directShown = false;
      }
      if (tracing && lane !== 'cpu') throw new Error('GPU preview unavailable: Graph tracing uses the CPU.');
      if (part) part.visible = !tracing;
      if (tool) tool.visible = !tracing;
      if (wire) wire.group.visible = !tracing;
      if (shells) shells.visible = tracing;
      if (graphEdges) graphEdges.visible = tracing;
      if (tracing) {
        const key = [params.query, params.size, params.depth].join('/');
        if (key === graphKey) return 'cached';
        const scale = 0.7 + Number(params.size);
        const shift = [0.35 * Number(params.depth), 0.09, -0.13];
        const other = GRAPH_VERTICES.map((v, i) => -v * scale + shift[i % 3]);
        const firstEdges = wireEdges(GRAPH_VERTICES, GRAPH_FACES);
        const secondEdges = wireEdges(other, OTHER_FACES);
        shells?.setSegments(Float32Array.from([...firstEdges, ...secondEdges]));
        const self = params.query === 'self';
        const positions = self ? Float32Array.from([...GRAPH_VERTICES, ...other]) : GRAPH_VERTICES;
        const indices = self ? Uint32Array.from([...GRAPH_FACES, ...OTHER_FACES.map(i => i + 4)]) : GRAPH_FACES;
        const reply = await crater().siteFn<TracedGraph>('traceSiteGraph', positions, indices,
          self ? new Float32Array() : other, self ? new Uint32Array() : OTHER_FACES);
        const graph = reply.value;
        graphEdges?.setEdges(Float32Array.from(graph.positions), graph.edges);
        graphStatus = `${self ? 'self' : 'binary'} graph · ${graph.positions.length / 3} points · ${graph.edges.length / 2} segments · ${graph.closed} closed of ${graph.paths} paths`;
        graphKey = key;
        return reply.ms;
      }
      graphKey = '';
      graphStatus = '';
      const depth = params.depth as number;
      let [x, y, z] = [1.05 * Math.sin(t * 0.42), 0.35 * Math.sin(t * 0.27 + 1), depth];
      if (pointer && context) {
        // Under the pointer, `depth` in front of the part's centre as seen now.
        const aim = aimAt(context, pointer);
        [x, y, z] = onFacingPlane(aim, [aim.back[0] * depth, aim.back[1] * depth, aim.back[2] * depth]);
      }
      const m = pose(t * 0.3, 0.4, x, y, z, params.size as number);
      let ms: number;
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'collide-resident', a: meshName, b: toolName, pose: m, ratio: Math.min(2, devicePixelRatio),
        });
        if (!context) return null;
        if (!directShown) part?.updateFaces('flipped', new Float32Array(faces));
        directShown = true;
        pairs = reply.value;
        ms = reply.ms;
      } else {
        const reply = await crater().call<Uint32Array>({ op: 'collide', lane, a: meshName, b: toolName, pose: m });
        const hit = new Float32Array(faces);
        for (let i = 0; i < reply.value.length; i += 2) hit[reply.value[i]] = 1;
        pairs = reply.value.length / 2;
        part?.updateFaces('flipped', hit);
        ms = reply.ms;
      }
      tool?.mesh.matrix.fromArray(m);
      wire?.pose(m);
      if (tool) {
        tool.mesh.matrixAutoUpdate = false;
        tool.mesh.matrixWorldNeedsUpdate = true;
      }
      return ms;
    },
    get triangleCount() {
      // The graph demo uses its own pair, including when joined for self-intersection.
      return graphStatus ? (GRAPH_FACES.length + OTHER_FACES.length) / 3 : faces + (tool?.triangleCount ?? 0);
    },
    status: () => graphStatus || `${pairs.toLocaleString('en-US')} colliding pairs`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      shells?.dispose();
      graphEdges?.dispose();
      part?.dispose();
      tool?.dispose();
      wire?.dispose();
      restore();
    },
  };
}
