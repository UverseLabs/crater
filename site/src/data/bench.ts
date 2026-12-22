// The site's view of crater.json. No numbers are typed here: crater.json is
// written by scripts/build-data.mjs from the benchmark documents, and every
// row below is derived from it. Medians in milliseconds.
// Lanes: cpu = `cpu-only`, emit = `gpu-cpu` (GPU -> CPU), resident =
// `gpu-only` (shown as GPU: the result stays on the GPU; "GPU preview" in
// the benchmark docs).
import data from './crater.json';
import { fpsText } from './rates.mjs';
export { fpsText, rateSuffix } from './rates.mjs';

export type Cell = number | 'n/a' | 'not measured';
export type Size = 'Small' | 'Medium' | 'Huge' | 'Giant';

export type LaneKey = 'cpu' | 'emit' | 'resident';

/** The one competitor figure of a row, picked by build-data: the fastest of
    the three measured there; 'none' when none of them has such an operation
    (final); 'not measured' when one offers it and none was measured. */
export interface Rival {
  state: 'measured' | 'not measured' | 'none';
  name: string | null;
  ms: number | null;
}

export interface LaneRow {
  cpu: number | null;
  /** null when this input exceeds the limits for both GPU destinations. */
  emit: number | null;
  /** null where the operation has no resident result. */
  resident: number | null;
  /** Source for a completed resident result measured separately at this size. */
  residentSource?: string;
  /** Both GPU clocks came from the same measured case. */
  pairedSource?: string;
  /** Every competitor's figure or status; the tables render `rival` only. */
  competitors: Record<string, Cell>;
  rival: Rival;
  /** Results per second (1000 / median ms) from build-data, null for missing timings. */
  fps: Record<LaneKey, number | null>;
  /** The unrounded medians behind the printed cells, where the source keeps them; leads use these. */
  exact?: { cpu: number | null; emit: number; resident: number | null; competitors: Record<string, Cell> };
}

/** The figures a lead is computed from: the unrounded medians where known. */
export function leadBasis(r: LaneRow): { cpu: number | null; emit: number | null; rival: number | null } {
  const e = r.exact;
  const rival = r.rival.name && e && typeof e.competitors[r.rival.name] === 'number' ? (e.competitors[r.rival.name] as number) : r.rival.ms;
  return { cpu: e?.cpu ?? r.cpu, emit: e?.emit ?? r.emit, rival };
}

export interface Feature {
  id: string;
  name: string;
  plate: string;
  /** GPU lanes return the CPU's answer bit for bit (per the exactness audit). */
  gpuBitExact: boolean;
  /** Preparation times are not complete outputs or render-ready frames. */
  residentOutput: 'complete' | 'preparation';
  /** Sizes at which the GPU → CPU call computes on the CPU (a host route for small inputs). */
  emitOnCpu: Size[];
  /** Sizes whose lead is within run-to-run noise by the source's own reading: shown as "level". */
  levelAt: Size[];
  /** Sizes where GPU → CPU is level with the fastest competitor (holds disagree). These ties do not count as wins. */
  emitLevelAt: Size[];
  /** Sizes where GPU → CPU's faster median rests on too few samples to recommend it: the recommended host mode stays CPU. */
  cpuPreferredAt?: Size[];
  /** Include the existing recommended host route when choosing a display result. */
  compareScreenWithHostAt?: Size[];
  /**
   * The condition the measured lead holds under, as a plural noun phrase
   * ("repeated slices of a prepared mesh"), or null. Lead lines carry it.
   */
  condition: string | null;
  /** The operation this feature is another weighting or form of (its page's extra table), or null. */
  variantOf: string | null;
  /** Other weightings or forms of this operation, each with its own table on the page. */
  variants: Feature[];
  workload: string;
  caption: string;
  note?: string;
  tableNote?: string;
  /** Competitors computed as Crater's median x the printed ratio. */
  derivedCompetitors: string[];
  sizes: Record<Size, string>;
  rows: Record<Size, LaneRow>;
  /** The Giant comparison on a heavier workload than the size table, if any. */
  compare: { workload: string; size: string; row: LaneRow } | null;
  derived: {
    gpuFromSize: Size | null;
    comparisonId?: string;
    giantHost: 'cpu' | 'emit' | null;
    giantRival: { name: string; ms: number; lead: number } | null;
    giantLeads: Record<LaneKey, number | null> | null;
    leadsAtGiant: boolean;
    rivalState: Rival['state'];
    smallRival: { name: string; ms: number; leads: boolean } | null;
  };
}

/** A CPU case study: named cases on the CPU against the competitors. */
export interface TimedComparison {
  kind: 'comparison';
  id: string;
  title: string;
  caption: string;
  note: string;
  /** The peer comparison timed only CPU. Device measurements have a separate clock. */
  peerComparedWithCpuOnly?: boolean;
  rows: {
    label: string;
    previous: number | null;
    current: number | null;
    competitor: string | null;
    rivalMs: number | null;
    /** Canonical source of complete device results for this case. */
    gpuSource?: string;
    emitMs?: number;
    residentMs?: number;
    previousStatus?: string;
    currentStatus?: string;
    rivalStatus?: string;
    detail?: string;
  }[];
}

export function comparisonTime(value: number | null, status?: string): string {
  return value == null ? status ?? 'Unmeasured' : value.toLocaleString('en-US', { maximumSignificantDigits: 4 });
}

export interface CaseTable {
  kind?: undefined;
  showCpuOnlyLanes?: boolean;
  id: string;
  title: string;
  caption: string;
  unit: 'ms' | 'µs' | 'ns';
  date: string | null;
  note: string | null;
  /** Replaces the generic "have no such operation" line where a competitor has something near. */
  absence: string | null;
  rows: { label: string; crater: number; emit?: number; resident?: number; competitors: Record<string, Cell>; rival: Rival; lead: number | null }[];
}

export const crater = data as unknown as {
  hardware: string;
  sizes: Size[];
  fixtures: Record<Size, string>;
  facts: Record<string, number>;
  features: Feature[];
  caseTables: (CaseTable | TimedComparison)[];
  /** How many operations lead, await a measurement or exist only in Crater (build-data). */
  scoreboard: { measured: number; ahead: number; onlyCrater: number; awaiting: number; operations: number; minLead: number; maxLead: number; medianLead: number };
};

export const features = crater.features;
export const featureById = Object.fromEntries(features.flatMap((f) => [f, ...(f.variants ?? [])]).map((f) => [f.id, f])) as Record<string, Feature>;
export const SIZES = crater.fixtures;
export const HARDWARE = crater.hardware;
/** The three libraries every operation is compared with. */
export const COMPETITORS = ['Trueform', 'MeshLib', 'Manifold'] as const;
export const COMPETITOR_LIST = 'Trueform, MeshLib and Manifold';
export const caseTableById = Object.fromEntries(crater.caseTables.map((t) => [t.id, t])) as Record<string, CaseTable | TimedComparison>;

export interface CompareRow {
  id: string;
  feature: string;
  gpuBitExact: boolean;
  residentOutput: Feature['residentOutput'];
  workload: string;
  cpu: number | null;
  emit: number | null;
  host: 'cpu' | 'emit';
  resident: number | null;
  fps: Record<LaneKey, number | null>;
  /** Every competitor's figure or status (the table shows `rival`). */
  competitors: Record<string, Cell>;
  rival: Rival;
  versus: string;
  lead: number;
  note?: string;
  derived: string[];
}

/** One default method per operation with a measured Giant comparison. */
export const compareRows: CompareRow[] = features
  .map(entry => ({ entry, feature: featureById[entry.derived.comparisonId ?? entry.id] }))
  .filter(({ feature }) => feature.derived.giantRival && feature.derived.giantHost)
  .map(({ entry, feature: f }) => {
    const g = f.compare?.row ?? f.rows.Giant;
    return {
      id: entry.id,
      feature: f === entry ? f.name : `${entry.name} · ${f.name}`,
      host: f.derived.giantHost!,
      gpuBitExact: f.gpuBitExact,
      residentOutput: f.residentOutput,
      workload: f.compare?.workload ?? f.workload,
      cpu: g.cpu,
      emit: g.emit,
      resident: g.resident,
      fps: g.fps,
      competitors: g.competitors,
      rival: g.rival,
      versus: f.derived.giantRival!.name,
      lead: f.derived.giantRival!.lead,
      note: f.note,
      derived: f.derivedCompetitors,
    };
  });

export interface SmallRow {
  feature: string;
  size: string;
  cpu: number;
  cpuFps: number | null;
  competitor: { name: string; ms: number; derived: boolean };
}

/** Small fixture, Crater's CPU lane, only where it beats the fastest competitor. */
export const smallRows: SmallRow[] = features
  .filter((f) => f.derived.smallRival?.leads)
  .map((f) => ({
    feature: f.name,
    size: f.sizes.Small,
    cpu: f.rows.Small.cpu!,
    cpuFps: f.rows.Small.fps.cpu,
    competitor: { name: f.derived.smallRival!.name, ms: f.derived.smallRival!.ms, derived: f.derivedCompetitors.includes(f.derived.smallRival!.name) },
  }));

export function cpuMs(value: number | null): string {
  return value == null ? '<span class="na" title="CPU timing pending">pending</span>' : ms(value);
}

export function ms(value: number | null): string {
  if (value == null) return '<span class="na" title="No such mode for this operation">—</span>';
  if (value >= 1000) return `${Math.round(value).toLocaleString('en-US')}`;
  if (value >= 100) return value.toFixed(0);
  if (value >= 10) return value.toFixed(1);
  if (value >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

/** What a lane's rate counts. */
export const RATE_TITLE = {
  rival: 'Competitor results per second',
  cpu: 'Results per second on the CPU: 1000 ÷ median ms',
  emit: 'Results delivered to host memory per second: 1000 ÷ median ms',
  resident: 'Render-ready frames per second: 1000 ÷ median ms',
};

/** The quiet secondary rate beside a ms figure; empty when there is none. */
export function rate(v: number | null | undefined, lane: keyof typeof RATE_TITLE, tag = 'span'): string {
  return v == null ? '' : `<${tag} class="num-rate" title="${RATE_TITLE[lane]}">${fpsText(v)} fps</${tag}>`;
}

/** Pick the faster host result for this row, subject to the data quality flags. */
export function hostLane(f: Feature, size: Size): 'cpu' | 'emit' {
  const { cpu, emit } = f.rows[size];
  if (cpu == null) return 'emit';
  return emit != null && emit < cpu && !f.cpuPreferredAt?.includes(size) ? 'emit' : 'cpu';
}

export function times(value: number): string {
  if (value >= 100) return `${Math.round(value).toLocaleString('en-US')}×`;
  if (value > 0 && value < 0.05) return `${Number(value.toPrecision(2))}×`;
  // A lead below 1 never rounds up to "1.0×": it keeps a second decimal.
  return value < 1 && value.toFixed(1) === '1.0' ? `${value.toFixed(2)}×` : `${value.toFixed(1)}×`;
}

/** The comparison counts simplification by surface fitting. Crater's other
    method, greedy, against the libraries that are faster than it. */
export function greedyRow(): { crater: number; rivals: { name: string; ms: number }[] } {
  const g = featureById.simplify.rows.Giant;
  const best = Math.min(...[g.cpu, g.emit].filter((v): v is number => v != null));
  const rivals = Object.entries(g.competitors)
    .filter((x): x is [string, number] => typeof x[1] === 'number' && x[1] < best)
    .map(([name, time]) => ({ name, ms: time }))
    .sort((a, b) => a.ms - b.ms);
  return { crater: best, rivals };
}

/** "Trueform is 2.1× faster and MeshLib 1.5×", or nothing once Crater leads. */
export function greedyText(): string {
  const { crater: own, rivals } = greedyRow();
  return rivals.map((r, i) => `${r.name} ${i ? '' : 'is '}${times(own / r.ms)}${i ? '' : ' faster'}`).join(' and ');
}
