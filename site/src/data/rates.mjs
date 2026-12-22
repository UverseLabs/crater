// Shared by the data builder, static HTML templates and interactive docs.
// Use the numeric time before display rounding, even for rates below one.
const unitsPerSecond = { ms: 1000, 'µs': 1e6, ns: 1e9 };

export function resultsPerSecond(value, unit = 'ms') {
  if (!Number.isFinite(value) || value <= 0) return null;
  const fps = unitsPerSecond[unit] / value;
  return Number.isFinite(fps) ? Number(fps.toPrecision(3)) : null;
}

export function fpsText(v) {
  if (v == null) return '';
  if (v >= 1e6) return `${Number((v / 1e6).toPrecision(3))}M`;
  if (v >= 100) return Math.round(v).toLocaleString('en-US');
  return String(Number(v.toPrecision(3)));
}

/** Plain-text equivalent of the secondary rate in the tables. */
export function rateSuffix(fps) {
  return fps == null ? '' : ` (${fpsText(fps)} fps)`;
}
