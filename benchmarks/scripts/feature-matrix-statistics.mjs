// Shared, fail-closed statistics for tracked feature-matrix observations.
export function distribution(samples) {
  if (!Array.isArray(samples) || samples.length === 0
    || samples.some((value) => typeof value !== 'number' || !Number.isFinite(value) || value < 0)) {
    throw new Error('distribution requires nonempty nonnegative finite raw samples');
  }
  const sorted = [...samples].sort((a, b) => a - b);
  const quantile = (values, fraction) => values[Math.ceil(fraction * values.length) - 1];
  const median = quantile(sorted, .5);
  // A few sub-resolution timer readings can be zero; retain them verbatim.
  // A zero median cannot support a finite speedup claim and remains invalid.
  if (median === 0) throw new Error('distribution median is below timer resolution');
  const deviations = sorted.map((value) => Math.abs(value - median)).sort((a, b) => a - b);
  return {
    n: sorted.length,
    median,
    p95: quantile(sorted, .95),
    p99: quantile(sorted, .99),
    mad: quantile(deviations, .5),
    min: sorted[0],
    max: sorted.at(-1),
  };
}

export function verifyDistribution(samples, declared, path) {
  if (!declared || typeof declared !== 'object' || Array.isArray(declared)) {
    throw new Error(`${path} must contain a statistics object`);
  }
  const actual = distribution(samples);
  for (const key of ['n', 'median', 'p95', 'p99', 'mad']) {
    if (declared[key] !== actual[key]) {
      throw new Error(`${path}.${key} differs from raw observations: declared ${declared[key]}, actual ${actual[key]}`);
    }
  }
  for (const key of ['min', 'max']) {
    if (key in declared && declared[key] !== actual[key]) {
      throw new Error(`${path}.${key} differs from raw observations`);
    }
  }
  return actual;
}

export function formatMilliseconds(value) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new Error('formatted milliseconds must be finite and nonnegative');
  }
  if (value === 0) return '0.000';
  if (value >= .001) return value.toFixed(3);
  if (value >= .0000005) return value.toFixed(6);
  return value.toExponential(3);
}
