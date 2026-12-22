// The lightspeed motif: how far light travels in a measured time.
// Same rounding as scripts/lib/html-data.mjs (the {{ km:… }} tokens).
const LIGHT_KM_PER_MS = 299_792.458 / 1000;

/** Kilometres light travels in `ms` milliseconds: whole km below 1,000, else 3 significant digits. */
export function lightKm(ms: number): string {
  const km = ms * LIGHT_KM_PER_MS;
  if (km < 10) return km.toFixed(1);
  if (km < 1000) return Math.round(km).toLocaleString('en-US');
  const step = 10 ** (Math.floor(Math.log10(km)) - 2);
  return (Math.round(km / step) * step).toLocaleString('en-US');
}
