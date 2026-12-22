import { fpsText, resultsPerSecond } from '../data/rates.mjs';

/** One-shot solves have a compute rate. Only a sequence has a playback rate. */
export function timing(ms: number, playback = 0) {
  const measured = playback > 0 && Number.isFinite(playback);
  const fps = measured ? Number(playback.toPrecision(3)) : resultsPerSecond(ms);
  const time = ms > 0 ? (ms < 0.01 ? '<0.01' : ms.toFixed(ms >= 100 ? 0 : ms >= 10 ? 1 : 2)) : '—';
  return {
    text: `${time} ms · ${fpsText(fps) || '—'} fps`,
    hint: (ms > 0 ? '' : 'Below the browser timer resolution. ') + (measured
      ? 'FPS measures completed frames during playback.'
      : 'Equivalent FPS is 1,000 divided by the measured milliseconds per result.'),
  };
}
