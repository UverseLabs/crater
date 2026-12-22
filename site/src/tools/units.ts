// What one unit of a file is, and lengths written the way people say them.
export type Unit = 'mm' | 'cm' | 'm' | 'in' | 'ft';

/** Millimetres in one of each. */
export const UNITS: Record<Unit, number> = { mm: 1, cm: 10, m: 1000, in: 25.4, ft: 304.8 };
export const UNIT_NAMES: Record<Unit, string> = { mm: 'Millimetres', cm: 'Centimetres', m: 'Metres', in: 'Inches', ft: 'Feet' };
export const isUnit = (v: unknown): v is Unit => typeof v === 'string' && v in UNITS;

const text = (n: number) => Number(n.toPrecision(6)).toLocaleString('en-US', { maximumFractionDigits: 9 });

/** “5 mm”, “20 cm”, “1 m”, “10 km”; inches and feet stay what they are. */
export function lengthText(value: number, unit: Unit): string {
  if (unit === 'in' || unit === 'ft') return `${text(value)} ${unit}`;
  const mm = value * UNITS[unit];
  // A sum of steps is a hair below the round number.
  const size = Math.abs(mm) * (1 + 1e-9);
  const [name, one] = size >= 1e6 ? ['km', 1e6] : size >= 1000 ? ['m', 1000] : size >= 10 ? ['cm', 10] : size >= 0.01 || !size ? ['mm', 1] : ['µm', 0.001];
  return `${text(mm / (one as number))} ${name}`;
}
