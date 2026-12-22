// The hero body: the Moon, made on the page: an icosphere with the near
// side's maria and named craters at their real places, a highland crater
// field and broad undulation. It is the Boolean's input
// (operand A); the craters that come and go are the live Boolean's output.
// Deterministic, so the worker (mesh) and the page (surface height for the
// impactors) agree without sending the mesh back and forth.

/** Integer hash → [0, 1). */
function hash3(x: number, y: number, z: number): number {
  let h = Math.imul(x | 0, 0x8da6b343) ^ Math.imul(y | 0, 0xd8163841) ^ Math.imul(z | 0, 0xcb1ab31f);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
}

function valueNoise(x: number, y: number, z: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  let fx = x - ix, fy = y - iy, fz = z - iz;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  const l = (a: number, b: number, t: number) => a + (b - a) * t;
  return l(
    l(l(hash3(ix, iy, iz), hash3(ix + 1, iy, iz), fx), l(hash3(ix, iy + 1, iz), hash3(ix + 1, iy + 1, iz), fx), fy),
    l(l(hash3(ix, iy, iz + 1), hash3(ix + 1, iy, iz + 1), fx), l(hash3(ix, iy + 1, iz + 1), hash3(ix + 1, iy + 1, iz + 1), fx), fy),
    fz,
  );
}

function fbm(x: number, y: number, z: number, octaves: number): number {
  let sum = 0, amp = 0.5;
  for (let i = 0; i < octaves; i++) {
    sum += amp * (valueNoise(x, y, z) - 0.5);
    x = x * 2.03 + 11.7;
    y = y * 2.03 + 3.1;
    z = z * 2.03 + 7.9;
    amp *= 0.5;
  }
  return sum;
}

const smoothstep = (a: number, b: number, v: number) => {
  const t = Math.max(0, Math.min(1, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

// ------------------------------------------------------------------ the Moon
//
// The body is Earth's Moon: its near side faces the viewer at rest. Body
// space: selenographic (0°, 0°) on +z (toward the camera), north on +y, east
// longitudes (Mare Crisium) on +x, the viewer's right.
//
// Positions and diameters: IAU / USGS Gazetteer of Planetary Nomenclature
// (planetarynames.wr.usgs.gov), rounded; maria outlines are unions of caps
// fitted by eye to the LROC WAC near-side mosaic and Rükl's Atlas of the
// Moon. Relief is exaggerated (a few times the real depth-to-diameter) so it
// reads at hero size; sizes and positions are true.

const DEG = Math.PI / 180;
/** Mean lunar radius, km. */
const MOON_KM = 1737.4;

/** Body-space unit direction of a selenographic latitude / east longitude (°). */
export function seleno(lat: number, lon: number): [number, number, number] {
  const p = lat * DEG, l = lon * DEG;
  return [Math.cos(p) * Math.sin(l), Math.sin(p), Math.cos(p) * Math.cos(l)];
}

/** Maria: name, darkness (0 to 1), and caps [lat°, lon° E, radius°] whose
 * union, with a ragged shore, is the mare. */
const MARIA: [string, number, [number, number, number][]][] = [
  ['Oceanus Procellarum', 0.9, [
    [42, -50, 7], [35, -55, 8], [27, -60, 8], [18, -58, 9], [10, -60, 8], [2, -55, 8], [-4, -48, 6],
    [8, -48, 7], [18, -45, 7], [28, -42, 6], [38, -42, 6], [48, -46, 6], [12, -67, 4.5], [-2, -41, 5], [-10, -42.5, 3.6],
    [14, -38, 5], [4, -38, 4.5], [22, -36, 4.5], [-6, -36, 3.5], [-12, -36, 3.5], [-17, -31, 3],
  ]],
  ['Sinus Roris', 0.8, [[54, -56, 4.5], [50, -60, 4.5]]],
  ['Mare Imbrium', 0.84, [
    [33, -16, 13], [40, -24, 8], [27, -8, 7.5], [38, -6, 7], [24, -22, 7], [30, -30, 7], [43, -14, 6], [20, -14, 4],
  ]],
  ['Palus Putredinis', 0.7, [[26, 0, 3]]],
  ['Sinus Iridum', 0.8, [[44.6, -31.5, 4]]],
  ['Mare Frigoris', 0.7, [
    [54.1, -48, 2.7], [54.0, -43, 2.7], [54.0, -38, 2.7], [54.0, -33, 2.7], [54.1, -28, 2.7], [54.3, -23, 2.7], [54.5, -18, 2.7],
    [54.8, -13, 2.7], [55.0, -8, 2.7], [55.3, -3, 2.7], [57.1, 2, 2.7], [57.4, 7, 2.7], [57.7, 12, 2.7], [57.9, 17, 2.7],
    [58.2, 22, 2.7], [58.3, 27, 2.7], [58.4, 32, 2.1], [58.5, 37, 2.1], [58.5, 42, 2.1],
  ]],
  ['Mare Serenitatis', 0.86, [[28, 17.5, 10], [32, 14, 6], [23, 21, 6], [30, 22, 5]]],
  ['Lacus Somniorum', 0.66, [[37, 30, 4.2], [35, 34, 3]]],
  ['Lacus Mortis', 0.66, [[45, 27, 2.4]]],
  // One plain, its outline broken by a lobe to the south-east.
  ['Mare Vaporum', 0.82, [[13.5, 3.5, 3.5], [15.5, 0.5, 2.5], [11.4, 5.6, 2.3]]],
  ['Sinus Aestuum', 0.86, [[11, -8, 3], [13, -12, 2.4]]],
  ['Sinus Medii', 0.5, [[2.4, 1.7, 3], [1, -2, 2]]],
  ['Mare Tranquillitatis', 1, [[8, 31, 8], [14, 27, 5], [3, 25, 5], [6, 38, 5.5], [12, 36, 5], [-1, 33, 4], [18, 29, 3]]],
  ['Sinus Asperitatis', 0.8, [[-4, 26.5, 3.2]]],
  ['Mare Nectaris', 0.84, [[-15, 35, 4.8], [-20, 33.5, 2.8]]],
  ['Mare Fecunditatis', 0.78, [[-4, 50, 5], [-9, 53, 5.5], [-15, 51, 4.5], [-2, 56, 4], [3, 49, 3.5], [-19, 50, 3], [-13, 46, 3], [5, 44, 2.4]]],
  ['Mare Crisium', 0.95, [[17, 56.5, 7.2], [17.5, 62, 6.2], [13, 59, 4.5]]],
  ['Mare Spumans', 0.74, [[1.1, 65.1, 2.2]]],
  ['Mare Undarum', 0.74, [[6.8, 68.4, 2.3], [4, 69, 1.8]]],
  ['Mare Anguis', 0.7, [[22.6, 67.7, 1.4]]],
  ['Mare Marginis', 0.66, [[13.3, 86.1, 3.2]]],
  ['Mare Smythii', 0.76, [[-1.3, 87.5, 3.8]]],
  ['Mare Humboldtianum', 0.66, [[56.8, 81.5, 3.5]]],
  ['Mare Australe', 0.6, [[-44, 88, 3], [-36, 95, 3], [-40, 82, 2.4]]],
  ['Mare Insularum', 0.76, [[7, -30, 5.5], [2, -25, 4], [12, -33, 4], [-2, -32, 4], [5, -18, 3.2]]],
  ['Mare Cognitum', 0.74, [[-10, -23, 4.5], [-6, -19, 3]]],
  // One connected plain: two overlapping hearts instead of one round disc,
  // lobes out to the north-east, south and west.
  ['Mare Nubium', 0.7, [[-19.5, -13.5, 5.4], [-23, -19.5, 5], [-16.5, -10, 4.2], [-15, -22, 4], [-27, -11, 3.5], [-20, -26, 4], [-25.5, -24, 3]]],
  ['Palus Epidemiarum', 0.66, [[-32, -28.6, 2.6]]],
  ['Mare Humorum', 0.86, [[-24.4, -38.6, 5.6], [-21, -41, 2.4]]],
  ['Mare Orientale', 0.8, [[-19.4, -92.8, 4], [-13, -87, 1.8], [-24, -84.5, 1.6]]],
  ['Mare Moscoviense', 0.8, [[27.3, 147.9, 3.6]]],
  ['Tsiolkovskiy', 0.85, [[-20.4, 129.1, 1.6]]],
];
/** Highland islands inside the maria: the Aristarchus plateau, Montes Riphaeus. */
const HOLES: [number, number, number][] = [
  [26.5, -51.5, 2.6],
  [-7.5, -27.5, 1.2],
];

/** Craters: name, lat°, lon° E, diameter (km), kind, albedo (rim and
 * ejecta brightness, 0 to 1), ray count, ray reach (rad), dark floor (0 to 1). */
type Kind = 'fresh' | 'complex' | 'flooded' | 'old';
const CRATERS: [string, number, number, number, Kind, number, number, number, number][] = [
  // Young rayed craters.
  ['Tycho', -43.31, -11.36, 85, 'fresh', 1, 44, 1, 0],
  ['Copernicus', 9.62, -20.08, 93, 'fresh', 0.85, 34, 0.5, 0],
  ['Kepler', 8.12, -38.01, 31, 'fresh', 0.85, 22, 0.36, 0],
  ['Aristarchus', 23.73, -47.49, 40, 'fresh', 1, 12, 0.24, 0],
  ['Proclus', 16.1, 46.9, 28, 'fresh', 0.8, 10, 0.35, 0],
  ['Anaxagoras', 73.4, -10.1, 51, 'fresh', 0.6, 10, 0.3, 0],
  ['Olbers A', 8.1, -77.6, 43, 'fresh', 0.6, 9, 0.3, 0],
  ['Byrgius A', -24.5, -63.7, 19, 'fresh', 0.6, 8, 0.25, 0],
  ['Stevinus', -32.5, 54.2, 74, 'fresh', 0.5, 7, 0.26, 0],
  ['Furnerius A', -33.5, 59, 11, 'fresh', 0.6, 8, 0.3, 0],
  ['Thales', 61.8, 50.3, 31, 'fresh', 0.5, 7, 0.24, 0],
  ['Aristillus', 33.9, 1.2, 55, 'fresh', 0.4, 6, 0.15, 0],
  ['Autolycus', 30.7, 1.5, 39, 'fresh', 0.35, 0, 0, 0],
  ['Timocharis', 26.7, -13.1, 33, 'fresh', 0.35, 6, 0.14, 0],
  ['Euler', 23.3, -29.2, 27, 'fresh', 0.35, 0, 0, 0],
  ['Menelaus', 16.3, 16, 26, 'fresh', 0.55, 0, 0, 0],
  ['Manilius', 14.45, 9.06, 39, 'fresh', 0.45, 0, 0, 0],
  ['Dionysius', 2.8, 17.3, 18, 'fresh', 0.5, 0, 0, 0],
  ['Censorinus', -0.4, 32.7, 4, 'fresh', 0.6, 0, 0, 0],
  ['Godin', 1.8, 10.2, 34, 'fresh', 0.4, 0, 0, 0],
  ['Euclides', -7.4, -29.5, 11, 'fresh', 0.45, 0, 0, 0],
  // Complex craters, central peaks and terraces.
  ['Theophilus', -11.45, 26.28, 100, 'complex', 0.3, 0, 0, 0],
  ['Langrenus', -8.86, 61.04, 132, 'complex', 0.35, 6, 0.3, 0],
  ['Petavius', -25.3, 60.4, 177, 'complex', 0.15, 0, 0, 0],
  ['Eratosthenes', 14.47, -11.32, 58, 'complex', 0.1, 0, 0, 0],
  ['Alphonsus', -13.39, -2.85, 108, 'complex', 0, 0, 0, 0],
  ['Arzachel', -18.26, -1.93, 97, 'complex', 0.1, 0, 0, 0],
  ['Bullialdus', -20.7, -22.2, 61, 'complex', 0.25, 0, 0, 0],
  ['Piccolomini', -29.7, 32.2, 88, 'complex', 0.1, 0, 0, 0],
  ['Atlas', 46.7, 44.4, 87, 'complex', 0.1, 0, 0, 0],
  ['Hercules', 46.7, 39.1, 69, 'complex', 0.1, 0, 0, 0],
  ['Aristoteles', 50.2, 17.4, 87, 'complex', 0.15, 0, 0, 0],
  ['Eudoxus', 44.3, 16.3, 67, 'complex', 0.15, 0, 0, 0],
  ['Plinius', 15.4, 23.7, 43, 'complex', 0.2, 0, 0, 0],
  ['Pythagoras', 63.5, -63, 142, 'complex', 0.1, 0, 0, 0],
  ['Moretus', -70.6, -5.8, 111, 'complex', 0.1, 0, 0, 0],
  // Flooded floors: dark (Plato, Grimaldi) or light plains (Ptolemaeus).
  ['Plato', 51.62, -9.38, 101, 'flooded', 0, 0, 0, 0.95],
  ['Grimaldi', -5.2, -68.6, 172, 'flooded', 0, 0, 0, 1],
  ['Archimedes', 29.72, -4.01, 81, 'flooded', 0, 0, 0, 0.5],
  ['Ptolemaeus', -9.16, -1.84, 153, 'flooded', 0, 0, 0, 0.15],
  ['Gassendi', -17.55, -39.96, 110, 'flooded', 0, 0, 0, 0.3],
  ['Schickard', -44.38, -54.62, 227, 'flooded', 0, 0, 0, 0.3],
  ['Wargentin', -49.6, -60.2, 84, 'flooded', 0, 0, 0, 0.35],
  ['Pitatus', -29.8, -13.5, 106, 'flooded', 0, 0, 0, 0.3],
  ['Posidonius', 31.8, 29.9, 95, 'flooded', 0.15, 0, 0, 0.3],
  ['Cassini', 40.2, 4.6, 57, 'flooded', 0, 0, 0, 0.4],
  ['Fracastorius', -21.5, 33.2, 112, 'flooded', 0, 0, 0, 0.5],
  ['Endymion', 53.6, 56.5, 123, 'flooded', 0, 0, 0, 0.85],
  ['Billy', -13.8, -50.1, 46, 'flooded', 0, 0, 0, 0.75],
  ['Crüger', -16.7, -66.8, 46, 'flooded', 0, 0, 0, 0.8],
  ['Riccioli', -3, -74.3, 139, 'flooded', 0, 0, 0, 0.55],
  ['Julius Caesar', 9, 15.4, 90, 'flooded', 0, 0, 0, 0.35],
  // Old walled plains of the southern and central highlands.
  ['Clavius', -58.62, -14.73, 225, 'old', 0, 0, 0, 0],
  ['Maginus', -50, -6.2, 194, 'old', 0, 0, 0, 0],
  ['Longomontanus', -49.5, -21.7, 145, 'old', 0, 0, 0, 0],
  ['Deslandres', -32.5, -5.2, 256, 'old', 0, 0, 0, 0],
  ['Walter', -33.1, 0.7, 128, 'old', 0, 0, 0, 0],
  ['Purbach', -25.5, -1.9, 118, 'old', 0, 0, 0, 0],
  ['Stöfler', -41.1, 6, 126, 'old', 0, 0, 0, 0],
  ['Maurolycus', -41.8, 14, 114, 'old', 0, 0, 0, 0],
  ['Janssen', -45.4, 41.5, 190, 'old', 0, 0, 0, 0],
  ['Cyrillus', -13.2, 24, 98, 'old', 0, 0, 0, 0],
  ['Catharina', -17.98, 23.55, 100, 'old', 0, 0, 0, 0],
  ['Albategnius', -11.24, 4, 136, 'old', 0, 0, 0, 0],
  ['Hipparchus', -5.1, 5.2, 138, 'old', 0, 0, 0, 0],
  ['Fra Mauro', -6.1, -17, 101, 'old', 0, 0, 0, 0],
  ['Furnerius', -36.3, 60.4, 135, 'old', 0, 0, 0, 0],
  ['Vendelinus', -16.4, 61.6, 147, 'old', 0, 0, 0, 0],
  ['Humboldt', -27.2, 80.9, 207, 'old', 0, 0, 0, 0],
  ['Schiller', -51.9, -40, 180, 'old', 0, 0, 0, 0],
  ['Phocylides', -52.9, -57.3, 121, 'old', 0, 0, 0, 0],
  ['Bailly', -66.5, -69.1, 303, 'old', 0, 0, 0, 0],
  ['Mersenius', -21.5, -49.2, 84, 'old', 0, 0, 0, 0],
  ['Hevelius', 2.2, -67.6, 115, 'old', 0, 0, 0, 0],
];

/** Tycho's long ray to the north-north-east, across Nubium to Serenitatis:
 * bearing (° from north, east positive) and reach (rad). */
const TYCHO_LONG_RAYS: [number, number][] = [[24, 1.12], [8, 0.8], [-38, 0.75], [168, 0.6], [62, 0.7], [-70, 0.65], [110, 0.55]];

interface Cap {
  x: number;
  y: number;
  z: number;
  /** Angular radius (rad), and cos of the radius plus the shore's reach. */
  r: number;
  reach: number;
  dark: number;
}

/** Half width of a mare shore (rad), its raggedness, and how far past a
 * cap's radius it can reach. */
const MARE_SOFT = 0.022;
const MARE_RAG = 0.04;
const MARE_REACH = MARE_SOFT + 0.75 * MARE_RAG + 0.004;
/** The caps' smooth union: a soft maximum this wide (rad) fills the notches
 * between overlapping caps, so the shores read as one outline. */
const MARE_BLEND = 0.014;
/** How far the maria sit below the highlands (body radii): about 2 km on
 * the Moon, exaggerated about tenfold so the sunken basalt plains read at
 * this scale. */
const MARE_DEPTH = 0.022;
/** The basin rims bordering Imbrium and Serenitatis: polylines of
 * [lat°, lon° E], ridge height (body radii, exaggerated) and half width (rad). */
const RANGES: [string, [number, number][], number, number][] = [
  ['Montes Apenninus', [[14.5, -10.5], [17, -7], [19.5, -4], [22, -1.5], [24.5, 0.8], [27, 2.4]], 0.011, 0.024],
  ['Montes Caucasus', [[32, 7.5], [36, 9], [40, 10], [44, 10.6]], 0.008, 0.02],
  ['Montes Alpes', [[42, -6], [45, -2.5], [48, 1], [50.5, 4]], 0.007, 0.02],
  ['Montes Carpatus', [[15.2, -33], [14.6, -28], [14.1, -23.5], [14.6, -18.5]], 0.006, 0.018],
  ['Montes Haemus', [[17, 9], [19.5, 12], [21, 14.5]], 0.004, 0.016],
];
/** The ranges' segments: unit endpoints a, b; height; half width. */
const RIDGES: { a: [number, number, number]; b: [number, number, number]; h: number; w: number; reach: number }[] = RANGES.flatMap(([, pts, h, w]) =>
  pts.slice(1).map((q, i) => {
    const a = seleno(pts[i][0], pts[i][1]), b = seleno(q[0], q[1]);
    const half = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 2;
    return { a, b, h, w, reach: half + 3 * w };
  }),
);

/** Height of the basin-rim ranges at the unit direction (body radii). */
function ranges(x: number, y: number, z: number): number {
  let h = 0;
  for (const s of RIDGES) {
    const mx = (s.a[0] + s.b[0]) / 2 - x, my = (s.a[1] + s.b[1]) / 2 - y, mz = (s.a[2] + s.b[2]) / 2 - z;
    if (mx * mx + my * my + mz * mz > s.reach * s.reach) continue;
    // Chord distance to the segment (small arcs: the chord is the arc).
    const ux = s.b[0] - s.a[0], uy = s.b[1] - s.a[1], uz = s.b[2] - s.a[2];
    const px = x - s.a[0], py = y - s.a[1], pz = z - s.a[2];
    const t = Math.max(0, Math.min(1, (px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz)));
    const dx = px - ux * t, dy = py - uy * t, dz = pz - uz * t;
    const d2 = (dx * dx + dy * dy + dz * dz) / (s.w * s.w);
    if (d2 < 9) h = Math.max(h, s.h * Math.exp(-d2));
  }
  if (h <= 0) return 0;
  // Rugged peaks and saddles, not a smooth bank.
  return h * Math.max(0.15, 0.8 + 1.2 * fbm(x * 38 + 3.1, y * 38, z * 38 - 1.7, 3));
}

const capOf = (lat: number, lon: number, deg: number, dark: number): Cap => {
  const [x, y, z] = seleno(lat, lon);
  return { x, y, z, r: deg * DEG, reach: Math.cos(Math.min(Math.PI, deg * DEG + MARE_REACH)), dark };
};
const CAPS: Cap[] = MARIA.flatMap(([, dark, caps]) => caps.map(([lat, lon, deg]) => capOf(lat, lon, deg, dark)));
const HOLE_CAPS: Cap[] = HOLES.map(([lat, lon, deg]) => capOf(lat, lon, deg, 0));

/** Signed angular distance into the maria's smooth union of caps (rad,
 * positive inside), less the highland islands. Below −MARE_REACH nothing
 * of a mare reaches the point. */
function mareInside(x: number, y: number, z: number): number {
  let sum = 0;
  for (const c of CAPS) {
    const cos = x * c.x + y * c.y + z * c.z;
    if (cos < c.reach) continue;
    sum += Math.exp((c.r - Math.acos(Math.min(1, cos))) / MARE_BLEND);
  }
  let v = sum > 0 ? Math.max(-1, MARE_BLEND * Math.log(sum)) : -1;
  for (const h of HOLE_CAPS) {
    const cos = x * h.x + y * h.y + z * h.z;
    if (cos < h.reach) continue;
    v = Math.min(v, Math.acos(Math.min(1, cos)) - h.r);
  }
  return v;
}

/** The shores' raggedness (rad). */
const shore = (x: number, y: number, z: number) => 2 * MARE_RAG * fbm(x * 4.5 + 2.7, y * 4.5 - 1.3, z * 4.5 + 0.4, 5);

/** How far inside a mare (0 to 1): the dark basalt plains. The shaders read
 * it, baked, from `moonMap` (R channel). */
export function mareMask(x: number, y: number, z: number): number {
  const v = mareInside(x, y, z);
  if (v < -MARE_REACH) return 0;
  return smoothstep(-MARE_SOFT, MARE_SOFT, v + shore(x, y, z));
}

/** A crater: a complex one with a raised rim, terraced walls and a central
 * peak, or a flooded one with a flat floor. */
interface Basin {
  /** Unit direction of the centre. */
  x: number;
  y: number;
  z: number;
  /** Angular radius (rad) to the rim crest, and cos of 2.6 radii. */
  radius: number;
  reach: number;
  depth: number;
  rim: number;
  /** Central peak height (0: none). */
  peak: number;
  /** Flooded: a smooth floor. */
  mare: boolean;
}

const BASINS: Basin[] = CRATERS.map(([, lat, lon, km, kind]) => {
  const [x, y, z] = seleno(lat, lon);
  const radius = km / 2 / MOON_KM;
  const depth = radius * (kind === 'fresh' ? 0.2 : kind === 'complex' ? 0.16 : 0.1);
  const mare = kind === 'flooded';
  return {
    x, y, z, radius,
    reach: Math.cos(Math.min(Math.PI, radius * 2.6)),
    depth,
    rim: depth * (mare ? 0.25 : kind === 'old' ? 0.3 : 0.42),
    peak: kind === 'fresh' || kind === 'complex' ? depth * 0.55 : 0,
    mare,
  };
});

interface SmallCrater {
  x: number;
  y: number;
  z: number;
  radius: number;
  reach: number;
  depth: number;
  rim: number;
  /** 0 to 1: how fresh (bright) it is. */
  fresh: number;
}

/** The highlands' crater field: a seeded power law of sizes, outside the
 * maria and densest in the southern highlands, as on the Moon. */
const SMALL: SmallCrater[] = (() => {
  const out: SmallCrater[] = [];
  let seed = 7;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 6000 && out.length < 420; i++) {
    const u = rand() * 2 - 1;
    const phi = rand() * Math.PI * 2;
    const size = 0.008 + 0.045 * Math.pow(rand(), 2.4);
    const age = 0.3 + 0.7 * rand();
    const s = Math.sqrt(1 - u * u);
    const x = s * Math.cos(phi), y = u, z = s * Math.sin(phi);
    const keep = (1 - mareMask(x, y, z)) * (0.25 + 0.75 * smoothstep(0.35, -0.75, y));
    if (rand() > keep) continue;
    out.push({
      x, y, z,
      radius: size,
      reach: Math.cos(size * 2.4),
      depth: size * 0.2 * age,
      rim: size * 0.05 * age,
      fresh: smoothstep(0.86, 1, age),
    });
  }
  return out;
})();

// ------------------------------------------------------------ albedo map

/** The baked albedo map's size (equirectangular, longitude across). */
export const MOON_MAP_WIDTH = 2048;
export const MOON_MAP_HEIGHT = 1024;
/** How much the maria darken the albedo (an exponential, so it reads past
 * the tone curve: basalt reflects about a third of what anorthosite does),
 * and how much the rays brighten it. */
const MARE_ALBEDO = 2.8;
/** The whole map's albedo scale: a nearer, higher sun than the old
 * terminator light, so the highlands keep their grey. */
const ALBEDO = 0.78;
const RAY_ALBEDO = 1.9;

let mapCache: Uint8Array | null = null;

/** The Moon's albedo, baked once (both lanes bake the same bytes):
 * equirectangular RGBA8, row 0 at the north pole, column 0 at 180° W.
 * R: maria and dark floors; G: rays, bright ejecta and young craters;
 * B: how dense the shaders' fine crater field is (highlands, the south). */
export function moonMap(): Uint8Array {
  if (mapCache) return mapCache;
  const W = MOON_MAP_WIDTH, H = MOON_MAP_HEIGHT;
  const n = W * H;
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  const V = new Float64Array(n), D = new Float64Array(n);
  // Texel directions.
  const sinLon = new Float64Array(W), cosLon = new Float64Array(W), sinLat = new Float64Array(H), cosLat = new Float64Array(H);
  for (let i = 0; i < W; i++) {
    const l = ((i + 0.5) / W - 0.5) * 2 * Math.PI;
    sinLon[i] = Math.sin(l);
    cosLon[i] = Math.cos(l);
  }
  for (let j = 0; j < H; j++) {
    const p = (0.5 - (j + 0.5) / H) * Math.PI;
    sinLat[j] = Math.sin(p);
    cosLat[j] = Math.cos(p);
  }
  /** Visits the texels within `angle` of the unit direction c. */
  const around = (cx: number, cy: number, cz: number, angle: number, visit: (k: number, x: number, y: number, z: number, cos: number) => void) => {
    const lat = Math.asin(Math.max(-1, Math.min(1, cy)));
    const lon = Math.atan2(cx, cz);
    const top = lat + angle, bottom = lat - angle;
    const j0 = Math.max(0, Math.floor((0.5 - top / Math.PI) * H - 1));
    const j1 = Math.min(H - 1, Math.ceil((0.5 - bottom / Math.PI) * H + 1));
    let i0 = 0, i1 = W - 1;
    const span = Math.sin(Math.min(angle, Math.PI / 2)) / Math.cos(lat);
    if (top < Math.PI / 2 && bottom > -Math.PI / 2 && angle < Math.PI / 2 && span < 1) {
      const d = Math.asin(span);
      i0 = Math.floor(((lon - d) / (2 * Math.PI) + 0.5) * W - 1);
      i1 = Math.ceil(((lon + d) / (2 * Math.PI) + 0.5) * W + 1);
    }
    const limit = Math.cos(Math.min(Math.PI, angle));
    for (let j = j0; j <= j1; j++) {
      const y = sinLat[j], c = cosLat[j];
      for (let ii = i0; ii <= i1; ii++) {
        const i = ((ii % W) + W) % W;
        const x = c * sinLon[i], z = c * cosLon[i];
        const cos = x * cx + y * cy + z * cz;
        if (cos < limit) continue;
        visit(j * W + i, x, y, z, cos);
      }
    }
  };

  // Maria: the smooth union of caps, as `mareInside` (the same sums in the
  // same order), each cap's darkness weighted alike.
  for (const c of CAPS) {
    around(c.x, c.y, c.z, c.r + MARE_REACH, (k, _x, _y, _z, cos) => {
      if (cos < c.reach) return;
      const w = Math.exp((c.r - Math.acos(Math.min(1, cos))) / MARE_BLEND);
      V[k] += w;
      D[k] += w * c.dark;
    });
  }
  for (let k = 0; k < n; k++) {
    if (V[k] > 0) D[k] /= V[k];
    V[k] = V[k] > 0 ? Math.max(-1, MARE_BLEND * Math.log(V[k])) : -1;
  }
  for (const h of HOLE_CAPS) {
    around(h.x, h.y, h.z, h.r + MARE_REACH, (k, _x, _y, _z, cos) => {
      if (cos < h.reach) return;
      V[k] = Math.min(V[k], Math.acos(Math.min(1, cos)) - h.r);
    });
  }
  for (let j = 0; j < H; j++) {
    const y = sinLat[j];
    const south = 0.55 + 0.45 * smoothstep(0.35, -0.75, y);
    for (let i = 0; i < W; i++) {
      const k = j * W + i;
      let sea = 0;
      if (V[k] >= -MARE_REACH) {
        const x = cosLat[j] * sinLon[i], z = cosLat[j] * cosLon[i];
        sea = smoothstep(-MARE_SOFT, MARE_SOFT, V[k] + shore(x, y, z));
        // Lava flows of different ages: some patches darker than others.
        if (sea > 0) R[k] = sea * D[k] * (0.92 + 0.45 * fbm(x * 5.3, y * 5.3 + 1, z * 5.3, 2) + 0.3 * fbm(x * 23, y * 23 - 4, z * 23 + 2, 2));
      }
      B[k] = (1 - 0.7 * sea) * south;
    }
  }

  // Craters: bright young rims and ejecta, dark flooded floors, rays.
  CRATERS.forEach(([name, , , , kind, bright, rays, reach, floor], index) => {
    const b = BASINS[index];
    const r = b.radius;
    around(b.x, b.y, b.z, r * 4.5, (k, _x, _y, _z, cos) => {
      const t = Math.acos(Math.min(1, cos)) / r;
      if (kind === 'fresh') G[k] += bright * (t < 1 ? 0.55 + 0.45 * t * t : Math.exp(-(t - 1) * 2.2));
      else G[k] += (bright || 0.05) * Math.exp(-(((t - 1) / 0.3) ** 2)) * (t < 1 ? 0.6 + 0.4 * t : 1);
      if (floor > 0) R[k] = Math.max(R[k], floor * (1 - smoothstep(0.62, 0.92, t)));
      // Tycho's dark collar between the bright rim and the rays.
      if (name === 'Tycho' && t > 1.1) R[k] = Math.max(R[k], 0.2 * Math.exp(-(((t - 1.9) / 0.6) ** 2)));
    });
    if (!rays) return;
    let seed = 977 + index * 7919;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    // East and north at the crater.
    const ex = b.z, ez = -b.x;
    const el = Math.hypot(ex, ez) || 1;
    const east = [ex / el, 0, ez / el];
    // North: c × east (unit, since c ⟂ east).
    const north = [b.y * east[2] - b.z * east[1], b.z * east[0] - b.x * east[2], b.x * east[1] - b.y * east[0]];
    const list: [number, number, number, number][] = [];
    if (name === 'Tycho') for (const [deg, len] of TYCHO_LONG_RAYS) list.push([deg * DEG, len, r * 0.2, 1.7]);
    for (let q = 0; q < rays; q++) {
      let bearing = rand() * 2 * Math.PI;
      // Proclus' rays skip a wedge to the west (an oblique impact).
      if (name === 'Proclus' && bearing > 200 * DEG && bearing < 340 * DEG) bearing -= 150 * DEG;
      // Tycho's rays: brighter and crisper, as on the full-moon photo.
      const tycho = name === 'Tycho';
      list.push([bearing, reach * (0.3 + 0.7 * Math.pow(rand(), 0.6)), r * (0.14 + 0.24 * rand()) * (tycho ? 0.7 : 1), (0.35 + 0.65 * rand()) * (tycho ? 1.5 : 1)]);
    }
    // Each ray's direction u and great circle (pole c × u); one pass over
    // the texels in reach.
    // Packed: u (3), the pole (3), reach, width, cut, amount.
    const ray = new Float64Array(list.length * 10);
    list.forEach(([bearing, len, width, strength], q) => {
      const ux = Math.cos(bearing) * north[0] + Math.sin(bearing) * east[0];
      const uy = Math.cos(bearing) * north[1] + Math.sin(bearing) * east[1];
      const uz = Math.cos(bearing) * north[2] + Math.sin(bearing) * east[2];
      ray.set([ux, uy, uz, b.y * uz - b.z * uy, b.z * ux - b.x * uz, b.x * uy - b.y * ux, len, width, width * 2.4 * 3, bright * 0.6 * strength], q * 10);
    });
    const far = Math.max(...list.map((q) => q[1]));
    const count = list.length;
    around(b.x, b.y, b.z, far, (k, x, y, z, cos) => {
      let g = 0;
      for (let q = 0, o = 0; q < count; q++, o += 10) {
        const side = x * ray[o + 3] + y * ray[o + 4] + z * ray[o + 5];
        const cut = ray[o + 8];
        if (side > cut || side < -cut) continue;
        const along = Math.atan2(x * ray[o] + y * ray[o + 1] + z * ray[o + 2], cos);
        const len = ray[o + 6];
        if (along < r * 0.9 || along > len) continue;
        const perp = side / (ray[o + 7] * (1 + 1.4 * (along / len)));
        if (perp * perp > 9) continue;
        const streak = 0.3 + 0.7 * valueNoise((along / len) * 11 + q * 7.3, q * 3.1, index);
        g += ray[o + 9] * Math.exp(-perp * perp) * Math.pow(1 - along / len, 1.5) * smoothstep(r * 0.9, r * 2, along) * streak;
      }
      G[k] += g;
    });
  });
  // Bright specks: young craters too small for the mesh, albedo only,
  // scattered mostly over the highlands.
  {
    let seed = 4241;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < 5200; i++) {
      const u = rand() * 2 - 1;
      const phi = rand() * Math.PI * 2;
      const size = 0.0035 + 0.007 * Math.pow(rand(), 3);
      const strength = 0.35 + 0.9 * Math.pow(rand(), 2);
      const s = Math.sqrt(1 - u * u);
      const x = s * Math.cos(phi), y = u, z = s * Math.sin(phi);
      if (rand() > 1 - 0.75 * mareMask(x, y, z)) continue;
      around(x, y, z, size * 2, (k, _x, _y, _z, cos) => {
        const t = Math.acos(Math.min(1, cos)) / size;
        G[k] += strength * Math.exp(-t * t * 1.6);
      });
    }
  }
  for (const c of SMALL) {
    if (c.fresh <= 0) continue;
    around(c.x, c.y, c.z, c.radius * 1.8, (k, _x, _y, _z, cos) => {
      const t = Math.acos(Math.min(1, cos)) / c.radius;
      G[k] += 0.4 * c.fresh * (1 - smoothstep(0.8, 1.8, t));
    });
  }

  const out = new Uint8Array(n * 4);
  for (let k = 0; k < n; k++) {
    out[k * 4] = Math.round(255 * Math.max(0, Math.min(1, R[k])));
    out[k * 4 + 1] = Math.round(255 * Math.max(0, Math.min(1, G[k])));
    out[k * 4 + 2] = Math.round(255 * Math.max(0, Math.min(1, B[k])));
    out[k * 4 + 3] = 255;
  }
  mapCache = out;
  return out;
}

/** The shaders' lookup of the baked map, GLSL or WGSL: `heroMoon(p)`, p in
 * body space, and the albedo it gives: `heroAlbedo(moon)`, times the field's
 * own mottle. Both lanes sample the same bytes with the same filter. */
export function moonShader(lang: 'glsl' | 'wgsl'): string {
  const f = (v: number) => v.toFixed(5);
  return lang === 'glsl'
    ? `uniform sampler2D uMoonMap;
vec4 heroMoon(vec3 p) {
  vec3 d = normalize(p);
  vec2 uv = vec2(atan(d.x, d.z) * 0.15915494 + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) * 0.31830989);
  return textureLod(uMoonMap, uv, 0.0);
}
float heroAlbedo(vec4 moon) {
  return ${f(ALBEDO)} * exp(${f(-MARE_ALBEDO)} * moon.r) * (1.0 + ${f(RAY_ALBEDO)} * moon.g);
}
`
    : `fn heroMoon(p: vec3f) -> vec4f {
  let d = normalize(p);
  let uv = vec2f(atan2(d.x, d.z) * 0.15915494 + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) * 0.31830989);
  return textureSampleLevel(moonMap, moonSampler, uv, 0.0);
}
fn heroAlbedo(moon: vec4f) -> f32 {
  return ${f(ALBEDO)} * exp(${f(-MARE_ALBEDO)} * moon.r) * (1.0 + ${f(RAY_ALBEDO)} * moon.g);
}
`;
}

/** A crater's height at t = angle / radius (0: centre, 1: rim crest). */
function basinHeight(b: Basin, t: number, wobble: number): number {
  if (t >= 2.6) return 0;
  const FLOOR = 0.5;
  if (t < 1) {
    // Floor: a shallow dish, flat-bottomed when flooded.
    const dish = b.mare ? 0.04 : 0.12;
    let h = -b.depth * (1 - dish * (t / FLOOR) * (t / FLOOR));
    if (t > FLOOR) {
      // Walls: two soft terraces up to the rim crest (slumped blocks),
      // broken round the crater so they never read as concentric rings.
      const u = (t - FLOOR) / (1 - FLOOR);
      const steps = b.mare ? 1 : 2;
      const s = u * steps + 0.45 * wobble;
      const k = Math.floor(s);
      const f = s - k;
      const stair = (k + smoothstep(0.35, 1, f)) / steps;
      const rise = b.mare ? u * u * (3 - 2 * u) : 0.62 * u * u * (3 - 2 * u) + 0.38 * Math.max(0, Math.min(1, stair));
      const from = -b.depth * (1 - dish);
      h = from + (b.rim - from) * rise;
    }
    // Central peak: a cluster of hills, not a cone.
    if (b.peak > 0 && t < 0.3) h += b.peak * (0.75 + 0.5 * wobble) * Math.exp(-((t / 0.13) ** 2));
    return h;
  }
  // Outside: the rim falls off into an ejecta blanket.
  return b.rim * Math.exp(-3.2 * (t - 1)) * (1 - smoothstep(1.4, 2.6, t));
}

/** Surface radius of the body in the direction (x, y, z) (a unit vector). */
export function bodyRadius(x: number, y: number, z: number): number {
  // The maria sit low and smooth: lava buried the old relief.
  const v = mareInside(x, y, z);
  let sea = 0, low = 0;
  if (v >= -MARE_REACH) {
    const w = v + shore(x, y, z);
    sea = smoothstep(-MARE_SOFT, MARE_SOFT, w);
    // A gentle slope from the highlands down to a flat floor.
    low = smoothstep(-0.025, 0.04, w);
  }
  const calm = 1 - 0.85 * sea;
  let r = 1 - MARE_DEPTH * low + (1 - sea) * ranges(x, y, z) + calm * (0.02 * fbm(x * 1.6 + 4, y * 1.6, z * 1.6, 3) + 0.005 * fbm(x * 6, y * 6 + 2, z * 6, 2));
  for (const c of SMALL) {
    const cos = x * c.x + y * c.y + z * c.z;
    if (cos < c.reach) continue;
    const t = Math.acos(Math.min(1, cos)) / c.radius;
    // Bowl rising to a rim crest at t = 1, then an ejecta apron.
    let h: number;
    if (t < 1) h = -c.depth + (c.depth + c.rim) * t * t * (1.6 - 0.6 * t);
    else h = c.rim * Math.exp(-4.2 * (t - 1)) * (1 - (t - 1) / 1.4);
    r += h * calm;
  }
  let wobble = NaN;
  for (const b of BASINS) {
    const cos = x * b.x + y * b.y + z * b.z;
    if (cos < b.reach) continue;
    const t = Math.acos(Math.min(1, cos)) / b.radius;
    if (t >= 2.6) continue;
    // A little irregularity on the walls and the peak.
    if (wobble !== wobble) wobble = fbm(x * 9 + 1.3, y * 9, z * 9 - 2.1, 2) * 2;
    r += basinHeight(b, t, wobble);
  }
  return r;
}

export interface BodyMesh {
  positions: Float32Array;
  indices: Uint32Array;
}

/** An icosphere with `level` subdivisions (20 · 4^level triangles), relief applied. */
export function makeBody(level: number): BodyMesh {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts: number[] = [
    -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1,
  ];
  let faces: number[] = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2,
    6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
  ];
  for (let i = 0; i < verts.length; i += 3) {
    const l = Math.hypot(verts[i], verts[i + 1], verts[i + 2]);
    verts[i] /= l;
    verts[i + 1] /= l;
    verts[i + 2] /= l;
  }
  for (let s = 0; s < level; s++) {
    const mid = new Map<number, number>();
    const next: number[] = [];
    const midpoint = (a: number, b: number) => {
      const key = a < b ? a * 0x200000 + b : b * 0x200000 + a;
      let m = mid.get(key);
      if (m === undefined) {
        let x = verts[a * 3] + verts[b * 3], y = verts[a * 3 + 1] + verts[b * 3 + 1], z = verts[a * 3 + 2] + verts[b * 3 + 2];
        const l = Math.hypot(x, y, z);
        x /= l; y /= l; z /= l;
        m = verts.length / 3;
        verts.push(x, y, z);
        mid.set(key, m);
      }
      return m;
    };
    for (let f = 0; f < faces.length; f += 3) {
      const a = faces[f], b = faces[f + 1], c = faces[f + 2];
      const ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      next.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    faces = next;
  }
  const positions = new Float32Array(verts.length);
  for (let i = 0; i < verts.length; i += 3) {
    const x = verts[i], y = verts[i + 1], z = verts[i + 2];
    const r = bodyRadius(x, y, z);
    positions[i] = x * r;
    positions[i + 1] = y * r;
    positions[i + 2] = z * r;
  }
  verts = [];
  const indices = Uint32Array.from(faces);
  // Outward winding (positive signed volume), as the Boolean expects.
  let volume = 0;
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
    volume +=
      positions[a] * (positions[b + 1] * positions[c + 2] - positions[b + 2] * positions[c + 1]) -
      positions[a + 1] * (positions[b] * positions[c + 2] - positions[b + 2] * positions[c]) +
      positions[a + 2] * (positions[b] * positions[c + 1] - positions[b + 1] * positions[c]);
  }
  if (volume < 0) {
    for (let f = 0; f < indices.length; f += 3) {
      const tmp = indices[f + 1];
      indices[f + 1] = indices[f + 2];
      indices[f + 2] = tmp;
    }
  }
  return { positions, indices };
}
