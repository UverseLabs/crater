// Opens a file of every format in the converter and saves it in every format,
// in Chrome, and compares triangles, size and volume with what the file holds.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/check-formats.mjs [url] [file …]
//
// The url is a running `npm run dev` (the default). With files, it only opens
// those and prints what it finds. test-files/scene.* is one Blender scene: a
// box, a ball with a cone as its child, an L-shaped prism and its turned mirror image.
import { chromium } from 'playwright-core';
import { readFileSync, readdirSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const [base = 'http://127.0.0.1:5180', ...own] = process.argv.slice(2);
const scene = { triangles: 1074, volume: 75.243387, min: [-10.848775, -8, -0.671201], max: [11, 11.334167, 6] };
// A 2 × 3 × 4 box with a corner at zero, written by hand.
const box = { triangles: 12, volume: 24, min: [0, 0, 0], max: [2, 3, 4] };
const V = [[0, 0, 0], [2, 0, 0], [2, 3, 0], [0, 3, 0], [0, 0, 4], [2, 0, 4], [2, 3, 4], [0, 3, 4]];
const Q = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
const T = Q.flatMap(([a, b, c, d]) => [[a, b, c], [a, c, d]]);
const triangles3mf = (list) => `<triangles>${list.map((t) => `<triangle v3="${t[2]}" v2="${t[1]}" v1="${t[0]}"/>`).join('')}</triangles>`;
const vertices3mf = (k) => `<vertices>${V.map((v) => `<vertex x="${v[0] * k}" y="${v[1] * k}" z="${v[2] * k}" />`).join('')}</vertices>`;

/** One uncompressed ZIP; the reader does not check the sums. */
function zip(files) {
  const [parts, directory] = [[], []];
  let at = 0;
  for (const [name, text] of Object.entries(files)) {
    const [label, data] = [Buffer.from(name), Buffer.from(text)];
    const local = Buffer.alloc(30);
    const entry = Buffer.alloc(46);
    local.writeUInt32LE(0x04034b50, 0);
    entry.writeUInt32LE(0x02014b50, 0);
    for (const [head, o] of [[local, 18], [entry, 20]]) {
      head.writeUInt32LE(data.length, o);
      head.writeUInt32LE(data.length, o + 4);
      head.writeUInt16LE(label.length, o + 8);
    }
    entry.writeUInt32LE(at, 42);
    parts.push(local, label, data);
    directory.push(entry, label);
    at += 30 + label.length + data.length;
  }
  const list = Buffer.concat(directory);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(directory.length / 2, 8);
  end.writeUInt16LE(directory.length / 2, 10);
  end.writeUInt32LE(list.length, 12);
  end.writeUInt32LE(at, 16);
  return Buffer.concat([...parts, list, end]);
}
function threeDs() {
  const chunk = (id, ...data) => {
    const body = Buffer.concat(data);
    const head = Buffer.alloc(6);
    head.writeUInt16LE(id, 0);
    head.writeUInt32LE(body.length + 6, 2);
    return Buffer.concat([head, body]);
  };
  const u16 = (...n) => Buffer.from(Uint16Array.from(n).buffer);
  return chunk(0x4d4d, chunk(0x0002, Buffer.from([3, 0, 0, 0])), chunk(0x3d3d, chunk(0x4000, Buffer.from('Box\0'), chunk(0x4100, chunk(0x4110, u16(8), Buffer.from(Float32Array.from(V.flat()).buffer)), chunk(0x4120, u16(12, ...T.flatMap((t) => [...t, 0])))))));
}
// A slicer's project: the box in a second file, in inches, once as it is and once moved by one inch,
// with a modifier that must not come along.
const project = zip({
  '_rels/.rels': '<Relationships><Relationship Target="/3D/main.model" Id="r" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>',
  '3D/main.model': `<?xml version="1.0"?><model unit="inch" xmlns:p="x"><resources><object id="3" type="model"><components><component p:path="/3D/Objects/a.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/><component p:path="/3D/Objects/a.model" objectid="2"/></components></object></resources><build><item objectid="3"/><item objectid="3" transform="0 1 0 -1 0 0 0 0 1 1 0 0"/></build></model>`,
  '3D/Objects/a.model': `<model unit="inch"><resources>${[1, 2].map((id) => `<object id="${id}" type="model"><mesh>${vertices3mf(id)}${triangles3mf(T)}</mesh></object>`).join('')}</resources><build/></model>`,
  'Metadata/model_settings.config': '<config><object id="3"><metadata key="name" value="Knob &amp; plate"/><part id="1" subtype="normal_part"><metadata key="name" value="Knob"/></part><part id="2" subtype="modifier_part"><metadata key="name" value="Denser"/></part></object></config>',
});
const xyz = (list) => list.map((v) => v.join(' ')).join(' ');
const made = {
  'box.off': [`OFF\n# a comment\n8 6 0\n${V.map((v) => v.join(' ')).join('\n')}\n${Q.map((q) => `4 ${q.join(' ')}`).join('\n')}\n`, box],
  'box.amf': [`<?xml version="1.0"?><amf unit="inch"><object id="0"><mesh><vertices>${V.map((v) => `<vertex><coordinates><x>${v[0]}</x><y>${v[1]}</y><z>${v[2]}</z></coordinates></vertex>`).join('')}</vertices><volume>${T.map((t) => `<triangle><v1>${t[0]}</v1><v2>${t[1]}</v2><v3>${t[2]}</v3></triangle>`).join('')}</volume></mesh></object></amf>`, { triangles: 12, volume: 24 * 25.4 ** 3, min: [0, 0, 0], max: [50.8, 76.2, 101.6] }],
  'box.3ds': [threeDs(), box],
  'box.wrl': [`#VRML V2.0 utf8\nShape { geometry IndexedFaceSet { coord Coordinate { point [ ${V.map((v) => `${v[0]} ${v[2]} ${-v[1]}`).join(', ')} ] } coordIndex [ ${Q.map((q) => `${q.join(' ')} -1`).join(' ')} ] } }\n`, box],
  'box.dae': [
    `<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1"><asset><unit name="centimeter" meter="0.01"/><up_axis>Z_UP</up_axis></asset><library_geometries><geometry id="g" name="Box"><mesh><source id="p"><float_array id="a" count="24">${xyz(V)}</float_array><technique_common><accessor source="#a" count="8" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source><vertices id="v"><input semantic="POSITION" source="#p"/></vertices><triangles count="12"><input semantic="VERTEX" source="#v" offset="0"/><p>${xyz(T)}</p></triangles></mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="s"><node id="n" name="Box"><matrix>100 0 0 0 0 100 0 0 0 0 100 0 0 0 0 1</matrix><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>`,
    box,
  ],
  'project.3mf': [project, { triangles: 24, volume: 48 * 25.4 ** 3, min: [-50.8, 0, 0], max: [50.8, 76.2, 101.6] }],
};

const page = await (await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] })).newPage();
const errors = [];
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
await page.goto(`${base}/tools/convert-3d-files/`);
await page.waitForSelector('.tool[data-state="ready"]');

/** Reads files with the page's own code; `to` saves and opens the result once more. */
const read = (files, to) =>
  page.evaluate(
    async ([files, to]) => {
      const tools = await import('/src/tools/files.ts');
      const list = await Promise.all(files.map(async ([name, data]) => new File([await (await fetch(`data:application/octet-stream;base64,${data}`)).arrayBuffer()], name)));
      const start = performance.now();
      let opened = await tools.readFile(tools.modelsIn(list)[0], list);
      const { note } = opened;
      if (to) opened = await tools.readFile(new File([await tools.writeFile(opened.objects, to)], `again.${to}`));
      const out = { triangles: 0, volume: 0, min: [1e9, 1e9, 1e9], max: [-1e9, -1e9, -1e9], names: opened.objects.map((o) => o.name), note, ms: performance.now() - start };
      for (const { mesh: { positions: p, indices: t } } of opened.objects) {
        out.triangles += t.length / 3;
        for (let i = 0; i < t.length; i += 3) {
          const [a, b, c] = [t[i] * 3, t[i + 1] * 3, t[i + 2] * 3];
          out.volume += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6;
        }
        for (let i = 0; i < p.length; i++) {
          out.min[i % 3] = Math.min(out.min[i % 3], p[i]);
          out.max[i % 3] = Math.max(out.max[i % 3], p[i]);
        }
      }
      return out;
    },
    [files.map(([name, data]) => [name, Buffer.from(data).toString('base64')]), to],
  ).catch((e) => ({ error: e.message.split('\n')[0] }));

let failed = 0;
const near = (a, b, size) => Math.abs(a - b) <= size * 2e-5;
function report(label, got, want) {
  const size = want && Math.max(...want.max.map((v, k) => v - want.min[k]));
  const good = !got.error && (!want || (got.triangles === want.triangles && near(got.volume, want.volume, want.volume * 5) && [0, 1, 2].every((k) => near(got.min[k], want.min[k], size) && near(got.max[k], want.max[k], size))));
  if (!good) failed++;
  const show = (list) => list.map((v) => Number(v.toFixed(3))).join(' ');
  console.log(`${good ? 'ok  ' : 'FAIL'} ${label.padEnd(24)} ${got.error ?? `${Math.round(got.ms)} ms, ${got.names.length} objects, ${got.triangles} triangles, volume ${Number(got.volume.toPrecision(7))}, ${show(got.min)} to ${show(got.max)}${got.note ? `, “${got.note}”` : ''}`}`);
  return good;
}

if (own.length) for (const file of own) report(basename(file), await read([[basename(file), readFileSync(file)]]));
else {
  const dir = join(site, 'test-files');
  const file = (name) => [name, readFileSync(join(dir, name))];
  for (const name of readdirSync(dir).filter((n) => /^scene/.test(n) && !n.endsWith('.bin'))) {
    const got = await read(name.endsWith('.gltf') ? [file('scene.bin'), file(name)] : [file(name)]);
    report(name, got, scene);
    if (!got.error && !['Box', 'Ball', 'Cone', 'Lshape', 'Mirrored'].every((n) => got.names.some((g) => g.startsWith(n)))) (failed++, console.log(`     names: ${got.names}`));
  }
  report('gltf in a zip', await read([['download.zip', zip({ 'model/scene.gltf': file('scene.gltf')[1], 'model/scene.bin': file('scene.bin')[1], '__MACOSX/x.stl': '' })]]), scene);
  for (const [name, [data, want]] of Object.entries(made)) report(name, await read([[name, data]]), want);
  const names = (await read([['project.3mf', project]])).names;
  if (names?.join() !== 'Knob & plate,Knob & plate' && names?.join() !== 'Knob,Knob') (failed++, console.log(`FAIL names in project.3mf: ${names}`));
  for (const to of ['stl', '3mf', 'obj', 'ply', 'glb', 'gltf']) report(`scene → ${to}`, await read([file('scene.glb')], to), scene);
  for (const [name, data, says] of [['part.step', 'ISO-10303-21;', 'STEP'], ['alone.gltf', file('scene.gltf')[1], 'second file'], ['broken.blend', 'BLENDER-v306xxxx', 'format'], ['broken.3mf', 'PK', '']]) {
    const { error } = await read([[name, data]]);
    const good = error?.includes(says);
    if (!good) failed++;
    console.log(`${good ? 'ok  ' : 'FAIL'} ${name.padEnd(24)} refused: ${error}`);
  }
}
for (const e of errors) console.log(`console: ${e.slice(0, 200)}`);
await page.context().browser().close();
if (failed) process.exitCode = 1;
