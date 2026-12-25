# Updating the site when Crater changes

The site must match the library. Every number, the feature list, the
comparison rows and the recommendations come from the repository's own
benchmark documents; nothing measured is typed into a page or component.

```
benchmarks/reports/**, Cargo.toml, crates/…/src  ──►  data/manifest.mjs (words + locators)
                                                     │
                              scripts/build-data.mjs ▼
                                             src/data/crater.json
                                                     │
                 ┌───────────────────────────────────┼─────────────────────────┐
         HTML {{ ms:… }} tokens            src/data/bench.ts            docs page
         (scripts/lib/html-data.mjs)       comparison, small-mesh      lane tables,
                                           and lane tables             recommendations
```

## Routine refresh (after each base merge)

Run these from the `dev` branch.

1. **Merge the base.**

   ```sh
   git fetch origin
   git merge origin/facenormals-group-tmp
   ```

   If the newest work is on the local branch and not yet pushed, merge
   `facenormals-group-tmp` instead.
2. **Regenerate the data.**

   ```sh
   cd site
   npm run data
   ```

   It prints the feature count, the number of sources, the measurement date
   range and the base commit.
   - If it fails, a benchmark document changed shape. The error names the
     feature, the file and the locator.
   - Run `npm run data:probe -- benchmarks/reports/THAT_FILE.md` to list the tables
     the script sees: headings, columns and first cells.
   - Fix the locator in `data/manifest.mjs`. Do not type the number anywhere.
3. **Review the diff of `src/data/crater.json`.**
   - Moved numbers update the pages by themselves.
   - Check the derived fields:
     - the home comparison lists every operation with a measured Giant comparison, including losses.
     - `smallRival.leads` decides whether it appears in the small-mesh table;
     - `gpuFromSize` drives the docs' recommended mode.

   If a feature changed category, read the copy around it.
   - `scoreboard` feeds the hero subline, the comparison lead, the scoreboard
     line and the sharing text: how many operations lead at Giant, the median,
     smallest and largest lead, and the Boolean's lead. If the Boolean stops
     leading or the median falls to 1, `npm run data` fails and names the copy
     to rewrite.
   - If a figure of the sharing card moved, `npm run data` says so: run
     `npm run cover` (see "Sharing card and SEO").
4. **Check visually.** Run `npm run dev` (127.0.0.1:5180) and look at:
   - the home hero figure and subline;
   - the scoreboard line;
   - "Fast at every size";
   - the comparison table;
   - each affected docs page.
5. **Build.** `npm run build` refuses to run when `crater.json` is stale
   (`data:check`), so a site cannot ship with old numbers. Run
   `npm run check:samples` too: an API change in the merge can break a code
   sample (see "Code samples").
6. **Commit and push.**
   - Commit `src/data/crater.json` together with any manifest or copy change. Say in the message which benchmark documents moved.
   - Push to `dev`; merging `dev` into `main` deploys the site.

### Measurement provenance and partial outputs

Source measurement dates come from the dated headings enclosing the exact
table row or prose match selected by a locator. A new heading documenting a
rejected experiment does not redate older selected measurements. The generated
source records retain all selected `measurementDates`; `measured` is their
latest date, not the file's latest documentation date. Undated source evidence
stays `null`. Git commit dates are recorded separately and are never used as
measurement dates. A fact quoted in a note from a newer section of a document
whose table rows are older carries `dated: false`, so it does not move the
date printed under that table (the ICP preparation time).

For a paired measurement, `pairedCases` selects a single row for both
GPU destinations. Start one clock before the solve. Read it at completion
and again after downloading the same result. Exclude preparation timings
and hidden CPU dispatch. Leave both cells unavailable if the full GPU
algorithm cannot run at that size.

Competitor timings whose output contracts are explicitly ineligible belong
in the benchmark document, not in ratio-bearing site cells. The generator
rejects a competitor locator marked `comparisonEligible: false`.

## Adding a feature (a new GPU path landed)

1. Find its screen document, usually `benchmarks/reports/GPU_<NAME>_SCREEN.md`, and
   probe it:

   ```sh
   npm run data:probe -- benchmarks/reports/GPU_<NAME>_SCREEN.md
   ```

2. Add an entry to `features` in `data/manifest.mjs`. Give it:
   - an id and name;
   - a workload line;
   - a caption;
   - a locator for each of the three lanes (`cpu`, `emit`, `resident`), or
     `'n/a'` for a mode the operation lacks. A lane may list several locators;
     the first whose `sizes` includes the size applies, so a newer table that
     covers only some sizes (e.g. adjacency's reused-output decode from Huge up)
     takes those sizes and the older table keeps the rest. Say so in the note.
     Competitors take the same `sizes` lists, and a lane or competitor may
     read a same-hold reference printed in prose with a `text` locator;
   - prefer quiet-host cells (the 5x scorecard's section 4) over loaded holds
     of the same code;
   - a status for each of the three competitors (Trueform, MeshLib, Manifold):
     a locator, `'not measured'` or `'n/a'`. See "Competitors" below; the
     build refuses a feature that leaves one out;
   - `gpuBitExact: true` only if a test compares its GPU lanes
     with the CPU bit for bit, otherwise `false`. The build refuses a missing flag. It
     decides "Same answer, any mode" in the comparison table, the docs page
     and the home page counts.

   Prefer the newest three-lane table (dated 2026-11-07 or later).
3. Run `npm run data`.
4. If the feature should have a docs page, add its prose and API sketch in
   `src/docs/content.ts`. Use only API names that exist in
   `crates/crater/src`. The page's tables and "Recommended mode" come
   from the data.
5. If it should have a render, add a bake in
   `crates/crater/examples/crater_site_assets.rs`, then run
   `npm run bake` and `npm run pack-meshes`. Add a plate kind in
   `src/lib/plate.ts`.
6. If it should run live in the docs, it needs a wasm export. See "Live
   previews" below.

## Sharing card and SEO

- **Card.** `public/og.jpg` (1200 × 630) is the Open Graph and Twitter image
  of every page. `npm run cover` renders it: it starts a dev server, opens
  the composition page `scripts/cover/index.html` (the site's fonts and logo,
  the home hero's moon from `src/cover.ts`, carved by Crater in headless
  Chromium, and the proof lines) and writes the image plus `data/cover.json`.
  It needs the wasm package (`public/live/pkg/`).
- **Its figures.** The proof lines are templates in `cover` of
  `data/manifest.mjs`, filled into `cover.lines` of crater.json. They are
  baked into the image, so `npm run build` (`data:check`) compares them with
  `data/cover.json` and refuses a card that shows old figures. After
  `npm run data` moved one: `npm run cover`, then commit `public/og.jpg`
  with `data/cover.json`.
- **Origin.** `project.site` in `data/manifest.mjs` is the public origin.
  Canonical links, `og:url`, the image URLs and the JSON-LD block on the home
  page use it through `{{ text:project.site }}`; `public/robots.txt` names it
  literally, and `data:check` fails if it does not. `sitemap.xml` is
  generated from it (see "Reading without JavaScript").
- **Per page.** Each HTML page carries its own title, description, canonical
  link, Open Graph and Twitter tags. Figures in them are tokens, like in the
  body. A new top-level page needs the same block and an entry in
  `sitemapXml()` (`src/prerender.ts`).

## Reading without JavaScript

Assistants, link previewers and many crawlers do not run scripts, so the
served HTML holds what the page scripts render. `scripts/lib/prerender.mjs`
(a Vite plugin, in dev and in the build) calls the same functions the page
scripts call, through `src/prerender.ts`, on the same crater.json.

- **What it fills.** On every page the logos and the hardware line; on the
  home page the comparison table, its notes and the small-mesh table; on
  `/docs/` the contents and every docs page as a `[data-doc-page]` section.
- **Render functions have no DOM.** `src/lib/tables.ts` (`compareTableHtml`,
  `compareNotesHtml`, `smallTableHtml`, `renderLaneTable`) and
  `src/docs/render.ts` (`articleHtml`, `navHtml`) return strings. The page
  scripts write them or, where the served HTML already holds them, only
  attach behaviour. Keep it that way: a render function that touches
  `document` breaks the build, and markup written only in a page script is
  invisible without scripts.
- **Docs URLs.** The build writes `/docs/<id>/index.html` for each docs
  page: that page alone, with its own title, description and canonical URL,
  and `<base href="../">`, so every relative URL and `#id` link resolves
  against `/docs/`. `/docs/#<id>` still works and is where the running page
  routes: a contents link on `/docs/<id>/` opens `/docs/#<other>`. A page
  added to `src/docs/content.ts` gets its URL, its sitemap entry and its
  llms entries with no further step.
- **Taking over.** A boot script in the head of the docs page (written by
  the plugin at `<!--docs:boot-->`) shows one section before first paint:
  the hash, else the page of this URL, else the overview. The page script
  then replaces the sections with that page's markup, which is the same, so
  nothing moves. A second script after the contents
  (`<!--docs:nav-script-->`) marks the current page and folds the contents
  on narrow screens. Without scripts every section shows, one after another.
- **Text files.** The build writes `/llms.txt` (what Crater is, the key
  generated figures, the pages), `/llms-full.txt` (the comparison and every
  docs page as Markdown, from `pageMarkdown`) and `/sitemap.xml`.
  `public/robots.txt` allows every agent and names the common assistants.
- **Fonts.** The pages preload the text face, because prerendered text paints
  before the stylesheet asks for it.
- **Check.** `npm run build`, then `npm run preview` and fetch without
  scripts: `curl -s http://127.0.0.1:5182/docs/ | grep -c 'data-doc-page='`
  is the number of docs pages plus one (the boot script names the
  attribute).

## Competitors, compact tables and the scoreboard

- **Three competitors, always.** Every operation is compared with Trueform,
  MeshLib and Manifold; no other library is added. A feature's
  `competitors` gives each a locator or a status, and `competitorStatus`
  in `data/manifest.mjs` fills what a feature leaves out (Manifold, mostly).
- **Two different statuses.** `'n/a'`: the library has no such operation.
  It is final and it is printed, so it needs a basis in a comment: a
  repository document that says so, or a public API that plainly has nothing
  comparable. `'not measured'`: it offers something comparable, or nothing
  establishes that it does not. Those are open gaps: when a coverage round
  measures one on the current fixtures, replace the status with the locator
  and run `npm run data`; the tables and the scoreboard follow.
- **One figure per row.** The site shows Crater's modes against the fastest
  of the three measured at that size, named next to its number, and the
  lead against it. `build-data` picks it (`rival` of each row), per row
  and per size, so a table can name Trueform at one size and MeshLib at
  another. The other figures stay in crater.json, in `llms-full.txt` and in
  the benchmark documents the source line names. Where none of the three
  has the operation, the row says so.
- **One hold per comparison.** Where a document measures a competitor and
  Crater's lanes interleaved in the same hold, the feature takes all of
  them from that table (`w14r(...)` in the manifest reads the 2026-11-15
  MeshLib 3.2.0.29 run). A competitor time from a loaded host is never set
  against Crater lanes from a quieter run. A competitor that was not in
  that hold keeps its own run, and the feature's note says which run each
  one comes from.
- **The newest version, unless a faster figure exists.** MeshLib is shown
  as 3.2.0.29 wherever that run covers the operation. Where the same hold
  holds a faster MeshLib figure (the edge-graph geodesic: the C++ build,
  which pays no Rust-binding cost), the faster one is shown and the note
  quotes the other, so a lead is never larger than the data supports.
- **Current fixtures only.** A lead counts against competitors measured on
  the current fixtures. Earlier small-case campaigns
  (`FEATURE_COMPETITOR_MATRIX.md`) never fill a four-size table.
- **Say what was measured.** Most rows are measured against one of the
  three, so the copy says "ahead of the fastest measured competitor", never
  "ahead of Trueform, MeshLib and Manifold". The notes name the competitors
  and report how many operations lack comparable measurements.
- **Scoreboard.** `scoreboard` in crater.json: `ahead` of `measured`
  (operations a competitor offers and that were measured at Giant),
  `onlyCrater` (none of the three has it), `awaiting` (offered, not
  measured yet) and `operations` (all). The hero, the comparison lead, the
  scoreboard line and `llms.txt` print these. For the largest input, use
  the fastest eligible CPU or GPU → CPU result. Exclude GPU-only timings.
  Use the default Surface fitting workload for mesh simplification.
  Divide the best measured competitor time by the chosen Crater time.
  Bold the winning time, including a competitor win. Count only wins
  toward the median lead.
- **GPU destinations.** The measured host result must come from the same
  algorithm as the device result. Use `paired` for new joint measurements.
  `gpuFromSize` is the first size from which GPU → CPU beats CPU at that
  size and all larger sizes. A missing timing cannot establish a crossover.
- **A lead under a condition.** A feature's `condition` (a plural noun
  phrase, e.g. "repeated slices of a prepared mesh") marks a lead that
  holds only for repeated calls on prepared input; the docs lead line and
  `llms-full.txt` carry it.
- **Variants.** `variantOf` keeps related workloads under one operation.
  The Simplification method selector switches the preview, recommendations,
  code and measurements together. Greedy supports all three modes. Surface
  fitting returns a host mesh and has no GPU-only timing.
- **Recommendations.** Use `levelAt` only where the source establishes a tie.
  Use `cpuPreferredAt` if a faster GPU → CPU median lacks enough samples
  to support a recommendation.
- **Leads from unrounded medians.** A lead is never computed from cells
  rounded to one or two digits (0.022 / 0.003 is 7.3×; measured, 6.75×).
  A feature's `exact` names the unrounded medians behind its cells: paths
  into a run's `results.json` (mesh copy, concatenation, subset), or the
  source's printed competitor ratios (`ratios`, the normals). The tables
  print the document's cells; every lead, the scoreboard and the Small
  table's test use `exact`, and `npm run data` fails when an unrounded
  value does not round to its printed cell.
- **CPU case studies.** `caseTables` in the manifest: one compact, dated
  table for a page whose operation has no GPU path (`id` is the docs page
  id): named cases, Crater's CPU median, the fastest competitor and the
  lead. They are separate from the four-size tables and outside the
  scoreboard.
- **Pages without a live preview.** A feature may say `animation: null`:
  its docs page shows the baked plate and says there is no live preview
  yet. None does today; if one is added without its module, the coverage
  table below lists it, and LIVE_PREVIEW_TODO.md says what a preview needs
  from the wasm package. Do not point a page at another operation's
  animation.
- **Low visual noise.** Monochrome, premium and simple is the brief. A
  section is one heading, a lead of one or two short sentences, then its
  content; explanations and qualifiers go into the "Notes and sources"
  disclosure or the docs. A table has one row of short labels, numeric
  columns as wide as their content, and one number per cell first: its rate
  and light distance sit small beneath it (`num-sub`). "Same answer, any
  mode" is the ≡ mark after the name, explained once in the key line. The
  scoreboard is one line of at most three figures.
- **Phones.** The docs size tables stack below 640 px (`lane-table--stack`,
  each cell labelled by `data-label`), like the home comparison below 760 px.

## Renders

The meshes in `public/meshes/*.cmesh` are Crater's own output.

- Rebuild them when a feature that a render shows changes behaviour:

  ```sh
  # from the repository root
  cargo run -p crater-mesh --no-default-features --profile correctness \
    --example crater_site_assets -- site/.assets-raw            # all, or: hero,plates
  cd site && npm run pack-meshes
  ```

- The bake prints a topology line per Boolean body. The hero must report
  `boundary 0`.
- `pack-meshes` also writes `src/data/renders.json`, the facts quoted in
  captions: crater count, triangle counts and grid sizes.

## The lead Boolean (home page, "Choose where the answer lives")

The three-mode section leads with the robust surface Boolean. Until its
numbers are released, `lead.measurement` in `data/manifest.mjs` is `null`;
crater.json carries `lead.placeholder: true` and each mode shows
"measuring…" with no number and no light distance. To publish the numbers,
fill `measurement` as the comment there describes (document locators, or
values plus the document they come from), then run `npm run data`. Nothing
else changes: the HTML switches on `<!-- if:lead.placeholder -->`. Never use
Field/SDF Boolean numbers (the README's 5–47× figures) here.

## Live previews

Live plates recompute an operation every frame on the visitor's device. The
wasm package loads only when a live plate scrolls into view.

- **Build the package:**

  ```sh
  CARGO_TARGET_DIR=… CARGO_BUILD_JOBS=2 npm run wasm
  ```

  This writes a single-thread build to `public/live/pkg/` (gitignored, about
  5.4 MB, 2 MB gzipped) as `crater_wasm.js` and `crater_wasm_bg.wasm`: the `wasm` script
  and `scripts/cloudflare-build.sh` both pass `--out-name crater_wasm`, and
  the workers, `scripts/cloudflare-deploy.mjs` and the QA scripts load those
  names. Rebuild it whenever `crates/crater-wasm` changes. Without the
  package, every plate stays baked.
- **Worker.** `src/live/crater.worker.ts` hosts the wasm and serialises
  requests; Crater's time is measured inside the worker. `client.ts` is the
  page side; `protocol.ts` lists the requests.
- **Controller.** `src/live/controller.ts` (`LivePlate`) autoplays in view,
  pauses off screen and on hidden tabs, steers with the pointer, shows the
  readout (ms · mode · light distance · your device) and the mode switch,
  degrades (coarser mesh or fewer samples, then every 2nd and 3rd frame; the
  replay is the last resort and live resumes by itself), gives reduced
  motion a still frame and a Play button, and starts phones on the baked
  plate with "Run live". Visible plates and the hero share one frame budget.
- **Home cards** (`hoverToPlay`) rest on a still first frame and compute
  nothing; hovering (or a tap on touch) eases playback in over 0.8 s,
  leaving eases it out and holds. Docs previews and the hero are unchanged.
- **GPU modes** need WebGPU; without it only the CPU mode is offered. The
  Boolean has a CPU lane without WebGPU: the wasm `SiteBoolean` through the
  worker's `boolean-cpu` function (`src/live/boolean-cpu.ts`), drawn by the
  plate's own renderer.
- **GPU → CPU through `gpu`.** Fidelity, plane splitting, Euclidean
  neighbourhoods and harmonic deformation open in the CPU mode and offer
  GPU → CPU beside it: the worker's `gpu` request (`gpuCall` in
  `crater.worker.ts`) calls the library's GPU form and returns the layout
  of the CPU entry point, so the driver draws either. A mode is offered
  only where the GPU does the work at preview size. Deformation says in
  its readout when a system is under the library's 2,048 free vertices,
  which the GPU call solves on the CPU. LIVE_PREVIEW_TODO.md lists the GPU
  modes that are not offered, and why.

### Preview models

Most live previews draw a real model (Poly Haven, CC0), one per feature,
listed in `data/models.json` and stored as `public/models/<feature>.bin`
(quantised, meshopt-coded; loaded only when that preview opens). The
registry asks `liveModel(feature, fallback)` (`src/models/`), so a feature
without an entry keeps its procedural model. The docs page "Model credits"
(`src/docs/credits.ts`) lists every entry.

- **Add or replace a feature's model** (no code change):

  ```sh
  node scripts/convert-model.mjs <model.gltf|.glb|.obj|.zip> <feature> \
    --polyhaven <id> --reason "why it suits the operation"
  # other sources: --source --id --name --author --url --license
  ```

  It merges every mesh of the default scene into one indexed triangle mesh,
  welds exactly equal positions only, normalises to the plates' model space,
  refuses meshes over `--max-tris` (60,000; no decimation) and records the
  measured facts (closed, components, holes, genus) in `models.json`. Use
  `--dry` to see the facts first, `--rotate y:-45` to choose the first view
  (the plate's camera looks along -z), `--include`/`--exclude` to pick a LOD.
- **Too dense to recompute live?** Make a lower level with Crater itself:
  `--obj full.obj`, then `node scripts/model-lod.mjs full.obj 10000 level.obj
  --time`, then convert `level.obj` with `--derived` and
  `--source-triangles`.
- **Optional texture** (only previews that never change the mesh): add
  `--texture <diffuse.jpg>` (Poly Haven: the glTF's `textures/<id>_diff_1k.jpg`).
  It writes `<feature>.webp` (best WebP quality within `--texture-kb`, 150)
  and `<feature>.uv.bin`, the model's UVs as a separate UV-split mesh (the
  exact weld merges UV seams, so the geometry asset stays unchanged), and adds
  `texture` to the entry. Re-encoding needs `npm i --no-save sharp`.
  Re-converting without `--texture` drops the entry's texture. Pages call
  `loadModelTexture(feature)` and `texturedArrays(mesh, tex)` only when the
  visitor turns textures on.
- **`pending`** in an entry marks an asset whose driver does not load it
  yet (subdivision, midpoint, repair); wire the driver, then delete it.

### Coverage: every feature animates

Every feature in crater.json, and the lead Boolean, maps to a live module in
`src/live/`. `npm run data` fails when a manifest feature has no
`animation` entry, names a module that is not in `src/live/registry.ts`, or
whose file is missing; it rewrites this table from the manifest. Continuous
operations recompute every frame; one-shot transforms run once per
before → after loop with a new input each loop (on hover the loop stops,
pointer x scrubs before / after, a click perturbs the input and runs again).
"Replay" (the baked plate, labelled, with no timing) appears only where the
browser cannot compute: no wasm package, a phone before "Run live" (docs
previews), or a device still over budget after degrading.

<!-- coverage:start -->
| Feature | crater.json | Module | Mode | Animation |
|---|---|---|---|---|
| Mesh Boolean | `boolean` | `src/live/boolean.ts` | live, every frame | A sphere tool moves through the body; union, difference and intersection recomputed every frame (WebGPU, or the CPU lane drawn by the plate without it) |
| Mesh cleanup | `cleanup` | `src/live/cleanup.ts` | live, before → after loop | Before → after: a fresh soup with duplicate faces, pulled apart; Crater welds it and the faces settle together |
| Segmentation | `segmentation` | `src/live/segmentation.ts` | live, every frame | The dihedral limit sweeps; the part is re-segmented every frame, one plaster tone per region |
| Edge-graph geodesic distance | `geodesic` | `src/live/geodesic.ts` | live, every frame | One source walks over the body; the edge-graph field and its isolines are recomputed every frame |
| Distance field | `distance` | `src/live/distance.ts` | live, every frame | A field plane sweeps through the part; the distance grid is recomputed every frame |
| Orientation | `orientation` | `src/live/orientation.ts` | live, before → after loop | Before → after: new patches of faces flipped (hatched); Crater orients the mesh and they settle back |
| Plane slice | `slice` | `src/live/slice.ts` | live, every frame | A plane sweeps and tilts; the contour is recomputed every frame |
| Minkowski sum | `minkowski` | `src/live/minkowski.ts` | live, every frame | Ball points stream in while the tetrahedron turns; the hull of all pairwise sums is recomputed every frame |
| Level sets | `levelset` | `src/live/levelset.ts` | live, every frame | The gyroid shell breathes; the isosurface is extracted from the sampled field every frame |
| Crease edges | `crease` | `src/live/crease.ts` | live, every frame | A turned knob with chamfers and fillets of mixed sizes; the crease angle sweeps from 10° to 74° and the crease edges are recomputed every frame, in ink |
| Adjacency | `adjacency` | `src/live/adjacency.ts` | live, every frame | A bite moves over the part; the incidence is rebuilt every frame and the boundary edges drawn in ink |
| Connected components | `components` | `src/live/components.ts` | live, every frame | Two slabs cut through the part; the components are relabelled every frame, one tone each |
| Surface sampling | `sampling` | `src/live/sampling.ts` | live, every frame | A new seed every frame and a breathing count; area-weighted samples as ink points |
| Rigid registration (ICP) | `icp` | `src/live/icp.ts` | live, every frame | A misplaced scan registers onto the part; every frame reruns ICP with one more iteration allowed |
| Point-to-plane registration | `icpplane` | `src/live/icpplane.ts` | live, every frame | A misplaced scan registers onto the bell by its tangent planes; every frame reruns point-to-plane ICP with one more iteration allowed |
| Collision pairs | `collision` | `src/live/collision.ts` | live, every frame | A second solid passes through the part; every colliding pair is recomputed every frame, faces hatched |
| Offset check | `offset` | `src/live/offset.ts` | live, before → after loop | Before → after: a new offset distance each loop; the surface glides out or in and the exact embedding check reports its verdict |
| Closest point | `closest` | `src/live/closest.ts` | live, every frame | A ring of query points orbits the part; every frame Crater finds each closest surface point, drawn as an ink tie |
| First-hit rays | `rays` | `src/live/rays.ts` | live, every frame | A scanner orbits the part and casts a block of rays every frame; the first hits are drawn as fading ink points |
| Signed distance | `signed` | `src/live/signed.ts` | live, every frame | A sheet of points sweeps through the part; every frame Crater signs each point inside or outside and measures its distance |
| Moving-mesh queries | `refit` | `src/live/refit.ts` | live, every frame | The part ripples; every frame Crater refits its search tree to the new positions and casts the rays again |
| k nearest neighbours | `knn` | `src/live/knn.ts` | live, every frame | A ring of probes drifts through a cloud of surface samples; every frame each probe is tied to its k nearest samples |
| Point normals | `normals` | `src/live/normals.ts` | live, every frame | A rippling cloud of surface samples; every frame Crater re-indexes it and fits a PCA normal to every sample, drawn as ink strokes |
| Face normals | `facenormals` | `src/live/facenormals.ts` | live, before → after loop | Line segments at triangle centres show the face normals |
| Vertex normals | `vertexnormals` | `src/live/vertexnormals.ts` | live, before → after loop | The model shows area, uniform and angle-weighted vertex normals |
| Loop subdivision | `subdivision` | `src/live/subdivision.ts` | live, every frame | A low-poly wet-floor sign twists as a coarse cage; every frame Crater Loop-subdivides it again, stepping through levels 0 → 1 → 2 → 3 |
| Midpoint subdivision | `midpoint` | `src/live/midpoint.ts` | live, every frame | A low-poly cement bag twists as a coarse cage; every frame Crater splits every triangle in four again, stepping through levels 0 → 1 → 2 → 3 |
| Mesh copy and concatenation | `meshops` | `src/live/meshops.ts` | live, every frame | Crater concatenates transformed copies of a hex nut into one turning ring every frame, growing from one to twelve copies and back |
| Mesh smoothing | `smoothing` | `src/live/smoothing.ts` | live, every frame | A roughened vase; every frame Crater smooths it again from the noisy source, sweeping 0 → 40 passes and back |
| Curvature | `curvature` | `src/live/curvature.ts` | live, every frame | A torus knot breathes under a travelling wave; every frame Crater measures the signed mean curvature of every vertex again, drawn as isolines |
| Angle defects | `angledefects` | `src/live/angledefects.ts` | live, every frame | A faceted dome is pressed and twisted; every frame Crater measures 2π minus the angle sum at every vertex again, drawn as ink needles that always add up to 4π |
| Area and volume | `measure` | `src/live/measure.ts` | live, every frame | A turned part swells and pinches; every frame Crater measures its surface area and signed volume again, with two ink rings tracing the sphere of the same volume |
| Mesh repair | `repair` | `src/live/repair.ts` | live, before → after loop | A horse-head scan arrives open at the neck, with doubled faces and a shard through it; Crater diagnoses it, then repairs it: the hole filled, duplicates removed, contacts reported |
| Voxel downsampling | `voxels` | `src/live/voxels.ts` | live, every frame | A pawn sampled as a dense cloud; every frame Crater voxel-downsamples it again while the voxel size sweeps, the centroids drawn in ink |
| Exact duplicate consolidation | `duplicates` | `src/live/duplicates.ts` | live, every frame | Three overlapping scan patches turn around a bell; every frame Crater merges the samples that arrive twice, drawn large |
| Outlier removal | `outliers` | `src/live/outliers.ts` | live, every frame | Stray samples drift around a rock’s cloud; every frame Crater scores every sample by its 8 nearest neighbours and flags the outliers, drawn large and faint |
| Convex hull | `hull` | `src/live/hull.ts` | live, every frame | A coil spring squeezes, bends and twists; every frame Crater builds the exact convex hull of all its vertices again, drawn as an ink cage |
| Mesh simplification | `simplify` | `src/live/simplify.ts` | live, every frame | A dense knot is simplified again every frame while the target triangle count sweeps down and back |
| Sampled surface fidelity | `fidelity` | `src/live/fidelity.ts` | live, every frame | A copy of a sweet-potato scan ripples; every frame Crater measures how far it is from the original: Chamfer mean and RMS and the Hausdorff bounds, drawn as a ruler to scale |
| Plane splitting | `split` | `src/live/split.ts` | live, every frame | A plane sweeps and tilts through a rubber duck; every frame Crater splits it into the two sides, drawn apart with the cut contour in ink, capped on request |
| Similarity registration | `similarity` | `src/live/similarity.ts` | live, every frame | A scan starts out of place and at the wrong size; every frame reruns similarity ICP with one more iteration allowed, and the points walk onto a ceramic pot and scale to fit |
| Harmonic deformation | `deformation` | `src/live/deformation.ts` | live, every frame | The bottom of a rubber duck is pinned and its top is a handle that moves; every frame Crater solves the harmonic displacement of every other vertex again |
| Radius outliers | `radius` | `src/live/radius.ts` | live, every frame | Stray samples drift around a rock’s cloud; every frame Crater counts each sample’s neighbours within the radius and flags the sparse ones, drawn large and faint |
| Euclidean vertex neighbourhoods | `neighbourhoods` | `src/live/neighbourhoods.ts` | live, every frame | The radius sweeps over a torus knot; every frame Crater returns every vertex’s neighbours within it, and walking probes show their rows as ink ties inside the ball |
| Oriented bounds | `obb` | `src/live/obb.ts` | live, every frame | A drill tumbles; every frame Crater bounds its vertices again, by the world axes, the principal axes or every hull facet frame, drawn as an ink cage |
<!-- coverage:end -->

Pages and plates without a benchmark row use the same modules: Overview
(`remesh`), Choosing a mode (`segmentation`), Exactness (`boolean`), Ray
queries (`rays`), and the home tiles (`data-live` on each `figure.tile`).
The following docs pages have CPU case studies and their own live modules, on
the CPU (the library has no GPU form of them):

| Page | Module | Animation |
|---|---|---|
| Construction | `src/live/construction.ts` | Crater builds a cylinder, cone, capsule, torus, tube, extrusion and revolution again every frame while the proportion and the segment count sweep |
| Interchange | `src/live/interchange.ts` | A round trip every frame: a rippling croissant is exported to the chosen format’s bytes and imported again; the mesh that came back is drawn, with the file’s first bytes as ink ticks |
| Triangulation | `src/live/triangulation.ts` | A polygon with orbiting holes is triangulated again every frame: constrained Delaunay, or the quality refinement with its Steiner points |
| Per-side domains | `src/live/domains.ts` | A shared divider moves through a box. Crater labels the two sides and extracts the selected chamber or exterior shell. |

The previews of fidelity, splitting, similarity, oriented bounds and
interchange start on a real model that another feature already ships
(`'model:<feature>'` as the fallback in the registry), so they add no
asset. Give one its own model with `convert-model.mjs`.

To add a live operation:

1. Add the wasm export in `crates/crater-wasm` (CPU entry points live in
   `src/site_ops.rs` and are reached through the worker's `site` / `site-fn`
   requests), or a request in `protocol.ts` and the worker. A GPU → CPU
   mode needs a GPU binding (`src/gpu_previews.rs` holds the ones made for
   previews) and a case in the worker's `gpuCall`.
2. Write a driver, `src/live/<feature>.ts`, implementing `LiveDriver`.
3. Register it in `src/live/registry.ts`, set `animation` on the feature in
   `data/manifest.mjs`, and set `data-live="<id>"` on a home tile or
   `live: '<id>'` on a docs page.
4. Check it in a browser with WebGPU and with `node scripts/check-live.mjs`
   (headless, CPU modes only).

## Code samples (compile-checked)

Every Rust sample on the site is compiled against the library: the mode
cards and calls of `src/docs/content.ts`, and the `<pre class="code">` blocks
of `index.html` and `brand/index.html`. Run it after changing a sample and
after each base merge:

```sh
cd site
npm run check:samples            # add `-- --offline` to keep cargo offline
```

- `scripts/extract-doc-samples.mjs` writes every sample as one `async fn`
  into `crates/crater-doc-samples/src/samples.rs` (generated; commit it with
  the sample change), then runs `cargo check -p crater-doc-samples` and names
  the page and card of each error. Nothing runs, so no GPU is needed. The
  cargo environment (`CARGO_HOME`, `CARGO_TARGET_DIR`, …) is inherited.
- The test crate depends on the library as `crater` (renamed in its
  `Cargo.toml`), so samples keep `use crater::…`.
- A page's cards compile in reading order: the GPU → CPU card after the CPU
  card, the GPU card after both. A card may use what an earlier card on its
  page defines or imports, and nothing from other pages, except
  `GpuMeshDevice`, which the Overview imports once for the whole site.
- Inputs a sample takes as given (`mesh`, a ray, chosen `options`) are listed
  per page in `CONTEXT` in the script, with their types. A new docs page needs
  an entry; the script refuses to run without one. Context declares inputs
  only, never a call's result: if a sample needs more than that to compile,
  fix the sample.
- `bind(...)` and `draw(...)` are the samples' placeholders for handing
  buffers to a renderer; they compile as stubs that only borrow their
  arguments. Any other unknown name is an error.
- A future that is never awaited or a `Result` that is dropped fails the
  check (`unused_must_use`).
- API named only in comments (`// one-shot: oriented_bounds_gpu(…)`) and in
  prose is not compiled; check it against `crates/*/src` by hand.

## Rules that stay true

- Visitors only ever see "Crater". Code samples use `crater` as the crate
  name (`use crater::…`), and the workspace's internal crate name appears in
  no rendered text, link or asset file name. After a build,
  `grep -ril boolcompute dist` should list only the wasm binary and its glue
  (labels and paths compiled into the package) and the page scripts that
  embed `crater.json` (its provenance keys for the two library source files).
- The install command on the home page (`button.install`) is hidden until the
  crate is published; remove its `hidden` attribute then.
- The repository behind "Source" and "View the source" is `project.repository`
  in `data/manifest.mjs`. It is a temporary URL; change it there.
- The brand page is linked from the footers of the home and docs pages only.
- The "Source" and "View the source" links carry `hidden` until the
  repository is public; remove the attribute in `index.html`,
  `docs/index.html` and `brand/index.html` then.
- The lightspeed voice is one brand: the headline "Geometry at the speed of
  light." and the light distance of a time (km at 299,792.458 km/s, always
  generated with `{{ km:… }}`) stay wherever a time is the point: the hero
  subline and table, the comparison column, the mode figures, the sharing
  card and the page titles. One phrase per surface.
- Rendered prose names the graphics APIs Crater runs on (Vulkan, Metal,
  Direct3D 12, WebGPU), not the library underneath, and says "runs on" for
  GPU vendors: the benchmarks are from the test machine in the hardware line.
  Competitor figures are CPU measurements; say so wherever MeshLib's CUDA
  module is mentioned.
- Who it is for: built as the geometry engine for Uverse, for games and game
  engines first, then CAD, 3D printing and simulation. No customer, user or
  adoption claims.
- Platforms: desktop, mobile and the browser (Windows, macOS, Linux, iOS,
  Android; WebGPU and WebAssembly). "Runs on" is the claim; the benchmark
  figures are from the test machine in the hardware line.
- Contact and organization: `project.contact`, `project.contactSubject`
  and `project.organization` in `data/manifest.mjs` feed the "Get early
  access" buttons (hero and closing call to action), the footers' contact
  line, the linked "Uverse" and the JSON-LD block. The hero says once what
  Uverse is (`organization.description`), and the browser section that
  Crater runs on the APIs Uverse targets; neither repeats Uverse's roadmap
  or status.
- Show competitor numbers as measured, with the source path and date beside them.
- When a library has no such operation, show "—".
- Frame each mode by what it is best at. Marketing pages show wins; the docs
  give recommendations ("Best for…", "Recommended mode by size").
- The hardware line states the test machine and nothing else.
- Hardware and mode stay out of headline and description text (the hero, the
  page descriptions, the sharing text, the cover): they are footnotes. The hero
  has one, under its table (), for the starred figures.
- The hero is short: the headline, the live-proof line, a lead of two short
  sentences (the strongest proof with its light distance, then the
  scoreboard) and one audience sentence. Detail belongs in the sections below.
- Never compare a visitor's live timings with the benchmark tables on the
  same screen. Live timings are labelled "on your device".
- Show fps beside every measured time, including competitor times. Use
  `resultsPerSecond` with the numeric time and its unit before formatting.
  Keep the time primary and the rate secondary ("3.32 ms · 301 fps"). In GPU
  resident a complete result can be a render-ready frame. Features marked
  `residentOutput: 'preparation'` do not return
  complete drawable geometry and are excluded from full-result comparisons
  and mode recommendations. In GPU → CPU it is a result in host memory.
  Live readouts are monospaced and say "live in your browser";
  they are never set beside the benchmark tables.
- Claims follow the exactness audit. The surface Boolean is "robust" (same
  result on CPU and GPU), never "exact". "Bit-identical" and "same answer,
  any mode" only where `gpuBitExact` is true. Geodesics are "edge-graph"
  distances. Do not feature deformation speedups at Huge and Giant (the
  solver hits its iteration cap there).

## Pages in other languages

`/es/`, `/pt/`, `/de/` and `/ja/` hold the most-searched tools. The page texts
are in `src/tools/locales.ts`, the words inside a running tool in
`src/tools/interface-text.ts`, keyed by the English text. After changing an
English text of one of these tools, run `node scripts/check-languages.mjs`
against `npm run dev`: it names every text that is still English.
