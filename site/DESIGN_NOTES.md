# Crater site: design notes

Written before the build, then kept current. The brand rules themselves are in
[BRAND.md](BRAND.md).

## Subject, audience, job

- **Subject.** Crater, a mesh-processing
  library with three execution modes per call: CPU, GPU → CPU, GPU.
- **Audience.** Graphics, CAD/CAM, 3D-printing and simulation engineers who
  read benchmark tables for a living and distrust marketing numbers.
- **Job of the site.** In ten seconds: "this team is serious about 3D". In
  ten minutes: "their numbers are sourced, their GPU results say how they relate to
  the CPU's (bit-identical, or within a stated tolerance), and they tell me which mode suits my mesh size".

## Concept: raking light, plaster and ink

A crater is what a Boolean subtraction leaves behind, and you only see
craters when light grazes the surface. Two lighting regimes carry the whole
identity:

1. **Night (raking light).** The hero only. A regolith body that Crater
   carves live in the browser; every update is one robust surface Boolean
   (body minus all impactors) in Crater's wasm build. Automatic impactors of
   several closed shapes (sphere, cube, square pyramid, tetrahedron,
   octahedron, cylinder, prism, torus) each make one slow dive: they appear
   at the surface, sink in while turning, rise out and shrink away, then
   come back elsewhere with a new shape, so the field keeps changing and
   nothing hangs in the sky. The visitor's own tool follows the pointer,
   three quarters under the surface, and drags a deep crater along; holding
   grows it past half the radius, sinks it almost all the way in and morphs
   it through one continuous family (a tapered superellipsoid: sphere,
   rounded cube, cube, cylinder, frustum, octahedron). A click leaves it
   there, breathing between 70% and 90% submerged; up to ten stay, and an
   eleventh sends the oldest out (it rises and shrinks away). The shapes in
   one Boolean stay apart, so a click onto a placed shape lands the new one
   just beside it. A right-drag,
   shift-drag or two fingers turn the body. Three lanes, as in the library:
   GPU (the default with WebGPU: the result stays in GPU buffers and the
   hero worker draws it there), GPU → CPU and CPU. A single low sun drifts
   along the terminator, leaning a little toward the pointer; deep pits get
   light bounced from their sunlit walls so their insides still read. Pure
   black space, no stars, no glow.
   Reference: lunar terminator photography.
2. **Day (plaster and ink).** Every other render. Matte plaster models on a
   seamless light-grey ground, soft occlusion baked by Crater's own ray
   queries, and the algorithm's output drawn on the surface in black ink:
   contour lines, geodesic isolines, crease edges, region boundaries.
   Reference: the 19th-century plaster models of mathematical surfaces in
   university collections, and the numbered plates of a scientific atlas.

The renders are numbered **plates** because they are a sequence of figures,
like an atlas; captions state what the library computed and how big it is.

## Tokens

Colour (strict monochrome, neutral, no tint, no accent):

| Token | Hex | Role |
| --- | --- | --- |
| `void` | `#000000` | Night background; primary ink on paper |
| `basalt` | `#161616` | Raised surfaces on void (code on dark) |
| `ash` | `#5E5E5E` | Secondary text on paper (5.7:1 on paper) |
| `regolith` | `#9A9A9A` | Secondary text on void (7.5:1 on void) |
| `dust` | `#D6D6D6` | Hairlines on paper |
| `paper` | `#F0F0EF` | Day background, plate ground |
| `light` | `#FFFFFF` | Text on void, highlights |

The one accent was considered and rejected: the data already has a hierarchy
(Crater lanes are filled marks, competitors are open marks), so colour would
only decorate.

Type:

- **Geologica** (Monokrom, OFL), variable weight plus a *sharpness* axis.
  One family for display, text and figures. A geology-named grotesque whose
  sharpness axis we use on purpose: display sizes are set fully sharp (cut
  edges, like a Boolean), text sizes at the default.
- **IBM Plex Mono** (OFL) for code only, never for labels.
- Scale (px): 13 caption, 15 small, 17 body, 21 lead, 28, 40, 64, 96 display.
  Body 17/1.6, measure under 72 characters. Tabular figures in every number.

Layout:

- 12-column grid, 1320 px max content width, 24 px gutters, 64 px outer
  margin on desktop and 20 px on phones. Everything left-aligned; captions
  hang under their plate, flush left.
- Spacing on an 8 px base; section rhythm 160 px desktop, 96 px phone.

## Site map

- `/` Home, in skim order: hero (night), scoreboard and comparison table,
  three modes, browser and API, plates, fast at every size (recommended
  mode), call to action, footnotes.
- `/docs/` Docs mode: feature list (left), deep content (middle), live plate
  preview (right; on phones a toggle above the content). One entry per
  feature plus "Choosing a mode" and "Exactness".
- `/brand/` Brand guidelines: mark, wordmark, clear space, colour, type, and
  rules. Mirrors `BRAND.md`.

```
Home, desktop 1440
+--------------------------------------------------------------------------+
| (o) crater                                       Docs  Brand  Workbench  |
|                                                                          |
|  Geometry at the                                      .-~~~~~-.         |
|  speed of light.                                     /  o   O    \       |
|                                                     |    body,    |      |
|  value proposition, 2 lines                         |  raking sun |      |
|  [ cargo add crater ]       Read the docs            \   o    o  /       |
|                                                        '-.___.-'         |
|  2.65 M triangles segmented   CPU 1,050 ms   GPU->CPU 3.32   resident 1.08|
+--------------------------------------------------------------------------+
| Three modes: three columns, each a small line diagram and one number     |
| Plates: asymmetric grid, 1 large + 2 stacked, then 3 across              |
| Comparison: one table, 7 rows, log-scale time ruler per row              |
| Fast at every size: recommended mode by mesh size, small-mesh CPU wins   |
| Runs in the browser + explicit emit API (code)                           |
| CTA, footnotes (hardware, sources)                                       |
+--------------------------------------------------------------------------+

Docs, desktop 1440
+-------------+-------------------------------+----------------------------+
| Overview    | Segmentation                  |                            |
|  Modes      | lead paragraph                |   live plate (sticky)      |
|  Exactness  | What it does                  |                            |
| Operations  | API sketch (code)             |                            |
|  Booleans   | Three modes, measured (table) |   caption, view toggles    |
|  ...        | When to use which             |                            |
+-------------+-------------------------------+----------------------------+
```

## Review against the brief (what changed after the first plan)

- *First plan: an all-black site with grey renders.* That is the default
  "premium dev tool" look and would have read like any other GPU library.
  Changed to black only for the hero, plaster-on-paper for everything else.
  The contrast between the two regimes is the identity.
- *First plan: a big "60× faster" number with a small label in the hero.*
  That is the stock hero. Replaced by the real three-lane row for one
  operation, so the hero states the product's actual idea (three modes) with
  a sourced number.
- *Mode names.* "GPU Preview" suggests an approximate result, but the
  resident result is the same result; it just stays on the device. The site uses
  **CPU**, **GPU → CPU** and **GPU**, named by where the result ends up (2026-11-07;
  earlier "GPU resident"), and maps them to the benchmark docs' `cpu-only`,
  `gpu-cpu` and `gpu-only`. Not "GPU only": the Boolean still runs parts of its
  work on the CPU in every mode.
- *Eyebrow labels, numbered section markers, middle-dot meta strings, mono
  labels.* Not used. The only numbering on the site is the plate sequence.

## Principles

1. One bold thing: the hero body and its moving terminator. Everything else
   is quiet.
2. Ink is data. Every black line on a plate is output of the library.
3. Every number has a source file. No number without one.
4. Frame every mode by what it is best at. Marketing pages state wins with
   sources; the docs give the recommended mode per operation and size
   ("Best for ..."), never a list of weaknesses. The comparison table shows
   only rows where Crater leads. The hardware footnote states the machine.
5. Motion only where light moves or the library computes: the hero sun and
   impactors, the plates' slow turntable. All of it stops off-screen and on
   hidden tabs; under reduced motion the hero is one carved still frame.
6. Claim exactly what the exactness audit (`reviews/exactness-audit.md`)
   supports. The surface Boolean is "robust", never "exact"; CPU and GPU give
   it the same result. "Same answer, any mode" (bit-identical GPU) appears
   only for features with `gpuBitExact: true` in `data/manifest.mjs`; the
   rest say "within tolerance". Geodesics are "edge-graph" distances.

## Rendering

One shared kit (`src/lib/render/`) lights the hero and every plate:

- GGX shading on rough plaster and regolith, with a value-noise micro relief
  and broad mottle in the shader; the hero adds an analytic field of small
  craters and darker maria below the size the mesh carries.
- Soft shadows: three's PCF shadow chunk replaced by percentage-closer soft
  shadows (blocker search, then a filter sized by the blocker distance), so
  contact shadows are sharp and long ones soften.
- Post: an HDR, multisampled beauty pass, screen-space ambient occlusion at
  half resolution with a depth-aware blur, then AgX (night) or Neutral (day)
  tone mapping, sRGB output, a light vignette and fine grain.
- Quality tiers high, medium and low; the start tier is a guess from the
  device, and a frame-time governor steps down when frames stay slow.
  `?quality=high|medium|low` pins a tier.
- The hero's GPU lane draws without WebGL: `src/hero/resident.ts` is a
  small WebGPU renderer in the hero worker, on Crater's own GPUDevice, that
  reproduces the kit's look (the same GGX plaster, regolith field, PCSS sun,
  rims, earthshine, SAO and AgX). The resident buffers hold positions only,
  so the shader tells crater walls from the body by the impactors' signed
  distances and takes the body's normals from a map baked once from its
  mesh. In every lane the exact contacts, splitting and classification run
  on the CPU (wasm); the GPU lanes add the GPU broad phase, and the GPU lane
  saves the readback, the shading pass and the upload.
- The hero's cutaway (`src/hero/interior.ts`): the visitor's tool is a third
  of the Moon across and, held, sinks to the core. Only the faces the
  visitor's tools cut take the interior (the same wall test as the crater
  walls: provenance or the tool's signed distance; automatic craters keep
  the surface albedo however deep they dive), shaded by radius as nested
  shells: a thin grey crust (the surface albedo), a clearly dark mantle,
  rock glowing deep red to orange hotter inward, an orange-to-yellow outer
  core and a white-hot inner core, each shell edged by a darker seam. A
  fresh cut at rest opens through a dark mantle ring onto rock glowing
  orange at its heart. The glow is emitted light in the HDR pass, before
  AgX; since AgX greys bright saturated colours, the emitted colours are
  its preimages of the reference illustration's (solved numerically,
  saturated orange needs a little negative blue going in, which the
  half-float targets carry), and glowing rock drops the specular sheen. It
  is the one place colour appears, reserved for what the Boolean reveals.
  The tool's ghost brightens what lies behind it (dst · (1 + ghost)) rather
  than adding light, so it shows no haze past the limb and leaves the
  mantle dark. The maria are dark basalt (`MARE_ALBEDO`) on floors sunk
  below the highlands, with the Imbrium and Serenitatis rims (Apenninus,
  Caucasus, Alpes, Carpatus, Haemus) raised, relief exaggerated about
  tenfold so it reads at this scale.

## Performance plan

- Static HTML and CSS paint first; the hero canvas fades in when its first
  Boolean lands. The Booleans run in a worker at up to 30 per second,
  decoupled from the 60 fps render; the body steps between 20k and 82k
  triangles to keep each update well inside that budget. Canvases have fixed aspect boxes, so nothing shifts.
- Meshes are produced by `crates/crater/examples/crater_site_assets.rs`,
  then quantized and meshopt-compressed by `site/scripts/pack-meshes.mjs`.
- Plates load when they approach the viewport and render only while visible.
  One WebGL context per canvas, device pixel ratio capped at 2.
