# Crater brand

The rules behind the site; `/brand/` shows them with specimens and the files.
Design reasoning lives in [DESIGN_NOTES.md](DESIGN_NOTES.md); how numbers
reach the pages is in [UPDATING.md](UPDATING.md).

## Name

- **Crater**, a Uverse library. In running text: Crater, capital C.
- Visitors only ever see "Crater". Code samples and install commands name
  the crate `crater` (`use crater::…`); the workspace's internal crate name
  never appears on a page, in a link or in an asset file name.
- The three modes are named by where the result ends up: **CPU** (computed
  on the CPU, result in host memory), **GPU → CPU** (computed on the GPU,
  result delivered to host memory) and **GPU** (the result stays in GPU
  memory, ready to render; nothing is copied back). The benchmark documents
  call them `cpu-only`, `gpu-cpu` and `gpu-only`; the site never does. Never
  write "GPU only" or "GPU resident": for some operations (the Boolean) parts
  of the work run on the CPU in every mode. "GPU preview" names the Boolean
  preview renderer only, never a result. API names in code stay as they are.

## Mark

A disc minus an offset disc: a crater under raking light, a Boolean
difference, and a lowercase c.

- Outer radius R; inner radius 0.76 R; inner centre moved 0.17 R right and
  0.07 R up. The thick side sits lower left.
- Never redraw, rotate, mirror, outline, colour or shadow it. Use the files.

## Wordmark and lockup

- "crater" in lowercase Geologica, weight 540, sharpness 100, tracking
  −0.035 em, outlined by `scripts/wordmark.py` (writes `public/brand/*.svg`
  and `src/data/logo.ts`).
- Clear space: half the mark's height on every side.
- Smallest sizes: lockup 20 px tall, mark alone 16 px.
- Black on paper or white on void. Never on a busy render.

## Colour

Strict monochrome, neutral, no accent (`src/styles/tokens.css`).

| Token | Hex | Role | Contrast |
| --- | --- | --- | --- |
| `void` | `#000000` | Night ground; ink on paper | 18.4:1 on paper |
| `basalt` | `#161616` | Raised surfaces on void | 15.9:1 on paper |
| `basalt-line` | `#2B2B2B` | Hairlines on void | not for text |
| `ash` | `#5E5E5E` | Secondary text on paper | 5.7:1 on paper |
| `regolith` | `#9A9A9A` | Secondary text on void | 7.5:1 on void |
| `dust` | `#D6D6D6` | Hairlines on paper | not for text |
| `paper` | `#F0F0EF` | Day ground, plate ground | 18.4:1 on void |
| `light` | `#FFFFFF` | Text on void, highlights | 21:1 on void |

One exception: in the 3D tools the axes are red (X), green (Y) and blue (Z),
as in every 3D program (`--axis-x`, `--axis-y`, `--axis-z`). The
handles, the view compass and the floor grid are the ones of Uverse Engine:
brighter axis colours, and orange (`#FB923C`) on the handle in use. Lines and
numbers carry the letter beside them. Never for anything else.

## Type

- **Geologica** (Monokrom, SIL OFL) for display, text and figures. Display
  sizes fully sharp (`SHRP` 100), text sizes at the default. Tabular figures
  in every number.
- **IBM Plex Mono** (SIL OFL) for code and live readouts only, never labels.
- Scale (px): 13 caption, 15 small, 17 body (line height 1.6), 21 lead,
  28, 40, 44–96 display. Measure under 72 characters.
- No all-caps labels, no eyebrows, no accented words in headlines.

## Light

- **Night**: the hero only. A body carved by Crater's own Booleans, one low
  sun drifting, pure black, no stars, no glow.
- **Day**: every other render. Matte plaster on a seamless grey ground,
  occlusion from Crater's ray queries, the operation's output in black ink.
  Ink is always data.
- **Ink weights** hold in CSS pixels at every screen density
  (`src/lib/render/ink.ts`): result edges 2.2 px black with a thin
  mid-grey rim that lifts only shadow and dark regions, so they read on
  lit plaster, in cavities and over the ground alike and never show as a
  light line (along a silhouette the rim falls on the page as a soft grey
  edge beside the black); region borders travel with their regions when a
  part explodes, so each region keeps its outline; helper glyphs (normals, links, ties, measures, a cage)
  1.5 px. Solid lines are always opaque ink: a weaker or fading one is
  thinner, never paler. Dense sets of either thin toward 70%, and every
  line toward 80% on small canvases (phones, home cards), so the form
  under them still reads; mesh wireframes 1 px, translucent; hidden
  inputs 1 px, the faintest, fading with depth (a smooth before-state as
  plane sections, whole contour rings). The clay is opaque: result edges
  and helpers stop at the surface, and only hidden inputs show faintly
  where the result covers them. Isolines drawn on the surface are 1.3 px.
  Baked replays use the same weights as the live lines they hand over to
  (the Minkowski sum's edges as a mesh veil, a slice replay's contour
  stack at helper weight).
- Plates animate only while visible; reduced motion gets a still frame.

## Light distance

- Any measured time may carry the distance light travels in it
  (c = 299,792.458 km/s): whole km below 1,000, else 3 significant figures.
- Always quieter than the time.
- Show results per second alongside every measured time, including competitor times.
  GPU: render-ready frames per second. GPU → CPU: results delivered
  to host memory per second.

## Words

| Write | Instead of |
| --- | --- |
| Robust surface Boolean | Exact Boolean |
| Same answer, any mode (only `gpuBitExact: true` features) | The same claim for results within a tolerance |
| Within tolerance, with the tolerance | "Matches the CPU" without a bound |
| Edge-graph geodesic distance | Exact geodesic distance |
| Best for large meshes | Where the GPU does not pay |
| Live in your browser, apart from the benchmark tables | Live timings beside measured ones |
| Replay, for a baked plate | A replay shown with a timing |

Every number comes from a benchmark document through `data/manifest.mjs`
and names its source and date. Frame each mode by what it is best at.

## Files

- `public/brand/crater-logo-{black,white}.svg`: lockup
- `public/brand/crater-mark-{black,white}.svg`: mark
- `public/brand/crater-wordmark-{black,white}.svg`: wordmark
- `public/favicon.svg`, `public/apple-touch-icon.png` (180 px): icons
- `public/og.jpg` (1200 × 630): sharing card (wordmark, headline, the hero
  moon and a generated proof line with its light distance), rendered by
  `npm run cover`; the touch icon by `node scripts/screenshots.mjs --brand`
  with the dev server running
