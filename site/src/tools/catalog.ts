// Every operation the tools offer: name, tooltip and, for its own page, the
// words. Used by the pages, the prerender, the sitemap and llms.txt; what an
// operation does is in ops.ts. No figures here: a statement about speed
// belongs in crater.json.
import type { IconName } from './icons';

export interface Tool {
  id: string;
  /** /tools/<slug>/ */
  slug: string;
  /** The short name, on buttons. */
  name: string;
  icon: IconName;
  group: 'Fix' | 'Triangles' | 'Shape' | 'Cut and combine' | 'Measure';
  /** One line: tooltips and lists. */
  tip: string;
  /** The page's heading, search title and description. */
  title: string;
  search: string;
  description: string;
  /** A second model takes part. */
  pair?: { first: string; second: string };
  /** Only on its own page, not in the editor (which has its own way). */
  pageOnly?: boolean;
  samples: string[];
  faq: [question: string, answer: string][];
  /** The docs page of the operation and a guide, when there is one. */
  docs: string;
  guide?: string;
}

const PRIVATE = 'No. The model is read and changed in your browser and never leaves your device.';

export const tools: Tool[] = [
  {
    id: 'repair', slug: 'repair-stl', name: 'Repair', icon: 'repair', group: 'Fix',
    tip: 'Closes flat holes, drops duplicate faces and turns faces outward.',
    title: 'Repair an STL file',
    search: 'Repair STL files online, free and without upload',
    description: 'Fix a broken STL, OBJ or PLY in your browser: close holes, remove duplicate faces, turn flipped faces around. Free, no upload, no account.',
    samples: ['repair', 'cleanup'],
    faq: [
      ['Which problems does it fix?', 'It connects loose corners, removes duplicate faces, closes flat holes and turns flipped faces outward. A curved hole has no single right shape, so it stays open and is counted.'],
      ['Will my slicer accept the result?', 'When the page says the model is watertight, every edge has exactly two faces that agree on what is outside. That is what slicers check.'],
    ],
    docs: 'repair', guide: 'repair-stl-rust',
  },
  {
    id: 'watertight', slug: 'make-watertight', name: 'Make watertight', icon: 'watertight', group: 'Fix',
    tip: 'Closes every hole, flat or curved, so the model can be 3D printed.',
    title: 'Make an STL watertight',
    search: 'Make an STL watertight online, free, for 3D printing',
    description: 'Fix non-manifold edges and close every hole in an STL, OBJ, PLY or GLB, so your slicer sees a solid model. Scans too. Free, no upload, no account.',
    samples: ['rays', 'repair'],
    faq: [
      ['What does watertight mean?', 'The surface has no gaps: every edge joins exactly two faces. Only then does a slicer know what is inside and can fill it.'],
      ['Does it fix non-manifold edges?', 'Yes. Open edges get a cover, and extra faces that meet at the same edge are taken out.'],
      ['How is this different from Repair?', 'Repair only closes flat holes, where the right shape is certain. This closes the curved ones as well, with the smallest surface that fits the rim.'],
      ['Can it close the open bottom of a scan?', 'Yes. The opening gets a cover from rim to rim. For a flat base to print on, cut a thin slice off with Split afterwards.'],
      ['Will it print for sure?', 'It will be closed, which is what most slicer errors are about. Walls that are too thin, or parts that cross each other, are not changed.'],
    ],
    docs: 'repair', guide: 'fix-non-manifold-edges',
  },
  {
    id: 'check', slug: 'check-mesh', name: 'Check and measure', icon: 'check', group: 'Measure',
    tip: 'Shows open edges, size, volume and surface area.',
    title: 'Check and measure a model',
    search: 'STL volume calculator and mesh checker, in your browser',
    description: 'See if an STL, OBJ or PLY is watertight, and read its volume, surface area, dimensions and weight. Problem edges are drawn on the model. Free, no upload.',
    samples: ['knn', 'repair'],
    faq: [
      ['How is the weight calculated?', 'Volume times the density of the material, for a solid part and a file in millimetres. A printed part with infill weighs less.'],
      ['Why is there no volume for my model?', 'Only a closed model has an inside. Repair it first, then the volume appears.'],
    ],
    docs: 'measure', guide: 'watertight-mesh',
  },
  {
    id: 'simplify', slug: 'simplify-mesh', name: 'Simplify', icon: 'simplify', group: 'Triangles',
    tip: 'Fewer triangles, the same shape.',
    title: 'Simplify a mesh',
    search: 'Simplify an STL online: reduce polygons and file size, free',
    description: 'Reduce the polygon count and file size of an STL, OBJ, PLY or GLB with one slider and see the result at once. For printing and games. Free, no upload.',
    samples: ['sampling', 'signed', 'curvature'],
    faq: [
      ['How far can I go?', 'Smooth shapes often keep their look with a tenth of the triangles. Switch on the edges and watch the outline while you move the slider.'],
      ['Does the file get smaller?', 'Yes. The size of an STL depends only on its number of triangles, so half the triangles is half the file.'],
    ],
    docs: 'simplify', guide: 'reduce-stl-file-size',
  },
  {
    id: 'convert', slug: 'convert-3d-files', name: 'Convert', icon: 'convert', group: 'Fix', pageOnly: true,
    tip: 'Opens STL, 3MF, OBJ, PLY, GLB, FBX, BLEND and more. Saves as STL, 3MF, OBJ, PLY, GLB, glTF or USDZ.',
    title: '3D model converter',
    search: 'Free 3D model converter: 3MF, GLB, FBX, BLEND, OBJ to STL',
    description: 'Convert 3MF to STL, GLB to STL, FBX to GLB, BLEND to STL, STL to OBJ or GLB to USDZ. Free, in your browser: no upload, no account.',
    samples: ['orientation', 'meshops'],
    faq: [
      ['Which files can it open?', 'STL, 3MF, OBJ, PLY, GLB, glTF, FBX, Blender (.blend), Collada (.dae), 3DS, AMF, OFF and VRML (.wrl), also inside a ZIP. It saves STL, 3MF, OBJ, PLY, GLB, glTF and USDZ.'],
      ['Can it open STEP or USDZ?', 'No. STEP holds curved CAD surfaces and needs a CAD program. USDZ can be saved, but not opened yet.'],
      ['Are colours and textures kept?', 'No. Only the shape and the names of the objects are converted, without colours, textures, bones or animation.'],
      ['Why is my printed model tiny?', 'GLB, FBX and Blender files usually count in metres, slicers in millimetres. Choose m → mm before you save.'],
      ['Are Blender modifiers included?', 'No. Modifiers are calculated by Blender itself. Apply them there, save, and open the file again.'],
      ['Is my model turned?', 'STL and PLY files usually have Z up, OBJ and GLB have Y up. The converter turns the model so that it stands upright in the new file too.'],
    ],
    docs: 'interchange', guide: 'convert-3mf-to-stl',
  },
  {
    id: 'units', slug: 'convert-units', name: 'Units and origin', icon: 'units', group: 'Fix',
    tip: 'Changes inches to millimetres, sets an exact size and moves zero to where you want it.',
    title: 'Change units and origin',
    search: 'Convert STL units online: inches to mm, and reset the origin',
    description: 'Scale an STL, OBJ, PLY or GLB from inches, metres or centimetres to millimetres, set an exact size, and drag its origin anywhere. Free, no upload.',
    samples: ['meshops', 'signed'],
    faq: [
      ['Why is my model tiny or huge?', 'STL and OBJ files hold numbers without a unit. A part drawn in inches opens 25.4 times too small in a program that reads millimetres.'],
      ['Can I type an exact size?', 'Yes. Type the width, depth or height you need, and the other two follow. The lengths along the grid show how large the model really is.'],
      ['What does a new origin change?', 'Only where zero is. A model far from zero opens off to the side in many programs, and turns around a point outside itself.'],
    ],
    docs: 'meshops',
  },
  {
    id: 'boolean', slug: 'mesh-boolean', name: 'Boolean', icon: 'boolean', group: 'Cut and combine',
    tip: 'Cuts one model out of another, joins them, or keeps the overlap.',
    title: 'Mesh Boolean',
    search: 'Merge or subtract STL files online: free mesh Boolean',
    description: 'Combine two 3D models in your browser: subtract one from the other, join them into one closed mesh, or keep only the overlap. STL, OBJ, PLY, GLB. Free.',
    pair: { first: 'Model', second: 'Tool' },
    samples: ['signed', 'boolean'],
    faq: [
      ['Why must both models be watertight?', 'A cut has to know what is inside. Repair an open model first.'],
      ['Is the result closed?', 'Two closed models that do not cross themselves give a closed result.'],
    ],
    docs: 'booleans', guide: 'merge-stl-files',
  },
  {
    id: 'split', slug: 'split-mesh', name: 'Split', icon: 'split', group: 'Cut and combine',
    tip: 'Cuts with a flat plane into two closed halves.',
    title: 'Split a model in two',
    search: 'Split an STL online: cut a 3D model in half or into parts',
    description: 'Cut a 3D model into two halves with a plane, close both cuts and save each part. Fits large prints onto small printers. In your browser, no upload.',
    samples: ['voxels', 'signed'],
    faq: [
      ['Are the halves printable?', 'Yes, with Close the cut on, a watertight model gives two watertight halves.'],
      ['Can I cut more than once?', 'Save a half and open it again, or use the editor, where every part stays in the scene.'],
    ],
    docs: 'split',
  },
  {
    id: 'separate', slug: 'separate-parts', name: 'Separate parts', icon: 'separate', group: 'Cut and combine',
    tip: 'Every loose piece becomes its own object.',
    title: 'Separate a model into parts',
    search: 'Separate an STL into parts online: split loose pieces, free',
    description: 'Find the loose pieces in one STL, OBJ or PLY and save them as separate objects. In your browser, free, no upload.',
    samples: ['components', 'cleanup'],
    faq: [
      ['What counts as a part?', 'Faces that are connected through shared edges. Two shells that only touch or overlap are two parts.'],
      ['How are the parts saved?', 'OBJ and GLB keep every part as a named object. STL has no objects, so each part becomes its own file.'],
    ],
    docs: 'components',
  },
  {
    id: 'segment', slug: 'segment-mesh', name: 'Segment', icon: 'segment', group: 'Cut and combine',
    tip: 'Finds the smooth surfaces between sharp edges.',
    title: 'Segment a mesh',
    search: 'Mesh segmentation online: split a 3D model by angle',
    description: 'Divide a 3D model into its surfaces along sharp edges, tune the angle live and save each region as its own object. Free, in your browser.',
    samples: ['crease', 'segmentation'],
    faq: [
      ['What does the angle do?', 'A region grows across an edge as long as the surface bends less than this angle. A small angle gives many regions.'],
      ['What can I do with the regions?', 'Save as OBJ or GLB: every region is a named object that you can select, colour or edit in another program.'],
    ],
    docs: 'segmentation',
  },
  {
    id: 'remesh', slug: 'remesh', name: 'Remesh', icon: 'remesh', group: 'Triangles',
    tip: 'Even triangles of the size you choose.',
    title: 'Remesh a model',
    search: 'Remesh online: even triangles for STL, OBJ and PLY',
    description: 'Rebuild a mesh with evenly sized triangles, for simulation, sculpting and smooth deformation. Set the edge length and see it live. Free, no upload.',
    samples: ['remesh', 'icpplane'],
    faq: [
      ['When do I need this?', 'When long, thin triangles cause trouble: in simulation, sculpting, smoothing or deformation.'],
      ['Do sharp edges survive?', 'Edges that bend more than 40° are kept.'],
    ],
    docs: 'remesh',
  },
  {
    id: 'subdivide', slug: 'subdivide-mesh', name: 'Subdivide', icon: 'subdivide', group: 'Triangles',
    tip: 'Each step makes four triangles out of one.',
    title: 'Subdivide a mesh',
    search: 'Subdivide a mesh online: Loop and midpoint subdivision',
    description: 'Add detail to a low-poly model: round it with Loop subdivision or keep its shape with midpoint subdivision. STL, OBJ, PLY, GLB, in your browser.',
    samples: ['subdivision', 'midpoint'],
    faq: [
      ['Round or keep the shape?', 'Round uses Loop subdivision, which smooths the model as it adds triangles. Keep shape only divides them.'],
      ['Why only a few steps?', 'Every step multiplies the triangles by four.'],
    ],
    docs: 'subdivision',
  },
  {
    id: 'smooth', slug: 'smooth-mesh', name: 'Smooth', icon: 'smooth', group: 'Triangles',
    tip: 'Evens out bumps and scan noise.',
    title: 'Smooth a mesh',
    search: 'Smooth an STL online: remove bumps and scan noise',
    description: 'Smooth a rough 3D scan or a blocky model with one slider, live in your browser. STL, OBJ, PLY and GLB. Free, no upload, no account.',
    samples: ['geodesic', 'boolean'],
    faq: [
      ['Does the model shrink?', 'A little, with many steps. Use as few as you need.'],
      ['Are triangles added or removed?', 'No, only their corners move.'],
    ],
    docs: 'smoothing',
  },
  {
    id: 'offset', slug: 'offset-mesh', name: 'Offset', icon: 'offset', group: 'Shape',
    tip: 'Grows or shrinks the surface by a distance.',
    title: 'Offset a mesh',
    search: 'Offset a mesh online: grow or shrink an STL by a distance',
    description: 'Move the surface of a 3D model outward or inward by an exact distance, for tolerances, clearances and moulds. In your browser, free.',
    samples: ['offset', 'smoothing'],
    faq: [
      ['How is this different from scaling?', 'Scaling makes everything larger in proportion. An offset moves every wall by the same distance.'],
      ['Why is there a warning?', 'If the distance is larger than a small detail, walls can cross. The page tells you when that happens.'],
    ],
    docs: 'offset',
  },
  {
    id: 'hollow', slug: 'hollow-stl', name: 'Hollow', icon: 'hollow', group: 'Shape',
    tip: 'Leaves a wall of the thickness you choose.',
    title: 'Hollow a model',
    search: 'Hollow an STL online for resin 3D printing',
    description: 'Turn a solid model into a shell with the wall thickness you choose and save resin and time. See the inside live. In your browser, no upload.',
    samples: ['meshops', 'signed'],
    faq: [
      ['Do I need drain holes?', 'For resin printing, yes, or uncured resin stays inside. Cut one in the editor with a cylinder.'],
      ['How thick should the wall be?', 'That depends on your printer and resin; your resin’s data sheet names a minimum.'],
    ],
    docs: 'offset',
  },
  {
    id: 'hull', slug: 'convex-hull', name: 'Convex hull', icon: 'hull', group: 'Shape',
    tip: 'The tightest shape without dents around the model.',
    title: 'Convex hull of a model',
    search: 'Convex hull online for STL, OBJ and PLY',
    description: 'Wrap a 3D model in its convex hull and save it, for collision shapes in game engines and physics. In your browser, free, no upload.',
    samples: ['hull', 'meshops'],
    faq: [
      ['What is it used for?', 'Physics engines collide convex shapes much faster than detailed models.'],
      ['Does the model need to be closed?', 'No. Only its corners count.'],
    ],
    docs: 'hull',
  },
  {
    id: 'minkowski', slug: 'minkowski-sum', name: 'Minkowski sum', icon: 'minkowski', group: 'Shape',
    tip: 'Rounds or thickens a convex shape with another one.',
    title: 'Minkowski sum',
    search: 'Minkowski sum of two 3D models online',
    description: 'Add two convex shapes: round a box with a sphere, or grow an obstacle by the size of a robot. Computed live in your browser from your own files.',
    pair: { first: 'Shape', second: 'Added shape' },
    samples: ['midpoint', 'hull'],
    faq: [
      ['What if a shape is not convex?', 'Its convex hull is used, because the sum is defined here for convex shapes.'],
      ['What is it good for?', 'Rounded edges, safety distances and planning paths for robots.'],
    ],
    docs: 'minkowski',
  },
  {
    id: 'align', slug: 'align-meshes', name: 'Align', icon: 'align', group: 'Cut and combine',
    tip: 'Moves one model onto another, for scans of the same thing.',
    title: 'Align two models',
    search: 'Align two 3D scans online with ICP',
    description: 'Fit one scan onto another with ICP registration in your browser. Place it roughly, press Align and save the result. STL, OBJ, PLY, GLB. Free.',
    pair: { first: 'Moves', second: 'Stays' },
    samples: ['icp', 'icpplane'],
    faq: [
      ['How close must they start?', 'Roughly in place, with a similar rotation. The method only walks to the nearest fit.'],
      ['Is the model scaled?', 'No, it is only moved and turned.'],
    ],
    docs: 'icp',
  },
  {
    id: 'compare', slug: 'compare-meshes', name: 'Compare', icon: 'compare', group: 'Measure',
    tip: 'Shows how far one surface is from another.',
    title: 'Compare two models',
    search: 'Compare two STL files online: distance between surfaces',
    description: 'See where two versions of a 3D model differ and by how much, drawn on the surface. For scans, simplified models and revisions. In your browser.',
    pair: { first: 'Model', second: 'Reference' },
    samples: ['icpplane', 'signed'],
    faq: [
      ['What do the shades mean?', 'Light is close to the reference, dark is far from it.'],
      ['Do the files have to be aligned?', 'Yes. If they are not, run Align first.'],
    ],
    docs: 'fidelity',
  },
  {
    id: 'curvature', slug: 'mesh-curvature', name: 'Curvature', icon: 'curvature', group: 'Measure',
    tip: 'Shades ridges light and grooves dark.',
    title: 'Curvature of a mesh',
    search: 'Mesh curvature online for STL, OBJ and PLY',
    description: 'See how a surface bends: ridges light, grooves dark. Reveals dents, tool marks and worn inscriptions in scans. In your browser, no upload.',
    samples: ['curvature', 'geodesic'],
    faq: [
      ['What does it show?', 'The mean curvature at every corner of the mesh, as a shade of grey.'],
      ['Why does it look noisy?', 'Curvature reacts to every bump. Smooth a rough scan first.'],
    ],
    docs: 'curvature',
  },
  {
    id: 'slice', slug: 'slice-to-svg', name: 'Slice', icon: 'slice', group: 'Measure',
    tip: 'The outline of the model at one height, as an SVG.',
    title: 'Slice a model to SVG',
    search: 'STL to SVG converter online: slice a 3D model, free',
    description: 'Cut through a 3D model at any height and save the outline as an SVG at true size, for laser cutters, plotters and drawings. In your browser.',
    samples: ['slice', 'signed'],
    faq: [
      ['Which size does the SVG have?', 'One unit of the file is one millimetre.'],
      ['Can I get many layers?', 'Yes, set the number of layers. They are saved as groups in one SVG.'],
    ],
    docs: 'slice', guide: 'slice-stl-layers-rust',
  },
];

export const toolById = new Map(tools.map((t) => [t.id, t]));
export const GROUPS = ['Fix', 'Triangles', 'Shape', 'Cut and combine', 'Measure'] as const;
export const faqOf = (tool: Tool): [string, string][] => [...tool.faq, ['Is my file uploaded?', PRIVATE]];
