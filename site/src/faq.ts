// The home page's questions, also in llms.txt. Answers may use `code` and
// [links](./path/); a statement about speed belongs in crater.json, not here.
import { escapeHtml } from './lib/common';
import data from './data/crater.json';

const { published } = (data as unknown as { project: { published: boolean } }).project;

export const faq: { question: string; answer: string }[] = [
  {
    question: 'Is Crater free for commercial use?',
    answer: `Yes. Crater is MIT licensed, every version of it. Use it in closed products, games and services; keep the license notice.${published ? '' : ' The Rust package and the source code are coming soon.'}`,
  },
  {
    question: 'Does it need CUDA or an NVIDIA card?',
    answer: 'No. GPU modes run on Metal, Vulkan and DirectX 12 through `wgpu`, and on WebGPU in the browser. Without a GPU, use the CPU mode.',
  },
  {
    question: 'Are Boolean results watertight?',
    answer: 'Closed inputs that do not cross themselves give a closed result with consistent faces. Cuts are decided with exact predicates, so there is no tolerance to tune. More in [What makes a mesh watertight](./guides/watertight-mesh/).',
  },
  {
    question: 'Can I use it in the browser?',
    answer: 'Yes, everything live on this site is Crater compiled to WebAssembly and WebGPU. [Open the editor](./editor/) or [one of the free tools](./tools/) with your own mesh. For your own page there is an npm package, `@uverse.dev/crater`.',
  },
  {
    question: 'Does it work with three.js?',
    answer: 'Yes. `@uverse.dev/crater/three` takes three.js meshes and returns them, with UVs, colours and materials after a cut. All 85 operations of the package run on the CPU, and 56 of them on the GPU too. [Mesh Booleans in three.js](./guides/mesh-boolean-threejs/) shows how.',
  },
  {
    question: 'Which files can it read?',
    answer: 'STL, OBJ and PLY, binary and text, and it writes them too. STEP and other CAD formats are not supported. See [Convert STL, OBJ and PLY](./guides/convert-stl-obj-ply/).',
  },
  {
    question: 'Is it ready for production?',
    answer: 'It is version 1.0, with more than 2,000 automated tests, and Uverse builds on it. Breaking API changes only come with a new major version and are listed in the changelog.',
  },
  {
    question: 'How were the benchmarks made?',
    answer: `All libraries got the same meshes on the same machine, and the table shows medians of repeated calls. [Each comparison](./vs/) explains its method. If you find a case where Crater is slower, please ${published ? 'open an issue' : 'write to us'} and we add it.`,
  },
];

export const faqHtml = () =>
  faq
    .map(({ question, answer }) => {
      const html = escapeHtml(answer)
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
      return `<details class="faq-item"><summary>${escapeHtml(question)}</summary><p>${html}</p></details>`;
    })
    .join('\n');
