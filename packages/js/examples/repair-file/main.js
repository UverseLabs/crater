import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { readMesh, repair, writeMesh } from '@uverse.dev/crater';
import { toGeometry } from '@uverse.dev/crater/three';

const input = document.querySelector('input');
const output = document.querySelector('output');
const download = document.querySelector('a');
const canvas = document.querySelector('canvas');

// Draw only when the mesh, camera or viewport changes.
function preview(context) {
  const renderer = new THREE.WebGLRenderer({ canvas, context });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#0b0b0c');
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  const controls = new OrbitControls(camera, canvas);
  const model = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshNormalMaterial({ flatShading: true, side: THREE.DoubleSide }));
  scene.add(model);
  const render = () => renderer.render(scene, camera);
  controls.addEventListener('change', render);
  new ResizeObserver(() => {
    if (canvas.hidden) return;
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.zoom = Math.min(1, camera.aspect);
    camera.updateProjectionMatrix();
    render();
  }).observe(canvas);

  return (mesh) => {
    model.geometry.dispose();
    canvas.hidden = !mesh;
    if (!mesh) return;
    model.geometry = toGeometry(mesh);
    // Fit the preview without moving or resizing the part in the STL.
    model.geometry.computeBoundingSphere();
    const { center, radius } = model.geometry.boundingSphere;
    model.scale.setScalar(1 / radius);
    model.position.copy(center).multiplyScalar(-1 / radius);
    controls.target.set(0, 0, 0);
    camera.position.set(-2, 1.5, 2.5);
    controls.update();
    render();
  };
}

const context = canvas.getContext('webgl2', { antialias: true });
const show = context && preview(context);
let latest = 0;
async function openFile(file) {
  if (!file) return;
  const request = ++latest;
  show?.(null);
  if (download.href) URL.revokeObjectURL(download.href);
  download.removeAttribute('href');
  download.hidden = true;
  output.textContent = `Repairing ${file.name}…`;
  try {
    const part = await readMesh(await file.arrayBuffer());
    const { mesh, closed, holesFilled } = await repair(part);
    const stl = await writeMesh(mesh, 'stl');
    if (request !== latest) return;
    show?.(mesh);
    output.textContent = `${file.name} · ${closed ? 'Closed' : 'Still open'} · Holes filled: ${holesFilled}`;
    if (!show) output.textContent += ' · Preview needs WebGL 2';
    download.href = URL.createObjectURL(new Blob([stl], { type: 'model/stl' }));
    download.download = file.name.replace(/\.[^.]*$/, '') + '-repaired.stl';
    download.hidden = false;
  } catch (error) {
    if (request === latest) output.textContent = `Could not repair ${file.name}: ${error.message}`;
  }
}

document.querySelector('button').onclick = () => input.click();
input.onchange = () => {
  openFile(input.files[0]);
  input.value = '';
};
addEventListener('dragover', (event) => event.preventDefault());
addEventListener('drop', (event) => {
  event.preventDefault();
  openFile(event.dataTransfer.files[0]);
});
