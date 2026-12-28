import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { writeMesh } from '@uverse.dev/crater';
import { toMeshData } from '@uverse.dev/crater/three';
import { LiveBoolean, loadGpu } from '@uverse.dev/crater/three-gpu';

// Crater and three.js share one GPU device, so the result needs no copy.
const gpu = await loadGpu();
const renderer = new THREE.WebGPURenderer({ device: gpu.device, antialias: true });
document.body.append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 50);
camera.position.set(2.2, 1.6, 3.4);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight('white', '#333340', 2));
const sun = new THREE.DirectionalLight('white', 2.5);
sun.position.set(3, 4, 2);
scene.add(sun);

const body = new THREE.Mesh(new THREE.TorusKnotGeometry(0.75, 0.24, 1000, 100), new THREE.MeshStandardMaterial({ color: '#c9c9ce', roughness: 0.45 }));
const tool = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 32), new THREE.MeshStandardMaterial({ color: '#ff7a1a', roughness: 0.6 }));
body.updateMatrixWorld();

const live = new LiveBoolean(gpu, renderer, 'subtract', body, tool);
scene.add(live.mesh);

const pointer = new THREE.Vector2();
const ray = new THREE.Raycaster();
let moved = true;
addEventListener('pointermove', (event) => {
  if (event.buttons) return;
  pointer.set((event.clientX / innerWidth) * 2 - 1, 1 - (event.clientY / innerHeight) * 2);
  moved = true;
});

async function cut() {
  if (!moved) return;
  moved = false;
  ray.setFromCamera(pointer, camera);
  const hit = ray.intersectObject(body)[0];
  if (hit) tool.position.copy(hit.point);
  const started = performance.now();
  await live.update();
  document.querySelector('#time').textContent = `${(performance.now() - started).toFixed(1)} ms`;
}

// Back to the CPU only when the triangles are needed there.
addEventListener('keydown', async (event) => {
  if (event.key !== 's') return;
  const mesh = await live.toMesh();
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([await writeMesh(toMeshData(mesh.geometry), 'stl')]));
  link.download = 'cut.stl';
  link.click();
});

const resize = () => {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
};
addEventListener('resize', resize);
resize();
renderer.setAnimationLoop(() => {
  controls.update();
  void cut();
  renderer.render(scene, camera);
});
