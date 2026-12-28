import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { subtract } from '@uverse.dev/crater/three';

const renderer = new THREE.WebGLRenderer({ antialias: true });
document.body.append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 50);
camera.position.set(2.2, 1.6, 3.4);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight('white', '#333340', 2));
const sun = new THREE.DirectionalLight('white', 2.5);
sun.position.set(3, 4, 2);
scene.add(sun);

const body = new THREE.Mesh(new THREE.TorusKnotGeometry(0.75, 0.24, 200, 40), new THREE.MeshStandardMaterial({ color: '#c9c9ce', roughness: 0.45 }));
const tool = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 32), new THREE.MeshStandardMaterial({ color: '#ff7a1a', roughness: 0.6 }));
body.updateMatrixWorld();

// The mesh on screen. Every cut puts its result in here.
const shown = body.clone();
scene.add(shown);

const pointer = new THREE.Vector2();
const ray = new THREE.Raycaster();
let moved = true;
addEventListener('pointermove', (event) => {
  if (event.buttons) return;
  pointer.set((event.clientX / innerWidth) * 2 - 1, 1 - (event.clientY / innerHeight) * 2);
  moved = true;
});

// One cut at a time: while it runs in the background, newer positions wait.
let cutting = false;
async function cut() {
  if (cutting || !moved) return;
  moved = false;
  ray.setFromCamera(pointer, camera);
  const hit = ray.intersectObject(body)[0];
  if (!hit) return;
  tool.position.copy(hit.point);
  cutting = true;
  const started = performance.now();
  try {
    await subtract(body, tool, { into: shown });
    document.querySelector('#time').textContent = `${(performance.now() - started).toFixed(1)} ms`;
  } finally {
    cutting = false;
  }
}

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
