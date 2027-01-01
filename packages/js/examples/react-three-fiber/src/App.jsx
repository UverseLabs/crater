import { useCallback, useEffect, useRef } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { subtract } from '@uverse.dev/crater/three';

// A ball that follows the pointer cuts into the knot, the way the plain
// three.js live-cut example does: https://github.com/UverseLabs/crater/blob/main/packages/js/examples/live-cut/main.js
function LiveCut() {
  const bodyRef = useRef(null);
  const toolRef = useRef(null);
  const shownRef = useRef(null);
  const pointer = useRef(new THREE.Vector2());
  const ray = useRef(new THREE.Raycaster());
  const moved = useRef(true);
  const cutting = useRef(false);
  const { camera } = useThree();

  const handlePointerMove = useCallback((event) => {
    if (event.buttons) return;
    pointer.current.set((event.clientX / window.innerWidth) * 2 - 1, 1 - (event.clientY / window.innerHeight) * 2);
    moved.current = true;
  }, []);

  useEffect(() => {
    window.addEventListener('pointermove', handlePointerMove);
    return () => window.removeEventListener('pointermove', handlePointerMove);
  }, [handlePointerMove]);

  useFrame(() => {
    // Start the next cut only when the last one is done.
    if (cutting.current || !moved.current) return;
    const body = bodyRef.current;
    const tool = toolRef.current;
    const shown = shownRef.current;
    if (!body || !tool || !shown) return;
    moved.current = false;
    ray.current.setFromCamera(pointer.current, camera);
    const hit = ray.current.intersectObject(body)[0];
    if (!hit) return;
    tool.position.copy(hit.point);
    cutting.current = true;
    const started = performance.now();
    subtract(body, tool, { into: shown })
      .then(() => {
        const output = document.querySelector('#time');
        if (output) output.textContent = `${(performance.now() - started).toFixed(1)} ms`;
      })
      .finally(() => {
        cutting.current = false;
      });
  });

  return (
    <>
      {/* The tool and the unmodified body never show: only `shown` is drawn. */}
      <mesh ref={bodyRef} visible={false}>
        <torusKnotGeometry args={[0.75, 0.24, 200, 40]} />
        <meshStandardMaterial color="#c9c9ce" roughness={0.45} />
      </mesh>
      <mesh ref={toolRef} visible={false}>
        <sphereGeometry args={[0.42, 48, 32]} />
        <meshStandardMaterial color="#ff7a1a" roughness={0.6} />
      </mesh>
      <mesh ref={shownRef}>
        <torusKnotGeometry args={[0.75, 0.24, 200, 40]} />
        <meshStandardMaterial color="#c9c9ce" roughness={0.45} />
      </mesh>
    </>
  );
}

export default function App() {
  return (
    <Canvas camera={{ position: [2.2, 1.6, 3.4], fov: 40 }}>
      <hemisphereLight args={['white', '#333340', 2]} />
      <directionalLight color="white" intensity={2.5} position={[3, 4, 2]} />
      <LiveCut />
      <OrbitControls />
    </Canvas>
  );
}
