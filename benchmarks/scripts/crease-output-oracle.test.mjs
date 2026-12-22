import assert from 'node:assert/strict';
import {validateCreaseCapture} from './crease-output-oracle.mjs';

const cube={
  captured_input_vertices:[
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1],
  ],
  captured_input_triangles:[
    [0,2,1],[0,3,2],[4,5,6],[4,6,7],
    [0,1,5],[0,5,4],[1,2,6],[1,6,5],
    [2,3,7],[2,7,6],[3,0,4],[3,4,7],
  ],
  captured_output_edges:[
    [0,1],[0,3],[0,4],[1,2],[1,5],[2,3],
    [2,6],[3,7],[4,5],[4,7],[5,6],[6,7],
  ],
};
const validated=validateCreaseCapture(cube,1);
assert.equal(validated.output_count,12);
assert.match(validated.input_exact_hash,/^[0-9a-f]{64}$/);
assert.match(validated.output_exact_hash,/^[0-9a-f]{64}$/);
for(const mutate of [
  report=>{report.captured_input_vertices[1][0]=2;},
  report=>{report.captured_input_triangles[0]=[0,1,2];},
  report=>{report.captured_output_edges.pop();},
  report=>{report.captured_output_edges[0]=[0,2];},
]) {
  const report=structuredClone(cube);
  mutate(report);
  assert.throws(()=>validateCreaseCapture(report,1));
}
console.log('crease capture oracle: input, topology, and output mutation checks passed');
