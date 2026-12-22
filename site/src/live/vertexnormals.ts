import { meshNormals } from './facenormals';

export function vertexNormalsDriver(meshName: string) {
  return meshNormals(meshName, {
    kind: 'choice', key: 'weighting', label: 'Weighting', value: 'area', period: 4,
    hint: 'How each adjacent face contributes to a vertex normal.',
    options: [
      { value: 'area', label: 'Area' },
      { value: 'uniform', label: 'Uniform' },
      { value: 'angle', label: 'Angle' },
    ],
  });
}
