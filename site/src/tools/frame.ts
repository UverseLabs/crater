// Taking the place of an object apart.
import { Matrix4, Quaternion, Vector3 } from 'three';

/** Nine digits: more than a mesh has, and the noise of a rotation is gone. */
export const tidy = (m: Matrix4): number[] => {
  const e = m.elements;
  const top = Math.max(...[0, 1, 2, 4, 5, 6, 8, 9, 10].map((i) => Math.abs(e[i])));
  return e.map((v) => (Math.abs(v) < top * 1e-9 ? 0 : Number(v.toPrecision(9)) + 0));
};
export const isIdentity = (m: number[]) => m.every((v, i) => v === (i % 5 ? 0 : 1));

/** Place and turn on one side, size (and skew, if any) on the other. */
export function frame(matrix: number[]) {
  const all = new Matrix4().fromArray(matrix);
  const [position, turn] = [new Vector3(), new Quaternion()];
  all.decompose(position, turn, new Vector3());
  const rigid = new Matrix4().compose(position, turn, new Vector3(1, 1, 1));
  const inverse = rigid.clone().invert();
  const size = tidy(inverse.clone().multiply(all));
  return { rigid, inverse, size, back: () => new Matrix4().fromArray(size).invert().elements };
}
