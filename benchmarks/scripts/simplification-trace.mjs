import { createHash } from "node:crypto";

export function decodeFixture(bytes) {
  if (bytes.length < 20 || bytes.toString("ascii", 0, 4) !== "SFP1") {
    throw new Error("invalid SFP1 fixture");
  }
  const vertices = bytes.readUInt32LE(4);
  const faces = bytes.readUInt32LE(8);
  const target = bytes.readUInt32LE(12);
  const policies = bytes.readUInt32LE(16);
  if (bytes.length !== 20 + 12 * (vertices + faces) ||
      vertices < 3 || faces < 1 || target >= faces || policies > 7) {
    throw new Error("invalid SFP1 counts");
  }
  let offset = 20;
  const points = Array.from({ length: vertices }, () => {
    const point = [bytes.readFloatLE(offset), bytes.readFloatLE(offset + 4),
      bytes.readFloatLE(offset + 8)];
    offset += 12;
    return point;
  });
  const triangles = Array.from({ length: faces }, () => {
    const face = [bytes.readUInt32LE(offset), bytes.readUInt32LE(offset + 4),
      bytes.readUInt32LE(offset + 8)];
    offset += 12;
    return face;
  });
  return { points, faces: triangles, target, policies };
}

export function decodeTrace(bytes) {
  if (bytes.length < 8 || bytes.toString("ascii", 0, 4) !== "SFT1") {
    throw new Error("invalid SFT1 trace");
  }
  const count = bytes.readUInt32LE(4);
  if (count < 22 || count > 10_021) throw new Error("SFT1 record count outside contract");
  const unique = new Map();
  let offset = 8;
  for (let record = 0; record < count; record += 1) {
    if (offset + 8 > bytes.length) throw new Error("truncated SFT1 record header");
    const start = offset;
    const vertices = bytes.readUInt32LE(offset);
    const faces = bytes.readUInt32LE(offset + 4);
    offset += 8;
    if (vertices < 3 || vertices > 1_000_000 || faces < 1 || faces > 2_000_000 ||
        offset + 12 * (vertices + faces) > bytes.length) {
      throw new Error("SFT1 output bounds or length invalid");
    }
    const end = offset + 12 * (vertices + faces);
    const raw = bytes.subarray(start, end);
    const sha256 = createHash("sha256").update(raw).digest("hex");
    const earlier = unique.get(sha256);
    if (earlier) {
      if (!raw.equals(earlier.raw)) throw new Error("SFT1 SHA-256 collision");
      offset = end;
      continue;
    }
    const points = Array.from({ length: vertices }, () => {
      const point = [bytes.readFloatLE(offset), bytes.readFloatLE(offset + 4),
        bytes.readFloatLE(offset + 8)];
      offset += 12;
      return point;
    });
    const triangles = Array.from({ length: faces }, () => {
      const face = [bytes.readUInt32LE(offset), bytes.readUInt32LE(offset + 4),
        bytes.readUInt32LE(offset + 8)];
      offset += 12;
      return face;
    });
    unique.set(sha256, {
      points,
      faces: triangles,
      sha256,
      raw: Buffer.from(raw),
    });
  }
  if (offset !== bytes.length) throw new Error("trailing SFT1 bytes");
  return { count, unique: [...unique.values()] };
}
