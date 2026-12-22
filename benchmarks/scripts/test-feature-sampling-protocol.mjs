import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { samplingProtocol, validateSamplingEvidence } from "./feature-sampling-protocol.mjs";

const read = name => JSON.parse(readFileSync(new URL(`../${name}`, import.meta.url), "utf8"));
const manifest = () => read("feature-workload-manifest-longrun-v2.json");
const protocol = () => samplingProtocol(manifest());
const clone = structuredClone;

function row(schema) {
  const execution = { measured_samples: 10000, warmup: 20 };
  const warm = Array.from({ length: 10000 }, (_, i) => 1 + i / 16);
  const observations = { one_shot_ms: [2], warm_operation_ms: [...warm] };
  const validation = { samples_checked: 10021 };
  if (schema === "boolcompute-feature-lane-1") return {
    schema, execution, warm_operation_ms: warm, one_shot_ms: 2, validation,
  };
  return { schema, execution,
    timing: { warm_sample_count: 10000, untimed_warmup_count: 20, warm_samples_ms: warm, one_shot_ms: 2 },
    matrix_lane: { observations, validation },
  };
}

test("long-run manifests only change schema and timing, never geometry/quality contracts", () => {
  for (const [legacy, longrun] of [
    ["feature-workload-manifest.json", "feature-workload-manifest-longrun-v2.json"],
    ["feature-workload-manifest-pointcloud-v1.json", "feature-workload-manifest-pointcloud-longrun-v2.json"],
    ["feature-workload-manifest-hull-v1.json", "feature-workload-manifest-hull-longrun-v2.json"],
  ]) {
    const a = read(legacy), b = read(longrun);
    assert.deepEqual(samplingProtocol(b), { version: 2, measured: 10000, retained: 10001, warmup: 20 });
    b.schema = a.schema;
    b.timing_protocol = a.timing_protocol;
    assert.deepEqual(b, a);
    assert.deepEqual(samplingProtocol(a), { version: 1, measured: 11, retained: 12, warmup: null });
  }
});

test("v1 stays frozen; v2 does not relax sample minima, bounds or serialization", () => {
  const old = read("feature-workload-manifest.json");
  old.timing_protocol.warm_samples = 10000;
  assert.throws(() => samplingProtocol(old), /eleven/);
  validateSamplingEvidence({}, samplingProtocol(read("feature-workload-manifest.json")), "legacy");
  for (const [key, invalids] of [
    ["warm_samples", [0, 10, 11.5, 1000001, "10000", null]],
    ["warmup_samples", [0, -1, 2.5, 1000001, "20", null]],
    ["warmup_minimum", [0, 21, -1, 2.5, 1000001, "1", null]],
    ["one_shot_samples", [0, 2, "1", null]],
    ["benchmark_processes", [0, 2, "1", null]],
    ["benchmark_agents", [0, 2, "1", null]],
    ["serialized", [false, "true", null]],
    ["outlier_removal", ["trim", null]],
    ["quantile_algorithm", ["linear", null]],
  ]) for (const invalid of [...invalids, undefined]) {
    const doc = manifest();
    doc.timing_protocol[key] = invalid;
    assert.throws(() => samplingProtocol(doc), undefined, `${key}=${invalid}`);
  }
  for (const measured of [11, 10000, 1000000]) {
    const doc = manifest();
    Object.assign(doc.timing_protocol, { warm_samples: measured, warmup_samples: 1000000 });
    assert.equal(samplingProtocol(doc).retained, measured + 1);
  }
  for (const schema of [null, 1, "unknown"]) {
    const doc = manifest(); doc.schema = schema;
    assert.throws(() => samplingProtocol(doc), /schema/);
  }
});

for (const schema of ["boolcompute-feature-lane-1", "boolcompute-competitor-adapter-row-1", "boolcompute-feature-result-fragment-1"]) {
  test(`${schema}: explicit counts and every timing bind to the manifest`, () => {
    const base = row(schema), p = protocol();
    validateSamplingEvidence(base, p, "test");
    const competitor = schema === "boolcompute-competitor-adapter-row-1";
    for (const [target, key, value] of [
      [competitor ? "timing" : "execution", competitor ? "warm_sample_count" : "measured_samples", 9999],
      [competitor ? "timing" : "execution", competitor ? "untimed_warmup_count" : "warmup", 19],
    ]) {
      const bad = clone(base); bad[target][key] = value;
      assert.throws(() => validateSamplingEvidence(bad, p, "test"), /counts/);
    }
    for (const invalid of [0, -1, NaN, Infinity, "3", null]) {
      const bad = clone(base);
      const times = competitor ? bad.timing.warm_samples_ms : bad.matrix_lane ? bad.matrix_lane.observations.warm_operation_ms : bad.warm_operation_ms;
      times[9999] = invalid;
      assert.throws(() => validateSamplingEvidence(bad, p, "test"), /positive/);
    }
    const truncated = clone(base);
    (competitor ? truncated.timing.warm_samples_ms : truncated.matrix_lane ? truncated.matrix_lane.observations.warm_operation_ms : truncated.warm_operation_ms).pop();
    assert.throws(() => validateSamplingEvidence(truncated, p, "test"), /incomplete/);
    const unchecked = clone(base);
    (unchecked.matrix_lane ? unchecked.matrix_lane.validation : unchecked.validation).samples_checked = 10020;
    assert.throws(() => validateSamplingEvidence(unchecked, p, "test"), /cover/);
    if (competitor) {
      const mismatch = clone(base); mismatch.matrix_lane.observations.warm_operation_ms[9999] += 1;
      assert.throws(() => validateSamplingEvidence(mismatch, p, "test"), /disagree/);
    }
    const unknown = clone(base); unknown.schema = "unknown";
    assert.throws(() => validateSamplingEvidence(unknown, p, "test"), /schema/);
  });
}
