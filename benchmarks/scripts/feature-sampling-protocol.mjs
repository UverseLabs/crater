// Versioned timing contract. Version 1 remains the historical 11-sample lane.
// Version 2 binds explicit counts and discarded-warmup evidence to the hashed
// workload manifest; it never infers protocol counts from a producer's output.
export function samplingProtocol(document) {
  const timing = document.timing_protocol;
  const fail = message => { throw new Error(`sampling protocol: ${message}`); };
  if (!timing || typeof timing !== "object") fail("missing timing_protocol");
  if (timing.one_shot_samples !== 1) fail("requires exactly one one-shot");
  if (document.schema === "boolcompute-feature-workload-manifest-1") {
    if (timing.warm_samples !== 11) fail("version 1 requires eleven warm samples");
    return Object.freeze({ version: 1, measured: 11, warmup: null, retained: 12 });
  }
  if (document.schema !== "boolcompute-feature-workload-manifest-2") fail("unsupported manifest schema");
  const count = (value, minimum, field) => {
    if (!Number.isInteger(value) || value < minimum || value > 1_000_000)
      fail(`${field} must be an integer in ${minimum}..1000000`);
    return value;
  };
  const measured = count(timing.warm_samples, 11, "warm_samples");
  const minimum = count(timing.warmup_minimum, 1, "warmup_minimum");
  const warmup = count(timing.warmup_samples, minimum, "warmup_samples");
  if (timing.quantile_algorithm !== "nearest-rank-v1") fail("unsupported quantile_algorithm");
  if (timing.serialized !== true || timing.benchmark_processes !== 1 || timing.benchmark_agents !== 1)
    fail("execution must be serialized");
  if (timing.outlier_removal !== "none") fail("outlier removal is forbidden");
  return Object.freeze({ version: 2, measured, warmup, retained: measured + 1 });
}

export function validateSamplingEvidence(raw, protocol, path) {
  if (protocol.version === 1) return; // Do not reinterpret historical metadata.
  const fail = message => { throw new Error(`${path}: sampling evidence ${message}`); };
  if (!["boolcompute-feature-lane-1", "boolcompute-competitor-adapter-row-1", "boolcompute-feature-result-fragment-1"].includes(raw.schema))
    fail("uses an unsupported report schema");
  const competitor = raw.schema === "boolcompute-competitor-adapter-row-1";
  const lane = raw.matrix_lane;
  const measured = competitor ? raw.timing?.warm_sample_count : raw.execution?.measured_samples;
  const warmup = competitor ? raw.timing?.untimed_warmup_count : raw.execution?.warmup;
  const warm = competitor ? raw.timing?.warm_samples_ms
    : lane ? lane.observations?.warm_operation_ms : raw.warm_operation_ms;
  const oneShot = competitor ? raw.timing?.one_shot_ms
    : lane ? lane.observations?.one_shot_ms?.[0] : raw.one_shot_ms;
  if (measured !== protocol.measured || warmup !== protocol.warmup) fail("counts differ from the manifest");
  if (!Array.isArray(warm) || warm.length !== protocol.measured) fail("measured timings are incomplete");
  if (![oneShot, ...warm].every(value => typeof value === "number" && Number.isFinite(value) && value > 0))
    fail("timings must be positive and finite");
  if (lane && (JSON.stringify(lane.observations?.warm_operation_ms) !== JSON.stringify(warm)
    || JSON.stringify(lane.observations?.one_shot_ms) !== JSON.stringify([oneShot])))
    fail("producer and matrix observations disagree");
  const checked = (lane ? lane.validation : raw.validation)?.samples_checked;
  if (!Number.isSafeInteger(checked) || checked < protocol.retained + protocol.warmup)
    fail("does not cover every timed and discarded-warmup output");
}
