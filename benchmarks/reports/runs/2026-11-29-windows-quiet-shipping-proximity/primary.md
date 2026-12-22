# Prepared mesh-pair proximity on the shipping CPU library (2026-11-29)

Measured 2026-11-29 UTC. Each call uses one original W16 mesh pair, identity transforms and zero contact tolerance. Values are milliseconds. The primary statistic is the nearest-rank median of all steady samples from two reciprocal process orders, using the same estimator for every program.

| Case | Shipping Crater | Previous W16 Crater | MeshLib | Trueform |
|---|---:|---:|---:|---:|
| Minimum, Small | 0.0125 | 0.0259 | 0.0050 | 0.0141 |
| Signed, Small | 0.0129 | 0.0742 | 0.0053 | n/a |
| Minimum, Medium | 0.0194 | 0.0598 | 0.0114 | 0.0215 |
| Signed, Medium | 0.0194 | 1.5761 | 0.0115 | n/a |
| Minimum, Huge | 0.0602 | 0.4073 | 0.0438 | 0.0496 |
| Signed, Huge | 0.0617 | 27.5354 | 0.0438 | n/a |
| Minimum, Giant | 0.1519 | 1.2713 | 0.1003 | 0.1522 |
| Signed, Giant | 0.1547 | 133.7511 | 0.1030 | n/a |

Both trees and both signed topology reports are prepared before timing. The first signed Crater call also computes the reusable component representatives. The Giant signed first calls took 36.5815 and 41.7223 ms. Its steady pooled median was 0.1547 ms.

The timed Crater calls retain the complete owned return through clock stop. It includes distance, squared distance, both triangle IDs and both barycentric and Cartesian witnesses, the relation, and traversal counters. The signed form also returns the signed distance and solid relation. Both visits produced byte-identical complete Crater reports. Every reported ordinary distance exactly reproduces its earlier W17 ordinary output. The rational geometry oracle for Giant gives approximately 0.014830655959394298, compared with the ordinary returned 0.014830655959394187. This table uses the ordinary API throughout.

MeshLib 3.2.0.29 prepares both AABB trees outside the clock. Its minimum returns a binary32 squared distance and native face/point witnesses. Its signed operation returns its native signed distance and collision status. Trueform 0.9.17 returns the binary32 unsigned closest pair. Both unsigned peer adapters take the square root after timing. Trueform provides no matching signed mesh-to-mesh operation. Manifold offers a radius-limited scalar gap. These exterior-separated pairs establish the timing comparison for those native endpoints.

The four actor executables, their arguments, fixture hashes, thread and sampling limits match the earlier original-operation replay. The shipping actor is linked to W32 release artifact 788247bc. Its inherited W16 JSON banner names 8e6a1a27. The actual Cargo event and executable pins are in binding.json.

The 10-second host CPU average measured immediately before each actor had to be at most 20%. Admitted windows ranged from 7.62% to 19.75%. Estimated background CPU during each process, computed from system busy time less the timed process's kernel and user time across all logical processors, ranged from 4.54% to 19.82%. No active compiler was observed at either end of an admitted process. The receipt retains individual samples, return comparison, clocks, per-visit medians and raw data. Every complete shipping Crater return was byte-identical to the earlier busy run.

The historical W16 comparison used a single Crater warm median and the smaller of two peer medians. The summary preserves each actor's minimum and mean per-visit median alongside the pooled value.

Measured values and witnesses · Raw clocks and complete outputs
