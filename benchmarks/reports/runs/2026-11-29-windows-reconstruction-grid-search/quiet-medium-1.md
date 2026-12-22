# Original one-shot reconstruction, medium ×1

All times are warm milliseconds for a complete batch. The previous and current Crater actors both call reconstruct_oriented_point_cloud independently for each member and hold the rich returns at clock stop. Before these calls, the original runner constructs a prepared cloud per copy. Both MeshLib 3.2.0.29 actors construct the cloud and index inside each timed operation, retain their returned meshes through clock stop, and use separate surface reconstruction methods.

| Process visit | Previous Crater | Current Crater | MeshLib fusion | MeshLib local |
|---|---:|---:|---:|---:|
| Forward | 1449.21960 | 1190.34750 | 20.04100 | 11.40470 |
| Reverse | 1466.30230 | 1207.45720 | 18.09960 | 11.93380 |
| Pooled | 1459.11985 | 1201.19020 | 18.54980 | 11.58460 |

The packet retains each first call and every warm sample.
Each accepted process passed ten-second windows before and after it, with at most 20% mean CPU. Maximum during-process CPU after subtracting the actor was 9.816%. The two orders span independent shared-device reservations. The clocked runs fingerprint each batch member and serialize the first full rich return. The separate ordinary control serialized all ten returns on each core, including original source weights, topology, diagnostics and neighbor visits.

Measured candidate 5c6d3035 directly on published 78a47f98, using the actual native products archived in this packet.
