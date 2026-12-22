#### Before / after (median ms; before = a5580d86, after = this branch; same hold, interleaved)

| Case | gpu-only before | gpu-only after | gpu-cpu before | gpu-cpu after | gpu-cpu stream after | gpu-cpu after/before |
|---|---|---|---|---|---|---|
| Huge x10 | 0.297 | 0.271 | 0.286 | 0.271 | 0.199 | 1.1x |
| Giant x1 | 0.188 | 0.174 | 0.183 | 0.170 | 0.109 | 1.1x |
| Giant x10 | 1.372 | 1.267 | 1.364 | 1.287 | 1.179 | 1.1x |

#### After: three lanes, one-hit and med / p95 / p99 (ms)

| Case | One-hit cpu-only / cpu-f64 / gpu-only / gpu-cpu / stream | cpu-only (f32) | cpu-f64 | gpu-only | gpu-cpu | gpu-cpu stream |
|---|---|---|---|---|---|---|
| Huge x10 | 8.872 / 5.413 / 3.425 / 0.293 / 0.291 | 2.205 / 2.549 / 2.920 | 3.955 / 4.612 / 5.184 | 0.271 / 0.309 / 0.551 | 0.271 / 0.294 / 0.391 | 0.199 / 0.206 / 0.317 |
| Giant x1 | 3.706 / 1.734 / 36.6 / 0.181 / 0.197 | 1.641 / 2.007 / 2.111 | 1.981 / 2.623 / 2.812 | 0.174 / 0.192 / 0.393 | 0.170 / 0.195 / 0.356 | 0.109 / 0.116 / 0.252 |
| Giant x10 | 16.5 / 17.7 / 20.6 / 1.265 / 1.286 | 15.6 / 18.1 / 19.3 | 19.9 / 28.3 / 29.6 | 1.267 / 1.318 / 1.777 | 1.287 / 1.401 / 1.506 | 1.179 / 1.222 / 1.320 |

#### After: speedups (med, p95, p99) and Trueform

| Case | cpu-only / gpu-only | cpu-only / gpu-cpu | cpu-only / stream | cpu-f64 / gpu-cpu | cpu-f64 / stream | Trueform med ms | Trueform / gpu-cpu | Trueform / stream |
|---|---|---|---|---|---|---|---|---|
| Huge x10 | 8.1x, 8.2x, 5.3x | 8.1x, 8.7x, 7.5x | 11.1x, 12.4x, 9.2x | 14.6x, 15.7x, 13.3x | 19.9x, 22.4x, 16.4x | 3.310 | 12.21x | 16.67x |
| Giant x1 | 9.5x, 10.5x, 5.4x | 9.6x, 10.3x, 5.9x | 15.1x, 17.3x, 8.4x | 11.6x, 13.5x, 7.9x | 18.2x, 22.6x, 11.1x | 1.766 | 10.36x | 16.25x |
| Giant x10 | 12.3x, 13.7x, 10.9x | 12.1x, 12.9x, 12.8x | 13.2x, 14.8x, 14.6x | 15.4x, 20.2x, 19.6x | 16.8x, 23.1x, 22.4x | 17.7 | 13.72x | 14.98x |

result bits (after, gpu lanes):
('huge', 10) {'gpu-group': ['402c0148240619c0', '4010e2a6b689fbf0'], 'gpu-cpu': ['402c0148240619c0', '4010e2a6b689fbf0'], 'gpu-cpu-stream': ['402c0148240619c0', '4010e2a6b689fbf0']}
('giant', 1) {'gpu-group': ['402c01b60a373fa0', '4010e2d477662580'], 'gpu-cpu': ['402c01b60a373fa0', '4010e2d477662580'], 'gpu-cpu-stream': ['402c01b60a373fa0', '4010e2d477662580']}
('giant', 10) {'gpu-group': ['402c01b60a373fa0', '4010e2d477662580'], 'gpu-cpu': ['402c01b60a373fa0', '4010e2d477662580'], 'gpu-cpu-stream': ['402c01b60a373fa0', '4010e2d477662580']}
