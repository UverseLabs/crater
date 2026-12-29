"""A cutter that moves through a mesh, as in a live preview.

python live_cut.py [columns of the ball, default 1000]
"""

import sys
import time

import numpy as np

import crater

columns = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
ball = crater.sphere(segments=columns, rings=columns // 2)
drill = crater.cylinder(radius=0.4, height=3, segments=64)

with crater.Gpu() as gpu, gpu.preview("subtract", ball, drill) as preview:
    print(f"{gpu.name}: {ball.triangle_count:,} triangles")
    place = np.eye(4)
    preview.move(place)

    # Reused for every frame, with room for more than the first cut has.
    room = preview.size
    positions = np.empty((room.vertices * 2, 3), np.float32)
    indices = np.empty((room.triangles * 2, 3), np.uint32)

    times = []
    for x in np.linspace(0, 0.5, 100):
        place[0, 3] = x
        start = time.perf_counter()
        preview.move(place)
        size = preview.read_into(positions=positions, indices=indices)
        times.append(time.perf_counter() - start)
        # Draw positions[:size.vertices] and indices[:size.triangles] here.
    print(f"{np.median(times) * 1000:.1f} ms for each frame, {size.triangles:,} triangles in the last one")
