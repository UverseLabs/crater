"""Compares Python with plain Rust, and measures a cutter that moves.

    cargo build --release -p crater-bind --features gpu --example plain_rust
    python scripts/measure.py [triangles of the large mesh, default 1000000]

`first` is the first call, `again` the median of the ones after it.
"""

import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import crater

ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(ROOT / "packages/python/tests"))
from shapes import ball, moved, torus  # noqa: E402


def once(work):
    start = time.perf_counter()
    work()
    return (time.perf_counter() - start) * 1e3


def measure(work):
    first, start, times = once(work), time.perf_counter(), []
    while len(times) < 5 or (time.perf_counter() - start < 1.5 and len(times) < 200):
        times.append(once(work))
    return first, statistics.median(times)


def main(triangles):
    columns = round((triangles / 4) ** 0.5)
    large, cutter = torus(columns * 2, columns), ball(4, 0.3)
    positions, indices = np.array(large.positions), np.array(large.indices)
    step = 0

    def place():
        nonlocal step
        step += 1
        return moved(1 + step % 50 / 250, 0, 0.1)

    gpu = crater.Gpu()
    fresh = {}

    def own(name):
        """The first call for each name gets a mesh that Crater does not know."""
        return fresh.setdefault(name, crater.Mesh(positions, indices))

    work = {
        "mesh from arrays": lambda: crater.Mesh(positions, indices),
        "cpu subtract, cutter moves": lambda: crater.subtract(own("a"), (cutter, place())),
        "cpu smooth": lambda: crater.smooth(own("b")),
        "cpu simplify": lambda: crater.simplify(own("c"), ratio=0.5),
        "gpu subtract, cutter moves": lambda: gpu.subtract(own("d"), (cutter, place())),
        "gpu smooth": lambda: gpu.smooth(own("e")),
        "gpu simplify": lambda: gpu.simplify(own("f"), ratio=0.5),
    }
    print(f"{gpu.name}, {large.triangle_count} triangles, cutter {cutter.triangle_count}, in ms")
    with tempfile.TemporaryDirectory() as folder:
        files = [str(Path(folder, name)) for name in ("large.crater", "cutter.crater")]
        crater.write_mesh(large, files[0])
        crater.write_mesh(cutter, files[1])
        rust = subprocess.run(
            [ROOT / "target/release/examples/plain_rust", *files], capture_output=True, text=True, check=True
        )
    plain = {
        name: (float(first), float(again))
        for name, first, again in (line.split("\t") for line in rust.stdout.splitlines())
    }
    print(f"{'':28}{'Rust first':>11}{'again':>9}{'Python first':>14}{'again':>9}{'more':>8}")
    for name, call in work.items():
        first, again = measure(call)
        a, b = plain[name]
        print(f"{name:28}{a:11.2f}{b:9.2f}{first:14.2f}{again:9.2f}{again - b:+8.2f}")

    print("\nA cutter that moves, in a preview:")
    preview = gpu.preview("subtract", large, cutter)
    preview.move(place())
    size = preview.size
    p = np.empty((size.vertices * 2, 3), np.float32)
    i = np.empty((size.triangles * 2, 3), np.uint32)
    parts = {
        "move": lambda: preview.move(place()),
        "move, read_into(all)": lambda: (preview.move(place()), preview.read_into(positions=p, indices=i)),
        "move, read_into(indices)": lambda: (preview.move(place()), preview.read_into(indices=i)),
        "move, keep": lambda: (preview.move(place()), preview.keep()),
        "read_into(positions)": lambda: preview.read_into(positions=p),
        "read_into(indices)": lambda: preview.read_into(indices=i),
        "numpy": preview.numpy,
    }
    for name, call in parts.items():
        print(f"{name:28}{measure(call)[1]:9.2f}")
    tiny = ball(1)
    empty = measure(lambda: crater.inspect(tiny))[1]
    print(f"\nThe smallest call, inspect with {tiny.triangle_count} triangles: {empty * 1e3:.1f} µs")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000)
