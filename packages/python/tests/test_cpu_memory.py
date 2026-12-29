"""Long loops and threads on the CPU."""

import io
import subprocess
import sys
import threading
import time

import numpy as np
from shapes import ball, moved, same

import crater

LOOP = """
import gc, os, sys, resource
sys.path.insert(0, sys.argv[1])
import crater, io, numpy as np
from shapes import ball, moved, without
a, b, holed = ball(4), ball(3, 0.7), without(ball(4), [0, 1])
def step(i):
    r = crater.subtract(a, (b, moved(0.5 + i % 10 / 50)))
    r.positions, r.operands, r.transformed(moved(1))
    crater.repair(holed); crater.simplify(a, ratio=0.5); crater.smooth(a, iterations=1); crater.inspect(r)
    file = io.BytesIO(); crater.write_mesh(r, file, format="ply"); crater.read_mesh(file.getvalue())
    for wrong in (dict(ratio=0.5, branching="x"),):
        try: crater.simplify(a, **wrong)
        except ValueError: pass
def used():
    gc.collect()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "linux" else 1024) / 1024
for i in range(40): step(i)
before = used()
for i in range(160): step(i)
print(used() - before)
"""


def test_long_loops_do_not_leak():
    if sys.platform == "win32":
        return
    folder = __file__.rsplit("/", 1)[0]
    done = subprocess.run([sys.executable, "-c", LOOP, folder], capture_output=True, text=True, check=True)
    # One result has more than half a megabyte, so a leak would be above 100.
    assert float(done.stdout) < 40, f"{done.stdout} MB more"


def test_threads():
    a, b = ball(3), ball(3, 0.7)
    places = [moved(0.3 + i / 20) for i in range(8)]
    expected = [crater.subtract(a, (b, place)) for place in places]
    problems = []

    def work(i):
        try:
            for _ in range(10):
                same(crater.subtract(a, (b, places[i])), expected[i])
                crater.inspect(a), crater.simplify(b, ratio=0.5), crater.repair(a)
        except BaseException as error:
            problems.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [thread.start() for thread in threads]
    [thread.join(120) for thread in threads]
    assert not any(thread.is_alive() for thread in threads), "stuck"
    assert not problems, problems


def test_python_goes_on_during_long_work():
    big, longest, stop = ball(8), 0.0, threading.Event()

    def watch():
        nonlocal longest
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            longest, last = max(longest, now - last), now

    thread = threading.Thread(target=watch)
    start = time.perf_counter()
    thread.start()
    crater.smooth(big, iterations=30)
    crater.simplify(big, ratio=0.5)
    crater.write_mesh(big, io.BytesIO(), format="obj")
    stop.set()
    thread.join()
    took = time.perf_counter() - start
    assert longest < took / 3, f"stood still for {longest:.2f} of {took:.2f} s"
    assert np.isfinite(big.positions).all()
