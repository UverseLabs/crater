"""Wrong input for every operation gives an error of Python, and never ends it."""

import inspect
import subprocess
import sys
import threading

import numpy as np
import pytest
from cases import CASES, call

import crater

# A PanicException is none of these, so it fails the test.
ERRORS = (ValueError, TypeError, OverflowError, crater.CraterError)
MODES = [
    (mode, name) for name in CASES for mode in ("cpu", "gpu") if mode == "cpu" or hasattr(crater.Gpu, name)
]

STRANGE = {
    "one triangle": crater.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]),
    "a point": crater.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 1, 1]]),
    "a line": crater.Mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]]),
    "twice": crater.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2], [0, 1, 2], [2, 1, 0]]),
    "huge": crater.Mesh(np.eye(3) * 3e38, [[0, 1, 2]]),
    "tiny": crater.Mesh(np.eye(3) * 1e-44, [[0, 1, 2]]),
}


def where(request, mode):
    return request.getfixturevalue("gpu") if mode == "gpu" else crater


def meshes_replaced(value, mesh):
    if isinstance(value, crater.Mesh):
        return mesh
    if isinstance(value, (list, tuple)):
        return type(value)(meshes_replaced(one, mesh) for one in value)
    return value


@pytest.mark.parametrize(("mode", "name"), MODES, ids=lambda x: x)
def test_strange_meshes(request, mode, name):
    api = where(request, mode)
    args, options = CASES[name]
    for mesh in STRANGE.values():
        for replaced in (meshes_replaced(args, mesh), (*args[:1], *meshes_replaced(args[1:], mesh))):
            try:
                getattr(api, name)(*replaced, **options)
            except ERRORS as error:
                assert str(error)
    # And everything still works.
    call(api, name)


def wrong_arrays(array):
    array = np.asarray(array)
    yield np.empty((0, *array.shape[1:]), array.dtype)
    yield array[..., None]
    yield np.zeros(7)
    yield np.array(["x", "y"])
    if array.dtype.kind == "f":
        for value in (np.nan, np.inf, 1e300):
            spoiled = array.astype(float)
            spoiled.flat[0] = value
            yield spoiled
    else:
        yield np.where(array == array.flat[0], 2**32 - 1, array)
        yield array.astype(np.int64) - 2**40
        yield array + 0.5


def is_array(value):
    return isinstance(value, np.ndarray) or (
        isinstance(value, (list, tuple)) and value and np.asarray(value, object).dtype == object
        and all(isinstance(x, (int, float)) for x in np.asarray(value, object).ravel())
    )  # fmt: skip


@pytest.mark.parametrize(("mode", "name"), MODES, ids=lambda x: x)
def test_wrong_arguments(request, mode, name):
    api = where(request, mode)
    args, options = CASES[name]
    for i, arg in enumerate(args):
        wrong = [None, "x", object(), 7j, [[]], {}]
        if is_array(arg):
            wrong += wrong_arrays(arg)
        for value in wrong:
            try:
                getattr(api, name)(*args[:i], value, *args[i + 1 :], **options)
            except ERRORS as error:
                assert str(error)


# These say how much to make, so large ones only take long.
SIZES = {
    "size", "resolution", "segments", "rings", "levels", "iterations", "detail", "attempts", "depth_segments",
    "height_segments", "tube_segments", "limits", "count", "neighbors", "samples", "min_angle", "max_area",
    "edge", "max_points",
}  # fmt: skip


@pytest.mark.parametrize(("mode", "name"), MODES, ids=lambda x: x)
def test_wrong_settings(request, mode, name):
    api = where(request, mode)
    args, options = CASES[name]
    parameters = inspect.signature(getattr(api, name)).parameters.values()
    for parameter in parameters:
        if parameter.default is parameter.empty or parameter.name == "keep":
            continue
        kind = str(parameter.annotation)
        for value in ("x", object(), [1, "x"]):
            with pytest.raises(ERRORS):
                getattr(api, name)(*args, **{**options, parameter.name: value})
        if "float" in kind or "int" in kind:
            with pytest.raises(ERRORS):
                getattr(api, name)(*args, **{**options, parameter.name: float("nan")})
            numbers = [-1, 0, float("inf"), 1e-300]
            for value in numbers if parameter.name in SIZES else [*numbers, 1e300, 2**70]:
                if parameter.name in {"max_area", "min_angle"} and value == 1e-300:
                    continue
                try:
                    getattr(api, name)(*args, **{**options, parameter.name: value})
                except ERRORS as error:
                    assert str(error)
        with pytest.raises(TypeError):
            getattr(api, name)(*args, **options, no_such_setting=1)


def test_closed_and_lost(own_gpu):
    names = [name for mode, name in MODES if mode == "gpu"]
    call(own_gpu, "inspect")
    own_gpu._lose()
    for name in names:
        try:
            call(own_gpu, name)
        except crater.GpuLostError as error:
            assert "make a new Gpu" in str(error)
        else:
            assert name in FINISHED_BY_THE_CPU, name
    own_gpu.close()
    for name in names:
        with pytest.raises(crater.CraterError, match="Gpu was closed"):
            call(own_gpu, name)


# Without a triangle or a number on the GPU, there is nothing to lose.
FINISHED_BY_THE_CPU: set[str] = set()


def test_threads(gpu):
    problems = []

    def work(start):
        try:
            for mode, name in MODES[start::4] + MODES[:start:4]:
                call(gpu if mode == "gpu" else crater, name)
        except BaseException as error:
            problems.append((name, error))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [thread.start() for thread in threads]
    [thread.join(120) for thread in threads]
    assert not any(thread.is_alive() for thread in threads), "stuck"
    assert not problems, problems


LOOP = """
import gc, resource, sys
sys.path.insert(0, sys.argv[1])
import crater
from cases import CASES, call
gpu = crater.Gpu() if sys.argv[2] == "gpu" else None
api = gpu or crater
names = [name for name in CASES if hasattr(api, name)]
def rounds(count):
    for _ in range(count):
        for name in names:
            call(api, name)
            if gpu and name not in ("move_vertices",):
                call(api, name, keep=True)
    gc.collect()
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "linux" else 1024) / 1024
    return used, gpu._buffers() if gpu else 0
rounds(6)
(memory, buffers), (later, more) = rounds(10), rounds(20)
print(later - memory, more - buffers)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no way to ask for the memory")
@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_long_loops_do_not_leak(request, mode):
    where(request, mode)
    folder = __file__.rsplit("/", 1)[0]
    loop = [sys.executable, "-c", LOOP, folder, mode]
    done = subprocess.run(loop, capture_output=True, text=True, check=True)
    memory, buffers = map(float, done.stdout.split())
    assert memory < 40, f"{memory} MB more"
    assert buffers <= 5
