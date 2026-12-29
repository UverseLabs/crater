"""What only the GPU has: kept results, the preview, and its failures."""

import gc
import threading

import numpy as np
import pytest
from shapes import ball, box, dressed_torus, moved, same, torus

import crater


def buffers(mesh):
    n, m = mesh.vertex_count + 5, mesh.triangle_count + 5
    return dict(
        positions=np.full((n, 3), -7, np.float32),
        normals=np.full((n, 3), -7, np.float32),
        uvs=np.full((n, 2), -7, np.float32),
        colors=np.full((n, 4), -7, np.float32),
        tangents=np.full((n, 4), -7, np.float32),
        indices=np.full((m, 3), 77, np.uint32),
        materials=np.full(m, 77, np.uint32),
    )


def test_name(gpu):
    assert gpu.name and gpu.backend in ("metal", "vulkan", "dx12")
    assert gpu.name in repr(gpu)
    assert gpu.kind in ("discrete", "integrated", "virtual", "software", "other")
    assert isinstance(gpu.driver, str)


def test_read_into(gpu):
    mesh = dressed_torus()
    kept = gpu.smooth(mesh, keep=True)
    assert kept.size == (mesh.vertex_count, mesh.triangle_count) == (kept.vertex_count, kept.triangle_count)
    expected, arrays = kept.numpy(), buffers(mesh)
    # Smoothing leaves them out.
    with pytest.raises(ValueError, match="no tangents"):
        kept.read_into(tangents=arrays.pop("tangents"))
    assert kept.read_into(**arrays) == kept.size
    for name, array in arrays.items():
        count = len(getattr(expected, name))
        np.testing.assert_array_equal(array[:count], getattr(expected, name))
        assert (array[count:] == (77 if array.dtype == np.uint32 else -7)).all()
    signed, flat = np.empty((mesh.triangle_count, 3), np.int32), np.empty(mesh.vertex_count * 3, np.float32)
    size = kept.read_into(indices=signed, positions=flat)
    assert size.triangles == mesh.triangle_count
    np.testing.assert_array_equal(signed, mesh.indices)
    np.testing.assert_array_equal(flat.reshape(-1, 3), expected.positions)


def test_wrong_targets(gpu):
    kept = gpu.smooth(ball(2), keep=True)
    n = kept.vertex_count
    readonly = np.empty((n, 3), np.float32)
    readonly.setflags(write=False)
    with gpu.preview("subtract", ball(2), ball(2, 0.5)) as preview:
        preview.move(moved(0.8))
        for source in (kept, preview):
            for array, kind, message in (
                (
                    np.empty((n - 1, 3), np.float32),
                    ValueError,
                    f"room for {n - 1} rows, but the result needs",
                ),
                (np.empty((n * 9, 3), np.float64), TypeError, "float32"),
                (np.empty((n * 9, 2), np.float32), ValueError, "shape"),
                (np.empty((n * 9, 4), np.float32)[:, :3], ValueError, "packed"),
                (np.empty((3, n * 9), np.float32).T, ValueError, "packed"),
                ([[0, 0, 0]], TypeError, "NumPy array"),
            ):
                with pytest.raises(kind, match=message):
                    source.read_into(positions=array)
            with pytest.raises(ValueError, match="no uvs"):
                source.read_into(uvs=np.empty((n * 9, 2), np.float32))
            with pytest.raises(TypeError, match="uint32 or int32"):
                source.read_into(indices=np.empty((n * 9, 3), np.float32))
        with pytest.raises(ValueError, match="read-only"):
            kept.read_into(positions=readonly)


@pytest.mark.parametrize("operation", ["subtract", "union", "intersect"])
@pytest.mark.parametrize("dressed", [False, True])
def test_preview(gpu, operation, dressed):
    a, b = (dressed_torus(), dressed_torus(32, 16, 5)) if dressed else (torus(), ball(3, 0.8))
    turned = moved(0.2)
    turned[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    with gpu.preview(operation, a, b) as preview:
        for place in (
            moved(0.3),
            moved(0.4, 0.1),
            turned,
            np.diag([-1, 1, 1, 1]) @ moved(0.2),
            moved(0.1, 0, 0, 1.3),
            None,
        ):
            preview.move(place)
            expected = getattr(crater, operation)(a, b if place is None else (b, place))
            same(preview.numpy(), expected, 2e-5 if dressed else 0)
            np.testing.assert_array_equal(
                np.bincount(preview.numpy().operands, minlength=2),
                np.bincount(expected.operands, minlength=2),
            )
            arrays = {
                name: np.empty(
                    (
                        (
                            preview.size.triangles
                            if name in ("indices", "materials")
                            else preview.size.vertices
                        ),
                        *array.shape[1:],
                    ),
                    array.dtype,
                )
                for name, array in buffers(a).items()
            }
            if not dressed:
                arrays = {name: arrays[name] for name in ("positions", "indices")}
            size = preview.read_into(**arrays)
            assert size == preview.size
            same(crater.Mesh(**arrays), expected, 2e-5 if dressed else 0)
            with preview.keep() as kept:
                same(kept.numpy(), expected, 2e-5 if dressed else 0)
                kept.read_into(**arrays)
                same(crater.Mesh(**arrays), expected, 2e-5 if dressed else 0)


def test_preview_away_from_the_mesh(gpu):
    with gpu.preview("intersect", ball(2), ball(2)) as preview:
        preview.move(moved(9))
        assert preview.size.triangles == 0
        assert preview.numpy().triangle_count == 0
        assert preview.keep().numpy().triangle_count == 0


def test_preview_with_a_placed_first_mesh(gpu):
    first = (box(), np.diag([1, 2, 3, 1]))
    with gpu.preview("subtract", first, ball(2)) as preview:
        preview.move(moved(0.3))
        same(preview.numpy(), crater.subtract(first, (ball(2), moved(0.3))))


def test_wrong_previews(gpu):
    with pytest.raises(ValueError, match="union"):
        gpu.preview("add", box(), box())
    with pytest.raises(TypeError):
        gpu.preview("union", box(), (box(), moved()))
    with pytest.raises(crater.OpenMeshError):
        gpu.preview("union", box(), crater.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]))
    with gpu.preview("union", box(), box()) as preview:
        for early in (preview.numpy, preview.keep, preview.read_into, lambda: preview.size):
            with pytest.raises(ValueError, match="move"):
                early()
        with pytest.raises(ValueError):
            preview.move(np.zeros((4, 4)))
    for late in (preview.move, preview.numpy, preview.keep, lambda: preview.size):
        with pytest.raises(crater.CraterError, match="Preview was closed"):
            late()


def test_kept_results_do_not_go_on_silently(gpu):
    kept = gpu.smooth(box(), keep=True)
    for use in (
        lambda: gpu.subtract(kept, box()),
        lambda: gpu.subtract(box(), kept),
        lambda: gpu.union(box(), [kept]),
        lambda: gpu.preview("union", kept, box()),
        lambda: gpu.simplify(kept, ratio=0.5),
        lambda: gpu.repair(kept),
        lambda: gpu.subdivide(kept),
        lambda: gpu.inspect(kept),
        lambda: crater.smooth(kept),
    ):
        with pytest.raises(TypeError, match=r"GpuMesh .*\.numpy\(\)"):
            use()


def test_closed(gpu):
    kept = gpu.smooth(box(), keep=True)
    assert not kept.closed
    kept.close()
    kept.close()
    assert kept.closed
    with pytest.raises(crater.CraterError, match="GpuMesh was closed"):
        kept.numpy()
    numbers = gpu.inspect(box(), keep=True)
    numbers.close()
    with pytest.raises(crater.CraterError, match="this result was closed"):
        numbers.numpy()


def test_closed_gpu(own_gpu):
    kept = own_gpu.smooth(box(), keep=True)
    preview = own_gpu.preview("union", box(), box())
    own_gpu.close()
    own_gpu.close()
    assert own_gpu.closed and "closed" in repr(own_gpu)
    for use in (lambda: own_gpu.smooth(box()), kept.numpy, preview.move):
        with pytest.raises(crater.CraterError, match="Gpu was closed"):
            use()
    kept.close()


def test_lost_gpu(own_gpu):
    kept = own_gpu.smooth(ball(2), keep=True)
    preview = own_gpu.preview("union", ball(2), ball(2))
    preview.move()
    own_gpu._lose()
    for use in (
        lambda: own_gpu.smooth(box()),
        lambda: own_gpu.simplify(ball(2), ratio=0.5),
        lambda: own_gpu.subtract(ball(2), box()),
        lambda: own_gpu.repair(ball(2)),
        lambda: own_gpu.inspect(ball(2)),
        kept.numpy,
        preview.move,
        preview.keep,
    ):
        with pytest.raises(crater.GpuLostError, match="new Gpu"):
            use()
    # Others go on.
    with crater.Gpu() as other:
        other.smooth(ball(2))


def test_too_large(gpu):
    with pytest.raises(crater.GpuMemoryError, match="not enough memory"):
        gpu._allocate(2**50)
    # The device goes on.
    same(gpu.smooth(ball(2)), crater.smooth(ball(2)), 1e-6)


def test_no_gpu():
    """Where there is none, as on the servers that run these tests."""
    try:
        crater.Gpu().close()
    except crater.GpuUnavailableError as error:
        assert "work without one" in str(error)
        crater.smooth(ball(2))
    else:
        pytest.skip("there is a GPU")


# Memory


def settled(gpu):
    gc.collect()
    return gpu._buffers()


def test_buffers_go_with_the_objects(own_gpu):
    gpu, mesh = own_gpu, ball(3)
    gpu.smooth(mesh), gpu.simplify(mesh, ratio=0.5), gpu.inspect(mesh), gpu.subtract(mesh, ball(2, 0.5))
    before = settled(gpu)
    kept = gpu.smooth(mesh, keep=True)
    more = settled(gpu)
    del kept
    before, start = settled(gpu), before
    assert before < more and before <= start
    kept = gpu.smooth(mesh, keep=True)
    kept.close()
    assert settled(gpu) == before
    gpu.release(mesh)
    released = settled(gpu)
    assert released < before
    gpu.smooth(mesh), gpu.simplify(mesh, ratio=0.5), gpu.inspect(mesh)
    assert released < settled(gpu) <= before
    del mesh
    assert settled(gpu) <= released


def test_long_loops_do_not_leak(own_gpu):
    gpu, a = own_gpu, ball(3)
    preview = gpu.preview("subtract", a, ball(3, 0.7))
    space = dict(positions=np.empty((9000, 3), np.float32), indices=np.empty((9000, 3), np.uint32))

    def step(i):
        b = crater.Mesh(ball(2).positions * (0.5 + i % 7 / 20), ball(2).indices)
        gpu.subtract(a, (b, moved(0.6)))
        gpu.subtract(a, (b, moved(0.6)), keep=True)
        gpu.simplify(b, ratio=0.5, keep=True)
        gpu.repair(b, keep=True)
        gpu.smooth(b)
        gpu.inspect(b, keep=True)
        preview.move(moved(0.5 + i % 9 / 30))
        preview.read_into(**space)
        preview.keep()

    for i in range(60):
        step(i)
    # The Boolean engine remembers a number of recent meshes, so this is full now.
    before = settled(gpu)
    for i in range(60, 160):
        step(i)
    assert settled(gpu) <= before + 5


def test_threads(gpu):
    a, problems = ball(3), []
    places = [moved(0.3 + i / 20) for i in range(8)]
    expected = [crater.subtract(a, (ball(2, 0.6), place)) for place in places]
    smoothed = crater.smooth(a)
    preview = gpu.preview("subtract", a, ball(2, 0.6))

    def work(i):
        try:
            b = ball(2, 0.6)
            for _ in range(6):
                same(gpu.subtract(a, (b, places[i])), expected[i])
                same(crater.subtract(a, (b, places[i])), expected[i])
                same(gpu.smooth(a, keep=True).numpy(), smoothed, 1e-6)
                preview.move(places[i])
                preview.numpy()
                gpu.simplify(b, ratio=0.5)
        except BaseException as error:
            problems.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [thread.start() for thread in threads]
    [thread.join(120) for thread in threads]
    assert not any(thread.is_alive() for thread in threads), "stuck"
    assert not problems, problems
