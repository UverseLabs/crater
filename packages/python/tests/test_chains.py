"""Results that go from one operation into the next without leaving the GPU."""

import numpy as np
import pytest
from shapes import ball, box, dressed_torus, moved, same, torus

import crater


def cuts(gpu):
    """Kept meshes of every kind."""
    with gpu.preview("subtract", torus(), ball(3)) as preview:
        preview.move(moved(1, 0.1, 0.2))
        yield "preview", preview.keep()
    yield "cut", gpu.subtract(ball(4), (ball(3, 0.6), moved(0.7, 0.2, 0.1)), keep=True)
    yield "several", gpu.subtract(ball(4), [(ball(2), moved(0.8)), (ball(2), moved(-0.8))], keep=True)
    yield "dressed", gpu.subtract(dressed_torus(), (dressed_torus(), moved(0.5, 0.1, 0.3)), keep=True)
    yield "smooth", gpu.smooth(ball(4), keep=True)
    yield "uploaded", gpu.repair(dressed_torus(), keep=True).mesh
    yield "corners", gpu.subdivide(box(), smooth=False, keep=True)


def used(kept):
    """The vertices that ``.numpy()`` returns."""
    indices = np.empty((kept.triangle_count, 3), np.uint32)
    kept.read_into(indices=indices)
    return np.unique(indices)


@pytest.mark.parametrize("settings", [{}, {"iterations": 3, "keep_volume": False, "weights": "distance"}])
def test_smooth(gpu, settings):
    for name, kept in cuts(gpu):
        whole = kept.numpy()
        expected = gpu.smooth(whole, **settings)
        stays = gpu.smooth(kept, keep=True, **settings)
        assert isinstance(stays, crater.GpuMesh) and not stays.uploaded, name
        assert stays.size == kept.size
        for found in (stays.numpy(), gpu.smooth(kept, **settings)):
            assert type(found) is crater.Mesh
            same(found, expected, 2e-4)
            np.testing.assert_allclose(found.positions, expected.positions, atol=1e-5, err_msg=name)
        # The mesh that went in is still what it was.
        same(kept.numpy(), whole)


@pytest.mark.parametrize("weights", ["area", "equal", "angle"])
def test_vertex_normals(gpu, weights):
    for name, kept in cuts(gpu):
        expected = crater.vertex_normals(kept.numpy(), weights=weights)
        stays = gpu.vertex_normals(kept, weights=weights, keep=True)
        assert stays.shape == (kept.vertex_count, 3) and not stays.uploaded, name
        for found in (stays.numpy(), gpu.vertex_normals(kept, weights=weights)):
            tolerance = 1e-3 if weights == "angle" else 0
            np.testing.assert_allclose(found[used(kept)], expected, atol=tolerance, err_msg=name)


def test_face_normals(gpu):
    for name, kept in cuts(gpu):
        expected = crater.face_normals(kept.numpy())
        for found in (gpu.face_normals(kept, keep=True).numpy(), gpu.face_normals(kept)):
            np.testing.assert_array_equal(found, expected, err_msg=name)


def test_long_chain(gpu):
    kept = gpu.subtract(ball(4), (ball(3), moved(0.8)), keep=True)
    for _ in range(4):
        before, kept = kept, gpu.smooth(kept, iterations=2, keep=True)
        before.close()
    expected = gpu.subtract(ball(4), (ball(3), moved(0.8)))
    for _ in range(4):
        expected = gpu.smooth(expected, iterations=2)
    same(kept.numpy(), expected, 1e-5)


def test_what_cannot_go_on(gpu, own_gpu):
    kept = gpu.smooth(box(), keep=True)
    with pytest.raises(ValueError, match=r"another Gpu.*\.numpy\(\)"):
        own_gpu.smooth(kept)
    with pytest.raises(ValueError, match=r"reject .*\.numpy\(\)"):
        gpu.smooth(kept, reject=["open"])
    with pytest.raises(ValueError, match="strength"):
        gpu.smooth(kept, strength=7)
    with pytest.raises(ValueError, match="iterations"):
        gpu.smooth(kept, iterations=-1)
    nothing = gpu.intersect(ball(2), (ball(2), moved(9)), keep=True)
    for name in ("smooth", "vertex_normals", "face_normals"):
        with pytest.raises(crater.CraterError):
            getattr(gpu, name)(nothing)
    kept.close()
    with pytest.raises(crater.CraterError, match="GpuMesh was closed"):
        gpu.smooth(kept)


def test_closed_and_lost(own_gpu):
    kept = own_gpu.smooth(box(), keep=True)
    own_gpu._lose()
    with pytest.raises(crater.GpuLostError):
        own_gpu.smooth(kept)
    own_gpu.close()
    with pytest.raises(crater.CraterError, match="Gpu was closed"):
        own_gpu.smooth(kept)
