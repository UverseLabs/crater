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


def both(run, kept, **settings):
    """The result that stayed, and the one that came back at once."""
    stays = run(kept, keep=True, **settings)
    assert not stays.uploaded
    return stays.numpy(), run(kept, **settings)


def lines(ends):
    """Pieces of lines in an order that does not depend on the vertices."""
    ends = np.asarray(ends)
    turned = np.array([sorted(map(tuple, pair)) for pair in ends]).reshape(-1, 6)
    return turned[np.lexsort(turned.T)]


@pytest.mark.parametrize("connected_by", ["edges", "corners"])
def test_components(gpu, connected_by):
    for name, kept in cuts(gpu):
        expected = crater.components(kept.numpy(), connected_by=connected_by)
        for found in both(gpu.components, kept, connected_by=connected_by):
            assert found.count == expected.count, name
            np.testing.assert_array_equal(found.labels, expected.labels, err_msg=name)
    apart = gpu.subtract(ball(3), (box(1.0), np.diag([0.2, 4, 4, 1])), keep=True)
    assert gpu.components(apart).count == 2


def test_edges(gpu):
    for name, kept in cuts(gpu):
        mesh = kept.numpy()
        expected = lines(crater.edges(mesh))
        for found in both(gpu.edges, kept):
            assert found.shape[1:] == (2, 3)
            np.testing.assert_array_equal(lines(found), expected, err_msg=name)
        for angle in (3, 30, 80):
            expected = lines(crater.sharp_edges(mesh, angle=angle))
            for found in both(gpu.sharp_edges, kept, angle=angle):
                np.testing.assert_array_equal(lines(found), expected, err_msg=name)


def test_triangle_neighbors(gpu):
    for name, kept in cuts(gpu):
        expected = crater.triangle_neighbors(kept.numpy())
        for found in both(gpu.triangle_neighbors, kept):
            np.testing.assert_array_equal(found, expected, err_msg=name)


@pytest.mark.parametrize("areas", ["voronoi", "barycentric"])
def test_curvature(gpu, areas):
    for name, kept in cuts(gpu):
        expected = gpu.curvature(kept.numpy(), areas=areas)
        for found in both(gpu.curvature, kept, areas=areas):
            for part in ("mean", "gaussian", "min", "max"):
                own, other = getattr(found, part), getattr(expected, part)
                assert own.shape == (kept.vertex_count,)
                np.testing.assert_allclose(own[used(kept)], other, 1e-3, 1e-2, err_msg=f"{name} {part}")
    with pytest.raises(crater.CraterError, match=r"details .*\.numpy\(\)"):
        gpu.curvature(kept, details=True)


def test_split(gpu):
    point, normal = (0.05, 0.02, 0.03), (0.3, 0.5, 1)
    for name, kept in cuts(gpu):
        if name in ("dressed", "uploaded"):
            with pytest.raises(crater.CraterError, match=r"nothing but positions.*\.numpy\(\)"):
                gpu.split(kept, point, normal, cap=False)
            continue
        expected = crater.split(kept.numpy(), point, normal, cap=False)
        stays = gpu.split(kept, point, normal, cap=False, keep=True)
        found = gpu.split(kept, point, normal, cap=False)
        for side in ("front", "back"):
            own = getattr(stays, side)
            assert isinstance(own, crater.GpuMesh) and not own.uploaded
            for half in (own.numpy(), getattr(found, side)):
                same(half, getattr(expected, side), 1e-5)
            # And on it goes.
            assert gpu.components(own).count >= 1
    whole = gpu.smooth(ball(3), keep=True)
    past = gpu.split(whole, (0, 0, 9), (0, 0, 1), cap=False)
    assert past.front is None
    same(past.back, whole.numpy())
    with pytest.raises(ValueError, match=r"cap=False.*\.numpy\(\)"):
        gpu.split(whole, point, normal)
    touching = gpu.subdivide(box(), smooth=False, keep=True)
    with pytest.raises(crater.CraterError, match=r"plane .*\.numpy\(\)"):
        gpu.split(touching, (0, 0, 0.5), (0, 0, 1), cap=False)


def test_collapsed_triangles(gpu):
    """They are no triangles for an operation, but keep their number."""
    mesh = ball(3)
    a, b, c = mesh.indices[:40].T
    odd = np.concatenate([np.stack([a, b, a], 1), mesh.indices, [[7, 7, 7]]])
    kept = gpu.merge([crater.Mesh(mesh.positions, odd)], keep=True).mesh
    whole = kept.numpy()
    assert kept.triangle_count == whole.triangle_count == len(odd)
    for name in ("components", "edges", "triangle_neighbors", "face_normals", "smooth"):
        found, expected = getattr(gpu, name)(kept), getattr(crater, name)(whole)
        if name == "components":
            assert found.count == expected.count == 1
            found, expected = found.labels, expected.labels
        elif name == "edges":
            found, expected = lines(found), lines(expected)
        elif name == "smooth":
            found, expected = found.positions, expected.positions
        np.testing.assert_allclose(found, expected, atol=1e-5, err_msg=name)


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
    names = ("smooth", "vertex_normals", "face_normals", "components", "edges", "curvature")
    for name in names:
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
