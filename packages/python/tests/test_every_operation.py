"""Every operation: the GPU against the CPU, and what stays on the GPU against both."""

import dataclasses

import numpy as np
import pytest
from cases import CASES, call
from shapes import same, soup

import crater

ON_GPU = [name for name in CASES if hasattr(crater.Gpu, name) and name != "move_vertices"]
ON_CPU = [name for name in CASES if not hasattr(crater.Gpu, name)]

# The GPU has 32 bits for a number, and may order what it finds in another way.
TOLERANCE = {"smooth": 1e-5, "deform": 1e-3, "align": 2e-4, "curvature": 2e-2, "oriented_box": 1e-4}
UNORDERED = {"collisions", "edges", "sharp_edges", "outliers"}
SAME_SOLID = {
    "boolean_chain", "convex_hull", "field_boolean", "level_set", "minkowski_difference", "minkowski_sum", "simplify",
}  # fmt: skip


def alike(a, b, name: str, tolerance: float, where: str = "") -> None:
    if isinstance(a, crater.Mesh):
        if name in SAME_SOLID:
            one, two = crater.inspect(a), crater.inspect(b)
            assert one.closed == two.closed, where
            assert two.volume == pytest.approx(one.volume, rel=2e-2), where
            np.testing.assert_allclose(one.max, two.max, atol=1e-2, err_msg=where)
            return
        assert a.vertex_count == b.vertex_count, where
        np.testing.assert_allclose(soup(a), soup(b), rtol=0, atol=tolerance, err_msg=where)
    elif dataclasses.is_dataclass(a):
        assert type(a) is type(b), where
        for field in dataclasses.fields(a):
            alike(getattr(a, field.name), getattr(b, field.name), name, tolerance, f"{where}.{field.name}")
    elif isinstance(a, np.ndarray):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), where
        if name in UNORDERED and a.ndim > 1 and a.size:
            a, b = (np.sort(x.reshape(len(x), 2, -1).view(), 1) if x.dtype.kind == "f" else x for x in (a, b))
            a, b = (x.reshape(len(x), -1) for x in (a, b))
            a, b = (x[np.lexsort(np.round(x, 4).T)] for x in (a, b))
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance, err_msg=where)
        else:
            np.testing.assert_array_equal(a, b, err_msg=where)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (one, two) in enumerate(zip(a, b, strict=True)):
            alike(one, two, name, tolerance, f"{where}[{i}]")
    elif isinstance(a, float):
        assert b == pytest.approx(a, rel=tolerance, abs=tolerance, nan_ok=True), where
    else:
        assert a == b, where


def settle(want, got, name: str) -> None:
    """Where two answers are right, the GPU may give the other one."""
    if getattr(want, "kinds" if name == "curvature" else "triangles", None) is None:
        return
    if name == "closest_points":
        points = CASES[name][0][1]
    elif name == "distance_field":
        axes = [np.linspace(*ends) for ends in zip(want.min, want.max, want.values.shape, strict=True)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    elif name == "curvature":
        # Between a bump and a saddle.
        flat = np.abs(want.gaussian) < 0.02
        got.kinds[flat] = want.kinds[flat]
        return
    else:
        return
    mesh = CASES[name][0][0]
    a, b = want.triangles.ravel(), got.triangles.ravel()
    for i in np.flatnonzero(a != b):
        both = [crater.Mesh(mesh.positions, mesh.indices[[t]]) for t in (a[i], b[i])]
        one, two = (float(crater.closest_points(m, points[[i]]).distances[0]) for m in both)
        assert one == pytest.approx(two, abs=1e-6)
        got.triangles[np.unravel_index(i, got.triangles.shape)] = a[i]
        if name == "closest_points":
            np.testing.assert_allclose(got.points[i], want.points[i], atol=1e-4)
            got.points[i] = want.points[i]


def back(found):
    """Everything that is on the GPU, in ordinary memory."""
    if isinstance(found, (crater.GpuMesh, crater.GpuArray, crater.GpuResult)):
        assert not found.closed
        return found.numpy()
    if isinstance(found, list):
        return [back(one) for one in found]
    if dataclasses.is_dataclass(found):
        fields = dataclasses.fields(found)
        return type(found)(**{field.name: back(getattr(found, field.name)) for field in fields})
    return found


@pytest.mark.parametrize("name", ON_GPU)
def test_gpu(gpu, name):
    want = call(crater, name)
    tolerance = TOLERANCE.get(name, 2e-6)
    got = call(gpu, name)
    settle(want, got, name)
    alike(want, got, name, tolerance)
    kept = call(gpu, name, keep=True)
    assert not isinstance(kept, (crater.Mesh, np.ndarray))
    got = back(kept)
    if name in {"subtract", "union", "intersect"}:
        # Both sides of the cut have their own vertices there.
        assert got.vertex_count > want.vertex_count
        same(want, got)
        return
    settle(want, got, name)
    alike(want, got, name, tolerance)


def test_ply(gpu, tmp_path):
    import io

    for mesh in (CASES["smooth"][0][0], CASES["weld"][0][0]):
        want = io.BytesIO()
        crater.write_mesh(mesh, want, format="ply")
        with gpu.to_ply(mesh, keep=True) as kept:
            assert gpu.to_ply(mesh) == want.getvalue() == kept.numpy().tobytes()
            assert kept.uploaded == (mesh.normals is not None)


@pytest.mark.parametrize("name", ON_CPU)
def test_cpu_only(gpu, name):
    assert call(crater, name) is not None
    with pytest.raises(AttributeError, match=f"{name} exists on the CPU only: use crater.{name}"):
        getattr(gpu, name)


def test_every_operation_is_repeatable():
    for name in CASES:
        alike(call(crater, name), call(crater, name), "", 0, name)
