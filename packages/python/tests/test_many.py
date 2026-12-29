"""Many meshes at once, and meshes that move without leaving the GPU."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from cases import CASES, CLOUD, call
from shapes import ball, box, dressed_torus, torus
from test_every_operation import ON_GPU, TOLERANCE, alike, settle

import crater

pytestmark = pytest.mark.gpu

# These take one mesh and wait for the GPU together.
TOGETHER = {
    "smooth": {"iterations": 3},
    "vertex_normals": {"weights": "angle"},
    "face_normals": {},
    "components": {},
    "curvature": {},
    "segment": {},
    "sharp_edges": {},
    "sample_surface": {"count": 50},
}
SHAPES = [ball(2), box(), torus(), dressed_torus(), ball(3), box(0.3), torus()]


def test_the_list_is_complete():
    from crater._run import TOGETHER as known

    asked = {"raycast", "closest_points", "contains", "signed_distances", "geodesic_distances"}
    assert known == set(TOGETHER) | asked


@pytest.mark.parametrize("name", TOGETHER)
@pytest.mark.parametrize("keep", [False, True])
def test_together(gpu, name, keep):
    options, method = TOGETHER[name], getattr(gpu, name)
    want = [method(mesh, **options) for mesh in SHAPES]
    got = gpu.many(method, SHAPES, keep=keep, **options)
    assert len(got) == len(want)
    for one, two in zip(want, got, strict=True):
        alike(one, two.numpy() if keep else two, name, 1e-6)


@pytest.mark.parametrize("keep", [False, True])
def test_questions_together(gpu, keep):
    points = [CLOUD[: 5 + i] for i in range(len(SHAPES))]
    calls = {
        "raycast": [(mesh, own * 2, -own) for mesh, own in zip(SHAPES, points, strict=True)],
        "closest_points": list(zip(SHAPES, points, strict=True)),
        "contains": list(zip(SHAPES, points, strict=True)),
        "signed_distances": list(zip(SHAPES, points, strict=True)),
        "geodesic_distances": [(mesh, [i]) for i, mesh in enumerate(SHAPES)],
    }
    for name, own in calls.items():
        method = getattr(gpu, name)
        got = gpu.many(method, own, keep=keep)
        for one, two in zip(own, got, strict=True):
            alike(method(*one), two.numpy() if keep else two, name, 1e-6)


@pytest.mark.parametrize("name", ON_GPU)
def test_every_operation_at_the_same_time(gpu, name):
    """Eight threads with the same meshes get what one gets."""
    args, options = CASES[name]
    want = call(gpu, name)
    for got in gpu.many(getattr(gpu, name), [args] * 8, **options):
        settle(want, got, name)
        alike(want, got, name, TOLERANCE.get(name, 1e-5))


def test_all_operations_mixed(gpu):
    """Different operations share what the GPU holds for a mesh."""
    names = ON_GPU * 2
    want = {name: call(gpu, name) for name in ON_GPU}
    with ThreadPoolExecutor(8) as pool:
        for name, got in zip(names, pool.map(lambda name: call(gpu, name), names), strict=True):
            settle(want[name], got, name)
            alike(want[name], got, name, TOLERANCE.get(name, 1e-5))


def test_many_and_threads(gpu):
    """Both at once, with the meshes in another order: nobody waits for ever."""
    stop, wrong = threading.Event(), []

    def work(meshes):
        want = [crater.components(mesh).count for mesh in meshes]
        while not stop.is_set():
            if [one.count for one in gpu.many(gpu.components, meshes)] != want:
                wrong.append(meshes)
            gpu.vertex_normals(meshes[0])

    threads = [threading.Thread(target=work, args=(own,)) for own in (SHAPES, SHAPES[::-1], SHAPES[3:])]
    for thread in threads:
        thread.start()
    stop.wait(2)
    stop.set()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads), "stuck"
    assert not wrong


def test_more_than_wait_at_once(gpu):
    meshes = [box(0.5 + i / 1000) for i in range(300)]
    found = gpu.many(gpu.face_normals, meshes)
    assert len(found) == 300
    np.testing.assert_allclose(found[299], crater.face_normals(meshes[299]), atol=1e-6)


def test_many_errors(gpu):
    with pytest.raises(ValueError, match="method of this Gpu"):
        gpu.many(crater.smooth, SHAPES)
    with pytest.raises(ValueError, match="workers"):
        gpu.many(gpu.smooth, SHAPES, workers=0)
    with pytest.raises(TypeError):
        gpu.many(gpu.smooth, [box(), 3])
    with pytest.raises(TypeError):
        gpu.many(gpu.smooth, SHAPES, colour=1)
    with pytest.raises(crater.CraterError, match="4 open edges"):
        gpu.many(gpu.vertex_normals, [box(), crater.plane()], reject=["open"])
    with pytest.raises(crater.OpenMeshError):
        gpu.many(gpu.subtract, [(box(), box(0.5)), (crater.plane(), box(0.5))])
    assert gpu.many(gpu.smooth, []) == []
    # A generator is fine, and one mesh is, too.
    assert len(gpu.many(gpu.inspect, (mesh for mesh in SHAPES))) == len(SHAPES)
    assert gpu.many(gpu.inspect, [box()])[0].closed


def test_details_of_many(gpu):
    with crater.details() as calls:
        gpu.many(gpu.components, SHAPES)
        gpu.many(gpu.smooth, SHAPES)
    assert len(calls) == 2 * len(SHAPES)


def test_move_on_the_gpu(gpu):
    mesh, points = dressed_torus(), CLOUD * 2
    current, positions = mesh, mesh.positions
    for step in range(4):
        # From a kept mesh, from numbers on the GPU, and from an array.
        smooth = gpu.smooth(mesh, iterations=step + 1, keep=True)
        want = crater.move_vertices(mesh, smooth.numpy().positions)
        if step == 2:
            normals = gpu.vertex_normals(mesh, keep=True)
            current, want = gpu.move_vertices(current, normals), crater.move_vertices(mesh, normals.numpy())
        elif step == 3:
            current, want = (
                gpu.move_vertices(current, positions * 2),
                crater.move_vertices(mesh, positions * 2),
            )
        else:
            current = gpu.move_vertices(current, smooth)
        assert isinstance(current, crater.GpuMesh)
        assert not current.uploaded
        alike(want, current.numpy(), "move_vertices", 1e-6)
        assert (current.numpy().uvs == mesh.uvs).all()
        for name, args in ("raycast", (points, -points)), ("closest_points", (points,)):
            one = getattr(crater, name)(want, *args)
            for keep in (False, True):
                two = getattr(gpu, name)(current, *args, keep=keep)
                two = two.numpy() if keep else two
                same = one.triangles == two.triangles
                np.testing.assert_allclose(one.distances, two.distances, rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(one.points, two.points, atol=1e-4)
                assert same.mean() > 0.9
                if name == "raycast":
                    np.testing.assert_allclose(one.normals[same], two.normals[same], atol=1e-4)


def test_a_moved_mesh_goes_on(gpu):
    """It is a mesh on the GPU like all others."""
    mesh = ball(3)
    current = gpu.move_vertices(mesh, gpu.smooth(mesh, keep=True))
    alike(crater.vertex_normals(current.numpy()), gpu.vertex_normals(current), "vertex_normals", 1e-5)
    np.testing.assert_allclose(
        gpu.smooth(current).positions, crater.smooth(current.numpy()).positions, atol=1e-5
    )


def test_kept_answers_stay(gpu):
    """A later move changes nothing about them."""
    mesh = ball(3)
    current = gpu.move_vertices(mesh, mesh.positions * 1.5)
    near = gpu.closest_points(current, CLOUD * 3, keep=True)
    hits = gpu.raycast(current, CLOUD * 3, -CLOUD, keep=True)
    want = gpu.closest_points(current, CLOUD * 3), gpu.raycast(current, CLOUD * 3, -CLOUD)
    gpu.move_vertices(current, mesh.positions * 0.5)
    alike(want[0], near.numpy(), "closest_points", 0)
    alike(want[1], hits.numpy(), "raycast", 0)


def test_move_errors(gpu, own_gpu):
    mesh = ball(3)
    kept = gpu.smooth(mesh, keep=True)
    with pytest.raises(ValueError, match="newest one from move_vertices"):
        gpu.raycast(kept, CLOUD, CLOUD)
    first = gpu.move_vertices(mesh, kept)
    second = gpu.move_vertices(first, kept)
    for use in (lambda: gpu.closest_points(first, CLOUD), lambda: gpu.move_vertices(first, kept)):
        with pytest.raises(ValueError, match="newest"):
            use()
    with pytest.raises(ValueError, match="one position per vertex"):
        gpu.move_vertices(second, gpu.smooth(box(), keep=True))
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        gpu.move_vertices(second, gpu.geodesic_distances(mesh, [0], keep=True))
    # A wrong call does not cost the mesh what it has.
    assert len(gpu.closest_points(second, CLOUD).distances) == len(CLOUD)
    with pytest.raises(ValueError, match="another Gpu"):
        gpu.move_vertices(mesh, own_gpu.smooth(mesh, keep=True))
    with pytest.raises(ValueError, match="finite"):
        gpu.move_vertices(second, np.full_like(mesh.positions, np.nan))
    assert len(gpu.closest_points(second, CLOUD).distances) == len(CLOUD)
    with crater.details(), pytest.raises(ValueError, match="numpy"):
        gpu.move_vertices(mesh, kept)
    kept.close()
    with pytest.raises(crater.CraterError, match="closed"):
        gpu.move_vertices(mesh, kept)


def test_moving_frees_its_memory(gpu):
    mesh, before = ball(4), None
    with gpu.smooth(mesh, keep=True) as smooth:
        current = gpu.move_vertices(mesh, smooth)
        for i in range(40):
            current = gpu.move_vertices(current, smooth)
            gpu.closest_points(current, CLOUD)
            gpu.many(gpu.components, SHAPES)
            if i == 10:
                before = gpu._buffers()
        assert gpu._buffers() <= before + 2
