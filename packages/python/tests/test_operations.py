"""Every operation with every setting, on the CPU, and where it exists on the
GPU, with the result in NumPy and kept on the GPU."""

import warnings

import numpy as np
import pytest
from shapes import ball, box, dressed_torus, moved, same, torus, without

import crater

OPERATIONS = ("subtract", "union", "intersect")
PLACES = [
    moved(0.4, 0.3, 0.1),
    moved(0.5, 0, 0, 0.7),
    np.diag([1, 0.5, 1.5, 1]),
    np.diag([-1, 1, 1, 1]) @ moved(0.3),
]


def all_modes(gpu, name, *arguments, tolerance=0, **settings):
    """The CPU's result, after comparing it with both of the GPU."""
    on_cpu = getattr(crater, name)(*arguments, **settings)
    same(on_cpu, getattr(gpu, name)(*arguments, **settings), tolerance)
    with getattr(gpu, name)(*arguments, keep=True, **settings) as kept:
        assert isinstance(kept, crater.GpuMesh)
        same(on_cpu, kept.numpy(), tolerance)
    return on_cpu


# Booleans


def test_boolean_volumes():
    a, b = box(), (box(), moved(0.5, 0.25))
    volumes = [crater.inspect(getattr(crater, name)(a, b)) for name in OPERATIONS]
    assert [v.closed for v in volumes] == [True] * 3
    np.testing.assert_allclose([v.volume for v in volumes], [0.625, 1.625, 0.375], rtol=1e-6)


@pytest.mark.parametrize("name", OPERATIONS)
@pytest.mark.parametrize("place", range(len(PLACES)))
@pytest.mark.parametrize("dressed", [False, True])
def test_booleans_on_the_gpu(gpu, name, place, dressed):
    a, b = (dressed_torus(), dressed_torus(32, 16, 5)) if dressed else (torus(), ball(3, 0.8))
    result = all_modes(gpu, name, a, (b, PLACES[place]), tolerance=1e-5 if dressed else 0)
    assert crater.inspect(result).closed
    assert set(result.operands) == {0, 1}


@pytest.mark.parametrize("name", OPERATIONS)
def test_several_operands(gpu, name):
    first, others = ball(3), [(ball(2, 0.6), moved(x)) for x in (-0.8, 0, 0.8)]
    step = first
    for other in others:
        step = getattr(crater, name)(step, other)
    result = all_modes(gpu, name, first, others)
    same(result, step)
    for mode in (crater, gpu):
        operands = getattr(mode, name)(first, others).operands
        assert operands.max() == 3 if name != "intersect" or len(operands) else True
    pair = getattr(crater, name)(first, (ball(2, 0.6), ball(2, 0.4)))
    same(pair, getattr(crater, name)(first, [ball(2, 0.6), ball(2, 0.4)]))


@pytest.mark.parametrize("name", OPERATIONS)
def test_operands_say_where_triangles_come_from(gpu, name):
    """The first mesh is red, and the others are green and blue."""

    def painted(mesh, color):
        return crater.Mesh(mesh.positions, mesh.indices, colors=np.tile([*color, 1], (mesh.vertex_count, 1)))

    colors = np.eye(3)
    others = [
        (painted(ball(2, 0.6), colors[1]), moved(0.8)),
        (painted(ball(2, 0.6), colors[2]), moved(0.7, 0.3)),
    ]
    first = painted(ball(3), colors[0])
    for result in (
        getattr(crater, name)(first, others),
        getattr(gpu, name)(first, others),
        getattr(gpu, name)(first, others, keep=True).numpy(),
    ):
        assert len(result.operands) == result.triangle_count > 0
        np.testing.assert_allclose(
            result.colors[result.indices[:, 0], :3], colors[result.operands], atol=1e-6
        )


def test_nothing_left_and_no_operands(gpu):
    small, big, far = ball(2, 0.3), ball(2), (ball(2), moved(9))
    assert all_modes(gpu, "subtract", small, big).triangle_count == 0
    assert all_modes(gpu, "intersect", small, far).triangle_count == 0
    # An empty result can go on.
    nothing = crater.subtract(small, big)
    same(all_modes(gpu, "union", nothing, small), small)
    same(all_modes(gpu, "union", small, nothing), small)
    same(all_modes(gpu, "subtract", small, nothing), small)
    assert all_modes(gpu, "intersect", small, nothing).triangle_count == 0
    assert all_modes(gpu, "subtract", nothing, small).triangle_count == 0
    for one in (crater.inspect, crater.smooth, crater.repair, gpu.smooth, gpu.inspect):
        with pytest.raises(ValueError, match="no triangles"):
            one(nothing)
    same(all_modes(gpu, "subtract", (small, moved(1)), []), small.transformed(moved(1)))


def test_boolean_settings(gpu):
    a, b = ball(3), ball(3, 0.7)
    holed, place = without(a, [0, 1, 2]), moved(0.8)
    for mode in (crater, gpu):
        with pytest.raises(crater.OpenMeshError, match="The first mesh is not closed: .*allow_open"):
            mode.subtract(holed, b)
        with pytest.raises(crater.OpenMeshError, match="The second mesh"):
            mode.subtract(b, holed)
        with pytest.raises(crater.OpenMeshError, match="Mesh 3"):
            mode.subtract(b, [b, holed])
        for reject in (["open"], ["creases"]):
            with pytest.raises(crater.CraterError):
                mode.subtract(box() if reject == ["creases"] else holed, b, allow_open=True, reject=reject)
        mode.subtract(box(), (b, place), reject=["creases"], crease_angle=100)
        with pytest.raises(ValueError, match="sheets"):
            mode.subtract(a, b, sheets="both")
        with pytest.raises(ValueError, match="open, branching"):
            mode.subtract(a, b, reject=["bad"])
        with pytest.raises(TypeError):
            mode.subtract(a, b, alow_open=True)
    assert all_modes(gpu, "subtract", holed, (b, place), allow_open=True).triangle_count > 0
    sheet = crater.Mesh([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [[0, 1, 2], [0, 2, 3]])
    halves = [all_modes(gpu, name, a, sheet, sheets="others") for name in ("subtract", "intersect")]
    volumes = [crater.inspect(half).volume for half in halves]
    np.testing.assert_allclose(volumes, crater.inspect(a).volume / 2, rtol=1e-3)
    all_modes(gpu, "intersect", sheet, a, sheets="first")


def test_wrong_operands(gpu):
    for mode in (crater, gpu):
        for wrong in (None, 5, "mesh", (box(),) * 2 + (3,), [box(), None], (box(), box(), moved())):
            with pytest.raises((TypeError, ValueError)):
                mode.union(box(), wrong)
        with pytest.raises(TypeError, match="expected a crater.Mesh"):
            mode.smooth(np.zeros((3, 3)))


# Repair


def compare_repairs(gpu, mesh, **settings):
    on_cpu = crater.repair(mesh, **settings)
    for result in (gpu.repair(mesh, **settings), gpu.repair(mesh, keep=True, **settings)):
        for name in ("closed", "holes_filled", "triangles_removed", "triangles_flipped"):
            assert getattr(result, name) == getattr(on_cpu, name), name
        np.testing.assert_array_equal(result.sources, on_cpu.sources)
        np.testing.assert_array_equal(result.vertices, on_cpu.vertices)
        if isinstance(result.mesh, crater.GpuMesh):
            assert result.mesh.uploaded
            same(on_cpu.mesh, result.mesh.numpy())
        else:
            same(on_cpu.mesh, result.mesh)
    return on_cpu


def loose(mesh):
    """Every triangle on its own."""
    corners = mesh.positions[mesh.indices]
    return crater.Mesh(corners.reshape(-1, 3), np.arange(len(corners) * 3))


def test_repair(gpu):
    whole = ball(3)
    wrong = whole.indices.copy()
    wrong[5] = wrong[5][::-1]
    sides = np.concatenate([np.delete(wrong, [100, 101, 300], 0), wrong[7:8]])
    fixed = compare_repairs(gpu, crater.Mesh(whole.positions, sides))
    assert fixed.closed and crater.inspect(fixed.mesh).closed
    assert fixed.triangles_removed == 1 and fixed.triangles_flipped >= 1 and fixed.holes_filled >= 1
    assert crater.inspect(fixed.mesh).volume == pytest.approx(crater.inspect(whole).volume, rel=1e-2)
    # Where triangles and vertices went.
    kept = fixed.sources >= 0
    centers = whole.positions[sides[fixed.sources[kept]]].mean(1)
    np.testing.assert_allclose(fixed.mesh.positions[fixed.mesh.indices[kept]].mean(1), centers, atol=1e-6)
    there = fixed.vertices >= 0
    np.testing.assert_allclose(fixed.mesh.positions[fixed.vertices[there]], whole.positions[there], atol=1e-6)


def test_repair_settings(gpu):
    holed = without(box(), [0, 1])
    curved = without(ball(3), range(40))
    assert compare_repairs(gpu, holed, holes="flat").closed
    none = compare_repairs(gpu, holed, holes="none")
    assert not none.closed and none.holes_filled == 0
    assert compare_repairs(gpu, curved, holes="all").closed
    assert not compare_repairs(gpu, curved, holes="flat").closed
    assert not compare_repairs(gpu, holed, holes="flat", max_hole_edges=3).closed
    with pytest.raises(crater.CraterError):
        crater.repair(curved, holes="flat", strict=True)

    assert compare_repairs(gpu, loose(ball(2))).closed
    # Two halves of a ball, a bit apart.
    whole = ball(3)
    upper = whole.positions[whole.indices].mean(1)[:, 2] > 0
    points = np.concatenate([whole.positions + [0, 0, 0.01], whole.positions])
    apart = crater.Mesh(
        points, np.concatenate([whole.indices[upper], whole.indices[~upper] + whole.vertex_count])
    )
    assert not compare_repairs(gpu, apart, holes="none").closed
    assert not compare_repairs(gpu, apart, holes="none", stitch=0.001).closed
    assert compare_repairs(gpu, apart, holes="none", stitch=0.02).closed
    assert compare_repairs(gpu, loose(box()), holes="none").closed
    compare_repairs(gpu, apart, holes="none", join=False)

    double = crater.Mesh(box().positions, np.concatenate([box().indices, box().indices[:1]]))
    assert compare_repairs(gpu, double).triangles_removed == 1
    assert compare_repairs(gpu, double, holes="none", duplicates="keep").triangles_removed == 0
    with pytest.raises(crater.CraterError):
        crater.repair(double, duplicates="stop")

    materials = np.array([4, 4, 4, 4, 2, 2, 2, 2, 9, 9])
    colored = crater.Mesh(holed.positions, holed.indices, materials=materials)
    found = {}
    for rule in ("common", "lowest"):
        fixed = compare_repairs(gpu, colored, holes="flat", hole_material=rule)
        found[rule] = set(fixed.mesh.materials[fixed.sources < 0])
    assert found["lowest"] == {2} and len(found["common"]) == 1
    assert not compare_repairs(gpu, colored, holes="flat", hole_material="same").closed

    with pytest.raises(crater.CraterError):
        crater.repair(ball(3), limits=1e-9)
    with pytest.raises(crater.CraterError):
        crater.repair(holed, reject=["open"])
    with pytest.raises(crater.CraterError):
        gpu.repair(box(), reject=["creases"], crease_angle=30)
    gpu.repair(box(), reject=["creases"], crease_angle=100)


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(holes="some"), "holes must be one of"),
        (dict(strict=True), "strict needs holes='flat'"),
        (dict(max_hole_edges=5), "max_hole_edges needs"),
        (dict(hole_material="common"), "hole_material needs"),
        (dict(duplicates="keep"), "duplicates='keep' needs"),
        (dict(join=False, stitch=1), "join=False"),
        (dict(stitch=-1), "stitch must be 0"),
        (dict(stitch=float("nan")), "stitch must be 0"),
        (dict(holes="flat", max_hole_edges=2), "3 or more"),
        (dict(duplicates="x"), "remove, keep, stop"),
        (dict(holes="flat", hole_material="x"), "hole_material must be one of common, lowest, same"),
    ],
)
def test_wrong_repairs(gpu, settings, message):
    for mode in (crater, gpu):
        with pytest.raises(ValueError, match=message):
            mode.repair(box(), **settings)


# Simplify


def test_simplify(gpu):
    mesh = ball(4)
    for aim in (dict(ratio=0.25), dict(triangles=768)):
        result = all_modes(gpu, "simplify", mesh, **aim)
        assert abs(result.triangle_count - 768) <= 2
        assert crater.inspect(result).closed
        assert crater.inspect(result).volume == pytest.approx(crater.inspect(mesh).volume, rel=1e-2)
        assert not gpu.simplify(mesh, keep=True, **aim).uploaded


def test_simplify_with_channels(gpu):
    whole = dressed_torus()
    mesh = crater.Mesh(
        whole.positions,
        whole.indices,
        normals=whole.normals,
        uvs=whole.uvs,
        colors=whole.colors,
        materials=np.arange(whole.triangle_count) // 768,
    )
    result = all_modes(gpu, "simplify", mesh, ratio=0.5, tolerance=1e-5)
    assert abs(result.triangle_count - 1152) <= 2
    assert np.all(np.bincount(result.materials) > 100)
    assert np.abs(np.linalg.norm(result.normals, axis=1) - 1).max() < 1e-5
    assert result.colors.shape == (result.vertex_count, 4) and result.uvs.min() >= 0
    assert gpu.simplify(mesh, ratio=0.5, keep=True).uploaded


SIMPLER = [
    dict(keep_borders=False),
    dict(keep_seams=False),
    dict(max_error=1e-7),
    dict(max_turn=1),
    dict(fast=True),
    dict(on_edges=True),
    dict(branching="free"),
    dict(conflicting="free"),
    dict(min_area=1e-2),
    dict(blend=False),
    dict(keep_unused=True),
]


def difficult():
    """Open, with seams, a third triangle at an edge, neighbours that disagree
    and a vertex that nothing uses."""
    mesh = without(dressed_torus(), range(30))
    sides = np.concatenate([mesh.indices, [[*mesh.indices[900][:2], 700]]])
    sides[1000] = sides[1000][::-1]
    rows = np.arange(len(sides))
    n = mesh.vertex_count
    noise = np.random.default_rng(2).uniform(size=(n, 2))
    positions = np.concatenate([mesh.positions, [[9, 9, 9]]])
    return crater.Mesh(positions, sides, uvs=np.concatenate([noise, [[0, 0]]]), materials=rows // 400)


def fins():
    """Three walls that meet in one line."""
    n = 20
    a = np.arange(n * (n + 1)).reshape(n, n + 1)
    quads = np.stack([a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[:-1, 1:], a[1:, :-1], a[1:, 1:]], -1).reshape(
        -1, 3
    )
    i, j = np.divmod(a.ravel(), n + 1)
    walls = [np.stack([i * np.cos(t), i * np.sin(t), j], -1) for t in (0, 2, 4)]
    mesh = crater.Mesh(np.concatenate(walls), np.concatenate([quads + k * a.size for k in range(3)]))
    mesh = crater.repair(mesh, holes="none").mesh
    return crater.Mesh(mesh.positions, mesh.indices, uvs=mesh.positions[:, :2])


@pytest.mark.parametrize("settings", SIMPLER, ids=lambda s: next(iter(s)))
def test_every_simplify_setting_does_something(gpu, settings):
    mesh = fins() if "branching" in settings else difficult()
    usual, other = crater.simplify(mesh, ratio=0.2), crater.simplify(mesh, ratio=0.2, **settings)
    a, b = (
        np.concatenate([m.positions[m.indices].reshape(-1, 9), m.uvs[m.indices].reshape(-1, 6)], 1)
        for m in (usual, other)
    )
    assert (usual.vertex_count, a.shape) != (other.vertex_count, b.shape) or not np.array_equal(a, b)
    # The GPU does the same, or says that it cannot.
    try:
        same(gpu.simplify(mesh, ratio=0.2, **settings), other, 1e-5)
    except crater.CraterError as error:
        assert next(iter(settings)) in str(error)
    except ValueError as error:
        assert next(iter(settings)) in str(error)


@pytest.mark.parametrize("name", ["branching", "conflicting"])
def test_simplify_can_stop(name):
    with pytest.raises(crater.CraterError):
        crater.simplify(difficult(), ratio=0.5, **{name: "stop"})


def test_simplify_says_when_it_did_nothing(gpu):
    # Smoothing folds the thin triangles along the cut.
    cut = crater.subtract(torus(1000, 500), (torus(96, 48), moved(0.5, 0.3, 0.1)))
    folded = crater.smooth(cut, iterations=1)
    for simplify in (crater.simplify, gpu.simplify):
        with pytest.warns(UserWarning, match="left all"):
            assert simplify(folded, ratio=0.5).triangle_count == folded.triangle_count
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            simplify(folded, ratio=1)
            simplify(ball(3), ratio=0.5)


def test_wrong_simplify(gpu):
    for mode in (crater, gpu):
        for settings in ({}, dict(ratio=0.5, triangles=5)):
            with pytest.raises(TypeError, match="either ratio or triangles"):
                mode.simplify(box(), **settings)
        for settings in (dict(ratio=0), dict(ratio=1.5), dict(ratio=float("nan")), dict(triangles=0)):
            with pytest.raises(ValueError):
                mode.simplify(box(), **settings)
    for settings in (
        dict(max_turn=-1),
        dict(max_turn=float("nan")),
        dict(branching="x"),
        dict(max_error=-1),
        dict(min_area=float("inf")),
    ):
        with pytest.raises((ValueError, crater.CraterError)):
            crater.simplify(ball(2), ratio=0.5, **settings)
    with pytest.raises(crater.CraterError):
        crater.simplify(without(ball(2), [0]), ratio=0.5, reject=["open"])
    with pytest.raises(crater.CraterError):
        gpu.simplify(box(), ratio=0.5, reject=["creases"], crease_angle=30)


# Smooth


def rough():
    mesh = without(ball(3), range(25))
    noise = np.random.default_rng(3).normal(scale=0.03, size=mesh.positions.shape)
    return crater.Mesh(mesh.positions + noise, mesh.indices)


SMOOTHER = [
    dict(iterations=3),
    dict(keep_volume=False),
    dict(strength=0.2),
    dict(borders="free"),
    dict(borders="slide"),
    dict(weights="distance"),
    dict(stop_below=5e-2),
]


@pytest.mark.parametrize("settings", [{}, *SMOOTHER], ids=str)
def test_smooth(gpu, settings):
    mesh = rough()
    result = all_modes(gpu, "smooth", mesh, tolerance=1e-6, **settings)
    np.testing.assert_array_equal(result.indices, mesh.indices)
    if not settings:
        assert np.linalg.norm(result.positions, axis=1).std() < np.linalg.norm(mesh.positions, axis=1).std()
    else:
        assert not np.allclose(result.positions, crater.smooth(mesh).positions, atol=1e-7)
    kept = gpu.smooth(mesh, keep=True, **settings)
    assert not kept.uploaded


def test_smooth_where_the_surface_is_wrong(gpu):
    mesh = difficult()
    flat = mesh.positions.copy()
    a, b, c = mesh.indices[600]
    flat[b] = (flat[a] + flat[c]) / 2
    bad = crater.Mesh(flat, mesh.indices)
    usual = crater.smooth(bad).positions
    for name in ("branching", "conflicting", "flat"):
        result = all_modes(gpu, "smooth", bad, tolerance=1e-6, **{name: "free"})
        assert not np.array_equal(result.positions, usual), name
    bend = [
        all_modes(gpu, "smooth", rough(), tolerance=1e-6, borders="slide", max_bend=angle).positions
        for angle in (1, 60)
    ]
    assert not np.array_equal(*bend)


def test_smooth_keeps_channels(gpu):
    mesh = dressed_torus()
    result = all_modes(gpu, "smooth", mesh, tolerance=1e-5)
    np.testing.assert_array_equal(result.uvs, mesh.uvs)
    np.testing.assert_array_equal(result.materials, mesh.materials)
    np.testing.assert_allclose(np.linalg.norm(result.normals, axis=1), 1, atol=1e-5)


def test_wrong_smooth(gpu):
    for mode in (crater, gpu):
        for settings in (
            dict(strength=0),
            dict(strength=2),
            dict(borders="x"),
            dict(iterations=-1),
            dict(weights="x"),
        ):
            with pytest.raises(ValueError):
                mode.smooth(box(), **settings)
        with pytest.raises(ValueError, match="max_bend must be 0 to 90"):
            mode.smooth(box(), max_bend=100, borders="slide")
        with pytest.raises(crater.CraterError):
            mode.smooth(box(), reject=["creases"], crease_angle=30)


# Inspect


def test_inspect(gpu):
    for mesh in (box(), ball(4), torus(), without(ball(3), range(9)), difficult()):
        a, b = crater.inspect(mesh), gpu.inspect(mesh)
        for name in (
            "triangles",
            "closed",
            "open_edges",
            "non_manifold_edges",
            "flipped_edges",
            "min",
            "max",
        ):
            assert getattr(a, name) == getattr(b, name), name
        assert (b.area, b.volume) == pytest.approx((a.area, a.volume), rel=1e-6)
        with gpu.inspect(mesh, keep=True) as kept:
            assert kept.numpy().area == b.area
            area, more_area, volume, more_volume = kept.arrays["values"].numpy().astype(float)
        assert (area + more_area, volume + more_volume) == pytest.approx((a.area, a.volume), rel=1e-6)
    found = crater.inspect(box(2))
    assert (found.triangles, found.closed, found.min, found.max) == (12, True, (-1, -1, -1), (1, 1, 1))
    assert (found.area, found.volume) == (24, 8)
    bad = crater.inspect(difficult())
    assert not bad.closed and bad.open_edges > 0 and bad.non_manifold_edges > 0 and bad.flipped_edges > 0
