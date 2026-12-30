"""What the engine tells about its results: where they come from, and its reports."""

import dataclasses
import io
import threading

import engine
import numpy as np
import pytest
from cases import AT, CASES, CLOUD, CROSSED, LUMP, SHEET, SMALL, SQUARE, A, call
from shapes import dressed_torus, moved, without
from test_every_operation import TOLERANCE, alike, settle

import crater

ON_GPU = [name for name in CASES if hasattr(crater.Gpu, name)]
WHERE = [(name, None) for name in CASES] + [
    pytest.param(name, "gpu", marks=pytest.mark.gpu, id=f"{name}-gpu") for name in ON_GPU
]

# Their vertices are elsewhere than on the meshes that went in.
MOVES = {"deform", "move_vertices", "offset", "smooth", "remesh", "simplify", "subdivide", "thicken"}
# New shapes come from nothing.
SHAPES_MADE = {"box", "sphere", "plane", "cylinder", "cone", "capsule", "torus", "tube", "extrude", "revolve"}
ENGINE_NAMES = {"minkowski_sum": "minkowski", "minkowski_difference": "minkowski", "slice_layers": "slice"}
FLAT = [(0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 0)]
GEAR = LUMP.transformed(moved(0.02, 0.01))
OBJ = b"mtllib a.mtl\nv 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0 0\nvn 0 0 1\nusemtl red\nf 1/1/1 2/1/1 4/1/1 3/1/1\ncurv 1 2\n"
PLY = b"""ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float quality
element face 1
property list uchar int vertex_indices
element extra 1
property int a
end_header
0 0 0 1
1 0 0 1
0 1 0 1
3 0 1 2
7
"""


def write_and_read(kind):
    file = io.BytesIO()
    crater.write_mesh(dressed_torus(), file, format=kind)
    return crater.read_mesh(file.getvalue())


# With the cases of all operations, these show every report.
MORE = {
    "points": lambda on: on.align(GEAR, LUMP, method="points"),
    "scaled": lambda on: on.align(GEAR, LUMP, method="scaled"),
    "fit scaled": lambda on: on.fit_points(CLOUD, CLOUD * 2, scale=True),
    "both scaled": lambda on: on.align_points(GEAR, LUMP, scale=True),
    "square": lambda on: on.triangulate(SQUARE),
    "holes": lambda on: on.triangulate(SQUARE, [[(1, 1), (2, 1), (2, 2)]], lines=[[(3, 1), (3, 3)]]),
    "exact path": lambda on: on.geodesic_path(A, 0, 9),
    "tight box": lambda on: on.oriented_box(LUMP, tight=True),
    "flat box": lambda on: on.oriented_box(FLAT),
    "tight flat box": lambda on: on.oriented_box(FLAT, tight=True),
    "radius": lambda on: on.outliers(CLOUD, distance=0.5, neighbors=2),
    "shell": lambda on: on.outer_shell(CROSSED, fill="winding"),
    "flat hull": lambda on: on.convex_hull([(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    "open": lambda on: on.measure(SHEET),
    "open parts": lambda on: on.measure(crater.merge([A, without(A, range(40))]).mesh),
    "ply": lambda _: write_and_read("ply"),
    "obj": lambda _: write_and_read("obj"),
    "odd obj": lambda _: crater.read_mesh(OBJ),
    "odd ply": lambda _: crater.read_mesh(PLY),
}


@pytest.fixture
def on(request, where):
    return request.getfixturevalue("gpu") if where else crater


def meshes_in(value) -> list[crater.Mesh]:
    if isinstance(value, crater.Mesh):
        return [value]
    if dataclasses.is_dataclass(value):
        return [mesh for part in dataclasses.fields(value) for mesh in meshes_in(getattr(value, part.name))]
    return [mesh for one in value for mesh in meshes_in(one)] if isinstance(value, (list, tuple)) else []


def operands(value) -> list[np.ndarray]:
    """The corners of the triangles of every mesh that went in, in its place."""
    if isinstance(value, crater.Mesh):
        return [value.positions[value.indices]]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], crater.Mesh):
        if isinstance(value[1], np.ndarray) and value[1].shape == (4, 4):
            return [value[0].transformed(value[1]).positions[value[0].indices]]
    return [one for part in value for one in operands(part)] if isinstance(value, (list, tuple)) else []


@pytest.mark.parametrize(("name", "where"), WHERE)
def test_every_operation(name, where, on):
    want = call(on, name)
    with crater.details() as calls:
        got = call(on, name)
    settle(want, got, name)
    alike(want, got, name, TOLERANCE.get(name, 1e-5))
    if name in SHAPES_MADE:
        return
    assert calls, "nothing was told"
    assert {one.operation for one in calls} == {ENGINE_NAMES.get(name, name)}
    last, results = calls[-1], meshes_in(got)
    if not last.sources:
        return
    given = operands(CASES[name][0])
    assert len(last.sources) == len(results)
    for source, mesh in zip(last.sources, results, strict=True):
        check(source, mesh, given, name)


def check(source: crater.Source, mesh: crater.Mesh, given: list[np.ndarray], name: str) -> None:
    """The triangles exist, and every vertex is where its source says."""
    assert len(source.triangles) == mesh.triangle_count
    which = np.zeros(mesh.triangle_count, int) if source.meshes is None else source.meshes.astype(int)
    known = source.triangles >= 0
    counts = np.array([len(corners) for corners in given])
    assert (source.triangles[known] < counts[which[known]]).all()
    if source.vertices is None:
        return
    own = source.vertices
    assert len(own.vertices) == len(own.triangles) == len(own.weights) == mesh.vertex_count
    on_one = own.triangles >= 0
    np.testing.assert_allclose(own.weights[on_one].sum(1), 1, atol=1e-5)
    if name in MOVES:
        return
    which = np.zeros(mesh.vertex_count, int) if own.meshes is None else own.meshes.astype(int)
    for number, corners in enumerate(given):
        here = on_one & (which == number)
        places = (corners[own.triangles[here]] * own.weights[here][..., None]).sum(1)
        np.testing.assert_allclose(places, mesh.positions[here], atol=2e-5)


def test_a_boolean_knows_its_triangles():
    with crater.details() as calls:
        result = crater.subtract(A, (SMALL, AT))
    source = calls[0].source
    np.testing.assert_array_equal(source.meshes, result.operands)
    # Each triangle lies in the plane of the one that it is a part of.
    meshes = [A, SMALL.transformed(AT)]
    for number, mesh in enumerate(meshes):
        own = result.operands == number
        corners = mesh.positions[mesh.indices[source.triangles[own]]].astype(float)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        away = ((result.positions[result.indices[own]] - corners[:, :1]) * normals[:, None]).sum(-1)
        assert np.abs(away).max() < 1e-5


@pytest.mark.parametrize("where", [None, pytest.param("gpu", marks=pytest.mark.gpu)])
def test_a_chain_goes_back_to_the_first_meshes(where, on):
    with crater.details() as calls:
        result = call(on, "boolean_chain")
    np.testing.assert_array_equal(calls[-1].source.meshes, result.operands)
    assert set(np.unique(result.operands)) == {0, 1, 2}


def test_reports_have_the_numbers_of_rust():
    with crater.details() as calls:
        small = crater.simplify(A, ratio=0.5)
    report = calls[0].report("MeshSimplifyReport")
    assert report.type == "MeshSimplifyReport"
    assert report.achieved_triangle_count == small.triangle_count
    assert report.as_dict()["achieved_triangle_count"] == small.triangle_count
    assert "achieved_triangle_count" in dir(report)
    assert repr(report).startswith("MeshSimplifyReport(")
    with pytest.raises(AttributeError, match="MeshSimplifyReport has no colour"):
        _ = report.colour
    with pytest.raises(ValueError, match="simplify has no Other"):
        calls[0].report("Other")


def seen_fields(on) -> set[tuple[str, str]]:
    seen = set()

    def walk(value):
        if isinstance(value, crater.Report):
            for name in value.as_dict():
                seen.add((value.type, name))
                walk(getattr(value, name))
        elif isinstance(value, list):
            for one in value:
                walk(one)

    shows = [lambda on, name=name: call(on, name) for name in CASES if hasattr(on, name)]
    names = {"exact path"} if on is not crater else set()
    shows += [show for name, show in MORE.items() if name not in names]
    for show in shows:
        with crater.details() as calls:
            try:
                show(on)
            except AttributeError:
                # The module has it, and the GPU does not.
                assert on is not crater
        for one in calls:
            walk(one.reports)
    return seen


# The bindings never ask for them.
NEVER = {
    # The hull of points on a line is an error.
    ("ConvexHull3dGeometry", "point"),
    ("ConvexHull3dGeometry", "segment"),
    # A grid always stands around the mesh, with a padding.
    ("DistanceMapDomain", "max"),
    ("DistanceMapDomain", "min"),
    # Asked only for solids that have an answer.
    ("SignedSeparation", "reason"),
}
SHAPES = {("Known", "known"), ("Known", "values"), ("Rows", "offsets"), ("Rows", "values")}


def test_many_matrices_are_one_array():
    with crater.details() as calls:
        crater.align_points(GEAR, LUMP)
    (own, *_) = calls[0].reports
    turns = own.candidates.transform
    assert isinstance(turns, np.ndarray)
    assert turns.shape == (len(own.candidates.candidate_index), 4, 4)
    assert np.array_equal(turns[:, 3], np.tile([0, 0, 0, 1], (len(turns), 1)))


def test_every_field_arrives(gpu):
    seen = seen_fields(crater) | seen_fields(gpu)
    assert seen - SHAPES - engine.told() == set(), "scripts/reports.py does not know these"
    assert engine.told() - seen == NEVER


@pytest.mark.gpu
def test_kept_results(gpu):
    with crater.details() as calls:
        kept = gpu.subtract(A, (SMALL, AT), keep=True)
    # The place of each triangle is known only on the CPU.
    assert kept.uploaded
    assert len(calls[0].source.triangles) == kept.triangle_count
    smooth = gpu.smooth(A, keep=True)
    with crater.details(), pytest.raises(ValueError, match=r"Copy it first with \.numpy"):
        gpu.vertex_normals(smooth)


def test_only_inside_and_only_here():
    with crater.details() as outer:
        crater.flip(A)
        with crater.details() as inner:
            crater.flip(A)
        thread = threading.Thread(target=crater.flip, args=(A,))
        thread.start()
        thread.join()
    crater.flip(A)
    assert (len(outer), len(inner)) == (1, 1)


def test_an_error_leaves_nothing_behind():
    with crater.details() as calls:
        with pytest.raises(crater.OpenMeshError):
            crater.subtract(SHEET, SMALL)
        crater.flip(A)
    assert [one.operation for one in calls] == ["flip"]
    assert len(calls[0].sources) == 1


def test_threads_do_not_mix():
    wrong = []

    def work(ratio):
        with crater.details() as calls:
            small = crater.simplify(A, ratio=ratio)
        if calls[0].report("MeshSimplifyReport").achieved_triangle_count != small.triangle_count:
            wrong.append(ratio)

    threads = [threading.Thread(target=work, args=(0.2 + i / 20,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
