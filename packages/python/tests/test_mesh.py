import copy
import io
import pickle

import numpy as np
import pytest
from shapes import ball, box, dressed_torus, moved, same, torus

import crater

CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
SIDES = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]


def test_arrays_come_back_as_they_went_in():
    mesh = dressed_torus()
    again = crater.Mesh(
        **{
            name: getattr(mesh, name)
            for name in ("positions", "indices", "normals", "uvs", "colors", "tangents", "materials")
        }
    )
    for name in ("positions", "normals", "uvs", "colors", "tangents"):
        assert getattr(again, name).dtype == np.float32
        np.testing.assert_array_equal(getattr(again, name), getattr(mesh, name))
    assert again.indices.dtype == again.materials.dtype == np.uint32
    assert (again.vertex_count, again.triangle_count) == (len(mesh.positions), len(mesh.indices))
    assert "1152 vertices and 2304 triangles" in repr(mesh)


@pytest.mark.parametrize("kind", [np.float16, np.float32, np.float64, np.int32])
@pytest.mark.parametrize("whole", [np.uint8, np.int32, np.uint32, np.int64, np.uint64])
def test_number_types(kind, whole):
    mesh = crater.Mesh(np.array(CORNERS, kind), np.array(SIDES, whole))
    np.testing.assert_array_equal(mesh.positions, CORNERS)
    np.testing.assert_array_equal(mesh.indices, SIDES)


def test_shapes_and_orders_in_memory():
    points, sides = np.array(CORNERS, np.float32), np.array(SIDES, np.uint32)
    padded = np.zeros((4, 5), np.float32)
    padded[:, :3] = points
    for positions in (
        points.ravel(),
        np.asfortranarray(points),
        padded[:, :3],
        CORNERS,
        points.astype(">f4"),
    ):
        np.testing.assert_array_equal(crater.Mesh(positions, sides).positions, CORNERS)
    np.testing.assert_array_equal(crater.Mesh(points, sides[::-1]).indices, SIDES[::-1])
    assert crater.Mesh(points, sides.ravel()).triangle_count == 4


def test_a_mesh_never_changes():
    points = np.array(CORNERS, np.float32)
    mesh = crater.Mesh(points, SIDES)
    points[0] = 9
    np.testing.assert_array_equal(mesh.positions, CORNERS)
    with pytest.raises(ValueError, match="read-only"):
        mesh.positions[0] = 1
    with pytest.raises(AttributeError):
        mesh.positions = points


def test_arrays_share_memory_and_keep_it():
    mesh = ball(2)
    assert np.shares_memory(mesh.positions, mesh.positions)
    positions, expected = mesh.positions, mesh.positions.copy()
    del mesh
    ball(3)
    np.testing.assert_array_equal(positions, expected)


NAN = [[0, 0, float("nan")], *CORNERS[1:]]
WRONG = [
    (
        dict(positions=np.zeros((4, 2)), indices=SIDES),
        ValueError,
        r"positions must have the shape \(n, 3\), not \(4, 2\)",
    ),
    (dict(positions=np.zeros(4), indices=SIDES), ValueError, r"\(n, 3\), not \(4,\)"),
    (dict(positions=np.zeros((2, 2, 3)), indices=SIDES), ValueError, r"not \(2, 2, 3\)"),
    (dict(positions=NAN, indices=SIDES), ValueError, "vertex 0 contains a non-finite"),
    (dict(positions=[[1e300, 0, 0], *CORNERS[1:]], indices=SIDES), ValueError, "non-finite"),
    (dict(positions="corners", indices=SIDES), TypeError, "positions must be an array of numbers"),
    (dict(positions=None, indices=SIDES), TypeError, "positions must be an array of numbers, not NoneType"),
    (dict(positions=[[0, 0], [1]], indices=SIDES), TypeError, "must be an array of numbers"),
    (dict(positions=np.zeros((4, 3), complex), indices=SIDES), TypeError, "not complex128"),
    (dict(positions=np.zeros((4, 3), bool), indices=SIDES), TypeError, "not bool"),
    (dict(positions=np.zeros((4, 3), object), indices=SIDES), TypeError, "not object"),
    (
        dict(positions=CORNERS, indices=[[0, 1, 4]]),
        ValueError,
        "triangle 0 references vertex 4, but only 4 exist",
    ),
    (dict(positions=CORNERS, indices=[[0, 1, -1]]), ValueError, "indices has the number -1"),
    (dict(positions=CORNERS, indices=[[0, 1, 2**32]]), ValueError, "4294967296"),
    (
        dict(positions=CORNERS, indices=np.array([[0, 1, 2]], float)),
        TypeError,
        "indices must be an array of whole numbers, not float64",
    ),
    (dict(positions=CORNERS, indices=[[0, 1]]), ValueError, r"indices must have the shape \(n, 3\)"),
    (dict(positions=[], indices=[]), ValueError, "no vertices|shape"),
    (dict(positions=np.zeros((0, 3)), indices=np.zeros((0, 3), int)), ValueError, "no vertices"),
    (dict(positions=CORNERS, indices=np.zeros((0, 3), int)), ValueError, "no triangles"),
    (dict(positions=CORNERS, indices=SIDES, normals=CORNERS[:3]), ValueError, "normal"),
    (dict(positions=CORNERS, indices=SIDES, uvs=CORNERS), ValueError, r"uvs must have the shape \(n, 2\)"),
    (dict(positions=CORNERS, indices=SIDES, colors=np.full((4, 4), np.inf)), ValueError, "non-finite"),
    (dict(positions=CORNERS, indices=SIDES, materials=[0, 1]), ValueError, "2 triangle material"),
    (dict(positions=CORNERS, indices=SIDES, materials=[[0], [1], [2], [3]]), ValueError, r"\(n,\)"),
]


@pytest.mark.parametrize("arrays, kind, message", WRONG)
def test_wrong_arrays(arrays, kind, message):
    with pytest.raises(kind, match=message):
        crater.Mesh(**arrays)


def test_transformed():
    mesh = dressed_torus()
    matrix = moved(1, 2, 3, 2)
    place = mesh.transformed(matrix)
    np.testing.assert_allclose(place.positions, mesh.positions * 2 + [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(place.normals, mesh.normals, atol=1e-6)
    stretched = box().transformed(np.diag([1, 2, 3, 1]))
    assert crater.inspect(stretched).volume == pytest.approx(6)
    mirrored = box().transformed(np.diag([-1, 1, 1, 1]))
    assert crater.inspect(mirrored).volume == pytest.approx(1)


@pytest.mark.parametrize(
    "matrix, message",
    [
        (np.eye(3), r"matrix must have the shape \(4, 4\)"),
        (np.zeros((4, 4)), "matrix"),
        (np.full((4, 4), np.nan), "matrix"),
        (np.arange(16).reshape(4, 4), "matrix"),
    ],
)
def test_wrong_matrices(matrix, message):
    with pytest.raises(ValueError, match=message):
        box().transformed(matrix)
    with pytest.raises(ValueError, match=message):
        crater.union(box(), (box(), matrix))


def test_copies():
    mesh = dressed_torus()
    for again in (copy.copy(mesh), copy.deepcopy(mesh), pickle.loads(pickle.dumps(mesh))):
        same(mesh, again)


@pytest.mark.parametrize(
    "format", ["stl", "stl-ascii", "obj", "ply", "ply-ascii", "ply-big-endian", "crater"]
)
def test_files(tmp_path, format):
    mesh = torus()
    file = tmp_path / "ä mesh.dat"
    crater.write_mesh(mesh, file, format=format)
    stream = io.BytesIO()
    crater.write_mesh(mesh, stream, format=format)
    assert stream.getvalue() == file.read_bytes()
    stream.seek(0)
    for source in (file, str(file), file.read_bytes(), stream):
        again = crater.read_mesh(source)
        assert again.triangle_count == mesh.triangle_count
        np.testing.assert_allclose(again.positions[again.indices], mesh.positions[mesh.indices], atol=1e-6)


@pytest.mark.parametrize("ending", ["stl", "obj", "ply", "crater", "STL"])
def test_format_from_the_ending(tmp_path, ending):
    file = tmp_path / f"part.{ending}"
    crater.write_mesh(dressed_torus(), file)
    again = crater.read_mesh(file)
    assert again.triangle_count == dressed_torus().triangle_count
    if ending == "crater":
        same(again, dressed_torus())


def test_wrong_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        crater.read_mesh(tmp_path / "nothing.stl")
    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        crater.write_mesh(box(), tmp_path / "nothing" / "a.stl")
    with pytest.raises(ValueError, match="known format"):
        crater.write_mesh(box(), tmp_path / "a.step")
    with pytest.raises(ValueError, match="stl-ascii"):
        crater.write_mesh(box(), tmp_path / "a.stl", format="step")
    with pytest.raises(TypeError, match="needs format"):
        crater.write_mesh(box(), io.BytesIO())
    with pytest.raises(TypeError):
        crater.read_mesh(5)
    for content in (
        b"",
        b"nothing",
        b"solid x\nfacet normal",
        b"\0" * 100,
        b"ply\nformat ascii 1.0\nelement vertex 9999999999\nend_header\n",
    ):
        with pytest.raises(crater.CraterError):
            crater.read_mesh(content)
    stream = io.BytesIO()
    crater.write_mesh(torus(), stream, format="ply")
    for end in (50, 200, 5000):
        with pytest.raises(crater.CraterError):
            crater.read_mesh(stream.getvalue()[:end])


FIVE = b"v 0 0 0\nv 2 0 0\nv 2 2 0\nv 1 .5 0\nv 0 2 0\nf 1 2 3 4 5\n"


def test_reading_settings():
    stl = io.BytesIO()
    crater.write_mesh(box(), stl, format="stl")
    assert crater.read_mesh(stl.getvalue()).vertex_count == 36
    assert crater.read_mesh(stl.getvalue(), weld=True).vertex_count == 8
    assert crater.inspect(crater.read_mesh(FIVE)).area == pytest.approx(2.5)
    assert crater.inspect(crater.read_mesh(FIVE, polygons="fan")).area != pytest.approx(2.5)
    with pytest.raises(crater.CraterError):
        crater.read_mesh(FIVE, polygons="stop")
    with pytest.raises(ValueError, match="cut, fan, stop"):
        crater.read_mesh(FIVE, polygons="x")
    with pytest.raises(crater.CraterError):
        crater.read_mesh(stl.getvalue() + b"more")
    assert crater.read_mesh(stl.getvalue() + b"more", ignore_trailing=True).triangle_count == 12
    some = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvt 0 0\nf 1/1 2/1 3/1\nf 1 2 4\n"
    assert crater.read_mesh(some).uvs is None
    with pytest.raises(crater.CraterError):
        crater.read_mesh(some, strict=True)
    with pytest.raises(crater.CraterError):
        crater.read_mesh(stl.getvalue(), limits=1e-9)
