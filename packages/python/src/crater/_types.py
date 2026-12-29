"""Results, and the names of what the functions take."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, NamedTuple, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt

from ._crater import GpuMesh, Mesh

Matrix: TypeAlias = npt.ArrayLike
"""Four rows of four numbers, with the movement in the last column."""
Operand: TypeAlias = "Mesh | tuple[Mesh, Matrix]"
Operands: TypeAlias = "Operand | Sequence[Operand]"

Operation: TypeAlias = Literal["union", "subtract", "intersect"]
Defect: TypeAlias = Literal[
    "open",
    "branching",
    "conflicting",
    "flat",
    "duplicate",
    "pinched",
    "unused",
    "separate",
    "crossing",
    "creases",
    "materials",
]
Constraint: TypeAlias = Literal["fixed", "free", "slide"]
Policy: TypeAlias = Literal["fixed", "free", "stop"]
Format: TypeAlias = Literal["stl", "stl-ascii", "obj", "ply", "ply-ascii", "ply-big-endian", "crater"]

Floats: TypeAlias = npt.NDArray[np.float32]
Doubles: TypeAlias = npt.NDArray[np.float64]
Ints: TypeAlias = npt.NDArray[np.int32]
Uints: TypeAlias = npt.NDArray[np.uint32]
Bytes: TypeAlias = npt.NDArray[np.uint8]
Flags: TypeAlias = npt.NDArray[np.bool_]

Points: TypeAlias = "npt.ArrayLike | Mesh"
"""(n, 3) numbers, or a mesh for its vertices."""

M = TypeVar("M", Mesh, GpuMesh)
T = TypeVar("T")


class BooleanStep(NamedTuple):
    """One step of ``boolean_chain``. A plain tuple works, too."""

    operation: Operation
    mesh: Operand
    sheet: bool = False
    """The mesh is an open surface, and the space behind it counts as its inside."""


class Size(NamedTuple):
    """How much of the arrays a result fills."""

    vertices: int
    triangles: int


@dataclass(frozen=True, eq=False)
class MeshReport:
    """What ``inspect`` finds."""

    triangles: int
    closed: bool
    """Closed, and every triangle agrees with its neighbours about the outside."""
    open_edges: int
    """Edges with one triangle."""
    non_manifold_edges: int
    """Edges with more than two triangles."""
    flipped_edges: int
    """Edges whose two triangles disagree about which side is outside."""
    area: float
    volume: float
    """Meaningful when ``closed``."""
    min: tuple[float, float, float]
    max: tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class RepairResult(Generic[M]):
    """What ``repair`` returns."""

    mesh: M
    """The repaired shape, one vertex per position. Normals, UVs and colours are not kept."""
    closed: bool
    holes_filled: int
    triangles_removed: int
    triangles_flipped: int
    sources: npt.NDArray[np.int32]
    """For every triangle the one of the input, or -1 where a hole was filled."""
    vertices: npt.NDArray[np.int32]
    """For every vertex of the input the one in the result, or -1 when it is gone."""


@dataclass(frozen=True, eq=False)
class MergeResult(Generic[M]):
    """What ``merge`` returns."""

    mesh: M
    vertex_starts: Uints
    """The first vertex of each of the old meshes."""
    triangle_starts: Uints
    """The first triangle of each of the old meshes."""


@dataclass(frozen=True, eq=False)
class OffsetResult(Generic[M]):
    """What ``offset`` and ``thicken`` return."""

    mesh: M
    crossings: Uints
    """Pairs of triangles that cut each other in the result, (n, 2). Empty when it is clean."""
    crossing_kinds: Bytes
    """For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a corner overlap,
    3 neighbours at an edge are folded onto each other, 4 they lie on each other, 255 only their
    boxes touch."""


@dataclass(frozen=True, eq=False)
class OrientResult(Generic[M]):
    """What ``orient`` returns."""

    mesh: M
    flipped: int
    """How many triangles were turned."""


@dataclass(frozen=True, eq=False)
class DeformResult(Generic[M]):
    """What ``deform`` returns."""

    mesh: M
    converged: bool


@dataclass(frozen=True, eq=False)
class SplitResult(Generic[M]):
    """What ``split`` returns. A side where nothing is left is ``None``."""

    front: M | None
    """The part that the normal points to."""
    back: M | None


@dataclass(frozen=True, eq=False)
class ImprintResult:
    """A mesh with new edges in it."""

    mesh: Mesh
    sources: Uints
    """The triangle of the old mesh that each new one is a piece of."""
    edges: Doubles
    """Both ends of the new edges, (n, 2, 3)."""


@dataclass(frozen=True, eq=False)
class PolygonMesh:
    """What ``from_polygons`` returns."""

    mesh: Mesh
    faces: Uints
    """The face of each triangle."""
    origin: Doubles
    """The old position is ``origin + position * scale``."""
    scale: float


@dataclass(frozen=True, eq=False)
class PointWeights:
    """The points that shape each vertex: vertex v has those from ``offsets[v]`` to
    ``offsets[v + 1]``. The colours of a scan move to the surface this way."""

    offsets: Uints
    points: Uints
    weights: Doubles


@dataclass(frozen=True, eq=False)
class ReconstructResult:
    """What ``reconstruct`` returns with ``details``."""

    mesh: Mesh
    sources: PointWeights
    rms: float
    """How far the points are from the surface: the root mean square."""
    max: float


@dataclass(frozen=True, eq=False)
class FlatMesh:
    """Triangles in a plane."""

    points: Doubles
    """(n, 2)."""
    indices: Uints
    """(m, 3)."""
    edges: Ints
    """For each edge of each triangle, from corner to corner, (m, 3): 0 inside, 1 on the outline,
    2 on the first hole and so on, -1 on the first of the ``lines`` and so on."""


@dataclass(frozen=True, eq=False)
class Contour:
    """A line of points."""

    points: Doubles
    """(n, 3)."""
    closed: bool
    """The last point connects to the first."""
    kinds: Bytes | None = None
    """What each piece between two points is. For ``slice`` and ``isolines``: 0 goes through a
    triangle, 1 is an edge at the rim of a flat part, 2 an edge within one, 3 an edge with more
    than two triangles. For lines between surfaces: 0 where they cross, 1 at the rim of a flat
    contact."""
    triangles: Uints | None = None
    """The triangle under each piece, or (n, 2) for lines between two surfaces."""


@dataclass(frozen=True, eq=False)
class NetworkLine:
    """A line where meshes cross."""

    points: Doubles
    closed: bool
    kinds: Bytes
    meshes: Uints
    """The numbers of the meshes that cross along the line."""


@dataclass(frozen=True, eq=False)
class SharedArea:
    """Where triangles of two meshes lie in one plane."""

    meshes: Uints
    triangles: Uints
    points: Doubles
    """The corners of the area."""


@dataclass(frozen=True, eq=False)
class MeshNetwork:
    """What ``intersection_network`` returns."""

    lines: list[NetworkLine]
    corners: Doubles
    """The places where lines meet."""
    areas: list[SharedArea]
    touches: Doubles
    """The places where triangles meet in a point only."""


@dataclass(frozen=True, eq=False)
class TriangleLabels:
    """One number for every triangle."""

    count: int
    labels: Ints
    """From 0 to ``count`` - 1. -1 for triangles without any area."""


@dataclass(frozen=True, eq=False)
class FeatureLines:
    """What ``feature_lines`` returns."""

    lines: list[Contour]
    corners: Doubles
    """The places where lines meet or end."""
    patches: TriangleLabels
    """The patch of surface between the lines that each triangle is in."""


@dataclass(frozen=True, eq=False)
class RayHits:
    """The first hit of each ray."""

    distances: Floats
    """Infinite for a miss."""
    triangles: Ints
    """-1 for a miss."""
    points: Floats
    normals: Floats
    """The flat normal of the triangle."""


@dataclass(frozen=True, eq=False)
class AllRayHits:
    """The hits of ray i are ``offsets[i]`` to ``offsets[i + 1]``, nearest first."""

    offsets: Uints
    distances: Floats
    triangles: Uints
    points: Floats
    normals: Floats


@dataclass(frozen=True, eq=False)
class NearestPoints:
    """The nearest place on a surface for each point."""

    distances: Floats
    triangles: Ints
    points: Floats


@dataclass(frozen=True, eq=False)
class Curvature:
    """One number for every vertex, NaN where it is not defined, as on open edges."""

    mean: Floats
    """Positive where the surface bulges outwards."""
    gaussian: Floats
    min: Floats
    """The smaller of the two main curvatures."""
    max: Floats
    kinds: Bytes | None = None
    """With ``details``: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge, 6 a valley."""
    shape_index: Floats | None = None
    """With ``details``: from -1 (hollow) over 0 (saddle) to 1 (bump)."""
    curvedness: Floats | None = None
    """With ``details``: how strongly the place bends in all."""


@dataclass(frozen=True, eq=False)
class CurvatureDirections:
    """(n, 3), NaN where the surface has no clear direction."""

    min: Floats
    """Along the smaller curvature."""
    max: Floats


@dataclass(frozen=True, eq=False)
class SurfacePath:
    """A way along the surface."""

    points: Doubles
    along: Doubles
    """How far each point is from the start."""
    distance: float
    kinds: Bytes
    """Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3 in the
    middle of a triangle."""
    places: Uints
    """(n, 2): both ends of the edge, or twice the vertex or triangle."""


@dataclass(frozen=True, eq=False)
class Contacts:
    """Where triangles of two meshes meet."""

    triangles: Uints
    """Pairs of triangles, (n, 2): first mesh, second mesh."""
    offsets: Uints
    """The points of contact i are ``offsets[i]`` to ``offsets[i + 1]``: one point, the two ends of
    a line, or the corners of a shared area."""
    points: Floats
    flat: Flags
    """Both triangles lie in one plane."""


@dataclass(frozen=True, eq=False)
class SurfaceSamples:
    """Points on a surface."""

    points: Floats
    normals: Floats
    triangles: Uints


@dataclass(frozen=True, eq=False)
class Field:
    """Numbers on a grid."""

    values: npt.NDArray[np.floating]
    """``values[x, y, z]``."""
    min: npt.ArrayLike
    """Where the first value is."""
    max: npt.ArrayLike
    """Where the last value is."""
    triangles: Uints | None = field(default=None)
    """From ``distance_field`` with ``triangles``: the nearest triangle for each value."""


@dataclass(frozen=True, eq=False)
class MeshDistance:
    """The nearest places of two meshes."""

    distance: float
    """Between the two surfaces, 0 where they touch."""
    touching: bool
    overlapping: bool
    """Both meshes are closed and share some volume, even if their surfaces do not touch."""
    point_a: Doubles
    point_b: Doubles
    triangle_a: int
    triangle_b: int


@dataclass(frozen=True, eq=False)
class MeshComparison:
    """How different two surfaces are. ``a_to_b`` is measured from the first mesh only."""

    mean: float
    rms: float
    """The root mean square distance."""
    max: float
    """The largest distance that was measured (Hausdorff distance)."""
    max_at_most: float
    """The largest distance cannot be above this."""
    rms_a_to_b: float
    rms_b_to_a: float
    max_a_to_b: float
    max_b_to_a: float


@dataclass(frozen=True, eq=False)
class Alignment:
    """A movement, 4 by 4, with the way in the last column."""

    matrix: Floats
    iterations: int
    scale: float
    rms: float
    """The root mean square distance that is left. For the method ``planes``, straight to the surface."""
    converged: bool
    """False when it stopped only because of ``iterations``."""


@dataclass(frozen=True, eq=False)
class PointFit:
    """What ``fit_points`` returns."""

    matrix: Floats
    """Moves the first points onto the second ones."""
    scale: float
    rms: float
    """The root mean square distance that is left."""
    max: float


@dataclass(frozen=True, eq=False)
class PointPairs:
    """Which points of two clouds are nearest to each other."""

    points: Uints
    """(n, 2): the point, and the nearest one in the other cloud."""
    distances: Floats
    used: Flags
    """False for pairs that ``share`` or ``max_distance`` left out."""


@dataclass(frozen=True, eq=False)
class PointComparison:
    """How far two clouds are from each other."""

    rms: float
    """The root mean square distance in both directions."""
    max: float
    rms_a_to_b: float
    rms_b_to_a: float
    used_a: int
    """How many points of the first cloud counted."""
    used_b: int
    pairs_a_to_b: PointPairs | None = None
    pairs_b_to_a: PointPairs | None = None


@dataclass(frozen=True, eq=False)
class PointReport:
    """What ``measure_points`` finds."""

    points: int
    places: int
    """Different positions."""
    center: Doubles
    covariance: Doubles
    """(3, 3): how the points spread along and between the axes."""
    min: Doubles
    max: Doubles


@dataclass(frozen=True, eq=False)
class MeshMeasures:
    """What ``inspect`` leaves out. Equal vertices count once."""

    center_of_mass: Doubles | None
    """``None`` when the mesh is not closed."""
    vertex_center: Doubles
    """The average of all vertices."""
    vertex_covariance: Doubles
    """(3, 3): how the vertices spread along and between the axes."""
    vertices: int
    edges: int
    shortest_edge: float
    longest_edge: float
    average_edge: float
    edge_length: float
    """All edges together."""
    smallest_triangle: float
    """The area of the smallest triangle."""
    largest_triangle: float
    parts: int
    """Connected parts."""
    rims: int
    """Closed or open lines of open edges."""
    tunnels: int | None
    """Ways through the shape: 1 for a ring, 0 for a ball. ``None`` for a surface that has none by
    definition."""
    pinched_vertices: int
    """Vertices where the surface touches itself in a point."""
    double_triangles: Uints
    """Pairs of triangles with the same corners, (n, 2)."""
    crossings: Uints | None = None
    """With ``crossings``: pairs of triangles that meet where they should not, (n, 2)."""
    crossing_kinds: Bytes | None = None
    """For each of these pairs: 0 they cross, 1 they share area in one plane, 2 they only touch."""


@dataclass(frozen=True, eq=False)
class NeighborLists:
    """The list of vertex i is ``offsets[i]`` to ``offsets[i + 1]``."""

    offsets: Uints
    vertices: Uints
    hops: Uints | None = None
    """How many edges away each of them is. Not there with a ``distance``."""


@dataclass(frozen=True, eq=False)
class PointNeighbors:
    """The neighbours of query i are ``offsets[i]`` to ``offsets[i + 1]``."""

    offsets: Uints
    points: Uints
    distances: Floats


@dataclass(frozen=True, eq=False)
class ReducedPoints:
    """A cloud with fewer points."""

    points: Floats
    indices: Uints
    """Where each of the old points went."""


@dataclass(frozen=True, eq=False)
class OrientedBox:
    """A box that is turned."""

    center: Doubles
    axes: Doubles
    """Three rows: directions of length 1."""
    size: Doubles
    """The full length along each axis."""


# From the fields that the engine names to the classes above.


def report(numbers: Doubles) -> MeshReport:
    triangles, *edges, area, volume, x, y, z, u, v, w = numbers.tolist()
    is_open, crowded, flipped = map(int, edges)
    closed = not (is_open or crowded or flipped)
    return MeshReport(int(triangles), closed, is_open, crowded, flipped, area, volume, (x, y, z), (u, v, w))


def same(value: T) -> T:
    return value


def as_mesh(mesh: Mesh) -> Mesh:
    return mesh


def path(found: None = None, **fields: Any) -> SurfacePath | None:
    return SurfacePath(**fields) if fields else found


def layers(all: list[list[dict[str, Any]]]) -> list[list[Contour]]:
    return [[Contour(**line) for line in layer] for layer in all]


def lines(all: list[list[dict[str, Any]]]) -> list[Contour]:
    return layers(all)[0]


def imprints(both: list[dict[str, Any]]) -> tuple[ImprintResult, ImprintResult]:
    first, second = both
    return ImprintResult(**first), ImprintResult(**second)


def network(
    lines: list[dict[str, Any]], corners: Doubles, areas: list[dict[str, Any]], touches: Doubles
) -> MeshNetwork:
    return MeshNetwork(
        [NetworkLine(**line) for line in lines], corners, [SharedArea(**area) for area in areas], touches
    )


def features(lines: list[dict[str, Any]], corners: Doubles, patches: dict[str, Any]) -> FeatureLines:
    return FeatureLines([Contour(**line) for line in lines], corners, TriangleLabels(**patches))


def field_of(
    values: Floats, size: Uints, min: Doubles, max: Doubles, triangles: Uints | None = None
) -> Field:
    # The engine counts x fastest.
    shape = tuple(size[::-1])
    return Field(values.reshape(shape).T, min, max, None if triangles is None else triangles.reshape(shape).T)


def comparison(
    *, pairs_a_to_b: dict[str, Any] | None = None, pairs_b_to_a: dict[str, Any] | None = None, **numbers: Any
) -> PointComparison:
    pairs = [None if one is None else PointPairs(**one) for one in (pairs_a_to_b, pairs_b_to_a)]
    return PointComparison(**numbers, pairs_a_to_b=pairs[0], pairs_b_to_a=pairs[1])


def reconstructed(mesh: Mesh, sources: dict[str, Any], rms: float, max: float) -> ReconstructResult:
    return ReconstructResult(mesh, PointWeights(**sources), rms, max)


def box(center: Doubles, axes: list[Doubles], size: Doubles) -> OrientedBox:
    return OrientedBox(center, np.stack(axes), size)
