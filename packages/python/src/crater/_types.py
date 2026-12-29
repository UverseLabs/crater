"""Results, and the names of what the functions take."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, Literal, NamedTuple, TypeAlias, TypeVar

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

M = TypeVar("M", Mesh, GpuMesh)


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


def report(numbers: Sequence[float]) -> MeshReport:
    triangles, *edges, area, volume, x, y, z, u, v, w = numbers
    is_open, crowded, flipped = map(int, edges)
    closed = not (is_open or crowded or flipped)
    return MeshReport(int(triangles), closed, is_open, crowded, flipped, area, volume, (x, y, z), (u, v, w))
