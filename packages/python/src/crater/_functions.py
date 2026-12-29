"""The operations in ordinary memory."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import IO, Literal

from . import _crater
from ._arguments import mending, rounds, simplified, target
from ._crater import BooleanResult, Mesh
from ._types import (
    Constraint,
    Defect,
    Format,
    MeshReport,
    Operand,
    Operands,
    Policy,
    RepairResult,
    report,
)

# Files


def read_mesh(
    source: str | os.PathLike[str] | bytes | IO[bytes],
    *,
    polygons: Literal["cut", "fan", "stop"] | None = None,
    weld: bool = False,
    strict: bool = False,
    ignore_trailing: bool = False,
    limits: float | None = None,
) -> Mesh:
    """Reads STL, OBJ, PLY or Crater's own format from a path, bytes or an open file.

    The format comes from the content.

    :param polygons: Faces with more than three corners in OBJ and PLY files: ``cut`` them well
        (default), make a ``fan``, which is only right for faces without dents, or ``stop``.
    :param weld: Join equal vertices of an STL file.
    :param strict: Give an error where only some vertices have a normal, UV or colour, or a UV
        has a third number, instead of leaving them out.
    :param ignore_trailing: Accept bytes after the end of the mesh.
    :param limits: ``4`` allows files four times as large as usual.
    """
    options = {
        "polygons": polygons,
        "weld": weld,
        "strict": strict,
        "ignore_trailing": ignore_trailing,
        "limits": limits,
    }
    if isinstance(source, (str, os.PathLike)):
        return _crater.read(source, None, options)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _crater.read(None, bytes(source), options)
    if not hasattr(source, "read"):
        raise TypeError(f"expected a path, bytes or an open file, not {type(source).__name__}")
    return _crater.read(None, source.read(), options)


def write_mesh(
    mesh: Mesh, target: str | os.PathLike[str] | IO[bytes], *, format: Format | None = None
) -> None:
    """Writes a mesh to a path or an open file.

    :param format: Default: what the ending of the path says.
    """
    path = None
    if isinstance(target, (str, os.PathLike)):
        path = target
        if format is None:
            ending = os.path.splitext(os.fspath(target))[1].lower()
            endings: dict[str, Format] = {".stl": "stl", ".obj": "obj", ".ply": "ply", ".crater": "crater"}
            if ending not in endings:
                raise ValueError(f"{ending or 'no ending'} is not a known format: pass format")
            format = endings[ending]
    elif not hasattr(target, "write"):
        raise TypeError(f"expected a path or an open file, not {type(target).__name__}")
    elif format is None:
        raise TypeError("an open file needs format")
    content = _crater.write(mesh, path, format)
    if content is not None:
        target.write(content)  # type: ignore[union-attr]


# Booleans


def subtract(
    mesh: Operand,
    others: Operands,
    *,
    allow_open: bool = False,
    sheets: Literal["first", "others"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> BooleanResult:
    """``mesh`` without the volume of the others.

    Every mesh can also be a pair of a mesh and a matrix that places it.

    :param allow_open: Accept meshes that are not closed. The result can then have holes or miss
        parts, because an open surface has no clear inside.
    :param sheets: These meshes are open surfaces, like a cutting plane, and the space behind
        them counts as their inside. A sheet has to reach past the other mesh on every side.
    :param reject: Give an error when a mesh has one of these.
    :param crease_angle: For ``creases`` in ``reject``, in degrees.
    """
    return _crater.boolean("subtract", mesh, others, allow_open, sheets, list(reject), crease_angle)


def union(
    mesh: Operand,
    others: Operands,
    *,
    allow_open: bool = False,
    sheets: Literal["first", "others"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> BooleanResult:
    """The volume of all meshes together. For the settings see ``subtract``."""
    return _crater.boolean("union", mesh, others, allow_open, sheets, list(reject), crease_angle)


def intersect(
    mesh: Operand,
    others: Operands,
    *,
    allow_open: bool = False,
    sheets: Literal["first", "others"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> BooleanResult:
    """The volume that all meshes share. For the settings see ``subtract``."""
    return _crater.boolean("intersect", mesh, others, allow_open, sheets, list(reject), crease_angle)


# One mesh


def repair(
    mesh: Mesh,
    *,
    holes: Literal["all", "flat", "none"] = "all",
    stitch: float | None = None,
    join: bool | None = None,
    max_hole_edges: int | None = None,
    hole_material: Literal["common", "lowest", "same"] | None = None,
    strict: bool | None = None,
    duplicates: Literal["remove", "keep", "stop"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> RepairResult[Mesh]:
    """Joins loose triangles, removes duplicates, fills holes and turns every face outwards.

    :param holes: Which holes to fill: ``all`` of them, only the ``flat`` ones, or ``none``.
    :param stitch: Join open rims that run along each other, at most this far apart. This works
        for whole rims, not for single triangles. Default: only equal ones.
    :param join: ``False`` leaves out the step that joins rims. Vertices at the same position
        count as one either way.
    :param max_hole_edges: The most edges a hole can have to count as flat. Default: 256.
        Needs ``holes="flat"``.
    :param hole_material: Which material new triangles get: the most ``common`` one at the rim
        (default), the one with the ``lowest`` number, or that of the rim if it is the ``same``
        all around; otherwise the hole stays open. Needs ``holes="flat"``; with ``all``, new
        triangles get that of their neighbours.
    :param strict: Give an error when a hole cannot be filled, instead of leaving it open.
        Needs ``holes="flat"``.
    :param duplicates: Double triangles go (``remove``, default), stay (``keep``), or are an
        error (``stop``). ``keep`` needs ``holes="flat"`` or ``"none"``.
    :param limits: ``4`` allows meshes four times as large as usual.
    """
    options = {
        "join": join,
        "max_hole_edges": max_hole_edges,
        "hole_material": hole_material,
        "strict": strict,
        "duplicates": duplicates,
        "limits": limits,
    }
    mending(holes, stitch, options)
    found, closed, (filled, removed, flipped), sources, vertices = _crater.repair(
        mesh, holes, stitch, options, list(reject), crease_angle
    )
    return RepairResult(found, closed, filled, removed, flipped, sources, vertices)


def simplify(
    mesh: Mesh,
    *,
    ratio: float | None = None,
    triangles: int | None = None,
    keep_borders: bool | None = None,
    keep_seams: bool | None = None,
    max_error: float | None = None,
    max_turn: float | None = None,
    fast: bool | None = None,
    on_edges: bool | None = None,
    branching: Policy | None = None,
    conflicting: Policy | None = None,
    min_area: float | None = None,
    blend: bool | None = None,
    keep_unused: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Fewer triangles for nearly the same shape.

    Without ``max_error`` and similar settings, a closed surface that would cut through itself is
    refused. When that leaves the mesh as it was, a warning says so. It happens with surfaces that
    already cut through themselves, such as a cut whose thin triangles were smoothed.

    Keeps UVs, colours and materials, and looks up the normals again. Tangents are left out.

    :param ratio: The share of triangles to keep, above 0 and up to 1.
    :param triangles: The number of triangles to aim for, instead of ``ratio``.
    :param keep_borders: Keep the rims of open surfaces. Default: true.
    :param keep_seams: Keep the lines where UVs, colours or materials change. Default: true.
    :param max_error: Stop before one step costs more than this: squared distance times area.
    :param max_turn: No triangle may turn by more than this many degrees, 0 to 180, in one step.
    :param fast: Take many steps at once. The triangles become less even.
    :param on_edges: Put new vertices only on the edges they replace.
    :param branching: Where more than two triangles share an edge, or parts touch in one point
        only, vertices stay (``fixed``, default), take part like the others (``free``), or are
        an error (``stop``).
    :param conflicting: The same for edges whose two triangles disagree about the outside.
    :param min_area: Leave out steps after which a triangle would have no more than this area.
    :param blend: Two vertices that become one mix their UVs and colours. Default: true.
    :param keep_unused: Keep vertices that no triangle uses.
    """
    aim, is_count = target(ratio, triangles)
    options = {
        "keep_borders": keep_borders,
        "keep_seams": keep_seams,
        "max_error": max_error,
        "max_turn": max_turn,
        "fast": fast,
        "on_edges": on_edges,
        "branching": branching,
        "conflicting": conflicting,
        "min_area": min_area,
        "blend": blend,
        "keep_unused": keep_unused,
    }
    result = _crater.simplify(mesh, aim, is_count, options, list(reject), crease_angle)
    return simplified(mesh, result, aim, is_count)


def smooth(
    mesh: Mesh,
    *,
    iterations: int = 10,
    keep_volume: bool = True,
    strength: float | None = None,
    borders: Constraint | None = None,
    weights: Literal["equal", "distance"] | None = None,
    branching: Constraint | None = None,
    conflicting: Constraint | None = None,
    flat: Constraint | None = None,
    max_bend: float | None = None,
    stop_below: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Takes noise and steps out of the surface.

    Keeps UVs, colours and materials, and makes the normals again. Tangents are left out.

    :param keep_volume: Do not let the mesh shrink.
    :param strength: How far each round moves a vertex, above 0 and up to 1. Default: 0.5.
    :param borders: What open rims do: stay ``fixed`` (default), move like the rest (``free``),
        or ``slide`` along the rim.
    :param weights: Whether near neighbours count more (``distance``). Default: ``equal``.
    :param branching: What vertices do at edges with more than two triangles.
    :param conflicting: What vertices do where neighbours disagree about the outside.
    :param flat: What vertices of triangles without area do.
    :param max_bend: For ``slide``: vertices stay where the line bends by more than this many
        degrees, 0 to 90. Default: 60.
    :param stop_below: Stop when no vertex moves by more than this in a round.
    """
    options = {
        "strength": strength,
        "borders": borders,
        "weights": weights,
        "branching": branching,
        "conflicting": conflicting,
        "flat": flat,
        "max_bend": max_bend,
        "stop_below": stop_below,
    }
    return _crater.smooth(mesh, rounds(iterations), keep_volume, options, list(reject), crease_angle)


def inspect(mesh: Mesh) -> MeshReport:
    """Whether the mesh is closed, its faults, size, area and volume.

    Vertices at one position count as one.
    """
    return report(_crater.inspect(mesh))


def clear_cache() -> None:
    """Forgets what the Boolean functions prepared for recent meshes, to free memory."""
    _crater.clear_cache()
