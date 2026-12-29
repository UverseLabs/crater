"""New meshes from one mesh or from several."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy.typing as npt

from . import _crater, _details
from ._arguments import chained, needs, simplified, target
from ._crater import BooleanResult, Mesh
from ._run import run
from ._types import (
    BooleanStep,
    Constraint,
    Defect,
    DeformResult,
    ImprintResult,
    MergeResult,
    OffsetResult,
    Operand,
    Operation,
    OrientResult,
    Policy,
    SplitResult,
    as_mesh,
    imprints,
    same,
)


def boolean_chain(
    mesh: Operand,
    steps: Sequence[BooleanStep | tuple[Operation, Operand]],
    *,
    allow_open: bool = False,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "areas", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> BooleanResult:
    """Several Booleans in a row: the first mesh, and what to do with each of the next ones.

    ``steps`` are pairs such as ``("subtract", tool)``, or ``BooleanStep`` for a sheet. All
    surfaces are cut at once where that works, and one after the other where it does not. With
    ``tolerance``, ``relative_tolerance``, ``flat`` or ``limits``, only all at once.

    :param tolerance: Triangles this close count as touching. Default: 0.
    :param relative_tolerance: The same as a share of the size of the triangles. Default: 0.
    :param flat: Triangles in one plane give no lines (``ignore``), the outline of the area they
        share (``areas``, default), or ``all``: also the points and lines where they only touch.
    """
    options = {
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return _details.call(
        "boolean_chain", _crater.chain, mesh, chained(steps), allow_open, options, list(reject), crease_angle
    )


def field_boolean(
    operation: Operation,
    first: Operand,
    second: Operand,
    *,
    resolution: int = 64,
    allow_open: bool = False,
    sheets: Literal["first", "others"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """An approximate Boolean for shapes that need no sharp edges.

    Both meshes become distances on a grid, and the result gets a whole new surface, without UVs,
    colours or materials. Details below one grid step are lost.

    :param resolution: Grid steps along the longest side, 8 to 512.
    """
    args = {"operation": operation, "resolution": resolution, "allow_open": allow_open, "sheets": sheets}
    return run("field_boolean", [first, second], args, {}, as_mesh, reject, crease_angle)


def split(
    mesh: Mesh,
    point: npt.ArrayLike,
    normal: npt.ArrayLike,
    *,
    cap: bool = True,
    cap_material: int = 0,
    tolerance: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> SplitResult[Mesh]:
    """Cuts the mesh in two along a plane.

    :param cap: Close both halves with a flat face. The mesh must be closed.
    :param cap_material: The number the new faces get in ``materials``, when the mesh has materials.
    :param tolerance: Vertices this close to the plane count as on it. Default: 0.
    """
    args = {"point": point, "normal": normal, "cap": cap, "cap_material": cap_material}
    return run("split", [mesh], args, {"tolerance": tolerance}, SplitResult[Mesh], reject, crease_angle)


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
    args = {"target": aim, "is_count": is_count}
    result = run("simplify", [mesh], args, options, as_mesh, reject, crease_angle)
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
    args = {"iterations": iterations, "keep_volume": keep_volume}
    return run("smooth", [mesh], args, options, as_mesh, reject, crease_angle)


def remesh(
    mesh: Mesh,
    edge_length: float,
    *,
    iterations: int = 5,
    sharp_angle: float = 30.0,
    keep_borders: bool | None = None,
    protect: npt.ArrayLike | None = None,
    regions: npt.ArrayLike | None = None,
    creases: Literal["keep", "ignore"] | None = None,
    flips: Literal["close", "free"] | None = None,
    split_above: float | None = None,
    collapse_below: float | None = None,
    max_turn: float | None = None,
    strength: float | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay.

    :param edge_length: The length every edge should have.
    :param iterations: More rounds make the triangles more even.
    :param sharp_angle: Edges sharper than this many degrees stay where they are.
    :param keep_borders: Open rims keep their shape and all their vertices, and only long edges get
        new ones. With ``False``, vertices on rims may also move along or disappear. Default: true.
    :param protect: Vertices that stay exactly where they are.
    :param regions: One number per triangle. The borders between different numbers stay.
    :param creases: Whether sharp edges stay (``keep``, default) or are rounded (``ignore``).
    :param flips: Edges change direction only where the surface stays ``close`` to the old one
        (default), or wherever it helps (``free``).
    :param split_above: Edges longer than this many times ``edge_length`` are split. Default: 4/3.
    :param collapse_below: Edges shorter than this many times ``edge_length`` go. Default: 4/5.
    :param max_turn: No triangle may turn by this many degrees or more in one step. Default: 90.
    :param strength: How far each round moves a vertex, from 0 to 1. Default: 0.2.
    :param limits: Needs ``protect`` or ``regions``.
    """
    options = {
        "keep_borders": keep_borders,
        "protect": protect,
        "regions": regions,
        "creases": creases,
        "flips": flips,
        "split_above": split_above,
        "collapse_below": collapse_below,
        "max_turn": max_turn,
        "strength": strength,
        "limits": limits,
    }
    needs(options, "limits", protect is not None or regions is not None, "protect or regions")
    args = {"edge_length": edge_length, "iterations": iterations, "sharp_angle": sharp_angle}
    return run("remesh", [mesh], args, options, as_mesh, reject, crease_angle)


def subdivide(
    mesh: Mesh,
    *,
    levels: int = 1,
    smooth: bool = True,
    keep_borders: bool | None = None,
    irregular: Literal["keep", "stop"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """More triangles, and a rounder shape.

    :param levels: Each level makes four triangles out of one.
    :param smooth: Round the shape (Loop subdivision) instead of only adding triangles.
    :param keep_borders: Leave open rims where they are instead of rounding them. Default: false.
    :param irregular: Vertices where the surface is not a simple one stay in place (``keep``,
        default) or are an error (``stop``).
    """
    options = {"keep_borders": keep_borders, "irregular": irregular, "limits": limits}
    return run(
        "subdivide", [mesh], {"levels": levels, "smooth": smooth}, options, as_mesh, reject, crease_angle
    )


def offset(
    mesh: Mesh,
    distance: float,
    *,
    unclear: Literal["stop", "stay"] | None = None,
    crossings: Literal["exact", "boxes", "none"] | None = None,
    stop_on_crossing: bool | None = None,
    normals: Literal["layers", "source", "none"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> OffsetResult[Mesh]:
    """Moves the surface outwards, or inwards with a negative distance.

    :param unclear: Vertices whose faces point in opposite directions have no clear way to go:
        ``stop`` with an error (default), or let them ``stay``.
    :param crossings: How to look for places where the result cuts itself: ``exact`` (default),
        only by the ``boxes`` around the triangles, which finds too many and leaves out
        neighbours, or not at all (``none``).
    :param stop_on_crossing: Give an error when the result cuts itself. Default: false.
    :param normals: The normals of the result: new ones for each of its ``layers`` (default),
        those of the ``source``, or ``none``.
    """
    options = {
        "unclear": unclear,
        "crossings": crossings,
        "stop_on_crossing": stop_on_crossing,
        "normals": normals,
        "limits": limits,
    }
    return run("offset", [mesh], {"distance": distance}, options, OffsetResult[Mesh], reject, crease_angle)


def thicken(
    mesh: Mesh,
    thickness: float,
    *,
    side: Literal["both", "front", "back"] = "both",
    wall_material: int | None = None,
    walls: Literal["sharp", "shared"] | None = None,
    crossings: Literal["exact", "boxes", "none"] | None = None,
    stop_on_crossing: bool | None = None,
    normals: Literal["layers", "source", "none"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> OffsetResult[Mesh]:
    """Makes a closed plate out of an open surface. For the other settings see ``offset``.

    :param side: Where the new material goes.
    :param wall_material: The number the new side walls get in ``materials``. Default: that of the
        triangle at the rim.
    :param walls: Whether the side walls have ``sharp`` edges (default) or vertices ``shared`` with
        the plate.
    """
    options = {
        "wall_material": wall_material,
        "walls": walls,
        "crossings": crossings,
        "stop_on_crossing": stop_on_crossing,
        "normals": normals,
        "limits": limits,
    }
    args = {"thickness": thickness, "side": side}
    return run("thicken", [mesh], args, options, OffsetResult[Mesh], reject, crease_angle)


def weld(
    mesh: Mesh,
    *,
    distance: float = 0.0,
    average: bool | None = None,
    duplicates: Literal["keep", "same", "any"] | None = None,
    flat_below: float | None = None,
    keep_unused: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Joins equal vertices, and removes flat and double triangles.

    :param distance: Join all vertices that are closer than this.
    :param average: All vertices at one place give their normal, UV and colour, and not only the
        first. Default: false.
    :param duplicates: Which double triangles stay: all (``keep``), or not those with the ``same``
        side outside (default), or none with ``any`` side.
    :param flat_below: Triangles go when their area is not above this. -1 keeps even those without
        any. Default: 0.
    :param keep_unused: Keep vertices that no triangle uses. Default: false.
    """
    options = {
        "average": average,
        "duplicates": duplicates,
        "flat_below": flat_below,
        "keep_unused": keep_unused,
    }
    return run("weld", [mesh], {"distance": distance}, options, as_mesh, reject, crease_angle)


def orient(
    mesh: Mesh,
    *,
    outwards: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> OrientResult[Mesh]:
    """Turns all faces outwards.

    :param outwards: With ``False``, faces only turn to the same side as their neighbours.
        Default: true.
    """
    return run("orient", [mesh], {}, {"outwards": outwards}, OrientResult[Mesh], reject, crease_angle)


def flip(
    mesh: Mesh,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Turns every triangle around, so that inside and outside change places. Normals turn, too."""
    return run("flip", [mesh], {}, {}, as_mesh, reject, crease_angle)


def merge(
    meshes: Sequence[Operand],
    *,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> MergeResult[Mesh]:
    """Puts several meshes into one, without cutting them."""
    return run("merge", meshes, {}, {"limits": limits}, MergeResult[Mesh], reject, crease_angle)


def extract(
    mesh: Mesh,
    triangles: npt.ArrayLike,
    *,
    keep_vertices: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Only the triangles with these numbers.

    :param keep_vertices: Keep all vertices, so that their numbers stay the same. Default: false.
    """
    options = {"keep_vertices": keep_vertices, "limits": limits}
    return run("extract", [mesh], {"triangles": triangles}, options, as_mesh, reject, crease_angle)


def deform(
    mesh: Mesh,
    vertices: npt.ArrayLike,
    targets: npt.ArrayLike,
    *,
    free: npt.ArrayLike | None = None,
    weights: Literal["equal", "length"] | None = None,
    iterations: int | None = None,
    tolerance: float | None = None,
    absolute_tolerance: float | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> DeformResult[Mesh]:
    """Moves some vertices to ``targets``, (n, 3); the surface follows smoothly.

    Vertices that should not move need a target, too.

    :param free: Only these vertices may follow. Default: all.
    :param weights: Whether short edges hold tighter (``length``). Default: ``equal``.
    :param iterations: The most steps of the solver. Default: 1024.
    :param tolerance: Stop when the error is at most this share of the first one. Default: 1e-10.
    :param absolute_tolerance: Stop when the error is at most this. Default: 1e-12.
    """
    options = {
        "free": free,
        "weights": weights,
        "iterations": iterations,
        "tolerance": tolerance,
        "absolute_tolerance": absolute_tolerance,
        "limits": limits,
    }
    args = {"vertices": vertices, "targets": targets}
    return run("deform", [mesh], args, options, DeformResult[Mesh], reject, crease_angle)


def move_vertices(mesh: Mesh, positions: npt.ArrayLike) -> Mesh:
    """A copy with other positions, for animated meshes.

    Rays and nearest points then go on without preparing the mesh again.
    """
    return run("move_vertices", [mesh], {"positions": positions}, {}, as_mesh)


def outer_shell(
    mesh: Mesh,
    *,
    fill: Literal["winding", "parity"] | None = None,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "areas", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Mesh:
    """Only what can be seen from outside: joins parts that overlap and removes everything within.

    The mesh must be closed, and no connected part may cut through itself.

    :param fill: What counts as inside. Without it, every closed part counts as solid on its own.
        ``winding`` takes the parts together as their triangles face, and ``parity`` everything
        with an odd number of walls around it.
    :param tolerance: As in ``boolean_chain``, like the settings after it. They need ``fill``.
    """
    options = {
        "fill": fill,
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    needs(options, "tolerance relative_tolerance flat limits", fill is not None, "fill")
    return run("outer_shell", [mesh], {}, options, as_mesh, reject, crease_angle)


def separate(
    mesh: Mesh,
    *,
    connected_by: Literal["edges", "corners"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Mesh]:
    """One mesh for each connected part.

    :param connected_by: Whether parts that share only a corner are one part (``corners``).
        Default: ``edges``.
    """
    return run("separate", [mesh], {}, {"connected_by": connected_by}, same, reject, crease_angle)


def volumes(
    mesh: Mesh,
    *,
    open: Literal["connect", "ignore", "stop"] | None = None,
    outside: bool | None = None,
    keep_stacks: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Mesh]:
    """One closed mesh for each space that the surface encloses.

    :param open: Loose open pieces go into the space around them (``connect``, default), are left
        out (``ignore``), or are an error (``stop``).
    :param outside: Also return the space around everything, as a mesh that faces inwards.
        Default: false.
    :param keep_stacks: Faces that lie exactly on each other stay as many walls instead of one.
        Default: false.
    """
    options = {"open": open, "outside": outside, "keep_stacks": keep_stacks, "limits": limits}
    return run("volumes", [mesh], {}, options, same, reject, crease_angle)


def isobands(
    mesh: Mesh,
    values: npt.ArrayLike,
    levels: npt.ArrayLike,
    *,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Mesh | None]:
    """The parts of the surface between neighbouring levels of ``values``, one value per vertex."""
    return run(
        "isobands",
        [mesh],
        {"values": values, "levels": levels},
        {"limits": limits},
        same,
        reject,
        crease_angle,
    )


def imprint(
    first: Operand,
    second: Operand,
    *,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "areas", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> tuple[ImprintResult, ImprintResult]:
    """Cuts the lines where two meshes cross into the triangles of both, and removes nothing.

    Rounding can leave new triangles without area. Both results stand where the meshes are placed.
    For the settings see ``boolean_chain``.
    """
    options = {
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return run("imprint", [first, second], {}, options, imprints, reject, crease_angle)


def self_imprint(
    mesh: Mesh,
    *,
    skip: Literal["corner", "edge", "none"] | None = None,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "areas", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> ImprintResult:
    """The same as ``imprint`` for a mesh that cuts itself.

    :param skip: Which neighbours do not count: those that share a ``corner`` (default), those that
        share an ``edge``, or ``none``.
    """
    options = {
        "skip": skip,
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return run("self_imprint", [mesh], {}, options, ImprintResult, reject, crease_angle)
