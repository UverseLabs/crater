"""Knowledge about meshes, and questions about places."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from ._arguments import aligned, grid, needs, sign_rule, spot
from ._crater import Mesh
from ._run import run
from ._types import (
    Alignment,
    AllRayHits,
    Bytes,
    Contacts,
    Contour,
    Curvature,
    CurvatureDirections,
    Defect,
    FeatureLines,
    Field,
    Flags,
    Floats,
    Ints,
    Matrix,
    MeshComparison,
    MeshDistance,
    MeshMeasures,
    MeshNetwork,
    MeshReport,
    NearestPoints,
    NeighborLists,
    Operand,
    Points,
    RayHits,
    SurfacePath,
    SurfaceSamples,
    TriangleLabels,
    Uints,
    features,
    field_of,
    layers,
    lines,
    network,
    path,
    report,
    same,
)


def inspect(mesh: Mesh) -> MeshReport:
    """Whether the mesh is closed, its faults, size, area and volume.

    Vertices at one position count as one.
    """
    return run("inspect", [mesh], {}, {}, report)


def measure(
    mesh: Mesh,
    *,
    crossings: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> MeshMeasures:
    """More numbers than ``inspect``: centre of mass, edge lengths, parts, tunnels and faults.

    :param crossings: Also look for places where the mesh cuts or touches itself. Default: false.
    """
    options = {"crossings": crossings, "limits": limits}
    return run("measure", [mesh], {}, options, MeshMeasures, reject, crease_angle)


def components(
    mesh: Mesh,
    *,
    connected_by: Literal["edges", "corners"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> TriangleLabels:
    """The connected part that each triangle belongs to. For ``connected_by`` see ``separate``."""
    return run("components", [mesh], {}, {"connected_by": connected_by}, TriangleLabels, reject, crease_angle)


def segment(
    mesh: Mesh,
    *,
    angle: float = 30.0,
    materials: bool | None = None,
    groups: npt.ArrayLike | None = None,
    curvature: npt.ArrayLike | None = None,
    curvature_step: float | None = None,
    normal_angle: float | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> TriangleLabels:
    """Divides the surface along edges that are sharper than an angle in degrees, and where the settings say.

    :param materials: Divide where the material changes, too. Default: false.
    :param groups: One number per triangle. Regions do not cross from one number to another.
    :param curvature: One value per triangle, for ``curvature_step``.
    :param curvature_step: Divide where ``curvature`` changes by more than this.
    :param normal_angle: Divide where the mean vertex normals of two neighbours differ by more than
        this many degrees. Vertices at one place count with the mean of their normals.
    """
    options = {
        "materials": materials,
        "groups": groups,
        "curvature": curvature,
        "curvature_step": curvature_step,
        "normal_angle": normal_angle,
        "limits": limits,
    }
    needs(options, "curvature", curvature_step is not None, "curvature_step")
    return run("segment", [mesh], {"angle": angle}, options, TriangleLabels, reject, crease_angle)


def segment_from(
    mesh: Mesh,
    triangles: npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    rest: bool = False,
    angle: float = 30.0,
    materials: bool | None = None,
    groups: npt.ArrayLike | None = None,
    curvature: npt.ArrayLike | None = None,
    curvature_step: float | None = None,
    normal_angle: float | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> TriangleLabels:
    """Regions that grow from start triangles, up to sharp edges and to each other.

    Triangles that no region reaches get -1. For the other settings see ``segment``.

    :param labels: A number for each start triangle. Default: 0, 1, 2 and so on.
    :param rest: Triangles that no region reaches get regions of their own.
    """
    options = {
        "materials": materials,
        "groups": groups,
        "curvature": curvature,
        "curvature_step": curvature_step,
        "normal_angle": normal_angle,
        "limits": limits,
    }
    needs(options, "curvature", curvature_step is not None, "curvature_step")
    names = np.arange(np.size(triangles), dtype=np.uint32) if labels is None else labels
    args = {"triangles": triangles, "labels": names, "angle": angle, "rest": rest}
    return run("segment_from", [mesh], args, options, TriangleLabels, reject, crease_angle)


def curvature(
    mesh: Mesh,
    *,
    areas: Literal["voronoi", "barycentric"] | None = None,
    details: bool | None = None,
    flat_below: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Curvature:
    """How strongly the surface bends at each vertex.

    :param areas: How the surface is shared out among the vertices. Default: ``voronoi``.
    :param details: Also return ``kinds``, ``shape_index`` and ``curvedness``. Default: false.
    :param flat_below: Places that bend less than this count as flat in ``kinds``. Default: 1e-9.
        Needs ``details``.
    """
    options = {"areas": areas, "details": details, "flat_below": flat_below}
    needs(options, "flat_below", bool(details), "details=True")
    return run("curvature", [mesh], {}, options, Curvature, reject, crease_angle)


def curvature_directions(
    mesh: Mesh,
    *,
    rings: int = 1,
    areas: Literal["voronoi", "barycentric"] | None = None,
    round_below: float | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> CurvatureDirections:
    """The directions in which the surface bends least and most at each vertex.

    :param rings: Look at the vertices within this many edges.
    :param areas: As in ``curvature``.
    :param round_below: Places whose two curvatures are nearly equal, up to this share, have no
        direction. Default: 0.000001.
    """
    options = {"areas": areas, "round_below": round_below, "limits": limits}
    return run(
        "curvature_directions", [mesh], {"rings": rings}, options, CurvatureDirections, reject, crease_angle
    )


def geodesic_distances(
    mesh: Mesh,
    sources: npt.ArrayLike,
    *,
    exact: bool = False,
    edges_only: bool | None = None,
    flat: Literal["keep", "skip"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """The way along the surface from the nearest of the ``sources`` (vertices) to every vertex.

    :param exact: The shortest way of all, and slower. Without it, up to a few percent longer.
    :param edges_only: Only walk along the edges of the mesh. Default: false.
    :param flat: Whether the edges of triangles without area count (``keep``, default) or not
        (``skip``).
    """
    options = {"edges_only": edges_only, "flat": flat}
    return run(
        "geodesic_distances",
        [mesh],
        {"sources": sources, "exact": exact},
        options,
        same,
        reject,
        crease_angle,
    )


def geodesic_path(
    mesh: Mesh,
    start: int,
    end: int,
    *,
    exact: bool = True,
    edges_only: bool | None = None,
    flat: Literal["keep", "skip"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> SurfacePath | None:
    """The shortest way along the surface between two vertices.

    ``None`` when they are not connected. For the settings see ``geodesic_distances``.
    """
    args = {"start": start, "end": end, "exact": exact}
    options = {"edges_only": edges_only, "flat": flat}
    return run("geodesic_path", [mesh], args, options, path, reject, crease_angle)


def nearest_sources(
    mesh: Mesh,
    sources: npt.ArrayLike,
    *,
    exact: bool | None = None,
    edges_only: bool | None = None,
    flat: Literal["keep", "skip"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Ints:
    """For every vertex the nearest of the ``sources`` (vertices) along the surface.

    It is the place in the list, or -1 where none can be reached. For the settings see
    ``geodesic_distances``.
    """
    options = {"exact": exact, "edges_only": edges_only, "flat": flat}
    return run("nearest_sources", [mesh], {"sources": sources}, options, same, reject, crease_angle)


def collisions(
    first: Operand,
    second: Operand,
    *,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "overlap", "touch"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Uints:
    """The triangles of two meshes that touch or cut each other, as pairs, (n, 2).

    :param tolerance: Triangles this close count as touching. Default: 0.
    :param relative_tolerance: The same as a share of the size of the triangles. Default: 1e-9.
    :param flat: Triangles in one plane count never (``ignore``), when they share area
        (``overlap``, default), or already when they ``touch``.
    """
    options = {"tolerance": tolerance, "relative_tolerance": relative_tolerance, "flat": flat}
    return run("collisions", [first, second], {}, options, same, reject, crease_angle)


def contacts(
    first: Operand,
    second: Operand,
    *,
    only_first: bool | None = None,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "overlap", "touch"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Contacts:
    """Like ``collisions``, with the points where each pair meets.

    :param only_first: Stop at the first contact, to learn quickly whether two meshes touch.
        Default: false.
    """
    options = {
        "first": only_first,
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
    }
    return run("contacts", [first, second], {}, options, Contacts, reject, crease_angle)


def self_collisions(
    mesh: Mesh,
    *,
    skip: Literal["corner", "edge", "none"] | None = None,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "overlap", "touch"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Uints:
    """The triangles of one mesh that cut each other, as pairs, (n, 2).

    :param skip: Which neighbours do not count: those that share a ``corner`` (default), those that
        share an ``edge``, or ``none``.
    """
    options = {
        "skip": skip,
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
    }
    return run("self_collisions", [mesh], {}, options, same, reject, crease_angle)


def intersection_lines(
    first: Operand,
    second: Operand,
    *,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Contour]:
    """The lines where two meshes cut each other.

    :param tolerance: Triangles this close count as touching. Default: 0.
    :param relative_tolerance: The same as a share of the size of the triangles. Default: 0.
    :param flat: With ``all``, also the lines where two triangles in one plane only touch.
        Default: ``ignore``. For the areas that flat parts share, see ``contacts``.
    """
    options = {
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return run("intersection_lines", [first, second], {}, options, lines, reject, crease_angle)


def self_intersection_lines(
    mesh: Mesh,
    *,
    skip: Literal["corner", "edge", "none"] | None = None,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Contour]:
    """The lines where a mesh cuts itself.

    For ``skip`` see ``self_collisions``, and for the rest ``intersection_lines``.
    """
    options = {
        "skip": skip,
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return run("self_intersection_lines", [mesh], {}, options, lines, reject, crease_angle)


def intersection_network(
    meshes: Sequence[Operand],
    *,
    tolerance: float | None = None,
    relative_tolerance: float | None = None,
    flat: Literal["ignore", "areas", "all"] | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> MeshNetwork:
    """The lines where any two of several meshes cut each other, joined into one net.

    For the settings see ``boolean_chain``.
    """
    options = {
        "tolerance": tolerance,
        "relative_tolerance": relative_tolerance,
        "flat": flat,
        "limits": limits,
    }
    return run("intersection_network", meshes, {}, options, network, reject, crease_angle)


def distance(
    first: Operand,
    second: Operand,
    *,
    tolerance: float | None = None,
    exact: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> MeshDistance:
    """The smallest distance between two meshes, and where it is.

    :param tolerance: Meshes this close count as touching. Default: 0.
    :param exact: Look for the nearest place without rounding on the way, and round only the
        result. Slower. Default: false.
    """
    options = {"tolerance": tolerance, "exact": exact, "limits": limits}
    return run("distance", [first, second], {}, options, MeshDistance, reject, crease_angle)


def compare(
    first: Operand,
    second: Operand,
    *,
    detail: int = 2,
    one_way: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> MeshComparison:
    """How different two surfaces are, for example before and after ``simplify``.

    :param detail: The number of points to measure on every triangle is the square of this.
    :param one_way: Measure only from the first mesh to the second. The numbers for the way back
        are NaN. Default: false.
    """
    options = {"one_way": one_way, "limits": limits}
    return run("compare", [first, second], {"detail": detail}, options, MeshComparison, reject, crease_angle)


def align(
    source: Points,
    target: Mesh,
    *,
    method: Literal["planes", "points", "scaled"] = "planes",
    start: Matrix | None = None,
    iterations: int = 50,
    share: float | None = None,
    max_distance: float | None = None,
    samples: float | None = None,
    robust: Literal["none", "huber", "cauchy", "tukey"] | None = None,
    robust_size: float | None = None,
    normals: Literal["flat", "smooth", "either"] | None = None,
    damping: float | None = None,
    min_scale: float | None = None,
    max_scale: float | None = None,
    scale_limit: Literal["stop", "clamp"] | None = None,
    min_scale_step: float | None = None,
    min_correlation: float | None = None,
    max_turn_step: float | None = None,
    max_move_step: float | None = None,
    rank: float | None = None,
    min_points: int | None = None,
    min_move: float | None = None,
    min_turn: float | None = None,
    stop_below: float | None = None,
    degenerate: float | None = None,
    allow_mirrored: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Alignment:
    """The movement that lays points, or the vertices of a mesh, onto the surface of ``target`` (ICP).

    :param method: ``planes`` slides along the surface and is the fastest, ``points`` is the classic
        ICP, and ``scaled`` also finds the size.
    :param start: Where to start. Aligning needs a start that is roughly right. Default: no movement.
    :param share: Use only this share of the points, the nearest ones. Less is good for scans that
        overlap in part. Default: 0.9.
    :param max_distance: Ignore points that are farther away.
    :param samples: Use at most this many points per round, or ``math.inf`` for all. Default: 4096.
    :param robust: How to weaken points that do not fit. Default: ``huber``.
    :param robust_size: The distance from which ``robust`` weakens points. Default: 0.05.
    :param normals: For ``planes``: flat normals, the mesh's own smooth ones, or ``either`` (default):
        smooth ones where the mesh has them.
    :param damping: For ``planes``: larger values take smaller, safer steps.
    :param min_scale: For ``scaled``: the smallest size to try.
    :param max_scale: For ``scaled``: the largest size to try.
    :param scale_limit: For ``scaled``: whether a size outside of these limits is an error (``stop``,
        default) or is set to the limit (``clamp``).
    :param min_scale_step: For ``scaled``: like ``min_move``, the smallest change of size that counts,
        as a share. Default: 0.00001.
    :param min_correlation: For ``scaled``: how alike both shapes must be for a size to make sense.
    :param max_turn_step: For ``planes``: give an error when one step would turn by more than this
        many degrees. Default: about 29.
    :param max_move_step: For ``planes``: give an error when one step would move by more than this.
    :param rank: For ``planes``: give an error when the surface holds the points in some direction by
        less than this share, as a plane does sideways. Default: 1e-12.
    :param min_points: Give an error when fewer points than this find a partner.
    :param min_move: Stop when a step moves by no more than this and turns by no more than
        ``min_turn``. Default: 0.00001.
    :param min_turn: In degrees. Default: 0.0006.
    :param stop_below: Stop when the distance that is left is at most this. Default: 0.0000001.
    :param degenerate: From which share on points on a line or in one place are refused.
    :param allow_mirrored: Return the best turn for mirrored points instead of an error.
        Default: false.
    """
    options = {
        "share": share,
        "max_distance": max_distance,
        "samples": samples,
        "robust": robust,
        "robust_size": robust_size,
        "normals": normals,
        "damping": damping,
        "min_scale": min_scale,
        "max_scale": max_scale,
        "scale_limit": scale_limit,
        "min_scale_step": min_scale_step,
        "min_correlation": min_correlation,
        "max_turn_step": max_turn_step,
        "max_move_step": max_move_step,
        "rank": rank,
        "min_points": min_points,
        "min_move": min_move,
        "min_turn": min_turn,
        "stop_below": stop_below,
        "degenerate": degenerate,
        "allow_mirrored": allow_mirrored,
        "limits": limits,
    }
    aligned(method, options)
    args = {"source": source, "method": method, "start": start, "iterations": iterations}
    return run("align", [target], args, options, Alignment, reject, crease_angle)


def sharp_edges(
    mesh: Mesh,
    *,
    angle: float = 30.0,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """Both ends of the edges that are sharper than ``angle`` degrees, (n, 2, 3)."""
    return run("sharp_edges", [mesh], {"angle": angle}, {}, same, reject, crease_angle)


def feature_lines(
    mesh: Mesh,
    *,
    kind: Literal["sharp", "materials", "uvs", "normals"] = "sharp",
    angle: float = 30.0,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> FeatureLines:
    """Lines along ``sharp`` and open edges, or along the borders of ``materials``, ``uvs`` or ``normals``.

    With the corners where they meet and the patches of surface between them.
    """
    return run("feature_lines", [mesh], {"kind": kind, "angle": angle}, {}, features, reject, crease_angle)


def edges(
    mesh: Mesh,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """Both ends of every edge, each edge once, (n, 2, 3)."""
    return run("edges", [mesh], {}, {}, same, reject, crease_angle)


def triangle_neighbors(
    mesh: Mesh,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Ints:
    """The neighbours of every triangle across its first, second and third edge, (m, 3).

    -1 where there is none or more than one.
    """
    return run("triangle_neighbors", [mesh], {}, {}, same, reject, crease_angle)


def vertex_neighbors(
    mesh: Mesh,
    *,
    rings: int = 1,
    distance: float | None = None,
    only: bool = False,
    include_self: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> NeighborLists:
    """The vertices near each vertex.

    :param rings: Within this many edges.
    :param distance: Instead: how far away.
    :param only: Only the last ring, not the ones before it.
    :param include_self: The vertex itself is in its own list, too. Default: false.
    """
    args = {"rings": rings, "distance": distance, "only": only}
    options = {"self": include_self, "limits": limits}
    return run("vertex_neighbors", [mesh], args, options, NeighborLists, reject, crease_angle)


def open_edges(
    mesh: Mesh,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Contour]:
    """The rims of holes and of open surfaces, in the direction of the triangles along them."""
    return run("open_edges", [mesh], {}, {}, lines, reject, crease_angle)


def isolines(
    mesh: Mesh,
    values: npt.ArrayLike,
    levels: npt.ArrayLike,
    *,
    tolerance: float | None = None,
    flat_edges: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[list[Contour]]:
    """The lines where ``values``, one per vertex, reach each of the levels.

    :param tolerance: Vertices this close to a level count as on it. Default: 0.
    :param flat_edges: Also return the edges inside of faces that are on a level as a whole.
        Default: false.
    """
    options = {"tolerance": tolerance, "flat_edges": flat_edges, "limits": limits}
    return run(
        "isolines", [mesh], {"values": values, "levels": levels}, options, layers, reject, crease_angle
    )


def slice(
    mesh: Mesh,
    point: npt.ArrayLike,
    normal: npt.ArrayLike,
    *,
    tolerance: float | None = None,
    flat_edges: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[Contour]:
    """The outlines where a plane cuts the mesh. For many planes see ``slice_layers``.

    :param tolerance: Vertices this close to the plane count as on it. Default: 0.
    :param flat_edges: Also return the edges inside of faces that lie flat in the plane.
        Default: false.
    """
    args = {"points": spot(point, "point"), "normal": normal}
    options = {"tolerance": tolerance, "flat_edges": flat_edges}
    return run("slice", [mesh], args, options, lines, reject, crease_angle)


def slice_layers(
    mesh: Mesh,
    points: npt.ArrayLike,
    normal: npt.ArrayLike,
    *,
    tolerance: float | None = None,
    flat_edges: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> list[list[Contour]]:
    """The outlines for many planes with one normal, one list for each of the ``points``, (n, 3)."""
    options = {"tolerance": tolerance, "flat_edges": flat_edges}
    return run("slice", [mesh], {"points": points, "normal": normal}, options, layers, reject, crease_angle)


def vertex_normals(
    mesh: Mesh,
    *,
    weights: Literal["area", "angle", "equal"] | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """A smooth normal for every vertex, (n, 3).

    :param weights: Which faces count more: large ones (``area``, default), wide corners
        (``angle``), or none (``equal``).
    """
    return run("vertex_normals", [mesh], {}, {"weights": weights}, same, reject, crease_angle)


def face_normals(
    mesh: Mesh,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """The flat normal of every triangle, (m, 3)."""
    return run("face_normals", [mesh], {}, {}, same, reject, crease_angle)


def sample_surface(
    mesh: Mesh,
    count: int,
    *,
    seed: int = 0,
    pattern: Literal["strata", "halton"] | None = None,
    min_distance: float | None = None,
    attempts: int | None = None,
    exact_count: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> SurfaceSamples:
    """Points spread evenly over the surface. The same ``seed`` gives the same points.

    :param pattern: Which numbers place the points: one from each of many equal parts of the
        surface (``strata``, default), or the ``halton`` sequence.
    :param min_distance: No two samples are closer. There can then be fewer than asked for.
    :param attempts: How often to look for a place for each sample. Default: 32. Needs
        ``min_distance``.
    :param exact_count: Give an error when not all samples find a place. Default: false. Needs
        ``min_distance``.
    """
    options = {
        "pattern": pattern,
        "min_distance": min_distance,
        "attempts": attempts,
        "exact_count": exact_count,
    }
    needs(options, "attempts exact_count", min_distance is not None, "min_distance")
    return run(
        "sample_surface",
        [mesh],
        {"count": count, "seed": seed},
        options,
        SurfaceSamples,
        reject,
        crease_angle,
    )


def raycast(
    mesh: Mesh,
    origins: npt.ArrayLike,
    directions: npt.ArrayLike,
    *,
    max_distance: float = math.inf,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> RayHits:
    """The first triangle on each ray."""
    args = {"origins": origins, "directions": directions, "max_distance": max_distance}
    return run("raycast", [mesh], args, {}, RayHits, reject, crease_angle)


def raycast_all(
    mesh: Mesh,
    origins: npt.ArrayLike,
    directions: npt.ArrayLike,
    *,
    max_distance: float = math.inf,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> AllRayHits:
    """Every triangle on each ray. A ray through an edge hits the triangles on both sides."""
    args = {"origins": origins, "directions": directions, "max_distance": max_distance}
    return run("raycast_all", [mesh], args, {}, AllRayHits, reject, crease_angle)


def closest_points(
    mesh: Mesh,
    points: npt.ArrayLike,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> NearestPoints:
    """The nearest place on the surface for each point."""
    return run("closest_points", [mesh], {"points": points}, {}, NearestPoints, reject, crease_angle)


def contains(
    mesh: Mesh,
    points: npt.ArrayLike,
    *,
    sheet: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Flags:
    """Which points are inside the closed mesh.

    :param sheet: The mesh is an open surface, and the space behind it counts as its inside.
        Default: false.
    """
    return run("contains", [mesh], {"points": points}, {"sheet": sheet}, same, reject, crease_angle)


def locate(
    mesh: Mesh,
    points: npt.ArrayLike,
    on_surface: float,
    *,
    sheet: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Bytes:
    """Where each point is: 0 outside the closed mesh, 1 inside, 2 on its surface.

    :param on_surface: Points this close to the surface count as on it.
    :param sheet: As in ``contains``.
    """
    options = {"on_surface": on_surface, "sheet": sheet}
    return run("locate", [mesh], {"points": points}, options, same, reject, crease_angle)


def signed_distances(
    mesh: Mesh,
    points: npt.ArrayLike,
    *,
    sheet: bool | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Floats:
    """The distance from each point to the closed mesh, negative inside. For ``sheet`` see ``contains``."""
    return run("signed_distances", [mesh], {"points": points}, {"sheet": sheet}, same, reject, crease_angle)


def winding_numbers(
    mesh: Mesh,
    points: npt.ArrayLike,
    *,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Ints:
    """How often the closed surface goes around each point.

    0 outside, 1 inside, 2 where two parts overlap, -1 where the faces point inwards.
    """
    return run("winding_numbers", [mesh], {"points": points}, {}, same, reject, crease_angle)


def distance_field(
    mesh: Mesh,
    *,
    size: int | Sequence[int] = 64,
    padding: float | None = None,
    signed: bool | Literal["winding", "sheet"] = True,
    triangles: bool | None = None,
    limits: float | None = None,
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> Field:
    """The distance to the mesh on a grid around it.

    :param size: The number of values along x, y and z, or one number for all three.
    :param padding: The space around the mesh. Default: a tenth of its largest side.
    :param signed: Negative inside the mesh, which must be closed. ``winding`` also counts places
        where parts overlap as inside, and ``sheet`` takes the back of an open surface as the inside.
    :param triangles: Also return the nearest triangle for each value. Default: false.
    """
    args = {"size": grid(size), "padding": padding, "sign": sign_rule(signed)}
    options = {"triangles": triangles, "limits": limits}
    return run("distance_field", [mesh], args, options, field_of, reject, crease_angle)
