"""Point clouds, shapes, and meshes from other things."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

import numpy.typing as npt

from ._arguments import caps_of, cloud_aligned, grid_values, needs, outline_rings, rows, spot
from ._crater import Mesh
from ._run import run
from ._types import (
    Alignment,
    Field,
    FlatMesh,
    Floats,
    Matrix,
    OrientedBox,
    PointComparison,
    PointFit,
    PointNeighbors,
    PointReport,
    Points,
    PolygonMesh,
    ReconstructResult,
    ReducedPoints,
    Uints,
    as_mesh,
    comparison,
    reconstructed,
    same,
)
from ._types import box as box_of

Caps = Literal["start", "end"]
"""Close only one end. ``start`` is the bottom, or the first point of a path or profile."""

# Shapes. y points up.


def box(*, width: float = 1.0, height: float = 1.0, depth: float = 1.0) -> Mesh:
    """A box around the origin, with normals and UVs, like all shapes here."""
    return made("box", [width, height, depth])


def sphere(*, radius: float = 1.0, segments: int = 32, rings: int = 16) -> Mesh:
    """A sphere, with normals and without UVs."""
    return run("sphere", [], {"radius": radius, "segments": segments, "rings": rings}, {}, as_mesh)


def plane(
    *, width: float = 1.0, depth: float = 1.0, segments: int = 1, depth_segments: int | None = None
) -> Mesh:
    """A flat rectangle that faces up.

    :param segments: Parts along the width, and along the depth unless ``depth_segments`` says
        otherwise.
    """
    along = segments if depth_segments is None else depth_segments
    return made("plane", [width, depth], [segments, along])


def cylinder(
    *,
    radius: float = 1.0,
    height: float = 1.0,
    segments: int = 32,
    height_segments: int = 1,
    caps: bool | Caps = True,
) -> Mesh:
    """A cylinder. ``caps`` closes both ends, none, or only the ``start`` (bottom) or ``end``."""
    return made("cylinder", [radius, height], [segments, height_segments], caps=caps)


def cone(
    *,
    radius: float = 1.0,
    top_radius: float = 0.0,
    height: float = 1.0,
    segments: int = 32,
    height_segments: int = 1,
    caps: bool | Caps = True,
) -> Mesh:
    """A cone. A ``top_radius`` above 0 cuts the tip off."""
    return made("cone", [radius, top_radius, height], [segments, height_segments], caps=caps)


def capsule(
    *,
    radius: float = 1.0,
    height: float = 1.0,
    segments: int = 32,
    rings: int = 8,
    height_segments: int = 1,
) -> Mesh:
    """A cylinder with round ends. ``height`` is that of the straight part."""
    return made("capsule", [radius, height], [segments, rings, height_segments])


def torus(*, radius: float = 1.0, tube: float = 0.4, segments: int = 48, tube_segments: int = 16) -> Mesh:
    """A ring. ``tube`` is the radius of the pipe."""
    return made("torus", [radius, tube], [segments, tube_segments])


def tube(
    path: npt.ArrayLike,
    *,
    radius: float = 1.0,
    segments: int = 8,
    closed: bool = False,
    caps: bool | Caps = True,
) -> Mesh:
    """A pipe along points, (n, 3)."""
    return made("tube", [radius], [segments, int(closed)], rows(path, "path", 3), caps)


def extrude(outline: npt.ArrayLike, *, height: float = 1.0, caps: bool | Caps = True) -> Mesh:
    """A flat outline, x and z per corner, pulled up along y."""
    return made("extrude", [height], path=rows(outline, "outline", 2), caps=caps)


def revolve(profile: npt.ArrayLike, *, segments: int = 32, caps: bool | Caps = True) -> Mesh:
    """A profile turned around the y axis.

    :param profile: The distance from the axis and y per corner. Each y has to be above the one
        before.
    :param caps: Close the ends.
    """
    return made("revolve", segments=[segments], path=rows(profile, "profile", 2), caps=caps)


def made(
    kind: str,
    sizes: Sequence[float] = (),
    segments: Sequence[int] = (),
    path: npt.ArrayLike = (),
    caps: bool | Caps = True,
) -> Mesh:
    args = {"kind": kind, "sizes": sizes, "segments": segments, "path": path, "caps": caps_of(caps)}
    return run("shape", [], args, {}, as_mesh)


# Meshes from points and numbers


def convex_hull(
    points: Points,
    *,
    invalid: Literal["stop", "skip"] | None = None,
    duplicates: Literal["merge", "stop"] | None = None,
) -> Mesh:
    """The smallest convex mesh around points or around a mesh.

    :param invalid: Points that are not finite numbers are an error (``stop``, default) or left out
        (``skip``).
    :param duplicates: Whether repeated points count once (``merge``, default) or are an error
        (``stop``).
    """
    options = {"invalid": invalid, "duplicates": duplicates}
    return run("convex_hull", [], {"points": points}, options, as_mesh)


def convex_hull_2d(
    points: npt.ArrayLike,
    *,
    invalid: Literal["stop", "skip"] | None = None,
    duplicates: Literal["merge", "stop"] | None = None,
) -> Uints:
    """The corners of the convex outline around flat points, (n, 2), counterclockwise.

    They are the numbers of the points. For the settings see ``convex_hull``.
    """
    options = {"invalid": invalid, "duplicates": duplicates}
    return run("convex_hull_2d", [], {"points": points}, options, same)


def minkowski_sum(first: Points, second: Points, *, limits: float | None = None) -> Mesh:
    """The space that one convex shape covers while it moves over another.

    Shapes that are not convex count as their hull.
    """
    args = {"first": first, "second": second, "difference": False}
    return run("minkowski", [], args, {"limits": limits}, as_mesh)


def minkowski_difference(first: Points, second: Points, *, limits: float | None = None) -> Mesh:
    """All differences between points of two convex shapes.

    It contains the origin exactly when the shapes touch.
    """
    args = {"first": first, "second": second, "difference": True}
    return run("minkowski", [], args, {"limits": limits}, as_mesh)


def level_set(field: Field, *, level: float = 0.0, limits: float | None = None) -> Mesh:
    """The surface where a field has the value ``level``. Smaller values are inside."""
    values, size = grid_values(field)
    args = {"values": values, "size": size, "min": field.min, "max": field.max, "level": level}
    return run("level_set", [], args, {"limits": limits}, as_mesh)


@overload
def reconstruct(
    points: npt.ArrayLike,
    normals: npt.ArrayLike,
    *,
    resolution: int = 64,
    neighbors: int | None = None,
    radius: float | None = None,
    falloff: float | None = None,
    padding: float | None = None,
    duplicates: Literal["merge", "keep", "stop"] | None = None,
    level: float | None = None,
    degenerate_scale: float | None = None,
    limits: float | None = None,
    details: Literal[False] = False,
) -> Mesh: ...
@overload
def reconstruct(
    points: npt.ArrayLike,
    normals: npt.ArrayLike,
    *,
    resolution: int = 64,
    neighbors: int | None = None,
    radius: float | None = None,
    falloff: float | None = None,
    padding: float | None = None,
    duplicates: Literal["merge", "keep", "stop"] | None = None,
    level: float | None = None,
    degenerate_scale: float | None = None,
    limits: float | None = None,
    details: Literal[True],
) -> ReconstructResult: ...
def reconstruct(
    points: npt.ArrayLike,
    normals: npt.ArrayLike,
    *,
    resolution: int = 64,
    neighbors: int | None = None,
    radius: float | None = None,
    falloff: float | None = None,
    padding: float | None = None,
    duplicates: Literal["merge", "keep", "stop"] | None = None,
    level: float | None = None,
    degenerate_scale: float | None = None,
    limits: float | None = None,
    details: bool = False,
) -> Mesh | ReconstructResult:
    """A surface through scanned points.

    :param normals: One per point. They point outwards, as ``estimate_normals`` can return them.
    :param resolution: The number of grid steps per side.
    :param neighbors: How many points shape each place. Default: 12.
    :param radius: Points that are farther away than this do not count. Default: found from the cloud.
    :param falloff: How fast the influence of a point fades with its distance. Default: 0.15.
    :param padding: Grid steps of free space around the cloud. Default: 2.5.
    :param duplicates: Repeated points count once (``merge``, default), all count (``keep``), or
        they are an error (``stop``).
    :param level: Take the surface at this signed distance from the points. Default: 0.
    :param degenerate_scale: The size to work with when all points are at one place. Default: 1.
    :param details: Return a ``ReconstructResult``: also which points shape each vertex.
    """
    args = {"points": points, "normals": normals, "resolution": resolution}
    options = {
        "neighbors": neighbors,
        "radius": radius,
        "falloff": falloff,
        "padding": padding,
        "duplicates": duplicates,
        "level": level,
        "degenerate_scale": degenerate_scale,
        "limits": limits,
        "details": details or None,
    }
    if details:
        return run("reconstruct", [], args, options, reconstructed)
    return run("reconstruct", [], args, options, as_mesh)


def from_polygons(
    points: npt.ArrayLike,
    sizes: npt.ArrayLike,
    corners: npt.ArrayLike,
    *,
    method: Literal["best", "fan"] | None = None,
    bent: bool | None = None,
    max_dent: float | None = None,
    recenter: bool | None = None,
    limits: float | None = None,
) -> PolygonMesh:
    """A mesh from flat faces with any number of corners, as other programs export them.

    :param points: (n, 3), also as 64-bit numbers.
    :param sizes: The number of corners of each face.
    :param corners: The vertices of all faces in a row, counterclockwise seen from outside.
    :param method: ``best`` (default) also works for faces with dents; ``fan`` is only right for
        faces without.
    :param bent: Accept faces that are not quite flat. Default: true.
    :param max_dent: With ``bent=False``: faces whose corners are no farther than this from one
        plane still count as flat.
    :param recenter: Move the mesh to the origin and scale it, for places far away such as map
        coordinates. Default: false.
    """
    options = {"method": method, "bent": bent, "max_dent": max_dent, "recenter": recenter, "limits": limits}
    args = {"points": points, "sizes": sizes, "corners": corners}
    return run("from_polygons", [], args, options, PolygonMesh)


def triangulate(
    outline: npt.ArrayLike,
    holes: Sequence[npt.ArrayLike] = (),
    *,
    min_angle: float | None = None,
    max_area: float | None = None,
    lines: npt.ArrayLike | None = None,
    max_points: int | None = None,
    strict: bool | None = None,
    limits: float | None = None,
) -> FlatMesh:
    """Triangles for a flat outline, (n, 2), with holes.

    :param min_angle: Add points until no angle is smaller than this many degrees.
    :param max_area: Add points until no triangle is larger.
    :param lines: Lines inside the outline that must become edges: both ends of each, (n, 2, 2).
    :param max_points: The most points to add. Needs ``min_angle`` or ``max_area``.
    :param strict: Give an error when the angle or area cannot be reached. Default: false. Needs
        ``min_angle`` or ``max_area``.
    """
    options = {"max_points": max_points, "strict": strict, "limits": limits}
    refined = min_angle is not None or max_area is not None
    needs(options, "max_points strict", refined, "min_angle or max_area")
    points, rings = outline_rings(outline, holes)
    args = {
        "points": points,
        "rings": rings,
        "min_angle": min_angle,
        "max_area": max_area,
        "lines": () if lines is None else rows(lines, "lines", 2),
    }
    return run("triangulate", [], args, options, FlatMesh)


def triangulate_points(
    points: npt.ArrayLike,
    *,
    duplicates: Literal["merge", "stop"] | None = None,
    limits: float | None = None,
) -> Uints:
    """Triangles between loose flat points, (n, 2), as few narrow ones as possible (Delaunay).

    Returns numbers of points, (m, 3). For ``duplicates`` see ``convex_hull``.
    """
    options = {"duplicates": duplicates, "limits": limits}
    return run("triangulate_points", [], {"points": points}, options, same)


# Point clouds


def oriented_box(points: Points, *, tight: bool = False, limits: float | None = None) -> OrientedBox:
    """The box that fits points or a mesh best.

    :param tight: Look along every face of the convex hull. It takes longer and finds a smaller box.
    :param limits: Needs ``tight``.
    """
    options = {"limits": limits}
    needs(options, "limits", tight, "tight=True")
    return run("oriented_box", [], {"points": points, "tight": tight}, options, box_of)


def measure_points(points: Points) -> PointReport:
    """The centre, box and spread of a cloud, and how many places its points have."""
    return run("measure_points", [], {"points": points}, {}, PointReport)


def point_neighbors(
    points: Points, queries: Points | None = None, *, count: int = 1, distance: float | None = None
) -> PointNeighbors:
    """The nearest points of the cloud for each query.

    :param queries: Default: the points themselves.
    :param count: How many.
    :param distance: Instead: all within this distance.
    """
    args = {
        "points": points,
        "queries": points if queries is None else queries,
        "count": count,
        "distance": distance,
    }
    return run("point_neighbors", [], args, {}, PointNeighbors)


def estimate_normals(
    points: Points,
    *,
    neighbors: int = 16,
    away_from: npt.ArrayLike | None = None,
    towards: npt.ArrayLike | None = None,
    unoriented: bool | None = None,
) -> Floats:
    """A normal for every point, from its neighbours, (n, 3).

    :param away_from: All normals point away from this place, for example one inside the shape.
    :param towards: All normals point to this place, for example the scanner.
    :param unoriented: Leave each normal on the side where it falls, which can differ between
        neighbours. Default: false.
    """
    if away_from is not None and towards is not None:
        raise ValueError("pass either away_from or towards")
    place = towards if away_from is None else away_from
    args = {
        "points": points,
        "neighbors": neighbors,
        "place": () if place is None else spot(place, "the place"),
        "towards": towards is not None,
    }
    return run("estimate_normals", [], args, {"unoriented": unoriented}, same)


def downsample(
    points: Points,
    size: float,
    *,
    keep_point: Literal["average", "nearest", "first"] | None = None,
    origin: npt.ArrayLike | None = None,
    limits: float | None = None,
) -> ReducedPoints:
    """One point for every cube of this size.

    :param keep_point: What stays of each cube: the ``average`` (default), the point ``nearest`` to
        it, or the ``first`` one.
    :param origin: A corner of the grid. Default: 0, 0, 0.
    """
    options = {"keep": keep_point, "origin": origin, "limits": limits}
    return run("downsample", [], {"points": points, "size": size}, options, ReducedPoints)


def unique_points(
    points: Points,
    *,
    normals: npt.ArrayLike | None = None,
    normal_angle: float | None = None,
    limits: float | None = None,
) -> ReducedPoints:
    """The cloud without repeated points.

    :param normals: One per point. Points at one place then only count as repeated when their
        normals are equal, too.
    :param normal_angle: Normals up to this many degrees apart count as equal. Default: only the
        same numbers.
    """
    options = {"normals": normals, "normal_angle": normal_angle, "limits": limits}
    return run("unique_points", [], {"points": points}, options, ReducedPoints)


def outliers(
    points: Points,
    *,
    neighbors: int = 16,
    deviations: float = 2.0,
    distance: float | None = None,
    limits: float | None = None,
) -> Uints:
    """The numbers of the points that are far away from the others.

    :param neighbors: How many neighbours count.
    :param deviations: Points whose neighbours are this many standard deviations farther away than
        usual are outliers.
    :param distance: Instead: points with fewer than ``neighbors`` others within this distance are
        outliers.
    """
    args = {"points": points, "neighbors": neighbors, "deviations": deviations, "distance": distance}
    return run("outliers", [], args, {"limits": limits}, same)


def compare_points(
    first: Points,
    second: Points,
    *,
    share: float | None = None,
    max_distance: float | None = None,
    samples: int | None = None,
    pairs: bool | None = None,
    limits: float | None = None,
) -> PointComparison:
    """How far two clouds are from each other.

    :param share: Count only this share of the points, the nearest ones. Default: 1.
    :param max_distance: Count only points that are no farther.
    :param samples: Look at no more than this many points of each cloud. Default: all.
    :param pairs: Also return which points belong together. Default: false.
    """
    options = {
        "share": share,
        "max_distance": max_distance,
        "samples": samples,
        "pairs": pairs,
        "limits": limits,
    }
    return run("compare_points", [], {"first": first, "second": second}, options, comparison)


def align_points(
    source: Points,
    target: Points,
    *,
    method: Literal["boxes", "soft", "both"] = "both",
    start: Matrix | None = None,
    iterations: int = 50,
    scale: bool = False,
    neighbors: int | None = None,
    softness: float | None = None,
    share: float | None = None,
    max_distance: float | None = None,
    samples: float | None = None,
    robust: Literal["none", "huber", "cauchy", "tukey"] | None = None,
    robust_size: float | None = None,
    min_scale: float | None = None,
    max_scale: float | None = None,
    min_points: int | None = None,
    min_move: float | None = None,
    min_turn: float | None = None,
    stop_below: float | None = None,
    degenerate: float | None = None,
    allow_mirrored: bool | None = None,
    limits: float | None = None,
) -> Alignment:
    """The movement that lays one point cloud onto another, without a mesh.

    :param method: ``boxes`` finds a rough place from the boxes around both clouds, and with
        ``scale`` the size, too. ``soft`` is an exact fit where every point follows several others;
        it needs a ``start`` that is roughly right. ``both`` does one after the other, and with
        ``scale`` only the first.
    :param start: For ``soft``: where to start. Default: no movement.
    :param scale: For ``boxes`` and ``both``: also find the size.
    :param neighbors: For ``soft``: how many points each one follows. Default: 4.
    :param softness: For ``soft``: from which distance on they count less. Default: 0.05.
    :param min_scale: With ``scale``: the smallest size to try.
    :param max_scale: With ``scale``: the largest size to try.

    For the other settings see ``align``.
    """
    options = {
        "scale": scale or None,
        "neighbors": neighbors,
        "softness": softness,
        "share": share,
        "max_distance": max_distance,
        "samples": samples,
        "robust": robust,
        "robust_size": robust_size,
        "min_scale": min_scale,
        "max_scale": max_scale,
        "min_points": min_points,
        "min_move": min_move,
        "min_turn": min_turn,
        "stop_below": stop_below,
        "degenerate": degenerate,
        "allow_mirrored": allow_mirrored,
        "limits": limits,
    }
    cloud_aligned(method, {**options, "start": start})
    args = {"source": source, "target": target, "start": start, "iterations": iterations}
    if method != "both":
        return run("align_points", [], {**args, "method": method}, options, Alignment)
    rough = run("align_points", [], {**args, "method": "boxes"}, options, Alignment)
    if scale:
        return rough
    args["start"] = rough.matrix
    fine = run("align_points", [], {**args, "method": "soft"}, options, Alignment)
    return Alignment(fine.matrix, fine.iterations + rough.iterations, fine.scale, fine.rms, fine.converged)


def fit_points(
    source: npt.ArrayLike,
    target: npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    scale: bool = False,
    min_scale: float | None = None,
    max_scale: float | None = None,
    scale_limit: Literal["stop", "clamp"] | None = None,
    min_correlation: float | None = None,
    degenerate: float | None = None,
    allow_mirrored: bool | None = None,
    limits: float | None = None,
) -> PointFit:
    """The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on.

    :param weights: One number per pair: how much it counts.
    :param scale: Also find the size.
    :param min_scale: The smallest size that counts. Needs ``scale``, like the next three and ``limits``.
    :param max_scale: The largest size that counts.
    :param scale_limit: Whether a size outside of these limits is an error (``stop``, default) or is
        set to the limit (``clamp``).
    :param min_correlation: How alike both shapes must be for a size to make sense.
    :param degenerate: From which share on points on a line or in one place are refused.
    :param allow_mirrored: Return the best turn for mirrored points instead of an error.
        Default: false.
    """
    options = {
        "min_scale": min_scale,
        "max_scale": max_scale,
        "scale_limit": scale_limit,
        "min_correlation": min_correlation,
        "degenerate": degenerate,
        "allow_mirrored": allow_mirrored,
        "limits": limits,
    }
    needs(options, "limits max_scale min_correlation min_scale scale_limit", scale, "scale=True")
    args = {"source": source, "target": target, "weights": weights, "scale": scale}
    return run("fit_points", [], args, options, PointFit)
