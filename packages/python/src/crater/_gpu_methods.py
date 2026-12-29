"""Made by scripts/gpu_methods.py. Change the functions there, not here."""

# mypy: disable-error-code="no-any-return"
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

from ._arguments import aligned, grid, grid_values, needs, sign_rule, simplified, spot, target
from ._crater import GpuArray, GpuMesh, Mesh
from ._run import GpuResult, Runner
from ._types import (
    Alignment,
    Constraint,
    Contour,
    Curvature,
    Defect,
    DeformResult,
    Field,
    Flags,
    Floats,
    Ints,
    Matrix,
    MergeResult,
    MeshComparison,
    MeshReport,
    NearestPoints,
    NeighborLists,
    OffsetResult,
    Operand,
    Operation,
    OrientedBox,
    OrientResult,
    PointNeighbors,
    Points,
    Policy,
    RayHits,
    ReducedPoints,
    SplitResult,
    SurfacePath,
    SurfaceSamples,
    TriangleLabels,
    Uints,
    as_mesh,
    field_of,
    layers,
    lines,
    path,
    report,
    same,
)
from ._types import box as box_of


class Methods(Runner):
    """The operations that both the CPU and the GPU have."""

    @overload
    def simplify(
        self,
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
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def simplify(
        self,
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
        keep: Literal[True],
    ) -> GpuMesh: ...
    def simplify(
        self,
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
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """Fewer triangles for nearly the same shape.

        ``keep_borders``, ``keep_seams``, ``max_error``, ``max_turn``, ``fast`` and other settings
        that change the steps exist on the CPU only, and are an error here. With ``keep``, a mesh
        with normals, UVs, colours or materials is finished by the CPU, and ``uploaded`` is true.

        For the settings see ``crater.simplify``.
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
        result = self._run("simplify", [mesh], args, options, as_mesh, reject, crease_angle, keep=keep)
        return simplified(mesh, result, aim, is_count)

    @overload
    def smooth(
        self,
        mesh: Mesh | GpuMesh,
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
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def smooth(
        self,
        mesh: Mesh | GpuMesh,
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
        keep: Literal[True],
    ) -> GpuMesh: ...
    def smooth(
        self,
        mesh: Mesh | GpuMesh,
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
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """Takes noise and steps out of the surface.

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.smooth``.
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
        return self._run("smooth", [mesh], args, options, as_mesh, reject, crease_angle, keep=keep)

    @overload
    def subdivide(
        self,
        mesh: Mesh,
        *,
        levels: int = 1,
        smooth: bool = True,
        keep_borders: bool | None = None,
        irregular: Literal["keep", "stop"] | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def subdivide(
        self,
        mesh: Mesh,
        *,
        levels: int = 1,
        smooth: bool = True,
        keep_borders: bool | None = None,
        irregular: Literal["keep", "stop"] | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def subdivide(
        self,
        mesh: Mesh,
        *,
        levels: int = 1,
        smooth: bool = True,
        keep_borders: bool | None = None,
        irregular: Literal["keep", "stop"] | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """More triangles, and a rounder shape.

        For the settings see ``crater.subdivide``.
        """
        options = {"keep_borders": keep_borders, "irregular": irregular, "limits": limits}
        return self._run(
            "subdivide",
            [mesh],
            {"levels": levels, "smooth": smooth},
            options,
            as_mesh,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def offset(
        self,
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
        keep: Literal[False] = False,
    ) -> OffsetResult[Mesh]: ...
    @overload
    def offset(
        self,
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
        keep: Literal[True],
    ) -> OffsetResult[GpuMesh]: ...
    def offset(
        self,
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
        keep: bool = False,
    ) -> OffsetResult[Mesh] | OffsetResult[GpuMesh]:
        """Moves the surface outwards, or inwards with a negative distance.

        For the settings see ``crater.offset``.
        """
        options = {
            "unclear": unclear,
            "crossings": crossings,
            "stop_on_crossing": stop_on_crossing,
            "normals": normals,
            "limits": limits,
        }
        return self._run(
            "offset",
            [mesh],
            {"distance": distance},
            options,
            OffsetResult[Mesh],
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def thicken(
        self,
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
        keep: Literal[False] = False,
    ) -> OffsetResult[Mesh]: ...
    @overload
    def thicken(
        self,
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
        keep: Literal[True],
    ) -> OffsetResult[GpuMesh]: ...
    def thicken(
        self,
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
        keep: bool = False,
    ) -> OffsetResult[Mesh] | OffsetResult[GpuMesh]:
        """Makes a closed plate out of an open surface. For the other settings see ``offset``.

        With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true.

        For the settings see ``crater.thicken``.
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
        return self._run(
            "thicken", [mesh], args, options, OffsetResult[Mesh], reject, crease_angle, keep=keep
        )

    @overload
    def weld(
        self,
        mesh: Mesh,
        *,
        distance: float = 0.0,
        average: bool | None = None,
        duplicates: Literal["keep", "same", "any"] | None = None,
        flat_below: float | None = None,
        keep_unused: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def weld(
        self,
        mesh: Mesh,
        *,
        distance: float = 0.0,
        average: bool | None = None,
        duplicates: Literal["keep", "same", "any"] | None = None,
        flat_below: float | None = None,
        keep_unused: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def weld(
        self,
        mesh: Mesh,
        *,
        distance: float = 0.0,
        average: bool | None = None,
        duplicates: Literal["keep", "same", "any"] | None = None,
        flat_below: float | None = None,
        keep_unused: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """Joins equal vertices, and removes flat and double triangles.

        Only equal vertices: a ``distance`` exists on the CPU only.

        For the settings see ``crater.weld``.
        """
        options = {
            "average": average,
            "duplicates": duplicates,
            "flat_below": flat_below,
            "keep_unused": keep_unused,
        }
        return self._run(
            "weld", [mesh], {"distance": distance}, options, as_mesh, reject, crease_angle, keep=keep
        )

    @overload
    def orient(
        self,
        mesh: Mesh,
        *,
        outwards: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> OrientResult[Mesh]: ...
    @overload
    def orient(
        self,
        mesh: Mesh,
        *,
        outwards: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> OrientResult[GpuMesh]: ...
    def orient(
        self,
        mesh: Mesh,
        *,
        outwards: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> OrientResult[Mesh] | OrientResult[GpuMesh]:
        """Turns all faces outwards.

        For the settings see ``crater.orient``.
        """
        return self._run(
            "orient", [mesh], {}, {"outwards": outwards}, OrientResult[Mesh], reject, crease_angle, keep=keep
        )

    @overload
    def merge(
        self,
        meshes: Sequence[Operand],
        *,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> MergeResult[Mesh]: ...
    @overload
    def merge(
        self,
        meshes: Sequence[Operand],
        *,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> MergeResult[GpuMesh]: ...
    def merge(
        self,
        meshes: Sequence[Operand],
        *,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> MergeResult[Mesh] | MergeResult[GpuMesh]:
        """Puts several meshes into one, without cutting them.

        For the settings see ``crater.merge``.
        """
        return self._run(
            "merge", meshes, {}, {"limits": limits}, MergeResult[Mesh], reject, crease_angle, keep=keep
        )

    @overload
    def extract(
        self,
        mesh: Mesh,
        triangles: npt.ArrayLike,
        *,
        keep_vertices: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def extract(
        self,
        mesh: Mesh,
        triangles: npt.ArrayLike,
        *,
        keep_vertices: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def extract(
        self,
        mesh: Mesh,
        triangles: npt.ArrayLike,
        *,
        keep_vertices: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """Only the triangles with these numbers.

        For the settings see ``crater.extract``.
        """
        options = {"keep_vertices": keep_vertices, "limits": limits}
        return self._run(
            "extract", [mesh], {"triangles": triangles}, options, as_mesh, reject, crease_angle, keep=keep
        )

    @overload
    def deform(
        self,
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
        keep: Literal[False] = False,
    ) -> DeformResult[Mesh]: ...
    @overload
    def deform(
        self,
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
        keep: Literal[True],
    ) -> DeformResult[GpuMesh]: ...
    def deform(
        self,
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
        keep: bool = False,
    ) -> DeformResult[Mesh] | DeformResult[GpuMesh]:
        """Moves some vertices to ``targets``, (n, 3); the surface follows smoothly.

        For the settings see ``crater.deform``.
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
        return self._run("deform", [mesh], args, options, DeformResult[Mesh], reject, crease_angle, keep=keep)

    @overload
    def separate(
        self,
        mesh: Mesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> list[Mesh]: ...
    @overload
    def separate(
        self,
        mesh: Mesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> list[GpuMesh]: ...
    def separate(
        self,
        mesh: Mesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> list[Mesh] | list[GpuMesh]:
        """One mesh for each connected part.

        For the settings see ``crater.separate``.
        """
        return self._run(
            "separate", [mesh], {}, {"connected_by": connected_by}, same, reject, crease_angle, keep=keep
        )

    @overload
    def split(
        self,
        mesh: Mesh | GpuMesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        cap: bool = True,
        cap_material: int = 0,
        tolerance: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> SplitResult[Mesh]: ...
    @overload
    def split(
        self,
        mesh: Mesh | GpuMesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        cap: bool = True,
        cap_material: int = 0,
        tolerance: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> SplitResult[GpuMesh]: ...
    def split(
        self,
        mesh: Mesh | GpuMesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        cap: bool = True,
        cap_material: int = 0,
        tolerance: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> SplitResult[Mesh] | SplitResult[GpuMesh]:
        """Cuts the mesh in two along a plane.

        With ``keep``, the parts stay on the GPU all the time only with ``cap=False``, and when
        the mesh has nothing but positions. Otherwise their ``uploaded`` is true. A ``GpuMesh``
        needs both, and a plane that cuts it cleanly: anything else is an error.

        For the settings see ``crater.split``.
        """
        args = {"point": point, "normal": normal, "cap": cap, "cap_material": cap_material}
        return self._run(
            "split",
            [mesh],
            args,
            {"tolerance": tolerance},
            SplitResult[Mesh],
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def field_boolean(
        self,
        operation: Operation,
        first: Operand,
        second: Operand,
        *,
        resolution: int = 64,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def field_boolean(
        self,
        operation: Operation,
        first: Operand,
        second: Operand,
        *,
        resolution: int = 64,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def field_boolean(
        self,
        operation: Operation,
        first: Operand,
        second: Operand,
        *,
        resolution: int = 64,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """An approximate Boolean for shapes that need no sharp edges.

        For the settings see ``crater.field_boolean``.
        """
        args = {"operation": operation, "resolution": resolution, "allow_open": allow_open, "sheets": sheets}
        return self._run("field_boolean", [first, second], args, {}, as_mesh, reject, crease_angle, keep=keep)

    @overload
    def inspect(self, mesh: Mesh, *, keep: Literal[False] = False) -> MeshReport: ...
    @overload
    def inspect(self, mesh: Mesh, *, keep: Literal[True]) -> GpuResult[MeshReport]: ...
    def inspect(self, mesh: Mesh, *, keep: bool = False) -> MeshReport | GpuResult[MeshReport]:
        """Whether the mesh is closed, its faults, size, area and volume.

        For the settings see ``crater.inspect``.
        """
        return self._run("inspect", [mesh], {}, {}, report, keep=keep)

    @overload
    def components(
        self,
        mesh: Mesh | GpuMesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> TriangleLabels: ...
    @overload
    def components(
        self,
        mesh: Mesh | GpuMesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[TriangleLabels]: ...
    def components(
        self,
        mesh: Mesh | GpuMesh,
        *,
        connected_by: Literal["edges", "corners"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> TriangleLabels | GpuResult[TriangleLabels]:
        """The connected part that each triangle belongs to. For ``connected_by`` see ``separate``.

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.components``.
        """
        return self._run(
            "components",
            [mesh],
            {},
            {"connected_by": connected_by},
            TriangleLabels,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def segment(
        self,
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
        keep: Literal[False] = False,
    ) -> TriangleLabels: ...
    @overload
    def segment(
        self,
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
        keep: Literal[True],
    ) -> GpuResult[TriangleLabels]: ...
    def segment(
        self,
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
        keep: bool = False,
    ) -> TriangleLabels | GpuResult[TriangleLabels]:
        """Divides the surface along edges that are sharper than an angle in degrees, and where the settings say.

        For the settings see ``crater.segment``.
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
        return self._run(
            "segment", [mesh], {"angle": angle}, options, TriangleLabels, reject, crease_angle, keep=keep
        )

    @overload
    def segment_from(
        self,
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
        keep: Literal[False] = False,
    ) -> TriangleLabels: ...
    @overload
    def segment_from(
        self,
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
        keep: Literal[True],
    ) -> GpuResult[TriangleLabels]: ...
    def segment_from(
        self,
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
        keep: bool = False,
    ) -> TriangleLabels | GpuResult[TriangleLabels]:
        """Regions that grow from start triangles, up to sharp edges and to each other.

        For the settings see ``crater.segment_from``.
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
        return self._run(
            "segment_from", [mesh], args, options, TriangleLabels, reject, crease_angle, keep=keep
        )

    @overload
    def curvature(
        self,
        mesh: Mesh | GpuMesh,
        *,
        areas: Literal["voronoi", "barycentric"] | None = None,
        details: bool | None = None,
        flat_below: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Curvature: ...
    @overload
    def curvature(
        self,
        mesh: Mesh | GpuMesh,
        *,
        areas: Literal["voronoi", "barycentric"] | None = None,
        details: bool | None = None,
        flat_below: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[Curvature]: ...
    def curvature(
        self,
        mesh: Mesh | GpuMesh,
        *,
        areas: Literal["voronoi", "barycentric"] | None = None,
        details: bool | None = None,
        flat_below: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Curvature | GpuResult[Curvature]:
        """How strongly the surface bends at each vertex.

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU. The result
        has a row for each of its ``vertex_count`` vertices, also for the unused ones that ``.numpy()`` leaves out.
        ``details`` need the mesh on the CPU.

        For the settings see ``crater.curvature``.
        """
        options = {"areas": areas, "details": details, "flat_below": flat_below}
        needs(options, "flat_below", bool(details), "details=True")
        return self._run("curvature", [mesh], {}, options, Curvature, reject, crease_angle, keep=keep)

    @overload
    def geodesic_distances(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool = False,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def geodesic_distances(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool = False,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def geodesic_distances(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool = False,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """The way along the surface from the nearest of the ``sources`` (vertices) to every vertex.

        ``exact=True`` exists on the CPU only.

        For the settings see ``crater.geodesic_distances``.
        """
        options = {"edges_only": edges_only, "flat": flat}
        return self._run(
            "geodesic_distances",
            [mesh],
            {"sources": sources, "exact": exact},
            options,
            same,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def geodesic_path(
        self,
        mesh: Mesh,
        start: int,
        end: int,
        *,
        exact: bool = True,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> SurfacePath | None: ...
    @overload
    def geodesic_path(
        self,
        mesh: Mesh,
        start: int,
        end: int,
        *,
        exact: bool = True,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[SurfacePath] | None: ...
    def geodesic_path(
        self,
        mesh: Mesh,
        start: int,
        end: int,
        *,
        exact: bool = True,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> SurfacePath | None | GpuResult[SurfacePath] | None:
        """The shortest way along the surface between two vertices.

        The exact way exists on the CPU only, so pass ``exact=False``. With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true.

        For the settings see ``crater.geodesic_path``.
        """
        args = {"start": start, "end": end, "exact": exact}
        options = {"edges_only": edges_only, "flat": flat}
        return self._run("geodesic_path", [mesh], args, options, path, reject, crease_angle, keep=keep)

    @overload
    def nearest_sources(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool | None = None,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Ints: ...
    @overload
    def nearest_sources(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool | None = None,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def nearest_sources(
        self,
        mesh: Mesh,
        sources: npt.ArrayLike,
        *,
        exact: bool | None = None,
        edges_only: bool | None = None,
        flat: Literal["keep", "skip"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Ints | GpuArray:
        """For every vertex the nearest of the ``sources`` (vertices) along the surface.

        ``exact=True`` exists on the CPU only.

        For the settings see ``crater.nearest_sources``.
        """
        options = {"exact": exact, "edges_only": edges_only, "flat": flat}
        return self._run(
            "nearest_sources", [mesh], {"sources": sources}, options, same, reject, crease_angle, keep=keep
        )

    @overload
    def collisions(
        self,
        first: Operand,
        second: Operand,
        *,
        tolerance: float | None = None,
        relative_tolerance: float | None = None,
        flat: Literal["ignore", "overlap", "touch"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Uints: ...
    @overload
    def collisions(
        self,
        first: Operand,
        second: Operand,
        *,
        tolerance: float | None = None,
        relative_tolerance: float | None = None,
        flat: Literal["ignore", "overlap", "touch"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def collisions(
        self,
        first: Operand,
        second: Operand,
        *,
        tolerance: float | None = None,
        relative_tolerance: float | None = None,
        flat: Literal["ignore", "overlap", "touch"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Uints | GpuArray:
        """The triangles of two meshes that touch or cut each other, as pairs, (n, 2).

        For the settings see ``crater.collisions``.
        """
        options = {"tolerance": tolerance, "relative_tolerance": relative_tolerance, "flat": flat}
        return self._run("collisions", [first, second], {}, options, same, reject, crease_angle, keep=keep)

    @overload
    def compare(
        self,
        first: Operand,
        second: Operand,
        *,
        detail: int = 2,
        one_way: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> MeshComparison: ...
    @overload
    def compare(
        self,
        first: Operand,
        second: Operand,
        *,
        detail: int = 2,
        one_way: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[MeshComparison]: ...
    def compare(
        self,
        first: Operand,
        second: Operand,
        *,
        detail: int = 2,
        one_way: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> MeshComparison | GpuResult[MeshComparison]:
        """How different two surfaces are, for example before and after ``simplify``.

        For the settings see ``crater.compare``.
        """
        options = {"one_way": one_way, "limits": limits}
        return self._run(
            "compare",
            [first, second],
            {"detail": detail},
            options,
            MeshComparison,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def align(
        self,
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
        keep: Literal[False] = False,
    ) -> Alignment: ...
    @overload
    def align(
        self,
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
        keep: Literal[True],
    ) -> GpuResult[Alignment]: ...
    def align(
        self,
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
        keep: bool = False,
    ) -> Alignment | GpuResult[Alignment]:
        """The movement that lays points, or the vertices of a mesh, onto the surface of ``target`` (ICP).

        For the settings see ``crater.align``.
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
        return self._run("align", [target], args, options, Alignment, reject, crease_angle, keep=keep)

    @overload
    def sharp_edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        angle: float = 30.0,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def sharp_edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        angle: float = 30.0,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def sharp_edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        angle: float = 30.0,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """Both ends of the edges that are sharper than ``angle`` degrees, (n, 2, 3).

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.sharp_edges``.
        """
        return self._run("sharp_edges", [mesh], {"angle": angle}, {}, same, reject, crease_angle, keep=keep)

    @overload
    def edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def edges(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """Both ends of every edge, each edge once, (n, 2, 3).

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.edges``.
        """
        return self._run("edges", [mesh], {}, {}, same, reject, crease_angle, keep=keep)

    @overload
    def triangle_neighbors(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Ints: ...
    @overload
    def triangle_neighbors(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def triangle_neighbors(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Ints | GpuArray:
        """The neighbours of every triangle across its first, second and third edge, (m, 3).

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.triangle_neighbors``.
        """
        return self._run("triangle_neighbors", [mesh], {}, {}, same, reject, crease_angle, keep=keep)

    @overload
    def vertex_neighbors(
        self,
        mesh: Mesh,
        *,
        rings: int = 1,
        distance: float | None = None,
        only: bool = False,
        include_self: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> NeighborLists: ...
    @overload
    def vertex_neighbors(
        self,
        mesh: Mesh,
        *,
        rings: int = 1,
        distance: float | None = None,
        only: bool = False,
        include_self: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[NeighborLists]: ...
    def vertex_neighbors(
        self,
        mesh: Mesh,
        *,
        rings: int = 1,
        distance: float | None = None,
        only: bool = False,
        include_self: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> NeighborLists | GpuResult[NeighborLists]:
        """The vertices near each vertex.

        Up to two ``rings``. More, and ``only``, exist on the CPU only.

        For the settings see ``crater.vertex_neighbors``.
        """
        args = {"rings": rings, "distance": distance, "only": only}
        options = {"self": include_self, "limits": limits}
        return self._run(
            "vertex_neighbors", [mesh], args, options, NeighborLists, reject, crease_angle, keep=keep
        )

    @overload
    def open_edges(
        self,
        mesh: Mesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> list[Contour]: ...
    @overload
    def open_edges(
        self, mesh: Mesh, *, reject: Sequence[Defect] = (), crease_angle: float = 30.0, keep: Literal[True]
    ) -> GpuResult[list[Contour]]: ...
    def open_edges(
        self, mesh: Mesh, *, reject: Sequence[Defect] = (), crease_angle: float = 30.0, keep: bool = False
    ) -> list[Contour] | GpuResult[list[Contour]]:
        """The rims of holes and of open surfaces, in the direction of the triangles along them.

        With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true. It then holds both ends of every piece of the lines.

        For the settings see ``crater.open_edges``.
        """
        return self._run("open_edges", [mesh], {}, {}, lines, reject, crease_angle, keep=keep)

    @overload
    def slice(
        self,
        mesh: Mesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> list[Contour]: ...
    @overload
    def slice(
        self,
        mesh: Mesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[list[Contour]]: ...
    def slice(
        self,
        mesh: Mesh,
        point: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> list[Contour] | GpuResult[list[Contour]]:
        """The outlines where a plane cuts the mesh. For many planes see ``slice_layers``.

        With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true. It then holds both ends of every piece of the lines.

        For the settings see ``crater.slice``.
        """
        args = {"points": spot(point, "point"), "normal": normal}
        options = {"tolerance": tolerance, "flat_edges": flat_edges}
        return self._run("slice", [mesh], args, options, lines, reject, crease_angle, keep=keep)

    @overload
    def slice_layers(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> list[list[Contour]]: ...
    @overload
    def slice_layers(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[list[list[Contour]]]: ...
    def slice_layers(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        normal: npt.ArrayLike,
        *,
        tolerance: float | None = None,
        flat_edges: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> list[list[Contour]] | GpuResult[list[list[Contour]]]:
        """The outlines for many planes with one normal, one list for each of the ``points``, (n, 3).

        With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true. It then holds both ends of every piece of the lines.

        For the settings see ``crater.slice_layers``.
        """
        options = {"tolerance": tolerance, "flat_edges": flat_edges}
        return self._run(
            "slice",
            [mesh],
            {"points": points, "normal": normal},
            options,
            layers,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def vertex_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        weights: Literal["area", "angle", "equal"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def vertex_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        weights: Literal["area", "angle", "equal"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def vertex_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        weights: Literal["area", "angle", "equal"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """A smooth normal for every vertex, (n, 3).

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU. The result
        has a row for each of its ``vertex_count`` vertices, also for the unused ones that ``.numpy()`` leaves out.

        For the settings see ``crater.vertex_normals``.
        """
        return self._run(
            "vertex_normals", [mesh], {}, {"weights": weights}, same, reject, crease_angle, keep=keep
        )

    @overload
    def face_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def face_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def face_normals(
        self,
        mesh: Mesh | GpuMesh,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """The flat normal of every triangle, (m, 3).

        Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU.

        For the settings see ``crater.face_normals``.
        """
        return self._run("face_normals", [mesh], {}, {}, same, reject, crease_angle, keep=keep)

    @overload
    def sample_surface(
        self,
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
        keep: Literal[False] = False,
    ) -> SurfaceSamples: ...
    @overload
    def sample_surface(
        self,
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
        keep: Literal[True],
    ) -> GpuResult[SurfaceSamples]: ...
    def sample_surface(
        self,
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
        keep: bool = False,
    ) -> SurfaceSamples | GpuResult[SurfaceSamples]:
        """Points spread evenly over the surface. The same ``seed`` gives the same points.

        For the settings see ``crater.sample_surface``.
        """
        options = {
            "pattern": pattern,
            "min_distance": min_distance,
            "attempts": attempts,
            "exact_count": exact_count,
        }
        needs(options, "attempts exact_count", min_distance is not None, "min_distance")
        return self._run(
            "sample_surface",
            [mesh],
            {"count": count, "seed": seed},
            options,
            SurfaceSamples,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def raycast(
        self,
        mesh: Mesh | GpuMesh,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_distance: float = math.inf,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> RayHits: ...
    @overload
    def raycast(
        self,
        mesh: Mesh | GpuMesh,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_distance: float = math.inf,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[RayHits]: ...
    def raycast(
        self,
        mesh: Mesh | GpuMesh,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_distance: float = math.inf,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> RayHits | GpuResult[RayHits]:
        """The first triangle on each ray.

        Takes a ``GpuMesh`` from ``move_vertices``, too.

        For the settings see ``crater.raycast``.
        """
        args = {"origins": origins, "directions": directions, "max_distance": max_distance}
        return self._run("raycast", [mesh], args, {}, RayHits, reject, crease_angle, keep=keep)

    @overload
    def closest_points(
        self,
        mesh: Mesh | GpuMesh,
        points: npt.ArrayLike,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> NearestPoints: ...
    @overload
    def closest_points(
        self,
        mesh: Mesh | GpuMesh,
        points: npt.ArrayLike,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[NearestPoints]: ...
    def closest_points(
        self,
        mesh: Mesh | GpuMesh,
        points: npt.ArrayLike,
        *,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> NearestPoints | GpuResult[NearestPoints]:
        """The nearest place on the surface for each point.

        Takes a ``GpuMesh`` from ``move_vertices``, too.

        For the settings see ``crater.closest_points``.
        """
        return self._run(
            "closest_points", [mesh], {"points": points}, {}, NearestPoints, reject, crease_angle, keep=keep
        )

    @overload
    def contains(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Flags: ...
    @overload
    def contains(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[Flags]: ...
    def contains(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Flags | GpuResult[Flags]:
        """Which points are inside the closed mesh.

        For the settings see ``crater.contains``.
        """
        return self._run(
            "contains", [mesh], {"points": points}, {"sheet": sheet}, same, reject, crease_angle, keep=keep
        )

    @overload
    def signed_distances(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def signed_distances(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuArray: ...
    def signed_distances(
        self,
        mesh: Mesh,
        points: npt.ArrayLike,
        *,
        sheet: bool | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """The distance from each point to the closed mesh, negative inside. For ``sheet`` see ``contains``.

        For the settings see ``crater.signed_distances``.
        """
        return self._run(
            "signed_distances",
            [mesh],
            {"points": points},
            {"sheet": sheet},
            same,
            reject,
            crease_angle,
            keep=keep,
        )

    @overload
    def distance_field(
        self,
        mesh: Mesh,
        *,
        size: int | Sequence[int] = 64,
        padding: float | None = None,
        signed: bool | Literal["winding", "sheet"] = True,
        triangles: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> Field: ...
    @overload
    def distance_field(
        self,
        mesh: Mesh,
        *,
        size: int | Sequence[int] = 64,
        padding: float | None = None,
        signed: bool | Literal["winding", "sheet"] = True,
        triangles: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuResult[Field]: ...
    def distance_field(
        self,
        mesh: Mesh,
        *,
        size: int | Sequence[int] = 64,
        padding: float | None = None,
        signed: bool | Literal["winding", "sheet"] = True,
        triangles: bool | None = None,
        limits: float | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> Field | GpuResult[Field]:
        """The distance to the mesh on a grid around it.

        For the settings see ``crater.distance_field``.
        """
        args = {"size": grid(size), "padding": padding, "sign": sign_rule(signed)}
        options = {"triangles": triangles, "limits": limits}
        return self._run("distance_field", [mesh], args, options, field_of, reject, crease_angle, keep=keep)

    @overload
    def sphere(
        self, *, radius: float = 1.0, segments: int = 32, rings: int = 16, keep: Literal[False] = False
    ) -> Mesh: ...
    @overload
    def sphere(
        self, *, radius: float = 1.0, segments: int = 32, rings: int = 16, keep: Literal[True]
    ) -> GpuMesh: ...
    def sphere(
        self, *, radius: float = 1.0, segments: int = 32, rings: int = 16, keep: bool = False
    ) -> Mesh | GpuMesh:
        """A sphere, with normals and without UVs.

        For the settings see ``crater.sphere``.
        """
        return self._run(
            "sphere", [], {"radius": radius, "segments": segments, "rings": rings}, {}, as_mesh, keep=keep
        )

    @overload
    def convex_hull(
        self,
        points: Points,
        *,
        invalid: Literal["stop", "skip"] | None = None,
        duplicates: Literal["merge", "stop"] | None = None,
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def convex_hull(
        self,
        points: Points,
        *,
        invalid: Literal["stop", "skip"] | None = None,
        duplicates: Literal["merge", "stop"] | None = None,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def convex_hull(
        self,
        points: Points,
        *,
        invalid: Literal["stop", "skip"] | None = None,
        duplicates: Literal["merge", "stop"] | None = None,
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """The smallest convex mesh around points or around a mesh.

        For the settings see ``crater.convex_hull``.
        """
        options = {"invalid": invalid, "duplicates": duplicates}
        return self._run("convex_hull", [], {"points": points}, options, as_mesh, keep=keep)

    @overload
    def minkowski_sum(
        self, first: Points, second: Points, *, limits: float | None = None, keep: Literal[False] = False
    ) -> Mesh: ...
    @overload
    def minkowski_sum(
        self, first: Points, second: Points, *, limits: float | None = None, keep: Literal[True]
    ) -> GpuMesh: ...
    def minkowski_sum(
        self, first: Points, second: Points, *, limits: float | None = None, keep: bool = False
    ) -> Mesh | GpuMesh:
        """The space that one convex shape covers while it moves over another.

        For the settings see ``crater.minkowski_sum``.
        """
        args = {"first": first, "second": second, "difference": False}
        return self._run("minkowski", [], args, {"limits": limits}, as_mesh, keep=keep)

    @overload
    def minkowski_difference(
        self, first: Points, second: Points, *, limits: float | None = None, keep: Literal[False] = False
    ) -> Mesh: ...
    @overload
    def minkowski_difference(
        self, first: Points, second: Points, *, limits: float | None = None, keep: Literal[True]
    ) -> GpuMesh: ...
    def minkowski_difference(
        self, first: Points, second: Points, *, limits: float | None = None, keep: bool = False
    ) -> Mesh | GpuMesh:
        """All differences between points of two convex shapes.

        For the settings see ``crater.minkowski_difference``.
        """
        args = {"first": first, "second": second, "difference": True}
        return self._run("minkowski", [], args, {"limits": limits}, as_mesh, keep=keep)

    @overload
    def level_set(
        self, field: Field, *, level: float = 0.0, limits: float | None = None, keep: Literal[False] = False
    ) -> Mesh: ...
    @overload
    def level_set(
        self, field: Field, *, level: float = 0.0, limits: float | None = None, keep: Literal[True]
    ) -> GpuMesh: ...
    def level_set(
        self, field: Field, *, level: float = 0.0, limits: float | None = None, keep: bool = False
    ) -> Mesh | GpuMesh:
        """The surface where a field has the value ``level``. Smaller values are inside.

        For the settings see ``crater.level_set``.
        """
        values, size = grid_values(field)
        args = {"values": values, "size": size, "min": field.min, "max": field.max, "level": level}
        return self._run("level_set", [], args, {"limits": limits}, as_mesh, keep=keep)

    @overload
    def oriented_box(
        self,
        points: Points,
        *,
        tight: bool = False,
        limits: float | None = None,
        keep: Literal[False] = False,
    ) -> OrientedBox: ...
    @overload
    def oriented_box(
        self, points: Points, *, tight: bool = False, limits: float | None = None, keep: Literal[True]
    ) -> GpuResult[OrientedBox]: ...
    def oriented_box(
        self, points: Points, *, tight: bool = False, limits: float | None = None, keep: bool = False
    ) -> OrientedBox | GpuResult[OrientedBox]:
        """The box that fits points or a mesh best.

        For the settings see ``crater.oriented_box``.
        """
        options = {"limits": limits}
        needs(options, "limits", tight, "tight=True")
        return self._run("oriented_box", [], {"points": points, "tight": tight}, options, box_of, keep=keep)

    @overload
    def point_neighbors(
        self,
        points: Points,
        queries: Points | None = None,
        *,
        count: int = 1,
        distance: float | None = None,
        keep: Literal[False] = False,
    ) -> PointNeighbors: ...
    @overload
    def point_neighbors(
        self,
        points: Points,
        queries: Points | None = None,
        *,
        count: int = 1,
        distance: float | None = None,
        keep: Literal[True],
    ) -> GpuResult[PointNeighbors]: ...
    def point_neighbors(
        self,
        points: Points,
        queries: Points | None = None,
        *,
        count: int = 1,
        distance: float | None = None,
        keep: bool = False,
    ) -> PointNeighbors | GpuResult[PointNeighbors]:
        """The nearest points of the cloud for each query.

        Up to 32 neighbours, and a ``distance`` only for the points themselves.

        For the settings see ``crater.point_neighbors``.
        """
        args = {
            "points": points,
            "queries": points if queries is None else queries,
            "count": count,
            "distance": distance,
        }
        return self._run("point_neighbors", [], args, {}, PointNeighbors, keep=keep)

    @overload
    def estimate_normals(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        away_from: npt.ArrayLike | None = None,
        towards: npt.ArrayLike | None = None,
        unoriented: bool | None = None,
        keep: Literal[False] = False,
    ) -> Floats: ...
    @overload
    def estimate_normals(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        away_from: npt.ArrayLike | None = None,
        towards: npt.ArrayLike | None = None,
        unoriented: bool | None = None,
        keep: Literal[True],
    ) -> GpuArray: ...
    def estimate_normals(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        away_from: npt.ArrayLike | None = None,
        towards: npt.ArrayLike | None = None,
        unoriented: bool | None = None,
        keep: bool = False,
    ) -> Floats | GpuArray:
        """A normal for every point, from its neighbours, (n, 3).

        Up to 31 neighbours.

        For the settings see ``crater.estimate_normals``.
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
        return self._run("estimate_normals", [], args, {"unoriented": unoriented}, same, keep=keep)

    @overload
    def downsample(
        self,
        points: Points,
        size: float,
        *,
        keep_point: Literal["average", "nearest", "first"] | None = None,
        origin: npt.ArrayLike | None = None,
        limits: float | None = None,
        keep: Literal[False] = False,
    ) -> ReducedPoints: ...
    @overload
    def downsample(
        self,
        points: Points,
        size: float,
        *,
        keep_point: Literal["average", "nearest", "first"] | None = None,
        origin: npt.ArrayLike | None = None,
        limits: float | None = None,
        keep: Literal[True],
    ) -> GpuResult[ReducedPoints]: ...
    def downsample(
        self,
        points: Points,
        size: float,
        *,
        keep_point: Literal["average", "nearest", "first"] | None = None,
        origin: npt.ArrayLike | None = None,
        limits: float | None = None,
        keep: bool = False,
    ) -> ReducedPoints | GpuResult[ReducedPoints]:
        """One point for every cube of this size.

        For the settings see ``crater.downsample``.
        """
        options = {"keep": keep_point, "origin": origin, "limits": limits}
        return self._run(
            "downsample", [], {"points": points, "size": size}, options, ReducedPoints, keep=keep
        )

    @overload
    def unique_points(
        self,
        points: Points,
        *,
        normals: npt.ArrayLike | None = None,
        normal_angle: float | None = None,
        limits: float | None = None,
        keep: Literal[False] = False,
    ) -> ReducedPoints: ...
    @overload
    def unique_points(
        self,
        points: Points,
        *,
        normals: npt.ArrayLike | None = None,
        normal_angle: float | None = None,
        limits: float | None = None,
        keep: Literal[True],
    ) -> GpuResult[ReducedPoints]: ...
    def unique_points(
        self,
        points: Points,
        *,
        normals: npt.ArrayLike | None = None,
        normal_angle: float | None = None,
        limits: float | None = None,
        keep: bool = False,
    ) -> ReducedPoints | GpuResult[ReducedPoints]:
        """The cloud without repeated points.

        For the settings see ``crater.unique_points``.
        """
        options = {"normals": normals, "normal_angle": normal_angle, "limits": limits}
        return self._run("unique_points", [], {"points": points}, options, ReducedPoints, keep=keep)

    @overload
    def outliers(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        deviations: float = 2.0,
        distance: float | None = None,
        limits: float | None = None,
        keep: Literal[False] = False,
    ) -> Uints: ...
    @overload
    def outliers(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        deviations: float = 2.0,
        distance: float | None = None,
        limits: float | None = None,
        keep: Literal[True],
    ) -> GpuArray: ...
    def outliers(
        self,
        points: Points,
        *,
        neighbors: int = 16,
        deviations: float = 2.0,
        distance: float | None = None,
        limits: float | None = None,
        keep: bool = False,
    ) -> Uints | GpuArray:
        """The numbers of the points that are far away from the others.

        Up to 30 neighbours.

        For the settings see ``crater.outliers``.
        """
        args = {"points": points, "neighbors": neighbors, "deviations": deviations, "distance": distance}
        return self._run("outliers", [], args, {"limits": limits}, same, keep=keep)
