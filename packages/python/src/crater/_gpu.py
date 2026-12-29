"""The operations on the GPU."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

from . import _crater
from ._arguments import mending, rounds, simplified, target
from ._crater import BooleanResult, GpuArray, GpuMesh, Mesh, Preview
from ._types import (
    Constraint,
    Defect,
    MeshReport,
    Operand,
    Operands,
    Operation,
    Policy,
    RepairResult,
    report,
)


class Gpu(_crater.Gpu):
    """A connection to the GPU, with the functions of the module.

    Raises ``GpuUnavailableError`` when there is no GPU that Crater can use. The functions of
    the module work without one. Results come back as NumPy arrays. With ``keep=True`` they
    stay on the GPU until you call ``.numpy()``.

    What the GPU holds for a mesh stays there for the next call, and goes with the mesh. One
    operation runs at a time; other threads wait for their turn.
    """

    @property
    def name(self) -> str:
        """The name of the GPU."""
        return self._info()[0]

    @property
    def backend(self) -> str:
        """``metal``, ``vulkan`` or ``dx12``."""
        return self._info()[1]

    def __repr__(self) -> str:
        return "<crater.Gpu, closed>" if self.closed else f"<crater.Gpu {self.name} ({self.backend})>"

    def __enter__(self) -> Gpu:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @overload
    def subtract(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> BooleanResult: ...
    @overload
    def subtract(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def subtract(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> BooleanResult | GpuMesh:
        """``mesh`` without the volume of the others.

        For the settings see ``crater.subtract``.
        """
        return self._boolean("subtract", mesh, others, allow_open, sheets, list(reject), crease_angle, keep)  # type: ignore[no-any-return]

    @overload
    def union(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> BooleanResult: ...
    @overload
    def union(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def union(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> BooleanResult | GpuMesh:
        """The volume of all meshes together.

        For the settings see ``crater.union``.
        """
        return self._boolean("union", mesh, others, allow_open, sheets, list(reject), crease_angle, keep)  # type: ignore[no-any-return]

    @overload
    def intersect(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> BooleanResult: ...
    @overload
    def intersect(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def intersect(
        self,
        mesh: Operand,
        others: Operands,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> BooleanResult | GpuMesh:
        """The volume that all meshes share.

        For the settings see ``crater.intersect``.
        """
        return self._boolean("intersect", mesh, others, allow_open, sheets, list(reject), crease_angle, keep)  # type: ignore[no-any-return]

    @overload
    def repair(
        self,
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
        keep: Literal[False] = False,
    ) -> RepairResult[Mesh]: ...
    @overload
    def repair(
        self,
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
        keep: Literal[True],
    ) -> RepairResult[GpuMesh]: ...
    def repair(
        self,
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
        keep: bool = False,
    ) -> RepairResult[Mesh] | RepairResult[GpuMesh]:
        """Joins loose triangles, removes duplicates, fills holes and turns every face outwards.

        The GPU looks for the faults, and the CPU does the rest. With ``keep``, the finished mesh is
        copied to the GPU, and its ``uploaded`` is true.

        For the settings see ``crater.repair``.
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
        found, closed, (filled, removed, flipped), sources, vertices = self._repair(
            mesh, holes, stitch, options, list(reject), crease_angle, keep
        )
        return RepairResult(found, closed, filled, removed, flipped, sources, vertices)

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
        result = self._simplify(mesh, aim, is_count, options, list(reject), crease_angle, keep)
        return simplified(mesh, result, aim, is_count)  # type: ignore[no-any-return]

    @overload
    def smooth(
        self,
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
        keep: Literal[False] = False,
    ) -> Mesh: ...
    @overload
    def smooth(
        self,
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
        keep: Literal[True],
    ) -> GpuMesh: ...
    def smooth(
        self,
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
        keep: bool = False,
    ) -> Mesh | GpuMesh:
        """Takes noise and steps out of the surface.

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
        return self._smooth(mesh, rounds(iterations), keep_volume, options, list(reject), crease_angle, keep)  # type: ignore[no-any-return]

    @overload
    def inspect(self, mesh: Mesh, *, keep: Literal[False] = False) -> MeshReport: ...
    @overload
    def inspect(self, mesh: Mesh, *, keep: Literal[True]) -> GpuArray: ...
    def inspect(self, mesh: Mesh, *, keep: bool = False) -> MeshReport | GpuArray:
        """Whether the mesh is closed, its faults, size, area and volume.

        With ``keep``, only area and volume stay on the GPU, each as two numbers to add up:
        together they have more digits than one number of the GPU.
        """
        return self._inspect_kept(mesh) if keep else report(self._inspect(mesh))

    def preview(
        self,
        operation: Operation,
        first: Operand,
        second: Mesh,
        *,
        allow_open: bool = False,
        sheets: Literal["first", "others"] | None = None,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
    ) -> Preview:
        """A Boolean that runs again whenever the second mesh moves.

        Both meshes stay prepared, so ``move`` uploads neither of them again.
        """
        return self._preview(operation, first, second, allow_open, sheets, list(reject), crease_angle)
