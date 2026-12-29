"""The operations on the GPU."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, overload

import numpy.typing as npt

from ._arguments import chained, mending
from ._crater import BooleanResult, GpuArray, GpuMesh, Mesh, Preview
from ._gpu_methods import Methods
from ._types import (
    BooleanStep,
    Defect,
    Operand,
    Operands,
    Operation,
    RepairResult,
    same,
)


class Gpu(Methods):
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

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> object:
            import crater

            if name in crater.__all__ and callable(getattr(crater, name)) and name.islower():
                raise AttributeError(f"{name} exists on the CPU only: use crater.{name}")
            raise AttributeError(f"'Gpu' object has no attribute {name!r}")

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
    def boolean_chain(
        self,
        mesh: Operand,
        steps: Sequence[BooleanStep | tuple[Operation, Operand]],
        *,
        allow_open: bool = False,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[False] = False,
    ) -> BooleanResult: ...
    @overload
    def boolean_chain(
        self,
        mesh: Operand,
        steps: Sequence[BooleanStep | tuple[Operation, Operand]],
        *,
        allow_open: bool = False,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: Literal[True],
    ) -> GpuMesh: ...
    def boolean_chain(
        self,
        mesh: Operand,
        steps: Sequence[BooleanStep | tuple[Operation, Operand]],
        *,
        allow_open: bool = False,
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        keep: bool = False,
    ) -> BooleanResult | GpuMesh:
        """Several Booleans in a row: the first mesh, and what to do with each of the next ones.

        One cut comes after the other, so ``tolerance`` and the settings like it exist on the CPU
        only. For the rest see ``crater.boolean_chain``.
        """
        return self._chain(mesh, chained(steps), allow_open, list(reject), crease_angle, keep)  # type: ignore[no-any-return]

    def move_vertices(self, mesh: Mesh, positions: npt.ArrayLike) -> Mesh:
        """A copy with other positions, for animated meshes.

        What the GPU holds for rays and nearest points moves over to the copy, so they go on
        without preparing it again. The old mesh is prepared anew when you use it again.
        """
        return self._move_vertices(mesh, {"positions": positions})

    @overload
    def to_ply(self, mesh: Mesh, *, keep: Literal[False] = False) -> bytes: ...
    @overload
    def to_ply(self, mesh: Mesh, *, keep: Literal[True]) -> GpuArray: ...
    def to_ply(self, mesh: Mesh, *, keep: bool = False) -> bytes | GpuArray:
        """The bytes of a binary PLY file. ``crater.write_mesh`` has the other formats.

        The CPU writes a mesh with more than positions, and with ``keep`` its ``uploaded`` is true.
        """
        found = self._run("ply", [mesh], {}, {}, same, keep=keep)
        return found if keep else found.tobytes()  # type: ignore[no-any-return]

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
