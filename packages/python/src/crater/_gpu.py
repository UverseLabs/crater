"""The operations on the GPU."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import numpy.typing as npt

from . import _details
from ._arguments import chained, mending
from ._crater import BooleanResult, GpuArray, GpuMesh, Mesh, Preview
from ._gpu_methods import Methods
from ._run import together
from ._types import (
    BooleanStep,
    Defect,
    Operand,
    Operands,
    Operation,
    RepairResult,
    same,
)

T = TypeVar("T")


class Gpu(Methods):
    """A connection to the GPU, with the functions of the module.

    Raises ``GpuUnavailableError`` when there is no GPU that Crater can use. The functions of
    the module work without one. Results come back as NumPy arrays. With ``keep=True`` they
    stay on the GPU until you call ``.numpy()``.

    What the GPU holds for a mesh stays there for the next call, and goes with the mesh.
    Several threads can use one ``Gpu``; for many small meshes there is ``many``.
    """

    @property
    def name(self) -> str:
        """The name of the GPU."""
        return self._info()[0]

    @property
    def backend(self) -> str:
        """``metal``, ``vulkan`` or ``dx12``."""
        return self._info()[1]

    @property
    def kind(self) -> str:
        """``discrete``, ``integrated``, ``virtual``, ``software`` or ``other``.

        ``software`` means that the processor plays the GPU, which is slow.
        """
        return self._info()[2]

    @property
    def driver(self) -> str:
        """The driver and its version, for a bug report. Empty where the system does not tell."""
        return self._info()[3]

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
        found: BooleanResult | GpuMesh = _details.call(
            "subtract",
            self._boolean,
            "subtract",
            mesh,
            others,
            allow_open,
            sheets,
            list(reject),
            crease_angle,
            keep,
        )
        return found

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
        found: BooleanResult | GpuMesh = _details.call(
            "union",
            self._boolean,
            "union",
            mesh,
            others,
            allow_open,
            sheets,
            list(reject),
            crease_angle,
            keep,
        )
        return found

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
        found: BooleanResult | GpuMesh = _details.call(
            "intersect",
            self._boolean,
            "intersect",
            mesh,
            others,
            allow_open,
            sheets,
            list(reject),
            crease_angle,
            keep,
        )
        return found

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
        found, closed, (filled, removed, flipped), sources, vertices = _details.call(
            "repair", self._repair, mesh, holes, stitch, options, list(reject), crease_angle, keep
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
        found: BooleanResult | GpuMesh = _details.call(
            "boolean_chain", self._chain, mesh, chained(steps), allow_open, list(reject), crease_angle, keep
        )
        return found

    @overload
    def move_vertices(self, mesh: Mesh | GpuMesh, positions: GpuMesh | GpuArray) -> GpuMesh: ...
    @overload
    def move_vertices(self, mesh: GpuMesh, positions: npt.ArrayLike) -> GpuMesh: ...
    @overload
    def move_vertices(self, mesh: Mesh, positions: npt.ArrayLike) -> Mesh: ...
    def move_vertices(
        self, mesh: Mesh | GpuMesh, positions: npt.ArrayLike | GpuMesh | GpuArray
    ) -> Mesh | GpuMesh:
        """A copy with other positions, for animated meshes.

        What the GPU holds for rays and nearest points moves over to the copy, so they go on
        without preparing it again. Pass the copy the next time: the old mesh is prepared anew
        when you use it again.

        The positions can be a ``GpuMesh`` with the same vertices, such as a kept result of
        ``smooth``, or a ``GpuArray``. They then never leave the GPU, and the copy is a
        ``GpuMesh`` that ``raycast`` and ``closest_points`` take.
        """
        return _details.call("move_vertices", self._move_vertices, mesh, {"positions": positions})

    def many(
        self, operation: Callable[..., T], meshes: Iterable[Any], *, workers: int = 8, **settings: Any
    ) -> list[T]:
        """One operation on many meshes, which share the GPU, with the results in the same order::

            normals = gpu.many(gpu.vertex_normals, meshes)
            smooth = gpu.many(gpu.smooth, meshes, iterations=10, keep=True)
            hits = gpu.many(gpu.raycast, [(mesh, origins, directions) for mesh in meshes])

        ``operation`` is any method of this ``Gpu``. A tuple has all arguments of one call. The
        ``settings`` go to every call, and the first error ends everything.

        Some operations wait for the GPU together, such as ``smooth``, ``segment`` and ``raycast``.
        For the others ``workers`` calls run at the same time. Inside ``crater.details()`` the
        calls run one after the other.
        """
        if getattr(operation, "__self__", None) is not self:
            raise ValueError("operation must be a method of this Gpu, such as gpu.smooth")
        if workers < 1:
            raise ValueError("workers must be at least 1")
        calls = [item if isinstance(item, tuple) else (item,) for item in meshes]
        if workers == 1 or len(calls) < 2 or _details.active():
            return [operation(*call, **settings) for call in calls]
        at_once = together(self, operation, calls, settings)
        if at_once is not None:
            return at_once
        pool = ThreadPoolExecutor(min(workers, len(calls)), thread_name_prefix="crater")
        try:
            return [job.result() for job in [pool.submit(operation, *call, **settings) for call in calls]]
        finally:
            pool.shutdown(cancel_futures=True)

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
