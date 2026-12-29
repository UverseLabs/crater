"""What the engine knows about its results beyond the results themselves."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar, final

import numpy as np

from . import _crater

if TYPE_CHECKING:
    from ._types import Floats, Ints, Uints

T = TypeVar("T")


@final
class Report:
    """One report of the engine, with its fields as attributes.

    A list of many things is one report with an array for each field. ``Rows``
    stands for lists of different lengths: row ``i`` is
    ``values[offsets[i]:offsets[i + 1]]``. ``Known`` stands for a list with
    gaps: ``known`` says where there is something, and ``values`` has only that.
    In whole numbers -1 means that there is nothing, and in others NaN.
    """

    __slots__ = ("_fields", "_type")

    def __init__(self, type: str, fields: dict[str, Any]) -> None:
        self._type, self._fields = type, fields

    @property
    def type(self) -> str:
        """The name that the Rust library has for it, such as ``MeshSimplifyReport``."""
        return self._type

    def as_dict(self) -> dict[str, Any]:
        """The fields by name, with plain dictionaries for the reports inside."""

        def plain(value: Any) -> Any:
            if isinstance(value, Report):
                return value.as_dict()
            return [plain(one) for one in value] if isinstance(value, list) else value

        return {name: plain(value) for name, value in self._fields.items()}

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in self._fields:
            return self._fields[name]
        raise AttributeError(f"{self._type if '_type' not in name else 'Report'} has no {name}")

    def __dir__(self) -> list[str]:
        return ["as_dict", "type", *self._fields]

    def __repr__(self) -> str:
        def short(value: Any) -> str:
            if isinstance(value, np.ndarray):
                return f"<{' x '.join(map(str, value.shape))} {value.dtype}>"
            if isinstance(value, Report):
                return f"<{value.type}>"
            return f"<list of {len(value)}>" if isinstance(value, list) else repr(value)

        return f"{self._type}({', '.join(f'{name}={short(value)}' for name, value in self._fields.items())})"


@dataclass(frozen=True, eq=False)
class VertexSources:
    """Where each vertex of a result was on the surface of what you passed."""

    vertices: Ints
    """Your vertex, or -1 for a new one."""
    triangles: Ints
    """Your triangle that it lies on, or -1."""
    weights: Floats
    """How much each corner of that triangle counts, (n, 3)."""
    meshes: Uints | None
    """The number of the mesh that these belong to, where several went in."""


@dataclass(frozen=True, eq=False)
class Source:
    """Where the parts of one mesh in a result come from."""

    triangles: Ints
    """Your triangle for each one of the result, or -1 for a new one."""
    meshes: Uints | None
    """The number of the mesh that it belongs to, where several went in."""
    vertices: VertexSources | None
    """``None`` where the operation gives the vertices new places."""


@dataclass(frozen=True, eq=False)
class Numbers:
    """What the numbers in a report mean for one of your meshes.

    The engine often works on a copy without doubled vertices and without
    triangles that have no area, and its reports count in that copy.
    """

    triangles: Uints | None
    """Your triangle for each one in the report. ``None`` when they are the same."""
    vertices: Uints | None
    """The same for vertices. 4294967295 stands for one that you do not have."""
    triangle_meshes: Uints | None
    """The number of your mesh for each triangle, after an earlier step with several."""
    vertex_meshes: Uints | None


@dataclass(frozen=True, eq=False)
class Details:
    """What the engine told during one operation."""

    operation: str
    """The name of the function. ``slice_layers`` is a ``slice`` here, and both Minkowski functions
    are ``minkowski``."""
    sources: list[Source | None] = field(default_factory=list)
    """One for each mesh in the result, in its order. ``None`` for an empty part.
    The list is empty where nothing in the result comes from a triangle of yours."""
    reports: list[Report] = field(default_factory=list)
    """In the order of the work."""
    inputs: list[list[Numbers]] = field(default_factory=list)
    """For each report what its numbers mean, one entry for each mesh that it is about."""
    outputs: list[Uints | None] = field(default_factory=list)
    """For each report the vertex in it for each one of the result. ``None`` when they are the same."""

    @property
    def source(self) -> Source:
        """The only one of ``sources``."""
        if len(self.sources) == 1 and self.sources[0] is not None:
            return self.sources[0]
        raise ValueError(f"{self.operation} has {len(self.sources)} sources, so look into the list")

    def report(self, type: str) -> Report:
        """The first report with this type."""
        for report in self.reports:
            if report.type == type:
                return report
        known = ", ".join(report.type for report in self.reports) or "none"
        raise ValueError(f"{self.operation} has no {type}. Its reports: {known}")


_calls: ContextVar[list[Details] | None] = ContextVar("crater_details", default=None)


@contextmanager
def details() -> Iterator[list[Details]]:
    """Collects what the engine knows about the operations inside, for this thread.

    That is where each triangle and vertex of a result comes from, and every
    report that the Rust library returns::

        with crater.details() as calls:
            small = crater.simplify(mesh, 0.5)
        calls[0].source.triangles  # for each triangle one of mesh
        calls[0].report("MeshSimplifyReport").achieved_triangle_count

    The operations return the same as ever, but they take longer. On the GPU a
    report can differ from the one on the CPU, and a few operations have none
    there. With ``keep=True`` the result goes through ordinary memory once. A
    ``GpuMesh`` cannot go in here: copy it first with ``.numpy()``. A
    ``Preview`` tells nothing.
    """
    calls: list[Details] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def active() -> bool:
    """Whether somebody wants to know."""
    return _calls.get() is not None


def call(operation: str, function: Callable[..., T], *args: Any) -> T:
    """Calls the engine, and notes what it tells if somebody wants to know."""
    calls = _calls.get()
    if calls is None:
        return function(*args)
    _crater._listen()
    try:
        result = function(*args)
    except BaseException:
        _crater._heard()
        raise
    notes, sources = _crater._heard()
    calls.append(
        Details(
            operation,
            [
                None if own is None else Source(own[0], own[1], own[2] and VertexSources(*own[2]))
                for own in sources
            ],
            [report for report, _, _ in notes],
            [[Numbers(*numbers) for numbers in inputs] for _, inputs, _ in notes],
            [vertices for _, _, vertices in notes],
        )
    )
    return result
