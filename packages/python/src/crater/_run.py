"""From the functions to the engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar, final

from . import _crater, _details
from ._crater import GpuArray
from ._types import Defect

T = TypeVar("T")


def built(finish: Callable[..., T], found: Any) -> T:
    """The engine returns a mesh, an array, a list, or a dictionary of these."""
    return finish(**found) if isinstance(found, dict) else finish(found)


def run(
    name: str,
    meshes: Sequence[Any],
    args: dict[str, Any],
    options: dict[str, Any],
    finish: Callable[..., T],
    reject: Sequence[Defect] = (),
    crease_angle: float = 30.0,
) -> T:
    found = _details.call(name, _crater.run, name, list(meshes), args, options, list(reject), crease_angle)
    return built(finish, found)


@final
class GpuResult(Generic[T]):
    """A result with one or more arrays in the memory of the GPU."""

    __slots__ = ("_finish", "_kept")

    def __init__(self, kept: _crater.Kept, finish: Callable[..., T]) -> None:
        self._kept, self._finish = kept, finish

    @property
    def arrays(self) -> dict[str, GpuArray]:
        """The arrays by name, in the form that the GPU has them."""
        return dict(self._kept.arrays())

    @property
    def uploaded(self) -> bool:
        """The CPU finished this result, and it was copied to the GPU."""
        return self._kept.uploaded

    @property
    def closed(self) -> bool:
        return self._kept.closed

    def numpy(self) -> T:
        """Copies the result into ordinary memory, in the form that the function of the CPU returns."""
        return built(self._finish, self._kept.numpy())

    def close(self) -> None:
        """Frees the memory. Deleting the object and its arrays does the same."""
        self._kept.close()

    def __enter__(self) -> GpuResult[T]:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        if self.closed:
            return "<crater.GpuResult, closed>"
        return f"<crater.GpuResult with {', '.join(self.arrays)}>"


class Runner(_crater.Gpu):
    def _run(
        self,
        name: str,
        meshes: Sequence[Any],
        args: dict[str, Any],
        options: dict[str, Any],
        finish: Callable[..., Any],
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        *,
        keep: bool,
    ) -> Any:
        found = _details.call(
            name, self._operate, name, list(meshes), args, options, list(reject), crease_angle, keep
        )
        return wrapped(finish, found)


def wrapped(finish: Callable[..., Any], found: Any) -> Any:
    if isinstance(found, _crater.Kept):
        return found.arrays()[0][1] if found.single else GpuResult(found, finish)
    return built(finish, found)


class Recorder:
    """Stands in for a ``Gpu`` to see what a method asks of the engine."""

    def __init__(self) -> None:
        self.name = ""
        self.keep = False
        self.calls: list[tuple[Any, ...]] = []
        self.finish: list[Callable[..., Any]] = []

    def _run(
        self,
        name: str,
        meshes: Sequence[Any],
        args: dict[str, Any],
        options: dict[str, Any],
        finish: Callable[..., Any],
        reject: Sequence[Defect] = (),
        crease_angle: float = 30.0,
        *,
        keep: bool,
    ) -> None:
        self.name, self.keep = name, keep
        self.calls.append((meshes[0], args, options, list(reject), crease_angle))
        self.finish.append(finish)


# These ask the engine once, and have nothing more to do with its answer. The engine has work for the
# GPU before it waits for the first result.
TOGETHER = frozenset(
    "smooth vertex_normals face_normals components curvature segment sharp_edges geodesic_distances "
    "sample_surface signed_distances raycast closest_points contains".split()
)


def together(
    gpu: _crater.Gpu, operation: Any, calls: list[tuple[Any, ...]], settings: dict[str, Any]
) -> list[Any] | None:
    """The results of many calls that wait for the GPU only once, or ``None`` where that does not work."""
    if operation.__name__ not in TOGETHER:
        return None
    asked = Recorder()
    for call in calls:
        operation.__func__(asked, *call, **settings)
    found = gpu._together(asked.name, asked.calls, asked.keep)
    if found is None:
        return None
    return [wrapped(finish, one) for finish, one in zip(asked.finish, found, strict=True)]
