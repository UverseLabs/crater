"""From the functions to the engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar, final

from . import _crater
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
    return built(finish, _crater.run(name, list(meshes), args, options, list(reject), crease_angle))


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
        found = self._operate(name, list(meshes), args, options, list(reject), crease_angle, keep)
        if isinstance(found, _crater.Kept):
            return found.arrays()[0][1] if found.single else GpuResult(found, finish)
        return built(finish, found)
