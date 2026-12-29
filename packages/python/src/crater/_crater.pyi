import os
from typing import Any, TypeAlias, final

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from ._types import Operand, Operands, Size

__version__: str

class CraterError(Exception):
    """An operation did not work."""

class OpenMeshError(CraterError):
    """The mesh has to be closed, but it has holes."""

class GpuUnavailableError(CraterError):
    """There is no GPU that Crater can use."""

class GpuMemoryError(CraterError):
    """It did not fit into the memory of the GPU."""

class GpuLostError(CraterError):
    """The GPU stopped. Make a new ``Gpu``."""

_Floats: TypeAlias = npt.NDArray[np.float32]
_Words: TypeAlias = npt.NDArray[np.uint32]
_Indices: TypeAlias = npt.NDArray[np.uint32] | npt.NDArray[np.int32]
_Repaired: TypeAlias = tuple[Any, bool, tuple[int, int, int], npt.NDArray[np.int32], npt.NDArray[np.int32]]

class Mesh:
    """A triangle mesh. It never changes, so Crater can keep what it prepared for
    it, and several threads can use it at the same time."""

    def __new__(
        cls,
        positions: npt.ArrayLike,
        indices: npt.ArrayLike,
        *,
        normals: npt.ArrayLike | None = None,
        uvs: npt.ArrayLike | None = None,
        colors: npt.ArrayLike | None = None,
        tangents: npt.ArrayLike | None = None,
        materials: npt.ArrayLike | None = None,
    ) -> Self: ...
    @property
    def positions(self) -> _Floats:
        """(n, 3). All arrays are read-only and share the memory of the mesh."""
    @property
    def indices(self) -> _Words:
        """The three corners of every triangle, (m, 3)."""
    @property
    def normals(self) -> _Floats | None:
        """(n, 3)"""
    @property
    def uvs(self) -> _Floats | None:
        """(n, 2)"""
    @property
    def colors(self) -> _Floats | None:
        """(n, 4)"""
    @property
    def tangents(self) -> _Floats | None:
        """(n, 4), with the side of the bitangent as the last number."""
    @property
    def materials(self) -> _Words | None:
        """A number for every triangle, (m,)."""
    @property
    def vertex_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...
    def transformed(self, matrix: npt.ArrayLike) -> Mesh:
        """A moved copy. ``matrix`` is (4, 4), with the movement in the last column."""

@final
class BooleanResult(Mesh):
    """A mesh from several others."""

    @property
    def operands(self) -> _Words:
        """The mesh that each triangle comes from: 0 is the first one."""

class _Kept:
    @property
    def closed(self) -> bool: ...
    def close(self) -> None:
        """Frees the memory. Deleting the object does the same."""
    def __enter__(self) -> Self: ...
    def __exit__(self, *_: object) -> None: ...

class _Readable(_Kept):
    @property
    def size(self) -> Size:
        """Vertices and triangles. After a Boolean some vertices are not used."""
    def read_into(
        self,
        *,
        positions: _Floats | None = None,
        indices: _Indices | None = None,
        normals: _Floats | None = None,
        uvs: _Floats | None = None,
        colors: _Floats | None = None,
        tangents: _Floats | None = None,
        materials: _Indices | None = None,
    ) -> Size:
        """Writes only the arrays that you pass, into them, and returns how much.

        They have to be packed and large enough. What lies behind the result stays as it was.
        """

@final
class GpuMesh(_Readable):
    """A mesh in the memory of the GPU.

    In that of a Boolean, both sides of the cut have their own vertices, at the same places."""

    @property
    def vertex_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...
    @property
    def uploaded(self) -> bool:
        """The CPU finished this mesh, and it was copied to the GPU."""
    def numpy(self) -> Mesh:
        """Copies the mesh into ordinary memory."""

@final
class GpuArray(_Kept):
    """Numbers in the memory of the GPU."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def uploaded(self) -> bool:
        """The CPU finished these numbers, and they were copied to the GPU."""
    def numpy(self) -> npt.NDArray[Any]:
        """Copies them into ordinary memory."""

@final
class Kept:
    @property
    def single(self) -> bool: ...
    @property
    def uploaded(self) -> bool: ...
    @property
    def closed(self) -> bool: ...
    def arrays(self) -> list[tuple[str, GpuArray]]: ...
    def numpy(self) -> Any: ...
    def close(self) -> None: ...

@final
class Preview(_Readable):
    """A Boolean of two meshes that runs again whenever the second one moves."""

    def move(self, matrix: npt.ArrayLike | None = None) -> None:
        """Puts the second mesh into this place, and cuts."""
    def numpy(self) -> BooleanResult:
        """The result as a mesh of its own, without unused vertices."""
    def keep(self) -> GpuMesh:
        """The result in the memory of the GPU. Later moves don't change it."""

class Gpu:
    def __new__(cls) -> Self: ...
    @property
    def closed(self) -> bool: ...
    def close(self) -> None:
        """Ends the connection and frees everything on the GPU."""
    def release(self, mesh: Mesh) -> None:
        """Frees what the GPU holds for a mesh. It goes with the mesh anyway."""
    def _info(self) -> list[str]: ...
    def _boolean(
        self,
        operation: str,
        mesh: Operand,
        others: Operands,
        allow_open: bool,
        sheets: str | None,
        reject: list[str],
        crease_angle: float,
        keep: bool,
    ) -> Any: ...
    def _repair(
        self,
        mesh: Mesh,
        holes: str,
        stitch: float | None,
        options: dict[str, Any],
        reject: list[str],
        crease_angle: float,
        keep: bool,
    ) -> _Repaired: ...
    def _operate(
        self,
        name: str,
        meshes: list[Any],
        args: dict[str, Any],
        options: dict[str, Any],
        reject: list[str],
        crease_angle: float,
        keep: bool,
    ) -> Any: ...
    def _chain(
        self,
        mesh: Operand,
        steps: list[tuple[str, Any, bool]],
        allow_open: bool,
        reject: list[str],
        crease_angle: float,
        keep: bool,
    ) -> Any: ...
    def _together(self, name: str, calls: list[tuple[Any, ...]], keep: bool) -> list[Any] | None: ...
    def _move_vertices(self, mesh: Mesh | GpuMesh, positions: dict[str, Any]) -> Mesh | GpuMesh: ...
    def _preview(
        self,
        operation: str,
        first: Operand,
        second: Mesh,
        allow_open: bool,
        sheets: str | None,
        reject: list[str],
        crease_angle: float,
    ) -> Preview: ...
    def _buffers(self) -> int: ...
    def _allocate(self, bytes: int) -> None: ...
    def _lose(self) -> None: ...

def boolean(
    operation: str,
    mesh: Operand,
    others: Operands,
    allow_open: bool,
    sheets: str | None,
    reject: list[str],
    crease_angle: float,
) -> BooleanResult: ...
def repair(
    mesh: Mesh,
    holes: str,
    stitch: float | None,
    options: dict[str, Any],
    reject: list[str],
    crease_angle: float,
) -> _Repaired: ...
def chain(
    mesh: Operand,
    steps: list[tuple[str, Any, bool]],
    allow_open: bool,
    options: dict[str, Any],
    reject: list[str],
    crease_angle: float,
) -> BooleanResult: ...
def run(
    name: str,
    meshes: list[Any],
    args: dict[str, Any],
    options: dict[str, Any],
    reject: list[str],
    crease_angle: float,
) -> Any: ...
def read(path: str | os.PathLike[str] | None, bytes: bytes | None, options: dict[str, Any]) -> Mesh: ...
def write(mesh: Mesh, path: str | os.PathLike[str] | None, format: str) -> bytes | None: ...
def clear_cache() -> None: ...
def _listen() -> None: ...
def _heard() -> tuple[list[Any], list[Any]]: ...
