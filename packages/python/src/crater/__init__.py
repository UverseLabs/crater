"""Crater: fast mesh operations on the CPU and the GPU.

The functions here work in ordinary memory. ``crater.Gpu`` has the same ones
for the GPU.
"""

from ._crater import (
    BooleanResult,
    CraterError,
    GpuArray,
    GpuLostError,
    GpuMemoryError,
    GpuMesh,
    GpuUnavailableError,
    Mesh,
    OpenMeshError,
    Preview,
    __version__,
)
from ._functions import (
    clear_cache,
    inspect,
    intersect,
    read_mesh,
    repair,
    simplify,
    smooth,
    subtract,
    union,
    write_mesh,
)
from ._gpu import Gpu
from ._types import MeshReport, RepairResult, Size

__all__ = [
    "BooleanResult",
    "CraterError",
    "Gpu",
    "GpuArray",
    "GpuLostError",
    "GpuMemoryError",
    "GpuMesh",
    "GpuUnavailableError",
    "Mesh",
    "MeshReport",
    "OpenMeshError",
    "Preview",
    "RepairResult",
    "Size",
    "__version__",
    "clear_cache",
    "inspect",
    "intersect",
    "read_mesh",
    "repair",
    "simplify",
    "smooth",
    "subtract",
    "union",
    "write_mesh",
]


def _mesh_of(positions, indices, normals, uvs, colors, tangents, materials):  # type: ignore[no-untyped-def]
    """Undoes ``pickle``."""
    return Mesh(
        positions, indices, normals=normals, uvs=uvs, colors=colors, tangents=tangents, materials=materials
    )
