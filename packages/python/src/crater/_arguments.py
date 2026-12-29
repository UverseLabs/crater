"""What the CPU and the GPU check in the same way."""

from __future__ import annotations

import warnings
from typing import Any, TypeVar

from ._crater import GpuMesh, Mesh

Result = TypeVar("Result", Mesh, GpuMesh)


def target(ratio: float | None, triangles: int | None) -> tuple[float, bool]:
    """How far to simplify, and whether that is a number of triangles."""
    if (ratio is None) == (triangles is None):
        raise TypeError("simplify needs either ratio or triangles")
    if triangles is not None:
        if triangles < 1:
            raise ValueError("triangles must be 1 or more")
        return float(triangles), True
    assert ratio is not None
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be above 0 and up to 1")
    return float(ratio), False


def simplified(mesh: Mesh, result: Result, aim: float, is_count: bool) -> Result:
    """Says so when nothing could be simplified, instead of returning the same mesh in silence."""
    count = mesh.triangle_count
    wanted = aim if is_count else count * aim
    # A closed surface loses two triangles at a time.
    if result.triangle_count == count and wanted <= count - 2:
        warnings.warn(
            f"simplify left all {count} triangles. Every way to remove some makes the surface cut through "
            "itself, or a setting forbids it",
            stacklevel=3,
        )
    return result


def mending(holes: str, stitch: float | None, options: dict[str, Any]) -> None:
    if holes not in ("all", "flat", "none"):
        raise ValueError("holes must be one of all, flat, none")
    if holes != "flat":
        for name in ("hole_material", "max_hole_edges", "strict"):
            if options[name] is not None:
                raise ValueError(f"{name} needs holes='flat'")
    if holes == "all" and options["duplicates"] == "keep":
        raise ValueError("duplicates='keep' needs holes='flat' or 'none'")
    if options["join"] is False and stitch is not None:
        raise ValueError("stitch joins edges, and join=False forbids it")
    if stitch is not None and not stitch >= 0:
        raise ValueError("stitch must be 0 or more")
    edges = options["max_hole_edges"]
    if edges is not None and edges < 3:
        raise ValueError("max_hole_edges must be 3 or more")


def rounds(iterations: int) -> int:
    if not 0 <= iterations < 2**32:
        raise ValueError("iterations must be 0 or more")
    return iterations
