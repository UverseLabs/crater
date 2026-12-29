"""What the CPU and the GPU check in the same way."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from ._crater import GpuMesh, Mesh
from ._types import Doubles, Field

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


def refuse(options: dict[str, Any], names: str, reason: str) -> None:
    """Says so when a setting would have no effect, instead of ignoring it."""
    for name in names.split():
        if options.get(name) is not None:
            raise ValueError(f"{name} {reason}")


def needs(options: dict[str, Any], names: str, there: bool, other: str) -> None:
    if not there:
        refuse(options, names, f"needs {other}")


def one_of(name: str, value: Any, known: Sequence[str]) -> None:
    if value not in known:
        raise ValueError(f"{name} must be one of {', '.join(known)}, not {value!r}")


SCALED = "max_scale min_correlation min_scale min_scale_step scale_limit"
PLANES = "damping max_move_step max_turn_step normals rank"


def aligned(method: str, options: dict[str, Any]) -> None:
    others = {"planes": SCALED, "points": f"{SCALED} {PLANES} limits", "scaled": PLANES}
    one_of("method", method, list(others))
    refuse(options, others[method], f"is not a setting of the method {method!r}")


def cloud_aligned(method: str, options: dict[str, Any]) -> None:
    others = {
        "boxes": "allow_mirrored degenerate max_distance min_move min_points min_turn neighbors robust "
        "robust_size softness start stop_below",
        "both": "start",
        "soft": "max_scale min_scale scale",
    }
    one_of("method", method, list(others))
    refuse(options, others[method], f"is not a setting of the method {method!r}")
    needs(options, "max_scale min_scale", bool(options["scale"]), "scale=True")


def chained(steps: Sequence[Any]) -> list[tuple[str, Any, bool]]:
    """Each step with its third part."""
    found = []
    for step in steps:
        if not isinstance(step, tuple) or not 2 <= len(step) <= 3:
            raise TypeError("every step must be an operation and a mesh, as in ('subtract', tool)")
        found.append((step[0], step[1], bool(step[2]) if len(step) > 2 else False))
    return found


def rows(values: npt.ArrayLike, name: str, columns: int) -> Doubles:
    """Checks the shape (n, columns), and returns the numbers in a row."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an array of numbers") from None
    if array.ndim < 2 or array.shape[-1] != columns:
        raise ValueError(f"{name} must have the shape (n, {columns}), not {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} has a number that is not finite")
    return array.ravel()


def spot(place: npt.ArrayLike, name: str) -> Doubles:
    """Three numbers."""
    try:
        array = np.asarray(place, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be three numbers") from None
    if array.shape != (3,):
        raise ValueError(f"{name} must be three numbers, not an array of shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} has a number that is not finite")
    return array


def caps_of(caps: bool | str) -> str:
    if isinstance(caps, (bool, np.bool_)):
        return "both" if caps else "none"
    if caps not in ("start", "end"):
        raise ValueError(f"caps must be True, False, 'start' or 'end', not {caps!r}")
    return caps


def sign_rule(signed: bool | str) -> str:
    if isinstance(signed, (bool, np.bool_)):
        return "parity" if signed else "none"
    if signed not in ("winding", "sheet"):
        raise ValueError(f"signed must be True, False, 'winding' or 'sheet', not {signed!r}")
    return signed


def grid(size: int | Sequence[int]) -> Sequence[int]:
    all = [size] * 3 if isinstance(size, (int, np.integer)) else list(size)
    if len(all) != 3:
        raise ValueError(f"size must be one number or three, not {len(all)}")
    return all


def grid_values(field: Field) -> tuple[Doubles, tuple[int, ...]]:
    """The numbers with x fastest, as the engine counts."""
    if not isinstance(field, Field):
        raise TypeError(f"field must be a crater.Field, not {type(field).__name__}")
    values = np.asarray(field.values, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"the values of a field must have the shape (x, y, z), not {values.shape}")
    return values.ravel(order="F"), values.shape


def outline_rings(outline: npt.ArrayLike, holes: Sequence[npt.ArrayLike]) -> tuple[Doubles, list[int]]:
    """All corners in a row, and how many each ring has."""
    rings = [rows(outline, "outline", 2)]
    rings += [rows(hole, f"hole {i + 1}", 2) for i, hole in enumerate(holes)]
    return np.concatenate(rings).reshape(-1, 2), [len(ring) // 2 for ring in rings]
