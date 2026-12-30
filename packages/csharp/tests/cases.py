"""Writes what the Python package returns for every operation and setting, so that the tests of the C#
package can compare. Both packages use the same engine, but nothing else of them is the same.

It needs the Python package: `python packages/csharp/tests/cases.py cases.json.gz [--gpu]`.
"""

import base64
import dataclasses
import gzip
import inspect
import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "python/tests"))
import crater
import test_details
import test_every_setting as every
from cases import AT, CASES, CROSSED, SHEET, SMALL, A
from shapes import CHANNELS, box, dressed_torus, moved

ERRORS = crater.CraterError, ValueError, TypeError
B = box()
OPEN = SHEET
PINCHED = every.CORNERS
DRESSED = dressed_torus(12, 8)

# The operations that the Python tests look at elsewhere: other arguments, and the settings.
MORE = {
    "subtract": {
        "allow_open": ((OPEN, (SMALL, AT)), dict(allow_open=True)),
        "sheets": ((B, (every.FLAT, moved(0.1))), dict(sheets="others")),
    },
    "union": {
        "allow_open": ((OPEN, (SMALL, AT)), dict(allow_open=True)),
        "sheets": ((B, (every.FLAT, moved(0.1))), dict(sheets="others")),
    },
    "intersect": {
        "allow_open": ((OPEN, (SMALL, AT)), dict(allow_open=True)),
        "sheets": ((every.FLAT, B), dict(sheets="first")),
    },
    "repair": {
        "holes": (None, dict(holes="none")),
        "stitch": ((every.NEAR,), dict(stitch=0.001)),
        "join": ((every.TWINS,), dict(join=False)),
        "max_hole_edges": (None, dict(holes="flat", max_hole_edges=3)),
        "hole_material": ((crater.Mesh(B.positions, B.indices[2:], materials=np.arange(10)),), dict(holes="flat", hole_material="lowest")),
        "strict": ((OPEN,), dict(holes="flat", strict=True)),
        "duplicates": ((every.TWINS,), dict(holes="none", duplicates="keep")),
        "limits": (None, dict(limits=1e-9)),
    },
    "simplify": {
        "ratio": (None, dict(ratio=0.3)),
        "triangles": (None, dict(ratio=None, triangles=200)),
        "keep_borders": ((every.FLAT,), dict(ratio=0.2, keep_borders=False)),
        "keep_seams": ((DRESSED,), dict(ratio=0.2, keep_seams=False)),
        "max_error": (None, dict(ratio=0.1, max_error=1e-6)),
        "max_turn": (None, dict(ratio=0.1, max_turn=5)),
        "fast": (None, dict(fast=True)),
        "on_edges": (None, dict(on_edges=True)),
        "branching": ((PINCHED,), dict(branching="stop")),
        "conflicting": ((every.TWINS,), dict(conflicting="stop")),
        "min_area": (None, dict(ratio=0.2, min_area=0.02)),
        "blend": ((DRESSED,), dict(keep_seams=False, blend=False)),
        "keep_unused": ((every.TWINS,), dict(ratio=1, keep_unused=True)),
    },
    "smooth": {
        "iterations": (None, dict(iterations=3)),
        "keep_volume": (None, dict(keep_volume=False)),
        "strength": (None, dict(strength=0.2)),
        "borders": ((every.FLAT,), dict(borders="free")),
        "weights": ((every.ROUGH,), dict(weights="distance")),
        "branching": ((PINCHED,), dict(branching="free")),
        "conflicting": ((every.TWINS,), dict(conflicting="free")),
        "flat": ((every.TWINS,), dict(flat="free")),
        "max_bend": ((every.ROUGH,), dict(max_bend=1)),
        "stop_below": ((every.ROUGH,), dict(stop_below=1)),
    },
    "triangulate": {"holes": ((every.SQUARE, [[(1, 1), (2, 1), (2, 2)], [(3, 3), (3.5, 3), (3.5, 3.5)]]), {})},
}
ENDS = [f for f in ("cylinder", "cone", "tube", "extrude", "revolve")]
OBJ = b"v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nv 0 0 1\nvt 0 0 0.5\nvn 0 0 1\nf 1/1/1 2/1/1 4/1/1 3/1/1\nf 1 2 5\n"


def packed(value):
    if isinstance(value, crater.Mesh):
        own = {name: getattr(value, name) for name in (*CHANNELS, "indices", "materials")}
        return {"mesh": {name: packed(np.asarray(part)) for name, part in own.items() if part is not None}}
    if isinstance(value, crater.Report):
        return {"report": value.type, "fields": {name: packed(getattr(value, name)) for name in dir(value) if name not in ("as_dict", "type")}}
    if isinstance(value, np.ndarray) and value.dtype.kind == "U":
        return {"names": value.ravel().tolist()}
    if isinstance(value, np.ndarray):
        kinds = {"f4": "f4", "f8": "f8", "i4": "i4", "u4": "u4", "u1": "u1", "b1": "b1", "i8": "i8"}
        kind = kinds[value.dtype.str[1:]]
        return {"array": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode(), "type": kind, "shape": value.shape}
    if dataclasses.is_dataclass(value):
        return {"fields": {f.name: packed(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, (list, tuple)):
        return [packed(one) for one in value]
    if isinstance(value, dict):
        return {"fields": {name: packed(one) for name, one in value.items()}}
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return {"float": str(value)}
    return value


def plain(found):
    """Everything from the GPU in ordinary memory."""
    if isinstance(found, (crater.GpuMesh, crater.GpuArray, crater.GpuResult)):
        return found.numpy()
    if isinstance(found, list):
        return [plain(one) for one in found]
    if dataclasses.is_dataclass(found) and not isinstance(found, crater.Mesh):
        return dataclasses.replace(found, **{f.name: plain(getattr(found, f.name)) for f in dataclasses.fields(found)})
    return found


def run(function, args, options):
    try:
        found = plain(function(*args, **options))
        operands = getattr(found, "operands", None)
        return {"result": packed(found), "operands": None if operands is None else packed(np.asarray(operands))}
    except ERRORS as error:
        return {"error": type(error).__name__, "text": str(error)}


def every_case():
    for name, (args, options) in CASES.items():
        yield name, "", args, options
        for setting, (own, change) in MORE.get(name, {}).items():
            usual = {} if name == "simplify" and "triangles" in change else options
            yield name, setting, args if own is None else own, {**usual, **change}
        for setting, entry in every.SETTINGS.get(name, {}).items():
            change, own, usual, _, more = (*entry, *(None, {}, None, {})[len(entry) - 1 :])
            own = args if own is None else own
            yield name, setting, own, {**options, **more, **(usual or {}), **change}
        for setting, wrong in every.HIDDEN.get(name, {}).items():
            more = {"outer_shell": dict(fill="winding")}.get(name, {})
            good = {"skip": "none", "flat": "all", "allow_mirrored": True}.get(setting, 1e-9)
            yield name, setting, args, {**options, **more, setting: good}
            if isinstance(wrong, int):
                yield name, setting + " wrong", args, {**options, **more, setting: wrong}
        if name in ENDS:
            for ends in ("start", "end", False):
                yield name, f"caps {ends}", args, {**options, "caps": ends}
        if "reject" in inspect.signature(getattr(crater, name)).parameters:
            yield name, "reject", args, {**options, "reject": ["creases"], "crease_angle": 1e-4}
            yield name, "crease_angle", args, {**options, "reject": ["creases", "unused"], "crease_angle": 179}


class Recorder:
    """Finds out what a test calls."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **options: self.calls.append((name, args, options))


def told(where, name, args, options):
    """What the engine tells about an operation."""
    with crater.details() as calls:
        getattr(where, name)(*args, **options)
    return [
        {
            "operation": one.operation,
            "sources": packed(one.sources),
            "reports": [
                {"report": packed(report), "inputs": packed(inputs), "vertices": packed(vertices)}
                for report, inputs, vertices in zip(one.reports, one.inputs, one.outputs, strict=True)
            ],
        }
        for one in calls
    ]


def bound(name, args, options):
    """The arguments by name, as the settings of C# have them."""
    found = inspect.signature(getattr(crater, name)).bind(*args, **options).arguments
    if name == "level_set":
        field = found.pop("field")
        found = {"values": np.asarray(field.values, float).ravel(order="F"), "min": field.min, "max": field.max, "size": field.values.shape, **found}
    if name == "slice_layers" or name == "from_polygons":
        found["points"] = np.asarray(found["points"], float)
    return found


def main(target, on_gpu):
    gpu = crater.Gpu() if on_gpu else None
    cases = []
    for name, setting, args, options in every_case():
        case = {"name": name, "setting": setting, "arguments": packed(bound(name, args, options))}
        case["cpu"] = run(getattr(crater, name), args, options)
        if gpu and hasattr(crater.Gpu, name):
            case["gpu"] = run(getattr(gpu, name), args, options)
            case["kept"] = run(getattr(gpu, name), args, {**options, "keep": True})
        cases.append(case)
    details = []
    recorder = Recorder()
    own = [(name, *case) for name, case in CASES.items()]
    for name, run_it in test_details.MORE.items():
        if name not in ("ply", "obj", "odd obj", "odd ply"):
            run_it(recorder)
            own.append(recorder.calls.pop())
    for name, args, options in own:
        case = {"name": name, "arguments": packed(bound(name, args, options)), "cpu": told(crater, name, args, options)}
        if gpu and hasattr(crater.Gpu, name) and name != "move_vertices":
            try:
                case["gpu"] = told(gpu, name, args, options)
            except ERRORS as error:
                assert "CPU only" in str(error), error
        details.append(case)
    files = []
    with tempfile.TemporaryDirectory() as folder:
        for kind, ending in {"stl": "stl", "stl-ascii": "stl", "obj": "obj", "ply": "ply", "ply-ascii": "ply", "ply-big-endian": "ply", "crater": "crater"}.items():
            path = pathlib.Path(folder) / f"{kind}.{ending}"
            crater.write_mesh(DRESSED, path, format=kind)
            data = path.read_bytes()
            for options in ({}, {"weld": True}) if ending == "stl" else ({},):
                files.append({"format": kind, "bytes": base64.b64encode(data).decode(), "settings": packed(options), "cpu": run(crater.read_mesh, (data,), options)})
    for options in (dict(polygons="fan"), dict(polygons="stop"), dict(strict=True), dict(limits=1e-9), {}):
        files.append({"format": None, "bytes": base64.b64encode(OBJ).decode(), "settings": packed(options), "cpu": run(crater.read_mesh, (OBJ,), options)})
    trailing = base64.b64decode(files[0]["bytes"]) + b"more"
    for options in ({}, dict(ignore_trailing=True)):
        files.append({"format": None, "bytes": base64.b64encode(trailing).decode(), "settings": packed(options), "cpu": run(crater.read_mesh, (trailing,), options)})
    whole = {"cases": cases, "files": files, "details": details, "written": packed(DRESSED), "crossed": packed(CROSSED), "ball": packed(A)}
    with gzip.open(target, "wt", compresslevel=1) as file:
        json.dump(whole, file)
    print(len(cases), "cases,", len(files), "files,", len(details), "details")


if __name__ == "__main__":
    main(sys.argv[1], "--gpu" in sys.argv)
