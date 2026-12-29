"""The README is complete and true, and its examples run."""

import inspect
import re
import runpy
import sys

import pytest
from cases import CASES, SMALL, call
from engine import ROOT
from test_coverage import operations
from test_every_setting import SETTINGS
from test_operations import SIMPLER

import crater

PATH = ROOT / "packages/python/README.md"
pytestmark = pytest.mark.skipif(not PATH.exists(), reason="needs the source")
README = PATH.read_text(encoding="utf-8") if PATH.exists() else ""
BLOCKS = re.findall(r"^```python\n(.*?)^```", README, re.MULTILINE | re.DOTALL)
EXAMPLES = ROOT / "packages/python/examples"
FILES = {"read_mesh", "write_mesh"}


def table() -> dict[str, list[str]]:
    """The four marks of every operation."""
    rows = [line.split("|")[1:-1] for line in README.splitlines() if line.startswith("| `")]
    return {
        name: [mark.strip() for mark in marks]
        for names, _, *marks in (row for row in rows if len(row) == 6)
        for name in re.findall(r"`(\w+)`", names)
    }


def refused() -> set[tuple[str, str]]:
    part = README.split("**Settings that only the CPU has.**")[1].split("\n\n")[1]
    found = set()
    for line in part.replace("\n  ", " ").splitlines():
        names, settings = line.split(": ", 1)
        found |= {(n, s) for n in re.findall(r"`(\w+)`", names) for s in re.findall(r"`(\w+)`", settings)}
    return found


def test_the_table():
    rows = table()
    assert set(rows) == set(operations()) - {"clear_cache", "details"}
    on_gpu = {name for name in rows if hasattr(crater.Gpu, name)}
    assert {name for name, marks in rows.items() if marks[1]} == on_gpu
    assert all(marks[0] == "✓" for marks in rows.values())
    chains = {
        name
        for name in on_gpu
        if "GpuMesh" in str(list(inspect.signature(getattr(crater.Gpu, name)).parameters.values())[1])
    }
    assert {name for name, marks in rows.items() if marks[3]} == chains
    assert f"All {len(rows)} operations run on the CPU. {len(on_gpu)} of them" in README
    listed = README.split("\nThese are ")[1].split(". ")[0]
    assert set(re.findall(r"`(\w+)`", listed)) == chains
    assert len(chains) == 12 and "twelve operations take them" in README


def parts(kept):
    """Everything of a result that says whether the CPU finished it."""
    if hasattr(kept, "uploaded"):
        yield kept.uploaded
    elif isinstance(kept, list):
        for one in kept:
            yield from parts(one)
    else:
        for one in vars(kept).values():
            if hasattr(one, "uploaded"):
                yield one.uploaded


def test_what_stays_on_the_gpu(gpu):
    for name, (_, there, stays, _) in table().items():
        if name == "move_vertices":
            # Where the positions are decides, and not `keep`.
            continue
        if not there or name in FILES:
            assert not stays, name
            continue
        uploaded = set(parts(call(gpu, name, keep=True)))
        assert uploaded, name
        if stays != "◐":
            assert uploaded == {stays == "↑"}, name


def test_what_only_the_cpu_has(gpu):
    """The list names everything that the GPU refuses, and nothing else."""
    found = set()
    for name, settings in SETTINGS.items():
        if not hasattr(crater.Gpu, name):
            continue
        has = inspect.signature(getattr(crater.Gpu, name)).parameters
        args, options = CASES[name]
        for setting, entry in settings.items():
            change, own, usual, _, more = (*entry, *(None, {}, None, {})[len(entry) - 1 :])
            if setting not in has:
                found.add((name, setting))
                continue
            try:
                settled = {**options, **more, **(usual or {}), **change}
                getattr(gpu, name)(*(args if own is None else own), **settled)
            except (crater.CraterError, ValueError) as error:
                if "CPU only" in str(error):
                    found.add((name, setting))
    for settings in SIMPLER:
        try:
            gpu.simplify(SMALL, ratio=0.5, **settings)
        except (crater.CraterError, ValueError) as error:
            assert "CPU only" in str(error), error
            found |= {("simplify", setting) for setting in settings}
    # These have no case above.
    more = {("boolean_chain", word) for word in ("tolerance", "relative_tolerance", "flat")}
    assert found | more == refused() - {("vertex_neighbors", "rings")}


def test_the_examples_without_a_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    space: dict[str, object] = {}
    ran = 0
    for block in BLOCKS:
        if "gpu" not in block:
            exec(block, space)
            ran += 1
    assert ran >= 4 and space["part"].triangle_count > 100 and space["fixed"].closed
    assert "open" in capsys.readouterr().out


def test_all_examples(gpu, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    space: dict[str, object] = {}
    for block in BLOCKS:
        exec(block, space)
    assert not space["cut"].uploaded and len(space["normals"]) == space["smooth"].vertex_count
    assert space["result"].triangle_count > 1000
    space["gpu"].close()


def test_the_files(gpu, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["live_cut.py", "60"])
    runpy.run_path(str(EXAMPLES / "live_cut.py"))
    ball = crater.sphere()
    crater.write_mesh(crater.extract(ball, range(9, ball.triangle_count)), tmp_path / "broken.stl")
    fixed = tmp_path / "fixed.stl"
    monkeypatch.setattr(sys, "argv", ["repair_file.py", str(tmp_path / "broken.stl"), str(fixed)])
    runpy.run_path(str(EXAMPLES / "repair_file.py"))
    assert "The model is closed." in capsys.readouterr().out
    assert crater.inspect(crater.read_mesh(fixed, weld=True)).closed
