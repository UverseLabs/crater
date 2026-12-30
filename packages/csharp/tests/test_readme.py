"""The tables of the README are complete and true. fresh.sh runs its examples."""

import re

from test_coverage import HERE, methods, pascal, signatures

README = (HERE.parent / "README.md").read_text(encoding="utf-8")
FILES = {"Mesh.Read": "read_mesh", "mesh.Write": "write_mesh"}


def table() -> dict[str, list[str]]:
    rows = [line.split("|")[1:-1] for line in README.splitlines() if line.startswith("| `")]
    return {
        name: [mark.strip() for mark in marks]
        for names, _, *marks in (row for row in rows if len(row) == 6)
        for name in re.findall(r"`([\w.]+)`", names)
    }


def test_the_table():
    rows = table()
    assert len(rows) == 96
    assert {pascal(name) for name in signatures()} - {"ClearCache", "Details"} == {
        pascal(FILES.get(name, name)) for name in rows
    }
    gpu, kept = methods("Gpu"), methods("GpuKept")
    assert all(marks[0] == "✓" for marks in rows.values())
    assert {name for name, marks in rows.items() if marks[1]} == {name for name in rows if name in gpu}
    assert {name for name, marks in rows.items() if marks[2]} == {name for name in rows if name in kept}
    chains = {name for name in rows if any(own.startswith("GpuMesh mesh") for own in kept.get(name, []))}
    assert {name for name, marks in rows.items() if marks[3]} == chains
    assert len(chains) == 12
    listed = README.split("\nThese are ")[1].split(". ")[0]
    assert set(re.findall(r"`(\w+)`", listed)) - {"GpuMesh"} == chains
    on_gpu = sum(bool(marks[1]) for marks in rows.values())
    assert f"All 96 operations run on the CPU. {on_gpu} of them" in README


def test_many():
    listed = README.split("It has the 13 operations")[1].split(". For")[0]
    known = {name for name in methods("GpuMany") if name[0].isupper() and name not in {"Run", "RunAsync", "Dispose"}}
    assert set(re.findall(r"`(\w+)`", listed)) == known
    assert len(known) == 13


def test_the_settings_of_the_cpu():
    """The same list as Python's, which its tests compare with the engine."""

    def refused(text: str) -> set[tuple[str, str]]:
        part = text.split("**Settings that only the CPU has.**")[1].split("\n\n")[1].replace("\n  ", " ")
        return {
            (pascal(name), pascal(setting))
            for line in part.splitlines()
            for name in re.findall(r"`(\w+)`", line.split(": ", 1)[0])
            for setting in re.findall(r"`(\w+)`", line.split(": ", 1)[1])
        }

    python = (HERE.parents[1] / "python/README.md").read_text(encoding="utf-8")
    assert refused(README) == refused(python)
