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


def text(file: str) -> str:
    own = (HERE.parent / f"src/Crater/{path}" for path in (f"Generated/{file}.g.cs", "Gpu.cs"))
    return "".join(path.read_text(encoding="utf-8") for path in own)


def works(file: str, first: str) -> set[str]:
    """What the engine does with this first argument."""
    return {
        name
        for name, rest in re.findall(rf"^        internal \S+ Engine(\w+)\({first}(.*)$", text(file), re.MULTILINE)
        if "Missing(" not in rest and not name.endswith("Async")
    }


def missing(file: str) -> set[str]:
    """What has no GPU version at all, with the names of the table."""
    found = set(re.findall(r'Missing\("(\w+)", false\)', text(file)))
    return {{"Read": "Mesh.Read", "Write": "mesh.Write"}.get(name, name) for name in found}


def test_the_table():
    rows = table()
    assert len(rows) == 96
    assert {pascal(name) for name in signatures()} - {"ClearCache", "Details"} == {
        pascal(FILES.get(name, name)) for name in rows
    }
    gpu, kept = methods("Gpu"), methods("GpuKept")
    assert all(marks[0] == "✓" for marks in rows.values())
    assert {name for name, marks in rows.items() if marks[1]} == set(rows) - missing("Gpu")
    assert {name for name, marks in rows.items() if marks[2]} == set(rows) - missing("GpuKept")
    assert all(FILES.get(name, name).split("_")[0].title() in gpu or name in gpu for name in rows)
    assert all(FILES.get(name, name).split("_")[0].title() in kept or name in kept for name in rows)
    chains = {name for name in rows if name in works("GpuKept", "GpuMesh mesh")}
    assert {name for name, marks in rows.items() if marks[3]} == chains
    assert len(chains) == 12
    listed = README.split("\nThese are ")[1].split(". ")[0]
    assert set(re.findall(r"`(\w+)`", listed)) - {"GpuMesh"} == chains
    on_gpu = sum(bool(marks[1]) for marks in rows.values())
    assert f"All 96 operations run on the CPU. {on_gpu} of them" in README
    assert README.count(f"{96 - on_gpu} ") >= 3
    assert missing("Gpu") == missing("GpuKept")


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
