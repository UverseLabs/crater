"""C# offers everything that the Rust engine has, or engine.json says why not.

It reads the sources and needs no build: `python -m pytest packages/csharp/tests/test_coverage.py`.
"""

import ast
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "packages/python/tests"))
import engine  # noqa: E402
from engine import CRATES, Uses, code, offered, reasons  # noqa: E402

GENERATED = ROOT / "packages/csharp/src/Crater/Generated"
PYTHON = ROOT / "packages/python/src/crater"
OWN = json.loads((HERE / "engine.json").read_text(encoding="utf-8"))


def pascal(name: str) -> str:
    own = "".join(part[:1].upper() + part[1:] for part in name.replace("-", "_").split("_"))
    return own.replace("Uvs", "UVs").replace("2d", "2D")


def members(file: str) -> dict[str, set[str]]:
    """The public properties of each class."""
    text = (GENERATED / file).read_text(encoding="utf-8")
    found = {}
    for part in re.split(r"^    public (?=sealed (?:unsafe )?class|enum|abstract)", text, flags=re.MULTILINE)[1:]:
        name = re.match(r"(?:sealed (?:unsafe )?class|enum|abstract (?:partial )?class) (\w+)", part)[1]
        found[name] = set(re.findall(r"^        public [^(\n=]*?(\w+) \{ get;", part, re.MULTILINE))
        found[name] |= set(re.findall(r"^        (\w+)(?: = [^,]*)?,$", part, re.MULTILINE))
    return found


SETTINGS, RESULTS, REPORTS, ENUMS = (
    members(f"{name}.g.cs") for name in ("Settings", "Results", "Reports", "Enums")
)


RESULTS.update(members("../Details.cs"))


def methods(file: str) -> dict[str, list[str]]:
    """The parameters of each method."""
    own = GENERATED / f"{file}.g.cs", GENERATED.parent / f"{file.replace('Kept', '')}.cs"
    text = "".join(path.read_text(encoding="utf-8") for path in own)
    found: dict[str, list[str]] = {}
    for name, parameters in re.findall(r"^        public (?:static )?(?:\([^)\n]*\)|Task<\([^)\n]*\)>|[^(\n=]*?) (\w+)\((.*)\)(?:$| =>)", text, re.MULTILINE):
        found.setdefault(name, []).append(parameters)
    return found


def test_everything_in_the_engine():
    """The same search as for Python, in the code that C# uses. The other tests show that it arrives."""
    offers = offered()
    for kind, least in (("fn", 1500), ("setting", 300), ("choice", 250), ("result", 1500)):
        assert sum(item.startswith(kind + " ") for item in offers) > least, kind
    listed = {item for items in reasons().values() for item in items}
    listed |= {item for items in OWN["engine"].values() for item in items}
    used = Uses(offers, "crater-c")
    missing = {item for item in offers if not used(item)}
    assert sorted(missing - listed) == [], "not in C# and not in engine.json"


def test_everything_in_the_shared_layer():
    """Whatever Python calls in the shared Rust code, C# calls too."""
    names = set()
    for path in (CRATES / "crater-bind/src").glob("*.rs"):
        names |= set(re.findall(r"^(?: {4})?pub (?:async )?fn (\w+)", code(path), re.MULTILINE))

    def calls(folder: str) -> set[str]:
        text = "\n".join(code(path) for path in (CRATES / folder / "src").glob("*.rs"))
        return {name for name in names if re.search(rf"\b{name}\b", text)}

    assert sorted(calls("crater-py") - calls("crater-c") - set(OWN["shared"])) == []


def signatures() -> dict[str, ast.FunctionDef]:
    """The public functions of the Python package."""
    trees = [ast.parse(path.read_text(encoding="utf-8")) for path in PYTHON.glob("*.py")]
    public = next(
        {one.value for one in node.value.elts}
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "__all__"
    )
    return {
        node.name: node
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in public
    }


def test_every_operation_and_setting():
    """Everything that a function of Python takes, a method of C# takes on the CPU and on the GPU."""
    cpu, gpu, kept = methods("Cpu"), methods("Gpu"), methods("GpuKept")
    operations = signatures()
    assert len(operations) > 90
    text = "".join((PYTHON / name).read_text(encoding="utf-8") for name in ("_gpu.py", "_gpu_methods.py"))
    on_gpu = {name for name in operations if re.search(rf"^    def {name}\(", text, re.MULTILINE)}
    assert len(on_gpu) >= 55
    engine = (GENERATED / "Gpu.g.cs").read_text(encoding="utf-8")
    lacking = set(re.findall(r'Missing\("(\w+)", false\)', engine))
    assert not lacking & {pascal(name) for name in on_gpu}
    missing = []
    for name, function in operations.items():
        if name in OWN["functions"]:
            continue
        # The GPU has the methods of every operation, so that a plugin can override them.
        places = [("Cpu", cpu), ("Gpu", gpu), ("GpuKept", kept)]
        for place, known in places:
            if pascal(name) not in known:
                missing.append(f"{place}.{pascal(name)}")
                continue
            for later in (pascal(name) + "Async",):
                if later not in known:
                    missing.append(f"{place}.{later}")
            has = SETTINGS.get(f"{pascal(name)}Settings", set()) | {
                word[:1].upper() + word[1:] for own in known[pascal(name)] for word in re.findall(r"(\w+)(?: = [^,]*)?(?:,|$)", own)
            }
            has |= {"Reject", "CreaseAngle"} if re.search(rf"class {pascal(name)}Settings : CheckedSettings", (GENERATED / "Settings.g.cs").read_text()) else set()
            wanted = [own.arg for own in (*function.args.args, *function.args.kwonlyargs)]
            other = OWN["parameters"].get(name, {})
            for own in wanted:
                if other.get(own, pascal(own)) and other.get(own, pascal(own)) not in has:
                    missing.append(f"{place}.{pascal(name)}: {own}")
    assert missing == []


def test_plugins_can_override_everything():
    """Each method of the GPU, in all its forms, has one in GpuPlugin with the same arguments."""
    own = (GENERATED / "GpuPlugin.g.cs").read_text(encoding="utf-8")
    known = set(re.findall(r"public virtual (.*) =>$", own, re.MULTILINE))
    wanted = set()
    for file, word in (("Gpu", ""), ("GpuKept", "Keep")):
        text = (GENERATED / f"{file}.g.cs").read_text(encoding="utf-8")
        for line in re.findall(r"^        public (.*\))$", text, re.MULTILINE):
            wanted.add(re.sub(r"(?<= )(\w+)\(", rf"{word}\1(", line, count=1))
    assert len(known) > 550
    assert known == wanted
    names = {pascal(name) for name in signatures()} - {"Details", "ClearCache", "ReadMesh", "WriteMesh"}
    for name in names | {"Read", "Write"}:
        for form in (name, f"{name}Async", f"Keep{name}", f"Keep{name}Async"):
            assert re.search(rf"\b{form}\(", own), form


def test_every_field_of_a_result():
    classes = {}
    for path in PYTHON.glob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef) and any("dataclass" in ast.unparse(one) for one in node.decorator_list):
                classes[node.name] = {one.target.id for one in node.body if isinstance(one, ast.AnnAssign)}
    assert len(classes) > 25
    missing = []
    for name, fields in classes.items():
        # What has another name in C#, or belongs to another class there.
        own = OWN["results"].get(name, {})
        other = own.get("class", name)
        if other not in RESULTS:
            missing.append(name)
            continue
        missing += [
            f"{name}.{field}"
            for field in fields
            if not any(own.get(field, pascal(field)).split(".")[-1] in RESULTS[one]
                       for one in [own.get(field, other + ".").split(".")[0]])
        ]
    assert missing == []


def test_every_field_of_a_report():
    lists = json.loads((ROOT / "packages/python/tests/reports.json").read_text(encoding="utf-8"))
    assert len(lists) > 250
    missing = []
    for name, fields in lists.items():
        known = [REPORTS[own] for own in (name, name + "Rows") if own in REPORTS]
        assert known, name
        missing += [
            f"{name}.{field}"
            for field in fields.split()
            for one in known
            if not {pascal(field), pascal(field) + "Value"} & one
        ]
    assert missing == []


def test_every_choice():
    """Every word that the Rust code takes for a setting is a value of an enum."""
    words = set()
    for path in (CRATES / "crater-bind/src").rglob("*.rs"):
        for block in re.findall(r"choice(?:s)?!?\([^)]*?&?\[((?:\s*\(?\"[a-z-]+\"[^\]]*?)+)\]", code(path)):
            words |= set(re.findall(r"\"([a-z][a-z-]*)\"", block))
    enums = {value for values in ENUMS.values() for value in values}
    hints = set()
    for path in PYTHON.glob("*.py"):
        for literal in re.findall(r"Literal\[([^\]]*)\]", path.read_text(encoding="utf-8")):
            hints |= set(re.findall(r"\"([a-z][a-z-]*)\"", literal))
    assert len(hints) > 60
    assert sorted(word for word in words | hints if pascal(word) not in enums and word not in OWN["choices"]) == []
