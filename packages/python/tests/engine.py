"""What the Rust engine offers in public, and what of it Python can reach, read from the source.

It looks for names. That something is used does not show that it works: the other tests do.
"""

import json
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path(__file__).parents[3]
CRATES = ROOT / "crates"

TESTS = re.compile(r"^#\[cfg\((?:all\()?test\b.*\n(?:#\[.*\n)*(?:.*;\n|[\s\S]*?^[})\]]+;?\n)", re.MULTILINE)
SETTINGS = "Options|Criteria|Selection|Constraints|Signals|Request"
RESULTS = "Report|Result|Statistics|Measures|Metrics|Summary|Stats"
CHOICES = (
    "Policy|Mode|Method|Kind|Rule|Pattern|Placement|Strategy|Weighting|Weld|Sign|Operation|Kernel|Orientation|"
    "Algorithm|Target|Connectivity|Representative|Execution|Format|Constraint|Scheme|Handling|Solve|Phase|Search|"
    r"Filter|Guarantee|Capture|Fill\w*|Provenance"
)


def code(path: pathlib.Path) -> str:
    """Without comments, tests and hidden items."""
    return TESTS.sub("", re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8")))


def blocks(text: str, head: str) -> list[tuple[str, str]]:
    return re.findall(rf"^{head}(?:<[^>]*>)? \{{\n([\s\S]*?)^\}}", text, re.MULTILINE)


def offered() -> set[str]:
    """Functions, methods, settings, choices and the fields of results."""
    found = set()
    for path in sorted((CRATES / "crater/src").rglob("*.rs")):
        inner = path.relative_to(CRATES / "crater/src").as_posix()
        if "test" in path.name or re.search(r"(^|/)(main|bin)\b", inner):
            continue
        text = code(path)
        found |= {f"fn {name}" for name in re.findall(r"^pub (?:async )?fn (\w+)", text, re.MULTILINE)}
        for kind, body in blocks(text, r"impl(?:<[^>]*>)? (\w+)"):
            names = re.findall(r"^ {4}pub (?:async )?fn (\w+)", body, re.MULTILINE)
            found |= {f"fn {kind}.{name}" for name in names}
        for kind, body in blocks(text, r"pub struct (\w+)"):
            fields = re.findall(r"^ {4}pub (\w+):", body, re.MULTILINE)
            what = "setting" if re.search(f"(?:{SETTINGS})$", kind) else "result"
            found |= {f"{what} {kind}.{name}" for name in fields}
        for kind, body in blocks(text, rf"pub enum (\w*(?:{CHOICES}))"):
            names = re.findall(r"^ {4}([A-Z]\w*)", body, re.MULTILINE)
            found |= {f"choice {kind}::{name}" for name in names}
    return found


def told() -> set[tuple[str, str]]:
    """The fields of the reports that ``crater.details`` hands over, by type."""
    lists = json.loads(pathlib.Path(__file__).with_name("reports.json").read_text(encoding="utf-8"))
    return {(kind, name) for kind, names in lists.items() for name in names.split()}


class Uses:
    """Whether the source of a package uses something of the engine.

    A setting counts only where a function that deals with its type sets it, or where any function
    does when no other type has a setting of that name.
    """

    def __init__(self, offers: set[str], package: str = "crater-py") -> None:
        # The live preview of the npm package draws into a buffer of the page.
        only_js = "live.rs", "gpu_live.rs", "wasm.rs"
        paths = [p for part in ("crater-bind", package) for p in (CRATES / part / "src").rglob("*.rs")]
        paths = [path for path in sorted(paths) if path.name not in only_js and "reports" not in path.parts]
        files = [code(path) for path in paths]
        self.text = "\n".join(files)
        # The functions of the bindings have names of the engine, too.
        shared = [
            file
            for path, file in zip(paths, files, strict=True)
            if "crater-bind" in path.parts and "calls" not in path.parts
        ]
        self.calls = "\n".join(shared)
        # These set the arrays of a mesh, which have the names of settings.
        others = "finish.rs", "placing.rs"
        self.setters = "\n".join(f for path, f in zip(paths, files, strict=True) if path.name not in others)
        self.words = set(re.findall(r"\w+", self.text))
        parts = [
            part
            for file in files
            for part in re.split(r"^(?= *(?:pub(?:\([a-z]+\))? )?(?:async )?fn )", file, flags=re.MULTILINE)
        ]
        self.bodies = [(part, set(re.findall(r"\w+", part))) for part in parts]
        self.limits = set()
        for block in re.findall(r"^limits! \{\n([\s\S]*?)^\}", self.text, re.MULTILINE):
            for kind, names in re.findall(r"(\w+)(?:<[^>]*>)?:([^;]*);", block):
                self.limits |= {f"{kind}.{name}" for name in re.findall(r"\w+", names)}
        self.told = {f"{kind}.{name}" for kind, name in told()}
        self.owners = Counter(item.split(".")[1] for item in offers if item.startswith("setting "))

    def __call__(self, item: str) -> bool:
        kind, name = item.split(" ")
        owner, last = re.split(r"\.|::", name)[0], re.split(r"\.|::", name)[-1]
        if kind == "fn":
            return bool(re.search(rf"\b{last}\b(?:::<[^>]*>)?\s*\(", self.calls))
        if kind == "result":
            return (
                name in self.limits
                or name in self.told
                or bool(re.search(rf"\.{last}\b(?!\()|\b{last}[,:}}]", self.text))
            )
        if kind == "choice":
            return owner in self.words and bool(re.search(rf"\b{owner}::(?:\{{[^}}]*\b)?{last}\b", self.text))
        alone = self.owners[last] == 1 and re.search(rf"\.{last}\s*=[^=]", self.setters)
        if name in self.limits or alone:
            return True
        sets = re.compile(
            rf"(?:\.{last}(?:\.\w+)*\s*=[^=]|\b{last}\s*:|^\s*{last},$|&mut \w+(?:\.\w+)*\.{last}\b)",
            re.MULTILINE,
        )
        return any(
            owner in words and last in words and sets.search(body[body.find("{") :])
            for body, words in self.bodies
        )


def reasons() -> dict[str, list[str]]:
    """What is left out, by reason. Most of it is the same for the npm package, which shares its Rust code."""
    shared = json.loads((ROOT / "packages/js/test/engine.json").read_text(encoding="utf-8"))
    own = json.loads((pathlib.Path(__file__).with_name("engine.json")).read_text(encoding="utf-8"))
    used = set(own.pop("Python has these, and JavaScript does not"))
    used |= set(own.pop("Python uses a function of the same name of another type, so the search finds them"))
    left = {
        reason: [item for item in items if item not in used]
        for reason, items in shared.items()
        if not reason.startswith("For the Python package only")
    }
    # The fields of results, with one line for each type.
    for reason, types in own.items():
        left[reason] = [f"result {kind}.{name}" for kind, names in types.items() for name in names.split()]
    return left
