"""Python offers everything that the Rust engine has, or engine.json says why not."""

import ast
import inspect
import re

import pytest
from cases import CASES
from engine import CRATES, ROOT, Uses, code, offered, reasons

import crater

pytestmark = pytest.mark.skipif(not (CRATES / "crater/src").exists(), reason="needs the Rust source")


def test_everything_in_the_engine():
    offers = offered()
    # Otherwise the search is broken.
    for kind, least in (("fn", 1500), ("setting", 300), ("choice", 250), ("result", 1500)):
        assert sum(item.startswith(kind + " ") for item in offers) > least, kind
    listed = [item for items in reasons().values() for item in items]
    assert len(set(listed)) == len(listed), "listed twice"
    used = Uses(offers)
    missing = {item for item in offers if not used(item)}
    assert sorted(missing - set(listed)) == [], "not in Python and not in engine.json"
    assert sorted(set(listed) - missing) == [], "in engine.json, but used or gone"


def test_everything_in_the_shared_layer():
    """What both packages share has to be called for Python, too."""
    for_js = re.compile(r'^( *)#\[cfg\(target_arch = "wasm32"\)\]\n(?:.*\n)*?\1\}\n', re.MULTILINE)
    shared = [CRATES / "crater-bind/src" / name for name in (
        "lib.rs", "ops.rs", "more.rs", "gpu.rs", "gpu_mesh.rs", "gpu_ops.rs", "gpu_resident.rs",
    )]  # fmt: skip
    names = {
        name
        for path in shared
        for name in re.findall(r"^(?: {4})?pub (?:async )?fn (\w+)", for_js.sub("", code(path)), re.MULTILINE)
    }
    folders = "crater-py/src", "crater-bind/src/calls"
    calls = "\n".join(code(path) for folder in folders for path in (CRATES / folder).glob("*.rs"))
    assert len(names) > 100
    left = {name for name in names if not re.search(rf"\b{name}\b", calls)}
    assert left == LEFT


# For buffers of the browser: which triangles a Boolean keeps, in pieces. Python gets the whole mesh.
LEFT = {"b_reversed", "drawn_triangles", "kept_a", "kept_b", "patch", "patch_operands", "prefix"}
# Only called by the shared layer itself.
LEFT |= {"faults"}


def operations() -> list[str]:
    return [
        name
        for name in crater.__all__
        if name.islower() and inspect.isfunction(getattr(crater, name)) and not name.startswith("_")
    ]


def test_every_operation_has_a_case():
    assert set(operations()) - set(CASES) == {"read_mesh", "write_mesh", "clear_cache", "details"}


def snake(name: str) -> str:
    return re.sub(r"[A-Z]", lambda c: "_" + c[0].lower(), name).replace("2d", "_2d")


# What has another name in Python, because `first`, `self` and `keep` mean something else here.
NAMES = {
    "contacts": {"first": "only_first"},
    "vertex_neighbors": {"self": "include_self"},
    "downsample": {"keep": "keep_point"},
}


# The engine reads it, but a plate with unclear vertices is an error either way.
USELESS = {"thicken": {"unclear"}}


def test_every_setting():
    """The npm package has a list of all settings, and its own test compares it with the Rust source."""
    text = (ROOT / "packages/js/src/settings.ts").read_text(encoding="utf-8")
    parts = dict(re.findall(r"^const (\w+) = '(.*)';", text, re.MULTILINE))
    block = text[text.index("export const SETTINGS") : text.index("} as const")]
    settings = {}
    for name, value in re.findall(r"^  (\w+)(?:: (.*))?,$", block, re.MULTILINE):
        words = re.sub(r"\$\{(\w+)\}", lambda m: parts[m[1]], value.strip("'`")) if value else parts[name]
        settings[snake(name)] = [snake(word) for word in parts.get(words, words).split()]
    assert len(settings) > 50
    settings["minkowski_sum"] = settings["minkowski_difference"] = settings.pop("minkowski")
    settings["locate"] = settings["contains"]
    settings["contains"] = ["sheet"]
    for name, words in settings.items():
        has = inspect.signature(getattr(crater, name)).parameters
        own = NAMES.get(name, {})
        useless = USELESS.get(name, set())
        assert [word for word in words if word not in useless and own.get(word, word) not in has] == [], name


def test_the_gpu_functions_are_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gpu_methods", ROOT / "packages/python/scripts/gpu_methods.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    texts = script.source(), script.TARGET.read_text(encoding="utf-8")
    # Each Python writes the same code a little differently, and ruff moves the ends of texts.
    now, then = (
        [
            re.sub(r"[ ]+", " ", ast.dump(node))
            for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef)
        ]
        for text in texts
    )
    assert now == then, "run scripts/gpu_methods.py"
