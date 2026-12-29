"""Writes src/crater/_gpu_methods.py from the functions of the CPU.

Both take the same settings and check them in the same way. Run it after every change of a function
that the GPU has, too:

    python scripts/gpu_methods.py
"""

import ast
import pathlib
import re
import subprocess

SOURCE = pathlib.Path(__file__).parent.parent / "src" / "crater"
TARGET = SOURCE / "_gpu_methods.py"

CLEAN = "With ``keep``, the CPU finishes the result and copies it to the GPU: its ``uploaded`` is true."
PIECES = f"{CLEAN} It then holds both ends of every piece of the lines."

# These take a mesh from the GPU, too.
CHAINS = {
    "smooth",
    "vertex_normals",
    "face_normals",
    "components",
    "curvature",
    "edges",
    "sharp_edges",
    "triangle_neighbors",
    "split",
    "raycast",
    "closest_points",
}
CHAIN = "Takes a ``GpuMesh``, too, and then no vertex or triangle leaves the GPU."
ROWS = f"""{CHAIN} The result
        has a row for each of its ``vertex_count`` vertices, also for the unused ones that ``.numpy()`` leaves out."""

MOVED = "Takes a ``GpuMesh`` from ``move_vertices``, too."

# What the GPU has, and what is different there.
METHODS = {
    "simplify": """``keep_borders``, ``keep_seams``, ``max_error``, ``max_turn``, ``fast`` and other settings
        that change the steps exist on the CPU only, and are an error here. With ``keep``, a mesh
        with normals, UVs, colours or materials is finished by the CPU, and ``uploaded`` is true.""",
    "smooth": CHAIN,
    "subdivide": "",
    "offset": "",
    "thicken": CLEAN,
    "weld": "Only equal vertices: a ``distance`` exists on the CPU only.",
    "orient": "",
    "merge": "",
    "extract": "",
    "deform": "",
    "separate": "",
    "split": """With ``keep``, the parts stay on the GPU all the time only with ``cap=False``, and when
        the mesh has nothing but positions. Otherwise their ``uploaded`` is true. A ``GpuMesh``
        needs both, and a plane that cuts it cleanly: anything else is an error.""",
    "field_boolean": "",
    "inspect": "",
    "components": CHAIN,
    "segment": "",
    "segment_from": "",
    "curvature": f"{ROWS}\n        ``details`` need the mesh on the CPU.",
    "geodesic_distances": "``exact=True`` exists on the CPU only.",
    "geodesic_path": f"The exact way exists on the CPU only, so pass ``exact=False``. {CLEAN}",
    "nearest_sources": "``exact=True`` exists on the CPU only.",
    "collisions": "",
    "compare": "",
    "align": "",
    "sharp_edges": CHAIN,
    "edges": CHAIN,
    "triangle_neighbors": CHAIN,
    "vertex_neighbors": "Up to two ``rings``. More, and ``only``, exist on the CPU only.",
    "open_edges": PIECES,
    "slice": PIECES,
    "slice_layers": PIECES,
    "vertex_normals": ROWS,
    "face_normals": CHAIN,
    "sample_surface": "",
    "raycast": MOVED,
    "closest_points": MOVED,
    "contains": "",
    "signed_distances": "",
    "distance_field": "",
    "sphere": "",
    "convex_hull": "",
    "minkowski_sum": "",
    "minkowski_difference": "",
    "level_set": "",
    "oriented_box": "",
    "point_neighbors": "Up to 32 neighbours, and a ``distance`` only for the points themselves.",
    "estimate_normals": "Up to 31 neighbours.",
    "downsample": "",
    "unique_points": "",
    "outliers": "Up to 30 neighbours.",
}
ARRAYS = {"Floats", "Doubles", "Ints", "Uints", "Bytes", "Flags"}


def kept(name: str, returns: str) -> str:
    """The type of a result that stays on the GPU."""
    if returns == "Mesh":
        return "GpuMesh"
    if "[Mesh]" in returns:
        return returns.replace("Mesh]", "GpuMesh]")
    if returns in ARRAYS and name != "contains":
        return "GpuArray"
    if returns.endswith(" | None"):
        return f"GpuResult[{returns.removesuffix(' | None')}] | None"
    return f"GpuResult[{returns}]"


class ToMethod(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.Call:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "run":
            node.func = ast.parse("self._run", mode="eval").body
            node.keywords.append(ast.keyword("keep", ast.Name("keep")))
        return node


def method(function: ast.FunctionDef, note: str) -> str:
    name, args = function.name, function.args
    returns = ast.unparse(function.returns)
    first = ast.get_docstring(function).split("\n")[0]
    if name in CHAINS:
        args.args[0].annotation = ast.parse("Mesh | GpuMesh", mode="eval").body
    args.args.insert(0, ast.arg("self"))
    listed = ast.unparse(args)
    if not args.kwonlyargs:
        listed += ", *"
    stays = kept(name, returns)
    both = [
        ("Literal[False] = False", returns),
        ("Literal[True]", stays),
        ("bool = False", f"{returns} | {stays}"),
    ]
    heads = [f"def {name}({listed}, keep: {keep}) -> {found}:" for keep, found in both]
    body = [ast.unparse(ToMethod().visit(line)) for line in function.body[1:]]
    text = [f"@overload\n{heads[0]} ...", f"@overload\n{heads[1]} ...", heads[2]]
    note = "\n\n    " + re.sub(r"\n *", "\n    ", note) if note else ""
    text.append(f'    """{first}{note}\n\n        For the settings see ``crater.{name}``.\n        """')
    text += ["    " + line for part in body for line in part.split("\n")]
    return "\n".join(
        "    " + line if line and not line.startswith("        For") else line
        for line in "\n".join(text).split("\n")
    )


def source() -> str:
    """Before ruff makes it pretty."""
    functions, imports = {}, []
    for file in ("_meshes", "_queries", "_points"):
        for node in ast.parse((SOURCE / f"{file}.py").read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and not node.decorator_list:
                functions[node.name] = node
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(ast.unparse(node))
    imports = [line for line in dict.fromkeys(imports) if "__future__" not in line and "._run" not in line]
    methods = [method(functions[name], note) for name, note in METHODS.items()]
    return "\n".join(
        [
            '"""Made by scripts/gpu_methods.py. Change the functions there, not here."""',
            '# mypy: disable-error-code="no-any-return"',
            "from __future__ import annotations",
            *imports,
            "from typing import overload",
            "from ._crater import GpuArray, GpuMesh",
            "from ._run import GpuResult, Runner",
            "",
            "class Methods(Runner):",
            '    """The operations that both the CPU and the GPU have."""',
            "",
            "\n\n".join(methods),
        ]
    )


def generated() -> str:
    text = source()
    for command in (["check", "--fix", "-q"], ["format", "-q"]):
        done = subprocess.run(
            ["uvx", "ruff", *command, "--stdin-filename", str(TARGET), "-"],
            input=text,
            capture_output=True,
            text=True,
            check=True,
        )
        text = done.stdout
    return text


if __name__ == "__main__":
    TARGET.write_text(generated(), encoding="utf-8")
