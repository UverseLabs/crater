"""Writes crates/crater-bind/src/reports/types.rs, which knows every field of the engine's reports,
the same list for the tests, and the classes of the C# package.

The reports that the operations hand over are found in crates/crater-bind, and everything that is in
them in crates/crater. Run it after the engine got a new field: `python scripts/reports.py`.
"""

import json
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))
from engine import CRATES, code

SOURCE = CRATES / "crater/src"
TARGET = CRATES / "crater-bind/src/reports/types.rs"
SHARP = CRATES.parent / "packages/csharp/src/Crater/Generated/Reports.g.cs"
FIELDS = pathlib.Path(__file__).parents[1] / "tests/reports.json"
# What the caller passed, and things that only the engine itself can use.
SKIP = re.compile(
    r"(Options|Options64|Limits|Limits64|Fingerprint|MeshAttributes|Semantics)$|^(GpuMeshDevice)$"
)
# What the operations hand over with `note!`. Everything inside follows from these.
ROOTS = """
    ArrangedBooleanChainReport BinaryMeshArrangement BooleanResult ClosedMesh Vec<ClosestPoint> CollisionResult Vec<ConsolidatedPoint>
    ConvexHull2d ConvexHull3d ConvexMinkowskiResult DelaunayPointSetTriangulation DirectedSurfaceFidelity
    DistanceMapReport Vec<DomainShell> Vec<DownsampledPoint> EulerCharacteristic ExactGeodesicPath Vec<FaceDomainLabels> GeodesicPath
    GeodesicTopology GpuMeshCopyMaps GpuPointToPlaneIcpResult GpuRigidIcpReport
    Vec<GpuEstimatedNormal> GpuSurfaceFidelity GpuSegmentationPartition GpuSimilarityIcpReport GpuSmoothedPositions
    GpuStatisticalOutliers IsotropicRemeshReport LevelSetMesh MeshCleanupReport MeshConcatenationMaps
    MeshConditioningReport64 MeshCurvature MeshDeformationReport MeshDomainDiagnostics MeshExportReport MeshFeatures
    MeshFrame64 MeshImportReport MeshIntersection MeshMeasurements MeshOffsetReport MeshPrincipalCurvatureDirections
    MeshProximity MeshReindexMaps MeshRepairDiagnostics MeshRepairReport MeshSegmentation MeshSimplifyReport
    MeshSmoothingReport MeshSubdivisionReport MultiContourResult NaryMeshIntersection NormalEstimationReport
    ObbCoarseAlignmentResult OrientationReport OrientedBox OuterShellReport PlanarTriangulation PlaneSplit
    PointCloudReconstructionProvenance PointCloudReconstructionReport PointCloudStatistics PointStatistics
    PointToPlaneIcpResult Vec<PolygonTriangleProvenance> PolygonTriangulation3dReport RadiusOutlierClassification Vec<Vec<RayHit>>
    Vec<Option<RayHit>> Vec<SubdivisionTriangleProvenance> Vec<SubdivisionVertexOrigin>
    RefinedPlanarTriangulation RigidFit RigidIcpReport ScalarIsobandsResult SelfMeshArrangement SignedSeparation
    SimilarityFitReport SimilarityIcpReport SliceResult SoftKnnIcpReport StatisticalOutlierClassification
    SurfaceSampleSet SymmetricSurfaceFidelity TrimmedChamferReport
""".split()
OWN = {"Range", "Mesh", "Vec", "Vec3", "Mat4", "Option", "Box", "String", "Duration"}


class Engine:
    def __init__(self) -> None:
        self.structs: dict[str, dict[str, list[tuple[str, str]]]] = {}
        self.enums: dict[str, dict[str, list[tuple[str, list[tuple[str, str]]]]]] = {}
        top = code(SOURCE / "lib.rs")
        self.public = set(re.findall(r"^pub mod (\w+);", top, re.MULTILINE))
        self.exported = set(
            re.findall(r"\w+", " ".join(re.findall(r"^pub use [\s\S]*?;", top, re.MULTILINE)))
        )
        for path in sorted(SOURCE.rglob("*.rs")):
            if "test" in path.name:
                continue
            place = path.relative_to(SOURCE).with_suffix("").parts
            module = "::".join(part for part in place if part != "mod")
            text = code(path)
            for name, body in re.findall(
                r"^pub struct (\w+)(?:<[^>]*>)? \{\n([\s\S]*?)^\}", text, re.MULTILINE
            ):
                fields = re.findall(
                    r"^ {4}pub (\w+): ((?:.|\n(?! {4}(?:pub|\w+:)))*?),\n", body, re.MULTILINE
                )
                own = [(field, re.sub(r"\s+", " ", kind)) for field, kind in fields]
                self.structs.setdefault(name, {})[module] = own
            for name, body in re.findall(
                r"^pub enum (\w+)(?:<[^>]*>)? \{\n([\s\S]*?)^\}", text, re.MULTILINE
            ):
                self.enums.setdefault(name, {})[module] = self.variants(body)

    @staticmethod
    def variants(body: str) -> list[tuple[str, list[tuple[str, str]]]]:
        body = re.sub(r"#\[[^\]]*\]", "", body)
        found = []
        for name, inner, tuple_ in re.findall(
            r"^ {4}([A-Z]\w*)(?: \{([\s\S]*?)\}|\(([\s\S]*?)\))?(?: = [^,]*)?,", body, re.M
        ):
            if inner:
                fields = re.findall(r"(\w+): ([^,\[<]*(?:\[[^\]]*\][^,]*|<[^>]*>[^,]*)?)(?:,|\s*$)", inner)
                found.append((name, [(field, kind.strip()) for field, kind in fields]))
            elif tuple_:
                found.append((name, [("0", re.sub(r"\s+", " ", tuple_).strip().rstrip(","))]))
            else:
                found.append((name, []))
        return found

    def find(self, name: str, near: str) -> tuple[str, str] | None:
        """The kind and the module of a type. Two modules can have one of the same name."""
        for kind, known in ("struct", self.structs), ("enum", self.enums):
            if name in known:
                modules = known[name]
                return kind, near if near in modules else next(iter(modules))
        return None

    def path(self, name: str, module: str) -> str:
        first = module.split("::")[0]
        if first in self.public:
            return f"crater::{first}::{name}"
        return f"crater::{name}"


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def tells(engine: Engine, kind: str) -> bool:
    """Whether a field of this type can go into a report."""
    if "wgpu" in kind or "'a" in kind or "dyn " in kind:
        return False
    for name in re.findall(r"\b[A-Z]\w*", kind):
        if SKIP.search(name) or (name not in OWN and engine.find(name, "") is None):
            return False
        for modules in [engine.structs.get(name, {})]:
            if name not in OWN and modules and not any(modules.values()):
                return False
    return True


def written(engine: Engine) -> tuple[str, dict[str, list[str]], str]:
    """The Rust code, the fields of each report for the tests, and the C# code."""
    done: dict[tuple[str, str], str] = {}
    lists: dict[str, set[str]] = {}
    todo = [(re.findall(r"\w+", name)[-1], "") for name in ROOTS]
    while todo:
        name, near = todo.pop()
        place = engine.find(name, near)
        if place is None:
            sys.exit(f"the engine has no type {name}")
        what, module = place
        if (name, module) in done or name in OWN:
            continue
        path = engine.path(name, module)
        if what == "struct":
            fields = [(f, kind) for f, kind in engine.structs[name][module] if tells(engine, kind)]
            done[name, module] = f'report!({path}, "{name}", {" ".join(f for f, _ in fields)});'
            kinds = [kind for _, kind in fields]
            lists.setdefault(name, set()).update(f for f, _ in fields)
        else:
            variants = engine.enums[name][module]
            kinds = [kind for _, fields in variants for _, kind in fields if tells(engine, kind)]
            if kinds:
                done[name, module] = choice(engine, name, path, variants)
                lists.setdefault(name, {"kind"}).update(
                    re.findall(r'all\.push\(\("(\w+)"', done[name, module])
                )
            else:
                names = " ".join(f'{v} "{snake(v)}"' for v, _ in variants)
                done[name, module] = f"names!({path}, {names});"
        for kind in kinds:
            todo += [(inner, module) for inner in re.findall(r"\b[A-Z]\w*", kind) if inner not in OWN]
    gpu = '#[cfg(feature = "gpu-core")]\n'
    text = "\n".join(
        (gpu if module.startswith("gpu") else "") + done[name, module] for name, module in sorted(done)
    )
    return text, {name: sorted(lists[name]) for name in sorted(lists)}, Sharp(engine).written(sorted(done))


def columns_of(engine: Engine, variants: list) -> dict[str, tuple[str, list[str]]]:
    """For an enum whose variants hold something: each thing with its type and where it is."""
    kinds: dict[str, set[str]] = {}
    for variant, fields in variants:
        for field, kind in fields:
            if tells(engine, kind):
                own = snake(variant) if field == "0" else field
                kinds.setdefault(own, set()).add(kind)
    columns: dict[str, tuple[str, list[str]]] = {}
    for variant, fields in variants:
        for field, kind in fields:
            if not tells(engine, kind):
                continue
            own = snake(variant) if field == "0" else field
            if len(kinds[own]) > 1:
                own = f"{snake(variant)}_{own}"
            if own == "kind":
                own = f"{snake(variant)}_kind"
            pattern = (
                f"Self::{variant}(value)" if field == "0" else f"Self::{variant} {{ {field}: value, .. }}"
            )
            columns.setdefault(own, (kind, []))[1].append(pattern)
    return columns


def choice(engine: Engine, name: str, path: str, variants: list) -> str:
    """An enum whose variants hold something: its kind, and a column for each thing."""
    arms = "".join(f'Self::{v} {{ .. }} => "{snake(v)}",' for v, _ in variants)
    names = ", ".join(f'"{snake(v)}"' for v, _ in variants)
    one = many = ""
    for own, (_, patterns) in columns_of(engine, variants).items():
        either = " | ".join(patterns)
        one += f'if let {either} = self {{ all.push(("{own}", Tell::tell(value))); }}\n'
        many += (
            f'("{own}", Tell::some_rows(&items.iter().map(|item| match item {{ {either} => Some(value), '
            f"_ => None }}).collect::<Vec<_>>())),\n"
        )
    return f"""impl Tell for {path} {{
    fn tell(&self) -> Told {{
        #[allow(unreachable_patterns)]
        let kind = match self {{ {arms} _ => "unknown" }};
        let mut all = vec![("kind", Told::Text(kind.into()))];
        {one}
        Told::Report("{name}", all)
    }}
    fn rows(items: &[&Self]) -> Told {{
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {{ {arms} _ => "unknown" }};
        let kinds = number_names(items.iter().map(|item| kind(item)), &[{names}, "unknown"]);
        #[allow(unreachable_patterns)]
        let all = vec![("kind", kinds), {many}];
        Told::Reports("{name}", all)
    }}
}}"""


class Sharp:
    """The classes of the C# package. Every type is there once for a single value, and once for many of
    them, which are arrays."""

    WHOLE = {"usize", "isize", "u64", "i64", "i128", "i32", "u32", "u8"}
    REAL = {"f32", "f64", "Duration"}
    ARRAYS = {"u32": "uint", "u8": "byte", "f32": "float", "f64": "double", "Duration": "double", "bool": "bool"}
    VECTORS = {
        ("f32", 2): "Vector2", ("f32", 3): "Vector3", ("f32", 4): "Vector4",
        ("f64", 2): "Double2", ("f64", 3): "Double3", ("u32", 2): "Pair",
    }  # fmt: skip
    VALUES = {"bool", "long", "double", "Matrix4x4", *VECTORS.values()}

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.many: set[tuple[str, str]] = set()

    @staticmethod
    def inside(kind: str) -> tuple[str, str, int]:
        """What it is, what is inside, and how often."""
        kind = kind.strip().split("::")[-1] if "<" not in kind and "[" not in kind else kind.strip()
        if found := re.fullmatch(r"\[(.*); (\d+)\]", kind):
            return "array", found[1], int(found[2])
        if found := re.fullmatch(r"Vec<(.*)>|Box<\[(.*)\]>", kind):
            return "list", found[1] or found[2], 0
        if found := re.fullmatch(r"Option<(.*)>", kind):
            return "maybe", found[1], 0
        if kind == "Range<usize>":
            return "array", "usize", 2
        return "one", "String" if kind == "&'static str" else kind, 0

    def one(self, kind: str, near: str) -> tuple[str, str]:
        """The C# type of a single value, and how to read it."""
        what, inner, count = self.inside(kind)
        if what == "maybe":
            own, read = self.one(inner, near)
            return f"{own}?", f"{'MaybeValue' if own in self.VALUES else 'Maybe'}(static r => r.{read})"
        if what == "array" and (vector := self.VECTORS.get((inner, count))):
            return vector, f"One<{vector}>()"
        if inner == "Vec3":
            return "Vector3", "One<Vector3>()"
        if what != "one":
            return self.rows(inner, near)
        if inner in self.WHOLE:
            return "long", "Long()"
        if inner in self.REAL:
            return "double", "Number()"
        simple = {"bool": "Flag", "String": "Text", "Mesh": "Mesh"}
        if inner in simple:
            return {"String": "string"}.get(inner, inner), f"{simple[inner]}()"
        if inner == "Mat4":
            return "Matrix4x4", "One<Matrix4x4>()"
        if self.is_name(inner, near):
            return "string", "Text()"
        return inner, f"Own(static r => new {inner}(r))"

    def is_name(self, name: str, near: str) -> bool:
        what, module = self.engine.find(name, near) or sys.exit(f"the engine has no type {name}")
        return what == "enum" and not columns_of(self.engine, self.engine.enums[name][module])

    def rows(self, kind: str, near: str) -> tuple[str, str]:
        """The same for many of them."""
        what, inner, count = self.inside(kind)
        if what == "list":
            own, read = self.rows(inner, near)
            return f"Rows<{own}>", f"Rows(static r => r.{read})"
        if what == "maybe":
            if inner in self.WHOLE:
                return "Values<long>", "Values<long>()"
            base = self.inside(inner)
            own, read = self.rows(inner, near)
            if inner in {"f32", "f64", "Vec3"} or (base[0] == "array" and base[1] in {"f32", "f64"}):
                return own, read
            return f"Known<{own}>", f"Known(static r => r.{read})"
        if what == "array":
            if vector := self.VECTORS.get((inner, count)):
                return f"Values<{vector}>", f"Values<{vector}>()"
            own, read = self.rows(inner, near)
            if own.startswith("Values<") or own == "Names":
                return own, read
            return f"Rows<{own}>", f"Rows(static r => r.{read})"
        if inner == "Vec3":
            return "Values<Vector3>", "Values<Vector3>()"
        if inner in self.WHOLE | self.REAL | {"bool"}:
            own = f"Values<{self.ARRAYS.get(inner, 'long')}>"
            return own, f"{own}()"
        if inner == "String":
            return "string[]", "List(static r => r.Text())"
        if inner == "Mesh":
            return "Mesh[]", "List(static r => r.Mesh())"
        if inner == "Mat4":
            return "Matrix4x4[]", "List(static r => r.One<Matrix4x4>())"
        if self.is_name(inner, near):
            return "Names", "Names()"
        self.many.add((inner, self.engine.find(inner, near)[1]))
        return f"{inner}Rows", f"Own(static r => new {inner}Rows(r))"

    def together(self, kind: str) -> int:
        """How many numbers of an array belong to one thing of the type."""
        what, inner, count = self.inside(kind)
        if what != "array" or (inner, count) in self.VECTORS:
            return 1
        return count * self.together(inner)

    def fields(self, name: str, module: str) -> list[tuple[str, str]]:
        what, _ = self.engine.find(name, module)
        if what == "struct":
            return [(f, kind) for f, kind in self.engine.structs[name][module] if tells(self.engine, kind)]
        return [(f, f"Option<{kind}>") for f, (kind, _) in columns_of(self.engine, self.engine.enums[name][module]).items()]

    def made(self, name: str, module: str, is_many: bool) -> str:
        own = name + "Rows" if is_many else name
        reads = declared = ""
        if self.engine.find(name, module)[0] == "enum":
            kind, read = ("Names", "Names()") if is_many else ("string", "Text()")
            reads += f'            Kind = from.Field("kind").{read};\n'
            declared += f"        /// <summary>Which of its kinds this is. That decides which fields are there.</summary>\n        public {kind} Kind {{ get; }}\n"
        for field, kind in self.fields(name, module):
            shown, read = self.rows(kind, module) if is_many else self.one(kind, module)
            title = "".join(part[:1].upper() + part[1:] for part in field.split("_"))
            title = title + "Value" if title in (own, "Type") else title
            reads += f'            {title} = from.Field("{field}").{read};\n'
            count = self.together(self.inside(kind)[1] if self.inside(kind)[0] == "maybe" else kind) if is_many else 1
            if not is_many and self.inside(kind)[0] in ("list", "array"):
                count = self.together(self.inside(kind)[1])
            note = f" {count} for each one." if count > 1 else ""
            declared += f"        /// <summary><c>{field}</c>.{note}</summary>\n        public {shown} {title} {{ get; }}\n"
        about = f"Many <c>{name}</c> of the Rust library, with an array for each field." if is_many else f"<c>{name}</c> of the Rust library."
        is_told = not is_many or f"Vec<{name}>" in ROOTS
        base, up = (" : Report", f' : base("{own}")') if is_told else ("", "")
        return f"""
    /// <summary>{about}</summary>
    public sealed class {own}{base}
    {{
        internal {own}(Reader from){up}
        {{
{reads}        }}

{declared}    }}
"""

    def written(self, types: list[tuple[str, str]]) -> str:
        real = [(name, module) for name, module in types if not self.is_name(name, module)]
        text = "".join(self.made(name, module, False) for name, module in real)
        for root in ROOTS:
            self.one(root, "")
        done: set[tuple[str, str]] = set()
        while todo := sorted(self.many - done):
            text += "".join(self.made(name, module, True) for name, module in todo)
            done.update(todo)
        known = ""
        for root in ROOTS:
            shown, read = self.one(root, "")
            name = {"Rows<": "Rows", "Known": "Known"}.get(shown[:5], shown)
            known += f'                case "{name}": return from.{read};\n'
        return f"""// <auto-generated>
// Written by `packages/python/scripts/reports.py` from the engine's source.
// </auto-generated>
#nullable enable
using System.Numerics;

namespace Crater.Reports
{{
    public abstract partial class Report
    {{
        private static Report? Made(string type, Reader from)
        {{
            switch (type)
            {{
{known}                default: return null;
            }}
        }}
    }}
{text}}}
"""


HEAD = """//! Written by `packages/python/scripts/reports.py` from the engine's source.
#![allow(deprecated, irrefutable_let_patterns)]
use super::{Tell, Told, names, number_names, report};

"""


def main() -> None:
    types, lists, sharp = written(Engine())
    done = subprocess.run(
        ["rustfmt", "--edition", "2024"],
        input=HEAD + types + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    fields = json.dumps({name: " ".join(own) for name, own in lists.items()}, indent=1) + "\n"
    for path, text in (TARGET, done.stdout), (FIELDS, fields), (SHARP, sharp):
        if "--check" not in sys.argv:
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != text:
            sys.exit(f"{path.name} is old: run scripts/reports.py")


if __name__ == "__main__":
    main()
