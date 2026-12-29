"""Writes crates/crater-bind/src/reports/types.rs, which knows every field of the engine's reports,
and the same list for the tests.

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
FIELDS = pathlib.Path(__file__).parents[1] / "tests/reports.json"
# What the caller passed, and things that only the engine itself can use.
SKIP = re.compile(
    r"(Options|Options64|Limits|Limits64|Fingerprint|MeshAttributes|Semantics)$|^(GpuMeshDevice)$"
)
# What the operations hand over with `note!`. Everything inside follows from these.
ROOTS = """
    ArrangedBooleanChainReport BinaryMeshArrangement BooleanResult ClosedMesh ClosestPoint CollisionResult ConsolidatedPoint
    ConvexHull2d ConvexHull3d ConvexMinkowskiResult DelaunayPointSetTriangulation DirectedSurfaceFidelity
    DistanceMapReport DomainShell DownsampledPoint EulerCharacteristic ExactGeodesicPath FaceDomainLabels GeodesicPath
    GeodesicTopology GpuMeshCopyMaps GpuPointToPlaneIcpResult GpuRigidIcpReport
    GpuEstimatedNormal GpuSurfaceFidelity GpuSegmentationPartition GpuSimilarityIcpReport GpuSmoothedPositions
    GpuStatisticalOutliers IsotropicRemeshReport LevelSetMesh MeshCleanupReport MeshConcatenationMaps
    MeshConditioningReport64 MeshCurvature MeshDeformationReport MeshDomainDiagnostics MeshExportReport MeshFeatures
    MeshFrame64 MeshImportReport MeshIntersection MeshMeasurements MeshOffsetReport MeshPrincipalCurvatureDirections
    MeshProximity MeshReindexMaps MeshRepairDiagnostics MeshRepairReport MeshSegmentation MeshSimplifyReport
    MeshSmoothingReport MeshSubdivisionReport MultiContourResult NaryMeshIntersection NormalEstimationReport
    ObbCoarseAlignmentResult OrientationReport OrientedBox OuterShellReport PlanarTriangulation PlaneSplit
    PointCloudReconstructionProvenance PointCloudReconstructionReport PointCloudStatistics PointStatistics
    PointToPlaneIcpResult PolygonTriangleProvenance PolygonTriangulation3dReport RadiusOutlierClassification RayHit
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


def written(engine: Engine) -> tuple[str, dict[str, list[str]]]:
    """The Rust code, and the fields of each report for the tests."""
    done: dict[tuple[str, str], str] = {}
    lists: dict[str, set[str]] = {}
    todo = [(name, "") for name in ROOTS]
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
    gpu = '#[cfg(feature = "gpu")]\n'
    text = "\n".join(
        (gpu if module.startswith("gpu") else "") + done[name, module] for name, module in sorted(done)
    )
    return text, {name: sorted(lists[name]) for name in sorted(lists)}


def choice(engine: Engine, name: str, path: str, variants: list) -> str:
    """An enum whose variants hold something: its kind, and a column for each thing."""
    kinds = {}
    for variant, fields in variants:
        for field, kind in fields:
            if tells(engine, kind):
                own = snake(variant) if field == "0" else field
                kinds.setdefault(own, set()).add(kind)
    columns: dict[str, list[str]] = {}
    for variant, fields in variants:
        for field, kind in fields:
            if not tells(engine, kind):
                continue
            own = snake(variant) if field == "0" else field
            if len(kinds[own]) > 1:
                own = f"{snake(variant)}_{own}"
            pattern = (
                f"Self::{variant}(value)" if field == "0" else f"Self::{variant} {{ {field}: value, .. }}"
            )
            columns.setdefault(own, []).append(pattern)
    arms = "".join(f'Self::{v} {{ .. }} => "{snake(v)}",' for v, _ in variants)
    names = ", ".join(f'"{snake(v)}"' for v, _ in variants)
    one = many = ""
    for own, patterns in columns.items():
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
        Told::Report("{name}", all)
    }}
}}"""


HEAD = """//! Written by `packages/python/scripts/reports.py` from the engine's source.
#![allow(deprecated, irrefutable_let_patterns)]
use super::{Tell, Told, names, number_names, report};

"""


def main() -> None:
    types, lists = written(Engine())
    done = subprocess.run(
        ["rustfmt", "--edition", "2024"],
        input=HEAD + types + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    fields = json.dumps({name: " ".join(own) for name, own in lists.items()}, indent=1) + "\n"
    for path, text in (TARGET, done.stdout), (FIELDS, fields):
        if "--check" not in sys.argv:
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != text:
            sys.exit(f"{path.name} is old: run scripts/reports.py")


if __name__ == "__main__":
    main()
