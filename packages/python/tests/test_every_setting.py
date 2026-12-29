"""Every setting of every operation changes the result, or stops with an error
where it should. The GPU does the same, or says that it cannot."""

import inspect

import numpy as np
import pytest
from cases import AT, CASES, CLOUD, CROSSED, HEIGHTS, LUMP, POINTS, SHEET, SMALL, SQUARE, A, call
from shapes import box, dressed_torus, moved, without
from test_every_operation import TOLERANCE, alike, settle

import crater


def of(mesh, **channels):
    return crater.Mesh(mesh.positions, mesh.indices, **channels)


noise = np.random.default_rng(5)
B = box()
SIDE = np.arange(12) // 2
FLAT = of(crater.plane(width=2, depth=2, segments=8))
SMOOTH = of(A, normals=crater.vertex_normals(A))
SMOOTH_FLAT = of(FLAT, normals=crater.vertex_normals(FLAT))
ROUGH = crater.Mesh(A.positions + noise.normal(scale=0.03, size=A.positions.shape), A.indices)
OPEN_BOX = without(B, [0, 1])
BESIDE = (B, moved(1.0001))
TOUCHING = (B, moved(1))
OVERLAID = (B, moved(0.5, 0.2))
# Its top lies on the bottom of the other box.
ON_TOP = (B, moved(0.5, 1))
NEARLY = (B, moved(0.5, 1.0001))
NESTED = crater.merge([B, box(0.5)]).mesh
CORNERS = crater.merge([B, (B, moved(1, 1, 1))]).mesh
STACKED = crater.merge([B, TOUCHING]).mesh
NEAR = crater.merge([B, BESIDE]).mesh
WITH_SHEET = crater.merge([B, (FLAT, moved(4))]).mesh
INSIDE_OUT = crater.flip(B)
# Folded flat, so the two normals along the fold cancel each other out.
SANDWICH = crater.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0.5, 0]], [[0, 1, 2], [0, 2, 3]])
# A flat triangle joins two loose ones.
BRIDGE = crater.Mesh(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0]], [[0, 1, 2], [1, 3, 4], [3, 4, 5]]
)
TWINS = crater.Mesh(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, -1, 0], [1, 0, 0], [7, 7, 7]],
    [[0, 1, 2], [3, 4, 5], [0, 1, 2], [0, 2, 1]],
    uvs=[[0, 0]] * 3 + [[1, 1]] * 4,
)
SPOILED = np.array(LUMP.transformed(moved(0.05, 0.02)).positions)
SPOILED[::10, 0] += 0.4
# Without this, some points are as near to one side as to the other.
SPOILED += noise.normal(scale=1e-3, size=SPOILED.shape)
SHIFTED = LUMP.transformed(moved(0.05, 0.02))
BIGGER = LUMP.transformed(moved(scale=1.1))
MIRRORED = POINTS * [-1, 1, 1] * [1, 0.7, 0.4] + (POINTS[:, :1] > 0.5) * 0.2
CLUMPED = np.vstack([CLOUD, [[1.6, 1.6, 1.6]], CLOUD[:9] * 0.05 + 3])
MATERIALS = np.arange(12, dtype=np.uint32) % 2
CURVED = np.where(np.arange(12) < 2, 5.0, 0.0)
RAYS = (CLOUD * 2, -CLOUD)
CORNER_CASE = (
    FLAT,
    [0, 8, 72, 80],
    np.asarray(FLAT.positions)[[0, 8, 72, 80]] + [[0, 0.5, 0], [0, 0, 0], [0, 0, 0], [0, 0.2, 0]],
)
ROUND = of(crater.sphere(segments=24, rings=12))
LINE = ((SMALL, AT),)
STOPS = "stops"

near = {
    "tolerance": (dict(tolerance=0.01),),
    "relative_tolerance": (dict(relative_tolerance=0.01),),
}
exact_only = {"stop_on_crossing": (dict(stop_on_crossing=True), (NEAR, 0.1), {}, STOPS)}


def meeting(*args, flat="all", flat_args=None):
    return {
        **{name: (options, args) for name, (options,) in near.items()},
        "flat": (dict(flat="ignore"), flat_args or args, dict(flat=flat)),
    }


def by(**settings):
    """Settings that only need another value."""
    return {name: ({name: value},) for name, value in settings.items()}


LIMITS = {"limits": (dict(limits=1e-9), None, {}, STOPS)}

FAIR = dict(method="points", robust="none", share=1)
LOOSE = dict(method="scaled", robust="none", share=1)

# Per setting: the options, other arguments than in CASES, what to compare with,
# and whether it stops.
SETTINGS: dict[str, dict[str, tuple]] = {
    "boolean_chain": {
        "allow_open": (dict(allow_open=True), (SHEET, [("subtract", (SMALL, AT))]), None),
        **LIMITS,
    },
    "field_boolean": {
        **by(resolution=32),
        "allow_open": (dict(allow_open=True), ("subtract", SHEET, (SMALL, AT)), None),
        "sheets": (dict(sheets="first"), ("subtract", FLAT, B), None),
    },
    "split": {
        **by(cap=False),
        "cap_material": (dict(cap_material=7), (dressed_torus(), (0, 0, 0.1), (0, 0, 1))),
        "tolerance": (dict(tolerance=0.05), (ROUGH, (0, 0, 0), (0, 0, 1)), dict(cap=False)),
    },
    "remesh": {
        **by(iterations=1, protect=[0, 40], split_above=2.0, collapse_below=0.4, max_turn=5.0, strength=0.1),
        "sharp_angle": (dict(sharp_angle=100), (B, 0.3)),
        "keep_borders": (dict(keep_borders=False), (FLAT, 0.17)),
        "regions": (dict(regions=(FLAT.positions[FLAT.indices[:, 0], 0] > 0).astype(np.uint32)), (FLAT, 0.17)),
        "creases": (dict(creases="ignore"), (B, 0.3)),
        "flips": (dict(flips="free"), (ROUGH, 0.2)),
        **LIMITS,
    },
    "subdivide": {
        **by(levels=2, smooth=False),
        "keep_borders": (dict(keep_borders=True), (FLAT,)),
        "irregular": (dict(irregular="stop"), (TWINS,), {}, STOPS),
        **LIMITS,
    },
    "offset": {
        "unclear": (dict(unclear="stay"), (SANDWICH, 0.1), None),
        "crossings": (dict(crossings="none"), (NEAR, 0.1)),
        **exact_only,
        "normals": (dict(normals="none"), (SMOOTH, 0.1)),
        **LIMITS,
    },
    "thicken": {
        **by(side="front", wall_material=5),
        "walls": (dict(walls="shared"), (SMOOTH_FLAT, 0.1)),
        "crossings": (dict(crossings="none"), (OPEN_BOX, 3)),
        "stop_on_crossing": (dict(stop_on_crossing=True), (OPEN_BOX, 3), {}, STOPS),
        "normals": (dict(normals="none"), (SMOOTH_FLAT, 0.1)),
        **LIMITS,
    },
    "weld": {
        "distance": (dict(distance=0.2), (A,)),
        "average": (dict(average=True), (TWINS,), dict(distance=1e-3)),
        "duplicates": (dict(duplicates="any"), (TWINS,)),
        "flat_below": (dict(flat_below=0.015), (A,)),
        "keep_unused": (dict(keep_unused=True), (TWINS,)),
    },
    "orient": {"outwards": (dict(outwards=False), (INSIDE_OUT,))},
    "merge": LIMITS,
    "extract": {**by(keep_vertices=True), **LIMITS},
    "deform": {
        name: (options, CORNER_CASE)
        for name, options in dict(
            free=dict(free=[30, 31, 40, 41]),
            weights=dict(weights="length"),
            iterations=dict(iterations=1),
            tolerance=dict(tolerance=0.5),
            absolute_tolerance=dict(absolute_tolerance=100),
        ).items()
    }
    | LIMITS,
    "outer_shell": {
        "fill": (dict(fill="parity"), (NESTED,)),
        "limits": (dict(limits=1e-9), None, dict(fill="winding"), STOPS),
    },
    "separate": {"connected_by": (dict(connected_by="corners"), (CORNERS,))},
    "components": {"connected_by": (dict(connected_by="corners"), (CORNERS,))},
    "volumes": {
        "open": (dict(open="stop"), (WITH_SHEET,), {}, STOPS),
        "outside": (dict(outside=True),),
        "keep_stacks": (dict(keep_stacks=True), (STACKED,)),
        **LIMITS,
    },
    "isobands": LIMITS,
    "imprint": {**meeting(B, BESIDE, flat_args=(B, OVERLAID)), **LIMITS},
    "self_imprint": {
        **meeting(NEAR, flat_args=(crater.merge([B, OVERLAID]).mesh,)),
        **LIMITS,
    },
    "measure": {
        "crossings": (dict(crossings=True), (CROSSED,)),
        "limits": (dict(limits=1e-9), None, dict(crossings=True), STOPS),
    },
    "segment": {
        "angle": (dict(angle=100),),
        "materials": (dict(materials=True), (of(B, materials=MATERIALS),)),
        "groups": (dict(groups=SIDE % 2), None, dict(angle=100)),
        "curvature": (dict(curvature=CURVED, curvature_step=1), None, dict(angle=100)),
        "curvature_step": (dict(curvature_step=1), None, dict(angle=100, curvature=CURVED, curvature_step=10)),
        "normal_angle": (dict(normal_angle=5), (SMOOTH,), dict(angle=100)),
        **LIMITS,
    },
    "segment_from": {
        "labels": (dict(labels=[7, 9]),),
        "rest": (dict(rest=True),),
        "angle": (dict(angle=100),),
        "materials": (dict(materials=True), (of(B, materials=MATERIALS), [0]), dict(angle=100)),
        "groups": (dict(groups=SIDE % 2), None, dict(angle=100)),
        "curvature": (dict(curvature=CURVED, curvature_step=1), None, dict(angle=100)),
        "curvature_step": (dict(curvature_step=1), None, dict(angle=100, curvature=CURVED, curvature_step=10)),
        "normal_angle": (dict(normal_angle=5), (SMOOTH, [0]), dict(angle=100)),
        **LIMITS,
    },
    "curvature": {**by(areas="barycentric", details=False), "flat_below": (dict(flat_below=100),)},
    "curvature_directions": {
        "rings": (dict(rings=2), (ROUGH,)),
        "areas": (dict(areas="barycentric"), (ROUGH,)),
        "round_below": (dict(round_below=10), (ROUGH,)),
        **LIMITS,
    },
    "geodesic_distances": {
        **by(exact=True, edges_only=True),
        "flat": (dict(flat="skip"), (BRIDGE, [0]), dict(edges_only=True)),
    },
    "geodesic_path": {
        "exact": (dict(exact=True), (FLAT, 0, 50)),
        "edges_only": (dict(edges_only=True), (FLAT, 3, 50)),
        "flat": (dict(flat="skip"), (BRIDGE, 0, 4), dict(edges_only=True)),
    },
    "nearest_sources": {
        "exact": (dict(exact=True), (ROUGH, [0, 9, 200])),
        "edges_only": (dict(edges_only=True), (ROUGH, [0, 9, 200])),
        "flat": (dict(flat="skip"), (BRIDGE, [0]), dict(edges_only=True)),
    },
    "collisions": meeting(B, BESIDE, flat="touch", flat_args=(B, TOUCHING)),
    "contacts": {"only_first": (dict(only_first=True),), **meeting(B, BESIDE, flat="touch", flat_args=(B, TOUCHING))},
    "self_collisions": {
        "skip": (dict(skip="none"),),
        **meeting(NEAR, flat="touch", flat_args=(crater.merge([B, ON_TOP]).mesh,)),
    },
    "intersection_lines": {**meeting(B, NEARLY, flat_args=(B, ON_TOP)), **LIMITS},
    "self_intersection_lines": {
        "skip": (dict(skip="none"),),
        **meeting(crater.merge([B, NEARLY]).mesh, flat_args=(crater.merge([B, ON_TOP]).mesh,)),
        **LIMITS,
    },
    "intersection_network": {**meeting([B, BESIDE], flat_args=([B, OVERLAID],)), **LIMITS},
    "distance": {
        "tolerance": (dict(tolerance=0.01), (B, BESIDE)),
        "exact": (dict(exact=True), (A, (LUMP, moved(2.3, 0.4, 0.1)))),
        **LIMITS,
    },
    "compare": {**by(detail=0), "one_way": (dict(one_way=True),), **LIMITS},
    "align": {
        **{
            name: (options, (SPOILED, LUMP), FAIR)
            for name, options in dict(
                method=dict(method="scaled"),
                iterations=dict(iterations=1),
                share=dict(share=0.8),
                max_distance=dict(max_distance=0.1),
                samples=dict(samples=50),
                robust=dict(robust="tukey", robust_size=0.05),
                min_move=dict(min_move=1.0, min_turn=180.0, stop_below=1.0),
                min_turn=dict(min_move=1.0, min_turn=180.0, stop_below=1.0),
                stop_below=dict(stop_below=1.0, min_move=1.0, min_turn=180.0),
                start=dict(start=moved(0.3), iterations=1),
            ).items()
        },
        "robust_size": (dict(robust_size=0.01), (SPOILED, LUMP), dict(robust="huber", robust_size=0.5, iterations=2)),
        "normals": (dict(normals="smooth"), (SPOILED, of(LUMP, normals=crater.vertex_normals(LUMP))), dict(iterations=1, normals="flat")),
        "damping": (dict(damping=1e3), None, dict(iterations=2)),
        "min_scale": (dict(min_scale=2), (BIGGER, LUMP), LOOSE, STOPS),
        "max_scale": (dict(max_scale=0.5), (BIGGER, LUMP), LOOSE, STOPS),
        "scale_limit": (dict(scale_limit="clamp"), (BIGGER, LUMP), None),
        "min_scale_step": (dict(min_scale_step=1.0, min_move=1.0, min_turn=180.0, stop_below=1.0), (BIGGER, LUMP), LOOSE),
        "min_correlation": (dict(min_correlation=0.99999), (SPOILED, LUMP), LOOSE, STOPS),
        "max_turn_step": (dict(max_turn_step=1e-6), (SPOILED, LUMP), {}, STOPS),
        "max_move_step": (dict(max_move_step=1e-6), (SPOILED, LUMP), {}, STOPS),
        "rank": (dict(rank=0.9999), None, {}, STOPS),
        "min_points": (dict(min_points=100000), None, {}, STOPS),
        "degenerate": (dict(degenerate=0.9999), (SHIFTED, LUMP), FAIR, STOPS),
        "limits": (dict(limits=1e-9), None, {}, STOPS),
    },
    "sharp_edges": by(angle=100),
    "feature_lines": {
        "kind": (dict(kind="materials"), (of(B, materials=MATERIALS),)),
        "angle": (dict(angle=100),),
    },
    "vertex_neighbors": {
        **by(rings=1, only=True, include_self=True),
        "distance": (dict(distance=0.4), None, dict(rings=1)),
        **LIMITS,
    },
    "isolines": {
        "tolerance": (dict(tolerance=1e-2), (A, HEIGHTS, [HEIGHTS[40] + 1e-3])),
        "flat_edges": (dict(flat_edges=True), (FLAT, np.zeros(81), [0])),
        **LIMITS,
    },
    "slice": {
        "tolerance": (dict(tolerance=0.05), (ROUGH, (0, 0, 0), (0, 0, 1))),
        "flat_edges": (dict(flat_edges=True), (B, (0, 0, 0.5), (0, 0, 1))),
    },
    "slice_layers": {
        "tolerance": (dict(tolerance=0.05), (ROUGH, [(0, 0, 0)], (0, 0, 1))),
        "flat_edges": (dict(flat_edges=True), (B, [(0, 0, 0.5)], (0, 0, 1))),
    },
    "vertex_normals": {"weights": (dict(weights="equal"), (LUMP,))},
    "sample_surface": {
        **by(seed=1, pattern="halton", min_distance=0.3),
        "attempts": (dict(attempts=1), None, dict(min_distance=0.3, attempts=30)),
        "exact_count": (dict(exact_count=True), None, dict(min_distance=0.9), STOPS),
    },
    "raycast": by(max_distance=0.5),
    "raycast_all": by(max_distance=0.5),
    "contains": {"sheet": (dict(sheet=True), (FLAT, CLOUD))},
    "locate": {"sheet": (dict(sheet=True), (FLAT, CLOUD, 0.01))},
    "signed_distances": {"sheet": (dict(sheet=True), (FLAT, CLOUD))},
    "distance_field": {**by(size=5, padding=1.0, signed=False, triangles=False), **LIMITS},
    "box": by(width=2, height=2, depth=2),
    "sphere": by(radius=2, segments=8, rings=8),
    "plane": by(width=2, depth=2, segments=3, depth_segments=3),
    "cylinder": by(radius=2, height=2, segments=8, height_segments=2, caps=False),
    "cone": by(radius=2, top_radius=0.5, height=2, segments=8, height_segments=2, caps=False),
    "capsule": by(radius=2, height=2, segments=8, rings=4, height_segments=2),
    "torus": by(radius=2, tube=0.2, segments=8, tube_segments=8),
    "tube": by(radius=0.2, segments=5, closed=True, caps=False),
    "extrude": by(height=2, caps=False),
    "revolve": by(segments=8, caps=False),
    "convex_hull": {
        "invalid": (dict(invalid="skip"), (np.vstack([CLOUD, [[np.nan] * 3]]),), None),
        "duplicates": (dict(duplicates="stop"), (np.vstack([CLOUD, CLOUD[:2]]),), {}, STOPS),
    },
    "convex_hull_2d": {
        "invalid": (dict(invalid="skip"), (np.vstack([CLOUD[:, :2], [[np.nan] * 2]]),), None),
        "duplicates": (dict(duplicates="stop"), (np.vstack([CLOUD, CLOUD[:2]])[:, :2],), {}, STOPS),
    },
    "minkowski_sum": LIMITS,
    "minkowski_difference": LIMITS,
    "level_set": {**by(level=0.2), **LIMITS},
    "reconstruct": {
        **by(resolution=8, neighbors=4, falloff=0.5, padding=1.0, level=0.05, details=True),
        "radius": (dict(radius=0.3),),
        "duplicates": (dict(duplicates="stop"), (np.vstack([POINTS, POINTS[:2]]),) * 2, {}, STOPS),
        "degenerate_scale": (dict(degenerate_scale=3), ([[0, 0, 0]], [[0, 1, 0]])),
        **LIMITS,
    },
    "from_polygons": {
        "method": (dict(method="fan"), ([(0, 0, 0), (1, 0, 0), (1.5, 0.5, 0), (1, 1, 0), (0, 1, 0)], [5], [0, 1, 2, 3, 4])),
        "bent": (dict(bent=False), ([(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0)], [4], [0, 1, 2, 3]), {}, STOPS),
        "max_dent": (dict(max_dent=0.5), ([(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0)], [4], [0, 1, 2, 3]), None, None, dict(bent=False)),
        "recenter": (dict(recenter=True), ([(1e4, 0, 0), (1e4 + 1, 0, 0), (1e4 + 1, 1, 0), (1e4, 1.3, 0)], [4], [0, 1, 2, 3])),
        **LIMITS,
    },
    "triangulate": {
        "min_angle": (dict(min_angle=30), ([(0, 0), (10, 0), (10, 1), (0, 1)],), dict(min_angle=1, lines=None)),
        "max_area": (dict(max_area=0.2), (SQUARE,)),
        "lines": (dict(lines=[[(1, 1), (3, 2)]]), (SQUARE,)),
        "max_points": (dict(max_points=1), (SQUARE,), dict(max_area=0.1)),
        "strict": (dict(strict=True, max_points=1), (SQUARE,), dict(max_area=0.1), STOPS),
        **LIMITS,
    },
    "triangulate_points": {
        "duplicates": (dict(duplicates="stop"), (np.vstack([CLOUD, CLOUD[:2]])[:, :2],), {}, STOPS),
        **LIMITS,
    },
    "oriented_box": {
        "tight": (dict(tight=True), (CLOUD,)),
        "limits": (dict(limits=1e-9), (CLOUD,), dict(tight=True), STOPS),
    },
    "point_neighbors": {
        **by(queries=CLOUD[:5] + 0.1, count=2, distance=0.4),
    },
    "estimate_normals": {
        **by(neighbors=5),
        "away_from": (dict(away_from=(0, 5, 0)),),
        "towards": (dict(away_from=None, towards=(0, 0, 0)),),
        "unoriented": (dict(unoriented=True, away_from=None), (POINTS,), dict(away_from=None)),
    },
    "downsample": {**by(keep_point="first", origin=(0.2, 0.2, 0.2)), **LIMITS},
    "unique_points": {
        "normals": (dict(normals=np.vstack([CLOUD, -CLOUD[:9]])),),
        "normal_angle": (dict(normal_angle=180), None, dict(normals=np.vstack([CLOUD, -CLOUD[:9]]))),
        **LIMITS,
    },
    "outliers": {"neighbors": (dict(neighbors=3), (CLUMPED,)),
        "deviations": (dict(deviations=0.2), (np.vstack([CLOUD, [[1.8, 1.8, 1.8]]]),), dict(neighbors=3)),
        "distance": (dict(distance=0.5),), **LIMITS},
    "compare_points": {**by(share=0.5, max_distance=0.1, samples=9, pairs=False), **LIMITS},
    "align_points": {
        **{
            name: (options, (SPOILED, LUMP), dict(iterations=3))
            for name, options in dict(
                method=dict(method="boxes"),
                iterations=dict(iterations=1),
                neighbors=dict(neighbors=2),
                softness=dict(softness=0.5),
                share=dict(share=0.7),
                max_distance=dict(max_distance=0.1),
                samples=dict(samples=60),
                robust=dict(robust="tukey"),
                robust_size=dict(robust="huber", robust_size=0.01),
            ).items()
        },
        "start": (dict(start=moved(0.1), method="soft"), None, dict(iterations=1, method="soft")),
        "scale": (dict(scale=True), (BIGGER, LUMP), dict(method="boxes")),
        "min_scale": (dict(min_scale=1.5), (BIGGER, LUMP), dict(scale=True, method="boxes"), STOPS),
        "max_scale": (dict(max_scale=0.5), (BIGGER, LUMP), dict(scale=True, method="boxes"), STOPS),
        "min_points": (dict(min_points=100000), None, {}, STOPS),
        **{
            name: (dict(min_move=1.0, min_turn=180.0, stop_below=1.0), None, dict(method="soft"))
            for name in ("min_move", "min_turn", "stop_below")
        },
        "degenerate": (dict(degenerate=0.9999), None, {}, STOPS),
        **LIMITS,
    },
    "fit_points": {
        "weights": (dict(weights=np.arange(60) + 1.0), (CLOUD, CLOUD * [1, 1.2, 1])),
        "scale": (dict(scale=True), (CLOUD, CLOUD * 2)),
        "min_scale": (dict(min_scale=3), (CLOUD, CLOUD * 2), dict(scale=True), STOPS),
        "max_scale": (dict(max_scale=0.5), (CLOUD, CLOUD * 2), dict(scale=True), STOPS),
        "scale_limit": (dict(scale_limit="clamp"), (CLOUD, CLOUD * 2), None, None, dict(scale=True, min_scale=3)),
        "min_correlation": (dict(min_correlation=0.99), (CLOUD, CLOUD[::-1]), dict(scale=True, allow_mirrored=True), STOPS),
        "degenerate": (dict(degenerate=0.9999), None, {}, STOPS),
        "allow_mirrored": (dict(allow_mirrored=True), (LUMP.positions, MIRRORED), None),
        "limits": (dict(limits=1e-9), None, dict(scale=True), STOPS),
    },
}  # fmt: skip
SETTINGS["align"]["scale_limit"] = (
    dict(scale_limit="clamp"), (BIGGER, LUMP), None, None, dict(LOOSE, min_scale=1.2, iterations=1)
)  # fmt: skip

# No input here shows a difference, but a wrong value is an error, so they do arrive in the engine.
HIDDEN = {
    "boolean_chain": dict(tolerance=-1, relative_tolerance=-1, flat="x"),
    "outer_shell": dict(tolerance=-1, relative_tolerance=-1, flat="x"),
    "self_imprint": dict(skip="x"),
    "align": dict(allow_mirrored="x"),
    "align_points": dict(allow_mirrored="x"),
}

# Tested with more care in test_operations.py and test_mesh.py.
ELSEWHERE = {"subtract", "union", "intersect", "repair", "simplify", "smooth", "read_mesh", "write_mesh"}
EVERYWHERE = {"reject", "crease_angle"}
ALL = [(name, setting) for name, settings in SETTINGS.items() for setting in settings]


def test_the_list_is_complete():
    for name in crater.__all__:
        function = getattr(crater, name)
        if name in ELSEWHERE or not name.islower() or not inspect.isfunction(function):
            continue
        parameters = inspect.signature(function).parameters.values()
        optional = {p.name for p in parameters if p.default is not p.empty} - EVERYWHERE
        if name == "triangulate":
            optional -= {"holes"}
        assert optional == {*SETTINGS.get(name, {}), *HIDDEN.get(name, {})}, name


@pytest.mark.parametrize(("name", "setting"), [(n, s) for n, wrong in HIDDEN.items() for s in wrong])
def test_hidden_setting(name, setting):
    more = {"outer_shell": dict(fill="winding")}.get(name, {})
    good = {"skip": "none", "flat": "all", "allow_mirrored": True}.get(setting, 1e-9)
    call(crater, name, **more, **{setting: good})
    with pytest.raises((crater.CraterError, ValueError, TypeError)):
        call(crater, name, **more, **{setting: HIDDEN[name][setting]})


def equal(a, b) -> bool:
    try:
        alike(a, b, "", 0)
    except (AssertionError, TypeError, AttributeError, ValueError):
        return False
    return True


@pytest.mark.parametrize(("name", "setting"), ALL, ids=str)
def test_setting(gpu, name, setting):
    entry = SETTINGS[name][setting]
    change, args, usual, stops, more = (*entry, *(None, {}, None, {})[len(entry) - 1 :])
    own, options = CASES[name]
    args = own if args is None else args
    options = {**options, **more}

    def run(where, **settings):
        return getattr(where, name)(*args, **{**options, **settings})

    errors = crater.CraterError, ValueError
    if usual is None:
        # It is an error without the setting.
        with pytest.raises(errors):
            run(crater)
        usual = {}
    elif stops:
        run(crater, **usual)
    if stops:
        with pytest.raises(errors):
            run(crater, **{**usual, **change})
        if hasattr(crater.Gpu, name) and (name, setting) != ("boolean_chain", "limits"):
            with pytest.raises(errors):
                run(gpu, **{**usual, **change})
        return
    result = run(crater, **{**usual, **change})
    if entry[2:3] != (None,):
        assert not equal(run(crater, **usual), result), "it changes nothing"
    if hasattr(crater.Gpu, name):
        try:
            other = run(gpu, **{**usual, **change})
        except errors as error:
            assert "CPU only" in str(error), error
            return
        if args is own:
            settle(result, other, name)
        alike(result, other, name, max(TOLERANCE.get(name, 0), 1e-5))
