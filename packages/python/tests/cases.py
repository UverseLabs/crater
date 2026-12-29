"""One call of every operation, for the tests that look at all of them."""

import numpy as np
from shapes import ball, box, dressed_torus, moved, torus, without

import crater

A = ball(3)
RING = torus()
SHEET = without(A, range(9))
SMALL = ball(3, 0.45)
AT = moved(0.8, 0.13, 0.07)
HEIGHTS = A.positions[:, 2].astype(float)
CLOUD = np.random.default_rng(1).uniform(-1.3, 1.3, (60, 3)).astype(np.float32)
POINTS = np.asarray(A.positions)
CROSSED = crater.merge([A, (SMALL, AT)]).mesh
SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4)]
LUMP = crater.Mesh(POINTS * [1, 0.7, 0.4] + (POINTS[:, :1] > 0.5) * 0.2, A.indices)

CASES: dict[str, tuple[tuple, dict]] = {
    "subtract": ((A, (SMALL, AT)), {}),
    "union": ((A, [(SMALL, AT), (box(0.4), moved(-1))]), {}),
    "intersect": ((A, (SMALL, AT)), {}),
    "boolean_chain": ((A, [("subtract", (SMALL, AT)), ("union", (box(), moved(-0.7, 0.1, 0.2)))]), {}),
    "field_boolean": (("subtract", A, (SMALL, AT)), {"resolution": 24}),
    "repair": ((SHEET,), {}),
    "simplify": ((A,), {"ratio": 0.5}),
    "smooth": ((A,), {}),
    "remesh": ((A, 0.2), {}),
    "subdivide": ((A,), {}),
    "offset": ((A, 0.05), {}),
    "thicken": ((SHEET, 0.05), {}),
    "weld": ((dressed_torus(),), {}),
    "orient": ((A,), {}),
    "flip": ((A,), {}),
    "merge": (([A, (RING, moved(2))],), {}),
    "extract": ((dressed_torus(), [1, 2, 5]), {}),
    "deform": ((A, [0, 1, 2], POINTS[:3] * 1.2), {}),
    "move_vertices": ((A, POINTS * 2), {}),
    "outer_shell": ((CROSSED,), {}),
    "separate": ((crater.merge([A, (RING, moved(4))]).mesh,), {}),
    "volumes": ((A,), {}),
    "isobands": ((A, HEIGHTS, [-0.5, 0, 0.5]), {}),
    "split": ((A, (0, 0, 0.1), (0, 0, 1)), {}),
    "imprint": ((A, (SMALL, AT)), {}),
    "self_imprint": ((CROSSED,), {}),
    "inspect": ((RING,), {}),
    "measure": ((RING,), {}),
    "components": ((RING,), {}),
    "segment": ((box(),), {}),
    "segment_from": ((box(), [0, 4]), {}),
    "curvature": ((RING,), {"details": True}),
    "curvature_directions": ((RING,), {}),
    "geodesic_distances": ((A, [0]), {}),
    "geodesic_path": ((A, 0, 9), {"exact": False}),
    "nearest_sources": ((A, [0, 9]), {}),
    "collisions": ((A, (SMALL, AT)), {}),
    "contacts": ((A, (SMALL, AT)), {}),
    "self_collisions": ((CROSSED,), {}),
    "intersection_lines": ((A, (SMALL, AT)), {}),
    "self_intersection_lines": ((CROSSED,), {}),
    "intersection_network": (([A, (SMALL, AT), (box(), moved(0.2))],), {}),
    "distance": ((A, (SMALL, moved(3))), {}),
    "compare": ((A, crater.simplify(A, ratio=0.3)), {}),
    "align": ((LUMP.transformed(moved(0.02, 0.01)), LUMP), {}),
    "sharp_edges": ((box(),), {}),
    "feature_lines": ((box(),), {}),
    "edges": ((A,), {}),
    "triangle_neighbors": ((A,), {}),
    "vertex_neighbors": ((A,), {"rings": 2}),
    "open_edges": ((SHEET,), {}),
    "isolines": ((A, HEIGHTS, [-0.5, 0.5]), {}),
    "slice": ((A, (0, 0, 0.1), (0, 0, 1)), {}),
    "slice_layers": ((A, [(0, 0, 0.1), (0, 0, 0.4)], (0, 0, 1)), {}),
    "vertex_normals": ((A,), {}),
    "face_normals": ((A,), {}),
    "sample_surface": ((A, 100), {}),
    "raycast": ((A, CLOUD * 2, -CLOUD), {}),
    "raycast_all": ((A, CLOUD * 2, -CLOUD), {}),
    "closest_points": ((A, CLOUD), {}),
    "contains": ((A, CLOUD), {}),
    "locate": ((A, CLOUD, 0.01), {}),
    "signed_distances": ((A, CLOUD), {}),
    "winding_numbers": ((A, CLOUD), {}),
    "distance_field": ((A,), {"size": (8, 9, 10), "triangles": True}),
    "box": ((), {}),
    "sphere": ((), {}),
    "plane": ((), {}),
    "cylinder": ((), {}),
    "cone": ((), {}),
    "capsule": ((), {}),
    "torus": ((), {}),
    "tube": (([(0, 0, 0), (0, 1, 0), (1, 2, 0)],), {"radius": 0.1}),
    "extrude": (([(0, 0), (1, 0), (1, 1)],), {}),
    "revolve": (([(1, 0), (2, 1), (1, 2)],), {}),
    "convex_hull": ((CLOUD,), {}),
    "convex_hull_2d": ((CLOUD[:, :2],), {}),
    "minkowski_sum": ((A, box(0.2)), {}),
    "minkowski_difference": ((A, box(0.2)), {}),
    "level_set": ((crater.distance_field(A, size=20),), {}),
    "reconstruct": ((POINTS, POINTS), {"resolution": 16}),
    "from_polygons": (([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [4], [0, 1, 2, 3]), {}),
    "triangulate": ((SQUARE, [[(1, 1), (2, 1), (2, 2)]]), {"min_angle": 20, "lines": [[(3, 1), (3, 3)]]}),
    "triangulate_points": ((CLOUD[:, :2],), {}),
    "oriented_box": ((LUMP,), {}),
    "measure_points": ((CLOUD,), {}),
    "point_neighbors": ((CLOUD,), {"count": 4}),
    "estimate_normals": ((CLOUD,), {"away_from": (0, 0, 0)}),
    "downsample": ((CLOUD, 0.5), {}),
    "unique_points": ((np.vstack([CLOUD, CLOUD[:9]]),), {}),
    "outliers": ((np.vstack([CLOUD, [[9, 9, 9]]]),), {}),
    "compare_points": ((CLOUD, CLOUD + 0.1), {"pairs": True}),
    "align_points": ((LUMP.transformed(moved(0.02, 0.01)), LUMP), {}),
    "fit_points": ((CLOUD, CLOUD + 1), {}),
}


def call(where, name: str, **more):
    args, options = CASES[name]
    return getattr(where, name)(*args, **{**options, **more})
