/* Crater: Booleans, repair and other work on triangle meshes, on the CPU and the GPU.
 *
 * Every function returns a CraterStatus, and crater_last_error() explains it.
 *
 * Crater copies what you pass in. What you get through `out` is yours, and has a
 * function of its own that frees it. Pointers into an object belong to the object.
 * Any thread can use any object, also several at once, but free it only once.
 *
 * Written by cbindgen from crates/crater-c. Change that instead. MIT licensed. */

#ifndef CRATER_H
#define CRATER_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define CRATER_ALIGN_REJECT 1
#define CRATER_ALIGN_CREASE_ANGLE 2
#define CRATER_ALIGN_METHOD 4
#define CRATER_ALIGN_START 8
#define CRATER_ALIGN_ITERATIONS 16
#define CRATER_ALIGN_SHARE 32
#define CRATER_ALIGN_MAX_DISTANCE 64
#define CRATER_ALIGN_SAMPLES 128
#define CRATER_ALIGN_ROBUST 256
#define CRATER_ALIGN_ROBUST_SIZE 512
#define CRATER_ALIGN_NORMALS 1024
#define CRATER_ALIGN_DAMPING 2048
#define CRATER_ALIGN_MIN_SCALE 4096
#define CRATER_ALIGN_MAX_SCALE 8192
#define CRATER_ALIGN_SCALE_LIMIT 16384
#define CRATER_ALIGN_MIN_SCALE_STEP 32768
#define CRATER_ALIGN_MIN_CORRELATION 65536
#define CRATER_ALIGN_MAX_TURN_STEP 131072
#define CRATER_ALIGN_MAX_MOVE_STEP 262144
#define CRATER_ALIGN_RANK 524288
#define CRATER_ALIGN_MIN_POINTS 1048576
#define CRATER_ALIGN_MIN_MOVE 2097152
#define CRATER_ALIGN_MIN_TURN 4194304
#define CRATER_ALIGN_STOP_BELOW 8388608
#define CRATER_ALIGN_DEGENERATE 16777216
#define CRATER_ALIGN_ALLOW_MIRRORED 33554432
#define CRATER_ALIGN_LIMITS 67108864
#define CRATER_ALIGN_POINTS_METHOD 1
#define CRATER_ALIGN_POINTS_START 2
#define CRATER_ALIGN_POINTS_ITERATIONS 4
#define CRATER_ALIGN_POINTS_SCALE 8
#define CRATER_ALIGN_POINTS_NEIGHBORS 16
#define CRATER_ALIGN_POINTS_SOFTNESS 32
#define CRATER_ALIGN_POINTS_SHARE 64
#define CRATER_ALIGN_POINTS_MAX_DISTANCE 128
#define CRATER_ALIGN_POINTS_SAMPLES 256
#define CRATER_ALIGN_POINTS_ROBUST 512
#define CRATER_ALIGN_POINTS_ROBUST_SIZE 1024
#define CRATER_ALIGN_POINTS_MIN_SCALE 2048
#define CRATER_ALIGN_POINTS_MAX_SCALE 4096
#define CRATER_ALIGN_POINTS_MIN_POINTS 8192
#define CRATER_ALIGN_POINTS_MIN_MOVE 16384
#define CRATER_ALIGN_POINTS_MIN_TURN 32768
#define CRATER_ALIGN_POINTS_STOP_BELOW 65536
#define CRATER_ALIGN_POINTS_DEGENERATE 131072
#define CRATER_ALIGN_POINTS_ALLOW_MIRRORED 262144
#define CRATER_ALIGN_POINTS_LIMITS 524288

#define CRATER_BOOLEAN_CHAIN_REJECT 1
#define CRATER_BOOLEAN_CHAIN_CREASE_ANGLE 2
#define CRATER_BOOLEAN_CHAIN_PLACE 4
#define CRATER_BOOLEAN_CHAIN_ALLOW_OPEN 8
#define CRATER_BOOLEAN_CHAIN_TOLERANCE 16
#define CRATER_BOOLEAN_CHAIN_RELATIVE_TOLERANCE 32
#define CRATER_BOOLEAN_CHAIN_FLAT 64
#define CRATER_BOOLEAN_CHAIN_LIMITS 128

#define CRATER_CLOSEST_POINTS_REJECT 1
#define CRATER_CLOSEST_POINTS_CREASE_ANGLE 2

#define CRATER_COLLISIONS_REJECT 1
#define CRATER_COLLISIONS_CREASE_ANGLE 2
#define CRATER_COLLISIONS_PLACES 4
#define CRATER_COLLISIONS_TOLERANCE 8
#define CRATER_COLLISIONS_RELATIVE_TOLERANCE 16
#define CRATER_COLLISIONS_FLAT 32

#define CRATER_COMPARE_REJECT 1
#define CRATER_COMPARE_CREASE_ANGLE 2
#define CRATER_COMPARE_PLACES 4
#define CRATER_COMPARE_DETAIL 8
#define CRATER_COMPARE_ONE_WAY 16
#define CRATER_COMPARE_LIMITS 32
#define CRATER_COMPARE_POINTS_SHARE 1
#define CRATER_COMPARE_POINTS_MAX_DISTANCE 2
#define CRATER_COMPARE_POINTS_SAMPLES 4
#define CRATER_COMPARE_POINTS_PAIRS 8
#define CRATER_COMPARE_POINTS_LIMITS 16

#define CRATER_COMPONENTS_REJECT 1
#define CRATER_COMPONENTS_CREASE_ANGLE 2
#define CRATER_COMPONENTS_CONNECTED_BY 4

#define CRATER_CONTACTS_REJECT 1
#define CRATER_CONTACTS_CREASE_ANGLE 2
#define CRATER_CONTACTS_PLACES 4
#define CRATER_CONTACTS_ONLY_FIRST 8
#define CRATER_CONTACTS_TOLERANCE 16
#define CRATER_CONTACTS_RELATIVE_TOLERANCE 32
#define CRATER_CONTACTS_FLAT 64

#define CRATER_CONTAINS_REJECT 1
#define CRATER_CONTAINS_CREASE_ANGLE 2
#define CRATER_CONTAINS_SHEET 4
#define CRATER_CONVEX_HULL_INVALID 1
#define CRATER_CONVEX_HULL_DUPLICATES 2
#define CRATER_CONVEX_HULL_2D_INVALID 1
#define CRATER_CONVEX_HULL_2D_DUPLICATES 2

#define CRATER_CURVATURE_REJECT 1
#define CRATER_CURVATURE_CREASE_ANGLE 2
#define CRATER_CURVATURE_AREAS 4
#define CRATER_CURVATURE_DETAILS 8
#define CRATER_CURVATURE_FLAT_BELOW 16

#define CRATER_CURVATURE_DIRECTIONS_REJECT 1
#define CRATER_CURVATURE_DIRECTIONS_CREASE_ANGLE 2
#define CRATER_CURVATURE_DIRECTIONS_RINGS 4
#define CRATER_CURVATURE_DIRECTIONS_AREAS 8
#define CRATER_CURVATURE_DIRECTIONS_ROUND_BELOW 16
#define CRATER_CURVATURE_DIRECTIONS_LIMITS 32

#define CRATER_DEFORM_REJECT 1
#define CRATER_DEFORM_CREASE_ANGLE 2
#define CRATER_DEFORM_FREE 4
#define CRATER_DEFORM_WEIGHTS 8
#define CRATER_DEFORM_ITERATIONS 16
#define CRATER_DEFORM_TOLERANCE 32
#define CRATER_DEFORM_ABSOLUTE_TOLERANCE 64
#define CRATER_DEFORM_LIMITS 128

#define CRATER_DISTANCE_REJECT 1
#define CRATER_DISTANCE_CREASE_ANGLE 2
#define CRATER_DISTANCE_PLACES 4
#define CRATER_DISTANCE_TOLERANCE 8
#define CRATER_DISTANCE_EXACT 16
#define CRATER_DISTANCE_LIMITS 32

#define CRATER_DISTANCE_FIELD_REJECT 1
#define CRATER_DISTANCE_FIELD_CREASE_ANGLE 2
#define CRATER_DISTANCE_FIELD_SIZE 4
#define CRATER_DISTANCE_FIELD_PADDING 8
#define CRATER_DISTANCE_FIELD_SIGNED 16
#define CRATER_DISTANCE_FIELD_TRIANGLES 32
#define CRATER_DISTANCE_FIELD_LIMITS 64
#define CRATER_DOWNSAMPLE_KEEP_POINT 1
#define CRATER_DOWNSAMPLE_ORIGIN 2
#define CRATER_DOWNSAMPLE_LIMITS 4

#define CRATER_EDGES_REJECT 1
#define CRATER_EDGES_CREASE_ANGLE 2
#define CRATER_ESTIMATE_NORMALS_NEIGHBORS 1
#define CRATER_ESTIMATE_NORMALS_AWAY_FROM 2
#define CRATER_ESTIMATE_NORMALS_TOWARDS 4
#define CRATER_ESTIMATE_NORMALS_UNORIENTED 8

#define CRATER_EXTRACT_REJECT 1
#define CRATER_EXTRACT_CREASE_ANGLE 2
#define CRATER_EXTRACT_KEEP_VERTICES 4
#define CRATER_EXTRACT_LIMITS 8

#define CRATER_FACE_NORMALS_REJECT 1
#define CRATER_FACE_NORMALS_CREASE_ANGLE 2

#define CRATER_FEATURE_LINES_REJECT 1
#define CRATER_FEATURE_LINES_CREASE_ANGLE 2
#define CRATER_FEATURE_LINES_KIND 4
#define CRATER_FEATURE_LINES_ANGLE 8

#define CRATER_FIELD_BOOLEAN_REJECT 1
#define CRATER_FIELD_BOOLEAN_CREASE_ANGLE 2
#define CRATER_FIELD_BOOLEAN_PLACES 4
#define CRATER_FIELD_BOOLEAN_RESOLUTION 8
#define CRATER_FIELD_BOOLEAN_ALLOW_OPEN 16
#define CRATER_FIELD_BOOLEAN_SHEETS 32
#define CRATER_FIT_POINTS_WEIGHTS 1
#define CRATER_FIT_POINTS_SCALE 2
#define CRATER_FIT_POINTS_MIN_SCALE 4
#define CRATER_FIT_POINTS_MAX_SCALE 8
#define CRATER_FIT_POINTS_SCALE_LIMIT 16
#define CRATER_FIT_POINTS_MIN_CORRELATION 32
#define CRATER_FIT_POINTS_DEGENERATE 64
#define CRATER_FIT_POINTS_ALLOW_MIRRORED 128
#define CRATER_FIT_POINTS_LIMITS 256

#define CRATER_FLIP_REJECT 1
#define CRATER_FLIP_CREASE_ANGLE 2
#define CRATER_FROM_POLYGONS_METHOD 1
#define CRATER_FROM_POLYGONS_BENT 2
#define CRATER_FROM_POLYGONS_MAX_DENT 4
#define CRATER_FROM_POLYGONS_RECENTER 8
#define CRATER_FROM_POLYGONS_LIMITS 16

#define CRATER_GEODESIC_DISTANCES_REJECT 1
#define CRATER_GEODESIC_DISTANCES_CREASE_ANGLE 2
#define CRATER_GEODESIC_DISTANCES_EXACT 4
#define CRATER_GEODESIC_DISTANCES_EDGES_ONLY 8
#define CRATER_GEODESIC_DISTANCES_FLAT 16

#define CRATER_GEODESIC_PATH_REJECT 1
#define CRATER_GEODESIC_PATH_CREASE_ANGLE 2
#define CRATER_GEODESIC_PATH_EXACT 4
#define CRATER_GEODESIC_PATH_EDGES_ONLY 8
#define CRATER_GEODESIC_PATH_FLAT 16

#define CRATER_IMPRINT_REJECT 1
#define CRATER_IMPRINT_CREASE_ANGLE 2
#define CRATER_IMPRINT_PLACES 4
#define CRATER_IMPRINT_TOLERANCE 8
#define CRATER_IMPRINT_RELATIVE_TOLERANCE 16
#define CRATER_IMPRINT_FLAT 32
#define CRATER_IMPRINT_LIMITS 64

#define CRATER_INTERSECT_REJECT 1
#define CRATER_INTERSECT_CREASE_ANGLE 2
#define CRATER_INTERSECT_PLACES 4
#define CRATER_INTERSECT_ALLOW_OPEN 8
#define CRATER_INTERSECT_SHEETS 16

#define CRATER_INTERSECTION_LINES_REJECT 1
#define CRATER_INTERSECTION_LINES_CREASE_ANGLE 2
#define CRATER_INTERSECTION_LINES_PLACES 4
#define CRATER_INTERSECTION_LINES_TOLERANCE 8
#define CRATER_INTERSECTION_LINES_RELATIVE_TOLERANCE 16
#define CRATER_INTERSECTION_LINES_FLAT 32
#define CRATER_INTERSECTION_LINES_LIMITS 64

#define CRATER_INTERSECTION_NETWORK_REJECT 1
#define CRATER_INTERSECTION_NETWORK_CREASE_ANGLE 2
#define CRATER_INTERSECTION_NETWORK_PLACES 4
#define CRATER_INTERSECTION_NETWORK_TOLERANCE 8
#define CRATER_INTERSECTION_NETWORK_RELATIVE_TOLERANCE 16
#define CRATER_INTERSECTION_NETWORK_FLAT 32
#define CRATER_INTERSECTION_NETWORK_LIMITS 64

#define CRATER_ISOBANDS_REJECT 1
#define CRATER_ISOBANDS_CREASE_ANGLE 2
#define CRATER_ISOBANDS_LIMITS 4

#define CRATER_ISOLINES_REJECT 1
#define CRATER_ISOLINES_CREASE_ANGLE 2
#define CRATER_ISOLINES_TOLERANCE 4
#define CRATER_ISOLINES_FLAT_EDGES 8
#define CRATER_ISOLINES_LIMITS 16
#define CRATER_LEVEL_SET_LEVEL 1
#define CRATER_LEVEL_SET_LIMITS 2

#define CRATER_LOCATE_REJECT 1
#define CRATER_LOCATE_CREASE_ANGLE 2
#define CRATER_LOCATE_SHEET 4

#define CRATER_MEASURE_REJECT 1
#define CRATER_MEASURE_CREASE_ANGLE 2
#define CRATER_MEASURE_CROSSINGS 4
#define CRATER_MEASURE_LIMITS 8

#define CRATER_MERGE_REJECT 1
#define CRATER_MERGE_CREASE_ANGLE 2
#define CRATER_MERGE_PLACES 4
#define CRATER_MERGE_LIMITS 8
#define CRATER_MINKOWSKI_DIFFERENCE_LIMITS 1
#define CRATER_MINKOWSKI_SUM_LIMITS 1

#define CRATER_NEAREST_SOURCES_REJECT 1
#define CRATER_NEAREST_SOURCES_CREASE_ANGLE 2
#define CRATER_NEAREST_SOURCES_EXACT 4
#define CRATER_NEAREST_SOURCES_EDGES_ONLY 8
#define CRATER_NEAREST_SOURCES_FLAT 16

#define CRATER_OFFSET_REJECT 1
#define CRATER_OFFSET_CREASE_ANGLE 2
#define CRATER_OFFSET_UNCLEAR 4
#define CRATER_OFFSET_CROSSINGS 8
#define CRATER_OFFSET_STOP_ON_CROSSING 16
#define CRATER_OFFSET_NORMALS 32
#define CRATER_OFFSET_LIMITS 64

#define CRATER_OPEN_EDGES_REJECT 1
#define CRATER_OPEN_EDGES_CREASE_ANGLE 2

#define CRATER_ORIENT_REJECT 1
#define CRATER_ORIENT_CREASE_ANGLE 2
#define CRATER_ORIENT_OUTWARDS 4
#define CRATER_ORIENTED_BOX_TIGHT 1
#define CRATER_ORIENTED_BOX_LIMITS 2

#define CRATER_OUTER_SHELL_REJECT 1
#define CRATER_OUTER_SHELL_CREASE_ANGLE 2
#define CRATER_OUTER_SHELL_FILL 4
#define CRATER_OUTER_SHELL_TOLERANCE 8
#define CRATER_OUTER_SHELL_RELATIVE_TOLERANCE 16
#define CRATER_OUTER_SHELL_FLAT 32
#define CRATER_OUTER_SHELL_LIMITS 64
#define CRATER_OUTLIERS_NEIGHBORS 1
#define CRATER_OUTLIERS_DEVIATIONS 2
#define CRATER_OUTLIERS_DISTANCE 4
#define CRATER_OUTLIERS_LIMITS 8
#define CRATER_POINT_NEIGHBORS_QUERIES 1
#define CRATER_POINT_NEIGHBORS_COUNT 2
#define CRATER_POINT_NEIGHBORS_DISTANCE 4

#define CRATER_RAYCAST_REJECT 1
#define CRATER_RAYCAST_CREASE_ANGLE 2
#define CRATER_RAYCAST_MAX_DISTANCE 4

#define CRATER_RAYCAST_ALL_REJECT 1
#define CRATER_RAYCAST_ALL_CREASE_ANGLE 2
#define CRATER_RAYCAST_ALL_MAX_DISTANCE 4
#define CRATER_RECONSTRUCT_RESOLUTION 1
#define CRATER_RECONSTRUCT_NEIGHBORS 2
#define CRATER_RECONSTRUCT_RADIUS 4
#define CRATER_RECONSTRUCT_FALLOFF 8
#define CRATER_RECONSTRUCT_PADDING 16
#define CRATER_RECONSTRUCT_DUPLICATES 32
#define CRATER_RECONSTRUCT_LEVEL 64
#define CRATER_RECONSTRUCT_DEGENERATE_SCALE 128
#define CRATER_RECONSTRUCT_LIMITS 256
#define CRATER_RECONSTRUCT_DETAILS 512

#define CRATER_REMESH_REJECT 1
#define CRATER_REMESH_CREASE_ANGLE 2
#define CRATER_REMESH_ITERATIONS 4
#define CRATER_REMESH_SHARP_ANGLE 8
#define CRATER_REMESH_KEEP_BORDERS 16
#define CRATER_REMESH_PROTECT 32
#define CRATER_REMESH_REGIONS 64
#define CRATER_REMESH_CREASES 128
#define CRATER_REMESH_FLIPS 256
#define CRATER_REMESH_SPLIT_ABOVE 512
#define CRATER_REMESH_COLLAPSE_BELOW 1024
#define CRATER_REMESH_MAX_TURN 2048
#define CRATER_REMESH_STRENGTH 4096
#define CRATER_REMESH_LIMITS 8192

#define CRATER_REPAIR_REJECT 1
#define CRATER_REPAIR_CREASE_ANGLE 2
#define CRATER_REPAIR_HOLES 4
#define CRATER_REPAIR_STITCH 8
#define CRATER_REPAIR_JOIN 16
#define CRATER_REPAIR_MAX_HOLE_EDGES 32
#define CRATER_REPAIR_HOLE_MATERIAL 64
#define CRATER_REPAIR_STRICT 128
#define CRATER_REPAIR_DUPLICATES 256
#define CRATER_REPAIR_LIMITS 512

#define CRATER_SAMPLE_SURFACE_REJECT 1
#define CRATER_SAMPLE_SURFACE_CREASE_ANGLE 2
#define CRATER_SAMPLE_SURFACE_SEED 4
#define CRATER_SAMPLE_SURFACE_PATTERN 8
#define CRATER_SAMPLE_SURFACE_MIN_DISTANCE 16
#define CRATER_SAMPLE_SURFACE_ATTEMPTS 32
#define CRATER_SAMPLE_SURFACE_EXACT_COUNT 64

#define CRATER_SEGMENT_REJECT 1
#define CRATER_SEGMENT_CREASE_ANGLE 2
#define CRATER_SEGMENT_ANGLE 4
#define CRATER_SEGMENT_MATERIALS 8
#define CRATER_SEGMENT_GROUPS 16
#define CRATER_SEGMENT_CURVATURE 32
#define CRATER_SEGMENT_CURVATURE_STEP 64
#define CRATER_SEGMENT_NORMAL_ANGLE 128
#define CRATER_SEGMENT_LIMITS 256

#define CRATER_SEGMENT_FROM_REJECT 1
#define CRATER_SEGMENT_FROM_CREASE_ANGLE 2
#define CRATER_SEGMENT_FROM_LABELS 4
#define CRATER_SEGMENT_FROM_REST 8
#define CRATER_SEGMENT_FROM_ANGLE 16
#define CRATER_SEGMENT_FROM_MATERIALS 32
#define CRATER_SEGMENT_FROM_GROUPS 64
#define CRATER_SEGMENT_FROM_CURVATURE 128
#define CRATER_SEGMENT_FROM_CURVATURE_STEP 256
#define CRATER_SEGMENT_FROM_NORMAL_ANGLE 512
#define CRATER_SEGMENT_FROM_LIMITS 1024

#define CRATER_SELF_COLLISIONS_REJECT 1
#define CRATER_SELF_COLLISIONS_CREASE_ANGLE 2
#define CRATER_SELF_COLLISIONS_SKIP 4
#define CRATER_SELF_COLLISIONS_TOLERANCE 8
#define CRATER_SELF_COLLISIONS_RELATIVE_TOLERANCE 16
#define CRATER_SELF_COLLISIONS_FLAT 32

#define CRATER_SELF_IMPRINT_REJECT 1
#define CRATER_SELF_IMPRINT_CREASE_ANGLE 2
#define CRATER_SELF_IMPRINT_SKIP 4
#define CRATER_SELF_IMPRINT_TOLERANCE 8
#define CRATER_SELF_IMPRINT_RELATIVE_TOLERANCE 16
#define CRATER_SELF_IMPRINT_FLAT 32
#define CRATER_SELF_IMPRINT_LIMITS 64

#define CRATER_SELF_INTERSECTION_LINES_REJECT 1
#define CRATER_SELF_INTERSECTION_LINES_CREASE_ANGLE 2
#define CRATER_SELF_INTERSECTION_LINES_SKIP 4
#define CRATER_SELF_INTERSECTION_LINES_TOLERANCE 8
#define CRATER_SELF_INTERSECTION_LINES_RELATIVE_TOLERANCE 16
#define CRATER_SELF_INTERSECTION_LINES_FLAT 32
#define CRATER_SELF_INTERSECTION_LINES_LIMITS 64

#define CRATER_SEPARATE_REJECT 1
#define CRATER_SEPARATE_CREASE_ANGLE 2
#define CRATER_SEPARATE_CONNECTED_BY 4

#define CRATER_SHARP_EDGES_REJECT 1
#define CRATER_SHARP_EDGES_CREASE_ANGLE 2
#define CRATER_SHARP_EDGES_ANGLE 4

#define CRATER_SIGNED_DISTANCES_REJECT 1
#define CRATER_SIGNED_DISTANCES_CREASE_ANGLE 2
#define CRATER_SIGNED_DISTANCES_SHEET 4

#define CRATER_SIMPLIFY_REJECT 1
#define CRATER_SIMPLIFY_CREASE_ANGLE 2
#define CRATER_SIMPLIFY_RATIO 4
#define CRATER_SIMPLIFY_TRIANGLES 8
#define CRATER_SIMPLIFY_KEEP_BORDERS 16
#define CRATER_SIMPLIFY_KEEP_SEAMS 32
#define CRATER_SIMPLIFY_MAX_ERROR 64
#define CRATER_SIMPLIFY_MAX_TURN 128
#define CRATER_SIMPLIFY_FAST 256
#define CRATER_SIMPLIFY_ON_EDGES 512
#define CRATER_SIMPLIFY_BRANCHING 1024
#define CRATER_SIMPLIFY_CONFLICTING 2048
#define CRATER_SIMPLIFY_MIN_AREA 4096
#define CRATER_SIMPLIFY_BLEND 8192
#define CRATER_SIMPLIFY_KEEP_UNUSED 16384

#define CRATER_SLICE_REJECT 1
#define CRATER_SLICE_CREASE_ANGLE 2
#define CRATER_SLICE_TOLERANCE 4
#define CRATER_SLICE_FLAT_EDGES 8

#define CRATER_SLICE_LAYERS_REJECT 1
#define CRATER_SLICE_LAYERS_CREASE_ANGLE 2
#define CRATER_SLICE_LAYERS_TOLERANCE 4
#define CRATER_SLICE_LAYERS_FLAT_EDGES 8

#define CRATER_SMOOTH_REJECT 1
#define CRATER_SMOOTH_CREASE_ANGLE 2
#define CRATER_SMOOTH_ITERATIONS 4
#define CRATER_SMOOTH_KEEP_VOLUME 8
#define CRATER_SMOOTH_STRENGTH 16
#define CRATER_SMOOTH_BORDERS 32
#define CRATER_SMOOTH_WEIGHTS 64
#define CRATER_SMOOTH_BRANCHING 128
#define CRATER_SMOOTH_CONFLICTING 256
#define CRATER_SMOOTH_FLAT 512
#define CRATER_SMOOTH_MAX_BEND 1024
#define CRATER_SMOOTH_STOP_BELOW 2048

#define CRATER_SPLIT_REJECT 1
#define CRATER_SPLIT_CREASE_ANGLE 2
#define CRATER_SPLIT_CAP 4
#define CRATER_SPLIT_CAP_MATERIAL 8
#define CRATER_SPLIT_TOLERANCE 16

#define CRATER_SUBDIVIDE_REJECT 1
#define CRATER_SUBDIVIDE_CREASE_ANGLE 2
#define CRATER_SUBDIVIDE_LEVELS 4
#define CRATER_SUBDIVIDE_SMOOTH 8
#define CRATER_SUBDIVIDE_KEEP_BORDERS 16
#define CRATER_SUBDIVIDE_IRREGULAR 32
#define CRATER_SUBDIVIDE_LIMITS 64

#define CRATER_SUBTRACT_REJECT 1
#define CRATER_SUBTRACT_CREASE_ANGLE 2
#define CRATER_SUBTRACT_PLACES 4
#define CRATER_SUBTRACT_ALLOW_OPEN 8
#define CRATER_SUBTRACT_SHEETS 16

#define CRATER_THICKEN_REJECT 1
#define CRATER_THICKEN_CREASE_ANGLE 2
#define CRATER_THICKEN_SIDE 4
#define CRATER_THICKEN_WALL_MATERIAL 8
#define CRATER_THICKEN_WALLS 16
#define CRATER_THICKEN_CROSSINGS 32
#define CRATER_THICKEN_STOP_ON_CROSSING 64
#define CRATER_THICKEN_NORMALS 128
#define CRATER_THICKEN_LIMITS 256

#define CRATER_TRIANGLE_NEIGHBORS_REJECT 1
#define CRATER_TRIANGLE_NEIGHBORS_CREASE_ANGLE 2
#define CRATER_TRIANGULATE_HOLES 1
#define CRATER_TRIANGULATE_HOLE_SIZES 2
#define CRATER_TRIANGULATE_MIN_ANGLE 4
#define CRATER_TRIANGULATE_MAX_AREA 8
#define CRATER_TRIANGULATE_LINES 16
#define CRATER_TRIANGULATE_MAX_POINTS 32
#define CRATER_TRIANGULATE_STRICT 64
#define CRATER_TRIANGULATE_LIMITS 128
#define CRATER_TRIANGULATE_POINTS_DUPLICATES 1
#define CRATER_TRIANGULATE_POINTS_LIMITS 2

#define CRATER_UNION_REJECT 1
#define CRATER_UNION_CREASE_ANGLE 2
#define CRATER_UNION_PLACES 4
#define CRATER_UNION_ALLOW_OPEN 8
#define CRATER_UNION_SHEETS 16
#define CRATER_UNIQUE_POINTS_NORMALS 1
#define CRATER_UNIQUE_POINTS_NORMAL_ANGLE 2
#define CRATER_UNIQUE_POINTS_LIMITS 4

#define CRATER_VERTEX_NEIGHBORS_REJECT 1
#define CRATER_VERTEX_NEIGHBORS_CREASE_ANGLE 2
#define CRATER_VERTEX_NEIGHBORS_RINGS 4
#define CRATER_VERTEX_NEIGHBORS_DISTANCE 8
#define CRATER_VERTEX_NEIGHBORS_ONLY 16
#define CRATER_VERTEX_NEIGHBORS_INCLUDE_SELF 32
#define CRATER_VERTEX_NEIGHBORS_LIMITS 64

#define CRATER_VERTEX_NORMALS_REJECT 1
#define CRATER_VERTEX_NORMALS_CREASE_ANGLE 2
#define CRATER_VERTEX_NORMALS_WEIGHTS 4

#define CRATER_VOLUMES_REJECT 1
#define CRATER_VOLUMES_CREASE_ANGLE 2
#define CRATER_VOLUMES_OPEN 4
#define CRATER_VOLUMES_OUTSIDE 8
#define CRATER_VOLUMES_KEEP_STACKS 16
#define CRATER_VOLUMES_LIMITS 32

#define CRATER_WELD_REJECT 1
#define CRATER_WELD_CREASE_ANGLE 2
#define CRATER_WELD_DISTANCE 4
#define CRATER_WELD_AVERAGE 8
#define CRATER_WELD_DUPLICATES 16
#define CRATER_WELD_FLAT_BELOW 32
#define CRATER_WELD_KEEP_UNUSED 64

#define CRATER_WINDING_NUMBERS_REJECT 1
#define CRATER_WINDING_NUMBERS_CREASE_ANGLE 2
#define CRATER_READ_POLYGONS 1
#define CRATER_READ_WELD 2
#define CRATER_READ_STRICT 4
#define CRATER_READ_IGNORE_TRAILING 8
#define CRATER_READ_LIMITS 16

#define CRATER_PREVIEW_REJECT 1
#define CRATER_PREVIEW_CREASE_ANGLE 2
#define CRATER_PREVIEW_PLACE 4
#define CRATER_PREVIEW_ALLOW_OPEN 8
#define CRATER_PREVIEW_SHEETS 16

// What a call returns. `crater_last_error` explains it.
typedef enum CraterStatus {
  CRATER_OK = 0,
  // The operation did not work.
  CRATER_ERROR_FAILED = 1,
  // An argument or a setting makes no sense.
  CRATER_ERROR_INVALID_INPUT = 2,
  // A mesh has to be closed for this.
  CRATER_ERROR_OPEN_MESH = 3,
  // There is no GPU that Crater can use.
  CRATER_ERROR_GPU_UNAVAILABLE = 4,
  // The GPU stopped, and everything on it is gone. Start a new one.
  CRATER_ERROR_GPU_LOST = 5,
  // It did not fit into the memory of the GPU.
  CRATER_ERROR_GPU_MEMORY = 6,
  // The engine cannot do this with something that is only on the GPU.
  CRATER_ERROR_GPU_CHAIN = 7,
  // The object was closed before.
  CRATER_ERROR_CLOSED = 8,
  // Crater has a bug. The program can go on.
  CRATER_ERROR_PANIC = 9,
  // A file could not be read or written.
  CRATER_ERROR_FILE = 10,
} CraterStatus;

// What a value is.
typedef enum CraterKind {
  // There is nothing.
  CRATER_KIND_NOTHING = 0,
  // Read it with `crater_value_number`: 0 or 1.
  CRATER_KIND_FLAG = 1,
  // Read it with `crater_value_number`.
  CRATER_KIND_NUMBER = 2,
  // Read it with `crater_value_text`.
  CRATER_KIND_TEXT = 3,
  // Arrays: read them with `crater_value_array`.
  CRATER_KIND_FLOATS = 4,
  CRATER_KIND_DOUBLES = 5,
  // `int32_t`
  CRATER_KIND_INTS = 6,
  // `uint32_t`
  CRATER_KIND_UINTS = 7,
  // `int64_t`
  CRATER_KIND_LONGS = 8,
  // `uint8_t`
  CRATER_KIND_BYTES = 9,
  // Get it with `crater_value_mesh`.
  CRATER_KIND_MESH = 10,
  // Get it with `crater_value_gpu_mesh`.
  CRATER_KIND_GPU_MESH = 11,
  // Go through it with `crater_value_item`.
  CRATER_KIND_LIST = 12,
  // It has named fields: `crater_value_field`.
  CRATER_KIND_OBJECT = 13,
} CraterKind;

typedef enum CraterFormat {
  CRATER_FORMAT_STL = 0,
  CRATER_FORMAT_STL_ASCII = 1,
  CRATER_FORMAT_OBJ = 2,
  CRATER_FORMAT_PLY = 3,
  CRATER_FORMAT_PLY_ASCII = 4,
  CRATER_FORMAT_PLY_BIG_ENDIAN = 5,
  CRATER_FORMAT_CRATER = 6,
} CraterFormat;

typedef enum CraterFacePolygons {
  CRATER_FACE_POLYGONS_CUT = 0,
  CRATER_FACE_POLYGONS_FAN = 1,
  CRATER_FACE_POLYGONS_STOP = 2,
} CraterFacePolygons;

typedef enum CraterFlatRule {
  CRATER_FLAT_RULE_IGNORE = 0,
  CRATER_FLAT_RULE_AREAS = 1,
  CRATER_FLAT_RULE_ALL = 2,
} CraterFlatRule;

typedef enum CraterSheets {
  CRATER_SHEETS_FIRST = 0,
  CRATER_SHEETS_OTHERS = 1,
} CraterSheets;

typedef enum CraterConstraint {
  CRATER_CONSTRAINT_FIXED = 0,
  CRATER_CONSTRAINT_FREE = 1,
  CRATER_CONSTRAINT_SLIDE = 2,
} CraterConstraint;

typedef enum CraterFlatContact {
  CRATER_FLAT_CONTACT_IGNORE = 0,
  CRATER_FLAT_CONTACT_OVERLAP = 1,
  CRATER_FLAT_CONTACT_TOUCH = 2,
} CraterFlatContact;

typedef enum CraterEqualPoints {
  CRATER_EQUAL_POINTS_MERGE = 0,
  CRATER_EQUAL_POINTS_STOP = 1,
} CraterEqualPoints;

typedef enum CraterFlatEdges {
  CRATER_FLAT_EDGES_KEEP = 0,
  CRATER_FLAT_EDGES_SKIP = 1,
} CraterFlatEdges;

typedef enum CraterSkipNeighbors {
  CRATER_SKIP_NEIGHBORS_CORNER = 0,
  CRATER_SKIP_NEIGHBORS_EDGE = 1,
  CRATER_SKIP_NEIGHBORS_NONE = 2,
} CraterSkipNeighbors;

typedef enum CraterRobust {
  CRATER_ROBUST_NONE = 0,
  CRATER_ROBUST_HUBER = 1,
  CRATER_ROBUST_CAUCHY = 2,
  CRATER_ROBUST_TUKEY = 3,
} CraterRobust;

typedef enum CraterScaleLimit {
  CRATER_SCALE_LIMIT_STOP = 0,
  CRATER_SCALE_LIMIT_CLAMP = 1,
} CraterScaleLimit;

typedef enum CraterConnectedBy {
  CRATER_CONNECTED_BY_EDGES = 0,
  CRATER_CONNECTED_BY_CORNERS = 1,
} CraterConnectedBy;

typedef enum CraterInvalidPoints {
  CRATER_INVALID_POINTS_STOP = 0,
  CRATER_INVALID_POINTS_SKIP = 1,
} CraterInvalidPoints;

typedef enum CraterVertexAreas {
  CRATER_VERTEX_AREAS_VORONOI = 0,
  CRATER_VERTEX_AREAS_BARYCENTRIC = 1,
} CraterVertexAreas;

typedef enum CraterFlatTouch {
  CRATER_FLAT_TOUCH_IGNORE = 0,
  CRATER_FLAT_TOUCH_ALL = 1,
} CraterFlatTouch;

typedef enum CraterCrossingSearch {
  CRATER_CROSSING_SEARCH_EXACT = 0,
  CRATER_CROSSING_SEARCH_BOXES = 1,
  CRATER_CROSSING_SEARCH_NONE = 2,
} CraterCrossingSearch;

typedef enum CraterOffsetNormals {
  CRATER_OFFSET_NORMALS_LAYERS = 0,
  CRATER_OFFSET_NORMALS_SOURCE = 1,
  CRATER_OFFSET_NORMALS_NONE = 2,
} CraterOffsetNormals;

typedef enum CraterPolicy {
  CRATER_POLICY_FIXED = 0,
  CRATER_POLICY_FREE = 1,
  CRATER_POLICY_STOP = 2,
} CraterPolicy;

typedef enum CraterAlignMethod {
  CRATER_ALIGN_METHOD_PLANES = 0,
  CRATER_ALIGN_METHOD_POINTS = 1,
  CRATER_ALIGN_METHOD_SCALED = 2,
} CraterAlignMethod;

typedef enum CraterAlignNormals {
  CRATER_ALIGN_NORMALS_FLAT = 0,
  CRATER_ALIGN_NORMALS_SMOOTH = 1,
  CRATER_ALIGN_NORMALS_EITHER = 2,
} CraterAlignNormals;

typedef enum CraterCloudMethod {
  CRATER_CLOUD_METHOD_BOXES = 0,
  CRATER_CLOUD_METHOD_SOFT = 1,
  CRATER_CLOUD_METHOD_BOTH = 2,
} CraterCloudMethod;

typedef enum CraterDeformWeights {
  CRATER_DEFORM_WEIGHTS_EQUAL = 0,
  CRATER_DEFORM_WEIGHTS_LENGTH = 1,
} CraterDeformWeights;

typedef enum CraterKeepPoint {
  CRATER_KEEP_POINT_AVERAGE = 0,
  CRATER_KEEP_POINT_NEAREST = 1,
  CRATER_KEEP_POINT_FIRST = 2,
} CraterKeepPoint;

typedef enum CraterFeatureKind {
  CRATER_FEATURE_KIND_SHARP = 0,
  CRATER_FEATURE_KIND_MATERIALS = 1,
  CRATER_FEATURE_KIND_UVS = 2,
  CRATER_FEATURE_KIND_NORMALS = 3,
} CraterFeatureKind;

typedef enum CraterBooleanOperation {
  CRATER_BOOLEAN_OPERATION_UNION = 0,
  CRATER_BOOLEAN_OPERATION_SUBTRACT = 1,
  CRATER_BOOLEAN_OPERATION_INTERSECT = 2,
} CraterBooleanOperation;

typedef enum CraterPolygonMethod {
  CRATER_POLYGON_METHOD_BEST = 0,
  CRATER_POLYGON_METHOD_FAN = 1,
} CraterPolygonMethod;

typedef enum CraterUnclearVertices {
  CRATER_UNCLEAR_VERTICES_STOP = 0,
  CRATER_UNCLEAR_VERTICES_STAY = 1,
} CraterUnclearVertices;

typedef enum CraterFillRule {
  CRATER_FILL_RULE_WINDING = 0,
  CRATER_FILL_RULE_PARITY = 1,
} CraterFillRule;

typedef enum CraterRepeatedPoints {
  CRATER_REPEATED_POINTS_MERGE = 0,
  CRATER_REPEATED_POINTS_KEEP = 1,
  CRATER_REPEATED_POINTS_STOP = 2,
} CraterRepeatedPoints;

typedef enum CraterCreases {
  CRATER_CREASES_KEEP = 0,
  CRATER_CREASES_IGNORE = 1,
} CraterCreases;

typedef enum CraterEdgeFlips {
  CRATER_EDGE_FLIPS_CLOSE = 0,
  CRATER_EDGE_FLIPS_FREE = 1,
} CraterEdgeFlips;

typedef enum CraterHoles {
  CRATER_HOLES_ALL = 0,
  CRATER_HOLES_FLAT = 1,
  CRATER_HOLES_NONE = 2,
} CraterHoles;

typedef enum CraterHoleMaterial {
  CRATER_HOLE_MATERIAL_COMMON = 0,
  CRATER_HOLE_MATERIAL_LOWEST = 1,
  CRATER_HOLE_MATERIAL_SAME = 2,
} CraterHoleMaterial;

typedef enum CraterDuplicateTriangles {
  CRATER_DUPLICATE_TRIANGLES_REMOVE = 0,
  CRATER_DUPLICATE_TRIANGLES_KEEP = 1,
  CRATER_DUPLICATE_TRIANGLES_STOP = 2,
} CraterDuplicateTriangles;

typedef enum CraterSamplePattern {
  CRATER_SAMPLE_PATTERN_STRATA = 0,
  CRATER_SAMPLE_PATTERN_HALTON = 1,
} CraterSamplePattern;

typedef enum CraterSmoothWeights {
  CRATER_SMOOTH_WEIGHTS_EQUAL = 0,
  CRATER_SMOOTH_WEIGHTS_DISTANCE = 1,
} CraterSmoothWeights;

typedef enum CraterIrregularVertices {
  CRATER_IRREGULAR_VERTICES_KEEP = 0,
  CRATER_IRREGULAR_VERTICES_STOP = 1,
} CraterIrregularVertices;

typedef enum CraterThickenSide {
  CRATER_THICKEN_SIDE_BOTH = 0,
  CRATER_THICKEN_SIDE_FRONT = 1,
  CRATER_THICKEN_SIDE_BACK = 2,
} CraterThickenSide;

typedef enum CraterWalls {
  CRATER_WALLS_SHARP = 0,
  CRATER_WALLS_SHARED = 1,
} CraterWalls;

typedef enum CraterNormalWeights {
  CRATER_NORMAL_WEIGHTS_AREA = 0,
  CRATER_NORMAL_WEIGHTS_ANGLE = 1,
  CRATER_NORMAL_WEIGHTS_EQUAL = 2,
} CraterNormalWeights;

typedef enum CraterOpenPieces {
  CRATER_OPEN_PIECES_CONNECT = 0,
  CRATER_OPEN_PIECES_IGNORE = 1,
  CRATER_OPEN_PIECES_STOP = 2,
} CraterOpenPieces;

typedef enum CraterWeldDuplicates {
  CRATER_WELD_DUPLICATES_KEEP = 0,
  CRATER_WELD_DUPLICATES_SAME = 1,
  CRATER_WELD_DUPLICATES_ANY = 2,
} CraterWeldDuplicates;

typedef enum CraterCaps {
  CRATER_CAPS_BOTH = 0,
  CRATER_CAPS_NONE = 1,
  CRATER_CAPS_START = 2,
  CRATER_CAPS_END = 3,
} CraterCaps;

typedef enum CraterSign {
  CRATER_SIGN_PARITY = 0,
  CRATER_SIGN_NONE = 1,
  CRATER_SIGN_WINDING = 2,
  CRATER_SIGN_SHEET = 3,
} CraterSign;

// What `reject` can refuse. Add them together.
typedef enum CraterDefect {
  // Edges with only one triangle.
  CRATER_DEFECT_OPEN = 1,
  // Edges with more than two triangles.
  CRATER_DEFECT_BRANCHING = 2,
  // Edges whose two triangles disagree about the outside.
  CRATER_DEFECT_CONFLICTING = 4,
  // Triangles without area.
  CRATER_DEFECT_FLAT = 8,
  // Triangles that are there twice.
  CRATER_DEFECT_DUPLICATE = 16,
  // Vertices where the surface touches itself in a point.
  CRATER_DEFECT_PINCHED = 32,
  // Vertices that no triangle uses.
  CRATER_DEFECT_UNUSED = 64,
  // More than one connected part.
  CRATER_DEFECT_SEPARATE = 128,
  // Triangles that cut each other.
  CRATER_DEFECT_CROSSING = 256,
  // Edges sharper than `crease_angle`.
  CRATER_DEFECT_CREASES = 512,
  // Neighbours with different materials.
  CRATER_DEFECT_MATERIALS = 1024,
} CraterDefect;

// Text about a GPU, which belongs to it.
typedef enum CraterGpuText {
  // The name of the GPU.
  CRATER_GPU_TEXT_NAME = 0,
  // The graphics system: `metal`, `vulkan`, `dx12` or `gl`.
  CRATER_GPU_TEXT_BACKEND = 1,
  // `discrete`, `integrated`, `virtual`, `cpu` or `other`.
  CRATER_GPU_TEXT_KIND = 2,
  CRATER_GPU_TEXT_DRIVER = 3,
} CraterGpuText;

// How the numbers of an array look in a buffer of another program.
typedef enum CraterGpuFormat {
  // 32 bits for each number.
  CRATER_GPU_FORMAT_DEFAULT = 0,
  // Only for indices: 16 bits for each.
  CRATER_GPU_FORMAT_UINT16 = 1,
  // Only for colours: 8 bits for each part, from 0 to 1.
  CRATER_GPU_FORMAT_UNORM8 = 2,
} CraterGpuFormat;

// The graphics system of another program.
typedef enum CraterGpuSystem {
  // The device is an `id<MTLDevice>`.
  CRATER_GPU_SYSTEM_METAL = 0,
  // The device is an `ID3D12Device*`.
  CRATER_GPU_SYSTEM_DX12 = 1,
  // The device is a `VkDevice` from `crater_vulkan_create_device`.
  CRATER_GPU_SYSTEM_VULKAN = 2,
} CraterGpuSystem;

// A connection to the GPU. Several threads can use it at the same time. Free
// it with `crater_gpu_free`.
typedef struct CraterGpu CraterGpu;

// Calls of one operation that the GPU works on at the same time, so it waits
// for the CPU only once. After `crater_details_start` they run one after the
// other. Free it with `crater_gpu_batch_free`.
typedef struct CraterGpuBatch CraterGpuBatch;

// A mesh in the memory of the GPU. Free it with `crater_gpu_mesh_free`.
typedef struct CraterGpuMesh CraterGpuMesh;

// A Boolean of two meshes that runs again whenever the second one moves.
// Free it with `crater_gpu_preview_free`.
typedef struct CraterGpuPreview CraterGpuPreview;

// Arrays in the memory of the GPU. Free it with `crater_gpu_result_free`.
typedef struct CraterGpuResult CraterGpuResult;

// A triangle mesh. It never changes, and several threads can use it at the
// same time. Free it with `crater_mesh_free`.
typedef struct CraterMesh CraterMesh;

// What an operation returned. Free it with `crater_result_free`.
typedef struct CraterResult CraterResult;

// A value inside a result. It belongs to the result.
typedef struct CraterValue CraterValue;

// The arrays of a new mesh. What is not there stays NULL. Set everything to
// zero first, for example with `CraterMeshArrays arrays = {0};`.
typedef struct CraterMeshArrays {
  // Three numbers for each vertex.
  const float *positions;
  // Three corners for each triangle.
  const uint32_t *indices;
  // Three numbers for each vertex, or NULL.
  const float *normals;
  // Two numbers for each vertex, or NULL.
  const float *uvs;
  // Four numbers for each vertex, or NULL.
  const float *colors;
  // Four numbers for each vertex, or NULL. The last one is the side of the
  // bitangent.
  const float *tangents;
  // A number for each triangle, or NULL.
  const uint32_t *materials;
  size_t vertex_count;
  size_t triangle_count;
} CraterMeshArrays;

// Settings of `crater_read_file`. Begin with `CRATER_READ_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterReadSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_READ_POLYGONS`.
  uint64_t set;
  // Faces with more than three corners in OBJ and PLY files: `cut` them well (default), make
  // a `fan`, which is only right for faces without dents, or `stop`.
  int32_t polygons;
  // Join equal vertices of an STL file.
  uint8_t weld;
  // Give an error where only some vertices have a normal, UV or colour, or a UV has a third
  // number, instead of leaving them out.
  uint8_t strict;
  // Accept bytes after the end of the mesh.
  uint8_t ignore_trailing;
  // 4 allows files four times as large as usual.
  double limits;
} CraterReadSettings;

// What there is to know about a mesh on the GPU without a copy.
typedef struct CraterGpuMeshInfo {
  // After a Boolean some vertices are not used by any triangle.
  size_t vertex_count;
  size_t triangle_count;
  // 1 when the CPU finished the mesh, and it was copied to the GPU.
  uint8_t uploaded;
  uint8_t has_normals;
  uint8_t has_uvs;
  uint8_t has_colors;
  uint8_t has_tangents;
  uint8_t has_materials;
} CraterGpuMeshInfo;

// The caller's own memory for the arrays of a mesh. What stays NULL is not
// copied. `vertex_count` and `triangle_count` say for how many there is room.
typedef struct CraterMeshMemory {
  // Three numbers for each vertex.
  float *positions;
  // Three corners for each triangle.
  uint32_t *indices;
  float *normals;
  // Two numbers for each vertex.
  float *uvs;
  // Four numbers for each vertex.
  float *colors;
  // Four numbers for each vertex.
  float *tangents;
  // A number for each triangle.
  uint32_t *materials;
  size_t vertex_count;
  size_t triangle_count;
} CraterMeshMemory;

// One array on the GPU.
typedef struct CraterGpuArrayInfo {
  // It belongs to the result.
  const char *name;
  // The type of its numbers, such as `CRATER_KIND_FLOATS`.
  enum CraterKind kind;
  // How many numbers it has.
  size_t count;
  // How many of them belong together.
  size_t columns;
  // How much memory a copy needs.
  size_t bytes;
} CraterGpuArrayInfo;

// Where the new positions of a mesh are. Exactly one of the three is there.
typedef struct CraterNewPositions {
  // Three numbers for each vertex, in ordinary memory.
  const float *positions;
  size_t count;
  // Or the vertices of a mesh on the GPU.
  const struct CraterGpuMesh *mesh;
  // Or an array on the GPU with three numbers for each vertex.
  const struct CraterGpuResult *result;
  // The number of the array in `result`.
  size_t index;
} CraterNewPositions;

// What a program is about to give to `vkCreateDevice`. The types are those of
// Vulkan, but without its header.
typedef struct CraterVulkanRequest {
  // `vkGetInstanceProcAddr`.
  const void *get_instance_proc_addr;
  // The `VkInstance`.
  void *instance;
  // The `VkPhysicalDevice`.
  void *physical_device;
  // The `const VkDeviceCreateInfo*`. Its memory changes during the call, and
  // is then as before.
  const void *create_info;
  // The `const VkAllocationCallbacks*`, or NULL.
  const void *allocator;
  // The `apiVersion` of the instance. Crater needs 1.2 or later.
  uint32_t api_version;
} CraterVulkanRequest;

// Where another program in this process has an array on the GPU, such as the
// vertex buffer of a game engine.
typedef struct CraterGpuRows {
  // An `id<MTLBuffer>`, an `ID3D12Resource*` or a `VkBuffer`. NULL when
  // there is no such array. Vulkan needs the usage `TRANSFER_SRC` for
  // reading and also `TRANSFER_DST` for writing.
  void *buffer;
  // Where the first number is, in bytes. A multiple of 4.
  uint64_t offset;
  // Bytes from one vertex to the next, or 0 when there is nothing between
  // them. What is between them stays as it is.
  uint32_t stride;
  // A `CraterGpuFormat`.
  int32_t format;
} CraterGpuRows;

// Where another program has the arrays of a mesh. They can share a buffer.
typedef struct CraterGpuMeshBuffers {
  // Three numbers for each vertex.
  struct CraterGpuRows positions;
  // Three corners for each triangle, without gaps.
  struct CraterGpuRows indices;
  struct CraterGpuRows normals;
  // Two numbers for each vertex.
  struct CraterGpuRows uvs;
  // Four numbers for each vertex.
  struct CraterGpuRows colors;
  // Four numbers for each vertex.
  struct CraterGpuRows tangents;
  // A number for each triangle.
  struct CraterGpuRows materials;
} CraterGpuMeshBuffers;

// A moment in the work of the GPU: when an event reaches a value.
typedef struct CraterGpuEvent {
  // An `id<MTLSharedEvent>`, an `ID3D12Fence*` or a timeline `VkSemaphore`.
  void *event;
  uint64_t value;
} CraterGpuEvent;

// Settings of `crater_align`. Begin with `CRATER_ALIGN_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterAlignSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ALIGN_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // `planes` slides along the surface and is the fastest, `points` is the classic ICP, and
  // `scaled` also finds the size. Default: `planes`.
  int32_t method;
  // Where to start. Aligning needs a start that is roughly right. Default: no movement.
  float start[16];
  // Default: 50.
  uint32_t iterations;
  // Use only this share of the points, the nearest ones. Less is good for scans that overlap
  // in part. Default: 0.9.
  double share;
  // Ignore points that are farther away.
  double max_distance;
  // Use at most this many points per round, or `math.inf` for all. Default: 4096.
  double samples;
  // How to weaken points that do not fit. Default: `huber`.
  int32_t robust;
  // The distance from which `robust` weakens points. Default: 0.05.
  double robust_size;
  // For `planes`: flat normals, the mesh's own smooth ones, or `either` (default): smooth
  // ones where the mesh has them.
  int32_t normals;
  // For `planes`: larger values take smaller, safer steps.
  double damping;
  // For `scaled`: the smallest size to try.
  double min_scale;
  // For `scaled`: the largest size to try.
  double max_scale;
  // For `scaled`: whether a size outside of these limits is an error (`stop`, default) or is
  // set to the limit (`clamp`).
  int32_t scale_limit;
  // For `scaled`: like `min_move`, the smallest change of size that counts, as a share.
  // Default: 0.00001.
  double min_scale_step;
  // For `scaled`: how alike both shapes must be for a size to make sense.
  double min_correlation;
  // For `planes`: give an error when one step would turn by more than this many degrees.
  // Default: about 29.
  double max_turn_step;
  // For `planes`: give an error when one step would move by more than this.
  double max_move_step;
  // For `planes`: give an error when the surface holds the points in some direction by less
  // than this share, as a plane does sideways. Default: 1e-12.
  double rank;
  // Give an error when fewer points than this find a partner.
  uint32_t min_points;
  // Stop when a step moves by no more than this and turns by no more than `min_turn`.
  // Default: 0.00001.
  double min_move;
  // In degrees. Default: 0.0006.
  double min_turn;
  // Stop when the distance that is left is at most this. Default: 0.0000001.
  double stop_below;
  // From which share on points on a line or in one place are refused.
  double degenerate;
  // Return the best turn for mirrored points instead of an error. Default: false.
  uint8_t allow_mirrored;
  double limits;
} CraterAlignSettings;

// Settings of `crater_align_points`. Begin with `CRATER_ALIGN_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterAlignPointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ALIGN_POINTS_METHOD`.
  uint64_t set;
  // `boxes` finds a rough place from the boxes around both clouds, and with `scale` the size,
  // too. `soft` is an exact fit where every point follows several others; it needs a `start`
  // that is roughly right. `both` does one after the other, and with `scale` only the first.
  // Default: `both`.
  int32_t method;
  // For `soft`: where to start. Default: no movement.
  float start[16];
  // Default: 50.
  uint32_t iterations;
  // For `boxes` and `both`: also find the size. Default: false.
  uint8_t scale;
  // For `soft`: how many points each one follows. Default: 4.
  uint32_t neighbors;
  // For `soft`: from which distance on they count less. Default: 0.05.
  double softness;
  double share;
  double max_distance;
  double samples;
  int32_t robust;
  double robust_size;
  // With `scale`: the smallest size to try.
  double min_scale;
  // With `scale`: the largest size to try. For the other settings see `align`.
  double max_scale;
  uint32_t min_points;
  double min_move;
  double min_turn;
  double stop_below;
  double degenerate;
  uint8_t allow_mirrored;
  double limits;
} CraterAlignPointsSettings;

// One cut of `crater_boolean_chain`.
typedef struct CraterStep {
  const struct CraterMesh *mesh;
  // Where the mesh is: 16 numbers, column after column. NULL is no movement.
  const float *place;
  // A `CraterBooleanOperation`.
  int32_t operation;
  // 1 when the mesh is an open surface, and the space behind it counts as its inside.
  uint8_t sheet;
} CraterStep;

// Settings of `crater_boolean_chain`. Begin with `CRATER_BOOLEAN_CHAIN_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterBooleanChainSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_BOOLEAN_CHAIN_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the first mesh is: 16 numbers, column after column.
  float place[16];
  // Default: false.
  uint8_t allow_open;
  // Triangles this close count as touching. Default: 0.
  double tolerance;
  // The same as a share of the size of the triangles. Default: 0.
  double relative_tolerance;
  // Triangles in one plane give no lines (`ignore`), the outline of the area they share
  // (`areas`, default), or `all`: also the points and lines where they only touch.
  int32_t flat;
  double limits;
} CraterBooleanChainSettings;

// Settings of `crater_closest_points`. Begin with `CRATER_CLOSEST_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterClosestPointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CLOSEST_POINTS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterClosestPointsSettings;

// Settings of `crater_collisions`. Begin with `CRATER_COLLISIONS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterCollisionsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_COLLISIONS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Triangles this close count as touching. Default: 0.
  double tolerance;
  // The same as a share of the size of the triangles. Default: 1e-9.
  double relative_tolerance;
  // Triangles in one plane count never (`ignore`), when they share area (`overlap`, default),
  // or already when they `touch`.
  int32_t flat;
} CraterCollisionsSettings;

// Settings of `crater_compare`. Begin with `CRATER_COMPARE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterCompareSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_COMPARE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // The number of points to measure on every triangle is the square of this. Default: 2.
  uint32_t detail;
  // Measure only from the first mesh to the second. The numbers for the way back are NaN.
  // Default: false.
  uint8_t one_way;
  double limits;
} CraterCompareSettings;

// Settings of `crater_compare_points`. Begin with `CRATER_COMPARE_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterComparePointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_COMPARE_POINTS_SHARE`.
  uint64_t set;
  // Count only this share of the points, the nearest ones. Default: 1.
  double share;
  // Count only points that are no farther.
  double max_distance;
  // Look at no more than this many points of each cloud. Default: all.
  uint32_t samples;
  // Also return which points belong together. Default: false.
  uint8_t pairs;
  double limits;
} CraterComparePointsSettings;

// Settings of `crater_components`. Begin with `CRATER_COMPONENTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterComponentsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_COMPONENTS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  int32_t connected_by;
} CraterComponentsSettings;

// Settings of `crater_contacts`. Begin with `CRATER_CONTACTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterContactsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CONTACTS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Stop at the first contact, to learn quickly whether two meshes touch. Default: false.
  uint8_t only_first;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
} CraterContactsSettings;

// Settings of `crater_contains`. Begin with `CRATER_CONTAINS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterContainsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CONTAINS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // The mesh is an open surface, and the space behind it counts as its inside. Default:
  // false.
  uint8_t sheet;
} CraterContainsSettings;

// Settings of `crater_convex_hull`. Begin with `CRATER_CONVEX_HULL_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterConvexHullSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CONVEX_HULL_INVALID`.
  uint64_t set;
  // Points that are not finite numbers are an error (`stop`, default) or left out (`skip`).
  int32_t invalid;
  // Whether repeated points count once (`merge`, default) or are an error (`stop`).
  int32_t duplicates;
} CraterConvexHullSettings;

// Settings of `crater_convex_hull_2d`. Begin with `CRATER_CONVEX_HULL_2D_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterConvexHull2dSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CONVEX_HULL_2D_INVALID`.
  uint64_t set;
  int32_t invalid;
  int32_t duplicates;
} CraterConvexHull2dSettings;

// Settings of `crater_curvature`. Begin with `CRATER_CURVATURE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterCurvatureSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CURVATURE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // How the surface is shared out among the vertices. Default: `voronoi`.
  int32_t areas;
  // Also return `kinds`, `shape_index` and `curvedness`. Default: false.
  uint8_t details;
  // Places that bend less than this count as flat in `kinds`. Default: 1e-9. Needs `details`.
  double flat_below;
} CraterCurvatureSettings;

// Settings of `crater_curvature_directions`. Begin with `CRATER_CURVATURE_DIRECTIONS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterCurvatureDirectionsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_CURVATURE_DIRECTIONS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Look at the vertices within this many edges. Default: 1.
  uint32_t rings;
  // As in `curvature`.
  int32_t areas;
  // Places whose two curvatures are nearly equal, up to this share, have no direction.
  // Default: 0.000001.
  double round_below;
  double limits;
} CraterCurvatureDirectionsSettings;

// Settings of `crater_deform`. Begin with `CRATER_DEFORM_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterDeformSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_DEFORM_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Only these vertices may follow. Default: all.
  const uint32_t *free;
  // How many numbers there are.
  size_t free_count;
  // Whether short edges hold tighter (`length`). Default: `equal`.
  int32_t weights;
  // The most steps of the solver. Default: 1024.
  uint32_t iterations;
  // Stop when the error is at most this share of the first one. Default: 1e-10.
  double tolerance;
  // Stop when the error is at most this. Default: 1e-12.
  double absolute_tolerance;
  double limits;
} CraterDeformSettings;

// Settings of `crater_distance`. Begin with `CRATER_DISTANCE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterDistanceSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_DISTANCE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Meshes this close count as touching. Default: 0.
  double tolerance;
  // Look for the nearest place without rounding on the way, and round only the result.
  // Slower. Default: false.
  uint8_t exact;
  double limits;
} CraterDistanceSettings;

// Settings of `crater_distance_field`. Begin with `CRATER_DISTANCE_FIELD_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterDistanceFieldSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_DISTANCE_FIELD_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // The number of values along x, y and z, or one number for all three. Default: 64.
  uint32_t size[3];
  // The space around the mesh. Default: a tenth of its largest side.
  double padding;
  // Negative inside the mesh, which must be closed. `winding` also counts places where parts
  // overlap as inside, and `sheet` takes the back of an open surface as the inside. Default:
  // `parity`.
  int32_t signed_;
  // Also return the nearest triangle for each value. Default: false.
  uint8_t triangles;
  double limits;
} CraterDistanceFieldSettings;

// Settings of `crater_downsample`. Begin with `CRATER_DOWNSAMPLE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterDownsampleSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_DOWNSAMPLE_KEEP_POINT`.
  uint64_t set;
  // What stays of each cube: the `average` (default), the point `nearest` to it, or the
  // `first` one.
  int32_t keep_point;
  // A corner of the grid. Default: 0, 0, 0.
  double origin[3];
  double limits;
} CraterDownsampleSettings;

// Settings of `crater_edges`. Begin with `CRATER_EDGES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterEdgesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_EDGES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterEdgesSettings;

// Settings of `crater_estimate_normals`. Begin with `CRATER_ESTIMATE_NORMALS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterEstimateNormalsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ESTIMATE_NORMALS_NEIGHBORS`.
  uint64_t set;
  // Default: 16.
  uint32_t neighbors;
  // All normals point away from this place, for example one inside the shape.
  double away_from[3];
  // All normals point to this place, for example the scanner.
  double towards[3];
  // Leave each normal on the side where it falls, which can differ between neighbours.
  // Default: false.
  uint8_t unoriented;
} CraterEstimateNormalsSettings;

// Settings of `crater_extract`. Begin with `CRATER_EXTRACT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterExtractSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_EXTRACT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Keep all vertices, so that their numbers stay the same. Default: false.
  uint8_t keep_vertices;
  double limits;
} CraterExtractSettings;

// Settings of `crater_face_normals`. Begin with `CRATER_FACE_NORMALS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFaceNormalsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FACE_NORMALS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterFaceNormalsSettings;

// Settings of `crater_feature_lines`. Begin with `CRATER_FEATURE_LINES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFeatureLinesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FEATURE_LINES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: `sharp`.
  int32_t kind;
  // Default: 30.0.
  double angle;
} CraterFeatureLinesSettings;

// Settings of `crater_field_boolean`. Begin with `CRATER_FIELD_BOOLEAN_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFieldBooleanSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FIELD_BOOLEAN_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Grid steps along the longest side, 8 to 512. Default: 64.
  uint32_t resolution;
  // Default: false.
  uint8_t allow_open;
  int32_t sheets;
} CraterFieldBooleanSettings;

// Settings of `crater_fit_points`. Begin with `CRATER_FIT_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFitPointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FIT_POINTS_WEIGHTS`.
  uint64_t set;
  // One number per pair: how much it counts.
  const float *weights;
  // How many numbers there are.
  size_t weights_count;
  // Also find the size. Default: false.
  uint8_t scale;
  // The smallest size that counts. Needs `scale`, like the next three and `limits`.
  double min_scale;
  // The largest size that counts.
  double max_scale;
  // Whether a size outside of these limits is an error (`stop`, default) or is set to the
  // limit (`clamp`).
  int32_t scale_limit;
  // How alike both shapes must be for a size to make sense.
  double min_correlation;
  // From which share on points on a line or in one place are refused.
  double degenerate;
  // Return the best turn for mirrored points instead of an error. Default: false.
  uint8_t allow_mirrored;
  double limits;
} CraterFitPointsSettings;

// Settings of `crater_flip`. Begin with `CRATER_FLIP_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFlipSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FLIP_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterFlipSettings;

// Settings of `crater_from_polygons`. Begin with `CRATER_FROM_POLYGONS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterFromPolygonsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_FROM_POLYGONS_METHOD`.
  uint64_t set;
  // `best` (default) also works for faces with dents; `fan` is only right for faces without.
  int32_t method;
  // Accept faces that are not quite flat. Default: true.
  uint8_t bent;
  // With `bent=false`: faces whose corners are no farther than this from one plane still
  // count as flat.
  double max_dent;
  // Move the mesh to the origin and scale it, for places far away such as map coordinates.
  // Default: false.
  uint8_t recenter;
  double limits;
} CraterFromPolygonsSettings;

// Settings of `crater_geodesic_distances`. Begin with `CRATER_GEODESIC_DISTANCES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterGeodesicDistancesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_GEODESIC_DISTANCES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // The shortest way of all, and slower. Without it, up to a few percent longer. Default:
  // false.
  uint8_t exact;
  // Only walk along the edges of the mesh. Default: false.
  uint8_t edges_only;
  // Whether the edges of triangles without area count (`keep`, default) or not (`skip`).
  int32_t flat;
} CraterGeodesicDistancesSettings;

// Settings of `crater_geodesic_path`. Begin with `CRATER_GEODESIC_PATH_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterGeodesicPathSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_GEODESIC_PATH_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: true.
  uint8_t exact;
  uint8_t edges_only;
  int32_t flat;
} CraterGeodesicPathSettings;

// Settings of `crater_imprint`. Begin with `CRATER_IMPRINT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterImprintSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_IMPRINT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
  double limits;
} CraterImprintSettings;

// Settings of `crater_intersect`. Begin with `CRATER_INTERSECT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterIntersectSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_INTERSECT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Default: false.
  uint8_t allow_open;
  int32_t sheets;
} CraterIntersectSettings;

// Settings of `crater_intersection_lines`. Begin with `CRATER_INTERSECTION_LINES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterIntersectionLinesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_INTERSECTION_LINES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Triangles this close count as touching. Default: 0.
  double tolerance;
  // The same as a share of the size of the triangles. Default: 0.
  double relative_tolerance;
  // With `all`, also the lines where two triangles in one plane only touch. Default:
  // `ignore`. For the areas that flat parts share, see `contacts`.
  int32_t flat;
  double limits;
} CraterIntersectionLinesSettings;

// Settings of `crater_intersection_network`. Begin with `CRATER_INTERSECTION_NETWORK_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterIntersectionNetworkSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_INTERSECTION_NETWORK_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
  double limits;
} CraterIntersectionNetworkSettings;

// Settings of `crater_isobands`. Begin with `CRATER_ISOBANDS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterIsobandsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ISOBANDS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  double limits;
} CraterIsobandsSettings;

// Settings of `crater_isolines`. Begin with `CRATER_ISOLINES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterIsolinesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ISOLINES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Vertices this close to a level count as on it. Default: 0.
  double tolerance;
  // Also return the edges inside of faces that are on a level as a whole. Default: false.
  uint8_t flat_edges;
  double limits;
} CraterIsolinesSettings;

// Settings of `crater_level_set`. Begin with `CRATER_LEVEL_SET_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterLevelSetSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_LEVEL_SET_LEVEL`.
  uint64_t set;
  // Default: 0.0.
  double level;
  double limits;
} CraterLevelSetSettings;

// Settings of `crater_locate`. Begin with `CRATER_LOCATE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterLocateSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_LOCATE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // As in `contains`.
  uint8_t sheet;
} CraterLocateSettings;

// Settings of `crater_measure`. Begin with `CRATER_MEASURE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterMeasureSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_MEASURE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Also look for places where the mesh cuts or touches itself. Default: false.
  uint8_t crossings;
  double limits;
} CraterMeasureSettings;

// Settings of `crater_merge`. Begin with `CRATER_MERGE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterMergeSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_MERGE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  double limits;
} CraterMergeSettings;

// Settings of `crater_minkowski_difference`. Begin with `CRATER_MINKOWSKI_DIFFERENCE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterMinkowskiDifferenceSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_MINKOWSKI_DIFFERENCE_LIMITS`.
  uint64_t set;
  double limits;
} CraterMinkowskiDifferenceSettings;

// Settings of `crater_minkowski_sum`. Begin with `CRATER_MINKOWSKI_SUM_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterMinkowskiSumSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_MINKOWSKI_SUM_LIMITS`.
  uint64_t set;
  double limits;
} CraterMinkowskiSumSettings;

// Settings of `crater_nearest_sources`. Begin with `CRATER_NEAREST_SOURCES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterNearestSourcesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_NEAREST_SOURCES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  uint8_t exact;
  uint8_t edges_only;
  int32_t flat;
} CraterNearestSourcesSettings;

// Settings of `crater_offset`. Begin with `CRATER_OFFSET_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOffsetSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_OFFSET_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Vertices whose faces point in opposite directions have no clear way to go: `stop` with an
  // error (default), or let them `stay`.
  int32_t unclear;
  // How to look for places where the result cuts itself: `exact` (default), only by the
  // `boxes` around the triangles, which finds too many and leaves out neighbours, or not at
  // all (`none`).
  int32_t crossings;
  // Give an error when the result cuts itself. Default: false.
  uint8_t stop_on_crossing;
  // The normals of the result: new ones for each of its `layers` (default), those of the
  // `source`, or `none`.
  int32_t normals;
  double limits;
} CraterOffsetSettings;

// Settings of `crater_open_edges`. Begin with `CRATER_OPEN_EDGES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOpenEdgesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_OPEN_EDGES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterOpenEdgesSettings;

// Settings of `crater_orient`. Begin with `CRATER_ORIENT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOrientSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ORIENT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // With `false`, faces only turn to the same side as their neighbours. Default: true.
  uint8_t outwards;
} CraterOrientSettings;

// Settings of `crater_oriented_box`. Begin with `CRATER_ORIENTED_BOX_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOrientedBoxSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_ORIENTED_BOX_TIGHT`.
  uint64_t set;
  // Look along every face of the convex hull. It takes longer and finds a smaller box.
  // Default: false.
  uint8_t tight;
  // Needs `tight`.
  double limits;
} CraterOrientedBoxSettings;

// Settings of `crater_outer_shell`. Begin with `CRATER_OUTER_SHELL_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOuterShellSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_OUTER_SHELL_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // What counts as inside. Without it, every closed part counts as solid on its own.
  // `winding` takes the parts together as their triangles face, and `parity` everything with
  // an odd number of walls around it.
  int32_t fill;
  // As in `boolean_chain`, like the settings after it. They need `fill`.
  double tolerance;
  double relative_tolerance;
  int32_t flat;
  double limits;
} CraterOuterShellSettings;

// Settings of `crater_outliers`. Begin with `CRATER_OUTLIERS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterOutliersSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_OUTLIERS_NEIGHBORS`.
  uint64_t set;
  // How many neighbours count. Default: 16.
  uint32_t neighbors;
  // Points whose neighbours are this many standard deviations farther away than usual are
  // outliers. Default: 2.0.
  double deviations;
  // Instead: points with fewer than `neighbors` others within this distance are outliers.
  double distance;
  double limits;
} CraterOutliersSettings;

// Settings of `crater_point_neighbors`. Begin with `CRATER_POINT_NEIGHBORS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterPointNeighborsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_POINT_NEIGHBORS_QUERIES`.
  uint64_t set;
  // Default: the points themselves.
  const float *queries;
  // How many of them there are, with three numbers each.
  size_t queries_count;
  // How many. Default: 1.
  uint32_t count;
  // Instead: all within this distance.
  double distance;
} CraterPointNeighborsSettings;

// Settings of `crater_raycast`. Begin with `CRATER_RAYCAST_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterRaycastSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_RAYCAST_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: no limit.
  double max_distance;
} CraterRaycastSettings;

// Settings of `crater_raycast_all`. Begin with `CRATER_RAYCAST_ALL_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterRaycastAllSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_RAYCAST_ALL_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: no limit.
  double max_distance;
} CraterRaycastAllSettings;

// Settings of `crater_reconstruct`. Begin with `CRATER_RECONSTRUCT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterReconstructSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_RECONSTRUCT_RESOLUTION`.
  uint64_t set;
  // The number of grid steps per side. Default: 64.
  uint32_t resolution;
  // How many points shape each place. Default: 12.
  uint32_t neighbors;
  // Points that are farther away than this do not count. Default: found from the cloud.
  double radius;
  // How fast the influence of a point fades with its distance. Default: 0.15.
  double falloff;
  // Grid steps of free space around the cloud. Default: 2.5.
  double padding;
  // Repeated points count once (`merge`, default), all count (`keep`), or they are an error
  // (`stop`).
  int32_t duplicates;
  // Take the surface at this signed distance from the points. Default: 0.
  double level;
  // The size to work with when all points are at one place. Default: 1.
  double degenerate_scale;
  double limits;
  // Return a `ReconstructResult`: also which points shape each vertex. Default: false.
  uint8_t details;
} CraterReconstructSettings;

// Settings of `crater_remesh`. Begin with `CRATER_REMESH_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterRemeshSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_REMESH_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // More rounds make the triangles more even. Default: 5.
  uint32_t iterations;
  // Edges sharper than this many degrees stay where they are. Default: 30.0.
  double sharp_angle;
  // Open rims keep their shape and all their vertices, and only long edges get new ones. With
  // `false`, vertices on rims may also move along or disappear. Default: true.
  uint8_t keep_borders;
  // Vertices that stay exactly where they are.
  const uint32_t *protect;
  // How many numbers there are.
  size_t protect_count;
  // One number per triangle. The borders between different numbers stay.
  const uint32_t *regions;
  // How many numbers there are.
  size_t regions_count;
  // Whether sharp edges stay (`keep`, default) or are rounded (`ignore`).
  int32_t creases;
  // Edges change direction only where the surface stays `close` to the old one (default), or
  // wherever it helps (`free`).
  int32_t flips;
  // Edges longer than this many times `edge_length` are split. Default: 4/3.
  double split_above;
  // Edges shorter than this many times `edge_length` go. Default: 4/5.
  double collapse_below;
  // No triangle may turn by this many degrees or more in one step. Default: 90.
  double max_turn;
  // How far each round moves a vertex, from 0 to 1. Default: 0.2.
  double strength;
  // Needs `protect` or `regions`.
  double limits;
} CraterRemeshSettings;

// Settings of `crater_repair`. Begin with `CRATER_REPAIR_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterRepairSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_REPAIR_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Which holes to fill: `all` of them, only the `flat` ones, or `none`. Default: `all`.
  int32_t holes;
  // Join open rims that run along each other, at most this far apart. This works for whole
  // rims, not for single triangles. Default: only equal ones.
  double stitch;
  // `false` leaves out the step that joins rims. Vertices at the same position count as one
  // either way.
  uint8_t join;
  // The most edges a hole can have to count as flat. Default: 256. Needs `holes="flat"`.
  uint32_t max_hole_edges;
  // Which material new triangles get: the most `common` one at the rim (default), the one
  // with the `lowest` number, or that of the rim if it is the `same` all around; otherwise
  // the hole stays open. Needs `holes="flat"`; with `all`, new triangles get that of their
  // neighbours.
  int32_t hole_material;
  // Give an error when a hole cannot be filled, instead of leaving it open. Needs
  // `holes="flat"`.
  uint8_t strict;
  // Double triangles go (`remove`, default), stay (`keep`), or are an error (`stop`). `keep`
  // needs `holes="flat"` or `"none"`.
  int32_t duplicates;
  // `4` allows meshes four times as large as usual.
  double limits;
} CraterRepairSettings;

// Settings of `crater_sample_surface`. Begin with `CRATER_SAMPLE_SURFACE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSampleSurfaceSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SAMPLE_SURFACE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: 0.
  uint32_t seed;
  // Which numbers place the points: one from each of many equal parts of the surface
  // (`strata`, default), or the `halton` sequence.
  int32_t pattern;
  // No two samples are closer. There can then be fewer than asked for.
  double min_distance;
  // How often to look for a place for each sample. Default: 32. Needs `min_distance`.
  uint32_t attempts;
  // Give an error when not all samples find a place. Default: false. Needs `min_distance`.
  uint8_t exact_count;
} CraterSampleSurfaceSettings;

// Settings of `crater_segment`. Begin with `CRATER_SEGMENT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSegmentSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SEGMENT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: 30.0.
  double angle;
  // Divide where the material changes, too. Default: false.
  uint8_t materials;
  // One number per triangle. Regions do not cross from one number to another.
  const uint32_t *groups;
  // How many numbers there are.
  size_t groups_count;
  // One value per triangle, for `curvature_step`.
  const double *curvature;
  // How many numbers there are.
  size_t curvature_count;
  // Divide where `curvature` changes by more than this.
  double curvature_step;
  // Divide where the mean vertex normals of two neighbours differ by more than this many
  // degrees. Vertices at one place count with the mean of their normals.
  double normal_angle;
  double limits;
} CraterSegmentSettings;

// Settings of `crater_segment_from`. Begin with `CRATER_SEGMENT_FROM_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSegmentFromSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SEGMENT_FROM_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // A number for each start triangle. Default: 0, 1, 2 and so on.
  const uint32_t *labels;
  // How many numbers there are.
  size_t labels_count;
  // Triangles that no region reaches get regions of their own. Default: false.
  uint8_t rest;
  // Default: 30.0.
  double angle;
  uint8_t materials;
  const uint32_t *groups;
  // How many numbers there are.
  size_t groups_count;
  const double *curvature;
  // How many numbers there are.
  size_t curvature_count;
  double curvature_step;
  double normal_angle;
  double limits;
} CraterSegmentFromSettings;

// Settings of `crater_self_collisions`. Begin with `CRATER_SELF_COLLISIONS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSelfCollisionsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SELF_COLLISIONS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Which neighbours do not count: those that share a `corner` (default), those that share an
  // `edge`, or `none`.
  int32_t skip;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
} CraterSelfCollisionsSettings;

// Settings of `crater_self_imprint`. Begin with `CRATER_SELF_IMPRINT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSelfImprintSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SELF_IMPRINT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Which neighbours do not count: those that share a `corner` (default), those that share an
  // `edge`, or `none`.
  int32_t skip;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
  double limits;
} CraterSelfImprintSettings;

// Settings of `crater_self_intersection_lines`. Begin with `CRATER_SELF_INTERSECTION_LINES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSelfIntersectionLinesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SELF_INTERSECTION_LINES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  int32_t skip;
  double tolerance;
  double relative_tolerance;
  int32_t flat;
  double limits;
} CraterSelfIntersectionLinesSettings;

// Settings of `crater_separate`. Begin with `CRATER_SEPARATE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSeparateSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SEPARATE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Whether parts that share only a corner are one part (`corners`). Default: `edges`.
  int32_t connected_by;
} CraterSeparateSettings;

// Settings of `crater_sharp_edges`. Begin with `CRATER_SHARP_EDGES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSharpEdgesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SHARP_EDGES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: 30.0.
  double angle;
} CraterSharpEdgesSettings;

// Settings of `crater_signed_distances`. Begin with `CRATER_SIGNED_DISTANCES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSignedDistancesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SIGNED_DISTANCES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  uint8_t sheet;
} CraterSignedDistancesSettings;

// Settings of `crater_simplify`. Begin with `CRATER_SIMPLIFY_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSimplifySettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SIMPLIFY_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // The share of triangles to keep, above 0 and up to 1.
  double ratio;
  // The number of triangles to aim for, instead of `ratio`.
  uint32_t triangles;
  // Keep the rims of open surfaces. Default: true.
  uint8_t keep_borders;
  // Keep the lines where UVs, colours or materials change. Default: true.
  uint8_t keep_seams;
  // Stop before one step costs more than this: squared distance times area.
  double max_error;
  // No triangle may turn by more than this many degrees, 0 to 180, in one step.
  double max_turn;
  // Take many steps at once. The triangles become less even.
  uint8_t fast;
  // Put new vertices only on the edges they replace.
  uint8_t on_edges;
  // Where more than two triangles share an edge, or parts touch in one point only, vertices
  // stay (`fixed`, default), take part like the others (`free`), or are an error (`stop`).
  int32_t branching;
  // The same for edges whose two triangles disagree about the outside.
  int32_t conflicting;
  // Leave out steps after which a triangle would have no more than this area.
  double min_area;
  // Two vertices that become one mix their UVs and colours. Default: true.
  uint8_t blend;
  // Keep vertices that no triangle uses.
  uint8_t keep_unused;
} CraterSimplifySettings;

// Settings of `crater_slice`. Begin with `CRATER_SLICE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSliceSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SLICE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Vertices this close to the plane count as on it. Default: 0.
  double tolerance;
  // Also return the edges inside of faces that lie flat in the plane. Default: false.
  uint8_t flat_edges;
} CraterSliceSettings;

// Settings of `crater_slice_layers`. Begin with `CRATER_SLICE_LAYERS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSliceLayersSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SLICE_LAYERS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  double tolerance;
  uint8_t flat_edges;
} CraterSliceLayersSettings;

// Settings of `crater_smooth`. Begin with `CRATER_SMOOTH_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSmoothSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SMOOTH_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Default: 10.
  uint32_t iterations;
  // Do not let the mesh shrink. Default: true.
  uint8_t keep_volume;
  // How far each round moves a vertex, above 0 and up to 1. Default: 0.5.
  double strength;
  // What open rims do: stay `fixed` (default), move like the rest (`free`), or `slide` along
  // the rim.
  int32_t borders;
  // Whether near neighbours count more (`distance`). Default: `equal`.
  int32_t weights;
  // What vertices do at edges with more than two triangles.
  int32_t branching;
  // What vertices do where neighbours disagree about the outside.
  int32_t conflicting;
  // What vertices of triangles without area do.
  int32_t flat;
  // For `slide`: vertices stay where the line bends by more than this many degrees, 0 to 90.
  // Default: 60.
  double max_bend;
  // Stop when no vertex moves by more than this in a round.
  double stop_below;
} CraterSmoothSettings;

// Settings of `crater_split`. Begin with `CRATER_SPLIT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSplitSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SPLIT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Close both halves with a flat face. The mesh must be closed. Default: true.
  uint8_t cap;
  // The number the new faces get in `materials`, when the mesh has materials. Default: 0.
  uint32_t cap_material;
  // Vertices this close to the plane count as on it. Default: 0.
  double tolerance;
} CraterSplitSettings;

// Settings of `crater_subdivide`. Begin with `CRATER_SUBDIVIDE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSubdivideSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SUBDIVIDE_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Each level makes four triangles out of one. Default: 1.
  uint32_t levels;
  // Round the shape (Loop subdivision) instead of only adding triangles. Default: true.
  uint8_t smooth;
  // Leave open rims where they are instead of rounding them. Default: false.
  uint8_t keep_borders;
  // Vertices where the surface is not a simple one stay in place (`keep`, default) or are an
  // error (`stop`).
  int32_t irregular;
  double limits;
} CraterSubdivideSettings;

// Settings of `crater_subtract`. Begin with `CRATER_SUBTRACT_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterSubtractSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_SUBTRACT_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Accept meshes that are not closed. The result can then have holes or miss parts, because
  // an open surface has no clear inside. Default: false.
  uint8_t allow_open;
  // These meshes are open surfaces, like a cutting plane, and the space behind them counts as
  // their inside. A sheet has to reach past the other mesh on every side.
  int32_t sheets;
} CraterSubtractSettings;

// Settings of `crater_thicken`. Begin with `CRATER_THICKEN_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterThickenSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_THICKEN_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the new material goes. Default: `both`.
  int32_t side;
  // The number the new side walls get in `materials`. Default: that of the triangle at the
  // rim.
  uint32_t wall_material;
  // Whether the side walls have `sharp` edges (default) or vertices `shared` with the plate.
  int32_t walls;
  int32_t crossings;
  uint8_t stop_on_crossing;
  int32_t normals;
  double limits;
} CraterThickenSettings;

// Settings of `crater_triangle_neighbors`. Begin with `CRATER_TRIANGLE_NEIGHBORS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterTriangleNeighborsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_TRIANGLE_NEIGHBORS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterTriangleNeighborsSettings;

// Settings of `crater_triangulate`. Begin with `CRATER_TRIANGULATE_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterTriangulateSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_TRIANGULATE_HOLES`.
  uint64_t set;
  // The corners of all holes, one after the other.
  const double *holes;
  // How many of them there are, with two numbers each.
  size_t holes_count;
  // How many corners each hole has.
  const uint32_t *hole_sizes;
  // How many numbers there are.
  size_t hole_sizes_count;
  // Add points until no angle is smaller than this many degrees.
  double min_angle;
  // Add points until no triangle is larger.
  double max_area;
  // Lines inside the outline that must become edges: both ends of each, (n, 2, 2).
  const double *lines;
  // How many of them there are, with two numbers each.
  size_t lines_count;
  // The most points to add. Needs `min_angle` or `max_area`.
  uint32_t max_points;
  // Give an error when the angle or area cannot be reached. Default: false. Needs `min_angle`
  // or `max_area`.
  uint8_t strict;
  double limits;
} CraterTriangulateSettings;

// Settings of `crater_triangulate_points`. Begin with `CRATER_TRIANGULATE_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterTriangulatePointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_TRIANGULATE_POINTS_DUPLICATES`.
  uint64_t set;
  int32_t duplicates;
  double limits;
} CraterTriangulatePointsSettings;

// Settings of `crater_union`. Begin with `CRATER_UNION_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterUnionSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_UNION_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the meshes are: a matrix for each of them, with 16 numbers, column after column.
  const float *places;
  // How many matrices there are.
  size_t places_count;
  // Default: false.
  uint8_t allow_open;
  int32_t sheets;
} CraterUnionSettings;

// Settings of `crater_unique_points`. Begin with `CRATER_UNIQUE_POINTS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterUniquePointsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_UNIQUE_POINTS_NORMALS`.
  uint64_t set;
  // One per point. Points at one place then only count as repeated when their normals are
  // equal, too.
  const double *normals;
  // How many of them there are, with three numbers each.
  size_t normals_count;
  // Normals up to this many degrees apart count as equal. Default: only the same numbers.
  double normal_angle;
  double limits;
} CraterUniquePointsSettings;

// Settings of `crater_vertex_neighbors`. Begin with `CRATER_VERTEX_NEIGHBORS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterVertexNeighborsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_VERTEX_NEIGHBORS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Within this many edges. Default: 1.
  uint32_t rings;
  // Instead: how far away.
  double distance;
  // Only the last ring, not the ones before it. Default: false.
  uint8_t only;
  // The vertex itself is in its own list, too. Default: false.
  uint8_t include_self;
  double limits;
} CraterVertexNeighborsSettings;

// Settings of `crater_vertex_normals`. Begin with `CRATER_VERTEX_NORMALS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterVertexNormalsSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_VERTEX_NORMALS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Which faces count more: large ones (`area`, default), wide corners (`angle`), or none
  // (`equal`).
  int32_t weights;
} CraterVertexNormalsSettings;

// Settings of `crater_volumes`. Begin with `CRATER_VOLUMES_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterVolumesSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_VOLUMES_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Loose open pieces go into the space around them (`connect`, default), are left out
  // (`ignore`), or are an error (`stop`).
  int32_t open;
  // Also return the space around everything, as a mesh that faces inwards. Default: false.
  uint8_t outside;
  // Faces that lie exactly on each other stay as many walls instead of one. Default: false.
  uint8_t keep_stacks;
  double limits;
} CraterVolumesSettings;

// Settings of `crater_weld`. Begin with `CRATER_WELD_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterWeldSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_WELD_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Join all vertices that are closer than this. Default: 0.0.
  double distance;
  // All vertices at one place give their normal, UV and colour, and not only the first.
  // Default: false.
  uint8_t average;
  // Which double triangles stay: all (`keep`), or not those with the `same` side outside
  // (default), or none with `any` side.
  int32_t duplicates;
  // Triangles go when their area is not above this. -1 keeps even those without any. Default:
  // 0.
  double flat_below;
  // Keep vertices that no triangle uses. Default: false.
  uint8_t keep_unused;
} CraterWeldSettings;

// Settings of `crater_winding_numbers`. Begin with `CRATER_WINDING_NUMBERS_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterWindingNumbersSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_WINDING_NUMBERS_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
} CraterWindingNumbersSettings;

// Settings of `crater_preview`. Begin with `CRATER_PREVIEW_SETTINGS_INIT`, and add the bit of
// every setting that you change to `set`. All others keep their default.
typedef struct CraterPreviewSettings {
  // The size of this struct.
  uint32_t struct_size;
  uint32_t reserved;
  // Which settings are there, as bits such as `CRATER_PREVIEW_REJECT`.
  uint64_t set;
  // The defects that are an error, as bits of `CraterDefect`.
  uint32_t reject;
  // For creases in `reject`, in degrees. Default: 30.
  double crease_angle;
  // Where the first mesh is: 16 numbers, column after column.
  float place[16];
  // Accept meshes that are not closed. The result can then have holes or miss parts, because
  // an open surface has no clear inside. Default: false.
  uint8_t allow_open;
  // These meshes are open surfaces, like a cutting plane, and the space behind them counts as
  // their inside. A sheet has to reach past the other mesh on every side.
  int32_t sheets;
} CraterPreviewSettings;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Why the last call of this thread failed, in UTF-8. Empty when it worked.
// The text belongs to Crater and stays until the next call of this thread.
const char *crater_last_error(void);

// The version of the library, for example `1.1.1`.
const char *crater_version(void);

// Makes a mesh. Crater copies the arrays.
enum CraterStatus crater_mesh_new(const struct CraterMeshArrays *arrays, struct CraterMesh **out);

// A second handle for the same mesh. Nothing is copied, and each handle is
// freed on its own.
enum CraterStatus crater_mesh_share(const struct CraterMesh *mesh, struct CraterMesh **out);

// Frees a mesh, and what a GPU holds for it. NULL is fine.
void crater_mesh_free(struct CraterMesh *mesh);

// The arrays of a mesh, without a copy. They belong to the mesh and stay
// until it is freed. What the mesh does not have is NULL.
enum CraterStatus crater_mesh_arrays(const struct CraterMesh *mesh, struct CraterMeshArrays *out);

// For the result of a Boolean, the number of the mesh that each triangle
// comes from: 0 is the first one. There is one for each triangle, and they
// belong to the mesh. NULL for other meshes.
const uint32_t *crater_mesh_operands(const struct CraterMesh *mesh);

// A moved copy. `matrix` has 16 numbers, column after column.
enum CraterStatus crater_mesh_transform(const struct CraterMesh *mesh,
                                        const float *matrix,
                                        struct CraterMesh **out);

// Reads STL, OBJ, PLY or Crater's own format. The content says which one it
// is. `path` is in UTF-8.
enum CraterStatus crater_read_file(const char *path,
                                   const struct CraterReadSettings *settings,
                                   struct CraterMesh **out);

// The same from the bytes of a file.
enum CraterStatus crater_read_bytes(const uint8_t *bytes,
                                    size_t count,
                                    const struct CraterReadSettings *settings,
                                    struct CraterMesh **out);

// Writes a mesh to a file. `format` is a `CraterFormat`.
enum CraterStatus crater_write_file(const struct CraterMesh *mesh,
                                    const char *path,
                                    int32_t format);

// Writes a mesh into memory. The result is an array of bytes.
enum CraterStatus crater_write_bytes(const struct CraterMesh *mesh,
                                     int32_t format,
                                     struct CraterResult **out);

// Frees what the CPU remembers of recent Booleans.
enum CraterStatus crater_clear_cache(void);

// The value of a result. It belongs to the result, and so does everything
// inside.
const struct CraterValue *crater_result_value(const struct CraterResult *result);

// Frees a result. Meshes that you got with `crater_mesh_share` stay. NULL is
// fine.
void crater_result_free(struct CraterResult *result);

// What the value is. NULL is nothing.
enum CraterKind crater_value_kind(const struct CraterValue *value);

// A number, or 0 or 1 for a flag. NaN for everything else.
double crater_value_number(const struct CraterValue *value);

// A text in UTF-8, or the type of a report. NULL for everything else.
const char *crater_value_text(const struct CraterValue *value);

// The numbers of an array, without a copy. `crater_value_kind` says which
// type they have, and `crater_value_count` how many there are. NULL for
// everything else.
const void *crater_value_array(const struct CraterValue *value);

// How many numbers an array has, or how many values a list or an object.
size_t crater_value_count(const struct CraterValue *value);

// How many numbers of an array belong together, for example 3 for points.
size_t crater_value_columns(const struct CraterValue *value);

// A value of a list or an object. NULL when there are not so many.
const struct CraterValue *crater_value_item(const struct CraterValue *value, size_t index);

// The name of a field of an object.
const char *crater_value_name(const struct CraterValue *value, size_t index);

// The field with this name. NULL when there is none.
const struct CraterValue *crater_value_field(const struct CraterValue *value, const char *name);

// A mesh inside a result. It belongs to the result: `crater_mesh_share`
// gives you one of your own. NULL for everything else.
const struct CraterMesh *crater_value_mesh(const struct CraterValue *value);

// The same for a mesh on the GPU: `crater_gpu_mesh_share` gives you one of
// your own.
const struct CraterGpuMesh *crater_value_gpu_mesh(const struct CraterValue *value);

// From here on Crater collects what the engine tells about every operation
// of this thread: where each triangle and vertex of a result comes from, and
// all reports. The operations take longer meanwhile. On the GPU they do not
// take a mesh that is only there.
enum CraterStatus crater_details_start(void);

// Stops, and returns a list with one object for each operation. It has:
//
// - `operation`: its name
// - `sources`: for each mesh of the result where its parts come from:
//   `triangles`, `meshes` and `vertices`. The vertices have `vertices`,
//   `triangles`, `weights` and `meshes`. -1 stands for something new
// - `reports`: a `report` with the fields that the Rust library gives it
//   (`crater_value_text` has its type, which ends with `Rows` when it is many
//   of them, with an array for each field), and `inputs` and `vertices`, which
//   say what its numbers mean
enum CraterStatus crater_details_finish(struct CraterResult **out);

// Connects to the fastest GPU. That takes a moment, so keep it. An error
// says why there is none, and nothing goes to the CPU by itself.
enum CraterStatus crater_gpu_new(struct CraterGpu **out);

// `which` is a `CraterGpuText`. NULL for another number.
const char *crater_gpu_text(const struct CraterGpu *gpu, int32_t which);

// Ends the connection and frees everything on the GPU, also what other
// handles still show. They give errors from then on.
enum CraterStatus crater_gpu_close(const struct CraterGpu *gpu);

// Frees the handle. The connection ends when nothing on the GPU needs it any
// more. NULL is fine.
void crater_gpu_free(struct CraterGpu *gpu);

// Frees what the GPU holds for a mesh. It goes with the mesh anyway.
enum CraterStatus crater_gpu_release(const struct CraterGpu *gpu, const struct CraterMesh *mesh);

// A second handle for the same mesh. Nothing is copied.
enum CraterStatus crater_gpu_mesh_share(const struct CraterGpuMesh *mesh,
                                        struct CraterGpuMesh **out);

// NULL is fine.
void crater_gpu_mesh_free(struct CraterGpuMesh *mesh);

// Copies the mesh into ordinary memory.
enum CraterStatus crater_gpu_mesh_read(const struct CraterGpuMesh *mesh, struct CraterMesh **out);

enum CraterStatus crater_gpu_mesh_info(const struct CraterGpuMesh *mesh,
                                       struct CraterGpuMeshInfo *out);

// Copies arrays of the mesh from the GPU into your memory.
enum CraterStatus crater_gpu_mesh_read_into(const struct CraterGpuMesh *mesh,
                                            const struct CraterMeshMemory *memory);

// NULL is fine.
void crater_gpu_result_free(struct CraterGpuResult *result);

// Copies the result into ordinary memory, with the same fields that the
// operation has on the CPU.
enum CraterStatus crater_gpu_result_read(const struct CraterGpuResult *result,
                                         struct CraterResult **out);

// 1 when the CPU finished the result, and it was copied to the GPU.
uint8_t crater_gpu_result_uploaded(const struct CraterGpuResult *result);

// How many arrays there are.
size_t crater_gpu_result_count(const struct CraterGpuResult *result);

enum CraterStatus crater_gpu_result_info(const struct CraterGpuResult *result,
                                         size_t index,
                                         struct CraterGpuArrayInfo *out);

// Copies one array from the GPU into your memory, which has `bytes` bytes.
enum CraterStatus crater_gpu_result_read_into(const struct CraterGpuResult *result,
                                              size_t index,
                                              void *memory,
                                              size_t bytes);

// A copy of a mesh with other positions, for animated meshes. What the GPU
// holds for rays and nearest points moves over to the copy, so they go on
// without preparing it again. Pass the copy the next time. `count` is the
// number of vertices.
enum CraterStatus crater_gpu_move_vertices(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const float *positions,
                                           size_t count,
                                           struct CraterMesh **out);

// The same with a result that stays on the GPU. `crater_gpu_chain_raycast`
// and `crater_gpu_chain_closest_points` take it.
enum CraterStatus crater_gpu_keep_move_vertices(const struct CraterGpu *gpu,
                                                const struct CraterMesh *mesh,
                                                const struct CraterNewPositions *positions,
                                                struct CraterGpuMesh **out);

// The same for a mesh that is only on the GPU. It has to come from
// `crater_gpu_keep_move_vertices` or from here, and it goes in only once.
enum CraterStatus crater_gpu_chain_keep_move_vertices(const struct CraterGpu *gpu,
                                                      const struct CraterGpuMesh *mesh,
                                                      const struct CraterNewPositions *positions,
                                                      struct CraterGpuMesh **out);

// The bytes of a binary PLY file, written by the GPU. `crater_write_bytes`
// has the other formats.
enum CraterStatus crater_gpu_to_ply(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    struct CraterResult **out);

// The same, and the bytes stay on the GPU. The CPU writes a mesh with more
// than positions.
enum CraterStatus crater_gpu_keep_to_ply(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         struct CraterGpuResult **out);

// Puts the second mesh into this place, and cuts. `matrix` has 16 numbers,
// column after column.
enum CraterStatus crater_gpu_preview_move(const struct CraterGpuPreview *preview,
                                          const float *matrix);

// The size of the result. Some vertices are not used by any triangle.
enum CraterStatus crater_gpu_preview_info(const struct CraterGpuPreview *preview,
                                          struct CraterGpuMeshInfo *out);

// Copies arrays of the result into your memory. What lies behind the result
// there stays as it was.
enum CraterStatus crater_gpu_preview_read_into(const struct CraterGpuPreview *preview,
                                               const struct CraterMeshMemory *memory);

// The result as a mesh of its own, without unused vertices.
enum CraterStatus crater_gpu_preview_read(const struct CraterGpuPreview *preview,
                                          struct CraterMesh **out);

// The result in the memory of the GPU. Later moves do not change it.
enum CraterStatus crater_gpu_preview_keep(const struct CraterGpuPreview *preview,
                                          struct CraterGpuMesh **out);

// NULL is fine.
void crater_gpu_preview_free(struct CraterGpuPreview *preview);

// Begins a batch. The arrays that you pass to it have to stay until it ran.
enum CraterStatus crater_gpu_batch_new(const struct CraterGpu *gpu, struct CraterGpuBatch **out);

// NULL is fine.
void crater_gpu_batch_free(struct CraterGpuBatch *batch);

// Runs the calls, and empties the batch. `out` has room for one result for
// each call, in the same order. For an operation that returns a mesh, its
// value is that mesh.
enum CraterStatus crater_gpu_batch_run(struct CraterGpuBatch *batch,
                                       struct CraterResult **out,
                                       size_t count);

// The same with results that stay on the GPU: `meshes` for operations that
// return a mesh, and `results` for the others. The other one is NULL.
enum CraterStatus crater_gpu_batch_keep(struct CraterGpuBatch *batch,
                                        struct CraterGpuMesh **meshes,
                                        struct CraterGpuResult **results,
                                        size_t count);

// Opens the graphics device of another program in this process, such as a game
// engine, so that both can share buffers. `system` is a `CraterGpuSystem`. An
// error says when that is not possible: DirectX 11 and OpenGL cannot.
//
// With Vulkan, only one `CraterGpu` can use a device at a time, and everything
// of it has to be freed before the device is destroyed.
enum CraterStatus crater_gpu_new_shared(int32_t system, void *device, struct CraterGpu **out);

// Creates a `VkDevice` in the place of `vkCreateDevice`, so that Crater can
// share buffers with it. It has all that `create_info` asks for. Crater adds a
// queue for itself, and the extensions and features that it needs.
//
// `out` gets the `VkDevice`, which is yours. `queue_family` gets the family of
// Crater's queue, and can be NULL. When you draw in another family, shared
// buffers need `VK_SHARING_MODE_CONCURRENT` for both.
enum CraterStatus crater_vulkan_create_device(const struct CraterVulkanRequest *request,
                                              void **out,
                                              uint32_t *queue_family);

// Copies arrays of the mesh into buffers of another program on the same GPU.
// Nothing goes through ordinary memory.
//
// Crater has a queue of its own. `wait` says when the other program no longer
// needs what is in the buffers. NULL when that is already so. `signal` happens
// when the copy is there. With NULL, this function waits for the copy.
enum CraterStatus crater_gpu_mesh_copy_to_buffers(const struct CraterGpuMesh *mesh,
                                                  const struct CraterGpuMeshBuffers *buffers,
                                                  const struct CraterGpuEvent *wait,
                                                  const struct CraterGpuEvent *signal);

// A mesh from buffers of another program on the same GPU. It is a copy, made
// after `wait`, or at once when that is NULL. The buffers have to live until
// then. Every index has to be below `vertex_count`: Crater does not check it.
enum CraterStatus crater_gpu_mesh_from_buffers(const struct CraterGpu *gpu,
                                               const struct CraterGpuMeshBuffers *buffers,
                                               size_t vertex_count,
                                               size_t triangle_count,
                                               const struct CraterGpuEvent *wait,
                                               struct CraterGpuMesh **out);

// As `crater_gpu_mesh_copy_to_buffers`, with the result of the last move.
enum CraterStatus crater_gpu_preview_copy_to_buffers(const struct CraterGpuPreview *preview,
                                                     const struct CraterGpuMeshBuffers *buffers,
                                                     const struct CraterGpuEvent *wait,
                                                     const struct CraterGpuEvent *signal);

// Copies one array of a result into a buffer of another program, from this
// offset on. `wait` and `signal` as in `crater_gpu_mesh_copy_to_buffers`.
enum CraterStatus crater_gpu_result_copy_to_buffer(const struct CraterGpuResult *result,
                                                   size_t index,
                                                   void *buffer,
                                                   uint64_t offset,
                                                   const struct CraterGpuEvent *wait,
                                                   const struct CraterGpuEvent *signal);

// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
//
// `source`: 3 numbers each.
//
// The result is an object:
// - `matrix`
// - `iterations`
// - `scale`
// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
// surface.
// - `converged`: false when it stopped only because of `iterations`.
enum CraterStatus crater_align(const struct CraterMesh *target,
                               const float *source,
                               size_t source_count,
                               const struct CraterAlignSettings *settings,
                               struct CraterResult **out);

// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
//
// `source`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `matrix`
// - `iterations`
// - `scale`
// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
// surface.
// - `converged`: false when it stopped only because of `iterations`.
enum CraterStatus crater_gpu_align(const struct CraterGpu *gpu,
                                   const struct CraterMesh *target,
                                   const float *source,
                                   size_t source_count,
                                   const struct CraterAlignSettings *settings,
                                   struct CraterResult **out);

// The movement that lays points, or the vertices of a mesh, onto the surface of `target` (ICP).
//
// `source`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_align(const struct CraterGpu *gpu,
                                        const struct CraterMesh *target,
                                        const float *source,
                                        size_t source_count,
                                        const struct CraterAlignSettings *settings,
                                        struct CraterGpuResult **out);

// The movement that lays one point cloud onto another, without a mesh.
//
// `source`: 3 numbers each.
//
// `target`: 3 numbers each.
//
// The result is an object:
// - `matrix`
// - `iterations`
// - `scale`
// - `rms`: The root mean square distance that is left. For the method `planes`, straight to the
// surface.
// - `converged`: false when it stopped only because of `iterations`.
enum CraterStatus crater_align_points(const float *source,
                                      size_t source_count,
                                      const float *target,
                                      size_t target_count,
                                      const struct CraterAlignPointsSettings *settings,
                                      struct CraterResult **out);

// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
// surfaces are cut at once where that works, and one after the other where it does not. With
// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
enum CraterStatus crater_boolean_chain(const struct CraterMesh *mesh,
                                       const struct CraterStep *steps,
                                       size_t count,
                                       const struct CraterBooleanChainSettings *settings,
                                       struct CraterMesh **out);

// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
// surfaces are cut at once where that works, and one after the other where it does not. With
// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_boolean_chain(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const struct CraterStep *steps,
                                           size_t count,
                                           const struct CraterBooleanChainSettings *settings,
                                           struct CraterMesh **out);

// Several Booleans in a row: the first mesh, and what to do with each of the next ones. All
// surfaces are cut at once where that works, and one after the other where it does not. With
// `tolerance`, `relative_tolerance`, `flat` or `limits`, only all at once.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_boolean_chain(const struct CraterGpu *gpu,
                                                const struct CraterMesh *mesh,
                                                const struct CraterStep *steps,
                                                size_t count,
                                                const struct CraterBooleanChainSettings *settings,
                                                struct CraterGpuMesh **out);

// A box around the origin, with normals and UVs, like all shapes here.
enum CraterStatus crater_box(double width, double height, double depth, struct CraterMesh **out);

// A cylinder with round ends. `height` is that of the straight part.
enum CraterStatus crater_capsule(double radius,
                                 double height,
                                 uint32_t segments,
                                 uint32_t rings,
                                 uint32_t height_segments,
                                 struct CraterMesh **out);

// The nearest place on the surface for each point.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `distances`
// - `triangles`
// - `points`
enum CraterStatus crater_closest_points(const struct CraterMesh *mesh,
                                        const float *points,
                                        size_t points_count,
                                        const struct CraterClosestPointsSettings *settings,
                                        struct CraterResult **out);

// The nearest place on the surface for each point.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `distances`
// - `triangles`
// - `points`
enum CraterStatus crater_gpu_closest_points(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const float *points,
                                            size_t points_count,
                                            const struct CraterClosestPointsSettings *settings,
                                            struct CraterResult **out);

// The nearest place on the surface for each point.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_closest_points(const struct CraterGpu *gpu,
                                                 const struct CraterMesh *mesh,
                                                 const float *points,
                                                 size_t points_count,
                                                 const struct CraterClosestPointsSettings *settings,
                                                 struct CraterGpuResult **out);

// The nearest place on the surface for each point.
//
// `points`: 3 numbers each.
//
// This one takes a mesh that is only on the GPU.
// The result is an object:
// - `distances`
// - `triangles`
// - `points`
enum CraterStatus crater_gpu_chain_closest_points(const struct CraterGpu *gpu,
                                                  const struct CraterGpuMesh *mesh,
                                                  const float *points,
                                                  size_t points_count,
                                                  const struct CraterClosestPointsSettings *settings,
                                                  struct CraterResult **out);

// The nearest place on the surface for each point.
//
// `points`: 3 numbers each.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_closest_points(const struct CraterGpu *gpu,
                                                       const struct CraterGpuMesh *mesh,
                                                       const float *points,
                                                       size_t points_count,
                                                       const struct CraterClosestPointsSettings *settings,
                                                       struct CraterGpuResult **out);

// Adds a `crater_gpu_closest_points` to a batch.
enum CraterStatus crater_gpu_batch_closest_points(struct CraterGpuBatch *batch,
                                                  const struct CraterMesh *mesh,
                                                  const float *points,
                                                  size_t points_count,
                                                  const struct CraterClosestPointsSettings *settings);

// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
//
// The result is an array.
enum CraterStatus crater_collisions(const struct CraterMesh *first,
                                    const struct CraterMesh *second,
                                    const struct CraterCollisionsSettings *settings,
                                    struct CraterResult **out);

// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_collisions(const struct CraterGpu *gpu,
                                        const struct CraterMesh *first,
                                        const struct CraterMesh *second,
                                        const struct CraterCollisionsSettings *settings,
                                        struct CraterResult **out);

// The triangles of two meshes that touch or cut each other, as pairs, two numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_collisions(const struct CraterGpu *gpu,
                                             const struct CraterMesh *first,
                                             const struct CraterMesh *second,
                                             const struct CraterCollisionsSettings *settings,
                                             struct CraterGpuResult **out);

// How different two surfaces are, for example before and after `simplify`.
//
// The result is an object:
// - `mean`
// - `rms`: The root mean square distance.
// - `max`: The largest distance that was measured (Hausdorff distance).
// - `max_at_most`: The largest distance cannot be above this.
// - `rms_a_to_b`
// - `rms_b_to_a`
// - `max_a_to_b`
// - `max_b_to_a`
enum CraterStatus crater_compare(const struct CraterMesh *first,
                                 const struct CraterMesh *second,
                                 const struct CraterCompareSettings *settings,
                                 struct CraterResult **out);

// How different two surfaces are, for example before and after `simplify`.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mean`
// - `rms`: The root mean square distance.
// - `max`: The largest distance that was measured (Hausdorff distance).
// - `max_at_most`: The largest distance cannot be above this.
// - `rms_a_to_b`
// - `rms_b_to_a`
// - `max_a_to_b`
// - `max_b_to_a`
enum CraterStatus crater_gpu_compare(const struct CraterGpu *gpu,
                                     const struct CraterMesh *first,
                                     const struct CraterMesh *second,
                                     const struct CraterCompareSettings *settings,
                                     struct CraterResult **out);

// How different two surfaces are, for example before and after `simplify`.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_compare(const struct CraterGpu *gpu,
                                          const struct CraterMesh *first,
                                          const struct CraterMesh *second,
                                          const struct CraterCompareSettings *settings,
                                          struct CraterGpuResult **out);

// How far two clouds are from each other.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
//
// The result is an object:
// - `rms`: The root mean square distance in both directions.
// - `max`
// - `rms_a_to_b`
// - `rms_b_to_a`
// - `used_a`: How many points of the first cloud counted.
// - `used_b`
// - `pairs_a_to_b`
// - `pairs_b_to_a`
enum CraterStatus crater_compare_points(const float *first,
                                        size_t first_count,
                                        const float *second,
                                        size_t second_count,
                                        const struct CraterComparePointsSettings *settings,
                                        struct CraterResult **out);

// The connected part that each triangle belongs to. For `connected_by` see `separate`.
//
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_components(const struct CraterMesh *mesh,
                                    const struct CraterComponentsSettings *settings,
                                    struct CraterResult **out);

// The connected part that each triangle belongs to. For `connected_by` see `separate`.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_gpu_components(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const struct CraterComponentsSettings *settings,
                                        struct CraterResult **out);

// The connected part that each triangle belongs to. For `connected_by` see `separate`.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_components(const struct CraterGpu *gpu,
                                             const struct CraterMesh *mesh,
                                             const struct CraterComponentsSettings *settings,
                                             struct CraterGpuResult **out);

// The connected part that each triangle belongs to. For `connected_by` see `separate`.
//
// This one takes a mesh that is only on the GPU.
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_gpu_chain_components(const struct CraterGpu *gpu,
                                              const struct CraterGpuMesh *mesh,
                                              const struct CraterComponentsSettings *settings,
                                              struct CraterResult **out);

// The connected part that each triangle belongs to. For `connected_by` see `separate`.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_components(const struct CraterGpu *gpu,
                                                   const struct CraterGpuMesh *mesh,
                                                   const struct CraterComponentsSettings *settings,
                                                   struct CraterGpuResult **out);

// Adds a `crater_gpu_components` to a batch.
enum CraterStatus crater_gpu_batch_components(struct CraterGpuBatch *batch,
                                              const struct CraterMesh *mesh,
                                              const struct CraterComponentsSettings *settings);

// A cone. A `top_radius` above 0 cuts the tip off.
//
// `caps`: a `CraterCaps`.
enum CraterStatus crater_cone(double radius,
                              double top_radius,
                              double height,
                              uint32_t segments,
                              uint32_t height_segments,
                              int32_t caps,
                              struct CraterMesh **out);

// Like `collisions`, with the points where each pair meets.
//
// The result is an object:
// - `triangles`: Pairs of triangles, two numbers each: first mesh, second mesh.
// - `offsets`: The points of contact i are `offsets[i]` to `offsets[i + 1]`: one point, the two
// ends of a line, or the corners of a shared area.
// - `points`
// - `flat`: Both triangles lie in one plane.
enum CraterStatus crater_contacts(const struct CraterMesh *first,
                                  const struct CraterMesh *second,
                                  const struct CraterContactsSettings *settings,
                                  struct CraterResult **out);

// Which points are inside the closed mesh.
//
// `points`: 3 numbers each.
//
// The result is an array of bytes, 0 or 1.
enum CraterStatus crater_contains(const struct CraterMesh *mesh,
                                  const float *points,
                                  size_t points_count,
                                  const struct CraterContainsSettings *settings,
                                  struct CraterResult **out);

// Which points are inside the closed mesh.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array of bytes, 0 or 1.
enum CraterStatus crater_gpu_contains(const struct CraterGpu *gpu,
                                      const struct CraterMesh *mesh,
                                      const float *points,
                                      size_t points_count,
                                      const struct CraterContainsSettings *settings,
                                      struct CraterResult **out);

// Which points are inside the closed mesh.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_contains(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const float *points,
                                           size_t points_count,
                                           const struct CraterContainsSettings *settings,
                                           struct CraterGpuResult **out);

// Adds a `crater_gpu_contains` to a batch.
enum CraterStatus crater_gpu_batch_contains(struct CraterGpuBatch *batch,
                                            const struct CraterMesh *mesh,
                                            const float *points,
                                            size_t points_count,
                                            const struct CraterContainsSettings *settings);

// The smallest convex mesh around points or around a mesh.
//
// `points`: 3 numbers each.
enum CraterStatus crater_convex_hull(const float *points,
                                     size_t points_count,
                                     const struct CraterConvexHullSettings *settings,
                                     struct CraterMesh **out);

// The smallest convex mesh around points or around a mesh.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_convex_hull(const struct CraterGpu *gpu,
                                         const float *points,
                                         size_t points_count,
                                         const struct CraterConvexHullSettings *settings,
                                         struct CraterMesh **out);

// The smallest convex mesh around points or around a mesh.
//
// `points`: 3 numbers each.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_convex_hull(const struct CraterGpu *gpu,
                                              const float *points,
                                              size_t points_count,
                                              const struct CraterConvexHullSettings *settings,
                                              struct CraterGpuMesh **out);

// The corners of the convex outline around flat points, two numbers each, counterclockwise.
// They are the numbers of the points. For the settings see `convex_hull`.
//
// `points`: 2 numbers each.
//
// The result is an array.
enum CraterStatus crater_convex_hull_2d(const float *points,
                                        size_t points_count,
                                        const struct CraterConvexHull2dSettings *settings,
                                        struct CraterResult **out);

// How strongly the surface bends at each vertex.
//
// The result is an object:
// - `mean`: Positive where the surface bulges outwards.
// - `gaussian`
// - `min`: The smaller of the two main curvatures.
// - `max`
// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
// 6 a valley.
// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
// - `curvedness`: With `details`: how strongly the place bends in all.
enum CraterStatus crater_curvature(const struct CraterMesh *mesh,
                                   const struct CraterCurvatureSettings *settings,
                                   struct CraterResult **out);

// How strongly the surface bends at each vertex.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mean`: Positive where the surface bulges outwards.
// - `gaussian`
// - `min`: The smaller of the two main curvatures.
// - `max`
// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
// 6 a valley.
// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
// - `curvedness`: With `details`: how strongly the place bends in all.
enum CraterStatus crater_gpu_curvature(const struct CraterGpu *gpu,
                                       const struct CraterMesh *mesh,
                                       const struct CraterCurvatureSettings *settings,
                                       struct CraterResult **out);

// How strongly the surface bends at each vertex.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_curvature(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const struct CraterCurvatureSettings *settings,
                                            struct CraterGpuResult **out);

// How strongly the surface bends at each vertex.
//
// This one takes a mesh that is only on the GPU.
// The result is an object:
// - `mean`: Positive where the surface bulges outwards.
// - `gaussian`
// - `min`: The smaller of the two main curvatures.
// - `max`
// - `kinds`: With `details`: 0 not known, 1 flat, 2 a bump, 3 a hollow, 4 a saddle, 5 a ridge,
// 6 a valley.
// - `shape_index`: With `details`: from -1 (hollow) over 0 (saddle) to 1 (bump).
// - `curvedness`: With `details`: how strongly the place bends in all.
enum CraterStatus crater_gpu_chain_curvature(const struct CraterGpu *gpu,
                                             const struct CraterGpuMesh *mesh,
                                             const struct CraterCurvatureSettings *settings,
                                             struct CraterResult **out);

// How strongly the surface bends at each vertex.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_curvature(const struct CraterGpu *gpu,
                                                  const struct CraterGpuMesh *mesh,
                                                  const struct CraterCurvatureSettings *settings,
                                                  struct CraterGpuResult **out);

// Adds a `crater_gpu_curvature` to a batch.
enum CraterStatus crater_gpu_batch_curvature(struct CraterGpuBatch *batch,
                                             const struct CraterMesh *mesh,
                                             const struct CraterCurvatureSettings *settings);

// The directions in which the surface bends least and most at each vertex.
//
// The result is an object:
// - `min`: Along the smaller curvature.
// - `max`
enum CraterStatus crater_curvature_directions(const struct CraterMesh *mesh,
                                              const struct CraterCurvatureDirectionsSettings *settings,
                                              struct CraterResult **out);

// A cylinder. `caps` closes both ends, none, or only the `start` (bottom) or `end`.
//
// `caps`: a `CraterCaps`.
enum CraterStatus crater_cylinder(double radius,
                                  double height,
                                  uint32_t segments,
                                  uint32_t height_segments,
                                  int32_t caps,
                                  struct CraterMesh **out);

// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
// that should not move need a target, too.
//
// `targets`: 3 numbers each.
//
// The result is an object:
// - `mesh`
// - `converged`
enum CraterStatus crater_deform(const struct CraterMesh *mesh,
                                const uint32_t *vertices,
                                size_t vertices_count,
                                const float *targets,
                                size_t targets_count,
                                const struct CraterDeformSettings *settings,
                                struct CraterResult **out);

// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
// that should not move need a target, too.
//
// `targets`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`
// - `converged`
enum CraterStatus crater_gpu_deform(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    const uint32_t *vertices,
                                    size_t vertices_count,
                                    const float *targets,
                                    size_t targets_count,
                                    const struct CraterDeformSettings *settings,
                                    struct CraterResult **out);

// Moves some vertices to `targets`, three numbers each; the surface follows smoothly. Vertices
// that should not move need a target, too.
//
// `targets`: 3 numbers each.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`
// - `converged`
enum CraterStatus crater_gpu_keep_deform(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         const uint32_t *vertices,
                                         size_t vertices_count,
                                         const float *targets,
                                         size_t targets_count,
                                         const struct CraterDeformSettings *settings,
                                         struct CraterResult **out);

// The smallest distance between two meshes, and where it is.
//
// The result is an object:
// - `distance`: Between the two surfaces, 0 where they touch.
// - `touching`
// - `overlapping`: Both meshes are closed and share some volume, even if their surfaces do not
// touch.
// - `point_a`
// - `point_b`
// - `triangle_a`
// - `triangle_b`
enum CraterStatus crater_distance(const struct CraterMesh *first,
                                  const struct CraterMesh *second,
                                  const struct CraterDistanceSettings *settings,
                                  struct CraterResult **out);

// The distance to the mesh on a grid around it.
//
// The result is an object:
// - `values`: `values[x, y, z]`.
// - `size`: How many numbers there are along x, y and z.
// - `min`: Where the first value is.
// - `max`: Where the last value is.
// - `triangles`: From `distance_field` with `triangles`: the nearest triangle for each value.
enum CraterStatus crater_distance_field(const struct CraterMesh *mesh,
                                        const struct CraterDistanceFieldSettings *settings,
                                        struct CraterResult **out);

// The distance to the mesh on a grid around it.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `values`: `values[x, y, z]`.
// - `size`: How many numbers there are along x, y and z.
// - `min`: Where the first value is.
// - `max`: Where the last value is.
// - `triangles`: From `distance_field` with `triangles`: the nearest triangle for each value.
enum CraterStatus crater_gpu_distance_field(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const struct CraterDistanceFieldSettings *settings,
                                            struct CraterResult **out);

// The distance to the mesh on a grid around it.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_distance_field(const struct CraterGpu *gpu,
                                                 const struct CraterMesh *mesh,
                                                 const struct CraterDistanceFieldSettings *settings,
                                                 struct CraterGpuResult **out);

// One point for every cube of this size.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `points`
// - `indices`: Where each of the old points went.
enum CraterStatus crater_downsample(const float *points,
                                    size_t points_count,
                                    double size,
                                    const struct CraterDownsampleSettings *settings,
                                    struct CraterResult **out);

// One point for every cube of this size.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `points`
// - `indices`: Where each of the old points went.
enum CraterStatus crater_gpu_downsample(const struct CraterGpu *gpu,
                                        const float *points,
                                        size_t points_count,
                                        double size,
                                        const struct CraterDownsampleSettings *settings,
                                        struct CraterResult **out);

// One point for every cube of this size.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_downsample(const struct CraterGpu *gpu,
                                             const float *points,
                                             size_t points_count,
                                             double size,
                                             const struct CraterDownsampleSettings *settings,
                                             struct CraterGpuResult **out);

// Both ends of every edge, each edge once, three numbers for each end.
//
// The result is an array.
enum CraterStatus crater_edges(const struct CraterMesh *mesh,
                               const struct CraterEdgesSettings *settings,
                               struct CraterResult **out);

// Both ends of every edge, each edge once, three numbers for each end.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_edges(const struct CraterGpu *gpu,
                                   const struct CraterMesh *mesh,
                                   const struct CraterEdgesSettings *settings,
                                   struct CraterResult **out);

// Both ends of every edge, each edge once, three numbers for each end.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_edges(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const struct CraterEdgesSettings *settings,
                                        struct CraterGpuResult **out);

// Both ends of every edge, each edge once, three numbers for each end.
//
// This one takes a mesh that is only on the GPU.
// The result is an array.
enum CraterStatus crater_gpu_chain_edges(const struct CraterGpu *gpu,
                                         const struct CraterGpuMesh *mesh,
                                         const struct CraterEdgesSettings *settings,
                                         struct CraterResult **out);

// Both ends of every edge, each edge once, three numbers for each end.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_edges(const struct CraterGpu *gpu,
                                              const struct CraterGpuMesh *mesh,
                                              const struct CraterEdgesSettings *settings,
                                              struct CraterGpuResult **out);

// A normal for every point, from its neighbours, three numbers each.
//
// `points`: 3 numbers each.
//
// The result is an array.
enum CraterStatus crater_estimate_normals(const float *points,
                                          size_t points_count,
                                          const struct CraterEstimateNormalsSettings *settings,
                                          struct CraterResult **out);

// A normal for every point, from its neighbours, three numbers each.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_estimate_normals(const struct CraterGpu *gpu,
                                              const float *points,
                                              size_t points_count,
                                              const struct CraterEstimateNormalsSettings *settings,
                                              struct CraterResult **out);

// A normal for every point, from its neighbours, three numbers each.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_estimate_normals(const struct CraterGpu *gpu,
                                                   const float *points,
                                                   size_t points_count,
                                                   const struct CraterEstimateNormalsSettings *settings,
                                                   struct CraterGpuResult **out);

// Only the triangles with these numbers.
enum CraterStatus crater_extract(const struct CraterMesh *mesh,
                                 const uint32_t *triangles,
                                 size_t triangles_count,
                                 const struct CraterExtractSettings *settings,
                                 struct CraterMesh **out);

// Only the triangles with these numbers.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_extract(const struct CraterGpu *gpu,
                                     const struct CraterMesh *mesh,
                                     const uint32_t *triangles,
                                     size_t triangles_count,
                                     const struct CraterExtractSettings *settings,
                                     struct CraterMesh **out);

// Only the triangles with these numbers.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_extract(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const uint32_t *triangles,
                                          size_t triangles_count,
                                          const struct CraterExtractSettings *settings,
                                          struct CraterGpuMesh **out);

// A flat outline, x and z per corner, pulled up along y.
//
// `outline`: 2 numbers each.
//
// `caps`: a `CraterCaps`.
enum CraterStatus crater_extrude(const float *outline,
                                 size_t outline_count,
                                 double height,
                                 int32_t caps,
                                 struct CraterMesh **out);

// The flat normal of every triangle, three numbers each.
//
// The result is an array.
enum CraterStatus crater_face_normals(const struct CraterMesh *mesh,
                                      const struct CraterFaceNormalsSettings *settings,
                                      struct CraterResult **out);

// The flat normal of every triangle, three numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_face_normals(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const struct CraterFaceNormalsSettings *settings,
                                          struct CraterResult **out);

// The flat normal of every triangle, three numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_face_normals(const struct CraterGpu *gpu,
                                               const struct CraterMesh *mesh,
                                               const struct CraterFaceNormalsSettings *settings,
                                               struct CraterGpuResult **out);

// The flat normal of every triangle, three numbers each.
//
// This one takes a mesh that is only on the GPU.
// The result is an array.
enum CraterStatus crater_gpu_chain_face_normals(const struct CraterGpu *gpu,
                                                const struct CraterGpuMesh *mesh,
                                                const struct CraterFaceNormalsSettings *settings,
                                                struct CraterResult **out);

// The flat normal of every triangle, three numbers each.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_face_normals(const struct CraterGpu *gpu,
                                                     const struct CraterGpuMesh *mesh,
                                                     const struct CraterFaceNormalsSettings *settings,
                                                     struct CraterGpuResult **out);

// Adds a `crater_gpu_face_normals` to a batch.
enum CraterStatus crater_gpu_batch_face_normals(struct CraterGpuBatch *batch,
                                                const struct CraterMesh *mesh,
                                                const struct CraterFaceNormalsSettings *settings);

// Lines along `sharp` and open edges, or along the borders of `materials`, `uvs` or `normals`.
// With the corners where they meet and the patches of surface between them.
//
// The result is an object:
// - `lines`
// - `corners`: The places where lines meet or end.
// - `patches`: The patch of surface between the lines that each triangle is in.
enum CraterStatus crater_feature_lines(const struct CraterMesh *mesh,
                                       const struct CraterFeatureLinesSettings *settings,
                                       struct CraterResult **out);

// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
// below one grid step are lost.
//
// `operation`: a `CraterBooleanOperation`.
enum CraterStatus crater_field_boolean(int32_t operation,
                                       const struct CraterMesh *first,
                                       const struct CraterMesh *second,
                                       const struct CraterFieldBooleanSettings *settings,
                                       struct CraterMesh **out);

// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
// below one grid step are lost.
//
// `operation`: a `CraterBooleanOperation`.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_field_boolean(const struct CraterGpu *gpu,
                                           int32_t operation,
                                           const struct CraterMesh *first,
                                           const struct CraterMesh *second,
                                           const struct CraterFieldBooleanSettings *settings,
                                           struct CraterMesh **out);

// An approximate Boolean for shapes that need no sharp edges. Both meshes become distances on a
// grid, and the result gets a whole new surface, without UVs, colours or materials. Details
// below one grid step are lost.
//
// `operation`: a `CraterBooleanOperation`.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_field_boolean(const struct CraterGpu *gpu,
                                                int32_t operation,
                                                const struct CraterMesh *first,
                                                const struct CraterMesh *second,
                                                const struct CraterFieldBooleanSettings *settings,
                                                struct CraterGpuMesh **out);

// The movement that brings point 0 of one list to point 0 of the other, 1 to 1, and so on.
//
// `source`: 3 numbers each.
//
// `target`: 3 numbers each.
//
// The result is an object:
// - `matrix`: Moves the first points onto the second ones.
// - `scale`
// - `rms`: The root mean square distance that is left.
// - `max`
enum CraterStatus crater_fit_points(const float *source,
                                    size_t source_count,
                                    const float *target,
                                    size_t target_count,
                                    const struct CraterFitPointsSettings *settings,
                                    struct CraterResult **out);

// Turns every triangle around, so that inside and outside change places. Normals turn, too.
enum CraterStatus crater_flip(const struct CraterMesh *mesh,
                              const struct CraterFlipSettings *settings,
                              struct CraterMesh **out);

// A mesh from flat faces with any number of corners, as other programs export them.
//
// `points`: 3 numbers each. three numbers each, also as 64-bit numbers.
//
// `sizes`: The number of corners of each face.
//
// `corners`: The vertices of all faces in a row, counterclockwise seen from outside.
//
// The result is an object:
// - `mesh`
// - `faces`: The face of each triangle.
// - `origin`: The old position is `origin + position * scale`.
// - `scale`
enum CraterStatus crater_from_polygons(const double *points,
                                       size_t points_count,
                                       const uint32_t *sizes,
                                       size_t sizes_count,
                                       const uint32_t *corners,
                                       size_t corners_count,
                                       const struct CraterFromPolygonsSettings *settings,
                                       struct CraterResult **out);

// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
//
// The result is an array.
enum CraterStatus crater_geodesic_distances(const struct CraterMesh *mesh,
                                            const uint32_t *sources,
                                            size_t sources_count,
                                            const struct CraterGeodesicDistancesSettings *settings,
                                            struct CraterResult **out);

// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_geodesic_distances(const struct CraterGpu *gpu,
                                                const struct CraterMesh *mesh,
                                                const uint32_t *sources,
                                                size_t sources_count,
                                                const struct CraterGeodesicDistancesSettings *settings,
                                                struct CraterResult **out);

// The way along the surface from the nearest of the `sources` (vertices) to every vertex.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_geodesic_distances(const struct CraterGpu *gpu,
                                                     const struct CraterMesh *mesh,
                                                     const uint32_t *sources,
                                                     size_t sources_count,
                                                     const struct CraterGeodesicDistancesSettings *settings,
                                                     struct CraterGpuResult **out);

// Adds a `crater_gpu_geodesic_distances` to a batch.
enum CraterStatus crater_gpu_batch_geodesic_distances(struct CraterGpuBatch *batch,
                                                      const struct CraterMesh *mesh,
                                                      const uint32_t *sources,
                                                      size_t sources_count,
                                                      const struct CraterGeodesicDistancesSettings *settings);

// The shortest way along the surface between two vertices. There is none when they are not
// connected. For the settings see `geodesic_distances`.
//
// The result is an object, or nothing:
// - `points`
// - `along`: How far each point is from the start.
// - `distance`
// - `kinds`: Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3
// in the middle of a triangle.
// - `places`: two numbers each: both ends of the edge, or twice the vertex or triangle.
enum CraterStatus crater_geodesic_path(const struct CraterMesh *mesh,
                                       uint32_t start,
                                       uint32_t end,
                                       const struct CraterGeodesicPathSettings *settings,
                                       struct CraterResult **out);

// The shortest way along the surface between two vertices. There is none when they are not
// connected. For the settings see `geodesic_distances`.
//
// It runs on the GPU, and the result comes back.
// The result is an object, or nothing:
// - `points`
// - `along`: How far each point is from the start.
// - `distance`
// - `kinds`: Where each point lies: 0 on a vertex, 1 on an edge, 2 in the middle of an edge, 3
// in the middle of a triangle.
// - `places`: two numbers each: both ends of the edge, or twice the vertex or triangle.
enum CraterStatus crater_gpu_geodesic_path(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           uint32_t start,
                                           uint32_t end,
                                           const struct CraterGeodesicPathSettings *settings,
                                           struct CraterResult **out);

// The shortest way along the surface between two vertices. There is none when they are not
// connected. For the settings see `geodesic_distances`.
//
// The result stays on the GPU. `out` is NULL when there is none.
enum CraterStatus crater_gpu_keep_geodesic_path(const struct CraterGpu *gpu,
                                                const struct CraterMesh *mesh,
                                                uint32_t start,
                                                uint32_t end,
                                                const struct CraterGeodesicPathSettings *settings,
                                                struct CraterGpuResult **out);

// Cuts the lines where two meshes cross into the triangles of both, and removes nothing.
// Rounding can leave new triangles without area. Both results stand where the meshes are
// placed. For the settings see `boolean_chain`.
//
// The result is a list with two objects, one for each mesh, with `mesh`, `sources` and `edges`.
enum CraterStatus crater_imprint(const struct CraterMesh *first,
                                 const struct CraterMesh *second,
                                 const struct CraterImprintSettings *settings,
                                 struct CraterResult **out);

// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
// as one.
//
// The result is an object:
// - `triangles`
// - `closed`: Closed, and every triangle agrees with its neighbours about the outside.
// - `open_edges`: Edges with one triangle.
// - `non_manifold_edges`: Edges with more than two triangles.
// - `flipped_edges`: Edges whose two triangles disagree about which side is outside.
// - `area`
// - `volume`: Meaningful when `closed`.
// - `min`
// - `max`
enum CraterStatus crater_inspect(const struct CraterMesh *mesh, struct CraterResult **out);

// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
// as one.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `triangles`
// - `closed`: Closed, and every triangle agrees with its neighbours about the outside.
// - `open_edges`: Edges with one triangle.
// - `non_manifold_edges`: Edges with more than two triangles.
// - `flipped_edges`: Edges whose two triangles disagree about which side is outside.
// - `area`
// - `volume`: Meaningful when `closed`.
// - `min`
// - `max`
enum CraterStatus crater_gpu_inspect(const struct CraterGpu *gpu,
                                     const struct CraterMesh *mesh,
                                     struct CraterResult **out);

// Whether the mesh is closed, its faults, size, area and volume. Vertices at one position count
// as one.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_inspect(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          struct CraterGpuResult **out);

// The volume that all meshes share. For the settings see `subtract`.
enum CraterStatus crater_intersect(const struct CraterMesh *mesh,
                                   const struct CraterMesh *const *others,
                                   size_t count,
                                   const struct CraterIntersectSettings *settings,
                                   struct CraterMesh **out);

// The volume that all meshes share. For the settings see `subtract`.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_intersect(const struct CraterGpu *gpu,
                                       const struct CraterMesh *mesh,
                                       const struct CraterMesh *const *others,
                                       size_t count,
                                       const struct CraterIntersectSettings *settings,
                                       struct CraterMesh **out);

// The volume that all meshes share. For the settings see `subtract`.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_intersect(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const struct CraterMesh *const *others,
                                            size_t count,
                                            const struct CraterIntersectSettings *settings,
                                            struct CraterGpuMesh **out);

// The lines where two meshes cut each other.
//
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_intersection_lines(const struct CraterMesh *first,
                                            const struct CraterMesh *second,
                                            const struct CraterIntersectionLinesSettings *settings,
                                            struct CraterResult **out);

// The lines where any two of several meshes cut each other, joined into one net. For the
// settings see `boolean_chain`.
//
// The result is an object:
// - `lines`
// - `corners`: The places where lines meet.
// - `areas`
// - `touches`: The places where triangles meet in a point only.
enum CraterStatus crater_intersection_network(const struct CraterMesh *const *meshes,
                                              size_t count,
                                              const struct CraterIntersectionNetworkSettings *settings,
                                              struct CraterResult **out);

// The parts of the surface between neighbouring levels of `values`, one value per vertex.
//
// The result is a list of meshes. Where one is missing it has nothing.
enum CraterStatus crater_isobands(const struct CraterMesh *mesh,
                                  const double *values,
                                  size_t values_count,
                                  const double *levels,
                                  size_t levels_count,
                                  const struct CraterIsobandsSettings *settings,
                                  struct CraterResult **out);

// The lines where `values`, one per vertex, reach each of the levels.
//
// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
// `kinds` and `triangles`.
enum CraterStatus crater_isolines(const struct CraterMesh *mesh,
                                  const double *values,
                                  size_t values_count,
                                  const double *levels,
                                  size_t levels_count,
                                  const struct CraterIsolinesSettings *settings,
                                  struct CraterResult **out);

// The surface where a field has the value `level`. Smaller values are inside.
//
// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
// + size[1] * z)`.
//
// `size`: three counts. How many numbers there are along x, y and z.
//
// `min`: three numbers. Where the first number is.
//
// `max`: three numbers. Where the last number is.
enum CraterStatus crater_level_set(const double *values,
                                   size_t values_count,
                                   const uint32_t *size,
                                   const double *min,
                                   const double *max,
                                   const struct CraterLevelSetSettings *settings,
                                   struct CraterMesh **out);

// The surface where a field has the value `level`. Smaller values are inside.
//
// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
// + size[1] * z)`.
//
// `size`: three counts. How many numbers there are along x, y and z.
//
// `min`: three numbers. Where the first number is.
//
// `max`: three numbers. Where the last number is.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_level_set(const struct CraterGpu *gpu,
                                       const double *values,
                                       size_t values_count,
                                       const uint32_t *size,
                                       const double *min,
                                       const double *max,
                                       const struct CraterLevelSetSettings *settings,
                                       struct CraterMesh **out);

// The surface where a field has the value `level`. Smaller values are inside.
//
// `values`: The numbers of the grid, with x fastest: the one at (x, y, z) is `x + size[0] * (y
// + size[1] * z)`.
//
// `size`: three counts. How many numbers there are along x, y and z.
//
// `min`: three numbers. Where the first number is.
//
// `max`: three numbers. Where the last number is.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_level_set(const struct CraterGpu *gpu,
                                            const double *values,
                                            size_t values_count,
                                            const uint32_t *size,
                                            const double *min,
                                            const double *max,
                                            const struct CraterLevelSetSettings *settings,
                                            struct CraterGpuMesh **out);

// Where each point is: 0 outside the closed mesh, 1 inside, 2 on its surface.
//
// `points`: 3 numbers each.
//
// `on_surface`: Points this close to the surface count as on it.
//
// The result is an array.
enum CraterStatus crater_locate(const struct CraterMesh *mesh,
                                const float *points,
                                size_t points_count,
                                double on_surface,
                                const struct CraterLocateSettings *settings,
                                struct CraterResult **out);

// More numbers than `inspect`: centre of mass, edge lengths, parts, tunnels and faults.
//
// The result is an object:
// - `center_of_mass`: Missing when the mesh is not closed.
// - `vertex_center`: The average of all vertices.
// - `vertex_covariance`: Three rows with three numbers each: how the vertices spread along and
// between the axes.
// - `vertices`
// - `edges`
// - `shortest_edge`
// - `longest_edge`
// - `average_edge`
// - `edge_length`: All edges together.
// - `smallest_triangle`: The area of the smallest triangle.
// - `largest_triangle`
// - `parts`: Connected parts.
// - `rims`: Closed or open lines of open edges.
// - `tunnels`: Ways through the shape: 1 for a ring, 0 for a ball. Missing for a surface that
// has none by definition.
// - `pinched_vertices`: Vertices where the surface touches itself in a point.
// - `double_triangles`: Pairs of triangles with the same corners, two numbers each.
// - `crossings`: With `crossings`: pairs of triangles that meet where they should not, two
// numbers each.
// - `crossing_kinds`: For each of these pairs: 0 they cross, 1 they share area in one plane, 2
// they only touch.
enum CraterStatus crater_measure(const struct CraterMesh *mesh,
                                 const struct CraterMeasureSettings *settings,
                                 struct CraterResult **out);

// The centre, box and spread of a cloud, and how many places its points have.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `points`
// - `places`: Different positions.
// - `center`
// - `covariance`: Three rows with three numbers each: how the points spread along and between
// the axes.
// - `min`
// - `max`
enum CraterStatus crater_measure_points(const float *points,
                                        size_t points_count,
                                        struct CraterResult **out);

// Puts several meshes into one, without cutting them.
//
// The result is an object:
// - `mesh`
// - `vertex_starts`: The first vertex of each of the old meshes.
// - `triangle_starts`: The first triangle of each of the old meshes.
enum CraterStatus crater_merge(const struct CraterMesh *const *meshes,
                               size_t count,
                               const struct CraterMergeSettings *settings,
                               struct CraterResult **out);

// Puts several meshes into one, without cutting them.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`
// - `vertex_starts`: The first vertex of each of the old meshes.
// - `triangle_starts`: The first triangle of each of the old meshes.
enum CraterStatus crater_gpu_merge(const struct CraterGpu *gpu,
                                   const struct CraterMesh *const *meshes,
                                   size_t count,
                                   const struct CraterMergeSettings *settings,
                                   struct CraterResult **out);

// Puts several meshes into one, without cutting them.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`
// - `vertex_starts`: The first vertex of each of the old meshes.
// - `triangle_starts`: The first triangle of each of the old meshes.
enum CraterStatus crater_gpu_keep_merge(const struct CraterGpu *gpu,
                                        const struct CraterMesh *const *meshes,
                                        size_t count,
                                        const struct CraterMergeSettings *settings,
                                        struct CraterResult **out);

// All differences between points of two convex shapes. It contains the origin exactly when the
// shapes touch.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
enum CraterStatus crater_minkowski_difference(const float *first,
                                              size_t first_count,
                                              const float *second,
                                              size_t second_count,
                                              const struct CraterMinkowskiDifferenceSettings *settings,
                                              struct CraterMesh **out);

// All differences between points of two convex shapes. It contains the origin exactly when the
// shapes touch.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_minkowski_difference(const struct CraterGpu *gpu,
                                                  const float *first,
                                                  size_t first_count,
                                                  const float *second,
                                                  size_t second_count,
                                                  const struct CraterMinkowskiDifferenceSettings *settings,
                                                  struct CraterMesh **out);

// All differences between points of two convex shapes. It contains the origin exactly when the
// shapes touch.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_minkowski_difference(const struct CraterGpu *gpu,
                                                       const float *first,
                                                       size_t first_count,
                                                       const float *second,
                                                       size_t second_count,
                                                       const struct CraterMinkowskiDifferenceSettings *settings,
                                                       struct CraterGpuMesh **out);

// The space that one convex shape covers while it moves over another. Shapes that are not
// convex count as their hull.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
enum CraterStatus crater_minkowski_sum(const float *first,
                                       size_t first_count,
                                       const float *second,
                                       size_t second_count,
                                       const struct CraterMinkowskiSumSettings *settings,
                                       struct CraterMesh **out);

// The space that one convex shape covers while it moves over another. Shapes that are not
// convex count as their hull.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_minkowski_sum(const struct CraterGpu *gpu,
                                           const float *first,
                                           size_t first_count,
                                           const float *second,
                                           size_t second_count,
                                           const struct CraterMinkowskiSumSettings *settings,
                                           struct CraterMesh **out);

// The space that one convex shape covers while it moves over another. Shapes that are not
// convex count as their hull.
//
// `first`: 3 numbers each.
//
// `second`: 3 numbers each.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_minkowski_sum(const struct CraterGpu *gpu,
                                                const float *first,
                                                size_t first_count,
                                                const float *second,
                                                size_t second_count,
                                                const struct CraterMinkowskiSumSettings *settings,
                                                struct CraterGpuMesh **out);

// A copy with other positions, for animated meshes. Rays and nearest points then go on without
// preparing the mesh again.
//
// `positions`: 3 numbers each.
enum CraterStatus crater_move_vertices(const struct CraterMesh *mesh,
                                       const float *positions,
                                       size_t positions_count,
                                       struct CraterMesh **out);

// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
//
// The result is an array.
enum CraterStatus crater_nearest_sources(const struct CraterMesh *mesh,
                                         const uint32_t *sources,
                                         size_t sources_count,
                                         const struct CraterNearestSourcesSettings *settings,
                                         struct CraterResult **out);

// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_nearest_sources(const struct CraterGpu *gpu,
                                             const struct CraterMesh *mesh,
                                             const uint32_t *sources,
                                             size_t sources_count,
                                             const struct CraterNearestSourcesSettings *settings,
                                             struct CraterResult **out);

// For every vertex the nearest of the `sources` (vertices) along the surface. It is the place
// in the list, or -1 where none can be reached. For the settings see `geodesic_distances`.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_nearest_sources(const struct CraterGpu *gpu,
                                                  const struct CraterMesh *mesh,
                                                  const uint32_t *sources,
                                                  size_t sources_count,
                                                  const struct CraterNearestSourcesSettings *settings,
                                                  struct CraterGpuResult **out);

// Moves the surface outwards, or inwards with a negative distance.
//
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_offset(const struct CraterMesh *mesh,
                                double distance,
                                const struct CraterOffsetSettings *settings,
                                struct CraterResult **out);

// Moves the surface outwards, or inwards with a negative distance.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_gpu_offset(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    double distance,
                                    const struct CraterOffsetSettings *settings,
                                    struct CraterResult **out);

// Moves the surface outwards, or inwards with a negative distance.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_gpu_keep_offset(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         double distance,
                                         const struct CraterOffsetSettings *settings,
                                         struct CraterResult **out);

// The rims of holes and of open surfaces, in the direction of the triangles along them.
//
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_open_edges(const struct CraterMesh *mesh,
                                    const struct CraterOpenEdgesSettings *settings,
                                    struct CraterResult **out);

// The rims of holes and of open surfaces, in the direction of the triangles along them.
//
// It runs on the GPU, and the result comes back.
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_gpu_open_edges(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const struct CraterOpenEdgesSettings *settings,
                                        struct CraterResult **out);

// The rims of holes and of open surfaces, in the direction of the triangles along them.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_open_edges(const struct CraterGpu *gpu,
                                             const struct CraterMesh *mesh,
                                             const struct CraterOpenEdgesSettings *settings,
                                             struct CraterGpuResult **out);

// Turns all faces outwards.
//
// The result is an object:
// - `mesh`
// - `flipped`: How many triangles were turned.
enum CraterStatus crater_orient(const struct CraterMesh *mesh,
                                const struct CraterOrientSettings *settings,
                                struct CraterResult **out);

// Turns all faces outwards.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`
// - `flipped`: How many triangles were turned.
enum CraterStatus crater_gpu_orient(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    const struct CraterOrientSettings *settings,
                                    struct CraterResult **out);

// Turns all faces outwards.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`
// - `flipped`: How many triangles were turned.
enum CraterStatus crater_gpu_keep_orient(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         const struct CraterOrientSettings *settings,
                                         struct CraterResult **out);

// The box that fits points or a mesh best.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `center`
// - `axes`: Three rows: directions of length 1.
// - `size`: The full length along each axis.
enum CraterStatus crater_oriented_box(const float *points,
                                      size_t points_count,
                                      const struct CraterOrientedBoxSettings *settings,
                                      struct CraterResult **out);

// The box that fits points or a mesh best.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `center`
// - `axes`: Three rows: directions of length 1.
// - `size`: The full length along each axis.
enum CraterStatus crater_gpu_oriented_box(const struct CraterGpu *gpu,
                                          const float *points,
                                          size_t points_count,
                                          const struct CraterOrientedBoxSettings *settings,
                                          struct CraterResult **out);

// The box that fits points or a mesh best.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_oriented_box(const struct CraterGpu *gpu,
                                               const float *points,
                                               size_t points_count,
                                               const struct CraterOrientedBoxSettings *settings,
                                               struct CraterGpuResult **out);

// Only what can be seen from outside: joins parts that overlap and removes everything within.
// The mesh must be closed, and no connected part may cut through itself.
enum CraterStatus crater_outer_shell(const struct CraterMesh *mesh,
                                     const struct CraterOuterShellSettings *settings,
                                     struct CraterMesh **out);

// The numbers of the points that are far away from the others.
//
// `points`: 3 numbers each.
//
// The result is an array.
enum CraterStatus crater_outliers(const float *points,
                                  size_t points_count,
                                  const struct CraterOutliersSettings *settings,
                                  struct CraterResult **out);

// The numbers of the points that are far away from the others.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_outliers(const struct CraterGpu *gpu,
                                      const float *points,
                                      size_t points_count,
                                      const struct CraterOutliersSettings *settings,
                                      struct CraterResult **out);

// The numbers of the points that are far away from the others.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_outliers(const struct CraterGpu *gpu,
                                           const float *points,
                                           size_t points_count,
                                           const struct CraterOutliersSettings *settings,
                                           struct CraterGpuResult **out);

// A flat rectangle that faces up.
//
// `segments`: Parts along the width, and along the depth unless `depth_segments` says
// otherwise.
//
// `depth_segments`: Along the depth. 0 is the same as `segments`.
enum CraterStatus crater_plane(double width,
                               double depth,
                               uint32_t segments,
                               uint32_t depth_segments,
                               struct CraterMesh **out);

// The nearest points of the cloud for each query.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `offsets`
// - `points`
// - `distances`
enum CraterStatus crater_point_neighbors(const float *points,
                                         size_t points_count,
                                         const struct CraterPointNeighborsSettings *settings,
                                         struct CraterResult **out);

// The nearest points of the cloud for each query.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `offsets`
// - `points`
// - `distances`
enum CraterStatus crater_gpu_point_neighbors(const struct CraterGpu *gpu,
                                             const float *points,
                                             size_t points_count,
                                             const struct CraterPointNeighborsSettings *settings,
                                             struct CraterResult **out);

// The nearest points of the cloud for each query.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_point_neighbors(const struct CraterGpu *gpu,
                                                  const float *points,
                                                  size_t points_count,
                                                  const struct CraterPointNeighborsSettings *settings,
                                                  struct CraterGpuResult **out);

// The first triangle on each ray.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// The result is an object:
// - `distances`: Infinite for a miss.
// - `triangles`: -1 for a miss.
// - `points`
// - `normals`: The flat normal of the triangle.
enum CraterStatus crater_raycast(const struct CraterMesh *mesh,
                                 const float *origins,
                                 size_t origins_count,
                                 const float *directions,
                                 size_t directions_count,
                                 const struct CraterRaycastSettings *settings,
                                 struct CraterResult **out);

// The first triangle on each ray.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `distances`: Infinite for a miss.
// - `triangles`: -1 for a miss.
// - `points`
// - `normals`: The flat normal of the triangle.
enum CraterStatus crater_gpu_raycast(const struct CraterGpu *gpu,
                                     const struct CraterMesh *mesh,
                                     const float *origins,
                                     size_t origins_count,
                                     const float *directions,
                                     size_t directions_count,
                                     const struct CraterRaycastSettings *settings,
                                     struct CraterResult **out);

// The first triangle on each ray.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_raycast(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const float *origins,
                                          size_t origins_count,
                                          const float *directions,
                                          size_t directions_count,
                                          const struct CraterRaycastSettings *settings,
                                          struct CraterGpuResult **out);

// The first triangle on each ray.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// This one takes a mesh that is only on the GPU.
// The result is an object:
// - `distances`: Infinite for a miss.
// - `triangles`: -1 for a miss.
// - `points`
// - `normals`: The flat normal of the triangle.
enum CraterStatus crater_gpu_chain_raycast(const struct CraterGpu *gpu,
                                           const struct CraterGpuMesh *mesh,
                                           const float *origins,
                                           size_t origins_count,
                                           const float *directions,
                                           size_t directions_count,
                                           const struct CraterRaycastSettings *settings,
                                           struct CraterResult **out);

// The first triangle on each ray.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_raycast(const struct CraterGpu *gpu,
                                                const struct CraterGpuMesh *mesh,
                                                const float *origins,
                                                size_t origins_count,
                                                const float *directions,
                                                size_t directions_count,
                                                const struct CraterRaycastSettings *settings,
                                                struct CraterGpuResult **out);

// Adds a `crater_gpu_raycast` to a batch.
enum CraterStatus crater_gpu_batch_raycast(struct CraterGpuBatch *batch,
                                           const struct CraterMesh *mesh,
                                           const float *origins,
                                           size_t origins_count,
                                           const float *directions,
                                           size_t directions_count,
                                           const struct CraterRaycastSettings *settings);

// Every triangle on each ray. A ray through an edge hits the triangles on both sides.
//
// `origins`: 3 numbers each.
//
// `directions`: 3 numbers each.
//
// The result is an object:
// - `offsets`
// - `distances`
// - `triangles`
// - `points`
// - `normals`
enum CraterStatus crater_raycast_all(const struct CraterMesh *mesh,
                                     const float *origins,
                                     size_t origins_count,
                                     const float *directions,
                                     size_t directions_count,
                                     const struct CraterRaycastAllSettings *settings,
                                     struct CraterResult **out);

// A surface through scanned points.
//
// `points`: 3 numbers each.
//
// `normals`: 3 numbers each. One per point. They point outwards, as `estimate_normals` can
// return them.
//
// The result is an object:
// - `mesh`
// - `sources`
// - `rms`: How far the points are from the surface: the root mean square.
// - `max`
enum CraterStatus crater_reconstruct(const float *points,
                                     size_t points_count,
                                     const float *normals,
                                     size_t normals_count,
                                     const struct CraterReconstructSettings *settings,
                                     struct CraterResult **out);

// Even triangles of one size. Sharp edges, holes, UVs, colours and materials stay.
//
// `edge_length`: The length every edge should have.
enum CraterStatus crater_remesh(const struct CraterMesh *mesh,
                                double edge_length,
                                const struct CraterRemeshSettings *settings,
                                struct CraterMesh **out);

// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
//
// The result is an object:
// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
// - `closed`
// - `holes_filled`
// - `triangles_removed`
// - `triangles_flipped`
// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
enum CraterStatus crater_repair(const struct CraterMesh *mesh,
                                const struct CraterRepairSettings *settings,
                                struct CraterResult **out);

// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
// - `closed`
// - `holes_filled`
// - `triangles_removed`
// - `triangles_flipped`
// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
enum CraterStatus crater_gpu_repair(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    const struct CraterRepairSettings *settings,
                                    struct CraterResult **out);

// Joins loose triangles, removes duplicates, fills holes and turns every face outwards.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`: The repaired shape, one vertex per position. Normals, UVs and colours are not kept.
// - `closed`
// - `holes_filled`
// - `triangles_removed`
// - `triangles_flipped`
// - `sources`: For every triangle the one of the input, or -1 where a hole was filled.
// - `vertices`: For every vertex of the input the one in the result, or -1 when it is gone.
enum CraterStatus crater_gpu_keep_repair(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         const struct CraterRepairSettings *settings,
                                         struct CraterResult **out);

// A profile turned around the y axis.
//
// `profile`: 2 numbers each. The distance from the axis and y per corner. Each y has to be
// above the one before.
//
// `caps`: a `CraterCaps`. Close the ends.
enum CraterStatus crater_revolve(const float *profile,
                                 size_t profile_count,
                                 uint32_t segments,
                                 int32_t caps,
                                 struct CraterMesh **out);

// Points spread evenly over the surface. The same `seed` gives the same points.
//
// The result is an object:
// - `points`
// - `normals`
// - `triangles`
enum CraterStatus crater_sample_surface(const struct CraterMesh *mesh,
                                        uint32_t count,
                                        const struct CraterSampleSurfaceSettings *settings,
                                        struct CraterResult **out);

// Points spread evenly over the surface. The same `seed` gives the same points.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `points`
// - `normals`
// - `triangles`
enum CraterStatus crater_gpu_sample_surface(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            uint32_t count,
                                            const struct CraterSampleSurfaceSettings *settings,
                                            struct CraterResult **out);

// Points spread evenly over the surface. The same `seed` gives the same points.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_sample_surface(const struct CraterGpu *gpu,
                                                 const struct CraterMesh *mesh,
                                                 uint32_t count,
                                                 const struct CraterSampleSurfaceSettings *settings,
                                                 struct CraterGpuResult **out);

// Adds a `crater_gpu_sample_surface` to a batch.
enum CraterStatus crater_gpu_batch_sample_surface(struct CraterGpuBatch *batch,
                                                  const struct CraterMesh *mesh,
                                                  uint32_t count,
                                                  const struct CraterSampleSurfaceSettings *settings);

// Divides the surface along edges that are sharper than an angle in degrees, and where the
// settings say.
//
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_segment(const struct CraterMesh *mesh,
                                 const struct CraterSegmentSettings *settings,
                                 struct CraterResult **out);

// Divides the surface along edges that are sharper than an angle in degrees, and where the
// settings say.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_gpu_segment(const struct CraterGpu *gpu,
                                     const struct CraterMesh *mesh,
                                     const struct CraterSegmentSettings *settings,
                                     struct CraterResult **out);

// Divides the surface along edges that are sharper than an angle in degrees, and where the
// settings say.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_segment(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const struct CraterSegmentSettings *settings,
                                          struct CraterGpuResult **out);

// Adds a `crater_gpu_segment` to a batch.
enum CraterStatus crater_gpu_batch_segment(struct CraterGpuBatch *batch,
                                           const struct CraterMesh *mesh,
                                           const struct CraterSegmentSettings *settings);

// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
// no region reaches get -1. For the other settings see `segment`.
//
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_segment_from(const struct CraterMesh *mesh,
                                      const uint32_t *triangles,
                                      size_t triangles_count,
                                      const struct CraterSegmentFromSettings *settings,
                                      struct CraterResult **out);

// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
// no region reaches get -1. For the other settings see `segment`.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `count`
// - `labels`: From 0 to `count` - 1. -1 for triangles without any area.
enum CraterStatus crater_gpu_segment_from(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const uint32_t *triangles,
                                          size_t triangles_count,
                                          const struct CraterSegmentFromSettings *settings,
                                          struct CraterResult **out);

// Regions that grow from start triangles, up to sharp edges and to each other. Triangles that
// no region reaches get -1. For the other settings see `segment`.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_segment_from(const struct CraterGpu *gpu,
                                               const struct CraterMesh *mesh,
                                               const uint32_t *triangles,
                                               size_t triangles_count,
                                               const struct CraterSegmentFromSettings *settings,
                                               struct CraterGpuResult **out);

// The triangles of one mesh that cut each other, as pairs, two numbers each.
//
// The result is an array.
enum CraterStatus crater_self_collisions(const struct CraterMesh *mesh,
                                         const struct CraterSelfCollisionsSettings *settings,
                                         struct CraterResult **out);

// The same as `imprint` for a mesh that cuts itself.
//
// The result is an object:
// - `mesh`
// - `sources`: The triangle of the old mesh that each new one is a piece of.
// - `edges`: Both ends of the new edges, three numbers for each end.
enum CraterStatus crater_self_imprint(const struct CraterMesh *mesh,
                                      const struct CraterSelfImprintSettings *settings,
                                      struct CraterResult **out);

// The lines where a mesh cuts itself. For `skip` see `self_collisions`, and for the rest
// `intersection_lines`.
//
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_self_intersection_lines(const struct CraterMesh *mesh,
                                                 const struct CraterSelfIntersectionLinesSettings *settings,
                                                 struct CraterResult **out);

// One mesh for each connected part.
//
// The result is a list of meshes. Where one is missing it has nothing.
enum CraterStatus crater_separate(const struct CraterMesh *mesh,
                                  const struct CraterSeparateSettings *settings,
                                  struct CraterResult **out);

// One mesh for each connected part.
//
// It runs on the GPU, and the result comes back.
// The result is a list of meshes. Where one is missing it has nothing.
enum CraterStatus crater_gpu_separate(const struct CraterGpu *gpu,
                                      const struct CraterMesh *mesh,
                                      const struct CraterSeparateSettings *settings,
                                      struct CraterResult **out);

// One mesh for each connected part.
//
// The meshes stay on the GPU.
// The result is a list of meshes. Where one is missing it has nothing.
enum CraterStatus crater_gpu_keep_separate(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const struct CraterSeparateSettings *settings,
                                           struct CraterResult **out);

// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
//
// The result is an array.
enum CraterStatus crater_sharp_edges(const struct CraterMesh *mesh,
                                     const struct CraterSharpEdgesSettings *settings,
                                     struct CraterResult **out);

// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_sharp_edges(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         const struct CraterSharpEdgesSettings *settings,
                                         struct CraterResult **out);

// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_sharp_edges(const struct CraterGpu *gpu,
                                              const struct CraterMesh *mesh,
                                              const struct CraterSharpEdgesSettings *settings,
                                              struct CraterGpuResult **out);

// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
//
// This one takes a mesh that is only on the GPU.
// The result is an array.
enum CraterStatus crater_gpu_chain_sharp_edges(const struct CraterGpu *gpu,
                                               const struct CraterGpuMesh *mesh,
                                               const struct CraterSharpEdgesSettings *settings,
                                               struct CraterResult **out);

// Both ends of the edges that are sharper than `angle` degrees, three numbers for each end.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_sharp_edges(const struct CraterGpu *gpu,
                                                    const struct CraterGpuMesh *mesh,
                                                    const struct CraterSharpEdgesSettings *settings,
                                                    struct CraterGpuResult **out);

// Adds a `crater_gpu_sharp_edges` to a batch.
enum CraterStatus crater_gpu_batch_sharp_edges(struct CraterGpuBatch *batch,
                                               const struct CraterMesh *mesh,
                                               const struct CraterSharpEdgesSettings *settings);

// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
//
// `points`: 3 numbers each.
//
// The result is an array.
enum CraterStatus crater_signed_distances(const struct CraterMesh *mesh,
                                          const float *points,
                                          size_t points_count,
                                          const struct CraterSignedDistancesSettings *settings,
                                          struct CraterResult **out);

// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_signed_distances(const struct CraterGpu *gpu,
                                              const struct CraterMesh *mesh,
                                              const float *points,
                                              size_t points_count,
                                              const struct CraterSignedDistancesSettings *settings,
                                              struct CraterResult **out);

// The distance from each point to the closed mesh, negative inside. For `sheet` see `contains`.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_signed_distances(const struct CraterGpu *gpu,
                                                   const struct CraterMesh *mesh,
                                                   const float *points,
                                                   size_t points_count,
                                                   const struct CraterSignedDistancesSettings *settings,
                                                   struct CraterGpuResult **out);

// Adds a `crater_gpu_signed_distances` to a batch.
enum CraterStatus crater_gpu_batch_signed_distances(struct CraterGpuBatch *batch,
                                                    const struct CraterMesh *mesh,
                                                    const float *points,
                                                    size_t points_count,
                                                    const struct CraterSignedDistancesSettings *settings);

// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
// surface that would cut through itself is refused. The mesh can come back as it was then. That
// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
// left out.
enum CraterStatus crater_simplify(const struct CraterMesh *mesh,
                                  const struct CraterSimplifySettings *settings,
                                  struct CraterMesh **out);

// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
// surface that would cut through itself is refused. The mesh can come back as it was then. That
// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
// left out.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_simplify(const struct CraterGpu *gpu,
                                      const struct CraterMesh *mesh,
                                      const struct CraterSimplifySettings *settings,
                                      struct CraterMesh **out);

// Fewer triangles for nearly the same shape. Without `max_error` and similar settings, a closed
// surface that would cut through itself is refused. The mesh can come back as it was then. That
// happens with surfaces that already cut through themselves, such as a cut whose thin triangles
// were smoothed. Keeps UVs, colours and materials, and looks up the normals again. Tangents are
// left out.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_simplify(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const struct CraterSimplifySettings *settings,
                                           struct CraterGpuMesh **out);

// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_slice(const struct CraterMesh *mesh,
                               const double *point,
                               const double *normal,
                               const struct CraterSliceSettings *settings,
                               struct CraterResult **out);

// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// It runs on the GPU, and the result comes back.
// The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`.
enum CraterStatus crater_gpu_slice(const struct CraterGpu *gpu,
                                   const struct CraterMesh *mesh,
                                   const double *point,
                                   const double *normal,
                                   const struct CraterSliceSettings *settings,
                                   struct CraterResult **out);

// The outlines where a plane cuts the mesh. For many planes see `slice_layers`.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_slice(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const double *point,
                                        const double *normal,
                                        const struct CraterSliceSettings *settings,
                                        struct CraterGpuResult **out);

// The outlines for many planes with one normal, one list for each of the `points`, three
// numbers each.
//
// `points`: 3 numbers each.
//
// `normal`: three numbers.
//
// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
// `kinds` and `triangles`.
enum CraterStatus crater_slice_layers(const struct CraterMesh *mesh,
                                      const double *points,
                                      size_t points_count,
                                      const double *normal,
                                      const struct CraterSliceLayersSettings *settings,
                                      struct CraterResult **out);

// The outlines for many planes with one normal, one list for each of the `points`, three
// numbers each.
//
// `points`: 3 numbers each.
//
// `normal`: three numbers.
//
// It runs on the GPU, and the result comes back.
// The result is a list with a list of lines for each layer. A line has `points`, `closed`,
// `kinds` and `triangles`.
enum CraterStatus crater_gpu_slice_layers(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          const double *points,
                                          size_t points_count,
                                          const double *normal,
                                          const struct CraterSliceLayersSettings *settings,
                                          struct CraterResult **out);

// The outlines for many planes with one normal, one list for each of the `points`, three
// numbers each.
//
// `points`: 3 numbers each.
//
// `normal`: three numbers.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_slice_layers(const struct CraterGpu *gpu,
                                               const struct CraterMesh *mesh,
                                               const double *points,
                                               size_t points_count,
                                               const double *normal,
                                               const struct CraterSliceLayersSettings *settings,
                                               struct CraterGpuResult **out);

// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
// normals again. Tangents are left out.
enum CraterStatus crater_smooth(const struct CraterMesh *mesh,
                                const struct CraterSmoothSettings *settings,
                                struct CraterMesh **out);

// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
// normals again. Tangents are left out.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_smooth(const struct CraterGpu *gpu,
                                    const struct CraterMesh *mesh,
                                    const struct CraterSmoothSettings *settings,
                                    struct CraterMesh **out);

// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
// normals again. Tangents are left out.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_smooth(const struct CraterGpu *gpu,
                                         const struct CraterMesh *mesh,
                                         const struct CraterSmoothSettings *settings,
                                         struct CraterGpuMesh **out);

// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
// normals again. Tangents are left out.
//
// This one takes a mesh that is only on the GPU.
enum CraterStatus crater_gpu_chain_smooth(const struct CraterGpu *gpu,
                                          const struct CraterGpuMesh *mesh,
                                          const struct CraterSmoothSettings *settings,
                                          struct CraterMesh **out);

// Takes noise and steps out of the surface. Keeps UVs, colours and materials, and makes the
// normals again. Tangents are left out.
//
// This one takes a mesh that is only on the GPU. The mesh stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_smooth(const struct CraterGpu *gpu,
                                               const struct CraterGpuMesh *mesh,
                                               const struct CraterSmoothSettings *settings,
                                               struct CraterGpuMesh **out);

// Adds a `crater_gpu_smooth` to a batch.
enum CraterStatus crater_gpu_batch_smooth(struct CraterGpuBatch *batch,
                                          const struct CraterMesh *mesh,
                                          const struct CraterSmoothSettings *settings);

// A sphere, with normals and without UVs.
enum CraterStatus crater_sphere(double radius,
                                uint32_t segments,
                                uint32_t rings,
                                struct CraterMesh **out);

// A sphere, with normals and without UVs.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_sphere(const struct CraterGpu *gpu,
                                    double radius,
                                    uint32_t segments,
                                    uint32_t rings,
                                    struct CraterMesh **out);

// A sphere, with normals and without UVs.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_sphere(const struct CraterGpu *gpu,
                                         double radius,
                                         uint32_t segments,
                                         uint32_t rings,
                                         struct CraterGpuMesh **out);

// Cuts the mesh in two along a plane.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// The result is an object:
// - `front`: The part that the normal points to.
// - `back`
enum CraterStatus crater_split(const struct CraterMesh *mesh,
                               const double *point,
                               const double *normal,
                               const struct CraterSplitSettings *settings,
                               struct CraterResult **out);

// Cuts the mesh in two along a plane.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `front`: The part that the normal points to.
// - `back`
enum CraterStatus crater_gpu_split(const struct CraterGpu *gpu,
                                   const struct CraterMesh *mesh,
                                   const double *point,
                                   const double *normal,
                                   const struct CraterSplitSettings *settings,
                                   struct CraterResult **out);

// Cuts the mesh in two along a plane.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// The meshes stay on the GPU.
// The result is an object:
// - `front`: The part that the normal points to.
// - `back`
enum CraterStatus crater_gpu_keep_split(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const double *point,
                                        const double *normal,
                                        const struct CraterSplitSettings *settings,
                                        struct CraterResult **out);

// Cuts the mesh in two along a plane.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// This one takes a mesh that is only on the GPU.
// The result is an object:
// - `front`: The part that the normal points to.
// - `back`
enum CraterStatus crater_gpu_chain_split(const struct CraterGpu *gpu,
                                         const struct CraterGpuMesh *mesh,
                                         const double *point,
                                         const double *normal,
                                         const struct CraterSplitSettings *settings,
                                         struct CraterResult **out);

// Cuts the mesh in two along a plane.
//
// `point`: three numbers.
//
// `normal`: three numbers.
//
// This one takes a mesh that is only on the GPU. The meshes stay on the GPU.
// The result is an object:
// - `front`: The part that the normal points to.
// - `back`
enum CraterStatus crater_gpu_chain_keep_split(const struct CraterGpu *gpu,
                                              const struct CraterGpuMesh *mesh,
                                              const double *point,
                                              const double *normal,
                                              const struct CraterSplitSettings *settings,
                                              struct CraterResult **out);

// More triangles, and a rounder shape.
enum CraterStatus crater_subdivide(const struct CraterMesh *mesh,
                                   const struct CraterSubdivideSettings *settings,
                                   struct CraterMesh **out);

// More triangles, and a rounder shape.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_subdivide(const struct CraterGpu *gpu,
                                       const struct CraterMesh *mesh,
                                       const struct CraterSubdivideSettings *settings,
                                       struct CraterMesh **out);

// More triangles, and a rounder shape.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_subdivide(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const struct CraterSubdivideSettings *settings,
                                            struct CraterGpuMesh **out);

// `mesh` without the volume of the others.
enum CraterStatus crater_subtract(const struct CraterMesh *mesh,
                                  const struct CraterMesh *const *others,
                                  size_t count,
                                  const struct CraterSubtractSettings *settings,
                                  struct CraterMesh **out);

// `mesh` without the volume of the others.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_subtract(const struct CraterGpu *gpu,
                                      const struct CraterMesh *mesh,
                                      const struct CraterMesh *const *others,
                                      size_t count,
                                      const struct CraterSubtractSettings *settings,
                                      struct CraterMesh **out);

// `mesh` without the volume of the others.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_subtract(const struct CraterGpu *gpu,
                                           const struct CraterMesh *mesh,
                                           const struct CraterMesh *const *others,
                                           size_t count,
                                           const struct CraterSubtractSettings *settings,
                                           struct CraterGpuMesh **out);

// Makes a closed plate out of an open surface. For the other settings see `offset`.
//
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_thicken(const struct CraterMesh *mesh,
                                 double thickness,
                                 const struct CraterThickenSettings *settings,
                                 struct CraterResult **out);

// Makes a closed plate out of an open surface. For the other settings see `offset`.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_gpu_thicken(const struct CraterGpu *gpu,
                                     const struct CraterMesh *mesh,
                                     double thickness,
                                     const struct CraterThickenSettings *settings,
                                     struct CraterResult **out);

// Makes a closed plate out of an open surface. For the other settings see `offset`.
//
// The meshes stay on the GPU.
// The result is an object:
// - `mesh`
// - `crossings`: Pairs of triangles that cut each other in the result, two numbers each. Empty
// when it is clean.
// - `crossing_kinds`: For each pair: 0 they cross, 1 one of them has no area, 2 neighbours at a
// corner overlap, 3 neighbours at an edge are folded onto each other, 4 they lie on each other,
// 255 only their boxes touch.
enum CraterStatus crater_gpu_keep_thicken(const struct CraterGpu *gpu,
                                          const struct CraterMesh *mesh,
                                          double thickness,
                                          const struct CraterThickenSettings *settings,
                                          struct CraterResult **out);

// A ring. `tube` is the radius of the pipe.
enum CraterStatus crater_torus(double radius,
                               double tube,
                               uint32_t segments,
                               uint32_t tube_segments,
                               struct CraterMesh **out);

// The neighbours of every triangle across its first, second and third edge, three numbers each.
// -1 where there is none or more than one.
//
// The result is an array.
enum CraterStatus crater_triangle_neighbors(const struct CraterMesh *mesh,
                                            const struct CraterTriangleNeighborsSettings *settings,
                                            struct CraterResult **out);

// The neighbours of every triangle across its first, second and third edge, three numbers each.
// -1 where there is none or more than one.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_triangle_neighbors(const struct CraterGpu *gpu,
                                                const struct CraterMesh *mesh,
                                                const struct CraterTriangleNeighborsSettings *settings,
                                                struct CraterResult **out);

// The neighbours of every triangle across its first, second and third edge, three numbers each.
// -1 where there is none or more than one.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_triangle_neighbors(const struct CraterGpu *gpu,
                                                     const struct CraterMesh *mesh,
                                                     const struct CraterTriangleNeighborsSettings *settings,
                                                     struct CraterGpuResult **out);

// The neighbours of every triangle across its first, second and third edge, three numbers each.
// -1 where there is none or more than one.
//
// This one takes a mesh that is only on the GPU.
// The result is an array.
enum CraterStatus crater_gpu_chain_triangle_neighbors(const struct CraterGpu *gpu,
                                                      const struct CraterGpuMesh *mesh,
                                                      const struct CraterTriangleNeighborsSettings *settings,
                                                      struct CraterResult **out);

// The neighbours of every triangle across its first, second and third edge, three numbers each.
// -1 where there is none or more than one.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_triangle_neighbors(const struct CraterGpu *gpu,
                                                           const struct CraterGpuMesh *mesh,
                                                           const struct CraterTriangleNeighborsSettings *settings,
                                                           struct CraterGpuResult **out);

// Triangles for a flat outline, two numbers each, with holes.
//
// `outline`: 2 numbers each.
//
// The result is an object:
// - `points`: two numbers each.
// - `indices`: three numbers each.
// - `edges`: For each edge of each triangle, from corner to corner, three numbers each: 0
// inside, 1 on the outline, 2 on the first hole and so on, -1 on the first of the `lines` and
// so on.
enum CraterStatus crater_triangulate(const double *outline,
                                     size_t outline_count,
                                     const struct CraterTriangulateSettings *settings,
                                     struct CraterResult **out);

// Triangles between loose flat points, two numbers each, as few narrow ones as possible
// (Delaunay). Returns numbers of points, three numbers each. For `duplicates` see
// `convex_hull`.
//
// `points`: 2 numbers each.
//
// The result is an array.
enum CraterStatus crater_triangulate_points(const double *points,
                                            size_t points_count,
                                            const struct CraterTriangulatePointsSettings *settings,
                                            struct CraterResult **out);

// A pipe along points, three numbers each.
//
// `path`: 3 numbers each.
//
// `caps`: a `CraterCaps`.
enum CraterStatus crater_tube(const float *path,
                              size_t path_count,
                              double radius,
                              uint32_t segments,
                              uint8_t closed,
                              int32_t caps,
                              struct CraterMesh **out);

// The volume of all meshes together. For the settings see `subtract`.
enum CraterStatus crater_union(const struct CraterMesh *mesh,
                               const struct CraterMesh *const *others,
                               size_t count,
                               const struct CraterUnionSettings *settings,
                               struct CraterMesh **out);

// The volume of all meshes together. For the settings see `subtract`.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_union(const struct CraterGpu *gpu,
                                   const struct CraterMesh *mesh,
                                   const struct CraterMesh *const *others,
                                   size_t count,
                                   const struct CraterUnionSettings *settings,
                                   struct CraterMesh **out);

// The volume of all meshes together. For the settings see `subtract`.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_union(const struct CraterGpu *gpu,
                                        const struct CraterMesh *mesh,
                                        const struct CraterMesh *const *others,
                                        size_t count,
                                        const struct CraterUnionSettings *settings,
                                        struct CraterGpuMesh **out);

// The cloud without repeated points.
//
// `points`: 3 numbers each.
//
// The result is an object:
// - `points`
// - `indices`: Where each of the old points went.
enum CraterStatus crater_unique_points(const float *points,
                                       size_t points_count,
                                       const struct CraterUniquePointsSettings *settings,
                                       struct CraterResult **out);

// The cloud without repeated points.
//
// `points`: 3 numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `points`
// - `indices`: Where each of the old points went.
enum CraterStatus crater_gpu_unique_points(const struct CraterGpu *gpu,
                                           const float *points,
                                           size_t points_count,
                                           const struct CraterUniquePointsSettings *settings,
                                           struct CraterResult **out);

// The cloud without repeated points.
//
// `points`: 3 numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_unique_points(const struct CraterGpu *gpu,
                                                const float *points,
                                                size_t points_count,
                                                const struct CraterUniquePointsSettings *settings,
                                                struct CraterGpuResult **out);

// The vertices near each vertex.
//
// The result is an object:
// - `offsets`
// - `vertices`
// - `hops`: How many edges away each of them is. Not there with a `distance`.
enum CraterStatus crater_vertex_neighbors(const struct CraterMesh *mesh,
                                          const struct CraterVertexNeighborsSettings *settings,
                                          struct CraterResult **out);

// The vertices near each vertex.
//
// It runs on the GPU, and the result comes back.
// The result is an object:
// - `offsets`
// - `vertices`
// - `hops`: How many edges away each of them is. Not there with a `distance`.
enum CraterStatus crater_gpu_vertex_neighbors(const struct CraterGpu *gpu,
                                              const struct CraterMesh *mesh,
                                              const struct CraterVertexNeighborsSettings *settings,
                                              struct CraterResult **out);

// The vertices near each vertex.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_vertex_neighbors(const struct CraterGpu *gpu,
                                                   const struct CraterMesh *mesh,
                                                   const struct CraterVertexNeighborsSettings *settings,
                                                   struct CraterGpuResult **out);

// A smooth normal for every vertex, three numbers each.
//
// The result is an array.
enum CraterStatus crater_vertex_normals(const struct CraterMesh *mesh,
                                        const struct CraterVertexNormalsSettings *settings,
                                        struct CraterResult **out);

// A smooth normal for every vertex, three numbers each.
//
// It runs on the GPU, and the result comes back.
// The result is an array.
enum CraterStatus crater_gpu_vertex_normals(const struct CraterGpu *gpu,
                                            const struct CraterMesh *mesh,
                                            const struct CraterVertexNormalsSettings *settings,
                                            struct CraterResult **out);

// A smooth normal for every vertex, three numbers each.
//
// The result stays on the GPU.
enum CraterStatus crater_gpu_keep_vertex_normals(const struct CraterGpu *gpu,
                                                 const struct CraterMesh *mesh,
                                                 const struct CraterVertexNormalsSettings *settings,
                                                 struct CraterGpuResult **out);

// A smooth normal for every vertex, three numbers each.
//
// This one takes a mesh that is only on the GPU.
// The result is an array.
enum CraterStatus crater_gpu_chain_vertex_normals(const struct CraterGpu *gpu,
                                                  const struct CraterGpuMesh *mesh,
                                                  const struct CraterVertexNormalsSettings *settings,
                                                  struct CraterResult **out);

// A smooth normal for every vertex, three numbers each.
//
// This one takes a mesh that is only on the GPU. The result stays on the GPU.
enum CraterStatus crater_gpu_chain_keep_vertex_normals(const struct CraterGpu *gpu,
                                                       const struct CraterGpuMesh *mesh,
                                                       const struct CraterVertexNormalsSettings *settings,
                                                       struct CraterGpuResult **out);

// Adds a `crater_gpu_vertex_normals` to a batch.
enum CraterStatus crater_gpu_batch_vertex_normals(struct CraterGpuBatch *batch,
                                                  const struct CraterMesh *mesh,
                                                  const struct CraterVertexNormalsSettings *settings);

// One closed mesh for each space that the surface encloses.
//
// The result is a list of meshes. Where one is missing it has nothing.
enum CraterStatus crater_volumes(const struct CraterMesh *mesh,
                                 const struct CraterVolumesSettings *settings,
                                 struct CraterResult **out);

// Joins equal vertices, and removes flat and double triangles.
enum CraterStatus crater_weld(const struct CraterMesh *mesh,
                              const struct CraterWeldSettings *settings,
                              struct CraterMesh **out);

// Joins equal vertices, and removes flat and double triangles.
//
// It runs on the GPU, and the result comes back.
enum CraterStatus crater_gpu_weld(const struct CraterGpu *gpu,
                                  const struct CraterMesh *mesh,
                                  const struct CraterWeldSettings *settings,
                                  struct CraterMesh **out);

// Joins equal vertices, and removes flat and double triangles.
//
// The mesh stays on the GPU.
enum CraterStatus crater_gpu_keep_weld(const struct CraterGpu *gpu,
                                       const struct CraterMesh *mesh,
                                       const struct CraterWeldSettings *settings,
                                       struct CraterGpuMesh **out);

// How often the closed surface goes around each point. 0 outside, 1 inside, 2 where two parts
// overlap, -1 where the faces point inwards.
//
// `points`: 3 numbers each.
//
// The result is an array.
enum CraterStatus crater_winding_numbers(const struct CraterMesh *mesh,
                                         const float *points,
                                         size_t points_count,
                                         const struct CraterWindingNumbersSettings *settings,
                                         struct CraterResult **out);

// Prepares a Boolean of two meshes that runs again whenever the second one
// moves. Both stay on the GPU. `operation` is a `CraterBooleanOperation`. Call
// `crater_gpu_preview_move` for the first result.
enum CraterStatus crater_gpu_preview_new(const struct CraterGpu *gpu,
                                         int32_t operation,
                                         const struct CraterMesh *first,
                                         const struct CraterMesh *second,
                                         const struct CraterPreviewSettings *settings,
                                         struct CraterGpuPreview **out);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* CRATER_H */


/* Settings begin with one of these. */
#define CRATER_ALIGN_SETTINGS_INIT \
  {sizeof(CraterAlignSettings), 0, 0, 0, 0, 0, {0}, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_ALIGN_POINTS_SETTINGS_INIT \
  {sizeof(CraterAlignPointsSettings), 0, 0, 0, {0}, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_BOOLEAN_CHAIN_SETTINGS_INIT \
  {sizeof(CraterBooleanChainSettings), 0, 0, 0, 0, {0}, 0, 0, 0, 0, 0}
#define CRATER_CLOSEST_POINTS_SETTINGS_INIT \
  {sizeof(CraterClosestPointsSettings), 0, 0, 0, 0}
#define CRATER_COLLISIONS_SETTINGS_INIT \
  {sizeof(CraterCollisionsSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_COMPARE_SETTINGS_INIT \
  {sizeof(CraterCompareSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_COMPARE_POINTS_SETTINGS_INIT \
  {sizeof(CraterComparePointsSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_COMPONENTS_SETTINGS_INIT \
  {sizeof(CraterComponentsSettings), 0, 0, 0, 0, 0}
#define CRATER_CONTACTS_SETTINGS_INIT \
  {sizeof(CraterContactsSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_CONTAINS_SETTINGS_INIT \
  {sizeof(CraterContainsSettings), 0, 0, 0, 0, 0}
#define CRATER_CONVEX_HULL_SETTINGS_INIT \
  {sizeof(CraterConvexHullSettings), 0, 0, 0, 0}
#define CRATER_CONVEX_HULL_2D_SETTINGS_INIT \
  {sizeof(CraterConvexHull2dSettings), 0, 0, 0, 0}
#define CRATER_CURVATURE_SETTINGS_INIT \
  {sizeof(CraterCurvatureSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_CURVATURE_DIRECTIONS_SETTINGS_INIT \
  {sizeof(CraterCurvatureDirectionsSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_DEFORM_SETTINGS_INIT \
  {sizeof(CraterDeformSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_DISTANCE_SETTINGS_INIT \
  {sizeof(CraterDistanceSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_DISTANCE_FIELD_SETTINGS_INIT \
  {sizeof(CraterDistanceFieldSettings), 0, 0, 0, 0, {0}, 0, 0, 0, 0}
#define CRATER_DOWNSAMPLE_SETTINGS_INIT \
  {sizeof(CraterDownsampleSettings), 0, 0, 0, {0}, 0}
#define CRATER_EDGES_SETTINGS_INIT \
  {sizeof(CraterEdgesSettings), 0, 0, 0, 0}
#define CRATER_ESTIMATE_NORMALS_SETTINGS_INIT \
  {sizeof(CraterEstimateNormalsSettings), 0, 0, 0, {0}, {0}, 0}
#define CRATER_EXTRACT_SETTINGS_INIT \
  {sizeof(CraterExtractSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_FACE_NORMALS_SETTINGS_INIT \
  {sizeof(CraterFaceNormalsSettings), 0, 0, 0, 0}
#define CRATER_FEATURE_LINES_SETTINGS_INIT \
  {sizeof(CraterFeatureLinesSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_FIELD_BOOLEAN_SETTINGS_INIT \
  {sizeof(CraterFieldBooleanSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_FIT_POINTS_SETTINGS_INIT \
  {sizeof(CraterFitPointsSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_FLIP_SETTINGS_INIT \
  {sizeof(CraterFlipSettings), 0, 0, 0, 0}
#define CRATER_FROM_POLYGONS_SETTINGS_INIT \
  {sizeof(CraterFromPolygonsSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_GEODESIC_DISTANCES_SETTINGS_INIT \
  {sizeof(CraterGeodesicDistancesSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_GEODESIC_PATH_SETTINGS_INIT \
  {sizeof(CraterGeodesicPathSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_IMPRINT_SETTINGS_INIT \
  {sizeof(CraterImprintSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_INTERSECT_SETTINGS_INIT \
  {sizeof(CraterIntersectSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_INTERSECTION_LINES_SETTINGS_INIT \
  {sizeof(CraterIntersectionLinesSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_INTERSECTION_NETWORK_SETTINGS_INIT \
  {sizeof(CraterIntersectionNetworkSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_ISOBANDS_SETTINGS_INIT \
  {sizeof(CraterIsobandsSettings), 0, 0, 0, 0, 0}
#define CRATER_ISOLINES_SETTINGS_INIT \
  {sizeof(CraterIsolinesSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_LEVEL_SET_SETTINGS_INIT \
  {sizeof(CraterLevelSetSettings), 0, 0, 0, 0}
#define CRATER_LOCATE_SETTINGS_INIT \
  {sizeof(CraterLocateSettings), 0, 0, 0, 0, 0}
#define CRATER_MEASURE_SETTINGS_INIT \
  {sizeof(CraterMeasureSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_MERGE_SETTINGS_INIT \
  {sizeof(CraterMergeSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_MINKOWSKI_DIFFERENCE_SETTINGS_INIT \
  {sizeof(CraterMinkowskiDifferenceSettings), 0, 0, 0}
#define CRATER_MINKOWSKI_SUM_SETTINGS_INIT \
  {sizeof(CraterMinkowskiSumSettings), 0, 0, 0}
#define CRATER_NEAREST_SOURCES_SETTINGS_INIT \
  {sizeof(CraterNearestSourcesSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_OFFSET_SETTINGS_INIT \
  {sizeof(CraterOffsetSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_OPEN_EDGES_SETTINGS_INIT \
  {sizeof(CraterOpenEdgesSettings), 0, 0, 0, 0}
#define CRATER_ORIENT_SETTINGS_INIT \
  {sizeof(CraterOrientSettings), 0, 0, 0, 0, 0}
#define CRATER_ORIENTED_BOX_SETTINGS_INIT \
  {sizeof(CraterOrientedBoxSettings), 0, 0, 0, 0}
#define CRATER_OUTER_SHELL_SETTINGS_INIT \
  {sizeof(CraterOuterShellSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_OUTLIERS_SETTINGS_INIT \
  {sizeof(CraterOutliersSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_POINT_NEIGHBORS_SETTINGS_INIT \
  {sizeof(CraterPointNeighborsSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_RAYCAST_SETTINGS_INIT \
  {sizeof(CraterRaycastSettings), 0, 0, 0, 0, 0}
#define CRATER_RAYCAST_ALL_SETTINGS_INIT \
  {sizeof(CraterRaycastAllSettings), 0, 0, 0, 0, 0}
#define CRATER_RECONSTRUCT_SETTINGS_INIT \
  {sizeof(CraterReconstructSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_REMESH_SETTINGS_INIT \
  {sizeof(CraterRemeshSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_REPAIR_SETTINGS_INIT \
  {sizeof(CraterRepairSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SAMPLE_SURFACE_SETTINGS_INIT \
  {sizeof(CraterSampleSurfaceSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SEGMENT_SETTINGS_INIT \
  {sizeof(CraterSegmentSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SEGMENT_FROM_SETTINGS_INIT \
  {sizeof(CraterSegmentFromSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SELF_COLLISIONS_SETTINGS_INIT \
  {sizeof(CraterSelfCollisionsSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SELF_IMPRINT_SETTINGS_INIT \
  {sizeof(CraterSelfImprintSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SELF_INTERSECTION_LINES_SETTINGS_INIT \
  {sizeof(CraterSelfIntersectionLinesSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SEPARATE_SETTINGS_INIT \
  {sizeof(CraterSeparateSettings), 0, 0, 0, 0, 0}
#define CRATER_SHARP_EDGES_SETTINGS_INIT \
  {sizeof(CraterSharpEdgesSettings), 0, 0, 0, 0, 0}
#define CRATER_SIGNED_DISTANCES_SETTINGS_INIT \
  {sizeof(CraterSignedDistancesSettings), 0, 0, 0, 0, 0}
#define CRATER_SIMPLIFY_SETTINGS_INIT \
  {sizeof(CraterSimplifySettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SLICE_SETTINGS_INIT \
  {sizeof(CraterSliceSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_SLICE_LAYERS_SETTINGS_INIT \
  {sizeof(CraterSliceLayersSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_SMOOTH_SETTINGS_INIT \
  {sizeof(CraterSmoothSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SPLIT_SETTINGS_INIT \
  {sizeof(CraterSplitSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SUBDIVIDE_SETTINGS_INIT \
  {sizeof(CraterSubdivideSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_SUBTRACT_SETTINGS_INIT \
  {sizeof(CraterSubtractSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_THICKEN_SETTINGS_INIT \
  {sizeof(CraterThickenSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_TRIANGLE_NEIGHBORS_SETTINGS_INIT \
  {sizeof(CraterTriangleNeighborsSettings), 0, 0, 0, 0}
#define CRATER_TRIANGULATE_SETTINGS_INIT \
  {sizeof(CraterTriangulateSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_TRIANGULATE_POINTS_SETTINGS_INIT \
  {sizeof(CraterTriangulatePointsSettings), 0, 0, 0, 0}
#define CRATER_UNION_SETTINGS_INIT \
  {sizeof(CraterUnionSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_UNIQUE_POINTS_SETTINGS_INIT \
  {sizeof(CraterUniquePointsSettings), 0, 0, 0, 0, 0, 0}
#define CRATER_VERTEX_NEIGHBORS_SETTINGS_INIT \
  {sizeof(CraterVertexNeighborsSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_VERTEX_NORMALS_SETTINGS_INIT \
  {sizeof(CraterVertexNormalsSettings), 0, 0, 0, 0, 0}
#define CRATER_VOLUMES_SETTINGS_INIT \
  {sizeof(CraterVolumesSettings), 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_WELD_SETTINGS_INIT \
  {sizeof(CraterWeldSettings), 0, 0, 0, 0, 0, 0, 0, 0, 0}
#define CRATER_WINDING_NUMBERS_SETTINGS_INIT \
  {sizeof(CraterWindingNumbersSettings), 0, 0, 0, 0}
#define CRATER_READ_SETTINGS_INIT \
  {sizeof(CraterReadSettings), 0, 0, 0, 0, 0, 0, 0}
#define CRATER_PREVIEW_SETTINGS_INIT \
  {sizeof(CraterPreviewSettings), 0, 0, 0, 0, {0}, 0, 0}
