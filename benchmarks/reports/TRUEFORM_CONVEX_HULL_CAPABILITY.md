# Trueform volumetric convex-hull capability audit

Audited on 2026-09-05 against the clean pinned Trueform 0.9.17 checkout,
commit `2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143`. This is a statement about
that revision, not all future versions of Trueform.

The frozen BoolCompute `convex.hull` workload constructs a CPU-materialized,
closed, outward **3D** convex hull from every finite source vertex. Equivalent
outputs must retain the exact triangulation-independent hull-vertex identity.
The contract is unchanged by this audit.

## Evidence

The audited public C++ headers, tests, documentation, and Python/TypeScript
bindings expose no native volumetric 3D convex-hull constructor. The hull-named
entry points found are `tf::make_cdt(points)` and its index-map overload:

- [make_cdt.hpp at the pinned revision](https://github.com/polydera/trueform/blob/2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143/include/trueform/topology/make_cdt.hpp): the no-edge overload instantiates `constrained_delaunay_triangulator` and returns its triangulated faces.
- [constrained_delaunay_triangulator.hpp](https://github.com/polydera/trueform/blob/2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143/include/trueform/topology/constrained_delaunay_triangulator.hpp): the class is explicitly two-dimensional and stores `tf::points_buffer<Int, 2>`.
- [pt_converter.hpp](https://github.com/polydera/trueform/blob/2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143/include/trueform/exact/pt_converter.hpp): floating coordinates are converted by scaling, offsetting, rounding, and conversion to the selected integer type.
- [C++ topology documentation](https://github.com/polydera/trueform/blob/2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143/docs/content/cpp/2.modules/03.topology.md): the constrained-Delaunay section describes triangulation and region filtering, not a closed 3D hull constructor.

The local `benchmarks/adapters/trueform-nonboolean/main.cpp` adapter uses the
same pinned library and does not dispatch `convex_hull`. Its CMake configuration
records this source revision. The absence of adapter dispatch alone was not
used as evidence of missing vendor capability; the public library was inspected.

## Benchmark decision

For this pinned library, classify the volumetric 3D hull lane as
`unsupported-by-library`, rather than `adapter-missing`.

Projecting inputs to the 2D CDT API would change the task and output contract.
Writing a separate 3D hull algorithm in the adapter, even using Trueform
predicates, would benchmark adapter-owned construction. Neither is an honest
native Trueform comparison for this workload.

This classification creates no timing row, speedup, parity pass, or claim that
BoolCompute outperforms Trueform. Existing Trueform Boolean, spatial-query, and
other measured feature comparisons are unaffected. Re-audit if the pinned
Trueform revision changes or a relevant native API is identified.
