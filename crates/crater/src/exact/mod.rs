//! Exact geometric predicate core.
//!
//! Filtered `orient2d`/`orient3d`, indirect predicates on implicit points
//! (LPI, TPI, in-plane line intersections), exact triangle-triangle contact
//! with canonical keys, exact constrained triangulation of one triangle and
//! exact ray parity with Simulation of Simplicity. Every sign returned here
//! is the sign of the exact real expression over the f64 (f32-valued)
//! inputs. See `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`.

pub(crate) mod big;
pub(crate) mod filter;
pub(crate) mod implicit;
pub(crate) mod predicates;
pub(crate) mod ray;
pub(crate) mod stats;
pub(crate) mod sum;
pub(crate) mod triangulate;
pub(crate) mod tritri;
