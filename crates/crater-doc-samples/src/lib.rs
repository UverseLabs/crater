//! Compile-only checks of the Rust samples on the Crater website.
//!
//! `samples.rs` is generated from `site/src/docs/content.ts` by
//! `site/scripts/extract-doc-samples.mjs`; edit the docs, not the generated
//! file. Every sample becomes one function that is type-checked and never
//! called, so no GPU is needed. A page's cards read top to bottom (CPU, then
//! GPU → CPU, then GPU), so each card is compiled after the cards above it.
//! What a sample assumes but does not define (the input mesh, a ray, options
//! chosen elsewhere) is a typed parameter of its function; see `CONTEXT` in
//! the extractor.

// Samples bind names they never read and import more than one card uses, so
// those lints are off. A future that is never awaited or a `Result` that is
// silently dropped would be a wrong sample, so `unused_must_use` is an error.
#![allow(dead_code, unused_variables, unused_mut, unused_imports, unused_assignments, unused_macros)]
#![allow(non_snake_case, clippy::all)]
#![deny(unused_must_use)]

/// The placeholder the docs samples use: `bind(...)` stands for handing GPU
/// buffers to the caller's renderer. It evaluates and borrows its arguments,
/// so they must type-check, and does nothing else.
macro_rules! bind {
    ($($arg:expr),* $(,)?) => {{ $( let _ = &$arg; )* }};
}

/// The same placeholder under the name the home page's sample uses.
macro_rules! draw {
    ($($arg:expr),* $(,)?) => {{ $( let _ = &$arg; )* }};
}

/// The error type every sample returns, so `?` works on any library error.
type SampleResult = Result<(), Box<dyn std::error::Error>>;

mod samples;
