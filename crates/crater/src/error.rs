use thiserror::Error;

/// Error type returned by BoolCompute.
#[derive(Debug, Error)]
pub enum Error {
    #[error("mesh contains no vertices")]
    EmptyVertices,
    #[error("mesh contains no triangles")]
    EmptyTriangles,
    #[error("vertex {index} contains a non-finite coordinate")]
    NonFiniteVertex { index: usize },
    #[error(
        "vertex attribute {attribute} has {count} values, but the mesh has {vertex_count} vertices"
    )]
    InvalidVertexAttributeCount {
        attribute: &'static str,
        count: usize,
        vertex_count: usize,
    },
    #[error("vertex attribute {attribute} contains a non-finite value at index {index}")]
    NonFiniteVertexAttribute {
        attribute: &'static str,
        index: usize,
    },
    #[error("mesh has {count} triangle material IDs, but {triangle_count} triangles")]
    InvalidTriangleMaterialCount { count: usize, triangle_count: usize },
    #[error("triangle {triangle} references vertex {index}, but only {vertex_count} exist")]
    InvalidIndex {
        triangle: usize,
        index: u32,
        vertex_count: usize,
    },
    #[error("grid resolution {0} is outside the supported range 8..=512")]
    InvalidResolution(u32),
    #[error("the finite oriented sheet cannot be certified to cover the cut across the other operand")]
    UnsupportedSheetExtent,
    #[error("grid allocation would require {samples} samples, above the configured limit {limit}")]
    GridTooLarge { samples: usize, limit: usize },
    #[error("mesh instance transform must be invertible and use uniform scale")]
    UnsupportedTransform,
    #[error("ray origin and direction must be finite, and direction must be non-zero")]
    InvalidRay,
    #[error("component index {index} is out of range for {count} components")]
    InvalidComponent { index: usize, count: usize },
    #[error("the requested backend is not available: {0}")]
    BackendUnavailable(&'static str),
    #[error("GPU initialization failed: {0}")]
    GpuInitialization(String),
    #[error("GPU execution failed: {0}")]
    GpuExecution(String),
    #[error("surface extraction produced invalid mesh data: {0}")]
    InvalidOutput(String),
}

pub type Result<T> = std::result::Result<T, Error>;
