use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

use crater::{Mat4, Mesh, Result as MeshResult, Vec3};
use gltf::buffer::Source;
use gltf::mesh::Mode;

type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Loads all triangle primitives reachable from the default glTF scene into
/// one immutable BoolCompute mesh. Node transforms and mesh instancing are
/// baked into vertex positions; materials and textures are deliberately not
/// loaded because they cannot affect a geometric Boolean.
pub fn load(path: &Path) -> AnyResult<Mesh> {
    let gltf = gltf::Gltf::open(path)?;
    let base_directory = path.parent().unwrap_or_else(|| Path::new("."));
    let buffers = load_buffers(&gltf, base_directory)?;
    let scene = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .ok_or_else(|| invalid_data("glTF contains no scene"))?;

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for node in scene.nodes() {
        append_node(
            node,
            Mat4::IDENTITY,
            &buffers,
            &mut vertices,
            &mut triangles,
        )?;
    }
    if triangles.is_empty() {
        return Err(invalid_data("glTF scene contains no triangle primitives").into());
    }
    Ok(Mesh::new(vertices, triangles)?)
}

/// Centers a mesh at the origin and scales its longest axis to `extent`.
pub fn normalize_longest_extent(mesh: &Mesh, extent: f32) -> MeshResult<Mesh> {
    let bounds = mesh.bounds();
    let longest = bounds.extent().max_element();
    if !extent.is_finite() || extent <= 0.0 || !longest.is_finite() || longest <= 0.0 {
        return Err(crater::Error::InvalidOutput(
            "cannot normalize a zero-sized or non-finite mesh".to_owned(),
        ));
    }
    let transform =
        Mat4::from_scale(Vec3::splat(extent / longest)) * Mat4::from_translation(-bounds.center());
    mesh.transformed(transform)
}

/// Re-indexes geometry-only benchmark input by exactly equal positions.
///
/// glTF render primitives commonly split a geometric vertex at material,
/// normal, or texture seams. The benchmark loader deliberately ignores those
/// attributes, so retaining the duplicate indices would turn a closed surface
/// into an artificial open soup. This operation does not use a tolerance and
/// does not merge merely nearby geometry.
pub fn weld_exact_positions(mesh: &Mesh) -> MeshResult<Mesh> {
    let mut remap = Vec::with_capacity(mesh.vertex_count());
    let mut vertices = Vec::new();
    let mut indices = HashMap::with_capacity(mesh.vertex_count());
    for &position in mesh.vertices() {
        let key = position.map(|component| {
            if component == 0.0 {
                0
            } else {
                component.to_bits()
            }
        });
        let index = *indices.entry(key).or_insert_with(|| {
            let index = vertices.len() as u32;
            vertices.push(position);
            index
        });
        remap.push(index);
    }
    let triangles = mesh
        .triangles()
        .iter()
        .map(|triangle| triangle.map(|vertex| remap[vertex as usize]))
        .filter(|triangle| {
            triangle[0] != triangle[1] && triangle[1] != triangle[2] && triangle[2] != triangle[0]
        })
        .collect();
    Mesh::new(vertices, triangles)
}

fn load_buffers(gltf: &gltf::Gltf, base_directory: &Path) -> AnyResult<Vec<Vec<u8>>> {
    let buffer_count = gltf.buffers().len();
    let mut buffers = vec![Vec::new(); buffer_count];
    for buffer in gltf.buffers() {
        let bytes = match buffer.source() {
            Source::Bin => gltf
                .blob
                .as_ref()
                .ok_or_else(|| invalid_data("glTF buffer references a missing GLB binary blob"))?
                .clone(),
            Source::Uri(uri) => {
                if uri.starts_with("data:") || uri.contains("://") {
                    return Err(invalid_data(format!(
                        "unsupported glTF buffer URI '{uri}'; use a relative external buffer or GLB"
                    ))
                    .into());
                }
                fs::read(base_directory.join(uri))?
            }
        };
        if bytes.len() < buffer.length() {
            return Err(invalid_data(format!(
                "glTF buffer {} declares {} bytes but only {} were loaded",
                buffer.index(),
                buffer.length(),
                bytes.len()
            ))
            .into());
        }
        buffers[buffer.index()] = bytes;
    }
    Ok(buffers)
}

fn append_node(
    node: gltf::Node<'_>,
    parent_transform: Mat4,
    buffers: &[Vec<u8>],
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<[u32; 3]>,
) -> AnyResult<()> {
    let local_transform = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_transform = parent_transform * local_transform;
    let reverses_winding = world_transform.determinant() < 0.0;

    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            append_primitive(
                primitive,
                world_transform,
                reverses_winding,
                buffers,
                vertices,
                triangles,
            )?;
        }
    }
    for child in node.children() {
        append_node(child, world_transform, buffers, vertices, triangles)?;
    }
    Ok(())
}

fn append_primitive(
    primitive: gltf::Primitive<'_>,
    transform: Mat4,
    reverses_winding: bool,
    buffers: &[Vec<u8>],
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<[u32; 3]>,
) -> AnyResult<()> {
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let positions = reader
        .read_positions()
        .ok_or_else(|| invalid_data("glTF triangle primitive has no POSITION attribute"))?
        .collect::<Vec<_>>();
    let base_vertex = u32::try_from(vertices.len())
        .map_err(|_| invalid_data("combined glTF scene exceeds u32 vertex indexing"))?;
    vertices.extend(
        positions
            .iter()
            .map(|position| transform.transform_point3(Vec3::from(*position)).to_array()),
    );

    let indices = reader
        .read_indices()
        .map(|indices| indices.into_u32().collect::<Vec<_>>())
        .unwrap_or_else(|| (0..positions.len() as u32).collect());
    let mut push = |mut triangle: [u32; 3]| -> AnyResult<()> {
        if triangle
            .iter()
            .any(|&index| index as usize >= positions.len())
        {
            return Err(invalid_data("glTF primitive index exceeds POSITION count").into());
        }
        if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[2] == triangle[0] {
            return Ok(());
        }
        if reverses_winding {
            triangle.swap(1, 2);
        }
        for index in &mut triangle {
            *index = base_vertex
                .checked_add(*index)
                .ok_or_else(|| invalid_data("combined glTF scene exceeds u32 vertex indexing"))?;
        }
        triangles.push(triangle);
        Ok(())
    };

    match primitive.mode() {
        Mode::Triangles => {
            let mut chunks = indices.chunks_exact(3);
            for chunk in &mut chunks {
                push([chunk[0], chunk[1], chunk[2]])?;
            }
            if !chunks.remainder().is_empty() {
                return Err(
                    invalid_data("glTF triangle index count is not divisible by three").into(),
                );
            }
        }
        Mode::TriangleStrip => {
            for (index, window) in indices.windows(3).enumerate() {
                let triangle = if index % 2 == 0 {
                    [window[0], window[1], window[2]]
                } else {
                    [window[1], window[0], window[2]]
                };
                push(triangle)?;
            }
        }
        Mode::TriangleFan => {
            if let Some(&first) = indices.first() {
                for edge in indices[1..].windows(2) {
                    push([first, edge[0], edge[1]])?;
                }
            }
        }
        mode => {
            return Err(invalid_data(format!(
                "unsupported glTF primitive mode {mode:?}; Boolean inputs must be triangles"
            ))
            .into());
        }
    }
    Ok(())
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rock_fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/assets/polyhaven/rock_07/rock_07_1k.gltf")
    }

    #[test]
    fn loads_pinned_poly_haven_rock_geometry() {
        let mesh = load(&rock_fixture()).expect("pinned glTF fixture should load");
        assert_eq!(mesh.vertex_count(), 7_914);
        assert_eq!(mesh.triangle_count(), 14_844);
        assert_eq!(
            mesh.fingerprint().to_string(),
            "cf05348e4af5d4f6976dca0d3b79d9ee"
        );
    }

    #[test]
    fn normalizes_longest_extent_without_changing_topology() {
        let source = load(&rock_fixture()).expect("pinned glTF fixture should load");
        let normalized = normalize_longest_extent(&source, 2.0).expect("fixture should normalize");
        assert_eq!(normalized.triangles(), source.triangles());
        assert!((normalized.bounds().extent().max_element() - 2.0).abs() <= 1.0e-5);
        assert!(normalized.bounds().center().length() <= 1.0e-5);
    }

    #[test]
    fn exact_position_weld_closes_pinned_rock_render_seams() {
        let source = load(&rock_fixture()).expect("pinned glTF fixture should load");
        let welded = weld_exact_positions(&source).expect("exact weld should remain a valid mesh");
        assert_eq!(welded.vertex_count(), 7_424);
        assert_eq!(welded.triangle_count(), source.triangle_count());
        assert!(welded.topology_report().is_closed_manifold());
    }
}
