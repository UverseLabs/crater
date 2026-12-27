//! Joins the doubled vertices of render meshes for the geometry work, and puts
//! normals, tangents, UVs, colours and materials back afterwards.
//!
//! A render mesh stores a corner more than once wherever its normal or UV
//! changes, so its triangles are not connected there and a cube has 24 open
//! edges. [`Shape`] is the same surface with one vertex per position. Results
//! name the source triangle of every triangle, which is enough to give each
//! corner the values of the side of the seam it is on.
use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshAttributes, MeshCleanupOptions, Vec3,
    VertexWeld, cleanup_mesh_geometry,
};

use crate::{Result, err};

/// Vertices this close count as one when joining equal positions leaves gaps,
/// relative to the largest side of the mesh. The seam of a generated sphere is
/// open by about 1e-16 because sin(2π) is not 0 in floating point.
const SEAM_TOLERANCE: f32 = 1e-6;

/// A surface with one vertex per position and no other channel.
pub struct Shape {
    pub mesh: Mesh,
    /// The source triangle of every triangle. `None` when nothing was dropped.
    sources: Option<Vec<u32>>,
    /// Edges that do not have exactly two faces running in opposite directions.
    pub faults: usize,
}

impl Shape {
    pub fn new(source: &Mesh) -> Result<Shape> {
        let bare =
            Mesh::new(source.vertices().to_vec(), source.triangles().to_vec()).map_err(err)?;
        let exact = Self::welded(&bare, VertexWeld::Exact)?;
        let size = bare.bounds().max - bare.bounds().min;
        let distance = size.max_element() * SEAM_TOLERANCE;
        if exact.faults == 0 || distance <= 0.0 {
            return Ok(exact);
        }
        let near = Self::welded(&bare, VertexWeld::Epsilon { distance })?;
        Ok(if near.faults < exact.faults {
            near
        } else {
            exact
        })
    }

    /// A surface whose vertices are already joined, such as a Boolean result.
    pub fn joined(mesh: Mesh, faults: usize) -> Shape {
        Shape {
            mesh,
            sources: None,
            faults,
        }
    }

    fn welded(bare: &Mesh, weld: VertexWeld) -> Result<Shape> {
        let options = MeshCleanupOptions {
            weld,
            degenerate_faces: DegenerateFacePolicy::Keep,
            duplicate_faces: DuplicateFacePolicy::Keep,
            ..Default::default()
        };
        let mut mesh = cleanup_mesh_geometry(bare, options).map_err(err)?;
        // Triangles that joining turned into a line or a point.
        let collapsed = |&[a, b, c]: &[u32; 3]| a == b || b == c || c == a;
        let mut sources = None;
        if mesh.triangles().iter().any(collapsed) {
            let (kept, triangles): (Vec<u32>, Vec<[u32; 3]>) = (0..)
                .zip(mesh.triangles())
                .filter(|(_, t)| !collapsed(t))
                .map(|(i, t)| (i, *t))
                .unzip();
            mesh = Mesh::new(mesh.vertices().to_vec(), triangles).map_err(err)?;
            sources = Some(kept);
        }
        let faults = faults(&mesh);
        Ok(Shape {
            mesh,
            sources,
            faults,
        })
    }

    pub fn source(&self, triangle: u32) -> u32 {
        self.sources
            .as_ref()
            .map_or(triangle, |sources| sources[triangle as usize])
    }
}

pub fn faults(mesh: &Mesh) -> usize {
    let topology = mesh.topology_report();
    topology.boundary_edges + topology.non_manifold_edges + topology.orientation_conflicts
}

/// A source surface as it stands in the result.
pub struct Placed<'a> {
    pub source: &'a Mesh,
    pub shape: &'a Shape,
    /// Rotation, even scale and translation from the source to the result.
    pub matrix: crater::Mat4,
    /// The result shows the back of this surface, as subtraction does with the
    /// second mesh.
    pub flipped: bool,
}

/// Where a result triangle comes from.
pub enum Origin {
    Source {
        operand: usize,
        triangle: u32,
    },
    /// A cap with this material.
    New {
        material: u32,
    },
}

type Corner = [f32; 13];
// Offsets of the channels in a corner.
const NORMAL: usize = 0;
const TANGENT: usize = 3;
const UV: usize = 7;
const COLOR: usize = 9;

/// The result's triangles with every channel that one of the sources has.
/// Sources without a channel get flat normals, UV 0 and white.
pub fn attach(result: &Mesh, sources: &[Placed], origin: impl Fn(usize) -> Origin) -> Result<Mesh> {
    let has = |get: fn(&MeshAttributes) -> bool| sources.iter().any(|s| get(s.source.attributes()));
    let normals = has(|a| a.normals.is_some());
    let uvs = has(|a| a.tex_coords_0.is_some());
    let colors = has(|a| a.colors_0.is_some());
    // A tangent cannot be made up, so all sources must have them.
    let tangents = sources
        .iter()
        .all(|s| s.source.attributes().tangents.is_some());
    let materials = sources
        .iter()
        .any(|s| s.source.triangle_materials().is_some());
    if !(normals || uvs || colors || tangents || materials) {
        return Ok(result.clone());
    }

    // The output vertices made from each result vertex, as linked lists.
    const NONE: u32 = u32::MAX;
    let mut first = vec![NONE; result.vertex_count()];
    let mut next: Vec<u32> = Vec::with_capacity(result.vertex_count());
    let mut vertices: Vec<[f32; 3]> = Vec::with_capacity(result.vertex_count());
    let mut corners: Vec<Corner> = Vec::with_capacity(result.vertex_count());
    let mut triangles = Vec::with_capacity(result.triangle_count());
    let mut ids = Vec::with_capacity(if materials {
        result.triangle_count()
    } else {
        0
    });

    for (t, &triangle) in result.triangles().iter().enumerate() {
        let places = triangle.map(|v| Vec3::from(result.vertices()[v as usize]));
        let flat = (places[1] - places[0])
            .cross(places[2] - places[0])
            .normalize_or_zero();
        let mut values = [[0.0; 13]; 3];
        for value in &mut values {
            value[NORMAL..NORMAL + 3].copy_from_slice(&flat.to_array());
            value[COLOR..].fill(1.0);
        }
        let material = match origin(t) {
            Origin::New { material } => material,
            Origin::Source { operand, triangle } => {
                let placed = &sources[operand];
                let source = placed.shape.source(triangle);
                sample(placed, triangle, source, places, &mut values);
                placed
                    .source
                    .triangle_materials()
                    .map_or(0, |ids| ids[source as usize])
            }
        };
        if materials {
            ids.push(material);
        }
        let mut output = [0; 3];
        for corner in 0..3 {
            let v = triangle[corner] as usize;
            let mut at = first[v];
            while at != NONE && !same(&corners[at as usize], &values[corner]) {
                at = next[at as usize];
            }
            if at == NONE {
                at = vertices.len() as u32;
                vertices.push(result.vertices()[v]);
                corners.push(values[corner]);
                next.push(first[v]);
                first[v] = at;
            }
            output[corner] = at;
        }
        triangles.push(output);
    }

    fn channel<const N: usize>(
        wanted: bool,
        corners: &[Corner],
        at: usize,
    ) -> Option<Vec<[f32; N]>> {
        wanted.then(|| {
            corners
                .iter()
                .map(|c| std::array::from_fn(|i| c[at + i]))
                .collect()
        })
    }
    let attributes = MeshAttributes {
        normals: channel(normals, &corners, NORMAL),
        tangents: channel(tangents, &corners, TANGENT),
        tex_coords_0: channel(uvs, &corners, UV),
        colors_0: channel(colors, &corners, COLOR),
    };
    if triangles.is_empty() {
        return Ok(result.clone());
    }
    Mesh::new_with_attributes(vertices, triangles, attributes, materials.then_some(ids))
        .map_err(err)
}

/// Two samples of one source corner differ only by rounding.
fn same(a: &Corner, b: &Corner) -> bool {
    a.iter()
        .zip(b)
        .all(|(a, b)| a == b || (a - b).abs() <= 1e-5 * a.abs().max(1.0))
}

/// The source's channels at three points of one of its triangles.
fn sample(
    placed: &Placed,
    triangle: u32,
    source: u32,
    points: [Vec3; 3],
    values: &mut [Corner; 3],
) {
    let shape = &placed.shape.mesh;
    let from = shape.triangles()[triangle as usize].map(|v| {
        placed
            .matrix
            .transform_point3(Vec3::from(shape.vertices()[v as usize]))
            .as_dvec3()
    });
    let vertices = placed.source.triangles()[source as usize].map(|v| v as usize);
    let channels = placed.source.attributes();
    let (u, v) = (from[1] - from[0], from[2] - from[0]);
    let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
    let area = uu * vv - uv * uv;
    for (value, point) in values.iter_mut().zip(points) {
        let p = point.as_dvec3() - from[0];
        let (pu, pv) = (p.dot(u), p.dot(v));
        let mut weights = if area > 0.0 {
            let (b, c) = ((vv * pu - uv * pv) / area, (uu * pv - uv * pu) / area);
            [1.0 - b - c, b, c].map(|w| w.max(0.0))
        } else {
            // A triangle without area: the nearest corner.
            let near = |i: usize| (point.as_dvec3() - from[i]).length_squared();
            let best = (0..3)
                .min_by(|&a, &b| near(a).total_cmp(&near(b)))
                .unwrap_or(0);
            std::array::from_fn(|i| f64::from(i == best))
        };
        if let Some(corner) = weights.iter().position(|&w| w > 1.0 - 1e-6) {
            weights = std::array::from_fn(|i| f64::from(i == corner));
        }
        let total: f64 = weights.iter().sum();
        let mix = |rows: &dyn Fn(usize) -> f32| -> f32 {
            (0..3)
                .map(|i| weights[i] / total * f64::from(rows(vertices[i])))
                .sum::<f64>() as f32
        };
        let direction = |x: f32, y: f32, z: f32| {
            placed
                .matrix
                .transform_vector3(Vec3::new(x, y, z))
                .normalize_or_zero()
        };
        if let Some(rows) = &channels.normals {
            let [x, y, z] = [0, 1, 2].map(|k| mix(&|v| rows[v][k]));
            let normal = direction(x, y, z) * if placed.flipped { -1.0 } else { 1.0 };
            if normal != Vec3::ZERO {
                // Adding 0 turns -0 into 0.
                value[NORMAL..NORMAL + 3].copy_from_slice(&(normal + 0.0).to_array());
            }
        }
        if let Some(rows) = &channels.tangents {
            let [x, y, z] = [0, 1, 2].map(|k| mix(&|v| rows[v][k]));
            let tangent = direction(x, y, z);
            value[TANGENT..TANGENT + 3].copy_from_slice(&tangent.to_array());
            // The bitangent is cross(normal, tangent) * w and must stay.
            let side = rows[vertices[0]][3];
            let turned = placed.flipped != (placed.matrix.determinant() < 0.0);
            value[TANGENT + 3] = if turned { -side } else { side };
        }
        if let Some(rows) = &channels.tex_coords_0 {
            for k in 0..2 {
                value[UV + k] = mix(&|v| rows[v][k]);
            }
        }
        if let Some(rows) = &channels.colors_0 {
            for k in 0..4 {
                value[COLOR + k] = mix(&|v| rows[v][k]);
            }
        }
    }
}
