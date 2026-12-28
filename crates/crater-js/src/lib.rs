//! The WebAssembly half of the `@uverse.dev/crater` npm package. It runs on one
//! CPU thread. The `gpu` feature adds WebGPU in a second, separate file, which
//! keeps the first download small. The
//! TypeScript half (`packages/js`) is the only caller: it owns the handles
//! below and frees them.
mod attributes;
#[cfg(feature = "gpu")]
mod gpu;

use std::cell::OnceCell;

use attributes::{Origin, Placed, Shape, attach};
use crater::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoLimits, ObjTextureCoordinatePolicy,
    PartialAttributePolicy, export_mesh, import_mesh,
};
use crater::repair::{
    BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillOutcome, HoleFillPolicy,
    HoleMaterialPolicy, MeshRepairOptions, UnfillableHolePolicy, repair_mesh,
};
use crater::{
    Backend, BooleanOperand, BooleanOperation, BooleanRequest, BooleanResult, DegenerateFacePolicy,
    DuplicateFacePolicy, Engine, FillRule, Mat4, Mesh, MeshAttributes, MeshCleanupOptions,
    MeshInstance, MeshQuery, MeshSimplifyOptions, OrientationOptions, PlaneSplitOptions,
    PreparedPlaneSlicer, Ray, SimplifyPlacement, SimplifyTarget, SliceOptions, SlicePlane,
    SplitTriangleSource, Vec3, VertexWeld, cleanup_mesh, measure_mesh, orient_mesh, simplify_mesh,
    split_mesh_by_plane,
};
use js_sys::{Float32Array, Float64Array, Uint8Array, Uint32Array};
use wasm_bindgen::prelude::*;

type Result<T> = std::result::Result<T, JsError>;

fn err(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

fn rows<T: Copy, const N: usize>(flat: &[T], name: &str) -> Result<Vec<[T; N]>> {
    let (rows, rest) = flat.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(err(format!(
            "{name} needs {N} numbers per entry, but has {}",
            flat.len()
        )));
    }
    Ok(rows.to_vec())
}

/// A mesh in WebAssembly memory, with what was prepared for it.
#[wasm_bindgen]
pub struct MeshHandle {
    mesh: Mesh,
    shape: OnceCell<Shape>,
    query: OnceCell<MeshQuery>,
}

impl MeshHandle {
    fn from_mesh(mesh: Mesh) -> Self {
        Self {
            mesh,
            shape: OnceCell::new(),
            query: OnceCell::new(),
        }
    }

    /// `joined` is `mesh` with one vertex per position and the same triangles.
    fn from_result(mesh: Mesh, joined: Mesh) -> Self {
        Self {
            mesh,
            shape: OnceCell::from(Shape::joined(joined)),
            query: OnceCell::new(),
        }
    }

    fn shape(&self) -> Result<&Shape> {
        if self.shape.get().is_none() {
            let _ = self.shape.set(Shape::new(&self.mesh)?);
        }
        Ok(self.shape.get().expect("the shape was just made"))
    }

    fn query(&self) -> &MeshQuery {
        self.query.get_or_init(|| MeshQuery::new(&self.mesh))
    }
}

#[wasm_bindgen]
impl MeshHandle {
    #[wasm_bindgen(constructor)]
    pub fn new(
        positions: &[f32],
        indices: &[u32],
        normals: Option<Vec<f32>>,
        tangents: Option<Vec<f32>>,
        uvs: Option<Vec<f32>>,
        colors: Option<Vec<f32>>,
        materials: Option<Vec<u32>>,
    ) -> Result<MeshHandle> {
        let attributes = MeshAttributes {
            normals: normals.map(|v| rows(&v, "normals")).transpose()?,
            tangents: tangents.map(|v| rows(&v, "tangents")).transpose()?,
            tex_coords_0: uvs.map(|v| rows(&v, "uvs")).transpose()?,
            colors_0: colors.map(|v| rows(&v, "colors")).transpose()?,
        };
        let mesh = Mesh::new_with_attributes(
            rows(positions, "positions")?,
            rows(indices, "indices")?,
            attributes,
            materials,
        )
        .map_err(err)?;
        Ok(Self::from_mesh(mesh))
    }

    pub fn positions(&self) -> Float32Array {
        self.mesh.vertices().as_flattened().into()
    }
    pub fn indices(&self) -> Uint32Array {
        self.mesh.triangles().as_flattened().into()
    }
    pub fn normals(&self) -> Option<Float32Array> {
        self.mesh
            .attributes()
            .normals
            .as_ref()
            .map(|v| v.as_flattened().into())
    }
    pub fn tangents(&self) -> Option<Float32Array> {
        self.mesh
            .attributes()
            .tangents
            .as_ref()
            .map(|v| v.as_flattened().into())
    }
    pub fn uvs(&self) -> Option<Float32Array> {
        self.mesh
            .attributes()
            .tex_coords_0
            .as_ref()
            .map(|v| v.as_flattened().into())
    }
    pub fn colors(&self) -> Option<Float32Array> {
        self.mesh
            .attributes()
            .colors_0
            .as_ref()
            .map(|v| v.as_flattened().into())
    }
    pub fn materials(&self) -> Option<Uint32Array> {
        self.mesh.triangle_materials().map(Into::into)
    }

    /// Edges that keep the surface from being closed, 0 for a solid.
    pub fn faults(&self) -> Result<usize> {
        Ok(self.shape()?.faults())
    }

    /// Triangles, open edges, edges with more than two faces, edges whose
    /// faces disagree, area, signed volume, then the low and high corner.
    /// Vertices at one position count as one.
    pub fn inspect(&self) -> Result<Float64Array> {
        let mesh = &self.shape()?.mesh;
        let measured = measure_mesh(mesh);
        let (topology, bounds) = (&measured.topology, mesh.bounds());
        let values = [
            mesh.triangle_count() as f64,
            topology.boundary_edges as f64,
            topology.non_manifold_edges as f64,
            topology.orientation_conflicts as f64,
            measured.surface_area,
            topology.signed_volume,
            bounds.min.x.into(),
            bounds.min.y.into(),
            bounds.min.z.into(),
            bounds.max.x.into(),
            bounds.max.y.into(),
            bounds.max.z.into(),
        ];
        Ok(values.as_slice().into())
    }

    /// Joins, cleans and turns the faces outwards. `fill` closes flat holes.
    pub fn repair(&self, fill: bool) -> Result<RepairedMesh> {
        let source = self.shape()?;
        let welded = cleanup_mesh(
            &source.mesh,
            MeshCleanupOptions {
                weld: VertexWeld::Exact,
                degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                duplicate_faces: DuplicateFacePolicy::SameWinding,
                ..Default::default()
            },
        )
        .map_err(err)?
        .mesh;
        let cleaned = self.mesh.triangle_count() - welded.triangle_count();
        let repaired = repair_mesh(
            &welded,
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
                hole_fill: if fill {
                    HoleFillPolicy::PlanarEarClipping {
                        max_edges_per_hole: 256,
                        material: HoleMaterialPolicy::MajorityBoundary,
                        unfillable: UnfillableHolePolicy::Preserve,
                    }
                } else {
                    HoleFillPolicy::Disabled
                },
                duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
                ..Default::default()
            },
        )
        .map_err(err)?;
        let filled = |fill: &&crater::repair::HoleFillRecord| {
            matches!(fill.outcome, HoleFillOutcome::Filled { .. })
        };
        let holes_filled = repaired.report.hole_fills.iter().filter(filled).count();
        let duplicates = repaired.report.removed_duplicate_facets.len();
        // A surface without a consistent side (a Möbius strip, an edge with
        // three faces) keeps the faces as they are.
        let (mesh, flipped) = match orient_mesh(&repaired.mesh, OrientationOptions::default()) {
            Ok(oriented) => {
                let flipped = oriented
                    .report
                    .provenance
                    .iter()
                    .filter(|face| face.flipped)
                    .count();
                (oriented.mesh, flipped)
            }
            Err(_) => (repaired.mesh, 0),
        };
        Ok(RepairedMesh {
            mesh: Some(MeshHandle::from_mesh(mesh)),
            holes_filled: holes_filled as u32,
            triangles_removed: (cleaned + duplicates) as u32,
            triangles_flipped: flipped as u32,
        })
    }

    /// `target` is a share of the triangles up to 1, or a number of them.
    pub fn simplify(&self, target: f64, is_count: bool) -> Result<MeshHandle> {
        let target = if is_count {
            SimplifyTarget::TriangleCount(target as usize)
        } else {
            SimplifyTarget::TriangleRatio(target as f32)
        };
        let channels = self.mesh.attributes();
        // Edges where the UV, colour or material changes stay where they are.
        // Normals do not hold anything back; they are looked up afterwards.
        let plain = channels.tex_coords_0.is_none()
            && channels.colors_0.is_none()
            && self.mesh.triangle_materials().is_none();
        let shape = if plain {
            self.shape()?.mesh.clone()
        } else {
            join_identical(&self.mesh)?
        };
        let result = if plain {
            shape.simplified_surface(target)
        } else {
            let options = MeshSimplifyOptions {
                target,
                placement: SimplifyPlacement::Unconstrained,
                ..Default::default()
            };
            simplify_mesh(&shape, options)
        };
        let mesh = result.map_err(err)?.mesh;
        let mesh = match &channels.normals {
            Some(normals) => with_nearest_normals(&mesh, self.query(), normals)?,
            None => mesh,
        };
        Ok(Self::from_mesh(mesh))
    }

    /// The part in front of the plane and the part behind it.
    pub fn split(
        &self,
        point: &[f64],
        normal: &[f64],
        cap: bool,
        cap_material: u32,
    ) -> Result<SplitParts> {
        let shape = self.shape()?;
        let options = PlaneSplitOptions {
            cap,
            ..Default::default()
        };
        let split =
            split_mesh_by_plane(&shape.mesh, plane(point, normal)?, options).map_err(err)?;
        let part = |side: crater::SplitMeshSide| -> Result<Option<MeshHandle>> {
            let Some(mesh) = side.mesh else {
                return Ok(None);
            };
            let placed = Placed {
                source: &self.mesh,
                shape,
                matrix: Mat4::IDENTITY,
                flipped: false,
            };
            let full = attach(&mesh, &[placed], |t| match side.triangle_provenance[t] {
                SplitTriangleSource::Source { triangle } => Origin::Source {
                    operand: 0,
                    triangle,
                },
                SplitTriangleSource::Cap { .. } => Origin::New {
                    material: cap_material,
                },
            })?;
            Ok(Some(MeshHandle::from_result(full, mesh)))
        };
        Ok(SplitParts {
            front: part(split.positive)?,
            back: part(split.negative)?,
        })
    }

    /// Contours of the planes through `points` (three numbers each) with one
    /// normal.
    pub fn slice(&self, points: &[f64], normal: &[f64]) -> Result<Contours> {
        let mut slicer = PreparedPlaneSlicer::new(&self.shape()?.mesh);
        let mut contours = Contours::default();
        for point in points.chunks_exact(3) {
            let slice = slicer
                .slice(plane(point, normal)?, SliceOptions::default())
                .map_err(err)?;
            for line in &slice.polylines {
                // A closed line repeats its first point; `closed` says it already.
                let keep = line.points.len() - usize::from(line.closed);
                contours.points.extend(
                    line.points[..keep]
                        .iter()
                        .flat_map(|&p| slice.points[p as usize].position),
                );
                contours.sizes.push(keep as u32);
                contours.closed.push(line.closed.into());
            }
            contours.layers.push(slice.polylines.len() as u32);
        }
        Ok(contours)
    }

    /// The file's bytes. `format` is `stl`, `stl-ascii`, `obj`, `ply` or
    /// `ply-ascii`.
    pub fn write(&self, format: &str) -> Result<Uint8Array> {
        let format = match format {
            "stl" => MeshFileFormat::StlBinary,
            "stl-ascii" => MeshFileFormat::StlAscii,
            "obj" => MeshFileFormat::Obj,
            "ply" => MeshFileFormat::PlyBinaryLittleEndian,
            "ply-ascii" => MeshFileFormat::PlyAscii,
            _ => {
                return Err(err(
                    "the format must be stl, stl-ascii, obj, ply or ply-ascii",
                ));
            }
        };
        let file =
            export_mesh(&self.mesh, format, MeshExportOptions { limits: limits() }).map_err(err)?;
        Ok(file.bytes.as_slice().into())
    }

    /// Reads STL, OBJ or PLY; the format comes from the content.
    pub fn read(bytes: &[u8]) -> Result<MeshHandle> {
        let options = MeshImportOptions {
            limits: limits(),
            partial_attributes: PartialAttributePolicy::DropIncomplete,
            obj_texture_coordinates: ObjTextureCoordinatePolicy::DropThirdComponent,
            ..Default::default()
        };
        Ok(Self::from_mesh(
            import_mesh(bytes, None, options).map_err(err)?.mesh,
        ))
    }

    /// Six numbers per ray (start, direction) in; eight per ray out: distance
    /// (-1 without a hit), triangle, point, normal.
    pub fn raycast(&self, rays: &[f32], max_distance: f32) -> Result<Float32Array> {
        let mut out = Vec::with_capacity(rays.len() / 6 * 8);
        let query = self.query();
        for [x, y, z, dx, dy, dz] in rows::<_, 6>(rays, "rays")? {
            let ray = Ray::new(Vec3::new(x, y, z), Vec3::new(dx, dy, dz)).map_err(err)?;
            match query.raycast_max(ray, max_distance) {
                Some(hit) => {
                    out.extend([hit.distance, f32::from_bits(hit.triangle)]);
                    out.extend(hit.position.to_array());
                    out.extend(hit.geometric_normal.to_array());
                }
                None => out.extend([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            }
        }
        Ok(out.as_slice().into())
    }

    /// Three numbers per point in; five per point out: distance, triangle,
    /// nearest point.
    pub fn closest(&self, points: &[f32]) -> Result<Float32Array> {
        let points: Vec<_> = rows::<_, 3>(points, "points")?
            .into_iter()
            .map(Vec3::from)
            .collect();
        if points.iter().any(|point| !point.is_finite()) {
            return Err(err("a point contains a value that is not a finite number"));
        }
        let mut out = Vec::with_capacity(points.len() * 5);
        for hit in self.query().closest_points(&points) {
            out.extend([hit.distance(), f32::from_bits(hit.triangle)]);
            out.extend(hit.position.to_array());
        }
        Ok(out.as_slice().into())
    }

    /// 1 for every point inside the closed mesh.
    pub fn contains(&self, points: &[f32]) -> Result<Uint8Array> {
        let query = MeshQuery::new(&self.shape()?.mesh);
        let inside: Vec<u8> = rows::<_, 3>(points, "points")?
            .into_iter()
            .map(|p| u8::from(query.contains(Vec3::from(p), FillRule::EvenOdd)))
            .collect();
        Ok(inside.as_slice().into())
    }
}

/// Joins vertices whose position, UV and colour are the same, and drops the
/// normals and tangents.
fn join_identical(mesh: &Mesh) -> Result<Mesh> {
    let source = mesh.attributes();
    let key = |v: usize| {
        let mut key = [0u32; 9];
        let mut at = 0;
        let mut push = |values: &[f32]| {
            for value in values {
                // -0 and 0 are one place.
                key[at] = (value + 0.0).to_bits();
                at += 1;
            }
        };
        push(&mesh.vertices()[v]);
        source.tex_coords_0.iter().for_each(|c| push(&c[v]));
        source.colors_0.iter().for_each(|c| push(&c[v]));
        key
    };
    let mut seen = std::collections::HashMap::with_capacity(mesh.vertex_count());
    let mut kept = Vec::new();
    let to: Vec<u32> = (0..mesh.vertex_count())
        .map(|v| {
            *seen.entry(key(v)).or_insert_with(|| {
                kept.push(v);
                kept.len() as u32 - 1
            })
        })
        .collect();
    Mesh::new_with_attributes(
        kept.iter().map(|&v| mesh.vertices()[v]).collect(),
        mesh.triangles()
            .iter()
            .map(|t| t.map(|v| to[v as usize]))
            .collect(),
        MeshAttributes {
            tex_coords_0: pick(&source.tex_coords_0, &kept),
            colors_0: pick(&source.colors_0, &kept),
            ..Default::default()
        },
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .map_err(err)
}

/// Every corner takes the normal of the nearest point of the original surface.
/// The lookup is a little inside the triangle, so that both sides of a sharp
/// edge keep their own normal.
fn with_nearest_normals(mesh: &Mesh, original: &MeshQuery, normals: &[[f32; 3]]) -> Result<Mesh> {
    let mut points = Vec::with_capacity(mesh.triangle_count() * 3);
    for triangle in mesh.triangles() {
        let corners = triangle.map(|v| Vec3::from(mesh.vertices()[v as usize]));
        let center = (corners[0] + corners[1] + corners[2]) / 3.0;
        points.extend(corners.map(|corner| corner.lerp(center, 1e-2)));
    }
    let source = mesh.attributes();
    let corners: Vec<usize> = mesh
        .triangles()
        .as_flattened()
        .iter()
        .map(|&v| v as usize)
        .collect();
    let nearest = original.closest_points(&points);
    let looked_up = nearest.iter().enumerate().map(|(corner, hit)| {
        let [a, b, c] =
            mesh.triangles()[corner / 3].map(|v| Vec3::from(mesh.vertices()[v as usize]));
        let flat = (b - a).cross(c - a).normalize_or_zero();
        let triangle = original.mesh().triangles()[hit.triangle as usize];
        let weights = hit.barycentric.to_array();
        let sum: Vec3 = (0..3)
            .map(|i| Vec3::from(normals[triangle[i] as usize]) * weights[i])
            .sum();
        let normal = sum.try_normalize().unwrap_or(hit.geometric_normal);
        // On a much coarser surface the nearest point can be on another side.
        if normal.dot(flat) > 0.5 || flat == Vec3::ZERO {
            normal
        } else {
            flat
        }
    });
    // Corners of one vertex whose normals agree within about 8 degrees share
    // the first one, so smooth surfaces keep one vertex per position.
    let mut variants: Vec<Vec<(Vec3, u32)>> = vec![Vec::new(); mesh.vertex_count()];
    let (mut kept, mut out_normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for (&v, normal) in corners.iter().zip(looked_up) {
        let known = variants[v]
            .iter()
            .find(|(other, _)| other.dot(normal) > 0.99)
            .map(|&(_, id)| id);
        indices.push(known.unwrap_or_else(|| {
            let id = kept.len() as u32;
            variants[v].push((normal, id));
            kept.push(v);
            out_normals.push(normal.to_array());
            id
        }));
    }
    Mesh::new_with_attributes(
        kept.iter().map(|&v| mesh.vertices()[v]).collect(),
        rows(&indices, "indices")?,
        MeshAttributes {
            normals: Some(out_normals),
            tangents: None,
            tex_coords_0: pick(&source.tex_coords_0, &kept),
            colors_0: pick(&source.colors_0, &kept),
        },
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .map_err(err)
}

fn pick<T: Copy>(channel: &Option<Vec<T>>, kept: &[usize]) -> Option<Vec<T>> {
    channel
        .as_ref()
        .map(|values| kept.iter().map(|&v| values[v]).collect())
}

/// The caller chose the file, so there is room for about five million
/// triangles. The engine's own defaults for WebAssembly are smaller.
fn limits() -> MeshIoLimits {
    MeshIoLimits {
        max_input_bytes: 256 << 20,
        max_output_bytes: 512 << 20,
        max_working_bytes: 1 << 30,
        max_vertices: 16_000_000,
        max_triangles: 5_500_000,
        ..Default::default()
    }
}

fn vector(values: &[f64]) -> Result<[f64; 3]> {
    values
        .try_into()
        .map_err(|_| err("a point or direction has three numbers"))
}

fn plane(point: &[f64], normal: &[f64]) -> Result<SlicePlane> {
    SlicePlane::from_point_normal(vector(point)?, vector(normal)?).map_err(err)
}

#[wasm_bindgen]
pub struct RepairedMesh {
    mesh: Option<MeshHandle>,
    #[wasm_bindgen(readonly)]
    pub holes_filled: u32,
    #[wasm_bindgen(readonly)]
    pub triangles_removed: u32,
    #[wasm_bindgen(readonly)]
    pub triangles_flipped: u32,
}

#[wasm_bindgen]
impl RepairedMesh {
    pub fn take(&mut self) -> Option<MeshHandle> {
        self.mesh.take()
    }
}

#[wasm_bindgen]
pub struct SplitParts {
    front: Option<MeshHandle>,
    back: Option<MeshHandle>,
}

#[wasm_bindgen]
impl SplitParts {
    pub fn front(&mut self) -> Option<MeshHandle> {
        self.front.take()
    }
    pub fn back(&mut self) -> Option<MeshHandle> {
        self.back.take()
    }
}

/// Lines of all layers in one list: `layers` counts the lines per layer and
/// `sizes` the points per line.
#[wasm_bindgen]
#[derive(Default)]
pub struct Contours {
    points: Vec<f64>,
    sizes: Vec<u32>,
    closed: Vec<u8>,
    layers: Vec<u32>,
}

#[wasm_bindgen]
impl Contours {
    pub fn points(&self) -> Float64Array {
        self.points.as_slice().into()
    }
    pub fn sizes(&self) -> Uint32Array {
        self.sizes.as_slice().into()
    }
    pub fn closed(&self) -> Uint8Array {
        self.closed.as_slice().into()
    }
    pub fn layers(&self) -> Uint32Array {
        self.layers.as_slice().into()
    }
}

/// The Boolean engine. It keeps what it prepared for recent meshes, so cutting
/// the same model again is much faster than the first time.
#[wasm_bindgen]
pub struct BooleanEngine {
    engine: Engine,
}

#[wasm_bindgen]
impl BooleanEngine {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> BooleanEngine {
        BooleanEngine {
            engine: Engine::builder()
                .cpu_threads(1)
                .cache_capacity_bytes(256 << 20)
                .build(),
        }
    }

    /// `matrix_a` and `matrix_b` are column-major and may only move, turn,
    /// mirror and scale evenly.
    pub fn compute(
        &self,
        operation: &str,
        a: &MeshHandle,
        matrix_a: &[f32],
        b: &MeshHandle,
        matrix_b: &[f32],
    ) -> Result<BooleanOutput> {
        let request = BooleanRequest {
            operation: operation_named(operation)?,
            backend: Backend::Cpu,
            ..Default::default()
        };
        let pair = Pair::new(a, matrix_a, b, matrix_b)?;
        let (left, right) = pair.instances();
        let result = self
            .engine
            .boolean_instances(left, right, request)
            .map_err(err)?;
        pair.finish(result, request.operation)
    }

    pub fn clear(&self) {
        self.engine.clear_cache();
    }
}

fn operation_named(name: &str) -> Result<BooleanOperation> {
    match name {
        "union" => Ok(BooleanOperation::Union),
        "subtract" => Ok(BooleanOperation::Difference),
        "intersect" => Ok(BooleanOperation::Intersection),
        _ => Err(err("the operation must be union, subtract or intersect")),
    }
}

/// Two placed meshes, ready for the CPU or the GPU engine.
struct Pair<'a> {
    meshes: [&'a MeshHandle; 2],
    shapes: [&'a Shape; 2],
    matrices: [Mat4; 2],
}

impl<'a> Pair<'a> {
    fn new(
        a: &'a MeshHandle,
        matrix_a: &[f32],
        b: &'a MeshHandle,
        matrix_b: &[f32],
    ) -> Result<Self> {
        Ok(Self {
            meshes: [a, b],
            shapes: [a.shape()?, b.shape()?],
            matrices: [matrix(matrix_a)?, matrix(matrix_b)?],
        })
    }

    fn instances(&self) -> (MeshInstance<'a>, MeshInstance<'a>) {
        let placed =
            |i: usize| MeshInstance::with_transform(&self.shapes[i].mesh, self.matrices[i]);
        (placed(0), placed(1))
    }

    fn placed(&self, operation: BooleanOperation) -> [Placed<'_>; 2] {
        std::array::from_fn(|i| Placed {
            source: &self.meshes[i].mesh,
            shape: self.shapes[i],
            matrix: self.matrices[i],
            flipped: i == 1 && operation == BooleanOperation::Difference,
        })
    }

    /// Gives the result its normals, UVs, colours and materials back.
    fn finish(&self, result: BooleanResult, operation: BooleanOperation) -> Result<BooleanOutput> {
        let sources = result.triangle_provenance.as_deref().unwrap_or(&[]);
        if sources.len() != result.mesh.triangle_count() {
            return Err(err("the Boolean did not name its source triangles"));
        }
        let origins = sources
            .iter()
            .map(|s| match s.operand {
                BooleanOperand::B => u32::MAX,
                _ => s.source_triangle,
            })
            .collect();
        let mesh = attach(&result.mesh, &self.placed(operation), |t| Origin::Source {
            operand: usize::from(sources[t].operand == BooleanOperand::B),
            triangle: sources[t].source_triangle,
        })?;
        Ok(BooleanOutput {
            mesh: Some(MeshHandle::from_result(mesh, result.mesh)),
            origins,
        })
    }
}

fn matrix(values: &[f32]) -> Result<Mat4> {
    let values: &[f32; 16] = values
        .try_into()
        .map_err(|_| err("a matrix has 16 numbers"))?;
    Ok(Mat4::from_cols_array(values))
}

#[wasm_bindgen]
pub struct BooleanOutput {
    mesh: Option<MeshHandle>,
    origins: Vec<u32>,
}

#[wasm_bindgen]
impl BooleanOutput {
    pub fn take(&mut self) -> Option<MeshHandle> {
        self.mesh.take()
    }
    /// The triangle of the first mesh that each triangle comes from, and
    /// `0xffffffff` for the triangles of the second mesh.
    pub fn origins(&self) -> Uint32Array {
        self.origins.as_slice().into()
    }
}
