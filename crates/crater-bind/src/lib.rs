//! What Crater's bindings for other languages have in common: the operations
//! with simple arguments, settings by name, and results that keep normals,
//! UVs, colours and materials. `crater-js` builds it for the web, on one CPU
//! thread, and `crater-py` for Python. The `gpu` feature adds the GPU. For
//! the web that is a second, separate file, which keeps the first one small.
//!
//! The names of settings and results are those of JavaScript. A binding turns
//! them into its own style.
// The settings of the engine are nested deeply.
#![recursion_limit = "512"]
/// Only for callers that listen, and never in the web.
macro_rules! note {
    ($report:expr $(, $input:expr)*) => {
        #[cfg(not(target_arch = "wasm32"))]
        if $crate::reports::on() {
            $crate::reports::note($report, vec![$($input),*]);
        }
    };
}
/// The same for a block of code.
macro_rules! listening {
    ($($work:tt)*) => {
        #[cfg(not(target_arch = "wasm32"))]
        if $crate::reports::on() {
            $($work)*
        }
    };
}

pub mod attributes;
#[cfg(not(target_arch = "wasm32"))]
pub mod calls;
#[cfg(not(target_arch = "wasm32"))]
pub mod finish;
#[cfg(feature = "gpu-core")]
pub mod gpu;
#[cfg(feature = "gpu-core")]
pub mod gpu_mesh;
#[cfg(feature = "gpu-core")]
pub mod gpu_ops;
pub mod host;
pub mod more;
pub mod ops;
#[cfg(not(target_arch = "wasm32"))]
pub mod placing;
#[cfg(not(target_arch = "wasm32"))]
pub mod reports;
pub mod settings;

use crate::host::*;
use crate::host::{file_limits, threads};
use attributes::{Origin, Placed, Shape, attach};
use crater::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoLimits, ObjPolygonPolicy,
    ObjTextureCoordinatePolicy, PartialAttributePolicy, PlyPolygonPolicy, StlVertexPolicy,
    export_mesh, import_mesh,
};
use crater::repair::{
    BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillOutcome, HoleFillPolicy,
    HoleMaterialPolicy, MeshRepairOptions, MeshRepairResult, RepairTriangleOrigin,
    SelfIntersectionPolicy, UnfillableHolePolicy, diagnose_mesh_repair, repair_mesh,
};
use crater::{
    Backend, BooleanOperand, BooleanOperation, BooleanRequest, BooleanResult, DegenerateFacePolicy,
    DuplicateFacePolicy, Engine, FillRule, Mat4, Mesh, MeshAttributes, MeshCleanupOptions,
    MeshInstance, MeshQuery, MeshSimplifyOptions, OrientationOptions, PlaneSplitOptions,
    PointLocation, PreparedPlaneSlicer, Ray, RefittableMeshQuery, SimplifyTarget, SliceError,
    SliceOptions, SlicePlane, SliceResult, SliceSegmentKind, SplitTriangleSource, Vec3, VertexWeld,
    cleanup_mesh, measure_mesh, orient_mesh, simplify_mesh, split_mesh_by_plane,
    plane_split_tolerance, split_mesh_by_plane_keeping_flat,
};

pub type Result<T> = std::result::Result<T, Error>;

fn err(error: impl std::fmt::Display) -> Error {
    Error::new(&error.to_string())
}

/// The caller passed something wrong.
fn bad(error: impl std::fmt::Display) -> Error {
    input_error(&error.to_string())
}

fn rows<T: Copy, const N: usize>(flat: &[T], name: &str) -> Result<Vec<[T; N]>> {
    let (rows, rest) = flat.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(bad(format!(
            "{name} needs {N} numbers per entry, but has {}",
            flat.len()
        )));
    }
    Ok(rows.to_vec())
}

/// A mesh with what was prepared for it.
#[wasm_bindgen]
pub struct MeshHandle {
    mesh: Mesh,
    shape: OnceCell<Shape>,
    query: OnceCell<MeshQuery>,
    /// The same, for a mesh whose vertices move.
    moving: Option<RefittableMeshQuery>,
}

impl MeshHandle {
    pub fn from_mesh(mesh: Mesh) -> Self {
        Self {
            mesh,
            shape: OnceCell::new(),
            query: OnceCell::new(),
            moving: None,
        }
    }

    /// `joined` is `mesh` with one vertex per position and the same triangles.
    fn from_result(mesh: Mesh, joined: Mesh) -> Self {
        Self {
            mesh,
            shape: OnceCell::from(Shape::joined(joined)),
            query: OnceCell::new(),
            moving: None,
        }
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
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

    /// Puts the channels of this mesh back onto both halves of its shape.
    fn split_parts(
        &self,
        split: crater::PlaneSplit,
        plane: SlicePlane,
        cap_material: u32,
    ) -> Result<SplitParts> {
        note!(&split, self.as_input()?);
        let shape = self.shape()?;
        let normal = Vec3::from(plane.normal().map(|v| v as f32));
        let part = |side: crater::SplitMeshSide, normal: Vec3| -> Result<Option<MeshHandle>> {
            let Some(mesh) = side.mesh else {
                listening!(reports::source(None));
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
                    normal,
                },
            })?;
            listening! {
                let from = |t: usize| match side.triangle_provenance[t] {
                    SplitTriangleSource::Source { triangle } => Some(triangle),
                    _ => None,
                };
                reports::on_shape(self, Mat4::IDENTITY, &full, from)?;
            }
            Ok(Some(MeshHandle::from_result(full, mesh)))
        };
        Ok(SplitParts {
            front: part(split.positive, -normal)?,
            back: part(split.negative, normal)?,
        })
    }

    /// The options for a split of this mesh. Vertices that rounding could have
    /// put onto the plane count as lying on it.
    pub(crate) fn split_options(&self, cap: bool, settings: &Value) -> Result<PlaneSplitOptions> {
        let mut options = split_options(cap, &settings::Settings(settings))?;
        if options.slice.tolerance == 0.0 {
            options.slice.tolerance = plane_split_tolerance(&self.shape()?.mesh);
        }
        Ok(options)
    }

    /// Cuts where the plain split could not make caps.
    fn split_again(
        &self,
        plane: SlicePlane,
        cap_material: u32,
        mut options: PlaneSplitOptions,
    ) -> Result<SplitParts> {
        let shape = &self.shape()?.mesh;
        for tolerance in [options.slice.tolerance, 0.0] {
            options.slice.tolerance = tolerance;
            if let Ok(split) = split_mesh_by_plane_keeping_flat(shape, plane, options) {
                return self.split_parts(split, plane, cap_material);
            }
        }
        self.split_by_solid(plane, cap_material)
    }

    /// Cuts with a box that fills the space in front of the plane. This is
    /// slower, but the exact Boolean closes both halves also where the plane
    /// touches the surface, runs along it or cuts off less than rounding keeps.
    fn split_by_solid(&self, plane: SlicePlane, cap_material: u32) -> Result<SplitParts> {
        let shape = self.shape()?;
        let bounds = shape.mesh.bounds();
        let normal = Vec3::from(plane.normal().map(|v| v as f32));
        let (side, up) = normal.any_orthonormal_pair();
        let center = (bounds.min + bounds.max) * 0.5;
        let distance = plane.signed_distance(center.to_array().map(f64::from));
        let on_plane = center - normal * distance as f32;
        let size = (bounds.max - bounds.min).length() * 2.0 + (center - on_plane).length();
        let corners = (0..8).map(|i| {
            let reach = |bit: i32| if i & bit == 0 { -size } else { size };
            let depth = if i & 4 == 0 { 0.0 } else { size };
            (on_plane + side * reach(1) + up * reach(2) + normal * depth).to_array()
        });
        // Counterclockwise from outside, because side × up is the normal.
        let faces = [
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 6, 7],
            [2, 7, 3],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ];
        let solid =
            MeshHandle::from_mesh(Mesh::new(corners.collect(), faces.to_vec()).map_err(err)?);
        let engine = BooleanEngine::new().engine;
        let identity = Mat4::IDENTITY.to_cols_array();
        let pair = Pair::new(self, &identity, &solid, &identity)?;
        let part = |operation, normal| -> Result<Option<MeshHandle>> {
            let request = BooleanRequest {
                operation,
                backend: Backend::Cpu,
                ..Default::default()
            };
            let (left, right) = pair.instances();
            let result = engine
                .boolean_instances(left, right, request)
                .map_err(err)?;
            note!(&result, self.as_input()?, Default::default());
            if result.mesh.triangle_count() == 0 {
                listening!(reports::source(None));
                return Ok(None);
            }
            let sources = result.triangle_provenance.as_deref().unwrap_or(&[]);
            let [own, _] = pair.placed(operation);
            let full = attach(&result.mesh, &[own], |t| match sources[t].operand {
                BooleanOperand::B => Origin::New {
                    material: cap_material,
                    normal,
                },
                _ => Origin::Source {
                    operand: 0,
                    triangle: sources[t].source_triangle,
                },
            })?;
            listening! {
                reports::note_result(&result.mesh, &full);
                let own = |t: usize| sources[t].operand != BooleanOperand::B;
                let from = |t| own(t).then(|| sources[t].source_triangle);
                reports::on_shape(self, Mat4::IDENTITY, &full, from)?;
            }
            Ok(Some(MeshHandle::from_result(full, result.mesh)))
        };
        Ok(SplitParts {
            front: part(BooleanOperation::Intersection, -normal)?,
            back: part(BooleanOperation::Difference, normal)?,
        })
    }

    /// The mesh without flat and double triangles, and how many those were.
    fn welded(&self, settings: &settings::Settings) -> Result<crater::MeshCleanupResult> {
        // Double triangles go with their certificate, unless they stay.
        let keep = settings.get("duplicates").is_some();
        let options = MeshCleanupOptions {
            weld: VertexWeld::Exact,
            degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
            duplicate_faces: if keep {
                DuplicateFacePolicy::Keep
            } else {
                DuplicateFacePolicy::SameWinding
            },
            ..Default::default()
        };
        let shape = self.shape()?;
        let Some(ids) = self.mesh.triangle_materials() else {
            return cleanup_mesh(&shape.mesh, options).map_err(err);
        };
        let ids = (0..shape.mesh.triangle_count() as u32).map(|t| ids[shape.source(t) as usize]);
        let (vertices, triangles) = (shape.mesh.vertices(), shape.mesh.triangles());
        let mesh = Mesh::new_with_attributes(
            vertices.to_vec(),
            triangles.to_vec(),
            Default::default(),
            Some(ids.collect()),
        );
        cleanup_mesh(&mesh.map_err(err)?, options).map_err(err)
    }

    /// The shape, when no UV, colour or material has to stay in its place.
    /// Normals do not hold anything back; they are looked up afterwards.
    fn plain_shape(&self) -> Result<Option<&Mesh>> {
        let channels = self.mesh.attributes();
        let plain = channels.tex_coords_0.is_none()
            && channels.colors_0.is_none()
            && self.mesh.triangle_materials().is_none();
        Ok(if plain {
            Some(&self.shape()?.mesh)
        } else {
            None
        })
    }

    /// `mesh`, made from this one, with the vertices that no triangle uses
    /// here at the end when `keepUnused` asks for them.
    fn with_unused(&self, mesh: Mesh, settings: &settings::Settings) -> Result<Mesh> {
        if settings.flag("keepUnused")? != Some(true) {
            return Ok(mesh);
        }
        let mut used = vec![false; self.mesh.vertex_count()];
        for &v in self.mesh.triangles().as_flattened() {
            used[v as usize] = true;
        }
        let unused: Vec<usize> = (0..used.len()).filter(|&v| !used[v]).collect();
        fn both<T: Clone>(
            own: &Option<Vec<T>>,
            from: &Option<Vec<T>>,
            unused: &[usize],
        ) -> Option<Vec<T>> {
            let (mut all, from) = (own.clone()?, from.as_ref()?);
            all.extend(unused.iter().map(|&v| from[v].clone()));
            Some(all)
        }
        let (own, from) = (mesh.attributes(), self.mesh.attributes());
        let mut positions = mesh.vertices().to_vec();
        positions.extend(unused.iter().map(|&v| self.mesh.vertices()[v]));
        let attributes = MeshAttributes {
            normals: both(&own.normals, &from.normals, &unused),
            tangents: both(&own.tangents, &from.tangents, &unused),
            tex_coords_0: both(&own.tex_coords_0, &from.tex_coords_0, &unused),
            colors_0: both(&own.colors_0, &from.colors_0, &unused),
        };
        let materials = mesh.triangle_materials().map(<[u32]>::to_vec);
        Mesh::new_with_attributes(positions, mesh.triangles().to_vec(), attributes, materials)
            .map_err(err)
    }

    /// Edges where the UV, colour or material changes stay where they are.
    fn simplify_channels(&self, options: MeshSimplifyOptions) -> Result<Mesh> {
        let (joined, _to) = join_identical_mapped(&self.mesh)?;
        let simplified = simplify_mesh(&joined, options).map_err(err)?;
        listening! {
            let input = reports::Input::joined(&_to, joined.vertex_count());
            self.tell_simplified(&simplified, input);
        }
        Ok(simplified.mesh)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn tell_simplified(&self, made: &crater::MeshSimplifyResult, input: reports::Input) {
        let triangles = made.report.output_triangle_sources.iter();
        let triangles = triangles.map(|&t| input.own_triangle(t) as i32);
        reports::source(Some(reports::Source::of_triangles(triangles.collect())));
        reports::note(&made.report, vec![input]);
    }
}

fn split_options(cap: bool, settings: &settings::Settings) -> Result<PlaneSplitOptions> {
    Ok(PlaneSplitOptions {
        cap,
        slice: settings.on_plane()?,
        ..Default::default()
    })
}

fn simplify_target(target: f64, is_count: bool) -> SimplifyTarget {
    if is_count {
        SimplifyTarget::TriangleCount(target as usize)
    } else {
        SimplifyTarget::TriangleRatio(target as f32)
    }
}

/// Rims that are closer than `stitch` are joined, or only equal ones.
fn repair_options(
    fill: bool,
    stitch: Option<f32>,
    settings: &settings::Settings,
) -> Result<MeshRepairOptions> {
    let materials = [
        ("common", HoleMaterialPolicy::MajorityBoundary),
        ("lowest", HoleMaterialPolicy::LowestBoundary),
        ("same", HoleMaterialPolicy::RejectMixed),
    ];
    let duplicates = [
        ("remove", DuplicateFacetPolicy::RemoveCertified),
        ("keep", DuplicateFacetPolicy::Preserve),
        ("stop", DuplicateFacetPolicy::Reject),
    ];
    Ok(MeshRepairOptions {
        boundary_stitch: match stitch {
            Some(max_distance) => BoundaryStitchPolicy::WithinDistance { max_distance },
            None if settings.flag("join")? == Some(false) => BoundaryStitchPolicy::Disabled,
            None => BoundaryStitchPolicy::ExactCoincidentLoops,
        },
        hole_fill: if fill {
            HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: settings.number("maxHoleEdges")?.unwrap_or(256.0) as usize,
                material: settings
                    .choice("holeMaterial", &materials)?
                    .unwrap_or(HoleMaterialPolicy::MajorityBoundary),
                unfillable: if settings.flag("strict")? == Some(true) {
                    UnfillableHolePolicy::Reject
                } else {
                    UnfillableHolePolicy::Preserve
                },
            }
        } else {
            HoleFillPolicy::Disabled
        },
        duplicate_facets: settings
            .choice("duplicates", &duplicates)?
            .unwrap_or(DuplicateFacetPolicy::RemoveCertified),
        limits: settings.limits()?,
        ..Default::default()
    })
}

/// Turns the faces outwards. `welded` is what happened before.
fn finish_repair(
    source: &MeshHandle,
    repaired: MeshRepairResult,
    welded: &crater::MeshCleanupReport,
) -> Result<RepairedMesh> {
    let shape = source.shape()?;
    let removed = source.mesh.triangle_count() - welded.output_triangle_sources.len();
    let triangle_sources = repaired.report.triangle_provenance.iter();
    let triangle_sources = triangle_sources.map(|face| match face.origin {
        RepairTriangleOrigin::Source { source_triangle } => {
            let joined = welded.output_triangle_sources[source_triangle as usize];
            shape.source(joined) as i32
        }
        RepairTriangleOrigin::HoleFill { .. } => -1,
    });
    let triangle_sources: Vec<_> = triangle_sources.collect();
    let outputs = &repaired.report.source_vertex_outputs;
    let vertex_outputs = source.joined_vertices()?.into_iter().map(|joined| {
        let clean = *welded.source_vertex_to_output.get(joined as usize)?;
        outputs[clean? as usize].first().map(|&v| v as i32)
    });
    let vertex_outputs: Vec<_> = vertex_outputs.map(|v| v.unwrap_or(-1)).collect();
    let filled = |fill: &&crater::repair::HoleFillRecord| {
        matches!(fill.outcome, HoleFillOutcome::Filled { .. })
    };
    let holes_filled = repaired.report.hole_fills.iter().filter(filled).count();
    let duplicates = repaired.report.removed_duplicate_facets.len();
    listening! {
        let input = source.as_input()?;
        let kept = welded.output_vertex_sources.iter();
        let kept = kept.map(|all| all.first().copied());
        let clean = input.after(&welded.output_triangle_sources, kept);
        reports::note(welded, vec![input]);
        reports::note(&repaired.report, vec![clean]);
    }
    // A surface without a consistent side (a Möbius strip, an edge with
    // three faces) keeps the faces as they are.
    let (mesh, flipped) = match orient_mesh(&repaired.mesh, OrientationOptions::default()) {
        Ok(oriented) => {
            let faces = oriented.report.provenance.iter();
            let flipped = faces.filter(|face| face.flipped).count();
            listening! {
                let vertices = reports::inverse(&vertex_outputs, oriented.mesh.vertex_count());
                let numbers = |list: &[i32]| list.iter().map(|&i| i as u32).collect();
                let input = reports::Input::of(numbers(&triangle_sources), numbers(&vertices));
                reports::note(&oriented.report, vec![input]);
            }
            (oriented.mesh, flipped)
        }
        Err(_) => (repaired.mesh, 0),
    };
    Ok(RepairedMesh {
        triangle_sources,
        vertex_outputs,
        mesh: Some(MeshHandle::from_mesh(mesh)),
        holes_filled: holes_filled as u32,
        triangles_removed: (removed + duplicates) as u32,
        triangles_flipped: flipped as u32,
    })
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
        note!(&measured, self.as_input()?);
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
    pub fn repair(
        &self,
        fill: bool,
        stitch: Option<f32>,
        settings: &Value,
    ) -> Result<RepairedMesh> {
        let settings = settings::Settings(settings);
        let welded = self.welded(&settings)?;
        let options = repair_options(fill, stitch, &settings)?;
        let repaired = repair_mesh(&welded.mesh, options).map_err(err)?;
        finish_repair(self, repaired, &welded.report)
    }

    /// An error when the mesh has one of these defects. Every operation runs
    /// it first for the names in `reject`.
    pub fn refuse(&self, defects: Vec<String>, angle: f64) -> Result<()> {
        let shape = self.shape()?;
        let topology = shape.mesh.topology_report();
        let faults = OnceCell::new();
        let faults = || -> Result<&crater::repair::MeshRepairDiagnostics> {
            if faults.get().is_none() {
                let (check, limits) = (SelfIntersectionPolicy::Disabled, Default::default());
                let found = diagnose_mesh_repair(&shape.mesh, check, limits).map_err(err)?;
                let _ = faults.set(found);
            }
            Ok(faults.get().expect("just made"))
        };
        for defect in &defects {
            let (count, what) = match defect.as_str() {
                "open" => (topology.boundary_edges, "open edges"),
                "branching" => (
                    topology.non_manifold_edges,
                    "edges with more than two triangles",
                ),
                "conflicting" => (
                    topology.orientation_conflicts,
                    "edges whose triangles disagree about the outside",
                ),
                "flat" => {
                    // Joining equal vertices already took some of them away.
                    let gone = self.mesh.triangle_count() - shape.mesh.triangle_count();
                    let flat = gone + faults()?.exact_degenerate_triangles;
                    (flat, "triangles without area")
                }
                "duplicate" => (faults()?.duplicate_facets.len(), "double triangles"),
                "pinched" => (
                    faults()?.disconnected_vertex_fans,
                    "vertices where the surface only touches itself",
                ),
                "unused" => {
                    let mut unused = vec![true; self.mesh.vertex_count()];
                    for &v in self.mesh.triangles().as_flattened() {
                        unused[v as usize] = false;
                    }
                    let count = unused.into_iter().filter(|&unused| unused).count();
                    (count, "vertices without a triangle")
                }
                "separate" => {
                    let edges = crater::ComponentConnectivity::Edge;
                    let parts = crater::MeshComponents::analyze(&shape.mesh, edges);
                    (parts.component_count().saturating_sub(1), "loose parts")
                }
                "crossing" => {
                    let near = crater::SelfCollisionFilter::ExcludeSharedVertex;
                    let pairs = self.crossing_pairs(Default::default(), near)?;
                    (pairs.len(), "pairs of triangles that cut each other")
                }
                "creases" => {
                    let angle = angle.to_radians();
                    let edges = crater::features::extract_crease_edges(&shape.mesh, angle);
                    (edges.map_err(err)?.len(), "sharp edges")
                }
                "materials" => (self.material_seams()?, "lines where the material changes"),
                _ => {
                    return Err(bad(
                        "reject takes open, branching, conflicting, flat, duplicate, pinched, \
                         unused, separate, crossing, creases and materials",
                    ));
                }
            };
            if count > 0 {
                return Err(err(format!("the mesh was rejected: it has {count} {what}")));
            }
        }
        Ok(())
    }

    /// `target` is a share of the triangles up to 1, or a number of them.
    pub fn simplify(&self, target: f64, is_count: bool, settings: &Value) -> Result<MeshHandle> {
        let target = simplify_target(target, is_count);
        let settings = settings::Settings(settings);
        let plain = settings.is_empty();
        let options = settings.simplify(target)?;
        let made = match self.plain_shape()? {
            Some(shape) if plain => Some(shape.simplified_surface(target).map_err(err)?),
            Some(shape) => Some(simplify_mesh(shape, options).map_err(err)?),
            None => None,
        };
        let made = match made {
            Some(made) => {
                listening!(self.tell_simplified(&made, self.as_input()?));
                made.mesh
            }
            None => self.simplify_channels(options)?,
        };
        let mesh = made.clone();
        let mesh = match &self.mesh.attributes().normals {
            Some(normals) => {
                let nearest: Vec<_> = self
                    .query()
                    .closest_points(&normal_lookups(&mesh))
                    .iter()
                    .map(|hit| (hit.triangle, hit.barycentric))
                    .collect();
                with_nearest_normals(&mesh, &self.mesh, normals, &nearest)?
            }
            None => mesh,
        };
        let mesh = self.with_unused(mesh, &settings)?;
        listening!(reports::note_result(&made, &mesh));
        Ok(Self::from_mesh(mesh))
    }

    /// The part in front of the plane and the part behind it.
    pub fn split(
        &self,
        point: &[f64],
        normal: &[f64],
        cap: bool,
        cap_material: u32,
        settings: &Value,
    ) -> Result<SplitParts> {
        let options = self.split_options(cap, settings)?;
        let shape = &self.shape()?.mesh;
        let plane = plane(point, normal)?;
        match split_mesh_by_plane(shape, plane, options) {
            Err(SliceError::CannotCap { .. }) => self.split_again(plane, cap_material, options),
            split => self.split_parts(split.map_err(err)?, plane, cap_material),
        }
    }

    /// Contours of the planes through `points` (three numbers each) with one
    /// normal.
    pub fn slice(&self, points: &[f64], normal: &[f64], settings: &Value) -> Result<Contours> {
        let options = settings::Settings(settings).slicing()?;
        let mut slicer = PreparedPlaneSlicer::new(&self.shape()?.mesh);
        let mut contours = Contours::default();
        for point in points.chunks_exact(3) {
            let slice = slicer.slice(plane(point, normal)?, options).map_err(err)?;
            note!(&slice, self.as_input()?);
            contours.add(&slice, self.shape()?);
        }
        Ok(contours)
    }

    /// The file's bytes. `format` is `stl`, `stl-ascii`, `obj`, `ply`,
    /// `ply-ascii`, `ply-big-endian` or `crater`.
    pub fn write(&self, format: &str) -> Result<Uint8Array> {
        let format = match format {
            "stl" => MeshFileFormat::StlBinary,
            "stl-ascii" => MeshFileFormat::StlAscii,
            "obj" => MeshFileFormat::Obj,
            "ply" => MeshFileFormat::PlyBinaryLittleEndian,
            "ply-ascii" => MeshFileFormat::PlyAscii,
            "ply-big-endian" => MeshFileFormat::PlyBinaryBigEndian,
            "crater" => MeshFileFormat::CraterBinary,
            _ => {
                return Err(bad(
                    "the format must be stl, stl-ascii, obj, ply, ply-ascii, ply-big-endian or crater",
                ));
            }
        };
        let file = export_mesh(
            &self.mesh,
            format,
            MeshExportOptions {
                limits: file_limits(),
            },
        )
        .map_err(err)?;
        note!(&file.report, Default::default());
        Ok(file.bytes.as_slice().into())
    }

    /// Reads STL, OBJ or PLY; the format comes from the content.
    pub fn read(bytes: &[u8], settings: &Value) -> Result<MeshHandle> {
        let settings = settings::Settings(settings);
        let mut limits = file_limits();
        settings.grow(&mut limits)?;
        let polygons = [
            (
                "cut",
                (ObjPolygonPolicy::EarClip, PlyPolygonPolicy::EarClip),
            ),
            ("fan", (ObjPolygonPolicy::Fan, PlyPolygonPolicy::Fan)),
            ("stop", (ObjPolygonPolicy::Reject, PlyPolygonPolicy::Reject)),
        ];
        let (obj_polygons, ply_polygons) = settings
            .choice("polygons", &polygons)?
            .unwrap_or((ObjPolygonPolicy::EarClip, PlyPolygonPolicy::EarClip));
        let strict = settings.flag("strict")? == Some(true);
        let options = MeshImportOptions {
            limits,
            obj_polygons,
            ply_polygons,
            partial_attributes: if strict {
                PartialAttributePolicy::Reject
            } else {
                PartialAttributePolicy::DropIncomplete
            },
            obj_texture_coordinates: if strict {
                ObjTextureCoordinatePolicy::RejectThirdComponent
            } else {
                ObjTextureCoordinatePolicy::DropThirdComponent
            },
            stl_vertices: if settings.flag("weld")? == Some(true) {
                StlVertexPolicy::WeldExact
            } else {
                StlVertexPolicy::TriangleSoup
            },
            reject_trailing_data: settings.flag("ignoreTrailing")? != Some(true),
        };
        let file = import_mesh(bytes, None, options).map_err(err)?;
        note!(&file.report);
        Ok(Self::from_mesh(file.mesh))
    }

    /// Six numbers per ray (start, direction) in; eight per ray out: distance
    /// (-1 without a hit), triangle, point, normal.
    pub fn raycast(&self, rays: &[f32], max_distance: f32) -> Result<Float32Array> {
        let mut out = Vec::with_capacity(rays.len() / 6 * 8);
        #[cfg(not(target_arch = "wasm32"))]
        let mut hits = Vec::new();
        for ray in rays_of(rays)? {
            let hit = match &self.moving {
                Some(moving) => moving.snapshot().raycast_max(ray, max_distance),
                None => self.query().raycast_max(ray, max_distance),
            };
            listening!(hits.push(hit));
            match hit {
                Some(hit) => {
                    out.extend([hit.distance, f32::from_bits(hit.triangle)]);
                    out.extend(hit.position.to_array());
                    out.extend(hit.geometric_normal.to_array());
                }
                None => out.extend([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            }
        }
        note!(&hits, Default::default());
        Ok(out.as_slice().into())
    }

    /// Three numbers per point in; five per point out: distance, triangle,
    /// nearest point.
    pub fn closest(&self, points: &[f32]) -> Result<Float32Array> {
        let points = points_of(points)?;
        let mut out = Vec::with_capacity(points.len() * 5);
        let nearest = match &self.moving {
            Some(moving) => moving.snapshot().closest_points(&points),
            None => self.query().closest_points(&points),
        };
        note!(&nearest, Default::default());
        for hit in nearest {
            out.extend([hit.distance(), f32::from_bits(hit.triangle)]);
            out.extend(hit.position.to_array());
        }
        Ok(out.as_slice().into())
    }

    /// 1 for every point inside the closed mesh, and 2 for those that count as
    /// on its surface.
    pub fn contains(&self, points: &[f32], settings: &Value) -> Result<Uint8Array> {
        let settings = settings::Settings(settings);
        let (fill, on_surface) = (settings.fill()?, settings.on_surface()?);
        let query = MeshQuery::new(&self.shape()?.mesh);
        let inside: Vec<u8> = rows::<_, 3>(points, "points")?
            .into_iter()
            .map(|p| match on_surface {
                None => u8::from(query.contains(Vec3::from(p), fill)),
                Some(within) => match query.classify(Vec3::from(p), fill, within) {
                    PointLocation::Outside => 0,
                    PointLocation::Inside => 1,
                    PointLocation::OnSurface => 2,
                },
            })
            .collect();
        Ok(inside.as_slice().into())
    }
}

fn rays_of(rays: &[f32]) -> Result<Vec<Ray>> {
    rows::<_, 6>(rays, "rays")?
        .into_iter()
        .map(|[x, y, z, dx, dy, dz]| {
            Ray::new(Vec3::new(x, y, z), Vec3::new(dx, dy, dz)).map_err(err)
        })
        .collect()
}

fn points_of(points: &[f32]) -> Result<Vec<Vec3>> {
    let points: Vec<_> = rows::<_, 3>(points, "points")?
        .into_iter()
        .map(Vec3::from)
        .collect();
    if points.iter().any(|point| !point.is_finite()) {
        return Err(bad("a point contains a value that is not a finite number"));
    }
    Ok(points)
}

/// Joins vertices whose position, UV and colour are the same, and drops the
/// normals and tangents.
/// Also returns the new number of every vertex.
fn join_identical_mapped(mesh: &Mesh) -> Result<(Mesh, Vec<u32>)> {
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
    .map(|joined| (joined, to))
    .map_err(err)
}

/// Where to look up the normal of every corner: a little inside the triangle,
/// so that both sides of a sharp edge keep their own normal.
fn normal_lookups(mesh: &Mesh) -> Vec<Vec3> {
    let mut points = Vec::with_capacity(mesh.triangle_count() * 3);
    for triangle in mesh.triangles() {
        let corners = triangle.map(|v| Vec3::from(mesh.vertices()[v as usize]));
        let center = (corners[0] + corners[1] + corners[2]) / 3.0;
        points.extend(corners.map(|corner| corner.lerp(center, 1e-2)));
    }
    points
}

fn flat_normal(mesh: &Mesh, triangle: usize) -> Vec3 {
    let [a, b, c] = mesh.triangles()[triangle].map(|v| Vec3::from(mesh.vertices()[v as usize]));
    (b - a).cross(c - a).normalize_or_zero()
}

/// Every corner takes the normal of the nearest point of the original surface.
/// `nearest` has the triangle and the weights of its corners for each of
/// [`normal_lookups`].
fn with_nearest_normals(
    mesh: &Mesh,
    original: &Mesh,
    normals: &[[f32; 3]],
    nearest: &[(u32, Vec3)],
) -> Result<Mesh> {
    let source = mesh.attributes();
    let corners: Vec<usize> = mesh
        .triangles()
        .as_flattened()
        .iter()
        .map(|&v| v as usize)
        .collect();
    let looked_up = nearest.iter().enumerate().map(|(corner, &(id, weights))| {
        let flat = flat_normal(mesh, corner / 3);
        let triangle = original.triangles()[id as usize];
        let sum: Vec3 = (0..3)
            .map(|i| Vec3::from(normals[triangle[i] as usize]) * weights[i])
            .sum();
        let normal = sum
            .try_normalize()
            .unwrap_or_else(|| flat_normal(original, id as usize));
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

fn vector(values: &[f64]) -> Result<[f64; 3]> {
    values
        .try_into()
        .map_err(|_| bad("a point or direction has three numbers"))
}

fn plane(point: &[f64], normal: &[f64]) -> Result<SlicePlane> {
    SlicePlane::from_point_normal(vector(point)?, vector(normal)?).map_err(err)
}

#[wasm_bindgen]
pub struct RepairedMesh {
    mesh: Option<MeshHandle>,
    triangle_sources: Vec<i32>,
    vertex_outputs: Vec<i32>,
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
    /// The old triangle of every new one, -1 in a filled hole.
    pub fn triangle_sources(&self) -> Int32Array {
        self.triangle_sources.as_slice().into()
    }
    /// The new vertex of every old one, -1 when it is gone.
    pub fn vertex_outputs(&self) -> Int32Array {
        self.vertex_outputs.as_slice().into()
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
    /// For every piece of a line what it is, and its triangle, or two
    /// triangles where two surfaces meet. Empty for lines along edges.
    kinds: Vec<u8>,
    triangles: Vec<u32>,
}

impl Contours {
    #[cfg(feature = "gpu-core")]
    fn push_line(&mut self, points: impl Iterator<Item = [f32; 3]>, closed: bool) {
        let before = self.points.len();
        self.points.extend(points.flat_map(|p| p.map(f64::from)));
        self.sizes.push(((self.points.len() - before) / 3) as u32);
        self.closed.push(closed.into());
    }

    #[cfg(feature = "gpu-core")]
    fn end_layer(&mut self, lines: u32) {
        self.layers.push(lines);
    }

    fn add(&mut self, slice: &SliceResult, shape: &Shape) {
        for line in &slice.polylines {
            // A closed line repeats its first point; `closed` says it already.
            let keep = line.points.len() - usize::from(line.closed);
            let points = line.points[..keep].iter();
            self.points
                .extend(points.flat_map(|&p| slice.points[p as usize].position));
            self.sizes.push(keep as u32);
            self.closed.push(line.closed.into());
            for &segment in &line.segments {
                let segment = &slice.segments[segment as usize];
                self.kinds.push(match segment.kind {
                    SliceSegmentKind::Crossing => 0,
                    SliceSegmentKind::OnContourBoundary => 1,
                    SliceSegmentKind::CoplanarInterior => 2,
                    SliceSegmentKind::OnContourNonManifold => 3,
                });
                let from = segment.source_triangles.first();
                self.triangles
                    .push(from.map_or(u32::MAX, |&t| shape.source(t)));
            }
        }
        self.layers.push(slice.polylines.len() as u32);
    }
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
    pub fn kinds(&self) -> Uint8Array {
        self.kinds.as_slice().into()
    }
    pub fn triangles(&self) -> Uint32Array {
        self.triangles.as_slice().into()
    }
}

/// An error when a mesh that has to be closed is not.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_closed(mesh: &MeshHandle, name: &str) -> Result<()> {
    check_closed_or(mesh, name, "allowOpen")
}

/// `instead` is the setting that works for open meshes, too.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_closed_or(mesh: &MeshHandle, name: &str, instead: &str) -> Result<()> {
    match mesh.faults()? {
        0 => Ok(()),
        faults => Err(Error::of(
            ErrorKind::OpenMesh,
            &format!(
                "{name} is not closed: {faults} of its edges do not join exactly two \
                 triangles. Repair it first, or pass {instead}."
            ),
        )),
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
                .cpu_threads(threads())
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
        sheets: &[u8],
    ) -> Result<BooleanOutput> {
        let request = BooleanRequest {
            operation: operation_named(operation)?,
            backend: Backend::Cpu,
            fill_rule_a: sheet_at(sheets, 0),
            fill_rule_b: sheet_at(sheets, 1),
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

    /// An approximate Boolean: both meshes become distances on a grid, and
    /// the result gets a new surface without UVs or materials.
    pub fn field(
        &self,
        operation: &str,
        a: &MeshHandle,
        matrix_a: &[f32],
        b: &MeshHandle,
        matrix_b: &[f32],
        resolution: u32,
        sheets: &[u8],
    ) -> Result<Value> {
        let request = field_request(operation, resolution, sheets, Backend::Cpu)?;
        let pair = Pair::new(a, matrix_a, b, matrix_b)?;
        let (left, right) = pair.instances();
        let result = self.engine.boolean_instances(left, right, request);
        let result = result.map_err(err)?;
        note!(&result, a.as_input()?, b.as_input()?);
        Ok(ops::mesh_data(&result.mesh))
    }

    pub fn clear(&self) {
        self.engine.clear_cache();
    }
}

/// 1 says that a mesh is an open sheet whose back is the inside.
fn sheet_at(sheets: &[u8], at: usize) -> FillRule {
    match sheets.get(at) {
        Some(1) => FillRule::OrientedSheet,
        _ => FillRule::EvenOdd,
    }
}

fn field_request(
    operation: &str,
    resolution: u32,
    sheets: &[u8],
    backend: Backend,
) -> Result<BooleanRequest> {
    if !(8..=512).contains(&resolution) {
        return Err(bad("resolution must be from 8 to 512"));
    }
    Ok(BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: operation_named(operation)?,
        fill_rule_a: sheet_at(sheets, 0),
        fill_rule_b: sheet_at(sheets, 1),
        backend,
        resolution,
    })
}

fn operation_named(name: &str) -> Result<BooleanOperation> {
    match name {
        "union" => Ok(BooleanOperation::Union),
        "subtract" => Ok(BooleanOperation::Difference),
        "intersect" => Ok(BooleanOperation::Intersection),
        _ => Err(bad("the operation must be union, subtract or intersect")),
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
        listening! {
            let [a, b] = self.meshes;
            reports::note(&result, vec![a.as_input()?, b.as_input()?]);
            reports::note_result(&result.mesh, &mesh);
            let operand = |t: usize| usize::from(sources[t].operand == BooleanOperand::B);
            let own = |t| self.shapes[operand(t)].source(sources[t].source_triangle) as i32;
            // Where the vertices come from is known after the last step.
            reports::source(Some(reports::Source {
                triangles: (0..sources.len()).map(own).collect(),
                triangle_inputs: (0..sources.len()).map(|t| operand(t) as u32).collect(),
                vertices: None,
            }));
        }
        Ok(BooleanOutput {
            mesh: Some(MeshHandle::from_result(mesh, result.mesh)),
            origins,
        })
    }
}

fn matrix(values: &[f32]) -> Result<Mat4> {
    let values: &[f32; 16] = values
        .try_into()
        .map_err(|_| bad("a matrix has 16 numbers"))?;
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
