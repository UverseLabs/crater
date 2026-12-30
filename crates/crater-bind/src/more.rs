//! Operations that work on several meshes at once, on lines along edges, on
//! pairs of points, and numbers that describe a mesh.
use crater::arrangement::ArrangedMesh;
use crater::curvature::analyze_principal_curvature_directions;
use crater::features::{FeatureSelection, MeshFeatureOptions, MeshFeatures, extract_mesh_features};
use crater::geometry64::{
    FrameSelection64, Geometry64Limits, MeshConditioningOptions64, MeshFrame64,
    NonPlanarFacePolicy, PolygonSoup64, PolygonTriangulation3d, PolygonTriangulation3dOptions,
    PositionLossPolicy64,
};
use crater::nary_intersection::{
    NaryIntersectionOptions, NaryIntersectionSource, NaryTriangle,
    trace_nary_mesh_intersection_rounded,
};
use crater::point_statistics;
use crater::registration::{
    DirectionalChamferReport, PointCloudDistanceStatus, RigidFitOptions, SoftKnnIcpOptions,
    TrimmedChamferOptions, align_point_clouds_obb_coarse, fit_rigid_correspondences,
    register_points_soft_knn, trimmed_point_cloud_chamfer,
};
use crater::repair::{
    RepairResourceLimits, SelfContactKind, SelfIntersectionPolicy, diagnose_mesh_repair,
};
use crater::segmentation::{
    FaceSegmentationSignals, SegmentationSeed, UnseededFacePolicy, segment_mesh_from_seeds,
};
use crater::similarity_registration::fit_similarity_correspondences;
use crater::triangulation::{
    DelaunayDuplicatePolicy, DelaunayPointSetOptions, triangulate_delaunay_points_with_options,
};
use crater::{
    ArrangedBooleanChainOptions, BooleanStage, EulerValidity, MeshAdjacency,
    MeshConcatenationOptions,
};

use super::*;
use crate::ops::{NONE, f32s, f64s, list, mesh_data, mesh_reply, pose_reply, u32s};
#[cfg(not(target_arch = "wasm32"))]
use crate::reports::{self, Source};
use crate::settings::Settings;

impl MeshHandle {
    /// The triangles of the joined shape that the caller's numbers mean.
    pub(crate) fn joined_triangles(&self, triangles: &[u32]) -> Result<Vec<u32>> {
        let shape = self.shape()?;
        let mut to = vec![NONE; self.mesh.triangle_count()];
        for t in 0..shape.mesh.triangle_count() as u32 {
            to[shape.source(t) as usize] = t;
        }
        triangles
            .iter()
            .map(|&t| match to.get(t as usize) {
                Some(&id) if id != NONE => Ok(id),
                Some(_) => Err(err(format!("triangle {t} has no area"))),
                None => Err(err(format!("there is no triangle {t}"))),
            })
            .collect()
    }

    /// The seeds of [`Self::segment_from`], checked.
    pub(crate) fn seeds(&self, triangles: &[u32], labels: &[u32]) -> Result<Vec<SegmentationSeed>> {
        if triangles.len() != labels.len() {
            return Err(err("there must be one label per start triangle"));
        }
        if labels.iter().any(|&label| label > i32::MAX as u32) {
            return Err(err("a label is too large"));
        }
        Ok(self
            .joined_triangles(triangles)?
            .into_iter()
            .zip(labels)
            .map(|(source_triangle, &label)| SegmentationSeed {
                source_triangle,
                label,
            })
            .collect())
    }

    /// One label per triangle of the mesh. Regions without a seed get the
    /// numbers after the largest label.
    pub(crate) fn seeded_labels(
        &self,
        faces: impl Iterator<Item = (Option<u32>, Option<u32>)>,
        largest: u32,
    ) -> Result<Value> {
        let mut others = std::collections::BTreeMap::new();
        let mut count = largest + 1;
        let labels: Vec<u32> = faces
            .map(|(label, region)| match (label, region) {
                (Some(label), _) => label,
                (None, Some(region)) => *others.entry(region).or_insert_with(|| {
                    count += 1;
                    count - 1
                }),
                _ => NONE,
            })
            .collect();
        self.labels(&labels, count as usize)
    }

    /// The number of lines along which the material changes.
    pub(crate) fn material_seams(&self) -> Result<usize> {
        if self.mesh.triangle_materials().is_none() {
            return Ok(0);
        }
        Ok(self.features("materials", 180.0)?.1.polylines.len())
    }

    /// The mesh with everything but the lines of `kind` left out.
    fn features(&self, kind: &str, angle: f64) -> Result<(Mesh, MeshFeatures)> {
        let nothing = FeatureSelection {
            boundary: false,
            manifold_smooth: false,
            crease: false,
            orientation_conflict: false,
            non_manifold: false,
            duplicate_involvement: false,
            degenerate_involvement: false,
            material_seam: false,
            normal_seam: false,
            uv_seam: false,
        };
        // Seams of UVs and normals only exist while the vertices are apart.
        let shape = &self.shape()?.mesh;
        let (mesh, selection) = match kind {
            "sharp" => (
                shape.clone(),
                FeatureSelection {
                    boundary: true,
                    crease: true,
                    non_manifold: true,
                    orientation_conflict: true,
                    ..nothing
                },
            ),
            "materials" => {
                let channels = self.channels()?;
                let mesh = Mesh::new_with_attributes(
                    shape.vertices().to_vec(),
                    shape.triangles().to_vec(),
                    MeshAttributes::default(),
                    channels.triangle_materials().map(<[u32]>::to_vec),
                );
                let selection = FeatureSelection {
                    material_seam: true,
                    ..nothing
                };
                (mesh.map_err(err)?, selection)
            }
            "uvs" => {
                let selection = FeatureSelection {
                    uv_seam: true,
                    ..nothing
                };
                (self.channels()?, selection)
            }
            "normals" => {
                let selection = FeatureSelection {
                    normal_seam: true,
                    ..nothing
                };
                (self.channels()?, selection)
            }
            _ => return Err(err("kind must be sharp, materials, uvs or normals")),
        };
        let missing = match kind {
            "materials" => mesh.triangle_materials().is_none(),
            "uvs" => mesh.attributes().tex_coords_0.is_none(),
            "normals" => mesh.attributes().normals.is_none(),
            _ => false,
        };
        if missing {
            return Err(err(format!("the mesh has no {kind}")));
        }
        let options = MeshFeatureOptions {
            crease_angle_radians: angle.to_radians(),
            // The other seams would divide the patches.
            detect_material_seams: kind == "materials",
            detect_normal_seams: kind == "normals",
            detect_uv_seams: kind == "uvs",
            selection,
            ..Default::default()
        };
        let found = extract_mesh_features(&mesh, options).map_err(err)?;
        listening! {
            let input = if matches!(kind, "sharp" | "materials") {
                self.as_input()?
            } else {
                self.channel_input()?
            };
            reports::note(&found, vec![input]);
        }
        Ok((mesh, found))
    }

    /// An arranged surface with the channels of its source.
    fn imprinted(&self, arranged: &ArrangedMesh, matrix: Mat4) -> Result<Value> {
        let placed = Placed {
            source: &self.mesh,
            shape: self.shape()?,
            matrix,
            flipped: false,
        };
        let sources = &arranged.triangle_provenance;
        let mesh = attach(&arranged.mesh, &[placed], |t| Origin::Source {
            operand: 0,
            triangle: sources[t].source_triangle,
        })?;
        listening! {
            let from = |t: usize| Some(sources[t].source_triangle);
            reports::on_shape(self, matrix, &mesh, from)?;
        }
        let shape = self.shape()?;
        let from: Vec<_> = sources
            .iter()
            .map(|s| shape.source(s.source_triangle))
            .collect();
        let lines: Vec<f64> = arranged
            .intersection_edges
            .iter()
            .flat_map(|edge| edge.vertices)
            .flat_map(|v| arranged.mesh.vertices()[v as usize].map(f64::from))
            .collect();
        Ok(mesh_reply(&mesh)
            .set("sources", u32s(&from))
            .set("edges", f64s(&lines))
            .done())
    }
}

fn line(points: &[f64], closed: bool) -> Reply {
    Reply::new()
        .set("points", f64s(points))
        .set("closed", closed)
}

#[wasm_bindgen]
impl MeshHandle {
    /// Numbers that `inspect` leaves out.
    /// `crossings` also looks for places where the surface cuts itself.
    pub fn measure(&self, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let check = if settings.flag("crossings")? == Some(true) {
            SelfIntersectionPolicy::Diagnose
        } else {
            SelfIntersectionPolicy::Disabled
        };
        let shape = &self.shape()?.mesh;
        let measured = measure_mesh(shape);
        let adjacency = MeshAdjacency::build(shape).map_err(err)?;
        let euler = adjacency.euler_characteristic();
        note!(&measured, self.as_input()?);
        note!(&euler, self.as_input()?);
        let limits = settings.limits::<RepairResourceLimits>()?;
        let faults = diagnose_mesh_repair(shape, check, limits).map_err(err)?;
        note!(&faults, self.as_input()?);
        let whole = self.shape()?;
        let contacts = &faults.self_intersections.contacts;
        let crossings: Vec<_> = contacts
            .iter()
            .flat_map(|c| [whole.source(c.triangle_a), whole.source(c.triangle_b)])
            .collect();
        let kinds: Vec<u8> = contacts
            .iter()
            .map(|c| match c.kind {
                SelfContactKind::ProperCrossing => 0,
                SelfContactKind::CoplanarAreaOverlap => 1,
                SelfContactKind::BoundaryOnlyContact => 2,
            })
            .collect();
        let checked = check != SelfIntersectionPolicy::Disabled;
        let doubles: Vec<_> = faults
            .duplicate_facets
            .iter()
            .flat_map(|d| [d.kept_triangle, d.duplicate_triangle])
            .map(|t| self.shape().map(|shape| shape.source(t)))
            .collect::<Result<_>>()?;
        let parts = crater::MeshComponents::analyze(shape, crater::ComponentConnectivity::Edge)
            .component_count();
        let holes = match euler.validity {
            EulerValidity::ManifoldWithBoundary { boundary_loops } => Some(boundary_loops),
            EulerValidity::ClosedManifold => Some(0),
            EulerValidity::Invalid(_) => None,
        };
        // V - E + F = 2 parts - 2 tunnels - rims, for surfaces with two sides.
        let tunnels =
            holes.map(|holes| (2 * parts as i128 - holes as i128 - euler.value) as f64 / 2.0);
        let (points, edges) = (&measured.points, &measured.edges);
        Ok(Reply::new()
            .some("crossings", checked.then(|| u32s(&crossings)))
            .some(
                "crossingKinds",
                checked.then(|| Uint8Array::from(kinds.as_slice())),
            )
            .set(
                "centerOfMass",
                measured
                    .volume
                    .centroid
                    .map_or(Value::NULL, |c| f64s(&c).into()),
            )
            .set("vertexCenter", f64s(&points.centroid))
            .set("vertexCovariance", f64s(points.covariance.as_flattened()))
            .set("vertices", shape.vertex_count() as u32)
            .set("edges", edges.unique_edge_count as u32)
            .set("shortestEdge", edges.minimum)
            .set("longestEdge", edges.maximum)
            .set("averageEdge", edges.mean)
            .set("edgeLength", edges.total)
            .set("smallestTriangle", faults.geometry.minimum_triangle_area)
            .set("largestTriangle", faults.geometry.maximum_triangle_area)
            .set("parts", parts as u32)
            .set("rims", adjacency.boundary_path_count() as u32)
            .set(
                "tunnels",
                tunnels.map_or(Value::NULL, |tunnels| tunnels.into()),
            )
            .set("pinchedVertices", faults.disconnected_vertex_fans as u32)
            .set("doubleTriangles", u32s(&doubles))
            .done())
    }

    /// The directions in which the surface bends least and most.
    #[wasm_bindgen(js_name = curvatureDirections)]
    pub fn curvature_directions(&self, rings: u32, settings: &Value) -> Result<Value> {
        let options = Settings(settings).directions(rings)?;
        let found =
            analyze_principal_curvature_directions(&self.shape()?.mesh, options).map_err(err)?;
        note!(&found, self.as_input()?);
        let nothing = [f32::NAN; 3];
        let (low, high): (Vec<_>, Vec<_>) = found
            .vertices
            .iter()
            .map(|v| match (v.k0, v.k1, v.d0, v.d1) {
                (Some(k0), Some(k1), Some(d0), Some(d1)) => {
                    let [d0, d1] = [d0, d1].map(|d| d.map(|v| v as f32));
                    if k0 <= k1 { (d0, d1) } else { (d1, d0) }
                }
                _ => (nothing, nothing),
            })
            .unzip();
        let channel = |values: &[[f32; 3]]| -> Result<Float32Array> {
            Ok(f32s(self.per_vertex(values, nothing)?.as_flattened()))
        };
        Ok(Reply::new()
            .set("min", channel(&low)?)
            .set("max", channel(&high)?)
            .done())
    }

    /// Regions that grow from `triangles` until they meet a sharp edge or
    /// each other.
    #[wasm_bindgen(js_name = segmentFrom)]
    pub fn segment_from(
        &self,
        triangles: &[u32],
        labels: &[u32],
        angle: f64,
        rest: bool,
        settings: &Value,
    ) -> Result<Value> {
        let seeds = self.seeds(triangles, labels)?;
        let settings = Settings(settings);
        let mut options = settings.segmentation(angle)?;
        if rest {
            options.unseeded_face_policy = UnseededFacePolicy::AutomaticRegions;
        }
        let mesh = self.segmented_shape(&settings)?;
        let curvature = self.face_values(&settings)?;
        let groups = self.face_groups(&settings)?;
        let signals = FaceSegmentationSignals {
            curvature: curvature.as_deref(),
            feature_labels: groups.as_deref(),
        };
        let found = segment_mesh_from_seeds(&mesh, signals, &seeds, options).map_err(err)?;
        note!(&found, self.as_input()?);
        let faces = found.faces.iter().map(|f| (f.seed_label, f.region));
        self.seeded_labels(faces, labels.iter().copied().max().unwrap_or(0))
    }

    /// Connected lines along sharp edges, open edges or seams, the corners
    /// where they meet, and the patches between them.
    #[wasm_bindgen(js_name = featureLines)]
    pub fn feature_lines(&self, kind: &str, angle: f64) -> Result<Value> {
        let (mesh, found) = self.features(kind, angle)?;
        let place = |v: u32| mesh.vertices()[v as usize].map(f64::from);
        let lines = found.polylines.iter().map(|path| {
            let vertices = &path.source_vertices;
            let repeats = path.closed && vertices.first() == vertices.last();
            let keep = vertices.len() - usize::from(repeats);
            let points: Vec<_> = vertices[..keep].iter().map(|&v| place(v)).collect();
            line(points.as_flattened(), path.closed).done()
        });
        let corners: Vec<_> = found
            .junctions
            .iter()
            .map(|j| place(j.source_vertex))
            .collect();
        Ok(Reply::new()
            .set("lines", list(lines))
            .set("corners", f64s(corners.as_flattened()))
            .set(
                "patches",
                self.labels(&found.triangle_patch, found.face_patches.len())?,
            )
            .done())
    }

    /// Cuts the lines where two surfaces cross into the triangles of both.
    pub fn imprint(
        &self,
        matrix_a: &[f32],
        other: &MeshHandle,
        matrix_b: &[f32],
        settings: &Value,
    ) -> Result<Value> {
        let (place_a, place_b) = (matrix(matrix_a)?, matrix(matrix_b)?);
        let (a, b) = (self.collider()?, other.collider()?);
        let found = a
            .instance(place_a)
            .map_err(err)?
            .arrange_intersection_rounded(
                b.instance(place_b).map_err(err)?,
                Settings(settings).arrangement()?,
            )
            .map_err(err)?;
        note!(&found, self.as_input()?, other.as_input()?);
        let both = [
            self.imprinted(&found.a, place_a)?,
            other.imprinted(&found.b, place_b)?,
        ];
        listening!(reports::one_from_each());
        Ok(list(both))
    }

    /// The same for a surface that cuts itself.
    #[wasm_bindgen(js_name = selfImprint)]
    pub fn self_imprint(&self, settings: &Value) -> Result<Value> {
        let settings = Settings(settings);
        let mut options = settings.arrangement()?;
        options.intersection.self_collision = settings.neighbors_skipped()?;
        let found = self
            .collider()?
            .arrange_self_intersection_rounded(Mat4::IDENTITY, options)
            .map_err(err)?;
        note!(&found, self.as_input()?);
        self.imprinted(&found.arranged, Mat4::IDENTITY)
    }

    /// Turns every triangle around, and the normals with them.
    pub fn flip(&self) -> Result<Value> {
        let turned = self.mesh.reversed_winding().map_err(err)?;
        let mut attributes = turned.attributes().clone();
        for normal in attributes.normals.iter_mut().flatten() {
            *normal = normal.map(|v| -v);
        }
        // Tangents stay, and the side of their third axis changes with the normal.
        for tangent in attributes.tangents.iter_mut().flatten() {
            tangent[3] = -tangent[3];
        }
        let mesh = Mesh::new_with_attributes(
            turned.vertices().to_vec(),
            turned.triangles().to_vec(),
            attributes,
            turned.triangle_materials().map(<[u32]>::to_vec),
        );
        let mesh = mesh.map_err(err)?;
        listening!(reports::same(self, &mesh)?);
        Ok(mesh_data(&mesh))
    }

    /// How often the surface goes around each point: 1 inside, 0 outside, 2
    /// where two parts overlap.
    #[wasm_bindgen(js_name = windingNumbers)]
    pub fn winding_numbers(&self, points: &[f32]) -> Result<Int32Array> {
        if self.shape()?.faults() != 0 {
            return Err(err("the mesh must be closed to have winding numbers"));
        }
        let query = MeshQuery::new(&self.shape()?.mesh);
        let found: Vec<_> = points_of(points)?
            .into_iter()
            .map(|point| query.winding_number(point) as i32)
            .collect();
        Ok(Int32Array::from(found.as_slice()))
    }

    /// For every vertex the place in `sources` of the source with the
    /// shortest way over the surface, -1 without one.
    #[wasm_bindgen(js_name = nearestSources)]
    pub fn nearest_sources(&self, sources: &[u32], settings: &Value) -> Result<Int32Array> {
        let settings = Settings(settings);
        let joined = self.joined_ids(sources)?;
        let surface = self.geodesic_surface(settings.flag("exact")? == Some(true), &settings)?;
        let field = surface.distances(&joined).map_err(err)?;
        let count = self.shape()?.mesh.vertex_count() as u32;
        let nearest: Vec<_> = (0..count)
            .map(|v| Ok(field.nearest_source(v).map_err(err)?.unwrap_or(NONE)))
            .collect::<Result<_>>()?;
        self.source_places(&joined, &nearest)
    }

    /// The neighbour across each of the three edges of every triangle.
    #[wasm_bindgen(js_name = triangleNeighbors)]
    pub fn triangle_neighbors(&self) -> Result<Int32Array> {
        let shape = self.shape()?;
        let adjacency = MeshAdjacency::build(&shape.mesh).map_err(err)?;
        let mut all = vec![-1i32; self.mesh.triangle_count() * 3];
        for t in 0..shape.mesh.triangle_count() as u32 {
            for edge in 0..3u8 {
                if let Some(next) = adjacency.triangle_manifold_neighbor(t, edge) {
                    all[shape.source(t) as usize * 3 + edge as usize] = shape.source(next) as i32;
                }
            }
        }
        Ok(Int32Array::from(all.as_slice()))
    }

    /// Every edge once: x, y, z of both ends.
    pub fn edges(&self) -> Result<Float32Array> {
        let shape = &self.shape()?.mesh;
        let adjacency = MeshAdjacency::build(shape).map_err(err)?;
        let points: Vec<_> = adjacency
            .edges()
            .iter()
            .flatten()
            .map(|&v| shape.vertices()[v as usize])
            .collect();
        Ok(f32s(points.as_flattened()))
    }
}

impl MeshHandle {
    pub(crate) fn source_places(&self, joined: &[u32], nearest: &[u32]) -> Result<Int32Array> {
        let places: std::collections::HashMap<_, _> = joined
            .iter()
            .enumerate()
            .rev()
            .map(|(i, &v)| (v, i as i32))
            .collect();
        let own = self.per_vertex(nearest, NONE)?;
        let found: Vec<_> = own
            .iter()
            .map(|v| places.get(v).copied().unwrap_or(-1))
            .collect();
        Ok(Int32Array::from(found.as_slice()))
    }

    /// The joined shape, with materials when they divide regions.
    pub(crate) fn segmented_shape(
        &self,
        settings: &Settings,
    ) -> Result<std::borrow::Cow<'_, Mesh>> {
        let shape = &self.shape()?.mesh;
        let by_material = settings.flag("materials")? == Some(true);
        let by_normal = settings.number("normalAngle")?.is_some();
        if !by_material && !by_normal {
            return Ok(std::borrow::Cow::Borrowed(shape));
        }
        let channels = self.channels()?;
        let materials = channels.triangle_materials().filter(|_| by_material);
        if by_material && materials.is_none() {
            return Err(err("the mesh has no materials"));
        }
        let mut attributes = MeshAttributes::default();
        if by_normal {
            let Some(normals) = &channels.attributes().normals else {
                return Err(err("normalAngle needs a mesh with normals"));
            };
            // One place can have several normals. Their mean counts.
            let mut mean = vec![Vec3::ZERO; shape.vertex_count()];
            for (own, joined) in channels.triangles().iter().zip(shape.triangles()) {
                for (&own, &joined) in own.iter().zip(joined) {
                    mean[joined as usize] += Vec3::from(normals[own as usize]);
                }
            }
            attributes.normals = Some(
                mean.into_iter()
                    .map(|n| n.normalize_or(Vec3::Y).to_array())
                    .collect(),
            );
        }
        Mesh::new_with_attributes(
            shape.vertices().to_vec(),
            shape.triangles().to_vec(),
            attributes,
            materials.map(<[u32]>::to_vec),
        )
        .map(std::borrow::Cow::Owned)
        .map_err(err)
    }

    /// The setting `curvature`, one value per triangle, in the order of the
    /// joined shape.
    pub(crate) fn face_values(&self, settings: &Settings) -> Result<Option<Vec<f64>>> {
        let Some(values) = settings.doubles("curvature")? else {
            return Ok(None);
        };
        if values.len() != self.mesh.triangle_count() {
            return Err(err("curvature needs one value per triangle"));
        }
        let shape = self.shape()?;
        let ids = 0..shape.mesh.triangle_count() as u32;
        Ok(Some(
            ids.map(|t| values[shape.source(t) as usize]).collect(),
        ))
    }
}

impl MeshHandle {
    /// The setting `groups`, one number per triangle, in the order of the
    /// joined shape. Regions do not cross from one group to another.
    pub(crate) fn face_groups(&self, settings: &Settings) -> Result<Option<Vec<u32>>> {
        let Some(groups) = settings.uints("groups")? else {
            return Ok(None);
        };
        if groups.len() != self.mesh.triangle_count() {
            return Err(err("groups needs one number per triangle"));
        }
        let shape = self.shape()?;
        let ids = 0..shape.mesh.triangle_count() as u32;
        Ok(Some(
            ids.map(|t| groups[shape.source(t) as usize]).collect(),
        ))
    }
}

#[cfg(feature = "gpu-core")]
impl MeshHandle {
    /// The GPU knows one kind of border between regions, so materials become
    /// groups.
    pub(crate) fn gpu_groups(&self, settings: &Settings) -> Result<Option<Vec<u32>>> {
        let groups = self.face_groups(settings)?;
        if settings.flag("materials")? != Some(true) {
            return Ok(groups);
        }
        let shape = self.shape()?;
        let Some(materials) = self.mesh.triangle_materials() else {
            return Err(err("the mesh has no materials"));
        };
        let mut known = std::collections::HashMap::new();
        Ok(Some(
            (0..shape.mesh.triangle_count())
                .map(|t| {
                    let material = materials[shape.source(t as u32) as usize];
                    let next = known.len() as u32;
                    let group = groups.as_ref().map_or(0, |groups| groups[t]);
                    *known.entry((material, group)).or_insert(next)
                })
                .collect(),
        ))
    }
}

/// Meshes and their places, for work on more than two at once.
#[wasm_bindgen]
#[derive(Default)]
pub struct Group {
    meshes: Vec<(Mesh, Shape, Mat4)>,
    operations: Vec<(BooleanOperation, FillRule)>,
    first: Option<FillRule>,
}

#[wasm_bindgen]
impl Group {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Group {
        Group::default()
    }

    /// `operation` is what a chain of Booleans does with this mesh. The
    /// first mesh needs none.
    pub fn add(
        &mut self,
        mesh: &MeshHandle,
        place: &[f32],
        operation: Option<String>,
        sheet: bool,
    ) -> Result<()> {
        let fill = sheet_at(&[sheet.into()], 0);
        match operation {
            Some(name) => self.operations.push((operation_named(&name)?, fill)),
            None => self.first = Some(fill),
        }
        self.meshes
            .push((mesh.mesh.clone(), Shape::new(&mesh.mesh)?, matrix(place)?));
        Ok(())
    }

    /// The lines where any two of the meshes cross, in one network.
    pub fn lines(&self, settings: &Value) -> Result<Value> {
        let inputs = self.instances();
        let settings = Settings(settings);
        let options = NaryIntersectionOptions {
            intersection: settings.intersection()?,
            arrangement_limits: settings.limits()?,
        };
        let found = trace_nary_mesh_intersection_rounded(&inputs, options).map_err(err)?;
        listening!(reports::note(&found, self.inputs()?));
        let place = |p: u32| found.points[p as usize].position;
        let lines = found.paths.iter().map(|path| {
            let repeats = path.closed && path.points.first() == path.points.last();
            let keep = path.points.len() - usize::from(repeats);
            let points: Vec<_> = path.points[..keep].iter().map(|&p| place(p)).collect();
            let mut meshes: Vec<_> = path
                .segments
                .iter()
                .flat_map(|&s| &found.segments[s as usize].sources)
                .flat_map(|source| {
                    let pair = match source {
                        NaryIntersectionSource::Contact { pair, .. }
                        | NaryIntersectionSource::CoplanarOverlapVertex { pair, .. }
                        | NaryIntersectionSource::CoplanarOverlapEdge { pair, .. } => pair,
                    };
                    [pair.a.input, pair.b.input]
                })
                .collect();
            meshes.sort_unstable();
            meshes.dedup();
            let kinds = path.segments.iter().map(|&s| &found.segments[s as usize]);
            let kinds: Vec<_> = kinds.map(|s| crate::ops::segment_kind(s.kind)).collect();
            line(points.as_flattened(), path.closed)
                .set("kinds", Uint8Array::from(&kinds[..]))
                .set("meshes", u32s(&meshes))
                .done()
        });
        let corners: Vec<_> = found.junctions.iter().map(|j| place(j.point)).collect();
        let areas = found.coplanar_overlaps.iter().map(|area| {
            let sides = [area.pair.a, area.pair.b];
            let source = |side: NaryTriangle| {
                let (_, shape, _) = &self.meshes[side.input as usize];
                shape.source(side.triangle)
            };
            let points: Vec<_> = area.points.iter().map(|&p| place(p)).collect();
            Reply::new()
                .set("meshes", u32s(&sides.map(|side| side.input)))
                .set("triangles", u32s(&sides.map(source)))
                .set("points", f64s(points.as_flattened()))
                .done()
        });
        let touches = found.point_contacts.iter();
        let mut touches: Vec<_> = touches.map(|contact| contact.point).collect();
        touches.sort_unstable();
        touches.dedup();
        let touches: Vec<_> = touches.into_iter().map(place).collect();
        Ok(Reply::new()
            .set("lines", list(lines))
            .set("corners", f64s(corners.as_flattened()))
            .set("areas", list(areas))
            .set("touches", f64s(touches.as_flattened()))
            .done())
    }

    /// All Booleans in one step: the surfaces are cut only once.
    pub fn chain(&self, settings: &Value) -> Result<Value> {
        let placed = self.instances();
        let stages: Vec<_> = placed[1..]
            .iter()
            .zip(&self.operations)
            .map(|(&operand, &(operation, fill_rule))| BooleanStage {
                operand,
                operation,
                fill_rule,
            })
            .collect();
        let request = BooleanRequest {
            backend: Backend::Cpu,
            fill_rule_a: self.first.unwrap_or(FillRule::EvenOdd),
            ..Default::default()
        };
        let options = chain_options(&Settings(settings), stages.len())?;
        let result = BooleanEngine::new()
            .engine
            .boolean_chain_arranged_instances(placed[0], &stages, request, options)
            .map_err(err)?;
        // Each mesh twice: as it is, and seen from its back.
        let sources: Vec<_> = self
            .meshes
            .iter()
            .flat_map(|(source, shape, matrix)| {
                [false, true].map(|flipped| Placed {
                    source,
                    shape,
                    matrix: *matrix,
                    flipped,
                })
            })
            .collect();
        let faces = &result.report.triangle_provenance;
        let mesh = attach(&result.mesh, &sources, |t| {
            let turned = faces[t].output_reversed_from_owner;
            Origin::Source {
                operand: faces[t].owner.input as usize * 2 + usize::from(turned),
                triangle: faces[t].owner.triangle,
            }
        })?;
        listening! {
            let owner = |t: usize| {
                let owner = &faces[t].owner;
                let (_, shape, _) = &self.meshes[owner.input as usize];
                Some((owner.input, shape.source(owner.triangle)))
            };
            let from = self.meshes.iter();
            let from: Vec<_> = from.map(|(mesh, _, place)| (mesh, *place)).collect();
            reports::source(Some(Source::on_surface(&mesh, &from, owner)));
            reports::note(&result.report, self.inputs()?);
            reports::note_result(&result.mesh, &mesh);
        }
        let operands: Vec<_> = faces.iter().map(|face| face.owner.input).collect();
        Ok(mesh_reply(&mesh).set("operands", u32s(&operands)).done())
    }
}

impl Group {
    #[cfg(not(target_arch = "wasm32"))]
    fn inputs(&self) -> Result<Vec<reports::Input>> {
        let input =
            |(mesh, _, _): &(Mesh, Shape, Mat4)| MeshHandle::from_mesh(mesh.clone()).as_input();
        self.meshes.iter().map(input).collect()
    }

    fn instances(&self) -> Vec<MeshInstance<'_>> {
        self.meshes
            .iter()
            .map(|(_, shape, matrix)| MeshInstance::with_transform(&shape.mesh, *matrix))
            .collect()
    }
}

/// The number of meshes in one chain has no limit of its own.
pub(crate) fn chain_options(
    settings: &Settings,
    steps: usize,
) -> Result<ArrangedBooleanChainOptions> {
    let mut options = ArrangedBooleanChainOptions {
        outer_shell: settings.outer_shell()?,
        concatenation: MeshConcatenationOptions {
            limits: settings.limits()?,
        },
        ..settings.limits()?
    };
    options.max_operands = options.max_operands.max(steps + 1);
    Ok(options)
}

/// The movement that lays one cloud onto another.
#[wasm_bindgen(js_name = alignPoints)]
pub fn align_points(
    source: &[f32],
    target: &[f32],
    method: &str,
    initial: &[f32],
    iterations: u32,
    settings: &Value,
) -> Result<Value> {
    let (source, target) = (points_of(source)?, points_of(target)?);
    let settings = Settings(settings);
    match method {
        "soft" => {
            let mut options = SoftKnnIcpOptions {
                rigid: settings.icp(initial, iterations)?,
                #[cfg(target_arch = "wasm32")]
                capture_neighbor_provenance: false,
                #[cfg(not(target_arch = "wasm32"))]
                capture_neighbor_provenance: reports::on(),
                resource_limits: settings.limits()?,
                ..Default::default()
            };
            if let Some(neighbors) = settings.number("neighbors")? {
                options.neighbors = neighbors as usize;
            }
            if let Some(softness) = settings.number("softness")? {
                options.gaussian_sigma = softness;
            }
            let fit = register_points_soft_knn(&source, &target, options).map_err(err)?;
            note!(&fit.report);
            let report = &fit.report;
            Ok(pose_reply(
                fit.transform,
                report.iterations.len(),
                1.0,
                report.final_root_mean_square_error,
                Some(report.termination),
            ))
        }
        "boxes" => {
            let options = settings.boxes()?;
            let fit = align_point_clouds_obb_coarse(&source, &target, options).map_err(err)?;
            note!(&fit);
            let rms =
                fit.candidates[fit.selected_candidate].symmetric_trimmed_root_mean_square_distance;
            Ok(pose_reply(fit.transform, 1, fit.uniform_scale, rms, None))
        }
        _ => Err(err("the method must be boxes or soft")),
    }
}

/// The movement that brings point `i` of one list to point `i` of the other.
#[wasm_bindgen(js_name = fitPoints)]
pub fn fit_points(
    source: &[f32],
    target: &[f32],
    weights: Option<Vec<f32>>,
    scale: bool,
    settings: &Value,
) -> Result<Value> {
    let (source, target) = (points_of(source)?, points_of(target)?);
    let settings = Settings(settings);
    let weights = weights.as_deref();
    let (transform, scale, average, largest) = if scale {
        let options = settings.scaled_fit()?;
        let fit =
            fit_similarity_correspondences(&source, &target, weights, options).map_err(err)?;
        note!(&fit.report);
        let report = &fit.report;
        (
            fit.transform,
            report.applied_scale,
            report.root_mean_square_error,
            report.maximum_error,
        )
    } else {
        let mut options = RigidFitOptions {
            reflection_handling: settings.mirrors()?,
            ..Default::default()
        };
        if let Some(tolerance) = settings.number("degenerate")? {
            options.degeneracy_tolerance = tolerance;
        }
        let fit = fit_rigid_correspondences(&source, &target, weights, options).map_err(err)?;
        note!(&fit);
        (
            fit.transform,
            1.0,
            fit.root_mean_square_error,
            fit.maximum_error,
        )
    };
    Ok(Reply::new()
        .set("matrix", f32s(&transform.to_cols_array()))
        .set("scale", scale)
        .set("rms", average)
        .set("max", largest)
        .done())
}

/// What a cloud is like.
#[wasm_bindgen(js_name = measurePoints)]
pub fn measure_points(points: &[f32]) -> Result<Value> {
    let cloud = crate::ops::cloud(points)?;
    let places: Vec<_> = cloud.points().iter().map(|p| p.to_array()).collect();
    let found = point_statistics(&Mesh::new(places, vec![[0; 3]]).map_err(err)?);
    let same = cloud.statistics();
    note!(&found);
    note!(&same);
    let bounds = &found.bounds;
    Ok(Reply::new()
        .set("points", same.point_count as u32)
        .set("places", same.unique_position_count as u32)
        .set("center", f64s(&found.centroid))
        .set("covariance", f64s(found.covariance.as_flattened()))
        .set("min", f64s(&bounds.min.as_dvec3().to_array()))
        .set("max", f64s(&bounds.max.as_dvec3().to_array()))
        .done())
}

/// Triangles between loose flat points (Delaunay).
#[wasm_bindgen(js_name = triangulatePoints)]
pub fn triangulate_points(points: &[f64], settings: &Value) -> Result<Uint32Array> {
    let settings = Settings(settings);
    let duplicates = [
        ("merge", DelaunayDuplicatePolicy::Merge),
        ("stop", DelaunayDuplicatePolicy::Reject),
    ];
    let options = DelaunayPointSetOptions {
        duplicate_policy: settings
            .choice("duplicates", &duplicates)?
            .unwrap_or(DelaunayDuplicatePolicy::Merge),
        ..settings.limits()?
    };
    let found =
        triangulate_delaunay_points_with_options(&rows::<_, 2>(points, "points")?, &options)
            .map_err(err)?;
    note!(&found);
    // Points at one place count as the first of them.
    let source = |v: u32| found.vertex_provenance[v as usize].input_vertices[0];
    let triangles: Vec<_> = found.triangles.iter().map(|t| t.map(source)).collect();
    Ok(u32s(triangles.as_flattened()))
}

/// A mesh from polygons with any number of corners and 64-bit positions.
/// With `recenter` it stands around the origin, and `origin` and `scale` say
/// where it was.
#[wasm_bindgen(js_name = fromPolygons)]
pub fn from_polygons(
    positions: &[f64],
    sizes: &[u32],
    corners: &[u32],
    settings: &Value,
) -> Result<Value> {
    let settings = Settings(settings);
    let mut limits = Geometry64Limits {
        max_vertices: usize::MAX,
        max_faces: usize::MAX,
        max_face_corners: usize::MAX,
        max_output_triangles: usize::MAX,
        max_workspace_bytes: usize::MAX,
        ..Default::default()
    };
    settings.grow(&mut limits)?;
    let soup = PolygonSoup64::new(
        rows::<_, 3>(positions, "positions")?,
        crate::ops::offsets(sizes.iter().map(|&n| n as usize)),
        corners.to_vec(),
        MeshAttributes::default(),
        None,
        limits,
    )
    .map_err(err)?;
    let methods = [
        ("best", PolygonTriangulation3d::ConstrainedDelaunay),
        ("fan", PolygonTriangulation3d::Fan),
    ];
    let bent = settings.flag("bent")? != Some(false);
    let options = PolygonTriangulation3dOptions {
        algorithm: settings
            .choice("method", &methods)?
            .unwrap_or(PolygonTriangulation3d::ConstrainedDelaunay),
        non_planar: if bent {
            NonPlanarFacePolicy::Project
        } else {
            NonPlanarFacePolicy::Reject
        },
        // Corners stored as 32-bit numbers are never quite in one plane.
        relative_planarity_tolerance: if bent { 4.0 } else { 1.0e-6 },
        absolute_planarity_tolerance: settings.number("maxDent")?.unwrap_or(0.0),
        limits,
    };
    let found = soup.triangulate(options).map_err(err)?;
    note!(&found.report);
    note!(&found.triangle_provenance);
    let faces: Vec<_> = found
        .triangle_provenance
        .iter()
        .map(|p| p.source_face)
        .collect();
    let frame = if settings.flag("recenter")? == Some(true) {
        FrameSelection64::Automatic
    } else {
        FrameSelection64::Explicit(MeshFrame64::identity())
    };
    let options = MeshConditioningOptions64 {
        frame,
        position_loss: PositionLossPolicy64::Bounded {
            max_absolute_error: f64::MAX,
            max_relative_error: 1.0,
        },
        reject_new_vertex_aliases: false,
        reject_new_degenerate_triangles: false,
        reject_winding_flips: false,
        limits,
    };
    let framed = found.mesh.condition(options).map_err(err)?;
    let frame = framed.frame();
    note!(&frame);
    note!(framed.report());
    Ok(mesh_reply(framed.mesh())
        .set("faces", u32s(&faces))
        .set("origin", f64s(&frame.origin()))
        .set("scale", frame.scale())
        .done())
}

/// How far two clouds are from each other.
#[wasm_bindgen(js_name = comparePoints)]
pub fn compare_points(a: &[f32], b: &[f32], settings: &Value) -> Result<Value> {
    let settings = Settings(settings);
    let mut options = TrimmedChamferOptions::default();
    if let Some(share) = settings.number("share")? {
        options.trim_fraction = share as f32;
    }
    if let Some(distance) = settings.number("maxDistance")? {
        options.maximum_distance = distance;
    }
    if let Some(samples) = settings.number("samples")? {
        options.maximum_samples_per_direction = samples.is_finite().then_some(samples as usize);
    }
    let details = settings.flag("pairs")? == Some(true);
    options.capture_provenance = details;
    listening!(options.capture_provenance = true);
    settings.grow(&mut options.resource_limits)?;
    let found =
        trimmed_point_cloud_chamfer(&points_of(a)?, &points_of(b)?, options).map_err(err)?;
    note!(&found);
    let (there, back) = (&found.source_to_target, &found.target_to_source);
    // The nearest point of the other cloud, and what became of each pair.
    let pairs = |found: &DirectionalChamferReport| {
        let pairs = &found.correspondences;
        let ends = pairs
            .iter()
            .flat_map(|p| [p.source_index as u32, p.target_index as u32]);
        let far: Vec<_> = pairs.iter().map(|p| p.distance as f32).collect();
        let kept: Vec<_> = pairs
            .iter()
            .map(|p| u8::from(p.status == PointCloudDistanceStatus::Retained))
            .collect();
        Reply::new()
            .set("points", u32s(&ends.collect::<Vec<_>>()))
            .set("distances", f32s(&far))
            .set("used", Uint8Array::from(kept.as_slice()))
            .done()
    };
    Ok(Reply::new()
        .some("pairsAToB", details.then(|| pairs(there)))
        .some("pairsBToA", details.then(|| pairs(back)))
        .set("rms", found.symmetric_root_mean_square_distance)
        .set("max", there.maximum_distance.max(back.maximum_distance))
        .set("rmsAToB", there.root_mean_square_distance)
        .set("rmsBToA", back.root_mean_square_distance)
        .set("usedA", there.retained_correspondences as u32)
        .set("usedB", back.retained_correspondences as u32)
        .done())
}
