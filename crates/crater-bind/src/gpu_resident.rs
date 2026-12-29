//! More results that stay on the GPU, for operations whose plain form brings
//! them back. `None` means that the engine has this input on the CPU only;
//! the TypeScript half then uploads the finished result and says so.
use super::*;

use crater::gpu_collision::CollisionPairOutput;
use crater::gpu_convex::{GpuHullOutput, GpuResidentHullBuilder};
use crater::gpu_split::GpuSplitMeshPair;
use crater::minkowski::{MinkowskiOperand, PreparedMinkowskiOperand};
use crater::registration::IcpTermination;

use crate::gpu::FieldSurface;
use crate::{simplify_target, split_options};

/// A side, or nothing when the plane misses the mesh.
type Side = Option<GpuArrays>;

/// Both sides of a cut.
#[wasm_bindgen]
pub struct Sides {
    front: Side,
    back: Side,
}

#[wasm_bindgen]
impl Sides {
    pub fn front(&mut self) -> Option<GpuArrays> {
        self.front.take()
    }
    pub fn back(&mut self) -> Option<GpuArrays> {
        self.back.take()
    }
}

/// New meshes.
#[wasm_bindgen]
impl GpuMeshEngine {
    #[wasm_bindgen(js_name = weldOnGpu)]
    pub async fn weld_on_gpu(&self, mesh: &MeshHandle, settings: Value) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        settings.refuse(&["average"])?;
        let options = settings.weld(0.0)?;
        let mut cleanup = self.device.prepare_mesh_cleanup(&mesh.mesh).map_err(err)?;
        let mut running = cleanup.cleanup_resident(options).map_err(err)?;
        let found = running.wait_retain().await.map_err(err)?;
        let (vertices, triangles) = (found.vertex_count, found.triangle_count);
        let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
        let row = layout(3, 3, 0);
        self.gather(running.vertex_buffer(), &positions, vertices, row, None);
        self.gather(running.triangle_buffer(), &indices, triangles, row, None);
        let mut arrays = GpuArrays::new().with("positions", "f32", positions, vertices * 3);
        // Every vertex keeps the channels of the one that stands for it.
        let source = running.vertex_source_buffer();
        for (name, size, values) in channel_lists(&mesh.mesh) {
            let own = self.empty(vertices * size);
            let row = layout(size as u32, size as u32, 0);
            self.gather(&self.floats(values), &own, vertices, row, Some(source));
            arrays = arrays.with(name, "f32", own, vertices * size);
        }
        if let Some(ids) = mesh.mesh.triangle_materials() {
            let own = self.empty(triangles);
            let source = running.triangle_source_buffer();
            self.gather(
                &self.words(ids),
                &own,
                triangles,
                layout(1, 1, 0),
                Some(source),
            );
            arrays = arrays.with("materials", "u32", own, triangles);
        }
        Ok(arrays.with("indices", "u32", indices, triangles * 3))
    }

    #[wasm_bindgen(js_name = orientOnGpu)]
    pub async fn orient_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<GpuArrays> {
        let options = Settings(&settings).orientation()?;
        let shape = mesh.shape()?;
        let asset = cache.asset(&self.device, &shape.mesh)?;
        let orientation = self.device.prepare_orientation(asset, options);
        let mut orientation = orientation.map_err(err)?;
        let mut running = orientation.orient_resident().map_err(err)?;
        let found = running.wait_retain().await.map_err(err)?;

        let source = &mesh.mesh;
        let (vertices, triangles) = (source.vertex_count(), source.triangle_count());
        let mut of_shape = vec![NONE; triangles];
        for t in 0..shape.mesh.triangle_count() as u32 {
            of_shape[shape.source(t) as usize] = t;
        }
        let indices = self.words(source.triangles().as_flattened());
        let votes = self.empty(vertices);
        self.run(
            self.shader(Shader::Turn),
            triangles as u32,
            &[triangles as u32],
            &[
                &self.words(&of_shape),
                running.provenance_buffer(),
                &indices,
                &votes,
            ],
        );
        let mut arrays = GpuArrays::new().field("flipped", found.flipped_triangle_count as u32);
        let positions = self.floats(source.vertices().as_flattened());
        arrays = arrays.with("positions", "f32", positions, vertices * 3);
        for (name, size, values) in channel_lists(source) {
            let own = self.floats(values);
            if name == "normals" {
                let count = vertices as u32;
                self.run(
                    self.shader(Shader::Negate),
                    count,
                    &[count],
                    &[&votes, &own],
                );
            }
            arrays = arrays.with(name, "f32", own, vertices * size);
        }
        if let Some(ids) = source.triangle_materials() {
            arrays = arrays.with("materials", "u32", self.words(ids), triangles);
        }
        Ok(arrays.with("indices", "u32", indices, triangles * 3))
    }

    /// Only the last level stays: each one is prepared from the one before.
    #[wasm_bindgen(js_name = subdivideOnGpu)]
    pub async fn subdivide_on_gpu(
        &self,
        mesh: &MeshHandle,
        levels: u32,
        smooth: bool,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        if levels == 0 {
            return Ok(None);
        }
        let settings = Settings(&settings);
        let copies = self.copies().await?;
        let limits = settings.limits::<MeshOpsLimits>()?;
        let mut channels = mesh.channels()?;
        for level in 1..=levels {
            let asset = self.device.prepare_mesh(&channels).map_err(err)?;
            let options = settings.subdivision(SubdivisionScheme::Midpoint)?;
            let plan = copies.prepare_subdivision(&asset, options, limits);
            let mut plan = plan.map_err(err)?;
            let mut fine = plan.subdivide_resident().map_err(err)?;
            if level == levels && !smooth {
                fine.wait_retain().await.map_err(err)?;
                let buffers = MeshBuffers {
                    positions: fine.position_buffer(),
                    normals: fine.normal_buffer(),
                    tangents: fine.tangent_buffer(),
                    uvs: fine.tex_coord_0_buffer(),
                    colors: fine.color_0_buffer(),
                    materials: fine.triangle_material_buffer(),
                    indices: fine.index_buffer(),
                };
                let counts = (fine.vertex_count(), fine.triangle_count());
                return Ok(Some(self.gathered(&buffers, counts.0, counts.1)));
            }
            channels = fine.download().await.map_err(err)?.mesh;
        }
        // The rounder positions belong to the joined vertices.
        let mut shape = mesh.shape()?.mesh.clone();
        let mut last = None;
        for _ in 0..levels {
            let asset = self.device.prepare_mesh(&shape).map_err(err)?;
            let options = settings.subdivision(SubdivisionScheme::Loop)?;
            let plan = copies.prepare_subdivision(&asset, options, limits);
            let mut plan = plan.map_err(err)?;
            let mut fine = plan.subdivide_resident().map_err(err)?;
            fine.wait_retain().await.map_err(err)?;
            let count = fine.vertex_count();
            let positions = self.empty(count * 3);
            let row = layout(3, 4, 0);
            self.gather(fine.position_buffer(), &positions, count, row, None);
            last = Some(positions);
            shape = fine.download().await.map_err(err)?.mesh;
        }
        let positions = last.expect("at least one level");
        let moving = self.movable(channels, &shape);
        self.moved_on_gpu(&moving, &positions, 3).map(Some)
    }

    /// For meshes without channels: with them, the engine works on the CPU.
    /// Points that no triangle uses are added there, too.
    #[wasm_bindgen(js_name = simplifyOnGpu)]
    pub async fn simplify_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        target: f64,
        is_count: bool,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let settings = Settings(&settings);
        self.refuse_simplify(&settings)?;
        let bare =
            mesh.mesh.attributes().normals.is_none() && settings.flag("keepUnused")? != Some(true);
        let Some(shape) = mesh.plain_shape()?.filter(|_| bare) else {
            return Ok(None);
        };
        let asset = cache.asset(&self.device, shape)?;
        let simplifier = made(&cache.simplifier, || {
            self.device
                .prepare_surface_simplifier(asset, shape)
                .map(RefCell::new)
        })?;
        let mut simplifier = simplifier.borrow_mut();
        let target = simplify_target(target, is_count);
        let found = simplifier.simplify_packed_async(asset, target).await;
        let (_, from, corners) = found.map_err(err)?;
        let [vertices, triangles] = [&from, &corners].map(|b| (b.size() / 12) as usize);
        let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
        self.gather(&from, &positions, vertices, layout(3, 3, 0), None);
        self.gather(&corners, &indices, triangles, layout(3, 3, 0), None);
        Ok(Some(
            GpuArrays::new()
                .with("positions", "f32", positions, vertices * 3)
                .with("indices", "u32", indices, triangles * 3),
        ))
    }

    /// For open halves of meshes without channels.
    #[wasm_bindgen(js_name = splitOnGpu)]
    pub async fn split_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        point: Vec<f64>,
        normal: Vec<f64>,
        settings: Value,
    ) -> Result<Option<Sides>> {
        let options = split_options(false, &Settings(&settings))?;
        let bare = mesh.mesh.attributes().normals.is_none();
        let Some(shape) = mesh.plain_shape()?.filter(|_| bare) else {
            return Ok(None);
        };
        let asset = cache.asset(&self.device, shape)?;
        let mut splitter = self.device.prepare_split_meshes(asset).map_err(err)?;
        let split = splitter.split(asset, crate::plane(&point, &normal)?, options);
        let Some(mut split) = split.map_err(err)? else {
            return Ok(None);
        };
        // The engine leaves touching and open outlines to the CPU.
        let Some(counts) = split.wait_retain().await.map_err(err)? else {
            return Ok(None);
        };
        let [back, front] = self.sides_of(&split, counts);
        Ok(Some(Sides { front, back }))
    }

    #[wasm_bindgen(js_name = separateOnGpu)]
    pub async fn separate_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<Vec<GpuArrays>> {
        let connected = Settings(&settings).connectivity()?;
        let found = {
            let mut components = self.parts(mesh, cache, connected)?.borrow_mut();
            let found = components.analyze_resident().map_err(err)?;
            found.download().await.map_err(err)?
        };
        let shape = mesh.shape()?;
        let mut parts = vec![Vec::new(); found.component_sizes.len()];
        for (t, &part) in found.triangle_components.iter().enumerate() {
            parts[part as usize].push(shape.source(t as u32));
        }
        let asset = made(&cache.kept.whole, || self.device.prepare_mesh(&mesh.mesh))?;
        let mut meshes = Vec::with_capacity(parts.len());
        for triangles in &parts {
            let part = GpuMeshCopyInstance::subset(asset, Mat4::IDENTITY, triangles);
            meshes.push(self.copied(&[part], MeshSubsetOptions::default()).await?);
        }
        Ok(meshes)
    }

    #[wasm_bindgen(js_name = deformOnGpu)]
    pub async fn deform_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        vertices: Vec<u32>,
        targets: Vec<f32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        let handles = mesh.deformation_handles(&vertices, &targets)?;
        let free = mesh.free_vertices(&settings, &handles)?;
        let own;
        let prepared = match self.own_deformation(mesh, &settings)? {
            Some(prepared) => {
                own = prepared;
                &own
            }
            None => self.usual_deformation(mesh, cache)?,
        };
        let solver = made(&self.tools.solver, || {
            self.device.prepare_deformation_solver().map(RefCell::new)
        })?;
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: free.as_deref(),
        };
        let mut solver = solver.borrow_mut();
        let running = prepared.deform_resident(constraints, &mut solver).await;
        let running = running.map_err(err)?;
        let converged = running.converged();
        let mut on_cpu = false;
        let positions = match (running.displacement_buffer(), running.preview_rows()) {
            (Some(movements), Some((rows, _))) => {
                let mut start = mesh.shape()?.mesh.vertices().to_vec();
                for handle in &handles {
                    start[handle.vertex as usize] = handle.target;
                }
                let positions = self.floats(start.as_flattened());
                self.run(
                    self.shader(Shader::Displace),
                    rows.len() as u32,
                    &[rows.len() as u32],
                    &[&self.words(rows), movements, &positions],
                );
                positions
            }
            // Small meshes are solved on the CPU.
            _ => {
                on_cpu = true;
                let result = running.download().await.map_err(err)?;
                self.floats(result.mesh.vertices().as_flattened())
            }
        };
        let moved = self.moved_gpu(mesh, cache, &positions, 3)?;
        Ok(moved
            .field("converged", converged)
            .field("uploaded", on_cpu))
    }

    /// `None` where the GPU cannot rule out that the result cuts itself.
    #[wasm_bindgen(js_name = offsetOnGpu)]
    pub async fn offset_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        distance: f64,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let settings = Settings(&settings);
        let options = settings.offset()?;
        // The shader gives every vertex its new normal and nothing else.
        if settings.layer_normals()? != OffsetAttributePolicy::LayerAware {
            return Ok(None);
        }
        let shape = &mesh.shape()?.mesh;
        let offset = PreparedMeshOffset::new(shape, options).map_err(err)?;
        let prepared = offset.try_prepare_certified_surface_gpu(&self.device);
        let Some(mut prepared) = prepared.map_err(err)? else {
            return Ok(None);
        };
        let Some(found) = prepared.try_surface(distance).await.map_err(err)? else {
            return Ok(None);
        };
        // After a header of 26 words come x, y, z and the source per vertex.
        let count = shape.vertex_count();
        let positions = self.empty(count * 3);
        self.gather(found.buffer(), &positions, count, layout(3, 4, 26), None);
        let moved = self.moved_gpu(mesh, cache, &positions, 3)?;
        Ok(Some(
            moved
                .field("crossings", u32s(&[]))
                .field("crossingKinds", Uint8Array::new_with_length(0)),
        ))
    }

    #[wasm_bindgen(js_name = hullOnGpu)]
    pub async fn hull_on_gpu(
        &self,
        points: Vec<f32>,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let options = Settings(&settings).hull()?;
        // The engine takes no repeated points here. They change nothing.
        let mut seen = std::collections::HashSet::new();
        let mut points = rows::<_, 3>(&points, "points")?;
        if options.non_finite == NonFinitePointPolicy::Ignore {
            points.retain(|point| point.iter().all(|v| v.is_finite()));
        }
        let count = points.len();
        points.retain(|point| seen.insert(point.map(|v| (v + 0.0).to_bits())));
        if points.len() < count && options.duplicates == DuplicatePointPolicy::Reject {
            return Err(err("two points are the same"));
        }
        let builder = made(&self.tools.whole_hull, || {
            GpuResidentHullBuilder::new(&self.device)
        })?;
        let builder = builder.complete_resident();
        let found = builder.hull_3d(&points, options);
        let GpuHullOutput::Resident(hull) = found.await.map_err(err)? else {
            return Ok(None);
        };
        let counts = self.read_words(hull.buffer(), 0, 3).await?;
        let [vertices, triangles] = [counts[1], counts[2]].map(|n| n as usize);
        let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
        // Eight words of counts, then four per input point, one per input
        // point, and four per triangle.
        let input = hull.input_count() as u32;
        let (from, corners) = (layout(3, 4, 8), layout(3, 4, 8 + 5 * input));
        self.gather(hull.buffer(), &positions, vertices, from, None);
        self.gather(hull.buffer(), &indices, triangles, corners, None);
        Ok(Some(
            GpuArrays::new()
                .with("positions", "f32", positions, vertices * 3)
                .with("indices", "u32", indices, triangles * 3),
        ))
    }

    #[wasm_bindgen(js_name = minkowskiOnGpu)]
    pub async fn minkowski_on_gpu(
        &self,
        a: Vec<f32>,
        b: Vec<f32>,
        difference: bool,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let settings = Settings(&settings);
        let limits = settings.limits::<ConvexMinkowskiLimits>()?;
        let engine = made(&self.tools.minkowski, || {
            GpuConvexMinkowski::new(&self.device)
        })?;
        let operation = if difference {
            ConvexMinkowskiOperation::Difference
        } else {
            ConvexMinkowskiOperation::Sum
        };
        let operand = async |points: &[f32], side| {
            let host = PreparedMinkowskiOperand::from_points(&cells(points)?, side, limits);
            let prepared = engine.prepare_operand(&host.map_err(err)?).await;
            prepared.map_err(err)
        };
        let left = operand(&a, MinkowskiOperand::Left).await?;
        let right = operand(&b, MinkowskiOperand::Right).await?;
        let builder = engine.resident_hull_builder().map_err(err)?;
        let options = ConvexMinkowskiOptions { limits };
        let found = builder.try_resident_mesh(&left, &right, operation, options);
        let Some(found) = found.await.map_err(err)? else {
            return Ok(None);
        };
        let (vertices, triangles) = (found.vertex_count(), found.triangle_count());
        let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
        let from = found.position_buffer();
        self.gather(from, &positions, vertices, layout(3, 4, 0), None);
        let corners = found.triangle_buffer();
        self.gather(corners, &indices, triangles, layout(3, 3, 0), None);
        Ok(Some(
            GpuArrays::new()
                .with("positions", "f32", positions, vertices * 3)
                .with("indices", "u32", indices, triangles * 3),
        ))
    }

    /// The surface of a Boolean on a grid. Small grids give triangles with
    /// corners of their own.
    #[wasm_bindgen(js_name = fieldSurface)]
    pub fn field_surface(&self, surface: &FieldSurface) -> GpuArrays {
        let (vertices, corners) = (surface.vertices, surface.indices);
        let [positions, indices] = [vertices * 3, corners].map(|n| self.empty(n));
        if let (Some(from), Some(order)) = (surface.positions(), surface.order()) {
            self.gather(from, &positions, vertices, layout(3, 4, 0), None);
            self.gather(order, &indices, corners, layout(1, 1, 0), None);
        }
        GpuArrays::new()
            .with("positions", "f32", positions, vertices * 3)
            .with("indices", "u32", indices, corners)
    }
}

/// Knowledge about one or two meshes.
#[wasm_bindgen]
impl GpuMeshEngine {
    #[wasm_bindgen(js_name = nearestSourcesOnGpu)]
    pub async fn nearest_sources_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        sources: Vec<u32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let joined = mesh.joined_ids(&sources)?;
        let mut places = vec![NONE; mesh.shape()?.mesh.vertex_count()];
        for (place, &v) in joined.iter().enumerate().rev() {
            places[v as usize] = place as u32;
        }
        let surface = self.geodesic_graph(mesh, cache, &Settings(&settings))?;
        let mut surface = surface.borrow_mut();
        let mut running = surface.distances_resident(&joined).map_err(err)?;
        running.wait().await.map_err(err)?;
        // First the vertex of the nearest source, then its place in the list.
        let labels = running.labels_buffer();
        let (nearest, length) = self.per_vertex_gpu(mesh, cache, labels, layout(1, 2, 0), NONE)?;
        let values = self.words(&vec![NONE; length]);
        let places = self.words(&places);
        let row = layout(1, 1, 0);
        self.gather(&places, &values, length, row, Some(&nearest));
        Ok(GpuArrays::new().with("values", "i32", values, length))
    }

    /// `None` when the triangles that no seed reaches need numbers, too.
    #[wasm_bindgen(js_name = segmentFromOnGpu)]
    pub async fn segment_from_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        triangles: Vec<u32>,
        labels: Vec<u32>,
        angle: f64,
        rest: bool,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        if rest {
            return Ok(None);
        }
        let settings = Settings(&settings);
        settings.refuse(&["normalAngle"])?;
        let curvature = mesh.face_values(&settings)?;
        let groups = mesh.gpu_groups(&settings)?;
        let seeds = mesh.seeds(&triangles, &labels)?;
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let segmentation = made(&cache.kept.segmentation, || {
            self.device.prepare_segmentation(asset).map(RefCell::new)
        })?;
        let mut segmentation = segmentation.borrow_mut();
        let signals = FaceSegmentationSignals {
            curvature: curvature.as_deref(),
            feature_labels: groups.as_deref(),
        };
        let options = settings.segmentation(angle)?;
        let running = segmentation.segment_from_seeds_resident(asset, signals, &seeds, options);
        let mut running = running.map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        // The ranks come after one word per triangle of the shape.
        let first = mesh.shape()?.mesh.triangle_count() as u32;
        let ranks = running.seed_rank_buffer();
        let row = layout(1, 1, first);
        let (ranks, length) = self.per_triangle_gpu(mesh, cache, ranks, row, NONE)?;
        let of_rank = self.words(running.seed_labels_by_rank());
        let values = self.words(&vec![NONE; length]);
        self.gather(&of_rank, &values, length, layout(1, 1, 0), Some(&ranks));
        let count = labels.iter().copied().max().map_or(1, |most| most + 1);
        Ok(Some(
            GpuArrays::new()
                .field("count", count)
                .with("labels", "i32", values, length),
        ))
    }

    #[wasm_bindgen(js_name = edgesOnGpu)]
    pub async fn edges_on_gpu(&self, mesh: &MeshHandle) -> Result<GpuArrays> {
        let shape = &mesh.shape()?.mesh;
        let (count, most) = (
            shape.vertex_count() as u32,
            shape.triangle_count() as u32 * 3,
        );
        let prepared = self
            .device
            .prepare_adjacency(count, shape.triangles(), most);
        let mut prepared = prepared.await.map_err(err)?;
        let mut running = prepared.compute_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let ends = running.counts().map_err(err)?.0 as usize * 2;
        let values = self.empty(ends * 3);
        let positions = self.floats(shape.vertices().as_flattened());
        let map = running.buffers().map_err(err)?.0;
        self.gather(&positions, &values, ends, layout(3, 3, 0), Some(map));
        Ok(GpuArrays::new().with("values", "f32", values, ends * 3))
    }

    #[wasm_bindgen(js_name = triangleNeighborsOnGpu)]
    pub async fn triangle_neighbors_on_gpu(&self, mesh: &MeshHandle) -> Result<GpuArrays> {
        let shape = mesh.shape()?;
        let corners = shape.mesh.triangles().as_flattened();
        let (count, most) = (shape.mesh.vertex_count() as u32, corners.len() as u32);
        let prepared = self
            .device
            .prepare_adjacency(count, shape.mesh.triangles(), most);
        let mut prepared = prepared.await.map_err(err)?;
        let mut running = prepared.compute_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let edges = running.counts().map_err(err)?.0;
        let (pairs, starts, faces) = running.buffers().map_err(err)?;
        let length = mesh.mesh.triangle_count() * 3;
        let values = self.words(&vec![NONE; length]);
        let source: Vec<_> = (0..most / 3).map(|t| shape.source(t)).collect();
        let (corners, source) = (self.words(corners), self.words(&source));
        self.run(
            self.shader(Shader::Across),
            edges,
            &[edges],
            &[pairs, starts, faces, &corners, &source, &values],
        );
        Ok(GpuArrays::new().with("values", "i32", values, length))
    }

    /// Two rings of a mesh whose vertices have no doubles.
    #[wasm_bindgen(js_name = neighborsOnGpu)]
    pub async fn neighbors_on_gpu(&self, mesh: &MeshHandle) -> Result<Option<GpuArrays>> {
        let shape = &mesh.shape()?.mesh;
        let own = mesh.joined_vertices()?;
        let count = own.len();
        if count != shape.vertex_count() || (0..).zip(&own).any(|(v, &joined)| v != joined) {
            return Ok(None);
        }
        let index = VertexNeighborhoodIndex::new(shape, NeighborhoodLimits::default());
        let index = index.map_err(err)?;
        let options = self.two_rings(&index)?;
        let prepared = self.device.prepare_vertex_neighborhoods(&index, options);
        let mut prepared = prepared.await.map_err(err)?;
        let mut running = prepared.compute_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let near = running.output_count().map_err(err)? as usize;
        let (from, ids) = running.buffers().map_err(err)?;
        let [starts, vertices] = [count + 1, near].map(|n| self.empty(n));
        self.gather(from, &starts, count + 1, layout(1, 1, 0), None);
        self.gather(ids, &vertices, near, layout(1, 1, 0), None);
        // `read` tells the first ring from the second with it.
        let centers = 0..count as u32;
        let ring = centers.map(|v| index.adjacent_vertices(v).unwrap_or(&[]).to_vec());
        let ring: Vec<_> = ring.collect();
        let sizes: Vec<_> = ring.iter().map(|near| near.len() as u32).collect();
        Ok(Some(
            GpuArrays::new()
                .field("ringSizes", u32s(&sizes))
                .field("ring", u32s(&ring.concat()))
                .with("offsets", "u32", starts, count + 1)
                .with("vertices", "u32", vertices, near),
        ))
    }

    /// The report in fields. `values` holds area and volume, each as two
    /// numbers to add, for more digits.
    #[wasm_bindgen(js_name = inspectOnGpu)]
    pub async fn inspect_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
    ) -> Result<GpuArrays> {
        let numbers = self.inspect(mesh, cache).await?;
        let measure = cache.measure.get().expect("made by inspect");
        let mut measure = measure.borrow_mut();
        let mut running = measure.measure_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let values = self.empty(4);
        self.gather(running.buffer(), &values, 4, layout(1, 1, 0), None);
        Ok(GpuArrays::new()
            .field("numbers", numbers)
            .with("values", "f32", values, 4))
    }

    /// Pairs of triangles. `None` when the CPU had to decide, or when flat
    /// triangles shift the numbers.
    #[wasm_bindgen(js_name = collisionsOnGpu)]
    pub async fn collisions_on_gpu(
        &self,
        a: &MeshHandle,
        matrix_a: Vec<f32>,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let options = Settings(&settings).collision()?;
        for mesh in [a, b] {
            if mesh.shape()?.mesh.triangle_count() != mesh.mesh.triangle_count() {
                return Ok(None);
            }
        }
        let (first, second) = (a.collider()?, b.collider()?);
        let query = self.device.prepare_collision(&first, &second);
        let mut query = query.map_err(err)?;
        let first = first.instance(matrix(&matrix_a)?).map_err(err)?;
        let second = second.instance(matrix(&matrix_b)?).map_err(err)?;
        let pairs = query.colliding_pairs_resident(first, second, options);
        let CollisionPairOutput::Resident(pairs) = pairs.await.map_err(err)? else {
            return Ok(None);
        };
        let count = pairs.len() as usize;
        let values = self.empty(count * 2);
        self.gather(pairs.buffer(), &values, count, layout(2, 2, 0), None);
        Ok(Some(GpuArrays::new().with(
            "values",
            "u32",
            values,
            count * 2,
        )))
    }

    /// The matrix, column after column.
    #[wasm_bindgen(js_name = alignOnGpu)]
    pub async fn align_on_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f32>,
        method: String,
        initial: Vec<f32>,
        iterations: u32,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        let query = cache.surface(&self.device, &mesh.mesh)?;
        let points = points_of(&points)?;
        let pose = self.empty(16);
        let keep = |state: &wgpu::Buffer, scaled: bool| {
            let shader = self.shader(Shader::Pose);
            self.run(shader, 1, &[1, scaled.into()], &[state, &pose]);
        };
        let (rounds, scale, rms, end) = match method.as_str() {
            "points" => {
                let options = settings.icp(&initial, iterations)?;
                let mut fit = query.prepare_rigid_icp(&points, options).map_err(err)?;
                let mut run = fit.submit_resident().map_err(err)?;
                run.wait().await.map_err(err)?;
                keep(run.state_buffer(), false);
                let found = run.download().await.map_err(err)?;
                let report = &found.report;
                let rms = report.final_root_mean_square_error;
                (report.iterations.len(), 1.0, rms, report.termination)
            }
            "planes" => {
                let options = settings.planes(&initial, iterations)?;
                let normals = mesh.mesh.attributes().normals.as_deref();
                let fit = query.prepare_point_to_plane_icp(normals, &points, options);
                let mut fit = fit.map_err(err)?;
                let mut run = fit.submit_resident().map_err(err)?;
                run.wait().await.map_err(err)?;
                keep(run.state_buffer(), false);
                let found = run.download().await.map_err(err)?;
                let rms = found.final_root_mean_square_plane_error;
                (found.iterations.len(), 1.0, rms, found.termination)
            }
            "scaled" => {
                let options = similarity_options(&settings, &initial, iterations)?;
                let fit = query.prepare_similarity_icp(&points, options);
                let mut fit = fit.map_err(err)?;
                let mut run = fit.submit_resident().map_err(err)?;
                run.wait().await.map_err(err)?;
                keep(run.state_buffer(), true);
                let found = run.download().await.map_err(err)?;
                let report = &found.report;
                let rms = report.final_root_mean_square_error;
                let rounds = report.iterations.len();
                (rounds, report.final_scale, rms, report.termination)
            }
            _ => return Err(err("the method must be points, planes or scaled")),
        };
        Ok(GpuArrays::new()
            .field("iterations", rounds as u32)
            .field("scale", scale)
            .field("rms", rms)
            .field("converged", end != IcpTermination::MaximumIterations)
            .with("matrix", "f32", pose, 16))
    }

    /// The bytes of a file, for meshes of positions and triangles only.
    #[wasm_bindgen(js_name = plyOnGpu)]
    pub async fn ply_on_gpu(&self, mesh: &MeshHandle) -> Result<Option<GpuArrays>> {
        let exporter = self.exporter().await?;
        let options = MeshExportOptions {
            limits: crate::host::file_limits(),
        };
        let file = exporter.try_export_position_only(&mesh.mesh, options);
        let Some(file) = file.await.map_err(err)? else {
            return Ok(None);
        };
        let length = file.byte_len();
        let words = length.div_ceil(4);
        let bytes = self.empty(words);
        self.gather(file.buffer(), &bytes, words, layout(1, 1, 0), None);
        Ok(Some(GpuArrays::new().with("bytes", "u8", bytes, length)))
    }
}

/// Point clouds and boxes.
#[wasm_bindgen]
impl GpuMeshEngine {
    #[wasm_bindgen(js_name = downsampleOnGpu)]
    pub async fn downsample_on_gpu(
        &self,
        points: Vec<f32>,
        size: f64,
        settings: Value,
    ) -> Result<GpuArrays> {
        let options = Settings(&settings).voxels(size)?;
        let points = points_of(&points)?;
        let mut prepared = self.device.prepare_voxel_downsample(&points).map_err(err)?;
        let mut running = prepared.downsample_resident(options).map_err(err)?;
        let count = running.wait_retain().await.map_err(err)?;
        let from = running.points_buffer().map_err(err)?;
        let map = running.source_to_output_buffer().map_err(err)?;
        Ok(self.reduced(from, count, map, points.len()))
    }

    #[wasm_bindgen(js_name = uniquePointsOnGpu)]
    pub async fn unique_points_on_gpu(
        &self,
        points: Vec<f32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let points = points_of(&points)?;
        let settings = Settings(&settings);
        settings.refuse(&["normalAngle"])?;
        let (normals, options) = settings.duplicates(points.len())?;
        let prepared = self
            .device
            .prepare_duplicate_consolidation(&points, normals.as_deref());
        let mut prepared = prepared.map_err(err)?;
        let mut running = prepared.consolidate_resident(options).map_err(err)?;
        let count = running.wait_retain().await.map_err(err)?;
        let from = running.points_buffer().map_err(err)?;
        let map = running.source_to_output_buffer().map_err(err)?;
        Ok(self.reduced(from, count, map, points.len()))
    }

    #[wasm_bindgen(js_name = outliersOnGpu)]
    pub async fn outliers_on_gpu(
        &self,
        points: Vec<f32>,
        count: u32,
        deviations: f64,
        settings: Value,
    ) -> Result<GpuArrays> {
        Settings(&settings).refuse(&["limits"])?;
        let cloud = cloud(&points)?;
        let query = self.device.prepare_point_cloud_query(&cloud).map_err(err)?;
        let scores = query.prepare_statistical_outliers(&cloud, count as usize);
        let mut classifier = scores.map_err(err)?.into_classifier().map_err(err)?;
        let found = classifier.classify_resident(deviations).await;
        let found = found.map_err(err)?;
        let count = found.outlier_count();
        let values = self.empty(count);
        let from = found.outliers_buffer();
        self.gather(from, &values, count, layout(1, 1, 0), None);
        Ok(GpuArrays::new().with("values", "u32", values, count))
    }

    /// Centre, three axes and half the size along each: 15 numbers.
    #[wasm_bindgen(js_name = orientedBoxOnGpu)]
    pub async fn oriented_box_on_gpu(
        &self,
        points: Vec<f32>,
        tight: bool,
        settings: Value,
    ) -> Result<Option<GpuArrays>> {
        let method = Settings(&settings).box_method(tight)?;
        let bounds = PreparedOrientedBounds::from_points(&cells(&points)?).map_err(err)?;
        let prepared = bounds.prepare_solid_bounds_gpu(method, &self.device);
        let Some(prepared) = prepared.await.map_err(err)? else {
            return Ok(None);
        };
        let running = prepared.submit().map_err(err)?;
        let found = running.read().await.map_err(err)?;
        let values = self.empty(15);
        let row = layout(15, 30, 0).mode(Mode::FromF64);
        self.gather(running.buffer(), &values, 1, row, None);
        let fields = box_reply(found.center, found.axes, found.half_extents);
        Ok(Some(
            GpuArrays::new()
                .field("box", fields)
                .with("values", "f32", values, 15),
        ))
    }
}

impl GpuMeshEngine {
    /// Behind the plane, then in front of it.
    pub(super) fn sides_of(
        &self,
        split: &GpuSplitMeshPair,
        counts: [[u32; 2]; 2],
    ) -> [Option<GpuArrays>; 2] {
        [0, 1].map(|side| {
            let [vertices, triangles] = counts[side].map(|n| n as usize);
            let from = &split.sides()[side];
            (triangles > 0).then(|| {
                let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
                let row = layout(3, 4, 0);
                self.gather(&from.positions, &positions, vertices, row, None);
                self.gather(&from.triangles, &indices, triangles, row, None);
                GpuArrays::new()
                    .with("positions", "f32", positions, vertices * 3)
                    .with("indices", "u32", indices, triangles * 3)
            })
        })
    }

    fn reduced(
        &self,
        from: &wgpu::Buffer,
        count: usize,
        map: &wgpu::Buffer,
        sources: usize,
    ) -> GpuArrays {
        let [points, indices] = [count * 3, sources].map(|n| self.empty(n));
        self.gather(from, &points, count, layout(3, 3, 0), None);
        self.gather(map, &indices, sources, layout(1, 1, 0), None);
        GpuArrays::new()
            .with("points", "f32", points, count * 3)
            .with("indices", "u32", indices, sources)
    }

    /// Copies a few words back.
    pub(super) async fn read_words(
        &self,
        source: &wgpu::Buffer,
        first: u64,
        count: u64,
    ) -> Result<Vec<u32>> {
        read_words(&self.device, source, first, count).await
    }
}

pub(crate) async fn read_words(
    gpu: &GpuMeshDevice,
    source: &wgpu::Buffer,
    first: u64,
    count: u64,
) -> Result<Vec<u32>> {
    let device = gpu.preview_device();
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Crater counts"),
        size: count * 4,
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, first * 4, &copy, 0, count * 4);
    gpu.preview_queue().submit([encoder.finish()]);
    crate::host::mapped(device, &copy).await?;
    let bytes = copy.get_mapped_range(..).map_err(err)?;
    let words = bytes.chunks_exact(4);
    Ok(words
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

fn channel_lists(mesh: &Mesh) -> Vec<(&'static str, usize, &[f32])> {
    let own = mesh.attributes();
    [
        ("normals", 3, own.normals.as_ref().map(|v| v.as_flattened())),
        (
            "tangents",
            4,
            own.tangents.as_ref().map(|v| v.as_flattened()),
        ),
        (
            "uvs",
            2,
            own.tex_coords_0.as_ref().map(|v| v.as_flattened()),
        ),
        ("colors", 4, own.colors_0.as_ref().map(|v| v.as_flattened())),
    ]
    .into_iter()
    .filter_map(|(name, size, values)| Some((name, size, values?)))
    .collect()
}
