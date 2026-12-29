//! Operations on a mesh that is only on the GPU, such as a kept result. It
//! goes into the next operation from there, and the CPU never sees it.
use crater::gpu_resident_mesh::GpuResidentMesh;

use super::*;
use crate::split_options;

impl GpuArrays {
    fn find(&self, name: &str) -> Option<&(&'static str, &'static str, wgpu::Buffer, usize)> {
        self.arrays.iter().find(|array| array.0 == name)
    }
}

impl GpuMeshEngine {
    async fn resident(&self, mesh: &GpuArrays) -> Result<GpuResidentMesh> {
        let (Some(positions), Some(indices)) = (mesh.find("positions"), mesh.find("indices"))
        else {
            return Err(Error::new("this result is no mesh"));
        };
        let count = |length: usize| u32::try_from(length / 3).map_err(err);
        let prepared = self.device.prepare_resident_mesh(
            &positions.2,
            count(positions.3)?,
            &indices.2,
            count(indices.3)?,
        );
        prepared.await.map_err(err)
    }

    /// A second buffer with the same content, because each result frees its own.
    fn twin(&self, buffer: &wgpu::Buffer, length: usize) -> wgpu::Buffer {
        let target = self.empty(length);
        let mut encoder = self
            .wgpu_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &target, 0, length as u64 * 4);
        self.device.preview_queue().submit([encoder.finish()]);
        target
    }

    pub async fn smooth_kept(
        &self,
        mesh: &GpuArrays,
        iterations: u32,
        keep_volume: bool,
        settings: &Value,
    ) -> Result<GpuArrays> {
        let options = Settings(settings).smoothing(iterations, keep_volume)?;
        let own = self.resident(mesh).await?;
        let mut smoothing = own.prepare_smoothing().map_err(err)?;
        let running = smoothing.smooth_resident(options).map_err(err)?;
        let normals = mesh.find("normals");
        let moved = own.moved(running.buffer(), normals.map(|n| &n.2));
        let (positions, turned) = moved.await.map_err(err)?;
        running.wait().await.map_err(err)?;
        let count = mesh.find("positions").map_or(0, |p| p.3);
        let mut arrays = GpuArrays::new().with("positions", "f32", positions, count);
        if let Some(turned) = turned {
            arrays = arrays.with("normals", "f32", turned, count);
        }
        let stays = |name: &str| !["positions", "normals", "tangents"].contains(&name);
        for (name, kind, buffer, length) in mesh.arrays.iter().filter(|a| stays(a.0)) {
            arrays = arrays.with(name, kind, self.twin(buffer, *length), *length);
        }
        Ok(arrays)
    }

    pub async fn vertex_normals_kept(
        &self,
        mesh: &GpuArrays,
        settings: &Value,
    ) -> Result<GpuArrays> {
        let weights = Settings(settings).normal_weights()?;
        let own = self.resident(mesh).await?;
        let normals = own.vertex_normals(weights).await.map_err(err)?;
        let count = mesh.find("positions").map_or(0, |p| p.3);
        Ok(GpuArrays::new().with("values", "f32", normals, count))
    }

    pub async fn face_normals_kept(&self, mesh: &GpuArrays) -> Result<GpuArrays> {
        let own = self.resident(mesh).await?;
        let normals = own.face_normals().await.map_err(err)?;
        let (values, count) = self.of_triangles(mesh, &own, &normals, layout(3, 4, 0), 0);
        Ok(GpuArrays::new().with("values", "f32", values, count))
    }

    /// One row for each triangle of `mesh` from one for each of `own`, which
    /// has no triangle that is a line or a point.
    fn of_triangles(
        &self,
        mesh: &GpuArrays,
        own: &GpuResidentMesh,
        source: &wgpu::Buffer,
        layout: Layout,
        missing: u32,
    ) -> (wgpu::Buffer, usize) {
        let count = mesh.find("indices").map_or(0, |i| i.3) / 3;
        let length = count * layout.components as usize;
        let target = match own.triangle_places() {
            Some(_) if missing != 0 => self.words(&vec![missing; length]),
            _ => self.empty(length),
        };
        self.gather(source, &target, count, layout, own.triangle_places());
        (target, length)
    }

    pub async fn components_kept(&self, mesh: &GpuArrays, settings: &Value) -> Result<GpuArrays> {
        let connected = Settings(settings).connectivity()?;
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let mut components = edges.prepare_components(connected).map_err(err)?;
        let mut running = components.analyze_resident().map_err(err)?;
        let count = running.wait_retain().await.map_err(err)?;
        let labels = running.labels_buffer();
        let (values, length) = self.of_triangles(mesh, &own, labels, layout(1, 1, 0), NONE);
        Ok(GpuArrays::new()
            .field("count", count)
            .with("labels", "i32", values, length))
    }

    /// Both ends of so many edges, given as `stride` numbers each with the two
    /// vertices first.
    fn ends_of(
        &self,
        own: &GpuResidentMesh,
        edges: &wgpu::Buffer,
        count: usize,
        stride: u32,
    ) -> GpuArrays {
        let [pairs, values] = [2, 6].map(|n| self.empty(count * n));
        self.gather(edges, &pairs, count, layout(2, stride, 0), None);
        let (row, positions) = (layout(3, 4, 0), own.position_buffer());
        self.gather(positions, &values, count * 2, row, Some(&pairs));
        GpuArrays::new().with("values", "f32", values, count * 6)
    }

    pub async fn edges_kept(&self, mesh: &GpuArrays) -> Result<GpuArrays> {
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let count = edges.count() as usize;
        Ok(self.ends_of(&own, edges.buffer(), count, 4))
    }

    pub async fn sharp_edges_kept(&self, mesh: &GpuArrays, angle: f64) -> Result<GpuArrays> {
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let mut creases = edges.prepare_creases().map_err(err)?;
        let mut running = creases.extract_resident(angle.to_radians()).map_err(err)?;
        let count = running.wait_retain().await.map_err(err)? as usize;
        Ok(self.ends_of(&own, running.buffer(), count, 2))
    }

    pub async fn triangle_neighbors_kept(&self, mesh: &GpuArrays) -> Result<GpuArrays> {
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let mut across = edges.neighbors().map_err(err)?;
        if let Some(origins) = own.triangle_origins() {
            // The numbers of the source, and none where there is none.
            let length = own.triangle_count() as usize * 3;
            let renamed = self.words(&vec![NONE; length]);
            self.gather(origins, &renamed, length, layout(1, 1, 0), Some(&across));
            across = renamed;
        }
        let (values, length) = self.of_triangles(mesh, &own, &across, layout(3, 3, 0), NONE);
        Ok(GpuArrays::new().with("values", "i32", values, length))
    }

    pub async fn curvature_kept(&self, mesh: &GpuArrays, settings: &Value) -> Result<GpuArrays> {
        let settings = Settings(settings);
        let options = settings.curvature()?;
        if settings.flag("details")? == Some(true) {
            return Err(Error::new(
                "details need the mesh on the CPU. Copy it first with .numpy()",
            ));
        }
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let mut curvature = edges.prepare_curvature(options).map_err(err)?;
        let running = curvature.analyze_resident().map_err(err)?;
        let count = mesh.find("positions").map_or(0, |p| p.3) / 3;
        let mut arrays = GpuArrays::new();
        for (name, word, flag) in CURVATURES {
            let row = layout(1, 16, word).mode(Mode::Flagged(13, flag));
            let values = self.words(&vec![NAN; count]);
            let map = Some(own.joined_vertices());
            self.gather(running.buffer(), &values, count, row, map);
            arrays = arrays.with(name, "f32", values, count);
        }
        running.wait().await.map_err(err)?;
        Ok(arrays)
    }

    /// Front and back.
    pub async fn split_kept(
        &self,
        mesh: &GpuArrays,
        point: &[f64],
        normal: &[f64],
        settings: &Value,
    ) -> Result<[Option<GpuArrays>; 2]> {
        let options = split_options(false, &Settings(settings))?;
        let plane = crate::plane(point, normal)?;
        if mesh.arrays.len() > 2 {
            return Err(Error::new(
                "split takes a GpuMesh with nothing but positions, and this one has more. \
                 Copy it first with .numpy()",
            ));
        }
        let own = self.resident(mesh).await?;
        let edges = own.edges().await.map_err(err)?;
        let mut prepared = edges.prepare_split().map_err(err)?;
        let on_cpu = || {
            Error::new(
                "only the CPU can split here, because the plane touches the mesh without \
                 cutting it cleanly, or the mesh is open there. Copy it first with .numpy()",
            )
        };
        let mut split = prepared
            .split(plane, options)
            .map_err(err)?
            .ok_or_else(on_cpu)?;
        let counts = split.wait_retain().await.map_err(err)?.ok_or_else(on_cpu)?;
        let [back, front] = self.sides_of(&split, counts);
        Ok([front, back])
    }
}
