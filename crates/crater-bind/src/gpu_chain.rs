//! Operations on a mesh that is only on the GPU, such as a kept result. It
//! goes into the next operation from there, and the CPU never sees it.
use crater::gpu_resident_mesh::GpuResidentMesh;

use super::*;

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
        let count = mesh.find("indices").map_or(0, |i| i.3);
        let values = self.empty(count);
        self.gather(&normals, &values, count / 3, layout(3, 4, 0), None);
        Ok(GpuArrays::new().with("values", "f32", values, count))
    }
}
