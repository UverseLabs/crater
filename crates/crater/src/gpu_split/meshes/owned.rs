use super::{
    GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice, GpuSplitMeshPair, buffer, map,
    readback_buffer,
};

/// A complete, independently retained, uncapped regular plane split. All fields
/// originate in device storage. The prepared splitter may immediately be reused.
pub struct GpuOwnedPlaneSplit {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
}

impl GpuOwnedPlaneSplit {
    /// The device on which the split can be consumed by another compute pass.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }

    /// Packed u32 words. First come two (vertex, triangle) counts, negative
    /// then positive, followed by eight contour metadata words (status=0,
    /// positive, negative, crossing, points, segments, paths, trail entries).
    /// Each side then has four words per vertex (f32 xyz and padding) and
    /// four per triangle (indices and source triangle). The remaining arrays
    /// are points (two source vertex IDs and three high/low f64 pairs),
    /// segments (two point IDs, source triangle, padding), paths (trail start,
    /// length), and trail entries (point, outgoing segment; MAX on closure).
    /// All paths are closed. Cap, tangent, coplanar and junction counts are zero.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Downloads the same complete packed layout without consuming the handle.
    pub async fn download(&self) -> GpuMeshAssetResult<Vec<u32>> {
        self.device.check_device()?;
        let n = self.buffer.size();
        let staging = readback_buffer(self.device.raw_device(), "retained plane split readback", n);
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, n);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let view = map(&self.device, &staging, n, Some(submission)).await?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(view.len() / 4)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "retained plane split readback",
            })?;
        words.extend_from_slice(bytemuck::cast_slice(&view));
        drop(view);
        staging.unmap();
        Ok(words)
    }
}

impl GpuSplitMeshPair<'_> {
    /// Certifies the completed split and copies its live records device-to-device.
    /// An uncertifiable contour, including exhaustion of contour scratch, returns
    /// None. A final buffer exceeding the requested or device limit is an error.
    pub async fn retain_owned(
        mut self,
        max_output_bytes: u64,
    ) -> GpuMeshAssetResult<Option<GpuOwnedPlaneSplit>> {
        let Some(counts) = self.wait_retain().await? else {
            return Ok(None);
        };
        let (_, m) = self.lengths.unwrap();
        let p = &self.prepared;
        let regions = [
            (&p.counts, 16),
            (&p.contour.metadata, 32),
            (&p.sides[0].positions, u64::from(counts[0][0]) * 16),
            (&p.sides[0].triangles, u64::from(counts[0][1]) * 16),
            (&p.sides[1].positions, u64::from(counts[1][0]) * 16),
            (&p.sides[1].triangles, u64::from(counts[1][1]) * 16),
            (&p.contour.points, u64::from(m[4]) * 32),
            (&p.contour.segments, u64::from(m[5]) * 16),
            (&p.contour.paths, u64::from(m[6]) * 8),
            (&p.contour.trail, u64::from(m[7]) * 8),
        ];
        if regions.iter().any(|(src, size)| *size > src.size()) {
            return Err(GpuMeshAssetError::Execution(
                "plane split count exceeds source storage".into(),
            ));
        }
        let total = regions.iter().map(|(_, size)| size).sum();
        let limits = p.device.raw_limits();
        for (resource, limit) in [
            ("retained plane split output budget", max_output_bytes),
            (
                "retained plane split storage buffer",
                limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size),
            ),
        ] {
            if total > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: total,
                    limit,
                });
            }
        }
        let device = p.device.raw_device();
        let output = buffer(device, "retained complete plane split", total);
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut offset = 0;
        for (src, size) in regions {
            if size != 0 {
                encoder.copy_buffer_to_buffer(src, 0, &output, offset, size);
                offset += size;
            }
        }
        // Fence the final output copy using only the first count word.
        encoder.copy_buffer_to_buffer(&output, 0, &p.read_counts, 0, 4);
        let submitted = p.device.raw_queue().submit([encoder.finish()]);
        drop(map(&p.device, &p.read_counts, 4, Some(submitted)).await?);
        p.read_counts.unmap();
        Ok(Some(GpuOwnedPlaneSplit {
            device: p.device.clone(),
            buffer: output,
        }))
    }
}
