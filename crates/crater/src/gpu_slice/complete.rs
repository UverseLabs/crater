use super::*;
use wgpu::util::DeviceExt;

/// An owned GPU buffer containing the complete exact result of a certified, closed plane contour.
/// It stays valid when the prepared slicer is reused. Every segment crosses one source face.
/// There are no junctions, tangent contacts, coplanar triangles or on-contour edges.
pub struct GpuClosedPlaneContour {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
    points: u32,
    paths: u32,
}

impl GpuClosedPlaneContour {
    /// Device that owns the contour, for binding its buffer in subsequent work.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }

    /// Point and segment count (equal for this class of graph).
    pub fn point_count(&self) -> u32 {
        self.points
    }

    /// Number of closed trails, in the same order as in the host result.
    pub fn polyline_count(&self) -> u32 {
        self.paths
    }

    /// Complete storage buffer of native-endian u32 words. Let N be the point count.
    /// The eight-word header contains zero, N, N, polyline count, positive triangles,
    /// negative triangles, zero, zero. Each of the N point records has eight words:
    /// binary64 x, y, z (high word first), then the two source vertex IDs.
    /// The N three-word segment records hold their two point IDs and source triangle ID.
    /// Next are N two-word slots for trail descriptors (segment offset, segment count).
    /// The first polyline_count slots are used. The next 2N words hold the concatenated
    /// trail point IDs, including each closing point. The final N words hold the trail
    /// segment IDs. Trail k starts at segment offset + k in the point ID array.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Copies the packed result from the GPU. All geometry and trail ordering are already present.
    pub async fn read_words(&self) -> GpuMeshAssetResult<Vec<u32>> {
        let device = self.device.raw_device();
        let size = self.buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plane contour download"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
        let submitted = self.device.raw_queue().submit([encoder.finish()]);
        read_words(&self.device, &staging, 0, size, Some(submitted)).await
    }
}

impl GpuPreparedPlaneSlicer {
    /// Constructs a complete, fenced result on the GPU for a slice consisting exclusively of
    /// certified crossing triangles linked into closed trails, or an empty contour.
    /// Returns None if the filter is inconclusive, topology needs unsupported capacity,
    /// or a graph vertex has degree other than two. Device limits and invalid options
    /// return an error. Call slice_resident().download()
    /// for the general case. Only small completion headers are read by this method.
    pub async fn try_slice_closed_resident(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
    ) -> Result<Option<GpuClosedPlaneContour>, GpuSliceError> {
        let n = loop {
            let Some(submitted) = self.submit_slice(asset, plane, options, false, false, true)?
            else {
                return Ok(None);
            };
            let topology = self.topology.as_ref().expect("submitted topology");
            let [active, negative, flags, points] = read_with(
                &self.device,
                &topology.readback,
                0,
                HEADER,
                Some(submitted.submission),
                |words| [words[0], words[1], words[2], words[3]],
            )
            .await?;
            if active as usize > self.triangle_count
                || negative as usize > self.triangle_count - active as usize
            {
                return Err(GpuMeshAssetError::Execution(
                    "plane slice counts exceed triangle count".into(),
                )
                .into());
            }
            self.expected_active = active as usize;
            if flags & 2 != 0
                && active as usize <= MAX_TOPOLOGY_CAPACITY / 2
                && active as usize * 2 > topology.capacity
            {
                continue;
            }
            if flags != 0 || points != active {
                return Ok(None);
            }
            break points;
        };
        let device = self.device.raw_device();
        let size = (8 + 16 * u64::from(n)) * 4;
        let limit = self
            .device
            .raw_limits()
            .max_storage_buffer_binding_size
            .min(device.limits().max_buffer_size);
        if size > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "complete closed plane contour",
                required: size,
                limit,
            }
            .into());
        }
        let pipelines = self.device.slice_pipelines(2, |device| {
            let geometry = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("exact plane contour coordinates"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("../shaders/gpu_softf64.wgsl"),
                        "\n",
                        include_str!("../shaders/gpu_slice_coordinates.wgsl")
                    )
                    .into(),
                ),
            });
            let link = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ordered plane contour cycles"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../shaders/gpu_slice_link_cycles.wgsl").into(),
                ),
            });
            vec![
                compute_pipeline(device, &geometry, "emit_coordinates"),
                compute_pipeline(device, &link, "link_cycles"),
            ]
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("complete closed plane contour"),
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("closed plane contour incidence and visited"),
            size: (12 * u64::from(n)).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut words = [0u32; 12];
        for (pair, v) in words[..8]
            .chunks_exact_mut(2)
            .zip(plane.normal().into_iter().chain([plane.offset()]))
        {
            let bits = v.to_bits();
            pair.copy_from_slice(&[(bits >> 32) as u32, bits as u32]);
        }
        words[8..11].copy_from_slice(&[n, self.triangle_count as u32, self.vertex_count as u32]);
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exact plane contour parameters"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let topology = self.topology.as_ref().expect("submitted topology");
        let coordinates = build_pass(
            device,
            &pipelines[0],
            vec![
                (0, self.positions.as_entire_binding()),
                (1, topology.point_records.as_entire_binding()),
                (2, buffer.as_entire_binding()),
                (3, params.as_entire_binding()),
            ],
            dispatch(self.device.raw_limits(), (n as usize).div_ceil(64))?,
        );
        let link = build_pass(
            device,
            &pipelines[1],
            vec![
                (0, buffer.as_entire_binding()),
                (1, scratch.as_entire_binding()),
                (2, params.as_entire_binding()),
            ],
            (1, 1),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.negative_count, 0, &buffer, 20, 4);
        if n > 0 {
            encoder.copy_buffer_to_buffer(
                &topology.segment_records,
                0,
                &buffer,
                (8 + 8 * u64::from(n)) * 4,
                12 * u64::from(n),
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in [&coordinates, &link] {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&buffer, 0, &self.readback, 0, HEADER);
        let submitted = self.device.raw_queue().submit([encoder.finish()]);
        let [flag, points, segments, paths] = read_with(
            &self.device,
            &self.readback,
            0,
            HEADER,
            Some(submitted),
            |w| [w[0], w[1], w[2], w[3]],
        )
        .await?;
        if flag != 0 || points != n || segments != n || (n > 0 && paths == 0) {
            return Ok(None);
        }
        Ok(Some(GpuClosedPlaneContour {
            device: self.device.clone(),
            buffer,
            points,
            paths,
        }))
    }
}
