use super::{Pass, buffer, map, readback_buffer};
use crate::{
    gpu_asset::{GpuMeshAsset, GpuMeshAssetResult, GpuMeshDevice},
    slice::{
        SliceDiagnostics, SlicePoint, SlicePointSource, SlicePolyline, SliceResult, SliceSegment,
        SliceSegmentKind,
    },
};

/// Storage for the ordered contour of a certified regular cut.
/// Points have eight u32 words (two vertex IDs, then high/low binary64 xyz);
/// segments have four (two point IDs, source triangle, padding). Each trail
/// entry is (point, outgoing segment), with u32::MAX on its closing point.
/// Each path is (first trail entry, number of entries).
pub struct GpuSplitContourBuffers {
    pub points: wgpu::Buffer,
    pub segments: wgpu::Buffer,
    pub trail: wgpu::Buffer,
    pub paths: wgpu::Buffer,
    /// (status, positive, negative, crossing, points, segments, paths, trail entries).
    pub metadata: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    visited: wgpu::Buffer,
}

impl GpuSplitContourBuffers {
    pub(super) fn prepare(
        device: &GpuMeshDevice,
        asset: &GpuMeshAsset,
        shader: &wgpu::ShaderModule,
        edge_ids: &wgpu::Buffer,
        distances: &wgpu::Buffer,
    ) -> GpuMeshAssetResult<(Self, Vec<Pass>)> {
        let e = asset.incidence().edges().len();
        let f = asset.triangle_count();
        let capacity = e.min(
            (16 * (f as f64).sqrt().ceil() as usize)
                .next_power_of_two()
                .max(1024),
        );
        let make = |name, bytes| buffer(device.raw_device(), name, bytes);
        let output = Self {
            points: make("split contour points", capacity as u64 * 32),
            segments: make("split contour segments", capacity as u64 * 16),
            trail: make("split contour trail", capacity as u64 * 16),
            paths: make("split contour paths", capacity as u64 * 8),
            metadata: make("split contour counts and diagnostics", 32),
            neighbors: make("split contour neighbors", capacity as u64 * 8),
            visited: make("split contour visited", capacity as u64 * 4),
        };
        let links = make("split source edge contour links", e as u64 * 16);
        let groups = make(
            "split contour group prefixes",
            (e.div_ceil(128) as u64 + 1) * 8,
        );
        let de = super::dispatch(device.raw_limits(), e.div_ceil(128))?;
        let df = super::dispatch(device.raw_limits(), f.div_ceil(128))?;
        let dc = super::dispatch(device.raw_limits(), capacity.div_ceil(128))?;
        let specs: &[(&str, &[u32], (u32, u32))] = &[
            ("graph_diagnostics", &[1, 3, 16], df),
            ("graph_offsets", &[1, 2, 3, 12, 13, 14, 15, 16], de),
            ("graph_scan", &[1, 15, 16, 17], (1, 1)),
            ("graph_points", &[0, 3, 12, 13, 14, 15, 16, 17], de),
            ("graph_segments", &[12, 13, 14, 15, 16, 18], de),
            ("graph_neighbors", &[16, 18, 19], dc),
            ("graph_trails", &[16, 18, 19, 20, 21, 22], (1, 1)),
        ];
        let mut passes = Vec::with_capacity(specs.len());
        for &(name, used, dispatch) in specs {
            let pipeline =
                device
                    .raw_device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: None,
                        module: shader,
                        entry_point: Some(name),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            let entries: Vec<_> = used
                .iter()
                .map(|&binding| {
                    let buffer = match binding {
                        0 => asset.position_buffer(),
                        1 => asset.triangle_buffer(),
                        2 => edge_ids,
                        3 => distances,
                        12 => asset.edge_buffer(),
                        13 => asset.edge_incident_buffer(),
                        14 => &links,
                        15 => &groups,
                        16 => &output.metadata,
                        17 => &output.points,
                        18 => &output.segments,
                        19 => &output.neighbors,
                        20 => &output.visited,
                        21 => &output.trail,
                        22 => &output.paths,
                        _ => unreachable!(),
                    };
                    wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    }
                })
                .collect();
            let bind_group = device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(name),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
            passes.push(Pass {
                pipeline,
                bind_group,
                dispatch,
            });
        }
        Ok((output, passes))
    }
    pub(super) fn encode(&self, cmd: &mut wgpu::CommandEncoder, steps: &[Pass]) {
        for buf in [&self.metadata, &self.neighbors, &self.visited] {
            cmd.clear_buffer(buf, 0, None);
        }
        let mut pass = cmd.begin_compute_pass(&Default::default());
        for step in steps {
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind_group, &[]);
            pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
        }
    }
    pub(super) async fn download(
        &self,
        device: &GpuMeshDevice,
        m: [u32; 8],
    ) -> GpuMeshAssetResult<SliceResult> {
        let mut result = SliceResult {
            points: Vec::new(),
            segments: Vec::new(),
            polylines: Vec::new(),
            junctions: Vec::new(),
            tangents: Vec::new(),
            coplanar_triangles: Vec::new(),
            on_contour_edges: Vec::new(),
            diagnostics: SliceDiagnostics {
                positive_triangles: m[1] as usize,
                negative_triangles: m[2] as usize,
                crossing_triangles: m[3] as usize,
                ..Default::default()
            },
        };
        let sizes = [
            u64::from(m[4]) * 32,
            u64::from(m[5]) * 16,
            u64::from(m[6]) * 8,
            u64::from(m[7]) * 8,
        ];
        let bytes = sizes.iter().sum();
        if bytes == 0 {
            return Ok(result);
        }
        let staging = readback_buffer(
            device.raw_device(),
            "complete split contour download",
            bytes,
        );
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        let mut offset = 0;
        for (src, size) in [&self.points, &self.segments, &self.paths, &self.trail]
            .into_iter()
            .zip(sizes)
        {
            if size > 0 {
                encoder.copy_buffer_to_buffer(src, 0, &staging, offset, size);
            }
            offset += size;
        }
        let sub = device.raw_queue().submit([encoder.finish()]);
        let view = map(device, &staging, bytes, Some(sub)).await?;
        let words: &[u32] = bytemuck::cast_slice(&view[..]);
        let (points, remaining) = words.split_at(m[4] as usize * 8);
        let (segs, remaining) = remaining.split_at(m[5] as usize * 4);
        let (paths, trail) = remaining.split_at(m[6] as usize * 2);
        for p in points.chunks_exact(8) {
            let position = std::array::from_fn(|i| {
                f64::from_bits((u64::from(p[2 + i * 2]) << 32) | u64::from(p[3 + i * 2]))
            });
            result.points.push(SlicePoint {
                position,
                source: SlicePointSource::Edge {
                    vertices: [p[0], p[1]],
                },
            });
        }
        for s in segs.chunks_exact(4) {
            result.segments.push(SliceSegment {
                points: [s[0], s[1]],
                source_triangles: vec![s[2]],
                kind: SliceSegmentKind::Crossing,
            });
        }
        for p in paths.chunks_exact(2) {
            let entries = &trail[p[0] as usize * 2..(p[0] + p[1]) as usize * 2];
            result.polylines.push(SlicePolyline {
                points: entries.iter().step_by(2).copied().collect(),
                segments: entries
                    .iter()
                    .skip(1)
                    .step_by(2)
                    .take(p[1] as usize - 1)
                    .copied()
                    .collect(),
                closed: true,
            });
        }
        drop(view);
        staging.unmap();
        Ok(result)
    }
}
