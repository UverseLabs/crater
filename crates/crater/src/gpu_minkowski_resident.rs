//! Device construction of bounded Minkowski surfaces from two prepared operands.
use super::{
    ConvexHull3dGeometry, ConvexMinkowskiOperation, ConvexMinkowskiOptions, GpuConvexMinkowski,
    GpuMeshAssetError, GpuMinkowskiGeometry, GpuMinkowskiMesh, GpuMinkowskiOperand, GpuResult,
    map_read, prepared_pair_counts, read_words,
};
use crate::gpu_convex::{GpuCompleteResidentHullBuilder, GpuConvexHullError, GpuResidentConvexHull, GpuResidentHullBuilder};
use crate::minkowski::{
    ConvexMinkowskiError, ConvexMinkowskiResult, MinkowskiSourcePair, MinkowskiVertexProvenance,
};
use std::sync::atomic::Ordering;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};

#[path = "gpu_minkowski_owned.rs"]
mod owned;
pub use owned::{GpuMinkowskiReportOutput, GpuOwnedMinkowskiBuilder, GpuOwnedMinkowskiReport};

/// A reusable device hull builder for prepared Minkowski operands. Every
/// successful surface is obtained from a new device pair sum and an exact
/// containment certificate. The full provenance API remains available on
/// [`GpuConvexMinkowski`].
pub struct GpuResidentMinkowskiBuilder<'a> {
    solver: &'a GpuConvexMinkowski,
    hull: GpuResidentHullBuilder,
    kernels: Option<[ComputePipeline; 5]>,
}

fn first_mapped_word(slice: &wgpu::BufferSlice<'_>) -> Result<u32, GpuMeshAssetError> {
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    let word = bytes
        .get(..4)
        .and_then(|p| p.try_into().ok())
        .ok_or_else(|| GpuMeshAssetError::Execution("missing Minkowski status word".into()))?;
    Ok(u32::from_le_bytes(word))
}

struct CertifiedPairs {
    hull: GpuResidentConvexHull,
    ordered: Buffer,
    rejected: Buffer,
    readback: Buffer,
    vertices: usize,
    triangles: usize,
}

impl GpuConvexMinkowski {
    /// Builds the resident pipelines within the same device's validation and allocation scopes.
    pub async fn resident_hull_builder_for_reports(
        &self,
    ) -> Result<GpuResidentMinkowskiBuilder<'_>, GpuMeshAssetError> {
        crate::gpu_convex::checked_gpu_batch(&self.device, "Minkowski resident pipelines", || {
            self.resident_hull_builder()
        })
        .await?
    }

    /// Compile the optional pair generation, ordering and surface conversion
    /// kernels. No input-dependent geometry is consumed during setup.
    pub fn resident_hull_builder(
        &self,
    ) -> Result<GpuResidentMinkowskiBuilder<'_>, GpuMeshAssetError> {
        let hull = GpuResidentHullBuilder::new(&self.device)?;
        let limits = self.device.raw_limits();
        let kernels = if limits.max_bindings_per_bind_group >= 9
            && limits.max_storage_buffers_per_shader_stage >= 4
            && limits.max_compute_invocations_per_workgroup >= 64
            && limits.max_compute_workgroup_size_x >= 64
            && limits.max_uniform_buffer_binding_size >= 32
        {
            let raw = self.device.raw_device();
            let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ordered Minkowski candidate mesh"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_minkowski_device_hull.wgsl").into(),
                ),
            });
            Some(
                [
                    "candidates",
                    "sort_stage",
                    "assign_ranks",
                    "copy_mesh",
                    "support_pairs",
                ]
                .map(|entry| {
                    raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: None,
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                }),
            )
        } else {
            None
        };
        self.device.check_device()?;
        Ok(GpuResidentMinkowskiBuilder {
            solver: self,
            hull,
            kernels,
        })
    }
}

impl GpuResidentMinkowskiBuilder<'_> {
    /// Return the same host geometry and retained mesh as
    /// [`GpuConvexMinkowski::minkowski_geometry_resident`]. Unsupported sizes,
    /// duplicates or inconclusive hull certificates take its regular route.
    pub async fn geometry(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<GpuMinkowskiGeometry> {
        if let Some(mesh) = self
            .try_resident_mesh(left, right, operation, options)
            .await?
        {
            return Ok(GpuMinkowskiGeometry {
                geometry: ConvexHull3dGeometry::Solid(mesh.download().await?),
                resident: Some(mesh),
            });
        }
        self.solver
            .minkowski_geometry_resident(left, right, operation, options)
            .await
    }

    /// Return a completed, independently owned solid mesh when all pair
    /// points and the certified hull are constructed on the device. A
    /// certificate decline is reported as `None`. The geometry-only caller
    /// observes the original operand and Cartesian-pair validation.
    pub async fn try_resident_mesh(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<Option<GpuMinkowskiMesh>> {
        self.solver.check_operands(left, right)?;
        self.solver.last_used_gpu.store(false, Ordering::Relaxed);
        let (_, count) = prepared_pair_counts(&left.prepared, &right.prepared, options)?;
        let Some(result) = self.certified_pairs(left, right, operation, count).await? else {
            return Ok(None);
        };
        let CertifiedPairs {
            hull,
            vertices,
            triangles,
            readback,
            rejected,
            ..
        } = result;
        let raw = self.solver.device.raw_device();
        let kernels = self.kernels.as_ref().expect("certified device pipelines");
        let params = [
            count as u32,
            0,
            0,
            0,
            0,
            0,
            vertices as u32,
            triangles as u32,
        ];
        let positions = self.buffer(
            "Minkowski surface positions",
            16 * vertices,
            Usage::STORAGE | Usage::COPY_SRC | Usage::VERTEX,
        );
        let indices = self.buffer(
            "Minkowski surface indices",
            12 * triangles,
            Usage::STORAGE | Usage::COPY_SRC | Usage::INDEX,
        );
        let mut encoder = raw.create_command_encoder(&Default::default());
        self.dispatch(
            &mut encoder,
            &kernels[3],
            &params,
            &[(6, hull.buffer()), (7, &positions), (8, &indices)],
            vertices.max(triangles),
        );
        // An asynchronous map of the already-certified status word fences
        // output conversion on native and on WebGPU without downloading geometry.
        encoder.copy_buffer_to_buffer(&rejected, 0, &readback, 0, 4);
        let submission = self.solver.device.raw_queue().submit([encoder.finish()]);
        self.solver
            .finish(submission, [map_read(&readback.slice(..))])
            .await?;
        readback.unmap();
        self.solver.device.check_device()?;
        self.solver.last_used_gpu.store(true, Ordering::Relaxed);
        Ok(Some(GpuMinkowskiMesh {
            device: self.solver.device.clone(),
            positions,
            triangles: indices,
            vertex_count: vertices,
            triangle_count: triangles,
        }))
    }

    /// Return the full prepared sum or difference, including canonical source ranks,
    /// original input dispositions, facets and ordered source-pair lists. Tight
    /// output limits and declined certificates use the existing prepared solver.
    pub async fn prepared(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<ConvexMinkowskiResult> {
        self.solver.check_operands(left, right)?;
        self.solver.last_used_gpu.store(false, Ordering::Relaxed);
        let (source_count, count) = prepared_pair_counts(&left.prepared, &right.prepared, options)?;
        // Only start the new path when both output limits necessarily admit
        // every possible result, preserving the incumbent's order of errors.
        if count <= options.limits.maximum_unique_candidates
            && source_count <= options.limits.maximum_output_provenance_pairs
            && let Some(result) = self.certified_pairs(left, right, operation, count).await?
        {
            let pair_ids = self.support_pairs(&result, count).await?;
            let hull = result.hull.materialize().await.map_err(|err| match err {
                GpuConvexHullError::Gpu(gpu) => super::GpuConvexMinkowskiError::from(gpu),
                GpuConvexHullError::Hull(hull) => super::GpuConvexMinkowskiError::from(hull),
            })?;
            let left_groups = left.prepared.point_sources();
            let right_groups = right.prepared.point_sources();
            let mut provenance = Vec::new();
            provenance.try_reserve_exact(result.vertices).map_err(|_| {
                ConvexMinkowskiError::CapacityUnavailable {
                    collection: "output vertex provenance",
                    count: result.vertices,
                }
            })?;
            for (vertex, ordinal) in pair_ids.into_iter().enumerate() {
                let ordinal = ordinal as usize;
                if ordinal >= count {
                    return Err(GpuMeshAssetError::Execution(
                        "invalid Minkowski source pair".into(),
                    )
                    .into());
                }
                let a = &left_groups[ordinal / right_groups.len()];
                let b = &right_groups[ordinal % right_groups.len()];
                let pairs = a.len() * b.len();
                let mut source_pairs = Vec::new();
                source_pairs.try_reserve_exact(pairs).map_err(|_| {
                    ConvexMinkowskiError::CapacityUnavailable {
                        collection: "support source pairs",
                        count: pairs,
                    }
                })?;
                for &left_point in a {
                    source_pairs.extend(b.iter().map(|&right_point| MinkowskiSourcePair {
                        left_point,
                        right_point,
                    }));
                }
                provenance.push(MinkowskiVertexProvenance {
                    output_vertex: vertex as u32,
                    source_pairs,
                });
            }
            self.solver.last_used_gpu.store(true, Ordering::Relaxed);
            return Ok(ConvexMinkowskiResult {
                operation,
                candidate_hull: hull,
                vertex_provenance: provenance,
                source_pair_count: source_count,
                candidate_pair_count: count,
                unique_candidate_count: count,
            });
        }
        self.solver
            .minkowski_prepared(left, right, operation, options)
            .await
    }

    async fn support_pairs(&self, result: &CertifiedPairs, count: usize) -> GpuResult<Vec<u32>> {
        let kernels = self.kernels.as_ref().expect("certified device pipelines");
        let bytes = 4 * result.vertices;
        let pairs = self.buffer(
            "Minkowski vertex source pairs",
            bytes,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let staging = self.buffer(
            "Minkowski source pair readback",
            bytes,
            Usage::COPY_DST | Usage::MAP_READ,
        );
        let mut encoder = self
            .solver
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        self.dispatch(
            &mut encoder,
            &kernels[4],
            &[count as u32, 0, 0, 0, 0, 0, result.vertices as u32, 0],
            &[(3, &result.ordered), (6, result.hull.buffer()), (8, &pairs)],
            result.vertices,
        );
        encoder.copy_buffer_to_buffer(&pairs, 0, &staging, 0, bytes as u64);
        let submission = self.solver.device.raw_queue().submit([encoder.finish()]);
        let slice = staging.slice(..);
        self.solver.finish(submission, [map_read(&slice)]).await?;
        let ids = read_words(&slice)?;
        staging.unmap();
        Ok(ids)
    }

    async fn certified_pairs(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        count: usize,
    ) -> GpuResult<Option<CertifiedPairs>> {
        self.certified_with_hull(left, right, operation, count, None)
            .await
    }

    async fn certified_with_hull(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        count: usize,
        whole: Option<&GpuCompleteResidentHullBuilder<'_>>,
    ) -> GpuResult<Option<CertifiedPairs>> {
        let (Some(kernels), Some(a), Some(b)) = (&self.kernels, &left.points, &right.points) else {
            return Ok(None);
        };
        let directional = self.hull.accepts_directional_count(count);
        if !directional {
            if whole.is_none() || !(16_385..=262_144).contains(&count) {
                return Ok(None);
            }
            let limits = self.solver.device.raw_limits();
            let padded = count.next_power_of_two();
            let ordered_bytes = 16 * padded as u64;
            // support_pairs binds the entire public hull buffer after assembly.
            let hull_bytes = 4 * (8 + 27 * count as u64);
            let bytes = ordered_bytes.max(hull_bytes);
            if bytes > limits.max_buffer_size
                || bytes > limits.max_storage_buffer_binding_size
                || padded.div_ceil(64) > limits.max_compute_workgroups_per_dimension as usize
            {
                return Ok(None);
            }
        }
        let submit = || {
            let raw = self.solver.device.raw_device();
            let padded = count.next_power_of_two();
            let ordered = self.buffer("Minkowski ordered pairs", 16 * padded, Usage::STORAGE);
            let canonical = self.buffer("Minkowski canonical ranks", 16 * count, Usage::STORAGE);
            let rejected = self.buffer(
                "Minkowski candidate eligibility",
                4,
                Usage::STORAGE | Usage::COPY_SRC,
            );
            let mut params = [
                count as u32,
                padded as u32,
                right.prepared.unique_point_count() as u32,
                u32::from(operation == ConvexMinkowskiOperation::Difference),
                0,
                0,
                0,
                0,
            ];
            let mut encoder = raw.create_command_encoder(&Default::default());
            self.dispatch_with_upload(
                whole.is_some(),
                &mut encoder,
                &kernels[0],
                &params,
                &[(1, a), (2, b), (3, &ordered), (5, &rejected)],
                padded,
            );
            let mut width = 2;
            while width <= padded {
                let mut stride = width / 2;
                while stride != 0 {
                    params[4] = width as u32;
                    params[5] = stride as u32;
                    self.dispatch_with_upload(
                        whole.is_some(),
                        &mut encoder,
                        &kernels[1],
                        &params,
                        &[(3, &ordered)],
                        padded / 2,
                    );
                    stride /= 2;
                }
                width *= 2;
            }
            self.dispatch_with_upload(
                whole.is_some(),
                &mut encoder,
                &kernels[2],
                &params,
                &[(3, &ordered), (4, &canonical), (5, &rejected)],
                count,
            );
            let readback = self.buffer(
                "Minkowski eligibility readback",
                4,
                Usage::MAP_READ | Usage::COPY_DST,
            );
            encoder.copy_buffer_to_buffer(&rejected, 0, &readback, 0, 4);
            let submission = self.solver.device.raw_queue().submit([encoder.finish()]);
            (ordered, canonical, rejected, readback, submission)
        };
        let (ordered, canonical, rejected, readback, submission) = if whole.is_some() {
            crate::gpu_convex::checked_gpu_batch(
                &self.solver.device,
                "Minkowski sorted candidate pairs",
                submit,
            )
            .await?
        } else {
            submit()
        };
        let slice = readback.slice(..);
        self.solver.finish(submission, [map_read(&slice)]).await?;
        let invalid = if whole.is_some() {
            first_mapped_word(&slice)?
        } else {
            read_words(&slice)?[0]
        } != 0;
        readback.unmap();
        if invalid {
            return Ok(None);
        }

        let surface = if directional {
            if whole.is_some() {
                self.hull
                    .directional_sorted_with_upload::<true>(&canonical, count)
                    .await?
            } else {
                self.hull.directional_from_sorted(&canonical, count).await?
            }
        } else if let Some(complete) = whole {
            complete.from_sorted_device(&canonical, count).await?
        } else {
            None
        };
        let Some((hull, vertices, triangles)) = surface else {
            return Ok(None);
        };
        Ok(Some(CertifiedPairs {
            hull,
            ordered,
            rejected,
            readback,
            vertices,
            triangles,
        }))
    }

    fn buffer(&self, label: &str, bytes: usize, usage: Usage) -> Buffer {
        self.solver
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage,
                mapped_at_creation: false,
            })
    }

    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &ComputePipeline,
        params: &[u32; 8],
        storage: &[(u32, &Buffer)],
        invocations: usize,
    ) {
        self.dispatch_with_upload(false, encoder, pipeline, params, storage, invocations);
    }

    fn dispatch_with_upload(
        &self,
        checked: bool,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &ComputePipeline,
        params: &[u32; 8],
        storage: &[(u32, &Buffer)],
        invocations: usize,
    ) {
        let raw = self.solver.device.raw_device();
        let uniform = if checked {
            crate::gpu_convex::upload_words(
                &self.solver.device,
                bytemuck::cast_slice(params),
                Usage::UNIFORM,
            )
        } else {
            raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Minkowski ordering parameters"),
                contents: bytemuck::cast_slice(params),
                usage: Usage::UNIFORM,
            })
        };
        let entries: Vec<_> = std::iter::once((0, &uniform))
            .chain(storage.iter().copied())
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Minkowski surface stage"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(invocations.div_ceil(64) as u32, 1, 1);
    }
}
