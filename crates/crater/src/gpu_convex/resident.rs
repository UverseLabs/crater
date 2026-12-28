//! Exact device-resident surface construction for three-dimensional point sets.
//! The GPU certifies supporting planes and constructs the canonical outward
//! rings, triangulation, vertex order and provenance. Only a status word is
//! needed to decide small cases. Large clouds transfer frontier counters and a final header.
use super::{GpuConvexHullError, GpuMeshAssetError, GpuMeshDevice, map_read, read_words};
use crate::convex::{
    ConvexHull3d, ConvexHull3dGeometry, ConvexHullFacet, ConvexHullOptions,
    InputPointDisposition, convex_hull_3d,
};
use crate::Mesh;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

/// Result placement of a complete exact convex hull operation.
pub enum GpuHullOutput {
    /// The entire solid and its provenance are in a newly owned device buffer.
    Resident(GpuResidentConvexHull),
    /// The regular exact builder handled an input outside the device certificate.
    Host(ConvexHull3d),
}

/// Reusable device pipelines for complete resident hulls. Storage for each
/// call is independent. Up to 512 points use a dense support search. Larger inputs
/// within the device limit use a directional search and an exact containment check.
/// [Self::complete_resident] additionally supports a certified facet
/// traversal over a spatial index of every source point. The larger-input
/// kernels compile on first use.
pub struct GpuResidentHullBuilder {
    device: GpuMeshDevice,
    pipelines: Option<[wgpu::ComputePipeline; 4]>,
    directional: std::sync::OnceLock<directional::Pipelines>,
}

/// An owned, fenced solid. A new request cannot overwrite its storage.
pub struct GpuResidentConvexHull {
    device: GpuMeshDevice,
    storage: wgpu::Buffer,
    inputs: usize,
}

fn allocate(device: &GpuMeshDevice, size: usize, usage: Usage) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("convex hull buffer"), size: size as u64, usage, mapped_at_creation: false,
    })
}

async fn download(device: &GpuMeshDevice, source: &wgpu::Buffer, words: usize) -> Result<Vec<u32>, GpuMeshAssetError> {
    let bytes = 4 * words;
    let staging = allocate(device, bytes, Usage::COPY_DST | Usage::MAP_READ);
    let mut encoder = device.raw_device().create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes as u64);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let slice = staging.slice(..);
    let receiver = map_read(&slice);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver.await.map_err(|_| GpuMeshAssetError::Execution("hull map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    device.check_device()?;
    read_words(&slice)
}

#[path = "directional.rs"]
mod directional;
#[path = "cloud_index.rs"]
mod cloud_index;
#[path = "whole_cloud.rs"]
mod whole_cloud;
pub(crate) use whole_cloud::{download as download_checked, scoped as checked_gpu_batch, upload as upload_words};

fn orientation_shader(device: &GpuMeshDevice) -> &'static str {
    // The Direct3D fallback avoids FXC expanding full-width multiplies.
    macro_rules! source {
        ($integer:literal) => {
            concat!(
                include_str!("../shaders/gpu_hull_surface_filter.wgsl"),
                include_str!($integer),
                include_str!("../shaders/gpu_hull_surface_orient.wgsl"),
            )
        };
    }
    if device.adapter_backend() == wgpu::Backend::Dx12 {
        source!("../shaders/gpu_hull_surface_integer_dx12.wgsl")
    } else {
        source!("../shaders/gpu_hull_surface_integer.wgsl")
    }
}

impl GpuResidentHullBuilder {
    /// Compiles the support-edge, exact-certification and surface-emission pipelines.
    pub fn new(device: &GpuMeshDevice) -> Result<Self, GpuMeshAssetError> {
        device.check_device()?;
        let limits = device.raw_limits();
        if limits.max_bind_groups < 1 || limits.max_bindings_per_bind_group < 5
            || limits.max_storage_buffers_per_shader_stage < 4 || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < 16 || limits.max_compute_invocations_per_workgroup < 64
            || limits.max_compute_workgroup_size_x < 64 {
            return Ok(Self { device: device.clone(), pipelines: None, directional: Default::default() });
        }
        let certify = [orientation_shader(device), include_str!("../shaders/gpu_hull_surface_turn.wgsl"), include_str!("../shaders/gpu_hull_surface_certify.wgsl")].concat();
        let kernels = [
            ("propose", include_str!("../shaders/gpu_hull_surface_propose.wgsl")),
            ("certify", certify.as_str()),
            ("rows", include_str!("../shaders/gpu_hull_surface_rows.wgsl")),
            ("emit", include_str!("../shaders/gpu_hull_surface_emit.wgsl")),
        ];
        let pipelines = kernels.map(|(entry, body)| {
            let source = [include_str!("../shaders/gpu_hull_surface_bindings.wgsl"), body].concat();
            let raw = device.raw_device();
            let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry), source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: None, module: &module, entry_point: Some(entry),
                compilation_options: Default::default(), cache: None,
            })
        });
        device.check_device()?;
        Ok(Self { device: device.clone(), pipelines: Some(pipelines), directional: Default::default() })
    }

    /// The directional builder consumes finite, distinct rows in numeric XYZ
    /// order. Each row's fourth word is its original source index.
    pub(crate) fn accepts_directional_count(&self, n: usize) -> bool {
        let limits = self.device.raw_limits();
        let pairs = directional::CAPACITY * directional::CAPACITY;
        self.pipelines.is_some()
            && (513..=directional::MAX_POINTS).contains(&n)
            && directional::supported(&self.device)
            && (16 * pairs).max(4 * (8 + 27 * n)) as u64
                <= limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
            && pairs.div_ceil(64) as u32 <= limits.max_compute_workgroups_per_dimension
    }

    /// Caller has certified the complete ordered input on this same device.
    /// Only the completion flag and the two mesh counts are transferred.
    pub(crate) async fn directional_from_sorted(
        &self,
        source: &wgpu::Buffer,
        n: usize,
    ) -> Result<Option<(GpuResidentConvexHull, usize, usize)>, GpuMeshAssetError> {
        self.directional_sorted_with_upload::<false>(source, n)
            .await
    }

    pub(crate) async fn directional_sorted_with_upload<const CHECKED: bool>(
        &self,
        source: &wgpu::Buffer,
        n: usize,
    ) -> Result<Option<(GpuResidentConvexHull, usize, usize)>, GpuMeshAssetError> {
        if !self.accepts_directional_count(n) {
            return Ok(None);
        }
        self.device.check_device()?;
        let kernels = self.pipelines.as_ref().expect("availability checked");
        let (storage, status) = if CHECKED {
            // Publish cached pipelines only after their creation passed the device scopes.
            let directional = if let Some(pipelines) = self.directional.get() {
                pipelines
            } else {
                let pipelines =
                    whole_cloud::scoped(&self.device, "Minkowski directional pipelines", || {
                        directional::Pipelines::new(&self.device)
                    })
                    .await?;
                self.directional.get_or_init(|| pipelines)
            };
            let storage =
                whole_cloud::scoped(&self.device, "Minkowski directional surface", || {
                    directional
                        .build_with_upload::<true>(&self.device, n, kernels, |_| source.clone())
                })
                .await?;
            let status = whole_cloud::download(&self.device, &storage, 3).await?;
            (storage, status)
        } else {
            let directional = self
                .directional
                .get_or_init(|| directional::Pipelines::new(&self.device));
            let storage = directional.build_with(&self.device, n, kernels, |_| source.clone());
            let status = download(&self.device, &storage, 3).await?;
            (storage, status)
        };
        if status[0] != 1 {
            return Ok(None);
        }
        let vertices = status[1] as usize;
        let triangles = status[2] as usize;
        if !(4..=n).contains(&vertices) || triangles != 2 * vertices - 4 {
            return Err(GpuMeshAssetError::Execution(
                "invalid directional hull counts".into(),
            ));
        }
        Ok(Some((
            GpuResidentConvexHull {
                device: self.device.clone(),
                storage,
                inputs: n,
            },
            vertices,
            triangles,
        )))
    }

    /// Selects the whole-cloud certificate for large point sets. Retain this
    /// builder to reuse its GPU pipelines across independent queries.
    pub fn complete_resident(&self) -> GpuCompleteResidentHullBuilder<'_> {
        GpuCompleteResidentHullBuilder { original: self, whole_cloud: Default::default() }
    }

    /// Moves this builder and its existing device pipelines into an independently
    /// owned whole-cloud builder. Its results can outlive the builder.
    pub fn into_complete_resident(self) -> GpuOwnedCompleteResidentHullBuilder {
        GpuOwnedCompleteResidentHullBuilder { original: self, whole_cloud: Default::default() }
    }

    /// Computes the same classified hull as convex_hull_3d. Small distinct finite
    /// point sets may yield an owned device result. Degenerate inputs, input policy
    /// cases, device limits and inconclusive predicates use the exact host builder.
    /// Mapping and device errors propagate to the caller.
    pub async fn hull_3d(&self, points: &[[f32; 3]], options: ConvexHullOptions) -> Result<GpuHullOutput, GpuConvexHullError> {
        let Some(pipelines) = &self.pipelines else {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        };
        let n = points.len();
        if !(4..=directional::MAX_POINTS).contains(&n) || points.iter().flatten().any(|x| !x.is_finite() || x.abs() > 65536.0) {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        }
        let limits = self.device.raw_limits();
        let wide = n > 512;
        if wide && !directional::supported(&self.device) {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        }
        let search_cap = if wide { directional::CAPACITY } else { n };
        let pair_count = search_cap * search_cap;
        let max_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        if (16 * pair_count).max(4 * (8 + 27*n)) as u64 > max_bytes
            || pair_count.div_ceil(64) as u32 > limits.max_compute_workgroups_per_dimension {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        }
        let mut sorted: Vec<_> = points.iter().enumerate().map(|(i,p)| {
            let [x,y,z] = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            [x,y,z,i as u32]
        }).collect();
        sorted.sort_unstable_by(|a,b| {
            (0..3).map(|k| f32::from_bits(a[k]).total_cmp(&f32::from_bits(b[k])))
                .find(|c| !c.is_eq()).unwrap_or_else(|| a[3].cmp(&b[3]))
        });
        if sorted.windows(2).any(|pair| pair[0][..3] == pair[1][..3]) {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        }
        self.device.check_device()?;
        if wide {
            let extra = self.directional.get_or_init(|| directional::Pipelines::new(&self.device));
            let storage = extra.build(&self.device, &sorted, pipelines);
            if download(&self.device, &storage, 1).await?[0] != 1 {
                return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
            }
            return Ok(GpuHullOutput::Resident(GpuResidentConvexHull { device: self.device.clone(), storage, inputs: n }));
        }
        let raw = self.device.raw_device();
        let upload = |data, usage| raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident hull input"), contents: data, usage,
        });
        let dimensions = [n as u32, 0, 0, 0];
        let params = upload(bytemuck::cast_slice(&dimensions), Usage::UNIFORM);
        let source = upload(bytemuck::cast_slice(&sorted), Usage::STORAGE);
        let proposed = allocate(&self.device, 4 * pair_count, Usage::STORAGE);
        let edges = allocate(&self.device, 16 * pair_count, Usage::STORAGE);
        let storage = allocate(&self.device, 4 * (8 + 27*n), Usage::STORAGE | Usage::COPY_SRC);
        let buffers = [&params, &source, &proposed, &edges, &storage];
        let mut encoder = raw.create_command_encoder(&Default::default());
        let stages: [&[usize]; 4] = [&[0,1,2], &[0,1,2,3], &[0,2,3], &[0,1,2,3,4]];
        for (index, bindings) in stages.iter().enumerate() {
            let pipeline = &pipelines[index];
            let entries: Vec<_> = bindings.iter().map(|&k| wgpu::BindGroupEntry {
                binding: k as u32, resource: buffers[k].as_entire_binding(),
            }).collect();
            let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident hull stage"), layout: &pipeline.get_bind_group_layout(0), entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0,&group,&[]);
            let groups = match index {
                2 => n.div_ceil(64) as u32,
                3 => 1,
                _ => pair_count.div_ceil(64) as u32,
            };
            pass.dispatch_workgroups(groups,1,1);
        }
        self.device.raw_queue().submit([encoder.finish()]);
        if download(&self.device,&storage,1).await?[0] != 1 {
            return Ok(GpuHullOutput::Host(convex_hull_3d(points, options)?));
        }
        Ok(GpuHullOutput::Resident(GpuResidentConvexHull { device:self.device.clone(),storage,inputs:n }))
    }
}

/// Opt-in whole-cloud construction. Pipeline storage is owned only by callers
/// selecting this builder. Each returned hull owns its own device buffers.
pub struct GpuCompleteResidentHullBuilder<'a> {
    original: &'a GpuResidentHullBuilder,
    whole_cloud: std::sync::OnceLock<whole_cloud::Pipelines>,
}

impl GpuCompleteResidentHullBuilder<'_> {
    /// This crate-internal input must belong to the original builder's device.
    /// The first three words of each 16-byte row are source-coordinate bits.
    /// Geometry, sorted uniqueness and source membership are checked on device.
    /// Source IDs in the returned record are original row indices. An
    /// inconclusive certificate leaves the caller's existing fallback in charge.
    pub(crate) async fn from_sorted_device(
        &self,
        source: &wgpu::Buffer,
        count: usize,
    ) -> Result<Option<(GpuResidentConvexHull, usize, usize)>, GpuMeshAssetError> {
        let device = &self.original.device;
        if self.original.pipelines.is_none() || !whole_cloud::Pipelines::supported(device, count) {
            return Ok(None);
        }
        device.check_device()?;
        let kernels = whole_cloud::Pipelines::cached(&self.whole_cloud, device).await?;
        kernels.from_sorted_device(device, source, count).await
    }


    /// Enables certified device construction for point counts above the
    /// original resident builder's limit. Small inputs use [GpuResidentHullBuilder::hull_3d].
    /// Distinct finite inputs within the device limits may return a fenced
    /// resident surface. Policy cases, degenerate inputs and inconclusive
    /// geometric certificates use the original exact host operation. Device
    /// execution and transfer failures are reported to this caller.
    pub async fn hull_3d(
        &self,
        points: &[[f32; 3]],
        options: ConvexHullOptions,
    ) -> Result<GpuHullOutput, GpuConvexHullError> {
        complete_hull(self.original, &self.whole_cloud, points, options).await
    }
}

/// An owned whole-cloud builder with the same admission, outputs and errors as
/// [GpuCompleteResidentHullBuilder]. Repeated queries reuse its device pipelines.
pub struct GpuOwnedCompleteResidentHullBuilder {
    original: GpuResidentHullBuilder,
    whole_cloud: std::sync::OnceLock<whole_cloud::Pipelines>,
}

impl GpuOwnedCompleteResidentHullBuilder {
    /// Builds the complete classified hull and preserves its original source IDs.
    pub async fn hull_3d(
        &self,
        points: &[[f32; 3]],
        options: ConvexHullOptions,
    ) -> Result<GpuHullOutput, GpuConvexHullError> {
        complete_hull(&self.original, &self.whole_cloud, points, options).await
    }
}

async fn complete_hull(
    original: &GpuResidentHullBuilder,
    whole_cloud: &std::sync::OnceLock<whole_cloud::Pipelines>,
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> Result<GpuHullOutput, GpuConvexHullError> {
    if points.len() > directional::MAX_POINTS
        && original.pipelines.is_some()
        && whole_cloud::Pipelines::supported(&original.device, points.len())
        && let Some(input) = cloud_index::CloudIndex::new(points)
    {
        original.device.check_device()?;
        let kernels = whole_cloud::Pipelines::cached(whole_cloud, &original.device).await?;
        original.device.check_device()?;
        if let Some(hull) = kernels.build(&original.device, input).await? {
            return Ok(GpuHullOutput::Resident(hull));
        }
    }
    original.hull_3d(points, options).await
}

impl GpuResidentConvexHull {
    /// The read-only-by-contract packed u32 result. For n input points, its first eight
    /// words are success, vertex count, triangle count, facet count, perimeter-index
    /// count, directed-edge count and two reserved words. At word 8 are n reserved
    /// vertex slots (XYZ bits and original source). Then come n input dispositions
    /// (output vertex ID or n), 2n triangle slots (three IDs and facet ID), 2n facet
    /// slots (perimeter start/end and triangle start/end), and 6n perimeter IDs.
    pub fn buffer(&self) -> &wgpu::Buffer { &self.storage }

    /// Device that owns [Self::buffer], for downstream compute passes.
    pub fn device(&self) -> &wgpu::Device { self.device.raw_device() }

    /// Submission queue on the device that owns [Self::buffer].
    pub fn queue(&self) -> &wgpu::Queue { self.device.raw_queue() }

    /// Number of points in the source array, used by the resident layout.
    pub fn input_count(&self) -> usize { self.inputs }

    /// Downloads the solid and reconstructs the complete public hull and provenance.
    pub async fn materialize(&self) -> Result<ConvexHull3d, GpuConvexHullError> {
        self.materialize_with_readback::<false>().await
    }

    pub(crate) async fn materialize_with_readback<const CHECKED: bool>(
        &self,
    ) -> Result<ConvexHull3d, GpuConvexHullError> {
        let n = self.inputs;
        let words = if CHECKED || n > directional::MAX_POINTS {
            whole_cloud::download(&self.device, &self.storage, 8 + 27 * n).await?
        } else {
            download(&self.device, &self.storage, 8 + 27 * n).await?
        };
        let invalid = || GpuMeshAssetError::Execution("invalid resident convex hull record".into());
        let [v, t, f, r] = [words[1], words[2], words[3], words[4]].map(|x| x as usize);
        if words[0] != 1 || !(4..=n).contains(&v) || t != 2 * v - 4 || f > 2 * n || r > 6 * n {
            return Err(invalid().into());
        }
        let disposition_start = 8 + 4 * n;
        let triangle_start = disposition_start + n;
        let facet_start = triangle_start + 8 * n;
        let ring_start = facet_start + 8 * n;
        let mut vertices = Vec::with_capacity(v);
        let mut vertex_sources = Vec::with_capacity(v);
        for p in words[8..8 + 4 * v].chunks_exact(4) {
            if p[3] as usize >= n {
                return Err(invalid().into());
            }
            vertices.push([p[0], p[1], p[2]].map(f32::from_bits));
            vertex_sources.push(p[3] as usize);
        }
        let mut input_disposition = Vec::with_capacity(n);
        for &id in &words[disposition_start..triangle_start] {
            input_disposition.push(if id == n as u32 {
                InputPointDisposition::NotHullVertex
            } else if id < v as u32 {
                InputPointDisposition::HullVertex(id)
            } else {
                return Err(invalid().into());
            });
        }
        let mut triangles = Vec::with_capacity(t);
        let mut triangle_facets = Vec::with_capacity(t);
        for a in words[triangle_start..triangle_start + 4 * t].chunks_exact(4) {
            if a[3] as usize >= f {
                return Err(invalid().into());
            }
            triangles.push([a[0], a[1], a[2]]);
            triangle_facets.push(a[3]);
        }
        let mut facets = Vec::with_capacity(f);
        for a in words[facet_start..facet_start + 4 * f].chunks_exact(4) {
            let [lo, hi, first, last] = [a[0], a[1], a[2], a[3]].map(|x| x as usize);
            if lo > hi || hi > r || first > last || last > t {
                return Err(invalid().into());
            }
            let vertices = words[ring_start + lo..ring_start + hi].to_vec();
            let source_points = vertices
                .iter()
                .map(|&id| vertex_sources.get(id as usize).copied().ok_or_else(invalid))
                .collect::<Result<_, _>>()?;
            facets.push(ConvexHullFacet {
                vertices,
                source_points,
                triangles: first..last,
            });
        }
        let mesh = Mesh::new(vertices, triangles)
            .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
        Ok(ConvexHull3d {
            geometry: ConvexHull3dGeometry::Solid(mesh),
            vertex_sources,
            input_disposition,
            facets,
            triangle_facets,
            planar_normal: None,
        })
    }
}
