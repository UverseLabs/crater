//! Work in progress (wave 7): GPU sub-diagnoses of the repair diagnosis
//! (`crate::repair::diagnose_mesh_repair`), one exact sub-diagnosis at a
//! time. See `benchmarks/reports/GPU_REPAIR_DIAGNOSE_WIP.md` for the design.
//!
//! First piece: the exact zero-area triangle list, i.e. the triangles counted
//! by `MeshRepairDiagnostics::exact_degenerate_triangles`. The GPU
//! classifies every triangle with certified f32 filters into 2-bit classes
//! (16 per word, F/4 bytes read back); the host decides only the undecided
//! triangles, with the CPU's own exact predicate. The list equals
//! [`exact_degenerate_triangle_ids`] bit for bit, in ascending order.
//! `GpuMeshRepair`'s diagnosis runs the same `degenerate_classify` pass on
//! its resident mesh and reads the words back with its other results.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::Mesh;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::repair::collinear3;

const WORKGROUP: u32 = 256;
const PER_WORD: usize = 16;
const UNDECIDED: u32 = 2;
const DEGENERATE: u32 = 1;

/// The CPU definition of an exact zero-area triangle (the one
/// `diagnose_mesh_repair` counts): a repeated index, or three collinear
/// stored `f32` positions under the exact adaptive predicate.
pub fn exact_triangle_is_degenerate(mesh: &Mesh, triangle: usize) -> bool {
    let vertices = mesh.vertices();
    let [a, b, c] = mesh.triangles()[triangle];
    a == b
        || b == c
        || c == a
        || collinear3(
            vertices[a as usize].map(f64::from),
            vertices[b as usize].map(f64::from),
            vertices[c as usize].map(f64::from),
        )
}

/// CPU reference: every exact zero-area triangle, ascending.
pub fn exact_degenerate_triangle_ids(mesh: &Mesh) -> Vec<u32> {
    let count = mesh.triangle_count();
    #[cfg(not(target_arch = "wasm32"))]
    let ids = {
        use rayon::prelude::*;
        (0..count)
            .into_par_iter()
            .filter(|&triangle| exact_triangle_is_degenerate(mesh, triangle))
            .map(|triangle| triangle as u32)
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let ids = (0..count)
        .filter(|&triangle| exact_triangle_is_degenerate(mesh, triangle))
        .map(|triangle| triangle as u32)
        .collect();
    ids
}

/// Result of [`GpuRepairDiagnoseScreen::exact_degenerate_triangles`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuDegenerateTriangles {
    /// Every exact zero-area triangle, ascending (equal to the CPU list).
    pub triangles: Vec<u32>,
    /// Triangles the f32 filters left to the host's exact predicate.
    pub host_decisions: usize,
    /// True when the GPU was skipped (binding limits) and the CPU decided.
    pub cpu_fallback: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    triangle_count: u32,
    word_count: u32,
    pad0: u32,
    pad1: u32,
}

/// Compiled pipelines of the repair sub-diagnosis screens.
pub struct GpuRepairDiagnoseScreen {
    device: GpuMeshDevice,
    classify: wgpu::ComputePipeline,
}

impl GpuMeshDevice {
    pub fn repair_diagnose_screen(&self) -> GpuMeshAssetResult<GpuRepairDiagnoseScreen> {
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_repair_diagnose"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_repair_diagnose.wgsl").into(),
            ),
        });
        let classify = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("degenerate_classify"),
            layout: None,
            module: &shader,
            entry_point: Some("degenerate_classify"),
            compilation_options: Default::default(),
            cache: None,
        });
        self.check_device()?;
        Ok(GpuRepairDiagnoseScreen {
            device: self.clone(),
            classify,
        })
    }
}

/// Resident inputs and outputs of one screen call.
pub struct GpuDegenerateSubmission<'a> {
    screen: &'a GpuRepairDiagnoseScreen,
    mesh: &'a Mesh,
    staging: wgpu::Buffer,
    word_count: usize,
    submission: wgpu::SubmissionIndex,
}

impl GpuRepairDiagnoseScreen {
    pub fn device(&self) -> &GpuMeshDevice {
        &self.device
    }

    /// Uploads `mesh`, classifies every triangle and queues the packed
    /// classes for readback. `None` when the mesh exceeds the device's
    /// storage binding size (the CPU decides those).
    pub fn submit<'a>(
        &'a self,
        mesh: &'a Mesh,
    ) -> GpuMeshAssetResult<Option<GpuDegenerateSubmission<'a>>> {
        let triangle_count = mesh.triangle_count();
        let limits = self.device.raw_limits();
        let max_binding = u64::from(limits.max_storage_buffer_binding_size);
        let position_bytes = (mesh.vertex_count() * 12) as u64;
        let triangle_bytes = (triangle_count * 12) as u64;
        if triangle_count == 0
            || position_bytes > max_binding
            || triangle_bytes > max_binding
            || triangle_count > u32::MAX as usize - PER_WORD
        {
            return Ok(None);
        }
        let word_count = triangle_count.div_ceil(PER_WORD);
        let groups = (word_count as u32).div_ceil(WORKGROUP);
        let max_dimension = limits.max_compute_workgroups_per_dimension.max(1);
        let groups_x = groups.min(max_dimension);
        let groups_y = groups.div_ceil(groups_x);
        if groups_y > max_dimension {
            return Ok(None);
        }
        let device = self.device.raw_device();
        let params = Params {
            triangle_count: triangle_count as u32,
            word_count: word_count as u32,
            pad0: 0,
            pad1: 0,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("repair diagnose params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let positions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("repair diagnose positions"),
            contents: bytemuck::cast_slice(mesh.vertices()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let triangles = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("repair diagnose triangles"),
            contents: bytemuck::cast_slice(mesh.triangles()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let class_bytes = (word_count * 4) as u64;
        let classes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("repair diagnose classes"),
            size: class_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("repair diagnose staging"),
            size: class_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("repair diagnose bind group"),
            layout: &self.classify.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: classes.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("repair diagnose"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("degenerate_classify"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.classify);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        encoder.copy_buffer_to_buffer(&classes, 0, &staging, 0, class_bytes);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(Some(GpuDegenerateSubmission {
            screen: self,
            mesh,
            staging,
            word_count,
            submission,
        }))
    }

    /// The exact zero-area triangle list of `mesh` (equal to
    /// [`exact_degenerate_triangle_ids`]).
    pub async fn exact_degenerate_triangles(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshAssetResult<GpuDegenerateTriangles> {
        match self.submit(mesh)? {
            Some(submission) => submission.download().await,
            None => Ok(GpuDegenerateTriangles {
                triangles: exact_degenerate_triangle_ids(mesh),
                host_decisions: mesh.triangle_count(),
                cpu_fallback: true,
            }),
        }
    }
}

impl GpuDegenerateSubmission<'_> {
    /// Waits for the classes, decides the undecided triangles with the CPU's
    /// exact predicate and emits the ascending list to the host.
    pub async fn download(self) -> GpuMeshAssetResult<GpuDegenerateTriangles> {
        let GpuDegenerateSubmission {
            screen,
            mesh,
            staging,
            word_count,
            submission,
        } = self;
        let words: Vec<u32> = map_words(&screen.device, &staging, word_count, submission).await?;
        let triangle_count = mesh.triangle_count();
        let decode = |word_index: usize, word: u32, out: &mut Vec<u32>, host: &mut usize| {
            let mut rest = word;
            while rest != 0 {
                let lane = rest.trailing_zeros() as usize / 2;
                let class = (word >> (2 * lane)) & 3;
                rest &= !(3 << (2 * lane));
                let triangle = word_index * PER_WORD + lane;
                if triangle >= triangle_count {
                    break;
                }
                if class == DEGENERATE {
                    out.push(triangle as u32);
                } else if class == UNDECIDED {
                    *host += 1;
                    if exact_triangle_is_degenerate(mesh, triangle) {
                        out.push(triangle as u32);
                    }
                }
            }
        };
        // Words are in triangle order, so per-chunk lists concatenate in
        // ascending order.
        #[cfg(not(target_arch = "wasm32"))]
        let (triangles, host_decisions) = {
            use rayon::prelude::*;
            const CHUNK: usize = 4096;
            let parts: Vec<(Vec<u32>, usize)> = words
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(chunk, slice)| {
                    let mut out = Vec::new();
                    let mut host = 0;
                    for (offset, &word) in slice.iter().enumerate() {
                        if word != 0 {
                            decode(chunk * CHUNK + offset, word, &mut out, &mut host);
                        }
                    }
                    (out, host)
                })
                .collect();
            let host: usize = parts.iter().map(|part| part.1).sum();
            let mut triangles = Vec::with_capacity(parts.iter().map(|part| part.0.len()).sum());
            for (part, _) in parts {
                triangles.extend_from_slice(&part);
            }
            (triangles, host)
        };
        #[cfg(target_arch = "wasm32")]
        let (triangles, host_decisions) = {
            let mut out = Vec::new();
            let mut host = 0;
            for (index, &word) in words.iter().enumerate() {
                if word != 0 {
                    decode(index, word, &mut out, &mut host);
                }
            }
            (out, host)
        };
        Ok(GpuDegenerateTriangles {
            triangles,
            host_decisions,
            cpu_fallback: false,
        })
    }
}

/// Maps the first `words` u32 of `buffer` after `submission`.
async fn map_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    words: usize,
    submission: wgpu::SubmissionIndex,
) -> GpuMeshAssetResult<Vec<u32>> {
    let size = (words * 4) as u64;
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    let fired = Arc::new(AtomicBool::new(false));
    let flag = fired.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        flag.store(true, Ordering::Release);
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&buffer);
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled_until(submission, || fired.load(Ordering::Acquire)).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, &fired);
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("repair diagnose map callback dropped".into()))?;
    pending.settled();
    mapped.map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    let words = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        bytemuck::pod_collect_to_vec(&view[..])
    };
    buffer.unmap();
    device.check_device()?;
    Ok(words)
}
