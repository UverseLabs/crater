//! The operations of `ops.rs` that the engine also has on the GPU.
//!
//! Results that stay there are copied into buffers of their own, tightly
//! packed and in the caller's order, so that the next call cannot overwrite
//! them. Reading such a result back gives what the CPU's form returns.
#![allow(clippy::await_holding_refcell_ref)]
#[cfg(not(target_arch = "wasm32"))]
#[path = "gpu_chain.rs"]
mod chain;
#[cfg(not(target_arch = "wasm32"))]
#[path = "gpu_live.rs"]
pub mod live;
#[path = "gpu_resident.rs"]
mod resident;
#[cfg(not(target_arch = "wasm32"))]
#[path = "gpu_share.rs"]
pub mod share;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use resident::read_words;

use crate::host::*;
use crater::convex::{DuplicatePointPolicy, NonFinitePointPolicy};
use crater::curvature::CurvatureOptions;
use crater::deformation::{DeformationConstraints, PreparedMeshDeformation};
use crater::distance_map::DistanceGrid;
use crater::geodesic::{GeodesicField, GeodesicOptions};
use crater::gpu_adjacency::GpuEdgeFaceCsr;
use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::gpu_components::GpuPreparedComponents;
use crater::gpu_convex::GpuConvexHull;
use crater::gpu_creases::GpuPreparedCreases;
use crater::gpu_curvature_field::GpuPreparedCurvature;
use crater::gpu_deformation::GpuDeformationSolver;
use crater::gpu_geodesic::GpuPreparedGeodesic;
use crater::gpu_mesh_ops::{GpuMeshCopyEngine, GpuMeshCopyInstance, GpuMeshCopyOptions};
use crater::gpu_mesh_query::{GpuPreparedClosestPointBatch, GpuPreparedMeshQuery};
use crater::gpu_mesh_smoothing::GpuPreparedMeshSmoothing;
use crater::gpu_minkowski::GpuConvexMinkowski;
use crater::gpu_neighborhood::GpuNeighborhoodOptions;
use crater::gpu_ply_export::GpuPlyExporter;
use crater::gpu_primitives::GpuSphereGenerator;
use crater::gpu_sampling::GpuPreparedSurfaceSampler;
use crater::gpu_segmentation::GpuPreparedSegmentation;
use crater::level_set::PreparedLevelSet;
use crater::mesh_io::MeshExportOptions;
use crater::minkowski::{ConvexMinkowskiLimits, ConvexMinkowskiOperation, ConvexMinkowskiOptions};
use crater::offset::{
    MeshOffsetOptions, OffsetAttributePolicy, OffsetIntersectionPolicy, OffsetOperation,
    PreparedMeshOffset, offset_mesh,
};
use crater::oriented_bounds::PreparedOrientedBounds;
use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplerPreparationOptions};
use crater::segmentation::{FaceSegmentationSignals, UnseededFacePolicy};
use crater::{
    ComponentConnectivity, KRingSelection, Mat4, Mesh, MeshOpsLimits, MeshSubsetOptions,
    NeighborhoodLimits, NeighborhoodOptions, PreparedMeshSmoothing, SubdivisionScheme, Vec3,
    VertexIndexingPolicy, VertexNeighborhoodIndex, VertexNormalWeighting,
};
use wgpu::BufferUsages as Usage;
use wgpu::util::DeviceExt;

use crate::gpu_mesh::{GpuMeshCache, GpuMeshEngine, js, made};
use crate::ops::*;
#[cfg(not(target_arch = "wasm32"))]
use crate::reports::{self, Source};
use crate::settings::Settings;
use crate::{Contours, MeshHandle, Result, err, matrix, points_of, rows};

const NAN: u32 = 0x7fc0_0000;
const INFINITY: u32 = 0x7f80_0000;
/// Rows of 65,535 workgroups of 128.
const ROW: u32 = 65_535;

#[derive(Default)]
pub(crate) struct Tools {
    pipelines: [OnceCell<wgpu::ComputePipeline>; 11],
    copies: OnceCell<GpuMeshCopyEngine>,
    hull: OnceCell<GpuConvexHull>,
    whole_hull: OnceCell<crater::gpu_convex::GpuResidentHullBuilder>,
    minkowski: OnceCell<GpuConvexMinkowski>,
    solver: OnceCell<RefCell<GpuDeformationSolver>>,
    sphere: OnceCell<GpuSphereGenerator>,
    ply: OnceCell<GpuPlyExporter>,
}

/// What stays on the GPU for one mesh, each made when it is first needed.
#[derive(Default)]
pub(crate) struct Kept {
    moving: OnceCell<Moving>,
    vertices: OnceCell<wgpu::Buffer>,
    triangles: OnceCell<wgpu::Buffer>,
    /// With all channels, unlike the joined shape.
    whole: OnceCell<GpuMeshAsset>,
    normals: OnceCell<RefCell<GpuMeshAsset>>,
    smoothing: OnceCell<RefCell<GpuPreparedMeshSmoothing>>,
    curvature: OnceCell<RefCell<GpuPreparedCurvature>>,
    /// One graph for every way to build it.
    geodesic: RefCell<Vec<(GeodesicOptions, Rc<RefCell<GpuPreparedGeodesic>>)>>,
    components: OnceCell<RefCell<GpuPreparedComponents>>,
    /// Parts that hang together at single corners, too.
    touching: OnceCell<RefCell<GpuPreparedComponents>>,
    segmentation: OnceCell<RefCell<GpuPreparedSegmentation>>,
    creases: OnceCell<RefCell<GpuPreparedCreases>>,
    sampler: OnceCell<RefCell<GpuPreparedSurfaceSampler>>,
    deformation: OnceCell<PreparedMeshDeformation>,
}

/// How new positions of the joined shape become a mesh with the caller's
/// vertices, on the GPU.
struct Moving {
    channels: Mesh,
    /// The vertex of the shape for each vertex, `NONE` where nothing uses it.
    source: wgpu::Buffer,
    normals: Option<SmoothGroups>,
}

struct SmoothGroups {
    triangles: wgpu::Buffer,
    offsets: wgpu::Buffer,
    members: wgpu::Buffer,
}

/// Named results in GPU memory. `fields` holds the ones that never left the
/// CPU.
#[wasm_bindgen]
pub struct GpuArrays {
    arrays: Vec<(&'static str, &'static str, wgpu::Buffer, usize)>,
    fields: Reply,
}

#[wasm_bindgen]
impl GpuArrays {
    /// `[name, "f32" | "u32" | "i32", GPUBuffer, length]` per array.
    pub fn arrays(&self) -> Result<Array> {
        self.arrays
            .iter()
            .map(|(name, kind, buffer, length)| {
                let row: Array = [
                    Value::from(*name),
                    Value::from(*kind),
                    js(buffer)?,
                    Value::from(*length as u32),
                ]
                .into_iter()
                .collect();
                Ok(Value::from(row))
            })
            .collect()
    }
    pub fn fields(&self) -> Value {
        self.fields.value()
    }
}

impl Drop for GpuArrays {
    fn drop(&mut self) {
        for (_, _, buffer, _) in &self.arrays {
            buffer.destroy();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuArrays {
    /// Name, `f32`, `u32`, `i32` or `u8`, buffer and length of each array.
    pub fn parts(&self) -> &[(&'static str, &'static str, wgpu::Buffer, usize)] {
        &self.arrays
    }
}

impl GpuArrays {
    fn new() -> Self {
        Self {
            arrays: Vec::new(),
            fields: Reply::new(),
        }
    }
    fn with(
        mut self,
        name: &'static str,
        kind: &'static str,
        buffer: wgpu::Buffer,
        length: usize,
    ) -> Self {
        self.arrays.push((name, kind, buffer, length));
        self
    }
    fn field(self, name: &str, value: impl Into<Value>) -> Self {
        self.fields.put(name, value);
        self
    }
}

/// The word of each curvature in the 16 of a vertex, and the flag that says it
/// is defined.
const CURVATURES: [(&str, u32, u32); 4] = [
    ("mean", 8, 16),
    ("gaussian", 9, 32),
    ("min", 10, 128),
    ("max", 11, 128),
];

#[derive(Clone, Copy)]
enum Shader {
    Gather,
    Normals,
    Turn,
    Negate,
    Displace,
    Across,
    Pose,
    #[cfg(not(target_arch = "wasm32"))]
    Compact,
    #[cfg(not(target_arch = "wasm32"))]
    Place,
    #[cfg(not(target_arch = "wasm32"))]
    Largest,
    #[cfg(not(target_arch = "wasm32"))]
    Share,
}

/// What to read from a buffer of the engine; see `gather.wgsl`.
#[derive(Clone, Copy, Default)]
struct Layout {
    components: u32,
    stride: u32,
    first: u32,
    start: u32,
    mode: Mode,
}

#[derive(Clone, Copy, Default)]
enum Mode {
    #[default]
    Copy,
    FromF64,
    SignedRoot,
    /// Only where the word has the flag.
    Flagged(u32, u32),
    /// With a length of one.
    Direction,
}

const fn layout(components: u32, stride: u32, first: u32) -> Layout {
    Layout {
        components,
        stride,
        first,
        start: 0,
        mode: Mode::Copy,
    }
}

impl Layout {
    const fn mode(self, mode: Mode) -> Self {
        Self { mode, ..self }
    }
}

impl GpuMeshEngine {
    fn wgpu_device(&self) -> &wgpu::Device {
        self.device.preview_device()
    }

    fn shader(&self, shader: Shader) -> &wgpu::ComputePipeline {
        self.tools.pipelines[shader as usize].get_or_init(|| {
            let source = match shader {
                Shader::Gather => include_str!("gather.wgsl"),
                Shader::Normals => include_str!("normals.wgsl"),
                Shader::Turn => include_str!("turn.wgsl"),
                Shader::Negate => include_str!("negate.wgsl"),
                Shader::Displace => include_str!("displace.wgsl"),
                Shader::Across => include_str!("across.wgsl"),
                Shader::Pose => include_str!("pose.wgsl"),
                #[cfg(not(target_arch = "wasm32"))]
                Shader::Compact => include_str!("compact.wgsl"),
                #[cfg(not(target_arch = "wasm32"))]
                Shader::Place => include_str!("place.wgsl"),
                #[cfg(not(target_arch = "wasm32"))]
                Shader::Largest => include_str!("largest.wgsl"),
                #[cfg(not(target_arch = "wasm32"))]
                Shader::Share => include_str!("share.wgsl"),
            };
            let device = self.wgpu_device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Crater results"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Crater results"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
    }

    /// A buffer that holds these words, for results and for shaders.
    fn words(&self, words: &[u32]) -> wgpu::Buffer {
        // Buffers cannot be empty.
        let words = if words.is_empty() { &[0] } else { words };
        let descriptor = wgpu::util::BufferInitDescriptor {
            label: Some("Crater result"),
            contents: bytemuck::cast_slice(words),
            usage: Usage::STORAGE
                | Usage::VERTEX
                | Usage::INDEX
                | Usage::COPY_SRC
                | Usage::COPY_DST,
        };
        self.wgpu_device().create_buffer_init(&descriptor)
    }

    fn floats(&self, values: &[f32]) -> wgpu::Buffer {
        self.words(bytemuck::cast_slice(values))
    }

    /// `length` words, zero until something writes them.
    fn empty(&self, length: usize) -> wgpu::Buffer {
        self.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("Crater result"),
            size: (length.max(1) * 4) as u64,
            usage: Usage::STORAGE
                | Usage::VERTEX
                | Usage::INDEX
                | Usage::COPY_SRC
                | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn run(
        &self,
        pipeline: &wgpu::ComputePipeline,
        count: u32,
        parameters: &[u32],
        buffers: &[&wgpu::Buffer],
    ) {
        if count == 0 {
            return;
        }
        let device = self.wgpu_device();
        let mut bytes: Vec<u8> = parameters.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.resize(bytes.len().next_multiple_of(16), 0);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Crater parameters"),
            contents: &bytes,
            usage: Usage::UNIFORM,
        });
        let entries: Vec<_> = std::iter::once(&uniform)
            .chain(buffers.iter().copied())
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            let groups = count.div_ceil(128);
            pass.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
        }
        self.device.preview_queue().submit([encoder.finish()]);
    }

    /// Copies `count` items, item `i` from row `map[i]` of `source`.
    fn gather(
        &self,
        source: &wgpu::Buffer,
        target: &wgpu::Buffer,
        count: usize,
        layout: Layout,
        map: Option<&wgpu::Buffer>,
    ) {
        let (mode, word, flag) = match layout.mode {
            Mode::Copy => (0, 0, 0),
            Mode::FromF64 => (1, 0, 0),
            Mode::SignedRoot => (2, 0, 0),
            Mode::Flagged(word, flag) => (3, word, flag),
            Mode::Direction => (4, 0, 0),
        };
        let count = count as u32;
        let parameters = [
            count,
            layout.components,
            layout.stride,
            layout.first,
            layout.start,
            map.is_some().into(),
            mode,
            word,
            flag,
        ];
        let none = map.is_none().then(|| self.words(&[]));
        let map = map.or(none.as_ref()).expect("one of the two");
        self.run(
            self.shader(Shader::Gather),
            count,
            &parameters,
            &[source, target, map],
        );
    }

    /// One value or row for each vertex of the mesh, from one per vertex of
    /// the joined shape.
    fn per_vertex_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        source: &wgpu::Buffer,
        layout: Layout,
        missing: u32,
    ) -> Result<(wgpu::Buffer, usize)> {
        let map = cache.kept.vertices.get();
        let map = match map {
            Some(map) => map,
            None => {
                let words = self.words(&mesh.joined_vertices()?);
                cache.kept.vertices.get_or_init(|| words)
            }
        };
        let count = mesh.mesh.vertex_count();
        let length = count * layout.components as usize;
        let target = match missing {
            0 => self.empty(length),
            word => self.words(&vec![word; length]),
        };
        self.gather(source, &target, count, layout, Some(map));
        Ok((target, length))
    }

    /// The same for triangles. The ones without area have none in the shape.
    fn per_triangle_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        source: &wgpu::Buffer,
        layout: Layout,
        missing: u32,
    ) -> Result<(wgpu::Buffer, usize)> {
        let count = mesh.mesh.triangle_count();
        let shape = mesh.shape()?;
        let map = cache.kept.triangles.get_or_init(|| {
            let mut map = vec![NONE; count];
            for t in 0..shape.mesh.triangle_count() as u32 {
                map[shape.source(t) as usize] = t;
            }
            self.words(&map)
        });
        let length = count * layout.components as usize;
        let target = match missing {
            0 => self.empty(length),
            word => self.words(&vec![word; length]),
        };
        self.gather(source, &target, count, layout, Some(map));
        Ok((target, length))
    }

    fn moving<'a>(&self, mesh: &MeshHandle, cache: &'a GpuMeshCache) -> Result<&'a Moving> {
        if let Some(moving) = cache.kept.moving.get() {
            return Ok(moving);
        }
        let moving = self.movable(mesh.channels()?, &mesh.shape()?.mesh);
        Ok(cache.kept.moving.get_or_init(|| moving))
    }

    /// `shape` has the triangles of `channels`, with its vertices joined.
    fn movable(&self, channels: Mesh, shape: &Mesh) -> Moving {
        let mut source = vec![NONE; channels.vertex_count()];
        let corners = || {
            let own = channels.triangles().as_flattened().iter();
            own.zip(shape.triangles().as_flattened())
        };
        for (&own, &joined) in corners() {
            source[own as usize] = joined;
        }
        let normals = channels.attributes().normals.as_ref().map(|old| {
            let groups = smooth_groups(old, shape, corners());
            SmoothGroups {
                triangles: self.words(shape.triangles().as_flattened()),
                offsets: self.words(&groups.0),
                members: self.words(&groups.1),
            }
        });
        Moving {
            source: self.words(&source),
            channels,
            normals,
        }
    }

    /// The mesh with new positions, given for the joined shape.
    fn moved_gpu(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        positions: &wgpu::Buffer,
        stride: u32,
    ) -> Result<GpuArrays> {
        self.moved_on_gpu(self.moving(mesh, cache)?, positions, stride)
    }

    fn moved_on_gpu(
        &self,
        moving: &Moving,
        positions: &wgpu::Buffer,
        stride: u32,
    ) -> Result<GpuArrays> {
        let (channels, count) = (&moving.channels, moving.channels.vertex_count());
        let new = self.floats(channels.vertices().as_flattened());
        let place = layout(3, stride, 0);
        self.gather(positions, &new, count, place, Some(&moving.source));
        let mut arrays = GpuArrays::new().with("positions", "f32", new, count * 3);
        let attributes = channels.attributes();
        if let (Some(old), Some(groups)) = (&attributes.normals, &moving.normals) {
            let normals = self.floats(old.as_flattened());
            self.run(
                self.shader(Shader::Normals),
                count as u32,
                &[count as u32, stride],
                &[
                    positions,
                    &normals,
                    &groups.triangles,
                    &groups.offsets,
                    &groups.members,
                ],
            );
            arrays = arrays.with("normals", "f32", normals, count * 3);
        }
        if let Some(uvs) = &attributes.tex_coords_0 {
            arrays = arrays.with("uvs", "f32", self.floats(uvs.as_flattened()), count * 2);
        }
        if let Some(colors) = &attributes.colors_0 {
            let buffer = self.floats(colors.as_flattened());
            arrays = arrays.with("colors", "f32", buffer, count * 4);
        }
        if let Some(materials) = channels.triangle_materials() {
            #[cfg(target_arch = "wasm32")]
            let with = arrays.field("materials", Uint32Array::from(materials));
            #[cfg(not(target_arch = "wasm32"))]
            let with = arrays.with("materials", "u32", self.words(materials), materials.len());
            arrays = with;
        }
        let indices = channels.triangles().as_flattened();
        Ok(arrays.with("indices", "u32", self.words(indices), indices.len()))
    }

    /// Distances with a sign, as the engine's queries leave them.
    async fn distances_of(&self, batch: &mut GpuPreparedClosestPointBatch) -> Result<GpuArrays> {
        let count = batch.query_count();
        let mut running = batch.project_resident().map_err(err)?;
        // The few signs that 32 bits cannot decide are put right in here.
        running.wait_retain().await.map_err(err)?;
        let values = self.empty(count);
        let root = layout(1, 4, 3).mode(Mode::SignedRoot);
        self.gather(running.buffer(), &values, count, root, None);
        Ok(GpuArrays::new().with("values", "f32", values, count))
    }

    async fn edge_table(&self, shape: &Mesh) -> Result<GpuEdgeFaceCsr> {
        let count = u32::try_from(shape.vertex_count()).map_err(err)?;
        let edges = u32::try_from(shape.triangle_count() * 3).map_err(err)?;
        let prepared = self
            .device
            .prepare_adjacency(count, shape.triangles(), edges);
        let mut prepared = prepared.await.map_err(err)?;
        let running = prepared.compute_resident().map_err(err)?;
        running.download().await.map_err(err)
    }

    async fn geodesic_field(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        sources: &[u32],
        settings: &Settings<'_>,
    ) -> Result<GeodesicField> {
        let surface = self.geodesic_graph(mesh, cache, settings)?;
        let mut surface = surface.borrow_mut();
        let running = surface.distances_resident(sources).map_err(err)?;
        running.download().await.map_err(err)
    }

    fn geodesic_graph(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: &Settings<'_>,
    ) -> Result<Rc<RefCell<GpuPreparedGeodesic>>> {
        settings.refuse(&["exact"])?;
        let options = settings.geodesic(false)?;
        let mut kept = cache.kept.geodesic.borrow_mut();
        if let Some((_, graph)) = kept.iter().find(|(of, _)| *of == options) {
            return Ok(graph.clone());
        }
        let graph = mesh.geodesic_surface(false, settings)?;
        let graph = self.device.prepare_geodesic(&graph).map_err(err)?;
        let graph = Rc::new(RefCell::new(graph));
        kept.push((options, graph.clone()));
        Ok(graph)
    }

    async fn copies(&self) -> Result<&GpuMeshCopyEngine> {
        if self.tools.copies.get().is_none() {
            let engine = GpuMeshCopyEngine::new(self.device.clone()).await;
            let _ = self.tools.copies.set(engine.map_err(err)?);
        }
        Ok(self.tools.copies.get().expect("just made"))
    }

    fn solid<'a>(
        &self,
        mesh: &MeshHandle,
        cache: &'a GpuMeshCache,
    ) -> Result<&'a GpuPreparedMeshQuery> {
        let shape = &mesh.shape()?.mesh;
        made(&cache.solid, || self.device.prepare_mesh_query(shape))
    }
}

/// For each vertex the triangles of the shape whose faces its normal
/// averages, as offsets and a list. The corners at one position that had the
/// same normal share them.
fn smooth_groups<'a>(
    old: &[[f32; 3]],
    shape: &Mesh,
    corners: impl Iterator<Item = (&'a u32, &'a u32)>,
) -> (Vec<u32>, Vec<u32>) {
    let mut groups: Vec<Vec<(Vec3, Vec<u32>)>> = vec![Vec::new(); shape.vertex_count()];
    let mut group_of = vec![(NONE, 0); old.len()];
    for (corner, (&own, &joined)) in corners.enumerate() {
        let direction = Vec3::from(old[own as usize]);
        let here = &mut groups[joined as usize];
        let known = here
            .iter()
            .position(|(other, _)| other.dot(direction) > 0.99);
        let at = known.unwrap_or_else(|| {
            here.push((direction, Vec::new()));
            here.len() - 1
        });
        here[at].1.push(corner as u32 / 3);
        group_of[own as usize] = (joined, at);
    }
    let row = |&(joined, at): &(u32, usize)| match joined {
        NONE => &[][..],
        joined => &groups[joined as usize][at].1[..],
    };
    let members = group_of.iter().flat_map(|group| row(group).iter().copied());
    (
        offsets(group_of.iter().map(|group| row(group).len())),
        members.collect(),
    )
}

/// Operations on one mesh whose results stay on the GPU.
#[wasm_bindgen]
impl GpuMeshEngine {
    pub async fn smooth(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        iterations: u32,
        keep_volume: bool,
        settings: Value,
    ) -> Result<GpuArrays> {
        let options = Settings(&settings).smoothing(iterations, keep_volume)?;
        let shape = &mesh.shape()?.mesh;
        let smoothing = made(&cache.kept.smoothing, || {
            let prepared = PreparedMeshSmoothing::new(shape);
            self.device
                .prepare_mesh_smoothing(&prepared)
                .map(RefCell::new)
        })?;
        let mut smoothing = smoothing.borrow_mut();
        let running = smoothing.smooth_resident(options);
        let running = running.map_err(err)?;
        let moved = self.moved_gpu(mesh, cache, running.buffer(), 4)?;
        listening! {
            let found = running.download().await.map_err(err)?;
            reports::note(&found, vec![mesh.as_input()?]);
            reports::same(mesh, &mesh.channels()?)?;
            return Ok(moved);
        }
        running.wait().await.map_err(err)?;
        Ok(moved)
    }

    #[wasm_bindgen(js_name = vertexNormals)]
    pub async fn vertex_normals(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<GpuArrays> {
        let weights = Settings(&settings).normal_weights()?;
        let asset = self.normal_asset(mesh, cache)?;
        let mut asset = asset.borrow_mut();
        let running = match weights {
            VertexNormalWeighting::Area => asset.compute_vertex_normals_resident(),
            VertexNormalWeighting::Angle => asset.compute_angle_weighted_vertex_normals_resident(),
            VertexNormalWeighting::Uniform => asset.compute_uniform_vertex_normals_resident(),
        };
        let mut running = running.map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let row = layout(3, 4, 0);
        let (values, length) = self.per_vertex_gpu(mesh, cache, running.buffer(), row, 0)?;
        Ok(GpuArrays::new().with("values", "f32", values, length))
    }

    #[wasm_bindgen(js_name = faceNormals)]
    pub async fn face_normals(&self, mesh: &MeshHandle, cache: &GpuMeshCache) -> Result<GpuArrays> {
        let asset = self.normal_asset(mesh, cache)?;
        let mut asset = asset.borrow_mut();
        let mut running = asset.compute_face_normals_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let row = layout(3, 4, 0);
        let (values, length) = self.per_triangle_gpu(mesh, cache, running.buffer(), row, 0)?;
        Ok(GpuArrays::new().with("values", "f32", values, length))
    }

    pub async fn curvature(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<GpuArrays> {
        let options = Settings(&settings).curvature()?;
        let shape = &mesh.shape()?.mesh;
        let prepare = || {
            self.device
                .prepare_curvature(shape, options)
                .map(RefCell::new)
        };
        let own;
        let curvature = if options == CurvatureOptions::default() {
            made(&cache.kept.curvature, prepare)?
        } else {
            own = prepare().map_err(err)?;
            &own
        };
        let mut curvature = curvature.borrow_mut();
        let running = curvature.analyze_resident().map_err(err)?;
        let mut arrays = GpuArrays::new();
        for (name, word, flag) in CURVATURES {
            let row = layout(1, 16, word).mode(Mode::Flagged(13, flag));
            let (values, length) = self.per_vertex_gpu(mesh, cache, running.buffer(), row, NAN)?;
            arrays = arrays.with(name, "f32", values, length);
        }
        let details = Settings(&settings).flag("details")? == Some(true);
        #[cfg(not(target_arch = "wasm32"))]
        let quick = !details && !reports::on();
        #[cfg(target_arch = "wasm32")]
        let quick = !details;
        if quick {
            running.wait().await.map_err(err)?;
            return Ok(arrays);
        }
        let found = running.download().await.map_err(err)?;
        note!(&found, mesh.as_input()?);
        if !details {
            return Ok(arrays);
        }
        let (kinds, index, curvedness) = mesh.curvature_details(&found)?;
        Ok(arrays
            .field("kinds", kinds)
            .field("shapeIndex", index)
            .field("curvedness", curvedness))
    }

    pub async fn geodesics(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        sources: Vec<u32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let sources = mesh.joined_ids(&sources)?;
        listening! {
            let surface = mesh.geodesic_surface(false, &Settings(&settings))?;
            reports::note(surface.topology(), vec![mesh.as_input()?]);
        }
        let surface = self.geodesic_graph(mesh, cache, &Settings(&settings))?;
        let mut surface = surface.borrow_mut();
        let mut running = surface.distances_resident(&sources).map_err(err)?;
        running.wait().await.map_err(err)?;
        let row = layout(1, 2, 0).mode(Mode::FromF64);
        let distances = running.distances_buffer();
        let (values, length) = self.per_vertex_gpu(mesh, cache, distances, row, INFINITY)?;
        Ok(GpuArrays::new().with("values", "f32", values, length))
    }

    /// The same way as the CPU's, without its exact form.
    #[wasm_bindgen(js_name = geodesicPath)]
    pub async fn geodesic_path(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        from: u32,
        to: u32,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        let ends = mesh.joined_ids(&[from, to])?;
        let field = self.geodesic_field(mesh, cache, &ends[..1], &settings);
        mesh.walked_path(&field.await?, ends[1])
    }

    #[wasm_bindgen(js_name = nearestSources)]
    pub async fn nearest_sources(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        sources: Vec<u32>,
        settings: Value,
    ) -> Result<Int32Array> {
        let settings = Settings(&settings);
        let joined = mesh.joined_ids(&sources)?;
        let field = self.geodesic_field(mesh, cache, &joined, &settings).await?;
        let count = mesh.shape()?.mesh.vertex_count() as u32;
        let nearest: Vec<_> = (0..count)
            .map(|v| Ok(field.nearest_source(v).map_err(err)?.unwrap_or(NONE)))
            .collect::<Result<_>>()?;
        mesh.source_places(&joined, &nearest)
    }

    #[wasm_bindgen(js_name = segmentFrom)]
    pub async fn segment_from(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        triangles: Vec<u32>,
        labels: Vec<u32>,
        angle: f64,
        rest: bool,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        settings.refuse(&["normalAngle"])?;
        let curvature = mesh.face_values(&settings)?;
        let groups = mesh.gpu_groups(&settings)?;
        let seeds = mesh.seeds(&triangles, &labels)?;
        let mut options = settings.segmentation(angle)?;
        if rest {
            options.unseeded_face_policy = UnseededFacePolicy::AutomaticRegions;
        }
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let segmentation = made(&cache.kept.segmentation, || {
            self.device.prepare_segmentation(asset).map(RefCell::new)
        })?;
        let mut segmentation = segmentation.borrow_mut();
        let signals = FaceSegmentationSignals {
            curvature: curvature.as_deref(),
            feature_labels: groups.as_deref(),
        };
        let running = segmentation.segment_from_seeds_resident(asset, signals, &seeds, options);
        let found = running.map_err(err)?.download().await.map_err(err)?;
        note!(&found, mesh.as_input()?);
        let faces = (0..mesh.shape()?.mesh.triangle_count())
            .map(|t| (found.seed_label(t), found.region(t)));
        mesh.seeded_labels(faces, labels.iter().copied().max().unwrap_or(0))
    }

    /// Every edge once: x, y, z of both ends.
    pub async fn edges(&self, mesh: &MeshHandle) -> Result<Float32Array> {
        let shape = &mesh.shape()?.mesh;
        let table = self.edge_table(shape).await?;
        let ends = table.edges.as_flattened().iter();
        let points: Vec<_> = ends.map(|&v| shape.vertices()[v as usize]).collect();
        Ok(f32s(points.as_flattened()))
    }

    #[wasm_bindgen(js_name = triangleNeighbors)]
    pub async fn triangle_neighbors(&self, mesh: &MeshHandle) -> Result<Int32Array> {
        let shape = mesh.shape()?;
        let table = self.edge_table(&shape.mesh).await?;
        let mut all = vec![-1i32; mesh.mesh.triangle_count() * 3];
        for (edge, faces) in table.offsets.windows(2).enumerate() {
            let [a, b] = table.face_ids[faces[0] as usize..faces[1] as usize] else {
                continue;
            };
            for (own, other) in [(a, b), (b, a)] {
                let corners = shape.mesh.triangles()[own as usize];
                let mut ends = table.edges[edge];
                ends.sort_unstable();
                for side in 0..3 {
                    let mut here = [corners[side], corners[(side + 1) % 3]];
                    here.sort_unstable();
                    if here == ends {
                        all[shape.source(own) as usize * 3 + side] = shape.source(other) as i32;
                    }
                }
            }
        }
        Ok(Int32Array::from(all.as_slice()))
    }

    /// The GPU finds the edges with one triangle, the CPU puts them in a row.
    #[wasm_bindgen(js_name = openEdges)]
    pub async fn open_edges(&self, mesh: &MeshHandle) -> Result<Contours> {
        let shape = &mesh.shape()?.mesh;
        let table = self.edge_table(shape).await?;
        let mut next = std::collections::BTreeMap::new();
        let mut ends = std::collections::HashSet::new();
        for (edge, faces) in table.offsets.windows(2).enumerate() {
            if faces[1] - faces[0] != 1 {
                continue;
            }
            let [a, b] = table.edges[edge];
            let triangle = shape.triangles()[table.face_ids[faces[0] as usize] as usize];
            let along = (0..3).any(|i| [triangle[i], triangle[(i + 1) % 3]] == [a, b]);
            let (from, to) = if along { (a, b) } else { (b, a) };
            // Where rims touch or do not go around, the CPU sorts them out.
            if next.insert(from, to).is_some() || !ends.insert(to) {
                return mesh.open_edges();
            }
        }
        if next.keys().any(|v| !ends.contains(v)) {
            return mesh.open_edges();
        }
        let mut contours = Contours::default();
        let mut count = 0;
        while let Some((start, mut at)) = next.pop_first() {
            let mut line = vec![start];
            while at != start {
                line.push(at);
                at = next
                    .remove(&at)
                    .ok_or_else(|| err("a rim does not close"))?;
            }
            contours.push_line(line.iter().map(|&v| shape.vertices()[v as usize]), true);
            count += 1;
        }
        contours.end_layer(count);
        Ok(contours)
    }

    pub async fn components(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<GpuArrays> {
        let connected = Settings(&settings).connectivity()?;
        let mut components = self.parts(mesh, cache, connected)?.borrow_mut();
        let mut running = components.analyze_resident().map_err(err)?;
        let count = running.wait_retain().await.map_err(err)?;
        let row = layout(1, 1, 0);
        let labels = running.labels_buffer();
        let (values, length) = self.per_triangle_gpu(mesh, cache, labels, row, NONE)?;
        Ok(GpuArrays::new()
            .field("count", count)
            .with("labels", "i32", values, length))
    }

    pub async fn segment(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        angle: f64,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        settings.refuse(&["normalAngle"])?;
        let curvature = mesh.face_values(&settings)?;
        let groups = mesh.gpu_groups(&settings)?;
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
        let running = segmentation.segment_resident(asset, signals, options);
        let mut running = running.map_err(err)?;
        let count = running.wait_retain().await.map_err(err)?;
        let row = layout(1, 1, 0);
        let regions = running.regions_buffer();
        let (values, length) = self.per_triangle_gpu(mesh, cache, regions, row, NONE)?;
        listening! {
            let found = running.download().await.map_err(err)?;
            reports::note(&found, vec![mesh.as_input()?]);
        }
        Ok(GpuArrays::new()
            .field("count", count)
            .with("labels", "i32", values, length))
    }

    #[wasm_bindgen(js_name = sharpEdges)]
    pub async fn sharp_edges(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        angle: f64,
    ) -> Result<GpuArrays> {
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let creases = made(&cache.kept.creases, || {
            self.device.prepare_creases(asset).map(RefCell::new)
        })?;
        let mut creases = creases.borrow_mut();
        let mut running = creases.extract_resident(angle.to_radians()).map_err(err)?;
        let ends = running.wait_retain().await.map_err(err)? as usize * 2;
        let values = self.empty(ends * 3);
        let (row, positions) = (layout(3, 4, 0), asset.position_buffer());
        self.gather(positions, &values, ends, row, Some(running.buffer()));
        Ok(GpuArrays::new().with("values", "f32", values, ends * 3))
    }

    pub async fn sample(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        count: u32,
        seed: u32,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        settings.refuse(&["minDistance", "attempts", "exactCount"])?;
        let options = settings.sampling(count, seed)?;
        let sampler = match cache.kept.sampler.get() {
            Some(sampler) => sampler,
            None => {
                let preparation = SurfaceSamplerPreparationOptions::default();
                let host = PreparedSurfaceSampler::new(&mesh.mesh, preparation).map_err(err)?;
                made(&cache.kept.sampler, || {
                    self.device.prepare_surface_sampler(host).map(RefCell::new)
                })?
            }
        };
        let mut sampler = sampler.borrow_mut();
        let mut running = sampler.sample_resident(options).map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let count = count as usize;
        let [points, normals] = [(); 2].map(|_| self.empty(count * 3));
        let triangles = self.empty(count);
        for index in 0..running.chunk_count() {
            let chunk = running.chunk(index).expect("within the count");
            let start = chunk.first as u32;
            let rows = [
                (chunk.positions, &points, layout(3, 3, 0)),
                (chunk.geometric_normals, &normals, layout(3, 3, 0)),
                (chunk.provenance, &triangles, layout(1, 7, 0)),
            ];
            for (source, target, row) in rows {
                self.gather(source, target, chunk.len, Layout { start, ..row }, None);
            }
        }
        listening! {
            let found = running.download().await.map_err(err)?;
            reports::note(&found, vec![Default::default()]);
        }
        Ok(GpuArrays::new()
            .with("points", "f32", points, count * 3)
            .with("normals", "f32", normals, count * 3)
            .with("triangles", "u32", triangles, count))
    }

    #[wasm_bindgen(js_name = signedDistances)]
    pub async fn signed_distances(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let fill = Settings(&settings).fill()?;
        let query = self.solid(mesh, cache)?;
        let mut batch = query
            .prepare_signed_distances(&points_of(&points)?, fill)
            .map_err(err)?;
        self.distances_of(&mut batch).await
    }

    #[wasm_bindgen(js_name = distanceField)]
    pub async fn distance_field(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        size: Vec<u32>,
        padding: f64,
        sign: String,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        // The CPU's request holds the checks.
        let request = distance_request(&size, padding, &sign, &settings)?;
        let dimensions = request.dimensions;
        if dimensions.contains(&0) || !(padding >= 0.0 && padding.is_finite()) {
            return Err(err("the grid needs a size and a padding of 0 or more"));
        }
        let samples = dimensions.into_iter().map(u64::from);
        let samples = samples.fold(1, u64::saturating_mul);
        if samples > request.limits.max_samples {
            return Err(err(format!(
                "a distance field of {samples} samples is above the limit of {}",
                request.limits.max_samples
            )));
        }
        let bounds = mesh.shape()?.mesh.bounds();
        let [min, max] = [bounds.min, bounds.max].map(|p| p.as_dvec3().to_array());
        let mut grid = DistanceGrid {
            origin: min.map(|v| v - padding),
            step: [0.0; 3],
            dimensions,
        };
        for axis in 0..3 {
            let length = max[axis] - min[axis] + 2.0 * padding;
            match dimensions[axis] {
                1 => grid.origin[axis] += length * 0.5,
                n => grid.step[axis] = length / f64::from(n - 1),
            }
        }
        let query = self.solid(mesh, cache)?;
        let mut arrays = if settings.flag("triangles")? == Some(true) {
            let batch = query.prepare_distance_map_with_triangles(grid, request.sign);
            let mut batch = batch.map_err(err)?;
            let running = batch.project_resident().map_err(err)?;
            let found = running.download_signed_distances_with_triangles().await;
            let (values, nearest) = found.map_err(err)?;
            let shape = mesh.shape()?;
            let nearest: Vec<_> = nearest.into_iter().map(|t| shape.source(t)).collect();
            let values: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
            GpuArrays::new()
                .with("values", "f32", self.words(&values), values.len())
                .with("triangles", "u32", self.words(&nearest), nearest.len())
        } else {
            let batch = query.prepare_distance_map(grid, request.sign);
            self.distances_of(&mut batch.map_err(err)?).await?
        };
        arrays.fields = field_reply(&grid);
        Ok(arrays)
    }
}

/// New meshes that stay on the GPU.
#[wasm_bindgen]
impl GpuMeshEngine {
    pub async fn extract(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        triangles: Vec<u32>,
        settings: Value,
    ) -> Result<GpuArrays> {
        let options = Settings(&settings).subset()?;
        let asset = made(&cache.kept.whole, || self.device.prepare_mesh(&mesh.mesh))?;
        let part = GpuMeshCopyInstance::subset(asset, Mat4::IDENTITY, &triangles);
        listening! {
            let maps = self.copy_maps(&[part], options).await?;
            let of = |all: &[crater::MeshElementSource]| all.iter().map(|v| v.element as i32).collect();
            let vertices = of(&maps.output_vertex_sources);
            let faces = of(&maps.output_triangle_sources);
            reports::source(Some(Source::of_vertices(&mesh.mesh, faces, vertices)));
            reports::note(&maps, vec![Default::default()]);
        }
        self.copied(&[part], options).await
    }

    pub async fn merge(&self, mut meshes: Merger, settings: Value) -> Result<GpuArrays> {
        meshes.match_channels()?;
        let assets = meshes
            .0
            .iter()
            .map(|(mesh, _)| self.device.prepare_mesh(mesh));
        let assets: Vec<_> = assets.collect::<std::result::Result<_, _>>().map_err(err)?;
        let placed = assets.iter().zip(&meshes.0);
        let placed: Vec<_> = placed
            .map(|(asset, (_, matrix))| GpuMeshCopyInstance::all(asset, *matrix))
            .collect();
        let options = MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            limits: Settings(&settings).limits()?,
        };
        listening! {
            let (maps, mesh) = self.copy_mesh(&placed, options).await?;
            meshes.sources(&mesh);
            reports::note(&maps, vec![Default::default(); placed.len()]);
        }
        let [vertices, triangles] = meshes.starts();
        Ok(self
            .copied(&placed, options)
            .await?
            .field("vertexStarts", u32s(&vertices))
            .field("triangleStarts", u32s(&triangles)))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuMeshEngine {
    /// The same copy once more, with the numbers of its source.
    async fn copy_mesh(
        &self,
        parts: &[GpuMeshCopyInstance<'_>],
        options: MeshSubsetOptions,
    ) -> Result<(crater::GpuMeshCopyMaps, Mesh)> {
        let options = GpuMeshCopyOptions {
            vertex_indexing: options.vertex_indexing,
            limits: options.limits,
            ..Default::default()
        };
        let copies = self.copies().await?;
        let found = copies.copy_instances_resident(parts, options);
        let found = found.map_err(err)?.download().await.map_err(err)?;
        Ok((found.maps, found.mesh))
    }

    async fn copy_maps(
        &self,
        parts: &[GpuMeshCopyInstance<'_>],
        options: MeshSubsetOptions,
    ) -> Result<crater::GpuMeshCopyMaps> {
        Ok(self.copy_mesh(parts, options).await?.0)
    }

    /// The first `count` whole numbers of a buffer.
    async fn numbers(&self, from: &wgpu::Buffer, count: usize) -> Result<Vec<i32>> {
        let words = self.read_words(from, 0, count as u64).await?;
        Ok(words.into_iter().map(|word| word as i32).collect())
    }
}

impl GpuMeshEngine {
    async fn copied(
        &self,
        parts: &[GpuMeshCopyInstance<'_>],
        options: MeshSubsetOptions,
    ) -> Result<GpuArrays> {
        let options = GpuMeshCopyOptions {
            vertex_indexing: options.vertex_indexing,
            limits: options.limits,
            ..Default::default()
        };
        let copies = self.copies().await?;
        let mut found = copies
            .copy_instances_resident(parts, options)
            .map_err(err)?;
        found.wait().await.map_err(err)?;
        let (vertices, triangles) = (found.vertex_count(), found.triangle_count());
        let buffers = MeshBuffers {
            positions: found.position_buffer(),
            normals: found.normal_buffer(),
            tangents: found.tangent_buffer(),
            uvs: found.tex_coord_0_buffer(),
            colors: found.color_0_buffer(),
            materials: found.triangle_material_buffer(),
            indices: found.index_buffer(),
        };
        Ok(self.gathered(&buffers, vertices, triangles))
    }

    /// Copies a mesh as `gpu_mesh_ops` leaves it.
    fn gathered(&self, from: &MeshBuffers<'_>, vertices: usize, triangles: usize) -> GpuArrays {
        let mut arrays = GpuArrays::new();
        for (name, kind, buffer, count, row) in [
            (
                "positions",
                "f32",
                Some(from.positions),
                vertices,
                layout(3, 4, 0),
            ),
            ("normals", "f32", from.normals, vertices, layout(3, 4, 0)),
            ("tangents", "f32", from.tangents, vertices, layout(4, 4, 0)),
            ("uvs", "f32", from.uvs, vertices, layout(2, 2, 0)),
            ("colors", "f32", from.colors, vertices, layout(4, 4, 0)),
            (
                "materials",
                "u32",
                from.materials,
                triangles,
                layout(1, 1, 0),
            ),
            (
                "indices",
                "u32",
                Some(from.indices),
                triangles,
                layout(3, 3, 0),
            ),
        ] {
            let Some(buffer) = buffer else { continue };
            let length = count * row.components as usize;
            let own = self.empty(length);
            self.gather(buffer, &own, count, row, None);
            arrays = arrays.with(name, kind, own, length);
        }
        arrays
    }
}

struct MeshBuffers<'a> {
    positions: &'a wgpu::Buffer,
    normals: Option<&'a wgpu::Buffer>,
    tangents: Option<&'a wgpu::Buffer>,
    uvs: Option<&'a wgpu::Buffer>,
    colors: Option<&'a wgpu::Buffer>,
    materials: Option<&'a wgpu::Buffer>,
    indices: &'a wgpu::Buffer,
}

/// Results that the CPU puts together.
#[wasm_bindgen]
impl GpuMeshEngine {
    pub async fn separate(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<Value> {
        let connected = Settings(&settings).connectivity()?;
        let mut components = self.parts(mesh, cache, connected)?.borrow_mut();
        let found = components.analyze_resident().map_err(err)?;
        let found = found.download().await.map_err(err)?;
        let parts = mesh.parts_of(&found.triangle_components, found.component_sizes.len())?;
        Ok(list(parts.iter().map(mesh_data)))
    }

    /// The GPU looks for places where the plate cuts itself.
    pub async fn thicken(
        &self,
        mesh: &MeshHandle,
        thickness: f64,
        side: String,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        let options = settings.offset()?;
        let shape = &mesh.shape()?.mesh;
        let operation = plate(thickness, &side)?;
        let unchecked = MeshOffsetOptions {
            intersections: OffsetIntersectionPolicy::Unchecked,
            ..options
        };
        // Its triangles prepare the search.
        let first = offset_mesh(shape, operation, unchecked).map_err(err)?.mesh;
        let mut embedding = self.device.prepare_offset_embedding(&first).map_err(err)?;
        let offset = PreparedMeshOffset::new(shape, options).map_err(err)?;
        let result = offset.apply_gpu(operation, &mut embedding).await;
        mesh.plate_reply(&result.map_err(err)?, &settings)
    }

    pub async fn subdivide(
        &self,
        mesh: &MeshHandle,
        levels: u32,
        smooth: bool,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        let copies = self.copies().await?;
        #[cfg(not(target_arch = "wasm32"))]
        let steps = RefCell::new(crate::ops::told::Subdivided::new(mesh, smooth)?);
        let next = async |mesh: Mesh, scheme| -> Result<Mesh> {
            let asset = self.device.prepare_mesh(&mesh).map_err(err)?;
            let options = settings.subdivision(scheme)?;
            let limits = settings.limits::<MeshOpsLimits>()?;
            let mut plan = copies
                .prepare_subdivision(&asset, options, limits)
                .map_err(err)?;
            let fine = plan.subdivide_resident().map_err(err)?;
            let fine = fine.download().await.map_err(err)?;
            listening! {
                let mut steps = steps.borrow_mut();
                if scheme == SubdivisionScheme::Midpoint {
                    steps.faces(&fine.triangle_provenance);
                }
                if (scheme == SubdivisionScheme::Loop) == smooth {
                    steps.gpu_level(&fine.vertex_origins, &fine.triangle_provenance);
                }
            }
            Ok(fine.mesh)
        };
        let mut channels = mesh.channels()?;
        let mut shape = mesh.shape()?.mesh.clone();
        for _ in 0..levels {
            channels = next(channels, SubdivisionScheme::Midpoint).await?;
            if smooth {
                shape = next(shape, SubdivisionScheme::Loop).await?;
            }
        }
        listening!(steps.borrow().done(mesh, &channels));
        Ok(mesh_data(&if smooth {
            on_positions(&channels, &shape)?
        } else {
            channels
        }))
    }

    pub async fn offset(&self, mesh: &MeshHandle, distance: f64, settings: Value) -> Result<Value> {
        let settings = Settings(&settings);
        let options = settings.offset()?;
        let shape = &mesh.shape()?.mesh;
        let offset = PreparedMeshOffset::new(shape, options).map_err(err)?;
        // The result has the triangles of the source.
        let mut embedding = self.device.prepare_offset_embedding(shape).map_err(err)?;
        let operation = OffsetOperation::Surface { distance };
        let result = offset.apply_gpu(operation, &mut embedding).await;
        mesh.offset_reply(&result.map_err(err)?, &settings)
    }

    /// Equal vertices only: the engine joins near ones on the CPU.
    pub async fn weld(&self, mesh: &MeshHandle, settings: Value) -> Result<Value> {
        let settings = Settings(&settings);
        settings.refuse(&["average"])?;
        let options = settings.weld(0.0)?;
        let mut cleanup = self.device.prepare_mesh_cleanup(&mesh.mesh).map_err(err)?;
        #[cfg(not(target_arch = "wasm32"))]
        let mut running = cleanup.cleanup_resident(options).map_err(err)?;
        #[cfg(target_arch = "wasm32")]
        let running = cleanup.cleanup_resident(options).map_err(err)?;
        listening! {
            let counts = running.wait_retain().await.map_err(err)?;
            let vertices = self.numbers(running.vertex_source_buffer(), counts.vertex_count);
            let vertices = vertices.await?;
            let faces = self.numbers(running.triangle_source_buffer(), counts.triangle_count);
            let from = Source::of_vertices(&mesh.mesh, faces.await?, vertices);
            reports::source(Some(from));
        }
        Ok(mesh_data(&running.download().await.map_err(err)?))
    }

    pub async fn orient(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        settings: Value,
    ) -> Result<Value> {
        let options = Settings(&settings).orientation()?;
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let mut orientation = self
            .device
            .prepare_orientation(asset, options)
            .map_err(err)?;
        let running = orientation.orient_resident().map_err(err)?;
        let result = running.download_result(asset).await.map_err(err)?;
        note!(&result.report, mesh.as_input()?);
        mesh.turned(&result.report.flipped_triangles)
    }

    pub async fn deform(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        vertices: Vec<u32>,
        targets: Vec<f32>,
        settings: Value,
    ) -> Result<Value> {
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
        let result = prepared.deform_gpu(constraints, &mut solver).await;
        let result = result.map_err(err)?;
        let moved = mesh.moved(&result.mesh)?;
        listening!(mesh.deformed(&result, &moved)?);
        Ok(mesh_reply(&moved)
            .set("converged", result.report.converged)
            .done())
    }

    pub async fn collisions(
        &self,
        a: &MeshHandle,
        matrix_a: Vec<f32>,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        settings: Value,
    ) -> Result<Uint32Array> {
        let options = Settings(&settings).collision()?;
        let (first, second) = (a.collider()?, b.collider()?);
        let query = self.device.prepare_collision(&first, &second);
        let mut query = query.map_err(err)?;
        let first = first.instance(matrix(&matrix_a)?).map_err(err)?;
        let second = second.instance(matrix(&matrix_b)?).map_err(err)?;
        let pairs = query.colliding_pairs(first, second, options);
        let pairs = pairs.await.map_err(err)?;
        let pairs = pairs.iter().map(|p| (p.triangle_a, p.triangle_b));
        Ok(u32s(&a.source_pairs(b, pairs)?))
    }

    pub async fn compare(
        &self,
        a: &MeshHandle,
        matrix_a: Vec<f32>,
        b: &MeshHandle,
        matrix_b: Vec<f32>,
        detail: u32,
        settings: Value,
    ) -> Result<GpuArrays> {
        let settings = Settings(&settings);
        settings.refuse(&["limits"])?;
        let placed = |mesh: &MeshHandle, place: &[f32]| -> Result<Mesh> {
            let (shape, place) = (&mesh.shape()?.mesh, matrix(place)?);
            if place == Mat4::IDENTITY {
                return Ok(shape.clone());
            }
            let vertices = shape.vertices().iter();
            let vertices = vertices.map(|&v| place.transform_point3(v.into()).to_array());
            Mesh::new(vertices.collect(), shape.triangles().to_vec()).map_err(err)
        };
        let meshes = [placed(a, &matrix_a)?, placed(b, &matrix_b)?];
        let one_way = async |from: &Mesh, to: &Mesh| {
            let query = self.device.prepare_mesh_query(to).map_err(err)?;
            let fidelity = query.prepare_sampled_fidelity(from, detail.max(1));
            let mut fidelity = fidelity.map_err(err)?;
            let mut running = fidelity.evaluate_resident().map_err(err)?;
            running.wait_retain().await.map_err(err)?;
            let sums = self.empty(8);
            self.gather(running.buffer(), &sums, 8, layout(1, 1, 0), None);
            Ok::<_, Error>((running.download().await.map_err(err)?, sums))
        };
        let (there, sums_there) = one_way(&meshes[0], &meshes[1]).await?;
        note!(&there, a.as_input()?, b.as_input()?);
        if settings.flag("oneWay")? == Some(true) {
            let result = one_way_reply(
                there.sampled_chamfer_mean_distance,
                there.sampled_chamfer_root_mean_square_distance,
                there.sampled_hausdorff_lower_bound,
                there.covering_hausdorff_upper_bound,
            );
            return Ok(GpuArrays::new()
                .field("result", result)
                .with("aToB", "f32", sums_there, 8)
                .with("bToA", "f32", self.empty(8), 8));
        }
        let (back, sums_back) = one_way(&meshes[1], &meshes[0]).await?;
        note!(&back, b.as_input()?, a.as_input()?);
        let mean = there.sampled_chamfer_mean_distance + back.sampled_chamfer_mean_distance;
        let square = there.sampled_chamfer_root_mean_square_distance.powi(2)
            + back.sampled_chamfer_root_mean_square_distance.powi(2);
        let max = there.sampled_hausdorff_lower_bound;
        let most = there.covering_hausdorff_upper_bound;
        let result = Reply::new()
            .set("mean", mean * 0.5)
            .set("rms", (square * 0.5).sqrt())
            .set("max", max.max(back.sampled_hausdorff_lower_bound))
            .set("maxAtMost", most.max(back.covering_hausdorff_upper_bound))
            .set("rmsAToB", there.sampled_chamfer_root_mean_square_distance)
            .set("rmsBToA", back.sampled_chamfer_root_mean_square_distance)
            .set("maxAToB", there.sampled_hausdorff_lower_bound)
            .set("maxBToA", back.sampled_hausdorff_lower_bound);
        Ok(GpuArrays::new()
            .field("result", result.done())
            .with("aToB", "f32", sums_there, 8)
            .with("bToA", "f32", sums_back, 8))
    }

    pub async fn align(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f32>,
        method: String,
        initial: Vec<f32>,
        iterations: u32,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        let query = cache.surface(&self.device, &mesh.mesh)?;
        let points = points_of(&points)?;
        match method.as_str() {
            "points" => {
                let options = settings.icp(&initial, iterations)?;
                let mut fit = query.prepare_rigid_icp(&points, options).map_err(err)?;
                let fit = fit.run().await.map_err(err)?;
                note!(&fit.report, Default::default());
                let report = &fit.report;
                Ok(pose_reply(
                    fit.transform,
                    report.iterations.len(),
                    1.0,
                    report.final_root_mean_square_error,
                    Some(report.termination),
                ))
            }
            "planes" => {
                let options = settings.planes(&initial, iterations)?;
                let normals = mesh.mesh.attributes().normals.as_deref();
                let fit = query.prepare_point_to_plane_icp(normals, &points, options);
                let fit = fit.map_err(err)?.run().await.map_err(err)?;
                note!(&fit, Default::default());
                Ok(pose_reply(
                    fit.transform,
                    fit.iterations.len(),
                    1.0,
                    fit.final_root_mean_square_plane_error,
                    Some(fit.termination),
                ))
            }
            "scaled" => {
                let options = similarity_options(&settings, &initial, iterations)?;
                let fit = query.prepare_similarity_icp(&points, options);
                let fit = fit.map_err(err)?.run().await.map_err(err)?;
                note!(&fit.report, Default::default());
                let report = &fit.report;
                Ok(pose_reply(
                    fit.transform,
                    report.iterations.len(),
                    report.final_scale,
                    report.final_root_mean_square_error,
                    Some(report.termination),
                ))
            }
            _ => Err(err("the method must be points, planes or scaled")),
        }
    }

    pub async fn neighbors(
        &self,
        mesh: &MeshHandle,
        rings: u32,
        distance: Option<f64>,
        settings: Value,
    ) -> Result<Value> {
        let settings = Settings(&settings);
        let shape = &mesh.shape()?.mesh;
        let limits = settings.limits::<NeighborhoodLimits>()?;
        let index = VertexNeighborhoodIndex::new(shape, limits).map_err(err)?;
        let options = settings.neighborhood()?;
        let Some(distance) = distance else {
            match rings {
                1 => {
                    let within = KRingSelection::Within;
                    let near = index.all_k_ring_neighborhoods(1, within, options, limits);
                    let near = near.map_err(err)?;
                    let centers = 0..shape.vertex_count() as u32;
                    let hops = centers.flat_map(|v| near.hop_distances(v).unwrap_or(&[]));
                    let hops: Vec<_> = hops.copied().collect();
                    let vertices = near.packed_neighbor_vertices();
                    return mesh.neighbor_reply(near.packed_offsets(), vertices, &hops);
                }
                2 => (),
                _ => return Err(err("the GPU knows 1 or 2 rings; the CPU takes any number")),
            }
            let room = self.two_rings(&index)?;
            let prepared = self.device.prepare_vertex_neighborhoods(&index, room);
            let mut prepared = prepared.await.map_err(err)?;
            let running = prepared.compute_resident().map_err(err)?;
            let found = running.download().await.map_err(err)?;
            let starts: Vec<_> = found.offsets.iter().map(|&v| v as usize).collect();
            return mesh.two_ring_reply(&index, &starts, &found.vertices, options);
        };
        let mut tree = index.prepare_gpu_euclidean(&self.device).map_err(err)?;
        let found = index.all_euclidean_neighbor_ids_gpu(&mut tree, distance, options, limits);
        let found = found.await.map_err(err)?;
        mesh.neighbor_reply(
            found.packed_offsets(),
            found.packed_neighbor_vertices(),
            &[],
        )
    }
}

/// Operations without a mesh.
#[wasm_bindgen]
impl GpuMeshEngine {
    #[wasm_bindgen(js_name = levelSet)]
    pub async fn level_set(
        &self,
        values: Vec<f64>,
        size: Vec<u32>,
        min: Vec<f64>,
        max: Vec<f64>,
        level: f64,
        settings: Value,
    ) -> Result<GpuArrays> {
        let grid = level_grid(&size, &min, &max)?;
        let options = level_options(level, &Settings(&settings))?;
        let host = PreparedLevelSet::from_dense_samples(grid, &values, options.limits);
        let prepared = self.device.prepare_level_set(host.map_err(err)?);
        let mut prepared = prepared.map_err(err)?;
        let mut running = prepared.extract_resident(options).map_err(err)?;
        let counts = running.wait_retain().await.map_err(err)?;
        let vertices = counts.output_vertices as usize;
        let triangles = counts.output_triangles as usize;
        let [positions, indices] = [vertices * 3, triangles * 3].map(|n| self.empty(n));
        let row = layout(3, 3, 0);
        self.gather(running.vertex_buffer(), &positions, vertices, row, None);
        self.gather(running.triangle_buffer(), &indices, triangles, row, None);
        listening!(reports::note(
            &running.download().await.map_err(err)?,
            vec![]
        ));
        Ok(GpuArrays::new()
            .with("positions", "f32", positions, vertices * 3)
            .with("indices", "u32", indices, triangles * 3))
    }

    pub async fn sphere(&self, radius: f32, segments: u32, rings: u32) -> Result<GpuArrays> {
        if self.tools.sphere.get().is_none() {
            let generator = self.device.sphere_generator().await;
            let _ = self.tools.sphere.set(generator.map_err(err)?);
        }
        let generator = self.tools.sphere.get().expect("just made");
        let ball = generator.uv_sphere(radius, segments, rings).await;
        let ball = ball.map_err(err)?;
        let [vertices, triangles] =
            [ball.position_buffer(), ball.index_buffer()].map(|b| b.size() as usize / 12);
        let [positions, normals] = [(); 2].map(|_| self.empty(vertices * 3));
        let indices = self.empty(triangles * 3);
        let row = layout(3, 3, 0);
        self.gather(ball.position_buffer(), &positions, vertices, row, None);
        let out = row.mode(Mode::Direction);
        self.gather(ball.position_buffer(), &normals, vertices, out, None);
        self.gather(ball.index_buffer(), &indices, triangles, row, None);
        Ok(GpuArrays::new()
            .with("positions", "f32", positions, vertices * 3)
            .with("normals", "f32", normals, vertices * 3)
            .with("indices", "u32", indices, triangles * 3))
    }

    /// `undefined` for a mesh with more than places and triangles.
    pub async fn ply(&self, mesh: &MeshHandle) -> Result<Option<Uint8Array>> {
        let exporter = self.exporter().await?;
        let options = MeshExportOptions {
            limits: crate::host::file_limits(),
        };
        let file = exporter.try_export_position_only(&mesh.mesh, options);
        let Some(file) = file.await.map_err(err)? else {
            return Ok(None);
        };
        let file = file.download().await.map_err(err)?;
        Ok(Some(file.bytes.as_slice().into()))
    }

    /// The neighbours of the cloud's own points. The GPU finds the pairs, and
    /// the distances are computed here.
    #[wasm_bindgen(js_name = pointsWithin)]
    pub async fn points_within(&self, points: Vec<f32>, distance: f64) -> Result<Value> {
        let cloud = cloud(&points)?;
        let places = points_of(&points)?;
        let query = self.device.prepare_point_cloud_query(&cloud).map_err(err)?;
        let mut search = query.prepare_radius_neighbors().map_err(err)?;
        let found = search.candidates(distance).await.map_err(err)?;
        let mut starts = vec![0];
        let mut near: Vec<(f64, u32)> = Vec::with_capacity(found.neighbors.len());
        for (point, row) in places.iter().zip(found.offsets.windows(2)) {
            let first = near.len();
            let rows = found.neighbors[row[0]..row[1]].iter();
            let squared = |&other: &u32| {
                let apart = places[other as usize].as_dvec3() - point.as_dvec3();
                (apart.length_squared(), other)
            };
            near.extend(rows.map(squared).filter(|(d, _)| *d <= distance * distance));
            near[first..].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            starts.push(near.len());
        }
        let points: Vec<_> = near.iter().map(|&(_, point)| point).collect();
        let distances: Vec<_> = near.iter().map(|(d, _)| d.sqrt() as f32).collect();
        Ok(Reply::new()
            .set(
                "offsets",
                u32s(&starts.iter().map(|&s| s as u32).collect::<Vec<_>>()),
            )
            .set("points", u32s(&points))
            .set("distances", f32s(&distances))
            .done())
    }

    #[wasm_bindgen(js_name = convexHull)]
    pub async fn convex_hull(&self, points: Vec<f32>, settings: Value) -> Result<Value> {
        let engine = made(&self.tools.hull, || GpuConvexHull::new(&self.device))?;
        let points = rows::<_, 3>(&points, "points")?;
        let hull = engine.hull_geometry_3d(&points, Settings(&settings).hull()?);
        Ok(mesh_data(hull_mesh(&hull.await.map_err(err)?)?))
    }

    pub async fn minkowski(
        &self,
        a: Vec<f32>,
        b: Vec<f32>,
        difference: bool,
        settings: Value,
    ) -> Result<Value> {
        let engine = made(&self.tools.minkowski, || {
            GpuConvexMinkowski::new(&self.device)
        })?;
        let operation = if difference {
            ConvexMinkowskiOperation::Difference
        } else {
            ConvexMinkowskiOperation::Sum
        };
        let (a, b) = (cells(&a)?, cells(&b)?);
        let options = ConvexMinkowskiOptions {
            limits: Settings(&settings).limits()?,
        };
        let result = engine.minkowski_points(&a, &b, operation, options).await;
        let result = result.map_err(err)?;
        note!(&result);
        Ok(mesh_data(hull_mesh(&result.candidate_hull.geometry)?))
    }

    #[wasm_bindgen(js_name = orientedBox)]
    pub async fn oriented_box(
        &self,
        points: Vec<f32>,
        tight: bool,
        settings: Value,
    ) -> Result<Value> {
        let method = Settings(&settings).box_method(tight)?;
        let bounds = PreparedOrientedBounds::from_points(&cells(&points)?).map_err(err)?;
        let found = bounds.bounds_gpu(method, &self.device);
        let found = found.await.map_err(err)?;
        note!(&found);
        Ok(box_reply(found.center, found.axes, found.half_extents))
    }

    #[wasm_bindgen(js_name = pointNeighbors)]
    pub async fn point_neighbors(
        &self,
        points: Vec<f32>,
        queries: Vec<f32>,
        count: u32,
    ) -> Result<GpuArrays> {
        let (cloud, queries) = (cloud(&points)?, points_of(&queries)?);
        let count = count.min(cloud.len() as u32).max(1);
        let query = self.device.prepare_point_cloud_query(&cloud).map_err(err)?;
        let mut batch = query.prepare_knn(&queries, count as usize).map_err(err)?;
        let mut running = batch.knn_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let rows = queries.len() * count as usize;
        let [near, distances] = [(); 2].map(|_| self.empty(rows));
        let found = running.buffer();
        self.gather(found, &near, rows, layout(1, 2, 0), None);
        let root = layout(1, 2, 1).mode(Mode::SignedRoot);
        self.gather(found, &distances, rows, root, None);
        let starts = offsets(queries.iter().map(|_| count as usize));
        Ok(GpuArrays::new()
            .field("offsets", u32s(&starts))
            .with("points", "u32", near, rows)
            .with("distances", "f32", distances, rows))
    }

    #[wasm_bindgen(js_name = estimateNormals)]
    pub async fn estimate_normals(
        &self,
        points: Vec<f32>,
        neighbors: u32,
        place: Vec<f32>,
        towards: bool,
        settings: Value,
    ) -> Result<GpuArrays> {
        let cloud = cloud(&points)?;
        let settings = Settings(&settings);
        settings.refuse(&["unoriented"])?;
        let options = normal_options(neighbors, &place, towards, &settings)?;
        let query = self.device.prepare_point_cloud_query(&cloud).map_err(err)?;
        let estimation = query.prepare_normal_estimation(&cloud, options.neighbor_count);
        let mut estimation = estimation.map_err(err)?;
        let running = estimation.estimate_on_gpu(options.orientation);
        let mut running = running.map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        let count = cloud.len();
        let values = self.empty(count * 3);
        self.gather(running.buffer(), &values, count, layout(3, 4, 0), None);
        listening!(reports::note(
            &running.download().await.map_err(err)?,
            vec![]
        ));
        Ok(GpuArrays::new().with("values", "f32", values, count * 3))
    }

    pub async fn downsample(&self, points: Vec<f32>, size: f64, settings: Value) -> Result<Value> {
        let options = Settings(&settings).voxels(size)?;
        let prepared = self.device.prepare_voxel_downsample(&points_of(&points)?);
        let mut prepared = prepared.map_err(err)?;
        let running = prepared.downsample_resident(options);
        let found = running.map_err(err)?.download_voxels().await.map_err(err)?;
        note!(&found.samples);
        Ok(points_reply(&found.points, &found.source_to_output))
    }

    #[wasm_bindgen(js_name = uniquePoints)]
    pub async fn unique_points(&self, points: Vec<f32>, settings: Value) -> Result<Value> {
        let points = points_of(&points)?;
        let settings = Settings(&settings);
        settings.refuse(&["normalAngle"])?;
        let (normals, options) = settings.duplicates(points.len())?;
        let normals = normals.as_deref();
        let prepared = self
            .device
            .prepare_duplicate_consolidation(&points, normals);
        let mut prepared = prepared.map_err(err)?;
        let running = prepared.consolidate_resident(options);
        let found = running.map_err(err)?.download_duplicates().await;
        let found = found.map_err(err)?;
        note!(&found.samples);
        Ok(points_reply(&found.points, &found.source_to_output))
    }

    pub async fn outliers(
        &self,
        points: Vec<f32>,
        count: u32,
        radius: Option<f64>,
        deviations: f64,
        settings: Value,
    ) -> Result<Uint32Array> {
        Settings(&settings).refuse(&["limits"])?;
        let cloud = cloud(&points)?;
        let query = self.device.prepare_point_cloud_query(&cloud).map_err(err)?;
        if let Some(radius) = radius {
            let mut counts = query.prepare_radius_counts().map_err(err)?;
            let running = counts.count_resident(radius).map_err(err)?;
            let found = running.download().await.map_err(err)?;
            let few = (0..).zip(found).filter(|(_, near)| *near < count);
            return Ok(u32s(&few.map(|(point, _)| point).collect::<Vec<_>>()));
        }
        let scores = query.prepare_statistical_outliers(&cloud, count as usize);
        let mut scores = scores.map_err(err)?;
        let running = scores.score_resident().map_err(err)?;
        let found = running.download(deviations).await.map_err(err)?;
        note!(&found);
        Ok(u32s(&found.outlier_indices))
    }
}

impl GpuMeshEngine {
    async fn exporter(&self) -> Result<&GpuPlyExporter> {
        if self.tools.ply.get().is_none() {
            let exporter = self.device.ply_exporter().await;
            let _ = self.tools.ply.set(exporter.map_err(err)?);
        }
        Ok(self.tools.ply.get().expect("just made"))
    }

    /// For settings other than the usual ones, prepared for one call.
    fn own_deformation(
        &self,
        mesh: &MeshHandle,
        settings: &Settings<'_>,
    ) -> Result<Option<PreparedMeshDeformation>> {
        let options = settings.deformation()?;
        if options == deformation_options() {
            return Ok(None);
        }
        let prepared = PreparedMeshDeformation::new(&mesh.shape()?.mesh, options);
        prepared.map(Some).map_err(err)
    }

    fn usual_deformation<'a>(
        &self,
        mesh: &MeshHandle,
        cache: &'a GpuMeshCache,
    ) -> Result<&'a PreparedMeshDeformation> {
        let shape = &mesh.shape()?.mesh;
        made(&cache.kept.deformation, || {
            PreparedMeshDeformation::new(shape, deformation_options())
        })
    }

    /// The first ring is ready with the index. This is the room for the second.
    fn two_rings(&self, index: &VertexNeighborhoodIndex) -> Result<GpuNeighborhoodOptions> {
        let limits = NeighborhoodLimits::default();
        let options = NeighborhoodOptions::default();
        let near = index.all_k_ring_neighborhoods(1, KRingSelection::Within, options, limits);
        let near = near.map_err(err)?;
        let starts = near.packed_offsets();
        let row = |v: u32| starts[v as usize + 1] - starts[v as usize];
        let most = near.packed_neighbor_vertices().iter();
        let most = most.map(|&v| row(v) + 1).sum::<usize>();
        Ok(GpuNeighborhoodOptions {
            local_heap: true,
            output_capacity: u32::try_from(most).map_err(err)?.max(1),
            max_merge_steps: 262_144,
            merge_scratch: false,
        })
    }

    fn parts<'a>(
        &self,
        mesh: &MeshHandle,
        cache: &'a GpuMeshCache,
        connected: ComponentConnectivity,
    ) -> Result<&'a RefCell<GpuPreparedComponents>> {
        let kept = match connected {
            ComponentConnectivity::Edge => &cache.kept.components,
            ComponentConnectivity::Vertex => &cache.kept.touching,
        };
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        made(kept, || {
            self.device
                .prepare_components(asset, connected)
                .map(RefCell::new)
        })
    }

    /// The asset for normals is written to, so it is not the shared one.
    fn normal_asset<'a>(
        &self,
        mesh: &MeshHandle,
        cache: &'a GpuMeshCache,
    ) -> Result<&'a RefCell<GpuMeshAsset>> {
        let shape = &mesh.shape()?.mesh;
        let device: &GpuMeshDevice = &self.device;
        made(&cache.kept.normals, || {
            device.prepare_mesh(shape).map(RefCell::new)
        })
    }
}
