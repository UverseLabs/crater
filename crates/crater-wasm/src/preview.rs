use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::mem::size_of;

use crater::{
    BooleanOperand, BooleanOperation, GpuEngine, GpuResidentSurfaceMesh, Mat4, Mesh,
    MeshFingerprint, TriangleProvenance, Vec3,
};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAX_RASTER_DEPTH_LAYERS_PER_FACE: usize = 4;
const MESH_A_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const MESH_B_COLOR: [f32; 4] = [0.941, 0.298, 0.208, 1.0];
const POSITION_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x3,
    offset: 0,
    shader_location: 0,
}];

const fn position_vertex_layout(
    array_stride: wgpu::BufferAddress,
) -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &POSITION_ATTRIBUTES,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PreviewUniforms {
    view_projection: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RasterCompositeUniforms {
    inverse_view_projection: [[f32; 4]; 4],
    camera_position: [f32; 4],
    viewport_and_operation: [u32; 4],
}

pub(crate) struct PreviewRenderer {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    surface_pipeline: wgpu::RenderPipeline,
    resident_surface_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    raster_depth_front_pipeline: wgpu::RenderPipeline,
    raster_depth_back_pipeline: wgpu::RenderPipeline,
    raster_depth_peel_front_pipeline: wgpu::RenderPipeline,
    raster_depth_peel_back_pipeline: wgpu::RenderPipeline,
    raster_composite_pipeline: wgpu::RenderPipeline,
    mesh_uniform: wgpu::Buffer,
    mesh_bind_group: wgpu::BindGroup,
    surface_b_uniform: wgpu::Buffer,
    surface_b_bind_group: wgpu::BindGroup,
    tool_uniform: wgpu::Buffer,
    tool_bind_group: wgpu::BindGroup,
    raster_b_uniform: wgpu::Buffer,
    raster_b_bind_group: wgpu::BindGroup,
    tool_vertices: wgpu::Buffer,
    tool_vertex_count: u32,
    depth_view: wgpu::TextureView,
    raster_depth_scratch_view: wgpu::TextureView,
    raster_depth_layers: RasterDepthLayers,
    raster_depth_peel_bind_group_layout: wgpu::BindGroupLayout,
    raster_depth_peel_bind_groups: RasterDepthPeelBindGroups,
    raster_composite_uniform: wgpu::Buffer,
    raster_composite_bind_group: wgpu::BindGroup,
    raster_composite_bind_group_layout: wgpu::BindGroupLayout,
    raster_meshes: HashMap<MeshFingerprint, CpuPreviewMesh>,
    cpu_mesh: Option<CpuPreviewMesh>,
    camera_eye: Vec3,
    camera_target: Vec3,
    operation: BooleanOperation,
    tool_position: Vec3,
    tool_radius: f32,
    style: PreviewStyle,
}

/// Colours of the preview, RGB(A) in 0..=1 as written to the canvas.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreviewStyle {
    pub(crate) background: [f64; 3],
    pub(crate) mesh_a: [f32; 4],
    pub(crate) mesh_b: [f32; 4],
}

impl Default for PreviewStyle {
    fn default() -> Self {
        Self {
            background: [0.022, 0.025, 0.028],
            mesh_a: MESH_A_COLOR,
            mesh_b: MESH_B_COLOR,
        }
    }
}

struct CpuPreviewMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    a_draw_ranges: Vec<[u32; 2]>,
    b_draw_ranges: Vec<[u32; 2]>,
    index_count: u32,
}

struct RasterDepthTexture {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    sampled_view: wgpu::TextureView,
    layer_views: [wgpu::TextureView; MAX_RASTER_DEPTH_LAYERS_PER_FACE],
}

struct RasterDepthLayers {
    a_front: RasterDepthTexture,
    a_back: RasterDepthTexture,
    b_front: RasterDepthTexture,
    b_back: RasterDepthTexture,
}

struct RasterDepthPeelBindGroups {
    a_front: [wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    a_back: [wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    b_front: [wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    b_back: [wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
}

impl PreviewRenderer {
    pub(crate) fn new(
        engine: &GpuEngine,
        canvas: web_sys::OffscreenCanvas,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        canvas.set_width(width);
        canvas.set_height(height);
        let surface = engine
            .instance()
            .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
            .map_err(|error| error.to_string())?;
        let config = surface
            .get_default_config(engine.adapter(), width, height)
            .ok_or_else(|| {
                "WebGPU preview surface is incompatible with the Boolean adapter".to_owned()
            })?;
        surface.configure(engine.device(), &config);

        let shader = engine
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute WebGPU preview shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("preview.wgsl").into()),
            });
        let depth_peel_shader =
            engine
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("BoolCompute WebGPU depth-peel shader"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("preview_peel.wgsl").into()),
                });
        let bind_group_layout =
            engine
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("BoolCompute preview uniform layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<PreviewUniforms>() as u64
                            ),
                        },
                        count: None,
                    }],
                });
        let pipeline_layout =
            engine
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("BoolCompute preview pipeline layout"),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0,
                });
        let cpu_vertex_layout = position_vertex_layout(size_of::<[f32; 3]>() as u64);
        let surface_pipeline = create_pipeline(
            engine.device(),
            &pipeline_layout,
            &shader,
            &cpu_vertex_layout,
            config.format,
            "BoolCompute preview surface pipeline",
            "surface_fragment",
            wgpu::PrimitiveTopology::TriangleList,
            None,
            true,
        );
        // Exact resident Surface meshes are assembled by a storage compute
        // shader as vec4<f32> so every element obeys WGSL's 16-byte storage
        // alignment. CPU materialized meshes remain tightly packed vec3<f32>.
        // Sharing the 12-byte CPU layout here makes every resident vertex after
        // the first start at the wrong byte and produces long, corrupt faces.
        let resident_vertex_layout = position_vertex_layout(GpuResidentSurfaceMesh::VERTEX_STRIDE);
        let resident_surface_pipeline = create_pipeline(
            engine.device(),
            &pipeline_layout,
            &shader,
            &resident_vertex_layout,
            config.format,
            "BoolCompute resident surface pipeline",
            "surface_fragment",
            wgpu::PrimitiveTopology::TriangleList,
            None,
            true,
        );
        let line_pipeline = create_pipeline(
            engine.device(),
            &pipeline_layout,
            &shader,
            &cpu_vertex_layout,
            config.format,
            "BoolCompute preview cutter pipeline",
            "line_fragment",
            wgpu::PrimitiveTopology::LineList,
            None,
            false,
        );
        let raster_depth_front_pipeline = create_depth_capture_pipeline(
            engine.device(),
            &pipeline_layout,
            &depth_peel_shader,
            &cpu_vertex_layout,
            "BoolCompute raster CSG front-depth pipeline",
            wgpu::Face::Back,
        );
        let raster_depth_back_pipeline = create_depth_capture_pipeline(
            engine.device(),
            &pipeline_layout,
            &depth_peel_shader,
            &cpu_vertex_layout,
            "BoolCompute raster CSG back-depth pipeline",
            wgpu::Face::Front,
        );
        let raster_depth_peel_bind_group_layout =
            engine
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("BoolCompute raster CSG depth-peel layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: wgpu::BufferSize::new(
                                    size_of::<PreviewUniforms>() as u64,
                                ),
                            },
                            count: None,
                        },
                        depth_texture_layout_entry(1),
                    ],
                });
        let raster_depth_peel_pipeline_layout =
            engine
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("BoolCompute raster CSG depth-peel pipeline layout"),
                    bind_group_layouts: &[Some(&raster_depth_peel_bind_group_layout)],
                    immediate_size: 0,
                });
        let raster_depth_peel_front_pipeline = create_depth_peel_pipeline(
            engine.device(),
            &raster_depth_peel_pipeline_layout,
            &depth_peel_shader,
            &cpu_vertex_layout,
            "BoolCompute raster CSG peeled front-depth pipeline",
            wgpu::Face::Back,
        );
        let raster_depth_peel_back_pipeline = create_depth_peel_pipeline(
            engine.device(),
            &raster_depth_peel_pipeline_layout,
            &depth_peel_shader,
            &cpu_vertex_layout,
            "BoolCompute raster CSG peeled back-depth pipeline",
            wgpu::Face::Front,
        );

        let raster_composite_uniform_size = size_of::<RasterCompositeUniforms>() as u64;
        let raster_composite_bind_group_layout =
            engine
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("BoolCompute raster CSG composite layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: wgpu::BufferSize::new(
                                    raster_composite_uniform_size,
                                ),
                            },
                            count: None,
                        },
                        depth_array_texture_layout_entry(6),
                        depth_array_texture_layout_entry(7),
                        depth_array_texture_layout_entry(8),
                        depth_array_texture_layout_entry(9),
                    ],
                });
        let raster_composite_pipeline_layout =
            engine
                .device()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("BoolCompute raster CSG composite pipeline layout"),
                    bind_group_layouts: &[Some(&raster_composite_bind_group_layout)],
                    immediate_size: 0,
                });
        let raster_composite_pipeline = create_composite_pipeline(
            engine.device(),
            &raster_composite_pipeline_layout,
            &shader,
            config.format,
        );

        let initial = PreviewUniforms::zeroed();
        let (mesh_uniform, mesh_bind_group) = uniform_resources(
            engine.device(),
            &bind_group_layout,
            "BoolCompute preview mesh uniform",
            &initial,
        );
        let (surface_b_uniform, surface_b_bind_group) = uniform_resources(
            engine.device(),
            &bind_group_layout,
            "BoolCompute preview operand B uniform",
            &initial,
        );
        let (tool_uniform, tool_bind_group) = uniform_resources(
            engine.device(),
            &bind_group_layout,
            "BoolCompute preview cutter uniform",
            &initial,
        );
        let (raster_b_uniform, raster_b_bind_group) = uniform_resources(
            engine.device(),
            &bind_group_layout,
            "BoolCompute raster CSG operand B uniform",
            &initial,
        );
        let tool_vertex_data = tool_wire_vertices(32, 14);
        let tool_vertices = engine
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute preview cutter wire vertices"),
                contents: bytemuck::cast_slice(&tool_vertex_data),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let depth_view = create_depth_view(engine.device(), width, height);
        let raster_depth_scratch_view = create_depth_view(engine.device(), width, height);
        let raster_depth_layers = RasterDepthLayers::new(engine.device(), width, height);
        let raster_composite_uniform =
            engine
                .device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute raster CSG composite uniform"),
                    contents: bytemuck::bytes_of(&RasterCompositeUniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
        let raster_composite_bind_group = raster_depth_layers.create_bind_group(
            engine.device(),
            &raster_composite_bind_group_layout,
            &raster_composite_uniform,
        );
        let raster_depth_peel_bind_groups = raster_depth_layers.create_peel_bind_groups(
            engine.device(),
            &raster_depth_peel_bind_group_layout,
            &mesh_uniform,
            &raster_b_uniform,
        );

        Ok(Self {
            surface,
            config,
            surface_pipeline,
            resident_surface_pipeline,
            line_pipeline,
            raster_depth_front_pipeline,
            raster_depth_back_pipeline,
            raster_depth_peel_front_pipeline,
            raster_depth_peel_back_pipeline,
            raster_composite_pipeline,
            mesh_uniform,
            mesh_bind_group,
            surface_b_uniform,
            surface_b_bind_group,
            tool_uniform,
            tool_bind_group,
            raster_b_uniform,
            raster_b_bind_group,
            tool_vertices,
            tool_vertex_count: tool_vertex_data.len() as u32,
            depth_view,
            raster_depth_scratch_view,
            raster_depth_layers,
            raster_depth_peel_bind_group_layout,
            raster_depth_peel_bind_groups,
            raster_composite_uniform,
            raster_composite_bind_group,
            raster_composite_bind_group_layout,
            raster_meshes: HashMap::new(),
            cpu_mesh: None,
            camera_eye: Vec3::new(3.4, 2.45, 4.2),
            camera_target: Vec3::ZERO,
            operation: BooleanOperation::Difference,
            tool_position: Vec3::new(0.55, 0.08, 0.0),
            tool_radius: 0.72,
            style: PreviewStyle::default(),
        })
    }

    pub(crate) fn resize(&mut self, engine: &GpuEngine, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.config.width == width && self.config.height == height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(engine.device(), &self.config);
        self.depth_view = create_depth_view(engine.device(), width, height);
        self.raster_depth_scratch_view = create_depth_view(engine.device(), width, height);
        self.raster_depth_layers = RasterDepthLayers::new(engine.device(), width, height);
        self.raster_composite_bind_group = self.raster_depth_layers.create_bind_group(
            engine.device(),
            &self.raster_composite_bind_group_layout,
            &self.raster_composite_uniform,
        );
        self.raster_depth_peel_bind_groups = self.raster_depth_layers.create_peel_bind_groups(
            engine.device(),
            &self.raster_depth_peel_bind_group_layout,
            &self.mesh_uniform,
            &self.raster_b_uniform,
        );
    }

    pub(crate) fn render_surface(
        &mut self,
        engine: &GpuEngine,
        mesh: &GpuResidentSurfaceMesh,
        operation: BooleanOperation,
        tool_position: Vec3,
        tool_radius: f32,
    ) -> Result<(), String> {
        self.cpu_mesh = None;
        self.operation = operation;
        self.tool_position = tool_position;
        self.tool_radius = tool_radius;
        self.render_frame(engine, Some(mesh))
    }

    pub(crate) fn render_cpu(
        &mut self,
        engine: &GpuEngine,
        mesh: &Mesh,
        triangle_provenance: Option<&[TriangleProvenance]>,
        operation: BooleanOperation,
        tool_position: Vec3,
        tool_radius: f32,
    ) -> Result<(), String> {
        self.operation = operation;
        let provenance =
            triangle_provenance.filter(|provenance| provenance.len() == mesh.triangle_count());
        let index_count = mesh.triangle_count().saturating_mul(3) as u32;
        let (a_draw_ranges, b_draw_ranges) = operand_draw_ranges(provenance, index_count);
        let vertex_bytes = bytemuck::cast_slice(mesh.vertices());
        let index_bytes = bytemuck::cast_slice(mesh.triangles());
        if vertex_bytes.is_empty() || index_bytes.is_empty() {
            self.cpu_mesh = None;
        } else {
            let vertex_size = vertex_bytes.len() as u64;
            let index_size = index_bytes.len() as u64;
            let mut preview = self
                .cpu_mesh
                .take()
                .filter(|preview| {
                    preview.vertices.size() >= vertex_size && preview.indices.size() >= index_size
                })
                .unwrap_or_else(|| CpuPreviewMesh {
                    vertices: create_preview_upload_buffer(
                        engine.device(),
                        "BoolCompute CPU-visible preview vertices",
                        vertex_size,
                        wgpu::BufferUsages::VERTEX,
                    ),
                    indices: create_preview_upload_buffer(
                        engine.device(),
                        "BoolCompute CPU-visible preview indices",
                        index_size,
                        wgpu::BufferUsages::INDEX,
                    ),
                    a_draw_ranges: Vec::new(),
                    b_draw_ranges: Vec::new(),
                    index_count: 0,
                });
            engine
                .queue()
                .write_buffer(&preview.vertices, 0, vertex_bytes);
            engine
                .queue()
                .write_buffer(&preview.indices, 0, index_bytes);
            preview.a_draw_ranges = a_draw_ranges;
            preview.b_draw_ranges = b_draw_ranges;
            preview.index_count = index_count;
            self.cpu_mesh = Some(preview);
        }
        self.tool_position = tool_position;
        self.tool_radius = tool_radius;
        self.render_frame(engine, None)
    }

    /// Draw a binary Boolean directly in image space using a bounded set of
    /// ordered entry/exit intervals per operand ray. It intentionally remains
    /// a separate image-space lane from exact surface materialization.
    pub(crate) fn render_raster_csg(
        &mut self,
        engine: &GpuEngine,
        a: &Mesh,
        b: &Mesh,
        operation: BooleanOperation,
        tool_position: Vec3,
        tool_radius: f32,
        depth_layers_per_face: usize,
    ) -> Result<(), String> {
        self.cpu_mesh = None;
        self.operation = operation;
        self.tool_position = tool_position;
        self.tool_radius = tool_radius;
        self.cache_raster_mesh(engine, a, "A");
        self.cache_raster_mesh(engine, b, "B");

        let aspect = self.config.width as f32 / self.config.height as f32;
        let projection =
            glam::camera::rh::proj::directx::perspective(38.0_f32.to_radians(), aspect, 0.05, 30.0);
        let view =
            glam::camera::rh::view::look_at_mat4(self.camera_eye, self.camera_target, Vec3::Y);
        let view_projection = projection * view;
        let a_uniform = PreviewUniforms {
            view_projection: view_projection.to_cols_array_2d(),
            model: Mat4::IDENTITY.to_cols_array_2d(),
            color: self.style.mesh_a,
        };
        let b_uniform = PreviewUniforms {
            view_projection: view_projection.to_cols_array_2d(),
            model: Mat4::from_translation(tool_position).to_cols_array_2d(),
            color: self.style.mesh_b,
        };
        let depth_layers_per_face =
            depth_layers_per_face.clamp(1, MAX_RASTER_DEPTH_LAYERS_PER_FACE);
        let composite_uniform = RasterCompositeUniforms {
            inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
            camera_position: [self.camera_eye.x, self.camera_eye.y, self.camera_eye.z, 1.0],
            viewport_and_operation: [
                self.config.width,
                self.config.height,
                raster_operation_code(operation),
                depth_layers_per_face as u32,
            ],
        };
        engine
            .queue()
            .write_buffer(&self.mesh_uniform, 0, bytemuck::bytes_of(&a_uniform));
        engine
            .queue()
            .write_buffer(&self.raster_b_uniform, 0, bytemuck::bytes_of(&b_uniform));
        engine.queue().write_buffer(
            &self.raster_composite_uniform,
            0,
            bytemuck::bytes_of(&composite_uniform),
        );

        let Some(frame) = self.acquire_frame(engine)? else {
            return Ok(());
        };
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = engine
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute raster CSG frame"),
            });
        let a_key = a.fingerprint();
        let b_key = b.fingerprint();
        encode_operand_depths(
            &mut encoder,
            &self.raster_depth_front_pipeline,
            &self.raster_depth_back_pipeline,
            &self.raster_depth_peel_front_pipeline,
            &self.raster_depth_peel_back_pipeline,
            &self.mesh_bind_group,
            &self.raster_depth_peel_bind_groups.a_front,
            &self.raster_depth_peel_bind_groups.a_back,
            &self.raster_depth_scratch_view,
            depth_layers_per_face,
            self.raster_meshes
                .get(&a_key)
                .expect("cached raster operand A"),
            &self.raster_depth_layers.a_front,
            &self.raster_depth_layers.a_back,
            "A",
        );
        encode_operand_depths(
            &mut encoder,
            &self.raster_depth_front_pipeline,
            &self.raster_depth_back_pipeline,
            &self.raster_depth_peel_front_pipeline,
            &self.raster_depth_peel_back_pipeline,
            &self.raster_b_bind_group,
            &self.raster_depth_peel_bind_groups.b_front,
            &self.raster_depth_peel_bind_groups.b_back,
            &self.raster_depth_scratch_view,
            depth_layers_per_face,
            self.raster_meshes
                .get(&b_key)
                .expect("cached raster operand B"),
            &self.raster_depth_layers.b_front,
            &self.raster_depth_layers.b_back,
            "B",
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("BoolCompute raster CSG composite pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.style.background[0],
                            g: self.style.background[1],
                            b: self.style.background[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.raster_composite_pipeline);
            pass.set_bind_group(0, &self.raster_composite_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.encode_tool_wire(engine, &mut encoder, &frame_view, view_projection);
        engine.queue().submit([encoder.finish()]);
        engine.queue().present(frame);
        Ok(())
    }

    pub(crate) fn set_style(&mut self, style: PreviewStyle) {
        self.style = style;
    }

    /// The tool guide's line segments (endpoint pairs, unit scale); empty
    /// restores the default wire sphere.
    pub(crate) fn set_tool_wire(&mut self, engine: &GpuEngine, vertices: &[[f32; 3]]) {
        let sphere;
        let data = if vertices.is_empty() {
            sphere = tool_wire_vertices(32, 14);
            &sphere[..]
        } else {
            vertices
        };
        self.tool_vertices = engine
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute preview cutter wire vertices"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::VERTEX,
            });
        self.tool_vertex_count = data.len() as u32;
    }

    pub(crate) fn set_camera(&mut self, eye: Vec3, target: Vec3) {
        self.camera_eye = eye;
        self.camera_target = target;
    }

    pub(crate) fn redraw(
        &mut self,
        engine: &GpuEngine,
        gpu_mesh: Option<&GpuResidentSurfaceMesh>,
    ) -> Result<(), String> {
        self.render_frame(engine, gpu_mesh)
    }

    fn render_frame(
        &mut self,
        engine: &GpuEngine,
        mesh: Option<&GpuResidentSurfaceMesh>,
    ) -> Result<(), String> {
        let aspect = self.config.width as f32 / self.config.height as f32;
        let projection =
            glam::camera::rh::proj::directx::perspective(38.0_f32.to_radians(), aspect, 0.05, 30.0);
        let view =
            glam::camera::rh::view::look_at_mat4(self.camera_eye, self.camera_target, Vec3::Y);
        let view_projection = projection * view;
        let mesh_uniform = PreviewUniforms {
            view_projection: view_projection.to_cols_array_2d(),
            model: Mat4::IDENTITY.to_cols_array_2d(),
            color: self.style.mesh_a,
        };
        let mut surface_b_color = self.style.mesh_b;
        if self.operation == BooleanOperation::Difference {
            surface_b_color[3] = -1.0;
        }
        let surface_b_uniform = PreviewUniforms {
            color: surface_b_color,
            ..mesh_uniform
        };
        let tool_uniform = PreviewUniforms {
            view_projection: view_projection.to_cols_array_2d(),
            model: Mat4::from_scale_rotation_translation(
                Vec3::splat(self.tool_radius),
                crater::Quat::IDENTITY,
                self.tool_position,
            )
            .to_cols_array_2d(),
            color: self.style.mesh_b,
        };
        engine
            .queue()
            .write_buffer(&self.mesh_uniform, 0, bytemuck::bytes_of(&mesh_uniform));
        engine.queue().write_buffer(
            &self.surface_b_uniform,
            0,
            bytemuck::bytes_of(&surface_b_uniform),
        );
        engine
            .queue()
            .write_buffer(&self.tool_uniform, 0, bytemuck::bytes_of(&tool_uniform));

        let Some(frame) = self.acquire_frame(engine)? else {
            return Ok(());
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = engine
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute WebGPU preview frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("BoolCompute WebGPU preview pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.style.background[0],
                            g: self.style.background[1],
                            b: self.style.background[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(mesh) = mesh {
                pass.set_pipeline(&self.resident_surface_pipeline);
                pass.set_bind_group(0, &self.mesh_bind_group, &[]);
                mesh.draw_operand(&mut pass, BooleanOperand::A);
                pass.set_bind_group(0, &self.surface_b_bind_group, &[]);
                mesh.draw_operand(&mut pass, BooleanOperand::B);
            } else if let Some(mesh) = self.cpu_mesh.as_ref() {
                pass.set_pipeline(&self.surface_pipeline);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                if !mesh.a_draw_ranges.is_empty() {
                    pass.set_bind_group(0, &self.mesh_bind_group, &[]);
                    for [start, end] in &mesh.a_draw_ranges {
                        pass.draw_indexed(*start..*end, 0, 0..1);
                    }
                }
                if !mesh.b_draw_ranges.is_empty() {
                    pass.set_bind_group(0, &self.surface_b_bind_group, &[]);
                    for [start, end] in &mesh.b_draw_ranges {
                        pass.draw_indexed(*start..*end, 0, 0..1);
                    }
                }
            }
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.tool_bind_group, &[]);
            pass.set_vertex_buffer(0, self.tool_vertices.slice(..));
            pass.draw(0..self.tool_vertex_count, 0..1);
        }
        engine.queue().submit([encoder.finish()]);
        engine.queue().present(frame);
        Ok(())
    }

    fn cache_raster_mesh(&mut self, engine: &GpuEngine, mesh: &Mesh, operand: &str) {
        let key = mesh.fingerprint();
        self.raster_meshes.entry(key).or_insert_with(|| {
            let index_count = mesh.triangle_count().saturating_mul(3) as u32;
            CpuPreviewMesh {
                vertices: engine
                    .device()
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!(
                            "BoolCompute raster CSG operand {operand} vertices"
                        )),
                        contents: bytemuck::cast_slice(mesh.vertices()),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
                indices: engine
                    .device()
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("BoolCompute raster CSG operand {operand} indices")),
                        contents: bytemuck::cast_slice(mesh.triangles()),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                a_draw_ranges: vec![[0, index_count]],
                b_draw_ranges: Vec::new(),
                index_count,
            }
        });
    }

    fn encode_tool_wire(
        &self,
        engine: &GpuEngine,
        encoder: &mut wgpu::CommandEncoder,
        frame_view: &wgpu::TextureView,
        view_projection: Mat4,
    ) {
        let tool_uniform = PreviewUniforms {
            view_projection: view_projection.to_cols_array_2d(),
            model: Mat4::from_scale_rotation_translation(
                Vec3::splat(self.tool_radius),
                crater::Quat::IDENTITY,
                self.tool_position,
            )
            .to_cols_array_2d(),
            color: self.style.mesh_b,
        };
        engine
            .queue()
            .write_buffer(&self.tool_uniform, 0, bytemuck::bytes_of(&tool_uniform));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("BoolCompute raster CSG cutter overlay"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: frame_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.tool_bind_group, &[]);
        pass.set_vertex_buffer(0, self.tool_vertices.slice(..));
        pass.draw(0..self.tool_vertex_count, 0..1);
    }

    fn acquire_frame(&self, engine: &GpuEngine) -> Result<Option<wgpu::SurfaceTexture>, String> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(Some(frame)),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(engine.device(), &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(Some(frame)),
                    status => Err(format!("preview surface remains unavailable: {status:?}")),
                }
            }
            status => Err(format!("preview surface is unavailable: {status:?}")),
        }
    }
}

impl RasterDepthLayers {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self {
            a_front: create_sampled_depth(device, width, height, "A front"),
            a_back: create_sampled_depth(device, width, height, "A back"),
            b_front: create_sampled_depth(device, width, height, "B front"),
            b_back: create_sampled_depth(device, width, height, "B back"),
        }
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute raster CSG composite bindings"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform.as_entire_binding(),
                },
                depth_texture_binding(6, &self.a_front.sampled_view),
                depth_texture_binding(7, &self.a_back.sampled_view),
                depth_texture_binding(8, &self.b_front.sampled_view),
                depth_texture_binding(9, &self.b_back.sampled_view),
            ],
        })
    }

    fn create_peel_bind_groups(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        a_uniform: &wgpu::Buffer,
        b_uniform: &wgpu::Buffer,
    ) -> RasterDepthPeelBindGroups {
        RasterDepthPeelBindGroups {
            a_front: create_depth_peel_bind_groups(
                device,
                layout,
                a_uniform,
                &self.a_front.layer_views,
                "A front",
            ),
            a_back: create_depth_peel_bind_groups(
                device,
                layout,
                a_uniform,
                &self.a_back.layer_views,
                "A back",
            ),
            b_front: create_depth_peel_bind_groups(
                device,
                layout,
                b_uniform,
                &self.b_front.layer_views,
                "B front",
            ),
            b_back: create_depth_peel_bind_groups(
                device,
                layout,
                b_uniform,
                &self.b_back.layer_views,
                "B back",
            ),
        }
    }
}

fn depth_texture_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn depth_array_texture_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn depth_texture_binding(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn create_depth_peel_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    previous_depth: &wgpu::TextureView,
    suffix: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!(
            "BoolCompute raster CSG {suffix} depth-peel bindings"
        )),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            depth_texture_binding(1, previous_depth),
        ],
    })
}

fn create_depth_peel_bind_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    layers: &[wgpu::TextureView; MAX_RASTER_DEPTH_LAYERS_PER_FACE],
    suffix: &str,
) -> [wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1] {
    std::array::from_fn(|peel| {
        create_depth_peel_bind_group(
            device,
            layout,
            uniform,
            &layers[peel],
            &format!("{suffix} layer {}", peel + 1),
        )
    })
}

fn create_sampled_depth(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    suffix: &str,
) -> RasterDepthTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("BoolCompute raster CSG {suffix} depth")),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: MAX_RASTER_DEPTH_LAYERS_PER_FACE as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let sampled_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(&format!(
            "BoolCompute raster CSG {suffix} sampled depth array"
        )),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        array_layer_count: Some(MAX_RASTER_DEPTH_LAYERS_PER_FACE as u32),
        ..Default::default()
    });
    let layer_views = std::array::from_fn(|layer| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&format!(
                "BoolCompute raster CSG {suffix} depth layer {layer}"
            )),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer as u32,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    RasterDepthTexture {
        texture,
        sampled_view,
        layer_views,
    }
}

fn create_depth_capture_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_layout: &wgpu::VertexBufferLayout<'_>,
    label: &'static str,
    cull_mode: wgpu::Face,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vertex_main"),
            buffers: &[Some(vertex_layout.clone())],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: Some(cull_mode),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("depth_capture_fragment"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_depth_peel_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_layout: &wgpu::VertexBufferLayout<'_>,
    label: &'static str,
    cull_mode: wgpu::Face,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vertex_main"),
            buffers: &[Some(vertex_layout.clone())],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: Some(cull_mode),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("depth_peel_fragment"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_composite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("BoolCompute raster CSG composite pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("fullscreen_vertex"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("raster_csg_fragment"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_operand_depths(
    encoder: &mut wgpu::CommandEncoder,
    front_pipeline: &wgpu::RenderPipeline,
    back_pipeline: &wgpu::RenderPipeline,
    peel_front_pipeline: &wgpu::RenderPipeline,
    peel_back_pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    peel_front_bind_groups: &[wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    peel_back_bind_groups: &[wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    depth_scratch_view: &wgpu::TextureView,
    depth_layers_per_face: usize,
    mesh: &CpuPreviewMesh,
    front_layers: &RasterDepthTexture,
    back_layers: &RasterDepthTexture,
    operand: &str,
) {
    encode_operand_face_depths(
        encoder,
        front_pipeline,
        peel_front_pipeline,
        bind_group,
        peel_front_bind_groups,
        depth_scratch_view,
        depth_layers_per_face,
        mesh,
        front_layers,
        operand,
        "front",
    );
    encode_operand_face_depths(
        encoder,
        back_pipeline,
        peel_back_pipeline,
        bind_group,
        peel_back_bind_groups,
        depth_scratch_view,
        depth_layers_per_face,
        mesh,
        back_layers,
        operand,
        "back",
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_operand_face_depths(
    encoder: &mut wgpu::CommandEncoder,
    first_pipeline: &wgpu::RenderPipeline,
    peel_pipeline: &wgpu::RenderPipeline,
    first_bind_group: &wgpu::BindGroup,
    peel_bind_groups: &[wgpu::BindGroup; MAX_RASTER_DEPTH_LAYERS_PER_FACE - 1],
    depth_scratch_view: &wgpu::TextureView,
    depth_layers_per_face: usize,
    mesh: &CpuPreviewMesh,
    layers: &RasterDepthTexture,
    operand: &str,
    face: &str,
) {
    for (layer, depth_view) in layers
        .layer_views
        .iter()
        .take(depth_layers_per_face)
        .enumerate()
    {
        let label = format!("BoolCompute raster CSG operand {operand} {face} depth layer {layer}");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: depth_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_scratch_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if layer == 0 {
            pass.set_pipeline(first_pipeline);
            pass.set_bind_group(0, first_bind_group, &[]);
        } else {
            pass.set_pipeline(peel_pipeline);
            pass.set_bind_group(0, &peel_bind_groups[layer - 1], &[]);
        }
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
    }
}

fn raster_operation_code(operation: BooleanOperation) -> u32 {
    match operation {
        BooleanOperation::Union => 0,
        BooleanOperation::Difference => 1,
        BooleanOperation::Intersection => 2,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_layout: &wgpu::VertexBufferLayout<'_>,
    format: wgpu::TextureFormat,
    label: &'static str,
    fragment_entry: &'static str,
    topology: wgpu::PrimitiveTopology,
    cull_mode: Option<wgpu::Face>,
    depth_write_enabled: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vertex_main"),
            buffers: &[Some(vertex_layout.clone())],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn uniform_resources(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &'static str,
    initial: &PreviewUniforms,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(initial),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    (buffer, bind_group)
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("BoolCompute preview depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_preview_upload_buffer(
    device: &wgpu::Device,
    label: &str,
    required_size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = required_size
        .max(wgpu::COPY_BUFFER_ALIGNMENT)
        .checked_next_power_of_two()
        .unwrap_or(required_size);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn operand_draw_ranges(
    provenance: Option<&[TriangleProvenance]>,
    index_count: u32,
) -> (Vec<[u32; 2]>, Vec<[u32; 2]>) {
    let Some(provenance) = provenance else {
        return (vec![[0, index_count]], Vec::new());
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut start = 0;
    while start < provenance.len() {
        let operand = provenance[start].operand;
        let mut end = start + 1;
        while end < provenance.len() && provenance[end].operand == operand {
            end += 1;
        }
        let range = [(start * 3) as u32, (end * 3) as u32];
        match operand {
            BooleanOperand::A => a.push(range),
            BooleanOperand::B => b.push(range),
        }
        start = end;
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_surface_layout_uses_the_gpu_storage_stride() {
        let cpu = position_vertex_layout(size_of::<[f32; 3]>() as u64);
        let resident = position_vertex_layout(GpuResidentSurfaceMesh::VERTEX_STRIDE);

        assert_eq!(cpu.array_stride, 12);
        assert_eq!(resident.array_stride, 16);
        assert_ne!(cpu.array_stride, resident.array_stride);
        assert_eq!(resident.attributes, &POSITION_ATTRIBUTES);
    }
}

fn tool_wire_vertices(segments: u32, rings: u32) -> Vec<[f32; 3]> {
    let mut vertices = Vec::with_capacity((segments * rings * 4) as usize);
    for ring in 1..rings {
        let latitude = -PI * 0.5 + PI * ring as f32 / rings as f32;
        let y = latitude.sin();
        let radius = latitude.cos();
        for segment in 0..segments {
            let angle_a = TAU * segment as f32 / segments as f32;
            let angle_b = TAU * (segment + 1) as f32 / segments as f32;
            vertices.push([radius * angle_a.cos(), y, radius * angle_a.sin()]);
            vertices.push([radius * angle_b.cos(), y, radius * angle_b.sin()]);
        }
    }
    for segment in 0..segments {
        let longitude = TAU * segment as f32 / segments as f32;
        for ring in 0..rings {
            let latitude_a = -PI * 0.5 + PI * ring as f32 / rings as f32;
            let latitude_b = -PI * 0.5 + PI * (ring + 1) as f32 / rings as f32;
            vertices.push([
                latitude_a.cos() * longitude.cos(),
                latitude_a.sin(),
                latitude_a.cos() * longitude.sin(),
            ]);
            vertices.push([
                latitude_b.cos() * longitude.cos(),
                latitude_b.sin(),
                latitude_b.cos() * longitude.sin(),
            ]);
        }
    }
    vertices
}
