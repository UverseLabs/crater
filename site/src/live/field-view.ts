/// <reference types="@webgpu/types" />

export const fieldCamera = /* wgsl */ `
struct Camera {
  mvp: mat4x4f,
  mv: mat4x4f,
  screen: vec4f,
  params: vec4f,
  extra: vec4f,
}
@group(0) @binding(0) var<uniform> camera: Camera;
`;

interface Layer {
  pipeline: GPURenderPipeline;
  group: GPUBindGroup;
  vertices: number;
  instances: number;
}

/** The worker owns the WebGPU canvas. Geometry and result buffers remain
 * on the device, while orbit and zoom reuse the live viewer's camera. */
export class FieldView {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly frame = new Float32Array(44);
  private readonly camera: GPUBuffer;
  private color?: GPUTexture;
  private depth?: GPUTexture;
  private surface?: GPURenderPipeline;
  private needles?: GPURenderPipeline;
  private layers: Layer[] = [];

  constructor(private device: GPUDevice, private canvas: OffscreenCanvas) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU field canvas unavailable');
    this.context = context;
    context.configure({ device, format: this.format, alphaMode: 'premultiplied' });
    this.camera = device.createBuffer({
      size: this.frame.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  /** One shader per view. Optional needles use a transparent surface for
   * depth testing, leaving the original lit model visible underneath. */
  async paint(
    shader: string, buffers: GPUBuffer[], triangles: number,
    options: { params?: number[]; instances?: number } = {},
  ) {
    const { device } = this;
    const { params = [], instances } = options;
    if (!this.surface || (instances !== undefined && !this.needles)) {
      const module = device.createShaderModule({ code: shader });
      const compile = (vectors: boolean) => device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: vectors ? 'needle' : 'vertex' },
        fragment: {
          module, entryPoint: vectors ? 'ink' : 'fragment',
          targets: [{ format: this.format, writeMask: !vectors && instances !== undefined ? 0 : GPUColorWrite.ALL }],
        },
        primitive: { topology: vectors ? 'triangle-strip' : 'triangle-list' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: !vectors, depthCompare: 'less-equal' },
        multisample: { count: 4 },
      });
      this.surface ??= await compile(false);
      if (instances !== undefined) this.needles ??= await compile(true);
    }
    const layer = (pipeline: GPURenderPipeline, count: number, vertices: number, copies = 1): Layer => ({
      pipeline, vertices, instances: copies,
      group: device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [this.camera, ...buffers.slice(0, count)].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    });
    this.layers = [layer(this.surface, instances === undefined ? buffers.length : 2, triangles * 3)];
    if (this.needles && instances !== undefined) this.layers.push(layer(this.needles, buffers.length, 4, instances));
    this.frame.fill(0, 36);
    this.frame.set(params, 36);
  }

  draw(matrix: Float32Array, modelView: Float32Array, width: number, height: number, dark: boolean) {
    if (!this.layers.length || width < 1 || height < 1) return;
    const { device, canvas } = this;
    if (!this.color || !this.depth || canvas.width !== width || canvas.height !== height) {
      this.color?.destroy();
      this.depth?.destroy();
      canvas.width = width;
      canvas.height = height;
      const target = { size: { width, height }, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT };
      this.color = device.createTexture({ ...target, format: this.format });
      this.depth = device.createTexture({ ...target, format: 'depth24plus' });
    }
    this.frame.set(matrix);
    this.frame.set(modelView, 16);
    this.frame.set([width, height, Number(dark)], 32);
    device.queue.writeBuffer(this.camera, 0, this.frame);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.color.createView(),
        resolveTarget: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'discard',
      }],
      depthStencilAttachment: {
        view: this.depth.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard',
      },
    });
    for (const layer of this.layers) {
      pass.setPipeline(layer.pipeline);
      pass.setBindGroup(0, layer.group);
      pass.draw(layer.vertices, layer.instances);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  close() {
    this.layers = [];
    this.color?.destroy();
    this.depth?.destroy();
    this.camera.destroy();
    this.context.unconfigure();
  }
}
