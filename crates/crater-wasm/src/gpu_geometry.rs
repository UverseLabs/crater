//! WebGPU collision pairs and rigid ICP for the browser. Both keep their
//! acceleration on the GPU and return one compact result per call: the
//! colliding source-triangle pairs (exactly the CPU's), and an ICP run's
//! transform and report from a single readback for every iteration.
// A call holds its `RefCell` borrow across the GPU wait on purpose: the
// buffers are in use until the download completes, and a second call
// started meanwhile fails at `try_borrow_mut` instead of racing.
#![allow(clippy::await_holding_refcell_ref)]
use std::cell::RefCell;
use std::rc::Rc;

use crater::gpu_collision::{CollisionPairOutput, GpuPreparedCollision};
use crater::gpu_registration::GpuPreparedRigidIcp;
use crater::registration::{
    IcpTermination, PreparedRegistrationSurface, RigidIcpOptions, RobustKernel,
    register_points_to_prepared_surface,
};
use crater::{CollisionOptions, Mat4, MeshCollider};
use js_sys::{Float32Array, Object, Reflect, Uint32Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use super::{js_error, mesh_from_flat_buffers, point_positions};
use crate::gpu_queries::{WasmGpuMeshQuery, WasmGpuQueryDevice};

fn gpu_error(error: impl std::fmt::Display) -> JsValue {
    js_error(error.to_string())
}

fn gpu_debug(error: impl std::fmt::Debug) -> JsValue {
    js_error(format!("{error:?}"))
}

fn transform_from(values: Option<Vec<f32>>, label: &str) -> Result<Mat4, JsValue> {
    match values {
        None => Ok(Mat4::IDENTITY),
        Some(values) => {
            let columns: [f32; 16] = values
                .try_into()
                .map_err(|_| js_error(format!("{label} must have 16 column-major floats")))?;
            Ok(Mat4::from_cols_array(&columns))
        }
    }
}

#[wasm_bindgen(js_class = GpuQueryDevice)]
impl WasmGpuQueryDevice {
    /// Prepares the GPU broad phase between two indexed meshes (xyz
    /// positions, three indices per triangle) for `GpuCollision.collidingPairs`.
    #[wasm_bindgen(js_name = prepareCollision)]
    pub fn prepare_collision(
        &self,
        a_positions: Vec<f32>,
        a_indices: Vec<u32>,
        b_positions: Vec<f32>,
        b_indices: Vec<u32>,
    ) -> Result<WasmGpuCollision, JsValue> {
        let a = mesh_from_flat_buffers(a_positions, a_indices, "GPU collision mesh A")?;
        let b = mesh_from_flat_buffers(b_positions, b_indices, "GPU collision mesh B")?;
        let colliders = (MeshCollider::new(&a), MeshCollider::new(&b));
        let prepared = self
            .device()
            .prepare_collision(&colliders.0, &colliders.1)
            .map_err(gpu_error)?;
        Ok(WasmGpuCollision {
            colliders: Rc::new(colliders),
            prepared: Rc::new(RefCell::new(prepared)),
        })
    }
}

/// Prepared GPU collision (see `GpuQueryDevice.prepareCollision`).
#[wasm_bindgen(js_name = GpuCollision)]
pub struct WasmGpuCollision {
    colliders: Rc<(MeshCollider, MeshCollider)>,
    prepared: Rc<RefCell<GpuPreparedCollision>>,
}

fn flat_pairs(pairs: &[crater::TrianglePair]) -> Uint32Array {
    let flat: Vec<u32> = pairs
        .iter()
        .flat_map(|pair| [pair.triangle_a, pair.triangle_b])
        .collect();
    Uint32Array::from(flat.as_slice())
}

#[wasm_bindgen(js_class = GpuCollision)]
impl WasmGpuCollision {
    /// The CPU `collidingPairs` of the same instances (the reference and
    /// the wasm CPU lane of browser checks).
    #[wasm_bindgen(js_name = collidingPairsCpu)]
    pub fn colliding_pairs_cpu(
        &self,
        a_transform: Option<Vec<f32>>,
        b_transform: Option<Vec<f32>>,
        absolute_tolerance: f64,
    ) -> Result<Uint32Array, JsValue> {
        let a = self
            .colliders
            .0
            .instance(transform_from(a_transform, "transform A")?)
            .map_err(gpu_error)?;
        let b = self
            .colliders
            .1
            .instance(transform_from(b_transform, "transform B")?)
            .map_err(gpu_error)?;
        let options = CollisionOptions {
            absolute_tolerance,
            ..Default::default()
        };
        Ok(flat_pairs(&a.colliding_pairs(b, options)))
    }

    /// Every colliding source-triangle pair of A and B placed by optional
    /// rigid or uniformly scaled column-major transforms, with an absolute
    /// contact tolerance. Resolves to a `Uint32Array` of (A, B) triangle
    /// pairs, sorted as the CPU `collidingPairs`.
    #[wasm_bindgen(js_name = collidingPairs)]
    pub fn colliding_pairs(
        &self,
        a_transform: Option<Vec<f32>>,
        b_transform: Option<Vec<f32>>,
        absolute_tolerance: f64,
    ) -> Result<js_sys::Promise, JsValue> {
        self.query_pairs(a_transform, b_transform, absolute_tolerance, false)
    }

    /// Returns an owned result. Its WebGPU buffer contains sorted pairs when
    /// all contact decisions were certified. The CPU fallback remains readable
    /// through download() and reports isResident=false.
    #[wasm_bindgen(js_name = collidingPairsResident)]
    pub fn colliding_pairs_resident(
        &self,
        a_transform: Option<Vec<f32>>,
        b_transform: Option<Vec<f32>>,
        absolute_tolerance: f64,
    ) -> Result<js_sys::Promise, JsValue> {
        self.query_pairs(a_transform, b_transform, absolute_tolerance, true)
    }
}

impl WasmGpuCollision {
    fn query_pairs(
        &self,
        a_transform: Option<Vec<f32>>,
        b_transform: Option<Vec<f32>>,
        absolute_tolerance: f64,
        resident: bool,
    ) -> Result<js_sys::Promise, JsValue> {
        let a_transform = transform_from(a_transform, "transform A")?;
        let b_transform = transform_from(b_transform, "transform B")?;
        let colliders = self.colliders.clone();
        let prepared = self.prepared.clone();
        Ok(future_to_promise(async move {
            let (a, b) = (&colliders.0, &colliders.1);
            let a = a.instance(a_transform).map_err(gpu_error)?;
            let b = b.instance(b_transform).map_err(gpu_error)?;
            let options = CollisionOptions {
                absolute_tolerance,
                ..Default::default()
            };
            let mut prepared = prepared
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU collision is busy with another call"))?;
            if resident {
                let output = prepared
                    .colliding_pairs_resident(a, b, options)
                    .await
                    .map_err(gpu_error)?;
                return Ok(WasmCollisionPairResult {
                    output: Rc::new(output),
                }
                .into());
            }
            let pairs = prepared
                .colliding_pairs(a, b, options)
                .await
                .map_err(gpu_error)?;
            Ok(flat_pairs(&pairs).into())
        }))
    }
}

/// An independent sorted collision result. Its buffer remains valid while this
/// handle or the underlying WebGPU buffer is retained.
#[wasm_bindgen(js_name = CollisionPairResult)]
pub struct WasmCollisionPairResult {
    output: Rc<CollisionPairOutput>,
}

#[wasm_bindgen(js_class = CollisionPairResult)]
impl WasmCollisionPairResult {
    #[wasm_bindgen(getter, js_name = isResident)]
    pub fn is_resident(&self) -> bool {
        matches!(self.output.as_ref(), CollisionPairOutput::Resident(_))
    }

    #[wasm_bindgen(getter, js_name = pairCount)]
    pub fn pair_count(&self) -> usize {
        match self.output.as_ref() {
            CollisionPairOutput::Resident(r) => r.len() as usize,
            CollisionPairOutput::Cpu(pairs) => pairs.len(),
        }
    }

    /// The source-ID pairs as a storage buffer, or null for a CPU result.
    #[wasm_bindgen(getter, js_name = gpuBuffer)]
    pub fn gpu_buffer(&self) -> JsValue {
        #[cfg(target_arch = "wasm32")]
        if let CollisionPairOutput::Resident(r) = self.output.as_ref() {
            if let Some(buffer) = r.buffer().as_webgpu() {
                return JsValue::from(buffer.clone());
            }
        }
        JsValue::NULL
    }

    /// The device that owns gpuBuffer, for downstream WebGPU passes.
    #[wasm_bindgen(getter, js_name = gpuDevice)]
    pub fn gpu_device(&self) -> JsValue {
        #[cfg(target_arch = "wasm32")]
        if let CollisionPairOutput::Resident(r) = self.output.as_ref() {
            if let Some(device) = r.device().as_webgpu() {
                return JsValue::from(device.clone());
            }
        }
        JsValue::NULL
    }

    /// Returns the complete ordered Uint32Array. For resident output this reads
    /// the current contents of the actual GPU buffer.
    pub fn download(&self) -> js_sys::Promise {
        let output = self.output.clone();
        future_to_promise(async move {
            let flat = match output.as_ref() {
                CollisionPairOutput::Resident(r) => {
                    flat_pairs(&r.download().await.map_err(gpu_error)?)
                }
                CollisionPairOutput::Cpu(pairs) => flat_pairs(pairs),
            };
            Ok(flat.into())
        })
    }
}

#[wasm_bindgen(js_class = GpuMeshQuery)]
impl WasmGpuMeshQuery {
    /// Prepares GPU point-to-surface rigid ICP of source points (packed
    /// xyz) onto this mesh. `maximumSamples` 0 uses every point;
    /// `huberDelta` 0 disables the robust kernel; `maximumDistance` may be
    /// `Infinity`. `run()` resolves to `{ transform, termination,
    /// iterations, initialRms, finalRms, medianError, maximumError,
    /// correspondences }`.
    #[wasm_bindgen(js_name = prepareRigidIcp)]
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_rigid_icp(
        &self,
        source: Vec<f32>,
        initial_transform: Option<Vec<f32>>,
        maximum_iterations: u32,
        maximum_samples: u32,
        trim_fraction: f32,
        huber_delta: f64,
        maximum_distance: f64,
    ) -> Result<WasmGpuRigidIcp, JsValue> {
        let points = point_positions(source, "GPU ICP source")?;
        let options = RigidIcpOptions {
            initial_transform: transform_from(initial_transform, "initial transform")?,
            maximum_iterations: maximum_iterations as usize,
            maximum_samples: (maximum_samples != 0).then_some(maximum_samples as usize),
            trim_fraction,
            robust_kernel: if huber_delta > 0.0 {
                RobustKernel::Huber { delta: huber_delta }
            } else {
                RobustKernel::None
            },
            maximum_correspondence_distance: maximum_distance,
            ..Default::default()
        };
        let prepared = self
            .prepared()
            .prepare_rigid_icp(&points, options)
            .map_err(gpu_error)?;
        Ok(WasmGpuRigidIcp {
            prepared: Rc::new(RefCell::new(prepared)),
            source: points,
            options,
            cpu_target: None,
        })
    }
}

/// Prepared GPU ICP (see `GpuMeshQuery.prepareRigidIcp`).
#[wasm_bindgen(js_name = GpuRigidIcp)]
pub struct WasmGpuRigidIcp {
    prepared: Rc<RefCell<GpuPreparedRigidIcp>>,
    source: Vec<crater::Vec3>,
    options: RigidIcpOptions,
    cpu_target: Option<PreparedRegistrationSurface>,
}

fn icp_object(
    transform: Mat4,
    termination: IcpTermination,
    iterations: usize,
    values: [f64; 4],
    correspondences: usize,
) -> Result<JsValue, JsValue> {
    let object = Object::new();
    let set = |key: &str, value: JsValue| Reflect::set(&object, &key.into(), &value).map(|_| ());
    set(
        "transform",
        Float32Array::from(transform.to_cols_array().as_slice()).into(),
    )?;
    let termination = match termination {
        IcpTermination::ConvergedStep => "convergedStep",
        IcpTermination::ConvergedError => "convergedError",
        IcpTermination::MaximumIterations => "maximumIterations",
    };
    set("termination", termination.into())?;
    set("iterations", (iterations as f64).into())?;
    set("initialRms", values[0].into())?;
    set("finalRms", values[1].into())?;
    set("medianError", values[2].into())?;
    set("maximumError", values[3].into())?;
    set("correspondences", (correspondences as f64).into())?;
    Ok(object.into())
}

#[wasm_bindgen(js_class = GpuRigidIcp)]
impl WasmGpuRigidIcp {
    pub fn run(&self) -> js_sys::Promise {
        let prepared = self.prepared.clone();
        future_to_promise(async move {
            let mut prepared = prepared
                .try_borrow_mut()
                .map_err(|_| js_error("the GPU ICP is busy with another run"))?;
            let result = prepared.run().await.map_err(gpu_error)?;
            let r = &result.report;
            icp_object(
                result.transform,
                r.termination,
                r.iterations.len(),
                [
                    r.initial_root_mean_square_error,
                    r.final_root_mean_square_error,
                    r.final_median_error,
                    r.final_maximum_error,
                ],
                r.final_correspondence_count,
            )
        })
    }

    /// Builds the CPU's certified f64 target for `runCpu` (browser checks).
    #[wasm_bindgen(js_name = prepareCpu)]
    pub fn prepare_cpu(&mut self, positions: Vec<f32>, indices: Vec<u32>) -> Result<(), JsValue> {
        let mesh = mesh_from_flat_buffers(positions, indices, "CPU ICP target")?;
        self.cpu_target = Some(PreparedRegistrationSurface::new(&mesh).map_err(gpu_debug)?);
        Ok(())
    }

    /// The CPU `register_points_to_prepared_surface` of the same source and
    /// options, in the `run()` layout.
    #[wasm_bindgen(js_name = runCpu)]
    pub fn run_cpu(&self) -> Result<JsValue, JsValue> {
        let target = self
            .cpu_target
            .as_ref()
            .ok_or_else(|| js_error("call prepareCpu first"))?;
        let result = register_points_to_prepared_surface(&self.source, target, self.options)
            .map_err(gpu_debug)?;
        let r = &result.report;
        icp_object(
            result.transform,
            r.termination,
            r.iterations.len(),
            [
                r.initial_root_mean_square_error,
                r.final_root_mean_square_error,
                r.final_median_error,
                r.final_maximum_error,
            ],
            r.final_correspondence_count,
        )
    }
}
