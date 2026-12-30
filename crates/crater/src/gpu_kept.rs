//! Shaders, layouts and pipelines that a device keeps.
//!
//! Every operation asks for its pipelines when it starts. Building them again
//! costs milliseconds when the graphics driver still knows them, but seconds
//! when it does not, and then every single time. So a
//! [`KeptDevice`] builds each of them once.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    module: wgpu::ShaderModule,
    layout: Option<wgpu::PipelineLayout>,
    entry: Option<String>,
    constants: Vec<(String, u64)>,
    zeroed: bool,
}

#[derive(Default)]
struct Kept {
    shaders: HashMap<String, wgpu::ShaderModule>,
    layouts: HashMap<Vec<wgpu::BindGroupLayoutEntry>, wgpu::BindGroupLayout>,
    pipeline_layouts: HashMap<(Vec<Option<wgpu::BindGroupLayout>>, u32), wgpu::PipelineLayout>,
    pipelines: HashMap<PipelineKey, wgpu::ComputePipeline>,
}

/// Enough for all of Crater many times over. Some constants depend on the
/// input, so there has to be an end.
const MOST: usize = 4096;

/// A device with everything it has built. Clones share it.
///
/// This is not a map with [`wgpu::Device`] as the key: devices of two
/// instances can be equal.
#[derive(Clone)]
pub(crate) struct KeptDevice {
    device: wgpu::Device,
    kept: Arc<Mutex<Kept>>,
}

impl Deref for KeptDevice {
    type Target = wgpu::Device;

    fn deref(&self) -> &wgpu::Device {
        &self.device
    }
}

impl KeptDevice {
    pub(crate) fn new(device: wgpu::Device) -> Self {
        Self {
            device,
            kept: Default::default(),
        }
    }

    /// From `wgpu::util::DeviceExt`, which does not know this type.
    pub(crate) fn create_buffer_init(
        &self,
        descriptor: &wgpu::util::BufferInitDescriptor,
    ) -> wgpu::Buffer {
        wgpu::util::DeviceExt::create_buffer_init(&self.device, descriptor)
    }

    fn with<T>(&self, work: impl FnOnce(&mut Kept) -> T) -> T {
        work(
            &mut self
                .kept
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    /// How many shaders, layouts, pipeline layouts and pipelines there are.
    #[cfg(test)]
    pub(crate) fn counts(&self) -> [usize; 4] {
        self.with(|kept| {
            let layouts = (kept.layouts.len(), kept.pipeline_layouts.len());
            [
                kept.shaders.len(),
                layouts.0,
                layouts.1,
                kept.pipelines.len(),
            ]
        })
    }

    /// Builds everything again from now on.
    pub(crate) fn forget(&self) {
        let _freed = self.with(std::mem::take);
    }

    /// The one that is there, or a new one. Nothing waits while it is built.
    /// Two threads may build the same one, and then both get the first.
    fn keep<K: Hash + Eq, V: Clone>(
        &self,
        part: impl Fn(&mut Kept) -> &mut HashMap<K, V>,
        key: K,
        build: impl FnOnce() -> V,
    ) -> V {
        if let Some(found) = self.with(|kept| part(kept).get(&key).cloned()) {
            return found;
        }
        let built = build();
        let (built, _freed) = self.with(|kept| {
            let part = part(kept);
            let freed = (part.len() >= MOST).then(|| std::mem::take(part));
            (part.entry(key).or_insert(built).clone(), freed)
        });
        built
    }

    pub(crate) fn kept_shader_module(
        &self,
        descriptor: wgpu::ShaderModuleDescriptor,
    ) -> wgpu::ShaderModule {
        let wgpu::ShaderSource::Wgsl(source) = &descriptor.source else {
            return self.create_shader_module(descriptor);
        };
        // Some are 100 kB long, so they are copied only when they are new.
        if let Some(found) = self.with(|kept| kept.shaders.get(&**source).cloned()) {
            return found;
        }
        let key = Cow::into_owned(source.clone());
        self.keep(
            |kept| &mut kept.shaders,
            key,
            || self.create_shader_module(descriptor),
        )
    }

    pub(crate) fn kept_bind_group_layout(
        &self,
        descriptor: &wgpu::BindGroupLayoutDescriptor,
    ) -> wgpu::BindGroupLayout {
        let key = descriptor.entries.to_vec();
        self.keep(
            |kept| &mut kept.layouts,
            key,
            || self.create_bind_group_layout(descriptor),
        )
    }

    pub(crate) fn kept_pipeline_layout(
        &self,
        descriptor: &wgpu::PipelineLayoutDescriptor,
    ) -> wgpu::PipelineLayout {
        let layouts = descriptor
            .bind_group_layouts
            .iter()
            .map(|layout| layout.cloned())
            .collect();
        let key = (layouts, descriptor.immediate_size);
        self.keep(
            |kept| &mut kept.pipeline_layouts,
            key,
            || self.create_pipeline_layout(descriptor),
        )
    }

    pub(crate) fn kept_compute_pipeline(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor,
    ) -> wgpu::ComputePipeline {
        let options = &descriptor.compilation_options;
        let constants = options.constants.iter();
        let key = PipelineKey {
            module: descriptor.module.clone(),
            layout: descriptor.layout.cloned(),
            entry: descriptor.entry_point.map(str::to_owned),
            constants: constants
                .map(|(name, value)| (name.to_string(), value.to_bits()))
                .collect(),
            zeroed: options.zero_initialize_workgroup_memory,
        };
        self.keep(
            |kept| &mut kept.pipelines,
            key,
            || self.create_compute_pipeline(descriptor),
        )
    }
}
