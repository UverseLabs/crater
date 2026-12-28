//! Lossless compressed download of smoothed positions
//! (`gpu_smoothing_encode.wgsl`). Each coordinate travels as the zigzag of
//! the wrapping difference of its f32 bits from the source's; the host
//! keeps the source and adds it back. Blocks of 32 vertices store each
//! component at the block's widest difference width, chunks of 8,192
//! vertices hold their blocks contiguously, and only each chunk's used
//! words cross the bus: in pieces through a ring of readback buffers, each
//! decoded in parallel while later pieces transfer.
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

type Result<T> = std::result::Result<T, GpuMeshAssetError>;

fn invalid(message: impl Into<String>) -> GpuMeshAssetError {
    GpuMeshAssetError::Execution(message.into())
}

/// From this many vertices downloads use the compressed format (one extra
/// round trip for the chunk lengths, then fewer bytes over the bus).
pub(crate) const ENCODE_MIN_VERTICES: u32 = 1 << 16;
/// Vertices per encoded chunk (256 blocks of 32) and the chunk's region in
/// words (`CHUNK_WORDS` in the shader).
const ENCODE_CHUNK_VERTICES: usize = 256 * 32;
const ENCODE_CHUNK_WORDS: usize = 256 + 256 * 96;
/// Encoded downloads move in pieces of about this many bytes through a ring
/// of ENCODE_RING readback buffers; each piece decodes while the next ones
/// transfer.
const ENCODE_PIECE_BYTES: usize = 2 << 20;
const ENCODE_RING: usize = 8;
/// Largest prefix (e.g. a run state) copied in front of the chunk lengths.
const PREFIX_MAX_BYTES: u64 = 256;

/// Encoder and readback state for one source and its position buffers.
pub(crate) struct EncodedPositions {
    pipeline: wgpu::ComputePipeline,
    /// Encoding position buffer k.
    groups: Vec<wgpu::BindGroup>,
    encoded: wgpu::Buffer,
    chunk_words: wgpu::Buffer,
    /// The prefix, then each chunk's used words.
    lengths_readback: wgpu::Buffer,
    prefix_bytes: u64,
    chunks: usize,
    dispatch: (u32, u32),
    /// The source positions the encoded differences are taken from.
    source: Vec<[f32; 3]>,
    /// Readback buffers of `ring_capacity` bytes, created on first use.
    ring: Vec<wgpu::Buffer>,
    ring_capacity: u64,
}

impl EncodedPositions {
    /// `source` (vec4 per vertex on the GPU, `source_positions` on the
    /// host) and the vec4 `positions` buffers that downloads encode; each
    /// download may first copy `prefix_bytes` of another buffer.
    pub(crate) fn new(
        device: &GpuMeshDevice,
        source_positions: &[[f32; 3]],
        source: &wgpu::Buffer,
        positions: &[wgpu::Buffer],
        prefix_bytes: u64,
    ) -> Result<Self> {
        assert!(prefix_bytes <= PREFIX_MAX_BYTES && prefix_bytes % 4 == 0);
        let raw = device.raw_device();
        let count = source_positions.len();
        let storage = wgpu::BufferUsages::STORAGE;
        let chunks = count.div_ceil(ENCODE_CHUNK_VERTICES);
        let params = raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BoolCompute smoothing encode parameters"),
            contents: bytemuck::cast_slice(&[count as u32, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let encoded = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing encoded positions"),
            size: (chunks * ENCODE_CHUNK_WORDS * 4) as u64,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let chunk_words = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing encoded chunk lengths"),
            size: (chunks * 4) as u64,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let lengths_readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute smoothing encoded lengths readback"),
            size: prefix_bytes + (chunks * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU smoothing encode shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_smoothing_encode.wgsl").into(),
            ),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU smoothing encode pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("encode_positions"),
            compilation_options: Default::default(),
            cache: None,
        });
        let groups = positions
            .iter()
            .map(|positions| {
                let entries = [&params, positions, source, &encoded, &chunk_words]
                    .into_iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU smoothing encode bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
        let dispatch = dispatch_dimensions(device.raw_limits(), chunks)?;
        Ok(Self {
            pipeline,
            groups,
            encoded,
            chunk_words,
            lengths_readback,
            prefix_bytes,
            chunks,
            dispatch,
            source: source_positions.to_vec(),
            ring: Vec::new(),
            ring_capacity: 0,
        })
    }

    /// Downloads position buffer `which` (queued after earlier work), and
    /// the words of `prefix` when given.
    pub(crate) async fn download(
        &mut self,
        device: &GpuMeshDevice,
        which: usize,
        prefix: Option<&wgpu::Buffer>,
    ) -> Result<(Vec<[f32; 3]>, Vec<u32>)> {
        use rayon::prelude::*;
        let count = self.source.len();
        let raw = device.raw_device();
        let queue = device.raw_queue();
        let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute GPU smoothing encode"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU smoothing encode"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.groups[which], &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        let chunks = self.chunks;
        let prefix_bytes = if prefix.is_some() { self.prefix_bytes } else { 0 };
        if let Some(prefix) = prefix {
            encoder.copy_buffer_to_buffer(prefix, 0, &self.lengths_readback, 0, prefix_bytes);
        }
        encoder.copy_buffer_to_buffer(
            &self.chunk_words,
            0,
            &self.lengths_readback,
            self.prefix_bytes,
            (chunks * 4) as u64,
        );
        let submission = queue.submit([encoder.finish()]);
        // The output's pages fault in (natively on another thread) while the
        // GPU finishes earlier work, encodes and starts the transfer.
        let faulting = spawn_fault_in(count)?;
        let (prefix, lengths) = {
            let slice = self.lengths_readback.slice(..);
            let _unmap = Unmap(&self.lengths_readback);
            map_after(device, slice, submission).await?;
            let bytes = slice
                .get_mapped_range()
                .map_err(|error| invalid(error.to_string()))?;
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            let (prefix, lengths) = words.split_at((self.prefix_bytes / 4) as usize);
            (prefix[..(prefix_bytes / 4) as usize].to_vec(), lengths.to_vec())
        };
        if lengths
            .iter()
            .any(|&words| !(256..=ENCODE_CHUNK_WORDS).contains(&(words as usize)))
        {
            return Err(invalid("malformed encoded smoothing chunk lengths"));
        }
        // Consecutive chunks of about ENCODE_PIECE_BYTES per piece.
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chunks {
            let mut end = start + 1;
            let mut bytes = lengths[start] as usize * 4;
            while end < chunks && bytes + lengths[end] as usize * 4 <= ENCODE_PIECE_BYTES {
                bytes += lengths[end] as usize * 4;
                end += 1;
            }
            pieces.push((start..end, bytes as u64));
            start = end;
        }
        let ring = pieces.len().min(ENCODE_RING);
        let largest = pieces.iter().map(|&(_, bytes)| bytes).max().unwrap_or(4);
        if self.ring.len() < ring || self.ring_capacity < largest {
            let capacity = largest.max(self.ring_capacity);
            self.ring = (0..ring.max(self.ring.len()))
                .map(|_| {
                    raw.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute smoothing encoded readback"),
                        size: capacity,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                })
                .collect();
            self.ring_capacity = capacity;
        }
        let submit_piece = |chunks: &std::ops::Range<usize>, buffer: &wgpu::Buffer| {
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU smoothing encoded download"),
            });
            let mut offset = 0u64;
            for chunk in chunks.clone() {
                let bytes = u64::from(lengths[chunk]) * 4;
                encoder.copy_buffer_to_buffer(
                    &self.encoded,
                    (chunk * ENCODE_CHUNK_WORDS * 4) as u64,
                    buffer,
                    offset,
                    bytes,
                );
                offset += bytes;
            }
            queue.submit([encoder.finish()])
        };
        let mut submissions = std::collections::VecDeque::new();
        for (index, (piece, _)) in pieces.iter().enumerate().take(ring) {
            submissions.push_back(submit_piece(piece, &self.ring[index]));
        }
        let mut positions = join_fault_in(faulting);
        for (index, (piece, bytes)) in pieces.iter().enumerate() {
            let buffer = &self.ring[index % ring];
            {
                let slice = buffer.slice(..*bytes);
                let _unmap = Unmap(buffer);
                let submission = submissions.pop_front().expect("the piece was submitted");
                map_after(device, slice, submission).await?;
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|error| invalid(error.to_string()))?;
                let mut words: &[u32] = bytemuck::cast_slice(&mapped);
                let mut encoded = Vec::with_capacity(piece.len());
                for chunk in piece.clone() {
                    let (chunk_words, rest) = words.split_at(lengths[chunk] as usize);
                    encoded.push(chunk_words);
                    words = rest;
                }
                let first = piece.start * ENCODE_CHUNK_VERTICES;
                let end = (piece.end * ENCODE_CHUNK_VERTICES).min(count);
                positions[first..end]
                    .par_chunks_mut(ENCODE_CHUNK_VERTICES)
                    .zip(self.source[first..end].par_chunks(ENCODE_CHUNK_VERTICES))
                    .zip(encoded.into_par_iter())
                    .try_for_each(|((output, source), words)| decode_chunk(words, source, output))?;
            }
            if let Some((next, _)) = pieces.get(index + ring) {
                submissions.push_back(submit_piece(next, buffer));
            }
        }
        Ok((positions, prefix))
    }
}

/// `count` zeroed positions, their pages faulted in on another thread
/// natively.
enum FaultIn {
    #[cfg(target_arch = "wasm32")]
    Done(Vec<[f32; 3]>),
    #[cfg(not(target_arch = "wasm32"))]
    Thread(std::thread::JoinHandle<Vec<[f32; 3]>>),
}

fn spawn_fault_in(count: usize) -> Result<FaultIn> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    positions
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "smoothed positions",
        })?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(FaultIn::Thread(std::thread::spawn(move || {
            use rayon::prelude::*;
            positions.par_extend((0..count).into_par_iter().map(|_| [0.0f32; 3]));
            positions
        })))
    }
    #[cfg(target_arch = "wasm32")]
    {
        positions.resize(count, [0.0; 3]);
        Ok(FaultIn::Done(positions))
    }
}

fn join_fault_in(faulting: FaultIn) -> Vec<[f32; 3]> {
    match faulting {
        #[cfg(target_arch = "wasm32")]
        FaultIn::Done(positions) => positions,
        #[cfg(not(target_arch = "wasm32"))]
        FaultIn::Thread(thread) => thread.join().expect("the fault-in thread does not panic"),
    }
}

/// Decodes one `encode_positions` chunk (256 block headers, then each
/// block's x, y and z words) of `source.len()` vertices into `output`.
fn decode_chunk(words: &[u32], source: &[[f32; 3]], output: &mut [[f32; 3]]) -> Result<()> {
    let malformed = || invalid("malformed encoded smoothing chunk");
    let (headers, mut packed) = words.split_at(256);
    for (&header, (source, output)) in headers
        .iter()
        .zip(source.chunks(32).zip(output.chunks_mut(32)))
    {
        for component in 0..3 {
            let width = (header >> (8 * component)) & 0xff;
            if width > 32 || packed.len() < width as usize {
                return Err(malformed());
            }
            let (values, rest) = packed.split_at(width as usize);
            packed = rest;
            if width == 0 {
                for (output, source) in output.iter_mut().zip(source) {
                    output[component] = source[component];
                }
                continue;
            }
            // A little-endian bit stream: `available` bits buffered in `bits`.
            let mask = u64::MAX >> (64 - width);
            let mut words = values.iter();
            let (mut bits, mut available) = (0u64, 0u32);
            for (output, source) in output.iter_mut().zip(source) {
                if available < width {
                    bits |= u64::from(*words.next().unwrap_or(&0)) << available;
                    available += 32;
                }
                let zigzag = (bits & mask) as u32;
                bits >>= width;
                available -= width;
                let difference = (zigzag >> 1) ^ (zigzag & 1).wrapping_neg();
                output[component] = f32::from_bits(source[component].to_bits().wrapping_add(difference));
            }
        }
    }
    // Blocks past the vertices (in a partial last chunk) have zero widths.
    if !packed.is_empty() {
        return Err(malformed());
    }
    Ok(())
}

/// Unmaps a buffer when the mapping's scope ends, however it ends.
pub(crate) struct Unmap<'a>(pub(crate) &'a wgpu::Buffer);

impl Drop for Unmap<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// Maps `slice` for reading once `submission` completes.
pub(crate) async fn map_after(
    device: &GpuMeshDevice,
    slice: wgpu::BufferSlice<'_>,
    submission: wgpu::SubmissionIndex,
) -> Result<()> {
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    #[cfg(not(target_arch = "wasm32"))]
    let mapped = {
        // The spin ends as soon as this mapping is ready, though later
        // submissions may keep the queue busy.
        let mut receiver = receiver;
        let mut early = None;
        device.finish_polled_until(submission, || {
            if let Ok(Some(result)) = receiver.try_recv() {
                early = Some(result);
            }
            early.is_some()
        }).await?;
        match early {
            Some(result) => result,
            None => receiver
                .await
                .map_err(|_| invalid("smoothing map callback dropped"))?,
        }
    };
    #[cfg(target_arch = "wasm32")]
    let mapped = {
        let _ = (device, submission);
        receiver
            .await
            .map_err(|_| invalid("smoothing map callback dropped"))?
    };
    mapped.map_err(|error| invalid(error.to_string()))
}

/// Two-dimensional dispatch of `workgroups` workgroups.
pub(crate) fn dispatch_dimensions(limits: &wgpu::Limits, workgroups: usize) -> Result<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = workgroups.clamp(1, max);
    let y = workgroups.div_ceil(x);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "smoothing dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}
