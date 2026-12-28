//! Explicit GPU->CPU emit for resident GPU outputs, as a stream of frames.
//!
//! A [`GpuHostEmitter`] records a prepared operation's compute passes and the
//! copies of its status and output into a host-mappable slot in ONE
//! submission, then decodes the slot into the operation's owned CPU result.
//! Several submissions may be in flight: call N+1's compute overlaps call N's
//! readback (a ring of readback slots), which is the sustained "frame" mode.
//!
//! Variable-length outputs are copied up to a count hint (the previous frame's
//! count, or a per-operation first guess). A frame whose count exceeds its
//! hint is completed exactly: by a follow-up copy when no later frame of the
//! emitter is in flight, otherwise by recomputing that frame after the queue
//! drains (every emit source is a pure function of its prepared input and the
//! frame's parameters). Results are identical to the operation's `download`.
use std::collections::VecDeque;

use futures_channel::oneshot;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

pub(crate) mod sealed {
    use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

    /// A copy source: (buffer, byte offset, byte length).
    pub type Region<'a> = (&'a wgpu::Buffer, u64, u64);

    /// Native emit sources decode several group members on several
    /// threads; wasm decodes them in turn (wgpu handles are not `Sync`).
    #[cfg(not(target_arch = "wasm32"))]
    pub trait Threads: Sync {}
    #[cfg(not(target_arch = "wasm32"))]
    impl<T: Sync> Threads for T {}
    #[cfg(target_arch = "wasm32")]
    pub trait Threads {}
    #[cfg(target_arch = "wasm32")]
    impl<T> Threads for T {}
    /// `Send` where decodes run on several threads.
    #[cfg(not(target_arch = "wasm32"))]
    pub trait Sent: Send {}
    #[cfg(not(target_arch = "wasm32"))]
    impl<T: Send> Sent for T {}
    #[cfg(target_arch = "wasm32")]
    pub trait Sent {}
    #[cfg(target_arch = "wasm32")]
    impl<T> Sent for T {}

    /// Internal recording and decoding contract of an emittable operation.
    pub trait EmitSource: Threads {
        type Params: Copy;
        type Output: Sent;
        type Error: From<GpuMeshAssetError> + Sent;
        fn emit_device(&self) -> &GpuMeshDevice;
        /// Validates the parameters and queues their writes before recording.
        fn emit_prepare(&mut self, params: Self::Params) -> Result<(), Self::Error>;
        fn emit_stage_count(&self) -> usize;
        /// Records stage `stage` of this member; `group` is the member count
        /// of the submission (some operations fuse small group members).
        fn emit_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize, group: usize);
        /// Status words copied ahead of the payload.
        fn emit_status(&self) -> Region<'_>;
        /// The variable output count of a status record (or its error).
        fn emit_count(&self, status: &[u32]) -> Result<u64, Self::Error>;
        /// First count hint, before any frame was seen.
        fn emit_initial_hint(&self) -> u64;
        /// Largest count the resident buffers hold.
        fn emit_max_hint(&self) -> u64;
        /// Payload regions for a count hint, packed back to back.
        fn emit_regions(&self, hint: u64) -> Vec<Region<'_>>;
        /// Decodes `payload`, laid out by `emit_regions(hint)`, for `count`.
        fn emit_decode(
            &self,
            status: &[u32],
            count: u64,
            hint: u64,
            payload: &[u32],
        ) -> Result<Self::Output, Self::Error>;
        /// [`Self::emit_decode`] into a caller-owned output whose
        /// allocations are reused; the result is identical.
        fn emit_decode_into(
            &self,
            status: &[u32],
            count: u64,
            hint: u64,
            payload: &[u32],
            output: &mut Self::Output,
        ) -> Result<(), Self::Error> {
            *output = self.emit_decode(status, count, hint, payload)?;
            Ok(())
        }
        /// Whether this member takes the host route: below the size where
        /// a GPU round trip can win, its output is computed on the CPU at
        /// receive, bit-identical to the GPU frame's decode (the source is
        /// immutable after preparation, so receive-time and submit-time
        /// evaluation agree). Off by default.
        fn emit_host_eligible(&self, _params: Self::Params) -> bool {
            false
        }
        /// The host route's output, into `into` when given (its allocations
        /// reused), else a new owned output. Called only when
        /// [`Self::emit_host_eligible`] holds.
        fn emit_host(
            &self,
            _params: Self::Params,
            _into: Option<&mut Self::Output>,
        ) -> Result<Option<Self::Output>, Self::Error> {
            Err(GpuMeshAssetError::Execution("no host route for this emit source".into()).into())
        }
    }

    /// Whether a source of `triangles` takes the host route: at most
    /// `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES` (native screens, read at
    /// preparation; `0` disables the route, also for empty sources) or
    /// `default` triangles.
    pub fn host_route_fits(triangles: usize, default: usize) -> bool {
        let max = crate::screen_env::var("CRATER_HOST_EMIT_CPU_MAX_TRIANGLES")
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(default);
        max > 0 && triangles <= max
    }

    /// Decodes into `into` when given, else into a new owned output.
    pub fn decode_to<S: EmitSource>(
        member: &S,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
        into: Option<&mut S::Output>,
    ) -> Result<Option<S::Output>, S::Error> {
        match into {
            Some(output) => member
                .emit_decode_into(status, count, hint, payload, output)
                .map(|()| None),
            None => member.emit_decode(status, count, hint, payload).map(Some),
        }
    }
}

/// Operations whose resident output a [`GpuHostEmitter`] emits to the host.
pub trait GpuHostEmit: sealed::EmitSource {}

impl<T: sealed::EmitSource> GpuHostEmit for T {}

/// One member's status and payload inside a frame's host buffer.
struct MemberSlot {
    member: usize,
    /// The frame buffer holding this member.
    part: usize,
    /// Byte offset of the status words in that buffer.
    offset: u64,
    status_words: u64,
    hint: u64,
    bytes: u64,
}

/// A host-mappable buffer of a frame, mapped once.
struct FramePart {
    buffer: Option<wgpu::Buffer>,
    bytes: u64,
    receiver: Option<oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    mapped: Option<Result<(), wgpu::BufferAsyncError>>,
}

/// One submission: every member's status and payload in one host-mappable
/// buffer (more only where the members exceed the device's buffer size).
struct Frame<P> {
    slots: Vec<MemberSlot>,
    parts: Vec<FramePart>,
    submission: Option<wgpu::SubmissionIndex>,
    params: P,
    /// A host-route frame: no GPU work; every member's output is computed
    /// on the CPU at receive.
    host: bool,
}

/// Emits a prepared operation's output into host memory, one frame per
/// submission, with any number of frames in flight.
pub struct GpuHostEmitter<S: GpuHostEmit> {
    device: Option<GpuMeshDevice>,
    hints: Vec<(usize, u64)>,
    free: Vec<wgpu::Buffer>,
    in_flight: VecDeque<Frame<S::Params>>,
    readback_bytes: u64,
}

impl<S: GpuHostEmit> Default for GpuHostEmitter<S> {
    fn default() -> Self {
        Self::new()
    }
}

fn member_key<S>(member: &S) -> usize {
    member as *const S as usize
}

fn slot_layout(status: u64, regions: &[sealed::Region<'_>]) -> u64 {
    status * 4 + regions.iter().map(|region| region.2).sum::<u64>()
}

/// Member slots of a frame buffer start on this byte alignment.
const SLOT_ALIGN: u64 = 256;

/// The decode of one member whose count fits its hint.
struct DecodeJob<'m, 'w, S: GpuHostEmit> {
    index: usize,
    member: &'m S,
    status: &'w [u32],
    count: u64,
    hint: u64,
    payload: &'w [u32],
    into: Option<&'m mut S::Output>,
}

type Decoded<S> = Result<Option<<S as sealed::EmitSource>::Output>, <S as sealed::EmitSource>::Error>;

fn run_job<S: GpuHostEmit>(job: DecodeJob<'_, '_, S>) -> (usize, Decoded<S>) {
    let decoded = sealed::decode_to(job.member, job.status, job.count, job.hint, job.payload, job.into);
    (job.index, decoded)
}

/// Below this many payload words in a frame, its members decode in turn.
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_GROUP_DECODE_MIN: usize = 1 << 18;

/// Decodes the members of a frame; several members holding at least
/// [`PARALLEL_GROUP_DECODE_MIN`] words together decode on several threads
/// (each member's own decode may split further). Smaller frames decode on
/// the calling thread: waking the pool costs more than they take.
fn decode_jobs<S: GpuHostEmit>(jobs: Vec<DecodeJob<'_, '_, S>>) -> Vec<(usize, Decoded<S>)> {
    #[cfg(not(target_arch = "wasm32"))]
    if jobs.len() > 1
        && jobs.iter().map(|job| job.payload.len()).sum::<usize>() >= PARALLEL_GROUP_DECODE_MIN
    {
        use rayon::prelude::*;
        return jobs.into_par_iter().map(run_job).collect();
    }
    jobs.into_iter().map(run_job).collect()
}

impl<S: GpuHostEmit> GpuHostEmitter<S> {
    pub fn new() -> Self {
        Self {
            device: None,
            hints: Vec::new(),
            free: Vec::new(),
            in_flight: VecDeque::new(),
            readback_bytes: 0,
        }
    }

    /// Submitted frames not yet received.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Bytes copied into host-mappable slots so far (all frames, including
    /// overflow completions).
    pub fn readback_bytes(&self) -> u64 {
        self.readback_bytes
    }

    fn hint(&self, key: usize, member: &S) -> u64 {
        self.hints
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, hint)| *hint)
            .unwrap_or_else(|| member.emit_initial_hint())
            .min(member.emit_max_hint())
    }

    fn set_hint(&mut self, key: usize, hint: u64) {
        match self.hints.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = hint,
            None => self.hints.push((key, hint)),
        }
    }

    fn acquire(&mut self, device: &GpuMeshDevice, bytes: u64) -> wgpu::Buffer {
        let bytes = bytes.max(4);
        if let Some(index) = self
            .free
            .iter()
            .position(|buffer| buffer.size() >= bytes && buffer.size() <= bytes.saturating_mul(2))
        {
            return self.free.swap_remove(index);
        }
        device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute GPU host emit slot"),
            size: bytes.next_multiple_of(4096),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn release(&mut self, buffer: wgpu::Buffer) {
        self.free.push(buffer);
        // Keep a bounded ring; the oldest spare goes first.
        if self.free.len() > 64 {
            self.free.remove(0);
        }
    }

    /// Records one frame: every member's compute (stage by stage across the
    /// members, one compute pass) and the copy of its status and output into
    /// the frame's host buffer, in ONE submission with ONE mapped readback.
    pub fn submit_group<'a>(
        &mut self,
        members: impl IntoIterator<Item = &'a mut S>,
        params: S::Params,
    ) -> Result<(), S::Error>
    where
        S: 'a,
    {
        let mut members: Vec<&'a mut S> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Err(GpuMeshAssetError::Execution("empty GPU emit group".into()).into());
        };
        let device = first.emit_device().clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.emit_device().same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        if let Some(own) = &self.device
            && !own.same_device(&device)
        {
            return Err(GpuMeshAssetError::Execution(
                "GPU emitter belongs to another device".into(),
            )
            .into());
        }
        self.device.get_or_insert_with(|| device.clone());
        // Host route: when every member is below its GPU round-trip cutoff,
        // the frame carries no GPU work and its outputs are computed on the
        // CPU at receive (bit-identical; see `emit_host_eligible`).
        if members.iter().all(|member| member.emit_host_eligible(params)) {
            let slots = members
                .iter()
                .map(|member| MemberSlot {
                    member: member_key::<S>(member),
                    part: 0,
                    offset: 0,
                    status_words: 0,
                    hint: 0,
                    bytes: 0,
                })
                .collect();
            self.in_flight.push_back(Frame {
                slots,
                parts: Vec::new(),
                submission: None,
                params,
                host: true,
            });
            return Ok(());
        }
        for member in members.iter_mut() {
            member.emit_prepare(params)?;
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU host emit"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU host emit stages"),
                timestamp_writes: None,
            });
            let stages = members
                .iter()
                .map(|member| member.emit_stage_count())
                .max()
                .unwrap_or(0);
            let group = members.len();
            for stage in 0..stages {
                for member in &members {
                    if stage < member.emit_stage_count() {
                        member.emit_stage(&mut pass, stage, group);
                    }
                }
            }
        }
        // Members share one buffer up to the device's buffer size (WebGPU
        // default: 256 MiB); a member alone above it keeps its own buffer.
        let cap = device.raw_limits().max_buffer_size;
        let mut slots = Vec::with_capacity(members.len());
        let mut totals = vec![0u64];
        for member in &members {
            let key = member_key::<S>(member);
            let hint = self.hint(key, member);
            let status = member.emit_status();
            let bytes = slot_layout(status.2 / 4, &member.emit_regions(hint));
            let mut offset = *totals.last().expect("one part");
            if offset > 0 && offset + bytes > cap {
                totals.push(0);
                offset = 0;
            }
            *totals.last_mut().expect("one part") = (offset + bytes).next_multiple_of(SLOT_ALIGN);
            slots.push(MemberSlot {
                member: key,
                part: totals.len() - 1,
                offset,
                status_words: status.2 / 4,
                hint,
                bytes,
            });
        }
        let buffers: Vec<_> = totals.iter().map(|&total| self.acquire(&device, total)).collect();
        for (member, slot) in members.iter().zip(&slots) {
            let buffer = &buffers[slot.part];
            let status = member.emit_status();
            encoder.copy_buffer_to_buffer(status.0, status.1, buffer, slot.offset, status.2);
            // Regions that continue each other in one source are copied as
            // one span (same bytes at the same slot offsets, fewer copies).
            let mut at = slot.offset + status.2;
            let mut span: Option<sealed::Region<'_>> = None;
            for (source, offset, length) in member.emit_regions(slot.hint) {
                if length == 0 {
                    continue;
                }
                match &mut span {
                    Some((from, start, len))
                        if std::ptr::eq(*from, source) && *start + *len == offset =>
                    {
                        *len += length;
                    }
                    _ => {
                        if let Some((from, start, len)) = span.replace((source, offset, length)) {
                            encoder.copy_buffer_to_buffer(from, start, buffer, at, len);
                            at += len;
                        }
                    }
                }
            }
            if let Some((from, start, len)) = span {
                encoder.copy_buffer_to_buffer(from, start, buffer, at, len);
            }
            self.readback_bytes += slot.bytes;
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        let parts = buffers
            .into_iter()
            .zip(totals)
            .map(|(buffer, total)| {
                let bytes = total.max(4);
                let (sender, receiver) = oneshot::channel();
                buffer
                    .slice(..bytes)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
                FramePart {
                    buffer: Some(buffer),
                    bytes,
                    receiver: Some(receiver),
                    mapped: None,
                }
            })
            .collect();
        self.in_flight.push_back(Frame {
            slots,
            parts,
            submission: Some(submission),
            params,
            host: false,
        });
        Ok(())
    }

    /// [`Self::submit_group`] for one member.
    pub fn submit(&mut self, member: &mut S, params: S::Params) -> Result<(), S::Error> {
        self.submit_group([member], params)
    }

    /// Waits for the oldest frame and decodes every member's output, in
    /// member order. `members` must be the frame's members, in order.
    pub async fn receive_group<'a>(
        &mut self,
        members: impl IntoIterator<Item = &'a mut S>,
    ) -> Result<Vec<S::Output>, S::Error>
    where
        S: 'a,
    {
        self.receive_frame(members.into_iter().collect(), None).await
    }

    /// [`Self::receive_group`] into caller-owned outputs, one per member in
    /// member order. Their allocations are reused across frames (no fresh
    /// pages to fault in); the decoded values are identical.
    pub async fn receive_group_into<'a>(
        &mut self,
        members: impl IntoIterator<Item = &'a mut S>,
        outputs: &mut [S::Output],
    ) -> Result<(), S::Error>
    where
        S: 'a,
    {
        self.receive_frame(members.into_iter().collect(), Some(outputs))
            .await
            .map(|_| ())
    }

    /// [`Self::receive_group_into`] for one member.
    pub async fn receive_into(&mut self, member: &mut S, output: &mut S::Output) -> Result<(), S::Error> {
        self.receive_group_into([member], std::slice::from_mut(output)).await
    }

    /// [`Self::emit`] into a caller-owned, reused output.
    pub async fn emit_into(
        &mut self,
        member: &mut S,
        params: S::Params,
        output: &mut S::Output,
    ) -> Result<(), S::Error> {
        self.submit(&mut *member, params)?;
        self.receive_into(member, output).await
    }

    async fn receive_frame<'a>(
        &mut self,
        mut members: Vec<&'a mut S>,
        into: Option<&mut [S::Output]>,
    ) -> Result<Vec<S::Output>, S::Error>
    where
        S: 'a,
    {
        if let Some(outputs) = &into
            && outputs.len() != members.len()
        {
            return Err(GpuMeshAssetError::Execution(
                "GPU emit outputs do not match the frame's members".into(),
            )
            .into());
        }
        let mut frame = self
            .in_flight
            .pop_front()
            .ok_or_else(|| GpuMeshAssetError::Execution("no GPU emit frame in flight".into()))?;
        if frame.slots.len() != members.len()
            || frame
                .slots
                .iter()
                .zip(&members)
                .any(|(slot, member)| slot.member != member_key::<S>(member))
        {
            self.in_flight.push_front(frame);
            return Err(GpuMeshAssetError::Execution(
                "GPU emit frame received with other members".into(),
            )
            .into());
        }
        let device = self.device.clone().expect("set by submit");
        if frame.host {
            device.check_device()?;
            let params = frame.params;
            let mut outputs = Vec::with_capacity(members.len());
            let mut failure = None;
            let mut targets: Vec<Option<&mut S::Output>> = match into {
                Some(outputs) => outputs.iter_mut().map(Some).collect(),
                None => (0..members.len()).map(|_| None).collect(),
            };
            for (member, target) in members.iter().zip(targets.iter_mut()) {
                match member.emit_host(params, target.take()) {
                    Ok(Some(output)) => outputs.push(output),
                    Ok(None) => {}
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
            return match failure {
                Some(error) => Err(error),
                None => Ok(outputs),
            };
        }
        wait_frame(&device, &mut frame).await?;
        let buffers: Vec<_> = frame
            .parts
            .iter_mut()
            .map(|part| part.buffer.take().expect("frame buffer"))
            .collect();
        let slots = std::mem::take(&mut frame.slots);
        let count = members.len();
        let mut targets: Vec<Option<&mut S::Output>> = match into {
            Some(outputs) => outputs.iter_mut().map(Some).collect(),
            None => (0..count).map(|_| None).collect(),
        };
        let mut results: Vec<Option<Decoded<S>>> = (0..count).map(|_| None).collect();
        // Members whose count exceeds their hint: (index, status, count).
        let mut overflow = Vec::new();
        let viewed: GpuMeshAssetResult<Vec<_>> = frame
            .parts
            .iter_mut()
            .zip(&buffers)
            .map(|(part, buffer)| {
                part.mapped
                    .take()
                    .unwrap_or(Ok(()))
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                buffer
                    .slice(..part.bytes)
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
            })
            .collect();
        match viewed {
            Err(error) => {
                for buffer in buffers {
                    buffer.unmap();
                    self.release(buffer);
                }
                return Err(error.into());
            }
            Ok(views) => {
                let parts: Vec<&[u32]> =
                    views.iter().map(|view| bytemuck::cast_slice::<u8, u32>(view)).collect();
                let mut jobs = Vec::with_capacity(count);
                for (index, ((slot, member), target)) in
                    slots.iter().zip(&members).zip(targets.iter_mut()).enumerate()
                {
                    let words = parts[slot.part];
                    let base = (slot.offset / 4) as usize;
                    let end = base + (slot.bytes / 4) as usize;
                    let status = &words[base..base + slot.status_words as usize];
                    match member.emit_count(status) {
                        Ok(fits) if fits <= slot.hint => {
                            self.set_hint(slot.member, fits.max(1));
                            jobs.push(DecodeJob {
                                index,
                                member: &**member,
                                status,
                                count: fits,
                                hint: slot.hint,
                                payload: &words[base + slot.status_words as usize..end],
                                into: target.take(),
                            });
                        }
                        Ok(over) => {
                            self.set_hint(slot.member, over);
                            overflow.push((index, status.to_vec(), over));
                        }
                        Err(error) => results[index] = Some(Err(error)),
                    }
                }
                for (index, decoded) in decode_jobs(jobs) {
                    results[index] = Some(decoded);
                }
                drop(parts);
                drop(views);
            }
        }
        for buffer in buffers {
            buffer.unmap();
            self.release(buffer);
        }
        // Overflow: the resident output still holds this frame unless a later
        // frame of this emitter was submitted; then recompute it exactly.
        for (index, status, over) in overflow {
            let target = targets[index].take();
            let completed = self
                .complete_overflow(&device, &mut *members[index], frame.params, &status, over, target)
                .await;
            results[index] = Some(completed);
        }
        let mut outputs = Vec::with_capacity(count);
        let mut failure = None;
        for result in results {
            match result.expect("every member decoded") {
                Ok(Some(output)) => outputs.push(output),
                Ok(None) => {}
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(outputs),
        }
    }

    /// [`Self::receive_group`] for one member.
    pub async fn receive(&mut self, member: &mut S) -> Result<S::Output, S::Error> {
        let mut outputs = self.receive_group([member]).await?;
        Ok(outputs.pop().expect("one member"))
    }

    /// One frame, not pipelined: submit, then receive.
    pub async fn emit(&mut self, member: &mut S, params: S::Params) -> Result<S::Output, S::Error> {
        self.submit(&mut *member, params)?;
        self.receive(member).await
    }

    /// Waits for every frame in flight and drops their outputs.
    pub async fn discard_all(&mut self) -> Result<(), S::Error> {
        let device = match &self.device {
            Some(device) => device.clone(),
            None => return Ok(()),
        };
        while let Some(mut frame) = self.in_flight.pop_front() {
            let waited = wait_frame(&device, &mut frame).await;
            for part in &mut frame.parts {
                if let Some(buffer) = part.buffer.take() {
                    buffer.unmap();
                    self.release(buffer);
                }
            }
            waited?;
        }
        Ok(())
    }

    /// Completes a member whose count exceeded its frame's hint.
    async fn complete_overflow(
        &mut self,
        device: &GpuMeshDevice,
        member: &mut S,
        params: S::Params,
        status: &[u32],
        count: u64,
        into: Option<&mut S::Output>,
    ) -> Result<Option<S::Output>, S::Error> {
        let later = !self.in_flight.is_empty();
        let regions_hint = count;
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU host emit completion"),
                });
        if later {
            for frame in self.in_flight.iter_mut() {
                wait_frame(device, frame).await?;
            }
            member.emit_prepare(params)?;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU host emit recompute"),
                timestamp_writes: None,
            });
            for stage in 0..member.emit_stage_count() {
                member.emit_stage(&mut pass, stage, 1);
            }
        }
        let regions = member.emit_regions(regions_hint);
        let bytes = slot_layout(0, &regions);
        let buffer = self.acquire(device, bytes);
        let mut at = 0;
        for (source, offset, length) in regions {
            if length > 0 {
                encoder.copy_buffer_to_buffer(source, offset, &buffer, at, length);
            }
            at += length;
        }
        self.readback_bytes += bytes;
        let submission = device.raw_queue().submit([encoder.finish()]);
        let result = read_mapped(device, &buffer, bytes, submission).await.and_then(|()| {
            let view = buffer
                .slice(..bytes)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            Ok(bytemuck::cast_slice::<u8, u32>(&view).to_vec())
        });
        buffer.unmap();
        self.release(buffer);
        let payload = result?;
        sealed::decode_to(&*member, status, count, regions_hint, &payload, into)
    }
}

/// Waits until every buffer of the frame is mapped (or failed).
async fn wait_frame<P>(device: &GpuMeshDevice, frame: &mut Frame<P>) -> GpuMeshAssetResult<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(submission) = frame.submission.clone() {
        let parts = &mut frame.parts;
        device.finish_polled_until(submission, || {
            let mut all = true;
            for part in parts.iter_mut() {
                if part.mapped.is_none()
                    && let Some(receiver) = part.receiver.as_mut()
                    && let Ok(Some(result)) = receiver.try_recv()
                {
                    part.mapped = Some(result);
                }
                all &= part.mapped.is_some();
            }
            all
        }).await?;
        frame.submission = None;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = frame.submission.take();
    for part in &mut frame.parts {
        if part.mapped.is_none()
            && let Some(receiver) = part.receiver.take()
        {
            part.mapped = Some(
                receiver
                    .await
                    .map_err(|_| GpuMeshAssetError::Execution("emit map callback dropped".into()))?,
            );
        }
    }
    device.check_device()
}

async fn read_mapped(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    bytes: u64,
    submission: wgpu::SubmissionIndex,
) -> GpuMeshAssetResult<()> {
    let (sender, receiver) = oneshot::channel();
    buffer
        .slice(..bytes)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("emit map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    device.check_device()
}

/// Below this many words a decode copies on the calling thread.
const PARALLEL_DECODE_MIN: usize = 1 << 16;

pub(crate) fn try_vec<T>(count: usize) -> GpuMeshAssetResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "GPU host emit output",
        })?;
    Ok(values)
}

/// Gives `out` exactly `len` elements, reusing its allocation. Existing
/// elements are left as they are (every caller overwrites all of them);
/// only a length change writes defaults.
pub(crate) fn fit<T: Copy + Default + Send + Sync>(
    out: &mut Vec<T>,
    len: usize,
) -> GpuMeshAssetResult<()> {
    if out.len() == len {
        return Ok(());
    }
    out.clear();
    out.try_reserve_exact(len)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "GPU host emit output",
        })?;
    if len < PARALLEL_DECODE_MIN {
        out.resize(len, T::default());
    } else {
        use rayon::prelude::*;
        out.par_extend(rayon::iter::repeat_n(T::default(), len));
    }
    Ok(())
}

/// `out[i] = map(&src[i])` into a reused vector, on several threads for
/// large inputs.
pub(crate) fn map_into<A: Sync, T: Copy + Default + Send + Sync>(
    src: &[A],
    out: &mut Vec<T>,
    map: impl Fn(&A) -> T + Sync,
) -> GpuMeshAssetResult<()> {
    fit(out, src.len())?;
    if src.len() < PARALLEL_DECODE_MIN {
        for (slot, value) in out.iter_mut().zip(src) {
            *slot = map(value);
        }
    } else {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 15;
        out.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(out, src)| {
                for (slot, value) in out.iter_mut().zip(src) {
                    *slot = map(value);
                }
            });
    }
    Ok(())
}

/// [`parallel_fill`] into a reused vector.
pub(crate) fn fill_into<T: Copy + Default + Send + Sync>(
    len: usize,
    chunk: usize,
    out: &mut Vec<T>,
    fill: impl Fn(usize, &mut [T]) + Sync,
) -> GpuMeshAssetResult<()> {
    fit(out, len)?;
    if len < PARALLEL_DECODE_MIN {
        for (index, part) in out.chunks_mut(chunk).enumerate() {
            fill(index * chunk, part);
        }
    } else {
        use rayon::prelude::*;
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(index, part)| fill(index * chunk, part));
    }
    Ok(())
}

/// [`prefix_sums`] into a reused vector of `len + 1` values, each running
/// total (summed in u64) stored through `store`. Returns the u64 total.
pub(crate) fn prefix_sums_into<T: Copy + Default + Send + Sync>(
    len: usize,
    value: impl Fn(usize) -> u64 + Sync,
    store: impl Fn(u64) -> T + Sync,
    out: &mut Vec<T>,
) -> GpuMeshAssetResult<u64> {
    fit(out, len + 1)?;
    out[0] = store(0);
    if len < PARALLEL_DECODE_MIN {
        let mut total = 0;
        for (i, slot) in out[1..].iter_mut().enumerate() {
            total += value(i);
            *slot = store(total);
        }
        return Ok(total);
    }
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 15;
    let mut bases: Vec<u64> = (0..len.div_ceil(CHUNK))
        .into_par_iter()
        .map(|chunk| (chunk * CHUNK..((chunk + 1) * CHUNK).min(len)).map(&value).sum())
        .collect();
    let mut total = 0;
    for base in &mut bases {
        let sum = *base;
        *base = total;
        total += sum;
    }
    out[1..]
        .par_chunks_mut(CHUNK)
        .zip(bases.par_iter())
        .enumerate()
        .for_each(|(chunk, (out, &base))| {
            let mut running = base;
            for (k, slot) in out.iter_mut().enumerate() {
                running += value(chunk * CHUNK + k);
                *slot = store(running);
            }
        });
    Ok(total)
}

/// `words` as an owned vector; large outputs are copied (and their fresh
/// pages faulted in) by several threads.
pub(crate) fn decode_words(words: &[u32]) -> GpuMeshAssetResult<Vec<u32>> {
    let mut values = try_vec(words.len())?;
    if words.len() < PARALLEL_DECODE_MIN {
        values.extend_from_slice(words);
    } else {
        use rayon::prelude::*;
        values.par_extend(words.par_iter().copied());
    }
    Ok(values)
}

/// Word pairs as `[u32; 2]` (edge pairs).
pub(crate) fn decode_pairs(words: &[u32]) -> GpuMeshAssetResult<Vec<[u32; 2]>> {
    let pairs: &[[u32; 2]] = bytemuck::cast_slice(words);
    let mut values = try_vec(pairs.len())?;
    if words.len() < PARALLEL_DECODE_MIN {
        values.extend_from_slice(pairs);
    } else {
        use rayon::prelude::*;
        values.par_extend(pairs.par_iter().copied());
    }
    Ok(values)
}

/// Low/high word pairs as u64 (CSR offsets).
pub(crate) fn decode_u64(words: &[u32]) -> GpuMeshAssetResult<Vec<u64>> {
    let pairs: &[[u32; 2]] = bytemuck::cast_slice(words);
    let mut values = try_vec(pairs.len())?;
    let join = |p: &[u32; 2]| u64::from(p[0]) | (u64::from(p[1]) << 32);
    if words.len() < PARALLEL_DECODE_MIN {
        values.extend(pairs.iter().map(join));
    } else {
        use rayon::prelude::*;
        values.par_extend(pairs.par_iter().map(join));
    }
    Ok(values)
}

/// Inclusive running totals of `len` values read by `value(i)`, after a
/// leading zero (CSR offsets from row lengths). Large inputs are summed by
/// several threads in chunks.
pub(crate) fn prefix_sums(
    len: usize,
    value: impl Fn(usize) -> u64 + Sync,
) -> GpuMeshAssetResult<Vec<u64>> {
    let mut sums = try_vec(len + 1)?;
    sums.push(0);
    if len < PARALLEL_DECODE_MIN {
        let mut total = 0;
        sums.extend((0..len).map(|i| {
            total += value(i);
            total
        }));
        return Ok(sums);
    }
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 15;
    let mut bases: Vec<u64> = (0..len.div_ceil(CHUNK))
        .into_par_iter()
        .map(|chunk| (chunk * CHUNK..((chunk + 1) * CHUNK).min(len)).map(&value).sum())
        .collect();
    let mut total = 0;
    for base in &mut bases {
        let sum = *base;
        *base = total;
        total += sum;
    }
    sums.par_extend(rayon::iter::repeat_n(0u64, len));
    sums[1..]
        .par_chunks_mut(CHUNK)
        .zip(bases.par_iter())
        .enumerate()
        .for_each(|(chunk, (out, &base))| {
            let mut running = base;
            for (k, slot) in out.iter_mut().enumerate() {
                running += value(chunk * CHUNK + k);
                *slot = running;
            }
        });
    Ok(sums)
}

/// A `len`-element vector whose chunks of `chunk` elements are written by
/// `fill(first_index, chunk)`, on several threads for large outputs.
pub(crate) fn parallel_fill<T: Copy + Default + Send + Sync>(
    len: usize,
    chunk: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) -> GpuMeshAssetResult<Vec<T>> {
    let mut values = try_vec(len)?;
    if len < PARALLEL_DECODE_MIN {
        values.resize(len, T::default());
        for (index, part) in values.chunks_mut(chunk).enumerate() {
            fill(index * chunk, part);
        }
        return Ok(values);
    }
    use rayon::prelude::*;
    values.par_extend(rayon::iter::repeat_n(T::default(), len));
    values
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(index, part)| fill(index * chunk, part));
    Ok(values)
}

/// One pass of `shaders/gpu_host_pack.wgsl`: pipeline, bindings, workgroups.
pub(crate) type PackPass = (wgpu::ComputePipeline, wgpu::BindGroup, [u32; 2]);

/// Pack passes `(entry, invocations, bindings)` of the host-emit pack shader,
/// all with the uniform `params` at binding 7; `None` when the device's
/// workgroup or dispatch limits do not fit them.
pub(crate) fn pack_passes(
    device: &GpuMeshDevice,
    params: [u32; 8],
    passes: &[(&str, u64, &[(u32, &wgpu::Buffer)])],
) -> Option<Vec<PackPass>> {
    use wgpu::util::DeviceExt;
    let limits = device.raw_limits();
    if limits.max_compute_invocations_per_workgroup < 256 || limits.max_compute_workgroup_size_x < 256
    {
        return None;
    }
    let max_groups = limits.max_compute_workgroups_per_dimension.max(1);
    let dispatches = passes
        .iter()
        .map(|&(_, threads, _)| {
            let groups = u32::try_from(threads.div_ceil(256).max(1)).ok()?;
            let x = groups.min(max_groups);
            let y = groups.div_ceil(x);
            (y <= max_groups && u64::from(x) * u64::from(y) * 256 <= u64::from(u32::MAX))
                .then_some([x, y])
        })
        .collect::<Option<Vec<_>>>()?;
    let raw = device.raw_device();
    let uniform = raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("GPU host emit pack parameters"),
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("GPU host emit pack"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_host_pack.wgsl").into()),
    });
    let passes = passes
        .iter()
        .zip(dispatches)
        .map(|(&(entry, _, bindings), groups)| {
            let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<_> = bindings
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .chain(std::iter::once(wgpu::BindGroupEntry {
                    binding: 7,
                    resource: uniform.as_entire_binding(),
                }))
                .collect();
            let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            (pipeline, bind_group, groups)
        })
        .collect();
    Some(passes)
}

/// A storage buffer the pack passes write and the emit copies from.
pub(crate) fn pack_buffer(device: &GpuMeshDevice, label: &str, words: u64) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: words.max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Whether `words` fit one storage binding of `device`.
pub(crate) fn pack_fits(device: &GpuMeshDevice, words: u64) -> bool {
    let limits = device.raw_limits();
    let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    u32::try_from(words).is_ok() && words.max(1) * 4 <= limit
}
