//! Pipelined GPU->CPU plane slices of one asset.
//!
//! [`GpuPlaneSliceStream::submit`] records a slice and stages its readback
//! into a host-mappable slot of its own, so several slices may be in flight:
//! the host emit of slice N (f64 positions, segments, polylines) overlaps the
//! GPU work of slice N+1. [`GpuPlaneSliceStream::receive`] returns the oldest
//! submitted slice as exactly the [`crate::slice_plane`] result.
//!
//! A slice whose staged bytes do not hold all of it (more active triangles
//! than the previous slices led to expect, or an uncertain vertex) is
//! completed exactly: from the resident buffers when no later slice was
//! submitted, otherwise by slicing its plane again on its own.
use std::collections::VecDeque;

use futures_channel::oneshot;

use super::{
    Emit, GpuPreparedPlaneSlicer, GpuResidentPlaneSlice, GpuSliceError, complete_from_resident,
};
use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::{SliceOptions, SlicePlane, SliceResult};

/// The readback of one submitted slice.
pub(super) struct StagedSlot {
    pub(super) submission: Option<wgpu::SubmissionIndex>,
    pub(super) topology: bool,
    /// Entries staged after the header (points and segments, or active
    /// triangle indices).
    pub(super) prefix: usize,
    pub(super) bytes: u64,
    pub(super) slot: wgpu::Buffer,
    /// The slicer's submission count with this slice.
    serial: u64,
    receiver: Option<oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    mapped: Option<Result<(), wgpu::BufferAsyncError>>,
}

struct Frame {
    plane: SlicePlane,
    options: SliceOptions,
    /// `None`: the coordinates are too large to certify; the CPU slices
    /// everything at receive.
    staged: Option<StagedSlot>,
}

/// Unmapped slots kept for reuse (a ring: a stream of similar slices cycles
/// through as many slots as it has slices in flight).
#[derive(Default)]
pub(super) struct SlotRing {
    spare: Vec<wgpu::Buffer>,
}

impl SlotRing {
    /// Slots kept at most (deeper streams create the rest as needed).
    const KEPT: usize = 8;

    pub(super) fn acquire(&mut self, device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
        if let Some(index) = self.spare.iter().position(|buffer| buffer.size() == bytes) {
            return self.spare.swap_remove(index);
        }
        // Another size: the readback prefix changed; the old slots go.
        self.spare.clear();
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute plane slice stream slot"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn release(&mut self, slot: wgpu::Buffer) {
        if self.spare.len() < Self::KEPT {
            self.spare.push(slot);
        }
    }
}

impl StagedSlot {
    /// Requests the mapping of a slot whose copies were just submitted.
    pub(super) fn new(
        submission: wgpu::SubmissionIndex,
        topology: bool,
        prefix: usize,
        bytes: u64,
        slot: wgpu::Buffer,
        serial: u64,
    ) -> Self {
        let (sender, receiver) = oneshot::channel();
        slot.slice(..bytes).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        Self {
            submission: Some(submission),
            topology,
            prefix,
            bytes,
            slot,
            serial,
            receiver: Some(receiver),
            mapped: None,
        }
    }

    /// Waits until the slot is mapped (or its mapping failed).
    async fn wait(&mut self, device: &GpuMeshDevice) -> GpuMeshAssetResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(submission) = self.submission.clone() {
            let (receiver, mapped) = (&mut self.receiver, &mut self.mapped);
            device.finish_polled_until(submission, || {
                if mapped.is_none()
                    && let Some(pending) = receiver.as_mut()
                    && let Ok(Some(result)) = pending.try_recv()
                {
                    *mapped = Some(result);
                }
                mapped.is_some()
            }).await?;
            self.submission = None;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = self.submission.take();
        if self.mapped.is_none()
            && let Some(receiver) = self.receiver.take()
        {
            self.mapped = Some(receiver.await.map_err(|_| {
                GpuMeshAssetError::Execution("plane slice map callback dropped".into())
            })?);
        }
        device.check_device()?;
        match self.mapped.take() {
            Some(Ok(())) => Ok(()),
            Some(Err(error)) => Err(GpuMeshAssetError::Execution(error.to_string())),
            None => Err(GpuMeshAssetError::Execution(
                "plane slice slot was not mapped".into(),
            )),
        }
    }
}

/// A stream of host plane slices of one asset; see the module docs.
///
/// The stream borrows the slicer and the asset, so positions cannot change
/// while slices are in flight. Dropping it abandons the slices in flight.
pub struct GpuPlaneSliceStream<'a> {
    slicer: &'a mut GpuPreparedPlaneSlicer,
    asset: &'a GpuMeshAsset,
    frames: VecDeque<Frame>,
}

impl GpuPreparedPlaneSlicer {
    /// A pipelined stream of exact host slices of `asset` (the asset this
    /// slicer was prepared for).
    pub fn host_stream<'a>(&'a mut self, asset: &'a GpuMeshAsset) -> GpuPlaneSliceStream<'a> {
        GpuPlaneSliceStream {
            slicer: self,
            asset,
            frames: VecDeque::new(),
        }
    }
}

impl GpuPlaneSliceStream<'_> {
    /// Slices submitted and not yet received.
    pub fn in_flight(&self) -> usize {
        self.frames.len()
    }

    /// Submits the slice by `plane`; its GPU work and readback start now.
    pub fn submit(&mut self, plane: SlicePlane, options: SliceOptions) -> Result<(), GpuSliceError> {
        let staged = self.slicer.submit_staged(self.asset, plane, options)?;
        self.frames.push_back(Frame {
            plane,
            options,
            staged,
        });
        Ok(())
    }

    /// Waits for the oldest submitted slice and returns its exact
    /// [`crate::slice_plane`] result.
    pub async fn receive(&mut self) -> Result<SliceResult, GpuSliceError> {
        let mut out = crate::slice::empty_slice_result();
        self.receive_into(&mut out).await?;
        Ok(out)
    }

    /// [`Self::receive`] into a caller-owned result whose allocations are
    /// reused (for example the result of an earlier slice that is no longer
    /// needed). The value is identical; after an error `out` holds no
    /// meaningful slice.
    pub async fn receive_into(&mut self, out: &mut SliceResult) -> Result<(), GpuSliceError> {
        let frame = self.frames.pop_front().ok_or_else(|| {
            GpuMeshAssetError::Execution("no plane slice in flight".into())
        })?;
        let (plane, options) = (frame.plane, frame.options);
        let Some(mut staged) = frame.staged else {
            return self.slicer.slice_on_cpu(self.asset, plane, options, out);
        };
        let device = self.slicer.device.clone();
        // A slot whose mapping failed is not reused.
        staged.wait(&device).await?;
        let emitted = match staged.slot.slice(..staged.bytes).get_mapped_range() {
            Ok(view) => self.slicer.emit_staged(
                self.asset,
                plane,
                options,
                staged.topology,
                staged.prefix,
                bytemuck::cast_slice::<u8, u32>(&view),
                out,
            ),
            Err(error) => Err(GpuMeshAssetError::Execution(error.to_string()).into()),
        };
        staged.slot.unmap();
        let serial = staged.serial;
        self.slicer.slots.release(staged.slot);
        match emitted? {
            Emit::Done => Ok(()),
            // Nothing was submitted after this slice: the resident buffers
            // still hold it.
            incomplete if serial == self.slicer.submissions => {
                complete_from_resident(self.slicer, self.asset, plane, options, incomplete, out)
                    .await
            }
            // A later slice (of the stream, or an earlier one sliced again)
            // overwrote the resident buffers; the slots of the slices in
            // flight are already staged: slice this plane again on its own.
            _ => {
                self.slicer.stats.resliced += 1;
                let slice: GpuResidentPlaneSlice<'_> =
                    self.slicer.slice_resident(self.asset, plane, options)?;
                slice.download_into(out).await
            }
        }
    }
}
