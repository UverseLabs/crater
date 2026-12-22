//! Mapping completion, polling-error progress and scoped cancellation cleanup.
use super::*;

/// Scope cleanup for all mapping outcomes, including cancellation, allocation
/// failure after mapping and an early native polling error.
pub(super) struct MappingUnmapGuard<'a>(&'a wgpu::Buffer);
impl<'a> MappingUnmapGuard<'a> {
    pub(super) fn new(buffer: &'a wgpu::Buffer) -> Self {
        Self(buffer)
    }
}
impl Drop for MappingUnmapGuard<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// Shared lifecycle for single/group completion buffers. A cancelled await
/// must keep the native submission marker; a successful repeated await must
/// not start a fresh native map without any submission to poll.
pub(super) async fn wait_mapped_completion(
    device: &GpuMeshDevice,
    completion: &wgpu::Buffer,
    submission: &mut Option<wgpu::SubmissionIndex>,
    completed: &mut bool,
) -> GpuMeshAssetResult<()> {
    device.check_device()?;
    if *completed {
        return Ok(());
    }
    let _unmap = MappingUnmapGuard::new(completion);
    let (sender, receiver) = oneshot::channel();
    completion
        .slice(..4)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    super::finish_submission(device, submission.clone(), receiver).await?;
    *submission = None;
    *completed = true;
    Ok(())
}

/// An already-known native polling error must not wait for a callback that
/// might never arrive. Keep callback buffer errors nested so the caller can
/// retain its existing device-error precedence after a successful poll.
pub(super) async fn receive_mapping_after_poll(
    poll: GpuMeshAssetResult<()>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> GpuMeshAssetResult<Result<(), wgpu::BufferAsyncError>> {
    poll?;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("mapping callback was dropped".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    #[test]
    fn known_poll_error_is_ready_while_mapping_sender_is_still_alive() {
        let (sender, receiver) = oneshot::channel();
        let mut future = Box::pin(receive_mapping_after_poll(
            Err(GpuMeshAssetError::Execution(
                "controlled poll failure".into(),
            )),
            receiver,
        ));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut context),
            Poll::Ready(Err(GpuMeshAssetError::Execution(message)))
                if message == "controlled poll failure"));
        drop(future);
        assert!(
            sender.send(Ok(())).is_err(),
            "late callback receiver has been released"
        );
    }

    #[test]
    fn successful_poll_still_requires_the_actual_mapping_callback() {
        let (sender, receiver) = oneshot::channel();
        let mut future = Box::pin(receive_mapping_after_poll(Ok(()), receiver));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
        sender.send(Ok(())).unwrap();
        assert!(matches!(
            future.as_mut().poll(&mut context),
            Poll::Ready(Ok(Ok(())))
        ));
    }

    #[test]
    fn dropped_callback_sender_is_an_error_not_completion_success() {
        let (sender, receiver) = oneshot::channel();
        drop(sender);
        let mut future = Box::pin(receive_mapping_after_poll(Ok(()), receiver));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut context),
            Poll::Ready(Err(GpuMeshAssetError::Execution(message)))
                if message == "mapping callback was dropped"));
    }
}
