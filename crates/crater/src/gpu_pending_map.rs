//! Releases a readback buffer when the future that waits for it is dropped.

/// Held from `map_async` until the mapping has succeeded or failed. Dropped
/// before that (a cancelled future), it takes the mapping back, so that the
/// next call can use the buffer.
pub(crate) struct PendingMap(Option<wgpu::Buffer>);

impl PendingMap {
    pub(crate) fn new(buffer: &wgpu::Buffer) -> Self {
        Self(Some(buffer.clone()))
    }

    /// The mapping succeeded or failed; the caller unmaps the buffer.
    pub(crate) fn settled(mut self) {
        self.0 = None;
    }
}

impl Drop for PendingMap {
    fn drop(&mut self) {
        if let Some(buffer) = self.0.take() {
            buffer.unmap();
        }
    }
}
