//! Waiting for submitted GPU work without blocking the calling thread.
//!
//! `wgpu` runs its callbacks only while somebody polls the device. A browser
//! does that by itself; natively the wait has two steps:
//!
//! 1. Poll and yield to the executor for up to [`YIELDING_POLL`]. Most round
//!    trips end here, without the cost of waking another thread.
//! 2. Hand the submission to a helper thread, which waits for it and wakes
//!    the future. The helper starts with the first wait that needs it.

use std::{
    sync::{OnceLock, mpsc},
    time::{Duration, Instant},
};

use futures_channel::oneshot;

/// How long a wait polls, yielding between polls, before the helper takes over.
const YIELDING_POLL: Duration = Duration::from_millis(2);
/// How often the first step asks for its own submission. The polls in between
/// are cheaper, but notice the end only once the whole queue is empty.
const EXACT_CHECK: Duration = Duration::from_micros(50);
/// The helper waits in slices: `wgpu` holds a lock for the length of a wait,
/// and presenting a frame or destroying a buffer needs that lock.
const HELPER_SLICE: Duration = Duration::from_millis(2);

type WaitResult = Result<(), wgpu::PollError>;

struct Job {
    device: wgpu::Device,
    submission: wgpu::SubmissionIndex,
    finished: oneshot::Sender<WaitResult>,
}

/// Waits for the submissions of one device.
#[derive(Default)]
pub(crate) struct GpuWaiter {
    helper: OnceLock<Option<mpsc::Sender<Job>>>,
}

impl GpuWaiter {
    /// Ends when `submission` is complete and its callbacks have run, or, if
    /// that is earlier, when `done` holds after a poll.
    pub(crate) async fn wait(
        &self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        mut done: impl FnMut() -> bool,
    ) -> WaitResult {
        let started = Instant::now();
        let mut next_check = EXACT_CHECK;
        loop {
            if device.poll(wgpu::PollType::Poll)?.is_queue_empty() || done() {
                return Ok(());
            }
            let elapsed = started.elapsed();
            if elapsed >= next_check {
                if complete_within(device, &submission, Duration::ZERO)? {
                    return Ok(());
                }
                if elapsed >= YIELDING_POLL {
                    break;
                }
                next_check = elapsed + EXACT_CHECK;
            }
            yield_now().await;
        }
        let (finished, receiver) = oneshot::channel();
        let job = Job { device: device.clone(), submission: submission.clone(), finished };
        let handed_over =
            self.helper.get_or_init(spawn_helper).as_ref().is_some_and(|jobs| jobs.send(job).is_ok());
        if handed_over && let Ok(result) = receiver.await {
            return result;
        }
        // No helper thread on this system: waiting here is all that is left.
        wait_blocking(device, submission, done)
    }
}

/// [`GpuWaiter::wait`] for functions that are not async: blocks the thread.
pub(crate) fn wait_blocking(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    mut done: impl FnMut() -> bool,
) -> WaitResult {
    let started = Instant::now();
    while started.elapsed() < YIELDING_POLL {
        if device.poll(wgpu::PollType::Poll)?.is_queue_empty() || done() {
            return Ok(());
        }
        std::hint::spin_loop();
    }
    device
        .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })
        .map(|_| ())
}

/// Whether `submission` completes within `timeout`. Runs the callbacks of
/// everything that is complete, also when it does not.
fn complete_within(
    device: &wgpu::Device,
    submission: &wgpu::SubmissionIndex,
    timeout: Duration,
) -> Result<bool, wgpu::PollError> {
    match device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission.clone()),
        timeout: Some(timeout),
    }) {
        Ok(_) => Ok(true),
        Err(wgpu::PollError::Timeout) => Ok(false),
        Err(error) => Err(error),
    }
}

/// The helper ends when its [`GpuWaiter`] is dropped.
fn spawn_helper() -> Option<mpsc::Sender<Job>> {
    let (sender, jobs) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("crater-gpu-wait".into())
        .spawn(move || {
            for Job { device, submission, finished } in jobs {
                let result = loop {
                    // Nobody waits any more: the future was dropped.
                    if finished.is_canceled() {
                        break Ok(());
                    }
                    match complete_within(&device, &submission, HELPER_SLICE) {
                        Ok(true) => break Ok(()),
                        Ok(false) => {}
                        Err(error) => break Err(error),
                    }
                };
                // Before the wake-up, so the caller drops the device last.
                drop(device);
                let _ = finished.send(result);
            }
        })
        .ok()?;
    Some(sender)
}

/// Lets the executor run its other tasks once.
fn yield_now() -> impl Future<Output = ()> {
    let mut yielded = false;
    std::future::poll_fn(move |context| {
        if std::mem::replace(&mut yielded, true) {
            return std::task::Poll::Ready(());
        }
        context.waker().wake_by_ref();
        std::task::Poll::Pending
    })
}
