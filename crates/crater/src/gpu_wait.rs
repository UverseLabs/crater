//! Waiting for submitted GPU work without blocking the calling thread.
//!
//! `wgpu` runs its callbacks only while somebody polls the device. A browser
//! does that by itself; natively the wait has two steps:
//!
//! 1. Poll and yield to the executor for up to [`YIELDING_POLL`]. Most round
//!    trips end here, without the cost of waking another thread.
//! 2. Leave the polling to a helper thread, whose polls run the callback that
//!    wakes the future. It starts with the first wait that needs it.
//!
//! No step uses `PollType::Wait` with a timeout: `wgpu` 30 panics when such a
//! wait runs out while another thread sees the queue become empty.

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc},
    task::{Poll, Waker},
    time::{Duration, Instant},
};

use futures_channel::oneshot;

/// How long a wait polls, yielding between polls, before the helper takes over.
const YIELDING_POLL: Duration = Duration::from_millis(2);
/// The helper sleeps for this part of the time that a wait lasts already,
/// within the limits, so a wait ends at most a few percent late.
const SLEEP_PART: u32 = 50;
const MIN_SLEEP: Duration = Duration::from_micros(50);
const MAX_SLEEP: Duration = Duration::from_millis(1);
/// The helper only yields before that. Windows cannot sleep for less than
/// about half a millisecond, which would make shorter waits end late.
const FIRST_SLEEP: Duration = Duration::from_millis(if cfg!(windows) { 25 } else { 0 });

type WaitResult = Result<(), wgpu::PollError>;

/// A wait that the helper polls for.
struct Job {
    started: Instant,
    /// Taken when the wait is over, so that the helper never drops the last
    /// reference to a device.
    device: Mutex<Option<wgpu::Device>>,
    /// Of a wait that checks something itself after every poll. The others
    /// are woken by their callback alone.
    waker: Mutex<Option<Waker>>,
}

/// Ends the job with its wait, also when the future is dropped.
struct JobGuard(Arc<Job>);

impl Drop for JobGuard {
    fn drop(&mut self) {
        drop(lock(&self.0.device).take());
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Waits for the submissions of one device.
#[derive(Default)]
pub(crate) struct GpuWaiter {
    helper: OnceLock<Option<mpsc::Sender<Arc<Job>>>>,
}

impl GpuWaiter {
    /// Ends when `submission` and all others so far are complete and their
    /// callbacks have run, or, if that is earlier, when `done` holds after a
    /// poll. `CHECKS`: whether `done` ever does.
    pub(crate) async fn wait<const CHECKS: bool>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        submission: wgpu::SubmissionIndex,
        mut done: impl FnMut() -> bool,
    ) -> WaitResult {
        let started = Instant::now();
        // Runs after the mapping callbacks of the same work. Dropped without
        // a call when the device is lost, which ends the wait too.
        let (sender, mut finished) = oneshot::channel::<()>();
        queue.on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        loop {
            device.poll(wgpu::PollType::Poll)?;
            if !matches!(finished.try_recv(), Ok(None)) || done() {
                return Ok(());
            }
            if started.elapsed() >= YIELDING_POLL {
                break;
            }
            yield_now().await;
        }
        let job = JobGuard(Arc::new(Job {
            started,
            device: Mutex::new(Some(device.clone())),
            waker: Mutex::default(),
        }));
        let helper = self.helper.get_or_init(spawn_helper).as_ref();
        if !helper.is_some_and(|jobs| jobs.send(job.0.clone()).is_ok()) {
            // No helper thread on this system: waiting here is all that is left.
            return wait_blocking(device, submission);
        }
        std::future::poll_fn(|context| {
            if CHECKS {
                // Before the check, so that no poll in between is missed.
                *lock(&job.0.waker) = Some(context.waker().clone());
            }
            if Pin::new(&mut finished).poll(context).is_ready() || done() {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }
}

/// [`GpuWaiter::wait`] for functions that are not async: blocks the thread.
pub(crate) fn wait_blocking(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
) -> WaitResult {
    let started = Instant::now();
    while started.elapsed() < YIELDING_POLL {
        if device.poll(wgpu::PollType::Poll)?.is_queue_empty() {
            return Ok(());
        }
        std::hint::spin_loop();
    }
    device
        .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })
        .map(|_| ())
}

/// The helper ends when its [`GpuWaiter`] is dropped.
fn spawn_helper() -> Option<mpsc::Sender<Arc<Job>>> {
    let (sender, incoming) = mpsc::channel::<Arc<Job>>();
    std::thread::Builder::new()
        .name("crater-gpu-wait".into())
        .spawn(move || {
            let mut jobs = Vec::new();
            loop {
                if jobs.is_empty() {
                    let Ok(job) = incoming.recv() else { return };
                    jobs.push(job);
                }
                jobs.extend(incoming.try_iter());
                // One poll serves every wait on the device.
                let mut polled = false;
                jobs.retain(|job| {
                    let device = lock(&job.device);
                    if let Some(device) = &*device
                        && !polled
                    {
                        let _ = device.poll(wgpu::PollType::Poll);
                        polled = true;
                    }
                    device.is_some()
                });
                for job in &jobs {
                    if let Some(waker) = lock(&job.waker).take() {
                        waker.wake();
                    }
                }
                if let Some(shortest) = jobs.iter().map(|job| job.started.elapsed()).min() {
                    if shortest < FIRST_SLEEP {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep((shortest / SLEEP_PART).clamp(MIN_SLEEP, MAX_SLEEP));
                    }
                }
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
