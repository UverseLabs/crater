//! Helper threads for the host side of a single plane slice.
//!
//! A caller about to wait (for a GPU readback) or to start a slice of a
//! large mesh calls [`EmitHelper::arm`]; the helpers wake and spin, so by
//! the time the work can be split they take chunks at once. A rayon join
//! from outside the pool would instead wake sleeping workers at that point
//! and block the caller on a latch, which costs more than the work it
//! splits. Armed helpers spin for a few milliseconds, serving every job
//! posted in that time, then park again.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::Thread;
use std::time::{Duration, Instant};

use super::ChunkRunner;

/// How long an armed helper spins for a job before it parks again.
const SPIN: Duration = Duration::from_millis(4);

/// Most helper threads (besides the calling thread).
const MAX_HELPERS: usize = 3;

/// A posted job: the task with its lifetime erased. [`EmitHelper::run`]
/// does not return before every helper has left the job, so the task
/// outlives every use.
#[derive(Clone, Copy)]
struct Job {
    task: *const (dyn Fn(usize) + Sync),
    chunks: usize,
}

// SAFETY: the task is `Sync`, and it is only called while `run` keeps it
// alive (see `Job`).
unsafe impl Send for Job {}

#[derive(Default)]
struct Shared {
    /// Incremented by every `arm`.
    armed: AtomicU64,
    /// Incremented by every posted job.
    serial: AtomicU64,
    posted: AtomicBool,
    /// Helpers inside the posted job.
    active: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    job: Mutex<Option<Job>>,
    /// One job at a time; another caller works alone.
    busy: Mutex<()>,
}

impl Shared {
    /// Claims and runs chunks until none is left.
    fn work(&self, job: Job) {
        loop {
            let index = self.next.fetch_add(1, Ordering::AcqRel);
            if index >= job.chunks {
                return;
            }
            // SAFETY: see `Job`.
            let task = unsafe { &*job.task };
            if catch_unwind(AssertUnwindSafe(|| task(index))).is_err() {
                self.panicked.store(true, Ordering::Release);
            }
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// The process's slice helper threads.
pub(crate) struct EmitHelper {
    shared: Arc<Shared>,
    threads: Vec<Thread>,
}

impl EmitHelper {
    /// The helpers, started on first use; `None` where no thread starts.
    pub(crate) fn get() -> Option<&'static Self> {
        static HELPER: OnceLock<Option<EmitHelper>> = OnceLock::new();
        HELPER.get_or_init(Self::start).as_ref()
    }

    fn start() -> Option<Self> {
        let count = std::thread::available_parallelism()
            .map_or(1, |threads| threads.get())
            .saturating_sub(1)
            .clamp(1, MAX_HELPERS);
        let shared = Arc::new(Shared::default());
        let threads: Vec<Thread> = (0..count)
            .filter_map(|index| {
                let state = shared.clone();
                std::thread::Builder::new()
                    .name(format!("boolcompute slice helper {index}"))
                    .spawn(move || helper_loop(&state))
                    .ok()
                    .map(|handle| handle.thread().clone())
            })
            .collect();
        (!threads.is_empty()).then_some(Self { shared, threads })
    }

    /// Wakes the helpers; they spin for jobs for a few milliseconds.
    pub(crate) fn arm(&self) {
        self.shared.armed.fetch_add(1, Ordering::AcqRel);
        for thread in &self.threads {
            thread.unpark();
        }
    }
}

fn helper_loop(shared: &Shared) {
    let mut seen_arm = 0;
    let mut seen_job = 0;
    loop {
        let armed = shared.armed.load(Ordering::Acquire);
        if armed == seen_arm {
            std::thread::park();
            continue;
        }
        seen_arm = armed;
        let mut start = Instant::now();
        let mut spins = 0_u32;
        loop {
            let serial = shared.serial.load(Ordering::Acquire);
            if serial != seen_job && shared.posted.load(Ordering::Acquire) {
                seen_job = serial;
                shared.active.fetch_add(1, Ordering::SeqCst);
                if shared.posted.load(Ordering::SeqCst)
                    && shared.serial.load(Ordering::SeqCst) == serial
                {
                    let job = *shared.job.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(job) = job {
                        shared.work(job);
                    }
                }
                shared.active.fetch_sub(1, Ordering::SeqCst);
                start = Instant::now();
                continue;
            }
            spins = spins.wrapping_add(1);
            if spins % 256 == 0 {
                let armed = shared.armed.load(Ordering::Acquire);
                if armed != seen_arm {
                    seen_arm = armed;
                    start = Instant::now();
                } else if start.elapsed() > SPIN {
                    break;
                }
            }
            std::hint::spin_loop();
        }
    }
}

/// Withdraws the job and waits until every helper has left it, also when
/// the calling thread unwinds.
struct Withdraw<'a>(&'a Shared);

impl Drop for Withdraw<'_> {
    fn drop(&mut self) {
        self.0.posted.store(false, Ordering::SeqCst);
        while self.0.active.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        *self.0.job.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

impl ChunkRunner for EmitHelper {
    fn run(&self, chunks: usize, task: &(dyn Fn(usize) + Sync), main: &mut dyn FnMut()) {
        let shared = &*self.shared;
        let Ok(_busy) = shared.busy.try_lock() else {
            main();
            (0..chunks).for_each(task);
            return;
        };
        // SAFETY: only the lifetime is erased; `Withdraw` keeps the task
        // in use no longer than this call.
        let task: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(task) };
        let job = Job { task, chunks };
        *shared.job.lock().unwrap_or_else(PoisonError::into_inner) = Some(job);
        shared.next.store(0, Ordering::Relaxed);
        shared.done.store(0, Ordering::Relaxed);
        shared.panicked.store(false, Ordering::Relaxed);
        shared.serial.fetch_add(1, Ordering::SeqCst);
        shared.posted.store(true, Ordering::SeqCst);
        let withdraw = Withdraw(shared);
        main();
        shared.work(job);
        while shared.done.load(Ordering::Acquire) < chunks {
            std::hint::spin_loop();
        }
        drop(withdraw);
        assert!(
            !shared.panicked.load(Ordering::Acquire),
            "a plane slice chunk panicked on a helper thread"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chunk_runs_once() {
        let helper = EmitHelper::get().expect("a helper thread");
        for round in 0..300 {
            if round % 3 == 0 {
                helper.arm();
            }
            let counts: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
            let mut main_ran = false;
            helper.run(
                counts.len(),
                &|index| {
                    counts[index].fetch_add(1, Ordering::Relaxed);
                },
                &mut || main_ran = true,
            );
            assert!(main_ran);
            assert!(
                counts
                    .iter()
                    .all(|count| count.load(Ordering::Relaxed) == 1)
            );
        }
    }
}
