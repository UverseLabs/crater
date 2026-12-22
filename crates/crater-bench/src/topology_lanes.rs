//! Three-lane timing for GPU development screens (not certified evidence).
//!
//! - `gpu-only`: the result stays resident; the clock stops at the fence.
//! - `gpu-cpu`: every call computes on the GPU and emits its full result
//!   into host memory inside the clock, back to back. [`run_stream`] is the
//!   pipelined form (call N+1's compute overlaps call N's readback) and
//!   reports the sustained per-call time.
//! - `cpu-only`: the CPU fallback alone, result in host memory.
//!
//! Every lane warms up for at least [`WARMUPS`] calls and [`WARMUP_TIME`]
//! and remembers its first (one-hit) call.
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const WARMUPS: usize = 20;
pub const WARMUP_TIME: Duration = Duration::from_millis(500);

/// Median, p95, p99 and mean of millisecond samples.
pub fn distribution(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |q: f64| ordered[((ordered.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    let mean = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "p99_ms": quantile(0.99),
        "mean_ms": mean, "samples_ms": samples})
}

fn warm_limits() -> (usize, Duration) {
    // Giant lanes may shorten the time-based warmup to fit the process budget.
    let time = std::env::var("LANES_WARMUP_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .map(Duration::from_millis)
        .unwrap_or(WARMUP_TIME);
    let count = std::env::var("LANES_WARMUPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(WARMUPS);
    (count, time)
}

/// Times `call` (which returns its own clocked milliseconds, so it can stop
/// the clock before verification). `call(true)` is the lane's last call.
pub fn run_lane(
    lane: &str,
    samples: usize,
    mut call: impl FnMut(bool) -> Result<f64>,
) -> Result<Value> {
    let (warmups_min, warm_time) = warm_limits();
    let warm_start = Instant::now();
    let mut warmups = 0usize;
    let mut first = None;
    let mut times = Vec::with_capacity(samples);
    let mut wall = Duration::ZERO;
    loop {
        let warming = warmups < warmups_min || warm_start.elapsed() < warm_time;
        let last = !warming && times.len() + 1 == samples;
        let started = Instant::now();
        let elapsed = call(last)?;
        if !warming {
            wall += started.elapsed();
        }
        first.get_or_insert(elapsed);
        if warming {
            warmups += 1;
        } else {
            times.push(elapsed);
        }
        if last {
            break;
        }
    }
    Ok(json!({"lane": lane, "first_ms": first, "warmups": warmups,
        "distribution": distribution(&times)}))
}

/// One step of a pipelined stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamStep {
    /// Submit the next frame (compute plus copy into a host slot).
    Submit,
    /// Receive the oldest frame into host memory; `last` marks the final
    /// frame of the lane: keep its output for [`StreamStep::Verify`].
    Receive { last: bool },
    /// Check the kept final frame. Runs after the clock stops.
    Verify,
}

/// Back-to-back frames with `depth` frames in flight. Reports the frame
/// intervals (time between consecutive host results) and the sustained
/// per-call time: the stream's wall time, priming and drain included,
/// divided by its frame count.
pub fn run_stream(
    lane: &str,
    samples: usize,
    depth: usize,
    mut step: impl FnMut(StreamStep) -> Result<()>,
) -> Result<Value> {
    let depth = depth.max(1);
    let (warmups_min, warm_time) = warm_limits();
    let mut stream = |frames: usize, verify: bool| -> Result<(Vec<f64>, f64)> {
        let start = Instant::now();
        let mut submitted = 0;
        let mut intervals = Vec::with_capacity(frames);
        let mut previous = start;
        for frame in 0..frames {
            while submitted < frames && submitted < frame + depth {
                step(StreamStep::Submit)?;
                submitted += 1;
            }
            step(StreamStep::Receive {
                last: verify && frame + 1 == frames,
            })?;
            let now = Instant::now();
            intervals.push((now - previous).as_secs_f64() * 1000.0);
            previous = now;
        }
        Ok((intervals, (previous - start).as_secs_f64() * 1000.0))
    };
    let warm_start = Instant::now();
    let mut warm_frames = 0usize;
    let mut first = None;
    while warm_frames < warmups_min || warm_start.elapsed() < warm_time {
        let (intervals, _) = stream(warmups_min.max(depth), false)?;
        first.get_or_insert(intervals[0]);
        warm_frames += intervals.len();
    }
    let (intervals, wall) = stream(samples, true)?;
    step(StreamStep::Verify)?;
    Ok(json!({"lane": lane, "depth": depth, "first_ms": first, "warmup_frames": warm_frames,
        "sustained_ms": wall / samples as f64, "distribution": distribution(&intervals)}))
}

/// Builds the standard deformed-sphere fixture of a screen scale.
pub fn sphere_segments(scale: &str) -> Result<(u32, u32)> {
    Ok(match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        // `SEGMENTSxRINGS`, e.g. `64x32`: an intermediate sphere for
        // crossover screens.
        other => match other.split_once('x').map(|(s, r)| (s.parse(), r.parse())) {
            Some((Ok(segments), Ok(rings))) => (segments, rings),
            _ => return Err("scale must be small|medium|huge|giant|SEGMENTSxRINGS".into()),
        },
    })
}

/// The lane list of a screen: `LANES` (comma separated) or `default`.
pub fn lanes(default: &[&'static str]) -> Vec<String> {
    match std::env::var("LANES") {
        Ok(list) if !list.is_empty() => list.split(',').map(str::to_owned).collect(),
        _ => default.iter().map(|lane| lane.to_string()).collect(),
    }
}
