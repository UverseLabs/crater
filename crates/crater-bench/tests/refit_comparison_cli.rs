use std::cell::RefCell;
use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crater::MeshQueryRefitOptions;
use crater_bench::refit_fixtures::{RefitFixture, fixture};
use crater_bench::refit_workload::{HitReader, write_input_header, write_updates};
use serde_json::Value;
use sha2::{Digest, Sha256};

static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

struct TemporaryFiles {
    directory: PathBuf,
    files: RefCell<Vec<PathBuf>>,
}

impl TemporaryFiles {
    fn new() -> Self {
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        loop {
            let serial = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
            let directory = parent.join(format!(
                "boolcompute-refit-cli-{}-{timestamp}-{serial}",
                std::process::id()
            ));
            match fs::create_dir(&directory) {
                Ok(()) => {
                    return Self {
                        directory,
                        files: RefCell::new(Vec::new()),
                    };
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create scoped CLI test directory: {error}"),
            }
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        let mut components = Path::new(name).components();
        assert!(matches!(components.next(), Some(Component::Normal(_))));
        assert!(
            components.next().is_none(),
            "test files must be direct children"
        );
        let path = self.directory.join(name);
        self.files.borrow_mut().push(path.clone());
        path
    }
}

impl Drop for TemporaryFiles {
    fn drop(&mut self) {
        // Never recursively delete a temp root or enumerate unrelated entries.
        // Refuse cleanup if the owned directory was replaced by a symlink.
        let Ok(metadata) = fs::symlink_metadata(&self.directory) else {
            return;
        };
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return;
        }
        for path in self.files.get_mut() {
            if path.parent() == Some(self.directory.as_path()) {
                let _ = fs::remove_file(path);
            }
        }
        let _ = fs::remove_dir(&self.directory);
    }
}

fn write_fixture(path: &Path, fixture: &RefitFixture) -> Vec<u8> {
    let mut input = File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    write_input_header(
        &mut input,
        &fixture.mesh,
        &fixture.rays,
        fixture.frames.len() as u32,
    )
    .unwrap();
    for frame in &fixture.frames {
        write_updates(&mut input, frame).unwrap();
    }
    drop(input);
    fs::read(path).unwrap()
}

fn command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_crater-refit-comparison"));
    // Child-only override: never mutate the test process/global environment.
    command.env("RAYON_NUM_THREADS", "1");
    command
}

fn run(input: &Path, output: &Path, report: &Path, flags: &[&str]) -> Output {
    command()
        .arg("run")
        .arg(input)
        .arg(output)
        .arg(report)
        .args(flags)
        .output()
        .unwrap()
}

fn assert_analytic_output(bytes: &[u8], fixture: &RefitFixture) {
    let mut reader = HitReader::new(Cursor::new(bytes)).unwrap();
    assert_eq!(reader.frames as usize, fixture.frames.len());
    assert_eq!(reader.rays as usize, fixture.rays.len());
    let mut hits = Vec::new();
    for (frame, distances) in fixture.distances.iter().enumerate() {
        assert!(reader.frame(&mut hits).unwrap());
        for (ray_index, (hit, expected)) in hits.iter().zip(distances).enumerate() {
            assert_eq!(
                hit.hit,
                expected.is_some(),
                "frame {frame}, ray {ray_index}"
            );
            if let Some(distance) = expected {
                assert_eq!(
                    hit.distance.to_bits(),
                    distance.to_bits(),
                    "frame {frame}, ray {ray_index}"
                );
                let ray = fixture.rays[ray_index].0;
                let position = (ray.origin() + ray.direction() * *distance).to_array();
                assert_eq!(
                    hit.position.map(f32::to_bits),
                    position.map(f32::to_bits),
                    "frame {frame}, ray {ray_index}"
                );
            }
        }
    }
    assert!(!reader.frame(&mut hits).unwrap());
    reader.finish().unwrap();
}

fn assert_report(
    report: &Value,
    input: &[u8],
    output: &[u8],
    fixture: &RefitFixture,
    strategy: &str,
    explicit: bool,
) {
    assert_eq!(report["schema"], "boolcompute-refit-development-v1");
    assert_eq!(report["feature_id"], "spatial.refittable-mesh-query");
    assert_eq!(report["library"], "boolcompute");
    assert_eq!(report["execution"], "cpu");
    assert_eq!(report["thread_budget"], 1);
    assert_eq!(report["build_strategy"], strategy);
    assert_eq!(report["build_strategy_explicit"], explicit);
    let options = MeshQueryRefitOptions::default();
    assert_eq!(
        report["rebuild_policy"]["dirty_triangle_fraction"],
        serde_json::to_value(options.rebuild_dirty_triangle_fraction).unwrap()
    );
    assert_eq!(
        report["rebuild_policy"]["quality_ratio"],
        serde_json::to_value(options.rebuild_quality_ratio).unwrap()
    );
    assert_eq!(
        report["rebuild_policy"]["minimum_quality_rebuild_triangles"],
        serde_json::to_value(options.minimum_quality_rebuild_triangles).unwrap()
    );
    assert_eq!(
        report["input_sha256"],
        format!("{:x}", Sha256::digest(input))
    );
    assert_eq!(
        report["output_sha256"],
        format!("{:x}", Sha256::digest(output))
    );
    assert_eq!(
        report["vertices"].as_u64().unwrap(),
        fixture.mesh.vertex_count() as u64
    );
    assert_eq!(
        report["triangles"].as_u64().unwrap(),
        fixture.mesh.triangle_count() as u64
    );
    assert_eq!(
        report["ray_count"].as_u64().unwrap(),
        fixture.rays.len() as u64
    );
    assert_eq!(report["result_cache_hits"], 0);
    let frames = report["frames"].as_array().unwrap();
    assert_eq!(frames.len(), fixture.frames.len());
    // Only check sample count, never speed, quantiles, or timing equality.
    assert_eq!(
        report["samples_ms"].as_array().unwrap().len(),
        fixture.frames.len() - 2
    );
    let mut previous_refits = 0;
    let mut previous_rebuilds = 0;
    for frame in frames {
        assert!(matches!(
            frame["kind"].as_str().unwrap(),
            "Refit" | "Rebuild" | "PositionsOnly" | "Unchanged"
        ));
        assert!(frame["dirty_vertices"].as_u64().unwrap() <= fixture.mesh.vertex_count() as u64);
        assert!(frame["dirty_triangles"].as_u64().unwrap() <= fixture.mesh.triangle_count() as u64);
        assert!(!frame["rebuild_deferred"].as_bool().unwrap());
        let refits = frame["cumulative_refits"].as_u64().unwrap();
        let rebuilds = frame["cumulative_rebuilds"].as_u64().unwrap();
        assert!(refits >= previous_refits && rebuilds >= previous_rebuilds);
        previous_refits = refits;
        previous_rebuilds = rebuilds;
    }
}

fn without_timings(mut report: Value) -> Value {
    let object = report.as_object_mut().unwrap();
    for field in [
        "preparation_ms",
        "prepared_first_ms",
        "preparation_plus_first_ms",
        "discarded_warmup_ms",
        "samples_ms",
        "median_ms",
        "p95_ms",
        "p99_ms",
        "mad_ms",
    ] {
        object.remove(field);
    }
    report
}

#[test]
fn strategy_cli_preserves_analytic_streams_and_repeated_lane_diagnostics() {
    let temporary = TemporaryFiles::new();
    for name in ["box", "soup-padded"] {
        let fixture = fixture(name).unwrap();
        let input_path = temporary.path(&format!("{name}.bcr"));
        let input = write_fixture(&input_path, &fixture);
        let mut semantic_reference = None::<Vec<u8>>;
        let lanes: [(&str, bool, &[&str]); 3] = [
            ("trace-optimized", false, &[]),
            (
                "trace-optimized",
                true,
                &["--build-strategy", "trace-optimized"],
            ),
            ("fast-build", true, &["--build-strategy", "fast-build"]),
        ];
        for (lane, (strategy, explicit, flags)) in lanes.into_iter().enumerate() {
            let mut repeated_reference = None::<(Value, Vec<u8>)>;
            for repeat in 0..2 {
                let output_path = temporary.path(&format!("{name}-{lane}-{repeat}.bch"));
                let report_path = temporary.path(&format!("{name}-{lane}-{repeat}.json"));
                let child = run(&input_path, &output_path, &report_path, flags);
                assert!(
                    child.status.success(),
                    "{name}/{strategy}/{repeat}: {}",
                    String::from_utf8_lossy(&child.stderr)
                );
                let report: Value =
                    serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
                let output = fs::read(&output_path).unwrap();
                assert_analytic_output(&output, &fixture);
                assert_report(&report, &input, &output, &fixture, strategy, explicit);
                if name == "box" {
                    assert!(
                        report["frames"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|frame| frame["kind"] == "Rebuild")
                    );
                } else {
                    assert!(
                        report["frames"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|frame| frame["kind"] == "Refit")
                    );
                    assert_eq!(
                        report["frames"].as_array().unwrap().last().unwrap()["kind"],
                        "PositionsOnly"
                    );
                }
                // Across strategies compare only semantic bytes, not counters.
                if let Some(expected) = &semantic_reference {
                    assert_eq!(&output, expected);
                } else {
                    semantic_reference = Some(output.clone());
                }
                let stable = without_timings(report);
                // Within EACH lane compare every frame diagnostic/counter and
                // all non-timing metadata/hashes, not just the final frame.
                if let Some((expected_report, expected_output)) = &repeated_reference {
                    assert_eq!(
                        &stable, expected_report,
                        "{name}/{strategy} repeated metadata"
                    );
                    assert_eq!(
                        &output, expected_output,
                        "{name}/{strategy} repeated output"
                    );
                } else {
                    repeated_reference = Some((stable, output));
                }
                assert_eq!(fs::read(&input_path).unwrap(), input);
            }
        }
    }
}

#[test]
fn invalid_strategy_arguments_fail_before_input_open_or_output_creation() {
    let temporary = TemporaryFiles::new();
    let input_path = temporary.path("valid.bcr");
    let input = write_fixture(&input_path, &fixture("box").unwrap());
    let missing_input = temporary.path("must-not-be-opened.bcr");
    let invalid: &[&[&str]] = &[
        &["--unknown-option"],
        &["--build-strategy"],
        &["--build-strategy", ""],
        &["--build-strategy", "gpu"],
        &["--build-strategy", "TraceOptimized"],
        &["--build-strategy", "--unknown-option"],
        &[
            "--build-strategy",
            "trace-optimized",
            "--build-strategy",
            "fast-build",
        ],
        &[
            "--build-strategy",
            "fast-build",
            "--build-strategy",
            "fast-build",
        ],
        &["--build-strategy", "fast-build", "--unknown-option"],
        &["unexpected-positional"],
    ];
    for (case, flags) in invalid.iter().enumerate() {
        let mut expected_error = None;
        for (attempt, input_path) in [&input_path, &missing_input].into_iter().enumerate() {
            let output_path = temporary.path(&format!("invalid-{case}-{attempt}.bch"));
            let report_path = temporary.path(&format!("invalid-{case}-{attempt}.json"));
            let child = run(input_path, &output_path, &report_path, flags);
            assert!(!child.status.success(), "accepted invalid flags: {flags:?}");
            assert!(!child.stderr.is_empty());
            assert!(!output_path.exists());
            assert!(!report_path.exists());
            // Parser diagnostics must be identical for existing and missing
            // inputs. An early File::open would produce a different I/O error.
            if let Some(expected) = &expected_error {
                assert_eq!(&child.stderr, expected, "{flags:?}");
            } else {
                expected_error = Some(child.stderr);
            }
        }
    }
    assert!(!missing_input.exists());
    assert_eq!(fs::read(&input_path).unwrap(), input);
}

#[test]
fn incomplete_run_positionals_leave_output_and_report_absent() {
    let temporary = TemporaryFiles::new();
    let input_path = temporary.path("input.bcr");
    let input = write_fixture(&input_path, &fixture("box").unwrap());
    let missing_input = temporary.path("missing.bcr");
    for count in 0..3 {
        let output_path = temporary.path(&format!("missing-argument-{count}.bch"));
        let report_path = temporary.path(&format!("missing-argument-{count}.json"));
        let mut expected_error = None;
        for input in [&input_path, &missing_input] {
            let paths = [input, &output_path, &report_path];
            let child = command().arg("run").args(&paths[..count]).output().unwrap();
            assert!(!child.status.success());
            assert!(!child.stderr.is_empty());
            assert!(!output_path.exists());
            assert!(!report_path.exists());
            if let Some(expected) = &expected_error {
                assert_eq!(&child.stderr, expected);
            } else {
                expected_error = Some(child.stderr);
            }
        }
    }
    assert!(!missing_input.exists());
    assert_eq!(fs::read(&input_path).unwrap(), input);
}
