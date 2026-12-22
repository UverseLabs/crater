// Private same-executable diagnostic, not a native competitor campaign.
#[test]
#[ignore = "root-only serialized Release full-rich PCA A/B screen"]
fn centered_release_full_call_screen() {
    use std::hint::black_box;
    use std::io::Write;
    use std::time::Instant;
    if cfg!(debug_assertions) {
        panic!("Release build required");
    }
    let directory = std::path::PathBuf::from(
        std::env::var_os("PHOTONMESH_CENTERED_SCREEN_DIR")
            .expect("exclusive artifact directory required"),
    );
    assert!(directory.is_dir());
    let fixtures: [(&str, &[u8]); 2] = [
        (
            "cloud-256",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
            )),
        ),
        (
            "cloud-4k",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
            )),
        ),
    ];
    const CALLS: usize = 1 + 20 + 1000;
    for (fixture, bytes) in fixtures {
        assert_eq!(&bytes[..4], b"OBP1");
        let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), 12 + 12 * count);
        let points: Vec<[f32; 3]> = bytes[12..]
            .chunks_exact(12)
            .map(|point| {
                std::array::from_fn(|axis| {
                    f32::from_le_bytes(point[4 * axis..4 * axis + 4].try_into().unwrap())
                })
            })
            .collect();
        for (order, candidates) in [("AB", [false, true]), ("BA", [true, false])] {
            for candidate in candidates {
                let lane = if candidate { "candidate" } else { "historical" };
                let mut timings = Vec::with_capacity(CALLS);
                let mut records = Vec::with_capacity(CALLS);
                for _ in 0..CALLS {
                    let start = Instant::now();
                    let result = if candidate {
                        build(black_box(&points)).unwrap()
                    } else {
                        oriented_bounds(black_box(&points), BoundsMethod::PrincipalAxes).unwrap()
                    };
                    black_box(&result);
                    let elapsed = start.elapsed().as_nanos();
                    // No validation/trace allocation occurs inside the timer.
                    let bits = report_bits(&result, true);
                    if let Some(first) = records.first() {
                        assert_eq!(&bits, first);
                    }
                    timings.push(elapsed);
                    records.push(bits);
                }
                let filename = format!("{fixture}-{order}-{lane}.cpb");
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(directory.join(&filename))
                    .unwrap();
                file.write_all(b"CPB1").unwrap();
                file.write_all(&(CALLS as u64).to_le_bytes()).unwrap();
                file.write_all(&(records[0].len() as u64).to_le_bytes())
                    .unwrap();
                for bits in records {
                    for word in bits {
                        file.write_all(&word.to_le_bytes()).unwrap();
                    }
                }
                let timings = timings
                    .into_iter()
                    .map(|value| value.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!(
                    "PCA_SCREEN {{\"fixture\":\"{fixture}\",\"order\":\"{order}\",\"lane\":\"{lane}\",\"trace\":\"{filename}\",\"nanoseconds\":[{timings}]}}"
                );
            }
        }
    }
}
