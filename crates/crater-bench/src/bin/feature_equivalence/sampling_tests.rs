//! Synthetic protocol tests only; these values are not performance evidence.
use super::*;

fn manifest_fixture(version: usize, measured: usize, warmup: usize) -> Value {
    let mut document = json!({
        "schema": format!("boolcompute-feature-workload-manifest-{version}"),
        "timing_protocol": {
            "warm_samples": measured, "one_shot_samples": 1,
            "warmup_minimum": 1, "serialized": true,
            "benchmark_processes": 1, "benchmark_agents": 1,
            "outlier_removal": "none"
        }
    });
    if version == 2 {
        document["timing_protocol"]["warmup_samples"] = json!(warmup);
        document["timing_protocol"]["quantile_algorithm"] = json!("nearest-rank-v1");
    }
    document
}

fn protocol(measured: usize, warmup: usize) -> SamplingProtocol {
    SamplingProtocol::from_manifest(&manifest_fixture(2, measured, warmup)).unwrap()
}

fn report_fixture(role: &str, measured: usize, warmup: usize) -> Report {
    let times: Vec<_> = (0..measured)
        .map(|index| 1.0 + index as f64 / 64.0)
        .collect();
    let execution = json!({
        "serialized": true, "benchmark_processes": 1, "benchmark_agents": 1,
        "outlier_removal": "none", "measured_samples": measured, "warmup": warmup
    });
    let validation = json!({"passed": true, "samples_checked": measured + warmup + 1});
    let document = if role.starts_with("boolcompute-") {
        json!({
            "schema": "boolcompute-feature-lane-1", "lane": role,
            "execution": execution, "one_shot_ms": 0.75,
            "warm_operation_ms": times, "validation": validation
        })
    } else {
        json!({
            "schema": "boolcompute-competitor-adapter-row-1", "execution": execution,
            "timing": {"warm_sample_count": measured, "untimed_warmup_count": warmup,
                "warm_samples_ms": times, "one_shot_ms": 0.75},
            "matrix_lane": {"role": role, "validation": validation,
                "observations": {"warm_operation_ms": times, "one_shot_ms": [0.75]}}
        })
    };
    Report {
        document,
        identity: json!({}),
        role: role.into(),
    }
}

fn validation_mut(report: &mut Report) -> &mut Value {
    if report.document.get("matrix_lane").is_some() {
        &mut report.document["matrix_lane"]["validation"]
    } else {
        &mut report.document["validation"]
    }
}

#[test]
fn legacy_manifest_keeps_eleven_samples_without_requiring_strict_warmup_metadata() {
    let document = manifest_fixture(1, 11, 0);
    let legacy = SamplingProtocol::from_manifest(&document).unwrap();
    assert_eq!(legacy.measured, 11);
    assert_eq!(legacy.warmup, None);
    assert_eq!(legacy.retained_samples(), 12);
    // The legacy certificate path intentionally did not bind report timing;
    // dynamic numeric retention still enforces exactly twelve values below.
    legacy
        .validate_report(&Report {
            document: json!({}),
            identity: json!({}),
            role: "boolcompute-cpu".into(),
        })
        .unwrap();
    for role in [
        "boolcompute-cpu",
        "boolcompute-gpu",
        "trueform",
        "meshlib",
        "manifold",
    ] {
        let mut report = report_fixture(role, 11, 0);
        if role.starts_with("boolcompute-") {
            report.document["execution"]
                .as_object_mut()
                .unwrap()
                .remove("warmup");
        } else {
            report.document["timing"]
                .as_object_mut()
                .unwrap()
                .remove("untimed_warmup_count");
        }
        legacy.validate_report(&report).unwrap();
    }
    for invalid in [
        json!(0),
        json!(10),
        json!(12),
        json!(10000),
        json!(11.5),
        json!("11"),
        Value::Null,
    ] {
        let mut changed = document.clone();
        changed["timing_protocol"]["warm_samples"] = invalid;
        assert!(SamplingProtocol::from_manifest(&changed).is_err());
    }
    for invalid in [json!(0), json!(2), json!(1.5), json!("1"), Value::Null] {
        let mut changed = document.clone();
        changed["timing_protocol"]["one_shot_samples"] = invalid;
        assert!(SamplingProtocol::from_manifest(&changed).is_err());
    }
}

#[test]
fn v2_manifest_accepts_count_boundaries_without_allocating_observations() {
    let mut decimal_spelling = manifest_fixture(2, 11, 2);
    decimal_spelling["timing_protocol"]["warm_samples"] = json!(11.0);
    decimal_spelling["timing_protocol"]["warmup_samples"] = json!(2.0);
    assert_eq!(
        SamplingProtocol::from_manifest(&decimal_spelling).unwrap(),
        protocol(11, 2)
    );
    for measured in [11, 12, 10000, 1_000_000] {
        for warmup in [1, 2, 1_000_000] {
            let parsed = protocol(measured, warmup);
            assert_eq!(parsed.measured, measured);
            assert_eq!(parsed.warmup, Some(warmup));
            assert_eq!(parsed.retained_samples(), measured + 1);
        }
    }
    let mut minimum_matches = manifest_fixture(2, 10000, 7);
    minimum_matches["timing_protocol"]["warmup_minimum"] = json!(7);
    SamplingProtocol::from_manifest(&minimum_matches).unwrap();
    minimum_matches["timing_protocol"]["warmup_minimum"] = json!(8);
    assert!(SamplingProtocol::from_manifest(&minimum_matches).is_err());
}

#[test]
fn v2_manifest_rejects_fractional_missing_or_out_of_range_protocol_fields() {
    let base = manifest_fixture(2, 11, 2);
    for (field, invalids) in [
        (
            "warm_samples",
            vec![
                json!(0),
                json!(10),
                json!(1_000_001),
                json!(-11),
                json!(11.5),
                json!("11"),
                Value::Null,
            ],
        ),
        (
            "warmup_samples",
            vec![
                json!(0),
                json!(-1),
                json!(1_000_001),
                json!(1.5),
                json!("2"),
                Value::Null,
            ],
        ),
        (
            "warmup_minimum",
            vec![
                json!(0),
                json!(-1),
                json!(3),
                json!(1_000_001),
                json!(1.5),
                json!("1"),
                Value::Null,
            ],
        ),
        (
            "one_shot_samples",
            vec![json!(0), json!(2), json!(1.5), json!("1"), Value::Null],
        ),
        (
            "serialized",
            vec![json!(false), json!(1), json!("true"), Value::Null],
        ),
        (
            "benchmark_processes",
            vec![json!(0), json!(2), json!(1.5), json!("1"), Value::Null],
        ),
        (
            "benchmark_agents",
            vec![json!(0), json!(2), json!(1.5), json!("1"), Value::Null],
        ),
        (
            "outlier_removal",
            vec![json!("trim"), json!(false), Value::Null],
        ),
        (
            "quantile_algorithm",
            vec![
                json!("linear-interpolation"),
                json!("nearest-rank"),
                Value::Null,
            ],
        ),
    ] {
        for invalid in invalids {
            let mut changed = base.clone();
            changed["timing_protocol"][field] = invalid.clone();
            assert!(
                SamplingProtocol::from_manifest(&changed).is_err(),
                "{field}: {invalid}"
            );
        }
        let mut missing = base.clone();
        missing["timing_protocol"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(
            SamplingProtocol::from_manifest(&missing).is_err(),
            "missing {field}"
        );
    }
    for invalid in [
        Value::Null,
        json!([]),
        json!({}),
        json!({"schema": "unknown"}),
        json!({"schema": "boolcompute-feature-workload-manifest-2", "timing_protocol": []}),
    ] {
        assert!(SamplingProtocol::from_manifest(&invalid).is_err());
    }
}

#[test]
fn v2_report_counts_cover_all_roles_and_allow_additional_validation_checks() {
    for measured in [11, 10000] {
        for role in [
            "boolcompute-cpu",
            "boolcompute-gpu",
            "trueform",
            "meshlib",
            "manifold",
        ] {
            let mut report = report_fixture(role, measured, 2);
            protocol(measured, 2).validate_report(&report).unwrap();
            validation_mut(&mut report)["samples_checked"] = json!(measured + 13);
            protocol(measured, 2).validate_report(&report).unwrap();
            validation_mut(&mut report)["samples_checked"] = json!(measured + 2);
            assert!(
                protocol(measured, 2).validate_report(&report).is_err(),
                "{role}"
            );
        }
    }
}

#[test]
fn v2_report_rejects_declared_counts_missing_metadata_and_late_truncation() {
    for role in ["boolcompute-cpu", "trueform", "meshlib", "manifold"] {
        let base = report_fixture(role, 11, 2);
        let counts = if role == "boolcompute-cpu" {
            ["/execution/measured_samples", "/execution/warmup"]
        } else {
            ["/timing/warm_sample_count", "/timing/untimed_warmup_count"]
        };
        for path in counts {
            for invalid in [json!(0), json!(10000), json!(1.5), json!("11"), Value::Null] {
                let mut changed = Report {
                    document: base.document.clone(),
                    identity: json!({}),
                    role: role.into(),
                };
                *changed.document.pointer_mut(path).unwrap() = invalid;
                assert!(
                    protocol(11, 2).validate_report(&changed).is_err(),
                    "{role} {path}"
                );
            }
        }
        for invalid in [json!("14"), json!(14.5), Value::Null] {
            let mut changed = report_fixture(role, 11, 2);
            validation_mut(&mut changed)["samples_checked"] = invalid;
            assert!(protocol(11, 2).validate_report(&changed).is_err());
        }
        let mut truncated = report_fixture(role, 10000, 2);
        let path = if role == "boolcompute-cpu" {
            "/warm_operation_ms"
        } else {
            "/timing/warm_samples_ms"
        };
        truncated
            .document
            .pointer_mut(path)
            .unwrap()
            .as_array_mut()
            .unwrap()
            .pop();
        if role != "boolcompute-cpu" {
            truncated.document["matrix_lane"]["observations"]["warm_operation_ms"]
                .as_array_mut()
                .unwrap()
                .pop();
        }
        assert!(protocol(10000, 2).validate_report(&truncated).is_err());
    }
}

#[test]
fn v2_report_checks_every_timing_and_competitor_observation_binding() {
    for role in ["boolcompute-cpu", "trueform", "meshlib", "manifold"] {
        let (warm_path, first_path) = if role == "boolcompute-cpu" {
            ("/warm_operation_ms", "/one_shot_ms")
        } else {
            ("/timing/warm_samples_ms", "/timing/one_shot_ms")
        };
        for invalid in [
            json!(0.0),
            json!(-0.0),
            json!(-1.0),
            json!("NaN"),
            json!("Infinity"),
            Value::Null,
        ] {
            let mut report = report_fixture(role, 11, 2);
            *report.document.pointer_mut(first_path).unwrap() = invalid.clone();
            if role != "boolcompute-cpu" {
                report.document["matrix_lane"]["observations"]["one_shot_ms"][0] = invalid.clone();
            }
            assert!(
                protocol(11, 2).validate_report(&report).is_err(),
                "{role} one-shot {invalid}"
            );
            let mut report = report_fixture(role, 10000, 2);
            report.document.pointer_mut(warm_path).unwrap()[9999] = invalid.clone();
            if role != "boolcompute-cpu" {
                report.document["matrix_lane"]["observations"]["warm_operation_ms"][9999] = invalid;
            }
            assert!(
                protocol(10000, 2).validate_report(&report).is_err(),
                "{role} last warm value"
            );
        }
        if role != "boolcompute-cpu" {
            for path in [
                "/matrix_lane/observations/warm_operation_ms",
                "/matrix_lane/observations/one_shot_ms",
            ] {
                for invalid in [json!([]), json!([0.5]), json!([0.75, 0.75]), Value::Null] {
                    let mut report = report_fixture(role, 11, 2);
                    *report.document.pointer_mut(path).unwrap() = invalid;
                    assert!(
                        protocol(11, 2).validate_report(&report).is_err(),
                        "{role} {path}"
                    );
                }
            }
            let mut reordered = report_fixture(role, 11, 2);
            reordered.document["matrix_lane"]["observations"]["warm_operation_ms"]
                .as_array_mut()
                .unwrap()
                .swap(0, 10);
            assert!(
                protocol(11, 2).validate_report(&reordered).is_err(),
                "observation order must bind"
            );
        }
    }
}

#[test]
fn v2_report_requires_a_supported_schema_even_when_counts_otherwise_match() {
    for role in ["boolcompute-cpu", "trueform"] {
        for invalid in [json!("unknown-schema"), json!(1), Value::Null] {
            let mut report = report_fixture(role, 11, 2);
            report.document["schema"] = invalid;
            assert!(protocol(11, 2).validate_report(&report).is_err());
        }
    }
}

fn numeric_fixture(role: &str, count: usize, arity: usize) -> (Report, Vec<f64>) {
    let mut report = report_fixture(role, 11, 2);
    // Distinct sample/component values independently expose truncation,
    // transposition, warmup inclusion and accidental constant-output fixtures.
    let expected: Vec<_> = (0..count)
        .flat_map(|sample| {
            (0..arity).map(move |component| sample as f64 * 3.0 - component as f64 * 0.25)
        })
        .collect();
    let values = if arity == 1 {
        json!(expected)
    } else {
        json!(
            expected
                .chunks_exact(arity)
                .map(|sample| sample.to_vec())
                .collect::<Vec<_>>()
        )
    };
    validation_mut(&mut report)["numeric_output_samples"] = values;
    (report, expected)
}

#[test]
fn numeric_sample_count_and_arity_are_dynamic_without_losing_order_or_f64_bits() {
    for role in ["boolcompute-cpu", "trueform", "meshlib", "manifold"] {
        for measured in [11, 10000] {
            for arity in [1, 2, 3] {
                let (report, expected) = numeric_fixture(role, measured + 1, arity);
                let actual = report_numeric_samples(&report, arity, measured + 1).unwrap();
                assert_eq!(
                    actual.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                    expected.into_iter().map(f64::to_bits).collect::<Vec<_>>()
                );
                assert!(report_numeric_samples(&report, arity, measured).is_err());
                assert!(report_numeric_samples(&report, arity, measured + 2).is_err());
            }
        }
    }
    let (mut report, _) = numeric_fixture("boolcompute-cpu", 12, 1);
    validation_mut(&mut report)["numeric_output_samples"][0] = json!(-0.0);
    validation_mut(&mut report)["numeric_output_samples"][11] = json!(f64::MAX);
    let values = report_numeric_samples(&report, 1, 12).unwrap();
    assert_eq!(values[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(values[11].to_bits(), f64::MAX.to_bits());
}

#[test]
fn numeric_samples_reject_late_corruption_wrong_arity_and_missing_arrays() {
    for role in ["boolcompute-cpu", "trueform", "meshlib", "manifold"] {
        for arity in [1, 2] {
            for invalid in [
                Value::Null,
                json!("NaN"),
                json!("Infinity"),
                json!({}),
                json!([1.0]),
            ] {
                let (mut report, _) = numeric_fixture(role, 10001, arity);
                if arity == 1 {
                    validation_mut(&mut report)["numeric_output_samples"][10000] = invalid;
                } else {
                    validation_mut(&mut report)["numeric_output_samples"][10000][1] = invalid;
                }
                assert!(report_numeric_samples(&report, arity, 10001).is_err());
            }
        }
        for invalid in [json!([]), json!([1.0]), json!([1.0, 2.0, 3.0]), json!(3.0)] {
            let (mut report, _) = numeric_fixture(role, 10001, 2);
            validation_mut(&mut report)["numeric_output_samples"][10000] = invalid;
            assert!(report_numeric_samples(&report, 2, 10001).is_err());
        }
        let (mut report, _) = numeric_fixture(role, 12, 1);
        validation_mut(&mut report)
            .as_object_mut()
            .unwrap()
            .remove("numeric_output_samples");
        assert!(report_numeric_samples(&report, 1, 12).is_err());
    }
    // serde_json cannot represent IEEE NaN/infinity numbers: null/string tests
    // above exercise their encodings without pretending those are finite data.
}
