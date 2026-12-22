use super::{AnyResult, Report, lane_validation};
use serde_json::Value;

// JSON integers are values, not a lexical spelling: 11 and 11.0 must agree
// with JavaScript's manifest reader. Stay within its exact integer range.
fn integer(value: &Value) -> Option<u64> {
    let number = value.as_f64()?;
    (number.is_finite()
        && (0.0..=9_007_199_254_740_991.0).contains(&number)
        && number.fract() == 0.0)
        .then_some(number as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SamplingProtocol {
    pub measured: usize,
    pub warmup: Option<usize>,
}

impl SamplingProtocol {
    pub fn from_manifest(manifest: &Value) -> AnyResult<Self> {
        let timing = &manifest["timing_protocol"];
        if integer(&timing["one_shot_samples"]) != Some(1) {
            return Err("sampling protocol requires exactly one one-shot".into());
        }
        match manifest["schema"].as_str() {
            Some("boolcompute-feature-workload-manifest-1") => {
                if integer(&timing["warm_samples"]) != Some(11) {
                    return Err("sampling protocol version 1 requires eleven warm samples".into());
                }
                Ok(Self {
                    measured: 11,
                    warmup: None,
                })
            }
            Some("boolcompute-feature-workload-manifest-2") => {
                let count = |field: &str, minimum: u64| -> AnyResult<usize> {
                    let value =
                        integer(&timing[field]).ok_or("sampling count must be an integer")?;
                    if !(minimum..=1_000_000).contains(&value) {
                        return Err(
                            format!("sampling {field} is outside {minimum}..1000000").into()
                        );
                    }
                    Ok(usize::try_from(value)?)
                };
                let measured = count("warm_samples", 11)?;
                let minimum = count("warmup_minimum", 1)?;
                let warmup = count("warmup_samples", minimum as u64)?;
                if timing["quantile_algorithm"].as_str() != Some("nearest-rank-v1") {
                    return Err("sampling quantile algorithm must be nearest-rank-v1".into());
                }
                if timing["serialized"].as_bool() != Some(true)
                    || integer(&timing["benchmark_processes"]) != Some(1)
                    || integer(&timing["benchmark_agents"]) != Some(1)
                {
                    return Err("sampling execution must be serialized".into());
                }
                if timing["outlier_removal"].as_str() != Some("none") {
                    return Err("sampling outlier removal is forbidden".into());
                }
                Ok(Self {
                    measured,
                    warmup: Some(warmup),
                })
            }
            _ => Err("unsupported sampling manifest schema".into()),
        }
    }

    pub fn retained_samples(self) -> usize {
        self.measured + 1
    }

    pub fn validate_report(self, report: &Report) -> AnyResult<()> {
        let Some(warmup) = self.warmup else {
            return Ok(());
        };
        let raw = &report.document;
        let (measured, discarded, warm, one_shot) = match raw["schema"].as_str() {
            Some("boolcompute-feature-lane-1") => (
                &raw["execution"]["measured_samples"],
                &raw["execution"]["warmup"],
                &raw["warm_operation_ms"],
                &raw["one_shot_ms"],
            ),
            Some("boolcompute-competitor-adapter-row-1") => (
                &raw["timing"]["warm_sample_count"],
                &raw["timing"]["untimed_warmup_count"],
                &raw["timing"]["warm_samples_ms"],
                &raw["timing"]["one_shot_ms"],
            ),
            Some("boolcompute-feature-result-fragment-1") => (
                &raw["execution"]["measured_samples"],
                &raw["execution"]["warmup"],
                &raw["matrix_lane"]["observations"]["warm_operation_ms"],
                &raw["matrix_lane"]["observations"]["one_shot_ms"][0],
            ),
            _ => return Err("unsupported sampling report schema".into()),
        };
        if integer(measured) != Some(self.measured as u64)
            || integer(discarded) != Some(warmup as u64)
        {
            return Err("sampling report counts differ from manifest".into());
        }
        let values = warm
            .as_array()
            .ok_or("sampling report lacks timing array")?;
        if values.len() != self.measured {
            return Err("sampling report timing count differs from manifest".into());
        }
        for value in std::iter::once(one_shot).chain(values) {
            if !value
                .as_f64()
                .is_some_and(|value| value.is_finite() && value > 0.0)
            {
                return Err("sampling timing must be positive and finite".into());
            }
        }
        if raw.get("matrix_lane").is_some() {
            let observations = &raw["matrix_lane"]["observations"];
            let one = observations["one_shot_ms"].as_array();
            if observations["warm_operation_ms"] != *warm
                || !one.is_some_and(|one| one.len() == 1 && one[0] == *one_shot)
            {
                return Err("sampling producer and matrix timings disagree".into());
            }
        }
        let minimum_checked = (self.retained_samples() + warmup) as u64;
        if integer(&lane_validation(report)?["samples_checked"])
            .is_none_or(|checked| checked < minimum_checked)
        {
            return Err("sampling validation does not cover timed and warmup outputs".into());
        }
        Ok(())
    }
}
