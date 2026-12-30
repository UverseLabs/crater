//! Whole resident classifications, including fallback and retained ordered streams.
#![cfg(feature = "gpu-core")]

use crater::gpu_asset::GpuMeshDevice;
use crater::pointcloud::PointCloud;
use crater::pointcloud_filters::{PreparedPointCloudFilters, StatisticalOutlierOptions};
use crater::{GpuStatisticalOutliers, Vec3};

fn check_fields(expected: &GpuStatisticalOutliers, actual: &GpuStatisticalOutliers) {
    assert_eq!(actual, expected);
    assert_eq!(actual.global_mean.to_bits(), expected.global_mean.to_bits());
    assert_eq!(actual.threshold.to_bits(), expected.threshold.to_bits());
    assert_eq!(
        actual.population_standard_deviation.to_bits(),
        expected.population_standard_deviation.to_bits()
    );
    assert!(
        actual
            .mean_neighbor_distances
            .iter()
            .zip(&expected.mean_neighbor_distances)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn retained_ordered_statistical_classifications_match_host_and_legacy() {
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        eprintln!("no GPU adapter; skipped");
        return;
    };
    if device.adapter_name() == "Microsoft Basic Render Driver" {
        return;
    }
    eprintln!(
        "statistical classification adapter: {}",
        device.adapter_name()
    );
    let clouds = [
        (Vec::from([Vec3::ZERO, Vec3::X]), true),
        (vec![Vec3::splat(0.5); 257], true),
        (
            (0..513)
                .map(|i| Vec3::new(i as f32, (i % 7) as f32, (i % 53) as f32))
                .collect(),
            false,
        ),
        (
            (0..257)
                .map(|i| Vec3::new(i as f32 * 1e-32, (i % 11) as f32 * 1e-32, 0.0))
                .collect(),
            false,
        ),
    ];
    for (points, expect_fallback) in clouds {
        let cloud = PointCloud::new(points).unwrap();
        let gpu = device.prepare_point_cloud_query(&cloud).unwrap();
        let mut legacy = gpu.prepare_statistical_outliers(&cloud, 8).unwrap();
        let mut classifier = gpu
            .prepare_statistical_outliers(&cloud, 8)
            .unwrap()
            .into_classifier()
            .unwrap();
        let cpu = PreparedPointCloudFilters::new(&cloud);
        let mut retained = Vec::new();
        for multiplier in [1.0, -0.0, 0.125, 2.0, f64::MAX] {
            let old = pollster::block_on(legacy.score_resident().unwrap().download(multiplier));
            let complete = pollster::block_on(classifier.classify_resident(multiplier));
            let reference =
                cpu.classify_statistical_outliers(StatisticalOutlierOptions::new(8, multiplier));
            match (old, complete) {
                (Err(a), Err(b)) => {
                    assert_eq!(a.to_string(), b.to_string());
                    assert!(reference.is_err());
                }
                (Ok(expected), Ok(result)) => {
                    let reference = reference.unwrap();
                    assert_eq!(expected.inlier_indices, reference.inlier_indices);
                    assert_eq!(expected.outlier_indices, reference.outlier_indices);
                    assert_eq!(result.inlier_count(), reference.inlier_indices.len());
                    assert_eq!(result.outlier_count(), reference.outlier_indices.len());
                    if expect_fallback {
                        assert!(result.used_host_fallback());
                    }
                    retained.push((expected, result));
                }
                _ => panic!("legacy and resident classification disagree on success"),
            }
        }
        for invalid in [-1.0, f64::INFINITY, f64::NAN] {
            let old =
                pollster::block_on(legacy.score_resident().unwrap().download(invalid)).unwrap_err();
            let error = pollster::block_on(classifier.classify_resident(invalid))
                .err()
                .expect("invalid multiplier");
            assert_eq!(old.to_string(), error.to_string());
        }
        drop(classifier);
        drop(gpu);
        for (expected, result) in retained.into_iter().rev() {
            check_fields(&expected, &pollster::block_on(result.download()).unwrap());
            check_fields(&expected, &pollster::block_on(result.download()).unwrap());
        }
    }
}
