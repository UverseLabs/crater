// Real-GPU check of the radius candidate downloads: rows laid out on the GPU
// in one fill (runs, near and wide rows, long rows) against fills capped to
// force the chunked path. Skipped without an adapter.
use super::*;
use crate::primitives;

#[test]
fn chunked_radius_rows_match_laid_out_rows() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let mesh = primitives::deformed_sphere(1.0, 128, 96).unwrap();
    let points = mesh.vertices().iter().map(|&p| Vec3::from_array(p)).collect();
    let cloud = PointCloud::new(points).unwrap();
    let query = device.prepare_point_cloud_query(&cloud).unwrap();
    // Rows of about 30 entries, then rows of over SORT_CAPACITY entries
    // (radius_list_long).
    for (scale, longest) in [(1.75, 0), (7.0, 256)] {
        let radius = scale * std::f64::consts::TAU / 128.0;
        let mut laid_out = query.prepare_radius_neighbors().unwrap();
        let expected = pollster::block_on(laid_out.candidates_with(radius, false)).unwrap();
        assert!(expected.neighbors.len() > 10_000);
        let rows = expected.offsets.windows(2);
        assert!(rows.map(|row| row[1] - row[0]).max().unwrap() > longest);
        let mut chunked = query.prepare_radius_neighbors().unwrap();
        chunked.capacity = expected.neighbors.len() as u64 / 5;
        let actual = pollster::block_on(chunked.candidates_with(radius, false)).unwrap();
        assert_eq!(actual, expected);
        // Every row sorted, as the CPU rows are.
        for row in expected.offsets.windows(2) {
            assert!(expected.neighbors[row[0]..row[1]].is_sorted());
        }
    }
}
