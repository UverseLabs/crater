//! Independent uniform Jacobi Laplacian oracle over source vertex indices.
//!
//! No production smoothing, adjacency, cleanup, or coordinate welding is used.

use crater::Mesh;

/// Geometric fidelity budget, not a worst-case floating-point error theorem.
pub const POSITION_DIAGONAL_FACTOR: f64 = 1.0e-6;
pub const POSITION_CONTRACT: &str = "uniform-laplacian-source-order-diagonal-quality-v1";

#[derive(Debug)]
pub struct PositionComparison {
    pub vertices_checked: usize,
    pub coordinates_checked: usize,
    pub source_diagonal: f64,
    pub allowed_coordinate_error: f64,
    pub maximum_coordinate_error: f64,
    pub rms_coordinate_error: f64,
    pub violating_coordinates: usize,
    pub worst_vertex_index: usize,
}

/// Compare against the independent reference. A nonzero violation count is a
/// failed quality gate, even if both libraries return identical positions.
pub fn compare_positions(
    mesh: &Mesh,
    passes: u32,
    output: &[[f32; 3]],
) -> Result<PositionComparison, Box<dyn std::error::Error>> {
    if output.len() != mesh.vertex_count() {
        return Err("smoothing output does not preserve source vertex count".into());
    }
    let reference = reference_positions(mesh, passes)?;
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for point in mesh.vertices() {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(f64::from(point[axis]));
            maximum[axis] = maximum[axis].max(f64::from(point[axis]));
        }
    }
    let diagonal = if mesh.vertex_count() == 0 {
        0.0
    } else {
        (0..3)
            .map(|axis| (maximum[axis] - minimum[axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let allowed = diagonal * POSITION_DIAGONAL_FACTOR;
    let mut result = PositionComparison {
        vertices_checked: output.len(),
        coordinates_checked: output
            .len()
            .checked_mul(3)
            .ok_or("coordinate count overflow")?,
        source_diagonal: diagonal,
        allowed_coordinate_error: allowed,
        maximum_coordinate_error: 0.0,
        rms_coordinate_error: 0.0,
        violating_coordinates: 0,
        worst_vertex_index: 0,
    };
    let mut squared_error = 0.0;
    for (vertex, (point, expected)) in output.iter().zip(reference).enumerate() {
        for axis in 0..3 {
            if !point[axis].is_finite() {
                return Err("non-finite smoothing result".into());
            }
            let error = (f64::from(point[axis]) - expected[axis]).abs();
            if error > result.maximum_coordinate_error {
                result.maximum_coordinate_error = error;
                result.worst_vertex_index = vertex;
            }
            squared_error += error * error;
            result.violating_coordinates += usize::from(error > allowed);
        }
    }
    if result.coordinates_checked != 0 {
        result.rms_coordinate_error = (squared_error / result.coordinates_checked as f64).sqrt();
    }
    Ok(result)
}

/// Compute at most 50 simultaneous smoothing passes with relaxation 0.5.
///
/// Neighbors are unique source indices, accumulated in ascending index order.
/// Every pass reads only the preceding positions; isolated vertices stay fixed.
pub fn reference_positions(
    mesh: &Mesh,
    passes: u32,
) -> Result<Vec<[f64; 3]>, Box<dyn std::error::Error>> {
    if passes > 50 {
        return Err("smoothing oracle supports at most 50 passes".into());
    }

    let mut positions: Vec<[f64; 3]> = mesh
        .vertices()
        .iter()
        .map(|point| point.map(f64::from))
        .collect();
    // A constant field is mathematically fixed. Avoid summation roundoff in the
    // reference itself when the source diagonal (and quality budget) is zero.
    if positions
        .first()
        .is_none_or(|first| positions.iter().all(|point| point == first))
    {
        return Ok(positions);
    }
    let mut neighbors = vec![Vec::new(); positions.len()];
    for &[a, b, c] in mesh.triangles() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            let (a, b) = (a as usize, b as usize);
            if a >= positions.len() || b >= positions.len() {
                return Err("smoothing source triangle index outside vertex range".into());
            }
            if a != b {
                neighbors[a].push(b);
                neighbors[b].push(a);
            }
        }
    }
    for row in &mut neighbors {
        row.sort_unstable();
        row.dedup();
    }

    for _ in 0..passes {
        let mut next = positions.clone();
        for (index, row) in neighbors.iter().enumerate() {
            if row.is_empty() {
                continue;
            }
            let mut sum = [0.0_f64; 3];
            for &neighbor in row {
                for (axis, total) in sum.iter_mut().enumerate() {
                    *total += positions[neighbor][axis];
                }
            }
            for axis in 0..3 {
                let average = sum[axis] / row.len() as f64;
                next[index][axis] =
                    positions[index][axis] + 0.5 * (average - positions[index][axis]);
            }
        }
        positions = next;
    }
    if positions.iter().flatten().any(|value| !value.is_finite()) {
        return Err("smoothing oracle produced non-finite positions".into());
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_contract_matches_quality_gate_constants() {
        let contract: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../benchmarks/smoothing-workload-contract.json"
        ))
        .unwrap();
        assert_eq!(contract["contract"], POSITION_CONTRACT);
        assert_eq!(
            contract["validation"]["absolute_diagonal_factor"]
                .as_f64()
                .unwrap(),
            POSITION_DIAGONAL_FACTOR
        );
        assert_eq!(contract["validation"]["absolute_unit_floor"], 0);
        assert_eq!(contract["validation"]["translation_allowance"], 0);
        assert_eq!(contract["validation"]["pass_count_multiplier"], false);
        assert_eq!(
            contract["benchmark_pass_counts"],
            serde_json::json!([1, 3, 10, 50])
        );
        assert_eq!(contract["relaxation"], 0.5);
        assert_eq!(contract["oracle_pass_limit"], 50);
        assert_eq!(contract["output"]["bcv1_kind"], 13);
    }

    #[test]
    fn comparison_rejects_wrong_geometry_even_when_count_is_correct() {
        let mesh = triangle();
        let mut output = vec![[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]];
        let valid = compare_positions(&mesh, 1, &output).unwrap();
        assert_eq!(valid.violating_coordinates, 0);
        assert_eq!(valid.vertices_checked, 3);
        assert_eq!(valid.coordinates_checked, 9);
        output[0][2] = 0.01;
        let invalid = compare_positions(&mesh, 1, &output).unwrap();
        assert_eq!(invalid.violating_coordinates, 1);
        assert!(invalid.maximum_coordinate_error > invalid.allowed_coordinate_error);
        assert!(invalid.rms_coordinate_error <= invalid.maximum_coordinate_error);
        assert!(compare_positions(&mesh, 1, &output[..2]).is_err());
        output[0][2] = f32::NAN;
        assert!(compare_positions(&mesh, 1, &output).is_err());
    }

    #[test]
    fn comparison_budget_scales_without_an_absolute_unit_floor() {
        for scale in [1.0_f32, 2.0_f32.powi(-60), 2.0_f32.powi(60)] {
            let mesh = Mesh::new(vec![[0.0; 3], [scale, 0.0, 0.0]], vec![[0, 1, 1]]).unwrap();
            let mut output = mesh.vertices().to_vec();
            output[0][1] = scale * 0.5e-6;
            assert_eq!(
                compare_positions(&mesh, 0, &output)
                    .unwrap()
                    .violating_coordinates,
                0
            );
            output[0][1] = scale * 2.0e-6;
            assert_eq!(
                compare_positions(&mesh, 0, &output)
                    .unwrap()
                    .violating_coordinates,
                1
            );
        }
    }

    #[test]
    fn translation_does_not_relax_quality_budget() {
        for origin in [0.0_f32, 1.0e8] {
            let mesh = Mesh::new(
                vec![[origin, 0.0, 0.0], [origin + 32.0, 0.0, 0.0]],
                vec![[0, 1, 1]],
            )
            .unwrap();
            let mut output = mesh.vertices().to_vec();
            output[0][1] = 0.01;
            let result = compare_positions(&mesh, 0, &output).unwrap();
            assert_eq!(result.source_diagonal, 32.0);
            assert_eq!(result.violating_coordinates, 1);
        }
    }

    #[test]
    fn constant_fields_require_exact_coordinates_at_zero_diagonal() {
        let point = [f32::MAX, 1.0e-30, -0.0];
        let mesh = Mesh::new(vec![point; 3], vec![[0, 1, 2]]).unwrap();
        let valid = compare_positions(&mesh, 50, mesh.vertices()).unwrap();
        assert_eq!(valid.allowed_coordinate_error, 0.0);
        assert_eq!(valid.maximum_coordinate_error, 0.0);
        let mut changed = mesh.vertices().to_vec();
        changed[0][1] = 0.0;
        assert_eq!(
            compare_positions(&mesh, 50, &changed)
                .unwrap()
                .violating_coordinates,
            1
        );
    }

    fn triangle() -> Mesh {
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap()
    }

    #[test]
    fn triangle_zero_passes_preserves_source_positions() {
        assert_eq!(
            reference_positions(&triangle(), 0).unwrap(),
            vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]
        );
    }

    #[test]
    fn triangle_one_pass_uses_simultaneous_updates() {
        assert_eq!(
            reference_positions(&triangle(), 1).unwrap(),
            vec![[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]]
        );
    }

    #[test]
    fn triangle_three_passes_matches_exact_coordinates() {
        assert_eq!(
            reference_positions(&triangle(), 3).unwrap(),
            vec![
                [1.3125, 1.3125, 0.0],
                [1.375, 1.3125, 0.0],
                [1.3125, 1.375, 0.0],
            ]
        );
    }

    #[test]
    fn isolated_vertices_stay_fixed() {
        let mut vertices = triangle().vertices().to_vec();
        vertices.push([7.0, -3.0, 11.0]);
        let mesh = Mesh::new(vertices, vec![[0, 1, 2]]).unwrap();
        for passes in [0, 1, 3, 50] {
            assert_eq!(
                reference_positions(&mesh, passes).unwrap()[3],
                [7.0, -3.0, 11.0]
            );
        }
    }

    #[test]
    fn repeated_indices_exclude_self_and_duplicate_neighbors() {
        let mesh = Mesh::new(
            vec![[0.0; 3], [4.0, 0.0, 0.0], [0.0, 8.0, 0.0]],
            vec![[0, 0, 1], [0, 1, 1], [0, 0, 2], [2, 2, 2]],
        )
        .unwrap();
        assert_eq!(
            reference_positions(&mesh, 1).unwrap(),
            vec![[1.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0]]
        );
    }

    #[test]
    fn coincident_source_vertices_are_not_welded() {
        let mesh = Mesh::new(
            vec![[0.0; 3], [4.0, 0.0, 0.0], [0.0; 3], [0.0, 8.0, 0.0]],
            vec![[0, 0, 1], [2, 2, 3]],
        )
        .unwrap();
        assert_eq!(
            reference_positions(&mesh, 1).unwrap(),
            vec![
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 4.0, 0.0],
            ]
        );
    }

    #[test]
    fn collinear_face_retains_source_edges() {
        let mesh = Mesh::new(
            vec![[0.0; 3], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(
            reference_positions(&mesh, 1).unwrap(),
            vec![[1.5, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
        );
    }

    #[test]
    fn pass_limit_rejects_more_than_fifty() {
        assert!(reference_positions(&triangle(), 50).is_ok());
        assert!(reference_positions(&triangle(), 51).is_err());
        assert!(reference_positions(&triangle(), u32::MAX).is_err());
    }

    #[test]
    fn face_order_winding_and_duplicates_do_not_change_results() {
        // Cancellation-sensitive coordinates also exercise sorted summation.
        let vertices = vec![
            [0.0; 3],
            [1.0e20, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0e20, 0.0, 0.0],
        ];
        let original = Mesh::new(vertices.clone(), vec![[0, 1, 2], [0, 2, 3]]).unwrap();
        let reordered = Mesh::new(vertices, vec![[3, 2, 0], [2, 1, 0], [0, 1, 2]]).unwrap();
        for passes in [0, 1, 3, 50] {
            assert_eq!(
                reference_positions(&original, passes).unwrap(),
                reference_positions(&reordered, passes).unwrap()
            );
        }
    }
}
