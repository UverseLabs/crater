//! Independent current ORIGINAL source freeze at 8b2c77ec; no candidate calls.
//! Copied mechanically from oriented_bounds.rs, reference types only from parent.
use super::*;
const EXPANSION_SPLITTER: f64 = 134_217_729.0;
#[path = "oriented_bounds_msd_reference_radix.rs"]
mod radix;

fn validate_points(points: &[[f32; 3]]) -> OrientedBoundsResult<()> {
    if points.len() > u32::MAX as usize {
        return Err(OrientedBoundsError::TooManyPoints {
            count: points.len(),
        });
    }
    for (index, point) in points.iter().enumerate() {
        if point.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(OrientedBoundsError::NonFinitePoint { index });
        }
    }
    Ok(())
}

fn stable_anchor(points: &[[f32; 3]], order: &[usize]) -> [f64; 3] {
    let Some(&first) = order.first() else {
        return [0.0; 3];
    };
    let mut min = points[first].map(f64::from);
    let mut max = min;
    for &index in &order[1..] {
        let point = points[index].map(f64::from);
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5)
}

fn covariance(points: &[[f32; 3]], order: &[usize], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    if order.is_empty() {
        return [[0.0; 3]; 3];
    }
    let mut mean = [0.0; 3];
    let mut max_delta = 0.0_f64;
    for &index in order {
        let delta = sub(points[index].map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for axis in 0..3 {
            mean[axis] += delta[axis];
        }
    }
    let reciprocal = 1.0 / order.len() as f64;
    for coordinate in &mut mean {
        *coordinate *= reciprocal;
    }
    if max_delta == 0.0 {
        return [[0.0; 3]; 3];
    }
    let inverse_scale = max_delta.recip();
    let mut result = [[0.0; 3]; 3];
    for &index in order {
        let mut delta = sub(points[index].map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for row in 0..3 {
            for column in row..3 {
                result[row][column] += delta[row] * delta[column];
            }
        }
    }
    result[0][0] *= reciprocal;
    result[0][1] *= reciprocal;
    result[0][2] *= reciprocal;
    result[1][1] *= reciprocal;
    result[1][2] *= reciprocal;
    result[2][2] *= reciprocal;
    result[1][0] = result[0][1];
    result[2][0] = result[0][2];
    result[2][1] = result[1][2];
    result
}

fn affine_analysis(points: &[[f32; 3]], order: &[usize]) -> (BoundsDimension, Option<[f64; 3]>) {
    if order.is_empty() {
        return (BoundsDimension::Empty, None);
    }
    let first = points[order[0]].map(f64::from);
    let Some(second) = order
        .iter()
        .copied()
        .map(|index| points[index].map(f64::from))
        .find(|&point| point != first)
    else {
        return (BoundsDimension::Point, None);
    };
    let mut third = None;
    for &index in order {
        let point = points[index].map(f64::from);
        if !exact_collinear3(first, second, point) {
            third = Some(point);
            break;
        }
    }
    let Some(third) = third else {
        return (BoundsDimension::Segment, None);
    };
    for &index in order {
        let point = points[index].map(f64::from);
        if exact_orient3(first, second, third, point) != 0 {
            return (BoundsDimension::Solid, None);
        }
    }
    (
        BoundsDimension::Planar,
        exact_plane_unit_normal(first, second, third),
    )
}

fn evaluate_frame(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
) -> OrientedBox {
    if order.is_empty() {
        return OrientedBox {
            center: [0.0; 3],
            axes: identity_axes(),
            half_extents: [0.0; 3],
            dimension,
            provenance: FrameProvenance::WorldAxes,
            support_witnesses: [None; 6],
            planar_bounds: None,
            volume: 0.0,
            surface_area: 0.0,
            footprint_area: 0.0,
            length: 0.0,
        };
    }
    let first_index = order[0];
    let first_delta = sub(points[first_index].map(f64::from), anchor);
    let mut min: [f64; 3] = std::array::from_fn(|axis| dot(first_delta, axes[axis]));
    let mut max = min;
    let mut min_source = [first_index; 3];
    let mut max_source = [first_index; 3];
    for &index in &order[1..] {
        let delta = sub(points[index].map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            if projection < min[axis] || (projection == min[axis] && index < min_source[axis]) {
                min[axis] = projection;
                min_source[axis] = index;
            }
            if projection > max[axis] || (projection == max[axis] && index < max_source[axis]) {
                max[axis] = projection;
                max_source[axis] = index;
            }
        }
    }
    let midpoint: [f64; 3] = std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5);
    let center = add(
        anchor,
        add(
            scale(axes[0], midpoint[0]),
            add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
        ),
    );
    let half_extents: [f64; 3] = std::array::from_fn(|axis| (max[axis] - min[axis]) * 0.5);
    let extents = half_extents.map(|extent| extent * 2.0);
    let pair_areas = [
        extents[0] * extents[1],
        extents[1] * extents[2],
        extents[2] * extents[0],
    ];
    let box_footprint_area = pair_areas.into_iter().fold(0.0_f64, f64::max);
    let planar_bounds = if dimension == BoundsDimension::Planar {
        Some(planar_footprint_bounds(
            points,
            order,
            axes,
            planar_normal.expect("planar affine analysis supplies a normal"),
        ))
    } else {
        None
    };
    let footprint_area = planar_bounds
        .as_ref()
        .map_or(box_footprint_area, |bounds| bounds.area);
    let length = extents.into_iter().fold(0.0_f64, f64::max);
    let (volume, surface_area) = match dimension {
        BoundsDimension::Solid => (
            extents[0] * extents[1] * extents[2],
            2.0 * (pair_areas[0] + pair_areas[1] + pair_areas[2]),
        ),
        BoundsDimension::Planar => (0.0, 2.0 * footprint_area),
        BoundsDimension::Empty | BoundsDimension::Point | BoundsDimension::Segment => (0.0, 0.0),
    };
    let mut witnesses = [None; 6];
    for axis in 0..3 {
        witnesses[axis * 2] = Some(SupportWitness {
            source_point: min_source[axis],
            position: points[min_source[axis]],
            projection: dot(points[min_source[axis]].map(f64::from), axes[axis]),
        });
        witnesses[axis * 2 + 1] = Some(SupportWitness {
            source_point: max_source[axis],
            position: points[max_source[axis]],
            projection: dot(points[max_source[axis]].map(f64::from), axes[axis]),
        });
    }
    OrientedBox {
        center,
        axes,
        half_extents,
        dimension,
        provenance,
        support_witnesses: witnesses,
        planar_bounds,
        volume,
        surface_area,
        footprint_area,
        length,
    }
}

fn planar_footprint_bounds(
    points: &[[f32; 3]],
    order: &[usize],
    axes: [[f64; 3]; 3],
    normal: [f64; 3],
) -> PlanarBounds {
    let in_plane = axes.map(|axis| sub(axis, scale(normal, dot(axis, normal))));
    let selected = (0..3)
        .max_by(|&left, &right| {
            dot(in_plane[left], in_plane[left])
                .total_cmp(&dot(in_plane[right], in_plane[right]))
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    let Some(first_axis) = normalize(in_plane[selected]) else {
        return degenerate_planar_bounds();
    };
    let Some(second_axis) = normalize(cross(normal, first_axis)) else {
        return degenerate_planar_bounds();
    };
    let Some(&first_index) = order.first() else {
        return degenerate_planar_bounds();
    };
    let plane_origin = points[first_index].map(f64::from);
    let mut min = [0.0; 2];
    let mut max = min;
    let mut min_source = [first_index; 2];
    let mut max_source = [first_index; 2];
    for &index in &order[1..] {
        let point = sub(points[index].map(f64::from), plane_origin);
        let projection = [dot(point, first_axis), dot(point, second_axis)];
        for axis in 0..2 {
            if projection[axis] < min[axis]
                || (projection[axis] == min[axis] && index < min_source[axis])
            {
                min[axis] = projection[axis];
                min_source[axis] = index;
            }
            if projection[axis] > max[axis]
                || (projection[axis] == max[axis] && index < max_source[axis])
            {
                max[axis] = projection[axis];
                max_source[axis] = index;
            }
        }
    }
    let midpoint = [min[0] * 0.5 + max[0] * 0.5, min[1] * 0.5 + max[1] * 0.5];
    let center = add(
        plane_origin,
        add(
            scale(first_axis, midpoint[0]),
            scale(second_axis, midpoint[1]),
        ),
    );
    let half_extents = [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5];
    let mut witnesses = [None; 4];
    for axis in 0..2 {
        let direction = [first_axis, second_axis][axis];
        witnesses[axis * 2] = Some(SupportWitness {
            source_point: min_source[axis],
            position: points[min_source[axis]],
            projection: dot(points[min_source[axis]].map(f64::from), direction),
        });
        witnesses[axis * 2 + 1] = Some(SupportWitness {
            source_point: max_source[axis],
            position: points[max_source[axis]],
            projection: dot(points[max_source[axis]].map(f64::from), direction),
        });
    }
    PlanarBounds {
        center,
        axes: [first_axis, second_axis],
        half_extents,
        support_witnesses: witnesses,
        area: (max[0] - min[0]) * (max[1] - min[1]),
    }
}

fn degenerate_planar_bounds() -> PlanarBounds {
    PlanarBounds {
        center: [0.0; 3],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        half_extents: [0.0; 2],
        support_witnesses: [None; 4],
        area: 0.0,
    }
}

fn principal_axes(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let (values, vectors) = symmetric_eigen(matrix);
    let scale = values.into_iter().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return identity_axes();
    }
    let tied = |left: f64, right: f64| (left - right).abs() <= scale * 256.0 * f64::EPSILON;
    if tied(values[0], values[2]) {
        return identity_axes();
    }
    if tied(values[0], values[1]) {
        let z = canonical_direction(vectors[2]);
        return frame_from_unique_axis(z, 2);
    }
    if tied(values[1], values[2]) {
        let x = canonical_direction(vectors[0]);
        return frame_from_unique_axis(x, 0);
    }
    canonical_frame(vectors[0], vectors[2]).unwrap_or_else(identity_axes)
}

fn symmetric_eigen(mut matrix: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut vectors = identity_axes();
    for _ in 0..32 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let &(p, q) = pairs
            .iter()
            .max_by(|&&(ap, aq), &&(bp, bq)| {
                matrix[ap][aq]
                    .abs()
                    .total_cmp(&matrix[bp][bq].abs())
                    .then_with(|| (bp, bq).cmp(&(ap, aq)))
            })
            .expect("three Jacobi pairs");
        let off = matrix[p][q];
        let diagonal_scale = matrix[p][p].abs().max(matrix[q][q].abs()).max(1.0);
        if off.abs() <= diagonal_scale * 8.0 * f64::EPSILON {
            break;
        }
        let tau = (matrix[q][q] - matrix[p][p]) / (2.0 * off);
        let tangent = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let cosine = (1.0 + tangent * tangent).sqrt().recip();
        let sine = tangent * cosine;
        let app = matrix[p][p];
        let aqq = matrix[q][q];
        matrix[p][p] = cosine * cosine * app - 2.0 * sine * cosine * off + sine * sine * aqq;
        matrix[q][q] = sine * sine * app + 2.0 * sine * cosine * off + cosine * cosine * aqq;
        matrix[p][q] = 0.0;
        matrix[q][p] = 0.0;
        for index in 0..3 {
            if index != p && index != q {
                let aip = matrix[index][p];
                let aiq = matrix[index][q];
                matrix[index][p] = cosine * aip - sine * aiq;
                matrix[p][index] = matrix[index][p];
                matrix[index][q] = sine * aip + cosine * aiq;
                matrix[q][index] = matrix[index][q];
            }
            let vip = vectors[index][p];
            let viq = vectors[index][q];
            vectors[index][p] = cosine * vip - sine * viq;
            vectors[index][q] = sine * vip + cosine * viq;
        }
    }
    let values = [matrix[0][0], matrix[1][1], matrix[2][2]];
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|&left, &right| {
        values[right]
            .total_cmp(&values[left])
            .then(left.cmp(&right))
    });
    let sorted_values = order.map(|index| values[index]);
    let sorted_vectors = order.map(|index| {
        canonical_direction([vectors[0][index], vectors[1][index], vectors[2][index]])
    });
    (sorted_values, sorted_vectors)
}

fn frame_from_unique_axis(unique: [f64; 3], position: usize) -> [[f64; 3]; 3] {
    let helper = least_parallel_world_axis(unique);
    if position == 0 {
        let y = normalize(cross(helper, unique)).unwrap_or([0.0, 1.0, 0.0]);
        let z = normalize(cross(unique, y)).unwrap_or([0.0, 0.0, 1.0]);
        canonical_frame(unique, z).unwrap_or_else(identity_axes)
    } else {
        let x = normalize(cross(helper, unique)).unwrap_or([1.0, 0.0, 0.0]);
        canonical_frame(x, unique).unwrap_or_else(identity_axes)
    }
}

fn canonical_frame(edge: [f64; 3], normal: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    let z = canonical_direction(normalize(normal)?);
    let projected = sub(edge, scale(z, dot(edge, z)));
    let x = canonical_direction(normalize(projected)?);
    let y = normalize(cross(z, x))?;
    Some([x, y, z])
}

fn least_parallel_world_axis(axis: [f64; 3]) -> [f64; 3] {
    let index = (0..3)
        .min_by(|&left, &right| {
            axis[left]
                .abs()
                .total_cmp(&axis[right].abs())
                .then(left.cmp(&right))
        })
        .unwrap_or(0);
    let mut result = [0.0; 3];
    result[index] = 1.0;
    result
}

fn canonical_direction(mut direction: [f64; 3]) -> [f64; 3] {
    let dominant = (0..3)
        .max_by(|&left, &right| {
            direction[left]
                .abs()
                .total_cmp(&direction[right].abs())
                .then_with(|| right.cmp(&left))
        })
        .unwrap_or(0);
    if direction[dominant].is_sign_negative() {
        for coordinate in &mut direction {
            *coordinate = -*coordinate;
        }
    }
    direction
}

fn sort_point_indices(points: &[[f32; 3]], indices: &mut [usize]) {
    // The original sorter leaves an already ordered run untouched. Detect it
    // before encoding so sorted and all-equal inputs avoid both conversion passes.
    if indices
        .windows(2)
        .all(|pair| compare_points(points[pair[0]], points[pair[1]]) != Ordering::Greater)
    {
        return;
    }
    // Caching helps when x usually resolves comparisons. A fixed stack sample
    // selects only that sorting strategy; every point still participates in the
    // full original ordering, regardless of what the unsampled suffix contains.
    if !has_diverse_x_prefix(points, indices) {
        indices.sort_unstable_by(|&left, &right| compare_points(points[left], points[right]));
        return;
    }
    if indices.len() >= 4096 && radix::try_sort(points, indices) {
        return;
    }
    const INDEX_MASK: usize = u32::MAX as usize;
    for index in indices.iter_mut() {
        *index |= (normalized_bits(points[*index][0]) as usize) << 32;
    }
    indices.sort_unstable_by(|&left, &right| {
        (left >> 32)
            .cmp(&(right >> 32))
            .then_with(|| compare_points(points[left & INDEX_MASK], points[right & INDEX_MASK]))
    });
    for index in indices {
        *index &= INDEX_MASK;
    }
}

fn has_diverse_x_prefix(points: &[[f32; 3]], indices: &[usize]) -> bool {
    const SAMPLE_SIZE: usize = 32;
    const MINIMUM_DISTINCT: usize = 24;
    if indices.len() < SAMPLE_SIZE {
        return false;
    }
    let mut keys = [0_u32; SAMPLE_SIZE];
    let mut distinct = 0;
    for &index in &indices[..SAMPLE_SIZE] {
        let key = normalized_bits(points[index][0]);
        if !keys[..distinct].contains(&key) {
            keys[distinct] = key;
            distinct += 1;
            if distinct == MINIMUM_DISTINCT {
                return true;
            }
        }
    }
    false
}

fn compare_points(left: [f32; 3], right: [f32; 3]) -> Ordering {
    left.into_iter()
        .zip(right)
        .find_map(|(left, right)| {
            let ordering = normalized_bits(left).cmp(&normalized_bits(right));
            (ordering != Ordering::Equal).then_some(ordering)
        })
        .unwrap_or(Ordering::Equal)
}

fn normalized_bits(value: f32) -> u32 {
    if value == 0.0 {
        0x8000_0000
    } else {
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
}

fn exact_collinear3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    exact_orient2([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) == 0
        && exact_orient2([a[0], a[2]], [b[0], b[2]], [c[0], c[2]]) == 0
        && exact_orient2([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]) == 0
}

fn exact_orient2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let acx = a[0] - c[0];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];
    let bcy = b[1] - c[1];
    let left = acx * bcy;
    let right = acy * bcx;
    let determinant = left - right;
    if determinant.abs() > 3.330_669_062_177_372_2e-16 * (left.abs() + right.abs()) {
        return determinant.signum() as i8;
    }
    let expansion = exact_orient2_expansion(a, b, c);
    exact_expansion_sign(&expansion)
}

fn exact_orient2_expansion(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Vec<f64> {
    let acx = exact_difference(a[0], c[0]);
    let acy = exact_difference(a[1], c[1]);
    let bcx = exact_difference(b[0], c[0]);
    let bcy = exact_difference(b[1], c[1]);
    let mut expansion = Vec::with_capacity(32);
    append_exact_product(&mut expansion, &acx, &bcy, 1.0);
    append_exact_product(&mut expansion, &acy, &bcx, -1.0);
    expansion
}

fn exact_plane_unit_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 3]> {
    let components = [
        exact_orient2_expansion([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]),
        exact_orient2_expansion([a[0], a[2]], [b[0], b[2]], [c[0], c[2]])
            .into_iter()
            .map(|component| -component)
            .collect(),
        exact_orient2_expansion([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]),
    ];
    let mut normal = components.each_ref().map(|expansion| {
        let sign = exact_expansion_sign(expansion);
        let estimate = expansion.iter().copied().sum::<f64>().abs();
        let magnitude = if estimate == 0.0 {
            expansion
                .iter()
                .rev()
                .find(|&&component| component != 0.0)
                .map_or(0.0, |component| component.abs())
        } else {
            estimate
        };
        if sign < 0 { -magnitude } else { magnitude }
    });
    let dominant = (0..3)
        .filter(|&axis| exact_expansion_sign(&components[axis]) != 0)
        .max_by(|&left, &right| {
            normal[left]
                .abs()
                .total_cmp(&normal[right].abs())
                .then_with(|| right.cmp(&left))
        })?;
    if normal[dominant].is_sign_negative() {
        normal = normal.map(|component| -component);
    }
    normalize(normal)
}

fn exact_orient3(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let ad = sub(a, d);
    let bd = sub(b, d);
    let cd = sub(c, d);
    let determinant = -(ad[0] * (bd[1] * cd[2] - bd[2] * cd[1])
        + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2])
        + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]));
    let permanent = ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs()) * ad[0].abs()
        + ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs()) * ad[1].abs()
        + ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs()) * ad[2].abs();
    if determinant.abs() > 7.771_561_172_376_103e-16 * permanent {
        return determinant.signum() as i8;
    }
    let ad: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(a[axis], d[axis]));
    let bd: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(b[axis], d[axis]));
    let cd: [[f64; 2]; 3] = std::array::from_fn(|axis| exact_difference(c[axis], d[axis]));
    let terms = [
        (0, 1, 2, -1.0),
        (1, 2, 0, -1.0),
        (2, 0, 1, -1.0),
        (2, 1, 0, 1.0),
        (1, 0, 2, 1.0),
        (0, 2, 1, 1.0),
    ];
    let mut expansion = Vec::with_capacity(384);
    for (x, y, z, sign) in terms {
        append_exact_triple(&mut expansion, &ad[x], &bd[y], &cd[z], sign);
    }
    exact_expansion_sign(&expansion)
}

fn exact_difference(left: f64, right: f64) -> [f64; 2] {
    let (high, low) = exact_two_sum(left, -right);
    [low, high]
}

fn append_exact_product(expansion: &mut Vec<f64>, left: &[f64], right: &[f64], sign: f64) {
    for &left_component in left {
        for &right_component in right {
            append_exact_product_term(expansion, left_component, right_component, sign);
        }
    }
}

fn append_exact_triple(
    expansion: &mut Vec<f64>,
    first: &[f64],
    second: &[f64],
    third: &[f64],
    sign: f64,
) {
    for &first_component in first {
        for &second_component in second {
            for &third_component in third {
                if first_component == 0.0 || second_component == 0.0 || third_component == 0.0 {
                    continue;
                }
                let (high, low) = exact_two_product(first_component, second_component);
                append_exact_product_term(expansion, low, third_component, sign);
                append_exact_product_term(expansion, high, third_component, sign);
            }
        }
    }
}

fn append_exact_product_term(expansion: &mut Vec<f64>, left: f64, right: f64, sign: f64) {
    if left == 0.0 || right == 0.0 {
        return;
    }
    let (high, low) = exact_two_product(left, right);
    grow_exact_expansion(expansion, low * sign);
    grow_exact_expansion(expansion, high * sign);
}

fn grow_exact_expansion(expansion: &mut Vec<f64>, value: f64) {
    if value == 0.0 {
        return;
    }
    let old = std::mem::take(expansion);
    expansion.reserve(old.len() + 1);
    let mut accumulator = value;
    for component in old {
        let (sum, error) = exact_two_sum(accumulator, component);
        if error != 0.0 {
            expansion.push(error);
        }
        accumulator = sum;
    }
    if accumulator != 0.0 || expansion.is_empty() {
        expansion.push(accumulator);
    }
}

fn exact_expansion_sign(expansion: &[f64]) -> i8 {
    match expansion.iter().rev().find(|&&component| component != 0.0) {
        Some(&component) if component > 0.0 => 1,
        Some(_) => -1,
        None => 0,
    }
}

fn exact_two_sum(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let right_virtual = sum - left;
    let left_virtual = sum - right_virtual;
    (sum, (left - left_virtual) + (right - right_virtual))
}

fn exact_two_product(left: f64, right: f64) -> (f64, f64) {
    let product = left * right;
    let (left_high, left_low) = exact_split(left);
    let (right_high, right_low) = exact_split(right);
    let error = left_low * right_low
        - (((product - left_high * right_high) - left_low * right_high) - left_high * right_low);
    (product, error)
}

fn exact_split(value: f64) -> (f64, f64) {
    let scaled = EXPANSION_SPLITTER * value;
    let high = scaled - (scaled - value);
    (high, value - high)
}

fn identity_axes() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn add(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] + right[axis])
}

fn sub(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn scale(vector: [f64; 3], factor: f64) -> [f64; 3] {
    vector.map(|coordinate| coordinate * factor)
}

fn normalize(vector: [f64; 3]) -> Option<[f64; 3]> {
    let maximum = vector.into_iter().map(f64::abs).fold(0.0_f64, f64::max);
    if maximum == 0.0 || !maximum.is_finite() {
        return None;
    }
    let scaled = scale(vector, maximum.recip());
    let length = dot(scaled, scaled).sqrt();
    (length > 0.0 && length.is_finite()).then(|| scale(scaled, length.recip()))
}

pub(super) fn order(points: &[[f32; 3]]) -> Vec<usize> {
    let mut order: Vec<_> = (0..points.len()).collect();
    sort_point_indices(points, &mut order);
    order
}
pub(super) fn anchor(points: &[[f32; 3]], order: &[usize]) -> [f64; 3] {
    stable_anchor(points, order)
}
pub(super) fn matrix(points: &[[f32; 3]], order: &[usize], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    covariance(points, order, anchor)
}
pub(super) fn affine(points: &[[f32; 3]], order: &[usize]) -> (BoundsDimension, Option<[f64; 3]>) {
    affine_analysis(points, order)
}
pub(super) fn validate(points: &[[f32; 3]]) -> OrientedBoundsResult<()> {
    validate_points(points)
}
pub(super) fn report(points: &[[f32; 3]], order: &[usize]) -> OrientedBox {
    let anchor = stable_anchor(points, order);
    let (dimension, normal) = affine_analysis(points, order);
    let covariance = covariance(points, order, anchor);
    let axes = if points.is_empty() {
        identity_axes()
    } else {
        principal_axes(covariance)
    };
    let provenance = if points.is_empty() {
        FrameProvenance::WorldAxes
    } else {
        FrameProvenance::PrincipalAxes
    };
    evaluate_frame(points, order, anchor, axes, dimension, normal, provenance)
}
