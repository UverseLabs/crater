//! Fixed error bounds for common-scale source triangles. The slow filter
//! handles near-boundary features and values outside this exponent range.
use super::{Distance, Feature};
use glam::DVec3;

const EPS: f64 = f64::EPSILON;

pub(super) fn project(point: [f64; 3], corners: [[f64; 3]; 3]) -> Option<Distance> {
    let p = DVec3::from_array(point);
    let [a, b, c] = corners.map(DVec3::from_array);
    let (ab, ac, bc) = (b - a, c - a, c - b);
    let (ap, bp, cp) = (p - a, p - b, p - c);
    let edge = ab.abs().max(ac.abs()).max(bc.abs()).max_element();
    let offset = ap.abs().max(bp.abs()).max(cp.abs()).max_element();
    // The highest-degree bounds below are degree six. These limits keep
    // their scale normal and finite, so underflow in an individual term
    // is negligible compared with its enclosing absolute error bound.
    if !(1e-20..=1e20).contains(&edge) || !(1e-20..=1e20).contains(&offset) {
        return None;
    }
    let normal = ab.cross(ac);
    let height = normal.dot(ap);
    let er = edge * offset;
    let ee = edge * edge;
    let height_error = 128.0 * EPS * ee * offset;
    if height.abs() <= height_error {
        return None;
    }
    let negative = height < 0.0;
    // Twelve signed products bound normal dot offset; an edge dot offset
    // contains only three. The bounds include the initial subtractions,
    // products, additions and rounding of the bounds themselves.
    let dot_error = 16.0 * EPS * er;
    let det_error = 512.0 * EPS * er * er;
    let [d1, d2, d3, d4, d5, d6] = [
        ab.dot(ap),
        ac.dot(ap),
        ab.dot(bp),
        ac.dot(bp),
        ab.dot(cp),
        ac.dot(cp),
    ];

    // Each strict half-space test certifies the indicated Voronoi region.
    let vertex = if d1 < -dot_error && d2 < -dot_error {
        Some((ap, 0))
    } else if d3 > dot_error && d4 - d3 < -4.0 * dot_error {
        Some((bp, 1))
    } else if d6 > dot_error && d5 - d6 < -4.0 * dot_error {
        Some((cp, 2))
    } else {
        None
    };
    if let Some((delta, i)) = vertex {
        let squared = delta.length_squared();
        return enclose(
            squared,
            16.0 * EPS * squared,
            1.0,
            0.0,
            negative,
            Feature::Vertex(i),
        );
    }

    let vc = d1 * d4 - d3 * d2;
    let vb = d5 * d2 - d1 * d6;
    let va = d3 * d6 - d5 * d4;
    let edge_region = if vc < -det_error && d1 > dot_error && d3 < -dot_error {
        Some((ab, ap, 0, 1))
    } else if vb < -det_error && d2 > dot_error && d6 < -dot_error {
        Some((ac, ap, 0, 2))
    } else if va < -det_error && d4 - d3 > 4.0 * dot_error && d5 - d6 > 4.0 * dot_error {
        Some((bc, bp, 1, 2))
    } else {
        None
    };
    if let Some((e, r, i, j)) = edge_region {
        // Each component of e cross r has error <= 8 eps * E * R.
        // Squaring and summing all three components costs <= 256 eps E²R².
        let numerator = e.cross(r).length_squared();
        let denominator = e.length_squared();
        return enclose(
            numerator,
            256.0 * EPS * er * er,
            denominator,
            16.0 * EPS * denominator,
            negative,
            Feature::Edge(i, j),
        );
    }
    if va <= det_error || vb <= det_error || vc <= det_error {
        return None;
    }
    let denominator = normal.length_squared();
    let numerator = height * height;
    enclose(
        numerator,
        (2.0 * height.abs() + height_error) * height_error + 8.0 * EPS * numerator,
        denominator,
        256.0 * EPS * ee * ee,
        negative,
        Feature::Other,
    )
}

fn enclose(n: f64, dn: f64, d: f64, dd: f64, negative: bool, feature: Feature) -> Option<Distance> {
    let dl = (d - dd).next_down();
    if dl <= 0.0 {
        return None;
    }
    let lower_squared = ((n - dn).next_down().max(0.0) / (d + dd).next_up())
        .next_down()
        .max(0.0);
    let upper_squared = ((n + dn).next_up() / dl).next_up();
    let low = lower_squared.sqrt().next_down().max(0.0) as f32;
    let high = upper_squared.sqrt().next_up() as f32;
    (low == high).then_some(Distance {
        lower_squared,
        upper_squared,
        value: low,
        negative,
        feature,
    })
}
