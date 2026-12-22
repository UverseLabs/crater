//! Shared CPU ray/triangle arithmetic. Input vertices remain exact f32 source
//! values; intermediate differences/products are evaluated in f64 before the
//! public hit is rounded to f32. This is not an exact-predicate certificate.

use glam::{DVec3, Vec3};

#[cfg(test)]
#[path = "ray_triangle_staged_edge_tests.rs"]
mod staged_edge_tests;

struct IntersectionCore {
    distance: f32,
    wa: f64,
    wb: f64,
    wc: f64,
    determinant: f64,
    direction_z: f64,
}

/// Per-ray values shared by every triangle test during a BVH traversal.
///
/// Keeping the dominant-axis selection and f32-to-f64 conversion outside the
/// leaf loop preserves the exact arithmetic below while avoiding repeated
/// setup for rays that visit more than one candidate triangle.
#[derive(Clone, Copy)]
pub(crate) struct PreparedRay {
    origin: DVec3,
    direction: DVec3,
    x: usize,
    y: usize,
    z: usize,
    direction_z: f64,
}

impl PreparedRay {
    #[inline]
    pub(crate) fn new(origin: Vec3, direction: Vec3) -> Self {
        let direction = direction.as_dvec3();
        let absolute = direction.abs();
        let z = if absolute.x > absolute.y {
            if absolute.x > absolute.z { 0 } else { 2 }
        } else if absolute.y > absolute.z {
            1
        } else {
            2
        };
        let x = (z + 1) % 3;
        let y = (x + 1) % 3;
        Self {
            origin: origin.as_dvec3(),
            direction,
            x,
            y,
            z,
            direction_z: direction[z],
        }
    }

    #[inline]
    pub(crate) fn dominant_axis(self) -> usize {
        self.z
    }
}

#[inline(always)]
fn intersect_core(vertices: [DVec3; 3], ray: PreparedRay) -> Option<IntersectionCore> {
    let [a, b, c] = vertices;
    // Project onto the dominant ray axis. Keep the common direction factor
    // instead of dividing each coordinate: a source vertex equal to the ray
    // direction then projects to exactly zero, including non-axis-aligned rays.
    let relative = [a - ray.origin, b - ray.origin, c - ray.origin];
    let projected = relative.map(|point| {
        [
            ray.direction_z * point[ray.x] - ray.direction[ray.x] * point[ray.z],
            ray.direction_z * point[ray.y] - ray.direction[ray.y] * point[ray.z],
        ]
    });
    let [pa, pb, pc] = projected;
    let wa = pb[0] * pc[1] - pb[1] * pc[0];
    let wb = pc[0] * pa[1] - pc[1] * pa[0];
    let wc = pa[0] * pb[1] - pa[1] * pb[0];
    if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) {
        return None;
    }
    let determinant = wa + wb + wc;
    if determinant == 0.0 {
        return None;
    }
    let distance = (wa * relative[0][ray.z] + wb * relative[1][ray.z] + wc * relative[2][ray.z])
        / (determinant * ray.direction_z);
    if distance < 0.0 || !distance.is_finite() || distance > f64::from(f32::MAX) {
        return None;
    }
    Some(IntersectionCore {
        distance: distance as f32,
        wa,
        wb,
        wc,
        determinant,
        direction_z: ray.direction_z,
    })
}

#[inline(always)]
fn intersect_core_axis<const Z: usize>(
    vertices: [DVec3; 3],
    ray: PreparedRay,
) -> Option<IntersectionCore> {
    let x = (Z + 1) % 3;
    let y = (x + 1) % 3;
    let [a, b, c] = vertices;
    let relative = [a - ray.origin, b - ray.origin, c - ray.origin];
    let projected = relative.map(|point| {
        [
            ray.direction_z * point[x] - ray.direction[x] * point[Z],
            ray.direction_z * point[y] - ray.direction[y] * point[Z],
        ]
    });
    let [pa, pb, pc] = projected;
    let wa = pb[0] * pc[1] - pb[1] * pc[0];
    let wb = pc[0] * pa[1] - pc[1] * pa[0];
    let wc = pa[0] * pb[1] - pa[1] * pb[0];
    if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) {
        return None;
    }
    let determinant = wa + wb + wc;
    if determinant == 0.0 {
        return None;
    }
    let distance = (wa * relative[0][Z] + wb * relative[1][Z] + wc * relative[2][Z])
        / (determinant * ray.direction_z);
    if distance < 0.0 || !distance.is_finite() || distance > f64::from(f32::MAX) {
        return None;
    }
    Some(IntersectionCore {
        distance: distance as f32,
        wa,
        wb,
        wc,
        determinant,
        direction_z: ray.direction_z,
    })
}

pub(crate) fn intersect<const COMPUTE_NORMAL: bool>(
    vertices: [Vec3; 3],
    origin: Vec3,
    direction: Vec3,
) -> Option<(f32, Vec3, bool, Vec3)> {
    intersect_prepared::<COMPUTE_NORMAL>(vertices, PreparedRay::new(origin, direction))
}

#[inline]
pub(crate) fn intersect_prepared<const COMPUTE_NORMAL: bool>(
    vertices: [Vec3; 3],
    ray: PreparedRay,
) -> Option<(f32, Vec3, bool, Vec3)> {
    let vertices = vertices.map(Vec3::as_dvec3);
    let [a, b, c] = vertices;
    let edge1 = b - a;
    let edge2 = c - a;
    let core = intersect_core(vertices, ray)?;
    Some((
        core.distance,
        Vec3::new(
            (core.wa / core.determinant) as f32,
            (core.wb / core.determinant) as f32,
            (core.wc / core.determinant) as f32,
        ),
        (core.determinant > 0.0) != (core.direction_z > 0.0),
        if COMPUTE_NORMAL {
            edge1.cross(edge2).normalize_or_zero().as_vec3()
        } else {
            Vec3::ZERO
        },
    ))
}

#[inline]
pub(crate) fn intersect_distance_prepared_axis<const AXIS: usize>(
    vertices: [Vec3; 3],
    ray: PreparedRay,
) -> Option<f32> {
    intersect_distance_prepared_axis_f64::<AXIS>(vertices.map(Vec3::as_dvec3), ray)
}

#[inline]
pub(crate) fn intersect_distance_prepared_axis_f64<const AXIS: usize>(
    vertices: [DVec3; 3],
    ray: PreparedRay,
) -> Option<f32> {
    match AXIS {
        0 => intersect_core_axis::<0>(vertices, ray),
        1 => intersect_core_axis::<1>(vertices, ray),
        2 => intersect_core_axis::<2>(vertices, ray),
        _ => intersect_core(vertices, ray),
    }
    .map(|intersection| intersection.distance)
}
