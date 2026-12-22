use glam::{DMat3, DMat4, DVec3, Mat3, Mat4};

use crate::{Error, Result};

const RELATIVE_TOLERANCE: f32 = 1.0e-4;

/// Scale-robust decomposition of an affine uniform similarity transform.
///
/// The scale-normalized basis is inverted independently from the uniform
/// scale. This avoids rejecting representable similarities because their raw
/// `f32` determinant underflows or overflows, while still requiring the final
/// inverse used by query and Boolean paths to remain representable.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UniformSimilarity {
    pub local_from_world: Mat4,
    /// Unit-scale world-from-local linear basis. This transforms tangent
    /// directions without underflowing or overflowing at extreme scales.
    pub normalized_linear: Mat3,
    pub normal_from_local: Mat3,
    pub uniform_scale: f32,
    uniform_scale_f64: f64,
    pub orientation_sign: f32,
}

pub(crate) fn decompose_uniform_similarity(transform: Mat4) -> Result<UniformSimilarity> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(Error::UnsupportedTransform);
    }

    let x = transform.x_axis.truncate().as_dvec3();
    let y = transform.y_axis.truncate().as_dvec3();
    let z = transform.z_axis.truncate().as_dvec3();
    let lengths = DVec3::new(x.length(), y.length(), z.length());
    let uniform_scale_f64 = (lengths.x + lengths.y + lengths.z) / 3.0;
    let inverse_scale_f64 = uniform_scale_f64.recip();
    let max_scale = f64::from(f32::MAX);
    if !uniform_scale_f64.is_finite()
        || uniform_scale_f64 == 0.0
        || !inverse_scale_f64.is_finite()
        || inverse_scale_f64 > max_scale
        || uniform_scale_f64 > max_scale * (1.0 + f64::from(RELATIVE_TOLERANCE))
    {
        return Err(Error::UnsupportedTransform);
    }
    // A rotation constructed at exactly f32::MAX can have a column norm a few
    // ulps above MAX after its finite components are rounded. Preserve the
    // representable public scale while retaining the f64 norm internally.
    let uniform_scale = uniform_scale_f64.min(max_scale) as f32;

    // Both checks are relative to the transform's own scale. Absolute floors
    // incorrectly admit severe anisotropy and shear for tiny instances.
    let tolerance = f64::from(RELATIVE_TOLERANCE);
    let length_tolerance = uniform_scale_f64 * tolerance;
    let normalized_linear_f64 = DMat3::from_cols(x, y, z) / uniform_scale_f64;
    let normalized_x = normalized_linear_f64.x_axis;
    let normalized_y = normalized_linear_f64.y_axis;
    let normalized_z = normalized_linear_f64.z_axis;
    if (lengths - DVec3::splat(uniform_scale_f64))
        .abs()
        .max_element()
        > length_tolerance
        || normalized_x.dot(normalized_y).abs() > tolerance
        || normalized_x.dot(normalized_z).abs() > tolerance
        || normalized_y.dot(normalized_z).abs() > tolerance
    {
        return Err(Error::UnsupportedTransform);
    }

    let inverse_normalized_f64 = normalized_linear_f64.inverse();
    let inverse_linear = inverse_normalized_f64 * inverse_scale_f64;
    let inverse_translation = -(inverse_linear * transform.w_axis.truncate().as_dvec3()).as_vec3();
    let local_from_world = Mat4::from_cols(
        inverse_linear.x_axis.as_vec3().extend(0.0),
        inverse_linear.y_axis.as_vec3().extend(0.0),
        inverse_linear.z_axis.as_vec3().extend(0.0),
        inverse_translation.extend(1.0),
    );
    let normalized_linear = Mat3::from_cols_array(
        &normalized_linear_f64
            .to_cols_array()
            .map(|value| value as f32),
    );
    let inverse_normalized = Mat3::from_cols_array(
        &inverse_normalized_f64
            .to_cols_array()
            .map(|value| value as f32),
    );
    let orientation_sign = normalized_linear_f64.determinant().signum() as f32;
    if !normalized_linear.is_finite()
        || !inverse_normalized.is_finite()
        || !local_from_world.is_finite()
        || orientation_sign == 0.0
    {
        return Err(Error::UnsupportedTransform);
    }

    Ok(UniformSimilarity {
        local_from_world,
        normalized_linear,
        normal_from_local: inverse_normalized.transpose(),
        uniform_scale,
        uniform_scale_f64,
        orientation_sign,
    })
}

/// Returns the A-local to B-local transform without narrowing the relative
/// scale or translation to `f32`.
///
/// Building this from normalized bases avoids multiplying an extreme forward
/// matrix by a quantized subnormal inverse. The caller can either retain the
/// `f64` transform on CPU or explicitly validate it for a narrower backend.
pub(crate) fn local_b_from_local_a_f64(
    world_from_local_a: Mat4,
    world_from_local_b: Mat4,
) -> Result<DMat4> {
    let similarity_a = decompose_uniform_similarity(world_from_local_a)?;
    let similarity_b = decompose_uniform_similarity(world_from_local_b)?;
    let as_f64 = |matrix: Mat3| DMat3::from_cols_array(&matrix.to_cols_array().map(f64::from));
    let normalized_a = as_f64(similarity_a.normalized_linear);
    let inverse_normalized_b = as_f64(similarity_b.normalized_linear).inverse();
    let scale_b = similarity_b.uniform_scale_f64;
    let linear = inverse_normalized_b * normalized_a * (similarity_a.uniform_scale_f64 / scale_b);
    let translation = inverse_normalized_b
        * ((world_from_local_a.w_axis.truncate().as_dvec3()
            - world_from_local_b.w_axis.truncate().as_dvec3())
            / scale_b);
    let relative = DMat4::from_cols(
        linear.x_axis.extend(0.0),
        linear.y_axis.extend(0.0),
        linear.z_axis.extend(0.0),
        translation.extend(1.0),
    );
    if !relative.is_finite() {
        return Err(Error::UnsupportedTransform);
    }
    Ok(relative)
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use super::decompose_uniform_similarity;

    #[test]
    fn accepts_representable_tiny_huge_and_reflected_similarities() {
        for scale in [1.0e-5, 1.0e13, 1.0e20] {
            let decomposition =
                decompose_uniform_similarity(Mat4::from_scale(Vec3::splat(scale))).unwrap();
            assert_eq!(decomposition.orientation_sign, 1.0);
            assert!(decomposition.local_from_world.is_finite());
        }

        let reflected =
            decompose_uniform_similarity(Mat4::from_scale(Vec3::new(-1.0e-5, 1.0e-5, 1.0e-5)))
                .unwrap();
        assert_eq!(reflected.orientation_sign, -1.0);
    }

    #[test]
    fn rejects_invalid_or_unrepresentable_similarities() {
        let equal_length_shear = Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let nonuniform = Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0));
        let reciprocal_overflow = Mat4::from_scale(Vec3::splat(1.0e-39));
        let inverse_translation_overflow = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.0e-5),
            glam::Quat::IDENTITY,
            Vec3::splat(f32::MAX),
        );
        let mut projective = Mat4::IDENTITY;
        projective.x_axis.w = 0.1;
        let mut nonfinite = Mat4::IDENTITY;
        nonfinite.w_axis.x = f32::NAN;

        for transform in [
            equal_length_shear,
            nonuniform,
            reciprocal_overflow,
            inverse_translation_overflow,
            projective,
            nonfinite,
        ] {
            assert!(decompose_uniform_similarity(transform).is_err());
        }
    }
}
