//! Deterministic procedural fixtures used by examples and benchmarks.

use std::f32::consts::{PI, TAU};

use glam::Vec3;

use crate::{Error, Mesh, Result};

const CUBE_TRIANGLES: [[u32; 3]; 12] = [
    [0, 2, 1],
    [0, 3, 2],
    [4, 5, 6],
    [4, 6, 7],
    [0, 1, 5],
    [0, 5, 4],
    [1, 2, 6],
    [1, 6, 5],
    [2, 3, 7],
    [2, 7, 6],
    [3, 0, 4],
    [3, 4, 7],
];

pub fn cube(size: f32) -> Result<Mesh> {
    let h = size * 0.5;
    if !h.is_finite() {
        return Err(Error::NonFiniteVertex { index: 0 });
    }
    let vertices = vec![
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    // All indices are fixed in 0..8, and finite h makes every corner finite.
    // Avoid repeating those checks and calculating a fingerprint until needed.
    Ok(Mesh::from_verified_procedural_output(
        vertices,
        &CUBE_TRIANGLES,
    ))
}

pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Result<Mesh> {
    let segments = segments.max(3);
    let rings = rings.max(2);
    let surface = u64::from(segments) * u64::from(rings - 1);
    // Keep the incumbent allocation and checked-constructor behavior when
    // dimensions exceed its u32 count arithmetic or the platform Vec limit.
    let limit = (isize::MAX as usize / size_of::<[u32; 3]>()) as u64;
    if !radius.is_finite() || surface > u64::from(u32::MAX) / 2 || surface > limit / 2 {
        return uv_sphere_checked(radius, segments, rings);
    }
    let bottom = surface as u32 + 1;
    let (segments, rings) = (segments as usize, rings as usize);
    #[cfg(target_arch = "x86_64")]
    if surface >= (1 << 20)
        && segments >= 512
        && rings > 2
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // At this size the two arrays exceed 36 MiB. Generate long rows
        // directly into their original owned buffers and eager XXH3 stream.
        return unsafe { ordered_indices::build(radius, segments as u32, rings) };
    }
    // Retain the checked routine's two Vec reservations, in the same order.
    // The first interior ring holds longitude directions until all rows use them.
    let mut vertices = Vec::with_capacity(surface as usize + 2);
    vertices.push([0.0, radius, 0.0]);
    for segment in 0..segments {
        let theta = TAU * segment as f32 / segments as f32;
        vertices.push([cos(theta), 0.0, sin(theta)]);
    }
    #[cfg(target_arch = "x86_64")]
    let packed_bands = surface >= 4096
        && segments >= 8
        && rings > 2
        && std::arch::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "x86_64")]
    let mut finite_factors = packed_bands
        && vertices[1..]
            .iter()
            .all(|p| p[0].abs() <= 1.0 && p[2].abs() <= 1.0);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
    let finite_factors = false;
    let latitude = |ring: usize| {
        let phi = PI * ring as f32 / rings as f32;
        [radius * cos(phi), radius * sin(phi)]
    };
    for ring in 2..rings {
        let [y, r] = latitude(ring);
        #[cfg(target_arch = "x86_64")]
        if packed_bands {
            finite_factors &= y.is_finite() && r.is_finite();
            // SAFETY: AVX2 includes AVX. The longitude row stays initialized
            // in the first ring until all subsequent rings have been written.
            unsafe { packed_band::vertices(&mut vertices, segments, y, r) };
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if surface >= 4096 {
            append_sphere_vertices(&mut vertices, segments, y, r);
            continue;
        }
        for column in 1..=segments {
            let [cos, _, sin] = vertices[column];
            vertices.push([r * cos, y, r * sin]);
        }
    }
    let [y, r] = latitude(1);
    #[cfg(target_arch = "x86_64")]
    if packed_bands {
        finite_factors &= y.is_finite() && r.is_finite();
    }
    for point in &mut vertices[1..=segments] {
        *point = [r * point[0], y, r * point[2]];
    }
    vertices.push([0.0, -radius, 0.0]);

    let stride = segments as u32;
    let next = |col: u32| if col + 1 == stride { 0 } else { col + 1 };
    let mut triangles = Vec::with_capacity(2 * surface as usize);
    for col in 0..stride {
        triangles.push([0, 1 + next(col), 1 + col]);
    }
    for row in 0..rings - 2 {
        let first = 1 + row as u32 * stride;
        #[cfg(target_arch = "x86_64")]
        if packed_bands {
            // SAFETY: the feature check above covers every row of this mesh.
            unsafe { packed_band::triangles(&mut triangles, first, stride) };
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if surface >= 4096 {
            append_sphere_triangles(&mut triangles, first, stride);
            continue;
        }
        for col in 0..stride {
            let a = first + col;
            let b = first + next(col);
            triangles.push([a, b, b + stride]);
            triangles.push([a, b + stride, a + stride]);
        }
    }
    let last = bottom - stride;
    for col in 0..stride {
        triangles.push([last + col, last + next(col), bottom]);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if surface >= 4096 {
        return finish_indexed_sphere(vertices, triangles, finite_factors);
    }
    Mesh::new(vertices, triangles)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn finish_indexed_sphere(
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    finite_factors: bool,
) -> Result<Mesh> {
    // A finite latitude radius times a longitude factor in [-1,1] is
    // finite. On the other paths, inspect the emitted coordinates.
    if !finite_factors {
        let maximum = vertices
            .as_flattened()
            .iter()
            .fold(0, |maximum: u32, x| maximum.max(x.to_bits() & 0x7fff_ffff));
        if maximum >= f32::INFINITY.to_bits() {
            return Mesh::new(vertices, triangles);
        }
    }
    // Caps reference a pole and the adjacent ring. Band indices reference
    // the current and next rings, both below the bottom pole at surface + 1.
    // This builder emits no attributes. Populate the content identity before
    // returning, as the public checked constructor does.
    let mesh = Mesh::from_boolean_output(vertices, triangles, Default::default(), None);
    #[cfg(target_arch = "x86_64")]
    if finite_factors {
        mesh.fingerprint_large_plain();
        return Ok(mesh);
    }
    mesh.fingerprint();
    Ok(mesh)
}

// The normal sphere builder reserved both output arrays at their final sizes.
// Filling one contiguous row lets the compiler vectorize the multiplications
// and consecutive indices. The closing seam is handled once per triangle row.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn append_sphere_vertices(vertices: &mut Vec<[f32; 3]>, segments: usize, y: f32, r: f32) {
    let start = vertices.len();
    vertices.resize(start + segments, [0.0; 3]);
    let (previous, row) = vertices.split_at_mut(start);
    for (point, &[cos, _, sin]) in row.iter_mut().zip(&previous[1..=segments]) {
        *point = [r * cos, y, r * sin];
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn append_sphere_triangles(triangles: &mut Vec<[u32; 3]>, first: u32, stride: u32) {
    let start = triangles.len();
    let row_len = 2 * stride as usize;
    let row = &mut triangles.spare_capacity_mut()[..row_len];
    let (interior, seam) = row.split_at_mut(row_len - 2);
    for (col, pair) in interior.chunks_exact_mut(2).enumerate() {
        let a = first + col as u32;
        let b = a + 1;
        pair[0].write([a, b, b + stride]);
        pair[1].write([a, b + stride, a + stride]);
    }
    let last = first + stride - 1;
    seam[0].write([last, first, first + stride]);
    seam[1].write([last, first + stride, last + stride]);
    // The caller reserved the complete sphere. Every interior pair and both
    // seam slots of this row have now been initialized in their original order.
    unsafe { triangles.set_len(start + row_len) };
}

#[cfg(target_arch = "x86_64")]
mod ordered_indices;

#[cfg(target_arch = "x86_64")]
mod packed_band {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn vertices(vertices: &mut Vec<[f32; 3]>, count: usize, y: f32, r: f32) {
        let start = vertices.len();
        assert!(count <= vertices.capacity() - start);
        debug_assert!(start > count);
        // The entire mesh was reserved before the first longitude row was
        // emitted. Both pointers come from the same allocation and their
        // ranges [1, 1+count) and [start, start+count) are disjoint.
        let base = vertices.as_mut_ptr();
        let source = unsafe { base.add(1) }.cast::<f32>();
        let destination = unsafe { base.add(start) }.cast::<f32>();
        let radius = _mm256_set1_ps(r);
        let latitude = _mm256_set1_ps(y);
        let mut col = 0;
        while col + 8 <= count {
            // Eight tightly packed xyz triples span three registers. In
            // each, overwrite exactly the y lanes after the f32 multiply.
            let i = col * 3;
            unsafe {
                let a = _mm256_mul_ps(_mm256_loadu_ps(source.add(i)), radius);
                let b = _mm256_mul_ps(_mm256_loadu_ps(source.add(i + 8)), radius);
                let c = _mm256_mul_ps(_mm256_loadu_ps(source.add(i + 16)), radius);
                _mm256_storeu_ps(destination.add(i), _mm256_blend_ps::<0x92>(a, latitude));
                _mm256_storeu_ps(destination.add(i + 8), _mm256_blend_ps::<0x24>(b, latitude));
                _mm256_storeu_ps(
                    destination.add(i + 16),
                    _mm256_blend_ps::<0x49>(c, latitude),
                );
            }
            col += 8;
        }
        for i in col..count {
            unsafe {
                let [cos, _, sin] = base.add(1 + i).read();
                base.add(start + i).write([r * cos, y, r * sin]);
            }
        }
        // All count triples in the spare row have now been initialized.
        unsafe { vertices.set_len(start + count) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn triangles(triangles: &mut Vec<[u32; 3]>, first: u32, stride: u32) {
        let start = triangles.len();
        let count = 2 * stride as usize;
        assert!(count <= triangles.capacity() - start);
        let destination = unsafe { triangles.as_mut_ptr().add(start) };
        // Four successive quads emit eight tightly packed triangles. These
        // three vectors spell their 24 offsets from the first vertex. The
        // preflight limits ensure stride + 4 fits i32 for packed bands.
        let n = stride as i32;
        let base = _mm256_set1_epi32(first as i32);
        let next = _mm256_set1_epi32(4);
        let mut a = _mm256_add_epi32(base, _mm256_setr_epi32(0, 1, n + 1, 0, n + 1, n, 1, 2));
        let mut b = _mm256_add_epi32(
            base,
            _mm256_setr_epi32(n + 2, 1, n + 2, n + 1, 2, 3, n + 3, 2),
        );
        let mut c = _mm256_add_epi32(
            base,
            _mm256_setr_epi32(n + 3, n + 2, 3, 4, n + 4, 3, n + 4, n + 3),
        );
        let end = stride - 1;
        let mut col = 0;
        while col + 4 <= end {
            unsafe {
                let words = destination.add(2 * col as usize).cast::<u32>();
                _mm256_storeu_si256(words.cast(), a);
                _mm256_storeu_si256(words.add(8).cast(), b);
                _mm256_storeu_si256(words.add(16).cast(), c);
            }
            a = _mm256_add_epi32(a, next);
            b = _mm256_add_epi32(b, next);
            c = _mm256_add_epi32(c, next);
            col += 4;
        }
        for i in col..end {
            let vertex = first + i;
            let neighbor = vertex + 1;
            unsafe {
                let pair = destination.add(2 * i as usize);
                pair.write([vertex, neighbor, neighbor + stride]);
                pair.add(1)
                    .write([vertex, neighbor + stride, vertex + stride]);
            }
        }
        // The two faces at the seam wrap to the first vertex on each ring.
        unsafe {
            let seam = destination.add(2 * end as usize);
            seam.write([first + end, first, first + stride]);
            seam.add(1)
                .write([first + end, first + stride, first + end + stride]);
            triangles.set_len(start + count);
        }
    }
}

/// Sine and cosine rounded once from f64. The f32 versions differ in the last
/// bit between platforms' math libraries, and so would the generated meshes.
#[inline]
pub(crate) fn sin(angle: f32) -> f32 {
    f64::from(angle).sin() as f32
}

#[inline]
pub(crate) fn cos(angle: f32) -> f32 {
    f64::from(angle).cos() as f32
}

fn uv_sphere_checked(radius: f32, segments: u32, rings: u32) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity((2 + (rings - 1) * segments) as usize);
    vertices.push([0.0, radius, 0.0]);
    for ring in 1..rings {
        let phi = PI * ring as f32 / rings as f32;
        let y = radius * cos(phi);
        let ring_radius = radius * sin(phi);
        for segment in 0..segments {
            let theta = TAU * segment as f32 / segments as f32;
            vertices.push([ring_radius * cos(theta), y, ring_radius * sin(theta)]);
        }
    }
    let bottom = vertices.len() as u32;
    vertices.push([0.0, -radius, 0.0]);

    let mut triangles = Vec::with_capacity((segments * (rings - 1) * 2) as usize);
    for segment in 0..segments {
        let next = (segment + 1) % segments;
        triangles.push([0, 1 + next, 1 + segment]);
    }
    for ring in 0..rings - 2 {
        let current = 1 + ring * segments;
        let next_ring = current + segments;
        for segment in 0..segments {
            let next = (segment + 1) % segments;
            triangles.push([current + segment, current + next, next_ring + next]);
            triangles.push([current + segment, next_ring + next, next_ring + segment]);
        }
    }
    let last_ring = 1 + (rings - 2) * segments;
    for segment in 0..segments {
        let next = (segment + 1) % segments;
        triangles.push([last_ring + segment, last_ring + next, bottom]);
    }
    Mesh::new(vertices, triangles)
}

/// An open, consistently oriented quad useful for oriented-sheet tests.
pub fn sheet(size: f32) -> Result<Mesh> {
    let h = size * 0.5;
    Mesh::new(
        vec![[-h, 0.0, -h], [h, 0.0, -h], [h, 0.0, h], [-h, 0.0, h]],
        vec![[0, 2, 1], [0, 3, 2]],
    )
}

/// Applies a deterministic radial perturbation while preserving topology.
pub fn deformed_sphere(radius: f32, segments: u32, rings: u32) -> Result<Mesh> {
    let mesh = uv_sphere(radius, segments, rings)?;
    let vertices = mesh
        .vertices()
        .iter()
        .map(|position| {
            let p = Vec3::from(*position);
            let direction = p.normalize_or_zero();
            let wave = 1.0
                + 0.08 * sin(direction.x * 9.0) * cos(direction.y * 7.0)
                + 0.04 * sin(direction.z * 13.0);
            (direction * radius * wave).to_array()
        })
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_preserves_welded_poles_seam_order_and_plain_channels() {
        let mesh = uv_sphere(1.0, 3, 3).unwrap();
        let legacy = uv_sphere_checked(1.0, 3, 3).unwrap();
        assert_eq!(format!("{mesh:?}"), format!("{legacy:?}"));
        assert_eq!(mesh.vertices().len(), 8);
        assert_eq!(mesh.vertices()[0], [0.0, 1.0, 0.0]);
        assert_eq!(mesh.vertices()[7], [0.0, -1.0, 0.0]);
        assert_eq!(
            mesh.triangles(),
            &[
                [0, 2, 1],
                [0, 3, 2],
                [0, 1, 3],
                [1, 2, 5],
                [1, 5, 4],
                [2, 3, 6],
                [2, 6, 5],
                [3, 1, 4],
                [3, 4, 6],
                [4, 5, 7],
                [5, 6, 7],
                [6, 4, 7],
            ]
        );
        assert!(mesh.attributes().normals.is_none());
        assert!(mesh.attributes().tex_coords_0.is_none());
        let checked = Mesh::new(mesh.vertices().to_vec(), mesh.triangles().to_vec()).unwrap();
        assert_eq!(mesh.fingerprint(), checked.fingerprint());
        assert_eq!(mesh.bounds(), checked.bounds());
        assert_eq!(
            uv_sphere(-0.0, 0, 0).unwrap(),
            uv_sphere(-0.0, 3, 2).unwrap()
        );
        assert!(matches!(
            uv_sphere(f32::INFINITY, 3, 2),
            Err(Error::NonFiniteVertex { index: 0 })
        ));
    }

    #[test]
    fn sphere_bands_preserve_checked_bits_across_lane_and_seam_boundaries() {
        for segments in 7u32..=17 {
            let rings = 4096u32.div_ceil(segments) + 1;
            for radius in [-0.0, f32::from_bits(1), -1.0, f32::MAX] {
                let expected = uv_sphere_checked(radius, segments, rings).unwrap();
                let actual = uv_sphere(radius, segments, rings).unwrap();
                assert_eq!(actual.vertex_count(), expected.vertex_count());
                for (a, b) in actual.vertices().iter().zip(expected.vertices()) {
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
                assert_eq!(actual.triangles(), expected.triangles());
                assert_eq!(actual.fingerprint(), expected.fingerprint());
            }
        }
    }

    #[test]
    fn cube_verified_builder_matches_checked_mesh_and_lazy_fingerprint() {
        let first = cube(0.5).unwrap();
        let second = cube(2.0).unwrap();
        assert!(std::ptr::eq(
            first.triangles().as_ptr(),
            second.triangles().as_ptr()
        ));
        for size in [0.0, -0.0, 0.5, 1.0, 2.0, -2.0, f32::MAX] {
            let output = cube(size).unwrap();
            let checked = Mesh::new(output.vertices().to_vec(), output.triangles().to_vec())
                .expect("generated topology is valid");
            assert_eq!(output, checked);
            assert_eq!(output.fingerprint(), checked.fingerprint());
            assert_eq!(output.bounds(), checked.bounds());
        }
        for size in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                cube(size),
                Err(Error::NonFiniteVertex { index: 0 })
            ));
        }
    }
}
