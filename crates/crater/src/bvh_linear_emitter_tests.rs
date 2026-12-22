use super::*;

fn linear_profile_invalid(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

fn linear_profile_word(input: &mut impl std::io::Read) -> std::io::Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn linear_profile_xyz(input: &mut impl std::io::Read) -> std::io::Result<[f32; 3]> {
    let mut result = [0.0; 3];
    for coordinate in &mut result {
        *coordinate = f32::from_bits(linear_profile_word(input)?);
        if !coordinate.is_finite() {
            return Err(linear_profile_invalid("non-finite geometry coordinate"));
        }
    }
    Ok(result)
}

fn linear_profile_first_frame(path: &std::path::Path) -> std::io::Result<(Mesh, u32, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    let mut input = std::io::BufReader::new(file);
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    if magic != *b"BCREFIT1" {
        return Err(linear_profile_invalid("not a BCREFIT1 input"));
    }
    let vertices = linear_profile_word(&mut input)?;
    let triangles = linear_profile_word(&mut input)?;
    let rays = linear_profile_word(&mut input)?;
    let frames = linear_profile_word(&mut input)?;
    // Match refit_workload.rs limits before any count-derived allocation.
    if !(1..=16_777_216).contains(&vertices)
        || !(1..=33_554_432).contains(&triangles)
        || !(1..=1_048_576).contains(&rays)
        || !(3..=10_002).contains(&frames)
    {
        return Err(linear_profile_invalid(
            "counts exceed BCREFIT1 protocol limits",
        ));
    }
    let minimum = 24
        + u64::from(vertices) * 12
        + u64::from(triangles) * 12
        + u64::from(rays) * 28
        + u64::from(frames) * 20;
    if length < minimum {
        return Err(linear_profile_invalid("truncated geometry/frame payload"));
    }
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(vertices as usize)
        .map_err(|_| linear_profile_invalid("position allocation failed"))?;
    for _ in 0..vertices {
        positions.push(linear_profile_xyz(&mut input)?);
    }
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(triangles as usize)
        .map_err(|_| linear_profile_invalid("index allocation failed"))?;
    for _ in 0..triangles {
        let face = [
            linear_profile_word(&mut input)?,
            linear_profile_word(&mut input)?,
            linear_profile_word(&mut input)?,
        ];
        if face.iter().any(|&vertex| vertex >= vertices) {
            return Err(linear_profile_invalid("source triangle index out of range"));
        }
        indices.push(face);
    }
    // Rays are irrelevant to emission and deliberately NOT decoded/validated.
    // Seek is bounded by the already checked header and minimum file length.
    input.seek(SeekFrom::Current(i64::from(rays) * 28))?;
    let edits = linear_profile_word(&mut input)?;
    if edits == 0 || edits > vertices {
        return Err(linear_profile_invalid("invalid first-frame edit count"));
    }
    let offset = input.stream_position()?;
    let required = u64::from(edits) * 16 + u64::from(frames - 1) * 20;
    if required > length.saturating_sub(offset) {
        return Err(linear_profile_invalid("truncated first-frame edits"));
    }
    let mut seen = Vec::new();
    seen.try_reserve_exact(vertices as usize)
        .map_err(|_| linear_profile_invalid("edit validation allocation failed"))?;
    seen.resize(vertices as usize, false);
    for _ in 0..edits {
        let vertex = linear_profile_word(&mut input)?;
        let position = linear_profile_xyz(&mut input)?;
        if vertex >= vertices {
            return Err(linear_profile_invalid("first-frame vertex out of range"));
        }
        let vertex = vertex as usize;
        if seen[vertex] || positions[vertex] == position {
            return Err(linear_profile_invalid(
                "duplicate or non-moving first-frame edit",
            ));
        }
        seen[vertex] = true;
        positions[vertex] = position;
    }
    let consumed_prefix = input.stream_position()?;
    drop(input); // Never read remaining frames, trailing bytes, or a full-file hash.
    drop(seen);
    let mesh = Mesh::new(positions, indices)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()))?;
    Ok((mesh, edits, consumed_prefix))
}

fn linear_profile_metadata(mesh: &Mesh) -> (Vec<Bounds>, Vec<u64>) {
    let source_bounds = mesh.bounds();
    let inverse = source_bounds
        .extent()
        .max(Vec3::splat(f32::MIN_POSITIVE))
        .recip();
    let mut packed: Vec<_> = (0..mesh.triangle_count() as u32)
        .map(|triangle| {
            let [a, b, c] = mesh.triangle_vertices(triangle);
            (u64::from(morton_code((a + b + c) / 3.0, source_bounds.min, inverse)) << 32)
                | u64::from(triangle)
        })
        .collect();
    packed.sort_unstable();
    let keys = packed.chunks(LEAF_SIZE).map(|chunk| chunk[0]).collect();
    let bounds = packed
        .chunks(LEAF_SIZE)
        .map(|chunk| {
            let mut bounds = Bounds::empty();
            for &packed_triangle in chunk {
                for vertex in mesh.triangle_vertices(packed_triangle as u32) {
                    bounds.include_point(vertex);
                }
            }
            bounds
        })
        .collect();
    (bounds, keys)
}

fn linear_profile_emit(
    bounds: &[Bounds],
    keys: &[u64],
    triangles: usize,
    prototype: bool,
    grain: usize,
) -> (Vec<PackedBvhNode>, u32, f64) {
    let capacity = bounds.len() * 2 - 1;
    let start = std::time::Instant::now();
    // Both include allocation and all default writes performed by their
    // actual algorithms: serial pushes one placeholder per visited node;
    // prototype initializes the complete slice before filling disjoint ranges.
    let mut nodes = Vec::with_capacity(capacity);
    let depth = if prototype {
        nodes.resize(capacity, PackedBvhNode::default());
        Bvh::build_linear_nodes_into(
            &mut nodes,
            bounds,
            keys,
            triangles,
            0..bounds.len(),
            0,
            0,
            grain,
        )
    } else {
        let mut depth = 0;
        Bvh::build_linear_node(
            &mut nodes,
            bounds,
            keys,
            triangles,
            0..bounds.len(),
            0,
            &mut depth,
        );
        depth
    };
    std::hint::black_box((&nodes, depth));
    let milliseconds = start.elapsed().as_secs_f64() * 1_000.0;
    (nodes, depth, milliseconds)
}

fn linear_profile_stats(samples: &[f64]) -> (f64, f64, f64, f64) {
    let quantile = |values: &[f64], fraction: f64| {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[((fraction * sorted.len() as f64).ceil() as usize).saturating_sub(1)]
    };
    let median = quantile(samples, 0.5);
    let deviations: Vec<_> = samples.iter().map(|value| (value - median).abs()).collect();
    (
        median,
        quantile(samples, 0.95),
        quantile(samples, 0.99),
        quantile(&deviations, 0.5),
    )
}

#[test]
#[ignore = "diagnostic only: first BCREFIT1 frame, serial/prototype node allocation+emission; not an end-to-end benchmark"]
fn linear_emitter_profile_actual_first_frame() {
    let path = std::env::var_os("CRATER_LINEAR_PROFILE_INPUT")
        .expect("set CRATER_LINEAR_PROFILE_INPUT to one existing BCREFIT1 file");
    let path = std::path::Path::new(&path);
    let (mesh, edits, consumed_prefix) = linear_profile_first_frame(path).unwrap();
    let (bounds, keys) = linear_profile_metadata(&mesh);
    let triangles = mesh.triangle_count();
    eprintln!(
        "DIAGNOSTIC ONLY path={} vertices={} triangles={} first_frame_edits={} consumed_prefix_bytes={} leaves={}; rays skipped, later frames/full hash unvalidated; metadata/pools/checks/free excluded; allocation/default writes/emission included",
        path.display(),
        mesh.vertex_count(),
        triangles,
        edits,
        consumed_prefix,
        bounds.len()
    );
    for workers in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let grain = query_parallel_grain(triangles, workers).div_ceil(LEAF_SIZE);
        pool.install(|| {
            // Two unpooled phases reverse which emitter leads the alternating
            // sequence. These are 11-pair diagnostic samples, not tail gates.
            for phase in 0..2 {
                let mut samples = Vec::with_capacity(11);
                for pair in 0..11 {
                    let prototype_first = (pair + phase) % 2 != 0;
                    let first = linear_profile_emit(&bounds, &keys, triangles, prototype_first, grain);
                    let second = linear_profile_emit(&bounds, &keys, triangles, !prototype_first, grain);
                    let (serial, prototype) = if prototype_first {
                        (second, first)
                    } else {
                        (first, second)
                    };
                    // Both allocations survive until timing stops. Bitwise
                    // validation and both deallocations are outside both timers.
                    assert_nodes(&serial.0, &prototype.0);
                    assert_eq!(serial.1, prototype.1);
                    assert_eq!(serial.0.capacity(), prototype.0.capacity());
                    samples.push((prototype_first, serial.2, prototype.2));
                    drop(serial);
                    drop(prototype);
                }
                for (pair, &(prototype_first, serial, prototype)) in samples.iter().enumerate() {
                    eprintln!(
                        "linear-emission-diagnostic workers={workers} grain_leaves={grain} phase={phase} pair={pair} first={} serial_ms={serial:.9} prototype_ms={prototype:.9}",
                        if prototype_first { "prototype" } else { "serial" }
                    );
                }
                let serial: Vec<_> = samples.iter().map(|sample| sample.1).collect();
                let prototype: Vec<_> = samples.iter().map(|sample| sample.2).collect();
                eprintln!(
                    "linear-emission-diagnostic workers={workers} phase={phase} n=11 stats=(median,p95,p99,MAD)_ms serial={:?} prototype={:?}; no certification/performance acceptance",
                    linear_profile_stats(&serial), linear_profile_stats(&prototype)
                );
            }
        });
    }
}

fn in_pools(check: impl Fn() + Sync) {
    for workers in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(&check);
    }
}

fn assert_nodes(actual: &[PackedBvhNode], expected: &[PackedBvhNode]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.min.map(f32::to_bits),
            expected.min.map(f32::to_bits),
            "node {index} min"
        );
        assert_eq!(
            actual.max.map(f32::to_bits),
            expected.max.map(f32::to_bits),
            "node {index} max"
        );
        assert_eq!(
            actual.left_or_first, expected.left_or_first,
            "node {index} left/first"
        );
        assert_eq!(
            actual.right_or_count, expected.right_or_count,
            "node {index} right/count"
        );
    }
}

fn leaf_bounds(count: usize) -> Vec<Bounds> {
    (0..count)
        .map(|index| {
            let x = index as f32;
            if index % 7 == 0 {
                Bounds::new(Vec3::new(x, -0.0, 0.0), Vec3::new(x, 0.0, 0.0))
            } else {
                Bounds::new(Vec3::new(x, -1.0, -2.0), Vec3::new(x + 0.5, 2.0, 4.0))
            }
        })
        .collect()
}

fn compare_emitter(triangle_count: usize, leaves: std::ops::Range<usize>, keys: &[u64]) {
    let bounds = leaf_bounds(leaves.end);
    let count = 2 * leaves.len() - 1;
    let sentinel = PackedBvhNode::leaf(Bounds::new(Vec3::splat(-123.0), Vec3::splat(456.0)), 99, 3);
    for (base, depth) in [(0, 0), (11, 5)] {
        let mut expected = vec![sentinel; base];
        let mut expected_depth = depth;
        let root = Bvh::build_linear_node(
            &mut expected,
            &bounds,
            keys,
            triangle_count,
            leaves.clone(),
            depth,
            &mut expected_depth,
        );
        assert_eq!(root, base as u32);
        assert_eq!(expected.len(), base + count);
        // Grain 2 forces recursive joins even in tiny synthetic trees; the
        // maximal grain is an independent no-join control for the new emitter.
        for grain in [2, 8, usize::MAX] {
            let mut actual = vec![sentinel; base + count + 5];
            let actual_depth = Bvh::build_linear_nodes_into(
                &mut actual[base..base + count],
                &bounds,
                keys,
                triangle_count,
                leaves.clone(),
                base as u32,
                depth,
                grain,
            );
            assert_eq!(actual_depth, expected_depth);
            assert_nodes(&actual[..base + count], &expected);
            assert_nodes(&actual[base + count..], &[sentinel; 5]);
            let actual_leaves: Vec<_> = actual[base..base + count]
                .iter()
                .filter(|node| node.is_leaf())
                .map(|node| (node.left_or_first as usize, node.count() as usize))
                .collect();
            let expected_leaves: Vec<_> = leaves
                .clone()
                .map(|leaf| {
                    let first = leaf * LEAF_SIZE;
                    (first, (triangle_count - first).min(LEAF_SIZE))
                })
                .collect();
            assert_eq!(actual_leaves, expected_leaves);
            for (offset, node) in actual[base..base + count].iter().enumerate() {
                if !node.is_leaf() {
                    for child in [node.left_or_first, node.right_or_count] {
                        assert!(child as usize > base + offset);
                        assert!((child as usize) < base + count);
                    }
                }
            }
        }
    }
}

#[test]
fn linear_slice_emitter_matches_serial_balanced_preorder() {
    in_pools(|| {
        for leaves in [1, 2, 3, 7, 8, 9, 17, 65] {
            for final_leaf in [1, LEAF_SIZE] {
                let triangles = (leaves - 1) * LEAF_SIZE + final_leaf;
                // Small balanced builds deliberately supply NO leaf keys.
                compare_emitter(triangles, 0..leaves, &[]);
                if leaves > 3 {
                    compare_emitter(triangles, 2..leaves, &[]);
                }
            }
        }
    });
}

#[test]
fn linear_slice_emitter_matches_serial_prefix_ties_and_skew() {
    in_pools(|| {
        for triangle_count in [
            MORTON_PREFIX_SPLIT_THRESHOLD,
            MORTON_PREFIX_SPLIT_THRESHOLD + 3,
        ] {
            let count = triangle_count.div_ceil(LEAF_SIZE);
            for pattern in 0..4 {
                let keys: Vec<_> = (0..count)
                    .map(|index| match pattern {
                        0 => 7,                          // All-equal-key defensive median fallback.
                        1 => (index * LEAF_SIZE) as u64, // Same Morton cell, source-ID ties.
                        2 => (((index / 7) as u64) << 32) | (index * LEAF_SIZE) as u64,
                        _ => u64::MAX >> (count - 1 - index).min(63), // Highly skewed prefixes.
                    })
                    .collect();
                assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]));
                compare_emitter(triangle_count, 0..17, &keys);
                // Global leaf offsets and the partial final source leaf.
                compare_emitter(triangle_count, count - 17..count, &keys);
            }
        }
    });
}

fn fixture(count: usize) -> Mesh {
    let source = crate::primitives::cube(2.0).unwrap();
    let mut positions = source.vertices().to_vec();
    positions.push([4.0, -3.0, 2.0]); // Isolated vertex participates in Morton normalization.
    let triangles = (0..count)
        .map(|index| {
            let face = source.triangles()[index % source.triangle_count()];
            match index % 13 {
                0 => [face[0], face[0], face[2]],
                1 => [face[0], face[0], face[0]],
                _ => face,
            }
        })
        .collect();
    Mesh::new(positions, triangles).unwrap()
}

// Independently rebuild all pre-emission metadata with a scalar sorted-key
// path. Sharing morton_code is intentional: only scheduling/emission changes.
fn serial_fast_control(mesh: &Mesh) -> Bvh {
    let bounds = mesh.bounds();
    let inverse = bounds.extent().max(Vec3::splat(f32::MIN_POSITIVE)).recip();
    let mut packed: Vec<_> = (0..mesh.triangle_count() as u32)
        .map(|triangle| {
            let [a, b, c] = mesh.triangle_vertices(triangle);
            (u64::from(morton_code((a + b + c) / 3.0, bounds.min, inverse)) << 32)
                | u64::from(triangle)
        })
        .collect();
    packed.sort_unstable();
    let order: Vec<_> = packed.iter().map(|&key| key as u32).collect();
    let keys: Vec<_> = packed.chunks(LEAF_SIZE).map(|chunk| chunk[0]).collect();
    let bounds: Vec<_> = order
        .chunks(LEAF_SIZE)
        .map(|chunk| {
            let mut bounds = Bounds::empty();
            for &triangle in chunk {
                for vertex in mesh.triangle_vertices(triangle) {
                    bounds.include_point(vertex);
                }
            }
            bounds
        })
        .collect();
    let mut nodes = Vec::with_capacity(2 * bounds.len() - 1);
    let mut max_depth = 0;
    Bvh::build_linear_node(
        &mut nodes,
        &bounds,
        &keys,
        order.len(),
        0..bounds.len(),
        0,
        &mut max_depth,
    );
    Bvh {
        nodes,
        triangle_order: order,
        max_depth,
        closest_degenerate_words: Vec::new(),
        closest_has_degenerate: false,
        closest_triangle_vertices: Vec::new(),
        ray_triangle_vertices_f64: Vec::new(),
        closest_vertex_indices: Vec::new(),
    }
}

fn compare_fast_public(count: usize) {
    let mesh = fixture(count);
    let expected = serial_fast_control(&mesh);
    let actual = Bvh::build_for_fast_queries(&mesh);
    assert_nodes(&actual.nodes, &expected.nodes);
    assert_eq!(actual.nodes.capacity(), expected.nodes.capacity());
    assert_eq!(actual.triangle_order, expected.triangle_order);
    assert_eq!(
        actual.triangle_order.capacity(),
        expected.triangle_order.capacity()
    );
    assert_eq!(actual.max_depth, expected.max_depth);
    assert_eq!(actual.closest_degenerate_words.capacity(), 0);
    assert_eq!(actual.closest_triangle_vertices.capacity(), 0);
    assert_eq!(actual.closest_vertex_indices.capacity(), 0);
    assert!(!actual.closest_has_degenerate);
    let expected_query = crate::MeshQuery::from_cached(&mesh, std::sync::Arc::new(expected));
    let actual_query =
        crate::MeshQuery::new_with_strategy(&mesh, crate::MeshQueryBuildStrategy::FastBuild);
    for point in [
        Vec3::new(0.25, 0.125, 3.0),
        Vec3::new(3.0, 0.25, 0.125),
        Vec3::new(-3.0, 4.0, 0.25),
    ] {
        assert_eq!(
            actual_query.closest_point(point),
            expected_query.closest_point(point)
        );
        let ray = crate::Ray::new(point, -point.normalize()).unwrap();
        assert_eq!(
            actual_query.raycast_max(ray, 8.0),
            expected_query.raycast_max(ray, 8.0)
        );
    }
}

#[test]
fn fast_public_builds_preserve_serial_layout_at_dispatch_boundaries() {
    in_pools(|| {
        for count in [1, 7, 8, 9, 4_095, 4_096, 4_097, 131_071, 131_072, 131_073] {
            compare_fast_public(count);
        }
    });
}

#[test]
fn empty_geometry_retains_empty_leaf_without_invoking_nonempty_emitter() {
    struct Empty;
    impl BuildGeometry for Empty {
        fn vertices(&self) -> &[[f32; 3]] {
            &[]
        }
        fn triangles(&self) -> &[[u32; 3]] {
            &[]
        }
        fn bounds(&self) -> Bounds {
            Bounds::new(Vec3::ZERO, Vec3::ZERO)
        }
    }
    // Mesh::new rejects empty public meshes; test the internal builder guard,
    // rather than manufacture a supposedly valid public empty Mesh.
    assert!(Mesh::new(Vec::new(), Vec::new()).is_err());
    for actual in [
        Bvh::build_linear(&Empty),
        Bvh::build_fast_query_layout(&Empty),
    ] {
        assert_eq!(actual.nodes.len(), 1);
        assert_nodes(&actual.nodes, &[PackedBvhNode::leaf(Bounds::empty(), 0, 0)]);
        assert!(actual.triangle_order.is_empty());
        assert_eq!(actual.max_depth, 0);
    }
}

#[test]
#[ignore = "manual million-triangle FastBuild serial/parallel emitter and public-query equivalence"]
fn fast_public_giant_build_preserves_serial_morton_layout() {
    in_pools(|| {
        for count in [999_999, 1_000_000, 1_000_001] {
            compare_fast_public(count);
        }
    });
}
