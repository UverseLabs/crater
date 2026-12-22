//! Conservative quantized-node feasibility only; no production dispatch.
use super::*;

const LEAF: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node {
    min: [u16; 3],
    max: [u16; 3],
    payload: u32,
}

#[derive(Clone, Debug)]
struct Quantized {
    nodes: Vec<Node>,
    root_min: [f32; 3],
    root_max: [f32; 3],
}

impl Quantized {
    fn build(original: &[PackedBvhNode]) -> Option<Self> {
        let root = *original.first()?;
        let mut result = Self {
            nodes: Vec::with_capacity(original.len()),
            root_min: root.min,
            root_max: root.max,
        };
        for (index, source) in original.iter().enumerate() {
            let mut node = Node {
                min: [0; 3],
                max: [0; 3],
                payload: 0,
            };
            for axis in 0..3 {
                let low = f64::from(root.min[axis]);
                let high = f64::from(root.max[axis]);
                let a = f64::from(source.min[axis]);
                let b = f64::from(source.max[axis]);
                if !low.is_finite()
                    || !high.is_finite()
                    || !a.is_finite()
                    || !b.is_finite()
                    || low > a
                    || a > b
                    || b > high
                {
                    return None;
                }
                if high == low {
                    continue;
                }
                node.min[axis] =
                    (((a - low) / (high - low) * 65535.0).floor()).clamp(0.0, 65535.0) as u16;
                node.max[axis] =
                    (((b - low) / (high - low) * 65535.0).ceil()).clamp(0.0, 65535.0) as u16;
            }
            node.payload = if source.is_leaf() {
                if source.count() != 1 || source.left_or_first & LEAF != 0 {
                    return None;
                }
                LEAF | source.left_or_first
            } else {
                if source.left_or_first as usize != index + 1
                    || source.right_or_count as usize <= index + 1
                    || source.right_or_count as usize >= original.len()
                {
                    return None;
                }
                source.right_or_count
            };
            result.nodes.push(node);
            // Admission checks actual decoded f32 endpoints, not merely the
            // mathematical floor/ceil grid. No unchecked roundoff assumption.
            let decoded = result.decode(index);
            for axis in 0..3 {
                if !decoded.min[axis].is_finite()
                    || !decoded.max[axis].is_finite()
                    || decoded.min[axis] > source.min[axis]
                    || decoded.max[axis] < source.max[axis]
                {
                    return None;
                }
            }
        }
        Some(result)
    }

    fn endpoint(&self, axis: usize, code: u16, upper: bool) -> f32 {
        let low = self.root_min[axis];
        let high = self.root_max[axis];
        if code == 0 || low == high {
            return low;
        }
        if code == u16::MAX {
            return high;
        }
        let value = (f64::from(low)
            + (f64::from(high) - f64::from(low)) * (f64::from(code) / 65535.0))
            as f32;
        // Stay inside the root, preserving finite-root descendant proofs.
        if upper {
            value.next_up().min(high)
        } else {
            value.next_down().max(low)
        }
    }

    fn decode(&self, index: usize) -> PackedBvhNode {
        let node = self.nodes[index];
        let leaf = node.payload & LEAF != 0;
        PackedBvhNode {
            min: std::array::from_fn(|axis| self.endpoint(axis, node.min[axis], false)),
            max: std::array::from_fn(|axis| self.endpoint(axis, node.max[axis], true)),
            left_or_first: if leaf {
                node.payload & !LEAF
            } else {
                index as u32 + 1
            },
            right_or_count: if leaf { LEAF | 1 } else { node.payload },
        }
    }
}

fn decoded_query(mesh: &Mesh, compact: &Quantized) -> MeshQuery {
    let mut query = MeshQuery::new(mesh);
    let bvh = Arc::get_mut(&mut query.bvh).unwrap();
    assert_eq!(bvh.nodes.len(), compact.nodes.len());
    for (index, node) in bvh.nodes.iter_mut().enumerate() {
        *node = compact.decode(index);
    }
    query
}

fn projection_bits(hit: Option<RayProjection>) -> Option<[u32; 4]> {
    hit.map(|v| {
        [
            v.distance.to_bits(),
            v.position.x.to_bits(),
            v.position.y.to_bits(),
            v.position.z.to_bits(),
        ]
    })
}

fn rich_bits(hit: Option<RayHit>) -> Option<Vec<u32>> {
    hit.map(|v| {
        let mut result = vec![v.triangle, v.distance.to_bits(), u32::from(v.front_face)];
        for vector in [v.position, v.barycentric, v.geometric_normal] {
            result.extend(vector.to_array().map(f32::to_bits));
        }
        result
    })
}

fn compatible(
    original: &MeshQuery,
    decoded: &MeshQuery,
    ray: Ray,
    limit: f32,
) -> Option<RayProjection> {
    let result = decoded.raycast_projection_max(ray, limit);
    // Conservative bounds may change visit order for signed-zero ties.
    // This explicit replay is charged work, not a production implementation.
    if result.is_some_and(|v| v.distance == 0.0) {
        original.raycast_projection_max(ray, limit)
    } else {
        result
    }
}

#[test]
fn quantized_layout_enclosure_repeat_and_unsupported_rejection() {
    assert_eq!(size_of::<Node>(), 16);
    assert!(Quantized::build(&[]).is_none());
    for mesh in [
        crate::primitives::cube(2.0).unwrap(),
        crate::primitives::deformed_sphere(1.0, 32, 16).unwrap(),
    ] {
        let query = MeshQuery::new(&mesh);
        let a = Quantized::build(&query.bvh.nodes).unwrap();
        let b = Quantized::build(&query.bvh.nodes).unwrap();
        assert_eq!(a.nodes, b.nodes);
        for (i, source) in query.bvh.nodes.iter().enumerate() {
            let decoded = a.decode(i);
            assert_eq!(decoded.left_or_first, source.left_or_first);
            assert_eq!(decoded.right_or_count, source.right_or_count);
            for axis in 0..3 {
                assert!(decoded.min[axis] <= source.min[axis]);
                assert!(decoded.max[axis] >= source.max[axis]);
                assert!(decoded.min[axis] >= a.root_min[axis]);
                assert!(decoded.max[axis] <= a.root_max[axis]);
            }
        }
        let mut bad = query.bvh.nodes.clone();
        bad[0].left_or_first = 2;
        assert!(Quantized::build(&bad).is_none());
        bad = query.bvh.nodes.clone();
        bad[0].min[0] = f32::NAN;
        assert!(Quantized::build(&bad).is_none());
    }
    let multi = PackedBvhNode {
        min: [0.0; 3],
        max: [1.0; 3],
        left_or_first: 0,
        right_or_count: LEAF | 2,
    };
    assert!(Quantized::build(&[multi]).is_none());
}

#[test]
fn quantized_flat_extreme_soup_limits_and_rich_bits() {
    for scale in [f32::from_bits(1), 1.0e-20, 1.0, 1.0e20, f32::MAX / 4.0] {
        let mesh = Mesh::new(
            vec![[0.0, -0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2], [0, 2, 1], [0, 1, 2], [0, 0, 1]],
        )
        .unwrap();
        let original = MeshQuery::new(&mesh);
        let compact = Quantized::build(&original.bvh.nodes).unwrap();
        let decoded = decoded_query(&mesh, &compact);
        for origin in [
            Vec3::ZERO,
            Vec3::new(scale / 4.0, scale / 4.0, scale),
            Vec3::new(scale, 0.0, -0.0),
        ] {
            for direction in [
                Vec3::Z,
                -Vec3::Z,
                Vec3::X,
                Vec3::new(1.0, f32::from_bits(1), 0.0),
            ] {
                let ray = Ray::new(origin, direction).unwrap();
                for limit in [-1.0, -0.0, 0.0, scale, f32::INFINITY, f32::NAN] {
                    assert_eq!(
                        projection_bits(compatible(&original, &decoded, ray, limit)),
                        projection_bits(original.raycast_projection_max(ray, limit))
                    );
                    assert_eq!(
                        rich_bits(decoded.raycast_max(ray, limit)),
                        rich_bits(original.raycast_max(ray, limit))
                    );
                }
            }
        }
    }
}

#[test]
fn quantized_small_ordered_parallel_prepared_bits() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let original = MeshQuery::new(&mesh);
    let compact = Quantized::build(&original.bvh.nodes).unwrap();
    let decoded = decoded_query(&mesh, &compact);
    let rays = (0..4096)
        .map(|i| {
            let x = (i % 64) as f32 / 63.0 * 3.0 - 1.5;
            let y = (i / 64) as f32 / 63.0 * 3.0 - 1.5;
            let origin = Vec3::new(x, y, 3.0);
            (
                Ray::new(origin, Vec3::new(x * 0.01 + 0.001, y * 0.01 + 0.002, -1.0)).unwrap(),
                8.0,
            )
        })
        .collect::<Vec<_>>();
    let batch = PreparedRayBatch::new(&rays);
    let mut control = vec![None; rays.len()];
    original.raycast_prepared_projections_into(&batch, &mut control);
    #[cfg(not(target_arch = "wasm32"))]
    for workers in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut actual = vec![None; rays.len()];
        pool.install(|| decoded.raycast_prepared_projections_into(&batch.clone(), &mut actual));
        assert_eq!(
            actual.into_iter().map(projection_bits).collect::<Vec<_>>(),
            control
                .iter()
                .copied()
                .map(projection_bits)
                .collect::<Vec<_>>()
        );
    }
    for ((ray, limit), expected) in rays.iter().zip(control) {
        assert_eq!(
            projection_bits(compatible(&original, &decoded, *ray, *limit)),
            projection_bits(expected)
        );
        assert_eq!(
            rich_bits(decoded.raycast_max(*ray, *limit)),
            rich_bits(original.raycast_max(*ray, *limit))
        );
    }
    eprintln!(
        "quantized feasibility: {} nodes, {} -> {} live descriptor bytes; decoded-query test is NOT a compact runtime speed test",
        compact.nodes.len(),
        original.bvh.nodes.len() * size_of::<PackedBvhNode>(),
        compact.nodes.len() * size_of::<Node>()
    );
}

#[test]
#[ignore = "manual untimed frozen Small4096 quantized enclosure/work admission"]
fn quantized_frozen_small_work_admission() {
    // Frozen before the first work capture: same 16-bit root grid, unchanged
    // input, both slab and triangle-call inflation <=5%, no grid retuning.
    let root = std::path::PathBuf::from(std::env::var("PHOTONMESH_QUANTIZED_FIXTURES").unwrap());
    let mesh = sah_admission::load_obj(&root.join("small-input.obj"));
    let original = MeshQuery::new(&mesh);
    assert!(mesh.triangle_count() <= 4096);
    let compact = Quantized::build(&original.bvh.nodes).unwrap();
    let decoded = decoded_query(&mesh, &compact);
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fixtures/feature-matrix/small-rays.f32le");
    let raw = std::fs::read(path).unwrap();
    assert_eq!(raw.len(), 4096 * 28);
    let mut totals = [[0_usize; 4]; 2];
    let mut zeros = 0;
    for bytes in raw.chunks_exact(28) {
        let f = std::array::from_fn::<_, 7, _>(|i| {
            f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let ray = Ray::new(Vec3::new(f[0], f[1], f[2]), Vec3::new(f[3], f[4], f[5])).unwrap();
        let reference = original.raycast_projection_max(ray, f[6]);
        assert_eq!(
            projection_bits(compatible(&original, &decoded, ray, f[6])),
            projection_bits(reference)
        );
        assert_eq!(
            rich_bits(decoded.raycast_max(ray, f[6])),
            rich_bits(original.raycast_max(ray, f[6]))
        );
        for (i, query) in [&original, &decoded].into_iter().enumerate() {
            let (hit, work) = sah_admission::replay_work_count(query, ray, f[6]);
            assert_eq!(
                projection_bits(hit),
                projection_bits(query.raycast_projection_max(ray, f[6]))
            );
            for (j, value) in work.into_iter().enumerate() {
                if j == 3 {
                    totals[i][j] = totals[i][j].max(value);
                } else {
                    totals[i][j] += value;
                }
            }
            if i == 1 && hit.is_some_and(|v| v.distance == 0.0) {
                zeros += 1;
                let (_, replay) = sah_admission::replay_work_count(&original, ray, f[6]);
                for (j, value) in replay.into_iter().enumerate() {
                    if j == 3 {
                        totals[i][j] = totals[i][j].max(value);
                    } else {
                        totals[i][j] += value;
                    }
                }
            }
        }
    }
    eprintln!(
        "quantized frozen Small4096: nodes={} bytes={} original={:?} candidate-with-zero-replay={:?} zeros={zeros}; model predicate counts, NOT compiled decode or speed",
        compact.nodes.len(),
        compact.nodes.len() * size_of::<Node>(),
        totals[0],
        totals[1]
    );
    assert!(
        totals[1][0] * 100 <= totals[0][0] * 105,
        "slab inflation gate failed"
    );
    assert!(
        totals[1][2] * 100 <= totals[0][2] * 105,
        "triangle inflation gate failed"
    );
}
