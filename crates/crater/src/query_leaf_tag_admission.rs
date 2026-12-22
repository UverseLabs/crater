//! Untimed tagged-pending feasibility model. No production dispatch or speed claim.
use super::*;

const LEAF: u32 = 1 << 31;

fn supported(nodes: &[PackedBvhNode]) -> bool {
    !nodes.is_empty()
        && nodes.len() < LEAF as usize
        && nodes.iter().all(|node| {
            if node.is_leaf() {
                node.count() == 1 && node.left_or_first < LEAF
            } else {
                node.left_or_first < nodes.len() as u32 && node.right_or_count < nodes.len() as u32
            }
        })
}

fn payload(index: u32, node: PackedBvhNode) -> u32 {
    if node.is_leaf() {
        LEAF | node.left_or_first
    } else {
        index
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Work {
    slabs: usize,
    internal: usize,
    triangles: usize,
    peak: usize,
    popped_leaf_loads: usize,
    encodes: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Trace {
    // The extra original ID is diagnostic-only, not proposed runtime storage.
    pops: Vec<(u32, u32, bool)>,
    triangles: Vec<(usize, Option<u32>)>,
}

fn replay<const TAGGED: bool, const AXIS: usize>(
    q: &MeshQuery,
    ray: Ray,
    limit: f32,
) -> (Option<RayProjection>, Trace, Work) {
    let mut trace = Trace::default();
    let mut work = Work::default();
    if limit.is_nan() || limit < 0.0 {
        return (None, trace, work);
    }
    if TAGGED {
        assert!(supported(&q.bvh.nodes));
    }
    let traversal = RayTraversal::new(ray);
    let root = q.bvh.nodes[0];
    let parallel = traversal.has_parallel_axis();
    let finite = !parallel
        && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
            .contains(&q.mesh.triangle_count())
        && traversal.finite_slab_products(root);
    let interval = |node, max| {
        if finite {
            traversal.bounds_interval_finite(node, max)
        } else if parallel {
            traversal.bounds_interval_mode::<true>(node, max)
        } else {
            traversal.bounds_interval_mode::<false>(node, max)
        }
    };
    work.slabs = 1;
    let Some((near, _)) = interval(root, limit) else {
        return (None, trace, work);
    };
    let root_payload = if TAGGED {
        work.encodes += 1;
        payload(0, root)
    } else {
        0
    };
    let mut stack = vec![(root_payload, near, 0_u32)];
    let mut closest = limit;
    let mut found = false;
    while let Some((pending, near, original_id)) = stack.pop() {
        work.peak = work.peak.max(stack.len() + 1);
        let pruned = near > closest;
        trace.pops.push((original_id, near.to_bits(), pruned));
        if pruned {
            continue;
        }
        let range = if TAGGED && pending & LEAF != 0 {
            let first = (pending & !LEAF) as usize;
            first..first + 1
        } else {
            let node = q.bvh.nodes[pending as usize];
            if node.is_leaf() {
                work.popped_leaf_loads += 1;
                let first = node.left_or_first as usize;
                first..first + node.count() as usize
            } else {
                work.internal += 1;
                work.slabs += 2;
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_node = q.bvh.nodes[left as usize];
                let right_node = q.bvh.nodes[right as usize];
                let a = interval(left_node, closest).map(|v| v.0);
                let b = interval(right_node, closest).map(|v| v.0);
                let mut push = |id, child, near| {
                    let key = if TAGGED {
                        work.encodes += 1;
                        payload(id, child)
                    } else {
                        id
                    };
                    stack.push((key, near, id));
                };
                match (a, b) {
                    (Some(a), Some(b)) if a <= b => {
                        push(right, right_node, b);
                        push(left, left_node, a);
                    }
                    (Some(a), Some(b)) => {
                        push(left, left_node, a);
                        push(right, right_node, b);
                    }
                    (Some(a), None) => push(left, left_node, a),
                    (None, Some(b)) => push(right, right_node, b),
                    (None, None) => {}
                }
                continue;
            }
        };
        for slot in range {
            work.triangles += 1;
            let distance = if q.bvh.has_ray_triangle_vertices_f64() {
                q.bvh
                    .intersect_ray_triangle_distance_prepared_axis_f64::<AXIS>(
                        slot,
                        traversal.prepared_ray,
                    )
            } else {
                q.bvh.intersect_ray_triangle_distance_prepared_axis::<AXIS>(
                    &q.mesh,
                    slot,
                    traversal.prepared_ray,
                )
            };
            trace.triangles.push((slot, distance.map(f32::to_bits)));
            if let Some(distance) = distance
                && distance <= closest
            {
                closest = distance;
                found = true;
            }
        }
    }
    (
        found.then_some(RayProjection {
            distance: closest,
            position: ray.origin + ray.direction * closest,
        }),
        trace,
        work,
    )
}

fn run<const TAGGED: bool>(
    q: &MeshQuery,
    ray: Ray,
    limit: f32,
) -> (Option<RayProjection>, Trace, Work) {
    match RayTraversal::new(ray).prepared_ray.dominant_axis() {
        0 => replay::<TAGGED, 0>(q, ray, limit),
        1 => replay::<TAGGED, 1>(q, ray, limit),
        _ => replay::<TAGGED, 2>(q, ray, limit),
    }
}

fn bits(hit: Option<RayProjection>) -> Option<[u32; 4]> {
    hit.map(|v| {
        [
            v.distance.to_bits(),
            v.position.x.to_bits(),
            v.position.y.to_bits(),
            v.position.z.to_bits(),
        ]
    })
}

fn compare(q: &MeshQuery, ray: Ray, limit: f32) -> [Work; 2] {
    let (control, ct, cw) = run::<false>(q, ray, limit);
    let (tagged, tt, tw) = run::<true>(q, ray, limit);
    assert_eq!(bits(control), bits(q.raycast_projection_max(ray, limit)));
    assert_eq!(bits(tagged), bits(control));
    assert_eq!(
        tt, ct,
        "pop/prune/triangle arithmetic order must be identical"
    );
    assert_eq!(tw.slabs, cw.slabs);
    assert_eq!(tw.internal, cw.internal);
    assert_eq!(tw.triangles, cw.triangles);
    assert_eq!(tw.peak, cw.peak);
    assert_eq!(tw.popped_leaf_loads, 0);
    [cw, tw]
}

#[test]
fn tag_layout_admission_and_root_leaf() {
    assert_eq!(size_of::<(u32, f32)>(), 8);
    assert!(!supported(&[]));
    assert!(!supported(
        &MeshQuery::new(&Mesh::empty_internal()).bvh.nodes
    ));
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let query = MeshQuery::new(&mesh);
    assert!(supported(&query.bvh.nodes));
    assert_eq!(payload(0, query.bvh.nodes[0]), LEAF);
    let work = compare(
        &query,
        Ray::new(Vec3::new(0.25, 0.25, 1.0), -Vec3::Z).unwrap(),
        2.0,
    );
    assert_eq!(work[0].popped_leaf_loads, 1);
    assert_eq!(work[1].encodes, 1);
    let cube = crate::primitives::cube(2.0).unwrap();
    assert!(!supported(
        &MeshQuery::new_with_strategy(&cube, MeshQueryBuildStrategy::FastBuild)
            .bvh
            .nodes
    ));
    let mut bad = query.bvh.nodes.clone();
    bad[0].left_or_first = LEAF;
    assert!(!supported(&bad));
    bad[0].left_or_first = 0;
    bad[0].right_or_count = LEAF | 2;
    assert!(!supported(&bad));
}

#[test]
fn tag_exact_limits_ties_degenerates_and_extremes() {
    for scale in [f32::from_bits(1), 1.0e-20, 1.0, 1.0e20, f32::MAX / 4.0] {
        let mesh = Mesh::new(
            vec![[0.0, -0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2], [0, 2, 1], [0, 1, 2], [0, 0, 1]],
        )
        .unwrap();
        let q = MeshQuery::new(&mesh);
        assert!(supported(&q.bvh.nodes));
        for origin in [Vec3::ZERO, Vec3::new(scale / 4.0, scale / 4.0, scale)] {
            for direction in [
                Vec3::Z,
                -Vec3::Z,
                Vec3::X,
                Vec3::new(1.0, f32::from_bits(1), -0.0),
            ] {
                let ray = Ray::new(origin, direction).unwrap();
                for limit in [-1.0, -0.0, 0.0, scale, f32::INFINITY, f32::NAN] {
                    compare(&q, ray, limit);
                }
            }
        }
    }
}

#[test]
fn tag_builder_threshold_and_uncached_model() {
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for count in [4096, 4097] {
        let mesh = Mesh::new(vertices.clone(), vec![[0, 1, 2]; count]).unwrap();
        let q = MeshQuery::new(&mesh);
        assert_eq!(supported(&q.bvh.nodes), count == 4096);
    }
    let mesh = crate::primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let mut q = MeshQuery::new(&mesh);
    // Immutable alternative without the f64 vertex cache, same leaf-one tree.
    q.bvh = Arc::new(Bvh::build_for_queries(&mesh));
    assert!(supported(&q.bvh.nodes));
    assert!(!q.bvh.has_ray_triangle_vertices_f64());
    compare(
        &q,
        Ray::new(Vec3::new(0.2, 0.1, 3.0), -Vec3::Z).unwrap(),
        8.0,
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tag_ordered_parallel_model_bits() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let q = MeshQuery::new(&mesh);
    let rays = (0..4096)
        .map(|i| {
            let x = (i % 64) as f32 / 63.0 * 3.0 - 1.5;
            let y = (i / 64) as f32 / 63.0 * 3.0 - 1.5;
            (
                Ray::new(
                    Vec3::new(x, y, 3.0),
                    Vec3::new(x * 0.01 + 0.001, y * 0.01 + 0.002, -1.0),
                )
                .unwrap(),
                8.0,
            )
        })
        .collect::<Vec<_>>();
    let batch = PreparedRayBatch::new(&rays);
    let mut reference = vec![None; rays.len()];
    q.raycast_prepared_projections_into(&batch, &mut reference);
    let expected = reference.into_iter().map(bits).collect::<Vec<_>>();
    for workers in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            rays.par_iter()
                .map(|&(ray, limit)| {
                    compare(&q, ray, limit);
                    bits(run::<true>(&q, ray, limit).0)
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(actual, expected);
    }
}

#[test]
#[ignore = "manual untimed frozen Small4096 tagged-pending work census"]
fn tag_frozen_small_exact_trace_and_work() {
    let root = std::path::PathBuf::from(std::env::var("PHOTONMESH_LEAF_TAG_FIXTURES").unwrap());
    let mesh = sah_admission::load_obj(&root.join("small-input.obj"));
    let q = MeshQuery::new(&mesh);
    assert_eq!(mesh.triangle_count(), 960);
    assert!(supported(&q.bvh.nodes));
    let raw = std::fs::read(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/fixtures/feature-matrix/small-rays.f32le"),
    )
    .unwrap();
    assert_eq!(raw.len(), 4096 * 28);
    let mut total = [Work::default(), Work::default()];
    for bytes in raw.chunks_exact(28) {
        let f = std::array::from_fn::<_, 7, _>(|i| {
            f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let ray = Ray::new(Vec3::new(f[0], f[1], f[2]), Vec3::new(f[3], f[4], f[5])).unwrap();
        for (sum, work) in total.iter_mut().zip(compare(&q, ray, f[6])) {
            sum.slabs += work.slabs;
            sum.internal += work.internal;
            sum.triangles += work.triangles;
            sum.peak = sum.peak.max(work.peak);
            sum.popped_leaf_loads += work.popped_leaf_loads;
            sum.encodes += work.encodes;
        }
    }
    assert!(total[0].popped_leaf_loads > 0);
    assert!(total[1].encodes > total[0].popped_leaf_loads);
    eprintln!(
        "leaf-tag Small4096: control={:?}; tagged={:?}; untimed model, NOT compiled speed or full parallel admission",
        total[0], total[1]
    );
}
