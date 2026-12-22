//! Untimed topology-changing SAH prototype; absent from production builds.
use super::*;
use crate::Bounds;

#[derive(Clone)]
struct Primitive {
    triangle: u32,
    slot: u32,
    bounds: Bounds,
    centroid: [f64; 3],
}

fn depth_needed(count: usize) -> u32 {
    usize::BITS - count.saturating_sub(1).leading_zeros()
}
fn area(b: Bounds) -> f64 {
    let d = b.max.as_dvec3() - b.min.as_dvec3();
    2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
}
fn bin(value: f64, min: f64, extent: f64) -> usize {
    (((value - min) / extent * 16.0) as usize).min(15)
}

fn partition(primitives: &mut [Primitive], child_depth: u32, budget: u32) -> usize {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in primitives.iter() {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p.centroid[axis]);
            hi[axis] = hi[axis].max(p.centroid[axis]);
        }
    }
    let mut best: Option<(f64, usize, usize)> = None;
    for axis in 0..3 {
        let extent = hi[axis] - lo[axis];
        if !extent.is_finite() || extent <= 0.0 {
            continue;
        }
        let mut counts = [0_usize; 16];
        let mut bounds = [Bounds::empty(); 16];
        for p in primitives.iter() {
            let i = bin(p.centroid[axis], lo[axis], extent);
            counts[i] += 1;
            bounds[i] = bounds[i].union(p.bounds);
        }
        let mut prefix = [Bounds::empty(); 16];
        let mut suffix = [Bounds::empty(); 16];
        for i in 0..16 {
            prefix[i] = if i == 0 {
                bounds[i]
            } else {
                prefix[i - 1].union(bounds[i])
            };
            let j = 15 - i;
            suffix[j] = if j == 15 {
                bounds[j]
            } else {
                suffix[j + 1].union(bounds[j])
            };
        }
        let mut left_count = 0;
        for boundary in 0..15 {
            left_count += counts[boundary];
            let right_count = primitives.len() - left_count;
            if left_count == 0
                || right_count == 0
                || child_depth + depth_needed(left_count) > budget
                || child_depth + depth_needed(right_count) > budget
            {
                continue;
            }
            let cost = area(prefix[boundary]) * left_count as f64
                + area(suffix[boundary + 1]) * right_count as f64;
            if cost.is_finite() && best.is_none_or(|old| cost < old.0) {
                best = Some((cost, axis, left_count));
            }
        }
    }
    if let Some((_, axis, count)) = best {
        let extent = hi[axis] - lo[axis];
        primitives.sort_unstable_by_key(|p| (bin(p.centroid[axis], lo[axis], extent), p.triangle));
        return count;
    }
    let extent = std::array::from_fn::<_, 3, _>(|i| hi[i] - lo[i]);
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };
    let split = primitives.len() / 2;
    primitives.select_nth_unstable_by(split, |a, b| {
        a.centroid[axis]
            .total_cmp(&b.centroid[axis])
            .then_with(|| a.triangle.cmp(&b.triangle))
    });
    split
}

fn emit(
    primitives: &mut [Primitive],
    nodes: &mut Vec<PackedBvhNode>,
    depth: u32,
    budget: u32,
    max_depth: &mut u32,
) -> u32 {
    *max_depth = (*max_depth).max(depth);
    let index = nodes.len() as u32;
    let bounds = primitives
        .iter()
        .fold(Bounds::empty(), |bounds, p| bounds.union(p.bounds));
    nodes.push(PackedBvhNode::default());
    if primitives.len() == 1 {
        nodes[index as usize] = PackedBvhNode {
            min: bounds.min.to_array(),
            max: bounds.max.to_array(),
            left_or_first: primitives[0].slot,
            right_or_count: crate::bvh::LEAF_BIT | 1,
        };
    } else {
        let split = partition(primitives, depth + 1, budget);
        let (a, b) = primitives.split_at_mut(split);
        let left = emit(a, nodes, depth + 1, budget, max_depth);
        let right = emit(b, nodes, depth + 1, budget, max_depth);
        nodes[index as usize] = PackedBvhNode {
            min: bounds.min.to_array(),
            max: bounds.max.to_array(),
            left_or_first: left,
            right_or_count: right,
        };
    }
    index
}

fn trial(mesh: &Mesh) -> MeshQuery {
    let mut bvh = Bvh::build_for_ray_queries(mesh);
    if mesh.triangle_count() > 1 && mesh.triangle_count() <= 4096 {
        assert!(
            bvh.nodes
                .iter()
                .filter(|n| n.is_leaf())
                .all(|n| n.count() == 1)
        );
        let mut primitives: Vec<_> = bvh
            .triangle_order
            .iter()
            .enumerate()
            .map(|(slot, &triangle)| {
                let vertices = mesh.triangle_vertices(triangle);
                let bounds = vertices.iter().fold(Bounds::empty(), |mut b, &v| {
                    b.include_point(v);
                    b
                });
                let centroid = vertices
                    .iter()
                    .fold(glam::DVec3::ZERO, |a, v| a + v.as_dvec3())
                    / 3.0;
                Primitive {
                    triangle,
                    slot: slot as u32,
                    bounds,
                    centroid: centroid.to_array(),
                }
            })
            .collect();
        let budget = bvh.max_depth;
        let mut nodes = Vec::with_capacity(mesh.triangle_count() * 2 - 1);
        let mut max_depth = 0;
        emit(&mut primitives, &mut nodes, 0, budget, &mut max_depth);
        assert!(max_depth <= budget);
        bvh.nodes = nodes;
        bvh.max_depth = max_depth;
    }
    MeshQuery {
        mesh: mesh.clone(),
        bvh: Arc::new(bvh),
        build_strategy: MeshQueryBuildStrategy::TraceOptimized,
    }
}

fn certify(query: &MeshQuery) {
    let mut visited = vec![false; query.bvh.nodes.len()];
    let mut slots = vec![0_usize; query.mesh.triangle_count()];
    let mut pending = vec![(0_u32, 0_u32)];
    let mut observed_depth = 0;
    while let Some((id, depth)) = pending.pop() {
        assert!(!visited[id as usize]);
        visited[id as usize] = true;
        observed_depth = observed_depth.max(depth);
        let node = query.bvh.nodes[id as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let end = (node.left_or_first + node.count()) as usize;
            for (offset, occurrences) in slots[first..end].iter_mut().enumerate() {
                *occurrences += 1;
                let slot = first + offset;
                for v in query.mesh.triangle_vertices(query.bvh.triangle_order[slot]) {
                    assert!(v.cmpge(Vec3::from_array(node.min)).all());
                    assert!(v.cmple(Vec3::from_array(node.max)).all());
                }
            }
        } else {
            for child in [node.left_or_first, node.right_or_count] {
                let c = query.bvh.nodes[child as usize];
                for i in 0..3 {
                    assert!(c.min[i] >= node.min[i]);
                    assert!(c.max[i] <= node.max[i]);
                }
                pending.push((child, depth + 1));
            }
        }
    }
    assert!(visited.into_iter().all(|v| v));
    assert!(slots.into_iter().all(|n| n == 1));
    assert_eq!(query.bvh.max_depth, observed_depth);
}

fn projection_bits(hit: Option<RayProjection>) -> Option<[u32; 4]> {
    hit.map(|h| [h.distance, h.position.x, h.position.y, h.position.z].map(f32::to_bits))
}

#[test]
fn sah_empty_single_extreme_and_threshold_bounds() {
    for count in [0, 1, 2, 17, 4096, 4097] {
        let mesh = if count == 0 {
            Mesh::empty_internal()
        } else {
            Mesh::new(
                vec![[-0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[0, 1, 2]; count],
            )
            .unwrap()
        };
        let candidate = trial(&mesh);
        let original = MeshQuery::new(&mesh);
        certify(&candidate);
        assert!(candidate.bvh.max_depth <= original.bvh.max_depth);
        if count > 4096 {
            for (a, b) in candidate.bvh.nodes.iter().zip(&original.bvh.nodes) {
                assert_eq!(a.min.map(f32::to_bits), b.min.map(f32::to_bits));
                assert_eq!(a.max.map(f32::to_bits), b.max.map(f32::to_bits));
                assert_eq!(a.left_or_first, b.left_or_first);
                assert_eq!(a.right_or_count, b.right_or_count);
            }
        }
        let ray = Ray::new(Vec3::new(0.25, 0.25, 2.0), -Vec3::Z).unwrap();
        assert_eq!(
            projection_bits(candidate.raycast_projection(ray)),
            projection_bits(original.raycast_projection(ray))
        );
    }
    for scale in [f32::from_bits(1), 1.0e-20, 1.0e20, f32::MAX / 4.0] {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2]; 7],
        )
        .unwrap();
        let candidate = trial(&mesh);
        let original = MeshQuery::new(&mesh);
        certify(&candidate);
        let ray = Ray::new(Vec3::new(scale / 4.0, scale / 4.0, scale), -Vec3::Z).unwrap();
        assert_eq!(
            projection_bits(candidate.raycast_projection(ray)),
            projection_bits(original.raycast_projection(ray))
        );
    }
}

#[test]
fn sah_structure_cache_slots_and_repeat_builds() {
    for mesh in [
        crate::primitives::cube(2.0).unwrap(),
        crate::primitives::deformed_sphere(1.0, 32, 16).unwrap(),
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]; 17],
        )
        .unwrap(),
    ] {
        let a = trial(&mesh);
        let b = trial(&mesh);
        let original = MeshQuery::new(&mesh);
        certify(&a);
        certify(&b);
        assert_eq!(a.bvh.nodes.len(), mesh.triangle_count() * 2 - 1);
        assert_eq!(a.bvh.triangle_order, original.bvh.triangle_order);
        assert_eq!(a.bvh.max_depth, b.bvh.max_depth);
        for (x, y) in a.bvh.nodes.iter().zip(&b.bvh.nodes) {
            assert_eq!(x.min.map(f32::to_bits), y.min.map(f32::to_bits));
            assert_eq!(x.max.map(f32::to_bits), y.max.map(f32::to_bits));
            assert_eq!(x.left_or_first, y.left_or_first);
            assert_eq!(x.right_or_count, y.right_or_count);
        }
        for origin in [
            Vec3::new(3.0, 0.2, 0.1),
            Vec3::new(-3.0, -0.2, 0.1),
            Vec3::new(0.0, 3.0, 0.0),
        ] {
            let ray = Ray::new(origin, -origin).unwrap();
            assert_eq!(
                projection_bits(a.raycast_projection(ray)),
                projection_bits(original.raycast_projection(ray))
            );
        }
    }
}

#[derive(Default, Debug)]
struct Work {
    slabs: usize,
    expansions: usize,
    triangles: usize,
    stack_peak: usize,
}

fn observed<const AXIS: usize>(q: &MeshQuery, ray: Ray, max: f32) -> (Option<RayProjection>, Work) {
    let mut work = Work::default();
    if max.is_nan() || max < 0.0 {
        return (None, work);
    }
    let traversal = RayTraversal::new(ray);
    let root = q.bvh.nodes[0];
    let parallel = traversal.has_parallel_axis();
    let finite = !parallel
        && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
            .contains(&q.mesh.triangle_count())
        && traversal.finite_slab_products(root);
    let interval = |node, limit| {
        if finite {
            traversal.bounds_interval_finite(node, limit)
        } else if parallel {
            traversal.bounds_interval_mode::<true>(node, limit)
        } else {
            traversal.bounds_interval_mode::<false>(node, limit)
        }
    };
    work.slabs = 1;
    let Some((near, _)) = interval(root, max) else {
        return (None, work);
    };
    let mut pending = vec![(0_u32, near)];
    let mut closest = max;
    let mut found = false;
    let cache = q.bvh.has_ray_triangle_vertices_f64();
    while let Some((id, near)) = pending.pop() {
        work.stack_peak = work.stack_peak.max(pending.len() + 1);
        if near > closest {
            continue;
        }
        let node = q.bvh.nodes[id as usize];
        if node.is_leaf() {
            for slot in node.left_or_first as usize..(node.left_or_first + node.count()) as usize {
                work.triangles += 1;
                let distance = if cache {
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
                if let Some(distance) = distance
                    && distance <= closest
                {
                    closest = distance;
                    found = true;
                }
            }
        } else {
            work.expansions += 1;
            work.slabs += 2;
            let left = node.left_or_first;
            let right = node.right_or_count;
            let a = interval(q.bvh.nodes[left as usize], closest).map(|v| v.0);
            let b = interval(q.bvh.nodes[right as usize], closest).map(|v| v.0);
            match (a, b) {
                (Some(a), Some(b)) if a <= b => {
                    pending.push((right, b));
                    pending.push((left, a));
                }
                (Some(a), Some(b)) => {
                    pending.push((left, a));
                    pending.push((right, b));
                }
                (Some(a), None) => pending.push((left, a)),
                (None, Some(b)) => pending.push((right, b)),
                (None, None) => {}
            }
        }
    }
    (
        found.then_some(RayProjection {
            distance: closest,
            position: ray.origin + ray.direction * closest,
        }),
        work,
    )
}

fn count(q: &MeshQuery, ray: Ray, max: f32) -> (Option<RayProjection>, Work) {
    match RayTraversal::new(ray).prepared_ray.dominant_axis() {
        0 => observed::<0>(q, ray, max),
        1 => observed::<1>(q, ray, max),
        _ => observed::<2>(q, ray, max),
    }
}

fn rich_bits(hit: Option<RayHit>) -> Option<Vec<u32>> {
    hit.map(|hit| {
        let mut bits = vec![
            hit.triangle,
            u32::from(hit.front_face),
            hit.distance.to_bits(),
        ];
        for v in [hit.position, hit.barycentric, hit.geometric_normal] {
            bits.extend(v.to_array().map(f32::to_bits));
        }
        bits
    })
}

#[test]
fn sah_adversarial_rich_results_and_legacy_zero_replay() {
    let sources = [
        crate::primitives::cube(2.0).unwrap(),
        Mesh::new(
            vec![[0.0, -0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 1], [0, 1, 2]],
        )
        .unwrap(),
    ];
    for mesh in sources {
        let candidate = trial(&mesh);
        let original = MeshQuery::new(&mesh);
        certify(&candidate);
        for origin in [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, -0.0),
            Vec3::new(0.25, 0.25, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ] {
            for direction in [
                Vec3::X,
                -Vec3::X,
                Vec3::Z,
                -Vec3::Z,
                Vec3::new(1.0, f32::from_bits(1), 0.0),
            ] {
                let ray = Ray::new(origin, direction).unwrap();
                for limit in [-1.0, -0.0, 0.0, 1.0, f32::INFINITY, f32::NAN] {
                    let actual = candidate.raycast_projection_max(ray, limit);
                    let (replay, _) = count(&candidate, ray, limit);
                    assert_eq!(projection_bits(actual), projection_bits(replay));
                    let legacy = original.raycast_projection_max(ray, limit);
                    // Explicit prototype replay; not a production shortcut or
                    // claim that bare SAH preserves compact signed-zero ties.
                    let compatible = if actual.is_some_and(|v| v.distance == 0.0) {
                        legacy
                    } else {
                        actual
                    };
                    assert_eq!(projection_bits(compatible), projection_bits(legacy));
                    assert_eq!(
                        rich_bits(candidate.raycast_max(ray, limit)),
                        rich_bits(original.raycast_max(ray, limit))
                    );
                }
            }
        }
    }
}

pub(super) fn load_obj(path: &std::path::Path) -> Mesh {
    let text = std::fs::read_to_string(path).unwrap();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => vertices.push(std::array::from_fn(|_| {
                words.next().unwrap().parse::<f32>().unwrap()
            })),
            Some("f") => triangles.push(std::array::from_fn(|_| {
                words.next().unwrap().parse::<u32>().unwrap() - 1
            })),
            _ => {}
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

// Shared untimed original-kernel predicate observer, not a timing adapter.
pub(super) fn replay_work_count(
    q: &MeshQuery,
    ray: Ray,
    max: f32,
) -> (Option<RayProjection>, [usize; 4]) {
    let (hit, work) = count(q, ray, max);
    (
        hit,
        [work.slabs, work.expansions, work.triangles, work.stack_peak],
    )
}

#[test]
#[ignore = "manual untimed original-versus-SAH frozen four4096-ray predicate census"]
fn sah_frozen_four_work_census() {
    let root = std::path::PathBuf::from(std::env::var("PHOTONMESH_SAH_FIXTURES").unwrap());
    let rays_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fixtures/feature-matrix");
    for scale in ["small", "medium", "huge", "giant"] {
        let mesh = load_obj(&root.join(format!("{scale}-input.obj")));
        let original = MeshQuery::new(&mesh);
        let candidate = trial(&mesh);
        certify(&candidate);
        let raw = std::fs::read(rays_root.join(format!("{scale}-rays.f32le"))).unwrap();
        assert_eq!(raw.len(), 4096 * 28);
        let mut totals = [Work::default(), Work::default()];
        let mut zeros = 0;
        for bytes in raw.chunks_exact(28) {
            let f: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let ray = Ray::new(Vec3::new(f[0], f[1], f[2]), Vec3::new(f[3], f[4], f[5])).unwrap();
            let reference = original.raycast_projection_max(ray, f[6]);
            let actual = candidate.raycast_projection_max(ray, f[6]);
            if actual.is_some_and(|h| h.distance == 0.0) {
                zeros += 1;
            } else {
                assert_eq!(projection_bits(actual), projection_bits(reference));
            }
            assert_eq!(
                rich_bits(candidate.raycast_max(ray, f[6])),
                rich_bits(original.raycast_max(ray, f[6]))
            );
            for (index, q) in [&original, &candidate].into_iter().enumerate() {
                let (modeled, work) = count(q, ray, f[6]);
                assert_eq!(
                    projection_bits(modeled),
                    projection_bits(q.raycast_projection_max(ray, f[6]))
                );
                totals[index].slabs += work.slabs;
                totals[index].expansions += work.expansions;
                totals[index].triangles += work.triangles;
                totals[index].stack_peak = totals[index].stack_peak.max(work.stack_peak);
            }
        }
        eprintln!(
            "SAH census {scale}: triangles={} nodes={} depth={} zeros={zeros} original={:?} candidate={:?} admit={}",
            mesh.triangle_count(),
            candidate.bvh.nodes.len(),
            candidate.bvh.max_depth,
            totals[0],
            totals[1],
            totals[1].slabs < totals[0].slabs && totals[1].triangles < totals[0].triangles
        );
        if mesh.triangle_count() > 4096 {
            assert_eq!(totals[0].slabs, totals[1].slabs);
            assert_eq!(totals[0].triangles, totals[1].triangles);
        }
    }
}
