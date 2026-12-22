use crater::{ComponentConnectivity, Engine, Mesh, MeshAttributes, Vec3, primitives};

#[test]
fn edge_components_split_disjoint_closed_shells_deterministically() {
    let left = primitives::cube(2.0).unwrap();
    let right = left
        .transformed(crater::Mat4::from_translation(Vec3::X * 4.0))
        .unwrap();
    let mesh = concatenate_geometry(&left, &right);

    let components = mesh.connected_components(ComponentConnectivity::Edge);
    assert_eq!(components.component_count(), 2);
    assert_eq!(components.triangle_count(0), Some(12));
    assert_eq!(components.triangle_count(1), Some(12));
    assert_eq!(components.largest_component(), 0);
    assert!(
        components.triangle_components()[..12]
            .iter()
            .all(|&label| label == 0)
    );
    assert!(
        components.triangle_components()[12..]
            .iter()
            .all(|&label| label == 1)
    );

    let split = components.split().unwrap();
    assert_eq!(split.len(), 2);
    assert!(
        split
            .iter()
            .all(|mesh| mesh.topology_report().is_closed_manifold())
    );
    assert_eq!(split[0].bounds(), left.bounds());
    assert_eq!(split[1].bounds(), right.bounds());
}

#[test]
fn vertex_connectivity_joins_point_contacts_but_edge_connectivity_does_not() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();

    assert_eq!(
        mesh.connected_components(ComponentConnectivity::Edge)
            .component_count(),
        2
    );
    assert_eq!(
        mesh.connected_components(ComponentConnectivity::Vertex)
            .component_count(),
        1
    );
}

#[test]
fn non_manifold_edge_joins_every_incident_facet() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    assert_eq!(mesh.topology_report().non_manifold_edges, 1);

    let components = mesh.connected_components(ComponentConnectivity::Edge);
    assert_eq!(components.component_count(), 1);
    assert_eq!(components.component_mesh(0).unwrap(), mesh);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_high_valence_non_manifold_bucket_is_complete_and_deterministic() {
    const FAN_TRIANGLES: usize = 4_096;
    let mut vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mut triangles = Vec::with_capacity(FAN_TRIANGLES + 1);
    for triangle in 0..FAN_TRIANGLES {
        let vertex = vertices.len() as u32;
        vertices.push([0.5, 1.0, triangle as f32 * 0.000_1]);
        triangles.push([0, 1, vertex]);
    }
    let separate = vertices.len() as u32;
    vertices.extend([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0]]);
    triangles.push([separate, separate + 1, separate + 2]);
    let mesh = Mesh::new(vertices, triangles).unwrap();

    let first = mesh.connected_components(ComponentConnectivity::Edge);
    let second = mesh.connected_components(ComponentConnectivity::Edge);
    assert_eq!(first.component_count(), 2);
    assert_eq!(first.triangle_count(0), Some(FAN_TRIANGLES));
    assert_eq!(first.triangle_count(1), Some(1));
    assert_eq!(first.triangle_components(), second.triangle_components());
}

#[test]
fn split_preserves_attributes_materials_and_source_triangle_order() {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 6]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 6]),
            tex_coords_0: Some((0..6).map(|index| [index as f32, 0.0]).collect()),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 6]),
        },
        Some(vec![7, 9]),
    )
    .unwrap();

    let split = mesh
        .connected_components(ComponentConnectivity::Edge)
        .split()
        .unwrap();
    assert_eq!(split.len(), 2);
    assert_eq!(split[0].triangle_materials(), Some(&[7][..]));
    assert_eq!(split[1].triangle_materials(), Some(&[9][..]));
    assert_eq!(split[0].attributes().normals.as_ref().unwrap().len(), 3);
    assert_eq!(
        split[1].attributes().tex_coords_0.as_ref().unwrap()[0],
        [3.0, 0.0]
    );
}

#[test]
fn degenerate_facets_are_retained_and_invalid_component_is_reported() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let components = mesh.connected_components(ComponentConnectivity::Edge);

    assert_eq!(components.component_count(), 2);
    assert_eq!(
        components
            .component_mesh(0)
            .unwrap()
            .topology_report()
            .degenerate_triangles,
        1
    );
    assert!(components.component_mesh(2).is_err());
}

#[test]
fn engine_reuses_cached_non_manifold_edge_adjacency() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 7]],
    )
    .unwrap();
    let engine = Engine::default();
    let expected = mesh.connected_components(ComponentConnectivity::Edge);
    let actual = engine.mesh_components(&mesh, ComponentConnectivity::Edge);

    assert_eq!(actual.triangle_components(), expected.triangle_components());
    assert_eq!(actual.component_count(), 2);
    let preparation = engine.prepare_mesh(&mesh);
    assert_eq!(preparation.cache_hits, 1);
}

fn concatenate_geometry(a: &Mesh, b: &Mesh) -> Mesh {
    let mut vertices = a.vertices().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend_from_slice(b.vertices());
    let mut triangles = a.triangles().to_vec();
    triangles.extend(
        b.triangles()
            .iter()
            .map(|&[x, y, z]| [x + offset, y + offset, z + offset]),
    );
    Mesh::new(vertices, triangles).unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode component-labeling A/B benchmark"]
fn benchmark_union_find_components_against_adjacency_flood_fill() {
    use std::collections::{HashMap, VecDeque};
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 1_024, 512).unwrap();
    let expected = reference_labels(&mesh);
    let actual = mesh.connected_components(ComponentConnectivity::Edge);
    assert_eq!(actual.triangle_components(), expected);

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    let engine = Engine::default();
    engine.prepare_mesh(&mesh);
    let mut cached = Vec::with_capacity(11);
    for iteration in 0..11 {
        if iteration & 1 == 0 {
            control.push(measure(|| {
                black_box(reference_labels(&mesh));
            }));
            candidate.push(measure(|| {
                black_box(mesh.connected_components(ComponentConnectivity::Edge));
            }));
            cached.push(measure(|| {
                black_box(engine.mesh_components(&mesh, ComponentConnectivity::Edge));
            }));
        } else {
            cached.push(measure(|| {
                black_box(engine.mesh_components(&mesh, ComponentConnectivity::Edge));
            }));
            candidate.push(measure(|| {
                black_box(mesh.connected_components(ComponentConnectivity::Edge));
            }));
            control.push(measure(|| {
                black_box(reference_labels(&mesh));
            }));
        }
    }
    let control_median = median(&mut control);
    let candidate_median = median(&mut candidate);
    let cached_median = median(&mut cached);
    eprintln!(
        "component A/B: triangles={} flood-fill={:.3} ms union-find={:.3} ms cached-adjacency={:.3} ms speedup={:.2}x cached-speedup={:.2}x",
        mesh.triangle_count(),
        control_median.as_secs_f64() * 1_000.0,
        candidate_median.as_secs_f64() * 1_000.0,
        cached_median.as_secs_f64() * 1_000.0,
        control_median.as_secs_f64() / candidate_median.as_secs_f64(),
        control_median.as_secs_f64() / cached_median.as_secs_f64(),
    );
    assert!(candidate_median < control_median);
    assert!(cached_median < candidate_median);

    fn reference_labels(mesh: &Mesh) -> Vec<u32> {
        let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            for (left, right) in [(a, b), (b, c), (c, a)] {
                if left != right {
                    edges
                        .entry((left.min(right), left.max(right)))
                        .or_default()
                        .push(triangle as u32);
                }
            }
        }
        let mut adjacency = vec![Vec::new(); mesh.triangle_count()];
        for incident in edges.values() {
            for &triangle in incident.iter().skip(1) {
                adjacency[incident[0] as usize].push(triangle);
                adjacency[triangle as usize].push(incident[0]);
            }
        }
        let mut labels = vec![u32::MAX; mesh.triangle_count()];
        let mut component = 0;
        for start in 0..mesh.triangle_count() as u32 {
            if labels[start as usize] != u32::MAX {
                continue;
            }
            labels[start as usize] = component;
            let mut pending = VecDeque::from([start]);
            while let Some(triangle) = pending.pop_front() {
                for &neighbor in &adjacency[triangle as usize] {
                    if labels[neighbor as usize] == u32::MAX {
                        labels[neighbor as usize] = component;
                        pending.push_back(neighbor);
                    }
                }
            }
            component += 1;
        }
        labels
    }

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    fn median(samples: &mut [Duration]) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}
