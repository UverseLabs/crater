//! Fresh indexed-triangle-to-crease-edge development screen. Not matrix evidence.
use crater::Mesh;
use crater::features::{
    FeatureEdgeClass, MeshFeatureOptions, extract_crease_edges, extract_mesh_features,
};
use std::hint::black_box;
use std::time::Instant;

const CUBE_FACES: [[u32; 3]; 12] = [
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
const CUBE_POINTS: [[f32; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];
const CUBE_CREASES: [[u32; 2]; 12] = [
    [0, 1],
    [0, 3],
    [0, 4],
    [1, 2],
    [1, 5],
    [2, 3],
    [2, 6],
    [3, 7],
    [4, 5],
    [4, 7],
    [5, 6],
    [6, 7],
];

struct Fixture {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    expected: Vec<[u32; 2]>,
}

struct Measurement {
    elapsed_ms: f64,
    captured_edges: Option<Vec<[u32; 2]>>,
}

fn fixture(cubes: u32) -> Fixture {
    let mut vertices = Vec::with_capacity(cubes as usize * 8);
    let mut triangles = Vec::with_capacity(cubes as usize * 12);
    let mut expected = Vec::with_capacity(cubes as usize * 12);
    for cube in 0..cubes {
        let base = cube * 8;
        vertices.extend(CUBE_POINTS.map(|mut point| {
            point[0] += cube as f32 * 4.0;
            point
        }));
        triangles.extend(CUBE_FACES.map(|face| face.map(|index| index + base)));
        expected.extend(CUBE_CREASES.map(|edge| edge.map(|index| index + base)));
    }
    Fixture {
        vertices,
        triangles,
        expected,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: feature-crease-screen 1|64|1024 SAMPLES full|compact".into());
    }
    let cubes: u32 = args[0].parse()?;
    let samples: usize = args[1].parse()?;
    let mode = args[2].as_str();
    if !matches!(mode, "full" | "compact") {
        return Err("mode must be full or compact".into());
    }
    if !matches!(cubes, 1 | 64 | 1024) || !(1..=10_000).contains(&samples) {
        return Err("cubes must be 1, 64 or 1024 and samples must be 1..10000".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let Fixture {
        vertices,
        triangles,
        expected,
    } = fixture(cubes);
    let options = MeshFeatureOptions::default();
    let measure = |capture: bool| -> Result<Measurement, Box<dyn std::error::Error>> {
        let start = Instant::now();
        let mesh = Mesh::new(black_box(vertices.clone()), black_box(triangles.clone()))?;
        let (edges, topology_valid): (Vec<[u32; 2]>, bool) = if mode == "compact" {
            (
                extract_crease_edges(black_box(&mesh), black_box(options.crease_angle_radians))?,
                true,
            )
        } else {
            let features = extract_mesh_features(black_box(&mesh), black_box(options))?;
            let edges = features
                .edges
                .iter()
                .filter(|edge| edge.class == FeatureEdgeClass::Crease)
                .map(|edge| edge.source_vertices)
                .collect();
            let topology_valid = features.summary.boundary_edges == 0
                && features.summary.non_manifold_edges == 0
                && features.summary.orientation_conflict_edges == 0
                && features.summary.manifold_smooth_edges == cubes as usize * 6;
            (edges, topology_valid)
        };
        drop(mesh);
        black_box(&edges);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if edges != expected || !topology_valid {
            return Err("feature output differs from the independent cube-edge oracle".into());
        }
        Ok(Measurement {
            elapsed_ms,
            captured_edges: capture.then_some(edges),
        })
    };
    let Measurement {
        elapsed_ms: one_shot_ms,
        captured_edges: captured_output_edges,
    } = measure(true)?;
    for _ in 0..20 {
        measure(false)?;
    }
    let mut warm_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        warm_ms.push(measure(false)?.elapsed_ms);
    }
    println!(
        "{}",
        serde_json::json!({
            "schema":"photonmesh-crease-screen-2",
            "evidence_status":"development-not-certified",
            "library":"photonmesh",
            "mode":mode,
            "source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "cubes":cubes,"source_vertices":cubes*8,"source_faces":cubes*12,
            "captured_input_vertices":vertices,"captured_input_triangles":triangles,
            "captured_output_edges":captured_output_edges,
            "crease_edges":expected.len(),"samples":samples,"warmup":20,
            "outputs_checked":samples+21,"one_shot_ms":one_shot_ms,"warm_ms":warm_ms,
            "timed_scope":if mode == "compact" {
                "fresh mesh construction, compact crease extraction"
            } else {
                "fresh mesh construction, full feature extraction, canonical crease projection"
            }
        })
    );
    Ok(())
}
