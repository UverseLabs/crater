//! Complete native PhotonMesh source-face-pair trace for the frozen CQP1
//! moving-cube or moving-sheet workload. Timings are provisional until the independent JS
//! oracle has checked every CQT1 record and MeshLib's native trace matches.
use crater::{
    CollisionBroadPhase, CollisionOptions, CollisionSearch, CoplanarContactPolicy, Mat4, Mesh,
    MeshCollider, SelfCollisionFilter, Vec3,
};
use sha2::{Digest, Sha256};
use std::{error::Error, hint::black_box, io::Write, path::Path, time::Instant};

const POSES: usize = 10_021;
const WARMUPS: usize = 20;
const CUBE_CASE: &str = "closed-rotated-indexed-cubes-proper-transverse-and-separated-moving-poses";
const SHEET_CASE: &str =
    "open-and-nonmanifold-indexed-sheets-proper-transverse-and-separated-moving-poses";

struct Fixture {
    a: Mesh,
    b: Mesh,
    poses: Vec<Vec3>,
    case: &'static str,
    schema: &'static str,
}

fn read_vertices(
    input: &[u8],
    offset: &mut usize,
    count: usize,
) -> Result<Vec<[f32; 3]>, Box<dyn Error>> {
    (0..count)
        .map(|_| {
            let point = std::array::from_fn(|axis| {
                f32::from_le_bytes(
                    input[*offset + 4 * axis..*offset + 4 * axis + 4]
                        .try_into()
                        .unwrap(),
                )
            });
            *offset += 12;
            if point.iter().any(|value| !value.is_finite()) {
                return Err("nonfinite CQP1 coordinate".into());
            }
            Ok(point)
        })
        .collect()
}

fn read_faces(
    input: &[u8],
    offset: &mut usize,
    count: usize,
    vertex_count: usize,
) -> Result<Vec<[u32; 3]>, Box<dyn Error>> {
    let faces = (0..count)
        .map(|_| {
            let face = std::array::from_fn(|axis| {
                u32::from_le_bytes(
                    input[*offset + 4 * axis..*offset + 4 * axis + 4]
                        .try_into()
                        .unwrap(),
                )
            });
            *offset += 12;
            face
        })
        .collect::<Vec<_>>();
    if faces
        .iter()
        .flatten()
        .any(|&index| index as usize >= vertex_count)
    {
        return Err("CQP1 face index out of range".into());
    }
    Ok(faces)
}

fn decode(input: &[u8]) -> Result<Fixture, Box<dyn Error>> {
    if input.len() < 24 || &input[..4] != b"CQP1" {
        return Err("invalid CQP1 header".into());
    }
    let read_u32 =
        |offset: usize| u32::from_le_bytes(input[offset..offset + 4].try_into().unwrap());
    let sizes: [usize; 5] = std::array::from_fn(|i| read_u32(4 + 4 * i) as usize);
    let [av, af, bv, bf, poses] = sizes;
    let (case, schema) = match (av, af, bv, bf, poses) {
        (8, 12, 8, 12, POSES) => (CUBE_CASE, "photonmesh-collision-moving-cube-1"),
        (160, 80, 3, 1, POSES) => (SHEET_CASE, "photonmesh-collision-moving-2"),
        _ => return Err("counts outside frozen moving-collision contracts".into()),
    };
    if input.len() != 24 + 12 * sizes.iter().sum::<usize>() {
        return Err("CQP1 byte length mismatch".into());
    }
    let mut offset = 24;
    let a_vertices = read_vertices(input, &mut offset, av)?;
    let a_faces = read_faces(input, &mut offset, af, av)?;
    let b_vertices = read_vertices(input, &mut offset, bv)?;
    let b_faces = read_faces(input, &mut offset, bf, bv)?;
    let pose_vectors = read_vertices(input, &mut offset, poses)?
        .into_iter()
        .map(Vec3::from_array)
        .collect();
    debug_assert_eq!(offset, input.len());
    Ok(Fixture {
        a: Mesh::new(a_vertices, a_faces)?,
        b: Mesh::new(b_vertices, b_faces)?,
        poses: pose_vectors,
        case,
        schema,
    })
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let pair_only = args.len() == 3 && args[2] == "--pairs-only";
    if args.len() != 2 && !pair_only {
        return Err("usage: collision-moving-native INPUT.cqp NEW_TRACE.cqt [--pairs-only]".into());
    }
    if Path::new(&args[1]).try_exists()? {
        return Err("trace output already exists".into());
    }
    let input = std::fs::read(&args[0])?;
    let prep_start = Instant::now();
    let fixture = decode(&input)?;
    let a = MeshCollider::new(&fixture.a);
    let b = MeshCollider::new(&fixture.b);
    let a_instance = a.identity();
    let preparation_ms = prep_start.elapsed().as_secs_f64() * 1000.0;
    let options = CollisionOptions {
        search: CollisionSearch::All,
        broad_phase: CollisionBroadPhase::Bvh,
        coplanar: CoplanarContactPolicy::Ignore,
        self_collision: SelfCollisionFilter::Disabled,
        absolute_tolerance: 0.0,
        relative_tolerance: 0.0,
    };
    let mut trace = Vec::with_capacity(8 + POSES * 12 * 12);
    trace.extend_from_slice(b"CQT1");
    trace.extend_from_slice(&(POSES as u32).to_le_bytes());
    let mut timings = Vec::with_capacity(POSES);
    enum QueryOutput {
        Pairs(Vec<crater::TrianglePair>),
        Rich(crater::CollisionResult),
    }
    for pose in &fixture.poses {
        let start = Instant::now();
        let b_instance = b.instance(Mat4::from_translation(black_box(*pose)))?;
        let output = if pair_only {
            QueryOutput::Pairs(black_box(
                a_instance.colliding_pairs(b_instance, black_box(options)),
            ))
        } else {
            QueryOutput::Rich(black_box(
                a_instance.collide(b_instance, black_box(options)),
            ))
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let mut pairs: Vec<(u32, u32)> = match output {
            QueryOutput::Pairs(pairs) => pairs
                .into_iter()
                .map(|p| (p.triangle_a, p.triangle_b))
                .collect(),
            QueryOutput::Rich(output) => {
                if !output.exhaustive {
                    return Err("non-exhaustive collision output".into());
                }
                output
                    .contacts
                    .into_iter()
                    .map(|contact| (contact.pair.triangle_a, contact.pair.triangle_b))
                    .collect()
            }
        };
        if pairs.len() > fixture.a.triangle_count() * fixture.b.triangle_count() {
            return Err("malformed collision output".into());
        }
        pairs.sort_unstable();
        pairs.dedup();
        trace.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
        for (a_face, b_face) in pairs {
            trace.extend_from_slice(&a_face.to_le_bytes());
            trace.extend_from_slice(&b_face.to_le_bytes());
        }
        timings.push(elapsed);
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    file.write_all(&trace)?;
    file.flush()?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "schema":fixture.schema,
            "library":"photonmesh",
            "evidence_status":"development-not-certified",
            "feature":"collision.triangle-mesh",
            "case":fixture.case,
            "timed_scope":if pair_only {"prepared-colliders-instance-transform-and-complete-pair-only-query"} else {"prepared-colliders-instance-transform-and-complete-rich-contact-query"},
            "query_variant":if pair_only {"pairs-only"} else {"rich-contacts"},
            "input_format":"CQP1-f32-indexed-meshes-and-moving-poses-v1",
            "output_format":"CQT1-complete-sorted-source-face-pairs-v1",
        "source_state":env!("CRATER_BINARY_SOURCE_STATE"),
        "build_profile":env!("CRATER_BUILD_PROFILE"),
        "build_flags":env!("CRATER_BUILD_FLAGS"),
        "input_sha256":hash(&input), "trace_sha256":hash(&trace),
        "poses":POSES, "warmup":WARMUPS, "samples":10_000,
        "exact_result_cache_hits":0,
            "one_shot_ms":timings[0], "warm_ms":&timings[WARMUPS + 1..],
            "preparation_ms":preparation_ms,
            "outputs_checked":POSES,
        }),
    )?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("collision-moving-native: {error}");
        std::process::exit(1);
    }
}
