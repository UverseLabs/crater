use std::io::Cursor;

use crater::{MeshQuery, MeshQueryUpdateKind, PreparedRayBatch, RefittableMeshQuery};
use crater_bench::refit_fixtures::fixture;
use crater_bench::refit_workload::{
    HitReader, HitWriter, RecordedHit, WorkloadReader, write_input_header, write_updates,
};
use sha2::{Digest, Sha256};

fn input_bytes(name: &str) -> Vec<u8> {
    let fixture = fixture(name).unwrap();
    let mut bytes = Vec::new();
    write_input_header(
        &mut bytes,
        &fixture.mesh,
        &fixture.rays,
        fixture.frames.len() as u32,
    )
    .unwrap();
    for frame in fixture.frames {
        write_updates(&mut bytes, &frame).unwrap();
    }
    bytes
}

fn consume(bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = WorkloadReader::new(Cursor::new(bytes))?;
    let mut edits = Vec::new();
    while reader.next_updates(&mut edits)? {}
    reader.finish()?;
    Ok(())
}

#[test]
fn streams_preserve_analytic_manifold_and_soup_motion_across_rebuilds_and_refits() {
    let mut saw_refit = false;
    let mut saw_rebuild = false;
    for name in ["box", "box-padded", "soup", "soup-padded", "endpoints"] {
        let fixture = fixture(name).unwrap();
        let bytes = input_bytes(name);
        if matches!(name, "box" | "soup") {
            assert_eq!(bytes.len(), 772);
        }
        let mut reader = WorkloadReader::new(Cursor::new(&bytes)).unwrap();
        assert_eq!(reader.mesh.vertices(), fixture.mesh.vertices());
        assert_eq!(reader.mesh.triangles(), fixture.mesh.triangles());
        let mut query = RefittableMeshQuery::new(&reader.mesh).unwrap();
        let mut edits = Vec::new();
        let mut output = Vec::new();
        let mut writer =
            HitWriter::new(&mut output, reader.frame_count, reader.rays.len() as u32).unwrap();
        let prepared = PreparedRayBatch::new(&reader.rays);
        let mut projections = Vec::new();
        let mut frame = 0;
        while reader.next_updates(&mut edits).unwrap() {
            assert_eq!(edits, fixture.frames[frame]);
            let update = query.update_vertices(&edits).unwrap();
            saw_refit |= update.kind == MeshQueryUpdateKind::Refit;
            saw_rebuild |= update.kind == MeshQueryUpdateKind::Rebuild;
            if name.starts_with("soup") && frame == 5 {
                assert_eq!(update.kind, MeshQueryUpdateKind::PositionsOnly);
            }
            let mut hits = Vec::new();
            query.raycast_max_batch_into(&reader.rays, &mut hits);
            query.raycast_prepared_projections_into(&prepared, &mut projections);
            assert_eq!(
                projections.iter().copied().map(RecordedHit::from).collect::<Vec<_>>(),
                hits.iter().copied().map(RecordedHit::from).collect::<Vec<_>>()
            );
            let fresh = crater::Mesh::new(
                query.positions().to_vec(),
                fixture.mesh.triangles().to_vec(),
            )
            .unwrap();
            let rebuilt = MeshQuery::new(&fresh);
            assert_eq!(hits, rebuilt.raycast_max_batch(&reader.rays));
            // Cross the public parallel-batch threshold independently of the
            // tiny file's analytical ray count. These repetitions are tests,
            // never claimed as unique-ray performance evidence.
            let parallel_rays = reader
                .rays
                .iter()
                .copied()
                .cycle()
                .take(1024)
                .collect::<Vec<_>>();
            let parallel_hits = query.raycast_max_batch(&parallel_rays);
            let mut parallel_projections = Vec::new();
            query.raycast_prepared_projections_into(
                &PreparedRayBatch::new(&parallel_rays),
                &mut parallel_projections,
            );
            assert_eq!(
                parallel_projections
                    .into_iter()
                    .map(RecordedHit::from)
                    .collect::<Vec<_>>(),
                parallel_hits
                    .iter()
                    .copied()
                    .map(RecordedHit::from)
                    .collect::<Vec<_>>()
            );
            for (index, hit) in parallel_hits.iter().enumerate() {
                assert_eq!(*hit, hits[index % hits.len()]);
            }
            let recorded = hits
                .iter()
                .copied()
                .map(RecordedHit::from)
                .collect::<Vec<_>>();
            for (index, hit) in recorded.iter().enumerate() {
                assert_eq!(
                    exhaustive_distance(&fresh, fixture.rays[index]),
                    fixture.distances[frame][index],
                    "independent exhaustive oracle: {name}, frame {frame}, ray {index}"
                );
                assert_eq!(
                    hit.hit,
                    fixture.distances[frame][index].is_some(),
                    "{name} frame {frame} ray {index}"
                );
                if let Some(distance) = fixture.distances[frame][index] {
                    assert_eq!(hit.distance, distance, "{name} frame {frame} ray {index}");
                    let ray = fixture.rays[index].0;
                    assert_eq!(
                        hit.position,
                        (ray.origin() + ray.direction() * distance).to_array()
                    );
                }
            }
            writer.frame(&recorded).unwrap();
            frame += 1;
        }
        assert_eq!(frame, fixture.frames.len());
        assert_eq!(
            reader.finish().unwrap(),
            format!("{:x}", Sha256::digest(&bytes))
        );
        let hash = writer.finish().unwrap();
        assert_eq!(hash, format!("{:x}", Sha256::digest(&output)));
        let mut replay = HitReader::new(Cursor::new(&output)).unwrap();
        let mut hits = Vec::new();
        for expected in fixture.distances {
            assert!(replay.frame(&mut hits).unwrap());
            assert_eq!(
                hits.iter()
                    .map(|hit| hit.hit.then_some(hit.distance))
                    .collect::<Vec<_>>(),
                expected
            );
        }
        assert!(!replay.frame(&mut hits).unwrap());
        replay.finish().unwrap();
    }
    assert!(
        saw_refit && saw_rebuild,
        "default native refit and rebuild paths must both execute"
    );
}

// Independent f64 Moller-Trumbore scan for these exactly representable,
// axis-ray fixtures. No library BVH, ray kernel, solid winding, or tolerances.
fn exhaustive_distance(mesh: &crater::Mesh, query: (crater::Ray, f32)) -> Option<f32> {
    let (ray, bound) = query;
    let origin = ray.origin().to_array().map(f64::from);
    let direction = ray.direction().to_array().map(f64::from);
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut closest = None::<f64>;
    for face in mesh.triangles() {
        let [a, b, c] = face.map(|id| mesh.vertices()[id as usize].map(f64::from));
        let edge1 = sub(b, a);
        let edge2 = sub(c, a);
        let p = cross(direction, edge2);
        let determinant = dot(edge1, p);
        if determinant == 0.0 {
            continue;
        }
        let tvec = sub(origin, a);
        let u = dot(tvec, p) / determinant;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cross(tvec, edge1);
        let v = dot(direction, q) / determinant;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let distance = dot(edge2, q) / determinant;
        if distance >= 0.0
            && distance <= f64::from(bound)
            && closest.is_none_or(|best| distance < best)
        {
            closest = Some(distance);
        }
    }
    closest.map(|distance| distance as f32)
}

#[test]
fn refit_stream_rejects_every_truncation_and_trailing_bytes() {
    let bytes = input_bytes("box");
    for length in 0..bytes.len() {
        assert!(consume(&bytes[..length]).is_err(), "truncation {length}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(consume(&extra).is_err());
    assert!(consume(&bytes).is_ok());
}

#[test]
fn refit_stream_rejects_corrupted_counts_coordinates_rays_and_edits() {
    let bytes = input_bytes("box");
    let first_ray = 24 + 8 * 12 + 12 * 12;
    let first_frame = first_ray + 6 * 28;
    let cases = [
        (0, 0),
        (8, 0),
        (8, u32::MAX),
        (12, 0),
        (16, 0),
        (20, 2),
        (20, 10003),
        (24, f32::NAN.to_bits()),
        (24, f32::INFINITY.to_bits()),
        (24 + 8 * 12, 8),
        (first_ray, f32::NEG_INFINITY.to_bits()),
        (first_ray + 20, 0),
        (first_ray + 20, (-2.0_f32).to_bits()),
        (first_ray + 24, 0),
        (first_ray + 24, (-1.0_f32).to_bits()),
        (first_ray + 28 + 24, 4.0_f32.to_bits()),
        (first_frame, 0),
        (first_frame, u32::MAX),
        (first_frame + 4, 8),
        (first_frame + 4 + 16, 4), // duplicate ID within this frame
        (first_frame + 8, f32::NAN.to_bits()),
    ];
    for (offset, value) in cases {
        let mut corrupt = bytes.clone();
        corrupt[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(
            consume(&corrupt).is_err(),
            "offset {offset}, value {value:x}"
        );
    }
    let mut no_op = bytes.clone();
    no_op[first_frame + 16..first_frame + 20].copy_from_slice(&1.0_f32.to_le_bytes());
    assert!(consume(&no_op).is_err());
    // A signed-zero-only edit does not become a moving-pose sample.
    let mut signed_zero = no_op;
    signed_zero[first_frame + 8..first_frame + 12].copy_from_slice(&(-0.0_f32).to_le_bytes());
    assert!(consume(&signed_zero).is_err());
}

#[test]
fn hit_stream_enforces_order_dimensions_finite_hits_and_complete_consumption() {
    let hit = RecordedHit {
        hit: true,
        distance: 1.,
        position: [0., 0., 1.],
    };
    let mut bytes = Vec::new();
    let mut writer = HitWriter::new(&mut bytes, 3, 1).unwrap();
    assert!(writer.frame(&[]).is_err());
    assert!(
        writer
            .frame(&[RecordedHit {
                distance: f32::NAN,
                ..hit
            }])
            .is_err()
    );
    assert!(writer.frame(&[RecordedHit { hit: false, ..hit }]).is_err());
    for _ in 0..3 {
        writer.frame(&[hit]).unwrap();
    }
    assert!(writer.frame(&[hit]).is_err());
    writer.finish().unwrap();
    let consume = |data: &[u8]| -> Result<(), Box<dyn std::error::Error>> {
        let mut reader = HitReader::new(Cursor::new(data))?;
        let mut output = Vec::new();
        while reader.frame(&mut output)? {}
        reader.finish()?;
        Ok(())
    };
    for len in 0..bytes.len() {
        assert!(consume(&bytes[..len]).is_err());
    }
    for (offset, value) in [
        (16, 1_u32),
        (20, 2),
        (24, f32::INFINITY.to_bits()),
        (28, f32::NAN.to_bits()),
    ] {
        let mut corrupt = bytes.clone();
        corrupt[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(consume(&corrupt).is_err());
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(consume(&trailing).is_err());
    assert!(consume(&bytes).is_ok());
}
