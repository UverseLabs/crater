//! Untimed source-only draft; root may integrate as a crater-bench binary.
//! No timing, prepared reuse, caching, geometry repair, or native provenance claim.
use crater::convex::{ConvexHull3dGeometry, InputPointDisposition};
use crater::minkowski::{
    ConvexMinkowskiOperation, ConvexMinkowskiOptions, ConvexMinkowskiResult,
    convex_minkowski_points,
};
use serde_json::{Value, json};
use std::error::Error;
use std::fs::File;
use std::hint::black_box;
use std::io::{Read, Write};

const MAX_BYTES: u64 = 128 * 1024;
const MAX_POINTS: usize = 4096;
const MAX_PAIRS: usize = 1_048_576;

struct Input {
    left_bits: Vec<[u32; 3]>,
    right_bits: Vec<[u32; 3]>,
}
struct Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}
impl Reader<'_> {
    fn tag(&mut self, wanted: &[u8]) -> Result<(), Box<dyn Error>> {
        let end = self
            .cursor
            .checked_add(wanted.len())
            .ok_or("MIP1 cursor overflow")?;
        if self.bytes.get(self.cursor..end) != Some(wanted) {
            return Err("invalid or truncated MIP1 tag".into());
        }
        self.cursor = end;
        Ok(())
    }
    fn u32(&mut self) -> Result<u32, Box<dyn Error>> {
        let end = self.cursor.checked_add(4).ok_or("MIP1 cursor overflow")?;
        let raw: [u8; 4] = self
            .bytes
            .get(self.cursor..end)
            .ok_or("truncated MIP1 u32")?
            .try_into()?;
        self.cursor = end;
        Ok(u32::from_le_bytes(raw))
    }
    fn points(&mut self, tag: &[u8]) -> Result<Vec<[u32; 3]>, Box<dyn Error>> {
        self.tag(tag)?;
        let count = self.u32()? as usize;
        if count > MAX_POINTS {
            return Err("MIP1 operand point limit".into());
        }
        if self.bytes.len() - self.cursor < count * 12 {
            return Err("truncated MIP1 points".into());
        }
        let mut points = Vec::with_capacity(count);
        for _ in 0..count {
            let mut point = [0; 3];
            for bits in &mut point {
                *bits = self.u32()?;
                if !f32::from_bits(*bits).is_finite() {
                    return Err("nonfinite MIP1 point".into());
                }
            }
            points.push(point);
        }
        Ok(points)
    }
}
fn decode(path: &str) -> Result<Input, Box<dyn Error>> {
    let file = File::open(path)?;
    if file.metadata()?.len() > MAX_BYTES {
        return Err("MIP1 byte limit".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("MIP1 byte limit".into());
    }
    let mut reader = Reader {
        bytes: &bytes,
        cursor: 0,
    };
    reader.tag(b"MIP1")?;
    if reader.u32()? != 1 {
        return Err("unsupported MIP1 version".into());
    }
    if reader.u32()? != 0 {
        return Err("MIP1 supports sum only".into());
    }
    let left_bits = reader.points(b"LPTS")?;
    let right_bits = reader.points(b"RPTS")?;
    reader.tag(b"END1")?;
    if reader.cursor != bytes.len() {
        return Err("trailing MIP1 bytes".into());
    }
    if left_bits
        .len()
        .checked_mul(right_bits.len())
        .ok_or("MIP1 pair overflow")?
        > MAX_PAIRS
    {
        return Err("MIP1 candidate pair limit".into());
    }
    Ok(Input {
        left_bits,
        right_bits,
    })
}
fn f32_rows<const WIDTH: usize>(rows: &[[f32; WIDTH]]) -> Vec<[u32; WIDTH]> {
    rows.iter().map(|point| point.map(f32::to_bits)).collect()
}
fn result_fields(result: &ConvexMinkowskiResult) -> Value {
    let hull = &result.candidate_hull;
    let geometry_kind = match &hull.geometry {
        ConvexHull3dGeometry::Empty => "empty",
        ConvexHull3dGeometry::Point(_) => "point",
        ConvexHull3dGeometry::Segment(_) => "segment",
        ConvexHull3dGeometry::Planar(_) => "planar",
        ConvexHull3dGeometry::Solid(_) => "solid",
    };
    let vertices_bits = f32_rows(hull.vertices());
    let triangles = hull
        .mesh()
        .map(|mesh| mesh.triangles().to_vec())
        .unwrap_or_default();
    let attributes = hull
        .mesh()
        .map(|mesh| {
            let a = mesh.attributes();
            json!({
                "normals": a.normals.as_ref().map(|v| f32_rows(v)),
                "tangents": a.tangents.as_ref().map(|v| f32_rows(v)),
                "tex_coords_0": a.tex_coords_0.as_ref().map(|v| f32_rows(v)),
                "colors_0": a.colors_0.as_ref().map(|v| f32_rows(v)),
            })
        })
        .unwrap_or_else(
            || json!({"normals": null, "tangents": null, "tex_coords_0": null, "colors_0": null}),
        );
    let materials = hull
        .mesh()
        .and_then(|mesh| mesh.triangle_materials())
        .map(|values| values.to_vec());
    let dispositions = hull
        .input_disposition
        .iter()
        .map(|value| match value {
            InputPointDisposition::HullVertex(vertex) => {
                json!({"kind": "hull-vertex", "vertex": vertex})
            }
            InputPointDisposition::NotHullVertex => json!({"kind": "not-hull-vertex"}),
            InputPointDisposition::DuplicateOf(index) => {
                json!({"kind": "duplicate-of", "index": index})
            }
            InputPointDisposition::IgnoredNonFinite => json!({"kind": "ignored-nonfinite"}),
        })
        .collect::<Vec<_>>();
    let facets = hull
        .facets
        .iter()
        .map(|facet| {
            json!({
                "vertices": facet.vertices, "source_points": facet.source_points,
                "triangles": [facet.triangles.start, facet.triangles.end],
            })
        })
        .collect::<Vec<_>>();
    let provenance = result
        .vertex_provenance
        .iter()
        .map(|vertex| {
            json!({
                "output_vertex": vertex.output_vertex,
                "source_pairs": vertex.source_pairs.iter().map(|pair| json!({
                    "left_point": pair.left_point, "right_point": pair.right_point,
                })).collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "mesh": {"vertices_bits": vertices_bits, "triangles": triangles},
        "attributes": attributes, "materials": materials,
        "candidate_hull": {
            "dimension": format!("{:?}", hull.dimension()), "geometry_kind": geometry_kind,
            "vertices_bits": vertices_bits, "vertex_sources": hull.vertex_sources,
            "input_disposition": dispositions, "facets": facets, "triangle_facets": hull.triangle_facets,
            "planar_normal_bits": hull.planar_normal.map(|normal| normal.map(|value| format!("{:016x}", value.to_bits()))),
        },
        "vertex_provenance": provenance,
        "source_pair_count": result.source_pair_count,
        "candidate_pair_count": result.candidate_pair_count,
        "unique_candidate_count": result.unique_candidate_count,
    })
}
fn emit(input: &Input, repeat: u32) -> Result<(), Box<dyn Error>> {
    // Fresh owned source buffers AND public unprepared operation on every call.
    let left = input
        .left_bits
        .iter()
        .map(|point| point.map(f32::from_bits))
        .collect::<Vec<_>>();
    let right = input
        .right_bits
        .iter()
        .map(|point| point.map(f32::from_bits))
        .collect::<Vec<_>>();
    let result = black_box(convex_minkowski_points(
        black_box(&left),
        black_box(&right),
        ConvexMinkowskiOperation::Sum,
        ConvexMinkowskiOptions::default(),
    ));
    let mut record = json!({
        "schema": "minkowski-capability-output-1", "library": "photonmesh", "library_revision": null,
        "source_state": env!("CRATER_BINARY_SOURCE_STATE"),
        "build_profile": env!("CRATER_BUILD_PROFILE"), "build_flags": env!("CRATER_BUILD_FLAGS"),
        "operation": "sum", "timed": false, "result_cache_hits": 0, "repeat": repeat,
        "input": {"left_bits": input.left_bits, "right_bits": input.right_bits},
    });
    match result {
        Ok(result) => {
            // Black-box the complete actual owned result before serialization;
            // retain every public hull/provenance/count field, not only geometry.
            let fields = result_fields(black_box(&result));
            record["status"] = json!("ok");
            record["message"] = json!("");
            for (key, value) in fields
                .as_object()
                .ok_or("result fields are not an object")?
            {
                record[key] = value.clone();
            }
        }
        Err(error) => {
            record["status"] = json!("operation-error");
            record["message"] = json!(error.to_string());
            record["error_debug"] = json!(format!("{error:?}"));
        }
    }
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &record)?;
    stdout.write_all(b"\n")?;
    Ok(())
}
fn run() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args().collect::<Vec<_>>();
    if arguments.len() != 2 {
        return Err("usage: photon-minkowski-capability-probe INPUT.mip".into());
    }
    let input = decode(&arguments[1])?;
    for repeat in 0..3 {
        emit(&input, repeat)?;
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        println!(
            "{}",
            json!({"schema": "minkowski-capability-error-1", "library": "photonmesh",
            "timed": false, "message": error.to_string()})
        );
        std::process::exit(2);
    }
}
