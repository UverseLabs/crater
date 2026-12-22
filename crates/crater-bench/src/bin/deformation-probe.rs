//! Correctness-only, bounded HDF1 harmonic-deformation producer. No timings.
use std::fs::File;
use std::io::Read;

use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, MeshDeformationResult,
    deform_mesh,
};
use crater::{Mesh, MeshAttributes};
use serde_json::{Value, json};

struct Reader {
    bytes: Vec<u8>,
    offset: usize,
}
impl Reader {
    fn word(&mut self) -> Result<u32, String> {
        let end = self.offset.checked_add(4).ok_or("HDF1 offset overflow")?;
        let value = self.bytes.get(self.offset..end).ok_or("truncated HDF1")?;
        self.offset = end;
        Ok(u32::from_le_bytes(value.try_into().expect("four bytes")))
    }
    fn number(&mut self) -> Result<f32, String> {
        let value = f32::from_bits(self.word()?);
        if !value.is_finite() {
            return Err("nonfinite HDF1 channel".into());
        }
        Ok(value)
    }
    fn channel<const WIDTH: usize>(&mut self, count: usize) -> Result<Vec<[f32; WIDTH]>, String> {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let mut value = [0.0; WIDTH];
            for component in &mut value {
                *component = self.number()?;
            }
            values.push(value);
        }
        Ok(values)
    }
}
fn bits<const WIDTH: usize>(values: &[[f32; WIDTH]]) -> Vec<[u32; WIDTH]> {
    values.iter().map(|value| value.map(f32::to_bits)).collect()
}
fn channel_bits<const WIDTH: usize>(values: &Option<Vec<[f32; WIDTH]>>) -> Value
where
    [u32; WIDTH]: serde::Serialize,
{
    values
        .as_ref()
        .map_or(Value::Null, |values| json!(bits(values)))
}
pub(crate) struct Fixture {
    pub(crate) vertices: Vec<[f32; 3]>,
    pub(crate) triangles: Vec<[u32; 3]>,
    pub(crate) attributes: MeshAttributes,
    pub(crate) materials: Option<Vec<u32>>,
    pub(crate) handles: Vec<DeformationHandle>,
    pub(crate) free_vertices: Option<Vec<u32>>,
}
pub(crate) fn read_fixture(path: &str) -> Result<Fixture, String> {
    const MAXIMUM_BYTES: u64 = 4 * 1024 * 1024;
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|error| error.to_string())?
        .take(MAXIMUM_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() < 28 || bytes.len() as u64 > MAXIMUM_BYTES {
        return Err("HDF1 size outside bounds".into());
    }
    let mut read = Reader { bytes, offset: 0 };
    if read.word()? != u32::from_le_bytes(*b"HDF1") {
        return Err("not HDF1".into());
    }
    let vertex_count = read.word()? as usize;
    let triangle_count = read.word()? as usize;
    let handle_count = read.word()? as usize;
    let free_count = read.word()?;
    let mask = read.word()?;
    let cells = read.word()?;
    if vertex_count > 10_000
        || triangle_count > 20_000
        || handle_count == 0
        || handle_count > vertex_count
        || mask > 31
        || (free_count != u32::MAX && free_count as usize > vertex_count)
        || ![0, 8, 32].contains(&cells)
    {
        return Err("HDF1 resource or header bounds".into());
    }
    let vertices = read.channel::<3>(vertex_count)?;
    let mut triangles = Vec::with_capacity(triangle_count);
    for _ in 0..triangle_count {
        let triangle = [read.word()?, read.word()?, read.word()?];
        if triangle
            .into_iter()
            .any(|vertex| vertex as usize >= vertex_count)
        {
            return Err("invalid HDF1 face index".into());
        }
        triangles.push(triangle);
    }
    let mut taken = vec![false; vertex_count];
    let mut handles = Vec::with_capacity(handle_count);
    for _ in 0..handle_count {
        let vertex = read.word()?;
        if vertex as usize >= vertex_count || taken[vertex as usize] {
            return Err("invalid or duplicate handle".into());
        }
        taken[vertex as usize] = true;
        handles.push(DeformationHandle {
            vertex,
            target: [read.number()?, read.number()?, read.number()?],
        });
    }
    let free_vertices = if free_count == u32::MAX {
        None
    } else {
        let mut free = Vec::with_capacity(free_count as usize);
        for _ in 0..free_count {
            let vertex = read.word()?;
            if vertex as usize >= vertex_count || taken[vertex as usize] {
                return Err("invalid, duplicate or handle-overlapping free vertex".into());
            }
            taken[vertex as usize] = true;
            free.push(vertex);
        }
        Some(free)
    };
    let attributes = MeshAttributes {
        normals: if mask & 1 != 0 {
            Some(read.channel::<3>(vertex_count)?)
        } else {
            None
        },
        tangents: if mask & 2 != 0 {
            Some(read.channel::<4>(vertex_count)?)
        } else {
            None
        },
        tex_coords_0: if mask & 4 != 0 {
            Some(read.channel::<2>(vertex_count)?)
        } else {
            None
        },
        colors_0: if mask & 8 != 0 {
            Some(read.channel::<4>(vertex_count)?)
        } else {
            None
        },
    };
    let materials = if mask & 16 != 0 {
        let mut materials = Vec::with_capacity(triangle_count);
        for _ in 0..triangle_count {
            materials.push(read.word()?);
        }
        Some(materials)
    } else {
        None
    };
    if read.offset != read.bytes.len() {
        return Err("trailing HDF1 bytes".into());
    }
    Ok(Fixture {
        vertices,
        triangles,
        attributes,
        materials,
        handles,
        free_vertices,
    })
}
pub(crate) fn compute_fixture(fixture: &Fixture) -> Result<MeshDeformationResult, String> {
    let source = Mesh::new_with_attributes(
        fixture.vertices.clone(),
        fixture.triangles.clone(),
        fixture.attributes.clone(),
        fixture.materials.clone(),
    )
    .map_err(|error| error.to_string())?;
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &fixture.handles,
            free_vertices: fixture.free_vertices.as_deref(),
        },
        MeshDeformationOptions {
            maximum_iterations: 4096,
            relative_tolerance: 1.0e-12,
            absolute_tolerance: 1.0e-14,
            ..MeshDeformationOptions::default()
        },
    )
    .map_err(|error| error.to_string())?;
    if !result.report.converged {
        return Err("PhotonMesh solve did not converge".into());
    }
    Ok(result)
}
pub(crate) fn result_json(result: &MeshDeformationResult) -> Value {
    let attributes = result.mesh.attributes();
    json!({
        "schema": "photonmesh-harmonic-probe-1",
        "library": "photonmesh", "status": "ok",
        "vertices": bits(result.mesh.vertices()), "triangles": result.mesh.triangles(),
        "attributes": {
            "normals": channel_bits(&attributes.normals), "tangents": channel_bits(&attributes.tangents),
            "tex_coords_0": channel_bits(&attributes.tex_coords_0), "colors_0": channel_bits(&attributes.colors_0),
        },
        "materials": result.mesh.triangle_materials(),
        "provenance": {
            "identity_vertex_map": result.report.provenance.identity_vertex_map,
            "identity_triangle_map": result.report.provenance.identity_triangle_map,
            "handle_vertices": result.report.provenance.handle_vertices,
            "solved_free_vertices": result.report.provenance.solved_free_vertices,
        },
        "solver": { "converged": result.report.converged, "iterations": result.report.completed_iterations,
            "final_residual": result.report.final_residual_norm },
    })
}
#[allow(dead_code)] // The separate timing binary reuses the checked producer.
fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let result = if arguments.len() == 2 {
        read_fixture(&arguments[1])
            .and_then(|fixture| compute_fixture(&fixture))
            .map(|result| result_json(&result))
    } else {
        Err("usage: deformation-probe INPUT.hdf".into())
    };
    match result {
        Ok(value) => println!("{value}"),
        Err(error) => {
            println!("{}", json!({ "status": "error", "reason": error }));
            std::process::exit(1);
        }
    }
}
