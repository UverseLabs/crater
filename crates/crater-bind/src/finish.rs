//! Repair to the end: what [`MeshHandle::repair`] leaves open is closed, too.
use crate::host::Value;
use crate::{MeshHandle, RepairedMesh, Result, err};

/// A repaired mesh and what happened to it.
pub struct Repaired {
    pub mesh: MeshHandle,
    pub closed: bool,
    pub holes_filled: u32,
    pub triangles_removed: u32,
    pub triangles_flipped: u32,
    /// For every triangle the one of the input, -1 in a filled hole.
    pub triangle_sources: Vec<i32>,
    /// For every input vertex its new number, -1 when it is gone.
    pub vertex_outputs: Vec<i32>,
}

/// With `all`, holes of any shape are closed, and not only flat ones.
pub fn finish(mut first: RepairedMesh, all: bool) -> Result<Repaired> {
    let mesh = first.take().ok_or_else(|| err("the repair has no mesh"))?;
    let mut done = Repaired {
        closed: mesh.faults()? == 0,
        mesh,
        holes_filled: first.holes_filled,
        triangles_removed: first.triangles_removed,
        triangles_flipped: first.triangles_flipped,
        triangle_sources: std::mem::take(&mut first.triangle_sources),
        vertex_outputs: std::mem::take(&mut first.vertex_outputs),
    };
    if !all || done.closed {
        return Ok(done);
    }
    let sealed = crater::close_mesh(done.mesh.mesh()).map_err(err)?;
    done.holes_filled += sealed.holes as u32;
    done.triangles_removed += sealed.removed as u32;
    let Some(mesh) = sealed.mesh else {
        return Err(err(
            "nothing is left after the repair: the mesh is flat or empty",
        ));
    };
    // Faces that could not agree before may do so now.
    let mut again = MeshHandle::from_mesh(mesh).repair(true, None, &Value::NULL)?;
    done.triangles_flipped += again.triangles_flipped;
    // Where each step got its triangles and put the vertices, back to back.
    let whole = |found: Option<&Option<u32>>| found.copied().flatten().map_or(-1, |i| i as i32);
    let through = |list: &[i32], i: i32| usize::try_from(i).map_or(-1, |i| list[i]);
    let middle = std::mem::take(&mut again.triangle_sources);
    done.triangle_sources = middle
        .into_iter()
        .map(|t| usize::try_from(t).map_or(-1, |t| whole(sealed.triangle_sources.get(t))))
        .map(|t| through(&done.triangle_sources, t))
        .collect();
    for v in &mut done.vertex_outputs {
        let closed = usize::try_from(*v).map_or(-1, |v| whole(sealed.vertex_outputs.get(v)));
        *v = through(&again.vertex_outputs, closed);
    }
    done.mesh = again.take().ok_or_else(|| err("the repair has no mesh"))?;
    done.closed = done.mesh.faults()? == 0;
    Ok(done)
}
