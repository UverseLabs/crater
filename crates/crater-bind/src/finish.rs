//! Repair to the end: what [`MeshHandle::repair`] leaves open is closed, too.
use crate::host::Value;
use crate::reports::{self, Input, Source};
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
pub fn finish(source: &MeshHandle, first: RepairedMesh, all: bool) -> Result<Repaired> {
    let done = seal(first, all)?;
    if reports::on() {
        let vertices = reports::inverse(&done.vertex_outputs, done.mesh.mesh().vertex_count());
        let triangles = done.triangle_sources.clone();
        let from = Source::of_vertices(source.mesh(), triangles, vertices);
        reports::source(Some(from));
    }
    Ok(done)
}

fn numbers(list: &[i32]) -> Vec<u32> {
    list.iter().map(|&i| i as u32).collect()
}

fn seal(mut first: RepairedMesh, all: bool) -> Result<Repaired> {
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
    if reports::on() {
        let vertices = reports::inverse(&done.vertex_outputs, done.mesh.mesh().vertex_count());
        let input = Input::of(numbers(&done.triangle_sources), numbers(&vertices));
        reports::note(&sealed, vec![input]);
    }
    let steps = reports::count();
    done.holes_filled += sealed.holes as u32;
    done.triangles_removed += sealed.removed as u32;
    let Some(mesh) = &sealed.mesh else {
        return Err(err(
            "nothing is left after the repair: the mesh is flat or empty",
        ));
    };
    // Faces that could not agree before may do so now.
    let mut again = MeshHandle::from_mesh(mesh.clone()).repair(true, None, &Value::NULL)?;
    done.triangles_flipped += again.triangles_flipped;
    // Where each step got its triangles and put the vertices, back to back.
    let whole = |found: Option<&Option<u32>>| found.copied().flatten().map_or(-1, |i| i as i32);
    let through = |list: &[i32], i: i32| usize::try_from(i).map_or(-1, |i| list[i]);
    let count = sealed.triangle_sources.len();
    let closed = (0..count).map(|t| whole(sealed.triangle_sources.get(t)));
    let closed: Vec<_> = closed.map(|t| through(&done.triangle_sources, t)).collect();
    for v in &mut done.vertex_outputs {
        *v = usize::try_from(*v).map_or(-1, |v| whole(sealed.vertex_outputs.get(v)));
    }
    if reports::on() {
        let vertices = reports::inverse(&done.vertex_outputs, mesh.vertex_count());
        let input = Input::of(numbers(&closed), numbers(&vertices));
        reports::meant(steps, &[input]);
    }
    let middle = std::mem::take(&mut again.triangle_sources);
    done.triangle_sources = middle.into_iter().map(|t| through(&closed, t)).collect();
    for v in &mut done.vertex_outputs {
        *v = through(&again.vertex_outputs, *v);
    }
    done.mesh = again.take().ok_or_else(|| err("the repair has no mesh"))?;
    done.closed = done.mesh.faults()? == 0;
    Ok(done)
}
