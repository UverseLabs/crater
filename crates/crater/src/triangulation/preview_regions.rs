//! Browser region selection. Crater builds the actual constrained triangulation
//! with its existing predicates and assembles and validates the selected cells.
//! Between them the GPU propagates the directed boundary labels over the dual
//! graph. No rounded geometry or preselected triangle list crosses the bridge.
use super::*;
use std::future::Future;

type Rows = Vec<[u32; 4]>;

fn rows(n: usize) -> Result<Rows, String> {
    if n == 0 || n > 65_536 {
        return Err("GPU preview unavailable: This contour needs CPU region selection.".into());
    }
    Ok((0..n as u32).map(|i| [0, i, i, i]).collect())
}

fn edge(graph: &mut Rows, from: usize, to: usize) -> Result<(), String> {
    let slot = graph[from][1..]
        .iter_mut()
        .find(|p| **p == from as u32)
        .ok_or_else(|| "GPU preview unavailable: Invalid dual graph.".to_owned())?;
    *slot = to as u32;
    Ok(())
}

async fn labels<F, R>(graph: Rows, classify: F) -> Result<Vec<u32>, String>
where
    F: FnOnce(Vec<u32>) -> R,
    R: Future<Output = Result<Vec<u32>, String>>,
{
    let result = classify(graph.as_flattened().to_vec()).await?;
    // Failed dispatches must never be mistaken for an empty or partial domain.
    if graph.len() != result.len()
        || graph.iter().zip(&result).any(|(row, &label)| {
            label > 3 || (label & row[0]) != row[0] || row[1..].iter().any(|&id| result[id as usize] != label)
        })
    {
        return Err("GPU preview unavailable: Incomplete triangulation regions.".into());
    }
    Ok(result)
}

pub async fn contour<F, R>(polygon: &PlanarPolygon, classify: F) -> Result<PlanarTriangulation, String>
where
    F: FnOnce(Vec<u32>) -> R,
    R: Future<Output = Result<Vec<u32>, String>>,
{
    let options = PlanarTriangulationOptions::default();
    let prep = PreparedPolygon::new(polygon, &options).map_err(|e| e.to_string())?;
    let CdtRegions {
        cdt,
        marks,
        mut included,
        ..
    } = prepare_cdt_regions(&prep).map_err(|e| e.to_string())?;
    let mut graph = rows(marks.len())?;
    // Same barriers and seeds as build_cdt. The exterior face is never reachable.
    for face in cdt.inner_faces() {
        let id = face.index();
        if marks[id] == Some(false) {
            continue;
        }
        graph[id][0] = u32::from(marks[id] == Some(true));
        for e in face.adjacent_edges() {
            if let Some(other) = e.rev().face().as_inner()
                && marks[other.index()] != Some(false)
            {
                edge(&mut graph, id, other.index())?;
            }
        }
    }
    let selected = labels(graph, classify).await?;
    for face in cdt.inner_faces() {
        if marks[face.index()].is_none() && selected[face.index()] == 1 {
            included.push(face.fix());
        }
    }
    let faces = selected_cdt_faces(&prep, &cdt, included).map_err(|e| e.to_string())?;
    assemble_output(prep, faces, &options).map_err(|e| e.to_string())
}

pub async fn refine<F, R>(
    polygon: &PlanarPolygon,
    options: &PlanarRefinementOptions,
    classify: F,
) -> Result<RefinedPlanarTriangulation, String>
where
    F: FnOnce(Vec<u32>) -> R,
    R: Future<Output = Result<Vec<u32>, String>>,
{
    let plan = with_refinement(polygon, options, Ok).map_err(|e| e.to_string())?;
    let mut graph = rows(plan.raw_faces.len())?;
    let uses = refined_edge_uses(&plan.raw_faces);
    for (key, faces) in &uses {
        if faces.len() > 2 {
            return Err(
                PlanarRefinementError::InvalidOutput("the refined CDT contains a non-manifold edge")
                    .to_string(),
            );
        }
        if !plan.boundary_directions.contains_key(key) && faces.len() == 2 {
            edge(&mut graph, faces[0].face, faces[1].face)?;
            edge(&mut graph, faces[1].face, faces[0].face)?;
        }
    }
    for (key, &direction) in &plan.boundary_directions {
        let Some(adjacent) = uses.get(key) else {
            // Preserve the original first error on ambiguous or broken constraints.
            return match classify_refined_faces(&plan.raw_faces, &plan.boundary_directions) {
                Err(e) => Err(e.to_string()),
                Ok(_) => Err("GPU preview unavailable: Missing refined subsegment.".into()),
            };
        };
        for f in adjacent {
            graph[f.face][0] |= if (f.from, f.to) == direction { 1 } else { 2 };
        }
    }
    let selected = labels(graph, classify).await?;
    if selected.contains(&3) {
        return Err(PlanarRefinementError::InvalidOutput(
            "refined boundary winding assigns conflicting regions",
        )
        .to_string());
    }
    let included = selected.into_iter().map(|v| v == 1).collect();
    assemble_refined_output(plan, included, options).map_err(|e| e.to_string())
}
