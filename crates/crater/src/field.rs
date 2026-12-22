use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::bvh::Bvh;
use crate::engine::{BooleanOperation, FillRule, PreparedInstance};
use crate::fast_hash::{U64Map, u64_map_with_capacity, unordered_edge_key};
use crate::{Bounds, Error, Mesh, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridSpec {
    pub dimensions: [u32; 3],
    pub bounds: Bounds,
    pub step: Vec3,
}

impl GridSpec {
    pub fn sample_count(self) -> usize {
        self.dimensions
            .into_iter()
            .map(|dimension| dimension as usize)
            .product()
    }

    pub fn cell_count(self) -> usize {
        self.dimensions
            .into_iter()
            .map(|dimension| dimension.saturating_sub(1) as usize)
            .product()
    }

    pub fn cell_word_count(self) -> usize {
        self.cell_count().div_ceil(u32::BITS as usize)
    }

    pub fn position(self, linear_index: usize) -> Vec3 {
        let [width, height, _] = self.dimensions;
        let index = linear_index as u32;
        let x = index % width;
        let y = (index / width) % height;
        let z = index / (width * height);
        self.bounds.min + Vec3::new(x as f32, y as f32, z as f32) * self.step
    }
}

pub(crate) fn make_grid(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    operation: BooleanOperation,
    resolution: u32,
) -> Option<GridSpec> {
    let base = match operation {
        BooleanOperation::Union => a.world_bounds.union(b.world_bounds),
        BooleanOperation::Difference => a.world_bounds,
        BooleanOperation::Intersection => a.world_bounds.intersection(b.world_bounds)?,
    };
    Some(make_bounds_grid(base, resolution))
}

pub(crate) fn make_bounds_grid(base: Bounds, resolution: u32) -> GridSpec {
    let extent = base.extent();
    let longest = extent.max_element().max(1.0e-5);
    let cell = longest / (resolution.saturating_sub(5).max(3) as f32);
    // A non-integral padding factor prevents lattice planes from repeatedly
    // landing exactly on axis-aligned source faces. Those zero-distance ties
    // amplify CPU/GPU floating-point drift during sign classification.
    let bounds = base.expanded(cell * 2.25);
    let padded_extent = bounds.extent();
    let dimensions = [resolution; 3];
    let divisor = Vec3::splat((resolution - 1) as f32);
    GridSpec {
        dimensions,
        bounds,
        step: padded_extent / divisor,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn evaluate_parallel(
    grid: GridSpec,
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    fill_a: FillRule,
    fill_b: FillRule,
    operation: BooleanOperation,
    pool: &rayon::ThreadPool,
) -> Vec<f32> {
    let mut field = vec![0.0; grid.sample_count()];
    pool.install(|| {
        field
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, output)| {
                let point = grid.position(index);
                let a_distance = sample_instance(a, point, fill_a);
                let b_distance = sample_instance(b, point, fill_b);
                *output = combine(operation, a_distance, b_distance);
            });
    });
    field
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn evaluate(
    grid: GridSpec,
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    fill_a: FillRule,
    fill_b: FillRule,
    operation: BooleanOperation,
) -> Vec<f32> {
    (0..grid.sample_count())
        .map(|index| {
            let point = grid.position(index);
            let a_distance = sample_instance(a, point, fill_a);
            let b_distance = sample_instance(b, point, fill_b);
            combine(operation, a_distance, b_distance)
        })
        .collect()
}

pub(crate) fn combine(operation: BooleanOperation, a: f32, b: f32) -> f32 {
    match operation {
        BooleanOperation::Union => a.min(b),
        BooleanOperation::Difference => a.max(-b),
        BooleanOperation::Intersection => a.max(b),
    }
}

fn sample_instance(instance: &PreparedInstance<'_>, world_point: Vec3, fill: FillRule) -> f32 {
    let local_point = instance.local_from_world.transform_point3(world_point);
    let distance = instance.prepared.bvh.signed_distance(
        instance.prepared.mesh,
        local_point,
        matches!(fill, FillRule::EvenOdd),
    );
    distance * instance.uniform_scale
}

pub(crate) fn extract_surface(field: &[f32], grid: GridSpec) -> Result<Mesh> {
    let Some((epsilon, surface_hint)) = extraction_parameters(field, grid)? else {
        return Ok(Mesh::empty_internal());
    };
    extract_surface_all_cells(field, grid, epsilon, surface_hint)
}

pub(crate) fn extract_surface_masked(
    field: &[f32],
    active_cells: &[u32],
    grid: GridSpec,
) -> Result<Mesh> {
    let Some((epsilon, surface_hint)) = masked_extraction_parameters(field, active_cells, grid)?
    else {
        return Ok(Mesh::empty_internal());
    };
    extract_surface_set_cells(field, active_cells, grid, epsilon, surface_hint)
}

#[cfg(test)]
fn active_cell_indices(active_cells: &[u32], grid: GridSpec) -> Result<Vec<u32>> {
    if active_cells.len() != grid.cell_word_count() {
        return Err(Error::InvalidOutput(format!(
            "active-cell mask has {} words, expected {}",
            active_cells.len(),
            grid.cell_word_count()
        )));
    }
    SetBitIndices::new(active_cells, 0, grid.cell_count())
        .map(|index| {
            u32::try_from(index)
                .map_err(|_| Error::InvalidOutput("active cell index exceeds u32::MAX".to_owned()))
        })
        .collect()
}

/// The eight raw scalar-field samples for one active grid cell, ordered like
/// [`cube_corner_ids`]. Copying raw samples keeps CPU interpolation bit-exact
/// while making resident readback proportional to surface area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceCellSample {
    pub distances: [f32; 8],
}

pub(crate) fn assemble_surface_cells(
    active_indices: &[u32],
    samples: &[SurfaceCellSample],
    grid: GridSpec,
) -> Result<Mesh> {
    let Some((epsilon, surface_hint)) =
        surface_cell_assembly_parameters(active_indices, samples, grid)?
    else {
        return Ok(Mesh::empty_internal());
    };
    let [width, height, _] = grid.dimensions;
    build_surface(surface_hint, |output| {
        for (&cell_index, sample) in active_indices.iter().zip(samples) {
            let [x, y, z] = cell_coordinates(cell_index as usize, width, height);
            polygonize_surface_cell_sample(x, y, z, sample, grid, epsilon, output)?;
        }
        Ok(())
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn assemble_surface_cells_parallel(
    active_indices: &[u32],
    samples: &[SurfaceCellSample],
    grid: GridSpec,
    pool: &rayon::ThreadPool,
) -> Result<Mesh> {
    if pool.current_num_threads() <= 1 {
        return assemble_surface_cells(active_indices, samples, grid);
    }
    let Some((epsilon, surface_hint)) =
        surface_cell_assembly_parameters(active_indices, samples, grid)?
    else {
        return Ok(Mesh::empty_internal());
    };
    let [width, height, depth] = grid.dimensions;
    let cells_per_layer = (width - 1) as usize * (height - 1) as usize;
    let layers = pool.install(|| {
        (0..depth - 1)
            .into_par_iter()
            .map(|z| {
                let first_cell = z as usize * cells_per_layer;
                let last_cell = first_cell + cells_per_layer;
                let first = active_indices.partition_point(|&index| (index as usize) < first_cell);
                let last = active_indices.partition_point(|&index| (index as usize) < last_cell);
                let layer_hint = (width as usize).saturating_mul(16);
                build_fragment(layer_hint, |output| {
                    for (&cell_index, sample) in active_indices[first..last]
                        .iter()
                        .zip(&samples[first..last])
                    {
                        let [x, y, cell_z] = cell_coordinates(cell_index as usize, width, height);
                        debug_assert_eq!(cell_z, z);
                        polygonize_surface_cell_sample(x, y, z, sample, grid, epsilon, output)?;
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>()
    });
    let fragments = layers.into_iter().collect::<Result<Vec<_>>>()?;
    assemble_fragments(fragments, surface_hint)
}

fn surface_cell_assembly_parameters(
    active_indices: &[u32],
    samples: &[SurfaceCellSample],
    grid: GridSpec,
) -> Result<Option<(f32, usize)>> {
    if samples.len() != active_indices.len() {
        return Err(Error::InvalidOutput(format!(
            "surface-cell stream has {} samples, expected {}",
            samples.len(),
            active_indices.len()
        )));
    }
    for pair in active_indices.windows(2) {
        if pair[0] >= pair[1] {
            return Err(Error::InvalidOutput(
                "active surface cells are not strictly increasing".to_owned(),
            ));
        }
    }
    if active_indices
        .last()
        .is_some_and(|&index| index as usize >= grid.cell_count())
    {
        return Err(Error::InvalidOutput(
            "active surface cell lies outside the extraction grid".to_owned(),
        ));
    }
    if samples
        .iter()
        .flat_map(|sample| sample.distances)
        .any(|distance| !distance.is_finite())
    {
        return Err(Error::InvalidOutput(
            "surface-cell stream contains a non-finite field sample".to_owned(),
        ));
    }
    if active_indices.is_empty() {
        return Ok(None);
    }
    let epsilon = extraction_layout_parameters(grid).0;
    let surface_hint = active_indices.len().saturating_mul(4);
    Ok(Some((epsilon, surface_hint)))
}

fn extract_surface_all_cells(
    field: &[f32],
    grid: GridSpec,
    epsilon: f32,
    surface_hint: usize,
) -> Result<Mesh> {
    let [width, height, depth] = grid.dimensions;
    build_surface(surface_hint, |output| {
        for z in 0..depth - 1 {
            for y in 0..height - 1 {
                for x in 0..width - 1 {
                    polygonize_cell(field, grid, x, y, z, epsilon, output)?;
                }
            }
        }
        Ok(())
    })
}

fn extract_surface_set_cells(
    field: &[f32],
    active_cells: &[u32],
    grid: GridSpec,
    epsilon: f32,
    surface_hint: usize,
) -> Result<Mesh> {
    let [width, height, _] = grid.dimensions;
    build_surface(surface_hint, |output| {
        for cell_index in SetBitIndices::new(active_cells, 0, grid.cell_count()) {
            let [x, y, z] = cell_coordinates(cell_index, width, height);
            polygonize_cell(field, grid, x, y, z, epsilon, output)?;
        }
        Ok(())
    })
}

fn build_surface(
    surface_hint: usize,
    visit: impl FnOnce(&mut SurfaceOutput<'_>) -> Result<()>,
) -> Result<Mesh> {
    let mut edge_vertices = u64_map_with_capacity(surface_hint);
    let mut vertices = Vec::with_capacity(surface_hint);
    let mut triangles = Vec::with_capacity(surface_hint.saturating_mul(2));
    visit(&mut SurfaceOutput {
        edge_vertices: &mut edge_vertices,
        edge_keys: None,
        vertices: &mut vertices,
        triangles: &mut triangles,
    })?;
    surface_mesh(vertices, triangles)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn extract_surface_parallel(
    field: &[f32],
    grid: GridSpec,
    pool: &rayon::ThreadPool,
) -> Result<Mesh> {
    if pool.current_num_threads() <= 1 {
        return extract_surface(field, grid);
    }
    let Some((epsilon, surface_hint)) = extraction_parameters(field, grid)? else {
        return Ok(Mesh::empty_internal());
    };
    let depth = grid.dimensions[2];
    let layers = pool.install(|| {
        (0..depth - 1)
            .into_par_iter()
            .map(|z| extract_layer_all_cells(field, grid, z, epsilon))
            .collect::<Vec<_>>()
    });
    let fragments = layers.into_iter().collect::<Result<Vec<_>>>()?;
    assemble_fragments(fragments, surface_hint)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn extract_surface_parallel_masked(
    field: &[f32],
    active_cells: &[u32],
    grid: GridSpec,
    pool: &rayon::ThreadPool,
) -> Result<Mesh> {
    if pool.current_num_threads() <= 1 {
        return extract_surface_masked(field, active_cells, grid);
    }
    let Some((epsilon, surface_hint)) = masked_extraction_parameters(field, active_cells, grid)?
    else {
        return Ok(Mesh::empty_internal());
    };
    let depth = grid.dimensions[2];
    let layers = pool.install(|| {
        (0..depth - 1)
            .into_par_iter()
            .map(|z| extract_layer_set_cells(field, active_cells, grid, z, epsilon))
            .collect::<Vec<_>>()
    });
    let fragments = layers.into_iter().collect::<Result<Vec<_>>>()?;
    assemble_fragments(fragments, surface_hint)
}

fn extraction_parameters(field: &[f32], grid: GridSpec) -> Result<Option<(f32, usize)>> {
    validate_field_length(field, grid)?;
    if field.iter().all(|distance| *distance >= 0.0) || field.iter().all(|distance| *distance < 0.0)
    {
        return Ok(None);
    }

    Ok(Some(extraction_layout_parameters(grid)))
}

fn masked_extraction_parameters(
    field: &[f32],
    active_cells: &[u32],
    grid: GridSpec,
) -> Result<Option<(f32, usize)>> {
    validate_field_length(field, grid)?;
    if active_cells.len() != grid.cell_word_count() {
        return Err(Error::InvalidOutput(format!(
            "active-cell mask has {} words, expected {}",
            active_cells.len(),
            grid.cell_word_count()
        )));
    }
    if active_cells.iter().all(|word| *word == 0) {
        return Ok(None);
    }
    Ok(Some(extraction_layout_parameters(grid)))
}

fn validate_field_length(field: &[f32], grid: GridSpec) -> Result<()> {
    if field.len() == grid.sample_count() {
        return Ok(());
    }
    Err(Error::InvalidOutput(format!(
        "field has {} samples, expected {}",
        field.len(),
        grid.sample_count()
    )))
}

fn extraction_layout_parameters(grid: GridSpec) -> (f32, usize) {
    let [width, height, _] = grid.dimensions;
    // Keep crossings far enough from an exact lattice vertex to survive f32
    // interpolation as distinct points. The displacement is 0.5% of a cell,
    // far below the field's geometric resolution.
    let epsilon = grid.step.min_element().abs().max(1.0e-8) * 5.0e-3;
    let surface_hint = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(16)
        .min(grid.sample_count());
    (epsilon, surface_hint)
}

#[cfg(test)]
#[inline(always)]
fn cell_linear_index(x: u32, y: u32, z: u32, width: u32, height: u32) -> usize {
    let cell_width = width - 1;
    let cell_height = height - 1;
    (z * cell_width * cell_height + y * cell_width + x) as usize
}

#[inline(always)]
fn cell_coordinates(cell_index: usize, width: u32, height: u32) -> [u32; 3] {
    let cell_width = (width - 1) as usize;
    let cell_height = (height - 1) as usize;
    let x = cell_index % cell_width;
    let y = (cell_index / cell_width) % cell_height;
    let z = cell_index / (cell_width * cell_height);
    [x as u32, y as u32, z as u32]
}

struct SetBitIndices<'a> {
    words: &'a [u32],
    word_index: usize,
    bits: u32,
    end: usize,
}

impl<'a> SetBitIndices<'a> {
    fn new(words: &'a [u32], start: usize, end: usize) -> Self {
        debug_assert!(start <= end);
        debug_assert!(end <= words.len() * u32::BITS as usize);
        let word_index = start / u32::BITS as usize;
        let bits = if start < end {
            words[word_index] & (u32::MAX << (start % u32::BITS as usize))
        } else {
            0
        };
        Self {
            words,
            word_index,
            bits,
            end,
        }
    }
}

impl Iterator for SetBitIndices<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.bits != 0 {
                let bit = self.bits.trailing_zeros() as usize;
                self.bits &= self.bits - 1;
                let index = self.word_index * u32::BITS as usize + bit;
                return (index < self.end).then_some(index);
            }
            self.word_index += 1;
            if self.word_index * u32::BITS as usize >= self.end {
                return None;
            }
            self.bits = self.words[self.word_index];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct SurfaceFragment {
    edge_keys: Vec<u64>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

#[cfg(not(target_arch = "wasm32"))]
const LAYER_LOCAL_WELD_MIN_LAYERS: usize = 96;

#[cfg(not(target_arch = "wasm32"))]
fn extract_layer_all_cells(
    field: &[f32],
    grid: GridSpec,
    z: u32,
    epsilon: f32,
) -> Result<SurfaceFragment> {
    let [width, height, _] = grid.dimensions;
    let layer_hint = (width as usize).saturating_mul(16);
    build_fragment(layer_hint, |output| {
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                polygonize_cell(field, grid, x, y, z, epsilon, output)?;
            }
        }
        Ok(())
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_layer_set_cells(
    field: &[f32],
    active_cells: &[u32],
    grid: GridSpec,
    z: u32,
    epsilon: f32,
) -> Result<SurfaceFragment> {
    let [width, height, _] = grid.dimensions;
    let layer_hint = (width as usize).saturating_mul(16);
    let cells_per_layer = (width - 1) as usize * (height - 1) as usize;
    let start = z as usize * cells_per_layer;
    let end = start + cells_per_layer;
    build_fragment(layer_hint, |output| {
        for cell_index in SetBitIndices::new(active_cells, start, end) {
            let [x, y, cell_z] = cell_coordinates(cell_index, width, height);
            debug_assert_eq!(cell_z, z);
            polygonize_cell(field, grid, x, y, z, epsilon, output)?;
        }
        Ok(())
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn build_fragment(
    layer_hint: usize,
    visit: impl FnOnce(&mut SurfaceOutput<'_>) -> Result<()>,
) -> Result<SurfaceFragment> {
    let mut edge_vertices = u64_map_with_capacity(layer_hint);
    let mut fragment = SurfaceFragment {
        edge_keys: Vec::with_capacity(layer_hint),
        vertices: Vec::with_capacity(layer_hint),
        triangles: Vec::with_capacity(layer_hint.saturating_mul(2)),
    };
    visit(&mut SurfaceOutput {
        edge_vertices: &mut edge_vertices,
        edge_keys: Some(&mut fragment.edge_keys),
        vertices: &mut fragment.vertices,
        triangles: &mut fragment.triangles,
    })?;
    Ok(fragment)
}

#[cfg(not(target_arch = "wasm32"))]
fn assemble_fragments(fragments: Vec<SurfaceFragment>, surface_hint: usize) -> Result<Mesh> {
    if fragments.len() < LAYER_LOCAL_WELD_MIN_LAYERS {
        return assemble_fragments_global(fragments, surface_hint);
    }
    assemble_fragments_layer_local(fragments, surface_hint)
}

#[cfg(not(target_arch = "wasm32"))]
fn assemble_fragments_global(fragments: Vec<SurfaceFragment>, surface_hint: usize) -> Result<Mesh> {
    let mut edge_vertices = u64_map_with_capacity(surface_hint);
    let mut vertices = Vec::with_capacity(surface_hint);
    let mut triangles = Vec::with_capacity(surface_hint.saturating_mul(2));

    for fragment in fragments {
        debug_assert_eq!(fragment.edge_keys.len(), fragment.vertices.len());
        let mut remap = Vec::with_capacity(fragment.vertices.len());
        for (key, position) in fragment
            .edge_keys
            .into_iter()
            .zip(fragment.vertices.into_iter())
        {
            let index = if let Some(&index) = edge_vertices.get(&key) {
                debug_assert_eq!(vertices[index as usize], position);
                index
            } else {
                let index = u32::try_from(vertices.len()).map_err(|_| {
                    Error::InvalidOutput("surface has more than u32::MAX vertices".to_owned())
                })?;
                vertices.push(position);
                edge_vertices.insert(key, index);
                index
            };
            remap.push(index);
        }
        triangles.extend(fragment.triangles.into_iter().map(|triangle| {
            [
                remap[triangle[0] as usize],
                remap[triangle[1] as usize],
                remap[triangle[2] as usize],
            ]
        }));
    }
    surface_mesh(vertices, triangles)
}

#[cfg(not(target_arch = "wasm32"))]
fn assemble_fragments_layer_local(
    fragments: Vec<SurfaceFragment>,
    surface_hint: usize,
) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity(surface_hint);
    let mut triangles = Vec::with_capacity(surface_hint.saturating_mul(2));
    // A lattice edge belongs to cubes in one z-layer or two adjacent layers.
    // Retaining only the immediately previous fragment is therefore sufficient
    // to weld every repeated key while bounding the hash working set by surface
    // width instead of total surface area. Two maps and the local remap buffer
    // alternate so their allocations are reused for the whole extraction.
    let mut previous_layer = u64_map_with_capacity(0);
    let mut current_layer = u64_map_with_capacity(0);
    let mut remap = Vec::new();

    for fragment in fragments {
        debug_assert_eq!(fragment.edge_keys.len(), fragment.vertices.len());
        current_layer.clear();
        current_layer.reserve(fragment.vertices.len());
        remap.clear();
        remap.reserve(fragment.vertices.len());
        for (key, position) in fragment
            .edge_keys
            .into_iter()
            .zip(fragment.vertices.into_iter())
        {
            let index = if let Some(&index) = previous_layer.get(&key) {
                debug_assert_eq!(vertices[index as usize], position);
                index
            } else {
                let index = u32::try_from(vertices.len()).map_err(|_| {
                    Error::InvalidOutput("surface has more than u32::MAX vertices".to_owned())
                })?;
                vertices.push(position);
                index
            };
            let duplicate = current_layer.insert(key, index);
            debug_assert!(duplicate.is_none());
            remap.push(index);
        }
        triangles.extend(fragment.triangles.into_iter().map(|triangle| {
            [
                remap[triangle[0] as usize],
                remap[triangle[1] as usize],
                remap[triangle[2] as usize],
            ]
        }));
        std::mem::swap(&mut previous_layer, &mut current_layer);
    }
    surface_mesh(vertices, triangles)
}

fn surface_mesh(vertices: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Result<Mesh> {
    if triangles.is_empty() {
        Ok(Mesh::empty_internal())
    } else {
        Mesh::new(vertices, triangles)
    }
}

// A Freudenthal triangulation splits every grid cube around the same body
// diagonal. Neighbouring cubes therefore agree on the diagonal of every
// shared face, unlike independently resolved marching-cubes ambiguities.
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

const TETRAHEDRON_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

#[derive(Clone, Copy)]
struct Crossing {
    index: u32,
    position: Vec3,
}

fn cube_corner_ids(x: u32, y: u32, z: u32, width: u32, height: u32) -> [u32; 8] {
    let index = |dx, dy, dz| (z + dz) * width * height + (y + dy) * width + x + dx;
    [
        index(0, 0, 0),
        index(1, 0, 0),
        index(0, 1, 0),
        index(1, 1, 0),
        index(0, 0, 1),
        index(1, 0, 1),
        index(0, 1, 1),
        index(1, 1, 1),
    ]
}

fn cube_corner_positions(x: u32, y: u32, z: u32, grid: GridSpec) -> [Vec3; 8] {
    let position = |dx, dy, dz| {
        grid.bounds.min + Vec3::new((x + dx) as f32, (y + dy) as f32, (z + dz) as f32) * grid.step
    };
    [
        position(0, 0, 0),
        position(1, 0, 0),
        position(0, 1, 0),
        position(1, 1, 0),
        position(0, 0, 1),
        position(1, 0, 1),
        position(0, 1, 1),
        position(1, 1, 1),
    ]
}

fn regularize_distance(distance: f32, epsilon: f32) -> f32 {
    if distance == 0.0 {
        epsilon
    } else if distance.abs() < epsilon {
        distance.signum() * epsilon
    } else {
        distance
    }
}

#[inline]
fn mixed_cell_distances(field: &[f32], ids: [u32; 8], epsilon: f32) -> Option<[f32; 8]> {
    let raw = ids.map(|id| field[id as usize]);
    let first_inside = raw[0] < 0.0;
    if raw[1..]
        .iter()
        .all(|distance| (*distance < 0.0) == first_inside)
    {
        return None;
    }
    Some(raw.map(|distance| regularize_distance(distance, epsilon)))
}

struct SurfaceOutput<'a> {
    edge_vertices: &'a mut U64Map<u32>,
    edge_keys: Option<&'a mut Vec<u64>>,
    vertices: &'a mut Vec<[f32; 3]>,
    triangles: &'a mut Vec<[u32; 3]>,
}

#[inline]
fn polygonize_cell(
    field: &[f32],
    grid: GridSpec,
    x: u32,
    y: u32,
    z: u32,
    epsilon: f32,
    output: &mut SurfaceOutput<'_>,
) -> Result<()> {
    let [width, height, _] = grid.dimensions;
    let ids = cube_corner_ids(x, y, z, width, height);
    let Some(distances) = mixed_cell_distances(field, ids, epsilon) else {
        return Ok(());
    };
    let positions = cube_corner_positions(x, y, z, grid);
    for tetrahedron in TETRAHEDRA {
        polygonize_tetrahedron(tetrahedron, &ids, &positions, &distances, output)?;
    }
    Ok(())
}

fn polygonize_surface_cell_sample(
    x: u32,
    y: u32,
    z: u32,
    sample: &SurfaceCellSample,
    grid: GridSpec,
    epsilon: f32,
    output: &mut SurfaceOutput<'_>,
) -> Result<()> {
    let first_inside = sample.distances[0] < 0.0;
    if sample.distances[1..]
        .iter()
        .all(|distance| (*distance < 0.0) == first_inside)
    {
        return Err(Error::InvalidOutput(format!(
            "GPU marked uniform cell ({x}, {y}, {z}) as surface-active"
        )));
    }
    let distances = sample
        .distances
        .map(|distance| regularize_distance(distance, epsilon));
    let [width, height, _] = grid.dimensions;
    let ids = cube_corner_ids(x, y, z, width, height);
    let positions = cube_corner_positions(x, y, z, grid);
    for tetrahedron in TETRAHEDRA {
        polygonize_tetrahedron(tetrahedron, &ids, &positions, &distances, output)?;
    }
    Ok(())
}

fn polygonize_tetrahedron(
    tetrahedron: [usize; 4],
    cube_ids: &[u32; 8],
    cube_positions: &[Vec3; 8],
    cube_distances: &[f32; 8],
    output: &mut SurfaceOutput<'_>,
) -> Result<()> {
    // A tetrahedron can intersect an isosurface on at most four of its six
    // edges. Keep those transient crossings inline: this function runs once
    // for every surface tetrahedron, so even a four-element heap allocation is
    // material at production grid sizes.
    let mut crossing_storage = [Crossing {
        index: 0,
        position: Vec3::ZERO,
    }; 4];
    let mut crossing_count = 0;
    for [tet_a, tet_b] in TETRAHEDRON_EDGES {
        let cube_a = tetrahedron[tet_a];
        let cube_b = tetrahedron[tet_b];
        let distance_a = cube_distances[cube_a];
        let distance_b = cube_distances[cube_b];
        if (distance_a < 0.0) == (distance_b < 0.0) {
            continue;
        }

        let interpolation = (distance_a / (distance_a - distance_b)).clamp(0.0, 1.0);
        if crossing_count == crossing_storage.len() {
            return Err(Error::InvalidOutput(format!(
                "tetrahedron generated more than {} edge crossings",
                crossing_storage.len()
            )));
        }
        crossing_storage[crossing_count] = insert_surface_crossing(
            cube_a,
            cube_b,
            interpolation,
            cube_ids,
            cube_positions,
            output,
        )?;
        crossing_count += 1;
    }

    let crossings = &crossing_storage[..crossing_count];
    let mut sign_mask = 0_u8;
    for (local_corner, cube_corner) in tetrahedron.into_iter().enumerate() {
        if cube_distances[cube_corner] < 0.0 {
            sign_mask |= 1 << local_corner;
        }
    }
    triangulate_crossings(tetrahedron, cube_positions, sign_mask, crossings, output)
}

fn insert_surface_crossing(
    cube_a: usize,
    cube_b: usize,
    interpolation: f32,
    cube_ids: &[u32; 8],
    cube_positions: &[Vec3; 8],
    output: &mut SurfaceOutput<'_>,
) -> Result<Crossing> {
    let key = unordered_edge_key(cube_ids[cube_a], cube_ids[cube_b]);
    let position = cube_positions[cube_a].lerp(cube_positions[cube_b], interpolation);
    let index = if let Some(index) = output.edge_vertices.get(&key) {
        *index
    } else {
        let index = u32::try_from(output.vertices.len()).map_err(|_| {
            Error::InvalidOutput("surface has more than u32::MAX vertices".to_owned())
        })?;
        if let Some(edge_keys) = output.edge_keys.as_mut() {
            edge_keys.push(key);
        }
        output.vertices.push(position.to_array());
        output.edge_vertices.insert(key, index);
        index
    };
    Ok(Crossing { index, position })
}

fn triangulate_crossings(
    tetrahedron: [usize; 4],
    cube_positions: &[Vec3; 8],
    sign_mask: u8,
    crossings: &[Crossing],
    output: &mut SurfaceOutput<'_>,
) -> Result<()> {
    if crossings.len() < 3 {
        return Ok(());
    }

    let mut inside_sum = Vec3::ZERO;
    let mut outside_sum = Vec3::ZERO;
    let mut inside_count = 0;
    let mut outside_count = 0;
    for (local_corner, cube_corner) in tetrahedron.into_iter().enumerate() {
        if sign_mask & (1 << local_corner) != 0 {
            inside_sum += cube_positions[cube_corner];
            inside_count += 1;
        } else {
            outside_sum += cube_positions[cube_corner];
            outside_count += 1;
        }
    }
    let outward = outside_sum / outside_count as f32 - inside_sum / inside_count as f32;

    // Three crossings already define exactly one triangle. Angular sorting
    // cannot change its geometry; it can only choose a cyclic permutation.
    // Orient the edge-order triangle directly; the quad's exact sign-topology
    // connectivity is handled below.
    if crossings.len() == 3 {
        push_oriented_triangle(output, [crossings[0], crossings[1], crossings[2]], outward);
        return Ok(());
    }

    if inside_count != 2 || outside_count != 2 {
        return Err(Error::InvalidOutput(format!(
            "four-crossing tetrahedron has {inside_count} inside and {outside_count} outside corners"
        )));
    }

    // With TETRAHEDRON_EDGES in lexicographic order, all six two-inside masks
    // collapse to two K2,2 boundary permutations. Complementary masks select
    // opposite cycles, and the geometric check below still enforces outward
    // winding. No endpoint metadata or lookup is needed in the hot loop.
    let [c00, c01, c11, c10] = if sign_mask & 1 != 0 {
        [crossings[0], crossings[1], crossings[3], crossings[2]]
    } else {
        [crossings[0], crossings[2], crossings[3], crossings[1]]
    };
    push_oriented_triangle(output, [c00, c01, c11], outward);
    push_oriented_triangle(output, [c00, c11, c10], outward);
    Ok(())
}

fn push_oriented_triangle(
    output: &mut SurfaceOutput<'_>,
    mut triangle: [Crossing; 3],
    outward: Vec3,
) {
    let geometric_normal = (triangle[1].position - triangle[0].position)
        .cross(triangle[2].position - triangle[0].position);
    if geometric_normal.dot(outward) < 0.0 {
        triangle.swap(1, 2);
    }
    output
        .triangles
        .push([triangle[0].index, triangle[1].index, triangle[2].index]);
}

#[allow(dead_code)]
fn _bvh_contract(_: &Bvh) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_iso_lattice_vertices_still_extract_a_closed_manifold() {
        let dimensions = [17; 3];
        let bounds = Bounds::new(Vec3::splat(-1.1), Vec3::splat(1.1));
        let grid = GridSpec {
            dimensions,
            bounds,
            step: bounds.extent() / Vec3::splat(16.0),
        };
        let radius = grid.step.x * 4.0;
        let field = (0..grid.sample_count())
            .map(|index| grid.position(index).length() - radius)
            .collect::<Vec<_>>();

        let mesh = extract_surface(&field, grid).unwrap();
        let topology = mesh.topology_report();
        assert!(topology.is_closed_manifold(), "{topology:#?}");
    }

    #[test]
    fn raw_sign_rejection_matches_regularized_cell_classification() {
        let epsilon = 0.01;
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        for mask in 0_u16..=u8::MAX as u16 {
            let raw = std::array::from_fn::<_, 8, _>(|corner| {
                if mask & (1 << corner) != 0 {
                    -epsilon * 0.25
                } else if corner % 2 == 0 {
                    0.0
                } else {
                    epsilon * 0.25
                }
            });
            let regularized = raw.map(|distance| regularize_distance(distance, epsilon));
            let old_is_mixed = !(regularized.iter().all(|distance| *distance < 0.0)
                || regularized.iter().all(|distance| *distance > 0.0));
            let fast = mixed_cell_distances(&raw, ids, epsilon);

            assert_eq!(fast.is_some(), old_is_mixed, "mask {mask:08b}");
            if let Some(fast) = fast {
                assert_eq!(fast, regularized, "mask {mask:08b}");
            }
        }
    }

    #[test]
    fn packed_cell_iteration_preserves_order_and_range_boundaries() {
        let mut words = [0_u32; 4];
        for index in [0_usize, 3, 31, 32, 47, 63, 64, 95, 127] {
            words[index / u32::BITS as usize] |= 1 << (index % u32::BITS as usize);
        }

        assert_eq!(
            SetBitIndices::new(&words, 3, 96).collect::<Vec<_>>(),
            vec![3, 31, 32, 47, 63, 64, 95]
        );
        assert!(SetBitIndices::new(&words, 48, 63).next().is_none());
        assert!(SetBitIndices::new(&words, 128, 128).next().is_none());
    }

    #[test]
    fn ordered_parallel_extraction_is_bit_identical_to_sequential() {
        let dimensions = [41; 3];
        let bounds = Bounds::new(Vec3::splat(-1.2), Vec3::splat(1.2));
        let grid = GridSpec {
            dimensions,
            bounds,
            step: bounds.extent() / Vec3::splat(40.0),
        };
        let field = (0..grid.sample_count())
            .map(|index| {
                let point = grid.position(index);
                point.length() - 0.78 + (point.x * 7.0).sin() * 0.025
            })
            .collect::<Vec<_>>();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let sequential = extract_surface(&field, grid).unwrap();
        let parallel = extract_surface_parallel(&field, grid, &pool).unwrap();
        let mut active_cells = vec![0_u32; grid.cell_word_count()];
        let [width, height, depth] = grid.dimensions;
        for z in 0..depth - 1 {
            for y in 0..height - 1 {
                for x in 0..width - 1 {
                    let ids = cube_corner_ids(x, y, z, width, height);
                    let raw = ids.map(|id| field[id as usize]);
                    if raw[1..]
                        .iter()
                        .any(|distance| (*distance < 0.0) != (raw[0] < 0.0))
                    {
                        let index = cell_linear_index(x, y, z, width, height);
                        active_cells[index / u32::BITS as usize] |=
                            1 << (index % u32::BITS as usize);
                    }
                }
            }
        }
        let masked_sequential = extract_surface_masked(&field, &active_cells, grid).unwrap();
        let masked_parallel =
            extract_surface_parallel_masked(&field, &active_cells, grid, &pool).unwrap();
        assert_eq!(parallel.fingerprint(), sequential.fingerprint());
        assert_eq!(parallel.vertices(), sequential.vertices());
        assert_eq!(parallel.triangles(), sequential.triangles());
        assert_eq!(masked_sequential.fingerprint(), sequential.fingerprint());
        assert_eq!(masked_sequential.vertices(), sequential.vertices());
        assert_eq!(masked_sequential.triangles(), sequential.triangles());
        assert_eq!(masked_parallel.fingerprint(), sequential.fingerprint());
        assert_eq!(masked_parallel.vertices(), sequential.vertices());
        assert_eq!(masked_parallel.triangles(), sequential.triangles());
    }

    #[test]
    fn compact_surface_cell_samples_rebuild_the_exact_masked_surface() {
        let dimensions = [37; 3];
        let bounds = Bounds::new(Vec3::splat(-1.25), Vec3::splat(1.25));
        let grid = GridSpec {
            dimensions,
            bounds,
            step: bounds.extent() / Vec3::splat(36.0),
        };
        let field = (0..grid.sample_count())
            .map(|index| {
                let point = grid.position(index);
                point.length() - 0.81 + (point.x * 5.0).sin() * 0.04
            })
            .collect::<Vec<_>>();
        let mut active_cells = vec![0_u32; grid.cell_word_count()];
        let [width, height, depth] = grid.dimensions;
        for z in 0..depth - 1 {
            for y in 0..height - 1 {
                for x in 0..width - 1 {
                    let ids = cube_corner_ids(x, y, z, width, height);
                    let raw = ids.map(|id| field[id as usize]);
                    if raw[1..]
                        .iter()
                        .any(|distance| (*distance < 0.0) != (raw[0] < 0.0))
                    {
                        let index = cell_linear_index(x, y, z, width, height);
                        active_cells[index / u32::BITS as usize] |=
                            1 << (index % u32::BITS as usize);
                    }
                }
            }
        }

        let active_indices = active_cell_indices(&active_cells, grid).unwrap();
        let samples = active_indices
            .iter()
            .map(|&cell_index| {
                let [x, y, z] = cell_coordinates(cell_index as usize, width, height);
                let ids = cube_corner_ids(x, y, z, width, height);
                SurfaceCellSample {
                    distances: ids.map(|id| field[id as usize]),
                }
            })
            .collect::<Vec<_>>();

        let expected = extract_surface_masked(&field, &active_cells, grid).unwrap();
        let rebuilt = assemble_surface_cells(&active_indices, &samples, grid).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let rebuilt_parallel =
            assemble_surface_cells_parallel(&active_indices, &samples, grid, &pool).unwrap();
        assert_eq!(rebuilt.fingerprint(), expected.fingerprint());
        assert_eq!(rebuilt.vertices(), expected.vertices());
        assert_eq!(rebuilt.triangles(), expected.triangles());
        assert_eq!(rebuilt.topology_report(), expected.topology_report());
        assert_eq!(rebuilt_parallel.fingerprint(), expected.fingerprint());
        assert_eq!(rebuilt_parallel.vertices(), expected.vertices());
        assert_eq!(rebuilt_parallel.triangles(), expected.triangles());
        assert_eq!(
            rebuilt_parallel.topology_report(),
            expected.topology_report()
        );
    }

    #[test]
    fn tetrahedron_edges_span_at_most_adjacent_z_layers() {
        let [width, height, depth] = [5_u32, 4, 6];
        let mut layer_spans = u64_map_with_capacity(2_000);
        for z in 0..depth - 1 {
            for y in 0..height - 1 {
                for x in 0..width - 1 {
                    let ids = cube_corner_ids(x, y, z, width, height);
                    for tetrahedron in TETRAHEDRA {
                        for [tet_a, tet_b] in TETRAHEDRON_EDGES {
                            let key = unordered_edge_key(
                                ids[tetrahedron[tet_a]],
                                ids[tetrahedron[tet_b]],
                            );
                            let span = layer_spans.entry(key).or_insert((z, z));
                            span.0 = span.0.min(z);
                            span.1 = span.1.max(z);
                        }
                    }
                }
            }
        }

        for (key, (first, last)) in layer_spans {
            assert!(
                last - first <= 1,
                "edge {key:#018x} appeared in non-adjacent layers {first}..={last}"
            );
        }
    }

    #[test]
    fn layer_local_and_global_fragment_welds_are_bit_identical() {
        let fragments = || {
            vec![
                SurfaceFragment {
                    edge_keys: vec![10, 20, 30],
                    vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    triangles: vec![[0, 1, 2]],
                },
                SurfaceFragment {
                    edge_keys: vec![20, 30, 40],
                    vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                    triangles: vec![[0, 2, 1]],
                },
                SurfaceFragment {
                    edge_keys: vec![40, 50, 60],
                    vertices: vec![[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                    triangles: vec![[0, 1, 2]],
                },
            ]
        };

        let global = assemble_fragments_global(fragments(), 8).unwrap();
        let local = assemble_fragments_layer_local(fragments(), 8).unwrap();
        assert_eq!(local.fingerprint(), global.fingerprint());
        assert_eq!(local.vertices(), global.vertices());
        assert_eq!(local.triangles(), global.triangles());
    }

    #[test]
    fn every_tetrahedron_sign_case_has_consistent_connectivity_and_winding() {
        let cube_ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let tetrahedron = [0, 1, 2, 4];
        let mut cube_positions = [Vec3::ZERO; 8];
        cube_positions[1] = Vec3::X;
        cube_positions[2] = Vec3::Y;
        cube_positions[4] = Vec3::Z;

        for mask in 1_u8..15 {
            let mut cube_distances = [1.0; 8];
            for (bit, &corner) in tetrahedron.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    cube_distances[corner] = -1.0;
                }
            }
            let inside_count = mask.count_ones() as usize;
            let expected_triangles = if inside_count == 2 { 2 } else { 1 };
            let expected_vertices = if inside_count == 2 { 4 } else { 3 };
            let mut edge_vertices = u64_map_with_capacity(expected_vertices);
            let mut vertices = Vec::with_capacity(expected_vertices);
            let mut triangles = Vec::with_capacity(expected_triangles);
            polygonize_tetrahedron(
                tetrahedron,
                &cube_ids,
                &cube_positions,
                &cube_distances,
                &mut SurfaceOutput {
                    edge_vertices: &mut edge_vertices,
                    edge_keys: None,
                    vertices: &mut vertices,
                    triangles: &mut triangles,
                },
            )
            .unwrap();

            assert_eq!(vertices.len(), expected_vertices, "mask {mask:04b}");
            assert_eq!(triangles.len(), expected_triangles, "mask {mask:04b}");
            let (inside, outside): (Vec<_>, Vec<_>) = tetrahedron
                .into_iter()
                .partition(|&corner| cube_distances[corner] < 0.0);
            let centroid = |corners: &[usize]| {
                corners
                    .iter()
                    .map(|&corner| cube_positions[corner])
                    .sum::<Vec3>()
                    / corners.len() as f32
            };
            let outward = centroid(&outside) - centroid(&inside);
            for &indices in &triangles {
                let triangle = indices.map(|index| Vec3::from_array(vertices[index as usize]));
                let normal = (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]);
                assert!(normal.dot(outward) > 0.0, "mask {mask:04b}");
            }

            let mesh = Mesh::new(vertices, triangles).unwrap();
            let topology = mesh.topology_report();
            assert_eq!(
                topology.boundary_edges,
                if expected_triangles == 1 { 3 } else { 4 },
                "mask {mask:04b}: {topology:#?}"
            );
            assert_eq!(topology.non_manifold_edges, 0, "mask {mask:04b}");
            assert_eq!(topology.orientation_conflicts, 0, "mask {mask:04b}");
        }
    }
}
