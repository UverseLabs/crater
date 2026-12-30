//! Shared exact CPU finish of a CPU- or GPU-classified plane split.
//!
//! [`split_mesh_by_plane`] numbers each side's vertices by their first
//! occurrence in triangle order, where triangle `t` contributes its clip
//! polygon's points at slots `(t, 0..)`. Each classifier reports
//!
//! - the ascending "active" triangles, which this module clips exactly in f64
//!   with the same code as the CPU split, and
//! - for every other ("passive") triangle, whose three vertices are certainly
//!   on one side and whose area is certainly nonzero, nothing but its side:
//!   the CPU split emits it unchanged as the polygon `[v0, v1, v2]`.
//!
//! Restricted to passive triangles, each classifier numbers each side's vertices by
//! first occurrence ("passive rank") and reports, for each active triangle,
//! how many passive first occurrences precede it on each side. The active
//! triangles' new vertices (cut points, uncertain vertices, and certain
//! vertices that occur in an active triangle before their first passive
//! triangle) are merged into the passive order here, which reproduces the
//! CPU numbering exactly; vertices, attributes, triangles, provenance and
//! materials are then written in parallel.
use std::collections::HashMap;

use rayon::prelude::*;
use smallvec::SmallVec;

use super::{
    HalfSpace, PlaneSplit, PlaneSplitOptions, PointHit, PointKey, SliceError, SlicePlane,
    SplitMeshSide, SplitTriangleSource, VertexWeights, classify, clip_triangle_by, cross,
    split_normal, split_tangent, squared_length, subtract, to_f64, zero_crossing_parameter,
};
use crate::{Mesh, MeshAttributes};

/// `vertex_ranks` entry of a vertex that no passive triangle uses.
pub(crate) const NO_RANK: u32 = u32::MAX;
/// `vertex_ranks` flag of a vertex on the negative side.
const NEGATIVE_SIDE: u32 = 1 << 31;
const RANK_MASK: u32 = !NEGATIVE_SIDE;
/// Flag of a passive rank whose vertex first occurs in an active triangle.
const MOVED: u32 = 1 << 31;
/// Triangles per GPU counting block.
#[cfg(feature = "gpu-core")]
pub(crate) const BLOCK: usize = 1024;
/// Vertices / ranks per parallel task.
const CHUNK: usize = 16 * 1024;

/// What one ordered classification produced.
pub(crate) struct SplitClassification<'a> {
    /// Per source vertex: passive rank on its side, bit 31 set on the
    /// negative side; [`NO_RANK`] when no passive triangle uses it.
    pub vertex_ranks: &'a [u32],
    /// Exclusive prefixes per fixed-width block of triangles of (active,
    /// negative passive, negative first occurrences, positive first
    /// occurrences); the last entry holds the totals.
    pub block_counts: &'a [[u32; 4]],
    /// Ascending active triangles, each with the negative and positive
    /// passive first occurrences before it.
    pub active: &'a [[u32; 3]],
}

/// The source mesh's CPU mirror.
#[derive(Clone, Copy)]
pub(crate) struct SplitSource<'a> {
    pub vertices: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    pub attributes: &'a MeshAttributes,
    pub triangle_materials: Option<&'a [u32]>,
}

/// Preserve the GPU counting block size defined by the shader protocol.
#[cfg(feature = "gpu-core")]
pub(crate) fn split_from_classification(
    source: SplitSource<'_>,
    plane: SlicePlane,
    options: PlaneSplitOptions,
    classes: &SplitClassification<'_>,
) -> Result<PlaneSplit, SliceError> {
    split_classified_blocks::<BLOCK>(source, plane, options, classes)
}

/// The caller validated options and distances. Each block covers WIDTH
/// consecutive triangles, with a possibly shorter last block. All ranks
/// refer to the full side, independent of the counting block size.
pub(super) fn split_classified_blocks<const WIDTH: usize>(
    source: SplitSource<'_>,
    plane: SlicePlane,
    options: PlaneSplitOptions,
    classes: &SplitClassification<'_>,
) -> Result<PlaneSplit, SliceError> {
    debug_assert_eq!(classes.block_counts.len(), source.triangles.len().div_ceil(WIDTH) + 1);
    let totals = classes.block_counts[classes.block_counts.len() - 1];
    let negative_passive = totals[1] as usize;
    let positive_passive = source.triangles.len() - totals[0] as usize - negative_passive;
    let active_ids: Vec<u32> = classes.active.iter().map(|entry| entry[0]).collect();
    let contour = || {
        super::slice_plane_active_subset(
            source.vertices,
            source.triangles,
            plane,
            options.slice,
            &active_ids,
            negative_passive,
            positive_passive,
        )
    };
    let material_channel =
        source.triangle_materials.is_some() || options.cap_material.is_some();
    let side = |half_space| {
        SideOutput::build::<WIDTH>(source, plane, options, classes, half_space, material_channel)
    };
    if !options.cap {
        let (contour, (negative, positive)) = rayon::join(contour, || {
            rayon::join(|| side(HalfSpace::Negative), || side(HalfSpace::Positive))
        });
        return Ok(PlaneSplit {
            negative: negative.finish(),
            positive: positive.finish(),
            contour: contour?,
            capped: false,
        });
    }

    // Capping follows `split_mesh_by_plane` step by step (same checks, same
    // errors, cap triangles appended after the source triangles).
    let contour = contour()?;
    let has_cut = !contour.segments.is_empty();
    let cap_loops = if has_cut {
        if options.slice.tolerance > super::split_tolerance_of(source.vertices) {
            return Err(SliceError::CannotCap {
                reason: "a classification band above the precision of the mesh cannot prove planar cap vertices",
            });
        }
        let mesh = Mesh::from_boolean_output(
            source.vertices.to_vec(),
            source.triangles.to_vec(),
            MeshAttributes::default(),
            None,
        );
        if !mesh.topology_report().is_closed_manifold() {
            return Err(SliceError::CannotCap {
                reason: "the source mesh is not a closed oriented manifold",
            });
        }
        if !contour.has_proven_cap_topology() {
            return Err(SliceError::CannotCap {
                reason: "the contour has branches, tangencies, open trails, or coplanar facets",
            });
        }
        super::validate_and_triangulate_caps(&contour, plane)?
    } else {
        Vec::new()
    };
    let (mut negative, mut positive) =
        rayon::join(|| side(HalfSpace::Negative), || side(HalfSpace::Positive));
    for (contour_index, cap) in cap_loops.iter().enumerate() {
        let contour_index = super::checked_u32_index(contour_index, "cap contours")?;
        for &triangle in &cap.triangles {
            for (output, reverse) in [(&mut negative, false), (&mut positive, true)] {
                output.add_cap_triangle(
                    &contour,
                    triangle,
                    contour_index,
                    reverse,
                    options.cap_material.unwrap_or(0),
                )?;
            }
        }
    }
    let negative = negative.finish();
    let positive = positive.finish();
    if has_cut
        && [&negative, &positive].into_iter().any(|side| {
            side.mesh
                .as_ref()
                .is_none_or(|mesh| !mesh.topology_report().is_closed_manifold())
        })
    {
        return Err(SliceError::CannotCap {
            reason: "the rounded split meshes do not retain closed oriented manifold topology",
        });
    }
    Ok(PlaneSplit {
        negative,
        positive,
        contour,
        capped: has_cut,
    })
}

/// A vertex reference of an active triangle's clip polygon.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexRef {
    /// A vertex whose first occurrence is a passive triangle (its rank).
    Passive(u32),
    /// The k-th vertex first occurring in an active triangle.
    Inserted(u32),
}

/// A vertex first occurring in an active triangle.
struct Insertion {
    /// Passive first occurrences before it.
    passive_before: u32,
    weights: VertexWeights,
    position: [f32; 3],
}

/// Raw output pointer for disjoint parallel writes.
struct Scatter<T>(*mut T);

// SAFETY: every user writes each index at most once, from one thread, and
// the target outlives the parallel scope.
unsafe impl<T: Send> Send for Scatter<T> {}
unsafe impl<T: Send> Sync for Scatter<T> {}

impl<T> Scatter<T> {
    fn new(values: &mut [T]) -> Self {
        Self(values.as_mut_ptr())
    }

    /// # Safety
    /// `index` is in bounds and no other thread accesses it.
    unsafe fn write(&self, index: usize, value: T) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.add(index).write(value) };
    }
}

/// One side's output plus the lookups capping needs.
struct SideOutput<'a> {
    source: SplitSource<'a>,
    plane: SlicePlane,
    negative: bool,
    vertex_ranks: &'a [u32],
    final_of_rank: Vec<u32>,
    /// Final index of every point key interned by an active triangle or a
    /// cap (vertex keys of passive first occurrences are found by rank).
    key_index: HashMap<PointKey, u32>,
    vertices: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    tangents: Option<Vec<[f32; 4]>>,
    tex_coords_0: Option<Vec<[f32; 2]>>,
    colors_0: Option<Vec<[f32; 4]>>,
    triangles: Vec<[u32; 3]>,
    provenance: Vec<SplitTriangleSource>,
    materials: Option<Vec<u32>>,
}

impl<'a> SideOutput<'a> {
    fn build<const WIDTH: usize>(
        source: SplitSource<'a>,
        plane: SlicePlane,
        options: PlaneSplitOptions,
        classes: &SplitClassification<'a>,
        half_space: HalfSpace,
        material_channel: bool,
    ) -> Self {
        let negative = matches!(half_space, HalfSpace::Negative);
        let tolerance = options.slice.tolerance;
        let ranks = classes.vertex_ranks;
        let value = |vertex: u32| plane.signed_distance(to_f64(source.vertices[vertex as usize]));

        // Clip the active triangles in order and intern their points.
        let mut keys = HashMap::<PointKey, VertexRef>::new();
        let mut inserted = Vec::<Insertion>::new();
        let mut removed = Vec::<(u32, u32)>::new();
        let mut fans = Vec::<(u32, [VertexRef; 3])>::new();
        for &[triangle_index, negative_before, positive_before] in classes.active {
            let passive_before = if negative { negative_before } else { positive_before };
            let triangle = source.triangles[triangle_index as usize];
            let values = triangle.map(value);
            let lookup = |vertex: u32| {
                let corner = triangle.iter().position(|&corner| corner == vertex);
                values[corner.expect("clipped vertices belong to the triangle")]
            };
            let polygon = clip_triangle_by(source.vertices, triangle, half_space, lookup, |vertex| {
                classify(lookup(vertex), tolerance)
            });
            if polygon.len() < 3 {
                continue;
            }
            let refs: SmallVec<[(VertexRef, [f32; 3]); 4]> = polygon
                .iter()
                .map(|hit| {
                    intern_active(
                        hit,
                        passive_before,
                        negative,
                        ranks,
                        &mut keys,
                        &mut inserted,
                        &mut removed,
                        lookup,
                    )
                })
                .collect();
            for index in 1..refs.len() - 1 {
                let corners = [refs[0], refs[index], refs[index + 1]];
                if corners[0].0 == corners[1].0
                    || corners[1].0 == corners[2].0
                    || corners[2].0 == corners[0].0
                {
                    continue;
                }
                let [a, b, c] = corners.map(|(_, position)| to_f64(position));
                if squared_length(cross(subtract(b, a), subtract(c, a))) == 0.0 {
                    continue;
                }
                fans.push((triangle_index, corners.map(|(reference, _)| reference)));
            }
        }

        // Merge the inserted vertices into the passive order.
        removed.sort_unstable();
        let passive_count = classes.block_counts[classes.block_counts.len() - 1]
            [if negative { 2 } else { 3 }] as usize;
        let removed_before =
            |rank: u32| removed.partition_point(|&(removed_rank, _)| removed_rank < rank);
        let inserted_final: Vec<u32> = inserted
            .iter()
            .enumerate()
            .map(|(k, insertion)| {
                (insertion.passive_before as usize - removed_before(insertion.passive_before) + k)
                    as u32
            })
            .collect();
        let insertion_points: Vec<u32> =
            inserted.iter().map(|insertion| insertion.passive_before).collect();
        let mut final_of_rank = vec![0u32; passive_count];
        final_of_rank
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(chunk, output)| {
                let base = chunk * CHUNK;
                let mut moved = removed.partition_point(|&(rank, _)| (rank as usize) < base);
                let mut before = insertion_points.partition_point(|&point| (point as usize) <= base);
                // Between two insertions or moved ranks the mapping is
                // consecutive. Fill each run without two searches per rank.
                let end = base + output.len();
                let mut rank = base;
                while rank < end {
                    while before < insertion_points.len() && insertion_points[before] as usize <= rank
                    {
                        before += 1;
                    }
                    if moved < removed.len() && removed[moved].0 as usize == rank {
                        output[rank - base] = inserted_final[removed[moved].1 as usize] | MOVED;
                        moved += 1;
                        rank += 1;
                        continue;
                    }
                    let next_insert = insertion_points.get(before).map_or(end, |&p| p as usize);
                    let next_move = removed.get(moved).map_or(end, |&(p, _)| p as usize);
                    let stop = end.min(next_insert).min(next_move);
                    debug_assert!(stop > rank);
                    let first = rank - moved + before;
                    for (i, slot) in output[rank - base..stop - base].iter_mut().enumerate() {
                        *slot = (first + i) as u32;
                    }
                    rank = stop;
                }
            });
        let vertex_count = passive_count - removed.len() + inserted.len();

        // Vertices and attributes: passive ranks scattered in parallel, then
        // the inserted vertices.
        let attributes = source.attributes;
        let mut vertices = vec![[0.0f32; 3]; vertex_count];
        let mut normals = attributes.normals.as_ref().map(|_| vec![[0.0f32; 3]; vertex_count]);
        let mut tangents = attributes.tangents.as_ref().map(|_| vec![[0.0f32; 4]; vertex_count]);
        let mut tex_coords_0 =
            attributes.tex_coords_0.as_ref().map(|_| vec![[0.0f32; 2]; vertex_count]);
        let mut colors_0 = attributes.colors_0.as_ref().map(|_| vec![[0.0f32; 4]; vertex_count]);
        {
            let positions = Scatter::new(&mut vertices);
            let normal_out = normals.as_deref_mut().map(Scatter::new);
            let tangent_out = tangents.as_deref_mut().map(Scatter::new);
            let tex_out = tex_coords_0.as_deref_mut().map(Scatter::new);
            let color_out = colors_0.as_deref_mut().map(Scatter::new);
            let write = |index: usize, weights: VertexWeights, position: [f32; 3]| {
                // SAFETY: final indices are a bijection onto
                // 0..vertex_count, and each is written by exactly one call.
                unsafe {
                    positions.write(index, position);
                    if let (Some(output), Some(source)) = (&normal_out, &attributes.normals) {
                        output.write(index, split_normal(source, weights));
                    }
                    if let (Some(output), Some(source)) = (&tangent_out, &attributes.tangents) {
                        output.write(index, split_tangent(source, weights));
                    }
                    if let (Some(output), Some(source)) = (&tex_out, &attributes.tex_coords_0) {
                        output.write(index, weights.interpolate(source));
                    }
                    if let (Some(output), Some(source)) = (&color_out, &attributes.colors_0) {
                        output.write(index, weights.interpolate(source));
                    }
                }
            };
            ranks.par_chunks(CHUNK).enumerate().for_each(|(chunk, words)| {
                for (offset, &word) in words.iter().enumerate() {
                    if word == NO_RANK || ((word & NEGATIVE_SIDE) != 0) != negative {
                        continue;
                    }
                    let target = final_of_rank[(word & RANK_MASK) as usize];
                    if target & MOVED == 0 {
                        let vertex = chunk * CHUNK + offset;
                        write(
                            target as usize,
                            VertexWeights::Source(vertex as u32),
                            source.vertices[vertex],
                        );
                    }
                }
            });
            for (insertion, &index) in inserted.iter().zip(&inserted_final) {
                write(index as usize, insertion.weights, insertion.position);
            }
        }

        // Triangles, provenance and materials, block by block in parallel.
        let block_counts = classes.block_counts;
        let blocks = block_counts.len() - 1;
        let triangle_count = source.triangles.len();
        let mut fan_starts = Vec::with_capacity(blocks + 1);
        let mut fan_cursor = 0;
        let mut sizes = Vec::with_capacity(blocks);
        for block in 0..blocks {
            fan_starts.push(fan_cursor);
            let end = ((block + 1) * WIDTH).min(triangle_count);
            let first_fan = fan_cursor;
            while fan_cursor < fans.len() && (fans[fan_cursor].0 as usize) < end {
                fan_cursor += 1;
            }
            let active = (block_counts[block + 1][0] - block_counts[block][0]) as usize;
            let negative_passive = (block_counts[block + 1][1] - block_counts[block][1]) as usize;
            let passive = if negative {
                negative_passive
            } else {
                end - block * WIDTH - active - negative_passive
            };
            sizes.push(passive + fan_cursor - first_fan);
        }
        fan_starts.push(fan_cursor);
        let output_triangles: usize = sizes.iter().sum();
        // Written once each in parallel below, so the buffers start
        // uninitialized (no serial fill of tens of megabytes).
        let mut triangles = Vec::<[u32; 3]>::with_capacity(output_triangles);
        let mut provenance = Vec::<SplitTriangleSource>::with_capacity(output_triangles);
        let mut materials = material_channel.then(|| Vec::<u32>::with_capacity(output_triangles));
        let mut parts = Vec::with_capacity(blocks);
        {
            let mut triangles_rest = &mut triangles.spare_capacity_mut()[..output_triangles];
            let mut provenance_rest = &mut provenance.spare_capacity_mut()[..output_triangles];
            let mut materials_rest = materials
                .as_mut()
                .map(|all| &mut all.spare_capacity_mut()[..output_triangles]);
            for (block, &size) in sizes.iter().enumerate() {
                // Empty parts own no output slots. In a one-sided block
                // this also avoids re-reading every triangle on the other side.
                if size == 0 {
                    continue;
                }
                let (triangles_part, rest) = triangles_rest.split_at_mut(size);
                triangles_rest = rest;
                let (provenance_part, rest) = provenance_rest.split_at_mut(size);
                provenance_rest = rest;
                let materials_part = match materials_rest.take() {
                    Some(all) => {
                        let (part, rest) = all.split_at_mut(size);
                        materials_rest = Some(rest);
                        Some(part)
                    }
                    None => None,
                };
                parts.push((block, triangles_part, provenance_part, materials_part));
            }
        }
        let resolve = |reference: VertexRef| match reference {
            VertexRef::Passive(rank) => final_of_rank[rank as usize] & !MOVED,
            VertexRef::Inserted(k) => inserted_final[k as usize],
        };
        let source_materials = source.triangle_materials;
        parts.into_par_iter().for_each(
            |(block, triangles_part, provenance_part, mut materials_part)| {
                let start = block * WIDTH;
                let end = (start + WIDTH).min(triangle_count);
                let mut next_active = block_counts[block][0] as usize;
                let active_end = block_counts[block + 1][0] as usize;
                let mut fan = fan_starts[block];
                let all_passive = next_active == active_end && triangles_part.len() == end - start;
                let remap = |vertex: u32| {
                    final_of_rank[(ranks[vertex as usize] & RANK_MASK) as usize] & !MOVED
                };
                let mut cursor = 0;
                let mut emit = |triangle: [u32; 3], source_triangle: usize| {
                    triangles_part[cursor].write(triangle);
                    provenance_part[cursor].write(SplitTriangleSource::Source {
                        triangle: source_triangle as u32,
                    });
                    if let Some(materials) = materials_part.as_deref_mut() {
                        materials[cursor]
                            .write(source_materials.map_or(0, |all| all[source_triangle]));
                    }
                    cursor += 1;
                };
                if all_passive {
                    // No clips and one output for every input implies the
                    // entire block belongs to this side, in source order.
                    for (i, &triangle) in source.triangles[start..end].iter().enumerate() {
                        emit(triangle.map(remap), start + i);
                    }
                } else {
                    for triangle_index in start..end {
                        if next_active < active_end
                            && classes.active[next_active][0] as usize == triangle_index
                        {
                            next_active += 1;
                            while fan < fans.len() && fans[fan].0 as usize == triangle_index {
                                emit(fans[fan].1.map(resolve), triangle_index);
                                fan += 1;
                            }
                            continue;
                        }
                        let triangle = source.triangles[triangle_index];
                        let first = ranks[triangle[0] as usize];
                        if ((first & NEGATIVE_SIDE) != 0) == negative {
                            emit(triangle.map(remap), triangle_index);
                        }
                    }
                }
                // Every slot of the part is initialized.
                assert_eq!(cursor, triangles_part.len(), "split block size mismatch");
            },
        );
        // SAFETY: the parts tile 0..output_triangles and each asserted that
        // it initialized every one of its slots.
        unsafe {
            triangles.set_len(output_triangles);
            provenance.set_len(output_triangles);
            if let Some(materials) = &mut materials {
                materials.set_len(output_triangles);
            }
        }

        // Only cap assembly looks up a point by key after clipping.
        let mut key_index = HashMap::new();
        if options.cap {
            key_index.reserve(keys.len());
            for (key, reference) in keys {
                key_index.insert(key, resolve(reference));
            }
        }
        Self {
            source,
            plane,
            negative,
            vertex_ranks: ranks,
            final_of_rank,
            key_index,
            vertices,
            normals,
            tangents,
            tex_coords_0,
            colors_0,
            triangles,
            provenance,
            materials,
        }
    }

    /// `SideBuilder::add_cap_triangle` on this side.
    fn add_cap_triangle(
        &mut self,
        contour: &super::SliceResult,
        points: [u32; 3],
        contour_index: u32,
        reverse: bool,
        material: u32,
    ) -> Result<(), SliceError> {
        let mut indices = [0; 3];
        for (output, point) in indices.iter_mut().zip(points) {
            let point = contour.points[point as usize];
            *output = self.intern_cap(super::point_key(point.source), point.position)?;
        }
        if reverse {
            indices.swap(1, 2);
        }
        let [a, b, c] = indices;
        let collapsed = a == b
            || b == c
            || c == a
            || squared_length(cross(
                subtract(to_f64(self.vertices[b as usize]), to_f64(self.vertices[a as usize])),
                subtract(to_f64(self.vertices[c as usize]), to_f64(self.vertices[a as usize])),
            )) == 0.0;
        if collapsed {
            return Err(SliceError::CannotCap {
                reason: "a generated cap triangle collapsed after conversion to mesh precision",
            });
        }
        self.triangles.push(indices);
        self.provenance.push(SplitTriangleSource::Cap {
            contour: contour_index,
        });
        if let Some(materials) = &mut self.materials {
            materials.push(material);
        }
        Ok(())
    }

    /// `SideBuilder::intern` on this side.
    fn intern_cap(&mut self, key: PointKey, position: [f64; 3]) -> Result<u32, SliceError> {
        if let Some(&index) = self.key_index.get(&key) {
            return Ok(index);
        }
        if let PointKey::Vertex(vertex) = key {
            let word = self.vertex_ranks[vertex as usize];
            if word != NO_RANK && ((word & NEGATIVE_SIDE) != 0) == self.negative {
                return Ok(self.final_of_rank[(word & RANK_MASK) as usize] & !MOVED);
            }
        }
        let weights = match key {
            PointKey::Vertex(vertex) => VertexWeights::Source(vertex),
            PointKey::Edge(a, b) => {
                let value = |vertex: u32| {
                    self.plane
                        .signed_distance(to_f64(self.source.vertices[vertex as usize]))
                };
                VertexWeights::Edge(a, b, zero_crossing_parameter(value(a), value(b)))
            }
        };
        let index = super::checked_u32_index(self.vertices.len(), "split vertices")?;
        self.vertices.push(position.map(|value| value as f32));
        let attributes = self.source.attributes;
        if let (Some(output), Some(source)) = (&mut self.normals, &attributes.normals) {
            output.push(split_normal(source, weights));
        }
        if let (Some(output), Some(source)) = (&mut self.tangents, &attributes.tangents) {
            output.push(split_tangent(source, weights));
        }
        if let (Some(output), Some(source)) = (&mut self.tex_coords_0, &attributes.tex_coords_0) {
            output.push(weights.interpolate(source));
        }
        if let (Some(output), Some(source)) = (&mut self.colors_0, &attributes.colors_0) {
            output.push(weights.interpolate(source));
        }
        self.key_index.insert(key, index);
        Ok(index)
    }

    fn finish(self) -> SplitMeshSide {
        if self.triangles.is_empty() {
            return SplitMeshSide {
                mesh: None,
                triangle_provenance: Vec::new(),
            };
        }
        let mesh = Mesh::from_boolean_output(
            self.vertices,
            self.triangles,
            MeshAttributes {
                normals: self.normals,
                tangents: self.tangents,
                tex_coords_0: self.tex_coords_0,
                colors_0: self.colors_0,
            },
            self.materials,
        );
        SplitMeshSide {
            mesh: Some(mesh),
            triangle_provenance: self.provenance,
        }
    }
}

/// Interns one point of an active triangle's clip polygon; returns its
/// reference and its mesh-precision position.
#[allow(clippy::too_many_arguments)]
fn intern_active(
    hit: &PointHit,
    passive_before: u32,
    negative: bool,
    ranks: &[u32],
    keys: &mut HashMap<PointKey, VertexRef>,
    inserted: &mut Vec<Insertion>,
    removed: &mut Vec<(u32, u32)>,
    value: impl Fn(u32) -> f64,
) -> (VertexRef, [f32; 3]) {
    let position = hit.position.map(|component| component as f32);
    if let Some(&reference) = keys.get(&hit.key) {
        let position = match reference {
            VertexRef::Passive(_) => position,
            VertexRef::Inserted(k) => inserted[k as usize].position,
        };
        return (reference, position);
    }
    let k = inserted.len() as u32;
    let reference = match hit.key {
        PointKey::Vertex(vertex) => {
            let word = ranks[vertex as usize];
            let passive = word != NO_RANK && ((word & NEGATIVE_SIDE) != 0) == negative;
            if passive && (word & RANK_MASK) < passive_before {
                VertexRef::Passive(word & RANK_MASK)
            } else {
                if passive {
                    removed.push((word & RANK_MASK, k));
                }
                inserted.push(Insertion {
                    passive_before,
                    weights: VertexWeights::Source(vertex),
                    position,
                });
                VertexRef::Inserted(k)
            }
        }
        PointKey::Edge(a, b) => {
            inserted.push(Insertion {
                passive_before,
                weights: VertexWeights::Edge(a, b, zero_crossing_parameter(value(a), value(b))),
                position,
            });
            VertexRef::Inserted(k)
        }
    };
    keys.insert(hit.key, reference);
    (reference, position)
}
