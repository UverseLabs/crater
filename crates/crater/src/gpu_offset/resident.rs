//! A complete resident certificate for ordinary, unadorned surface offsets.
//! The public exact path remains the fallback for inconclusive predicates.
use super::{GpuMeshAssetError, GpuMeshDevice, GpuOffsetError, read};
use crate::offset::{MeshOffsetOptions, OffsetError, OffsetIntersectionPolicy, PreparedMeshOffset};
use crate::{Bounds, Mesh, Vec3};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

mod contacts;
pub use contacts::{GpuContactSurfaceOffset, GpuPreparedContactSurfaceOffset};

const HEADER_WORDS: u64 = 26;
const STORAGE: Usage = Usage::STORAGE.union(Usage::COPY_SRC);

/// Immutable device storage containing a complete, certified surface offset.
/// The storage owns every result word and survives later queries on the preparation.
///
/// The packed u32 format is as follows. All indices refer to source order.
/// * Words 0–7: moved vertices, candidate pairs, adjacent pairs, zero, zero,
///   output signed volume (binary64 high then low words), reserved zero.
/// * Words 8–9: surface distance (binary64 high then low words).
/// * Words 10–18: source vertex, triangle, degenerate triangle, boundary-edge,
///   non-manifold-edge, orientation-conflict and unreferenced-vertex counts,
///   followed by the source signed volume (binary64 high then low).
/// * Words 19–25: source f64-degenerate triangles, coordinate duplicate facets,
///   disconnected fans, boundary vertices, boundary junctions, referenced and
///   closed referenced components.
/// * One four-word record per vertex gives its three f32 coordinate bit patterns
///   followed by its source vertex. One four-word record per triangle gives its
///   three vertex indices followed by its source triangle.
///
/// The mesh has no attribute or material streams. All provenance roles are
/// Surface. The output topology preserves source incidence, has zero degenerate
/// triangles and uses the output volume above. The exact status is ExactlyEmbedded.
/// Potential pairs, contacts, degenerate triangle IDs, ambiguous vertices and
/// fixed ambiguous vertices are empty. Ignored adjacent pairs is zero.
pub struct GpuCertifiedSurfaceOffset {
    device: GpuMeshDevice,
    buffer: wgpu::Buffer,
}

impl GpuCertifiedSurfaceOffset {
    /// The device that owns the result, for binding its storage to later GPU work.
    pub fn device(&self) -> &wgpu::Device {
        self.device.raw_device()
    }

    /// The queue for submitting later GPU work that consumes the result.
    pub fn queue(&self) -> &wgpu::Queue {
        self.device.raw_queue()
    }

    /// The completed result in the documented packed layout.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Copies the already completed result to host memory.
    pub async fn read_words(&self) -> Result<Vec<u32>, GpuMeshAssetError> {
        let staging = buffer(&self.device, "resident offset download", self.buffer.size(), Usage::COPY_DST | Usage::MAP_READ);
        let mut encoder = self.device.raw_device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, self.buffer.size());
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let data = read(&self.device, &staging, submission).await?;
        Ok(data.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
    }
}

/// Reusable GPU source data for the exact surface-offset certificate.
pub struct GpuPreparedCertifiedOffset {
    device: GpuMeshDevice,
    sources: wgpu::Buffer,
    triangles: wgpu::Buffer,
    hierarchy: wgpu::Buffer,
    metadata: wgpu::Buffer,
    positions: wgpu::Buffer,
    terms: wgpu::Buffer,
    report: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    dispatches: Vec<(wgpu::ComputePipeline, u32)>,
    source_volume_exponent: u32,
    vertices: u32,
    faces: u32,
    max_pairs: u32,
}

fn buffer(device: &GpuMeshDevice, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label), size, usage, mapped_at_creation: false,
    })
}

fn split(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits >> 32) as u32, bits as u32]
}

fn triangle_bounds(mesh: &Mesh, triangle: [u32; 3]) -> Bounds {
    let [a, b, c] = triangle.map(|id| Vec3::from(mesh.vertices()[id as usize]));
    Bounds::new(a.min(b).min(c), a.max(b).max(c))
}

/// Upper bound on all output AABB overlaps, for every supported distance.
/// Each triangle belongs to exactly one bin. Every displaced triangle fits
/// inside its bin's padded source bounds, including the final f32 rounding.
fn candidate_count_fits(mesh: &Mesh) -> bool {
    let faces = mesh.triangle_count() as u64;
    let max_pairs = u64::from(u32::MAX);
    if faces * (faces - 1) / 2 <= max_pairs {
        return true;
    }

    const SIDE: usize = 16;
    let bounds = mesh.bounds();
    let low = bounds.min.as_dvec3();
    let extent = bounds.max.as_dvec3() - low;
    let mut bins = vec![(Bounds::empty(), 0_u32); SIDE * SIDE * SIDE];
    for &triangle in mesh.triangles() {
        let face = triangle_bounds(mesh, triangle);
        let center = (face.min.as_dvec3() + face.max.as_dvec3()) * 0.5;
        let mut index = 0;
        for axis in 0..3 {
            let cell = if extent[axis] > 0.0 {
                ((center[axis] - low[axis]) * SIDE as f64 / extent[axis]) as usize
            } else {
                0
            };
            index = index * SIDE + cell.min(SIDE - 1);
        }
        let (region, count) = &mut bins[index];
        *region = region.union(face);
        *count += 1;
    }

    bins.retain(|(_, count)| *count != 0);
    for (region, _) in &mut bins {
        *region = region.expanded(0.0625);
    }
    bins.sort_unstable_by(|a, b| a.0.min.x.total_cmp(&b.0.min.x));
    let mut pairs = 0_u64;
    for (i, &(region, count)) in bins.iter().enumerate() {
        let count = u64::from(count);
        pairs += count * (count - 1) / 2;
        if pairs > max_pairs {
            return false;
        }
        for &(other, other_count) in &bins[i + 1..] {
            if other.min.x > region.max.x {
                break;
            }
            if region.intersection(other).is_some() {
                pairs += count * u64::from(other_count);
                if pairs > max_pairs {
                    return false;
                }
            }
        }
    }
    true
}

fn hierarchy(mesh: &Mesh) -> Vec<[u32; 8]> {
    let bounds: Vec<_> = mesh.triangles().iter().map(|triangle| {
        let region = triangle_bounds(mesh, *triangle);
        (region.min, region.max)
    }).collect();
    let mut faces: Vec<_> = (0..bounds.len() as u32).collect();
    let mut nodes = Vec::with_capacity(2 * faces.len() - 1);
    append_node(&mut faces, &bounds, &mut nodes);
    nodes
}

fn append_node(faces: &mut [u32], bounds: &[(Vec3, Vec3)], nodes: &mut Vec<[u32; 8]>) {
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    for &face in faces.iter() {
        let (a, b) = bounds[face as usize];
        low = low.min(a);
        high = high.max(b);
    }
    let extent = high - low;
    let axis = (0..3).max_by(|&a, &b| extent[a].total_cmp(&extent[b])).unwrap();
    // For source coordinates in [-4,4], a prepared normal component at most
    // 1.00000001 and |distance| <= 1/32, 1/16 covers the rounded output.
    let lo = (low - Vec3::splat(0.0625)).to_array().map(f32::to_bits);
    let hi = (high + Vec3::splat(0.0625)).to_array().map(f32::to_bits);
    let index = nodes.len();
    let leaf = if faces.len() == 1 { faces[0] } else { u32::MAX };
    nodes.push([lo[0],lo[1],lo[2],0,hi[0],hi[1],hi[2],leaf]);
    if faces.len() > 1 {
        let middle = faces.len() / 2;
        faces.select_nth_unstable_by(middle, |a,b| {
            let (al, ah) = bounds[*a as usize];
            let (bl, bh) = bounds[*b as usize];
            (al[axis] + ah[axis]).total_cmp(&(bl[axis] + bh[axis])).then(a.cmp(b))
        });
        let (left, right) = faces.split_at_mut(middle);
        append_node(left, bounds, nodes);
        append_node(right, bounds, nodes);
    }
    nodes[index][3] = nodes.len() as u32;
}

impl PreparedMeshOffset {
    /// Prepares a GPU certificate for unadorned meshes under an exact intersection
    /// policy. Unsupported source topology, size, policy, channels or coordinates
    /// return None. No offset distance or output geometry is needed for preparation.
    pub fn try_prepare_certified_surface_gpu(&self, device: &GpuMeshDevice) -> Result<Option<GpuPreparedCertifiedOffset>, GpuOffsetError> {
        device.check_device()?;
        let mesh = self.source_mesh();
        let opts: MeshOffsetOptions = self.options();
        let channels = mesh.attributes();
        if !matches!(opts.intersections, OffsetIntersectionPolicy::DiagnoseExact | OffsetIntersectionPolicy::RejectExact)
            || channels.normals.is_some() || channels.tangents.is_some()
            || channels.tex_coords_0.is_some() || channels.colors_0.is_some()
            || mesh.triangle_materials().is_some()
        {
            return Ok(None);
        }
        let Some(normals) = self.resident_surface_normals() else { return Ok(None) };
        let vertex_count = mesh.vertex_count() as u64;
        let face_count = mesh.triangle_count() as u64;
        let limits = device.raw_limits();
        let max_buffer = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size).min(isize::MAX as u64);
        // Both node indices and the exclusive end of each subtree fit u32.
        if vertex_count > u64::from(u32::MAX) || limits.max_storage_buffers_per_shader_stage < 6
            || face_count == 0 || face_count > u64::from(u32::MAX).div_ceil(2)
            || vertex_count * 48 > max_buffer || (2 * face_count - 1) * 32 > max_buffer
            || (HEADER_WORDS + 4 * (vertex_count + face_count)) * 4 > max_buffer
            || vertex_count.max(face_count).div_ceil(64) > u64::from(limits.max_compute_workgroups_per_dimension)
            || mesh.vertices().iter().flatten().any(|v| !v.is_finite() || v.abs() > 4.0)
            || normals.iter().any(|n| !n.is_finite() || n.abs().max_element() > 1.00000001)
            || !candidate_count_fits(mesh)
        {
            return Ok(None);
        }
        let sources: Vec<[u32; 12]> = mesh.vertices().iter().zip(normals).map(|(p,n)| {
            let mut row = [0;12];
            row[..3].copy_from_slice(&p.map(f32::to_bits));
            row[3] = u32::from(n.length_squared() != 0.0);
            for axis in 0..3 { row[4 + 2*axis..6 + 2*axis].copy_from_slice(&split(n[axis])); }
            row
        }).collect();
        let faces: Vec<[u32;4]> = mesh.triangles().iter().enumerate()
            .map(|(i,t)| [t[0],t[1],t[2],i as u32]).collect();
        let d = self.input_diagnostics();
        let t = &d.topology;
        let counts = [t.vertex_count, t.triangle_count, t.degenerate_triangles,
            t.boundary_edges, t.non_manifold_edges, t.orientation_conflicts, t.unreferenced_vertices,
            d.f64_degenerate_triangles, d.exact_coordinate_duplicate_facets,
            d.disconnected_vertex_fans, d.boundary_vertices, d.boundary_junction_vertices,
            d.referenced_components, d.closed_referenced_components];
        let mut meta = Vec::with_capacity(16);
        for (i,count) in counts.into_iter().enumerate() {
            if i == 7 { meta.extend(split(t.signed_volume)); }
            let Ok(word) = u32::try_from(count) else { return Ok(None) };
            meta.push(word);
        }
        let native = device.raw_device();
        let upload = |label, data: &[u8]| native.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents: data, usage: STORAGE,
        });
        let sources = upload("offset source and exact prepared normals", bytemuck::cast_slice(&sources));
        let triangles = upload("offset immutable triangles and provenance", bytemuck::cast_slice(&faces));
        let metadata = upload("offset prepared input diagnostics", bytemuck::cast_slice(&meta));
        let hierarchy = upload("offset padded source hierarchy", bytemuck::cast_slice(&hierarchy(mesh)));
        let entries: Vec<_> = (0..7).map(|binding| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 6 { wgpu::BufferBindingType::Uniform }
                    else { wgpu::BufferBindingType::Storage { read_only: binding < 3 } },
                has_dynamic_offset: false, min_binding_size: None,
            },
        }).collect();
        let layout = native.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resident offset"), entries: &entries,
        });
        let pl = native.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resident offset"), bind_group_layouts: &[Some(&layout)], immediate_size: 0,
        });
        let shader = native.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("certified resident surface offset"),
            source: wgpu::ShaderSource::Wgsl(concat!(
                include_str!("../shaders/gpu_softf64.wgsl"), "\n",
                include_str!("../shaders/gpu_offset_pair_filter.wgsl"), "\n",
                include_str!("../shaders/gpu_offset_resident.wgsl"), "\n",
                include_str!("../shaders/gpu_offset_volume_blocks.wgsl")
            ).into()),
        });
        // Each 64-face block has five possible binade summaries. A summary
        // occupies two pairs of u32 words at the end of the terms buffer.
        let face_groups = face_count.div_ceil(64);
        let summary_groups = face_groups * 5;
        let summary_bytes = summary_groups * 16;
        let use_blocks = summary_groups <= u64::from(limits.max_compute_workgroups_per_dimension)
            && face_count * 8 + summary_bytes <= max_buffer
            && limits.max_compute_workgroup_storage_size >= 1024;
        let mut steps = vec![
            ("positions", vertex_count.div_ceil(64) as u32),
            ("triangle_terms", face_groups as u32),
            ("classify", face_groups as u32),
        ];
        let mut terms_bytes = face_count * 8;
        if use_blocks {
            terms_bytes += summary_bytes;
            steps.push(("summarize_volume", summary_groups as u32));
            steps.push(("volume_from_blocks", 1));
        } else {
            steps.push(("volume", 1));
        }
        let dispatches = steps.into_iter().map(|(entry, groups)| {
            let pipeline = native.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&pl), module: &shader, entry_point: Some(entry),
                compilation_options: Default::default(), cache: None,
            });
            (pipeline, groups)
        }).collect();
        Ok(Some(GpuPreparedCertifiedOffset {
            device: device.clone(), sources, triangles, hierarchy, metadata, layout, dispatches,
            source_volume_exponent: ((t.signed_volume.to_bits() >> 52) & 0x7ff) as u32,
            positions: buffer(device, "surface offset positions", vertex_count*16, STORAGE),
            terms: buffer(device, "ordered signed volume terms and summaries", terms_bytes, Usage::STORAGE),
            report: buffer(device, "exact offset certificate", 32, STORAGE | Usage::COPY_DST),
            vertices: vertex_count as u32, faces: face_count as u32,
            max_pairs: u32::try_from(opts.limits.maximum_candidate_pair_tests).unwrap_or(u32::MAX),
        }))
    }
}

impl GpuPreparedCertifiedOffset {
    /// Constructs and fences an independently owned complete result. A small flag
    /// readback decides whether every output face and candidate pair is certified.
    /// An inconclusive predicate, distance outside ±1/32, or an exceeded pair budget
    /// returns None for the caller to route through PreparedMeshOffset::apply.
    pub async fn try_surface(&mut self, distance: f64) -> Result<Option<GpuCertifiedSurfaceOffset>, GpuOffsetError> {
        if !distance.is_finite() { return Err(OffsetError::NonFiniteDistance.into()); }
        if distance.abs() > 1.0/32.0 { return Ok(None); }
        self.device.check_device()?;
        let native = self.device.raw_device();
        let [high,low] = split(distance);
        let words = [high,low,self.vertices,self.faces,0,self.max_pairs,self.source_volume_exponent,0];
        let params = native.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident surface operation"), contents: bytemuck::cast_slice(&words),
            usage: Usage::UNIFORM | Usage::COPY_SRC,
        });
        let bindings = [&self.sources, &self.triangles, &self.hierarchy, &self.positions, &self.report, &self.terms, &params];
        let entries: Vec<_> = bindings.iter().enumerate().map(|(i,b)| wgpu::BindGroupEntry {
            binding: i as u32, resource: b.as_entire_binding(),
        }).collect();
        let group = native.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident surface operation"), layout: &self.layout, entries: &entries,
        });
        let size = HEADER_WORDS*4 + self.positions.size() + self.triangles.size();
        let result = buffer(&self.device, "owned certified surface offset", size, STORAGE | Usage::COPY_DST);
        let staging = buffer(&self.device, "offset certificate flags", 8, Usage::COPY_DST | Usage::MAP_READ);
        let mut encoder = native.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.report,0,None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0,&group,&[]);
            for (pipeline, groups) in &self.dispatches {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(*groups,1,1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.report,0,&result,0,32);
        encoder.copy_buffer_to_buffer(&params,0,&result,32,8);
        encoder.copy_buffer_to_buffer(&self.metadata,0,&result,40,64);
        encoder.copy_buffer_to_buffer(&self.positions,0,&result,HEADER_WORDS*4,self.positions.size());
        encoder.copy_buffer_to_buffer(&self.triangles,0,&result,HEADER_WORDS*4+self.positions.size(),self.triangles.size());
        encoder.copy_buffer_to_buffer(&self.report,12,&staging,0,8);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let flags = read(&self.device,&staging,submission).await?;
        if flags.iter().any(|&byte| byte != 0) { return Ok(None); }
        Ok(Some(GpuCertifiedSurfaceOffset { device: self.device.clone(), buffer: result }))
    }
}
