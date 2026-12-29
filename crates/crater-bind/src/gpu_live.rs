//! One Boolean of two meshes, ready to run again whenever the second one
//! moves. The engine only names the triangles that stay and makes the ones
//! along the cut, so a new place costs no new upload of the meshes. The result
//! can be written straight into the caller's arrays, or put together on the
//! GPU, where it stays.
use std::sync::Arc;

use crater::{BooleanOperand, Mesh, MeshAttributes};
use rayon::prelude::*;

use super::*;
use crate::gpu::{Cut, GpuBooleanEngine};
use crate::placing::{check, scales_evenly, split_scale, transformed};

const IDENTITY: Mat4 = Mat4::IDENTITY;
/// Words of the selection that one thread writes at a time.
const BLOCK: usize = 1024;

pub struct LiveBoolean {
    operation: String,
    sheets: [u8; 2],
    open: [bool; 2],
    first: Arc<MeshHandle>,
    /// The second mesh as it came, and as the engine cuts with it: a matrix
    /// that stretches is worked into it, because the engine takes none.
    original: Arc<MeshHandle>,
    second: Option<Second>,
    /// The triangles of the first shape in the caller's numbers.
    drawn: Drawn,
    state: Option<State>,
}

struct Second {
    mesh: Arc<MeshHandle>,
    baked: Mat4,
    /// With the numbers after those of the first mesh.
    drawn: Drawn,
    uploaded: Option<Uploaded>,
}

struct Drawn {
    indices: Vec<u32>,
    sources: Vec<u32>,
}

struct State {
    cut: Cut,
    patch: MeshHandle,
    place: Mat4,
}

/// Both meshes on the GPU, for results that stay there.
struct Uploaded {
    drawn: wgpu::Buffer,
    /// Positions, normals, tangents, UVs and colours of both.
    first: Vec<Option<wgpu::Buffer>>,
    second: Vec<Option<wgpu::Buffer>>,
}

type Channel = (&'static str, usize, fn(&Mesh) -> Option<&[f32]>);
const CHANNELS: [Channel; 5] = [
    ("positions", 3, |m| Some(m.vertices().as_flattened())),
    ("normals", 3, |m| {
        m.attributes().normals.as_ref().map(|v| v.as_flattened())
    }),
    ("tangents", 4, |m| {
        m.attributes().tangents.as_ref().map(|v| v.as_flattened())
    }),
    ("uvs", 2, |m| {
        let uvs = m.attributes().tex_coords_0.as_ref();
        uvs.map(|v| v.as_flattened())
    }),
    ("colors", 4, |m| {
        m.attributes().colors_0.as_ref().map(|v| v.as_flattened())
    }),
];

impl Drawn {
    fn new(mesh: &MeshHandle, offset: u32) -> Result<Self> {
        let mut lists = mesh.drawn_triangles()?.into_iter().map(|list| list.0);
        let [mut indices, sources] = [(); 2].map(|()| lists.next().unwrap_or_default());
        if offset > 0 {
            indices.par_iter_mut().for_each(|v| *v += offset);
        }
        Ok(Self { indices, sources })
    }
}

impl LiveBoolean {
    /// `sheets` and `open` have an entry for each mesh: whether it is an open
    /// sheet, and whether it may be open.
    pub fn new(
        operation: &str,
        first: Arc<MeshHandle>,
        second: Arc<MeshHandle>,
        sheets: [u8; 2],
        open: [bool; 2],
    ) -> Result<Self> {
        crate::operation_named(operation)?;
        let [first, second] = matched([first, second])?;
        Ok(Self {
            operation: operation.into(),
            sheets,
            open,
            drawn: Drawn::new(&first, 0)?,
            first,
            original: second,
            second: None,
            state: None,
        })
    }

    /// Cuts with the second mesh at this place, in the space of the first.
    pub async fn place(&mut self, engine: &GpuBooleanEngine, matrix: Mat4) -> Result<()> {
        check(&matrix)?;
        let rest = self.prepare(&matrix)?;
        let second = self.second.as_ref().expect("just prepared");
        let place = rest.to_cols_array().to_vec();
        let operation = self.operation.clone();
        let sheets = self.sheets.to_vec();
        self.state = None;
        let cut = engine.cut(operation, &self.first, &second.mesh, place, sheets);
        let mut cut = cut.await?;
        let patch = cut.patch().ok_or_else(|| err("the cut has no triangles"))?;
        self.state = Some(State {
            cut,
            patch,
            place: rest,
        });
        Ok(())
    }

    fn prepare(&mut self, matrix: &Mat4) -> Result<Mat4> {
        if let Some(second) = &self.second {
            if second.baked == IDENTITY && scales_evenly(matrix) {
                return Ok(*matrix);
            }
            // Rounding makes the same stretch a little different every time.
            let rest = (matrix.as_dmat4() * second.baked.as_dmat4().inverse()).as_mat4();
            if second.baked != IDENTITY && scales_evenly(&rest) {
                return Ok(rest);
            }
        }
        let (baked, rest) = split_scale(matrix);
        let mesh = match &baked {
            None => self.original.clone(),
            Some(baked) => {
                let mesh = transformed(self.original.mesh(), baked)?;
                Arc::new(MeshHandle::from_mesh(mesh))
            }
        };
        let names = ["The first mesh", "The second mesh"];
        for (i, own) in [&self.first, &mesh].into_iter().enumerate() {
            if !self.open[i] {
                crate::check_closed(own, names[i])?;
            }
        }
        let drawn = Drawn::new(&mesh, self.first.mesh().vertex_count() as u32)?;
        self.second = Some(Second {
            mesh,
            baked: baked.unwrap_or(IDENTITY),
            drawn,
            uploaded: None,
        });
        Ok(rest)
    }

    fn parts(&self) -> Result<(&Second, &State)> {
        match (&self.second, &self.state) {
            (Some(second), Some(state)) => Ok((second, state)),
            _ => Err(crate::bad("there is no result yet: call move first")),
        }
    }

    /// Whether the result has this channel.
    pub fn has(&self, channel: &str) -> bool {
        let found = CHANNELS.iter().find(|(name, ..)| *name == channel);
        found.is_some_and(|(_, _, get)| get(self.first.mesh()).is_some())
    }

    /// Vertices and triangles of the result. Some of the vertices are not
    /// used, because those of both meshes keep their places.
    pub fn size(&self) -> Result<(usize, usize)> {
        let (second, state) = self.parts()?;
        let vertices = [&self.first, &second.mesh, &state.patch].map(|m| m.mesh().vertex_count());
        Ok((
            vertices.iter().sum(),
            state.kept() + state.patch.mesh().triangle_count(),
        ))
    }

    pub fn write_positions(&self, out: &mut [f32]) -> Result<()> {
        let (second, state) = self.parts()?;
        let (first, rest) = out.split_at_mut(self.first.mesh().vertex_count() * 3);
        let (middle, last) = rest.split_at_mut(second.mesh.mesh().vertex_count() * 3);
        copy(self.first.mesh().vertices().as_flattened(), first);
        let place = state.place;
        // The engine places the vertices in the same way, so that both parts
        // meet exactly.
        turned(second.mesh.mesh().vertices(), middle, |p| {
            place.transform_point3(p)
        });
        copy(state.patch.mesh().vertices().as_flattened(), last);
        Ok(())
    }

    pub fn write_normals(&self, out: &mut [f32]) -> Result<()> {
        let (second, state) = self.parts()?;
        let lists = [&self.first, &second.mesh].map(|m| m.mesh().attributes().normals.as_deref());
        let [Some(a), Some(b)] = lists else {
            return Err(crate::bad("the meshes have no normals"));
        };
        let (first, rest) = out.split_at_mut(a.len() * 3);
        let (middle, last) = rest.split_at_mut(b.len() * 3);
        copy(a.as_flattened(), first);
        let (turn, side) = (turn_of(&state.place), self.side());
        turned(b, middle, |n| turn.transform_vector3(n) * side);
        if let Some(patch) = &state.patch.mesh().attributes().normals {
            copy(patch.as_flattened(), last);
        }
        Ok(())
    }

    /// UVs and colours, which stay the same wherever the second mesh is.
    pub fn write_still(&self, channel: &str, out: &mut [f32]) -> Result<()> {
        let (second, state) = self.parts()?;
        let found = CHANNELS[3..].iter().find(|(name, ..)| *name == channel);
        let mut rest = out;
        for mesh in [&self.first, &second.mesh, &state.patch] {
            let values = found.and_then(|(_, _, get)| get(mesh.mesh()));
            let Some(values) = values.filter(|_| self.has(channel)) else {
                return Err(crate::bad(format!("the meshes have no {channel}")));
            };
            let own;
            (own, rest) = rest.split_at_mut(values.len());
            copy(values, own);
        }
        Ok(())
    }

    pub fn write_tangents(&self, out: &mut [f32]) -> Result<()> {
        let (second, state) = self.parts()?;
        let lists = [&self.first, &second.mesh, &state.patch];
        let lists = lists.map(|m| m.mesh().attributes().tangents.as_deref());
        let [Some(a), Some(b), Some(patch)] = lists else {
            return Err(crate::bad("the meshes have no tangents"));
        };
        let (first, rest) = out.split_at_mut(a.len() * 4);
        let (middle, last) = rest.split_at_mut(b.len() * 4);
        copy(a.as_flattened(), first);
        copy(
            turn_tangents(&state.place, self.side(), b).as_flattened(),
            middle,
        );
        copy(patch.as_flattened(), last);
        Ok(())
    }

    /// Subtracting shows the back of the second mesh.
    fn side(&self) -> f32 {
        if self.operation == "subtract" {
            -1.0
        } else {
            1.0
        }
    }

    pub fn write_indices(&self, out: &mut [u32]) -> Result<()> {
        let (second, state) = self.parts()?;
        let (words, prefix) = (state.cut.selection.words(), state.cut.selection.prefix());
        let (kept, patch) = out.split_at_mut(state.kept() * 3);
        let split = self.drawn.sources.len();
        let total = split + second.drawn.sources.len();
        let reversed = state.cut.b_reversed();
        let corners = |t: usize| -> [u32; 3] {
            let (list, t) = if t < split {
                (&self.drawn.indices, t)
            } else {
                (&second.drawn.indices, t - split)
            };
            [list[t * 3], list[t * 3 + 1], list[t * 3 + 2]]
        };
        // Every block of words knows where its triangles go.
        let mut rest = kept;
        let mut from = 0;
        let mut blocks = Vec::with_capacity(words.len() / BLOCK + 1);
        for (block, words) in words.chunks(BLOCK).enumerate() {
            let end = prefix
                .get((block + 1) * BLOCK)
                .map_or(state.kept(), |&count| count as usize);
            let (own, after) = rest.split_at_mut((end - from) * 3);
            blocks.push((block * BLOCK * 32, words, own));
            (rest, from) = (after, end);
        }
        blocks.into_par_iter().for_each(|(start, words, out)| {
            let mut out = out.as_chunks_mut::<3>().0.iter_mut();
            for (i, &word) in words.iter().enumerate() {
                let start = start + i * 32;
                if word == u32::MAX && start + 32 <= split {
                    let whole = &self.drawn.indices[start * 3..(start + 32) * 3];
                    for (to, from) in out.by_ref().zip(whole.as_chunks::<3>().0).take(32) {
                        *to = *from;
                    }
                    continue;
                }
                let mut word = word;
                while word != 0 {
                    let t = start + word.trailing_zeros() as usize;
                    word &= word - 1;
                    if t >= total {
                        break;
                    }
                    let [a, b, c] = corners(t);
                    if let Some(to) = out.next() {
                        *to = if reversed && t >= split {
                            [a, c, b]
                        } else {
                            [a, b, c]
                        };
                    }
                }
            }
        });
        let offset = (self.first.mesh().vertex_count() + second.mesh.mesh().vertex_count()) as u32;
        let from = state.patch.mesh().triangles().as_flattened();
        for (to, v) in patch.iter_mut().zip(from) {
            *to = v + offset;
        }
        Ok(())
    }

    /// For every triangle of the result the mesh it comes from, 0 or 1, and
    /// its number there.
    pub fn origins(&self) -> Result<Vec<(u32, u32)>> {
        let (second, state) = self.parts()?;
        let split = self.drawn.sources.len();
        let words = state.cut.selection.words().iter().enumerate();
        let mut origins = Vec::with_capacity(state.kept());
        for (i, &word) in words {
            let mut word = word;
            while word != 0 {
                let t = i * 32 + word.trailing_zeros() as usize;
                word &= word - 1;
                origins.push(match t.checked_sub(split) {
                    None => (0, self.drawn.sources[t]),
                    Some(t) => (1, second.drawn.sources[t]),
                });
            }
        }
        let shapes = [self.first.shape()?, second.mesh.shape()?];
        let patch = state.cut.selection.patch_provenance().iter();
        origins.extend(patch.map(|from| {
            let operand = usize::from(from.operand == BooleanOperand::B);
            (operand as u32, shapes[operand].source(from.source_triangle))
        }));
        Ok(origins)
    }

    /// The material of every triangle, when one of the meshes has any.
    pub fn materials(&self, origins: &[(u32, u32)]) -> Result<Option<Vec<u32>>> {
        let (second, _) = self.parts()?;
        let lists = [&self.first, &second.mesh].map(|m| m.mesh().triangle_materials());
        if lists == [None, None] {
            return Ok(None);
        }
        let of =
            |&(operand, t): &(u32, u32)| lists[operand as usize].map_or(0, |ids| ids[t as usize]);
        Ok(Some(origins.iter().map(of).collect()))
    }

    /// The result, put together on the GPU in buffers of its own.
    pub fn keep(&mut self, engine: &GpuMeshEngine) -> Result<GpuArrays> {
        let (vertices, triangles) = self.size()?;
        let materials = self.materials(&self.origins()?)?;
        let side = self.side();
        let second = self.second.as_mut().expect("size needs it");
        let state = self.state.as_ref().expect("size needs it");
        let uploaded = match &mut second.uploaded {
            Some(uploaded) => uploaded,
            none => none.insert(Uploaded {
                drawn: engine.words(&[&self.drawn.indices[..], &second.drawn.indices].concat()),
                first: on_gpu(engine, self.first.mesh()),
                second: on_gpu(engine, second.mesh.mesh()),
            }),
        };
        let (device, queue) = (engine.wgpu_device(), engine.device.preview_queue());
        let counts = [&self.first, &second.mesh].map(|m| m.mesh().vertex_count());
        let mut arrays = GpuArrays::new();
        let mut encoder = device.create_command_encoder(&Default::default());
        for (i, (name, size, _)) in CHANNELS.iter().enumerate() {
            let (Some(a), Some(b)) = (&uploaded.first[i], &uploaded.second[i]) else {
                continue;
            };
            let buffer = engine.empty(vertices * size);
            let bytes = counts.map(|count| (count * size * 4) as u64);
            encoder.copy_buffer_to_buffer(a, 0, &buffer, 0, bytes[0]);
            // The place of the others changes; a shader writes them.
            if i > 1 {
                encoder.copy_buffer_to_buffer(b, 0, &buffer, bytes[0], bytes[1]);
            }
            arrays = arrays.with(name, "f32", buffer, vertices * size);
        }
        queue.submit([encoder.finish()]);
        let indices = engine.empty(triangles * 3);

        let selection = [state.cut.selection.words(), state.cut.selection.prefix()].concat();
        let total = self.drawn.sources.len() + second.drawn.sources.len();
        let split = self.drawn.sources.len() as u32;
        let words = selection.len() as u32 / 2;
        engine.run(
            engine.shader(Shader::Compact),
            total as u32,
            &[total as u32, split, state.cut.b_reversed().into(), words],
            &[&engine.words(&selection), &uploaded.drawn, &indices],
        );

        let buffer = |name: &str| {
            arrays
                .arrays
                .iter()
                .find(|(n, ..)| *n == name)
                .map(|a| &a.2)
        };
        let positions = buffer("positions").expect("always there");
        let normals = buffer("normals");
        let nothing = engine.empty(1);
        let turn = turn_of(&state.place);
        let mut parameters: Vec<u32> = [state.place, turn]
            .iter()
            .flat_map(|m| m.to_cols_array())
            .map(f32::to_bits)
            .collect();
        let count = counts[1] as u32;
        let front = side.to_bits();
        parameters.extend([count, counts[0] as u32, 0, front, normals.is_some().into()]);
        let loose = uploaded.second[1].as_ref().unwrap_or(&nothing);
        let target = engine.empty(1);
        engine.run(
            engine.shader(Shader::Place),
            count,
            &parameters,
            &[
                uploaded.second[0].as_ref().expect("always there"),
                loose,
                positions,
                normals.unwrap_or(&target),
            ],
        );

        if let (Some(to), Some(from)) = (
            buffer("tangents"),
            &second.mesh.mesh().attributes().tangents,
        ) {
            // Rare and small enough to turn here.
            let place = turn_tangents(&state.place, side, from);
            queue.write_buffer(to, counts[0] as u64 * 16, bytemuck::cast_slice(&place));
        }
        let patch = state.patch.mesh();
        if patch.triangle_count() > 0 {
            let start = (counts[0] + counts[1]) as u64;
            for (name, size, get) in CHANNELS {
                if let (Some(to), Some(from)) = (buffer(name), get(patch)) {
                    let at = start * size as u64 * 4;
                    queue.write_buffer(to, at, bytemuck::cast_slice(from));
                }
            }
            let own = patch.triangles().as_flattened().iter();
            let own: Vec<u32> = own.map(|v| v + start as u32).collect();
            let at = state.kept() as u64 * 12;
            queue.write_buffer(&indices, at, bytemuck::cast_slice(&own));
        }
        arrays = arrays.with("indices", "u32", indices, triangles * 3);
        if let Some(materials) = materials {
            arrays = arrays.with("materials", "u32", engine.words(&materials), triangles);
        }
        Ok(arrays)
    }
}

impl GpuMeshEngine {
    /// A mesh that the CPU finished, on the GPU.
    pub fn upload(&self, mesh: &Mesh) -> GpuArrays {
        let mut arrays = GpuArrays::new();
        for (name, _, get) in CHANNELS {
            if let Some(values) = get(mesh) {
                arrays = arrays.with(name, "f32", self.floats(values), values.len());
            }
        }
        let indices = mesh.triangles().as_flattened();
        arrays = arrays.with("indices", "u32", self.words(indices), indices.len());
        if let Some(ids) = mesh.triangle_materials() {
            arrays = arrays.with("materials", "u32", self.words(ids), ids.len());
        }
        arrays
    }

    /// Why the GPU cannot be used any more.
    pub fn lost(&self) -> Option<String> {
        self.device
            .check_device()
            .err()
            .map(|error| error.to_string())
    }

    /// The name of the GPU and of the interface to it.
    pub fn adapter(&self) -> (String, String) {
        let backend = format!("{:?}", self.device.adapter_backend());
        (self.device.adapter_name().into(), backend.to_lowercase())
    }
}

/// How directions turn, with the length taken out.
fn turn_of(place: &Mat4) -> Mat4 {
    let size = place.x_axis.truncate().length();
    let mut turn = *place;
    if size > 0.0 {
        for axis in [&mut turn.x_axis, &mut turn.y_axis, &mut turn.z_axis] {
            *axis /= size;
        }
    }
    turn.w_axis = IDENTITY.w_axis;
    turn
}

fn turn_tangents(place: &Mat4, side: f32, from: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let turn = turn_of(place);
    let flip = if place.determinant() < 0.0 {
        -side
    } else {
        side
    };
    let one = |&[x, y, z, hand]: &[f32; 4]| {
        let v = turn.transform_vector3(Vec3::new(x, y, z));
        [v.x, v.y, v.z, hand * flip]
    };
    from.iter().map(one).collect()
}

impl State {
    fn kept(&self) -> usize {
        self.cut.selection.kept().iter().sum()
    }
}

fn on_gpu(engine: &GpuMeshEngine, mesh: &Mesh) -> Vec<Option<wgpu::Buffer>> {
    let send = |(_, _, get): &Channel| get(mesh).map(|values| engine.floats(values));
    CHANNELS.iter().map(send).collect()
}

fn copy(from: &[f32], to: &mut [f32]) {
    let size = 1 << 16;
    to.par_chunks_mut(size)
        .zip(from.par_chunks(size))
        .for_each(|(to, from)| to[..from.len()].copy_from_slice(from));
}

fn turned(from: &[[f32; 3]], to: &mut [f32], turn: impl Fn(Vec3) -> Vec3 + Sync) {
    let size = 1 << 14;
    let to = to.as_chunks_mut::<3>().0;
    to.par_chunks_mut(size)
        .zip(from.par_chunks(size))
        .for_each(|(to, from)| {
            for (to, from) in to.iter_mut().zip(from) {
                *to = turn(Vec3::from(*from)).to_array();
            }
        });
}

/// Both meshes with the same channels, because their vertices share one list.
/// The rules are those of [`crate::attributes::attach`].
fn matched(meshes: [Arc<MeshHandle>; 2]) -> Result<[Arc<MeshHandle>; 2]> {
    let has =
        |get: fn(&MeshAttributes) -> bool| meshes.each_ref().map(|m| get(m.mesh().attributes()));
    let normals = has(|a| a.normals.is_some());
    let tangents = has(|a| a.tangents.is_some());
    let uvs = has(|a| a.tex_coords_0.is_some());
    let colors = has(|a| a.colors_0.is_some());
    let fits = |own: [bool; 2]| own[0] == own[1];
    if [normals, tangents, uvs, colors].into_iter().all(fits) {
        return Ok(meshes);
    }
    let any = |own: [bool; 2]| own[0] || own[1];
    let both = |mesh: Arc<MeshHandle>| -> Result<Arc<MeshHandle>> {
        let flat = any(normals) && mesh.mesh().attributes().normals.is_none();
        let mesh = if flat {
            flattened(mesh.mesh())?
        } else {
            mesh.mesh().clone()
        };
        let (count, own) = (mesh.vertex_count(), mesh.attributes());
        let attributes = MeshAttributes {
            normals: own.normals.clone(),
            // A tangent cannot be made up.
            tangents: own.tangents.clone().filter(|_| tangents == [true; 2]),
            tex_coords_0: any(uvs).then(|| {
                own.tex_coords_0
                    .clone()
                    .unwrap_or_else(|| vec![[0.0; 2]; count])
            }),
            colors_0: any(colors).then(|| {
                own.colors_0
                    .clone()
                    .unwrap_or_else(|| vec![[1.0; 4]; count])
            }),
        };
        let mesh = Mesh::new_with_attributes_deferred(
            mesh.vertices().to_vec(),
            mesh.triangles().to_vec(),
            attributes,
            mesh.triangle_materials().map(<[u32]>::to_vec),
        );
        Ok(Arc::new(MeshHandle::from_mesh(mesh.map_err(err)?)))
    };
    let [a, b] = meshes;
    Ok([both(a)?, both(b)?])
}

/// Every triangle with corners of its own, so that each can have its flat
/// normal.
fn flattened(mesh: &Mesh) -> Result<Mesh> {
    let corners = mesh.triangles().as_flattened();
    fn spread<T: Copy>(corners: &[u32], values: &[T]) -> Vec<T> {
        corners.iter().map(|&v| values[v as usize]).collect()
    }
    let own = mesh.attributes();
    let normals =
        (0..mesh.triangle_count()).flat_map(|t| [crate::flat_normal(mesh, t).to_array(); 3]);
    let attributes = MeshAttributes {
        normals: Some(normals.collect()),
        tangents: None,
        tex_coords_0: own.tex_coords_0.as_ref().map(|v| spread(corners, v)),
        colors_0: own.colors_0.as_ref().map(|v| spread(corners, v)),
    };
    let numbers: Vec<u32> = (0..corners.len() as u32).collect();
    Mesh::new_with_attributes_deferred(
        spread(corners, mesh.vertices()),
        rows(&numbers, "indices")?,
        attributes,
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .map_err(err)
}
