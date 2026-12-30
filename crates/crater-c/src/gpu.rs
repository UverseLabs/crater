//! The GPU, and what stays in its memory.
use std::ffi::{CString, c_char, c_void};
use std::sync::Arc;

use bytemuck::cast_slice_mut;
use crater_bind::Result;
use crater_bind::calls::forms::{form, snake};
use crater_bind::calls::gpu::{self as shared, Answer, Gpu, Moved, write_live};
use crater_bind::calls::kept::{Kept, Read};
use crater_bind::calls::ops::Out;

use crate::ask::Ask;
use crate::details::{collects, noted};
use crate::mesh::{CraterMesh, matrix};
use crate::status::{CraterStatus, c_text, call, free, give, list, object, place, wrong};
use crate::value::{CraterKind, CraterResult, Node};

/// A connection to the GPU. Several threads can use it at the same time. Free
/// it with `crater_gpu_free`.
pub struct CraterGpu(pub(crate) Arc<Gpu>, [CString; 4]);

/// A mesh in the memory of the GPU. Free it with `crater_gpu_mesh_free`.
#[derive(Clone)]
pub struct CraterGpuMesh(pub(crate) Arc<shared::GpuMesh>);

/// Arrays in the memory of the GPU. Free it with `crater_gpu_result_free`.
pub struct CraterGpuResult {
    kept: Arc<Kept>,
    operation: &'static str,
    names: Vec<CString>,
}

/// A Boolean of two meshes that runs again whenever the second one moves.
/// Free it with `crater_gpu_preview_free`.
pub struct CraterGpuPreview(pub(crate) shared::Preview);

impl CraterGpu {
    pub(crate) fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let about = gpu.adapter()?.map(|text| c_text(&text));
        Ok(Self(gpu, about))
    }
}

impl CraterGpuMesh {
    pub(crate) fn new(mesh: shared::GpuMesh) -> Self {
        Self(Arc::new(mesh))
    }
}

/// What an operation on the GPU returned.
pub(crate) enum Left {
    Here(Node),
    Kept(CraterGpuResult),
}

impl Left {
    pub fn of(operation: &'static str, answer: Answer) -> Self {
        let mesh = |mesh| Node::GpuMesh(CraterGpuMesh::new(mesh));
        Self::Here(match answer {
            Answer::Plain(out) => Node::of(operation, out),
            Answer::Mesh(own, fields) if fields.is_empty() => mesh(own),
            Answer::Mesh(own, fields) => {
                let own = [("mesh".to_owned(), mesh(own))].into_iter();
                Node::object(own.chain(fields.into_iter().map(|(name, value)| {
                    let value = Node::named(operation, &name, value);
                    (snake(&name), value)
                })))
            }
            Answer::Many(all) => Node::list(all.into_iter().map(mesh)),
            Answer::Sides(sides) => {
                let sides = sides.map(|side| side.map_or(Node::Nothing, mesh));
                Node::object(["front", "back"].into_iter().zip(sides))
            }
            Answer::Kept(kept) => return Self::Kept(CraterGpuResult::new(operation, kept)),
        })
    }

    pub fn mesh(self) -> Result<CraterMesh> {
        match self {
            Self::Here(Node::Mesh(mesh)) => Ok(mesh),
            _ => Err(other()),
        }
    }
    pub fn gpu_mesh(self) -> Result<CraterGpuMesh> {
        match self {
            Self::Here(Node::GpuMesh(mesh)) => Ok(mesh),
            _ => Err(other()),
        }
    }
    pub fn node(self) -> Result<Node> {
        match self {
            Self::Here(node) => Ok(node),
            Self::Kept(_) => Err(other()),
        }
    }
    /// `None` where the operation found nothing.
    pub fn kept(self) -> Result<Option<CraterGpuResult>> {
        match self {
            Self::Kept(kept) => Ok(Some(kept)),
            Self::Here(Node::Nothing) => Ok(None),
            Self::Here(_) => Err(other()),
        }
    }
}

fn other() -> crater_bind::host::Error {
    crater_bind::host::Error::of(
        crater_bind::host::ErrorKind::Bug,
        "Crater has a bug here, please report it: the result has another type",
    )
}

impl CraterGpuResult {
    pub(crate) fn array(&self, index: usize) -> Result<&Kept> {
        if index >= self.kept.open()?.parts.len() {
            return Err(no_array(index));
        }
        Ok(&self.kept)
    }

    fn new(operation: &'static str, kept: Kept) -> Self {
        let parts = kept.open().map(|contents| {
            let names = contents.parts.iter().map(|part| c_text(&snake(&part.name)));
            names.collect()
        });
        Self {
            names: parts.unwrap_or_default(),
            kept: Arc::new(kept),
            operation,
        }
    }
}

/// Connects to the fastest GPU. That takes a moment, so keep it. An error
/// says why there is none, and nothing goes to the CPU by itself.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_new(out: *mut *mut CraterGpu) -> CraterStatus {
    call(|| {
        let out = unsafe { place(out) }?;
        #[cfg(all(windows, feature = "dx12"))]
        crate::compiler::load();
        give(out, CraterGpu::new(Gpu::start()?)?);
        Ok(())
    })
}

/// Text about a GPU, which belongs to it.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterGpuText {
    /// The name of the GPU.
    CRATER_GPU_TEXT_NAME = 0,
    /// The graphics system: `metal`, `vulkan`, `dx12` or `gl`.
    CRATER_GPU_TEXT_BACKEND = 1,
    /// `discrete`, `integrated`, `virtual`, `cpu` or `other`.
    CRATER_GPU_TEXT_KIND = 2,
    CRATER_GPU_TEXT_DRIVER = 3,
}

/// `which` is a `CraterGpuText`. NULL for another number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_text(gpu: *const CraterGpu, which: i32) -> *const c_char {
    let own = unsafe { gpu.as_ref() };
    let text = own.and_then(|gpu| gpu.1.get(usize::try_from(which).ok()?));
    text.map_or(std::ptr::null(), |text| text.as_ptr())
}

/// Ends the connection and frees everything on the GPU, also what other
/// handles still show. They give errors from then on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_close(gpu: *const CraterGpu) -> CraterStatus {
    call(|| {
        unsafe { object(gpu, "gpu") }?.0.close();
        Ok(())
    })
}

/// Frees the handle. The connection ends when nothing on the GPU needs it any
/// more. NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_free(gpu: *mut CraterGpu) {
    unsafe { free(gpu) }
}

/// Frees what the GPU holds for a mesh. It goes with the mesh anyway.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_release(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        object(gpu, "gpu")?.0.release(&object(mesh, "mesh")?.shared);
        Ok(())
    })
}

// Meshes on the GPU.

/// A second handle for the same mesh. Nothing is copied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_share(
    mesh: *const CraterGpuMesh,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        give(out, object(mesh, "mesh")?.clone());
        Ok(())
    })
}

/// NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_free(mesh: *mut CraterGpuMesh) {
    unsafe { free(mesh) }
}

/// Copies the mesh into ordinary memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_read(
    mesh: *const CraterGpuMesh,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let mesh = &object(mesh, "mesh")?.0;
        let read = Arc::new(mesh.read()?);
        give(out, CraterMesh::shared(read, mesh.operands.clone()));
        Ok(())
    })
}

/// What there is to know about a mesh on the GPU without a copy.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGpuMeshInfo {
    /// After a Boolean some vertices are not used by any triangle.
    pub vertex_count: usize,
    pub triangle_count: usize,
    /// 1 when the CPU finished the mesh, and it was copied to the GPU.
    pub uploaded: u8,
    pub has_normals: u8,
    pub has_uvs: u8,
    pub has_colors: u8,
    pub has_tangents: u8,
    pub has_materials: u8,
}

fn info(
    size: (usize, usize),
    uploaded: bool,
    has: impl Fn(&str) -> Result<bool>,
) -> Result<CraterGpuMeshInfo> {
    let has = |name: &str| Ok::<_, crater_bind::host::Error>(u8::from(has(name)?));
    Ok(CraterGpuMeshInfo {
        vertex_count: size.0,
        triangle_count: size.1,
        uploaded: uploaded.into(),
        has_normals: has("normals")?,
        has_uvs: has("uvs")?,
        has_colors: has("colors")?,
        has_tangents: has("tangents")?,
        has_materials: has("materials")?,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_info(
    mesh: *const CraterGpuMesh,
    out: *mut CraterGpuMeshInfo,
) -> CraterStatus {
    call(|| unsafe {
        let mesh = &object(mesh, "mesh")?.0;
        let out = out.as_mut().ok_or_else(|| wrong("out is NULL"))?;
        *out = info(mesh.size, mesh.uploaded, |name| mesh.has(name))?;
        Ok(())
    })
}

/// The caller's own memory for the arrays of a mesh. What stays NULL is not
/// copied. `vertex_count` and `triangle_count` say for how many there is room.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMeshMemory {
    /// Three numbers for each vertex.
    pub positions: *mut f32,
    /// Three corners for each triangle.
    pub indices: *mut u32,
    pub normals: *mut f32,
    /// Two numbers for each vertex.
    pub uvs: *mut f32,
    /// Four numbers for each vertex.
    pub colors: *mut f32,
    /// Four numbers for each vertex.
    pub tangents: *mut f32,
    /// A number for each triangle.
    pub materials: *mut u32,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

type Floats<'a> = Vec<(&'static str, &'a mut [f32])>;
type Words<'a> = Vec<(&'static str, &'a mut [u32])>;

impl CraterMeshMemory {
    /// The part of each array that a mesh of this size fills.
    unsafe fn arrays<'a>(&self, size: (usize, usize)) -> Result<(Floats<'a>, Words<'a>)> {
        unsafe fn part<'a, T>(from: *mut T, length: usize, name: &str) -> Result<&'a mut [T]> {
            if !from.is_aligned() {
                return Err(wrong(format!("{name} is not aligned")));
            }
            Ok(unsafe { std::slice::from_raw_parts_mut(from, length) })
        }
        let floats = [
            ("positions", self.positions, 3),
            ("normals", self.normals, 3),
            ("uvs", self.uvs, 2),
            ("colors", self.colors, 4),
            ("tangents", self.tangents, 4),
        ];
        let words = [
            ("indices", self.indices, 3),
            ("materials", self.materials, 1),
        ];
        let room = |name: &str, own: usize, needed: usize| {
            if own >= needed {
                return Ok(());
            }
            Err(wrong(format!(
                "{name} has room for {own} rows, but the result needs {needed}"
            )))
        };
        let (mut own_floats, mut own_words) = (Vec::new(), Vec::new());
        for (name, from, columns) in floats {
            if !from.is_null() {
                room(name, self.vertex_count, size.0)?;
                own_floats.push((name, unsafe { part(from, size.0 * columns, name) }?));
            }
        }
        for (name, from, columns) in words {
            if !from.is_null() {
                room(name, self.triangle_count, size.1)?;
                own_words.push((name, unsafe { part(from, size.1 * columns, name) }?));
            }
        }
        Ok((own_floats, own_words))
    }
}

/// Copies arrays of the mesh from the GPU into your memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_read_into(
    mesh: *const CraterGpuMesh,
    memory: *const CraterMeshMemory,
) -> CraterStatus {
    call(|| unsafe {
        let mesh = &object(mesh, "mesh")?.0;
        let (floats, words) = object(memory, "memory")?.arrays(mesh.size)?;
        let floats = floats
            .into_iter()
            .map(|(name, all)| (name, cast_slice_mut(all)));
        let words = words
            .into_iter()
            .map(|(name, all)| (name, cast_slice_mut(all)));
        mesh.read_into(floats.chain(words).collect())?;
        Ok(())
    })
}

// Arrays on the GPU.

/// NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_free(result: *mut CraterGpuResult) {
    unsafe { free(result) }
}

/// Copies the result into ordinary memory, with the same fields that the
/// operation has on the CPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_read(
    result: *const CraterGpuResult,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let result = object(result, "result")?;
        let node = match result.kept.read()? {
            Read::Value(value) => Node::of(result.operation, Out::Value(value)),
            Read::Lines(lines) => Node::lines(result.operation, &lines),
        };
        give(out, CraterResult::new(node));
        Ok(())
    })
}

/// 1 when the CPU finished the result, and it was copied to the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_uploaded(result: *const CraterGpuResult) -> u8 {
    unsafe { result.as_ref() }.map_or(0, |result| result.kept.uploaded.into())
}

/// How many arrays there are.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_count(result: *const CraterGpuResult) -> usize {
    unsafe { result.as_ref() }.map_or(0, |result| result.names.len())
}

/// One array on the GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGpuArrayInfo {
    /// It belongs to the result.
    pub name: *const c_char,
    /// The type of its numbers, such as `CRATER_KIND_FLOATS`.
    pub kind: CraterKind,
    /// How many numbers it has.
    pub count: usize,
    /// How many of them belong together.
    pub columns: usize,
    /// How much memory a copy needs.
    pub bytes: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_info(
    result: *const CraterGpuResult,
    index: usize,
    out: *mut CraterGpuArrayInfo,
) -> CraterStatus {
    call(|| unsafe {
        let result = object(result, "result")?;
        let out = out.as_mut().ok_or_else(|| wrong("out is NULL"))?;
        let contents = result.kept.open()?;
        let part = contents.parts.get(index).ok_or_else(|| no_array(index))?;
        let shape = form(&result.kept.operation, &part.name, part.kind).shape(part.length);
        *out = CraterGpuArrayInfo {
            name: result.names[index].as_ptr(),
            kind: match part.kind {
                "f32" => CraterKind::CRATER_KIND_FLOATS,
                "i32" => CraterKind::CRATER_KIND_INTS,
                "u32" => CraterKind::CRATER_KIND_UINTS,
                _ => CraterKind::CRATER_KIND_BYTES,
            },
            count: part.length,
            columns: if shape.len() > 1 {
                shape[shape.len() - 1]
            } else {
                1
            },
            bytes: part.bytes(),
        };
        Ok(())
    })
}

fn no_array(index: usize) -> crater_bind::host::Error {
    wrong(format!("the result has no array {index}"))
}

/// Copies one array from the GPU into your memory, which has `bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_read_into(
    result: *const CraterGpuResult,
    index: usize,
    memory: *mut c_void,
    bytes: usize,
) -> CraterStatus {
    call(|| unsafe {
        let result = object(result, "result")?;
        let contents = result.kept.open()?;
        let part = contents.parts.get(index).ok_or_else(|| no_array(index))?;
        let needed = part.bytes();
        if needed == 0 {
            return Ok(());
        }
        if memory.is_null() || bytes < needed {
            return Err(wrong(format!("the array needs {needed} bytes, not {bytes}")).into());
        }
        let out = std::slice::from_raw_parts_mut(memory.cast::<u8>(), needed);
        result.kept.read_part_into(index, out)?;
        Ok(())
    })
}

// Meshes that move.

unsafe fn positions(from: *const f32, count: usize) -> Result<Vec<f32>> {
    let all = unsafe { list(from, count.saturating_mul(3), "positions") }?;
    if all.iter().any(|number| !number.is_finite()) {
        return Err(wrong("positions has a number that is not finite"));
    }
    Ok(all.to_vec())
}

/// A copy of a mesh with other positions, for animated meshes. What the GPU
/// holds for rays and nearest points moves over to the copy, so they go on
/// without preparing it again. Pass the copy the next time. `count` is the
/// number of vertices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_move_vertices(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    positions: *const f32,
    count: usize,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let (gpu, mesh) = (&object(gpu, "gpu")?.0, object(mesh, "mesh")?.shared.full()?);
        let positions = self::positions(positions, count)?;
        let shared = noted("move_vertices", || gpu.move_vertices(&mesh, &positions))?;
        give(
            out,
            CraterMesh {
                shared,
                operands: None,
            },
        );
        Ok(())
    })
}

/// Where the new positions of a mesh are. Exactly one of the three is there.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterNewPositions {
    /// Three numbers for each vertex, in ordinary memory.
    pub positions: *const f32,
    pub count: usize,
    /// Or the vertices of a mesh on the GPU.
    pub mesh: *const CraterGpuMesh,
    /// Or an array on the GPU with three numbers for each vertex.
    pub result: *const CraterGpuResult,
    /// The number of the array in `result`.
    pub index: usize,
}

impl CraterNewPositions {
    unsafe fn moved(&self) -> Result<Moved> {
        let own = unsafe {
            (
                self.positions.as_ref(),
                self.mesh.as_ref(),
                self.result.as_ref(),
            )
        };
        match own {
            (Some(_), None, None) => Ok(Moved::Here(unsafe {
                positions(self.positions, self.count)
            }?)),
            (None, Some(mesh), None) => Ok(Moved::Mesh(mesh.0.clone())),
            (None, None, Some(result)) => {
                let contents = result.kept.open()?;
                let part = contents
                    .parts
                    .get(self.index)
                    .ok_or_else(|| no_array(self.index))?;
                let shape = form(&result.kept.operation, &part.name, part.kind).shape(part.length);
                if part.kind != "f32" || shape.len() != 2 || shape[1] != 3 {
                    return Err(wrong(
                        "positions must be an array with three numbers for each vertex",
                    ));
                }
                Ok(Moved::List(result.kept.clone(), self.index))
            }
            _ => Err(wrong("pass one of positions, mesh and result")),
        }
    }
}

/// The same with a result that stays on the GPU. `crater_gpu_chain_raycast`
/// and `crater_gpu_chain_closest_points` take it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_move_vertices(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    positions: *const CraterNewPositions,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let (gpu, mesh) = (&object(gpu, "gpu")?.0, object(mesh, "mesh")?.shared.full()?);
        let moved = object(positions, "positions")?.moved()?;
        let kept = noted("move_vertices", || gpu.move_vertices_kept(&mesh, &moved))?;
        give(out, CraterGpuMesh::new(kept));
        Ok(())
    })
}

/// The same for a mesh that is only on the GPU. It has to come from
/// `crater_gpu_keep_move_vertices` or from here, and it goes in only once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_chain_keep_move_vertices(
    gpu: *const CraterGpu,
    mesh: *const CraterGpuMesh,
    positions: *const CraterNewPositions,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let (gpu, mesh) = (&object(gpu, "gpu")?.0, &object(mesh, "mesh")?.0);
        let moved = object(positions, "positions")?.moved()?;
        let kept = noted("move_vertices", || gpu.move_on_gpu(mesh, &moved))?;
        give(out, CraterGpuMesh::new(kept));
        Ok(())
    })
}

/// The bytes of a binary PLY file, written by the GPU. `crater_write_bytes`
/// has the other formats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_to_ply(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let mut ask = Ask::new("ply", "ply");
        ask.mesh(mesh, "mesh")?;
        give(
            out,
            CraterResult::new(ask.gpu(&object(gpu, "gpu")?.0, None, false)?.node()?),
        );
        Ok(())
    })
}

/// The same, and the bytes stay on the GPU. The CPU writes a mesh with more
/// than positions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_keep_to_ply(
    gpu: *const CraterGpu,
    mesh: *const CraterMesh,
    out: *mut *mut CraterGpuResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let mut ask = Ask::new("ply", "ply");
        ask.mesh(mesh, "mesh")?;
        let kept = ask.gpu(&object(gpu, "gpu")?.0, None, true)?.kept()?;
        give(out, kept.ok_or_else(other)?);
        Ok(())
    })
}

// Previews.

impl CraterGpuPreview {
    pub(crate) unsafe fn start(
        gpu: *const CraterGpu,
        mut ask: Ask<'_>,
        out: *mut *mut Self,
    ) -> Result<()> {
        let out = unsafe { place(out) }?;
        let gpu = &unsafe { object(gpu, "gpu") }?.0;
        give(out, Self(gpu.preview(&ask.job()?)?));
        Ok(())
    }
}

/// Puts the second mesh into this place, and cuts. `matrix` has 16 numbers,
/// column after column.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_move(
    preview: *const CraterGpuPreview,
    matrix: *const f32,
) -> CraterStatus {
    call(|| unsafe {
        object(preview, "preview")?
            .0
            .place(self::matrix(matrix, "matrix")?)?;
        Ok(())
    })
}

/// The size of the result. Some vertices are not used by any triangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_info(
    preview: *const CraterGpuPreview,
    out: *mut CraterGpuMeshInfo,
) -> CraterStatus {
    call(|| unsafe {
        let preview = &object(preview, "preview")?.0;
        let out = out.as_mut().ok_or_else(|| wrong("out is NULL"))?;
        *out = info(preview.size()?, false, |name| preview.has(name))?;
        Ok(())
    })
}

/// Copies arrays of the result into your memory. What lies behind the result
/// there stays as it was.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_read_into(
    preview: *const CraterGpuPreview,
    memory: *const CraterMeshMemory,
) -> CraterStatus {
    call(|| unsafe {
        let preview = &object(preview, "preview")?.0;
        let mut live = preview.live.lock();
        let live = live
            .as_mut()
            .ok_or_else(|| wrong("this Preview was closed"))?;
        let (floats, words) = object(memory, "memory")?.arrays(live.size()?)?;
        write_live(live, floats, words)?;
        Ok(())
    })
}

/// The result as a mesh of its own, without unused vertices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_read(
    preview: *const CraterGpuPreview,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let (mesh, operands) = object(preview, "preview")?.0.read()?;
        give(out, CraterMesh::shared(Arc::new(mesh), Some(operands)));
        Ok(())
    })
}

/// The result in the memory of the GPU. Later moves do not change it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_keep(
    preview: *const CraterGpuPreview,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        give(
            out,
            CraterGpuMesh::new(object(preview, "preview")?.0.keep()?),
        );
        Ok(())
    })
}

/// NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_free(preview: *mut CraterGpuPreview) {
    unsafe { free(preview) }
}

// Many meshes at once.

/// Calls of one operation that the GPU works on at the same time, so it waits
/// for the CPU only once. After `crater_details_start` they run one after the
/// other. Free it with `crater_gpu_batch_free`.
pub struct CraterGpuBatch<'a> {
    gpu: Arc<Gpu>,
    calls: Vec<Ask<'a>>,
}

/// Begins a batch. The arrays that you pass to it have to stay until it ran.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_new<'a>(
    gpu: *const CraterGpu,
    out: *mut *mut CraterGpuBatch<'a>,
) -> CraterStatus {
    call(|| {
        let out = unsafe { place(out) }?;
        let gpu = unsafe { object(gpu, "gpu") }?.0.clone();
        give(
            out,
            CraterGpuBatch {
                gpu,
                calls: Vec::new(),
            },
        );
        Ok(())
    })
}

/// NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_free(batch: *mut CraterGpuBatch<'_>) {
    unsafe { free(batch) }
}

impl<'a> CraterGpuBatch<'a> {
    pub(crate) unsafe fn add(batch: *mut Self, ask: Ask<'a>) -> Result<()> {
        let batch = unsafe { batch.as_mut() }.ok_or_else(|| wrong("batch is NULL"))?;
        if batch
            .calls
            .first()
            .is_some_and(|first| first.names() != ask.names())
        {
            return Err(wrong("a batch has calls of only one operation"));
        }
        batch.calls.push(ask);
        Ok(())
    }

    fn run(&mut self, keep: bool) -> Result<Vec<Left>> {
        let calls = std::mem::take(&mut self.calls);
        if collects() {
            // One after the other, because each has something to tell.
            let one = |ask: Ask<'a>| ask.gpu(&self.gpu, None, keep);
            return calls.into_iter().map(one).collect();
        }
        let Some(first) = calls.first() else {
            return Ok(Vec::new());
        };
        let (operation, name) = first.names();
        // Two calls for one mesh share what the GPU holds for it, so they
        // cannot run at the same time. The caller sees no difference.
        let mut left = calls
            .into_iter()
            .map(Ask::parts)
            .collect::<Result<Vec<_>>>()?;
        let mut found: Vec<Option<Left>> = left.iter().map(|_| None).collect();
        let mut waiting: Vec<_> = left.drain(..).enumerate().collect();
        while !waiting.is_empty() {
            let mut seen = Vec::new();
            let (mut now, mut later, mut at) = (Vec::new(), Vec::new(), Vec::new());
            for (i, call) in waiting {
                let mesh = Arc::as_ptr(&crater_bind::calls::Call::one(&call.0)?);
                if seen.contains(&mesh) {
                    later.push((i, call));
                } else {
                    seen.push(mesh);
                    at.push(i);
                    now.push(call);
                }
            }
            waiting = later;
            let task = self.gpu.prepare_many(name, now, keep)?;
            let task = task.ok_or_else(|| wrong(format!("a batch cannot have {operation}")))?;
            for (i, answer) in at.into_iter().zip(crater_bind::calls::guarded(task)?) {
                found[i] = Some(Left::of(operation, answer));
            }
        }
        Ok(found.into_iter().flatten().collect())
    }
}

unsafe fn slots<'a, T>(from: *mut *mut T, count: usize, needed: usize) -> Result<&'a mut [*mut T]> {
    if count != needed {
        return Err(wrong(format!(
            "the batch has {needed} calls, and there is room for {count}"
        )));
    }
    if count == 0 {
        return Ok(&mut []);
    }
    if from.is_null() {
        return Err(wrong("the place for the results is NULL"));
    }
    let all = unsafe { std::slice::from_raw_parts_mut(from, count) };
    all.fill(std::ptr::null_mut());
    Ok(all)
}

/// Runs the calls, and empties the batch. `out` has room for one result for
/// each call, in the same order. For an operation that returns a mesh, its
/// value is that mesh.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_run(
    batch: *mut CraterGpuBatch<'_>,
    out: *mut *mut CraterResult,
    count: usize,
) -> CraterStatus {
    call(|| unsafe {
        let batch = batch.as_mut().ok_or_else(|| wrong("batch is NULL"))?;
        let out = slots(out, count, batch.calls.len())?;
        let all = batch.run(false)?.into_iter().map(Left::node);
        for (out, node) in out.iter_mut().zip(all.collect::<Result<Vec<_>>>()?) {
            give(out, CraterResult::new(node));
        }
        Ok(())
    })
}

/// The same with results that stay on the GPU: `meshes` for operations that
/// return a mesh, and `results` for the others. The other one is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_batch_keep(
    batch: *mut CraterGpuBatch<'_>,
    meshes: *mut *mut CraterGpuMesh,
    results: *mut *mut CraterGpuResult,
    count: usize,
) -> CraterStatus {
    call(|| unsafe {
        let batch = batch.as_mut().ok_or_else(|| wrong("batch is NULL"))?;
        let needed = batch.calls.len();
        let is_mesh = batch
            .calls
            .first()
            .is_some_and(|call| call.names().0 == "smooth");
        if meshes.is_null() == is_mesh || results.is_null() != is_mesh {
            return Err(
                wrong("pass meshes for smooth, and results for every other operation").into(),
            );
        }
        if is_mesh {
            let out = slots(meshes, count, needed)?;
            let all = batch.run(true)?.into_iter().map(Left::gpu_mesh);
            for (out, mesh) in out.iter_mut().zip(all.collect::<Result<Vec<_>>>()?) {
                give(out, mesh);
            }
        } else {
            let out = slots(results, count, needed)?;
            let all = batch.run(true)?.into_iter().map(Left::kept);
            for (out, kept) in out.iter_mut().zip(all.collect::<Result<Vec<_>>>()?) {
                give(out, kept.ok_or_else(other)?);
            }
        }
        Ok(())
    })
}

// For the tests of the packages. The header does not have them.

/// How many buffers there are on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_test_buffers(gpu: *const CraterGpu, out: *mut i64) -> CraterStatus {
    call(|| unsafe {
        *out = object(gpu, "gpu")?.0.buffers()? as i64;
        Ok(())
    })
}

/// Asks for a buffer of this size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_test_allocate(gpu: *const CraterGpu, bytes: u64) -> CraterStatus {
    call(|| unsafe {
        object(gpu, "gpu")?.0.allocate(bytes)?;
        Ok(())
    })
}

/// The GPU goes away, as after a crash of the driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_test_lose(gpu: *const CraterGpu) -> CraterStatus {
    call(|| unsafe {
        object(gpu, "gpu")?.0.lose();
        Ok(())
    })
}

/// A bug in the engine.
#[unsafe(no_mangle)]
pub extern "C" fn crater_test_panic() -> CraterStatus {
    call(|| panic!("this is only a test"))
}
