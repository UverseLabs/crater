//! Meshes in ordinary memory.
use std::ffi::c_char;
use std::sync::Arc;

use crater_bind::MeshHandle;
use crater_bind::calls::Shared;
use crater_bind::calls::cuts;
use crater_bind::host::Value;
use crater_bind::placing::transformed;
use engine::{Mat4, MeshAttributes};

use crate::ask::Settings;
use crate::details::noted;
use crate::status::{CraterStatus, Fail, call, free, give, list, object, place, text, wrong};
use crate::value::{CraterResult, Node, Numbers};
use crate::{CraterFormat, CraterReadSettings};

/// A triangle mesh. It never changes, and several threads can use it at the
/// same time. Free it with `crater_mesh_free`.
#[derive(Clone)]
pub struct CraterMesh {
    pub(crate) shared: Arc<Shared>,
    pub(crate) operands: Option<Arc<Vec<u32>>>,
}

impl CraterMesh {
    pub(crate) fn new(handle: MeshHandle) -> Self {
        Self::shared(Arc::new(handle), None)
    }
    pub(crate) fn shared(handle: Arc<MeshHandle>, operands: Option<Vec<u32>>) -> Self {
        Self {
            shared: Shared::new(handle),
            operands: operands.map(Arc::new),
        }
    }
    fn mesh(&self) -> &engine::Mesh {
        self.shared.mesh()
    }
}

/// The arrays of a new mesh. What is not there stays NULL. Set everything to
/// zero first, for example with `CraterMeshArrays arrays = {0};`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterMeshArrays {
    /// Three numbers for each vertex.
    pub positions: *const f32,
    /// Three corners for each triangle.
    pub indices: *const u32,
    /// Three numbers for each vertex, or NULL.
    pub normals: *const f32,
    /// Two numbers for each vertex, or NULL.
    pub uvs: *const f32,
    /// Four numbers for each vertex, or NULL.
    pub colors: *const f32,
    /// Four numbers for each vertex, or NULL. The last one is the side of the
    /// bitangent.
    pub tangents: *const f32,
    /// A number for each triangle, or NULL.
    pub materials: *const u32,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

/// Makes a mesh. Crater copies the arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_new(
    arrays: *const CraterMeshArrays,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    fn rows<const N: usize>(all: &[f32]) -> Vec<[f32; N]> {
        all.as_chunks::<N>().0.to_vec()
    }
    call(|| unsafe {
        let out = place(out)?;
        let own = object(arrays, "arrays")?;
        let (vertices, triangles) = (own.vertex_count, own.triangle_count);
        let floats = |from: *const f32, columns: usize, name: &str| {
            list(from, vertices.saturating_mul(columns), name)
        };
        let maybe = |from: *const f32, columns: usize, name: &str| {
            (!from.is_null())
                .then(|| floats(from, columns, name))
                .transpose()
        };
        let positions = floats(own.positions, 3, "positions")?;
        let indices = list(own.indices, triangles.saturating_mul(3), "indices")?;
        let attributes = MeshAttributes {
            normals: maybe(own.normals, 3, "normals")?.map(rows),
            tangents: maybe(own.tangents, 4, "tangents")?.map(rows),
            tex_coords_0: maybe(own.uvs, 2, "uvs")?.map(rows),
            colors_0: maybe(own.colors, 4, "colors")?.map(rows),
        };
        let materials = match own.materials.is_null() {
            true => None,
            false => Some(list(own.materials, triangles, "materials")?.to_vec()),
        };
        let indices = indices.as_chunks::<3>().0.to_vec();
        let mesh = engine::Mesh::new_with_attributes_deferred(
            rows(positions),
            indices,
            attributes,
            materials,
        );
        let mesh = mesh.map_err(|error| wrong(error.to_string()))?;
        give(out, CraterMesh::new(MeshHandle::from_mesh(mesh)));
        Ok(())
    })
}

/// A second handle for the same mesh. Nothing is copied, and each handle is
/// freed on its own.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_share(
    mesh: *const CraterMesh,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        give(out, object(mesh, "mesh")?.clone());
        Ok(())
    })
}

/// Frees a mesh, and what a GPU holds for it. NULL is fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_free(mesh: *mut CraterMesh) {
    unsafe { free(mesh) }
}

/// The arrays of a mesh, without a copy. They belong to the mesh and stay
/// until it is freed. What the mesh does not have is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_arrays(
    mesh: *const CraterMesh,
    out: *mut CraterMeshArrays,
) -> CraterStatus {
    fn first<T>(all: Option<&Vec<T>>) -> *const f32 {
        all.map_or(std::ptr::null(), |all| all.as_ptr().cast())
    }
    call(|| unsafe {
        let mesh = object(mesh, "mesh")?.mesh();
        let out = out.as_mut().ok_or_else(|| wrong("out is NULL"))?;
        let own = mesh.attributes();
        *out = CraterMeshArrays {
            positions: mesh.vertices().as_ptr().cast(),
            indices: mesh.triangles().as_ptr().cast(),
            normals: first(own.normals.as_ref()),
            uvs: first(own.tex_coords_0.as_ref()),
            colors: first(own.colors_0.as_ref()),
            tangents: first(own.tangents.as_ref()),
            materials: mesh
                .triangle_materials()
                .map_or(std::ptr::null(), <[u32]>::as_ptr),
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
        };
        Ok(())
    })
}

/// For the result of a Boolean, the number of the mesh that each triangle
/// comes from: 0 is the first one. There is one for each triangle, and they
/// belong to the mesh. NULL for other meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_operands(mesh: *const CraterMesh) -> *const u32 {
    let mesh = unsafe { mesh.as_ref() };
    let own = mesh.and_then(|mesh| mesh.operands.as_ref());
    own.map_or(std::ptr::null(), |own| own.as_ptr())
}

/// 16 numbers, column after column. The movement is in 12, 13 and 14. NULL
/// is no movement.
pub(crate) unsafe fn matrix(from: *const f32, name: &str) -> crater_bind::Result<Mat4> {
    if from.is_null() {
        return Ok(Mat4::IDENTITY);
    }
    let numbers = unsafe { list(from, 16, name) }?;
    let matrix = Mat4::from_cols_slice(numbers);
    crater_bind::placing::check(&matrix)?;
    Ok(matrix)
}

/// A moved copy. `matrix` has 16 numbers, column after column.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_mesh_transform(
    mesh: *const CraterMesh,
    matrix: *const f32,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let mesh = object(mesh, "mesh")?;
        let moved = transformed(mesh.mesh(), &self::matrix(matrix, "matrix")?)?;
        give(out, CraterMesh::new(MeshHandle::from_mesh(moved)));
        Ok(())
    })
}

unsafe fn read(
    bytes: &[u8],
    settings: *const CraterReadSettings,
    out: *mut *mut CraterMesh,
) -> Result<(), Fail> {
    let out = unsafe { place(out) }?;
    let options = Value::Object(unsafe { Settings::read(settings) }?.options()?);
    let mesh = noted("read_mesh", || MeshHandle::read(bytes, &options))?;
    give(out, CraterMesh::new(mesh));
    Ok(())
}

/// Reads STL, OBJ, PLY or Crater's own format. The content says which one it
/// is. `path` is in UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_read_file(
    path: *const c_char,
    settings: *const CraterReadSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        place(out)?;
        let path = text(path, "path")?;
        let bytes = std::fs::read(path).map_err(|error| Fail::File(format!("{path}: {error}")))?;
        read(&bytes, settings, out)
    })
}

/// The same from the bytes of a file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_read_bytes(
    bytes: *const u8,
    count: usize,
    settings: *const CraterReadSettings,
    out: *mut *mut CraterMesh,
) -> CraterStatus {
    call(|| unsafe {
        place(out)?;
        read(list(bytes, count, "bytes")?, settings, out)
    })
}

unsafe fn written(mesh: *const CraterMesh, format: i32) -> Result<Vec<u8>, Fail> {
    let mesh = unsafe { object(mesh, "mesh") }?.shared.full()?;
    let format = crate::ask::choice(CraterFormat::NAMES, format, "format")?;
    Ok(noted("write_mesh", || mesh.handle.write(format))?.0)
}

/// Writes a mesh to a file. `format` is a `CraterFormat`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_write_file(
    mesh: *const CraterMesh,
    path: *const c_char,
    format: i32,
) -> CraterStatus {
    call(|| unsafe {
        let path = text(path, "path")?;
        let bytes = written(mesh, format)?;
        std::fs::write(path, bytes).map_err(|error| Fail::File(format!("{path}: {error}")))
    })
}

/// Writes a mesh into memory. The result is an array of bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_write_bytes(
    mesh: *const CraterMesh,
    format: i32,
    out: *mut *mut CraterResult,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let bytes = written(mesh, format)?;
        give(
            out,
            CraterResult::new(Node::Array(Numbers::Bytes(bytes), 1)),
        );
        Ok(())
    })
}

/// Frees what the CPU remembers of recent Booleans.
#[unsafe(no_mangle)]
pub extern "C" fn crater_clear_cache() -> CraterStatus {
    call(|| {
        cuts::clear_cache();
        Ok(())
    })
}
