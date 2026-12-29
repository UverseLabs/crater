//! `crater.Mesh`.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crater::{Mat4, MeshAttributes};
use crater_bind::MeshHandle;
use crater_bind::placing::transformed;
use numpy::{PyArray1, PyArray2};
use parking_lot::Mutex;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::arrays::{float_rows, index_rows, list, matrix, view, view_list};
use crate::gpu::Inner;
use crate::unlocked;

/// What a `Mesh` and everything that works with it share.
pub struct Shared {
    pub handle: Arc<MeshHandle>,
    pub number: u64,
    /// Where the GPU holds something for this mesh, which goes with it.
    pub gpus: Mutex<Vec<Weak<Inner>>>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        for gpu in self.gpus.get_mut().drain(..) {
            if let Some(gpu) = gpu.upgrade() {
                gpu.forget(self.number);
            }
        }
    }
}

/// A triangle mesh. It never changes, so Crater can keep what it prepared for
/// it, and several threads can use it at the same time.
#[pyclass(frozen, subclass, module = "crater")]
pub struct Mesh(pub Arc<Shared>);

impl Mesh {
    pub fn new(handle: MeshHandle) -> Self {
        Self::shared(Arc::new(handle))
    }

    pub fn shared(handle: Arc<MeshHandle>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(Arc::new(Shared {
            handle,
            number: NEXT.fetch_add(1, Ordering::Relaxed),
            gpus: Mutex::default(),
        }))
    }

    pub fn mesh(&self) -> &crater::Mesh {
        self.0.handle.mesh()
    }

    /// For operations that need something to work on.
    pub fn full(&self) -> PyResult<Arc<Shared>> {
        if self.mesh().triangle_count() == 0 {
            return Err(PyValueError::new_err("the mesh has no triangles"));
        }
        Ok(self.0.clone())
    }
}

fn optional<T>(
    from: Option<&Bound<'_, PyAny>>,
    read: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    from.map(read).transpose()
}

#[pymethods]
impl Mesh {
    #[new]
    #[pyo3(signature = (positions, indices, *, normals=None, uvs=None, colors=None, tangents=None, materials=None))]
    fn from_arrays(
        py: Python<'_>,
        positions: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        normals: Option<&Bound<'_, PyAny>>,
        uvs: Option<&Bound<'_, PyAny>>,
        colors: Option<&Bound<'_, PyAny>>,
        tangents: Option<&Bound<'_, PyAny>>,
        materials: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let vertices = float_rows(positions, "positions")?;
        let triangles = index_rows(indices, "indices")?;
        let attributes = MeshAttributes {
            normals: optional(normals, |v| float_rows(v, "normals"))?,
            tangents: optional(tangents, |v| float_rows(v, "tangents"))?,
            tex_coords_0: optional(uvs, |v| float_rows(v, "uvs"))?,
            colors_0: optional(colors, |v| float_rows(v, "colors"))?,
        };
        let materials = optional(materials, |v| list(v, "materials", "uint32"))?;
        let mesh = py.detach(|| {
            crater::Mesh::new_with_attributes_deferred(vertices, triangles, attributes, materials)
        });
        let mesh = mesh.map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self::new(MeshHandle::from_mesh(mesh)))
    }

    /// Positions as (n, 3), float32. All arrays are read-only and share the
    /// memory of the mesh.
    #[getter]
    fn positions<'py>(own: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        view(own.get().mesh().vertices(), own.as_any())
    }

    /// The three corners of every triangle as (m, 3), uint32.
    #[getter]
    fn indices<'py>(own: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        view(own.get().mesh().triangles(), own.as_any())
    }

    #[getter]
    fn normals<'py>(own: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let values = own.get().mesh().attributes().normals.as_ref();
        values.map(|rows| view(rows, own.as_any())).transpose()
    }

    #[getter]
    fn uvs<'py>(own: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let values = own.get().mesh().attributes().tex_coords_0.as_ref();
        values.map(|rows| view(rows, own.as_any())).transpose()
    }

    #[getter]
    fn colors<'py>(own: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let values = own.get().mesh().attributes().colors_0.as_ref();
        values.map(|rows| view(rows, own.as_any())).transpose()
    }

    #[getter]
    fn tangents<'py>(own: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let values = own.get().mesh().attributes().tangents.as_ref();
        values.map(|rows| view(rows, own.as_any())).transpose()
    }

    /// A number for every triangle.
    #[getter]
    fn materials<'py>(own: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyArray1<u32>>>> {
        let values = own.get().mesh().triangle_materials();
        values.map(|ids| view_list(ids, own.as_any())).transpose()
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.mesh().vertex_count()
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.mesh().triangle_count()
    }

    /// A moved copy. `matrix` is 4 by 4, with the movement in the last column.
    fn transformed(&self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let place = crate::arrays::matrix(matrix)?;
        let own = self.0.clone();
        unlocked(py, move || {
            Ok(Self::new(MeshHandle::from_mesh(transformed(
                own.handle.mesh(),
                &place,
            )?)))
        })
    }

    fn __repr__(&self) -> String {
        let mesh = self.mesh();
        format!(
            "<crater.Mesh with {} vertices and {} triangles>",
            mesh.vertex_count(),
            mesh.triangle_count()
        )
    }

    /// For `copy`, `pickle` and other processes.
    fn __reduce__<'py>(own: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = own.py();
        let names = [
            "positions",
            "indices",
            "normals",
            "uvs",
            "colors",
            "tangents",
            "materials",
        ];
        let arrays = names
            .iter()
            .map(|name| own.getattr(*name))
            .collect::<PyResult<Vec<_>>>()?;
        let make = py.import("crater")?.getattr("_mesh_of")?;
        Ok(PyTuple::new(py, [make, PyTuple::new(py, arrays)?.into_any()])?.into_any())
    }
}

/// A mesh from several others.
#[pyclass(frozen, extends = Mesh, module = "crater")]
pub struct BooleanResult {
    operands: Vec<u32>,
}

impl BooleanResult {
    pub fn make(py: Python<'_>, handle: Arc<MeshHandle>, operands: Vec<u32>) -> PyResult<Py<Self>> {
        let parts = PyClassInitializer::from(Mesh::shared(handle));
        Py::new(py, parts.add_subclass(Self { operands }))
    }
}

#[pymethods]
impl BooleanResult {
    /// The mesh that each triangle comes from: 0 is the first one.
    #[getter]
    fn operands<'py>(own: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        view_list(&own.get().operands, own.as_any())
    }
}

/// A mesh in its place.
#[derive(Clone)]
pub struct Placed {
    pub mesh: Arc<Shared>,
    pub matrix: Mat4,
}

/// A `Mesh`, or a pair of a mesh and a matrix.
pub fn placed(from: &Bound<'_, PyAny>) -> PyResult<Placed> {
    if let Ok(mesh) = from.cast::<Mesh>() {
        return Ok(Placed {
            mesh: mesh.get().0.clone(),
            matrix: Mat4::IDENTITY,
        });
    }
    if let Ok(pair) = from.cast::<PyTuple>()
        && pair.len() == 2
        && let Ok(mesh) = pair.get_item(0)?.cast::<Mesh>()
    {
        return Ok(Placed {
            mesh: mesh.get().0.clone(),
            matrix: matrix(&pair.get_item(1)?)?,
        });
    }
    Err(no_mesh(from)?)
}

/// The error for something that is no `Mesh`.
pub fn no_mesh(from: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    if from.cast::<crate::gpu::GpuMesh>().is_ok() {
        return Ok(PyTypeError::new_err(
            "a GpuMesh cannot go into this operation yet. Copy it first with .numpy()",
        ));
    }
    Ok(PyTypeError::new_err(format!(
        "expected a crater.Mesh or a pair of one and a matrix, not {}",
        from.get_type().name()?
    )))
}

/// One operand, or a list of them.
pub fn several(from: &Bound<'_, PyAny>) -> PyResult<Vec<Placed>> {
    if let Ok(list) = from.cast::<PyList>() {
        return list.iter().map(|one| placed(&one)).collect();
    }
    if let Ok(all) = from.cast::<PyTuple>()
        && all.iter().all(|one| one.cast::<Mesh>().is_ok())
    {
        return all.iter().map(|one| placed(&one)).collect();
    }
    Ok(vec![placed(from)?])
}

/// An argument that has to be one mesh.
pub fn one(from: &Bound<'_, PyAny>) -> PyResult<Arc<Shared>> {
    match from.cast::<Mesh>() {
        Ok(mesh) => mesh.get().full(),
        Err(_) => Err(no_mesh(from)?),
    }
}

/// `crease_angle`, which arrives even where nothing asks for creases.
#[derive(Clone, Copy)]
pub struct Angle(pub f64);

impl<'py> FromPyObject<'_, 'py> for Angle {
    type Error = PyErr;
    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let wrong = |_| PyTypeError::new_err("crease_angle must be a number");
        let angle: f64 = value.extract().map_err(wrong)?;
        if (0.0..=180.0).contains(&angle) {
            Ok(Self(angle))
        } else {
            Err(PyValueError::new_err("crease_angle must be from 0 to 180"))
        }
    }
}

/// What `reject` asks for.
pub struct Checks {
    pub defects: Vec<String>,
    pub angle: Angle,
}

impl Checks {
    pub fn run(&self, mesh: &MeshHandle) -> crater_bind::Result<()> {
        if self.defects.is_empty() {
            return Ok(());
        }
        mesh.refuse(self.defects.clone(), self.angle.0)
    }
}
