//! The operations on one mesh that run on the GPU. Each has the result of its
//! CPU form in `lib.rs`. The TypeScript half runs one call at a time, so the
//! cells below are never borrowed twice.
#![allow(clippy::await_holding_refcell_ref)]

use crate::host::*;
use crater::gpu_asset::{GpuMeshAsset, GpuMeshDevice};
use crater::gpu_measure::GpuPreparedMeasurement;
use crater::gpu_mesh_query::{
    GpuFirstHits, GpuPreparedClosestPointBatch, GpuPreparedMeshQuery, GpuRefittableMeshQuery,
};
use crater::gpu_repair::GpuMeshRepair;
use crater::gpu_simplify::GpuPreparedSurfaceSimplifier;
use crater::gpu_slice::GpuPreparedPlaneSlicer;
use crater::gpu_split::{GpuPreparedPlaneSplitter, GpuSplitError};
use crater::repair::{RepairResourceLimits, SelfIntersectionPolicy};
use crater::{ClosestProjection, Mesh, SliceError, Vec3};

use crate::settings::Settings;

use crate::gpu_ops::{Kept, Tools};
use crate::ops::cells;
use crate::{
    Contours, MeshHandle, RepairedMesh, Result, SplitParts, err, finish_repair, flat_normal,
    normal_lookups, plane, points_of, rays_of, repair_options, simplify_target, split_options,
    with_nearest_normals,
};

pub(crate) use crate::host::buffer as js;

#[wasm_bindgen]
pub struct GpuMeshEngine {
    pub(crate) device: GpuMeshDevice,
    pub(crate) tools: Tools,
    repair: RefCell<Option<GpuMeshRepair>>,
}

impl GpuMeshEngine {
    pub(crate) fn new(device: GpuMeshDevice) -> Self {
        Self {
            device,
            tools: Tools::default(),
            repair: RefCell::new(None),
        }
    }

    fn with_repair(&self) -> Result<RefMut<'_, GpuMeshRepair>> {
        let mut slot = self.repair.borrow_mut();
        if slot.is_none() {
            *slot = Some(self.device.mesh_repair().map_err(err)?);
        }
        Ok(RefMut::map(slot, |slot| slot.as_mut().expect("just made")))
    }
}

/// What the GPU holds for one mesh. Each part is made when it is first needed.
#[wasm_bindgen]
#[derive(Default)]
pub struct GpuMeshCache {
    /// All triangles, for rays and nearest points.
    surface: OnceCell<Surface>,
    /// The mesh with one vertex per position, for everything about the solid.
    pub(crate) solid: OnceCell<GpuPreparedMeshQuery>,
    asset: OnceCell<GpuMeshAsset>,
    /// For the operations in `gpu_ops.rs`.
    pub(crate) kept: Kept,
    pub(crate) measure: OnceCell<RefCell<GpuPreparedMeasurement>>,
    slicer: OnceCell<RefCell<GpuPreparedPlaneSlicer>>,
    splitter: OnceCell<RefCell<GpuPreparedPlaneSplitter>>,
    pub(crate) simplifier: OnceCell<RefCell<GpuPreparedSurfaceSimplifier>>,
}

pub(crate) fn made<T, E: std::fmt::Display>(
    cell: &OnceCell<T>,
    make: impl FnOnce() -> std::result::Result<T, E>,
) -> Result<&T> {
    if cell.get().is_none() {
        let _ = cell.set(make().map_err(err)?);
    }
    Ok(cell.get().expect("just made"))
}

#[wasm_bindgen]
impl GpuMeshCache {
    #[wasm_bindgen(constructor)]
    pub fn new() -> GpuMeshCache {
        Self::default()
    }
}

/// The second kind follows new positions.
enum Surface {
    Still(GpuPreparedMeshQuery),
    Moving(GpuRefittableMeshQuery),
}

impl GpuMeshCache {
    pub(crate) fn surface(
        &self,
        device: &GpuMeshDevice,
        mesh: &Mesh,
    ) -> Result<&GpuPreparedMeshQuery> {
        let make = || device.prepare_mesh_query(mesh).map(Surface::Still);
        Ok(match made(&self.surface, make)? {
            Surface::Still(query) => query,
            Surface::Moving(moving) => moving.query(),
        })
    }

    pub(crate) fn asset(&self, device: &GpuMeshDevice, mesh: &Mesh) -> Result<&GpuMeshAsset> {
        made(&self.asset, || device.prepare_mesh(mesh))
    }
}

#[wasm_bindgen]
impl GpuMeshEngine {
    #[wasm_bindgen(js_name = moveVertices)]
    pub fn move_vertices(
        &self,
        mesh: &mut MeshHandle,
        cache: &mut GpuMeshCache,
        positions: &[f32],
    ) -> Result<()> {
        let old = std::mem::take(cache);
        (*mesh, *cache) = self.with_moved(mesh, old, positions)?;
        Ok(())
    }

    pub fn raycast(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        rays: &[f32],
        max_distance: f32,
    ) -> Result<Hits> {
        let query = cache.surface(&self.device, &mesh.mesh)?;
        let rays: Vec<_> = rays_of(rays)?
            .into_iter()
            .map(|ray| (ray, max_distance))
            .collect();
        Ok(Hits {
            hits: query.first_hits(&rays).map_err(err)?,
            faces: Faces::Of(mesh.mesh.clone()),
        })
    }

    pub async fn closest(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f32>,
    ) -> Result<Nearest> {
        let query = cache.surface(&self.device, &mesh.mesh)?;
        let moves = matches!(cache.surface.get(), Some(Surface::Moving(_)));
        nearest(query, &points_of(&points)?, moves).await
    }

    /// The nearest points of the solid; the sign of the squared distance says
    /// whether the point is inside.
    pub async fn contains(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f32>,
        settings: Value,
    ) -> Result<Nearest> {
        let settings = Settings(&settings);
        settings.refuse(&["onSurface"])?;
        let shape = &mesh.shape()?.mesh;
        let query = made(&cache.solid, || self.device.prepare_mesh_query(shape))?;
        let mut batch = query
            .prepare_signed_distances(&points_of(&points)?, settings.fill()?)
            .map_err(err)?;
        let mut running = batch.project_resident().map_err(err)?;
        running.wait_retain().await.map_err(err)?;
        Ok(Nearest::new(batch))
    }

    /// The numbers of [`MeshHandle::inspect`].
    pub async fn inspect(&self, mesh: &MeshHandle, cache: &GpuMeshCache) -> Result<Float64Array> {
        let shape = &mesh.shape()?.mesh;
        let asset = cache.asset(&self.device, shape)?;
        let measure = made(&cache.measure, || {
            self.device.prepare_measurement(asset).map(RefCell::new)
        })?;
        let mut measure = measure.borrow_mut();
        // Sent before the diagnosis, so that both run while this waits.
        let totals = measure.measure_resident().map_err(err)?;
        let mut repair = self.with_repair()?;
        let policy = SelfIntersectionPolicy::Disabled;
        let found = repair
            .diagnose(shape, policy, RepairResourceLimits::default())
            .await
            .map_err(err)?;
        let totals = totals.download().await.map_err(err)?;
        let (topology, bounds) = (found.topology, shape.bounds());
        let mut values = vec![
            shape.triangle_count() as f64,
            topology.boundary_edges as f64,
            topology.non_manifold_edges as f64,
            topology.orientation_conflicts as f64,
            totals.surface_area,
            totals.signed_volume,
        ];
        for corner in [bounds.min, bounds.max] {
            values.extend(corner.to_array().map(f64::from));
        }
        Ok(values.as_slice().into())
    }

    pub async fn slice(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        points: Vec<f64>,
        normal: Vec<f64>,
        settings: Value,
    ) -> Result<Contours> {
        let options = Settings(&settings).slicing()?;
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let slicer = made(&cache.slicer, || {
            self.device.prepare_plane_slicer(asset).map(RefCell::new)
        })?;
        let mut slicer = slicer.borrow_mut();
        let mut contours = Contours::default();
        for point in points.chunks_exact(3) {
            let slice = slicer
                .slice_resident(asset, plane(point, &normal)?, options)
                .map_err(err)?;
            let slice = slice.download().await.map_err(err)?;
            note!(&slice, mesh.as_input()?);
            contours.add(&slice, mesh.shape()?);
        }
        Ok(contours)
    }

    pub async fn split(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        point: Vec<f64>,
        normal: Vec<f64>,
        cap: bool,
        cap_material: u32,
        settings: Value,
    ) -> Result<SplitParts> {
        let options = split_options(cap, &Settings(&settings))?;
        let asset = cache.asset(&self.device, &mesh.shape()?.mesh)?;
        let splitter = made(&cache.splitter, || {
            self.device.prepare_plane_splitter(asset).map(RefCell::new)
        })?;
        let mut splitter = splitter.borrow_mut();
        let plane = plane(&point, &normal)?;
        let split = splitter.split_resident(asset, plane, options);
        match split.map_err(err)?.download().await {
            Err(GpuSplitError::Slice(SliceError::CannotCap { .. })) => {
                mesh.split_again(plane, cap_material, options)
            }
            split => mesh.split_parts(split.map_err(err)?, plane, cap_material),
        }
    }

    pub async fn repair(
        &self,
        mesh: &MeshHandle,
        fill: bool,
        stitch: Option<f32>,
        settings: Value,
    ) -> Result<RepairedMesh> {
        let settings = Settings(&settings);
        let welded = mesh.welded(&settings)?;
        let options = repair_options(fill, stitch, &settings)?;
        let mut repair = self.with_repair()?;
        let repaired = repair.repair(&welded.mesh, options).await;
        finish_repair(mesh, repaired.map_err(err)?, &welded.report)
    }

    pub async fn simplify(
        &self,
        mesh: &MeshHandle,
        cache: &GpuMeshCache,
        target: f64,
        is_count: bool,
        settings: Value,
    ) -> Result<MeshHandle> {
        let settings = Settings(&settings);
        self.refuse_simplify(&settings)?;
        let target = simplify_target(target, is_count);
        let simple = match mesh.plain_shape()? {
            Some(shape) => {
                let asset = cache.asset(&self.device, shape)?;
                let simplifier = made(&cache.simplifier, || {
                    self.device
                        .prepare_surface_simplifier(asset, shape)
                        .map(RefCell::new)
                })?;
                let mut simplifier = simplifier.borrow_mut();
                let result = simplifier.simplify_async(asset, target).await;
                let result = result.map_err(err)?;
                listening!(mesh.tell_simplified(&result, mesh.as_input()?));
                result.mesh
            }
            None => mesh.simplify_channels(settings.simplify(target)?)?,
        };
        let Some(normals) = &mesh.mesh.attributes().normals else {
            let full = mesh.with_unused(simple.clone(), &settings)?;
            listening!(crate::reports::note_result(&simple, &full));
            return Ok(MeshHandle::from_mesh(full));
        };
        let query = cache.surface(&self.device, &mesh.mesh)?;
        let found = nearest(query, &normal_lookups(&simple), false).await?;
        let weights: Vec<_> = found
            .rows()
            .await?
            .into_iter()
            .map(|(point, _, triangle)| (triangle, weights(&mesh.mesh, triangle, point)))
            .collect();
        let full = with_nearest_normals(&simple, &mesh.mesh, normals, &weights)?;
        let full = mesh.with_unused(full, &settings)?;
        listening!(crate::reports::note_result(&simple, &full));
        Ok(MeshHandle::from_mesh(full))
    }
}

impl GpuMeshEngine {
    /// The search tree that follows new positions, taken from the cache where
    /// it is there already.
    fn movable_surface(
        &self,
        mesh: &MeshHandle,
        cache: &mut GpuMeshCache,
    ) -> Result<GpuRefittableMeshQuery> {
        match cache.surface.take() {
            Some(Surface::Moving(surface)) => Ok(surface),
            _ => {
                let first = self.device.prepare_refittable_mesh_query(&mesh.mesh);
                first.map_err(err)
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn follow(
        &self,
        mesh: &MeshHandle,
        mut cache: GpuMeshCache,
    ) -> Result<GpuRefittableMeshQuery> {
        self.movable_surface(mesh, &mut cache)
    }

    /// A copy with other positions, and what the GPU holds for it.
    fn with_moved(
        &self,
        mesh: &MeshHandle,
        mut cache: GpuMeshCache,
        positions: &[f32],
    ) -> Result<(MeshHandle, GpuMeshCache)> {
        let moved = mesh.with_positions(cells(positions)?)?;
        let mut surface = self.movable_surface(mesh, &mut cache)?;
        surface.update_positions(moved.vertices()).map_err(err)?;
        listening!(crate::reports::same(mesh, &moved)?);
        // The rest was made for the old positions.
        let cache = GpuMeshCache::default();
        let _ = cache.surface.set(Surface::Moving(surface));
        Ok((MeshHandle::from_mesh(moved), cache))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_moved_vertices(
        &self,
        mesh: &MeshHandle,
        cache: GpuMeshCache,
        positions: &[f32],
    ) -> Result<(MeshHandle, GpuMeshCache)> {
        self.with_moved(mesh, cache, positions)
    }
}

impl GpuMeshEngine {
    pub(crate) fn refuse_simplify(&self, settings: &Settings<'_>) -> Result<()> {
        settings.refuse(&[
            "maxError",
            "maxTurn",
            "keepBorders",
            "keepSeams",
            "fast",
            "onEdges",
            "branching",
            "conflicting",
            "minArea",
            "blend",
        ])
    }
}

/// How much each corner of the triangle counts at a point on it.
fn weights(mesh: &Mesh, triangle: u32, point: Vec3) -> Vec3 {
    let corners =
        mesh.triangles()[triangle as usize].map(|v| Vec3::from(mesh.vertices()[v as usize]));
    let [a, b, c] = corners;
    let (ab, ac, ap) = (b - a, c - a, point - a);
    let (d00, d01, d11) = (ab.dot(ab), ab.dot(ac), ac.dot(ac));
    let (d20, d21) = (ap.dot(ab), ap.dot(ac));
    let area = d00 * d11 - d01 * d01;
    if area > 1e-6 * d00 * d11 {
        let v = ((d11 * d20 - d01 * d21) / area).clamp(0.0, 1.0);
        let w = ((d00 * d21 - d01 * d20) / area).clamp(0.0, 1.0 - v);
        return Vec3::new(1.0 - v - w, v, w);
    }
    // A triangle without width, as at the pole of a sphere, is its longest side.
    let length = |&[i, j]: &[usize; 2]| corners[i].distance_squared(corners[j]);
    let sides = [[0, 1], [1, 2], [2, 0]];
    let longest = sides.iter().max_by(|s, t| length(s).total_cmp(&length(t)));
    let &[from, to] = longest.expect("three sides");
    let side = corners[to] - corners[from];
    let along = (point - corners[from]).dot(side) / side.length_squared().max(f32::MIN_POSITIVE);
    let mut weights = [0.0; 3];
    weights[from] = 1.0 - along.clamp(0.0, 1.0);
    weights[to] = along.clamp(0.0, 1.0);
    weights.into()
}

/// `moves`: the mesh can get other positions before anyone reads the result, so
/// that it cannot be computed again.
pub(crate) async fn nearest(
    query: &GpuPreparedMeshQuery,
    points: &[Vec3],
    moves: bool,
) -> Result<Nearest> {
    let mut batch = query
        .prepare_closest_points_with_triangles(points)
        .map_err(err)?;
    let mut running = batch.project_resident().map_err(err)?;
    let known = if moves {
        Some(places(
            running.download_with_triangles().await.map_err(err)?,
        ))
    } else {
        running.wait_retain().await.map_err(err)?;
        None
    };
    Ok(Nearest {
        known,
        ..Nearest::new(batch)
    })
}

/// Place, distance and triangle of each point.
type Places = Vec<(Vec3, f32, u32)>;

fn places((points, triangles): (Vec<ClosestProjection>, Vec<u32>)) -> Places {
    let rows = points.iter().zip(triangles);
    rows.map(|(hit, triangle)| (hit.position, hit.distance_squared.sqrt(), triangle))
        .collect()
}

/// What the normals at the hits come from.
pub(crate) enum Faces {
    Of(Mesh),
    /// The corners of the triangle at each hit, on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    Corners(GpuMeshDevice, wgpu::Buffer),
}

impl Faces {
    async fn normals(&self, triangles: impl Iterator<Item = Option<u32>>) -> Result<Vec<Vec3>> {
        match self {
            Self::Of(mesh) => Ok(triangles
                .map(|t| t.map_or(Vec3::ZERO, |t| flat_normal(mesh, t as usize)))
                .collect()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Corners(device, corners) => {
                let words =
                    crate::gpu_ops::read_words(device, corners, 0, corners.size() / 4).await?;
                let places: Vec<Vec3> = words
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&place| Vec3::from(place.map(f32::from_bits)))
                    .collect();
                Ok(places
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[a, b, c]| (b - a).cross(c - a).normalize_or_zero())
                    .collect())
            }
        }
    }
}

/// First hits in GPU memory.
#[wasm_bindgen]
pub struct Hits {
    pub(crate) hits: GpuFirstHits,
    pub(crate) faces: Faces,
}

#[wasm_bindgen]
impl Hits {
    pub fn rows(&self) -> Result<Value> {
        js(self.hits.row_buffer())
    }
    pub fn triangles(&self) -> Result<Value> {
        js(self.hits.triangle_buffer())
    }
    /// The numbers of [`MeshHandle::raycast`].
    pub async fn read(&self) -> Result<Float32Array> {
        let hits = self.hits.download().await.map_err(err)?;
        let mut out = Vec::with_capacity(hits.len() * 8);
        let triangles = hits.iter().map(|hit| hit.as_ref().map(|hit| hit.1));
        let normals = self.faces.normals(triangles).await?;
        for (hit, normal) in hits.into_iter().zip(normals) {
            let Some((hit, triangle)) = hit else {
                out.extend([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                continue;
            };
            out.extend([hit.distance, f32::from_bits(triangle)]);
            out.extend(hit.position.to_array());
            out.extend(normal.to_array());
        }
        Ok(out.as_slice().into())
    }
}

/// Nearest points in GPU memory: x, y, z and the squared distance of each.
#[wasm_bindgen]
pub struct Nearest {
    batch: RefCell<GpuPreparedClosestPointBatch>,
    known: Option<Places>,
}

impl Nearest {
    fn new(batch: GpuPreparedClosestPointBatch) -> Self {
        Self {
            batch: RefCell::new(batch),
            known: None,
        }
    }

    async fn rows(&self) -> Result<Places> {
        if let Some(known) = &self.known {
            return Ok(known.clone());
        }
        let mut batch = self.batch.borrow_mut();
        let found = batch.project_resident().map_err(err)?;
        Ok(places(found.download_with_triangles().await.map_err(err)?))
    }
}

#[wasm_bindgen]
impl Nearest {
    pub fn buffer(&self) -> Result<Value> {
        js(self.batch.borrow().output_buffer())
    }
    /// The numbers of [`MeshHandle::closest`].
    pub async fn read(&self) -> Result<Float32Array> {
        let mut out = Vec::new();
        for (point, distance, triangle) in self.rows().await? {
            out.extend([distance, f32::from_bits(triangle)]);
            out.extend(point.to_array());
        }
        Ok(out.as_slice().into())
    }
    /// 1 for every point inside.
    pub async fn inside(&self) -> Result<Uint8Array> {
        let mut batch = self.batch.borrow_mut();
        let found = batch.project_resident().map_err(err)?;
        let signed = found.download().await.map_err(err)?;
        let inside: Vec<u8> = signed
            .iter()
            .map(|hit| u8::from(hit.distance_squared.is_sign_negative()))
            .collect();
        Ok(inside.as_slice().into())
    }
}
