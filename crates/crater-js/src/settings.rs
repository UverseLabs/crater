//! Optional settings: a plain JavaScript object whose missing fields keep the
//! defaults of the engine. The CPU and the GPU read them with the same code.
use crater::curvature::{CurvatureAreaWeighting, CurvatureOptions};
use crater::deformation::DeformationWeighting;
use crater::offset::{AmbiguousOffsetNormalPolicy, MeshOffsetOptions};
use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, DuplicateNormalPolicy, VoxelDownsampleOptions,
    VoxelRepresentativePolicy,
};
use crater::registration::{
    PointToPlaneIcpOptions, PointToPlaneNormalPolicy, RigidIcpOptions, RobustKernel,
};
use crater::sampling::{MinimumDistanceOptions, SurfaceSamplingOptions, SurfaceSamplingPattern};
use crater::segmentation::SegmentationOptions;
use crater::{
    CollisionOptions, ComponentConnectivity, CoplanarContactPolicy, LoopBoundaryRule,
    MeshSubdivisionOptions, SubdivisionScheme, WeldAttributePolicy,
};
use crater::{
    IsotropicRemeshOptions, MeshSimplifyOptions, MeshSmoothingOptions, RemeshBoundaryPolicy,
    SimplifyBoundaryPolicy, SimplifyPlacement, SimplifySeamPolicy, SimplifyStrategy,
    SimplifyTarget, SmoothingConstraint, SmoothingMethod, SmoothingWeighting,
    VertexNormalWeighting,
};
use js_sys::{Object, Reflect};

use super::*;
use crate::ops::{
    remesh_options, rigid_options, segmentation_options, smoothing_options, weld_options,
};

pub(crate) struct Settings<'a>(pub(crate) &'a JsValue);

impl Settings<'_> {
    pub fn get(&self, name: &str) -> Option<JsValue> {
        if !self.0.is_object() {
            return None;
        }
        let value = Reflect::get(self.0, &name.into()).ok()?;
        (!value.is_undefined() && !value.is_null()).then_some(value)
    }
    pub fn number(&self, name: &str) -> Result<Option<f64>> {
        match self.get(name) {
            None => Ok(None),
            Some(value) => match value.as_f64() {
                Some(number) if !number.is_nan() => Ok(Some(number)),
                _ => Err(err(format!("{name} must be a number"))),
            },
        }
    }
    pub fn flag(&self, name: &str) -> Result<Option<bool>> {
        match self.get(name) {
            None => Ok(None),
            Some(value) => match value.as_bool() {
                Some(flag) => Ok(Some(flag)),
                None => Err(err(format!("{name} must be true or false"))),
            },
        }
    }
    /// One of the names in `choices`.
    pub fn choice<T: Copy>(&self, name: &str, choices: &[(&str, T)]) -> Result<Option<T>> {
        let Some(value) = self.get(name) else {
            return Ok(None);
        };
        let text = value.as_string().unwrap_or_default();
        match choices.iter().find(|(known, _)| *known == text) {
            Some((_, choice)) => Ok(Some(*choice)),
            None => {
                let known: Vec<_> = choices.iter().map(|(known, _)| *known).collect();
                Err(err(format!("{name} must be one of {}", known.join(", "))))
            }
        }
    }
    pub fn uints(&self, name: &str) -> Result<Option<Vec<u32>>> {
        self.get(name)
            .map(|value| {
                value
                    .dyn_into::<Uint32Array>()
                    .map(|array| array.to_vec())
                    .map_err(|_| err(format!("{name} must be a list of whole numbers")))
            })
            .transpose()
    }
    pub fn doubles(&self, name: &str) -> Result<Option<Vec<f64>>> {
        self.get(name)
            .map(|value| {
                value
                    .dyn_into::<Float64Array>()
                    .map(|array| array.to_vec())
                    .map_err(|_| err(format!("{name} must be a list of numbers")))
            })
            .transpose()
    }
    /// Whether nothing is set.
    pub fn is_empty(&self) -> bool {
        self.0.dyn_ref::<Object>().is_none_or(|object| {
            Object::keys(object)
                .iter()
                .all(|key| Reflect::get(object, &key).is_ok_and(|value| value.is_undefined()))
        })
    }

    /// An error when one of these is set, for the GPU, which must not
    /// ignore what it cannot do.
    #[cfg(feature = "gpu")]
    pub fn refuse(&self, names: &[&str]) -> Result<()> {
        match names.iter().find(|name| self.get(name).is_some()) {
            Some(name) => Err(err(format!("{name} exists on the CPU only"))),
            None => Ok(()),
        }
    }

    pub fn simplify(&self, target: SimplifyTarget) -> Result<MeshSimplifyOptions> {
        let mut options = MeshSimplifyOptions {
            target,
            placement: SimplifyPlacement::Unconstrained,
            ..Default::default()
        };
        if self.flag("keepBorders")? == Some(false) {
            options.boundary = SimplifyBoundaryPolicy::Allow;
        }
        if self.flag("keepSeams")? == Some(false) {
            options.material_seams = SimplifySeamPolicy::Allow;
            options.coincident_index_seams = SimplifySeamPolicy::Allow;
        }
        if let Some(error) = self.number("maxError")? {
            options.maximum_quadric_error = Some(error);
        }
        if let Some(angle) = self.number("maxTurn")? {
            options.maximum_normal_deviation_radians = angle.to_radians();
        }
        if self.flag("fast")? == Some(true) {
            options.strategy = SimplifyStrategy::ParallelIndependentSet;
        }
        if self.flag("onEdges")? == Some(true) {
            options.placement = SimplifyPlacement::EdgeConstrained;
        }
        Ok(options)
    }

    pub fn remesh(&self, edge: f32, iterations: u32, angle: f32) -> Result<IsotropicRemeshOptions> {
        let mut options = remesh_options(edge, iterations, angle);
        if self.flag("keepBorders")? == Some(false) {
            options.boundary = RemeshBoundaryPolicy::Remesh;
        }
        Ok(options)
    }

    pub fn smoothing(&self, iterations: u32, keep_volume: bool) -> Result<MeshSmoothingOptions> {
        let mut options = smoothing_options(iterations, keep_volume);
        if let Some(strength) = self.number("strength")? {
            if !(strength > 0.0 && strength <= 1.0) {
                return Err(err("strength must be above 0 and at most 1"));
            }
            let strength = strength as f32;
            options.method = if keep_volume {
                SmoothingMethod::Taubin {
                    forward_relaxation: strength,
                    reverse_relaxation: -strength * 1.06,
                }
            } else {
                SmoothingMethod::Laplacian {
                    relaxation: strength,
                }
            };
        }
        let borders = [
            ("fixed", SmoothingConstraint::Fixed),
            ("free", SmoothingConstraint::Free),
            ("slide", SmoothingConstraint::FeatureTangent),
        ];
        if let Some(borders) = self.choice("borders", &borders)? {
            options.boundary = borders;
        }
        let weights = [
            ("equal", SmoothingWeighting::Uniform),
            ("distance", SmoothingWeighting::InverseDistance),
        ];
        if let Some(weights) = self.choice("weights", &weights)? {
            options.weighting = weights;
        }
        Ok(options)
    }

    /// `materials` also divides where the material changes, and
    /// `curvatureStep` where the curvature does.
    pub fn segmentation(&self, angle: f64) -> Result<SegmentationOptions> {
        let mut options = segmentation_options(angle);
        if let Some(materials) = self.flag("materials")? {
            options.criteria.preserve_material_boundaries = materials;
        }
        options.criteria.max_curvature_difference = self.number("curvatureStep")?;
        options.criteria.max_shading_normal_angle_radians =
            self.number("normalAngle")?.map(f64::to_radians);
        Ok(options)
    }

    pub fn icp(&self, initial: &[f32], iterations: u32) -> Result<RigidIcpOptions> {
        let mut options = rigid_options(initial, iterations)?;
        if let Some(share) = self.number("share")? {
            options.trim_fraction = share as f32;
        }
        if let Some(distance) = self.number("maxDistance")? {
            options.maximum_correspondence_distance = distance;
        }
        match self.number("samples")? {
            Some(samples) if samples.is_infinite() => options.maximum_samples = None,
            Some(samples) => options.maximum_samples = Some(samples as usize),
            None => {}
        }
        if let Some(kernel) = self.kernel()? {
            options.robust_kernel = kernel;
        }
        Ok(options)
    }

    pub fn kernel(&self) -> Result<Option<RobustKernel>> {
        let size = self.number("robustSize")?.unwrap_or(0.05);
        let kernels = [
            ("none", RobustKernel::None),
            ("huber", RobustKernel::Huber { delta: size }),
            ("cauchy", RobustKernel::Cauchy { scale: size }),
            ("tukey", RobustKernel::Tukey { cutoff: size }),
        ];
        let kernel = self.choice("robust", &kernels)?;
        Ok(match (kernel, self.get("robustSize")) {
            (None, Some(_)) => Some(RobustKernel::Huber { delta: size }),
            (kernel, _) => kernel,
        })
    }

    pub fn sampling(&self, count: u32, seed: u32) -> Result<SurfaceSamplingOptions> {
        let mut options = SurfaceSamplingOptions {
            count: count as usize,
            seed: seed.into(),
            ..Default::default()
        };
        let patterns = [
            ("strata", SurfaceSamplingPattern::Stratified),
            ("halton", SurfaceSamplingPattern::QuasiRandom),
        ];
        if let Some(pattern) = self.choice("pattern", &patterns)? {
            options.pattern = pattern;
        }
        if let Some(distance) = self.number("minDistance")? {
            options.minimum_distance = Some(MinimumDistanceOptions {
                distance,
                ..Default::default()
            });
        }
        Ok(options)
    }

    pub fn normal_weights(&self) -> Result<VertexNormalWeighting> {
        let weights = [
            ("area", VertexNormalWeighting::Area),
            ("angle", VertexNormalWeighting::Angle),
            ("equal", VertexNormalWeighting::Uniform),
        ];
        Ok(self
            .choice("weights", &weights)?
            .unwrap_or(VertexNormalWeighting::Area))
    }

    pub fn curvature(&self) -> Result<CurvatureOptions> {
        let areas = [
            ("voronoi", CurvatureAreaWeighting::MixedVoronoi),
            ("barycentric", CurvatureAreaWeighting::Barycentric),
        ];
        Ok(CurvatureOptions {
            area_weighting: self
                .choice("areas", &areas)?
                .unwrap_or(CurvatureAreaWeighting::MixedVoronoi),
            ..Default::default()
        })
    }

    /// `sheet` treats the closed side of an open surface as its inside.
    pub fn fill(&self) -> Result<FillRule> {
        Ok(if self.flag("sheet")? == Some(true) {
            FillRule::OrientedSheet
        } else {
            FillRule::EvenOdd
        })
    }

    pub fn slicing(&self) -> Result<SliceOptions> {
        let mut options = SliceOptions::default();
        if let Some(tolerance) = self.number("tolerance")? {
            options.tolerance = tolerance;
        }
        if let Some(edges) = self.flag("flatEdges")? {
            options.include_coplanar_interior_edges = edges;
        }
        Ok(options)
    }

    pub fn collision(&self) -> Result<CollisionOptions> {
        let mut options = CollisionOptions::default();
        if let Some(tolerance) = self.number("tolerance")? {
            options.absolute_tolerance = tolerance;
        }
        let flat = [
            ("ignore", CoplanarContactPolicy::Ignore),
            ("overlap", CoplanarContactPolicy::OverlappingArea),
            ("touch", CoplanarContactPolicy::AnyIntersection),
        ];
        if let Some(flat) = self.choice("flat", &flat)? {
            options.coplanar = flat;
        }
        Ok(options)
    }

    pub fn offset(&self) -> Result<MeshOffsetOptions> {
        let mut options = MeshOffsetOptions::default();
        let unclear = [
            ("stop", AmbiguousOffsetNormalPolicy::Reject),
            ("stay", AmbiguousOffsetNormalPolicy::KeepVertex),
        ];
        if let Some(unclear) = self.choice("unclear", &unclear)? {
            options.ambiguous_normals = unclear;
        }
        Ok(options)
    }

    /// Points at one place stay apart when their `normals` differ, or, with a
    /// `normalAngle`, when they differ by more than that.
    pub fn duplicates(
        &self,
        count: usize,
    ) -> Result<(Option<Vec<Vec3>>, DuplicateConsolidationOptions)> {
        let mut options = DuplicateConsolidationOptions::default();
        let angle = self.number("normalAngle")?;
        let Some(normals) = self.doubles("normals")? else {
            return match angle {
                Some(_) => Err(err("normalAngle needs normals")),
                None => Ok((None, options)),
            };
        };
        if normals.len() != count * 3 {
            return Err(err("every point needs a normal"));
        }
        options.normal_policy = match angle {
            Some(angle) => DuplicateNormalPolicy::WithinAngle {
                maximum_radians: angle.to_radians(),
            },
            None => DuplicateNormalPolicy::ExactBits,
        };
        let normals = normals.chunks_exact(3);
        let normals = normals.map(|n| Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32));
        Ok((Some(normals.collect()), options))
    }

    /// The material of the walls of a plate.
    pub fn wall(&self) -> Result<Option<u32>> {
        match self.number("wallMaterial")? {
            Some(id) if id < 0.0 || id.fract() != 0.0 || id > f64::from(u32::MAX) => {
                Err(err("wallMaterial must be a whole number, 0 or more"))
            }
            id => Ok(id.map(|id| id as u32)),
        }
    }

    pub fn subdivision(&self, scheme: SubdivisionScheme) -> Result<MeshSubdivisionOptions> {
        let mut options = MeshSubdivisionOptions {
            scheme,
            ..Default::default()
        };
        if self.flag("keepBorders")? == Some(true) {
            options.loop_boundary = LoopBoundaryRule::Preserve;
        }
        Ok(options)
    }

    pub fn connectivity(&self) -> Result<ComponentConnectivity> {
        let choices = [
            ("edges", ComponentConnectivity::Edge),
            ("corners", ComponentConnectivity::Vertex),
        ];
        Ok(self
            .choice("connectedBy", &choices)?
            .unwrap_or(ComponentConnectivity::Edge))
    }

    pub fn orientation(&self) -> Result<OrientationOptions> {
        let mut options = OrientationOptions::default();
        if let Some(outwards) = self.flag("outwards")? {
            options.ensure_positive_volume = outwards;
        }
        Ok(options)
    }

    pub fn voxels(&self, size: f64) -> Result<VoxelDownsampleOptions> {
        let mut options = VoxelDownsampleOptions::new(size);
        let keep = [
            ("average", VoxelRepresentativePolicy::Centroid),
            ("nearest", VoxelRepresentativePolicy::NearestToCentroid),
            ("first", VoxelRepresentativePolicy::FirstSource),
        ];
        if let Some(keep) = self.choice("keep", &keep)? {
            options.representative = keep;
        }
        if let Some(origin) = self.doubles("origin")? {
            let [x, y, z] = origin[..] else {
                return Err(err("origin must be a point of three numbers"));
            };
            options.grid_origin.x = x;
            options.grid_origin.y = y;
            options.grid_origin.z = z;
        }
        Ok(options)
    }

    pub fn weld(&self, distance: f32) -> Result<MeshCleanupOptions> {
        let mut options = weld_options(distance);
        if self.flag("average")? == Some(true) {
            options.weld_attributes = WeldAttributePolicy::Average;
        }
        Ok(options)
    }

    pub fn planes(&self, initial: &[f32], iterations: u32) -> Result<PointToPlaneIcpOptions> {
        let mut options = PointToPlaneIcpOptions {
            rigid: self.icp(initial, iterations)?,
            ..Default::default()
        };
        if let Some(damping) = self.number("damping")? {
            options.damping = damping;
        }
        let normals = [
            ("flat", PointToPlaneNormalPolicy::GeometricFaces),
            ("smooth", PointToPlaneNormalPolicy::RequireVertexNormals),
        ];
        if let Some(normals) = self.choice("normals", &normals)? {
            options.normal_policy = normals;
        }
        Ok(options)
    }

    pub fn deformation_weights(&self) -> Result<Option<DeformationWeighting>> {
        self.choice(
            "weights",
            &[
                ("equal", DeformationWeighting::Uniform),
                ("length", DeformationWeighting::InverseSourceEdgeLength),
            ],
        )
    }
}
