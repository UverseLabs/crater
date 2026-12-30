//! Optional settings: an object whose missing fields keep the
//! defaults of the engine. The CPU and the GPU read them with the same code.
use crater::convex::{ConvexHullOptions, DuplicatePointPolicy, NonFinitePointPolicy};
use crater::curvature::{
    CurvatureAreaWeighting, CurvatureOptions, PrincipalCurvatureDirectionOptions,
};
use crater::deformation::{DeformationWeighting, MeshDeformationOptions};
use crater::distance_map::{DistanceMapLimits, DistanceMapPreparationLimits};
use crater::domains::DomainResourceLimits;
use crater::geodesic::{DegenerateTrianglePolicy, GeodesicMode, GeodesicOptions};
use crater::geometry64::Geometry64Limits;
use crater::level_set::LevelSetLimits;
use crater::minkowski::ConvexMinkowskiLimits;
use crater::offset::{
    AmbiguousOffsetNormalPolicy, BoundaryWallSeamPolicy, MeshOffsetOptions, OffsetAttributePolicy,
    OffsetIntersectionPolicy, OffsetResourceLimits,
};
use crater::oriented_bounds::{BoundsMethod, FacetFrameOptions};
use crater::pointcloud_filters::PointCloudFilterLimits;
use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, DuplicateNormalPolicy, VoxelDownsampleOptions,
    VoxelRepresentativePolicy,
};
use crater::pointcloud_reconstruction::PointCloudReconstructionLimits;
use crater::proximity::{ProximityBuildOptions, SurfaceFidelityOptions};
use crater::registration::{
    ObbCoarseAlignmentOptions, PointToPlaneIcpOptions, PointToPlaneNormalPolicy,
    ReflectionHandling, RegistrationModeResourceLimits, RigidIcpOptions, RobustKernel,
};
use crater::repair::RepairResourceLimits;
use crater::sampling::{
    MinimumDistanceGuarantee, MinimumDistanceOptions, SurfaceSamplingOptions,
    SurfaceSamplingPattern,
};
use crater::segmentation::SegmentationLimits;
use crater::segmentation::SegmentationOptions;
use crater::similarity_registration::{
    ScaleBoundHandling, SimilarityFitOptions, SimilarityIcpOptions, SimilarityIcpResourceLimits,
    SimilarityResourceLimits,
};
use crater::triangulation::{
    DelaunayPointSetOptions, PlanarRefinementOptions, PlanarTriangulationOptions,
};
use crater::{
    ArrangedBooleanChainOptions, ArrangementLimits, ArrangementOptions, CollisionOptions,
    ComponentConnectivity, CoplanarContactPolicy, IntersectionCoplanarPolicy, IntersectionLimits,
    IntersectionOptions, IsotropicRemeshConstraints, LoopBoundaryRule, LoopIrregularRule,
    MeshOpsLimits, MeshSubdivisionOptions, MeshSubsetOptions, MultiContourLimits,
    NeighborhoodLimits, NeighborhoodOptions, OuterShellOptions, OuterShellResourceLimits,
    RemeshFeaturePolicy, RemeshFlipSurfacePolicy, SelfCollisionFilter, SubdivisionScheme,
    VertexIndexingPolicy, WeldAttributePolicy,
};
use crater::{
    IsotropicRemeshOptions, MeshSimplifyOptions, MeshSmoothingOptions, RemeshBoundaryPolicy,
    SimplifyAttributePolicy, SimplifyBoundaryPolicy, SimplifyNonManifoldPolicy,
    SimplifyOrientationConflictPolicy, SimplifyPlacement, SimplifySeamPolicy, SimplifyStrategy,
    SimplifyTarget, SmoothingConstraint, SmoothingMethod, SmoothingWeighting,
    VertexNormalWeighting,
};

use super::*;
use crate::host::{field, has_fields, numbers, whole_numbers};
use crate::ops::{
    deformation_options, remesh_options, rigid_options, segmentation_options, smoothing_options,
    weld_options,
};

pub(crate) struct Settings<'a>(pub(crate) &'a Value);

impl Settings<'_> {
    pub fn get(&self, name: &str) -> Option<Value> {
        field(self.0, name)
    }
    pub fn number(&self, name: &str) -> Result<Option<f64>> {
        match self.get(name) {
            None => Ok(None),
            Some(value) => match value.as_f64() {
                Some(number) if !number.is_nan() => Ok(Some(number)),
                _ => Err(bad(format!("{name} must be a number"))),
            },
        }
    }
    pub fn flag(&self, name: &str) -> Result<Option<bool>> {
        match self.get(name) {
            None => Ok(None),
            Some(value) => match value.as_bool() {
                Some(flag) => Ok(Some(flag)),
                None => Err(bad(format!("{name} must be true or false"))),
            },
        }
    }
    /// One of the names in `choices`.
    /// A distance, for example.
    pub fn from_zero(&self, name: &str) -> Result<Option<f64>> {
        match self.number(name)? {
            Some(value) if value < 0.0 => Err(bad(format!("{name} must be a number from 0 up"))),
            value => Ok(value),
        }
    }
    pub fn choice<T: Copy>(&self, name: &str, choices: &[(&str, T)]) -> Result<Option<T>> {
        let Some(value) = self.get(name) else {
            return Ok(None);
        };
        let text = value.as_string().unwrap_or_default();
        match choices.iter().find(|(known, _)| *known == text) {
            Some((_, choice)) => Ok(Some(*choice)),
            None => {
                let known: Vec<_> = choices.iter().map(|(known, _)| *known).collect();
                Err(bad(format!("{name} must be one of {}", known.join(", "))))
            }
        }
    }
    pub fn uints(&self, name: &str) -> Result<Option<Vec<u32>>> {
        self.get(name)
            .map(|value| {
                whole_numbers(value)
                    .ok_or_else(|| bad(format!("{name} must be a list of whole numbers")))
            })
            .transpose()
    }
    pub fn doubles(&self, name: &str) -> Result<Option<Vec<f64>>> {
        self.get(name)
            .map(|value| {
                numbers(value).ok_or_else(|| bad(format!("{name} must be a list of numbers")))
            })
            .transpose()
    }
    /// Whether nothing is set.
    pub fn is_empty(&self) -> bool {
        !has_fields(self.0)
    }

    /// An error when one of these is set, for the GPU, which must not
    /// ignore what it cannot do.
    #[cfg(feature = "gpu-core")]
    pub fn refuse(&self, names: &[&str]) -> Result<()> {
        match names.iter().find(|name| self.get(name).is_some()) {
            Some(name) => Err(bad(format!("{name} exists on the CPU only"))),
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
            if !(0.0..=180.0).contains(&angle) {
                return Err(bad("maxTurn must be 0 to 180 degrees"));
            }
            options.maximum_normal_deviation_radians = angle.to_radians();
        }
        if self.flag("fast")? == Some(true) {
            options.strategy = SimplifyStrategy::ParallelIndependentSet;
        }
        if self.flag("onEdges")? == Some(true) {
            options.placement = SimplifyPlacement::EdgeConstrained;
        }
        let branching = [
            ("fixed", SimplifyNonManifoldPolicy::Preserve),
            ("free", SimplifyNonManifoldPolicy::Allow),
            ("stop", SimplifyNonManifoldPolicy::Reject),
        ];
        if let Some(kind) = self.choice("branching", &branching)? {
            options.non_manifold = kind;
        }
        let conflicting = [
            ("fixed", SimplifyOrientationConflictPolicy::Preserve),
            ("free", SimplifyOrientationConflictPolicy::Allow),
            ("stop", SimplifyOrientationConflictPolicy::Reject),
        ];
        if let Some(kind) = self.choice("conflicting", &conflicting)? {
            options.orientation_conflicts = kind;
        }
        if let Some(area) = self.number("minArea")? {
            options.minimum_triangle_area = area;
        }
        if self.flag("blend")? == Some(false) {
            options.attributes = SimplifyAttributePolicy::KeepRepresentative;
        }
        Ok(options)
    }

    pub fn remesh(&self, edge: f32, iterations: u32, angle: f32) -> Result<IsotropicRemeshOptions> {
        let mut options = remesh_options(edge, iterations, angle);
        if self.flag("keepBorders")? == Some(false) {
            options.boundary = RemeshBoundaryPolicy::Remesh;
        }
        let creases = [
            ("keep", RemeshFeaturePolicy::Preserve),
            ("ignore", RemeshFeaturePolicy::Ignore),
        ];
        if let Some(creases) = self.choice("creases", &creases)? {
            options.features = creases;
        }
        let flips = [
            ("close", RemeshFlipSurfacePolicy::PreserveSampled),
            ("free", RemeshFlipSurfacePolicy::Unrestricted),
        ];
        if let Some(flips) = self.choice("flips", &flips)? {
            options.flip_surface = flips;
        }
        if let Some(length) = self.number("splitAbove")? {
            options.split_threshold = length as f32;
        }
        if let Some(length) = self.number("collapseBelow")? {
            options.collapse_threshold = length as f32;
        }
        if let Some(angle) = self.number("maxTurn")? {
            options.minimum_normal_cosine = angle.to_radians().cos() as f32;
        }
        if let Some(strength) = self.number("strength")? {
            options.relaxation = strength as f32;
        }
        Ok(options)
    }

    pub fn smoothing(&self, iterations: u32, keep_volume: bool) -> Result<MeshSmoothingOptions> {
        let mut options = smoothing_options(iterations, keep_volume);
        if let Some(strength) = self.number("strength")? {
            if !(strength > 0.0 && strength <= 1.0) {
                return Err(bad("strength must be above 0 and at most 1"));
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
        if let Some(kind) = self.choice("borders", &borders)? {
            options.boundary = kind;
        }
        if let Some(kind) = self.choice("branching", &borders)? {
            options.non_manifold = kind;
        }
        if let Some(kind) = self.choice("conflicting", &borders)? {
            options.orientation_conflict = kind;
        }
        if let Some(kind) = self.choice("flat", &borders)? {
            options.degenerate = kind;
        }
        if let Some(angle) = self.number("maxBend")? {
            if !(0.0..=90.0).contains(&angle) {
                return Err(bad("maxBend must be 0 to 90 degrees"));
            }
            options.feature_tangent_minimum_opposition = angle.to_radians().cos() as f32;
        }
        if let Some(movement) = self.number("stopBelow")? {
            options.convergence_threshold = movement as f32;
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
        self.grow(&mut options.limits)?;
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
        if let Some(count) = self.number("minPoints")? {
            options.minimum_correspondences = count as usize;
        }
        if let Some(step) = self.number("minMove")? {
            options.translation_tolerance = step;
        }
        if let Some(step) = self.number("minTurn")? {
            options.rotation_tolerance_radians = step.to_radians();
        }
        if let Some(change) = self.number("stopBelow")? {
            options.root_mean_square_tolerance = change;
        }
        if let Some(tolerance) = self.number("degenerate")? {
            options.degeneracy_tolerance = tolerance;
        }
        options.reflection_handling = self.mirrors()?;
        Ok(options)
    }

    /// The nearest turn, instead of an error, for points that are mirrored.
    pub fn mirrors(&self) -> Result<ReflectionHandling> {
        Ok(if self.flag("allowMirrored")? == Some(true) {
            ReflectionHandling::ClosestProperRotation
        } else {
            ReflectionHandling::Reject
        })
    }

    fn scale_limit(&self) -> Result<ScaleBoundHandling> {
        let handling = [
            ("stop", ScaleBoundHandling::Reject),
            ("clamp", ScaleBoundHandling::Clamp),
        ];
        Ok(self
            .choice("scaleLimit", &handling)?
            .unwrap_or(ScaleBoundHandling::Reject))
    }

    /// The settings that only a fit with a scale has.
    pub fn similarity(&self, options: &mut SimilarityIcpOptions) -> Result<()> {
        options.scale_bound_handling = self.scale_limit()?;
        if let Some(scale) = self.number("minScale")? {
            options.minimum_scale = scale;
        }
        if let Some(scale) = self.number("maxScale")? {
            options.maximum_scale = scale;
        }
        if let Some(step) = self.number("minScaleStep")? {
            options.scale_tolerance = step;
        }
        if let Some(tolerance) = self.number("minCorrelation")? {
            options.positive_scale_correlation_tolerance = tolerance;
        }
        self.grow(&mut options.resource_limits)
    }

    pub fn scaled_fit(&self) -> Result<SimilarityFitOptions> {
        let mut options = SimilarityFitOptions {
            reflection_handling: self.mirrors()?,
            scale_bound_handling: self.scale_limit()?,
            capture_correspondence_provenance: false,
            ..Default::default()
        };
        if let Some(scale) = self.number("minScale")? {
            options.minimum_scale = scale;
        }
        if let Some(scale) = self.number("maxScale")? {
            options.maximum_scale = scale;
        }
        if let Some(tolerance) = self.number("degenerate")? {
            options.degeneracy_tolerance = tolerance;
        }
        if let Some(tolerance) = self.number("minCorrelation")? {
            options.positive_scale_correlation_tolerance = tolerance;
        }
        self.grow(&mut options.resource_limits)?;
        Ok(options)
    }

    pub fn boxes(&self) -> Result<ObbCoarseAlignmentOptions> {
        let mut options = ObbCoarseAlignmentOptions {
            estimate_uniform_scale: self.flag("scale")?.unwrap_or(false),
            ..Default::default()
        };
        if let Some(share) = self.number("share")? {
            options.trim_fraction = share as f32;
        }
        if let Some(scale) = self.number("minScale")? {
            options.minimum_scale = scale;
        }
        if let Some(scale) = self.number("maxScale")? {
            options.maximum_scale = scale;
        }
        if let Some(samples) = self.number("samples")? {
            options.maximum_samples_per_direction = samples.is_finite().then_some(samples as usize);
        }
        self.grow(&mut options.resource_limits)?;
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
            let mut apart = MinimumDistanceOptions {
                distance,
                ..Default::default()
            };
            if let Some(attempts) = self.number("attempts")? {
                apart.attempts_per_sample = attempts as u32;
            }
            apart.guarantee = if self.flag("exactCount")? == Some(true) {
                MinimumDistanceGuarantee::RequireExactCount
            } else {
                MinimumDistanceGuarantee::BestEffort
            };
            options.minimum_distance = Some(apart);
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
        let mut options = self.curvature_areas()?;
        if let Some(limit) = self.number("flatBelow")? {
            options.flat_curvature_threshold = limit;
        }
        Ok(options)
    }

    fn curvature_areas(&self) -> Result<CurvatureOptions> {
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

    pub fn directions(&self, rings: u32) -> Result<PrincipalCurvatureDirectionOptions> {
        let mut options = PrincipalCurvatureDirectionOptions {
            curvature: self.curvature_areas()?,
            neighborhood_rings: rings as usize,
            ..Default::default()
        };
        if let Some(share) = self.number("roundBelow")? {
            options.umbilic_relative_tolerance = share;
        }
        self.grow(&mut options)?;
        Ok(options)
    }

    pub fn geodesic(&self, exact: bool) -> Result<GeodesicOptions> {
        let edges = self.flag("edgesOnly")? == Some(true);
        if edges && exact {
            return Err(bad("edgesOnly and exact do not go together"));
        }
        let flat = [
            ("keep", DegenerateTrianglePolicy::KeepEdges),
            ("skip", DegenerateTrianglePolicy::Skip),
        ];
        Ok(GeodesicOptions {
            mode: match (exact, edges) {
                (true, _) => GeodesicMode::Exact,
                (_, true) => GeodesicMode::Edge,
                _ => GeodesicMode::TriangleSteiner,
            },
            degenerate_policy: self
                .choice("flat", &flat)?
                .unwrap_or(DegenerateTrianglePolicy::KeepEdges),
            ..Default::default()
        })
    }

    pub fn deformation(&self) -> Result<MeshDeformationOptions> {
        let mut options = deformation_options();
        if let Some(weights) = self.deformation_weights()? {
            options.weighting = weights;
        }
        if let Some(steps) = self.number("iterations")? {
            options.maximum_iterations = steps as u32;
        }
        if let Some(tolerance) = self.from_zero("tolerance")? {
            options.relative_tolerance = tolerance;
        }
        if let Some(tolerance) = self.from_zero("absoluteTolerance")? {
            options.absolute_tolerance = tolerance;
        }
        self.grow(&mut options)?;
        Ok(options)
    }

    /// Points that are not numbers are an error or left out; so are doubles.
    pub fn hull(&self) -> Result<ConvexHullOptions> {
        let invalid = [
            ("stop", NonFinitePointPolicy::Reject),
            ("skip", NonFinitePointPolicy::Ignore),
        ];
        let duplicates = [
            ("merge", DuplicatePointPolicy::MergeKeepFirst),
            ("stop", DuplicatePointPolicy::Reject),
        ];
        Ok(ConvexHullOptions {
            non_finite: self
                .choice("invalid", &invalid)?
                .unwrap_or(NonFinitePointPolicy::Reject),
            duplicates: self
                .choice("duplicates", &duplicates)?
                .unwrap_or(DuplicatePointPolicy::MergeKeepFirst),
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

    /// `tight` looks along every face of the hull.
    pub fn box_method(&self, tight: bool) -> Result<BoundsMethod> {
        Ok(if tight {
            BoundsMethod::HullFacetFrames(self.limits()?)
        } else {
            BoundsMethod::PrincipalAxes
        })
    }

    /// How close to the surface a point counts as on it.
    pub fn on_surface(&self) -> Result<Option<f32>> {
        match self.number("onSurface")? {
            Some(distance) if !(distance >= 0.0 && distance.is_finite()) => {
                Err(bad("onSurface must be a number from 0 up"))
            }
            distance => Ok(distance.map(|distance| distance as f32)),
        }
    }

    pub fn on_plane(&self) -> Result<SliceOptions> {
        let mut options = SliceOptions::default();
        if let Some(tolerance) = self.from_zero("tolerance")? {
            options.tolerance = tolerance;
        }
        Ok(options)
    }

    pub fn slicing(&self) -> Result<SliceOptions> {
        let mut options = self.on_plane()?;
        if let Some(edges) = self.flag("flatEdges")? {
            options.include_coplanar_interior_edges = edges;
        }
        Ok(options)
    }

    pub fn collision(&self) -> Result<CollisionOptions> {
        let mut options = CollisionOptions::default();
        if let Some(tolerance) = self.from_zero("tolerance")? {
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
        if let Some(tolerance) = self.from_zero("relativeTolerance")? {
            options.relative_tolerance = tolerance;
        }
        Ok(options)
    }

    /// Which triangles of one mesh are not compared with each other.
    pub fn neighbors_skipped(&self) -> Result<SelfCollisionFilter> {
        let skip = [
            ("corner", SelfCollisionFilter::ExcludeSharedVertex),
            ("edge", SelfCollisionFilter::ExcludeSharedEdge),
            ("none", SelfCollisionFilter::DistinctTriangles),
        ];
        Ok(self
            .choice("skip", &skip)?
            .unwrap_or(SelfCollisionFilter::ExcludeSharedVertex))
    }

    /// For lines only. Areas have none, so `areas` would change nothing.
    pub fn line_intersection(&self) -> Result<IntersectionOptions> {
        let flat = [("ignore", ()), ("all", ())];
        self.choice("flat", &flat)?;
        self.intersection()
    }

    pub fn intersection(&self) -> Result<IntersectionOptions> {
        let flat = [
            ("ignore", IntersectionCoplanarPolicy::Ignore),
            ("areas", IntersectionCoplanarPolicy::PairPolygons),
            ("all", IntersectionCoplanarPolicy::PairPolygonsAndBoundary),
        ];
        let mut options = IntersectionOptions {
            coplanar: self
                .choice("flat", &flat)?
                .unwrap_or(IntersectionCoplanarPolicy::PairPolygons),
            ..Default::default()
        };
        if let Some(tolerance) = self.from_zero("tolerance")? {
            options.absolute_tolerance = tolerance;
        }
        if let Some(tolerance) = self.from_zero("relativeTolerance")? {
            options.relative_tolerance = tolerance;
        }
        self.grow(&mut options.limits)?;
        Ok(options)
    }

    pub fn arrangement(&self) -> Result<ArrangementOptions> {
        let mut options = ArrangementOptions {
            intersection: self.intersection()?,
            ..Default::default()
        };
        self.grow(&mut options.limits)?;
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
        let stop = self.flag("stopOnCrossing")? == Some(true);
        let crossings = [("exact", 0), ("boxes", 1), ("none", 2)];
        options.intersections = match (self.choice("crossings", &crossings)?.unwrap_or(0), stop) {
            (0, false) => OffsetIntersectionPolicy::DiagnoseExact,
            (0, true) => OffsetIntersectionPolicy::RejectExact,
            (1, false) => OffsetIntersectionPolicy::DiagnosePotential,
            (1, true) => OffsetIntersectionPolicy::RejectPotential,
            (_, false) => OffsetIntersectionPolicy::Unchecked,
            _ => return Err(bad("stopOnCrossing needs crossings to be exact or boxes")),
        };
        self.grow(&mut options.limits)?;
        Ok(options)
    }

    /// What happens to the normals of moved faces.
    pub fn layer_normals(&self) -> Result<OffsetAttributePolicy> {
        let normals = [
            ("layers", OffsetAttributePolicy::LayerAware),
            ("source", OffsetAttributePolicy::PreserveSource),
            ("none", OffsetAttributePolicy::DropDirectional),
        ];
        Ok(self
            .choice("normals", &normals)?
            .unwrap_or(OffsetAttributePolicy::LayerAware))
    }

    pub fn sharp_walls(&self) -> Result<BoundaryWallSeamPolicy> {
        let walls = [
            ("sharp", BoundaryWallSeamPolicy::DuplicateBoundaryVertices),
            ("shared", BoundaryWallSeamPolicy::ShareLayerVertices),
        ];
        Ok(self
            .choice("walls", &walls)?
            .unwrap_or(BoundaryWallSeamPolicy::DuplicateBoundaryVertices))
    }

    pub fn subset(&self) -> Result<MeshSubsetOptions> {
        Ok(MeshSubsetOptions {
            vertex_indexing: if self.flag("keepVertices")? == Some(true) {
                VertexIndexingPolicy::Preserve
            } else {
                VertexIndexingPolicy::Compact
            },
            limits: self.limits()?,
        })
    }

    pub fn outer_shell(&self) -> Result<OuterShellOptions> {
        Ok(OuterShellOptions {
            arrangement: self.arrangement()?,
            limits: self.limits()?,
            ..Default::default()
        })
    }

    pub fn neighborhood(&self) -> Result<NeighborhoodOptions> {
        Ok(NeighborhoodOptions {
            include_center: self.flag("self")? == Some(true),
        })
    }

    /// Points at one place stay apart when their `normals` differ, or, with a
    /// `normalAngle`, when they differ by more than that.
    pub fn duplicates(
        &self,
        count: usize,
    ) -> Result<(Option<Vec<Vec3>>, DuplicateConsolidationOptions)> {
        let mut options = DuplicateConsolidationOptions::default();
        self.grow(&mut options.limits)?;
        let angle = self.number("normalAngle")?;
        let Some(normals) = self.doubles("normals")? else {
            return match angle {
                Some(_) => Err(bad("normalAngle needs normals")),
                None => Ok((None, options)),
            };
        };
        if normals.len() != count * 3 {
            return Err(bad("every point needs a normal"));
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
                Err(bad("wallMaterial must be a whole number, 0 or more"))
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
        let irregular = [
            ("keep", LoopIrregularRule::Preserve),
            ("stop", LoopIrregularRule::Reject),
        ];
        if let Some(irregular) = self.choice("irregular", &irregular)? {
            options.loop_irregular = irregular;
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
                return Err(bad("origin must be a point of three numbers"));
            };
            options.grid_origin.x = x;
            options.grid_origin.y = y;
            options.grid_origin.z = z;
        }
        self.grow(&mut options.limits)?;
        Ok(options)
    }

    pub fn weld(&self, distance: f32) -> Result<MeshCleanupOptions> {
        let mut options = weld_options(distance);
        if self.flag("average")? == Some(true) {
            options.weld_attributes = WeldAttributePolicy::Average;
        }
        let duplicates = [
            ("keep", DuplicateFacePolicy::Keep),
            ("same", DuplicateFacePolicy::SameWinding),
            ("any", DuplicateFacePolicy::AnyWinding),
        ];
        if let Some(duplicates) = self.choice("duplicates", &duplicates)? {
            options.duplicate_faces = duplicates;
        }
        match self.number("flatBelow")? {
            Some(area) if area < 0.0 => options.degenerate_faces = DegenerateFacePolicy::Keep,
            Some(area) => {
                options.degenerate_faces = DegenerateFacePolicy::Remove {
                    minimum_area: area as f32,
                };
            }
            None => {}
        }
        if let Some(unused) = self.flag("keepUnused")? {
            options.compact_unreferenced_vertices = !unused;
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
            ("either", PointToPlaneNormalPolicy::PreferVertexNormals),
        ];
        if let Some(normals) = self.choice("normals", &normals)? {
            options.normal_policy = normals;
        }
        if let Some(angle) = self.number("maxTurnStep")? {
            options.maximum_rotation_step_radians = angle.to_radians();
        }
        if let Some(step) = self.number("maxMoveStep")? {
            options.maximum_translation_step = step;
        }
        if let Some(tolerance) = self.number("rank")? {
            options.rank_tolerance = tolerance;
        }
        self.grow(&mut options.resource_limits)?;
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

/// Numbers above which the engine refuses to start, so that a mistake does
/// not fill the memory.
pub(crate) trait Limits {
    fn grow(&mut self, by: f64);
}

impl Settings<'_> {
    /// `limits: 4` allows four times as much of everything.
    pub fn grow(&self, limits: &mut impl Limits) -> Result<()> {
        match self.number("limits")? {
            None => Ok(()),
            Some(by) if by > 0.0 => {
                limits.grow(by);
                Ok(())
            }
            Some(_) => Err(bad("limits must be above 0")),
        }
    }
    /// The usual limits, or larger ones.
    pub fn limits<T: Limits + Default>(&self) -> Result<T> {
        let mut limits = T::default();
        self.grow(&mut limits)?;
        Ok(limits)
    }
}

macro_rules! limits {
    ($($kind:ty: $($field:ident)*;)*) => {
        $(impl Limits for $kind {
            fn grow(&mut self, by: f64) {
                // A conversion from f64 stops at the largest whole number.
                $(self.$field = (self.$field as f64 * by) as _;)*
            }
        })*
    };
}

limits! {
    ArrangedBooleanChainOptions: max_operands max_workspace_bytes;
    ArrangementLimits: max_constraint_references max_constraints_per_triangle
        max_planar_pair_tests max_output_vertices_per_operand max_output_triangles_per_operand
        max_embedded_edges_per_operand max_provenance_records_per_operand
        max_workspace_bytes_per_operand;
    ConvexMinkowskiLimits: maximum_points_per_operand maximum_candidate_pairs
        maximum_unique_candidates maximum_output_provenance_pairs;
    DelaunayPointSetOptions: max_input_points max_output_triangles max_workspace_bytes;
    DistanceMapLimits: max_samples max_work max_workspace_bytes;
    DistanceMapPreparationLimits: max_source_vertices max_source_triangles max_workspace_bytes;
    DomainResourceLimits: max_edge_events max_domains max_workspace_bytes max_nesting_pairs
        max_nesting_raycast_work max_nesting_hits max_output_triangles max_output_vertices;
    FacetFrameOptions: candidate_limit;
    Geometry64Limits: max_vertices max_faces max_face_corners max_vertices_per_face
        max_output_triangles max_polygon_pair_tests max_curve_points max_curve_segments
        max_curve_polylines max_polyline_references max_workspace_bytes;
    IntersectionLimits: max_broad_phase_work max_candidate_pairs max_contacts max_graph_points
        max_graph_segments max_provenance_records max_coplanar_polygon_vertices
        max_workspace_bytes;
    IsotropicRemeshConstraints<'_>: max_workspace_bytes;
    LevelSetLimits: max_grid_samples max_grid_cells max_output_vertices max_output_triangles
        max_workspace_bytes;
    MeshDeformationOptions: maximum_vertices maximum_unique_edges maximum_edge_events;
    MeshIoLimits: max_input_bytes max_output_bytes max_working_bytes max_vertices max_triangles
        max_obj_face_vertices max_obj_polygon_work max_obj_token_bytes max_line_bytes;
    MeshOpsLimits: max_inputs max_output_vertices max_output_triangles max_workspace_bytes;
    MultiContourLimits: max_levels max_bands max_triangle_level_references max_output_points
        max_output_segments max_output_triangles max_workspace_bytes;
    NeighborhoodLimits: max_vertices max_adjacency_entries max_output_entries max_workspace_bytes;
    OffsetResourceLimits: maximum_vertices maximum_triangles maximum_edge_events
        maximum_provenance_entries maximum_candidate_pair_tests maximum_retained_potential_pairs;
    OuterShellResourceLimits: max_candidate_pairs max_arranged_vertices max_arranged_triangles
        max_classification_queries max_output_vertices max_output_triangles
        max_provenance_records max_workspace_bytes;
    PlanarRefinementOptions: max_additional_vertices max_output_triangles max_workspace_bytes
        max_encroachment_tests;
    PlanarTriangulationOptions: max_vertices max_holes max_segments max_output_triangles
        max_segment_pair_tests max_hole_pair_tests max_point_in_ring_edge_tests;
    PointCloudFilterLimits: max_points max_neighbor_relations max_workspace_bytes;
    PointCloudReconstructionLimits: max_input_points max_grid_samples max_grid_cells
        max_output_vertices max_output_triangles max_provenance_entries max_neighbor_visits
        max_workspace_bytes;
    PrincipalCurvatureDirectionOptions: max_neighborhood_vertices max_workspace_bytes;
    ProximityBuildOptions: maximum_acceleration_bytes maximum_build_bytes;
    RegistrationModeResourceLimits: maximum_source_points maximum_target_points maximum_samples
        maximum_neighbors maximum_report_correspondences maximum_workspace_bytes;
    RepairResourceLimits: max_vertices max_triangles max_boundary_edges max_candidate_pairs
        max_self_intersections max_new_triangles max_provenance_contributions;
    SegmentationLimits: max_vertices max_triangles max_edge_events max_seeds max_regions
        max_working_bytes;
    SimilarityIcpResourceLimits: maximum_source_points maximum_sampled_points
        maximum_report_correspondences;
    SimilarityResourceLimits: maximum_correspondences;
    SurfaceFidelityOptions: maximum_samples maximum_working_bytes;
}
