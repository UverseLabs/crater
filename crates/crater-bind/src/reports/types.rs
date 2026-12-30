//! Written by `packages/python/scripts/reports.py` from the engine's source.
#![allow(deprecated, irrefutable_let_patterns)]
use super::{Tell, Told, names, number_names, report};

report!(crater::ArrangedBooleanChainReport, "ArrangedBooleanChainReport", input_topologies arranged_topology output_topology arranged_boundary_edges selected_atomic_facets discarded_atomic_facets classification_queries vertex_provenance triangle_provenance source_triangle_outputs certification);
report!(crater::arrangement::ArrangedMesh, "ArrangedMesh", mesh vertex_provenance triangle_provenance intersection_points intersection_edges);
report!(crater::arrangement::ArrangementDiagnostics, "ArrangementDiagnostics", source_triangles_a source_triangles_b split_source_triangles_a split_source_triangles_b output_vertices_a output_vertices_b output_triangles_a output_triangles_b embedded_points_a embedded_points_b embedded_edges_a embedded_edges_b planar_pair_tests);
report!(crater::arrangement::ArrangementTriangleProvenance, "ArrangementTriangleProvenance", source_triangle material_id);
impl Tell for crater::arrangement::ArrangementVertexOccurrence {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceTriangle { .. } => "source_triangle",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::SourceVertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::SourceTriangle {
            triangle: value, ..
        } = self
        {
            all.push(("triangle", Tell::tell(value)));
        }
        if let Self::SourceTriangle {
            barycentric: value, ..
        } = self
        {
            all.push(("barycentric", Tell::tell(value)));
        }

        Told::Report("ArrangementVertexOccurrence", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceTriangle { .. } => "source_triangle",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["source_vertex", "source_triangle", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceVertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceTriangle {
                                triangle: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "barycentric",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceTriangle {
                                barycentric: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("ArrangementVertexOccurrence", all)
    }
}
report!(crater::mesh_io::AttributeChannels, "AttributeChannels", normals tangents tex_coords_0 colors_0 triangle_materials);
names!(crater::Backend, Auto "auto" Cpu "cpu" Gpu "gpu");
report!(crater::arrangement::BinaryMeshArrangement, "BinaryMeshArrangement", a b diagnostics);
names!(crater::BooleanAlgorithm, Surface "surface" Field "field");
report!(crater::BooleanChainFacetContribution, "BooleanChainFacetContribution", source coefficient);
report!(crater::BooleanChainSourceTriangle, "BooleanChainSourceTriangle", input triangle);
report!(crater::BooleanChainTriangleProvenance, "BooleanChainTriangleProvenance", owner contributors output_reversed_from_owner);
impl Tell for crater::BooleanChainVertexOccurrence {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceTriangle { .. } => "source_triangle",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::SourceVertex { input: value, .. } = self {
            all.push(("input", Tell::tell(value)));
        }
        if let Self::SourceVertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::SourceTriangle { source: value, .. } = self {
            all.push(("source", Tell::tell(value)));
        }
        if let Self::SourceTriangle {
            barycentric: value, ..
        } = self
        {
            all.push(("barycentric", Tell::tell(value)));
        }

        Told::Report("BooleanChainVertexOccurrence", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceTriangle { .. } => "source_triangle",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["source_vertex", "source_triangle", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "input",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceVertex { input: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceVertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "source",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceTriangle { source: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "barycentric",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceTriangle {
                                barycentric: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("BooleanChainVertexOccurrence", all)
    }
}
report!(crater::BooleanDiagnostics, "BooleanDiagnostics", algorithm input_a input_b output resolution voxel_size approximate);
report!(crater::BooleanResult, "BooleanResult", mesh stats diagnostics);
report!(crater::repair::BoundaryStitchRecord, "BoundaryStitchRecord", loop_a loop_b vertex_pairs maximum_distance boundary_edges_removed);
names!(crater::repair::BoundaryStitchStatus, Disabled "disabled" NoCompleteLoopPair "no_complete_loop_pair" RejectedLocalTopologyCertificate "rejected_local_topology_certificate" Accepted "accepted");
report!(crater::Bounds, "Bounds", min max);
names!(crater::oriented_bounds::BoundsDimension, Empty "empty" Point "point" Segment "segment" Planar "planar" Solid "solid");
report!(crater::CacheMetrics, "CacheMetrics", bvh_hits bvh_misses resident_bytes entry_count gpu_scene_hits gpu_scene_misses gpu_resident_bytes gpu_entry_count gpu_field_hits gpu_field_misses gpu_field_resident_bytes gpu_field_entry_count gpu_scratch_hits gpu_scratch_misses gpu_scratch_resident_bytes gpu_scratch_entry_count surface_preview_plan_hits surface_preview_plan_misses surface_preview_plan_resident_bytes surface_preview_plan_entry_count surface_materialized_hits surface_materialized_misses);
report!(crater::ClosedMesh, "ClosedMesh", mesh holes removed triangle_sources vertex_outputs);
report!(crater::ClosestPoint, "ClosestPoint", triangle position barycentric geometric_normal distance_squared);
report!(crater::CollisionResult, "CollisionResult", candidate_pairs contacts narrow_phase_tests exhaustive);
report!(crater::pointcloud_filters::ConsolidatedPoint, "ConsolidatedPoint", position representative_source representative_normal source_indices);
impl Tell for crater::ContactGeometry {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Point { .. } => "point",
            Self::Segment { .. } => "segment",
            Self::Polygon { .. } => "polygon",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Point(value) = self {
            all.push(("point", Tell::tell(value)));
        }
        if let Self::Segment(value) = self {
            all.push(("segment", Tell::tell(value)));
        }
        if let Self::Polygon(value) = self {
            all.push(("polygon", Tell::tell(value)));
        }

        Told::Report("ContactGeometry", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Point { .. } => "point",
            Self::Segment { .. } => "segment",
            Self::Polygon { .. } => "polygon",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["point", "segment", "polygon", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "point",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Point(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "segment",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Segment(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "polygon",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Polygon(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("ContactGeometry", all)
    }
}
report!(crater::ContactPoint, "ContactPoint", position position_a position_b barycentric_a barycentric_b);
report!(crater::convex::ConvexHull2d, "ConvexHull2d", dimension vertices vertex_sources input_disposition);
names!(crater::convex::ConvexHull2dDimension, Empty "empty" Point "point" Segment "segment" Area "area");
report!(crater::convex::ConvexHull3d, "ConvexHull3d", geometry vertex_sources input_disposition facets triangle_facets planar_normal);
impl Tell for crater::convex::ConvexHull3dGeometry {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Empty { .. } => "empty",
            Self::Point { .. } => "point",
            Self::Segment { .. } => "segment",
            Self::Planar { .. } => "planar",
            Self::Solid { .. } => "solid",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Point(value) = self {
            all.push(("point", Tell::tell(value)));
        }
        if let Self::Segment(value) = self {
            all.push(("segment", Tell::tell(value)));
        }
        if let Self::Planar(value) = self {
            all.push(("planar", Tell::tell(value)));
        }
        if let Self::Solid(value) = self {
            all.push(("solid", Tell::tell(value)));
        }

        Told::Report("ConvexHull3dGeometry", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Empty { .. } => "empty",
            Self::Point { .. } => "point",
            Self::Segment { .. } => "segment",
            Self::Planar { .. } => "planar",
            Self::Solid { .. } => "solid",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["empty", "point", "segment", "planar", "solid", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "point",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Point(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "segment",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Segment(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "planar",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Planar(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "solid",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Solid(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("ConvexHull3dGeometry", all)
    }
}
report!(crater::convex::ConvexHullFacet, "ConvexHullFacet", vertices source_points triangles);
names!(crater::minkowski::ConvexMinkowskiOperation, Sum "sum" Difference "difference");
report!(crater::minkowski::ConvexMinkowskiResult, "ConvexMinkowskiResult", operation candidate_hull vertex_provenance source_pair_count candidate_pair_count unique_candidate_count);
report!(crater::intersection::CoplanarOverlap, "CoplanarOverlap", pair points normal_a normal_b);
names!(crater::curvature::CurvatureFeatureKind, Unclassified "unclassified" Flat "flat" ConvexElliptic "convex_elliptic" ConcaveElliptic "concave_elliptic" Saddle "saddle" Ridge "ridge" Valley "valley");
report!(crater::curvature::CurvatureSummary, "CurvatureSummary", vertex_count referenced_vertices unreferenced_vertices interior_manifold_vertices boundary_manifold_vertices non_manifold_vertices vertices_with_orientation_conflicts vertices_with_degenerate_triangles vertices_with_principal_estimates);
report!(crater::deformation::DeformationProvenance, "DeformationProvenance", identity_vertex_map identity_triangle_map handle_vertices solved_free_vertices);
names!(crater::deformation::DeformationWeighting, Uniform "uniform" InverseSourceEdgeLength "inverse_source_edge_length");
report!(crater::triangulation::DelaunayPointSetDiagnostics, "DelaunayPointSetDiagnostics", input_points unique_points merged_duplicate_points triangle_count convex_hull_edges interior_edges degenerate_triangles exact_predicate_delaunay);
report!(crater::triangulation::DelaunayPointSetTriangulation, "DelaunayPointSetTriangulation", vertices triangles vertex_provenance diagnostics);
report!(crater::triangulation::DelaunayVertexProvenance, "DelaunayVertexProvenance", output_vertex input_vertices);
report!(crater::proximity::DirectedHausdorffBounds, "DirectedHausdorffBounds", sampled_lower_bound covering_upper_bound source_covering_radius certification);
report!(crater::proximity::DirectedSurfaceFidelity, "DirectedSurfaceFidelity", sample_count positive_area_sample_count source_surface_area sampled_chamfer_mean_distance sampled_chamfer_root_mean_square_distance hausdorff);
report!(crater::registration::DirectionalChamferReport, "DirectionalChamferReport", sampled_source_points retained_correspondences rejected_by_distance rejected_by_trimming mean_squared_distance root_mean_square_distance maximum_distance correspondences);
report!(crater::distance_map::DistanceMapBoundsReport, "DistanceMapBoundsReport", requested min max max_f32_coordinate_error f32_collapsed_axes);
impl Tell for crater::distance_map::DistanceMapDomain {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Explicit { .. } => "explicit",
            Self::MeshBounds { .. } => "mesh_bounds",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Explicit { min: value, .. } = self {
            all.push(("min", Tell::tell(value)));
        }
        if let Self::Explicit { max: value, .. } = self {
            all.push(("max", Tell::tell(value)));
        }
        if let Self::MeshBounds { padding: value, .. } = self {
            all.push(("padding", Tell::tell(value)));
        }

        Told::Report("DistanceMapDomain", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Explicit { .. } => "explicit",
            Self::MeshBounds { .. } => "mesh_bounds",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["explicit", "mesh_bounds", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "min",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Explicit { min: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "max",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Explicit { max: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "padding",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::MeshBounds { padding: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("DistanceMapDomain", all)
    }
}
report!(crater::distance_map::DistanceMapReport, "DistanceMapReport", source bounds sample_count conservative_triangle_work peak_workspace_bytes parallel worker_count cpu_only);
report!(crater::distance_map::DistanceMapSourceReport, "DistanceMapSourceReport", topology duplicate_same_winding_triangles duplicate_reversed_winding_triangles sign_reliability closed_manifold_sign);
names!(crater::distance_map::DistanceSignReliability, Unsigned "unsigned" ClosedManifoldTopology "closed_manifold_topology" OpenSurface "open_surface" NonManifoldSurface "non_manifold_surface" DegenerateSurface "degenerate_surface" DuplicateSurface "duplicate_surface" OrientationConflict "orientation_conflict" LocalOrientedSheet "local_oriented_sheet");
names!(crater::domains::DomainFaceSide, Reversed "reversed" Forward "forward");
report!(crater::domains::DomainShell, "DomainShell", domain mesh triangle_provenance source_vertices);
report!(crater::domains::DomainTriangleProvenance, "DomainTriangleProvenance", source_triangle source_side winding_reversed);
report!(crater::pointcloud_filters::DownsampledPoint, "DownsampledPoint", position cell source_indices representative_source);
report!(crater::repair::DuplicateFacet, "DuplicateFacet", kept_triangle duplicate_triangle same_winding);
report!(crater::segmentation::EdgeBarrierFlags, "EdgeBarrierFlags", boundary non_manifold orientation_conflict duplicate_involvement degenerate_involvement material_boundary geometric_feature shading_normal_boundary invalid_shading_normal curvature_boundary feature_label_boundary);
report!(crater::EdgeLengthStatistics, "EdgeLengthStatistics", unique_edge_count zero_length_edges minimum maximum mean root_mean_square total);
report!(crater::mesh_ops::ElementReindexMap, "ElementReindexMap", output_to_source source_to_output_offsets source_to_output);
report!(crater::arrangement::EmbeddedIntersectionEdge, "EmbeddedIntersectionEdge", vertices sources);
report!(crater::arrangement::EmbeddedIntersectionPoint, "EmbeddedIntersectionPoint", vertex sources);
impl Tell for crater::arrangement::EmbeddedIntersectionSource {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Contact { .. } => "contact",
            Self::CoplanarOverlapVertex { .. } => "coplanar_overlap_vertex",
            Self::CoplanarOverlapEdge { .. } => "coplanar_overlap_edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Contact { pair: value, .. }
        | Self::CoplanarOverlapVertex { pair: value, .. }
        | Self::CoplanarOverlapEdge { pair: value, .. } = self
        {
            all.push(("pair", Tell::tell(value)));
        }
        if let Self::Contact { kind: value, .. } = self {
            all.push(("contact_kind", Tell::tell(value)));
        }
        if let Self::CoplanarOverlapVertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::CoplanarOverlapEdge { edge: value, .. } = self {
            all.push(("edge", Tell::tell(value)));
        }

        Told::Report("EmbeddedIntersectionSource", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Contact { .. } => "contact",
            Self::CoplanarOverlapVertex { .. } => "coplanar_overlap_vertex",
            Self::CoplanarOverlapEdge { .. } => "coplanar_overlap_edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "contact",
                "coplanar_overlap_vertex",
                "coplanar_overlap_edge",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "pair",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Contact { pair: value, .. }
                            | Self::CoplanarOverlapVertex { pair: value, .. }
                            | Self::CoplanarOverlapEdge { pair: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "contact_kind",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Contact { kind: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::CoplanarOverlapVertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::CoplanarOverlapEdge { edge: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("EmbeddedIntersectionSource", all)
    }
}
report!(crater::pointcloud::EstimatedNormal, "EstimatedNormal", normal eigenvalues rms_plane_distance quality);
report!(crater::EulerCharacteristic, "EulerCharacteristic", vertices edges faces value validity);
report!(crater::EulerInvalidity, "EulerInvalidity", degenerate_triangles non_manifold_edges orientation_conflicts non_manifold_vertices open_boundary_trails);
impl Tell for crater::EulerValidity {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::ClosedManifold { .. } => "closed_manifold",
            Self::ManifoldWithBoundary { .. } => "manifold_with_boundary",
            Self::Invalid { .. } => "invalid",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::ManifoldWithBoundary {
            boundary_loops: value,
            ..
        } = self
        {
            all.push(("boundary_loops", Tell::tell(value)));
        }
        if let Self::Invalid(value) = self {
            all.push(("invalid", Tell::tell(value)));
        }

        Told::Report("EulerValidity", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::ClosedManifold { .. } => "closed_manifold",
            Self::ManifoldWithBoundary { .. } => "manifold_with_boundary",
            Self::Invalid { .. } => "invalid",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "closed_manifold",
                "manifold_with_boundary",
                "invalid",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "boundary_loops",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::ManifoldWithBoundary {
                                boundary_loops: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "invalid",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Invalid(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("EulerValidity", all)
    }
}
report!(crater::geodesic::ExactGeodesicPath, "ExactGeodesicPath", source_vertex target_vertex distance points);
impl Tell for crater::geodesic::ExactPathLocation {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Vertex(value) = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::Edge {
            vertices: value, ..
        } = self
        {
            all.push(("vertices", Tell::tell(value)));
        }
        if let Self::Edge {
            parameter: value, ..
        } = self
        {
            all.push(("parameter", Tell::tell(value)));
        }

        Told::Report("ExactPathLocation", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["vertex", "edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Vertex(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertices",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                vertices: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "parameter",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                parameter: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("ExactPathLocation", all)
    }
}
report!(crater::geodesic::ExactPathPoint, "ExactPathPoint", position location distance_from_source);
report!(crater::ExecutionStats, "ExecutionStats", backend input_triangles output_triangles field_samples prepare_time field_time gpu_kernel_time gpu_transfer_time gpu_readback extraction_time validation_time total_time cache);
report!(crater::domains::FaceDomainLabels, "FaceDomainLabels", reversed forward);
report!(crater::FaceOrientationProvenance, "FaceOrientationProvenance", source_triangle region flipped);
report!(crater::features::FacePatch, "FacePatch", patch source_triangles boundary_feature_edges materials);
report!(crater::segmentation::FaceRegion, "FaceRegion", region seed_label source_triangles source_materials boundary_edges);
report!(crater::features::FeatureEdge, "FeatureEdge", source_vertices class dihedral_angle_radians duplicate_involvement degenerate_involvement orientation_imbalance material_seam normal_seam uv_seam incident_range);
names!(crater::features::FeatureEdgeClass, Boundary "boundary" ManifoldSmooth "manifold_smooth" Crease "crease" ManifoldDegenerate "manifold_degenerate" OrientationConflict "orientation_conflict" NonManifold "non_manifold");
report!(crater::features::FeatureEdgeIncident, "FeatureEdgeIncident", source_triangle local_edge follows_canonical_direction material triangle_is_duplicate triangle_is_degenerate);
report!(crater::features::FeatureJunction, "FeatureJunction", source_vertex feature_edges);
report!(crater::features::FeaturePolyline, "FeaturePolyline", source_vertices feature_edges closed);
report!(crater::features::FeatureVertex, "FeatureVertex", source_vertex position normal tangent tex_coord_0 color_0);
impl Tell for crater::oriented_bounds::FrameProvenance {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::WorldAxes { .. } => "world_axes",
            Self::PrincipalAxes { .. } => "principal_axes",
            Self::HullFacetEdge { .. } => "hull_facet_edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::HullFacetEdge { facet: value, .. } = self {
            all.push(("facet", Tell::tell(value)));
        }
        if let Self::HullFacetEdge {
            edge_source_points: value,
            ..
        } = self
        {
            all.push(("edge_source_points", Tell::tell(value)));
        }

        Told::Report("FrameProvenance", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::WorldAxes { .. } => "world_axes",
            Self::PrincipalAxes { .. } => "principal_axes",
            Self::HullFacetEdge { .. } => "hull_facet_edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["world_axes", "principal_axes", "hull_facet_edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "facet",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::HullFacetEdge { facet: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "edge_source_points",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::HullFacetEdge {
                                edge_source_points: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("FrameProvenance", all)
    }
}
report!(crater::geodesic::GeodesicPath, "GeodesicPath", source_vertex target_vertex distance points);
report!(crater::geodesic::GeodesicPathPoint, "GeodesicPathPoint", position provenance distance_from_source);
report!(crater::geodesic::GeodesicTopology, "GeodesicTopology", source_vertex_count source_triangle_count boundary_edge_count non_manifold_edge_count orientation_conflict_count degenerate_triangle_count unreferenced_vertex_count traversal_component_count traversal_isolated_vertex_count);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_mesh_query::GpuEstimatedNormal, "GpuEstimatedNormal", normal quality);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_mesh_ops::GpuMeshCopyMaps, "GpuMeshCopyMaps", vertex_offsets triangle_offsets output_vertex_sources output_triangle_sources);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_registration::GpuPointToPlaneIcpResult, "GpuPointToPlaneIcpResult", transform termination iterations source_point_count sampled_point_count final_root_mean_square_plane_error);
names!(crater::GpuReadbackPath, FullField "full_field" DirectMappedField "direct_mapped_field" CompactSurface "compact_surface" CompactOverflowFallback "compact_overflow_fallback" RenderMesh "render_mesh" SurfaceMesh "surface_mesh");
report!(crater::GpuReadbackStats, "GpuReadbackStats", path duration active_surface_cells surface_capacity copied_bytes);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_registration::GpuRigidIcpReport, "GpuRigidIcpReport", termination iterations source_point_count sampled_point_count final_correspondence_count final_positive_weight_correspondence_count final_zero_weight_correspondence_count final_rejected_by_distance final_rejected_by_trimming initial_root_mean_square_error final_root_mean_square_error final_median_error final_maximum_error reflection_candidate_observed reflection_indeterminate_observed);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_segmentation::GpuSegmentationPartition, "GpuSegmentationPartition", face_regions seed_label_indices seed_label_values region_count);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_registration::GpuSimilarityIcpReport, "GpuSimilarityIcpReport", termination iterations source_point_count sampled_point_count final_correspondence_count final_positive_weight_correspondence_count final_zero_weight_correspondence_count final_rejected_by_distance final_rejected_by_trimming initial_root_mean_square_error final_root_mean_square_error final_median_error final_maximum_error final_scale scale_clamp_observed reflection_candidate_observed reflection_indeterminate_observed);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_mesh_smoothing::GpuSmoothedPositions, "GpuSmoothedPositions", positions completed_iterations completed_passes converged maximum_step_displacement);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_mesh_query::GpuStatisticalOutliers, "GpuStatisticalOutliers", mean_neighbor_distances global_mean population_standard_deviation threshold effective_neighbors inlier_indices outlier_indices rechecked_samples threshold_rechecks exact_threshold);
#[cfg(feature = "gpu-core")]
report!(crater::gpu_fidelity::GpuSurfaceFidelity, "GpuSurfaceFidelity", sample_count positive_area_sample_count source_surface_area sampled_chamfer_mean_distance sampled_chamfer_root_mean_square_distance sampled_hausdorff_lower_bound covering_hausdorff_upper_bound);
names!(crater::proximity::HausdorffCertification, CoveringRadiusUnderExactArithmetic "covering_radius_under_exact_arithmetic");
impl Tell for crater::repair::HoleFillOutcome {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Filled { .. } => "filled",
            Self::Skipped { .. } => "skipped",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Filled {
            output_triangles: value,
            ..
        } = self
        {
            all.push(("output_triangles", Tell::tell(value)));
        }
        if let Self::Skipped(value) = self {
            all.push(("skipped", Tell::tell(value)));
        }

        Told::Report("HoleFillOutcome", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Filled { .. } => "filled",
            Self::Skipped { .. } => "skipped",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["filled", "skipped", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "output_triangles",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Filled {
                                output_triangles: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "skipped",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Skipped(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("HoleFillOutcome", all)
    }
}
report!(crater::repair::HoleFillRecord, "HoleFillRecord", source_loop boundary_vertices source_vertex_contributions source_boundary_triangles outcome);
names!(crater::repair::HoleSkipReason, TooFewVertices "too_few_vertices" AboveEdgeLimit "above_edge_limit" RepeatedVertex "repeated_vertex" DegeneratePlane "degenerate_plane" NonPlanar "non_planar" SelfIntersectingPolygon "self_intersecting_polygon" OccupiedDiagonal "occupied_diagonal" NoExactEar "no_exact_ear" MixedMaterials "mixed_materials" LocalTopologyCertificateFailed "local_topology_certificate_failed");
report!(crater::registration::IcpCorrespondenceProvenance, "IcpCorrespondenceProvenance", source_index target_triangle target_barycentric target_barycentric_f64 target_position target_position_f64 distance robust_weight status);
names!(crater::registration::IcpCorrespondenceStatus, RejectedByDistance "rejected_by_distance" RejectedByTrimming "rejected_by_trimming" RetainedZeroWeight "retained_zero_weight" RetainedPositiveWeight "retained_positive_weight");
report!(crater::registration::IcpIteration, "IcpIteration", iteration distance_candidates retained_correspondences rejected_by_distance rejected_by_trimming zero_weight_correspondences positive_weight_correspondences root_mean_square_error_before root_mean_square_error_after translation_step rotation_step_radians reflection_candidate reflection_indeterminate);
names!(crater::registration::IcpTermination, ConvergedStep "converged_step" ConvergedError "converged_error" MaximumIterations "maximum_iterations");
report!(crater::pointcloud_reconstruction::ImplicitFidelityReport, "ImplicitFidelityReport", source_root_mean_square_residual source_maximum_absolute_residual output_root_mean_square_residual output_maximum_absolute_residual source_samples_without_radius_support output_vertices_without_radius_support);
impl Tell for crater::convex::InputPointDisposition {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::HullVertex { .. } => "hull_vertex",
            Self::NotHullVertex { .. } => "not_hull_vertex",
            Self::DuplicateOf { .. } => "duplicate_of",
            Self::IgnoredNonFinite { .. } => "ignored_non_finite",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::HullVertex(value) = self {
            all.push(("hull_vertex", Tell::tell(value)));
        }
        if let Self::DuplicateOf(value) = self {
            all.push(("duplicate_of", Tell::tell(value)));
        }

        Told::Report("InputPointDisposition", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::HullVertex { .. } => "hull_vertex",
            Self::NotHullVertex { .. } => "not_hull_vertex",
            Self::DuplicateOf { .. } => "duplicate_of",
            Self::IgnoredNonFinite { .. } => "ignored_non_finite",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "hull_vertex",
                "not_hull_vertex",
                "duplicate_of",
                "ignored_non_finite",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "hull_vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::HullVertex(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "duplicate_of",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::DuplicateOf(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("InputPointDisposition", all)
    }
}
report!(crater::intersection::IntersectionDiagnostics, "IntersectionDiagnostics", broad_phase_work candidate_pairs narrow_phase_tests triangle_contacts transverse_segments coplanar_boundary_segments isolated_point_contacts coplanar_overlap_polygons coplanar_overlap_vertices maximum_join_distance);
impl Tell for crater::intersection::IntersectionFeature {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            Self::Triangle { .. } => "triangle",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Vertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::Edge {
            vertices: value, ..
        } = self
        {
            all.push(("vertices", Tell::tell(value)));
        }
        if let Self::Triangle {
            triangle: value, ..
        } = self
        {
            all.push(("triangle", Tell::tell(value)));
        }

        Told::Report("IntersectionFeature", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            Self::Triangle { .. } => "triangle",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["vertex", "edge", "triangle", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Vertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertices",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                vertices: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Triangle {
                                triangle: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("IntersectionFeature", all)
    }
}
report!(crater::intersection::IntersectionJunction, "IntersectionJunction", point incident_segments);
report!(crater::intersection::IntersectionPath, "IntersectionPath", points segments closed);
report!(crater::intersection::IntersectionPoint, "IntersectionPoint", position feature_a feature_b occurrences);
report!(crater::intersection::IntersectionPointContact, "IntersectionPointContact", point pair kind);
report!(crater::intersection::IntersectionPointOccurrence, "IntersectionPointOccurrence", pair feature_a feature_b position position_a position_b barycentric_a barycentric_b);
report!(crater::intersection::IntersectionSegment, "IntersectionSegment", points kind source_pairs);
names!(crater::intersection::IntersectionSegmentKind, Transverse "transverse" CoplanarBoundary "coplanar_boundary");
names!(crater::IsobandBoundary, Lower "lower" Upper "upper");
report!(crater::IsobandDiagnostics, "IsobandDiagnostics", active_triangle_band_visits repeated_scan_triangle_visits collapsed_triangles);
impl Tell for crater::IsobandVertexSource {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Vertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::Edge {
            vertices: value, ..
        } = self
        {
            all.push(("vertices", Tell::tell(value)));
        }
        if let Self::Edge {
            boundary: value, ..
        } = self
        {
            all.push(("boundary", Tell::tell(value)));
        }

        Told::Report("IsobandVertexSource", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["vertex", "edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Vertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertices",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                vertices: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "boundary",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                boundary: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("IsobandVertexSource", all)
    }
}
report!(crater::IsotropicRemeshReport, "IsotropicRemeshReport", topology_before topology_after iterations vertex_provenance triangle_provenance source_triangle_outputs constraints initial_boundary_edges initial_feature_edges initial_material_boundary_edges initial_non_manifold_edges initial_non_manifold_vertices initial_orientation_conflicts);
report!(crater::level_set::LevelSetExtractionCounts, "LevelSetExtractionCounts", visited_cells intersected_cells polygonized_tetrahedra output_vertices output_triangles);
report!(crater::level_set::LevelSetMesh, "LevelSetMesh", mesh topology metrics);
report!(crater::level_set::LevelSetMetrics, "LevelSetMetrics", source_sampling reused_prepared_samples sampling_time_this_call extraction_time topology_time counts);
report!(crater::level_set::LevelSetSamplingMetrics, "LevelSetSamplingMetrics", path sample_count callback_invocations callback_batches minimum_value maximum_value elapsed);
names!(crater::level_set::LevelSetSamplingPath, DenseSamples "dense_samples" ScalarCallback "scalar_callback" BatchedCallback "batched_callback");
report!(crater::mesh_io::MaterialMapping, "MaterialMapping", id name);
report!(crater::MeshCleanupReport, "MeshCleanupReport", topology_before topology_after source_vertex_to_output output_vertex_sources source_triangle_to_output output_triangle_sources vertex_merges vertex_removals triangle_removals);
report!(crater::mesh_ops::MeshConcatenationMaps, "MeshConcatenationMaps", vertex_offsets triangle_offsets output_vertex_sources output_triangle_sources);
report!(crater::geometry64::MeshConditioningReport64, "MeshConditioningReport64", vertex_count triangle_count exact_vertex_count lossy_vertex_count newly_aliased_vertex_count newly_degenerate_triangle_count winding_flip_count source_extent maximum_absolute_error maximum_relative_error);
report!(crater::curvature::MeshCurvature, "MeshCurvature", vertices summary);
report!(crater::deformation::MeshDeformationReport, "MeshDeformationReport", topology_before topology_after weighting handle_count requested_free_vertices solved_free_vertices unchanged_unanchored_vertices requested_maximum_iterations completed_iterations converged initial_residual_norm final_residual_norm moved_vertices maximum_displacement maximum_handle_error provenance);
report!(crater::domains::MeshDomainDiagnostics, "MeshDomainDiagnostics", unique_indexed_edges boundary_edges non_manifold_edges orientation_conflicts exact_face_stacks stacked_triangles_ignored degenerate_edge_uses ambiguous_radial_edges manifold_edge_fragments open_fragments connected_bundles nesting_candidate_pairs nesting_merges ignored_triangles);
report!(crater::mesh_ops::MeshElementSource, "MeshElementSource", input element);
report!(crater::mesh_io::MeshExportReport, "MeshExportReport", format output_bytes vertex_count triangle_count preserved_channels dropped_channels);
report!(crater::features::MeshFeatureSummary, "MeshFeatureSummary", boundary_edges manifold_smooth_edges crease_edges manifold_degenerate_edges orientation_conflict_edges non_manifold_edges duplicate_involved_edges degenerate_involved_edges material_seams normal_seams uv_seams duplicate_triangles degenerate_triangles unreferenced_vertices);
report!(crater::features::MeshFeatures, "MeshFeatures", edges incidents featured_vertices unreferenced_vertices polylines junctions face_patches triangle_patch summary);
names!(crater::mesh_io::MeshFileFormat, Obj "obj" PlyAscii "ply_ascii" PlyBinaryLittleEndian "ply_binary_little_endian" PlyBinaryBigEndian "ply_binary_big_endian" StlAscii "stl_ascii" StlBinary "stl_binary" CraterBinary "crater_binary");
report!(crater::geometry64::MeshFrame64, "MeshFrame64",);
report!(crater::mesh_io::MeshImportReport, "MeshImportReport", format input_bytes source_positions source_faces output_vertices output_triangles preserved_channels topology source_corner_to_output_vertex output_vertex_sources output_triangle_sources materials unassigned_material_id warnings);
report!(crater::intersection::MeshIntersection, "MeshIntersection", points segments paths junctions point_contacts coplanar_overlaps diagnostics);
impl Tell for crater::mesh_io::MeshIoWarning {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::IncompleteNormalsDropped { .. } => "incomplete_normals_dropped",
            Self::IncompleteTexCoordsDropped { .. } => "incomplete_tex_coords_dropped",
            Self::IncompleteColorsDropped { .. } => "incomplete_colors_dropped",
            Self::ObjTextureCoordinateThirdComponentDropped { .. } => {
                "obj_texture_coordinate_third_component_dropped"
            }
            Self::StlFacetNormalsDroppedByWeld { .. } => "stl_facet_normals_dropped_by_weld",
            Self::ObjStatementIgnored { .. } => "obj_statement_ignored",
            Self::PlyElementIgnored { .. } => "ply_element_ignored",
            Self::PlyPropertyIgnored { .. } => "ply_property_ignored",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::ObjStatementIgnored(value) = self {
            all.push(("obj_statement_ignored", Tell::tell(value)));
        }
        if let Self::PlyElementIgnored(value) = self {
            all.push(("ply_element_ignored", Tell::tell(value)));
        }
        if let Self::PlyPropertyIgnored { element: value, .. } = self {
            all.push(("element", Tell::tell(value)));
        }
        if let Self::PlyPropertyIgnored {
            property: value, ..
        } = self
        {
            all.push(("property", Tell::tell(value)));
        }

        Told::Report("MeshIoWarning", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::IncompleteNormalsDropped { .. } => "incomplete_normals_dropped",
            Self::IncompleteTexCoordsDropped { .. } => "incomplete_tex_coords_dropped",
            Self::IncompleteColorsDropped { .. } => "incomplete_colors_dropped",
            Self::ObjTextureCoordinateThirdComponentDropped { .. } => {
                "obj_texture_coordinate_third_component_dropped"
            }
            Self::StlFacetNormalsDroppedByWeld { .. } => "stl_facet_normals_dropped_by_weld",
            Self::ObjStatementIgnored { .. } => "obj_statement_ignored",
            Self::PlyElementIgnored { .. } => "ply_element_ignored",
            Self::PlyPropertyIgnored { .. } => "ply_property_ignored",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "incomplete_normals_dropped",
                "incomplete_tex_coords_dropped",
                "incomplete_colors_dropped",
                "obj_texture_coordinate_third_component_dropped",
                "stl_facet_normals_dropped_by_weld",
                "obj_statement_ignored",
                "ply_element_ignored",
                "ply_property_ignored",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "obj_statement_ignored",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::ObjStatementIgnored(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "ply_element_ignored",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::PlyElementIgnored(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "element",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::PlyPropertyIgnored { element: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "property",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::PlyPropertyIgnored {
                                property: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("MeshIoWarning", all)
    }
}
report!(crater::MeshMeasurements, "MeshMeasurements", points edges surface_area volume topology);
report!(crater::offset::MeshOffsetReport, "MeshOffsetReport", operation topology_before topology_after input vertex_provenance triangle_provenance embedding moved_vertices fixed_ambiguous_vertices indexed_topology_preserved);
report!(crater::curvature::MeshPrincipalCurvatureDirections, "MeshPrincipalCurvatureDirections", curvature vertices summary);
report!(crater::proximity::MeshProximity, "MeshProximity", distance squared_distance witness_a witness_b relation node_pair_tests triangle_pair_tests broad_phase);
report!(crater::mesh_ops::MeshReindexMaps, "MeshReindexMaps", vertices triangles);
report!(crater::repair::MeshRepairDiagnostics, "MeshRepairDiagnostics", topology geometry exact_degenerate_triangles boundary_loops open_boundary_trails disconnected_vertex_fans duplicate_facets self_intersections);
report!(crater::repair::MeshRepairReport, "MeshRepairReport", before after boundary_stitch_status boundary_stitches hole_fills removed_duplicate_facets vertex_provenance triangle_provenance source_vertex_outputs source_triangle_outputs self_intersection_plan certification);
report!(crater::segmentation::MeshSegmentation, "MeshSegmentation", faces edges incidents regions boundaries junctions diagnostics);
report!(crater::MeshSimplifyReport, "MeshSimplifyReport", topology_before topology_after requested_triangle_count achieved_triangle_count stop_reason candidate_attempts accepted_collapses accepted_boundary_collapses accepted_non_manifold_collapses accepted_orientation_conflict_collapses constraints rejections maximum_accepted_quadric_error accumulated_quadric_error maximum_source_vertex_displacement rms_source_vertex_displacement surface_area_before surface_area_after signed_volume_before signed_volume_after source_vertex_to_output vertex_provenance source_triangle_to_output output_triangle_sources triangle_removals);
report!(crater::MeshSmoothingReport, "MeshSmoothingReport", topology_before topology_after vertex_classes requested_iterations completed_iterations completed_passes converged moved_vertices fixed_vertices total_displacement mean_displacement root_mean_square_displacement maximum_displacement maximum_step_displacement);
report!(crater::MeshSubdivisionReport, "MeshSubdivisionReport", topology_before topology_after vertex_provenance edge_provenance triangle_provenance source_triangle_children preserved_irregular_source_vertices);
report!(crater::minkowski::MinkowskiSourcePair, "MinkowskiSourcePair", left_point right_point);
report!(crater::minkowski::MinkowskiVertexProvenance, "MinkowskiVertexProvenance", output_vertex source_pairs);
report!(crater::MultiContourDiagnostics, "MultiContourDiagnostics", requested_levels unique_levels active_triangle_visits repeated_scan_triangle_visits reused_level_results);
report!(crater::MultiContourResult, "MultiContourResult", levels diagnostics);
report!(crater::nary_intersection::NaryCoplanarOverlap, "NaryCoplanarOverlap", pair points);
report!(crater::nary_intersection::NaryIntersectionDiagnostics, "NaryIntersectionDiagnostics", inputs source_vertices source_triangles arranged_vertices arranged_triangles graph_points graph_segments graph_paths graph_junctions point_contacts coplanar_overlap_polygons maximum_equivalent_position_distance);
report!(crater::nary_intersection::NaryIntersectionPoint, "NaryIntersectionPoint", position sources);
report!(crater::nary_intersection::NaryIntersectionPointContact, "NaryIntersectionPointContact", point pair kind);
report!(crater::nary_intersection::NaryIntersectionSegment, "NaryIntersectionSegment", points kind sources);
impl Tell for crater::nary_intersection::NaryIntersectionSource {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Contact { .. } => "contact",
            Self::CoplanarOverlapVertex { .. } => "coplanar_overlap_vertex",
            Self::CoplanarOverlapEdge { .. } => "coplanar_overlap_edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Contact { pair: value, .. }
        | Self::CoplanarOverlapVertex { pair: value, .. }
        | Self::CoplanarOverlapEdge { pair: value, .. } = self
        {
            all.push(("pair", Tell::tell(value)));
        }
        if let Self::Contact { kind: value, .. } = self {
            all.push(("contact_kind", Tell::tell(value)));
        }
        if let Self::CoplanarOverlapVertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::CoplanarOverlapEdge { edge: value, .. } = self {
            all.push(("edge", Tell::tell(value)));
        }

        Told::Report("NaryIntersectionSource", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Contact { .. } => "contact",
            Self::CoplanarOverlapVertex { .. } => "coplanar_overlap_vertex",
            Self::CoplanarOverlapEdge { .. } => "coplanar_overlap_edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "contact",
                "coplanar_overlap_vertex",
                "coplanar_overlap_edge",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "pair",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Contact { pair: value, .. }
                            | Self::CoplanarOverlapVertex { pair: value, .. }
                            | Self::CoplanarOverlapEdge { pair: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "contact_kind",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Contact { kind: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::CoplanarOverlapVertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::CoplanarOverlapEdge { edge: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("NaryIntersectionSource", all)
    }
}
report!(crater::nary_intersection::NaryMeshIntersection, "NaryMeshIntersection", points segments paths junctions point_contacts coplanar_overlaps diagnostics);
report!(crater::nary_intersection::NaryTriangle, "NaryTriangle", input triangle);
report!(crater::nary_intersection::NaryTrianglePair, "NaryTrianglePair", a b);
report!(crater::pointcloud::NormalEstimationReport, "NormalEstimationReport", samples requested_neighbors effective_neighbors valid_count insufficient_count coincident_count collinear_count ambiguous_count);
names!(crater::pointcloud::NormalQuality, Valid "valid" InsufficientNeighbors "insufficient_neighbors" CoincidentNeighborhood "coincident_neighborhood" CollinearNeighborhood "collinear_neighborhood" AmbiguousNeighborhood "ambiguous_neighborhood");
report!(crater::registration::ObbAlignmentCandidate, "ObbAlignmentCandidate", candidate_index transform uniform_scale symmetric_trimmed_root_mean_square_distance);
report!(crater::registration::ObbCoarseAlignmentResult, "ObbCoarseAlignmentResult", transform uniform_scale selected_candidate candidates);
report!(crater::offset::OffsetEmbeddingDiagnostics, "OffsetEmbeddingDiagnostics", status candidate_pair_tests ignored_index_adjacent_pairs potential_pairs index_adjacent_pair_tests intersections degenerate_triangles);
names!(crater::offset::OffsetEmbeddingStatus, Unchecked "unchecked" NonAdjacentAabbsDisjoint "non_adjacent_aabbs_disjoint" PotentialNonAdjacentIntersections "potential_non_adjacent_intersections" ExactlyEmbedded "exactly_embedded" NotEmbedded "not_embedded");
report!(crater::offset::OffsetInputDiagnostics, "OffsetInputDiagnostics", topology f64_degenerate_triangles exact_coordinate_duplicate_facets disconnected_vertex_fans ambiguous_normal_vertices boundary_vertices boundary_junction_vertices referenced_components closed_referenced_components);
names!(crater::offset::OffsetIntersectionKind, Crossing "crossing" DegenerateContact "degenerate_contact" SharedCornerOverlap "shared_corner_overlap" SharedEdgeFold "shared_edge_fold" CoincidentFacets "coincident_facets");
impl Tell for crater::offset::OffsetOperation {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Surface { .. } => "surface",
            Self::ThickenOpenSheets { .. } => "thicken_open_sheets",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Surface {
            distance: value, ..
        } = self
        {
            all.push(("distance", Tell::tell(value)));
        }
        if let Self::ThickenOpenSheets {
            thickness: value, ..
        } = self
        {
            all.push(("thickness", Tell::tell(value)));
        }
        if let Self::ThickenOpenSheets {
            placement: value, ..
        } = self
        {
            all.push(("placement", Tell::tell(value)));
        }

        Told::Report("OffsetOperation", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Surface { .. } => "surface",
            Self::ThickenOpenSheets { .. } => "thicken_open_sheets",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["surface", "thicken_open_sheets", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "distance",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Surface {
                                distance: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "thickness",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::ThickenOpenSheets {
                                thickness: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "placement",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::ThickenOpenSheets {
                                placement: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("OffsetOperation", all)
    }
}
report!(crater::offset::OffsetTriangleIntersection, "OffsetTriangleIntersection", triangle_a triangle_b kind);
report!(crater::offset::OffsetTriangleProvenance, "OffsetTriangleProvenance", output_triangle source_triangle role);
impl Tell for crater::offset::OffsetTriangleRole {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Surface { .. } => "surface",
            Self::PositiveLayer { .. } => "positive_layer",
            Self::NegativeLayer { .. } => "negative_layer",
            Self::BoundaryWallFirst { .. } => "boundary_wall_first",
            Self::BoundaryWallSecond { .. } => "boundary_wall_second",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::BoundaryWallFirst {
            source_edge: value, ..
        }
        | Self::BoundaryWallSecond {
            source_edge: value, ..
        } = self
        {
            all.push(("source_edge", Tell::tell(value)));
        }

        Told::Report("OffsetTriangleRole", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Surface { .. } => "surface",
            Self::PositiveLayer { .. } => "positive_layer",
            Self::NegativeLayer { .. } => "negative_layer",
            Self::BoundaryWallFirst { .. } => "boundary_wall_first",
            Self::BoundaryWallSecond { .. } => "boundary_wall_second",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "surface",
                "positive_layer",
                "negative_layer",
                "boundary_wall_first",
                "boundary_wall_second",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "source_edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::BoundaryWallFirst {
                                source_edge: value, ..
                            }
                            | Self::BoundaryWallSecond {
                                source_edge: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("OffsetTriangleRole", all)
    }
}
report!(crater::offset::OffsetVertexProvenance, "OffsetVertexProvenance", output_vertex source_vertex role);
names!(crater::offset::OffsetVertexRole, Surface "surface" PositiveLayer "positive_layer" NegativeLayer "negative_layer" PositiveWallRail "positive_wall_rail" NegativeWallRail "negative_wall_rail");
report!(crater::OnContourEdge, "OnContourEdge", vertices points source_triangles coplanar_triangles kind);
report!(crater::OrientationConflict, "OrientationConflict", edge incident_triangles);
report!(crater::OrientationEdge, "OrientationEdge", vertices incident_triangles);
report!(crater::OrientationRegionReport, "OrientationRegionReport", region first_source_triangle triangle_count flipped_triangle_count boundary_edge_count blocked_non_manifold_edge_count blocked_degenerate_edge_count degenerate_triangle_count constraint_conflict_count signed_volume_before signed_volume_consistent signed_volume_after positive_orientation);
report!(crater::OrientationReport, "OrientationReport", triangle_count region_count flipped_triangles provenance regions boundary_edges blocked_non_manifold_edges blocked_degenerate_edges orientation_conflicts degenerate_triangles);
report!(crater::oriented_bounds::OrientedBox, "OrientedBox", center axes half_extents dimension provenance support_witnesses planar_bounds volume surface_area footprint_area length);
report!(crater::outer_shell::OuterShellCertification, "OuterShellCertification", arrangement_complete fill_cycle_certified regularized_boundary_certified unbounded_cell_certified materialization_certified closed_oriented_two_manifold globally_self_intersection_free);
report!(crater::outer_shell::OuterShellReport, "OuterShellReport", arranged_topology output_topology arranged_boundary_edges selected_atomic_facets discarded_atomic_facets classification_queries vertex_provenance triangle_provenance source_triangle_outputs certification);
report!(crater::oriented_bounds::PlanarBounds, "PlanarBounds", center axes half_extents support_witnesses area);
impl Tell for crater::triangulation::PlanarEdgeProvenance {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Interior { .. } => "interior",
            Self::RingEdge { .. } => "ring_edge",
            Self::Constraint { .. } => "constraint",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::RingEdge { ring: value, .. } = self {
            all.push(("ring", Tell::tell(value)));
        }
        if let Self::RingEdge {
            input_edge: value, ..
        } = self
        {
            all.push(("input_edge", Tell::tell(value)));
        }
        if let Self::Constraint {
            input_constraint: value,
            ..
        } = self
        {
            all.push(("input_constraint", Tell::tell(value)));
        }

        Told::Report("PlanarEdgeProvenance", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Interior { .. } => "interior",
            Self::RingEdge { .. } => "ring_edge",
            Self::Constraint { .. } => "constraint",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["interior", "ring_edge", "constraint", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "ring",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RingEdge { ring: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "input_edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RingEdge {
                                input_edge: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "input_constraint",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Constraint {
                                input_constraint: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("PlanarEdgeProvenance", all)
    }
}
report!(crater::triangulation::PlanarQualityCertificate, "PlanarQualityCertificate", requested_min_angle_degrees requested_max_triangle_area actual_min_angle_degrees actual_max_triangle_area below_min_angle_triangles above_max_area_triangles encroached_constraint_subsegments original_constraint_segments preserved_constraint_segments boundary_segments segment_steiner_vertices interior_steiner_vertices refinement_complete target_met exact_predicate_constrained_delaunay);
impl Tell for crater::triangulation::PlanarRingId {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Outer { .. } => "outer",
            Self::Hole { .. } => "hole",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Hole(value) = self {
            all.push(("hole", Tell::tell(value)));
        }

        Told::Report("PlanarRingId", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Outer { .. } => "outer",
            Self::Hole { .. } => "hole",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["outer", "hole", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "hole",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Hole(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("PlanarRingId", all)
    }
}
impl Tell for crater::triangulation::PlanarSegmentProvenance {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::RingEdge { .. } => "ring_edge",
            Self::Constraint { .. } => "constraint",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::RingEdge { ring: value, .. } = self {
            all.push(("ring", Tell::tell(value)));
        }
        if let Self::RingEdge { edge: value, .. } = self {
            all.push(("edge", Tell::tell(value)));
        }
        if let Self::Constraint(value) = self {
            all.push(("constraint", Tell::tell(value)));
        }

        Told::Report("PlanarSegmentProvenance", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::RingEdge { .. } => "ring_edge",
            Self::Constraint { .. } => "constraint",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["ring_edge", "constraint", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "ring",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RingEdge { ring: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RingEdge { edge: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "constraint",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Constraint(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("PlanarSegmentProvenance", all)
    }
}
report!(crater::triangulation::PlanarTopologyDiagnostics, "PlanarTopologyDiagnostics", vertex_count triangle_count boundary_edges interior_edges non_manifold_edges orientation_conflicts degenerate_triangles connected_components unreferenced_vertices euler_characteristic required_constraint_edges preserved_constraint_edges domain_area triangulated_area absolute_area_error);
report!(crater::triangulation::PlanarTriangleProvenance, "PlanarTriangleProvenance", output_triangle input_vertices edges);
report!(crater::triangulation::PlanarTriangulation, "PlanarTriangulation", vertices triangles vertex_provenance triangle_provenance winding diagnostics);
report!(crater::triangulation::PlanarVertexProvenance, "PlanarVertexProvenance", output_vertex input_vertex);
report!(crater::triangulation::PlanarWindingReport, "PlanarWindingReport", outer_reversed holes_reversed normalized_outer normalized_holes);
report!(crater::PlaneSplit, "PlaneSplit", negative positive contour capped);
report!(crater::registration::PointCloudDistanceProvenance, "PointCloudDistanceProvenance", source_index target_index distance status);
names!(crater::registration::PointCloudDistanceStatus, Retained "retained" RejectedByDistance "rejected_by_distance" RejectedByTrimming "rejected_by_trimming");
report!(crater::pointcloud_reconstruction::PointCloudReconstructionProvenance, "PointCloudReconstructionProvenance", prepared_samples source_to_prepared vertices triangles);
report!(crater::pointcloud_reconstruction::PointCloudReconstructionReport, "PointCloudReconstructionReport", input_sample_count prepared_sample_count duplicate_sample_count duplicate_group_count grid_samples grid_cells grid_bounds grid_step used_degenerate_scale neighbor_visits field_minimum field_maximum fidelity opposed_normal_relations extraction);
report!(crater::pointcloud::PointCloudStatistics, "PointCloudStatistics", point_count unique_position_count duplicate_sample_count duplicate_group_count bounds acceleration_bytes);
report!(crater::PointStatistics, "PointStatistics", bounds centroid covariance);
report!(crater::registration::PointToPlaneCorrespondence, "PointToPlaneCorrespondence", surface target_normal signed_plane_distance);
report!(crater::registration::PointToPlaneIcpResult, "PointToPlaneIcpResult", transform termination iterations source_point_count sampled_point_count final_root_mean_square_plane_error final_correspondences);
report!(crater::geometry64::PolygonTriangleProvenance, "PolygonTriangleProvenance", source_face triangle_in_source_face source_corners source_vertices);
report!(crater::geometry64::PolygonTriangulation3dReport, "PolygonTriangulation3dReport", source_faces source_triangles source_ngons emitted_triangles projected_non_planar_faces maximum_planarity_deviation polygon_pair_tests_preflight);
names!(crater::PositiveOrientationStatus, NotRequested "not_requested" AlreadyPositive "already_positive" Flipped "flipped" SkippedOpen "skipped_open" SkippedNonManifold "skipped_non_manifold" SkippedNonOrientable "skipped_non_orientable" SkippedDegenerate "skipped_degenerate" SkippedZeroVolume "skipped_zero_volume");
report!(crater::offset::PotentialOffsetIntersection, "PotentialOffsetIntersection", triangle_a triangle_b);
report!(crater::pointcloud_reconstruction::PreparedSampleProvenance, "PreparedSampleProvenance", prepared_index representative_source source_indices);
names!(crater::curvature::PrincipalCurvatureDirectionStatus, Unclassified "unclassified" Valid "valid" Unreferenced "unreferenced" Boundary "boundary" NonManifold "non_manifold" DegenerateIncidentTriangle "degenerate_incident_triangle" OrientationConflict "orientation_conflict" UnusableNormal "unusable_normal" UndefinedPrincipalCurvature "undefined_principal_curvature" Umbilic "umbilic" InsufficientNeighborhood "insufficient_neighborhood" IllConditionedFit "ill_conditioned_fit");
report!(crater::curvature::PrincipalCurvatureDirectionSummary, "PrincipalCurvatureDirectionSummary", vertex_count valid_vertices umbilic_vertices boundary_vertices non_manifold_vertices invalid_vertices maximum_neighborhood_vertices);
names!(crater::proximity::ProximityBroadPhase, Bvh "bvh" CompletePairs "complete_pairs");
report!(crater::pointcloud_filters::RadiusOutlierClassification, "RadiusOutlierClassification", neighbor_counts inlier_indices outlier_indices radius_bits minimum_neighbors);
report!(crater::RayHit, "RayHit", triangle position barycentric geometric_normal distance front_face);
report!(crater::pointcloud_reconstruction::ReconstructionSourceWeight, "ReconstructionSourceWeight", source_index weight);
report!(crater::pointcloud_reconstruction::ReconstructionTriangleProvenance, "ReconstructionTriangleProvenance", output_triangle source_indices);
report!(crater::pointcloud_reconstruction::ReconstructionVertexProvenance, "ReconstructionVertexProvenance", output_vertex source_weights);
impl Tell for crater::triangulation::RefinedPlanarEdgeProvenance {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Interior { .. } => "interior",
            Self::SourceSegment { .. } => "source_segment",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::SourceSegment(value) = self {
            all.push(("source_segment", Tell::tell(value)));
        }

        Told::Report("RefinedPlanarEdgeProvenance", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Interior { .. } => "interior",
            Self::SourceSegment { .. } => "source_segment",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["interior", "source_segment", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "source_segment",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceSegment(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("RefinedPlanarEdgeProvenance", all)
    }
}
report!(crater::triangulation::RefinedPlanarTriangleProvenance, "RefinedPlanarTriangleProvenance", output_triangle edges);
report!(crater::triangulation::RefinedPlanarTriangulation, "RefinedPlanarTriangulation", vertices triangles vertex_provenance triangle_provenance winding diagnostics quality);
impl Tell for crater::triangulation::RefinedPlanarVertexOrigin {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Input { .. } => "input",
            Self::SegmentSteiner { .. } => "segment_steiner",
            Self::InteriorSteiner { .. } => "interior_steiner",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Input {
            input_vertex: value,
            ..
        } = self
        {
            all.push(("input_vertex", Tell::tell(value)));
        }
        if let Self::SegmentSteiner { segment: value, .. } = self {
            all.push(("segment", Tell::tell(value)));
        }
        if let Self::SegmentSteiner { ordinal: value, .. }
        | Self::InteriorSteiner { ordinal: value, .. } = self
        {
            all.push(("ordinal", Tell::tell(value)));
        }

        Told::Report("RefinedPlanarVertexOrigin", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Input { .. } => "input",
            Self::SegmentSteiner { .. } => "segment_steiner",
            Self::InteriorSteiner { .. } => "interior_steiner",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["input", "segment_steiner", "interior_steiner", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "input_vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Input {
                                input_vertex: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "segment",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SegmentSteiner { segment: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "ordinal",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SegmentSteiner { ordinal: value, .. }
                            | Self::InteriorSteiner { ordinal: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("RefinedPlanarVertexOrigin", all)
    }
}
report!(crater::triangulation::RefinedPlanarVertexProvenance, "RefinedPlanarVertexProvenance", output_vertex origin);
report!(crater::segmentation::RegionBoundary, "RegionBoundary", segmentation_edge source_vertices source_triangles adjacent_regions partition_boundary);
report!(crater::RemeshConstraintSummary, "RemeshConstraintSummary", protected_source_vertices initial_region_boundary_edges peak_workspace_bytes);
report!(crater::RemeshIterationReport, "RemeshIterationReport", iteration split_edges collapsed_edges flipped_edges relaxed_vertices minimum_edge_length_before maximum_edge_length_before minimum_edge_length_after maximum_edge_length_after rejections);
report!(crater::RemeshRejectionCounts, "RemeshRejectionCounts", protected_vertex protected_region protected_boundary protected_feature protected_material protected_non_manifold protected_orientation invalid_link geometric_inversion flip_surface_deviation existing_flip_diagonal no_quality_improvement independent_set_conflict split_hysteresis topology_contract);
report!(crater::RemeshTriangleProvenance, "RemeshTriangleProvenance", output_triangle source_triangles);
report!(crater::RemeshVertexContribution, "RemeshVertexContribution", source_vertex weight);
report!(crater::RemeshVertexProvenance, "RemeshVertexProvenance", output_vertex contributions);
report!(crater::repair::RepairCertification, "RepairCertification", local_topology_checked globally_self_intersection_free closed_oriented_two_manifold);
report!(crater::repair::RepairGeometryDiagnostics, "RepairGeometryDiagnostics", surface_area minimum_triangle_area maximum_triangle_area bounds_min bounds_max);
names!(crater::repair::RepairTriangleIdSpace, OriginalSource "original_source" Output "output");
impl Tell for crater::repair::RepairTriangleOrigin {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Source { .. } => "source",
            Self::HoleFill { .. } => "hole_fill",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Source {
            source_triangle: value,
            ..
        } = self
        {
            all.push(("source_triangle", Tell::tell(value)));
        }
        if let Self::HoleFill {
            source_loop: value, ..
        } = self
        {
            all.push(("source_loop", Tell::tell(value)));
        }
        if let Self::HoleFill {
            source_boundary_triangles: value,
            ..
        } = self
        {
            all.push(("source_boundary_triangles", Tell::tell(value)));
        }

        Told::Report("RepairTriangleOrigin", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Source { .. } => "source",
            Self::HoleFill { .. } => "hole_fill",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["source", "hole_fill", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "source_triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Source {
                                source_triangle: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "source_loop",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::HoleFill {
                                source_loop: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "source_boundary_triangles",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::HoleFill {
                                source_boundary_triangles: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("RepairTriangleOrigin", all)
    }
}
report!(crater::repair::RepairTriangleProvenance, "RepairTriangleProvenance", output_triangle origin);
report!(crater::repair::RepairVertexContribution, "RepairVertexContribution", source_vertex weight);
report!(crater::repair::RepairVertexProvenance, "RepairVertexProvenance", output_vertex contributions);
report!(crater::registration::RigidFit, "RigidFit", transform root_mean_square_error maximum_error correspondence_count reflection_candidate reflection_indeterminate);
report!(crater::registration::RigidIcpReport, "RigidIcpReport", termination iterations source_point_count sampled_point_count final_correspondence_count final_positive_weight_correspondence_count final_zero_weight_correspondence_count final_rejected_by_distance final_rejected_by_trimming initial_root_mean_square_error final_root_mean_square_error final_median_error final_maximum_error reflection_candidate_observed reflection_indeterminate_observed final_correspondences);
report!(crater::ScalarContourLevel, "ScalarContourLevel", level contour);
report!(crater::ScalarIsoband, "ScalarIsoband", lower upper mesh vertex_provenance triangle_provenance);
report!(crater::ScalarIsobandsResult, "ScalarIsobandsResult", boundaries contours bands diagnostics);
report!(crater::segmentation::SegmentationDiagnostics, "SegmentationDiagnostics", boundary_edges non_manifold_edges orientation_conflict_edges duplicate_triangles degenerate_triangles unreferenced_vertices topology_face_components geometric_feature_edges shading_normal_boundaries invalid_shading_normal_edges curvature_boundaries material_boundaries feature_label_boundaries region_count assigned_triangles unassigned_triangles seeds);
report!(crater::segmentation::SegmentationEdge, "SegmentationEdge", source_vertices incident_range barrier dihedral_angle_radians shading_normal_angle_radians curvature_difference topology_traversable traversable);
report!(crater::segmentation::SegmentationEdgeIncident, "SegmentationEdgeIncident", source_triangle local_edge follows_canonical_direction);
report!(crater::segmentation::SegmentationJunction, "SegmentationJunction", source_vertex boundary_edges adjacent_regions);
report!(crater::segmentation::SegmentedFace, "SegmentedFace", source_triangle source_vertices source_material region seed_label);
names!(crater::repair::SelfContactKind, ProperCrossing "proper_crossing" CoplanarAreaOverlap "coplanar_area_overlap" BoundaryOnlyContact "boundary_only_contact");
report!(crater::repair::SelfIntersectionContact, "SelfIntersectionContact", triangle_a triangle_b kind shared_vertices);
names!(crater::repair::SelfIntersectionDiagnosisStatus, Disabled "disabled" IncompleteDegenerateFacets "incomplete_degenerate_facets" Complete "complete");
report!(crater::repair::SelfIntersectionDiagnostics, "SelfIntersectionDiagnostics", status broad_phase_candidates exact_narrow_phase_tests shared_topology_contacts_ignored contacts);
impl Tell for crater::repair::SelfIntersectionPlanAction {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::RemoveDuplicateFacet { .. } => "remove_duplicate_facet",
            Self::RequiresSurfaceArrangement { .. } => "requires_surface_arrangement",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::RemoveDuplicateFacet {
            duplicate_triangle: value,
            ..
        } = self
        {
            all.push(("duplicate_triangle", Tell::tell(value)));
        }

        Told::Report("SelfIntersectionPlanAction", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::RemoveDuplicateFacet { .. } => "remove_duplicate_facet",
            Self::RequiresSurfaceArrangement { .. } => "requires_surface_arrangement",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "remove_duplicate_facet",
                "requires_surface_arrangement",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "duplicate_triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RemoveDuplicateFacet {
                                duplicate_triangle: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SelfIntersectionPlanAction", all)
    }
}
report!(crater::repair::SelfIntersectionPlanEntry, "SelfIntersectionPlanEntry", triangle_id_space triangle_a triangle_b action);
report!(crater::arrangement::SelfMeshArrangement, "SelfMeshArrangement", arranged contact_vertex_equivalence diagnostics);
report!(crater::outer_shell::ShellFacetContribution, "ShellFacetContribution", source_triangle coefficient);
names!(crater::offset::ShellPlacement, Centered "centered" Positive "positive" Negative "negative");
report!(crater::outer_shell::ShellTriangleProvenance, "ShellTriangleProvenance", owner contributors output_reversed_from_owner);
impl Tell for crater::proximity::SignedSeparation {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Determinate { .. } => "determinate",
            Self::Indeterminate { .. } => "indeterminate",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Determinate {
            signed_distance: value,
            ..
        } = self
        {
            all.push(("signed_distance", Tell::tell(value)));
        }
        if let Self::Determinate {
            relation: value, ..
        } = self
        {
            all.push(("relation", Tell::tell(value)));
        }
        if let Self::Determinate {
            unsigned: value, ..
        }
        | Self::Indeterminate {
            unsigned: value, ..
        } = self
        {
            all.push(("unsigned", Tell::tell(value)));
        }
        if let Self::Indeterminate { reason: value, .. } = self {
            all.push(("reason", Tell::tell(value)));
        }

        Told::Report("SignedSeparation", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Determinate { .. } => "determinate",
            Self::Indeterminate { .. } => "indeterminate",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["determinate", "indeterminate", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "signed_distance",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Determinate {
                                signed_distance: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "relation",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Determinate {
                                relation: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "unsigned",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Determinate {
                                unsigned: value, ..
                            }
                            | Self::Indeterminate {
                                unsigned: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "reason",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Indeterminate { reason: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SignedSeparation", all)
    }
}
names!(crater::proximity::SignedSeparationIndeterminacy, OperandAOpen "operand_aopen" OperandBOpen "operand_bopen" OperandANonManifold "operand_anon_manifold" OperandBNonManifold "operand_bnon_manifold" OperandAInconsistentlyOriented "operand_ainconsistently_oriented" OperandBInconsistentlyOriented "operand_binconsistently_oriented" OperandADegenerate "operand_adegenerate" OperandBDegenerate "operand_bdegenerate" OperandAZeroOrientedVolume "operand_azero_oriented_volume" OperandBZeroOrientedVolume "operand_bzero_oriented_volume" NumericalWindingAmbiguity "numerical_winding_ambiguity");
names!(crater::proximity::SignedSolidRelation, ExteriorSeparated "exterior_separated" NestedOrSolidOverlap "nested_or_solid_overlap" SurfaceContact "surface_contact");
report!(crater::similarity_registration::SimilarityCorrespondenceProvenance, "SimilarityCorrespondenceProvenance", input_index source target transformed_source weight used residual);
report!(crater::similarity_registration::SimilarityFitReport, "SimilarityFitReport", correspondence_count positive_weight_correspondence_count zero_weight_correspondence_count total_weight source_centroid target_centroid source_centroid_f64 target_centroid_f64 weighted_source_scatter weighted_target_scatter weighted_scale_numerator unconstrained_scale applied_scale scale_was_clamped root_mean_square_error maximum_error reflection_candidate reflection_indeterminate correspondences);
report!(crater::similarity_registration::SimilarityIcpIteration, "SimilarityIcpIteration", iteration distance_candidates retained_correspondences rejected_by_distance rejected_by_trimming zero_weight_correspondences positive_weight_correspondences root_mean_square_error_before root_mean_square_error_after translation_step rotation_step_radians unconstrained_scale_step applied_scale_step scale_step_log_magnitude composed_scale scale_was_clamped reflection_candidate reflection_indeterminate);
report!(crater::similarity_registration::SimilarityIcpReport, "SimilarityIcpReport", termination iterations source_point_count sampled_point_count final_correspondence_count final_positive_weight_correspondence_count final_zero_weight_correspondence_count final_rejected_by_distance final_rejected_by_trimming initial_root_mean_square_error final_root_mean_square_error final_median_error final_maximum_error final_scale scale_clamp_observed reflection_candidate_observed reflection_indeterminate_observed final_correspondences);
report!(crater::SimplifyConstraintSummary, "SimplifyConstraintSummary", boundary_vertices non_manifold_vertices orientation_conflict_vertices material_seam_vertices coincident_index_seam_vertices degenerate_facet_vertices);
report!(crater::SimplifyRejectionSummary, "SimplifyRejectionSummary", stale_candidates policy_or_link_condition normal_deviation triangle_area duplicate_facet target_overshoot);
names!(crater::SimplifyStopReason, TargetReached "target_reached" NoLegalCollapse "no_legal_collapse" MaximumQuadricError "maximum_quadric_error");
report!(crater::SimplifyTriangleRemoval, "SimplifyTriangleRemoval", source_triangle accepted_collapse reason);
impl Tell for crater::SimplifyTriangleRemovalReason {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::CollapsedEdge { .. } => "collapsed_edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::CollapsedEdge {
            representative_edge: value,
            ..
        } = self
        {
            all.push(("representative_edge", Tell::tell(value)));
        }

        Told::Report("SimplifyTriangleRemovalReason", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::CollapsedEdge { .. } => "collapsed_edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["collapsed_edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "representative_edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::CollapsedEdge {
                                representative_edge: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SimplifyTriangleRemovalReason", all)
    }
}
report!(crater::SimplifyVertexContribution, "SimplifyVertexContribution", source_vertex weight);
report!(crater::SimplifyVertexProvenance, "SimplifyVertexProvenance", output_vertex representative_source_vertex source_vertices contributions);
report!(crater::SliceDiagnostics, "SliceDiagnostics", positive_triangles negative_triangles crossing_triangles coplanar_triangles tangent_triangles);
report!(crater::SliceJunction, "SliceJunction", point incident_segments);
report!(crater::SlicePoint, "SlicePoint", position source);
impl Tell for crater::SlicePointSource {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Vertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::Edge {
            vertices: value, ..
        } = self
        {
            all.push(("vertices", Tell::tell(value)));
        }

        Told::Report("SlicePointSource", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Vertex { .. } => "vertex",
            Self::Edge { .. } => "edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["vertex", "edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Vertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertices",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Edge {
                                vertices: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SlicePointSource", all)
    }
}
report!(crater::SlicePolyline, "SlicePolyline", points segments closed);
report!(crater::SliceResult, "SliceResult", points segments polylines junctions tangents coplanar_triangles on_contour_edges diagnostics);
report!(crater::SliceSegment, "SliceSegment", points source_triangles kind);
names!(crater::SliceSegmentKind, Crossing "crossing" OnContourBoundary "on_contour_boundary" CoplanarInterior "coplanar_interior" OnContourNonManifold "on_contour_non_manifold");
report!(crater::SliceTangent, "SliceTangent", point source_triangle);
report!(crater::SmoothingVertexClasses, "SmoothingVertexClasses", interior boundary orientation_conflict non_manifold degenerate unreferenced);
report!(crater::registration::SoftKnnCorrespondenceProvenance, "SoftKnnCorrespondenceProvenance", source_index source_world soft_target residual_distance robust_weight status neighbors);
report!(crater::registration::SoftKnnIcpReport, "SoftKnnIcpReport", termination iterations source_point_count sampled_point_count final_root_mean_square_error final_correspondences);
report!(crater::registration::SoftKnnNeighborProvenance, "SoftKnnNeighborProvenance", target_index distance normalized_gaussian_weight);
report!(crater::SplitMeshSide, "SplitMeshSide", mesh triangle_provenance);
impl Tell for crater::SplitTriangleSource {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Source { .. } => "source",
            Self::Cap { .. } => "cap",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Source {
            triangle: value, ..
        } = self
        {
            all.push(("triangle", Tell::tell(value)));
        }
        if let Self::Cap { contour: value, .. } = self {
            all.push(("contour", Tell::tell(value)));
        }

        Told::Report("SplitTriangleSource", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Source { .. } => "source",
            Self::Cap { .. } => "cap",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["source", "cap", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Source {
                                triangle: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "contour",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Cap { contour: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SplitTriangleSource", all)
    }
}
report!(crater::pointcloud_filters::StatisticalOutlierClassification, "StatisticalOutlierClassification", mean_neighbor_distances global_mean population_standard_deviation threshold requested_neighbors effective_neighbors inlier_indices outlier_indices);
impl Tell for crater::SubdivisionEdgeClass {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Boundary { .. } => "boundary",
            Self::Interior { .. } => "interior",
            Self::NonManifold { .. } => "non_manifold",
            Self::Degenerate { .. } => "degenerate",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::NonManifold {
            incidence: value, ..
        }
        | Self::Degenerate {
            incidence: value, ..
        } = self
        {
            all.push(("incidence", Tell::tell(value)));
        }

        Told::Report("SubdivisionEdgeClass", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Boundary { .. } => "boundary",
            Self::Interior { .. } => "interior",
            Self::NonManifold { .. } => "non_manifold",
            Self::Degenerate { .. } => "degenerate",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "boundary",
                "interior",
                "non_manifold",
                "degenerate",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "incidence",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::NonManifold {
                                incidence: value, ..
                            }
                            | Self::Degenerate {
                                incidence: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SubdivisionEdgeClass", all)
    }
}
report!(crater::SubdivisionEdgeProvenance, "SubdivisionEdgeProvenance", source_edge output_vertex class incident_triangles);
report!(crater::SubdivisionTriangleProvenance, "SubdivisionTriangleProvenance", output_triangle source_triangle child);
report!(crater::SubdivisionVertexContribution, "SubdivisionVertexContribution", source_vertex weight);
impl Tell for crater::SubdivisionVertexOrigin {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceEdge { .. } => "source_edge",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::SourceVertex(value) = self {
            all.push(("source_vertex", Tell::tell(value)));
        }
        if let Self::SourceEdge(value) = self {
            all.push(("source_edge", Tell::tell(value)));
        }

        Told::Report("SubdivisionVertexOrigin", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::SourceVertex { .. } => "source_vertex",
            Self::SourceEdge { .. } => "source_edge",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &["source_vertex", "source_edge", "unknown"],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "source_vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceVertex(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "source_edge",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::SourceEdge(value) => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SubdivisionVertexOrigin", all)
    }
}
report!(crater::SubdivisionVertexProvenance, "SubdivisionVertexProvenance", output_vertex origin contributions);
report!(crater::oriented_bounds::SupportWitness, "SupportWitness", source_point position projection);
impl Tell for crater::geodesic::SurfacePointProvenance {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::Vertex { .. } => "vertex",
            Self::EdgeMidpoint { .. } => "edge_midpoint",
            Self::TriangleCentroid { .. } => "triangle_centroid",
            Self::EdgeCrossing { .. } => "edge_crossing",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::Vertex { vertex: value, .. } = self {
            all.push(("vertex", Tell::tell(value)));
        }
        if let Self::EdgeMidpoint {
            vertices: value, ..
        }
        | Self::EdgeCrossing {
            vertices: value, ..
        } = self
        {
            all.push(("vertices", Tell::tell(value)));
        }
        if let Self::EdgeMidpoint {
            incident_triangles: value,
            ..
        } = self
        {
            all.push(("incident_triangles", Tell::tell(value)));
        }
        if let Self::TriangleCentroid {
            triangle: value, ..
        } = self
        {
            all.push(("triangle", Tell::tell(value)));
        }

        Told::Report("SurfacePointProvenance", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::Vertex { .. } => "vertex",
            Self::EdgeMidpoint { .. } => "edge_midpoint",
            Self::TriangleCentroid { .. } => "triangle_centroid",
            Self::EdgeCrossing { .. } => "edge_crossing",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "vertex",
                "edge_midpoint",
                "triangle_centroid",
                "edge_crossing",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "vertex",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::Vertex { vertex: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "vertices",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::EdgeMidpoint {
                                vertices: value, ..
                            }
                            | Self::EdgeCrossing {
                                vertices: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "incident_triangles",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::EdgeMidpoint {
                                incident_triangles: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::TriangleCentroid {
                                triangle: value, ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("SurfacePointProvenance", all)
    }
}
report!(crater::sampling::SurfaceSample, "SurfaceSample", position geometric_normal normal tangent tex_coords_0 color_0 material provenance);
report!(crater::sampling::SurfaceSampleProvenance, "SurfaceSampleProvenance", triangle vertices barycentric);
report!(crater::sampling::SurfaceSampleSet, "SurfaceSampleSet", samples requested_count candidate_count rejected_by_minimum_distance exact_count guaranteed_minimum_distance used_parallel_execution);
report!(crater::proximity::SurfaceWitness, "SurfaceWitness", triangle position barycentric);
report!(crater::proximity::SymmetricSurfaceFidelity, "SymmetricSurfaceFidelity", a_to_b b_to_a sampled_symmetric_chamfer_mean_distance sampled_symmetric_chamfer_root_mean_square_distance sampled_symmetric_hausdorff_lower_bound covering_symmetric_hausdorff_upper_bound);
report!(crater::TopologyReport, "TopologyReport", vertex_count triangle_count degenerate_triangles boundary_edges non_manifold_edges orientation_conflicts unreferenced_vertices signed_volume);
report!(crater::TriangleContact, "TriangleContact", pair kind geometry normal_a normal_b);
names!(crater::TriangleContactKind, Point "point" Segment "segment" CoplanarTouch "coplanar_touch" CoplanarOverlap "coplanar_overlap");
report!(crater::TrianglePair, "TrianglePair", triangle_a triangle_b);
report!(crater::mesh_io::TriangleProvenance, "TriangleProvenance", source_face triangle_in_source_face);
report!(crater::TriangleRemoval, "TriangleRemoval", source_triangle source_indices welded_indices source_material reason);
impl Tell for crater::TriangleRemovalReason {
    fn tell(&self) -> Told {
        #[allow(unreachable_patterns)]
        let kind = match self {
            Self::RepeatedVertex { .. } => "repeated_vertex",
            Self::AreaBelowMinimum { .. } => "area_below_minimum",
            Self::DuplicateSameWinding { .. } => "duplicate_same_winding",
            Self::DuplicateReversedWinding { .. } => "duplicate_reversed_winding",
            _ => "unknown",
        };
        let mut all = vec![("kind", Told::Text(kind.into()))];
        if let Self::RepeatedVertex {
            caused_by_weld: value,
            ..
        } = self
        {
            all.push(("caused_by_weld", Tell::tell(value)));
        }
        if let Self::AreaBelowMinimum { area: value, .. } = self {
            all.push(("area", Tell::tell(value)));
        }
        if let Self::AreaBelowMinimum {
            minimum_area: value,
            ..
        } = self
        {
            all.push(("minimum_area", Tell::tell(value)));
        }
        if let Self::DuplicateSameWinding {
            kept_source_triangle: value,
            ..
        }
        | Self::DuplicateReversedWinding {
            kept_source_triangle: value,
            ..
        } = self
        {
            all.push(("kept_source_triangle", Tell::tell(value)));
        }

        Told::Report("TriangleRemovalReason", all)
    }
    fn rows(items: &[&Self]) -> Told {
        #[allow(unreachable_patterns)]
        let kind = |item: &Self| match item {
            Self::RepeatedVertex { .. } => "repeated_vertex",
            Self::AreaBelowMinimum { .. } => "area_below_minimum",
            Self::DuplicateSameWinding { .. } => "duplicate_same_winding",
            Self::DuplicateReversedWinding { .. } => "duplicate_reversed_winding",
            _ => "unknown",
        };
        let kinds = number_names(
            items.iter().map(|item| kind(item)),
            &[
                "repeated_vertex",
                "area_below_minimum",
                "duplicate_same_winding",
                "duplicate_reversed_winding",
                "unknown",
            ],
        );
        #[allow(unreachable_patterns)]
        let all = vec![
            ("kind", kinds),
            (
                "caused_by_weld",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::RepeatedVertex {
                                caused_by_weld: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "area",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::AreaBelowMinimum { area: value, .. } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "minimum_area",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::AreaBelowMinimum {
                                minimum_area: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "kept_source_triangle",
                Tell::some_rows(
                    &items
                        .iter()
                        .map(|item| match item {
                            Self::DuplicateSameWinding {
                                kept_source_triangle: value,
                                ..
                            }
                            | Self::DuplicateReversedWinding {
                                kept_source_triangle: value,
                                ..
                            } => Some(value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        Told::Reports("TriangleRemovalReason", all)
    }
}
report!(crater::registration::TrimmedChamferReport, "TrimmedChamferReport", symmetric_mean_squared_distance symmetric_root_mean_square_distance source_to_target target_to_source);
names!(crater::proximity::UnsignedSurfaceRelation, Separated "separated" ContactOrOverlap "contact_or_overlap");
report!(crater::curvature::VertexCurvature, "VertexCurvature", source_vertex normal dual_area incident_angle_sum cotangent_laplace_vector mean_curvature_magnitude signed_mean_curvature gaussian_curvature boundary_geodesic_defect_density principal_curvatures curvedness shape_index feature validity);
report!(crater::curvature::VertexCurvatureValidity, "VertexCurvatureValidity", referenced positive_dual_area usable_normal incident_triangles contributing_triangles neighbor_vertices boundary_edges non_manifold_edges orientation_conflict_edges degenerate_triangles incident_fans principal_discriminant_clamped);
report!(crater::VertexMerge, "VertexMerge", source_vertex representative_source_vertex output_vertex distance);
report!(crater::curvature::VertexPrincipalCurvatureDirections, "VertexPrincipalCurvatureDirections", source_vertex k0 k1 d0 d1 normal status requested_rings reached_rings neighborhood_vertices fitted_samples fit_condition_ratio);
report!(crater::mesh_io::VertexProvenance, "VertexProvenance", source_position source_tex_coord source_normal first_source_corner);
report!(crater::VertexRemoval, "VertexRemoval", source_vertex reason);
names!(crater::VertexRemovalReason, UnreferencedInSource "unreferenced_in_source" UnreferencedAfterFaceRemoval "unreferenced_after_face_removal");
report!(crater::VolumeProperties, "VolumeProperties", signed_volume absolute_volume centroid validity);
report!(crater::VolumeValidity, "VolumeValidity", closed edge_manifold consistently_oriented non_degenerate nonzero_signed_volume);
