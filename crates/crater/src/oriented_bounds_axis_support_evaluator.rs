//! Source-bound original evaluator with ONLY support block substituted.
//! Child of private axis_support_trial; no production integration.
use super::super::*;
use super::*;

// SAFETY: caller must detect AVX2 support before calling this private draft.
pub(in crate::oriented_bounds) unsafe fn candidate_evaluate_frame(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    dimension: BoundsDimension,
    planar_normal: Option<[f64; 3]>,
    provenance: FrameProvenance,
) -> OrientedBox {
    if order.is_empty() {
        return OrientedBox {
            center: [0.0; 3],
            axes: identity_axes(),
            half_extents: [0.0; 3],
            dimension,
            provenance: FrameProvenance::WorldAxes,
            support_witnesses: [None; 6],
            planar_bounds: None,
            volume: 0.0,
            surface_area: 0.0,
            footprint_area: 0.0,
            length: 0.0,
        };
    }
    // Private test ONLY: caller must have checked AVX2 support before here.
    // SAFETY: root tests guarantee validated points/index provenance/frame.
    let scan = unsafe { scan_avx2(points, order, anchor, axes, None) }.unwrap();
    let min = scan.minimum;
    let max = scan.maximum;
    let min_source = scan.min_source;
    let max_source = scan.max_source;
    let midpoint: [f64; 3] = std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5);
    let center = add(
        anchor,
        add(
            scale(axes[0], midpoint[0]),
            add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
        ),
    );
    let half_extents: [f64; 3] = std::array::from_fn(|axis| (max[axis] - min[axis]) * 0.5);
    let extents = half_extents.map(|extent| extent * 2.0);
    let pair_areas = [
        extents[0] * extents[1],
        extents[1] * extents[2],
        extents[2] * extents[0],
    ];
    let box_footprint_area = pair_areas.into_iter().fold(0.0_f64, f64::max);
    let planar_bounds = if dimension == BoundsDimension::Planar {
        Some(planar_footprint_bounds(
            points,
            order,
            axes,
            planar_normal.expect("planar affine analysis supplies a normal"),
        ))
    } else {
        None
    };
    let footprint_area = planar_bounds
        .as_ref()
        .map_or(box_footprint_area, |bounds| bounds.area);
    let length = extents.into_iter().fold(0.0_f64, f64::max);
    let (volume, surface_area) = match dimension {
        BoundsDimension::Solid => (
            extents[0] * extents[1] * extents[2],
            2.0 * (pair_areas[0] + pair_areas[1] + pair_areas[2]),
        ),
        BoundsDimension::Planar => (0.0, 2.0 * footprint_area),
        BoundsDimension::Empty | BoundsDimension::Point | BoundsDimension::Segment => (0.0, 0.0),
    };
    let mut witnesses = [None; 6];
    for axis in 0..3 {
        witnesses[axis * 2] = Some(SupportWitness {
            source_point: min_source[axis],
            position: points[min_source[axis]],
            projection: dot(points[min_source[axis]].map(f64::from), axes[axis]),
        });
        witnesses[axis * 2 + 1] = Some(SupportWitness {
            source_point: max_source[axis],
            position: points[max_source[axis]],
            projection: dot(points[max_source[axis]].map(f64::from), axes[axis]),
        });
    }
    OrientedBox {
        center,
        axes,
        half_extents,
        dimension,
        provenance,
        support_witnesses: witnesses,
        planar_bounds,
        volume,
        surface_area,
        footprint_area,
        length,
    }
}
