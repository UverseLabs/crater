//! Validated, allocation-efficient procedural triangle-mesh generators.
//!
//! Closed generators share their indexed rim vertices. This is important for
//! engine consumers that distinguish a watertight indexed solid from visually
//! coincident triangle soups. Consequently, a rim has one smooth normal and
//! one UV value rather than duplicated cap/side vertices. Applications that
//! require hard shading or a wrapped UV seam can split those render vertices
//! after topology-sensitive processing.

#[cfg(target_arch = "wasm32")]
#[doc(hidden)]
pub mod gpu_preview;

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec2, Vec3};
use thiserror::Error;

use crate::{Mesh, MeshAttributes};

const MAX_GENERATED_VERTICES: usize = 50_000_000;
const DIRECTION_EPSILON_SQUARED: f32 = 1.0e-12;

/// Errors reported before a generator allocates or emits invalid geometry.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum GeneratorError {
    #[error("{parameter} must be finite")]
    NonFinite { parameter: &'static str },
    #[error("{parameter} must be {requirement}")]
    InvalidRange {
        parameter: &'static str,
        requirement: &'static str,
    },
    #[error("{parameter} must contain at least {minimum} segments (received {actual})")]
    TooFewSegments {
        parameter: &'static str,
        minimum: u32,
        actual: u32,
    },
    #[error("generator would emit {requested} vertices, above the safety limit {limit}")]
    AllocationTooLarge { requested: usize, limit: usize },
    #[error("polyline must contain at least {minimum} distinct points")]
    PathTooShort { minimum: usize },
    #[error("polyline segment {index} has zero length")]
    DuplicatePathPoint { index: usize },
    #[error("polyline reverses direction at point {index}; a stable tube frame is undefined")]
    PathReversal { index: usize },
    #[error("caps are not valid for a closed tube path")]
    CapsOnClosedPath,
    #[error("polygon must contain at least three distinct points")]
    PolygonTooShort,
    #[error("polygon is degenerate or contains an unsupported collinear corner")]
    DegeneratePolygon,
    #[error("polygon boundary intersects itself")]
    SelfIntersectingPolygon,
    #[error("polygon triangulation failed")]
    TriangulationFailed,
    #[error("revolve profile must contain at least two points")]
    ProfileTooShort,
    #[error("revolve profile radius at point {index} must be finite and non-negative")]
    InvalidProfileRadius { index: usize },
    #[error("revolve profile height must be finite and strictly increase at point {index}")]
    InvalidProfileHeight { index: usize },
    #[error("adjacent revolve profile points {index} and {next} both lie on the axis")]
    ConsecutiveAxisPoints { index: usize, next: usize },
    #[error(
        "interior revolve profile point {index} lies on the axis and would create a pinched non-manifold vertex"
    )]
    InteriorAxisPoint { index: usize },
    #[error("generated mesh failed validation: {0}")]
    InvalidMesh(String),
}

pub type GeneratorResult<T> = std::result::Result<T, GeneratorError>;

/// Optional render channels shared by all procedural generators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratorAttributes {
    pub normals: bool,
    pub tex_coords_0: bool,
    /// When present, every generated triangle receives this material ID.
    pub material: Option<u32>,
}

impl Default for GeneratorAttributes {
    fn default() -> Self {
        Self {
            normals: true,
            tex_coords_0: true,
            material: None,
        }
    }
}

/// Selects which ends of an otherwise open surface are capped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CapMode {
    None,
    Start,
    End,
    #[default]
    Both,
}

impl CapMode {
    fn start(self) -> bool {
        matches!(self, Self::Start | Self::Both)
    }

    fn end(self) -> bool {
        matches!(self, Self::End | Self::Both)
    }
}

/// A Y-axis cylinder. `caps = Both` produces a closed oriented manifold;
/// every other cap mode deliberately leaves one or two boundary loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CylinderOptions {
    pub radius: f32,
    pub height: f32,
    pub radial_segments: u32,
    pub height_segments: u32,
    pub caps: CapMode,
    pub attributes: GeneratorAttributes,
}

impl Default for CylinderOptions {
    fn default() -> Self {
        Self {
            radius: 0.5,
            height: 1.0,
            radial_segments: 32,
            height_segments: 1,
            caps: CapMode::Both,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Generates a configurable cylinder centered at the origin.
pub fn cylinder(options: CylinderOptions) -> GeneratorResult<Mesh> {
    validate_positive("radius", options.radius)?;
    validate_positive("height", options.height)?;
    validate_segments("radial_segments", options.radial_segments, 3)?;
    validate_segments("height_segments", options.height_segments, 1)?;
    let segments = options.radial_segments;
    let rows = (options.height_segments as usize).saturating_add(1);
    let cap_count = usize::from(options.caps.start()) + usize::from(options.caps.end());
    let vertex_count = checked_revolved_vertex_count(rows, 0, segments, cap_count)?;
    let triangle_count = (2 * (rows - 1) + cap_count) * segments as usize;
    let ring_len = segments as usize;
    let surface_vertices = vertex_count - cap_count;
    let height_at = |v: f32| -(options.height * 0.5) + options.height * v;
    let radial = grid_buffer(1, ring_len, 0, |_, segment| {
        let u = segment as f32 / segments as f32;
        let angle = TAU * u;
        Vec3::new(angle.cos(), 0.0, angle.sin())
    });
    let row_fraction = |row: usize| row as f32 / options.height_segments as f32;
    let mut positions = grid_buffer(rows, ring_len, cap_count, |row, segment| {
        // Apply the full translation even on x and z. For subnormal radii,
        // the sign of a zero coordinate can depend on the height of the row.
        (radial[segment] * options.radius + Vec3::Y * height_at(row_fraction(row))).to_array()
    });
    let mut normals = options.attributes.normals.then(|| {
        grid_buffer(rows, ring_len, cap_count, |_, segment| {
            (radial[segment] + Vec3::ZERO).normalize().to_array()
        })
    });
    let mut tex_coords = options.attributes.tex_coords_0.then(|| {
        grid_buffer(rows, ring_len, cap_count, |row, segment| {
            [segment as f32 / segments as f32, row_fraction(row)]
        })
    });
    for (enabled, v, normal) in [
        (options.caps.start(), 0.0, -Vec3::Y),
        (options.caps.end(), 1.0, Vec3::Y),
    ] {
        if enabled {
            positions.push([0.0, height_at(v), 0.0]);
            if let Some(normals) = &mut normals {
                normals.push(normal.to_array());
            }
            if let Some(tex_coords) = &mut tex_coords {
                tex_coords.push([0.5, 0.5]);
            }
        }
    }
    let side_count = 2 * options.height_segments as usize * ring_len;
    let top_ring = options.height_segments * segments;
    let first_cap = surface_vertices as u32;
    let cap_split = side_count + usize::from(options.caps.start()) * ring_len;
    let triangles = grid_buffer(1, triangle_count, 0, |_, index| {
        if index < side_count {
            let a = (index / 2) as u32;
            let b = if (a + 1) % segments == 0 {
                a + 1 - segments
            } else {
                a + 1
            };
            if index % 2 == 0 {
                [a, b + segments, b]
            } else {
                [a, a + segments, b + segments]
            }
        } else if index < cap_split {
            let a = (index - side_count) as u32;
            [first_cap, a, if a + 1 == segments { 0 } else { a + 1 }]
        } else {
            let a = (index - cap_split) as u32;
            let b = if a + 1 == segments { 0 } else { a + 1 };
            [vertex_count as u32 - 1, top_ring + b, top_ring + a]
        }
    });
    finish_grid(
        positions,
        triangles,
        normals,
        tex_coords,
        options.attributes.material,
    )
}

/// A Y-axis cone or frustum. A zero radius is permitted at either end, but
/// not at both ends. Axis endpoints are represented by one topological vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeOptions {
    pub bottom_radius: f32,
    pub top_radius: f32,
    pub height: f32,
    pub radial_segments: u32,
    pub height_segments: u32,
    pub caps: CapMode,
    pub attributes: GeneratorAttributes,
}

impl Default for ConeOptions {
    fn default() -> Self {
        Self {
            bottom_radius: 0.5,
            top_radius: 0.0,
            height: 1.0,
            radial_segments: 32,
            height_segments: 1,
            caps: CapMode::Both,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Generates a configurable cone or truncated cone centered at the origin.
pub fn cone(options: ConeOptions) -> GeneratorResult<Mesh> {
    validate_non_negative("bottom_radius", options.bottom_radius)?;
    validate_non_negative("top_radius", options.top_radius)?;
    if options.bottom_radius == 0.0 && options.top_radius == 0.0 {
        return Err(GeneratorError::InvalidRange {
            parameter: "bottom_radius/top_radius",
            requirement: "at least one positive radius",
        });
    }
    validate_positive("height", options.height)?;
    validate_segments("radial_segments", options.radial_segments, 3)?;
    validate_segments("height_segments", options.height_segments, 1)?;
    let pole_count =
        usize::from(options.bottom_radius == 0.0) + usize::from(options.top_radius == 0.0);
    let cap_count = usize::from(options.caps.start() && options.bottom_radius > 0.0)
        + usize::from(options.caps.end() && options.top_radius > 0.0);
    checked_revolved_vertex_count(
        options.height_segments as usize + 1,
        pole_count,
        options.radial_segments,
        cap_count,
    )?;

    let slope_normal_y = (options.bottom_radius - options.top_radius) / options.height;
    let normal_scale = (1.0 + slope_normal_y * slope_normal_y).sqrt().recip();
    let half = options.height * 0.5;
    let profile = (0..=options.height_segments)
        .map(|index| {
            let fraction = index as f32 / options.height_segments as f32;
            ProfilePoint {
                radius: options.bottom_radius
                    + (options.top_radius - options.bottom_radius) * fraction,
                y: -half + options.height * fraction,
                normal_radius: normal_scale,
                normal_y: slope_normal_y * normal_scale,
            }
        })
        .collect::<Vec<_>>();
    revolved_surface(
        &profile,
        options.radial_segments,
        options.caps,
        options.attributes,
    )
}

/// An open XZ grid with +Y winding. It always has one rectangular boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneOptions {
    pub width: f32,
    pub depth: f32,
    pub x_segments: u32,
    pub z_segments: u32,
    pub attributes: GeneratorAttributes,
}

impl Default for PlaneOptions {
    fn default() -> Self {
        Self {
            width: 1.0,
            depth: 1.0,
            x_segments: 1,
            z_segments: 1,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Generates an open, consistently oriented plane/grid centered at the origin.
pub fn plane(options: PlaneOptions) -> GeneratorResult<Mesh> {
    validate_positive("width", options.width)?;
    validate_positive("depth", options.depth)?;
    validate_segments("x_segments", options.x_segments, 1)?;
    validate_segments("z_segments", options.z_segments, 1)?;
    let columns = (options.x_segments as usize).saturating_add(1);
    let rows = (options.z_segments as usize).saturating_add(1);
    let vertex_count = checked_vertex_count(columns, rows)?;
    let uv = |z: usize, x: usize| {
        [x as f32 / options.x_segments as f32, z as f32 / options.z_segments as f32]
    };
    let positions = grid_buffer(rows, columns, 0, |z, x| {
        let [u, v] = uv(z, x);
        [(u - 0.5) * options.width, 0.0, (v - 0.5) * options.depth]
    });
    let triangles = grid_buffer(rows - 1, columns - 1, 0, |z, x| {
        let a = (z * columns + x) as u32;
        let c = a + columns as u32;
        [[a, c + 1, a + 1], [a, c, c + 1]]
    })
    .into_flattened();
    let normals = options
        .attributes
        .normals
        .then(|| vec![Vec3::Y.to_array(); vertex_count]);
    let tex_coords = options
        .attributes
        .tex_coords_0
        .then(|| grid_buffer(rows, columns, 0, uv));
    finish_grid(
        positions,
        triangles,
        normals,
        tex_coords,
        options.attributes.material,
    )
}

/// Collects directly into an ordered buffer. The serial path walks rows to
/// avoid dividing each element index. The native parallel path splits the
/// indexed range into disjoint writes. Two adjacent faces can be one element.
fn grid_buffer<T: Send, F: Fn(usize, usize) -> T + Send + Sync>(
    rows: usize,
    columns: usize,
    extra: usize,
    generate: F,
) -> Vec<T> {
    let len = rows * columns;
    let mut result = Vec::with_capacity(len + extra);
    #[cfg(not(target_arch = "wasm32"))]
    if len >= 32_768 {
        use rayon::prelude::*;
        (0..len)
            .into_par_iter()
            .with_min_len(2048)
            .map(|index| {
                if rows == 1 {
                    generate(0, index)
                } else {
                    generate(index / columns, index % columns)
                }
            })
            .collect_into_vec(&mut result);
        return result;
    }
    for row in 0..rows {
        result.extend((0..columns).map(|column| generate(row, column)));
    }
    result
}

fn finish_grid(
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    tex_coords_0: Option<Vec<[f32; 2]>>,
    material: Option<u32>,
) -> GeneratorResult<Mesh> {
    let materials = material.map(|id| vec![id; triangles.len()]);
    let attributes = MeshAttributes {
        normals,
        tex_coords_0,
        ..MeshAttributes::default()
    };
    Mesh::new_with_attributes_deferred(positions, triangles, attributes, materials)
        .map_err(|error| GeneratorError::InvalidMesh(error.to_string()))
}

/// A Y-axis capsule. It is always a closed, outward-oriented manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleOptions {
    pub radius: f32,
    /// Distance between the two hemisphere centers; zero produces a sphere.
    pub cylinder_height: f32,
    pub radial_segments: u32,
    pub hemisphere_segments: u32,
    pub cylinder_segments: u32,
    pub attributes: GeneratorAttributes,
}

impl Default for CapsuleOptions {
    fn default() -> Self {
        Self {
            radius: 0.5,
            cylinder_height: 1.0,
            radial_segments: 32,
            hemisphere_segments: 8,
            cylinder_segments: 1,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Generates a capsule centered at the origin.
pub fn capsule(options: CapsuleOptions) -> GeneratorResult<Mesh> {
    validate_positive("radius", options.radius)?;
    validate_non_negative("cylinder_height", options.cylinder_height)?;
    validate_segments("radial_segments", options.radial_segments, 3)?;
    validate_segments("hemisphere_segments", options.hemisphere_segments, 1)?;
    validate_segments("cylinder_segments", options.cylinder_segments, 1)?;

    let half = options.cylinder_height * 0.5;
    let profile_capacity = (options.hemisphere_segments as usize)
        .saturating_mul(2)
        .saturating_add(if options.cylinder_height > 0.0 {
            options.cylinder_segments as usize
        } else {
            0
        })
        .saturating_add(1);
    checked_revolved_vertex_count(profile_capacity, 2, options.radial_segments, 0)?;
    let mut profile = Vec::with_capacity(profile_capacity);
    profile.push(ProfilePoint {
        radius: 0.0,
        y: -half - options.radius,
        normal_radius: 0.0,
        normal_y: -1.0,
    });
    for index in 1..=options.hemisphere_segments {
        let angle = -PI * 0.5 + PI * 0.5 * index as f32 / options.hemisphere_segments as f32;
        profile.push(ProfilePoint {
            radius: options.radius * angle.cos(),
            y: -half + options.radius * angle.sin(),
            normal_radius: angle.cos(),
            normal_y: angle.sin(),
        });
    }
    if options.cylinder_height > 0.0 {
        for index in 1..=options.cylinder_segments {
            let fraction = index as f32 / options.cylinder_segments as f32;
            profile.push(ProfilePoint {
                radius: options.radius,
                y: -half + options.cylinder_height * fraction,
                normal_radius: 1.0,
                normal_y: 0.0,
            });
        }
    }
    for index in 1..options.hemisphere_segments {
        let angle = PI * 0.5 * index as f32 / options.hemisphere_segments as f32;
        profile.push(ProfilePoint {
            radius: options.radius * angle.cos(),
            y: half + options.radius * angle.sin(),
            normal_radius: angle.cos(),
            normal_y: angle.sin(),
        });
    }
    profile.push(ProfilePoint {
        radius: 0.0,
        y: half + options.radius,
        normal_radius: 0.0,
        normal_y: 1.0,
    });

    revolved_surface(
        &profile,
        options.radial_segments,
        CapMode::None,
        options.attributes,
    )
}

/// A Y-axis torus. It is always a closed, outward-oriented manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorusOptions {
    pub major_radius: f32,
    pub minor_radius: f32,
    pub major_segments: u32,
    pub minor_segments: u32,
    pub attributes: GeneratorAttributes,
}

impl Default for TorusOptions {
    fn default() -> Self {
        Self {
            major_radius: 1.0,
            minor_radius: 0.25,
            major_segments: 48,
            minor_segments: 16,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Generates a torus centered at the origin.
pub fn torus(options: TorusOptions) -> GeneratorResult<Mesh> {
    validate_positive("major_radius", options.major_radius)?;
    validate_positive("minor_radius", options.minor_radius)?;
    if options.minor_radius >= options.major_radius {
        return Err(GeneratorError::InvalidRange {
            parameter: "minor_radius",
            requirement: "smaller than major_radius for a non-self-intersecting torus",
        });
    }
    validate_segments("major_segments", options.major_segments, 3)?;
    validate_segments("minor_segments", options.minor_segments, 3)?;
    let vertex_count = checked_vertex_count(
        options.major_segments as usize,
        options.minor_segments as usize,
    )?;
    let triangle_count = vertex_count * 2;
    let mut builder = MeshBuilder::new(options.attributes, vertex_count, triangle_count);

    for major in 0..options.major_segments {
        let u = major as f32 / options.major_segments as f32;
        let theta = TAU * u;
        let radial = Vec3::new(theta.cos(), 0.0, theta.sin());
        for minor in 0..options.minor_segments {
            let v = minor as f32 / options.minor_segments as f32;
            let phi = TAU * v;
            let normal = radial * phi.cos() + Vec3::Y * phi.sin();
            let position = radial * (options.major_radius + options.minor_radius * phi.cos())
                + Vec3::Y * (options.minor_radius * phi.sin());
            builder.vertex(position, normal, Vec2::new(u, v));
        }
    }
    for major in 0..options.major_segments {
        let next_major = (major + 1) % options.major_segments;
        for minor in 0..options.minor_segments {
            let next_minor = (minor + 1) % options.minor_segments;
            let a = major * options.minor_segments + minor;
            let b = next_major * options.minor_segments + minor;
            let c = major * options.minor_segments + next_minor;
            let d = next_major * options.minor_segments + next_minor;
            builder.triangle(a, d, b);
            builder.triangle(a, c, d);
        }
    }
    builder.finish()
}

/// Settings for a tube swept along a 3D polyline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeOptions {
    pub radius: f32,
    pub radial_segments: u32,
    /// Connects the final path point back to the first. Supplying the first
    /// point again at the end is accepted and normalized away.
    pub closed_path: bool,
    /// `Both` makes an open-path tube a closed manifold. A closed path must
    /// use `None`, because it already has no ends.
    pub caps: CapMode,
    pub attributes: GeneratorAttributes,
}

impl Default for TubeOptions {
    fn default() -> Self {
        Self {
            radius: 0.1,
            radial_segments: 16,
            closed_path: false,
            caps: CapMode::Both,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Sweeps a circular tube using rotation-minimizing parallel-transport frames.
///
/// Consecutive duplicate points and exact 180-degree reversals are rejected,
/// because neither defines a unique local frame. Closed-loop holonomy is
/// distributed over the path so the final frame joins without a twist seam.
pub fn tube_along_polyline(path: &[[f32; 3]], options: TubeOptions) -> GeneratorResult<Mesh> {
    validate_positive("radius", options.radius)?;
    validate_segments("radial_segments", options.radial_segments, 3)?;
    if options.closed_path && options.caps != CapMode::None {
        return Err(GeneratorError::CapsOnClosedPath);
    }

    let mut points = path
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let value = Vec3::from(*point);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(GeneratorError::NonFinite {
                    parameter: if index == 0 { "path[0]" } else { "path point" },
                })
            }
        })
        .collect::<GeneratorResult<Vec<_>>>()?;
    if options.closed_path && points.len() > 1 && points[0] == points[points.len() - 1] {
        points.pop();
    }
    let minimum = if options.closed_path { 3 } else { 2 };
    if points.len() < minimum {
        return Err(GeneratorError::PathTooShort { minimum });
    }
    let segment_count = if options.closed_path {
        points.len()
    } else {
        points.len() - 1
    };
    let mut directions = Vec::with_capacity(segment_count);
    let mut lengths = Vec::with_capacity(segment_count);
    for index in 0..segment_count {
        let next = if index + 1 == points.len() {
            0
        } else {
            index + 1
        };
        let delta = points[next] - points[index];
        let length = delta.length();
        if length == 0.0 {
            return Err(GeneratorError::DuplicatePathPoint { index });
        }
        directions.push(delta / length);
        lengths.push(length);
    }

    let mut tangents = Vec::with_capacity(points.len());
    for index in 0..points.len() {
        let tangent = if !options.closed_path && index == 0 {
            directions[0]
        } else if !options.closed_path && index + 1 == points.len() {
            directions[directions.len() - 1]
        } else {
            let incoming = if index == 0 {
                directions[directions.len() - 1]
            } else {
                directions[index - 1]
            };
            let outgoing = directions[index % directions.len()];
            let sum = incoming + outgoing;
            if sum.length_squared() <= DIRECTION_EPSILON_SQUARED {
                return Err(GeneratorError::PathReversal { index });
            }
            sum.normalize()
        };
        tangents.push(tangent);
    }

    let least_aligned_axis = if tangents[0].x.abs() <= tangents[0].y.abs()
        && tangents[0].x.abs() <= tangents[0].z.abs()
    {
        Vec3::X
    } else if tangents[0].y.abs() <= tangents[0].z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let mut frame_normals = Vec::with_capacity(points.len());
    frame_normals
        .push((least_aligned_axis - tangents[0] * least_aligned_axis.dot(tangents[0])).normalize());
    for index in 1..points.len() {
        frame_normals.push(transport_normal(
            frame_normals[index - 1],
            tangents[index - 1],
            tangents[index],
            index,
        )?);
    }
    if options.closed_path {
        let closing = transport_normal(
            frame_normals[frame_normals.len() - 1],
            tangents[tangents.len() - 1],
            tangents[0],
            0,
        )?;
        let correction = tangents[0]
            .dot(closing.cross(frame_normals[0]))
            .atan2(closing.dot(frame_normals[0]));
        let denominator = (frame_normals.len() - 1).max(1) as f32;
        for index in 1..frame_normals.len() {
            frame_normals[index] =
                Quat::from_axis_angle(tangents[index], correction * index as f32 / denominator)
                    .mul_vec3(frame_normals[index])
                    .normalize();
        }
    }

    let ring_vertices = checked_vertex_count(points.len(), options.radial_segments as usize)?;
    let cap_count = usize::from(!options.closed_path && options.caps.start())
        + usize::from(!options.closed_path && options.caps.end());
    let vertex_count = ring_vertices + cap_count;
    if vertex_count > MAX_GENERATED_VERTICES {
        return Err(GeneratorError::AllocationTooLarge {
            requested: vertex_count,
            limit: MAX_GENERATED_VERTICES,
        });
    }
    let triangle_count = segment_count * options.radial_segments as usize * 2
        + cap_count * options.radial_segments as usize;
    let mut builder = MeshBuilder::new(options.attributes, vertex_count, triangle_count);
    let total_length = lengths.iter().sum::<f32>();
    let mut distance = 0.0;
    for index in 0..points.len() {
        if index > 0 {
            distance += lengths[index - 1];
        }
        let tangent = tangents[index];
        let normal = frame_normals[index];
        let binormal = tangent.cross(normal).normalize();
        for segment in 0..options.radial_segments {
            let v = segment as f32 / options.radial_segments as f32;
            let angle = TAU * v;
            let radial = normal * angle.cos() + binormal * angle.sin();
            builder.vertex(
                points[index] + radial * options.radius,
                radial,
                Vec2::new(distance / total_length, v),
            );
        }
    }
    for index in 0..segment_count {
        let next_index = if index + 1 == points.len() {
            0
        } else {
            index + 1
        };
        for segment in 0..options.radial_segments {
            let next_segment = (segment + 1) % options.radial_segments;
            let a = index as u32 * options.radial_segments + segment;
            let b = index as u32 * options.radial_segments + next_segment;
            let c = next_index as u32 * options.radial_segments + segment;
            let d = next_index as u32 * options.radial_segments + next_segment;
            builder.triangle(a, b, d);
            builder.triangle(a, d, c);
        }
    }
    if !options.closed_path && options.caps.start() {
        let center = builder.vertex(points[0], -tangents[0], Vec2::splat(0.5));
        for segment in 0..options.radial_segments {
            let next = (segment + 1) % options.radial_segments;
            builder.triangle(center, next, segment);
        }
    }
    if !options.closed_path && options.caps.end() {
        let ring = (points.len() as u32 - 1) * options.radial_segments;
        let center = builder.vertex(
            points[points.len() - 1],
            tangents[tangents.len() - 1],
            Vec2::splat(0.5),
        );
        for segment in 0..options.radial_segments {
            let next = (segment + 1) % options.radial_segments;
            builder.triangle(center, ring + segment, ring + next);
        }
    }
    builder.finish()
}

/// Settings for extruding a simple 2D polygon in XZ along the Y axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtrudeOptions {
    pub depth: f32,
    pub caps: CapMode,
    pub attributes: GeneratorAttributes,
}

impl Default for ExtrudeOptions {
    fn default() -> Self {
        Self {
            depth: 1.0,
            caps: CapMode::Both,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Extrudes a simple, potentially concave polygon.
///
/// Input winding is normalized internally. `Both` caps produces a closed
/// manifold, while partial/no caps deliberately retain boundary loops.
pub fn extrude_polygon(polygon: &[[f32; 2]], options: ExtrudeOptions) -> GeneratorResult<Mesh> {
    validate_positive("depth", options.depth)?;
    let polygon = validated_polygon(polygon)?;
    let cap_triangles = triangulate_polygon(&polygon)?;
    let vertex_count = checked_vertex_count(polygon.len(), 2)?;
    let cap_count = usize::from(options.caps.start()) + usize::from(options.caps.end());
    let triangle_count = polygon.len() * 2 + cap_triangles.len() * cap_count;
    let mut builder = MeshBuilder::new(options.attributes, vertex_count, triangle_count);
    let half = options.depth * 0.5;
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for &point in &polygon {
        min = min.min(point);
        max = max.max(point);
    }
    let extent = max - min;
    for &point in &polygon {
        let uv = (point - min) / extent;
        builder.vertex(Vec3::new(point.x, -half, point.y), Vec3::ZERO, uv);
    }
    for &point in &polygon {
        let uv = (point - min) / extent;
        builder.vertex(Vec3::new(point.x, half, point.y), Vec3::ZERO, uv);
    }
    let count = polygon.len() as u32;
    for index in 0..count {
        let next = (index + 1) % count;
        builder.triangle(index, count + next, next);
        builder.triangle(index, count + index, count + next);
    }
    if options.caps.start() {
        for &[a, b, c] in &cap_triangles {
            builder.triangle(a, b, c);
        }
    }
    if options.caps.end() {
        for &[a, b, c] in &cap_triangles {
            builder.triangle(count + a, count + c, count + b);
        }
    }
    builder.recompute_normals();
    builder.finish()
}

/// Settings for revolving a `[radius, y]` profile around the Y axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevolveOptions {
    pub radial_segments: u32,
    /// Caps apply only to profile endpoints with positive radius. An endpoint
    /// on the axis is already closed by its single pole vertex.
    pub caps: CapMode,
    pub attributes: GeneratorAttributes,
}

impl Default for RevolveOptions {
    fn default() -> Self {
        Self {
            radial_segments: 32,
            caps: CapMode::Both,
            attributes: GeneratorAttributes::default(),
        }
    }
}

/// Revolves a finite, non-negative-radius, strictly height-ordered profile.
///
/// A result is closed exactly when both endpoints either lie on the axis or
/// have their corresponding cap enabled.
pub fn revolve_profile(profile: &[[f32; 2]], options: RevolveOptions) -> GeneratorResult<Mesh> {
    validate_segments("radial_segments", options.radial_segments, 3)?;
    if profile.len() < 2 {
        return Err(GeneratorError::ProfileTooShort);
    }
    for (index, &[radius, y]) in profile.iter().enumerate() {
        if !radius.is_finite() || radius < 0.0 {
            return Err(GeneratorError::InvalidProfileRadius { index });
        }
        if !y.is_finite() || (index > 0 && y <= profile[index - 1][1]) {
            return Err(GeneratorError::InvalidProfileHeight { index });
        }
        if index > 0 && radius == 0.0 && profile[index - 1][0] == 0.0 {
            return Err(GeneratorError::ConsecutiveAxisPoints {
                index: index - 1,
                next: index,
            });
        }
        if index > 0 && index + 1 < profile.len() && radius == 0.0 {
            return Err(GeneratorError::InteriorAxisPoint { index });
        }
    }
    let generated = profile
        .iter()
        .enumerate()
        .map(|(index, &[radius, y])| {
            let (previous, next) = if index == 0 {
                (profile[0], profile[1])
            } else if index + 1 == profile.len() {
                (profile[index - 1], profile[index])
            } else {
                (profile[index - 1], profile[index + 1])
            };
            let dr = next[0] - previous[0];
            let dy = next[1] - previous[1];
            let inverse = (dr * dr + dy * dy).sqrt().recip();
            ProfilePoint {
                radius,
                y,
                normal_radius: dy * inverse,
                normal_y: -dr * inverse,
            }
        })
        .collect::<Vec<_>>();
    revolved_surface(
        &generated,
        options.radial_segments,
        options.caps,
        options.attributes,
    )
}

#[derive(Clone, Copy)]
struct ProfilePoint {
    radius: f32,
    y: f32,
    normal_radius: f32,
    normal_y: f32,
}

fn revolved_surface(
    profile: &[ProfilePoint],
    radial_segments: u32,
    caps: CapMode,
    attributes: GeneratorAttributes,
) -> GeneratorResult<Mesh> {
    let ring_count = profile.iter().filter(|point| point.radius > 0.0).count();
    let pole_count = profile.len() - ring_count;
    let cap_count = usize::from(caps.start() && profile[0].radius > 0.0)
        + usize::from(caps.end() && profile[profile.len() - 1].radius > 0.0);
    let vertex_count = checked_vertex_count(ring_count, radial_segments as usize)?
        .checked_add(pole_count + cap_count)
        .ok_or(GeneratorError::AllocationTooLarge {
            requested: usize::MAX,
            limit: MAX_GENERATED_VERTICES,
        })?;
    if vertex_count > MAX_GENERATED_VERTICES {
        return Err(GeneratorError::AllocationTooLarge {
            requested: vertex_count,
            limit: MAX_GENERATED_VERTICES,
        });
    }
    let triangle_count = profile
        .windows(2)
        .map(|pair| {
            if pair[0].radius > 0.0 && pair[1].radius > 0.0 {
                radial_segments as usize * 2
            } else {
                radial_segments as usize
            }
        })
        .sum::<usize>()
        + cap_count * radial_segments as usize;
    let mut builder = MeshBuilder::new(attributes, vertex_count, triangle_count);
    let mut rings = Vec::with_capacity(profile.len());
    for (profile_index, point) in profile.iter().enumerate() {
        let v = profile_index as f32 / (profile.len() - 1) as f32;
        if point.radius == 0.0 {
            let normal = Vec3::new(0.0, point.normal_y.signum(), 0.0);
            rings.push(vec![builder.vertex(
                Vec3::new(0.0, point.y, 0.0),
                normal,
                Vec2::new(0.5, v),
            )]);
        } else {
            let mut ring = Vec::with_capacity(radial_segments as usize);
            for segment in 0..radial_segments {
                let u = segment as f32 / radial_segments as f32;
                let angle = TAU * u;
                let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
                ring.push(builder.vertex(
                    radial * point.radius + Vec3::Y * point.y,
                    (radial * point.normal_radius + Vec3::Y * point.normal_y).normalize(),
                    Vec2::new(u, v),
                ));
            }
            rings.push(ring);
        }
    }
    for pair in rings.windows(2) {
        match (pair[0].len(), pair[1].len()) {
            (1, 1) => unreachable!("adjacent axis profile points are rejected"),
            (1, _) => {
                let pole = pair[0][0];
                for segment in 0..radial_segments as usize {
                    let next = (segment + 1) % radial_segments as usize;
                    builder.triangle(pole, pair[1][segment], pair[1][next]);
                }
            }
            (_, 1) => {
                let pole = pair[1][0];
                for segment in 0..radial_segments as usize {
                    let next = (segment + 1) % radial_segments as usize;
                    builder.triangle(pair[0][segment], pole, pair[0][next]);
                }
            }
            (_, _) => {
                for segment in 0..radial_segments as usize {
                    let next = (segment + 1) % radial_segments as usize;
                    let a = pair[0][segment];
                    let b = pair[0][next];
                    let c = pair[1][segment];
                    let d = pair[1][next];
                    builder.triangle(a, d, b);
                    builder.triangle(a, c, d);
                }
            }
        }
    }
    if caps.start() && profile[0].radius > 0.0 {
        let center = builder.vertex(
            Vec3::new(0.0, profile[0].y, 0.0),
            -Vec3::Y,
            Vec2::splat(0.5),
        );
        for segment in 0..radial_segments as usize {
            let next = (segment + 1) % radial_segments as usize;
            builder.triangle(center, rings[0][segment], rings[0][next]);
        }
    }
    if caps.end() && profile[profile.len() - 1].radius > 0.0 {
        let last = rings.len() - 1;
        let center = builder.vertex(
            Vec3::new(0.0, profile[last].y, 0.0),
            Vec3::Y,
            Vec2::splat(0.5),
        );
        for segment in 0..radial_segments as usize {
            let next = (segment + 1) % radial_segments as usize;
            builder.triangle(center, rings[last][next], rings[last][segment]);
        }
    }
    builder.finish()
}

fn transport_normal(normal: Vec3, from: Vec3, to: Vec3, index: usize) -> GeneratorResult<Vec3> {
    let dot = from.dot(to).clamp(-1.0, 1.0);
    if dot < -1.0 + 1.0e-6 {
        return Err(GeneratorError::PathReversal { index });
    }
    let axis = from.cross(to);
    let transported = if axis.length_squared() > 1.0e-12 {
        Quat::from_axis_angle(axis.normalize(), axis.length().atan2(dot)).mul_vec3(normal)
    } else {
        normal
    };
    let projected = transported - to * transported.dot(to);
    if projected.length_squared() <= 1.0e-12 {
        return Err(GeneratorError::PathReversal { index });
    }
    Ok(projected.normalize())
}

fn validated_polygon(input: &[[f32; 2]]) -> GeneratorResult<Vec<Vec2>> {
    let mut polygon = input
        .iter()
        .map(|point| {
            let point = Vec2::from(*point);
            if point.is_finite() {
                Ok(point)
            } else {
                Err(GeneratorError::NonFinite {
                    parameter: "polygon point",
                })
            }
        })
        .collect::<GeneratorResult<Vec<_>>>()?;
    if polygon.len() > 1 && polygon[0] == polygon[polygon.len() - 1] {
        polygon.pop();
    }
    if polygon.len() < 3 {
        return Err(GeneratorError::PolygonTooShort);
    }
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for &point in &polygon {
        min = min.min(point);
        max = max.max(point);
    }
    let extent = max - min;
    let scale_squared = f64::from(extent.length_squared());
    if scale_squared == 0.0 {
        return Err(GeneratorError::DegeneratePolygon);
    }
    let linear_epsilon = extent.max_element() * 1.0e-6;
    let area_epsilon = scale_squared * 1.0e-12;
    for index in 0..polygon.len() {
        if polygon[index].distance_squared(polygon[(index + 1) % polygon.len()])
            <= linear_epsilon * linear_epsilon
        {
            return Err(GeneratorError::DegeneratePolygon);
        }
    }
    for a in 0..polygon.len() {
        let a_next = (a + 1) % polygon.len();
        for b in a + 1..polygon.len() {
            let b_next = (b + 1) % polygon.len();
            if a == b || a_next == b || b_next == a {
                continue;
            }
            if segments_intersect(
                polygon[a],
                polygon[a_next],
                polygon[b],
                polygon[b_next],
                linear_epsilon,
                area_epsilon,
            ) {
                return Err(GeneratorError::SelfIntersectingPolygon);
            }
        }
    }
    let area = polygon_signed_area(&polygon);
    if area.abs() <= area_epsilon {
        return Err(GeneratorError::DegeneratePolygon);
    }
    if area < 0.0 {
        polygon.reverse();
    }
    Ok(polygon)
}

fn triangulate_polygon(polygon: &[Vec2]) -> GeneratorResult<Vec<[u32; 3]>> {
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for &point in polygon {
        min = min.min(point);
        max = max.max(point);
    }
    let area_epsilon = f64::from((max - min).length_squared()) * 1.0e-12;
    // Convex profiles dominate engine extrusion workloads. Once the robust
    // boundary validation above has proved simplicity, a fan is equivalent to
    // ear clipping and avoids its quadratic point-containment scan.
    if (0..polygon.len()).all(|index| {
        cross_2d(
            polygon[index],
            polygon[(index + 1) % polygon.len()],
            polygon[(index + 2) % polygon.len()],
        ) > area_epsilon
    }) {
        return Ok((1..polygon.len() - 1)
            .map(|index| [0, index as u32, index as u32 + 1])
            .collect());
    }
    let mut remaining = (0..polygon.len()).collect::<Vec<_>>();
    let mut triangles = Vec::with_capacity(polygon.len() - 2);
    while remaining.len() > 3 {
        let mut ear = None;
        for cursor in 0..remaining.len() {
            let previous = remaining[(cursor + remaining.len() - 1) % remaining.len()];
            let current = remaining[cursor];
            let next = remaining[(cursor + 1) % remaining.len()];
            let a = polygon[previous];
            let b = polygon[current];
            let c = polygon[next];
            if cross_2d(a, b, c) <= area_epsilon {
                continue;
            }
            let contains_vertex = remaining.iter().any(|&candidate| {
                candidate != previous
                    && candidate != current
                    && candidate != next
                    && point_in_triangle(polygon[candidate], a, b, c, area_epsilon)
            });
            if !contains_vertex {
                ear = Some((cursor, [previous as u32, current as u32, next as u32]));
                break;
            }
        }
        let Some((cursor, triangle)) = ear else {
            return Err(GeneratorError::TriangulationFailed);
        };
        triangles.push(triangle);
        remaining.remove(cursor);
    }
    triangles.push([
        remaining[0] as u32,
        remaining[1] as u32,
        remaining[2] as u32,
    ]);
    Ok(triangles)
}

fn polygon_signed_area(polygon: &[Vec2]) -> f64 {
    let reference = polygon[0].as_dvec2();
    let mut twice_area = 0.0_f64;
    for index in 0..polygon.len() {
        let a = polygon[index].as_dvec2() - reference;
        let b = polygon[(index + 1) % polygon.len()].as_dvec2() - reference;
        twice_area += a.x * b.y - a.y * b.x;
    }
    twice_area * 0.5
}

fn cross_2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let ab = (b - a).as_dvec2();
    let ac = (c - a).as_dvec2();
    ab.x * ac.y - ab.y * ac.x
}

fn point_in_triangle(point: Vec2, a: Vec2, b: Vec2, c: Vec2, area_epsilon: f64) -> bool {
    let epsilon = -area_epsilon;
    cross_2d(a, b, point) >= epsilon
        && cross_2d(b, c, point) >= epsilon
        && cross_2d(c, a, point) >= epsilon
}

fn segments_intersect(
    a: Vec2,
    b: Vec2,
    c: Vec2,
    d: Vec2,
    linear_epsilon: f32,
    area_epsilon: f64,
) -> bool {
    let ab_c = cross_2d(a, b, c);
    let ab_d = cross_2d(a, b, d);
    let cd_a = cross_2d(c, d, a);
    let cd_b = cross_2d(c, d, b);
    if ab_c.abs() <= area_epsilon && point_on_segment(c, a, b, linear_epsilon) {
        return true;
    }
    if ab_d.abs() <= area_epsilon && point_on_segment(d, a, b, linear_epsilon) {
        return true;
    }
    if cd_a.abs() <= area_epsilon && point_on_segment(a, c, d, linear_epsilon) {
        return true;
    }
    if cd_b.abs() <= area_epsilon && point_on_segment(b, c, d, linear_epsilon) {
        return true;
    }
    (ab_c > 0.0) != (ab_d > 0.0) && (cd_a > 0.0) != (cd_b > 0.0)
}

fn point_on_segment(point: Vec2, start: Vec2, end: Vec2, epsilon: f32) -> bool {
    let min = start.min(end) - Vec2::splat(epsilon);
    let max = start.max(end) + Vec2::splat(epsilon);
    point.cmpge(min).all() && point.cmple(max).all()
}

struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    tex_coords: Option<Vec<[f32; 2]>>,
    materials: Option<Vec<u32>>,
    material: Option<u32>,
}

impl MeshBuilder {
    fn new(attributes: GeneratorAttributes, vertices: usize, triangles: usize) -> Self {
        Self {
            positions: Vec::with_capacity(vertices),
            triangles: Vec::with_capacity(triangles),
            normals: attributes.normals.then(|| Vec::with_capacity(vertices)),
            tex_coords: attributes
                .tex_coords_0
                .then(|| Vec::with_capacity(vertices)),
            materials: attributes.material.map(|_| Vec::with_capacity(triangles)),
            material: attributes.material,
        }
    }

    fn vertex(&mut self, position: Vec3, normal: Vec3, uv: Vec2) -> u32 {
        let index = self.positions.len() as u32;
        self.positions.push(position.to_array());
        if let Some(normals) = &mut self.normals {
            normals.push(normal.to_array());
        }
        if let Some(tex_coords) = &mut self.tex_coords {
            tex_coords.push(uv.to_array());
        }
        index
    }

    fn triangle(&mut self, a: u32, b: u32, c: u32) {
        self.triangles.push([a, b, c]);
        if let (Some(materials), Some(material)) = (&mut self.materials, self.material) {
            materials.push(material);
        }
    }

    fn recompute_normals(&mut self) {
        let Some(normals) = &mut self.normals else {
            return;
        };
        let mut sums = vec![Vec3::ZERO; self.positions.len()];
        for &[a, b, c] in &self.triangles {
            let pa = Vec3::from(self.positions[a as usize]);
            let pb = Vec3::from(self.positions[b as usize]);
            let pc = Vec3::from(self.positions[c as usize]);
            let face = (pb - pa).cross(pc - pa);
            sums[a as usize] += face;
            sums[b as usize] += face;
            sums[c as usize] += face;
        }
        for (normal, sum) in normals.iter_mut().zip(sums) {
            *normal = sum.normalize_or_zero().to_array();
        }
    }

    fn finish(self) -> GeneratorResult<Mesh> {
        Mesh::new_with_attributes(
            self.positions,
            self.triangles,
            MeshAttributes {
                normals: self.normals,
                tex_coords_0: self.tex_coords,
                ..MeshAttributes::default()
            },
            self.materials,
        )
        .map_err(|error| GeneratorError::InvalidMesh(error.to_string()))
    }
}

fn validate_positive(parameter: &'static str, value: f32) -> GeneratorResult<()> {
    if !value.is_finite() {
        return Err(GeneratorError::NonFinite { parameter });
    }
    if value <= 0.0 {
        return Err(GeneratorError::InvalidRange {
            parameter,
            requirement: "greater than zero",
        });
    }
    Ok(())
}

fn validate_non_negative(parameter: &'static str, value: f32) -> GeneratorResult<()> {
    if !value.is_finite() {
        return Err(GeneratorError::NonFinite { parameter });
    }
    if value < 0.0 {
        return Err(GeneratorError::InvalidRange {
            parameter,
            requirement: "greater than or equal to zero",
        });
    }
    Ok(())
}

fn validate_segments(parameter: &'static str, actual: u32, minimum: u32) -> GeneratorResult<()> {
    if actual < minimum {
        return Err(GeneratorError::TooFewSegments {
            parameter,
            minimum,
            actual,
        });
    }
    Ok(())
}

fn checked_vertex_count(a: usize, b: usize) -> GeneratorResult<usize> {
    let requested = a.saturating_mul(b);
    if requested > MAX_GENERATED_VERTICES || requested > u32::MAX as usize {
        return Err(GeneratorError::AllocationTooLarge {
            requested,
            limit: MAX_GENERATED_VERTICES,
        });
    }
    Ok(requested)
}

fn checked_revolved_vertex_count(
    profile_points: usize,
    pole_count: usize,
    radial_segments: u32,
    cap_centers: usize,
) -> GeneratorResult<usize> {
    let ring_count = profile_points.saturating_sub(pole_count);
    let requested = ring_count
        .saturating_mul(radial_segments as usize)
        .saturating_add(pole_count)
        .saturating_add(cap_centers);
    if requested > MAX_GENERATED_VERTICES || requested > u32::MAX as usize {
        return Err(GeneratorError::AllocationTooLarge {
            requested,
            limit: MAX_GENERATED_VERTICES,
        });
    }
    Ok(requested)
}
