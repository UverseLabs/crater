//! Correctness-only OFI1 producer for independent positive closed components.
//! The fixture admission policy below is not a limit of PhotonMesh's public API.
//! Embedding/self-intersection certification belongs to the external frozen-
//! shape oracle; the producer checks indexed topology and nonzero volume only.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crater::{
    Mesh, MeshAttributes, NonManifoldEdgePolicy, OrientationEdge, OrientationOptions,
    OrientationResult, orient_mesh,
};
use serde_json::{Value, json};

const SCHEMA: &str = "photonmesh-orientation-poscomp-output-1";
const MAXIMUM_BYTES: u64 = 16 * 1024 * 1024;

struct Reader {
    bytes: Vec<u8>,
    offset: usize,
}

impl Reader {
    fn word(&mut self) -> Result<u32, String> {
        let end = self.offset.checked_add(4).ok_or("OFI1 offset overflow")?;
        let value = self.bytes.get(self.offset..end).ok_or("truncated OFI1")?;
        self.offset = end;
        Ok(u32::from_le_bytes(value.try_into().expect("four bytes")))
    }

    fn number(&mut self) -> Result<f32, String> {
        let value = f32::from_bits(self.word()?);
        if !value.is_finite() {
            return Err("nonfinite OFI1 coordinate or attribute".into());
        }
        Ok(value)
    }

    fn channel<const WIDTH: usize>(&mut self, count: usize) -> Result<Vec<[f32; WIDTH]>, String> {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = [0.0; WIDTH];
            for coordinate in &mut row {
                *coordinate = self.number()?;
            }
            values.push(row);
        }
        Ok(values)
    }
}

pub(crate) struct Fixture {
    pub(crate) vertices: Vec<[f32; 3]>,
    pub(crate) triangles: Vec<[u32; 3]>,
    pub(crate) attributes: MeshAttributes,
    pub(crate) materials: Option<Vec<u32>>,
}

pub(crate) fn read_fixture(path: &Path) -> Result<Fixture, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|error| error.to_string())?
        .take(MAXIMUM_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() < 16 || bytes.len() as u64 > MAXIMUM_BYTES {
        return Err("OFI1 size outside 16-byte header / 16MiB bounds".into());
    }
    let mut read = Reader { bytes, offset: 0 };
    if read.word()? != u32::from_le_bytes(*b"OFI1") {
        return Err("not OFI1".into());
    }
    let vertex_count = read.word()? as usize;
    let triangle_count = read.word()? as usize;
    let mask = read.word()?;
    if !(1..=50_000).contains(&vertex_count)
        || !(1..=100_000).contains(&triangle_count)
        || mask > 31
    {
        return Err("OFI1 resource or header bounds".into());
    }
    let vertex_width = 3_usize
        + if mask & 1 != 0 { 3 } else { 0 }
        + if mask & 2 != 0 { 4 } else { 0 }
        + if mask & 4 != 0 { 2 } else { 0 }
        + if mask & 8 != 0 { 4 } else { 0 };
    let triangle_width = if mask & 16 != 0 { 4_usize } else { 3 };
    let expected_bytes = vertex_count
        .checked_mul(vertex_width)
        .and_then(|vertex_words| {
            triangle_count
                .checked_mul(triangle_width)
                .and_then(|triangle_words| vertex_words.checked_add(triangle_words))
        })
        .and_then(|words| words.checked_mul(4))
        .and_then(|payload| payload.checked_add(16))
        .ok_or("OFI1 expected size overflow")?;
    // No geometry, payload, or topology arrays are allocated until the entire
    // exact encoded length has been checked against the bounded header.
    if expected_bytes != read.bytes.len() {
        return Err("OFI1 exact size mismatch: truncated or trailing payload".into());
    }
    let vertices = read.channel::<3>(vertex_count)?;
    let mut triangles = Vec::with_capacity(triangle_count);
    for _ in 0..triangle_count {
        let face = [read.word()?, read.word()?, read.word()?];
        if face.iter().any(|&vertex| vertex as usize >= vertex_count) {
            return Err("invalid OFI1 face index".into());
        }
        triangles.push(face);
    }
    let attributes = MeshAttributes {
        normals: if mask & 1 != 0 {
            Some(read.channel::<3>(vertex_count)?)
        } else {
            None
        },
        tangents: if mask & 2 != 0 {
            Some(read.channel::<4>(vertex_count)?)
        } else {
            None
        },
        tex_coords_0: if mask & 4 != 0 {
            Some(read.channel::<2>(vertex_count)?)
        } else {
            None
        },
        colors_0: if mask & 8 != 0 {
            Some(read.channel::<4>(vertex_count)?)
        } else {
            None
        },
    };
    let materials = if mask & 16 != 0 {
        let mut materials = Vec::with_capacity(triangle_count);
        for _ in 0..triangle_count {
            materials.push(read.word()?);
        }
        Some(materials)
    } else {
        None
    };
    if read.offset != read.bytes.len() {
        return Err("trailing OFI1 bytes".into());
    }
    Ok(Fixture {
        vertices,
        triangles,
        attributes,
        materials,
    })
}

// Exact arithmetic used only by untimed admission. Every finite f32 coordinate
// is an integer in units of 2^-149, with magnitude <2^277. Differences use at
// most 278 bits. Even the conservative six-product anchored determinant bound
// plus 100000 accumulated faces stays below 2^854, leaving ample margin in
// 1024 bits. Every carry/shift/product is nevertheless checked; overflow is an
// internal error, never a silent wraparound or an out-of-contract verdict.
const EXACT_LIMBS: usize = 16;
type ExactResult<T> = Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactInt {
    negative: bool,
    magnitude: [u64; EXACT_LIMBS],
}

impl ExactInt {
    const ZERO: Self = Self {
        negative: false,
        magnitude: [0; EXACT_LIMBS],
    };

    fn unsigned(value: u64) -> Self {
        let mut result = Self::ZERO;
        result.magnitude[0] = value;
        result
    }

    fn from_f32(value: f32) -> ExactResult<Self> {
        let bits = value.to_bits();
        let exponent = (bits >> 23) & 255;
        if exponent == 255 {
            return Err("nonfinite coordinate passed to exact admission");
        }
        let fraction = bits & 0x007f_ffff;
        let significand = if exponent == 0 {
            fraction
        } else {
            fraction | 0x0080_0000
        };
        let mut result = Self::unsigned(u64::from(significand))
            .checked_shl(exponent.saturating_sub(1) as usize)?;
        result.negative = bits >> 31 != 0 && !result.is_zero();
        Ok(result)
    }

    fn is_zero(&self) -> bool {
        self.magnitude.iter().all(|&word| word == 0)
    }

    fn negated(mut self) -> Self {
        if !self.is_zero() {
            self.negative = !self.negative;
        }
        self
    }

    fn magnitude_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.magnitude
            .iter()
            .rev()
            .cmp(other.magnitude.iter().rev())
    }

    fn checked_add(&self, other: &Self) -> ExactResult<Self> {
        if self.negative == other.negative {
            let mut result = Self::ZERO;
            let mut carry = 0_u128;
            for (index, word) in result.magnitude.iter_mut().enumerate() {
                let total =
                    u128::from(self.magnitude[index]) + u128::from(other.magnitude[index]) + carry;
                *word = total as u64;
                carry = total >> 64;
            }
            if carry != 0 {
                return Err("1024-bit exact addition overflow");
            }
            result.negative = self.negative && !result.is_zero();
            return Ok(result);
        }
        let (larger, smaller) = match self.magnitude_cmp(other) {
            std::cmp::Ordering::Equal => return Ok(Self::ZERO),
            std::cmp::Ordering::Greater => (self, other),
            std::cmp::Ordering::Less => (other, self),
        };
        let mut result = Self::ZERO;
        let mut borrow = false;
        for (index, word) in result.magnitude.iter_mut().enumerate() {
            let (first, first_borrow) =
                larger.magnitude[index].overflowing_sub(smaller.magnitude[index]);
            let (second, second_borrow) = first.overflowing_sub(u64::from(borrow));
            *word = second;
            borrow = first_borrow || second_borrow;
        }
        if borrow {
            return Err("1024-bit exact magnitude subtraction underflow");
        }
        result.negative = larger.negative && !result.is_zero();
        Ok(result)
    }

    fn checked_sub(&self, other: &Self) -> ExactResult<Self> {
        self.checked_add(&other.negated())
    }

    fn checked_mul(&self, other: &Self) -> ExactResult<Self> {
        let mut result = Self::ZERO;
        for left in 0..EXACT_LIMBS {
            let a = self.magnitude[left];
            if a == 0 {
                continue;
            }
            if other.magnitude[EXACT_LIMBS - left..]
                .iter()
                .any(|&word| word != 0)
            {
                return Err("1024-bit exact multiplication overflow");
            }
            let mut carry = 0_u128;
            for right in 0..EXACT_LIMBS - left {
                let slot = left + right;
                // Maximum product + stored limb + carry is 2^128-1,
                // so this intermediate itself cannot overflow u128.
                let total = u128::from(a) * u128::from(other.magnitude[right])
                    + u128::from(result.magnitude[slot])
                    + carry;
                result.magnitude[slot] = total as u64;
                carry = total >> 64;
            }
            if carry != 0 {
                return Err("1024-bit exact multiplication overflow");
            }
        }
        result.negative = (self.negative ^ other.negative) && !result.is_zero();
        Ok(result)
    }

    fn checked_shl(&self, bits: usize) -> ExactResult<Self> {
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        if bits >= EXACT_LIMBS * 64 {
            return Err("1024-bit exact left shift overflow");
        }
        let words = bits / 64;
        let remainder = bits % 64;
        let mut result = Self::ZERO;
        for (index, &word) in self.magnitude.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let destination = index + words;
            if destination >= EXACT_LIMBS {
                return Err("1024-bit exact left shift overflow");
            }
            result.magnitude[destination] |= word << remainder;
            if remainder != 0 {
                let high = word >> (64 - remainder);
                if high != 0 {
                    if destination + 1 >= EXACT_LIMBS {
                        return Err("1024-bit exact left shift overflow");
                    }
                    result.magnitude[destination + 1] |= high;
                }
            }
        }
        result.negative = self.negative;
        Ok(result)
    }
}

fn exact_delta(point: &[ExactInt; 3], reference: &[ExactInt; 3]) -> ExactResult<[ExactInt; 3]> {
    Ok([
        point[0].checked_sub(&reference[0])?,
        point[1].checked_sub(&reference[1])?,
        point[2].checked_sub(&reference[2])?,
    ])
}

fn exact_cross(a: &[ExactInt; 3], b: &[ExactInt; 3]) -> ExactResult<[ExactInt; 3]> {
    Ok([
        a[1].checked_mul(&b[2])?
            .checked_sub(&a[2].checked_mul(&b[1])?)?,
        a[2].checked_mul(&b[0])?
            .checked_sub(&a[0].checked_mul(&b[2])?)?,
        a[0].checked_mul(&b[1])?
            .checked_sub(&a[1].checked_mul(&b[0])?)?,
    ])
}

fn exact_triple(a: &[ExactInt; 3], b: &[ExactInt; 3], c: &[ExactInt; 3]) -> ExactResult<ExactInt> {
    let cross = exact_cross(b, c)?;
    a[0].checked_mul(&cross[0])?
        .checked_add(&a[1].checked_mul(&cross[1])?)?
        .checked_add(&a[2].checked_mul(&cross[2])?)
}

#[derive(Debug)]
pub(crate) enum DomainError {
    Outside(String),
    Arithmetic(&'static str),
}

impl From<String> for DomainError {
    fn from(message: String) -> Self {
        Self::Outside(message)
    }
}

impl From<&'static str> for DomainError {
    fn from(message: &'static str) -> Self {
        Self::Arithmetic(message)
    }
}

// Admission is intentionally separate from computation. It neither returns
// component signs nor passes precomputed orientation decisions to orient_mesh.
pub(crate) fn guard_fixture_domain(fixture: &Fixture) -> Result<(), DomainError> {
    let exact_vertices = fixture
        .vertices
        .iter()
        .map(|point| {
            Ok([
                ExactInt::from_f32(point[0])?,
                ExactInt::from_f32(point[1])?,
                ExactInt::from_f32(point[2])?,
            ])
        })
        .collect::<ExactResult<Vec<_>>>()?;
    let mut distinct_faces = BTreeSet::new();
    let mut incidence: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    let mut vertex_faces = vec![Vec::new(); fixture.vertices.len()];
    for (source, &face) in fixture.triangles.iter().enumerate() {
        let [a, b, c] = face;
        if a == b || b == c || c == a {
            return Err(format!(
                "repeated-index face {source} is outside the positive-component contract"
            )
            .into());
        }
        let mut key = face;
        key.sort_unstable();
        if !distinct_faces.insert(key) {
            return Err(format!(
                "duplicate face {source} is outside the positive-component contract"
            )
            .into());
        }
        let reference = &exact_vertices[a as usize];
        let normal = exact_cross(
            &exact_delta(&exact_vertices[b as usize], reference)?,
            &exact_delta(&exact_vertices[c as usize], reference)?,
        )?;
        if normal.iter().all(ExactInt::is_zero) {
            return Err(format!(
                "zero-area face {source} is outside the positive-component contract"
            )
            .into());
        }
        for vertex in face {
            vertex_faces[vertex as usize].push(source);
        }
        for (from, to) in [(a, b), (b, c), (c, a)] {
            incidence
                .entry((from.min(to), from.max(to)))
                .or_default()
                .push((source, from < to));
        }
    }
    let mut adjacency = vec![Vec::new(); fixture.triangles.len()];
    for (edge, uses) in &incidence {
        if uses.len() != 2 || uses[0].1 == uses[1].1 {
            return Err(
                format!("edge {edge:?} is open, non-manifold, or inconsistently wound").into(),
            );
        }
        adjacency[uses[0].0].push(uses[1].0);
        adjacency[uses[1].0].push(uses[0].0);
    }
    let mut face_components = vec![usize::MAX; fixture.triangles.len()];
    let mut component_count = 0;
    for first in 0..fixture.triangles.len() {
        if face_components[first] != usize::MAX {
            continue;
        }
        face_components[first] = component_count;
        let mut members = vec![first];
        let mut cursor = 0;
        while cursor < members.len() {
            for &neighbor in &adjacency[members[cursor]] {
                if face_components[neighbor] == usize::MAX {
                    face_components[neighbor] = component_count;
                    members.push(neighbor);
                }
            }
            cursor += 1;
        }
        members.sort_unstable();
        let first_vertex = fixture.triangles[first][0] as usize;
        let reference = &exact_vertices[first_vertex];
        let mut six_volume = ExactInt::ZERO;
        for &source in &members {
            let [a, b, c] = fixture.triangles[source];
            let term = exact_triple(
                &exact_delta(&exact_vertices[a as usize], reference)?,
                &exact_delta(&exact_vertices[b as usize], reference)?,
                &exact_delta(&exact_vertices[c as usize], reference)?,
            )?;
            six_volume = six_volume.checked_add(&term)?;
        }
        if six_volume.is_zero() {
            return Err(format!("component {component_count} has exact zero signed volume").into());
        }
        component_count += 1;
    }
    // A closed edge-manifold soup can still have a pinched vertex or shells
    // sharing an indexed vertex. Verify one connected incident-face fan per
    // vertex. With exactly two opposite uses per edge, that fan is a cycle.
    let mut fan_marks = vec![usize::MAX; fixture.triangles.len()];
    let mut pending = Vec::new();
    for (vertex, faces) in vertex_faces.iter().enumerate() {
        let Some(&first) = faces.first() else {
            return Err(format!(
                "isolated vertex {vertex} is outside the positive-component contract"
            )
            .into());
        };
        let owner = face_components[first];
        if faces.iter().any(|&face| face_components[face] != owner) {
            return Err(format!(
                "vertex {vertex} is shared by separately edge-connected components"
            )
            .into());
        }
        pending.clear();
        pending.push(first);
        fan_marks[first] = vertex;
        let mut visited = 0;
        while let Some(face) = pending.pop() {
            visited += 1;
            for &neighbor in &adjacency[face] {
                if fan_marks[neighbor] != vertex
                    && fixture.triangles[neighbor].contains(&(vertex as u32))
                {
                    fan_marks[neighbor] = vertex;
                    pending.push(neighbor);
                }
            }
        }
        if visited != faces.len() {
            return Err(format!("vertex {vertex} has a disconnected incident-face fan").into());
        }
    }
    Ok(())
}

pub(crate) fn compute_fixture(fixture: &Fixture) -> Result<OrientationResult, String> {
    let source = Mesh::new_with_attributes(
        fixture.vertices.clone(),
        fixture.triangles.clone(),
        fixture.attributes.clone(),
        fixture.materials.clone(),
    )
    .map_err(|error| error.to_string())?;
    orient_mesh(
        &source,
        OrientationOptions {
            non_manifold_edges: NonManifoldEdgePolicy::Reject,
            ensure_positive_volume: true,
        },
    )
    .map_err(|error| error.to_string())
}

fn bits<const WIDTH: usize>(values: &[[f32; WIDTH]]) -> Vec<[u32; WIDTH]> {
    values.iter().map(|value| value.map(f32::to_bits)).collect()
}

fn channel_bits<const WIDTH: usize>(values: &Option<Vec<[f32; WIDTH]>>) -> Value
where
    [u32; WIDTH]: serde::Serialize,
{
    values
        .as_ref()
        .map_or(Value::Null, |values| json!(bits(values)))
}

fn edge_records(edges: &[OrientationEdge]) -> Vec<Value> {
    edges
        .iter()
        .map(|edge| {
            json!({
                "vertices": edge.vertices,
                "incident_triangles": edge.incident_triangles,
            })
        })
        .collect()
}

fn base_output(status: &str, message: Option<&str>) -> Value {
    json!({
        "schema": SCHEMA,
        "library": "photonmesh",
        "status": status,
        "timed": false,
        "mesh": null,
        "report": null,
        "native_components": null,
        "source_state": env!("CRATER_BINARY_SOURCE_STATE"),
        "message": message,
    })
}

pub(crate) fn result_json(result: &OrientationResult) -> Value {
    let mut output = base_output("ok", None);
    let attributes = result.mesh.attributes();
    output["mesh"] = json!({
        "vertices": bits(result.mesh.vertices()),
        "triangles": result.mesh.triangles(),
        "attributes": {
            "normals": channel_bits(&attributes.normals),
            "tangents": channel_bits(&attributes.tangents),
            "tex_coords_0": channel_bits(&attributes.tex_coords_0),
            "colors_0": channel_bits(&attributes.colors_0),
        },
        "materials": result.mesh.triangle_materials(),
    });
    let report = &result.report;
    let provenance: Vec<Value> = report
        .provenance
        .iter()
        .map(|face| {
            json!({
                "source_triangle": face.source_triangle,
                "region": face.region,
                "flipped": face.flipped,
            })
        })
        .collect();
    let regions: Vec<Value> = report
        .regions
        .iter()
        .map(|region| {
            json!({
                "region": region.region,
                "first_source_triangle": region.first_source_triangle,
                "triangle_count": region.triangle_count,
                "flipped_triangle_count": region.flipped_triangle_count,
                "boundary_edge_count": region.boundary_edge_count,
                "blocked_non_manifold_edge_count": region.blocked_non_manifold_edge_count,
                "blocked_degenerate_edge_count": region.blocked_degenerate_edge_count,
                "degenerate_triangle_count": region.degenerate_triangle_count,
                "constraint_conflict_count": region.constraint_conflict_count,
                "signed_volume_before": region.signed_volume_before,
                "signed_volume_consistent": region.signed_volume_consistent,
                "signed_volume_after": region.signed_volume_after,
                "positive_orientation": format!("{:?}", region.positive_orientation),
            })
        })
        .collect();
    let conflicts: Vec<Value> = report
        .orientation_conflicts
        .iter()
        .map(|conflict| {
            json!({
                "edge": conflict.edge,
                "incident_triangles": conflict.incident_triangles,
            })
        })
        .collect();
    output["report"] = json!({
        "triangle_count": report.triangle_count,
        "region_count": report.region_count,
        "flipped_triangles": report.flipped_triangles,
        "provenance": provenance,
        "regions": regions,
        "boundary_edges": edge_records(&report.boundary_edges),
        "blocked_non_manifold_edges": edge_records(&report.blocked_non_manifold_edges),
        "blocked_degenerate_edges": edge_records(&report.blocked_degenerate_edges),
        "orientation_conflicts": conflicts,
        "degenerate_triangles": report.degenerate_triangles,
    });
    output
}

fn run() -> Result<Value, String> {
    let arguments: Vec<_> = std::env::args_os().collect();
    if arguments.len() != 2 {
        return Err("usage: orientation-poscomp-probe INPUT.ofi".into());
    }
    let fixture = read_fixture(Path::new(&arguments[1]))?;
    match guard_fixture_domain(&fixture) {
        Ok(()) => {}
        Err(DomainError::Outside(message)) => {
            return Ok(base_output("out-of-contract", Some(&message)));
        }
        Err(DomainError::Arithmetic(message)) => return Err(message.to_owned()),
    }
    compute_fixture(&fixture).map(|result| result_json(&result))
}

fn main() {
    match run() {
        Ok(output) => println!("{output}"),
        Err(message) => {
            println!("{}", base_output("error", Some(&message)));
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod exact_admission_tests {
    use super::*;

    fn from_i128_reference(value: i128) -> ExactInt {
        let magnitude = value.unsigned_abs();
        let mut words = [0; EXACT_LIMBS];
        words[0] = magnitude as u64;
        words[1] = (magnitude >> 64) as u64;
        ExactInt {
            negative: value < 0,
            magnitude: words,
        }
    }

    fn exact_point(point: [f32; 3]) -> [ExactInt; 3] {
        point.map(|coordinate| ExactInt::from_f32(coordinate).unwrap())
    }

    fn tetrahedron_fixture(vertices: [[f32; 3]; 4]) -> Fixture {
        Fixture {
            vertices: vertices.to_vec(),
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            attributes: MeshAttributes::default(),
            materials: None,
        }
    }

    #[test]
    fn finite_f32_units_decode_exactly_and_arithmetic_zero_is_unsigned() {
        assert_eq!(ExactInt::from_f32(0.0).unwrap(), ExactInt::ZERO);
        assert_eq!(ExactInt::from_f32(-0.0).unwrap(), ExactInt::ZERO);
        assert_eq!(ExactInt::ZERO.negated(), ExactInt::ZERO);
        assert_eq!(
            ExactInt::from_f32(f32::from_bits(1)).unwrap(),
            ExactInt::unsigned(1)
        );
        assert_eq!(
            ExactInt::from_f32(-f32::from_bits(1)).unwrap(),
            ExactInt::unsigned(1).negated()
        );
        assert_eq!(
            ExactInt::from_f32(f32::from_bits(0x007f_ffff)).unwrap(),
            ExactInt::unsigned(0x007f_ffff)
        );
        assert_eq!(
            ExactInt::from_f32(f32::MIN_POSITIVE).unwrap(),
            ExactInt::unsigned(0x0080_0000)
        );
        let mut one_units = ExactInt::ZERO;
        one_units.magnitude[2] = 1 << 21;
        assert_eq!(ExactInt::from_f32(1.0).unwrap(), one_units);
        assert_eq!(ExactInt::from_f32(-1.0).unwrap(), one_units.negated());
        let mut maximum_units = ExactInt::ZERO;
        maximum_units.magnitude[3] = 0xe000_0000_0000_0000;
        maximum_units.magnitude[4] = 0x001f_ffff;
        assert_eq!(ExactInt::from_f32(f32::MAX).unwrap(), maximum_units);
        assert_eq!(
            ExactInt::from_f32(f32::MIN).unwrap(),
            maximum_units.negated()
        );
        for value in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7f80_0001),
        ] {
            assert!(ExactInt::from_f32(value).is_err());
        }
    }

    #[test]
    fn signed_arithmetic_matches_independent_i128_on_complete_small_cross_product() {
        let values = [
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            -i128::from(u32::MAX),
            -1,
            0,
            1,
            i128::from(u32::MAX),
            i128::from(i64::MAX),
        ];
        for left in values {
            for right in values {
                let a = from_i128_reference(left);
                let b = from_i128_reference(right);
                assert_eq!(
                    a.checked_add(&b).unwrap(),
                    from_i128_reference(left + right)
                );
                assert_eq!(
                    a.checked_sub(&b).unwrap(),
                    from_i128_reference(left - right)
                );
                assert_eq!(
                    a.checked_mul(&b).unwrap(),
                    from_i128_reference(left * right)
                );
            }
        }
    }

    #[test]
    fn carries_borrows_cancellation_and_all_limb_addition_overflow_are_checked() {
        let maximum = ExactInt {
            negative: false,
            magnitude: [u64::MAX; EXACT_LIMBS],
        };
        let one = ExactInt::unsigned(1);
        assert!(maximum.checked_add(&one).is_err());
        assert!(maximum.negated().checked_sub(&one).is_err());
        let mut below_maximum = maximum;
        below_maximum.magnitude[0] -= 1;
        assert_eq!(maximum.checked_sub(&one).unwrap(), below_maximum);
        assert_eq!(
            maximum.negated().checked_add(&one).unwrap(),
            below_maximum.negated()
        );
        assert_eq!(
            maximum.checked_add(&maximum.negated()).unwrap(),
            ExactInt::ZERO
        );
        assert_eq!(one.checked_sub(&one).unwrap(), ExactInt::ZERO);
        let mut top_word = ExactInt::ZERO;
        top_word.magnitude[EXACT_LIMBS - 1] = 1;
        let mut borrowed = ExactInt {
            negative: false,
            magnitude: [u64::MAX; EXACT_LIMBS],
        };
        borrowed.magnitude[EXACT_LIMBS - 1] = 0;
        assert_eq!(top_word.checked_sub(&one).unwrap(), borrowed);
        assert_eq!(borrowed.checked_add(&one).unwrap(), top_word);
        let high = one.checked_shl(850).unwrap();
        assert_eq!(
            high.checked_add(&one).unwrap().checked_sub(&high).unwrap(),
            one
        );
        assert_eq!(
            one.checked_sub(&high).unwrap().checked_add(&high).unwrap(),
            one
        );
    }

    #[test]
    fn multiplication_retains_every_carry_and_rejects_discarded_high_products() {
        // (2^512 - 1)^2 = 2^1024 - 2^513 + 1. The explicit limb
        // expectation exercises carries across the complete result width.
        let mut input = ExactInt::ZERO;
        input.magnitude[..8].fill(u64::MAX);
        let mut expected = ExactInt::ZERO;
        expected.magnitude[0] = 1;
        expected.magnitude[8] = u64::MAX - 1;
        expected.magnitude[9..].fill(u64::MAX);
        assert_eq!(input.checked_mul(&input).unwrap(), expected);
        assert_eq!(
            input.negated().checked_mul(&input).unwrap(),
            expected.negated()
        );
        assert_eq!(
            input.negated().checked_mul(&input.negated()).unwrap(),
            expected
        );
        let maximum = ExactInt {
            negative: false,
            magnitude: [u64::MAX; EXACT_LIMBS],
        };
        assert_eq!(
            maximum.checked_mul(&ExactInt::unsigned(1)).unwrap(),
            maximum
        );
        assert_eq!(
            maximum.checked_mul(&ExactInt::ZERO).unwrap(),
            ExactInt::ZERO
        );
        assert!(maximum.checked_mul(&ExactInt::unsigned(2)).is_err());
        assert!(maximum.checked_mul(&maximum).is_err());
        let half = ExactInt::unsigned(1).checked_shl(512).unwrap();
        let lower = ExactInt::unsigned(1).checked_shl(511).unwrap();
        let top = ExactInt::unsigned(1).checked_shl(1023).unwrap();
        assert_eq!(half.checked_mul(&lower).unwrap(), top);
        assert!(half.checked_mul(&half).is_err());
        assert!(top.checked_mul(&ExactInt::unsigned(2)).is_err());
    }

    #[test]
    fn shifts_cross_limb_boundaries_preserve_sign_and_check_every_overflow() {
        let input = ExactInt::unsigned(0x8000_0000_0000_0001);
        let mut expected = ExactInt::ZERO;
        expected.magnitude[0] = 2;
        expected.magnitude[1] = 1;
        assert_eq!(input.checked_shl(1).unwrap(), expected);
        assert_eq!(input.negated().checked_shl(1).unwrap(), expected.negated());
        expected.magnitude[0] = 0x8000_0000_0000_0000;
        expected.magnitude[1] = 0x4000_0000_0000_0000;
        assert_eq!(input.checked_shl(63).unwrap(), expected);
        let mut whole_word = ExactInt::ZERO;
        whole_word.magnitude[1] = input.magnitude[0];
        assert_eq!(input.checked_shl(64).unwrap(), whole_word);
        assert_eq!(input.checked_shl(0).unwrap(), input);
        let mut top = ExactInt::ZERO;
        top.magnitude[15] = 1 << 63;
        assert_eq!(ExactInt::unsigned(1).checked_shl(1023).unwrap(), top);
        assert!(top.checked_shl(1).is_err());
        assert!(input.checked_shl(1024).is_err());
        assert!(input.checked_shl(usize::MAX).is_err());
        assert_eq!(
            ExactInt::ZERO.checked_shl(usize::MAX).unwrap(),
            ExactInt::ZERO
        );
    }

    #[test]
    fn nonzero_closed_tetrahedra_are_admitted_at_all_finite_f32_scales() {
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
            for sign in [1.0, -1.0] {
                let value = scale * sign;
                let fixture = tetrahedron_fixture([
                    [-0.0, 0.0, -0.0],
                    [value, 0.0, 0.0],
                    [0.0, value, 0.0],
                    [0.0, 0.0, value],
                ]);
                let original_bits: Vec<_> = fixture
                    .vertices
                    .iter()
                    .map(|point| point.map(f32::to_bits))
                    .collect();
                guard_fixture_domain(&fixture).unwrap();
                assert_eq!(
                    fixture
                        .vertices
                        .iter()
                        .map(|point| point.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    original_bits
                );
            }
        }
        let maximum = f32::MAX;
        let spanning = tetrahedron_fixture([
            [-maximum, -maximum, -maximum],
            [maximum, -maximum, -maximum],
            [-maximum, maximum, -maximum],
            [-maximum, -maximum, maximum],
        ]);
        guard_fixture_domain(&spanning).unwrap();
        let maximal_difference = ExactInt::from_f32(maximum)
            .unwrap()
            .checked_sub(&ExactInt::from_f32(-maximum).unwrap())
            .unwrap();
        let conservative_accumulator = maximal_difference
            .checked_mul(&maximal_difference)
            .unwrap()
            .checked_mul(&maximal_difference)
            .unwrap()
            .checked_mul(&ExactInt::unsigned(6 * 100_000))
            .unwrap();
        // Bounds apply to every partial sum as well as the final volume.
        assert!(
            conservative_accumulator.magnitude[14..]
                .iter()
                .all(|&word| word == 0)
        );
        assert_eq!(conservative_accumulator.magnitude[13] >> 22, 0);
    }

    #[test]
    fn exact_admission_retains_triangle_and_volume_lost_by_f64_cancellation() {
        let large = f32::from_bits(227 << 23); // Exactly 2^100.
        let fixture = tetrahedron_fixture([
            [large, large, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let a = fixture.vertices[0].map(f64::from);
        let b = fixture.vertices[1].map(f64::from);
        let c = fixture.vertices[2].map(f64::from);
        let rounded_cross_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        assert_eq!(
            rounded_cross_z, 0.0,
            "fixture must exercise lost f64 subtraction bits"
        );
        let a = exact_point(fixture.vertices[0]);
        let b = exact_point(fixture.vertices[1]);
        let c = exact_point(fixture.vertices[2]);
        let d = exact_point(fixture.vertices[3]);
        let ab = exact_delta(&b, &a).unwrap();
        let ac = exact_delta(&c, &a).unwrap();
        let ad = exact_delta(&d, &a).unwrap();
        let normal = exact_cross(&ab, &ac).unwrap();
        assert!(normal[0].is_zero() && normal[1].is_zero());
        assert_eq!(normal[2], ExactInt::unsigned(1).checked_shl(398).unwrap());
        assert_eq!(
            exact_triple(&ab, &ac, &ad).unwrap(),
            ExactInt::unsigned(1).checked_shl(547).unwrap()
        );
        guard_fixture_domain(&fixture).unwrap();
    }

    #[test]
    fn exact_collinearity_and_zero_volume_have_outside_domain_verdicts() {
        let large = f32::from_bits(227 << 23);
        let collinear = tetrahedron_fixture([
            [large, large, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert!(matches!(guard_fixture_domain(&collinear),
            Err(DomainError::Outside(message)) if message.contains("zero-area face")));
        let planar = tetrahedron_fixture([
            [0.0, 0.0, 0.0],
            [large, large, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);
        assert!(matches!(guard_fixture_domain(&planar),
            Err(DomainError::Outside(message)) if message.contains("exact zero signed volume")));
        let mut nonfinite = tetrahedron_fixture([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        nonfinite.vertices[0][0] = f32::INFINITY;
        // Parser rejects this first in production; direct helper misuse is an
        // arithmetic/internal error and must not masquerade as domain evidence.
        assert!(matches!(
            guard_fixture_domain(&nonfinite),
            Err(DomainError::Arithmetic(_))
        ));
    }
}
