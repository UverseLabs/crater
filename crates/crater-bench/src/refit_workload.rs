//! Streaming, source-order-preserving input for stateful update/query comparisons.
//!
//! Deliberately separate from immutable-repeat benchmark sidecars. See
//! `benchmarks/reports/REFIT_COMPARISON_PROTOCOL.md` for timing and validation contracts.

use std::io::{self, Read, Seek, SeekFrom, Write};

use crater::{Mesh, Ray, RayHit, RayProjection, Vec3};
use sha2::{Digest, Sha256};

pub const INPUT_MAGIC: [u8; 8] = *b"BCREFIT1";
pub const OUTPUT_MAGIC: [u8; 8] = *b"BCRHIT01";
pub const MAX_FRAMES: u32 = 10_002;
const MAX_VERTICES: u32 = 16_777_216;
const MAX_TRIANGLES: u32 = 33_554_432;
const MAX_RAYS: u32 = 1_048_576;

fn invalid(message: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordedHit {
    pub hit: bool,
    pub distance: f32,
    pub position: [f32; 3],
}

impl From<Option<RayHit>> for RecordedHit {
    fn from(value: Option<RayHit>) -> Self {
        match value {
            Some(hit) => Self {
                hit: true,
                distance: hit.distance,
                position: hit.position.to_array(),
            },
            None => Self {
                hit: false,
                distance: 0.0,
                position: [0.0; 3],
            },
        }
    }
}

impl From<Option<RayProjection>> for RecordedHit {
    fn from(value: Option<RayProjection>) -> Self {
        match value {
            Some(hit) => Self {
                hit: true,
                distance: hit.distance,
                position: hit.position.to_array(),
            },
            None => Self {
                hit: false,
                distance: 0.0,
                position: [0.0; 3],
            },
        }
    }
}

impl RecordedHit {
    fn validate(self) -> io::Result<()> {
        if !self.distance.is_finite()
            || self.distance < 0.0
            || !self.position.iter().all(|value| value.is_finite())
        {
            return Err(invalid("non-finite or negative ray output"));
        }
        if !self.hit && (self.distance.to_bits() != 0 || self.position.map(f32::to_bits) != [0; 3])
        {
            return Err(invalid(
                "miss output must use canonical positive-zero payload",
            ));
        }
        Ok(())
    }
}

pub struct WorkloadReader<R> {
    input: R,
    remaining: u64,
    digest: Sha256,
    pub mesh: Mesh,
    pub rays: Vec<(Ray, f32)>,
    pub frame_count: u32,
    next_frame: u32,
    positions: Vec<[f32; 3]>,
    marks: Vec<u32>,
}

impl<R: Read + Seek> WorkloadReader<R> {
    pub fn new(mut input: R) -> io::Result<Self> {
        let length = input.seek(SeekFrom::End(0))?;
        input.seek(SeekFrom::Start(0))?;
        let mut header = [0; 24];
        input.read_exact(&mut header)?;
        if header[..8] != INPUT_MAGIC {
            return Err(invalid("bad refit workload magic"));
        }
        let count = |offset| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
        let vertices = count(8);
        let triangles = count(12);
        let rays = count(16);
        let frames = count(20);
        if vertices == 0
            || vertices > MAX_VERTICES
            || triangles == 0
            || triangles > MAX_TRIANGLES
            || rays == 0
            || rays > MAX_RAYS
            || !(3..=MAX_FRAMES).contains(&frames)
        {
            return Err(invalid("refit workload count outside protocol limits"));
        }
        // Check file length before any count-derived allocation. Every frame
        // contains at least one edit (4-byte count plus one 16-byte record).
        let minimum = 24
            + u64::from(vertices) * 12
            + u64::from(triangles) * 12
            + u64::from(rays) * 28
            + u64::from(frames) * 20;
        if length < minimum {
            return Err(invalid("truncated refit workload payload"));
        }
        let mut digest = Sha256::new();
        digest.update(header);
        let mut decoder = Decoder {
            input: &mut input,
            remaining: length - 24,
            digest: &mut digest,
        };
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(vertices as usize)
            .map_err(invalid)?;
        for _ in 0..vertices {
            positions.push(decoder.xyz()?);
        }
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(triangles as usize)
            .map_err(invalid)?;
        for _ in 0..triangles {
            let face = [decoder.u32()?, decoder.u32()?, decoder.u32()?];
            if face.iter().any(|&id| id >= vertices) {
                return Err(invalid("triangle index out of range"));
            }
            indices.push(face);
        }
        let mut queries = Vec::new();
        queries.try_reserve_exact(rays as usize).map_err(invalid)?;
        for _ in 0..rays {
            let origin = decoder.xyz()?;
            let direction = decoder.xyz()?;
            let max_distance = decoder.f32()?;
            if max_distance <= 0.0 {
                return Err(invalid("ray bound must be positive"));
            }
            let ray = Ray::from_normalized(Vec3::from(origin), Vec3::from(direction))
                .map_err(|e| invalid(e.to_string()))?;
            queries.push((ray, max_distance));
        }
        // MeshLib's native batch has one common bound. Make that a common
        // input contract, rather than silently changing bounds in one adapter.
        if queries
            .iter()
            .any(|query| query.1.to_bits() != queries[0].1.to_bits())
        {
            return Err(invalid(
                "all rays must have the same exact maximum distance",
            ));
        }
        let remaining = decoder.remaining;
        let mesh = Mesh::new(positions.clone(), indices).map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            input,
            remaining,
            digest,
            mesh,
            rays: queries,
            frame_count: frames,
            next_frame: 0,
            marks: vec![0; vertices as usize],
            positions,
        })
    }

    /// Decode and validate the next immutable input record, outside timed work.
    /// This does not update the benchmark's native mesh or acceleration.
    pub fn next_updates(&mut self, updates: &mut Vec<(u32, [f32; 3])>) -> io::Result<bool> {
        if self.next_frame == self.frame_count {
            return Ok(false);
        }
        let mut decoder = Decoder {
            input: &mut self.input,
            remaining: self.remaining,
            digest: &mut self.digest,
        };
        let count = decoder.u32()?;
        if count == 0 || count as usize > self.positions.len() {
            return Err(invalid("invalid frame edit count"));
        }
        let required =
            u64::from(count) * 16 + u64::from(self.frame_count - self.next_frame - 1) * 20;
        if required > decoder.remaining {
            return Err(invalid("truncated frame edits"));
        }
        updates.clear();
        updates.try_reserve(count as usize).map_err(invalid)?;
        let epoch = self.next_frame + 1;
        for _ in 0..count {
            let vertex = decoder.u32()?;
            let position = decoder.xyz()?;
            if vertex as usize >= self.positions.len() {
                return Err(invalid("updated vertex out of range"));
            }
            if self.marks[vertex as usize] == epoch {
                return Err(invalid("duplicate vertex update in frame"));
            }
            // Signed-zero-only edits are not genuine movement, even though
            // their input bits remain preserved for source hashing.
            if self.positions[vertex as usize] == position {
                return Err(invalid("moving workload contains a no-op vertex update"));
            }
            self.marks[vertex as usize] = epoch;
            updates.push((vertex, position));
        }
        for &(vertex, position) in updates.iter() {
            self.positions[vertex as usize] = position;
        }
        self.remaining = decoder.remaining;
        self.next_frame += 1;
        Ok(true)
    }

    /// Require every declared frame and byte, then return the exact input hash.
    pub fn finish(self) -> io::Result<String> {
        if self.next_frame != self.frame_count || self.remaining != 0 {
            return Err(invalid("unconsumed frames or trailing workload bytes"));
        }
        Ok(format!("{:x}", self.digest.finalize()))
    }
}

struct Decoder<'a, R> {
    input: &'a mut R,
    remaining: u64,
    digest: &'a mut Sha256,
}
impl<R: Read> Decoder<'_, R> {
    fn u32(&mut self) -> io::Result<u32> {
        if self.remaining < 4 {
            return Err(invalid("truncated workload word"));
        }
        let mut bytes = [0; 4];
        self.input.read_exact(&mut bytes)?;
        self.digest.update(bytes);
        self.remaining -= 4;
        Ok(u32::from_le_bytes(bytes))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let value = f32::from_bits(self.u32()?);
        if !value.is_finite() {
            return Err(invalid("non-finite workload coordinate"));
        }
        Ok(value)
    }
    fn xyz(&mut self) -> io::Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
}

/// Shared producer; values are serialized once, never independently regenerated
/// by timed Rust/C++ consumers. All consumers validate the stream on replay.
pub fn write_input_header(
    mut output: impl Write,
    mesh: &Mesh,
    rays: &[(Ray, f32)],
    frames: u32,
) -> io::Result<()> {
    if !(3..=MAX_FRAMES).contains(&frames) {
        return Err(invalid("invalid frame count"));
    }
    output.write_all(&INPUT_MAGIC)?;
    for count in [
        mesh.vertex_count(),
        mesh.triangle_count(),
        rays.len(),
        frames as usize,
    ] {
        output.write_all(&u32::try_from(count).map_err(invalid)?.to_le_bytes())?;
    }
    for vertex in mesh.vertices() {
        write_floats(&mut output, vertex)?;
    }
    for triangle in mesh.triangles() {
        for id in triangle {
            output.write_all(&id.to_le_bytes())?;
        }
    }
    for &(ray, bound) in rays {
        write_floats(&mut output, &ray.origin().to_array())?;
        write_floats(&mut output, &ray.direction().to_array())?;
        write_floats(&mut output, &[bound])?;
    }
    Ok(())
}

pub fn write_updates(mut output: impl Write, updates: &[(u32, [f32; 3])]) -> io::Result<()> {
    output.write_all(&u32::try_from(updates.len()).map_err(invalid)?.to_le_bytes())?;
    for &(id, position) in updates {
        output.write_all(&id.to_le_bytes())?;
        write_floats(&mut output, &position)?;
    }
    Ok(())
}

fn write_floats(output: &mut impl Write, values: &[f32]) -> io::Result<()> {
    for value in values {
        output.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

pub struct HitWriter<W> {
    output: W,
    frames: u32,
    rays: u32,
    next: u32,
    digest: Sha256,
}
impl<W: Write> HitWriter<W> {
    pub fn new(output: W, frames: u32, rays: u32) -> io::Result<Self> {
        if !(3..=MAX_FRAMES).contains(&frames) || rays == 0 || rays > MAX_RAYS {
            return Err(invalid("invalid output dimensions"));
        }
        let mut this = Self {
            output,
            frames,
            rays,
            next: 0,
            digest: Sha256::new(),
        };
        this.bytes(&OUTPUT_MAGIC)?;
        this.bytes(&frames.to_le_bytes())?;
        this.bytes(&rays.to_le_bytes())?;
        Ok(this)
    }
    fn bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.output.write_all(bytes)?;
        self.digest.update(bytes);
        Ok(())
    }
    pub fn frame(&mut self, hits: &[RecordedHit]) -> io::Result<()> {
        if self.next >= self.frames || hits.len() != self.rays as usize {
            return Err(invalid("output frame count/order mismatch"));
        }
        for &hit in hits {
            hit.validate()?;
        }
        self.bytes(&self.next.to_le_bytes())?;
        for hit in hits {
            self.bytes(&u32::from(hit.hit).to_le_bytes())?;
            for value in std::iter::once(hit.distance).chain(hit.position) {
                self.bytes(&value.to_le_bytes())?;
            }
        }
        self.next += 1;
        Ok(())
    }
    pub fn finish(mut self) -> io::Result<String> {
        if self.next != self.frames {
            return Err(invalid("missing output frames"));
        }
        self.output.flush()?;
        Ok(format!("{:x}", self.digest.finalize()))
    }
}

pub struct HitReader<R> {
    input: R,
    pub frames: u32,
    pub rays: u32,
    next: u32,
}
impl<R: Read> HitReader<R> {
    pub fn new(mut input: R) -> io::Result<Self> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if magic != OUTPUT_MAGIC {
            return Err(invalid("bad hit-stream magic"));
        }
        let frames = read_word(&mut input)?;
        let rays = read_word(&mut input)?;
        if !(3..=MAX_FRAMES).contains(&frames) || rays == 0 || rays > MAX_RAYS {
            return Err(invalid("invalid hit-stream dimensions"));
        }
        Ok(Self {
            input,
            frames,
            rays,
            next: 0,
        })
    }
    pub fn frame(&mut self, hits: &mut Vec<RecordedHit>) -> io::Result<bool> {
        if self.next == self.frames {
            return Ok(false);
        }
        if read_word(&mut self.input)? != self.next {
            return Err(invalid("wrong hit-stream frame index"));
        }
        hits.clear();
        hits.try_reserve(self.rays as usize).map_err(invalid)?;
        for _ in 0..self.rays {
            let present = read_word(&mut self.input)?;
            if present > 1 {
                return Err(invalid("invalid hit flag"));
            }
            let distance = f32::from_bits(read_word(&mut self.input)?);
            let position = [
                f32::from_bits(read_word(&mut self.input)?),
                f32::from_bits(read_word(&mut self.input)?),
                f32::from_bits(read_word(&mut self.input)?),
            ];
            let hit = RecordedHit {
                hit: present != 0,
                distance,
                position,
            };
            hit.validate()?;
            hits.push(hit);
        }
        self.next += 1;
        Ok(true)
    }
    pub fn finish(mut self) -> io::Result<()> {
        let mut extra = [0];
        if self.next != self.frames || self.input.read(&mut extra)? != 0 {
            return Err(invalid("missing or trailing output records"));
        }
        Ok(())
    }
}
fn read_word(input: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}
