//! Meshes and arrays in the GPU buffers of another program, in the layout that
//! it has.
use crater::gpu_share::{SharedBuffer, SharedEvent, SharedStage};
use crater::wgpu;

use super::{GpuArrays, GpuMeshEngine, Shader};
use crate::{Result, bad};

/// How the numbers of a row look there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 32 bits for each number.
    Words,
    /// 16 bits for each index, without gaps.
    Shorts,
    /// 8 bits for each part of a colour, from 0 to 1.
    Bytes,
}

/// Where another program has one array.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub buffer: SharedBuffer,
    /// Bytes from one row to the next. 0 when there are no gaps.
    pub stride: u32,
    pub format: Format,
}

/// The name of an array, the numbers in a row, and where it is.
pub type Place<'a> = (&'a str, u32, Rows);

/// An array, checked and in words.
struct Part<'a> {
    /// Its number in the list that came in.
    index: usize,
    name: &'a str,
    rows: usize,
    columns: u32,
    stride: u32,
    format: Format,
    start: u64,
}

impl Part<'_> {
    fn is_packed(&self) -> bool {
        self.format == Format::Words && self.stride == self.columns
    }
}

/// All arrays in one buffer of the other program.
struct Group<'a> {
    buffer: SharedBuffer,
    start: u64,
    end: u64,
    parts: Vec<Part<'a>>,
}

fn group<'a>(places: &[Place<'a>], count: impl Fn(&str) -> usize) -> Result<Vec<Group<'a>>> {
    let mut groups: Vec<Group> = Vec::new();
    for (index, &(name, columns, place)) in places.iter().enumerate() {
        let width = match place.format {
            Format::Words => columns * 4,
            Format::Shorts if name == "indices" => 2,
            Format::Shorts => return Err(bad(format!("{name} cannot have 16 bits"))),
            Format::Bytes if name == "colors" => 4,
            Format::Bytes => return Err(bad(format!("{name} cannot have 8 bits"))),
        };
        let stride = if place.stride == 0 {
            width
        } else {
            place.stride
        };
        let step = if place.format == Format::Shorts { 2 } else { 4 };
        if stride < width || !stride.is_multiple_of(step) || (step == 2 && stride != 2) {
            return Err(bad(format!(
                "{name} cannot have a stride of {stride} bytes"
            )));
        }
        if !place.buffer.offset.is_multiple_of(4) {
            return Err(bad(format!("the offset of {name} is not a multiple of 4")));
        }
        // Shorts are one number for each row.
        let (rows, columns) = match place.format {
            Format::Shorts => (count(name) * columns as usize, 1),
            _ => (count(name), columns),
        };
        if rows == 0 {
            continue;
        }
        let start = place.buffer.offset;
        let bytes = (rows as u64 - 1) * u64::from(stride) + u64::from(width);
        let end = start.checked_add(bytes.next_multiple_of(4));
        let end = end.ok_or_else(|| bad(format!("the offset of {name} is too large")))?;
        let part = Part {
            index,
            name,
            rows,
            columns,
            stride: stride / 4,
            format: place.format,
            start,
        };
        let same = |group: &&mut Group| group.buffer.raw == place.buffer.raw;
        match groups.iter_mut().find(same) {
            Some(group) => {
                group.start = group.start.min(start);
                group.end = group.end.max(end);
                group.parts.push(part);
            }
            None => groups.push(Group {
                buffer: place.buffer,
                start,
                end,
                parts: vec![part],
            }),
        }
    }
    for group in &mut groups {
        group.buffer.offset = group.start;
    }
    Ok(groups)
}

impl GpuMeshEngine {
    fn stages(&self, groups: &[Group]) -> Result<Vec<SharedStage>> {
        let limit = self.device.preview_device().limits();
        let limit = limit
            .max_storage_buffer_binding_size
            .min(limit.max_buffer_size);
        let stage = |group: &Group| {
            let bytes = group.end - group.start;
            if bytes > limit {
                return Err(bad(format!(
                    "a shared buffer has {bytes} bytes, but this GPU takes at most {limit}"
                )));
            }
            self.device
                .shared_stage(bytes)
                .map_err(|error| bad(error.to_string()))
        };
        groups.iter().map(stage).collect()
    }

    fn rows(
        &self,
        part: &Part,
        group: &Group,
        stage: &wgpu::Buffer,
        own: &wgpu::Buffer,
        inwards: bool,
    ) {
        let parameters = [
            part.rows as u32,
            part.columns,
            part.stride,
            ((part.start - group.start) / 4) as u32,
            match part.format {
                Format::Words => 0,
                Format::Shorts => 1,
                Format::Bytes => 2,
            },
            inwards.into(),
        ];
        let buffers = if inwards { [stage, own] } else { [own, stage] };
        self.run(
            self.shader(Shader::Share),
            part.rows as u32,
            &parameters,
            &buffers,
        );
    }

    /// Copies arrays into the buffers of another program. Bytes there between
    /// the rows stay as they were.
    ///
    /// # Safety
    ///
    /// As in [`crater::gpu_asset::GpuMeshDevice::copy_shared_out`].
    pub(crate) unsafe fn share_out(
        &self,
        find: impl Fn(&str) -> Option<(wgpu::Buffer, usize)>,
        places: &[Place],
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        let mut sources = Vec::new();
        for &(name, columns, _) in places {
            let (buffer, length) =
                find(name).ok_or_else(|| bad(format!("the mesh has no {name}")))?;
            sources.push((buffer, length / columns as usize));
        }
        let rows = |name: &str| {
            let at = places.iter().position(|place| place.0 == name);
            at.map_or(0, |at| sources[at].1)
        };
        let groups = group(places, rows)?;
        let stages = self.stages(&groups)?;
        // Rows with gaps need what is there now.
        let whole = |group: &Group| matches!(&group.parts[..], [part] if part.is_packed());
        let copies = || {
            groups
                .iter()
                .zip(&stages)
                .map(|(group, stage)| (group, (stage, group.buffer)))
        };
        let partly: Vec<_> = copies()
            .filter(|(group, _)| !whole(group))
            .map(|own| own.1)
            .collect();
        if !partly.is_empty() {
            // SAFETY: The caller promises the same.
            unsafe { self.device.copy_shared_in(&partly, wait) }
                .map_err(|error| bad(error.to_string()))?;
        }
        for (group, stage) in groups.iter().zip(&stages) {
            for part in &group.parts {
                let own = &sources[part.index].0;
                if whole(group) {
                    let device = self.device.preview_device();
                    let mut encoder = device.create_command_encoder(&Default::default());
                    encoder.copy_buffer_to_buffer(
                        own,
                        0,
                        stage.buffer(),
                        0,
                        group.end - group.start,
                    );
                    self.device.preview_queue().submit([encoder.finish()]);
                } else {
                    self.rows(part, group, stage.buffer(), own, false);
                }
            }
        }
        let all: Vec<_> = copies().map(|own| own.1).collect();
        // SAFETY: The caller promises the same.
        unsafe { self.device.copy_shared_out(&all, wait, signal) }
            .map_err(|error| bad(error.to_string()))
    }

    /// Copies arrays of another program, with so many vertices and triangles.
    ///
    /// # Safety
    ///
    /// As in [`crater::gpu_asset::GpuMeshDevice::copy_shared_in`].
    pub(crate) unsafe fn share_in(
        &self,
        (vertices, triangles): (usize, usize),
        places: &[Place],
        wait: Option<SharedEvent>,
    ) -> Result<GpuArrays> {
        let rows = |name: &str| match name {
            "indices" | "materials" => triangles,
            _ => vertices,
        };
        let groups = group(places, rows)?;
        let stages = self.stages(&groups)?;
        let copies = groups.iter().zip(&stages);
        let copies: Vec<_> = copies.map(|(group, stage)| (stage, group.buffer)).collect();
        // SAFETY: The caller promises the same.
        unsafe { self.device.copy_shared_in(&copies, wait) }
            .map_err(|error| bad(error.to_string()))?;
        let mut arrays = GpuArrays::new();
        for (name, columns, _) in places {
            let (name, kind) = match *name {
                "positions" => ("positions", "f32"),
                "normals" => ("normals", "f32"),
                "tangents" => ("tangents", "f32"),
                "uvs" => ("uvs", "f32"),
                "colors" => ("colors", "f32"),
                "materials" => ("materials", "u32"),
                _ => ("indices", "u32"),
            };
            let length = rows(name) * *columns as usize;
            let own = self.empty(length);
            for (group, stage) in groups.iter().zip(&stages) {
                for part in group.parts.iter().filter(|part| part.name == name) {
                    self.rows(part, group, stage.buffer(), &own, true);
                }
            }
            arrays = arrays.with(name, kind, own, length);
        }
        Ok(arrays)
    }
}
