//! A call on its way to `crater-bind`: the meshes, the arguments and the
//! settings, by name.
use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::Zeroable;
use crater_bind::calls::cuts::{self, Job, Step};
use crater_bind::calls::gpu::Gpu;
use crater_bind::calls::{Call, Checks, Placed, Shared, guarded, ops};
use crater_bind::finish::Repaired;
use crater_bind::host::{Error, Fields, Value};
use crater_bind::placing::check;
use crater_bind::{MeshHandle, Result};
use engine::Mat4;

use crate::details::noted;
use crate::gpu::{CraterGpuMesh, Left};
use crate::mesh::CraterMesh;
use crate::status::{list, object, wrong};
use crate::value::{Node, Numbers};
use crate::{CraterBooleanOperation, CraterStep};

/// The struct with the settings of an operation. It starts with its size, so
/// a program can be older or newer than the library.
pub trait Settings: Copy + Zeroable {
    /// Every bit that `set` can have.
    const ALL: u64;
    fn set(&self) -> u64;

    /// NULL is no settings at all.
    unsafe fn read(from: *const Self) -> Result<Self> {
        let mut own = Self::zeroed();
        if from.is_null() {
            return Ok(own);
        }
        // Every struct begins with its size and its bits.
        const LEAST: usize = 16;
        let size = unsafe { from.cast::<u32>().read_unaligned() } as usize;
        if size < LEAST {
            return Err(wrong(
                "the settings do not have their size: start with the ..._SETTINGS_INIT of the operation",
            ));
        }
        let known = size.min(size_of::<Self>());
        unsafe {
            std::ptr::copy_nonoverlapping(from.cast::<u8>(), (&raw mut own).cast(), known);
        }
        if own.set() & !Self::ALL != 0 {
            return Err(wrong(
                "this version of Crater does not know one of the settings",
            ));
        }
        Ok(own)
    }

    fn has(&self, bit: u64) -> bool {
        self.set() & bit != 0
    }
}

pub(crate) enum Arg<'a> {
    Number(f64),
    Count(u32),
    Flag(bool),
    Text(&'static str),
    Floats(Cow<'a, [f32]>),
    Doubles(Cow<'a, [f64]>),
    Uints(Cow<'a, [u32]>),
}

pub(crate) struct Ask<'a> {
    /// The name in the table of all operations.
    operation: &'static str,
    /// The name that the engine has for it.
    name: &'static str,
    meshes: Vec<Placed>,
    /// Only for a chain.
    steps: Vec<(&'static str, bool)>,
    args: Vec<(&'static str, Arg<'a>)>,
    options: Fields,
    checks: Checks,
    /// The name of a mesh that was NULL.
    missing: &'static str,
}

/// The name of a choice.
pub(crate) fn choice(names: &[&'static str], number: i32, name: &str) -> Result<&'static str> {
    let found = usize::try_from(number).ok().and_then(|i| names.get(i));
    let most = names.len() - 1;
    found
        .copied()
        .ok_or_else(|| wrong(format!("{name} must be from 0 to {most}, not {number}")))
}

/// In the order of `CraterDefect`.
const DEFECTS: [&str; 11] = [
    "open",
    "branching",
    "conflicting",
    "flat",
    "duplicate",
    "pinched",
    "unused",
    "separate",
    "crossing",
    "creases",
    "materials",
];

impl<'a> Ask<'a> {
    pub fn new(operation: &'static str, name: &'static str) -> Self {
        Self {
            operation,
            name,
            meshes: Vec::new(),
            steps: Vec::new(),
            args: Vec::new(),
            options: Vec::new(),
            checks: Checks {
                defects: Vec::new(),
                angle: 30.0,
            },
            missing: "",
        }
    }

    pub unsafe fn mesh(&mut self, mesh: *const CraterMesh, name: &str) -> Result<()> {
        let mesh = unsafe { object(mesh, name) }?;
        self.meshes.push(Placed {
            mesh: mesh.shared.clone(),
            matrix: Mat4::IDENTITY,
        });
        Ok(())
    }

    /// `None` where the mesh is only on the GPU.
    pub unsafe fn maybe_mesh(&mut self, mesh: *const CraterMesh, name: &'static str) {
        if unsafe { self.mesh(mesh, name) }.is_err() {
            self.missing = name;
        }
    }

    /// Only the first mesh has a place in the settings.
    pub fn first_place(&mut self, matrix: &[f32; 16]) -> Result<()> {
        self.meshes[0].matrix = Mat4::from_cols_array(matrix);
        check(&self.meshes[0].matrix)
    }

    pub unsafe fn meshes(
        &mut self,
        meshes: *const *const CraterMesh,
        count: usize,
        name: &str,
    ) -> Result<()> {
        for (i, &mesh) in unsafe { list(meshes, count, name) }?.iter().enumerate() {
            unsafe { self.mesh(mesh, &format!("{name}[{i}]")) }?;
        }
        Ok(())
    }

    pub unsafe fn steps(&mut self, steps: *const CraterStep, count: usize) -> Result<()> {
        for (i, step) in unsafe { list(steps, count, "steps") }?.iter().enumerate() {
            unsafe { self.mesh(step.mesh, &format!("the mesh of step {i}")) }?;
            let matrix = unsafe { crate::mesh::matrix(step.place, "place") }?;
            self.meshes[i + 1].matrix = matrix;
            let operation = choice(CraterBooleanOperation::NAMES, step.operation, "operation")?;
            self.steps.push((operation, step.sheet != 0));
        }
        Ok(())
    }

    /// A matrix for each mesh.
    pub unsafe fn places(&mut self, from: *const f32, count: usize) -> Result<()> {
        if count != self.meshes.len() {
            return Err(wrong(format!(
                "places needs a matrix for each of the {} meshes, not {count}",
                self.meshes.len()
            )));
        }
        let all = unsafe { list(from, count * 16, "places") }?;
        for (mesh, matrix) in self.meshes.iter_mut().zip(all.as_chunks::<16>().0) {
            mesh.matrix = Mat4::from_cols_array(matrix);
            check(&mesh.matrix)?;
        }
        Ok(())
    }

    pub fn reject(&mut self, bits: u32) -> Result<()> {
        if bits >> DEFECTS.len() != 0 {
            return Err(wrong("reject has a bit that is no CraterDefect"));
        }
        let all = DEFECTS.iter().enumerate();
        let chosen = all.filter(|(i, _)| bits >> i & 1 == 1);
        self.checks.defects = chosen.map(|(_, name)| (*name).to_owned()).collect();
        Ok(())
    }

    pub fn crease_angle(&mut self, angle: f64) -> Result<()> {
        if !(0.0..=180.0).contains(&angle) {
            return Err(wrong("crease_angle must be from 0 to 180"));
        }
        self.checks.angle = angle;
        Ok(())
    }

    // Arguments.

    pub fn arg(&mut self, name: &'static str, arg: Arg<'a>) {
        self.args.push((name, arg));
    }
    pub unsafe fn floats(
        &mut self,
        name: &'static str,
        from: *const f32,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let all = unsafe { list(from, rows.saturating_mul(columns), name) }?;
        self.arg(name, Arg::Floats(all.into()));
        Ok(())
    }
    pub unsafe fn doubles(
        &mut self,
        name: &'static str,
        from: *const f64,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let all = unsafe { list(from, rows.saturating_mul(columns), name) }?;
        self.arg(name, Arg::Doubles(all.into()));
        Ok(())
    }
    pub unsafe fn uints(
        &mut self,
        name: &'static str,
        from: *const u32,
        count: usize,
    ) -> Result<()> {
        let all = unsafe { list(from, count, name) }?;
        self.arg(name, Arg::Uints(all.into()));
        Ok(())
    }
    pub unsafe fn matrix_arg(&mut self, name: &'static str, from: *const f32) -> Result<()> {
        let matrix = unsafe { crate::mesh::matrix(from, name) }?;
        self.arg(name, Arg::Floats(matrix.to_cols_array().to_vec().into()));
        Ok(())
    }

    // Settings.

    pub fn option(&mut self, name: &str, value: impl Into<Value>) {
        self.options.push((name.into(), value.into()));
    }
    pub fn options(self) -> Fields {
        self.options
    }
    pub unsafe fn option_uints(
        &mut self,
        name: &str,
        from: *const u32,
        count: usize,
    ) -> Result<()> {
        let all = unsafe { list(from, count, name) }?.to_vec();
        self.option(name, Value::Uint32(all));
        Ok(())
    }
    pub unsafe fn option_doubles(
        &mut self,
        name: &str,
        from: *const f64,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let all = unsafe { list(from, rows.saturating_mul(columns), name) }?.to_vec();
        self.option(name, Value::Float64(all));
        Ok(())
    }

    // What the operations need besides that.

    fn find(&self, name: &str) -> Option<&Arg<'a>> {
        self.args.iter().find(|own| own.0 == name).map(|own| &own.1)
    }
    fn get(&self, name: &str) -> Result<&Arg<'a>> {
        self.find(name)
            .ok_or_else(|| wrong(format!("{name} is missing")))
    }
    fn take(&mut self, name: &str) -> Option<Arg<'a>> {
        let at = self.args.iter().position(|own| own.0 == name)?;
        Some(self.args.swap_remove(at).1)
    }
    fn is(&self, name: &str, text: &str) -> bool {
        matches!(self.find(name), Some(Arg::Text(own)) if *own == text)
    }
    fn is_on(&self, name: &str) -> bool {
        matches!(self.find(name), Some(Arg::Flag(true)))
    }
    fn has(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    /// Says so when a setting would have no effect, instead of ignoring it.
    fn refuse(&self, names: &str, reason: &str) -> Result<()> {
        for name in names.split(' ') {
            let own = crater_bind::calls::forms::camel(name);
            if self.has(name) || self.options.iter().any(|(known, _)| *known == own) {
                return Err(wrong(format!("{name} {reason}")));
            }
        }
        Ok(())
    }
    fn needs(&self, names: &str, there: bool, other: &str) -> Result<()> {
        if there {
            return Ok(());
        }
        self.refuse(names, &format!("needs {other}"))
    }

    fn numbers(&mut self, names: &[&str]) -> Result<Vec<f32>> {
        names
            .iter()
            .map(|name| Ok(self.number(name)? as f32))
            .collect()
    }
    fn counts(&mut self, names: &[&str]) -> Result<Vec<u32>> {
        names.iter().map(|name| self.count(name)).collect()
    }
    /// The engine makes all of these with one function.
    fn shape(&mut self, sizes: &[&str], segments: &[&str], path: &str) -> Result<()> {
        let (sizes, mut segments) = (self.numbers(sizes)?, self.counts(segments)?);
        if let Some(Arg::Flag(closed)) = self.take("closed") {
            segments.push(closed.into());
        }
        // A plane has the same number of segments along both sides.
        if self.operation == "plane" && segments[1] == 0 {
            segments[1] = segments[0];
        }
        let path = self.take(path).unwrap_or(Arg::Floats(Cow::default()));
        if !self.has("caps") {
            self.arg("caps", Arg::Text("both"));
        }
        self.arg("kind", Arg::Text(self.operation));
        self.arg("sizes", Arg::Floats(sizes.into()));
        self.arg("segments_all", Arg::Uints(segments.into()));
        self.arg("path_all", path);
        Ok(())
    }

    /// Turns what a caller passes into what the engine takes, and refuses
    /// settings that would have no effect.
    pub fn arrange(&mut self) -> Result<()> {
        const SCALED: &str = "max_scale min_correlation min_scale min_scale_step scale_limit";
        const PLANES: &str = "damping max_move_step max_turn_step normals rank";
        // Here `false` is the same as nothing.
        let off = match self.operation {
            "reconstruct" => "details",
            "align_points" => "scale",
            _ => "",
        };
        self.options
            .retain(|own| own.0 != off || own.1.as_bool() == Some(true));
        match self.operation {
            "simplify" => {
                let (ratio, triangles) = (self.take("ratio"), self.take("triangles"));
                let (target, is_count) = match (ratio, triangles) {
                    (Some(Arg::Number(ratio)), None) => {
                        if !(ratio > 0.0 && ratio <= 1.0) {
                            return Err(wrong("ratio must be above 0 and up to 1"));
                        }
                        (ratio, false)
                    }
                    (None, Some(Arg::Count(count))) => {
                        if count == 0 {
                            return Err(wrong("triangles must be 1 or more"));
                        }
                        (count.into(), true)
                    }
                    _ => return Err(wrong("simplify needs either ratio or triangles")),
                };
                self.arg("target", Arg::Number(target));
                self.arg("is_count", Arg::Flag(is_count));
            }
            "remesh" => {
                let there = !self
                    .options
                    .iter()
                    .all(|own| own.0 != "protect" && own.0 != "regions");
                self.needs("limits", there, "protect or regions")?;
            }
            "outer_shell" => {
                let there = self.options.iter().any(|own| own.0 == "fill");
                self.needs("tolerance relative_tolerance flat limits", there, "fill")?;
            }
            "segment" | "segment_from" => {
                let there = self.options.iter().any(|own| own.0 == "curvatureStep");
                self.needs("curvature", there, "curvature_step")?;
                if self.operation == "segment_from" && !self.has("labels") {
                    let count = self.uints_len("triangles");
                    let labels: Vec<u32> = (0..count as u32).collect();
                    self.arg("labels", Arg::Uints(labels.into()));
                }
            }
            "curvature" => {
                let on =
                    |own: &(String, Value)| own.0 == "details" && own.1.as_bool() == Some(true);
                let there = self.options.iter().any(on);
                self.needs("flat_below", there, "details")?;
            }
            "sample_surface" => {
                let there = self.options.iter().any(|own| own.0 == "minDistance");
                self.needs("attempts exact_count", there, "min_distance")?;
            }
            "align" => {
                let names = match self.find("method") {
                    Some(Arg::Text("planes")) => SCALED.to_owned(),
                    Some(Arg::Text("points")) => format!("{SCALED} {PLANES} limits"),
                    _ => PLANES.to_owned(),
                };
                self.refuse(&names, "is not a setting of this method")?;
            }
            "align_points" => {
                let names = match self.find("method") {
                    Some(Arg::Text("boxes")) => {
                        "allow_mirrored degenerate max_distance min_move min_points min_turn \
                         neighbors robust robust_size softness start stop_below"
                    }
                    Some(Arg::Text("soft")) => "max_scale min_scale scale",
                    _ => "start",
                };
                let scale = self.options.iter().any(|own| own.0 == "scale");
                self.refuse(names, "is not a setting of this method")?;
                self.needs("max_scale min_scale", scale, "scale")?;
            }
            "fit_points" => {
                let scale = self.is_on("scale");
                let names = "limits max_scale min_correlation min_scale scale_limit";
                self.needs(names, scale, "scale")?;
            }
            "oriented_box" => self.needs("limits", self.is_on("tight"), "tight")?,
            "point_neighbors" => {
                if !self.has("queries")
                    && let Some(Arg::Floats(points)) = self.find("points")
                {
                    let same = points.clone();
                    self.arg("queries", Arg::Floats(same));
                }
            }
            "estimate_normals" => {
                let (away, towards) = (self.take("away_from"), self.take("towards"));
                let is_towards = towards.is_some();
                if is_towards && away.is_some() {
                    return Err(wrong("pass either away_from or towards"));
                }
                let place = match away.or(towards) {
                    Some(Arg::Doubles(place)) => place.iter().map(|&v| v as f32).collect(),
                    _ => Vec::new(),
                };
                self.arg("place", Arg::Floats(place.into()));
                self.arg("towards", Arg::Flag(is_towards));
            }
            "triangulate" => {
                let there = self.has("min_angle") || self.has("max_area");
                self.needs("max_points strict", there, "min_angle or max_area")?;
                let mut points = match self.take("outline") {
                    Some(Arg::Doubles(points)) => points.into_owned(),
                    _ => Vec::new(),
                };
                let mut rings = vec![points.len() as u32 / 2];
                if let Some(Arg::Uints(sizes)) = self.take("hole_sizes") {
                    rings.extend_from_slice(&sizes);
                }
                if let Some(Arg::Doubles(holes)) = self.take("holes") {
                    points.extend_from_slice(&holes);
                }
                let corners: u64 = rings.iter().map(|&size| u64::from(size)).sum();
                if corners != points.len() as u64 / 2 {
                    return Err(wrong(
                        "hole_sizes must count every corner of the holes once",
                    ));
                }
                self.arg("points", Arg::Doubles(points.into()));
                self.arg("rings", Arg::Uints(rings.into()));
                if !self.has("lines") {
                    self.arg("lines", Arg::Doubles(Cow::default()));
                }
            }
            "minkowski_sum" => self.arg("difference", Arg::Flag(false)),
            "minkowski_difference" => self.arg("difference", Arg::Flag(true)),
            "slice" => {
                if let Some(point) = self.take("point") {
                    self.arg("points", point);
                }
            }
            "repair" => self.mending()?,
            "box" => self.shape(&["width", "height", "depth"], &[], "")?,
            "plane" => self.shape(&["width", "depth"], &["segments", "depth_segments"], "")?,
            "cylinder" => {
                self.shape(&["radius", "height"], &["segments", "height_segments"], "")?;
            }
            "cone" => {
                let sizes = ["radius", "top_radius", "height"];
                self.shape(&sizes, &["segments", "height_segments"], "")?;
            }
            "capsule" => {
                let segments = ["segments", "rings", "height_segments"];
                self.shape(&["radius", "height"], &segments, "")?;
            }
            "torus" => self.shape(&["radius", "tube"], &["segments", "tube_segments"], "")?,
            "tube" => self.shape(&["radius"], &["segments"], "path")?,
            "extrude" => self.shape(&["height"], &[], "outline")?,
            "revolve" => self.shape(&[], &["segments"], "profile")?,
            _ => {}
        }
        Ok(())
    }

    fn uints_len(&self, name: &str) -> usize {
        match self.find(name) {
            Some(Arg::Uints(all)) => all.len(),
            _ => 0,
        }
    }

    fn mending(&self) -> Result<()> {
        let option = |name: &str| {
            self.options
                .iter()
                .find(|own| own.0 == name)
                .map(|own| &own.1)
        };
        if !self.is("holes", "flat") {
            let names = "hole_material max_hole_edges strict";
            self.refuse(names, "needs the holes to be flat")?;
        }
        let keep = option("duplicates").and_then(Value::as_string);
        if self.is("holes", "all") && keep.as_deref() == Some("keep") {
            return Err(wrong("keeping duplicates needs flat holes, or none"));
        }
        if let Some(stitch) = self.maybe_number("stitch")? {
            if option("join").and_then(Value::as_bool) == Some(false) {
                return Err(wrong("stitch joins edges, and join = false forbids it"));
            }
            if stitch < 0.0 {
                return Err(wrong("stitch must be 0 or more"));
            }
        }
        if option("maxHoleEdges")
            .and_then(Value::as_f64)
            .is_some_and(|edges| edges < 3.0)
        {
            return Err(wrong("max_hole_edges must be 3 or more"));
        }
        Ok(())
    }

    // Running it.

    fn is_cut(&self) -> bool {
        matches!(
            self.operation,
            "union" | "subtract" | "intersect" | "boolean_chain"
        )
    }

    pub fn job(&mut self) -> Result<Job> {
        let open = self.is_on("allow_open");
        let checks = std::mem::take(&mut self.checks);
        let mut meshes = std::mem::take(&mut self.meshes).into_iter();
        let first = meshes.next().ok_or_else(|| wrong("mesh is NULL"))?;
        if self.operation == "boolean_chain" {
            let steps = meshes
                .zip(&self.steps)
                .map(|(other, (operation, sheet))| Step {
                    operation: (*operation).into(),
                    other,
                    sheet: *sheet,
                });
            return Job::chain(first, steps.collect(), open, checks);
        }
        let operation = match self.operation {
            "preview" => self.text("operation")?,
            other => other.into(),
        };
        let sheets = self.maybe_text("sheets")?;
        let others = meshes.collect();
        Job::new(&operation, first, others, open, sheets.as_deref(), checks)
    }

    fn repaired(done: Repaired, mesh: impl FnOnce(MeshHandle) -> Node) -> Node {
        let count = |count: u32| Node::Number(count.into());
        let list = |all| Node::Array(Numbers::Ints(all), 1);
        Node::object([
            ("mesh", mesh(done.mesh)),
            ("closed", Node::Flag(done.closed)),
            ("holes_filled", count(done.holes_filled)),
            ("triangles_removed", count(done.triangles_removed)),
            ("triangles_flipped", count(done.triangles_flipped)),
            ("sources", list(done.triangle_sources)),
            ("vertices", list(done.vertex_outputs)),
        ])
    }

    fn mending_parts(&mut self) -> Result<(Arc<Shared>, String, Option<f32>, Value)> {
        let stitch = self.maybe_number("stitch")?.map(|distance| distance as f32);
        let options = Value::Object(std::mem::take(&mut self.options));
        Ok((self.one()?, self.text("holes")?, stitch, options))
    }

    /// In ordinary memory.
    pub fn cpu(mut self) -> Result<Node> {
        self.arrange()?;
        if self.is_cut() {
            let options = Value::Object(std::mem::take(&mut self.options));
            let is_chain = self.operation == "boolean_chain";
            let job = self.job()?;
            let (mesh, operands) = noted(self.name, || match is_chain {
                true => cuts::chain(&job, &options),
                false => cuts::cut(&job),
            })?;
            return Ok(Node::Mesh(CraterMesh::shared(mesh, Some(operands))));
        }
        if self.operation == "repair" {
            let (mesh, holes, stitch, options) = self.mending_parts()?;
            let checks = &self.checks;
            let done = noted("repair", || {
                cuts::repair(&mesh, &holes, stitch, &options, checks)
            })?;
            return Ok(Self::repaired(done, Node::mesh));
        }
        if self.operation == "align_points" && self.is("method", "both") {
            return self.align_both();
        }
        self.once()
    }

    fn once(&self) -> Result<Node> {
        let work = ops::prepare(self.name, self, Value::Object(self.options.clone()))?;
        let out = noted(self.name, || work(&self.checks))?;
        Ok(Node::of(self.operation, out))
    }

    /// First with boxes, and then from there softly.
    fn align_both(mut self) -> Result<Node> {
        self.take("method");
        self.arg("method", Arg::Text("boxes"));
        let rough = self.once()?;
        if self.options.iter().any(|own| own.0 == "scale") {
            return Ok(rough);
        }
        let Node::Object(fields, _) = &rough else {
            unreachable!("an alignment has fields")
        };
        let matrix = fields.iter().find(|own| own.0.as_bytes() == b"matrix");
        if let Some((_, crate::CraterValue(Node::Array(Numbers::Floats(matrix), _)))) = matrix {
            let matrix = matrix.clone();
            self.take("start");
            self.arg("start", Arg::Floats(matrix.into()));
        }
        self.take("method");
        self.arg("method", Arg::Text("soft"));
        let rounds = |own: &Node| match own {
            Node::Object(fields, _) => fields.iter().find_map(|own| match &own.1.0 {
                Node::Number(rounds) if own.0.as_bytes() == b"iterations" => Some(*rounds),
                _ => None,
            }),
            _ => None,
        };
        let before = rounds(&rough).unwrap_or(0.0);
        let mut found = self.once()?;
        if let Node::Object(fields, _) = &mut found {
            for own in fields {
                if let ("iterations", Node::Number(rounds)) =
                    (own.0.to_str().unwrap_or(""), &mut own.1.0)
                {
                    *rounds += before;
                }
            }
        }
        Ok(found)
    }

    /// On the GPU. `on_gpu` is the mesh when it is only there, and `keep`
    /// leaves the result there.
    pub fn gpu(
        mut self,
        gpu: &Arc<Gpu>,
        on_gpu: Option<&CraterGpuMesh>,
        keep: bool,
    ) -> Result<Left> {
        self.arrange()?;
        if self.is_cut() {
            if self.operation == "boolean_chain" {
                let names = "tolerance relativeTolerance flat limits";
                self.refuse(names, "is a setting of the CPU only")?;
            }
            let job = self.job()?;
            return noted(self.name, || {
                if keep {
                    let kept = gpu.cut_kept(&job)?;
                    return Ok(Left::Here(Node::GpuMesh(CraterGpuMesh::new(kept))));
                }
                let (mesh, operands) = gpu.cut(&job)?;
                Ok(Left::Here(Node::Mesh(CraterMesh::shared(
                    mesh,
                    Some(operands),
                ))))
            });
        }
        if self.operation == "repair" {
            let (mesh, holes, stitch, options) = self.mending_parts()?;
            let checks = &self.checks;
            return noted("repair", || {
                let (done, kept) = gpu.repair(&mesh, &holes, stitch, options, checks, keep)?;
                Ok(Left::Here(Self::repaired(done, |mesh| match kept {
                    Some(kept) => Node::GpuMesh(CraterGpuMesh::new(kept)),
                    None => Node::mesh(mesh),
                })))
            });
        }
        let options = Value::Object(std::mem::take(&mut self.options));
        let checks = std::mem::take(&mut self.checks);
        let on_gpu = on_gpu.map(|mesh| &*mesh.0);
        let answer = noted(self.name, || {
            guarded(gpu.prepare(self.name, on_gpu, &self, options, checks, keep)?)
        })?;
        Ok(Left::of(self.operation, answer))
    }

    /// Ready for a batch.
    pub fn parts(mut self) -> Result<(Self, Value, Checks)> {
        self.arrange()?;
        let options = Value::Object(std::mem::take(&mut self.options));
        let checks = std::mem::take(&mut self.checks);
        Ok((self, options, checks))
    }
    pub fn names(&self) -> (&'static str, &'static str) {
        (self.operation, self.name)
    }
}

fn wrong_type<T>(name: &str) -> Result<T> {
    // The generator and this file disagree.
    Err(Error::of(
        crater_bind::host::ErrorKind::Bug,
        &format!("Crater has a bug here, please report it: {name} has another type"),
    ))
}

fn finite(name: &str, all: &[f32], columns: usize) -> Result<Vec<f32>> {
    if let Some(at) = all.iter().position(|number| !number.is_finite()) {
        let row = at / columns;
        return Err(wrong(format!(
            "{name} has a number in row {row} that is not finite"
        )));
    }
    Ok(all.to_vec())
}

impl Call for Ask<'_> {
    type Fail = Error;

    fn one(&self) -> Result<Arc<Shared>> {
        match &self.meshes[..] {
            [mesh] => mesh.mesh.full(),
            [] if !self.missing.is_empty() => Err(wrong(format!("{} is NULL", self.missing))),
            _ => Err(wrong("this operation takes one mesh")),
        }
    }
    fn placed(&self) -> Result<Vec<Placed>> {
        Ok(self.meshes.clone())
    }
    fn number(&self, name: &str) -> Result<f64> {
        match self.get(name)? {
            Arg::Number(number) if number.is_nan() => {
                Err(wrong(format!("{name} must be a number, not NaN")))
            }
            Arg::Number(number) => Ok(*number),
            _ => wrong_type(name),
        }
    }
    fn maybe_number(&self, name: &str) -> Result<Option<f64>> {
        self.find(name).map(|_| self.number(name)).transpose()
    }
    fn count(&self, name: &str) -> Result<u32> {
        match self.get(name)? {
            Arg::Count(count) => Ok(*count),
            _ => wrong_type(name),
        }
    }
    fn flag(&self, name: &str) -> Result<bool> {
        match self.get(name)? {
            Arg::Flag(flag) => Ok(*flag),
            _ => wrong_type(name),
        }
    }
    fn text(&self, name: &str) -> Result<String> {
        match self.get(name)? {
            Arg::Text(text) => Ok((*text).into()),
            _ => wrong_type(name),
        }
    }
    fn maybe_text(&self, name: &str) -> Result<Option<String>> {
        self.find(name).map(|_| self.text(name)).transpose()
    }
    fn rows<const N: usize>(&self, name: &str) -> Result<Vec<f32>> {
        finite(name, &self.floats_of(name)?, N)
    }
    fn any_rows<const N: usize>(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.floats_of(name)?.into_owned())
    }
    fn wide_rows<const N: usize>(&self, name: &str) -> Result<Vec<f64>> {
        Call::doubles(self, name)
    }
    fn points(&self, name: &str) -> Result<Vec<f32>> {
        self.rows::<3>(name)
    }
    fn any_points(&self, name: &str) -> Result<Vec<f32>> {
        self.any_rows::<3>(name)
    }
    fn place(&self, name: &str) -> Result<Vec<f64>> {
        Call::doubles(self, name)
    }
    fn doubles(&self, name: &str) -> Result<Vec<f64>> {
        match self.get(name)? {
            Arg::Doubles(all) => {
                if ["values", "levels"].contains(&name) || all.iter().all(|v| v.is_finite()) {
                    return Ok(all.to_vec());
                }
                Err(wrong(format!("{name} has a number that is not finite")))
            }
            _ => wrong_type(name),
        }
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        // A shape has other arguments with these names.
        let own = if name == "path" { "path_all" } else { name };
        Ok(self.floats_of(own)?.into_owned())
    }
    fn maybe_floats(&self, name: &str) -> Result<Option<Vec<f32>>> {
        self.find(name)
            .map(|_| Call::floats(self, name))
            .transpose()
    }
    fn uints(&self, name: &str) -> Result<Vec<u32>> {
        let own = if name == "segments" {
            "segments_all"
        } else {
            name
        };
        match self.get(own)? {
            Arg::Uints(all) => Ok(all.to_vec()),
            _ => wrong_type(name),
        }
    }
    fn matrix(&self, name: &str) -> Result<Vec<f32>> {
        match self.find(name) {
            Some(_) => Call::floats(self, name),
            None => Ok(Mat4::IDENTITY.to_cols_array().to_vec()),
        }
    }
    fn set(&self, name: &str, value: bool) -> String {
        format!("{name} = {value}")
    }
}

impl<'a> Ask<'a> {
    fn floats_of(&self, name: &str) -> Result<Cow<'a, [f32]>> {
        match self.get(name)? {
            Arg::Floats(all) => Ok(all.clone()),
            _ => wrong_type(name),
        }
    }
}
