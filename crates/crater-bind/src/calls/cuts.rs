//! Booleans of two or more meshes, repair, and what the engine remembers.
use std::sync::{Arc, OnceLock};

use crater::Mat4;

use super::{Checks, Placed, Shared};
use crate::finish::{Repaired, finish};
use crate::host::{Error, Value};
use crate::more::Group;
use crate::placing::{scales_evenly, transformed};
use crate::reports::{self, Input, Source};
use crate::{BooleanEngine, BooleanOutput, MeshHandle, Result, check_closed};

/// One for the whole process. It keeps what it prepared for recent meshes.
fn engine() -> &'static BooleanEngine {
    static ENGINE: OnceLock<BooleanEngine> = OnceLock::new();
    ENGINE.get_or_init(BooleanEngine::new)
}

/// Forgets what the Boolean engine prepared for recent meshes.
pub fn clear_cache() {
    engine().clear();
}

/// What to do with one of the other meshes.
pub struct Step {
    pub operation: String,
    pub other: Placed,
    /// The mesh is an open surface with its inside behind it.
    pub sheet: bool,
}

/// Booleans of a mesh with one or more others, one after the other.
pub struct Job {
    pub first: Placed,
    pub first_sheet: bool,
    pub steps: Vec<Step>,
    pub allow_open: bool,
    pub checks: Checks,
}

/// What is there before the next cut.
pub struct Left {
    pub mesh: Arc<MeshHandle>,
    pub matrix: Mat4,
    /// The number of the mesh that each triangle comes from.
    pub operands: Vec<u32>,
}

impl Left {
    /// With the matrix worked in.
    pub fn whole(&self) -> Result<Arc<MeshHandle>> {
        if self.matrix == Mat4::IDENTITY {
            return Ok(self.mesh.clone());
        }
        let mesh = transformed(self.mesh.mesh(), &self.matrix)?;
        Ok(Arc::new(MeshHandle::from_mesh(mesh)))
    }
}

fn known(operation: &str) -> Result<()> {
    if matches!(operation, "union" | "subtract" | "intersect") {
        return Ok(());
    }
    Err(crate::bad(format!(
        "the operation must be 'union', 'subtract' or 'intersect', not '{operation}'"
    )))
}

impl Job {
    /// The same with all of the others.
    pub fn new(
        operation: &str,
        first: Placed,
        others: Vec<Placed>,
        allow_open: bool,
        sheets: Option<&str>,
        checks: Checks,
    ) -> Result<Self> {
        known(operation)?;
        if !matches!(sheets, None | Some("first" | "others")) {
            return Err(crate::bad("sheets must be 'first' or 'others'"));
        }
        let step = |other| Step {
            operation: operation.into(),
            other,
            sheet: sheets == Some("others"),
        };
        Ok(Self {
            first,
            first_sheet: sheets == Some("first"),
            steps: others.into_iter().map(step).collect(),
            allow_open,
            checks,
        })
    }

    pub fn chain(
        first: Placed,
        steps: Vec<Step>,
        allow_open: bool,
        checks: Checks,
    ) -> Result<Self> {
        steps.iter().try_for_each(|step| known(&step.operation))?;
        Ok(Self {
            first,
            first_sheet: false,
            steps,
            allow_open,
            checks,
        })
    }

    pub fn sheets_at(&self, step: usize) -> [u8; 2] {
        let first = step == 0 && self.first_sheet;
        [first.into(), self.steps[step].sheet.into()]
    }

    /// The mesh as the engine takes it: without stretching in the matrix.
    pub fn ready(&self, number: usize) -> Result<(Arc<MeshHandle>, Mat4)> {
        let (from, sheet) = match number.checked_sub(1) {
            None => (&self.first, self.first_sheet),
            Some(i) => (&self.steps[i].other, self.steps[i].sheet),
        };
        let mesh = &from.mesh.handle;
        let (mesh, matrix) = if scales_evenly(&from.matrix) {
            (mesh.clone(), from.matrix)
        } else {
            let mesh = transformed(mesh.mesh(), &from.matrix)?;
            (Arc::new(MeshHandle::from_mesh(mesh)), Mat4::IDENTITY)
        };
        if mesh.mesh().triangle_count() > 0 {
            self.checks.run(&mesh)?;
            if !self.allow_open && !sheet {
                let name = match number {
                    0 => "The first mesh".into(),
                    1 if self.steps.len() == 1 => "The second mesh".into(),
                    _ => format!("Mesh {}", number + 1),
                };
                check_closed(&mesh, &name)?;
            }
        }
        Ok((mesh, matrix))
    }

    /// Cuts with the first `steps` of the others.
    pub fn run(
        &self,
        steps: usize,
        compute: impl Fn(&str, &MeshHandle, &[f32], &MeshHandle, &[f32], &[u8]) -> Result<BooleanOutput>,
    ) -> Result<Left> {
        let (mesh, matrix) = self.ready(0)?;
        let operands = vec![0; mesh.mesh().triangle_count()];
        let mut left = Left {
            mesh,
            matrix,
            operands,
        };
        // The caller's triangle for each one of what is left, for details.
        let whole = |mesh: &MeshHandle| (0..mesh.mesh().triangle_count() as u32).collect();
        let mut from: Vec<u32> = if reports::on() {
            whole(&left.mesh)
        } else {
            Vec::new()
        };
        for step in 0..steps {
            let number = step as u32 + 1;
            let (mesh, matrix) = self.ready(step + 1)?;
            let count = mesh.mesh().triangle_count();
            // An earlier result can be empty, and so can what is left here.
            if left.operands.is_empty() || count == 0 {
                let other = match self.steps[step].operation.as_str() {
                    "union" => left.operands.is_empty(),
                    "intersect" => count == 0,
                    _ => false,
                };
                if other {
                    if reports::on() {
                        from = whole(&mesh);
                    }
                    left = Left {
                        mesh,
                        matrix,
                        operands: vec![number; count],
                    };
                }
                continue;
            }
            let places = [left.matrix, matrix].map(|m| m.to_cols_array());
            let sheets = self.sheets_at(step);
            let operation = &self.steps[step].operation;
            let before = reports::count();
            let mut output = compute(
                operation, &left.mesh, &places[0], &mesh, &places[1], &sheets,
            )?;
            if let Some(made) = reports::take_sources().pop().flatten() {
                if step > 0 {
                    let first = Input::made(&self.source(&left, &from));
                    let second = Input::number(mesh.mesh(), number);
                    reports::meant(before, &[first, second]);
                }
                let own = made.triangles.iter().zip(&made.triangle_inputs);
                let own = own.map(|(&t, &input)| match input {
                    0 => from[t as usize],
                    _ => t as u32,
                });
                from = own.collect();
            }
            let origins = output.origins().0;
            let own = |from: u32| match from {
                u32::MAX => number,
                from => left.operands[from as usize],
            };
            let operands = origins.into_iter().map(own).collect();
            left = Left {
                mesh: Arc::new(output.take().expect("nobody took it before")),
                matrix: Mat4::IDENTITY,
                operands,
            };
        }
        if reports::on() {
            reports::source(Some(self.source(&left, &from)));
        }
        Ok(left)
    }

    /// Where the triangles in `left` come from: `from` in the mesh that
    /// `operands` names.
    fn source(&self, left: &Left, from: &[u32]) -> Source {
        let others = self.steps.iter().map(|step| &step.other);
        let all = std::iter::once(&self.first).chain(others);
        let all: Vec<_> = all
            .map(|own| (own.mesh.handle.mesh(), own.matrix))
            .collect();
        let own = |t: usize| Some((left.operands[t], from[t]));
        match left.whole() {
            Ok(mesh) => Source::on_surface(mesh.mesh(), &all, own),
            Err(_) => Source::default(),
        }
    }
}

/// One cut after the other, with the engine that remembers recent meshes.
pub fn cut(job: &Job) -> Result<(Arc<MeshHandle>, Vec<u32>)> {
    let compute =
        |operation: &str,
         a: &MeshHandle,
         place_a: &[f32],
         b: &MeshHandle,
         place_b: &[f32],
         sheets: &[u8]| { engine().compute(operation, a, place_a, b, place_b, sheets) };
    let left = job.run(job.steps.len(), compute)?;
    Ok((left.whole()?, left.operands))
}

/// All surfaces cut at once. There is no result when that does not work here.
pub fn cut_at_once(job: &Job, options: &Value) -> Result<(Arc<MeshHandle>, Vec<u32>)> {
    let mut group = Group::new();
    for number in 0..=job.steps.len() {
        let (mesh, matrix) = job.ready(number)?;
        let step = number.checked_sub(1).map(|i| &job.steps[i]);
        let operation = step.map(|step| step.operation.clone());
        let sheet = step.is_some_and(|step| step.sheet);
        group.add(&mesh, &matrix.to_cols_array(), operation, sheet)?;
    }
    let (mut mesh, mut operands) = (None, Vec::new());
    if let Value::Object(fields) = group.chain(options)? {
        for (_, value) in fields {
            match value {
                Value::Mesh(found) => mesh = Some(found),
                Value::Uint32(found) => operands = found,
                _ => {}
            }
        }
    }
    let none = || Error::new("the result has no mesh");
    let mesh = MeshHandle::from_mesh(mesh.ok_or_else(none)?);
    Ok((Arc::new(mesh), operands))
}

/// All at once where that works, and else one after the other. With settings,
/// only all at once: the other way knows none of them.
pub fn chain(job: &Job, options: &Value) -> Result<(Arc<MeshHandle>, Vec<u32>)> {
    if job.steps.is_empty() {
        return cut(job);
    }
    // What is wrong with a mesh is wrong either way.
    for number in 0..=job.steps.len() {
        job.ready(number)?;
    }
    let plain = matches!(options, Value::Object(fields) if fields.is_empty());
    match cut_at_once(job, options) {
        Err(_) if plain => {
            // Without what the first way told until it stopped.
            reports::forget(0);
            reports::take_sources();
            cut(job)
        }
        result => result,
    }
}

/// `holes` is `all`, `flat` or `none`.
pub fn repair(
    mesh: &Shared,
    holes: &str,
    stitch: Option<f32>,
    options: &Value,
    checks: &Checks,
) -> Result<Repaired> {
    checks.run(&mesh.handle)?;
    let first = mesh.handle.repair(holes != "none", stitch, options)?;
    finish(&mesh.handle, first, holes == "all")
}
