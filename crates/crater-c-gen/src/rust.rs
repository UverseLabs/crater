//! `crates/crater-c/src/generated.rs`: a function for each operation and each
//! place where it can run, and a struct for its settings.
use std::fmt::Write;

use crate::names::{choices, number, pascal, upper, upper_type, wrapped};
use crate::table::{CHOICES, Entry, Goes, Kind, Meshes, OPS, OTHERS, Op, SHAPES};

/// In the order of their bits.
pub const DEFECTS: [(&str, &str); 11] = [
    ("open", "Edges with only one triangle."),
    ("branching", "Edges with more than two triangles."),
    (
        "conflicting",
        "Edges whose two triangles disagree about the outside.",
    ),
    ("flat", "Triangles without area."),
    ("duplicate", "Triangles that are there twice."),
    (
        "pinched",
        "Vertices where the surface touches itself in a point.",
    ),
    ("unused", "Vertices that no triangle uses."),
    ("separate", "More than one connected part."),
    ("crossing", "Triangles that cut each other."),
    ("creases", "Edges sharper than `crease_angle`."),
    ("materials", "Neighbours with different materials."),
];

/// Settings that belong to the call and not to the engine.
pub struct Field {
    pub name: String,
    pub kind: Kind,
    pub doc: String,
    /// The line that hands it to the engine.
    pub code: String,
}

fn many(name: &str) -> String {
    format!("{name}_count")
}

/// The line that takes an argument from `v`, which is a parameter or a field.
fn take(arg: &Entry, v: &str) -> String {
    let (name, engine, kind, from, default, _) = *arg;
    if from == Goes::Setting {
        return match kind {
            Kind::Number => format!("ask.option({engine:?}, {v});"),
            Kind::Count => format!("ask.option({engine:?}, {v});"),
            Kind::Flag => format!("ask.option({engine:?}, {v} != 0);"),
            Kind::Choice(choice) => {
                format!("ask.option({engine:?}, choice(Crater{choice}::NAMES, {v}, {name:?})?);")
            }
            Kind::Uints(_) => format!("ask.option_uints({engine:?}, {v}, {})?;", many(v)),
            Kind::Doubles(n) => format!("ask.option_doubles({engine:?}, {v}, {}, {n})?;", many(v)),
            Kind::Place => format!("ask.option({engine:?}, Value::Float64({v}.to_vec()));"),
            _ => panic!("{name} cannot be a setting"),
        };
    }
    let _ = default;
    let is_field = v.starts_with("own.");
    match kind {
        Kind::Number => format!("ask.arg({engine:?}, Arg::Number({v}));"),
        Kind::Count => format!("ask.arg({engine:?}, Arg::Count({v}));"),
        Kind::Flag => format!("ask.arg({engine:?}, Arg::Flag({v} != 0));"),
        Kind::Choice(choice) => {
            format!(
                "ask.arg({engine:?}, Arg::Text(choice(Crater{choice}::NAMES, {v}, {name:?})?));"
            )
        }
        Kind::Floats(n) => format!("ask.floats({engine:?}, {v}, {}, {n})?;", many(v)),
        Kind::Doubles(n) => format!("ask.doubles({engine:?}, {v}, {}, {n})?;", many(v)),
        Kind::Uints(_) => format!("ask.uints({engine:?}, {v}, {})?;", many(v)),
        Kind::Place if is_field => {
            format!("ask.arg({engine:?}, Arg::Doubles({v}.to_vec().into()));")
        }
        Kind::Place => format!("ask.doubles({engine:?}, {v}, 3, 1)?;"),
        Kind::Size if is_field => format!("ask.arg({engine:?}, Arg::Uints({v}.to_vec().into()));"),
        Kind::Size => format!("ask.uints({engine:?}, {v}, 3)?;"),
        Kind::Matrix => format!("ask.matrix_arg({engine:?}, {v}.as_ptr())?;"),
        Kind::Rings => panic!("two fields"),
    }
}

/// What an argument is when nobody sets it.
fn default(arg: &Entry) -> Option<String> {
    let (_, engine, kind, from, default, _) = *arg;
    let value = default.filter(|_| from == Goes::Arg)?;
    Some(match kind {
        Kind::Number if value == "inf" => {
            format!("ask.arg({engine:?}, Arg::Number(f64::INFINITY));")
        }
        Kind::Number => {
            let value: f64 = value.parse().expect("a number");
            format!("ask.arg({engine:?}, Arg::Number({value:?}));")
        }
        Kind::Count => format!("ask.arg({engine:?}, Arg::Count({value}));"),
        Kind::Flag => format!("ask.arg({engine:?}, Arg::Flag({value}));"),
        Kind::Choice(_) => {
            number(kind, value);
            format!("ask.arg({engine:?}, Arg::Text({value:?}));")
        }
        Kind::Size => format!("ask.arg({engine:?}, Arg::Uints(vec![{value}; 3].into()));"),
        _ => panic!("{engine} cannot have a default"),
    })
}

/// The settings of an operation, in the order of the struct. New ones go to
/// the end of the table, so they get to the end here, too.
pub fn fields(op: &Op) -> Vec<Field> {
    let mut all = Vec::new();
    let mut own = |name: &str, kind, doc: &str, code: String| {
        all.push(Field {
            name: name.into(),
            kind,
            doc: doc.into(),
            code,
        });
    };
    if op.checks {
        own(
            "reject",
            Kind::Choice("Defect"),
            "The defects that are an error, as bits of `CraterDefect`.",
            "ask.reject(own.reject)?;".into(),
        );
        own(
            "crease_angle",
            Kind::Number,
            "For creases in `reject`, in degrees. Default: 30.",
            "ask.crease_angle(own.crease_angle)?;".into(),
        );
    }
    if op.name == "preview" || op.meshes == Meshes::Chain {
        own(
            "place",
            Kind::Matrix,
            "Where the first mesh is: 16 numbers, column after column.",
            "ask.first_place(&own.place)?;".into(),
        );
    } else if matches!(op.meshes, Meshes::Two | Meshes::Cut | Meshes::Many) {
        own(
            "places",
            Kind::Floats(16),
            "Where the meshes are: a matrix for each of them, with 16 numbers, column after column.",
            "ask.places(own.places, own.places_count)?;".into(),
        );
    }
    if op.inline {
        return all;
    }
    for arg in op.settings {
        if arg.2 == Kind::Rings {
            let sizes = "How many corners each hole has.";
            let holes = ("holes", "holes", Kind::Doubles(2), Goes::Arg, None, "");
            let count = (
                "hole_sizes",
                "hole_sizes",
                Kind::Uints(1),
                Goes::Arg,
                None,
                "",
            );
            own(
                "holes",
                Kind::Doubles(2),
                "The corners of all holes, one after the other.",
                take(&holes, "own.holes"),
            );
            own(
                "hole_sizes",
                Kind::Uints(1),
                sizes,
                take(&count, "own.hole_sizes"),
            );
            continue;
        }
        let mut doc = c_doc(arg.5);
        if let Some(default) = arg.4
            && !doc.contains("Default")
        {
            let default = match arg.2 {
                Kind::Choice(_) => format!("`{default}`"),
                _ => default.replace("inf", "no limit"),
            };
            doc = format!("{doc} Default: {default}.");
        }
        own(arg.0, arg.2, &doc, take(arg, &format!("own.{}", arg.0)));
    }
    all
}

pub fn field_type(kind: Kind) -> &'static str {
    match kind {
        Kind::Number => "f64",
        Kind::Count => "u32",
        Kind::Flag => "u8",
        Kind::Choice("Defect") => "u32",
        Kind::Choice(_) => "i32",
        Kind::Floats(_) => "*const f32",
        Kind::Doubles(_) => "*const f64",
        Kind::Uints(_) => "*const u32",
        Kind::Place => "[f64; 3]",
        Kind::Matrix => "[f32; 16]",
        Kind::Size => "[u32; 3]",
        Kind::Rings => panic!("two fields"),
    }
}

pub fn is_array(kind: Kind) -> bool {
    matches!(kind, Kind::Floats(_) | Kind::Doubles(_) | Kind::Uints(_))
}

pub fn has_settings(op: &Op) -> bool {
    !fields(op).is_empty()
}

fn c_doc(text: &str) -> String {
    text.trim().to_owned()
}

/// Name, type and explanation of the parameters.
fn parameters(op: &Op) -> Vec<(String, String)> {
    let mut all: Vec<(String, String)> = Vec::new();
    let mut put = |name: &str, kind: &str| all.push((name.into(), kind.into()));
    let operation = op.need.iter().filter(|arg| arg.0 == "operation");
    for arg in operation {
        put(arg.0, "i32");
    }
    match op.meshes {
        Meshes::None => {}
        Meshes::One(name) => put(name, "*const CraterMesh"),
        Meshes::Two => {
            put("first", "*const CraterMesh");
            put("second", "*const CraterMesh");
        }
        Meshes::Cut => {
            put("mesh", "*const CraterMesh");
            put("others", "*const *const CraterMesh");
            put("count", "usize");
        }
        Meshes::Chain => {
            put("mesh", "*const CraterMesh");
            put("steps", "*const CraterStep");
            put("count", "usize");
        }
        Meshes::Many => {
            put("meshes", "*const *const CraterMesh");
            put("count", "usize");
        }
    }
    let inline = op.settings.iter().filter(|_| op.inline);
    for arg in op
        .need
        .iter()
        .filter(|arg| arg.0 != "operation")
        .chain(inline)
    {
        let kind = match arg.2 {
            Kind::Place => "*const f64",
            Kind::Size => "*const u32",
            kind => field_type(kind),
        };
        put(arg.0, kind);
        if is_array(arg.2) {
            put(&many(arg.0), "usize");
        }
    }
    if has_settings(op) {
        put(
            "settings",
            &format!("*const Crater{}Settings", pascal(op.name)),
        );
    }
    all
}

fn settings(op: &Op, out: &mut String) {
    let all = fields(op);
    let (name, bits) = (format!("Crater{}Settings", pascal(op.name)), upper(op.name));
    let what = if op.name == "read" {
        "read_file".into()
    } else {
        op.name.to_owned()
    };
    let mut constants = String::new();
    write!(
        out,
        "/// Settings of `crater_{what}`. Begin with `{bits_init}`, and add the bit of\n\
         /// every setting that you change to `set`. All others keep their default.\n\
         #[repr(C)]\n#[derive(Clone, Copy)]\npub struct {name} {{\n\
         /// The size of this struct.\n    pub struct_size: u32,\n    pub reserved: u32,\n\
         /// Which settings are there, as bits such as `CRATER_{bits}_{first}`.\n    pub set: u64,\n",
        bits_init = format_args!("CRATER_{bits}_SETTINGS_INIT"),
        first = upper(&all[0].name),
    )
    .expect("memory");
    for (i, field) in all.iter().enumerate() {
        let (own, kind) = (&field.name, field_type(field.kind));
        out.push_str(&wrapped(&field.doc, "    /// "));
        writeln!(out, "    pub {own}: {kind},").expect("memory");
        if is_array(field.kind) {
            let each = match field.kind {
                Kind::Floats(16) => "How many matrices there are.",
                Kind::Doubles(3) | Kind::Floats(3) => {
                    "How many of them there are, with three numbers each."
                }
                Kind::Doubles(2) | Kind::Floats(2) => {
                    "How many of them there are, with two numbers each."
                }
                _ => "How many numbers there are.",
            };
            writeln!(out, "    /// {each}\n    pub {own}_count: usize,").expect("memory");
        }
        let bit = format!("CRATER_{bits}_{}", upper(own));
        writeln!(constants, "pub const {bit}: u64 = {:#x};", 1u64 << i).expect("memory");
    }
    writeln!(out, "}}\n{constants}").expect("memory");
    writeln!(
        out,
        "// All zeros are no settings.\nunsafe impl Zeroable for {name} {{}}\n\
         impl Settings for {name} {{\n    const ALL: u64 = {:#x};\n    fn set(&self) -> u64 {{\n        self.set\n    }}\n}}\n",
        (1u128 << all.len()) - 1
    )
    .expect("memory");
}

/// The function that collects everything for the engine.
fn ask(op: &Op, out: &mut String) {
    let list = parameters(op);
    let params: Vec<_> = list
        .iter()
        .map(|(name, kind)| format!("{name}: {kind}"))
        .collect();
    writeln!(
        out,
        "unsafe fn ask_{}<'a>({}) -> Result<Ask<'a>> {{\n    unsafe {{\n        let mut ask = Ask::new({:?}, {:?});",
        op.name,
        params.join(", "),
        op.name,
        op.engine
    )
    .expect("memory");
    let mut line = |text: &str| writeln!(out, "        {text}").expect("memory");
    match op.meshes {
        Meshes::None => {}
        Meshes::One(name) => line(&format!("ask.maybe_mesh({name}, {name:?});")),
        Meshes::Two => {
            line("ask.mesh(first, \"first\")?;");
            line("ask.mesh(second, \"second\")?;");
        }
        Meshes::Cut => {
            line("ask.mesh(mesh, \"mesh\")?;");
            line("ask.meshes(others, count, \"others\")?;");
        }
        Meshes::Chain => {
            line("ask.mesh(mesh, \"mesh\")?;");
            line("ask.steps(steps, count)?;");
        }
        Meshes::Many => line("ask.meshes(meshes, count, \"meshes\")?;"),
    }
    for arg in op
        .need
        .iter()
        .chain(op.settings.iter().filter(|_| op.inline))
    {
        line(&take(arg, arg.0));
    }
    let all = fields(op);
    if !all.is_empty() {
        line("let own = Settings::read(settings)?;");
        for field in &all {
            let arg = op.settings.iter().find(|arg| arg.0 == field.name);
            let bit = format!("CRATER_{}_{}", upper(op.name), upper(&field.name));
            line(&format!("if own.has({bit}) {{ {} }}", field.code));
            if let Some(default) = arg.and_then(default) {
                line(&format!("else {{ {default} }}"));
            }
        }
    }
    out.push_str("        Ok(ask)\n    }\n}\n\n");
}

/// What the result has, for the header.
fn result_doc(op: &Op, kept: bool) -> String {
    if op.out == "Mesh" {
        return String::new();
    }
    let many = |name: &str| match name {
        "Contours" => {
            "The result is a list of lines. Each has `points`, `closed`, `kinds` and `triangles`."
        }
        "ContourLayers" => {
            "The result is a list with a list of lines for each layer. A line has `points`, `closed`, `kinds` and `triangles`."
        }
        "MeshList" => "The result is a list of meshes. Where one is missing it has nothing.",
        "ImprintPair" => {
            "The result is a list with two objects, one for each mesh, with `mesh`, `sources` and `edges`."
        }
        "Flags" => "The result is an array of bytes, 0 or 1.",
        _ => "The result is an array.",
    };
    let name = op.out.trim_end_matches('?');
    let Some(shape) = SHAPES.iter().find(|shape| shape.name == name) else {
        return many(op.out).into();
    };
    let _ = kept;
    let fields: Vec<_> = shape
        .fields
        .iter()
        .map(|(name, _, doc)| match doc.trim() {
            "" => format!("- `{name}`"),
            doc => format!("- `{name}`: {doc}"),
        })
        .collect();
    let none = if op.out.ends_with('?') {
        ", or nothing"
    } else {
        ""
    };
    format!("The result is an object{none}:\n{}", fields.join("\n"))
}

fn doc(op: &Op, more: &str, out: &mut String) {
    let mut parts = vec![c_doc(op.doc)];
    for arg in op
        .need
        .iter()
        .chain(op.settings.iter().filter(|_| op.inline))
    {
        let kind = match arg.2 {
            Kind::Floats(n) | Kind::Doubles(n) if n > 1 => format!("{n} numbers each. "),
            Kind::Place => "three numbers. ".into(),
            Kind::Size => "three counts. ".into(),
            Kind::Choice(name) => format!("a `Crater{name}`. "),
            _ => String::new(),
        };
        let text = format!("{kind}{}", arg.5.trim());
        if !text.is_empty() {
            parts.push(format!("`{}`: {}", arg.0, text.trim()));
        }
    }
    if !more.is_empty() {
        parts.push(more.into());
    }
    let text: Vec<_> = parts
        .iter()
        .flat_map(|part| part.split('\n').chain([""]))
        .map(|line| {
            if line.is_empty() {
                "///\n".into()
            } else {
                wrapped(line, "/// ")
            }
        })
        .collect();
    out.push_str(text.concat().trim_end_matches("///\n"));
}

struct Place {
    prefix: &'static str,
    more: String,
    gpu: bool,
    keep: bool,
    chain: bool,
}

/// Results that hold a mesh or a list of them have the meshes on the GPU and
/// everything else here.
pub fn holds_mesh(op: &Op) -> bool {
    let shape = SHAPES.iter().find(|shape| shape.name == op.out);
    matches!(op.out, "MeshList" | "ImprintPair") || shape.is_some_and(|shape| shape.generic)
}

fn function(op: &Op, place: &Place, out: &mut String) {
    let mut list = parameters(op);
    if place.chain {
        for own in &mut list {
            if own.1 == "*const CraterMesh" {
                own.1 = "*const CraterGpuMesh".into();
            }
        }
    }
    let (kind, finish) = match (op.out == "Mesh", place.keep) {
        (true, false) => ("CraterMesh", "mesh()?"),
        (true, true) => ("CraterGpuMesh", "gpu_mesh()?"),
        (false, true) if !holds_mesh(op) => ("CraterGpuResult", "kept()?"),
        (false, _) => ("CraterResult", "node()?"),
    };
    let mut params: Vec<_> = list
        .iter()
        .map(|(name, kind)| format!("{name}: {kind}"))
        .collect();
    if place.gpu {
        params.insert(0, "gpu: *const CraterGpu".into());
    }
    params.push(format!("out: *mut *mut {kind}"));
    doc(op, &place.more, out);
    let (mesh, names): (&str, Vec<_>) = (
        list.first().map_or("", |own| &own.0),
        list.iter()
            .enumerate()
            .map(|(i, own)| match place.chain && i == 0 {
                true => "std::ptr::null()".into(),
                false => own.0.clone(),
            })
            .collect(),
    );
    let run = match (place.gpu, place.chain) {
        (false, _) => "ask.cpu()?".into(),
        (true, false) => format!(
            "ask.gpu(&object(gpu, \"gpu\")?.0, None, {})?.{finish}",
            place.keep
        ),
        (true, true) => format!(
            "ask.gpu(&object(gpu, \"gpu\")?.0, Some(object({mesh}, {mesh:?})?), {})?.{finish}",
            place.keep
        ),
    };
    let give = match (kind, place.gpu) {
        ("CraterMesh", false) => format!("give(out, Left::Here({run}).mesh()?);"),
        ("CraterResult", _) => format!("give(out, CraterResult::new({run}));"),
        ("CraterGpuResult", _) => format!("if let Some(kept) = {run} {{ give(out, kept); }}"),
        _ => format!("give(out, {run});"),
    };
    writeln!(
        out,
        "#[unsafe(no_mangle)]\npub unsafe extern \"C\" fn crater_{}{}({}) -> CraterStatus {{\n    \
         call(|| unsafe {{\n        let out = place(out)?;\n        let ask = ask_{}({})?;\n        \
         {give}\n        Ok(())\n    }})\n}}\n",
        place.prefix,
        op.name,
        params.join(", "),
        op.name,
        names.join(", "),
    )
    .expect("memory");
}

pub fn write() -> String {
    let mut out = String::from(
        "//! Written by `cargo run -p crater-c-gen` from its table. Change that instead.\n\
         #![allow(non_camel_case_types, unused_unsafe)]\n\
         #![allow(clippy::doc_lazy_continuation, clippy::too_many_arguments, clippy::useless_conversion)]\n\
         use bytemuck::Zeroable;\nuse crater_bind::Result;\nuse crater_bind::host::Value;\n\n\
         use crate::ask::{Arg, Ask, Settings, choice};\n\
         use crate::gpu::{CraterGpu, CraterGpuBatch, CraterGpuMesh, CraterGpuPreview, CraterGpuResult, Left};\n\
         use crate::mesh::CraterMesh;\n\
         use crate::status::{CraterStatus, call, give, object, place};\n\
         use crate::value::CraterResult;\n\n",
    );
    for (name, all) in CHOICES {
        let bits = upper_type(name);
        writeln!(
            out,
            "#[repr(C)]\n#[derive(Clone, Copy)]\npub enum Crater{name} {{"
        )
        .expect("memory");
        for (i, one) in all.iter().enumerate() {
            writeln!(out, "    CRATER_{bits}_{} = {i},", upper(one)).expect("memory");
        }
        let names = choices(name);
        writeln!(
            out,
            "}}\nimpl Crater{name} {{\n    pub(crate) const NAMES: &[&'static str] = &{names:?};\n}}\n"
        )
        .expect("memory");
    }
    out.push_str("/// What `reject` can refuse. Add them together.\n#[repr(C)]\n#[derive(Clone, Copy)]\npub enum CraterDefect {\n");
    for (i, (name, doc)) in DEFECTS.iter().enumerate() {
        writeln!(
            out,
            "    /// {doc}\n    CRATER_DEFECT_{} = {},",
            upper(name),
            1u32 << i
        )
        .expect("memory");
    }
    out.push_str("}\n\n");
    out.push_str(
        "/// One cut of `crater_boolean_chain`.\n#[repr(C)]\n#[derive(Clone, Copy)]\npub struct CraterStep {\n    \
         pub mesh: *const CraterMesh,\n    \
         /// Where the mesh is: 16 numbers, column after column. NULL is no movement.\n    pub place: *const f32,\n    \
         /// A `CraterBooleanOperation`.\n    pub operation: i32,\n    \
         /// 1 when the mesh is an open surface, and the space behind it counts as its inside.\n    pub sheet: u8,\n}\n\n",
    );
    for op in OPS.iter().chain(OTHERS) {
        if has_settings(op) {
            settings(op, &mut out);
        }
    }
    // Reading has a function of its own.
    out.push_str("impl CraterReadSettings {\n    pub(crate) fn options(&self) -> Result<crater_bind::host::Fields> {\n        let own = self;\n        let mut ask = Ask::new(\"read_mesh\", \"read_mesh\");\n");
    for field in fields(&OTHERS[0]) {
        writeln!(
            out,
            "        if own.has(CRATER_READ_{}) {{ {} }}",
            upper(&field.name),
            field.code
        )
        .expect("memory");
    }
    out.push_str("        Ok(ask.options())\n    }\n}\n\n");
    for op in OPS {
        ask(op, &mut out);
        let result = result_doc(op, false);
        let mut each = |prefix, more: String, gpu, keep, chain| {
            let place = Place {
                prefix,
                more,
                gpu,
                keep,
                chain,
            };
            function(op, &place, &mut out);
        };
        each("", result.clone(), false, false, false);
        if !op.gpu {
            continue;
        }
        let stays = match (op.out == "Mesh", holds_mesh(op)) {
            (true, _) => "The mesh stays on the GPU.".to_owned(),
            (false, true) => format!("The meshes stay on the GPU.\n{result}"),
            (false, false) if op.out.ends_with('?') => {
                "The result stays on the GPU. `out` is NULL when there is none.".into()
            }
            _ => "The result stays on the GPU.".into(),
        };
        let chained = "This one takes a mesh that is only on the GPU.";
        each(
            "gpu_",
            format!("It runs on the GPU, and the result comes back.\n{result}"),
            true,
            false,
            false,
        );
        each("gpu_keep_", stays.clone(), true, true, false);
        if op.chains {
            each(
                "gpu_chain_",
                format!("{chained}\n{result}"),
                true,
                false,
                true,
            );
            each(
                "gpu_chain_keep_",
                format!("{chained} {stays}"),
                true,
                true,
                true,
            );
        }
        if op.together {
            let list = parameters(op);
            let params: Vec<_> = list
                .iter()
                .map(|(name, kind)| format!("{name}: {kind}"))
                .collect();
            let names: Vec<_> = list.iter().map(|own| own.0.as_str()).collect();
            writeln!(
                out,
                "/// Adds a `crater_gpu_{0}` to a batch.\n#[unsafe(no_mangle)]\n\
                 pub unsafe extern \"C\" fn crater_gpu_batch_{0}<'a>(batch: *mut CraterGpuBatch<'a>, {1}) -> CraterStatus {{\n    \
                 call(|| unsafe {{ CraterGpuBatch::add(batch, ask_{0}({2})?)?; Ok(()) }})\n}}\n",
                op.name,
                params.join(", "),
                names.join(", ")
            )
            .expect("memory");
        }
    }
    let preview = &OTHERS[1];
    ask(preview, &mut out);
    let list = parameters(preview);
    let params: Vec<_> = list
        .iter()
        .map(|(name, kind)| format!("{name}: {kind}"))
        .collect();
    let names: Vec<_> = list.iter().map(|own| own.0.as_str()).collect();
    writeln!(
        out,
        "/// Prepares a Boolean of two meshes that runs again whenever the second one\n/// moves. Both stay on the GPU. `operation` is a `CraterBooleanOperation`. Call\n/// `crater_gpu_preview_move` for the first result.\n#[unsafe(no_mangle)]\n\
         pub unsafe extern \"C\" fn crater_gpu_preview_new(gpu: *const CraterGpu, {}, out: *mut *mut CraterGpuPreview) -> CraterStatus {{\n    \
         call(|| unsafe {{ CraterGpuPreview::start(gpu, ask_preview({})?, out)?; Ok(()) }})\n}}",
        params.join(", "),
        names.join(", ")
    )
    .expect("memory");
    out
}

/// The macros that a struct of settings begins with.
pub fn starts() -> String {
    let mut out = String::from("\n/* Settings begin with one of these. */\n");
    for op in OPS.iter().chain(OTHERS).filter(|op| has_settings(op)) {
        let name = format!("Crater{}Settings", pascal(op.name));
        let zeros: String = fields(op)
            .iter()
            .map(|field| match field.kind {
                Kind::Place | Kind::Matrix | Kind::Size => ", {0}",
                kind if is_array(kind) => ", 0, 0",
                _ => ", 0",
            })
            .collect();
        writeln!(
            out,
            "#define CRATER_{}_SETTINGS_INIT \\\n  {{sizeof({name}), 0, 0{zeros}}}",
            upper(op.name)
        )
        .expect("memory");
    }
    out
}
