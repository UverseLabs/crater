//! Writes everything about the C and C# packages that follows from the table
//! of operations:
//!
//! - `crates/crater-c/src/generated.rs`: the typed functions
//! - `crates/crater-c/include/crater.h`: the header
//! - `packages/csharp/src/Crater/Generated/`: the C# code
//!
//! `cargo run -p crater-c-gen` writes the files, and with `--check` it only
//! says which ones are old.
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

mod names;
mod rust;
mod sharp;
mod table;

/// The same style as the rest of the source.
fn formatted(source: &str) -> String {
    use std::io::Write;
    let mut tool = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("rustfmt is part of Rust");
    let mut stdin = tool.stdin.take().expect("it has one");
    stdin
        .write_all(source.as_bytes())
        .expect("rustfmt reads it");
    drop(stdin);
    let done = tool.wait_with_output().expect("rustfmt ends");
    assert!(done.status.success(), "the generated code is no Rust");
    String::from_utf8(done.stdout).expect("text")
}

fn header(root: &Path, generated: &str) -> String {
    let mut config = cbindgen::Config {
        language: cbindgen::Language::C,
        cpp_compat: true,
        pragma_once: false,
        include_guard: Some("CRATER_H".into()),
        header: Some(
            "/* Crater: Booleans, repair and other work on triangle meshes, on the CPU and the GPU.\n *\n \
             * Every function returns a CraterStatus, and crater_last_error() explains it.\n *\n \
             * Crater copies what you pass in. What you get through `out` is yours, and has a\n \
             * function of its own that frees it. Pointers into an object belong to the object.\n \
             * Any thread can use any object, also several at once, but free it only once.\n *\n \
             * Written by cbindgen from crates/crater-c. Change that instead. MIT licensed. */"
                .into(),
        ),
        trailer: Some(rust::starts()),
        documentation_style: cbindgen::DocumentationStyle::C99,
        usize_is_size_t: true,
        style: cbindgen::Style::Both,
        line_length: 100,
        ..Default::default()
    };
    config.enumeration.prefix_with_name = false;
    config.export.include = table::CHOICES
        .iter()
        .map(|own| format!("Crater{}", own.0))
        .collect();
    let more = [
        "CraterDefect",
        "CraterGpuText",
        "CraterGpuFormat",
        "CraterGpuSystem",
    ];
    config.export.include.extend(more.map(String::from));
    config.export.exclude = vec!["Settings".into()];
    config.function.sort_by = Some(cbindgen::SortKey::None);
    let mut builder = cbindgen::Builder::new().with_config(config);
    let source = root.join("crates/crater-c/src");
    for file in ["status", "mesh", "value", "details", "gpu", "gpu_share"] {
        builder = builder.with_src(source.join(format!("{file}.rs")));
    }
    let own = std::env::temp_dir().join(format!("crater-c-generated-{}.rs", std::process::id()));
    std::fs::write(&own, generated).expect("a temporary file");
    let bindings = builder
        .with_src(&own)
        .generate()
        .expect("cbindgen reads the source");
    let _ = std::fs::remove_file(&own);
    let mut text = Vec::new();
    bindings.write(&mut text);
    let text = String::from_utf8(text).expect("text");
    without_tests(&text)
}

/// The header has no functions that only the tests need.
fn without_tests(text: &str) -> String {
    let blocks = text
        .split("\n\n")
        .filter(|block| !block.contains(" crater_test_"));
    let mut out = String::new();
    let mut before = "";
    for block in blocks {
        // The bits of the settings stand together.
        let bit = |own: &str| own.starts_with("#define CRATER_") && !own.contains("_REJECT ");
        if !out.is_empty() {
            out.push_str(if bit(block) && before.starts_with("#define CRATER_") {
                "\n"
            } else {
                "\n\n"
            });
        }
        out.push_str(block);
        before = block;
    }
    out
}

fn main() -> ExitCode {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let check = std::env::args().any(|arg| arg == "--check");
    let generated = formatted(&rust::write());
    let mut files = vec![
        (
            "crates/crater-c/include/crater.h".to_owned(),
            header(&root, &generated),
        ),
        (
            "crates/crater-c/src/generated.rs".to_owned(),
            generated.clone(),
        ),
    ];
    let folder = "packages/csharp/src/Crater/Generated";
    for (name, text) in sharp::write(&root, &generated) {
        files.push((format!("{folder}/{name}"), text));
    }
    let tests = "packages/csharp/tests/Crater.Tests/Generated/Calls.g.cs";
    files.push((tests.into(), sharp::calls()));
    let tests = "packages/csharp/tests/Crater.Tests/Generated/Plugins.g.cs";
    files.push((tests.into(), sharp::plugins()));
    let mut old = 0;
    for (name, text) in files {
        let path = root.join(&name);
        if std::fs::read_to_string(&path).is_ok_and(|own| own == text) {
            continue;
        }
        old += 1;
        if check {
            println!("{name} is old: cargo run -p crater-c-gen");
        } else {
            std::fs::create_dir_all(path.parent().expect("it is in a folder")).expect("a folder");
            std::fs::write(&path, text).expect("a file");
            println!("{name}");
        }
    }
    if check && old > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
