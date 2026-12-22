use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn main() {
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").unwrap();
    let repository = Path::new(&manifest_dir).join("../..");
    let commit = git_output(&repository, &["rev-parse", "HEAD"]);
    let dirty = !git_output(
        &repository,
        &[
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates",
        ],
    )
    .is_empty();
    let source_state = format!("{commit}{}", if dirty { "-dirty" } else { "-clean" });
    println!("cargo:rustc-env=CRATER_BINARY_SOURCE_STATE={source_state}");
    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_owned());
    println!("cargo:rustc-env=CRATER_BUILD_PROFILE={profile}");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    const RELEASE_OVERRIDE_KEYS: &[&str] = &[
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
        "CARGO_PROFILE_RELEASE_DEBUG",
        "CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS",
        "CARGO_PROFILE_RELEASE_INCREMENTAL",
        "CARGO_PROFILE_RELEASE_LTO",
        "CARGO_PROFILE_RELEASE_OPT_LEVEL",
        "CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS",
        "CARGO_PROFILE_RELEASE_PANIC",
        "CARGO_PROFILE_RELEASE_RPATH",
        "CARGO_PROFILE_RELEASE_SPLIT_DEBUGINFO",
        "CARGO_PROFILE_RELEASE_STRIP",
    ];
    for key in RELEASE_OVERRIDE_KEYS {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let mut profile_overrides = env::vars()
        .filter(|(key, _)| key.starts_with("CARGO_PROFILE_RELEASE_"))
        .collect::<Vec<_>>();
    profile_overrides.sort_unstable();
    let overrides = profile_overrides
        .into_iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join("\n");
    let flags = format!(
        "Cargo.toml profile.{profile}; CARGO_ENCODED_RUSTFLAGS_HEX={}; CARGO_PROFILE_RELEASE_OVERRIDES_HEX={}",
        hex(rustflags.as_bytes()),
        hex(overrides.as_bytes())
    );
    println!("cargo:rustc-env=CRATER_BUILD_FLAGS={flags}");
    // A linked worktree has a `.git` file, not a `.git` directory. Ask Git
    // for its real administrative paths so a new commit rebuilds provenance.
    let git_path = |name: &str| {
        let reported = git_output(&repository, &["rev-parse", "--git-path", name]);
        let path = Path::new(&reported);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            repository.join(path)
        }
    };
    let head_path = git_path("HEAD");
    println!("cargo:rerun-if-changed={}", head_path.display());
    if let Ok(head) = fs::read_to_string(&head_path)
        && let Some(reference) = head.trim().strip_prefix("ref: ")
    {
        println!(
            "cargo:rerun-if-changed={}",
            git_path(reference).display()
        );
    }
    println!(
        "cargo:rerun-if-changed={}",
        git_path("packed-refs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        repository.join("crates/crater/src").display()
    );
    println!("cargo:rerun-if-changed=src");
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        result.push(char::from(DIGITS[(byte >> 4) as usize]));
        result.push(char::from(DIGITS[(byte & 0xf) as usize]));
    }
    result
}

fn git_output(repository: &Path, arguments: &[&str]) -> String {
    Command::new("git")
        .args(arguments)
        .current_dir(repository)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}
