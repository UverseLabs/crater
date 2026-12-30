//! What the engine tells about its work, for those who ask.
use std::cell::RefCell;

use crater_bind::Result;
use crater_bind::calls::guarded;
use crater_bind::reports::{self, Input, Source};

use crate::status::{CraterStatus, call, give, place, wrong};
use crate::value::{CraterResult, Node, Numbers};

thread_local! {
    static CALLS: RefCell<Option<Vec<Node>>> = const { RefCell::new(None) };
}

/// Whether this thread collects details.
pub(crate) fn collects() -> bool {
    CALLS.with_borrow(Option::is_some)
}

/// Runs an operation, and notes what the engine tells if somebody wants to
/// know.
pub(crate) fn noted<T>(operation: &str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    if !collects() {
        return work();
    }
    reports::listen();
    let done = guarded(work);
    let heard = reports::heard();
    if done.is_ok() {
        let all = heard.notes.into_iter().map(|note| {
            Node::object([
                ("report", Node::told(note.report)),
                ("inputs", Node::list(note.inputs.into_iter().map(input))),
                ("vertices", Node::maybe_uints(note.vertices)),
            ])
        });
        let sources = heard.sources.into_iter();
        let node = Node::object([
            ("operation", Node::Text(crate::status::c_text(operation))),
            (
                "sources",
                Node::list(sources.map(|own| own.map_or(Node::Nothing, source))),
            ),
            ("reports", Node::list(all)),
        ]);
        CALLS.with_borrow_mut(|calls| calls.get_or_insert_default().push(node));
    }
    done
}

fn input(input: Input) -> Node {
    Node::object([
        ("triangles", Node::maybe_uints(input.triangles)),
        ("vertices", Node::maybe_uints(input.vertices)),
        ("triangle_meshes", Node::maybe_uints(input.meshes)),
        ("vertex_meshes", Node::maybe_uints(input.vertex_meshes)),
    ])
}

fn source(source: Source) -> Node {
    let several = |all: Vec<u32>| Node::maybe_uints((!all.is_empty()).then_some(all));
    let ints = |all| Node::Array(Numbers::Ints(all), 1);
    let vertices = source.vertices.map_or(Node::Nothing, |from| {
        Node::object([
            ("vertices", ints(from.vertices)),
            ("triangles", ints(from.triangles)),
            (
                "weights",
                Node::Array(Numbers::Floats(from.weights.into_flattened()), 3),
            ),
            ("meshes", several(from.inputs)),
        ])
    });
    Node::object([
        ("triangles", ints(source.triangles)),
        ("meshes", several(source.triangle_inputs)),
        ("vertices", vertices),
    ])
}

/// From here on Crater collects what the engine tells about every operation
/// of this thread: where each triangle and vertex of a result comes from, and
/// all reports. The operations take longer meanwhile. On the GPU they do not
/// take a mesh that is only there.
#[unsafe(no_mangle)]
pub extern "C" fn crater_details_start() -> CraterStatus {
    call(|| {
        CALLS.set(Some(Vec::new()));
        Ok(())
    })
}

/// Stops, and returns a list with one object for each operation. It has:
///
/// - `operation`: its name
/// - `sources`: for each mesh of the result where its parts come from:
///   `triangles`, `meshes` and `vertices`. The vertices have `vertices`,
///   `triangles`, `weights` and `meshes`. -1 stands for something new
/// - `reports`: a `report` with the fields that the Rust library gives it
///   (`crater_value_text` has its type, which ends with `Rows` when it is many
///   of them, with an array for each field), and `inputs` and `vertices`, which
///   say what its numbers mean
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_details_finish(out: *mut *mut CraterResult) -> CraterStatus {
    call(|| {
        let calls = CALLS.take();
        let out = unsafe { place(out) }?;
        let calls = calls.ok_or_else(|| wrong("crater_details_start was not called"))?;
        give(out, CraterResult::new(Node::list(calls)));
        Ok(())
    })
}
