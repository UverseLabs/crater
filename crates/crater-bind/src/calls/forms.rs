//! What the arrays of a result are, and how names are written.

/// `rmsAToB` becomes `rms_a_to_b`.
pub fn snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 8);
    for c in name.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// How an array looks.
#[derive(Clone, Copy, PartialEq)]
pub enum Form {
    List,
    /// Rows of so many numbers.
    Rows(usize),
    /// Both ends of a line, or of an edge.
    Ends,
    /// Four rows of four. The engine has them column after column.
    Matrix,
    Flags,
}

impl Form {
    pub fn shape(self, length: usize) -> Vec<usize> {
        match self {
            Self::Rows(n) => vec![length / n, n],
            Self::Ends => vec![length / 6, 2, 3],
            Self::Matrix => vec![4, 4],
            _ => vec![length],
        }
    }
}

/// What the array with this name is. `kind` is that of `Value`. A single list
/// has the name `values`.
pub fn form(operation: &str, name: &str, kind: &str) -> Form {
    use Form::{Ends, Flags, List, Matrix, Rows};
    let real = kind.starts_with('f');
    match (operation, name) {
        ("contains", "values") => Flags,
        ("contacts", "flat") | ("compare_points", "used") => Flags,
        ("edges" | "sharp_edges" | "slice" | "open_edges", "values") => Ends,
        ("imprint" | "self_imprint", "edges") => Ends,
        ("collisions" | "self_collisions", "values") => Rows(2),
        ("triangle_neighbors" | "triangulate_points", "values") => Rows(3),
        ("vertex_normals" | "face_normals" | "estimate_normals", "values") => Rows(3),
        ("curvature_directions", "min" | "max") => Rows(3),
        ("triangulate", "points") | ("compare_points", "points") => Rows(2),
        ("triangulate", "indices" | "edges") => Rows(3),
        ("contacts", "triangles") => Rows(2),
        ("raycast", "hits") | (_, "places") if real => Rows(4),
        (_, "places" | "crossings" | "doubleTriangles") => Rows(2),
        (_, "covariance" | "vertexCovariance") => Rows(3),
        (_, "points" | "normals" | "corners" | "touches") if real => Rows(3),
        (_, "matrix") => Matrix,
        _ => List,
    }
}

/// Whether a number with this name is a whole one.
pub fn is_count(name: &str) -> bool {
    [
        "count",
        "edges",
        "flipped",
        "iterations",
        "parts",
        "pinchedVertices",
        "places",
        "points",
        "rims",
        "triangleA",
        "triangleB",
        "tunnels",
        "usedA",
        "usedB",
        "vertices",
    ]
    .contains(&name)
}

/// `rms_a_to_b` becomes `rmsAToB`.
pub fn camel(name: &str) -> String {
    let mut parts = name.split('_');
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let mut letters = part.chars();
        out.extend(letters.next().map(|c| c.to_ascii_uppercase()));
        out.extend(letters);
    }
    out
}

/// Names of settings in a message become `snake_case`, and names of types stay.
pub fn in_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let (mut before, mut small) = (' ', false);
    for c in text.chars() {
        if !before.is_ascii_alphanumeric() {
            small = c.is_ascii_lowercase();
        }
        if small && c.is_ascii_uppercase() && before.is_ascii_lowercase() {
            out.push('_');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
        before = c;
    }
    out
}
