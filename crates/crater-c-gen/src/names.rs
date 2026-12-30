//! Names and texts in the style of each language.
use crate::table::{CHOICES, Kind, OPS, OTHERS, SHAPES};

/// `convex_hull_2d` becomes `ConvexHull2d`, and `stl-ascii` `StlAscii`.
pub fn pascal(name: &str) -> String {
    let part = |part: &str| {
        let mut letters = part.chars();
        let first = letters.next().map(|c| c.to_ascii_uppercase());
        first.into_iter().chain(letters).collect::<String>()
    };
    name.split(['_', '-']).map(part).collect()
}

pub fn upper(name: &str) -> String {
    name.replace('-', "_").to_ascii_uppercase()
}

/// `FlatRule` becomes `FLAT_RULE`.
pub fn upper_type(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

pub fn choices(name: &str) -> &'static [&'static str] {
    let found = CHOICES.iter().find(|own| own.0 == name);
    found.unwrap_or_else(|| panic!("no choice {name}")).1
}

/// The number of a choice.
pub fn number(kind: Kind, value: &str) -> usize {
    let Kind::Choice(name) = kind else {
        panic!("{value} is no choice")
    };
    let at = choices(name).iter().position(|own| *own == value);
    at.unwrap_or_else(|| panic!("{name} has no {value}"))
}

/// Every name in the table that a text can mean.
fn is_known(word: &str) -> bool {
    let all = || OPS.iter().chain(OTHERS);
    all().any(|op| op.name == word || op.need.iter().chain(op.settings).any(|a| a.0 == word))
        || SHAPES
            .iter()
            .any(|shape| shape.fields.iter().any(|field| field.0 == word))
        || ["reject", "crease_angle"].contains(&word)
}

/// Rewrites what stands between backticks.
pub fn coded(text: &str, code: impl Fn(&str) -> String) -> String {
    let mut out = String::new();
    for (i, part) in text.split('`').enumerate() {
        if i % 2 == 0 {
            out.push_str(part);
        } else {
            out.push_str(&code(part));
        }
    }
    out
}

/// The names inside a piece of code, as C# has them.
pub fn sharp_code(code: &str) -> String {
    let mut out = String::new();
    let mut word = String::new();
    let put = |word: &mut String, out: &mut String| {
        out.push_str(&match word.as_str() {
            word if is_known(word) => sharp(word),
            other => choice_of(other).unwrap_or_else(|| other.into()),
        });
        word.clear();
    };
    for c in code.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            put(&mut word, &mut out);
            out.push(c);
        }
    }
    put(&mut word, &mut out);
    out
}

fn choice_of(word: &str) -> Option<String> {
    let known = |own: &&(&str, &[&str])| own.1.contains(&word);
    CHOICES.iter().find(known).map(|_| sharp(word))
}

/// The name of an operation, a setting or a field in C#.
pub fn sharp(name: &str) -> String {
    pascal(name).replace("2d", "2D").replace("Uvs", "UVs")
}

/// Lines of a comment.
pub fn wrapped(text: &str, before: &str) -> String {
    let mut out = String::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && before.len() + line.len() + word.len() > 96 {
            out.push_str(&format!("{before}{line}\n"));
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        out.push_str(&format!("{before}{line}\n"));
    }
    out
}
