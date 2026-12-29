//! `#[wasm_bindgen]` for builds that are not for the web: it exports nothing
//! and takes the marks for JavaScript off, so that one source serves all.
use proc_macro::{Delimiter, Group, TokenStream, TokenTree};

#[proc_macro_attribute]
pub fn wasm_bindgen(_options: TokenStream, item: TokenStream) -> TokenStream {
    plain(item)
}

fn plain(tokens: TokenStream) -> TokenStream {
    let mut out: Vec<TokenTree> = Vec::new();
    for token in tokens {
        let TokenTree::Group(group) = token else {
            out.push(token);
            continue;
        };
        let after_hash =
            matches!(out.last(), Some(TokenTree::Punct(mark)) if mark.as_char() == '#');
        if after_hash && group.delimiter() == Delimiter::Bracket && is_mark(&group) {
            out.pop();
            continue;
        }
        let mut inner = Group::new(group.delimiter(), plain(group.stream()));
        inner.set_span(group.span());
        out.push(inner.into());
    }
    out.into_iter().collect()
}

fn is_mark(group: &Group) -> bool {
    let first = group.stream().into_iter().next();
    first.is_some_and(|token| token.to_string() == "wasm_bindgen")
}
