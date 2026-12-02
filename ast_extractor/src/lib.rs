//! Walk a repository, parse every `.rs` file with `syn`, and emit one NDJSON
//! record per file describing its top-level and nested item spans.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use globset::{Glob, GlobSet, GlobSetBuilder};
use ignore::WalkBuilder;
use proc_macro2::Span;
use quote::ToTokens;
use rayon::prelude::*;
use serde::Serialize;
use syn::spanned::Spanned;
use syn::{ImplItem, Item, TraitItem, Type, UseTree};

/// A single extracted item. Lines are 1-based and inclusive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Node {
    pub kind: &'static str,
    pub name: String,
    pub start_line: usize,
    pub end_line: usize,
}

/// One parsed source file.
#[derive(Debug, Clone, Serialize)]
pub struct Record {
    pub path: String,
    pub code: String,
    pub nodes: Vec<Node>,
}

/// Counts reported on stderr after a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    pub parsed: usize,
    pub skipped: usize,
}

/// Parse `code` and return its item nodes in source order.
pub fn extract_nodes(code: &str) -> syn::Result<Vec<Node>> {
    let file = syn::parse_file(code)?;
    let mut nodes = Vec::new();
    for item in &file.items {
        visit_item(item, &mut nodes);
    }
    Ok(nodes)
}

fn push(nodes: &mut Vec<Node>, kind: &'static str, name: String, span: Span) {
    nodes.push(Node {
        kind,
        name,
        start_line: span.start().line,
        end_line: span.end().line,
    });
}

fn visit_item(item: &Item, nodes: &mut Vec<Node>) {
    match item {
        Item::Fn(f) => push(nodes, "function", f.sig.ident.to_string(), item.span()),
        Item::Struct(s) => push(nodes, "struct", s.ident.to_string(), item.span()),
        Item::Enum(e) => push(nodes, "enum", e.ident.to_string(), item.span()),
        Item::Const(c) => push(nodes, "const", c.ident.to_string(), item.span()),
        Item::Static(s) => push(nodes, "const", s.ident.to_string(), item.span()),
        Item::Type(t) => push(nodes, "type_alias", t.ident.to_string(), item.span()),
        Item::Use(u) => push(nodes, "use", use_tree_name(&u.tree), item.span()),
        Item::Impl(imp) => {
            let ty = type_name(&imp.self_ty);
            let name = match &imp.trait_ {
                Some((_, path, _)) => format!("{} for {}", path_name(path), ty),
                None => ty,
            };
            push(nodes, "impl", name, item.span());
            for impl_item in &imp.items {
                visit_impl_item(impl_item, nodes);
            }
        }
        Item::Trait(t) => {
            push(nodes, "trait", t.ident.to_string(), item.span());
            for trait_item in &t.items {
                visit_trait_item(trait_item, nodes);
            }
        }
        Item::Mod(m) => {
            if let Some((_, items)) = &m.content {
                push(nodes, "mod", m.ident.to_string(), item.span());
                for inner in items {
                    visit_item(inner, nodes);
                }
            }
        }
        _ => {}
    }
}

fn visit_impl_item(item: &ImplItem, nodes: &mut Vec<Node>) {
    match item {
        ImplItem::Fn(f) => push(nodes, "function", f.sig.ident.to_string(), item.span()),
        ImplItem::Const(c) => push(nodes, "const", c.ident.to_string(), item.span()),
        ImplItem::Type(t) => push(nodes, "type_alias", t.ident.to_string(), item.span()),
        _ => {}
    }
}

fn visit_trait_item(item: &TraitItem, nodes: &mut Vec<Node>) {
    // Only items with a default body carry code worth completing.
    match item {
        TraitItem::Fn(f) if f.default.is_some() => {
            push(nodes, "function", f.sig.ident.to_string(), item.span())
        }
        TraitItem::Const(c) if c.default.is_some() => {
            push(nodes, "const", c.ident.to_string(), item.span())
        }
        _ => {}
    }
}

fn path_name(path: &syn::Path) -> String {
    path.segments
        .last()
        .map(|seg| seg.ident.to_string())
        .unwrap_or_default()
}

fn type_name(ty: &Type) -> String {
    match ty {
        Type::Path(p) => path_name(&p.path),
        Type::Reference(r) => type_name(&r.elem),
        other => other.to_token_stream().to_string().replace(' ', ""),
    }
}

fn use_tree_name(tree: &UseTree) -> String {
    match tree {
        UseTree::Path(p) => format!("{}::{}", p.ident, use_tree_name(&p.tree)),
        UseTree::Name(n) => n.ident.to_string(),
        UseTree::Rename(r) => format!("{} as {}", r.ident, r.rename),
        UseTree::Glob(_) => "*".to_string(),
        UseTree::Group(g) => {
            let inner: Vec<String> = g.items.iter().map(use_tree_name).collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// Compile `--exclude` patterns into a matcher over repo-relative paths.
pub fn build_excludes(patterns: &[String]) -> Result<GlobSet, globset::Error> {
    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        builder.add(Glob::new(pattern)?);
    }
    builder.build()
}

/// List `.rs` files under `root` as `(relative_path, absolute_path)`, sorted by
/// relative path. Hidden entries, `target/` directories and excluded paths are
/// skipped.
pub fn collect_files(root: &Path, excludes: &GlobSet) -> Vec<(String, PathBuf)> {
    let walker = WalkBuilder::new(root)
        .standard_filters(false)
        .hidden(true)
        .follow_links(false)
        .filter_entry(|entry| {
            let is_dir = entry.file_type().is_some_and(|t| t.is_dir());
            !(is_dir && entry.depth() > 0 && entry.file_name() == "target")
        })
        .build();

    let mut files: Vec<(String, PathBuf)> = walker
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_some_and(|t| t.is_file()))
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "rs"))
        .filter_map(|entry| {
            let rel = entry.path().strip_prefix(root).ok()?;
            let rel = rel.to_string_lossy().replace('\\', "/");
            if excludes.is_match(&rel) {
                None
            } else {
                Some((rel, entry.path().to_path_buf()))
            }
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn parse_one(rel: &str, path: &Path) -> Option<Record> {
    let code = fs::read_to_string(path).ok()?;
    let nodes = extract_nodes(&code).ok();
    // Free span bookkeeping so long runs don't grow without bound.
    proc_macro2::extra::invalidate_current_thread_spans();
    Some(Record {
        path: rel.to_string(),
        code,
        nodes: nodes?,
    })
}

/// Parse every eligible file under `root` in parallel. Files that cannot be
/// read or parsed are counted as skipped. Records are sorted by path.
pub fn extract_repo(root: &Path, excludes: &GlobSet) -> (Vec<Record>, Summary) {
    let files = collect_files(root, excludes);
    let results: Vec<Option<Record>> = files
        .par_iter()
        .map(|(rel, path)| parse_one(rel, path))
        .collect();

    let total = results.len();
    let mut records: Vec<Record> = results.into_iter().flatten().collect();
    records.sort_by(|a, b| a.path.cmp(&b.path));
    let summary = Summary {
        parsed: records.len(),
        skipped: total - records.len(),
    };
    (records, summary)
}

/// Write records as NDJSON, one JSON object per line.
pub fn write_ndjson<W: Write>(records: &[Record], mut out: W) -> io::Result<()> {
    for record in records {
        serde_json::to_writer(&mut out, record)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}
