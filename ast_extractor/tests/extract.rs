use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use ast_extractor::{extract_nodes, Node};

const SAMPLE: &str = include_str!("fixtures/sample.rs");

fn node(kind: &'static str, name: &str, start_line: usize, end_line: usize) -> Node {
    Node {
        kind,
        name: name.to_string(),
        start_line,
        end_line,
    }
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ast_extractor"))
        .args(args)
        .output()
        .expect("failed to run ast_extractor")
}

fn write(root: &Path, rel: &str, contents: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn paths_in(stdout: &[u8]) -> Vec<String> {
    String::from_utf8(stdout.to_vec())
        .unwrap()
        .lines()
        .map(|line| {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            value["path"].as_str().unwrap().to_string()
        })
        .collect()
}

#[test]
fn extracts_expected_nodes_from_fixture() {
    let nodes = extract_nodes(SAMPLE).unwrap();
    let expected = vec![
        node("use", "std::fmt", 1, 1),
        node("const", "MAX", 3, 4),
        node("const", "GREETING", 6, 6),
        node("struct", "Point", 8, 11),
        node("enum", "Shape", 13, 16),
        node("type_alias", "Pair", 18, 18),
        node("function", "add", 20, 22),
        node("impl", "Point", 24, 28),
        node("function", "new", 25, 27),
        node("trait", "Area", 30, 36),
        node("function", "describe", 33, 35),
        node("impl", "Display for Point", 38, 42),
        node("function", "fmt", 39, 41),
        node("mod", "inner", 44, 46),
        node("function", "helper", 45, 45),
    ];
    assert_eq!(nodes, expected);
}

#[test]
fn line_numbers_are_per_file() {
    // Parsing the same text twice must not shift line numbers.
    let first = extract_nodes(SAMPLE).unwrap();
    let second = extract_nodes(SAMPLE).unwrap();
    assert_eq!(first, second);
}

#[test]
fn invalid_syntax_is_an_error_not_a_panic() {
    assert!(extract_nodes("fn broken( {").is_err());
}

#[test]
fn writes_sorted_ndjson_and_skips_bad_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "src/lib.rs", SAMPLE);
    write(root, "src/a.rs", "fn a() {}\n");
    write(root, "src/bad.rs", "fn broken( {\n");
    write(root, "target/debug/gen.rs", "fn generated() {}\n");
    write(root, ".hidden/secret.rs", "fn hidden() {}\n");
    write(root, "README.md", "not rust\n");

    let out = run_bin(&[root.to_str().unwrap(), "-"]);
    assert!(out.status.success());
    assert_eq!(paths_in(&out.stdout), vec!["src/a.rs", "src/lib.rs"]);

    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("parsed 2 files, skipped 1"), "{stderr}");

    let first: serde_json::Value =
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().lines().next().unwrap())
            .unwrap();
    assert_eq!(first["code"], "fn a() {}\n");
    assert_eq!(first["nodes"][0]["kind"], "function");
    assert_eq!(first["nodes"][0]["start_line"], 1);
}

#[test]
fn exclude_globs_filter_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "crates/core/src/lib.rs", "fn core() {}\n");
    write(root, "crates/core/tests/it.rs", "fn it() {}\n");
    write(root, "benches/bench.rs", "fn bench() {}\n");

    let out = run_bin(&[
        root.to_str().unwrap(),
        "-",
        "--exclude",
        "**/tests/**",
        "--exclude=benches/**",
    ]);
    assert!(out.status.success());
    assert_eq!(paths_in(&out.stdout), vec!["crates/core/src/lib.rs"]);
}

#[test]
fn output_is_deterministic_and_written_to_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("repo");
    for i in 0..20 {
        write(&root, &format!("m{i:02}/mod.rs"), &format!("fn f{i}() {{}}\n"));
    }
    let out_a = dir.path().join("a.ndjson");
    let out_b = dir.path().join("b.ndjson");
    assert!(run_bin(&[root.to_str().unwrap(), out_a.to_str().unwrap()]).status.success());
    assert!(run_bin(&[root.to_str().unwrap(), out_b.to_str().unwrap()]).status.success());

    let a = fs::read(&out_a).unwrap();
    assert_eq!(a, fs::read(&out_b).unwrap());
    let paths = paths_in(&a);
    let mut sorted = paths.clone();
    sorted.sort();
    assert_eq!(paths.len(), 20);
    assert_eq!(paths, sorted);
}

#[test]
fn bad_arguments_exit_nonzero() {
    assert!(!run_bin(&[]).status.success());
    assert!(!run_bin(&["/definitely/not/a/dir", "-"]).status.success());
}
