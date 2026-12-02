use std::fs::File;
use std::io::{self, BufWriter};
use std::path::PathBuf;
use std::process::ExitCode;

use ast_extractor::{build_excludes, extract_repo, write_ndjson};

const USAGE: &str = "usage: ast_extractor <repo_path> <output_path|-> [--exclude <glob>]...";

struct Args {
    repo: PathBuf,
    output: String,
    excludes: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut excludes = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--exclude" {
            excludes.push(args.next().ok_or("--exclude requires a glob")?);
        } else if let Some(glob) = arg.strip_prefix("--exclude=") {
            excludes.push(glob.to_string());
        } else if arg == "-h" || arg == "--help" {
            return Err(String::new());
        } else if arg.starts_with("--") {
            return Err(format!("unknown option: {arg}"));
        } else {
            positional.push(arg);
        }
    }
    match <[String; 2]>::try_from(positional) {
        Ok([repo, output]) => Ok(Args {
            repo: PathBuf::from(repo),
            output,
            excludes,
        }),
        Err(_) => Err("expected <repo_path> and <output_path|->".to_string()),
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("error: {msg}");
            }
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    if !args.repo.is_dir() {
        eprintln!("error: repo path is not a directory: {}", args.repo.display());
        return ExitCode::from(1);
    }
    let excludes = match build_excludes(&args.excludes) {
        Ok(set) => set,
        Err(err) => {
            eprintln!("error: invalid --exclude glob: {err}");
            return ExitCode::from(2);
        }
    };

    let (records, summary) = extract_repo(&args.repo, &excludes);

    let written = if args.output == "-" {
        write_ndjson(&records, BufWriter::new(io::stdout().lock()))
    } else {
        File::create(&args.output).and_then(|file| write_ndjson(&records, BufWriter::new(file)))
    };
    if let Err(err) = written {
        eprintln!("error: failed to write {}: {err}", args.output);
        return ExitCode::from(1);
    }

    eprintln!(
        "ast_extractor: parsed {} files, skipped {}",
        summary.parsed, summary.skipped
    );
    ExitCode::SUCCESS
}
