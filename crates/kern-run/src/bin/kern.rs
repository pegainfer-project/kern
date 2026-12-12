//! `kern`: run a manifest, test a kernel swap, gather cubins, or say
//! what a manifest declares without a GPU.
//!
//! Inputs come from flags, else from the nearest `kern.toml` (see
//! `kern_run::config`). Targets are names the user picks there.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use kern_run::config::{Config, Target};
use kern_run::run::RunOpts;
use kern_run::test::TestOpts;

#[derive(Parser)]
#[command(
    name = "kern",
    version = kern_run::VERSION.as_str(),
    about = "model-agnostic GPU runtime: run a manifest, test a kernel swap, gather cubins, verify a manifest"
)]
struct Cli {
    /// kern.toml to use (default: the nearest one at or above the cwd; ignored by verify)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Export selected calls on real inputs and state; diagnostics execute eagerly
    Dump {
        /// Target in kern.toml (needed when it declares several)
        target: Option<String>,
        #[command(flatten)]
        opts: kern_run::dump::DumpOpts,
    },
    /// Replay recorded calls from a dump and compare outputs. Exit 0 PASS, 1 FAIL, 2 error
    Replay(kern_run::dump::replay::ReplayOpts),
    /// Measure a sweep of call shapes: where a program's time goes, and what its calls cost alone
    Bench {
        /// Target in kern.toml (needed when it declares several)
        target: Option<String>,
        #[command(flatten)]
        opts: kern_run::bench::BenchOpts,
    },
    /// bs=1 generation over a target's manifest, greedy unless a temperature is given
    Run {
        /// Target in kern.toml (needed when it declares several)
        target: Option<String>,
        #[command(flatten)]
        opts: RunOpts,
    },
    /// Turn a server's traced steps into the workload `kern bench` prices
    Workload {
        /// Target in kern.toml whose manifest served the trace
        target: Option<String>,
        /// Manifest JSON the trace was served on, in place of a target's
        #[arg(long, conflicts_with = "target")]
        manifest: Option<PathBuf>,
        #[command(flatten)]
        opts: kern_run::bench::served::ServedOpts,
    },
    /// Serve a target through the separately installed kern-serve binary
    Server {
        /// Target in kern.toml
        target: String,
        /// Arguments forwarded to kern-serve (for example --port 8000)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<std::ffi::OsString>,
    },
    /// A/B a kernel swap: a target's `reference` (A) against its
    /// `manifest` (B). Exit 0 PASS, 1 FAIL, 2 INCONCLUSIVE
    #[command(args_conflicts_with_subcommands = true)]
    Test {
        #[command(subcommand)]
        suite: Option<Suite>,
        /// Target in kern.toml (needed when it declares several)
        target: Option<String>,
        #[command(flatten)]
        opts: TestOpts,
    },
    /// Land every module a target's manifest pins in its kernels dir,
    /// from `[kernels].dumps` and the registry cache
    Kernels { targets: Vec<String> },
    /// Verify a manifest and print its serving protocol: the axes, every
    /// fill, the tables, and the call shape each program accepts. No GPU.
    /// Exit 1 when verification or the protocol fails
    Verify {
        /// Manifest JSON to verify (does not read kern.toml)
        manifest: PathBuf,
    },
    /// Cut a manifest into pipeline stages before the given call indices
    /// of every program a serving loop drives; writes `stage<s>.json`
    /// into `--out`, each verified. No GPU
    Cut {
        /// Manifest JSON to cut (does not read kern.toml)
        manifest: PathBuf,
        /// Call indices to cut before, increasing
        #[arg(long, value_delimiter = ',', required = true)]
        at: Vec<usize>,
        /// Directory the stages are written to
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum Suite {
    /// A candidate scored along a baseline recording's tokens, judged by
    /// mean KL. Exit 0 PASS, 1 FAIL, 2 error
    #[command(name = "e2e-logits")]
    E2eLogits(Box<kern_run::e2e::E2eOpts>),
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .with_target(false)
        .without_time()
        .init();
    let cli = Cli::parse();
    if let Cmd::Test { suite: Some(Suite::E2eLogits(o)), .. } = cli.cmd {
        let code = kern_run::e2e::run(*o).unwrap_or_else(|e| {
            eprintln!("error: {e:#}");
            2
        });
        std::process::exit(code);
    }
    if let Cmd::Replay(opts) = cli.cmd {
        let code = kern_run::dump::replay::run_cli(opts).unwrap_or_else(|e| {
            eprintln!("error: {e:#}");
            2
        });
        std::process::exit(code);
    }
    let cfg = match &cli.cmd {
        Cmd::Verify { .. } | Cmd::Cut { .. } => None,
        _ => Config::find(cli.config.as_deref())?,
    };
    match cli.cmd {
        Cmd::Dump { target, opts } => kern_run::dump::run(opts, cfg.as_ref(), target_of(cfg.as_ref(), target)?),
        Cmd::Replay(_) => unreachable!("handled before kern.toml discovery"),
        Cmd::Bench { target, opts } => kern_run::bench::run(opts, cfg.as_ref(), target_of(cfg.as_ref(), target)?),
        Cmd::Run { target, opts } => kern_run::run::run(opts, cfg.as_ref(), target_of(cfg.as_ref(), target)?),
        Cmd::Workload { target, manifest, opts } => {
            let manifest = match manifest {
                Some(m) => m,
                None => target_of(cfg.as_ref(), target)?
                    .map(|t| t.manifest.clone())
                    .context("no --manifest, and no kern.toml target to take one from")?,
            };
            kern_run::bench::served::run(opts, &manifest)
        }
        Cmd::Server { target, args } => {
            let cfg = cfg.as_ref().context("kern server needs a kern.toml with targets")?;
            let (_, target) = cfg.one(Some(&target))?;
            kern_run::server::run(target, &args)
        }
        Cmd::Test { target, mut opts, .. } => {
            // `kern test b.json ...`: the positional is the candidate itself
            let target = match target {
                Some(t) if Path::new(&t).is_file() => {
                    opts.manifest = Some(PathBuf::from(t));
                    target_of(cfg.as_ref(), None).ok().flatten()
                }
                t => target_of(cfg.as_ref(), t)?,
            };
            let code = kern_run::test::run(opts, cfg.as_ref(), target)?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Cmd::Kernels { targets } => kernels(cfg.as_ref(), &targets),
        Cmd::Verify { manifest } => {
            if !verify(&manifest) {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Cut { manifest, at, out } => cut(&manifest, &at, &out),
    }
}

/// `kern cut`: the stages of a manifest cut before `at`, written as
/// `stage<s>.json`.
fn cut(manifest: &Path, at: &[usize], out: &Path) -> Result<()> {
    let json = std::fs::read_to_string(manifest).with_context(|| format!("reading {}", manifest.display()))?;
    let m = kern_manifest::Verified::from_json(&json)?;
    let stages = kern_manifest::cut::cut(&m, at)?;
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    for (s, st) in stages.iter().enumerate() {
        let path = out.join(format!("stage{s}.json"));
        std::fs::write(&path, st.to_json()).with_context(|| format!("writing {}", path.display()))?;
        let calls: Vec<String> = st.programs.iter().map(|(n, p)| format!("{n} {}", p.calls.len())).collect();
        let crossing: Vec<String> = st
            .buffers
            .iter()
            .filter(|(_, b)| b.export || b.kind == kern_manifest::types::BufferKind::Output)
            .map(|(n, b)| format!("{n} {}", b.kind))
            .collect();
        tracing::info!(
            "stage {s}: {} ({} weights; calls: {}; crossing: {})",
            path.display(),
            st.buffers.values().filter(|b| b.kind == kern_manifest::types::BufferKind::Weight).count(),
            calls.join(", "),
            crossing.join(", ")
        );
        let (whole, part): (Vec<_>, Vec<_>) =
            kern_manifest::cut::state_use(&m, st).into_iter().partition(|(_, a, b)| a == b);
        tracing::info!("stage {s}: {} of {} states used whole", whole.len(), whole.len() + part.len());
        for (name, a, b) in part {
            tracing::warn!(
                "stage {s}: state `{name}` is allocated whole and its calls touch {a} of its {b} regions (~{:.0}% of its bytes)",
                100.0 * a as f64 / b as f64
            );
        }
    }
    tracing::info!("cut `{}` into {} stages", stages[0].cut.as_ref().map_or("", |c| c.id.as_str()), stages.len());
    Ok(())
}

/// The target a command runs on: the named one, else the only one, else
/// none at all — every command takes its inputs from flags when there is
/// no `kern.toml` to look in.
fn target_of(cfg: Option<&Config>, name: Option<String>) -> Result<Option<&Target>> {
    match cfg {
        Some(c) if !c.targets.is_empty() => Ok(Some(c.one(name.as_deref())?.1)),
        _ => {
            ensure!(
                name.is_none(),
                "no kern.toml with targets found at or above the cwd; `{}` cannot be looked up",
                name.unwrap_or_default()
            );
            Ok(None)
        }
    }
}

/// `kern verify`: verification, then the protocol, both reported in full.
fn verify(path: &Path) -> bool {
    use kern_manifest::protocol::{Axis, Rows};
    let json = match std::fs::read_to_string(path) {
        Ok(json) => json,
        Err(e) => {
            tracing::error!("{}: failed to read manifest: {e}", path.display());
            return false;
        }
    };
    let m = match kern_manifest::Verified::from_json(&json) {
        Ok(m) => m,
        Err(e) => {
            tracing::error!("{}: {e}", path.display());
            return false;
        }
    };
    // A hosted manifest's protocol is the one its own host would drive: the
    // host states owned in their layouts, and no token handed back (the
    // engine samples).
    let hosted = m.states.values().any(|s| !s.is_owned());
    let p = match hosted {
        false => kern_manifest::Protocol::check(&m).map_err(|e| e.to_string()),
        true => m
            .self_hosted()
            .map_err(|e| e.to_string())
            .and_then(|own| kern_manifest::Protocol::check_unsampled(&own).map_err(|e| e.to_string())),
    };
    let p = match p {
        Ok(p) => p,
        Err(e) => {
            tracing::error!("{}: {e}", path.display());
            return false;
        }
    };
    let how = if hosted { ", hosted: the protocol of its self-hosted twin, unsampled" } else { "" };
    tracing::info!("{}: `{}` schema v{}, verified{how}", path.display(), m.model, m.schema_version);
    let axis = |a: Axis| match a {
        Axis::Rows => format!("[{}]", p.rows.var),
        Axis::Groups => format!("[{}]", p.groups.var),
        Axis::Ranks => format!("[{}]", p.ranks.as_ref().map_or("ranks", |t| t.var.as_str())),
        Axis::Fixed(n) => format!("[{n}]"),
    };
    println!("  rows      `{}` <= {}", p.rows.var, p.rows.max);
    println!("  groups    `{}` <= {}", p.groups.var, p.groups.max);
    if let Some(t) = &p.ranks {
        println!("  ranks     `{}` <= {}", t.var, t.max);
    }
    for f in &p.fills {
        let w = if f.width > 1 { format!(" x {}", f.width) } else { String::new() };
        println!("  fill      {:<11} `{}` {} {}{w}", f.fill.to_string(), f.name, f.dtype, axis(f.axis));
    }
    for t in &p.page_tables {
        println!("  pages     `{}` [{}, {}]", t.name, p.groups.var, t.width);
    }
    for t in &p.line_tables {
        let w = if t.width > 1 { format!(", {}", t.width) } else { String::new() };
        println!("  lines     `{}` [{}, {}{w}]", t.name, t.lines, axis(t.axis).trim_matches(['[', ']']));
    }
    if let Some(s) = &p.shards.positions {
        println!("  dealt     positions over `{}` of {}: one replicated batch", s.group, s.members);
    }
    for (state, h) in &p.shards.heads {
        println!("  heads     `{state}` over `{}` of {}: segments {:?}", h.group, h.members, h.segments);
    }
    for f in &p.forwards {
        let rows = match f.rows {
            Rows::Const(r) => format!("{r} rows"),
            Rows::Var => "rows as fed".into(),
        };
        let emits = match f.emits {
            Some(i) => format!(", hands back `{}`", p.fills[i].name),
            None => ", state only".into(),
        };
        let count = match f.count {
            Some(i) => format!(" counted by `{}`", p.fills[i].name),
            None => String::new(),
        };
        println!("  forward   `{}`: <= {} sequences of {rows}{emits}{count}", f.name, f.groups);
    }
    for o in &p.once {
        println!("  once      `{o}`");
    }
    true
}

/// `kern kernels`: the two tools scripts, driven from kern.toml.
fn kernels(cfg: Option<&Config>, targets: &[String]) -> Result<()> {
    let Some(cfg) = cfg else { bail!("kern kernels needs a kern.toml ([targets], [kernels])") };
    let tools = tools_dir(cfg)?;
    let dumps: Vec<String> = cfg.kernels.dumps.iter().map(|p| p.display().to_string()).collect();
    for (name, t) in cfg.select(targets)? {
        let Some(kernels) = &t.kernels else {
            bail!("target `{name}`: `kern kernels` lands cubins in a `kernels` dir; the target has none")
        };
        for m in std::iter::once(&t.manifest).chain(t.reference.iter()) {
            eprintln!("{name}: {} → {}", m.display(), kernels.display());
            // the script wants at least one search dir; the kernels dir itself is harmless
            let d = if dumps.is_empty() { kernels.display().to_string() } else { dumps.join(":") };
            sh(Command::new(tools.join("extract_kernels.sh")).arg(m).arg(&d).arg(kernels))?;
        }
    }
    Ok(())
}

/// The repo's `tools/`: next to the kern.toml or any directory above it,
/// else next to this binary's `target/` (never the build-time path — the
/// binary is built in a container).
fn tools_dir(cfg: &Config) -> Result<PathBuf> {
    let mut cands: Vec<PathBuf> = cfg.dir().ancestors().map(|d| d.join("tools")).collect();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
            cands.push(root.join("tools"));
        }
    }
    cands.into_iter().find(|d| d.join("extract_kernels.sh").is_file()).ok_or_else(|| {
        anyhow::anyhow!("no tools/extract_kernels.sh above {} or next to the binary", cfg.path.display())
    })
}

fn sh(cmd: &mut Command) -> Result<()> {
    let st = cmd.status().with_context(|| format!("running {cmd:?}"))?;
    ensure!(st.success(), "{cmd:?} exited with {st}");
    Ok(())
}
