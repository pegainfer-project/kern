//! `kern run`: end-to-end bs=1 greedy decode over a kern manifest.
//!
//! The prompt goes through the manifest's chunk program; every step after
//! that is one call of the program taking one sequence of `--rows` rows,
//! read back as the tokens it hands the sequence. A plain decode step and
//! a speculative round differ only in the rows the manifest declares for
//! them, so this loop does not know which one it is running.
//!
//! Logging goes to stderr via `tracing` (filter with `RUST_LOG`, default
//! `info`); stdout carries only the generated text.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use clap::Args;

use crate::config::{Config, Target};
use crate::{Caller, Given, Inputs, Vars};
use kern_manifest::protocol::{Forward, Rows, Sampling};
use kern_manifest::types::{BufferKind, Fill};
use kern_manifest::{Protocol, Verified};
use kern_runtime::{Capacity, Runtime};
use tracing::info;

/// Single-sequence inputs and generation settings shared by run and dump.
#[derive(Args, Debug, Clone)]
pub(super) struct SequenceOpts {
    /// Manifest JSON (must pass verification)
    #[arg(long)]
    manifest: Option<PathBuf>,

    /// Directories of cubins (repeatable); steps resolve by their pinned
    /// sha256 across all of them (file names are labels)
    #[arg(long)]
    kernels: Vec<PathBuf>,

    /// Checkpoint directories, .safetensors or .gguf files, tensors bound by name
    /// across all of them
    #[arg(long)]
    weights: Vec<String>,

    /// HF tokenizer.json
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Raw (template-free) prompt
    #[arg(long)]
    prompt: Option<String>,

    /// The prompt as token ids, bypassing the tokenizer (a served request's
    /// ids, replayed as they were)
    #[arg(long, value_delimiter = ',', conflicts_with = "prompt")]
    prompt_ids: Vec<i64>,

    /// Max new tokens to generate
    #[arg(long)]
    steps: Option<usize>,

    /// CUDA device ordinal
    #[arg(long)]
    gpu: Option<usize>,

    /// State capacity in tokens (KV pages etc.); rounded down to the
    /// manifest's page unit. Default: what one sequence can reach (the
    /// manifest's page-table row)
    #[arg(long)]
    capacity: Option<u64>,

    /// Prefill chunk in tokens: the manifest's `tokens` bound unless a
    /// smaller one is asked for
    #[arg(long)]
    chunk: Option<u64>,

    /// Debug: launch every program eagerly, ignoring the manifest's `graph`
    #[arg(long)]
    eager: bool,

    /// Rows per sequence of a decode step: a shape some program of the
    /// manifest declares (1 for a plain step, its block for a speculative
    /// round). Default: the widest declared
    #[arg(long)]
    rows: Option<u64>,

    /// Extra token ids that end generation (comma-separated); the eos ids
    /// the checkpoint declares in generation_config.json always apply
    #[arg(long, value_delimiter = ',')]
    stop_tokens: Vec<i64>,

    /// Sampling temperature; 0 takes the most likely token every step
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Top-k of a sampled step; under 1 keeps every token
    #[arg(long, default_value_t = 0)]
    top_k: i32,
    /// Top-p of a sampled step; 1 keeps every token
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    /// Min-p of a sampled step; 0 keeps every token
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,
    /// The draws' seed: the same seed and prompt replay the same tokens
    #[arg(long, default_value_t = 0)]
    seed: i64,
}

#[derive(Args, Debug, Clone)]
pub struct RunOpts {
    #[command(flatten)]
    sequence: SequenceOpts,

    /// Debug: dump activations of the last prefill chunk (the earlier ones run
    /// undumped) and `--probe-steps` decode steps into this directory, then
    /// exit: the chunk's logits are the first generated token's. After every call whose
    /// label matches `--probe-labels`, the buffer it writes (live rows),
    /// plus the logits the step's tokens are taken from and the tokens.
    /// Programs run call-range by call-range so nothing executes twice.
    #[arg(long)]
    probe_dir: Option<PathBuf>,
    /// Call labels `--probe-dir` dumps after: comma-separated, a label
    /// matches one it equals or ends with (the file is named by the label
    /// minus its last `.part`)
    #[arg(long, default_value = "embed,.down_proj")]
    probe_labels: String,
    /// Decode steps `--probe-dir` dumps
    #[arg(long, default_value_t = 2)]
    probe_steps: usize,
}

/// Resolved options: the shared inputs, plus what only `kern run` has an
/// opinion about.
pub(super) struct Opts {
    inputs: Inputs,
    program: Option<String>,
    invocation: Option<u64>,
    prefill_tokens: Option<usize>,
    prompt: String,
    prompt_ids: Vec<i64>,
    steps: usize,
    capacity: Option<u64>,
    chunk: Option<u64>,
    eager: bool,
    rows: Option<u64>,
    sampling: Sampling,
}

impl SequenceOpts {
    /// A selected fixed-rows program determines the generated step shape;
    /// prompt chunks keep the normal run's choice of a later step.
    pub(super) fn resolve_dump(
        self,
        cfg: Option<&Config>,
        t: Option<&Target>,
        program: &str,
        invocation: u64,
        prefill_tokens: Option<usize>,
    ) -> Result<Opts> {
        ensure!(
            self.temperature.is_finite() && self.top_p.is_finite() && self.min_p.is_finite(),
            "dump sampling parameters must be finite"
        );
        let mut opts = self.resolve(cfg, t)?;
        opts.program = Some(program.to_owned());
        opts.invocation = Some(invocation);
        opts.prefill_tokens = prefill_tokens;
        Ok(opts)
    }

    fn resolve(self, cfg: Option<&Config>, t: Option<&Target>) -> Result<Opts> {
        let given = Given {
            manifest: self.manifest,
            kernels: self.kernels,
            weights: self.weights,
            tokenizer: self.tokenizer,
            stop_tokens: self.stop_tokens,
            gpu: self.gpu,
            ..Default::default()
        };
        let inputs = Inputs::resolve(given, cfg, t)?;
        Ok(Opts {
            program: None,
            invocation: None,
            prefill_tokens: None,
            prompt: self
                .prompt
                .or_else(|| cfg.and_then(|c| c.run.prompt.clone()))
                .unwrap_or_else(|| "The capital of France is".into()),
            prompt_ids: self.prompt_ids,
            steps: self.steps.or_else(|| cfg.and_then(|c| c.run.steps)).unwrap_or(32),
            capacity: self.capacity.or_else(|| cfg.and_then(|c| c.capacity)),
            chunk: self.chunk.or_else(|| cfg.and_then(|c| c.run.chunk)),
            eager: self.eager,
            rows: self.rows,
            sampling: Sampling {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                min_p: self.min_p,
                seed: self.seed,
            },
            inputs,
        })
    }
}

/// `kern run`.
pub fn run(o: RunOpts, cfg: Option<&Config>, target: Option<&Target>) -> Result<()> {
    let (mut ready, ()) = prepare(o.sequence.resolve(cfg, target)?, |_, _| Ok(()), |_, _, _| Ok(()))?;
    if let Some(dir) = &o.probe_dir {
        return crate::probe::probe(
            &mut ready.caller,
            &ready.prompt_ids,
            dir,
            &o.probe_labels,
            ready.chunk,
            ready.forwards.step.as_ref().context("probe requires a fixed-row forward")?,
            o.probe_steps,
        );
    }
    let generated = ready.drive(|caller, f, vars, _| {
        caller.rt.issue(&f.name, vars)?;
        caller.rt.synchronize()?;
        Ok(ControlFlow::Continue(caller.emitted(f)?))
    })?;
    let ids: Vec<_> = generated.iter().map(|&t| t as u32).collect();
    let tokenizer = ready.tokenizer.context("kern run requires a tokenizer")?;
    let text = tokenizer.decode(&ids, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    info!("generated ids: {generated:?}");
    println!("{}{}", ready.prompt, text);
    Ok(())
}

fn human(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 30 => format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.1} KiB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

fn ellipsize(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

/// What was loaded, before anything runs: the sizes the manifest asked
/// for and the module every op resolved to. A run that is wrong in a
/// boring way (the wrong kernels dir, a state far bigger than expected)
/// is visible here rather than in the output.
fn banner(rt: &Runtime, manifest: &Path, kernels: &[PathBuf], load: Duration) {
    let m = &rt.manifest;
    info!("manifest `{}` (schema v{}, {}): verified", m.model, m.schema_version, manifest.display());
    for (name, v) in &m.vars {
        info!("  var      {name} ∈ [{}, {}] (caller-provided per call)", kern_manifest::types::Var::MIN, v.max);
    }
    for (name, st, alloc) in rt.state_sizes() {
        if st.bytes_per_token > 0 {
            info!(
                "  state    {name}: opaque, {} B/token × capacity {} = {}",
                st.bytes_per_token,
                rt.capacity(),
                human(alloc)
            );
        } else if st.is_per_seq() {
            info!(
                "  state    {name}: opaque, {} per sequence × {} slots = {}",
                human(st.bytes_per_seq),
                rt.seq_slots(),
                human(alloc)
            );
        } else {
            info!("  state    {name}: opaque, fixed {}", human(alloc));
        }
    }
    let mut by_kind: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for (_, kind, bytes) in rt.buffer_sizes() {
        let e = by_kind.entry(kind.to_string()).or_default();
        e.0 += 1;
        e.1 += bytes;
    }
    let kinds = ["weight", "workspace", "carry", "input", "output"]
        .iter()
        .filter_map(|c| by_kind.get(*c).map(|(n, b)| format!("{c} {n} ({})", human(*b))))
        .collect::<Vec<_>>()
        .join(" | ");
    info!("  buffers  {kinds}");
    for (name, p) in &m.programs {
        let shape = match &p.batch {
            Some(b) => format!(", {} × {:?} per call", b.groups, b.rows),
            None if p.once => ", once after load".into(),
            None if p.derive => ", inside weight loading".into(),
            None => String::new(),
        };
        info!("  program  `{name}`: {} calls{shape}", p.calls.len());
    }
    let kernels_label = if kernels.is_empty() {
        "the registry cache".into()
    } else {
        kernels.iter().map(|k| k.display().to_string()).collect::<Vec<_>>().join(", ")
    };
    info!(
        "op resolution: {} of the {} modules the manifest pins loaded from {kernels_label}, entries matched by \
         cuFuncGetParamInfo layout vs declared params ({load:?}):",
        rt.module_count(),
        m.modules.len(),
    );
    let ones = BTreeMap::from_iter(m.vars.keys().map(|v| (v.clone(), 1)));
    for (name, modules) in rt.op_resolution() {
        let op = &m.ops[&name];
        for (li, (l, module)) in op.imp.launches.iter().zip(&modules).enumerate() {
            let label = if li == 0 { name.clone() } else { format!("  ·launch{li}") };
            let sm = match l.kernel().and_then(|k| k.shared_mem.as_ref()) {
                Some(e) => format!(", shmem {:?}", e.eval(&ones).unwrap_or(0)),
                None => String::new(),
            };
            let block = l.kernel().map_or(String::new(), |k| format!(", block {:?}", k.block));
            info!(
                "  {label:<18} {:<44} {:>2} params{block}{sm} <- {module}",
                ellipsize(l.entry(), 44),
                l.params_of(op).len(),
            );
        }
    }
}

/// The real forwards available to one sequence. A diagnostic can drive a
/// stage that only consumes the prompt or only consumes fixed-row steps.
struct Forwards {
    chunk: Option<Forward>,
    step: Option<Forward>,
}

impl Forwards {
    fn select(
        protocol: &Protocol,
        cut: bool,
        program: Option<&str>,
        rows: Option<u64>,
        prefill: Option<usize>,
    ) -> Result<Self> {
        let selected = program
            .map(|name| {
                protocol
                    .forwards
                    .iter()
                    .find(|f| f.name == name)
                    .with_context(|| format!("dump program `{name}` is not a protocol forward"))
            })
            .transpose()?;
        let fixed = match selected {
            Some(Forward { name, rows: Rows::Const(n), .. }) => {
                ensure!(
                    rows.is_none_or(|r| r == *n),
                    "dump program `{name}` takes {n} rows, conflicting with --rows {}",
                    rows.unwrap_or(*n)
                );
                Some(*n)
            }
            _ => rows.or_else(|| protocol.row_shapes().last().copied()),
        };
        let mut step = fixed
            .map(|r| {
                protocol.forward(1, Rows::Const(r)).cloned().with_context(|| {
                    format!(
                        "no program takes one sequence of {r} rows; the manifest declares rows {:?}",
                        protocol.row_shapes()
                    )
                })
            })
            .transpose()?;
        let chunk = protocol.chunk().cloned();
        let host_scheduled =
            chunk.as_ref().is_some_and(|f| f.emits.is_none()) && step.as_ref().is_some_and(|f| f.emits.is_none());
        if program.is_none() {
            ensure!(step.is_some(), "no fixed-row program takes the generated steps");
            ensure!(chunk.is_some(), "no program takes a chunk of the prompt");
        } else if prefill.is_some() {
            ensure!(
                host_scheduled,
                "--prefill-tokens needs both a chunk and a fixed-row forward with no sampled outputs"
            );
        } else if host_scheduled {
            ensure!(!cut, "this cut stage has both chunk and fixed-row forwards with no sampled output; specify --prefill-tokens to reproduce the upstream schedule");
            if selected.is_some_and(|f| f.rows == Rows::Var) {
                step = None;
            }
        }
        Ok(Self { chunk, step })
    }

    fn prompt_rows(&self, tokens: usize, prefill: Option<usize>, target: Option<&str>) -> Result<usize> {
        if let Some(n) = prefill {
            ensure!(n <= tokens, "--prefill-tokens {n} exceeds the {tokens} supplied tokens");
            if self.step.as_ref().is_some_and(|f| Some(f.name.as_str()) == target) {
                ensure!(
                    n < tokens,
                    "--prefill-tokens {n} leaves no supplied token to drive the selected fixed-row forward"
                );
            }
            return Ok(n);
        }
        Ok(match &self.chunk {
            Some(f) => tokens - usize::from(self.step.is_some() && f.emits.is_none()),
            None => 0,
        })
    }
}

/// A single sequence ready to generate, shared by normal execution and
/// diagnostics that execute selected programs call by call.
pub(super) struct Prepared {
    pub(super) caller: Caller,
    pub(super) prompt_ids: Vec<i64>,
    pub(super) manifest_json: String,
    pub(super) sampling: Sampling,
    tokenizer: Option<tokenizers::Tokenizer>,
    prompt: String,
    steps: usize,
    chunk: u64,
    forwards: Forwards,
    pub(super) prefill: usize,
    limit: usize,
    stop_tokens: Vec<i64>,
}

/// Check the manifest first, then the inputs of every prompt chunk required
/// to reach the selected step. Both checks precede loading the device.
pub(super) fn prepare<T>(
    o: Opts,
    check: impl FnOnce(&Verified, &Protocol) -> Result<T>,
    check_chunks: impl FnOnce(&T, &str, u64) -> Result<()>,
) -> Result<(Prepared, T)> {
    let manifest_json = std::fs::read_to_string(&o.inputs.manifest)
        .with_context(|| format!("reading manifest {}", o.inputs.manifest.display()))?;
    let t0 = Instant::now();
    let verified = Verified::from_json(&manifest_json)?;
    let protocol =
        if o.program.is_some() { Protocol::check_unsampled(&verified)? } else { Protocol::check(&verified)? };
    let checked = check(&verified, &protocol)?;
    let mut forwards =
        Forwards::select(&protocol, verified.cut.is_some(), o.program.as_deref(), o.rows, o.prefill_tokens)?;
    let chunk = chunk_size(o.chunk, protocol.rows.max)?;
    let samples_locally = o.program.is_none()
        || forwards.chunk.as_ref().is_some_and(|f| f.emits.is_some())
        || forwards.step.as_ref().is_some_and(|f| Some(&f.name) == o.program.as_ref() && f.emits.is_some());
    ensure!(
        !samples_locally || o.sampling.temperature <= 0.0 || protocol.samples(),
        "a temperature of {} asks for a draw, but the manifest takes no sampling fills",
        o.sampling.temperature
    );
    let paged = verified.states.values().any(|state| state.bytes_per_token > 0);
    ensure!(
        paged || protocol.fills.iter().all(|f| f.fill != Fill::Slot),
        "the manifest requests physical slot IDs but has no paged state to lease"
    );
    if o.program.is_none() {
        ensure!(
            !o.inputs.stop_tokens.is_empty(),
            "no stop tokens: no eos_token_id in the weights dir(s)' generation_config.json / config.json and no --stop-tokens"
        );
    }
    let tokenizer = if o.prompt_ids.is_empty() || o.program.is_none() {
        let path = o.inputs.tokenizer()?;
        Some(tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("tokenizer {}: {e}", path.display()))?)
    } else {
        None
    };
    let prompt_ids = if o.prompt_ids.is_empty() {
        tokenizer
            .as_ref()
            .expect("text prompts load their tokenizer")
            .encode(o.prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .get_ids()
            .iter()
            .map(|&u| i64::from(u))
            .collect()
    } else {
        o.prompt_ids
    };
    ensure!(!prompt_ids.is_empty(), "empty prompt");
    let prefill = forwards.prompt_rows(prompt_ids.len(), o.prefill_tokens, o.program.as_deref())?;
    let chunk_invocations = (prefill as u64).div_ceil(chunk);
    if let Some(chunk_forward) = forwards.chunk.as_ref().filter(|f| Some(&f.name) == o.program.as_ref()) {
        if let Some(invocation) = o.invocation {
            ensure!(
                invocation < chunk_invocations,
                "dump program `{}` invocation {invocation} was not reached: {prefill} prompt token(s) at chunk size {chunk} run {chunk_invocations} invocation(s)",
                chunk_forward.name
            );
        }
        forwards.step = None;
    } else if prefill > 0 && forwards.step.as_ref().is_some_and(|step| Some(&step.name) == o.program.as_ref()) {
        let forward = forwards.chunk.as_ref().expect("prompt rows require a chunk forward");
        check_chunks(&checked, &forward.name, chunk_invocations)?;
    }
    info!("prompt: {} tokens {prompt_ids:?}", prompt_ids.len());
    info!(
        "protocol: prompt chunks {:?}, fixed-row steps {:?}, stop tokens {:?}",
        forwards.chunk.as_ref().map(|f| &f.name),
        forwards.step.as_ref().map(|f| &f.name),
        o.inputs.stop_tokens
    );
    // One sequence: its reach, unless told otherwise (a manifest without
    // paged state takes the runtime's fit).
    let capacity = o.capacity.or_else(|| kern_runtime::seq_capacity(&verified)).map(|tokens| Capacity {
        tokens: Some(tokens),
        slots: 1,
        landings: 0,
    });
    let mut rt = Runtime::load(&verified, &o.inputs.kernels, o.inputs.gpu, capacity, None)?;
    rt.set_eager(o.eager);
    banner(&rt, &o.inputs.manifest, &o.inputs.kernels, t0.elapsed());

    let t0 = Instant::now();
    o.inputs.weights.bind(&mut rt)?;
    let n_weights = rt.buffer_sizes().iter().filter(|(_, k, _)| *k == BufferKind::Weight).count();
    info!("weights: {n_weights} buffers assembled from {} in {:?}", o.inputs.weights, t0.elapsed());

    let mut caller = Caller::with_protocol(rt, protocol)?;
    caller.sampling = o.sampling;
    // A cut stage with only fixed or per-sequence state holds no physical
    // pages. Its cursor is still bounded by the user's and protocol's limits.
    let limit = if paged { caller.limit() } else { o.capacity.unwrap_or(u64::MAX) as usize };
    let limit = limit.min(caller.protocol.context.as_ref().map_or(usize::MAX, |v| v.max as usize));
    if o.program.is_none() {
        let rows = forwards
            .step
            .as_ref()
            .and_then(|f| match f.rows {
                Rows::Const(rows) => Some(rows as usize),
                Rows::Var => None,
            })
            .expect("generation selects a fixed-row step");
        ensure!(
            prompt_ids.len().saturating_add(rows) <= limit,
            "prompt of {} tokens plus a {rows}-row step does not fit the sequence's {} token slots (raise --capacity)",
            prompt_ids.len(),
            limit
        );
    }
    Ok((
        Prepared {
            caller,
            prompt_ids,
            manifest_json,
            sampling: o.sampling,
            tokenizer,
            prompt: o.prompt,
            steps: o.steps,
            chunk,
            forwards,
            prefill,
            limit,
            stop_tokens: o.inputs.stop_tokens,
        },
        checked,
    ))
}

impl Prepared {
    /// Drive the real prompt and generated tokens, letting `execute` run
    /// each staged program exactly once. After synchronizing, the callback
    /// returns the emitted tokens to drive the next call or ends the run.
    pub(super) fn drive(
        &mut self,
        mut execute: impl FnMut(&mut Caller, &Forward, &Vars, u64) -> Result<ControlFlow<(), Vec<i64>>>,
    ) -> Result<Vec<i64>> {
        let caller = &mut self.caller;
        let mut generated = Vec::new();
        let n_pre = self.prefill;
        if let Some(forward) = self.forwards.chunk.as_ref().filter(|_| n_pre > 0) {
            let t = Instant::now();
            let mut first = None;
            for (invocation, ids) in self.prompt_ids[..n_pre].chunks(self.chunk as usize).enumerate() {
                ensure!(
                    caller.pos as usize + ids.len() <= self.limit,
                    "prompt chunk at {} exceeds the sequence limit of {} tokens",
                    caller.pos,
                    self.limit
                );
                let vars = caller.stage(ids)?;
                let ControlFlow::Continue(out) = execute(caller, forward, &vars, invocation as u64)? else {
                    return Ok(generated);
                };
                caller.advance(ids.len() as u64);
                first = out.first().copied();
            }
            let dt = t.elapsed();
            let pos = caller.pos;
            let n_chunks = (pos as u64).div_ceil(self.chunk);
            info!(
                "prefill: {pos} tokens in {n_chunks} chunk(s) of <= {} ({dt:?}, {:.0} tok/s{})",
                self.chunk,
                pos as f64 / dt.as_secs_f64(),
                if first.is_some() { ", emits the first token" } else { "" }
            );
            if let Some(first) = first {
                if self.stop_tokens.contains(&first) {
                    info!("stop token {first} at pos {pos}");
                    return Ok(generated);
                }
                generated.push(first);
            }
        }

        let Some(step) = &self.forwards.step else { return Ok(generated) };
        let Rows::Const(rows) = step.rows else { unreachable!("fixed-row step") };
        let mut decode_ns = 0;
        let mut steps = 0u64;
        let mut taken = 0;
        loop {
            let pos = caller.pos as usize;
            if pos.saturating_add(rows as usize) > self.limit {
                break;
            }
            let known = self.prompt_ids.get(pos);
            let warming = pos + 1 < self.prompt_ids.len();
            if !warming && generated.len() >= self.steps && (step.emits.is_some() || known.is_none()) {
                break;
            }
            let tok = known
                .or(generated.last())
                .with_context(|| format!("no token available to drive `{}` at position {pos}", step.name))?;
            let vars = caller.stage_rows(*tok, rows)?;
            let t = Instant::now();
            let ControlFlow::Continue(out) = execute(caller, step, &vars, steps)? else {
                return Ok(generated);
            };
            decode_ns += t.elapsed().as_nanos();
            steps += 1;
            if warming {
                ensure!(rows == 1,
                    "cannot advance a {rows}-row `{}` round through supplied prompt tokens without a chunk forward; use a single anchor token", step.name);
                // A decode-only manifest sees each prompt token exactly once.
                // Its predictions cannot replace the remaining known inputs.
                caller.advance(1);
                continue;
            }
            ensure!(
                !out.is_empty(),
                "`{}` invocation {} at position {pos} handed back no token; no input is available for invocation {steps}",
                step.name, steps - 1
            );
            caller.advance(out.len() as u64);
            taken += out.len() - 1;
            let stopped = accept(&mut generated, &out, &self.stop_tokens, self.steps);
            if let ControlFlow::Break(Some(next)) = stopped {
                info!("stop token {next} at pos {}", caller.pos);
            }
            if stopped.is_break() {
                break;
            }
        }

        info!(
            "{} tokens generated in {steps} steps of {rows} rows, {:.2} ms/step ({:.1} tok/s{})",
            generated.len(),
            decode_ns as f64 / 1e6 / steps.max(1) as f64,
            generated.len() as f64 * 1e9 / decode_ns.max(1) as f64,
            if rows > 1 {
                format!(
                    ", {:.2} tokens/step, {:.1}% of the {} drafted rows taken",
                    generated.len() as f64 / steps.max(1) as f64,
                    taken as f64 * 100.0 / (steps.max(1) * (rows - 1)) as f64,
                    rows - 1
                )
            } else {
                String::new()
            },
        );
        Ok(generated)
    }
}

/// Stop ids are not generated text; a speculative round may hand back
/// more tokens than the remaining budget allows.
fn accept(generated: &mut Vec<i64>, out: &[i64], stop: &[i64], max: usize) -> ControlFlow<Option<i64>> {
    for &next in out {
        if stop.contains(&next) {
            return ControlFlow::Break(Some(next));
        }
        generated.push(next);
        if generated.len() >= max {
            return ControlFlow::Break(None);
        }
    }
    ControlFlow::Continue(())
}

/// The prefill chunk: the manifest's `tokens` bound, or the smaller one
/// asked for; a bigger one is the caller's mistake, not clamped.
fn chunk_size(asked: Option<u64>, max: u64) -> Result<u64> {
    match asked {
        None => Ok(max),
        Some(c) if (1..=max).contains(&c) => Ok(c),
        Some(c) => anyhow::bail!("--chunk {c}: the manifest's `tokens` bound is {max}; a chunk can only be smaller"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_tokens_stop_at_the_first_eos_or_token_budget() {
        let mut generated = vec![3];
        let first = accept(&mut generated, &[4, 5], &[9], 8);
        let second = accept(&mut generated, &[6, 9, 7], &[9], 8);
        assert_eq!(
            (generated, first, second),
            (vec![3, 4, 5, 6], ControlFlow::Continue(()), ControlFlow::Break(Some(9)))
        );

        let mut generated = vec![3];
        let stopped = accept(&mut generated, &[4, 5, 9], &[9], 3);
        assert_eq!((generated, stopped), (vec![3, 4, 5], ControlFlow::Break(None)));
    }
}
