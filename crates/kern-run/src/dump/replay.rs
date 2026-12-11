//! Verified replay planning and numerical comparison over completed dumps.
//!
//! A replay reads a completed v1 dump directory, checks every file digest and
//! replay precondition before touching CUDA, optionally splices a candidate op
//! or replacement manifest, and checks each selected call against its recorded
//! after images.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use kern_manifest::candidate::{self, Candidate};
use kern_manifest::types::{Arg, BufferKind, DType, Dir};
use kern_manifest::{Manifest, Verified};
use kern_runtime::{Capacity, Runtime};
use kern_test::compare::{changed_blocks, compare, Cmp, BLOCK};
use serde::{Deserialize, Serialize};

use super::artifact::{Artifact, Blob};
use super::plan::{Phase, Storage, StorageKind};
use crate::Vars;

const CHUNK: usize = 4 << 20;

/// Options of `kern replay`.
#[derive(Args, Debug)]
pub struct ReplayOpts {
    /// Completed v1 dump directory (contains dump.json, manifest.json, and blobs/)
    pub dir: PathBuf,
    /// Directories of cubins (repeatable); modules resolve by pinned sha256 across all of them
    #[arg(long)]
    pub kernels: Vec<PathBuf>,
    /// CUDA device ordinal
    #[arg(long, default_value_t = 0)]
    pub gpu: usize,
    /// Exact recorded call labels to replay (default: every call in the dump)
    #[arg(long, value_delimiter = ',', conflicts_with = "call_index")]
    pub call_label: Vec<String>,
    /// Zero-based recorded call indices to replay (default: every call in the dump)
    #[arg(long, value_delimiter = ',', conflicts_with = "call_label")]
    pub call_index: Vec<usize>,
    /// Candidate op JSON spliced into the dump's manifest before replay
    #[arg(long, conflicts_with = "manifest")]
    pub candidate: Option<PathBuf>,
    /// Replacement manifest JSON replayed over the dump's recorded inputs
    #[arg(long, conflicts_with = "candidate")]
    pub manifest: Option<PathBuf>,
    /// Maximum allowed absolute difference for writable floating-point buffers
    #[arg(long)]
    pub max_abs: Option<f64>,
    /// Maximum allowed ULP distance for writable floating-point buffers
    #[arg(long)]
    pub max_ulp: Option<u64>,
    /// Print the replay report as one JSON object instead of text lines
    #[arg(long)]
    pub json: bool,
}

/// Execute `kern replay`, printing the report and returning 0 (PASS) or 1 (FAIL).
pub fn run_cli(o: ReplayOpts) -> Result<i32> {
    let tolerance = Tolerance { max_abs: o.max_abs, max_ulp: o.max_ulp }.check()?;
    let filter = CallFilter { labels: o.call_label, indices: o.call_index };
    let replacement = match (o.candidate, o.manifest) {
        (Some(path), None) => Replacement::Candidate(path),
        (None, Some(path)) => Replacement::Manifest(path),
        (None, None) => Replacement::None,
        (Some(_), Some(_)) => unreachable!("clap enforces --candidate / --manifest conflict"),
    };
    let plan = ReplayPlan::load(&o.dir, &filter, &replacement)?;
    let report = plan.run(&o.kernels, o.gpu, tolerance)?;
    if o.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&o.dir, &report);
    }
    Ok(if report.passed { 0 } else { 1 })
}

fn print_report(dir: &Path, report: &ReplayReport) {
    let verdict = if report.passed { "PASS" } else { "FAIL" };
    println!(
        "replay {} (program `{}` invocation {} cursor {}): {verdict}",
        dir.display(),
        report.program,
        report.invocation,
        report.cursor
    );
    for call in &report.calls {
        let label = call.label.as_deref().unwrap_or("<unlabeled>");
        let status = if call.passed { "PASS" } else { "FAIL" };
        println!("  call #{} ({label}) [{status}]:", call.index);
        for s in &call.storages {
            let tag = if s.passed { "ok  " } else { "FAIL" };
            let ro = if s.read_only { " ro" } else { "" };
            match &s.diff {
                StorageDiff::Buffer { cmp } => {
                    let dt = s.dtype.map_or_else(|| "?".into(), |d| d.to_string());
                    if cmp.identical() {
                        println!("    [{tag}] {} ({dt}{ro}, {} B): identical", s.id, s.bytes);
                    } else {
                        let ulp = cmp.max_ulp.map_or_else(|| "none".into(), |u| u.to_string());
                        println!(
                            "    [{tag}] {} ({dt}{ro}, {} B): {}/{} diff (max_abs={:.6e}, max_ulp={ulp}, signed_zero={}, nan_one_side={})",
                            s.id, s.bytes, cmp.n_diff, cmp.n, cmp.max_abs, cmp.signed_zero, cmp.nan_only_one_side
                        );
                    }
                }
                StorageDiff::State { diff_bytes, changed_blocks } => {
                    if *diff_bytes == 0 {
                        println!("    [{tag}] {} (state{ro}, {} B): identical", s.id, s.bytes);
                    } else {
                        let first = changed_blocks
                            .first()
                            .map_or_else(String::new, |r| format!(", first=[{}, {})", r[0], r[1]));
                        println!(
                            "    [{tag}] {} (state{ro}, {} B): {diff_bytes} diff bytes across {} block range(s){first}",
                            s.id,
                            s.bytes,
                            changed_blocks.len()
                        );
                    }
                }
            }
        }
    }
}

/// Subset of calls within a dump to replay; empty selects every recorded call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallFilter {
    pub labels: Vec<String>,
    pub indices: Vec<usize>,
}

/// Optional replacement implementation replayed over the dump's recorded inputs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Replacement {
    #[default]
    None,
    Candidate(PathBuf),
    Manifest(PathBuf),
}

/// Acceptance bounds applied to writable floating-point buffers.
/// Opaque states, integer buffers, read-only bindings, and one-sided NaNs
/// always require exact agreement.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tolerance {
    pub max_abs: Option<f64>,
    pub max_ulp: Option<u64>,
}

impl Tolerance {
    pub fn check(self) -> Result<Self> {
        if let Some(a) = self.max_abs {
            ensure!(a.is_finite() && a >= 0.0, "--max-abs must be finite and non-negative, got {a}");
        }
        Ok(self)
    }

    pub fn is_exact(self) -> bool {
        self.max_abs.is_none() && self.max_ulp.is_none()
    }
}

/// Checked plan for replaying one or more recorded calls on a standalone GPU.
#[derive(Debug, Clone)]
pub struct ReplayPlan {
    pub dir: PathBuf,
    pub manifest: Verified,
    pub program: String,
    pub invocation: u64,
    pub cursor: i64,
    pub vars: Vars,
    pub capacity: Option<Capacity>,
    pub calls: Vec<ReplayCall>,
}

/// One recorded call and every storage image restored before and checked after it.
#[derive(Debug, Clone)]
pub struct ReplayCall {
    pub index: usize,
    pub label: Option<String>,
    pub storages: Vec<ReplayStorage>,
}

/// One allocation restored from `before` and verified against `after`.
#[derive(Debug, Clone)]
pub struct ReplayStorage {
    pub id: String,
    pub kind: StorageKind,
    pub name: String,
    pub dtype: Option<DType>,
    pub bytes: u64,
    pub read_only: bool,
    pub before: Blob,
    pub after: Blob,
}

/// Numerical or byte-level comparison for one storage after replay.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StorageDiff {
    Buffer { cmp: Cmp },
    State { diff_bytes: u64, changed_blocks: Vec<[u64; 2]> },
}

/// Per-storage replay outcome.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StorageReport {
    pub id: String,
    pub kind: StorageKind,
    pub name: String,
    pub dtype: Option<DType>,
    pub bytes: u64,
    pub read_only: bool,
    pub passed: bool,
    pub diff: StorageDiff,
}

/// Per-call replay outcome.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CallReport {
    pub index: usize,
    pub label: Option<String>,
    pub passed: bool,
    pub storages: Vec<StorageReport>,
}

/// Complete replay verdict and per-call storage findings.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReplayReport {
    pub program: String,
    pub invocation: u64,
    pub cursor: i64,
    pub vars: Vars,
    pub passed: bool,
    pub calls: Vec<CallReport>,
}

#[derive(Deserialize)]
struct DumpMetadata {
    capacity: u64,
    sequence_slots: u64,
    observation: Observation,
}

#[derive(Deserialize)]
struct Observation {
    program: String,
    invocation: u64,
    cursor: i64,
    vars: Vars,
    rank: u64,
    phase: Phase,
    #[serde(default)]
    replay_requirements: Vec<String>,
    calls: Vec<ObservedCall>,
}

#[derive(Deserialize)]
struct ObservedCall {
    index: usize,
    label: Option<String>,
    storages: Vec<ObservedStorage>,
    before: BTreeMap<String, Blob>,
    after: BTreeMap<String, Blob>,
}

#[derive(Deserialize)]
struct ObservedStorage {
    id: String,
    storage: Storage,
    range: [u64; 2],
}

impl ReplayPlan {
    /// Verify a completed dump directory and check every replay precondition
    /// on the host before opening a CUDA device.
    pub fn load(dir: &Path, filter: &CallFilter, replacement: &Replacement) -> Result<Self> {
        ensure!(
            filter.labels.is_empty() || filter.indices.is_empty(),
            "replay call labels and call indices are mutually exclusive"
        );
        let artifact = Artifact::read(dir)?;
        let metadata: DumpMetadata = serde_json::from_value(artifact.metadata)
            .with_context(|| format!("parsing dump metadata in {}", dir.display()))?;
        let obs = metadata.observation;
        if !obs.replay_requirements.is_empty() {
            bail!("dump {} is not self-contained for replay: {}", dir.display(), obs.replay_requirements.join("; "));
        }
        ensure!(
            obs.phase == Phase::Both,
            "dump phase `{:?}` cannot be replayed and compared; expected `both`",
            obs.phase
        );
        ensure!(obs.rank == 0, "replay supports rank 0 standalone dumps; got rank {}", obs.rank);
        ensure!(!obs.calls.is_empty(), "dump contains no observed calls");

        let base_json = fs::read_to_string(dir.join("manifest.json"))
            .with_context(|| format!("reading {}", dir.join("manifest.json").display()))?;
        let base = Verified::from_json(&base_json)?;
        let manifest = apply_replacement(&base, replacement)?;
        check_standalone(&manifest)?;

        let program = manifest
            .programs
            .get(&obs.program)
            .with_context(|| format!("target manifest has no program `{}`", obs.program))?;
        ensure!(
            !program.once && !program.derive,
            "replay program `{}` must be a forward, not a once or derive program",
            obs.program
        );

        let selected = select_calls(&obs.calls, filter)?;
        let blobs: BTreeMap<&str, &Blob> = artifact.blobs.iter().map(|b| (b.id.as_str(), b)).collect();
        let mut calls = Vec::with_capacity(selected.len());
        for observed in selected {
            let call = program.calls.get(observed.index).with_context(|| {
                format!(
                    "target manifest program `{}` has no call index {} (len {})",
                    obs.program,
                    observed.index,
                    program.calls.len()
                )
            })?;
            let op = manifest.ops.get(&call.op).with_context(|| format!("no op `{}`", call.op))?;
            let mut target_dirs: BTreeMap<String, Vec<Option<Dir>>> = BTreeMap::new();
            for (arg, param) in call.args.iter().zip(&op.params) {
                let id = match arg {
                    Arg::Buf { buf, .. } => format!("buffer:{buf}"),
                    Arg::State { state, .. } => format!("state:{state}"),
                    _ => continue,
                };
                target_dirs.entry(id).or_default().push(param.dir());
            }

            let mut covered = BTreeSet::new();
            let mut storages = Vec::with_capacity(observed.storages.len());
            for item in &observed.storages {
                let expected_id = storage_id(item.storage.kind, &item.storage.name);
                ensure!(
                    item.id == expected_id,
                    "call {}: storage id `{}` disagrees with declaration `{expected_id}`",
                    observed.index,
                    item.id
                );
                ensure!(
                    item.range == [0, item.storage.bytes],
                    "call {}: storage `{}` range {:?} does not cover full allocation of {} bytes",
                    observed.index,
                    item.id,
                    item.range,
                    item.storage.bytes
                );
                let before = verified_blob(&blobs, &observed.before, &item.id, "before", observed.index)?;
                let after = verified_blob(&blobs, &observed.after, &item.id, "after", observed.index)?;
                ensure!(
                    before.bytes == item.storage.bytes && after.bytes == item.storage.bytes,
                    "call {}: storage `{}` blob sizes ({}, {}) disagree with allocation {}",
                    observed.index,
                    item.id,
                    before.bytes,
                    after.bytes,
                    item.storage.bytes
                );
                check_target_storage(&manifest, &item.storage, observed.index)?;
                let read_only = item.storage.arguments.iter().all(|a| a.param.dir() == Some(Dir::In));
                covered.insert(item.id.clone());
                storages.push(ReplayStorage {
                    id: item.id.clone(),
                    kind: item.storage.kind,
                    name: item.storage.name.clone(),
                    dtype: item.storage.dtype,
                    bytes: item.storage.bytes,
                    read_only,
                    before,
                    after,
                });
            }
            for needed in target_dirs.keys() {
                ensure!(
                    covered.contains(needed),
                    "call {}: target manifest binds `{needed}`, which is absent from the dump's before images",
                    observed.index
                );
            }
            calls.push(ReplayCall { index: observed.index, label: observed.label.clone(), storages });
        }

        let capacity = replay_capacity(&manifest, metadata.capacity, metadata.sequence_slots)?;
        Ok(Self {
            dir: dir.to_owned(),
            manifest,
            program: obs.program,
            invocation: obs.invocation,
            cursor: obs.cursor,
            vars: obs.vars,
            capacity,
            calls,
        })
    }

    /// Load a fresh standalone runtime without external checkpoint weights,
    /// restore each selected call's `before` images, execute that call alone,
    /// and compare every bound storage against its recorded `after` image.
    pub fn run(&self, kernels: &[PathBuf], gpu: usize, tolerance: Tolerance) -> Result<ReplayReport> {
        let tolerance = tolerance.check()?;
        let mut rt = Runtime::load(&self.manifest, kernels, gpu, self.capacity, None)?;
        let actual_sizes: BTreeMap<String, u64> = rt
            .buffer_sizes()
            .into_iter()
            .map(|(name, _, bytes)| (format!("buffer:{name}"), bytes))
            .chain(rt.state_sizes().into_iter().map(|(name, _, bytes)| (format!("state:{name}"), bytes)))
            .collect();
        for call in &self.calls {
            for s in &call.storages {
                let got = actual_sizes
                    .get(&s.id)
                    .copied()
                    .with_context(|| format!("runtime has no allocation for `{}`", s.id))?;
                ensure!(
                    got == s.bytes,
                    "call {}: `{}` allocation is {got} bytes in runtime, dump recorded {} bytes",
                    call.index,
                    s.id,
                    s.bytes
                );
            }
        }

        let mut call_reports = Vec::with_capacity(self.calls.len());
        let mut all_passed = true;
        for call in &self.calls {
            for s in &call.storages {
                restore_storage(&mut rt, &self.dir, s)?;
            }
            rt.run_range(&self.program, &self.vars, call.index, call.index + 1)?;
            let mut storage_reports = Vec::with_capacity(call.storages.len());
            let mut call_passed = true;
            for s in &call.storages {
                let diff = compare_storage(&rt, &self.dir, s)?;
                let passed = evaluate_storage(s.dtype, s.read_only, &diff, tolerance);
                call_passed &= passed;
                storage_reports.push(StorageReport {
                    id: s.id.clone(),
                    kind: s.kind,
                    name: s.name.clone(),
                    dtype: s.dtype,
                    bytes: s.bytes,
                    read_only: s.read_only,
                    passed,
                    diff,
                });
            }
            all_passed &= call_passed;
            call_reports.push(CallReport {
                index: call.index,
                label: call.label.clone(),
                passed: call_passed,
                storages: storage_reports,
            });
        }
        Ok(ReplayReport {
            program: self.program.clone(),
            invocation: self.invocation,
            cursor: self.cursor,
            vars: self.vars.clone(),
            passed: all_passed,
            calls: call_reports,
        })
    }
}

fn restore_storage(rt: &mut Runtime, dir: &Path, storage: &ReplayStorage) -> Result<()> {
    let path = dir.join(&storage.before.path);
    let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let mut buf = vec![0u8; (storage.bytes as usize).min(CHUNK)];
    let mut offset = 0u64;
    while offset < storage.bytes {
        let len = (storage.bytes - offset).min(CHUNK as u64) as usize;
        file.read_exact(&mut buf[..len])
            .with_context(|| format!("reading `{}` before blob at byte {offset}", storage.id))?;
        let at = usize::try_from(offset).context("replay restore offset overflow")?;
        match storage.kind {
            StorageKind::Buffer => rt.write_buffer_at(&storage.name, at, &buf[..len])?,
            StorageKind::State => rt.write_state_at(&storage.name, at, &buf[..len])?,
        }
        offset += len as u64;
    }
    Ok(())
}

fn compare_storage(rt: &Runtime, dir: &Path, storage: &ReplayStorage) -> Result<StorageDiff> {
    let path = dir.join(&storage.after.path);
    let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    match storage.kind {
        StorageKind::Buffer => {
            let dtype = storage.dtype.with_context(|| format!("buffer `{}` missing dtype", storage.name))?;
            let elem = dtype.bytes() as usize;
            let step = (CHUNK / elem).max(1) * elem;
            let mut expected = vec![0u8; (storage.bytes as usize).min(step)];
            let mut cmp = Cmp::default();
            let mut offset = 0u64;
            while offset < storage.bytes {
                let len = (storage.bytes - offset).min(step as u64) as usize;
                file.read_exact(&mut expected[..len])
                    .with_context(|| format!("reading `{}` after blob at byte {offset}", storage.id))?;
                let at = usize::try_from(offset).context("replay compare offset overflow")?;
                let actual = rt.read_buffer_at(&storage.name, at, len)?;
                cmp = cmp.merge(compare(dtype, &expected[..len], &actual));
                offset += len as u64;
            }
            Ok(StorageDiff::Buffer { cmp })
        }
        StorageKind::State => {
            let step = (CHUNK / BLOCK).max(1) * BLOCK;
            let mut expected = vec![0u8; (storage.bytes as usize).min(step)];
            let mut diff_bytes = 0u64;
            let mut blocks: Vec<[u64; 2]> = Vec::new();
            let mut offset = 0u64;
            while offset < storage.bytes {
                let len = (storage.bytes - offset).min(step as u64) as usize;
                file.read_exact(&mut expected[..len])
                    .with_context(|| format!("reading `{}` after blob at byte {offset}", storage.id))?;
                let at = usize::try_from(offset).context("replay compare offset overflow")?;
                let actual = rt.read_state_at(&storage.name, at, len)?;
                diff_bytes += expected[..len].iter().zip(&actual).filter(|(a, b)| a != b).count() as u64;
                for r in changed_blocks(&expected[..len], &actual) {
                    let lo = offset + r.start as u64;
                    let hi = offset + r.end as u64;
                    match blocks.last_mut() {
                        Some(last) if last[1] == lo => last[1] = hi,
                        _ => blocks.push([lo, hi]),
                    }
                }
                offset += len as u64;
            }
            Ok(StorageDiff::State { diff_bytes, changed_blocks: blocks })
        }
    }
}

/// Compute the `Capacity` needed to reproduce the dump's pooled state sizes.
/// `Runtime::load` adds one null line to `Capacity::slots`, whereas
/// `dump.json`'s `sequence_slots` already records `Runtime::seq_slots()`.
pub fn replay_capacity(manifest: &Manifest, capacity: u64, sequence_slots: u64) -> Result<Option<Capacity>> {
    let paged = manifest.states.values().any(|s| s.bytes_per_token > 0);
    let per_seq = manifest.states.values().any(|s| s.bytes_per_seq > 0);
    if !paged && !per_seq {
        return Ok(None);
    }
    if paged {
        ensure!(capacity > 0, "manifest declares paged state, but dump recorded capacity 0");
    }
    if per_seq {
        ensure!(sequence_slots > 0, "manifest declares per-sequence state, but dump recorded sequence_slots 0");
    }
    Ok(Some(Capacity {
        tokens: paged.then_some(capacity),
        slots: if per_seq { sequence_slots - 1 } else { 0 },
        landings: 0,
    }))
}

/// Evaluate whether one replayed storage meets the requested acceptance rule.
pub fn evaluate_storage(dtype: Option<DType>, read_only: bool, diff: &StorageDiff, tolerance: Tolerance) -> bool {
    match diff {
        StorageDiff::State { diff_bytes, .. } => *diff_bytes == 0,
        StorageDiff::Buffer { cmp } => {
            if read_only {
                return cmp.identical();
            }
            if cmp.nan_only_one_side > 0 {
                return false;
            }
            if tolerance.is_exact() {
                return cmp.identical();
            }
            if !dtype.is_some_and(is_float) {
                return cmp.identical();
            }
            if cmp.identical() {
                return true;
            }
            let abs_ok = tolerance.max_abs.is_none_or(|lim| cmp.max_abs.is_finite() && cmp.max_abs <= lim);
            let ulp_ok =
                tolerance.max_ulp.is_none_or(|lim| cmp.value_identical() || cmp.max_ulp.is_some_and(|u| u <= lim));
            abs_ok && ulp_ok
        }
    }
}

fn is_float(dt: DType) -> bool {
    matches!(dt, DType::Bf16 | DType::F16 | DType::F32 | DType::Fp8E4m3)
}

fn apply_replacement(base: &Verified, replacement: &Replacement) -> Result<Verified> {
    match replacement {
        Replacement::None => Ok(base.clone()),
        Replacement::Candidate(path) => {
            let text = fs::read_to_string(path).with_context(|| format!("reading candidate {}", path.display()))?;
            let cand = Candidate::from_json(&text).with_context(|| format!("parsing candidate {}", path.display()))?;
            candidate::splice(base, &cand).map_err(|e| anyhow::anyhow!("{e}"))
        }
        Replacement::Manifest(path) => {
            let text = fs::read_to_string(path).with_context(|| format!("reading manifest {}", path.display()))?;
            Ok(Verified::from_json(&text)?)
        }
    }
}

fn check_standalone(m: &Verified) -> Result<()> {
    for (name, b) in &m.buffers {
        ensure!(b.kind != BufferKind::Peer, "replay does not support peer buffer `{name}`");
    }
    ensure!(
        m.topology.is_none(),
        "replay supports a standalone single rank without topology; the manifest declares topology"
    );
    for (name, s) in &m.states {
        ensure!(s.host.is_none(), "replay does not support host state `{name}`");
    }
    Ok(())
}

fn select_calls<'a>(recorded: &'a [ObservedCall], filter: &CallFilter) -> Result<Vec<&'a ObservedCall>> {
    if filter.labels.is_empty() && filter.indices.is_empty() {
        return Ok(recorded.iter().collect());
    }
    let mut keep = BTreeSet::new();
    for &idx in &filter.indices {
        let pos = recorded
            .iter()
            .position(|c| c.index == idx)
            .with_context(|| format!("dump does not contain recorded call index {idx}"))?;
        keep.insert(pos);
    }
    for label in &filter.labels {
        let found: Vec<usize> = recorded
            .iter()
            .enumerate()
            .filter_map(|(pos, c)| (c.label.as_deref() == Some(label.as_str())).then_some(pos))
            .collect();
        ensure!(!found.is_empty(), "dump does not contain recorded call label `{label}` (labels match exactly)");
        keep.extend(found);
    }
    Ok(keep.into_iter().map(|pos| &recorded[pos]).collect())
}

fn storage_id(kind: StorageKind, name: &str) -> String {
    match kind {
        StorageKind::Buffer => format!("buffer:{name}"),
        StorageKind::State => format!("state:{name}"),
    }
}

fn verified_blob(
    index: &BTreeMap<&str, &Blob>,
    phase_map: &BTreeMap<String, Blob>,
    id: &str,
    phase: &str,
    call_index: usize,
) -> Result<Blob> {
    let blob = phase_map.get(id).with_context(|| format!("call {call_index}: missing `{phase}` image for `{id}`"))?;
    let expected = index
        .get(blob.id.as_str())
        .with_context(|| format!("call {call_index}: `{phase}` blob `{}` for `{id}` is not in dump.json", blob.id))?;
    ensure!(*expected == blob, "call {call_index}: `{phase}` blob `{}` for `{id}` disagrees with dump.json", blob.id);
    Ok(blob.clone())
}

fn check_target_storage(m: &Manifest, s: &Storage, call_index: usize) -> Result<()> {
    match s.kind {
        StorageKind::Buffer => {
            let b = m
                .buffers
                .get(&s.name)
                .with_context(|| format!("call {call_index}: target manifest has no buffer `{}`", s.name))?;
            ensure!(
                Some(b.dtype) == s.dtype,
                "call {call_index}: buffer `{}` dtype {:?} disagrees with dump {:?}",
                s.name,
                b.dtype,
                s.dtype
            );
        }
        StorageKind::State => {
            ensure!(m.states.contains_key(&s.name), "call {call_index}: target manifest has no state `{}`", s.name);
        }
    }
    Ok(())
}
