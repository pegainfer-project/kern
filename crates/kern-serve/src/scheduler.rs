//! The kern scheduler: every rank, many sequences.
//!
//! Implements infront's [`Scheduler`] contract — `submit`,
//! `step`, `metrics` — over a kern manifest whose every rank's accounting
//! is a [`Ranks`] (`ranks.rs` is the design: lockstep, owners, staging)
//! and whose ranks run what it decides through [`Executors`] (one process
//! per GPU, `executor.rs`). What the
//! manifest must speak is its [`Protocol`]: fills naming which buffer
//! carries the tokens, positions, slots and lengths of a call and which
//! output hands tokens back, and a `batch` on every program a step may
//! run — `groups` sequences of `rows` rows each. The scheduler picks a
//! forward by shape and never by name: a decode step and a speculative
//! round are the same motion — stage `rows` rows per sequence at its
//! position, run the forward that accepts `(b, rows)`, read the tokens it
//! hands each sequence, `count` of them when it says so — and differ only
//! in the rows the operator asked for (`--rows`, a shape the manifest
//! declares; the widest by default). A prompt goes through the forward
//! that takes one sequence of as many rows as fed, in chunks; when that
//! forward hands a token back (a hybrid GDN model, whose chunked kernels
//! must see every prompt token) every prompt token goes through it and
//! the first generated token comes from it, otherwise the last prompt
//! token is the first step's input.
//!
//! Policy, deliberately simple:
//! - prefill first: each step admits every waiting request it can seat,
//!   in order, and prefills each whole (one sequence, `chunk` tokens per
//!   call, launch by launch: no graph per chunk length), then runs one
//!   step over every running sequence;
//! - a request leases every KV page its worst case (`prompt + max_tokens`,
//!   plus `rows - 1` for the last step's rows past the end) needs at
//!   admission (`Ranks::lease`, on the rank with the fewest rows, then
//!   pages),
//!   so a step never runs out of pages and nothing is ever preempted; the
//!   row drops with the sequence;
//! - batches are padded up to a bucket size — the same bucket on every
//!   rank, from the most loaded one — and each bucket's forward is
//!   CUDA-graph-captured once; padding rows write into a page leased for
//!   them on each rank that nobody reads;
//! - the manifest draws each sequence's token over its sampling fills,
//!   staged from the request (`Cell::sampling`: its parameters, a seed
//!   drawn at admission without one). A manifest without them is greedy:
//!   a request that asks for a draw is refused at the endpoint
//!   (infront's `Capabilities`), and one made non-greedy by the generation
//!   config's defaults is logged once and served greedily;
//! - a speculative round is a forward of several rows per sequence whose
//!   `tokens` output is `[groups, rows]` and whose `count` output says how
//!   many of a sequence's the device accepted: the rows past the count
//!   land past the sequence's position and the next step overwrites them,
//!   the paged state's free rollback. Whether a round beats a plain step
//!   at a given batch size is the operator's call (`--rows`), not the
//!   scheduler's; so is a wider round a sequence starts with and steps
//!   with while its rounds keep accepting (`--widen`), which a batch takes
//!   only when all of it does;
//! - prefix reuse: a finished sequence's KV lives on as snapshots
//!   (`Ranks::checkpoint` / `retire`, indexed by their tokens in a `Prefix`
//!   tree over every rank), and a new prompt starts from the
//!   longest snapshot holding a proper prefix of it (`Ranks::lease_from`;
//!   prefill covers the rest). A paged-only manifest checkpoints every
//!   whole page as a sequence fills it — free, a shared page — so any
//!   earlier prompt or output is reusable at page granularity. A recurrent
//!   state cannot roll back, so a manifest with one checkpoints where its
//!   state is worth continuing and nowhere else. Once at the last page
//!   boundary before the next turn's prompt parts from this one,
//!   `Request::history_tokens`: the frontend's chat layer measured where
//!   the rendered conversation ends and the template's generation prompt
//!   begins, since the next turn renders the reply as history and the
//!   generation prompt anew; the prefill stops there for it, and the state
//!   slots are copied into the snapshot's own. On a page boundary the
//!   snapshot shares every page and is what the pooled tier can name. That is the turn's
//!   one snapshot: the next turn renders a reply after it (ours or a
//!   recorded one, as an agent trace replays) and pays for the reply and
//!   what follows it. Only a request with no such point is kept where it
//!   ends (the finished sequence's state slots become the snapshot's,
//!   nothing is copied), which a next turn continuing the whole context
//!   hits. The turns a conversation moved past stay until room is needed
//!   and go first (`Prefix`). A speculative round that
//!   accepted past `max_tokens` or the stop leaves a state no next turn
//!   continues, which is not kept. The prompt's snapshot is an
//!   optimization, never a reason to fail its request: `Busy` makes room
//!   as a lease does, and when nothing is left to make room with it is
//!   skipped. A `Busy` lease makes room and retries until it fits or
//!   nothing is left: the snapshot worth least (`Prefix`'s order) is
//!   dropped. A replicated group (positions dealt over its members) keeps
//!   nothing: its checkpoints and retires answer `None` and the prefix
//!   tree stays empty;
//! - the pooled tier (`pool/`, over Mooncake Store or a local disk), when the ranks
//!   joined one: every snapshot the prefix tree keeps is also put to the
//!   pool, whole pages and the state object of each member, and marked
//!   once every member's put landed, so a prompt arriving on any instance
//!   of the same manifest and weights finds it. A prompt is probed past
//!   the device hit (one batch: every page short of its last token and,
//!   with a state, the mark on each of their boundaries), fetched into its
//!   own lease from the newest mark whose pages all exist, and prefilled
//!   from there; a paged-only manifest fetches the longest run of pages
//!   instead. Probing and fetching requests hold
//!   their row and count toward the rank's rows, so a slow pool delays only
//!   its own request; a fetch that does not land puts the row back where
//!   the device left it (the snapshot's copies again, or the slot zeroed)
//!   and the prompt is prefilled from there. Nothing here calls the pool:
//!   every ask is an act answered in a later reply, and the scheduler
//!   polls the ranks for answers when nothing else runs
//!   (`kern_pool::Probe`, `Chain`, `Keys`, `Landing` are the decisions).

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use infront_engine::{
    FinishReason, PrefixCacheCounters, QueuedRequest, RejectReason, Request, RequestId, RequestLedger, Scheduler,
    SchedulerMetrics, SpecDecodeCounters, StopCause, StopPolicy, TokenLogprob, MAX_SPEC_TOKENS,
};
use kern_manifest::protocol::{Forward, Rows, Sampling};
use kern_manifest::Protocol;
use kern_pool::{landed, objects, Chain, Denied, Keys, Landing, Prefix, Probe};
use tracing::{debug, info, warn};

use crate::executor::Executors;
use crate::logline;
use crate::logprobs::{Score, MAX_TOP};
use crate::pd::Run;
use crate::ranks::{Cell, Landed, Rank, Ranks, Row, Snapshot, Staged};

/// Decode batch buckets; a batch is padded up to the smallest one that
/// fits and each bucket owns one captured graph.
const BUCKETS: [usize; 18] = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024];

pub(crate) fn bucket(n: usize) -> usize {
    BUCKETS.iter().copied().find(|&b| b >= n).unwrap_or(n)
}

pub struct Policy {
    /// Prefill chunk (tokens per `prefill` call): the manifest's `tokens`
    /// bound, or a smaller one.
    pub chunk: Option<usize>,
    /// Cap on concurrently running sequences per rank (≤ the manifest's
    /// `seqs` bound).
    pub max_seqs: usize,
    /// Rows per sequence of a step, a shape the manifest declares; the
    /// widest by default.
    pub rows: Option<u64>,
    /// A wider shape a sequence steps with while its rounds go well.
    pub widen: Option<Widen>,
}

/// When a sequence steps with the wider shape: after a round that
/// accepted at least `up` drafts at `rows`, or `stay` at the wider shape.
/// A batch takes the wider shape only when every sequence in it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Widen {
    pub rows: u64,
    pub up: u64,
    pub stay: u64,
}

/// How this process drives the manifest: the forwards a step and a
/// prompt go through and the batch they allow. Pure over the protocol and
/// the ranks' size, so a synthetic manifest exercises every rejection.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Plan {
    /// Rows per sequence of a step.
    rows: u64,
    /// The forward that takes one sequence of `rows` rows; a batch of `b`
    /// runs the one the protocol picks for `(b, rows)`.
    step: Forward,
    /// The wider shape and its forward, when a sequence may step with it.
    wide: Option<(Widen, Forward)>,
    /// The forward a prompt chunk goes through.
    chunk: Forward,
    /// Concurrent sequences per rank.
    max_seqs: usize,
}

/// Whether driving `p` at `rows` per sequence (its widest when not asked),
/// widened or not, scores what it draws: one token per sequence, from
/// logits each forward [`Plan::check`] picks for it can read back (the
/// one-row step and the chunk; a speculative round it never drives does
/// not count).
pub fn scores(p: &Protocol, rows: Option<u64>, widen: bool) -> bool {
    rows.or(p.row_shapes().last().copied()) == Some(1)
        && !widen
        && [p.forward(1, Rows::Const(1)), p.chunk()]
            .into_iter()
            .flatten()
            .filter(|f| f.emits.is_some())
            .all(|f| f.logits.is_some())
}

impl Plan {
    /// `page` is the ranks' page in tokens (the pad page a step's rows
    /// must fit), `seqs_max` its sequences per rank, `want_rows` and
    /// `want_seqs` the operator's asks.
    fn check(
        p: &Protocol,
        page: usize,
        seqs_max: usize,
        want_rows: Option<u64>,
        widen: Option<Widen>,
        want_seqs: usize,
    ) -> Result<Plan> {
        let shapes = p.row_shapes();
        let Some(rows) = want_rows.or(shapes.last().copied()) else {
            bail!("no program takes a fixed number of rows per sequence: nothing to run a step with")
        };
        let forward = |rows: u64| -> Result<Forward> {
            let Some(f) = p.forward(1, Rows::Const(rows)).cloned() else {
                bail!("no program takes one sequence of {rows} rows; the manifest declares rows {shapes:?}")
            };
            if rows as usize > page {
                bail!("{rows} rows per sequence per step exceed the {page}-token pad page");
            }
            if rows as usize - 1 > MAX_SPEC_TOKENS {
                bail!("{} rows past the first per step, the frontend's metrics hold {MAX_SPEC_TOKENS}", rows - 1);
            }
            Ok(f)
        };
        let step = forward(rows)?;
        let wide = match widen {
            None => None,
            Some(w) if w.rows <= rows => {
                bail!("widening to {} rows from {rows}: the wider shape must be wider", w.rows)
            }
            Some(w) if w.up >= rows || w.stay >= w.rows => {
                bail!(
                    "widening after {} of {} drafts, staying after {} of {}: more than a round drafts",
                    w.up,
                    rows - 1,
                    w.stay,
                    w.rows - 1
                )
            }
            Some(_) if step.count.is_none() => {
                bail!("widening needs a round at {rows} rows that counts what it accepted")
            }
            Some(w) => Some((w, forward(w.rows)?)),
        };
        let Some(chunk) = p.chunk().cloned() else {
            bail!("no program takes one sequence of as many rows as fed: nothing to feed a prompt through")
        };
        let widest = wide.as_ref().map_or(rows, |(w, _)| w.rows);
        let max_seqs = want_seqs
            .clamp(1, seqs_max)
            .min(p.rows.max as usize / widest as usize)
            .min(p.max_groups(Rows::Const(rows)) as usize)
            .min(wide.as_ref().map_or(usize::MAX, |(w, _)| p.max_groups(Rows::Const(w.rows)) as usize))
            .max(1);
        Ok(Plan { rows, step, wide, chunk, max_seqs })
    }

    /// The widest rows a step takes.
    fn widest(&self) -> u64 {
        self.wide.as_ref().map_or(self.rows, |(w, _)| w.rows)
    }

    /// Rows a step writes past the token it feeds: what a lease holds past
    /// `prompt + max_tokens` so the last step's rows have slots.
    fn headroom(&self) -> usize {
        self.widest() as usize - 1
    }

    /// The acceptance counters, for a plan whose steps take several rows.
    fn counters(&self) -> Option<SpecDecodeCounters> {
        (self.rows > 1).then(|| SpecDecodeCounters { num_spec_tokens: self.widest() - 1, ..Default::default() })
    }

    /// Rows of a step over sequences that each want the wider shape or not.
    fn rows_for(&self, mut wants_wide: impl Iterator<Item = bool>) -> u64 {
        match &self.wide {
            Some((w, _)) if wants_wide.all(|x| x) => w.rows,
            _ => self.rows,
        }
    }

    /// Whether a sequence wants the wider shape after a step of `rows`
    /// that accepted `accepted` drafts.
    fn wants_wide(&self, rows: u64, accepted: u64) -> bool {
        self.wide.as_ref().is_some_and(|(w, _)| accepted >= if rows == w.rows { w.stay } else { w.up })
    }
}

struct Seq {
    id: RequestId,
    /// Tokens already in the KV state.
    pos: usize,
    /// The token the next decode step feeds at `pos`.
    next: u32,
    /// Tokens counted against `max_tokens`, the stop token included; what
    /// a speculative round accepted past it or `max_tokens` is not.
    generated: usize,
    /// Tokens the client got as text: `generated` less the stop token.
    /// The state can hold more (a round's accepted tokens past the end),
    /// which is what `finish` checks against.
    emitted: usize,
    max_tokens: usize,
    min_tokens: usize,
    /// How its tokens are drawn.
    sampling: Sampling,
    /// Best tokens each of its tokens is scored with, when it asked.
    logprobs: Option<usize>,
    /// The request's EOS and explicit stop ids, as the frontend lowered
    /// them (`ignore_eos` arrives as a policy without an EOS).
    stop: StopPolicy,
    /// Its KV pages and state slots across its group; returned when the
    /// sequence drops.
    row: Row,
    prompt_len: usize,
    /// The tokens in the state, `pos` of them; the prefix tree keys this
    /// sequence's snapshots by them.
    history: Vec<i64>,
    /// Tokens already checkpointed, a whole number of pages.
    checkpointed: usize,
    /// Its history ends before its prompt does, so its end is not kept.
    parts: bool,
    admitted: Instant,
    /// Its next step wants the plan's wider shape.
    wide: bool,
}

/// Why `scores` cannot be what a greedy draw of `toks` read: a drawn
/// token that is not its row's best means the scores came from another
/// buffer than the draw's (the protocol found it by shape). It proves the
/// argmax only: a monotone transform the draw fuses (a softcap, a
/// temperature) leaves the order, and the check, as they were.
fn misread(sampling: &Sampling, toks: &[u32], scores: &[Option<Score>]) -> Option<String> {
    if *sampling != Sampling::GREEDY {
        return None;
    }
    toks.iter().zip(scores).find_map(|(t, s)| match s {
        Some(s) if !s.best => Some(format!(
            "greedy token {t} ranks {} in the logits it was scored with: they are not the ones it was drawn from; logprobs refused",
            s.rank
        )),
        _ => None,
    })
}

impl Seq {
    /// `fed` went through a program and is in the state now.
    fn advance(&mut self, fed: impl IntoIterator<Item = u32>) {
        for t in fed {
            self.pos += 1;
            self.history.push(t as i64);
        }
    }

    /// Account `toks` as generated, as far as [`cut`] takes them. The stop
    /// token goes to the ledger with its cause (infront's convention: the
    /// frontend counts it as vLLM does and strips it from the text) but not
    /// into `emitted`. Finishes the request in the ledger when it is done,
    /// otherwise the last token is the next step's input. Returns how many
    /// tokens were emitted and whether the sequence finished.
    /// `scores` is parallel to `toks` when the request asked for them.
    /// `scoring` is whether the server still serves scores: a misread
    /// turns it off for good, and fails every request that asked for them.
    fn emit(
        &mut self,
        toks: &[u32],
        scores: Vec<Option<Score>>,
        scoring: &mut bool,
        ledger: &mut RequestLedger,
    ) -> (u64, bool) {
        let refused = match misread(&self.sampling, toks, &scores) {
            Some(bad) => {
                *scoring = false;
                Some(bad)
            }
            None if !*scoring && scores.iter().any(Option::is_some) => Some(
                "logprobs refused: a greedy draw showed the scores are not the logits tokens are drawn from".into(),
            ),
            None => None,
        };
        if let Some(bad) = refused {
            warn!(request = %self.id, "{bad}");
            ledger.fail(self.id, bad);
            return (0, true);
        }
        let (taken, end) = cut(toks, self.generated, self.max_tokens, self.min_tokens, &self.stop);
        let emitted = taken - matches!(end, Some(End::Stop(_))) as usize;
        self.generated += taken;
        self.emitted += emitted;
        if taken > 0 {
            let scores: Vec<Option<TokenLogprob>> = match self.logprobs {
                Some(_) => scores.into_iter().take(taken).map(|s| s.map(Into::into)).collect(),
                None => Vec::new(),
            };
            ledger.push_tokens(self.id, &toks[..taken], &scores);
        }
        let done = match end {
            Some(end) => {
                let reason = match end {
                    End::Stop(c) => FinishReason::Stop(c),
                    End::Length => FinishReason::Length,
                };
                debug!(
                    request = %self.id,
                    reason = ?reason,
                    prompt = self.prompt_len,
                    generated = self.generated,
                    elapsed_s = logline::secs(self.admitted.elapsed()),
                    "finished"
                );
                ledger.finish(self.id, reason);
                true
            }
            None => {
                if let Some(&t) = toks.last() {
                    self.next = t;
                }
                false
            }
        };
        (emitted as u64, done)
    }
}

/// Why a sequence's tokens end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Stop(StopCause),
    Length,
}

/// How many of `toks` a sequence that has generated `generated` of
/// `max_tokens` takes: through the first stop token (once `min_tokens`
/// came before it) or the one reaching `max_tokens`, and why it ends there;
/// all of them and `None` otherwise. A stop token wins over `max_tokens`
/// when it is both.
fn cut(
    toks: &[u32],
    generated: usize,
    max_tokens: usize,
    min_tokens: usize,
    stop: &StopPolicy,
) -> (usize, Option<End>) {
    toks.iter()
        .enumerate()
        .find_map(|(i, &t)| {
            let stops = generated + i >= min_tokens;
            match stops.then(|| stop.classify(t, |_| false)).flatten() {
                Some(c) => Some((i + 1, End::Stop(c))),
                None => (generated + i + 1 >= max_tokens).then_some((i + 1, End::Length)),
            }
        })
        .map_or((toks.len(), None), |(n, end)| (n, Some(end)))
}

/// A request between admission and prefill, waiting on the pooled tier,
/// its row leased and its device snapshot held for the fallback.
struct Pending {
    q: QueuedRequest,
    row: Row,
    /// What the row was restored from, the fallback's copies.
    hit: Option<Snapshot>,
    ids: Vec<i64>,
    stage: Stage,
}

#[derive(Clone)]
enum Stage {
    Probing(Probe),
    /// Fetching `len` tokens, pages `first..` of them.
    Fetching {
        len: usize,
        first: usize,
        landing: Landing,
    },
}

/// A snapshot being put, held so its pages and slot stay until every
/// member landed; `mark` is written then, for a snapshot with a state.
struct Putting {
    snap: Snapshot,
    len: usize,
    landing: Landing,
    mark: Option<String>,
}

/// The pooled tier as the scheduler sees it: the namespace its keys are
/// in and every act awaiting an answer.
struct Pooled {
    keys: Keys,
    pending: BTreeMap<u64, Pending>,
    puts: BTreeMap<u64, Putting>,
    /// Marks being written, each holding its snapshot until it is.
    marks: BTreeMap<u64, Snapshot>,
    /// Answers heard and not yet acted on.
    inbox: Vec<(Rank, Landed)>,
}

impl Pooled {
    fn busy(&self) -> bool {
        !self.pending.is_empty() || !self.puts.is_empty() || !self.marks.is_empty()
    }
}

pub struct KernScheduler<E = Executors> {
    ranks: Ranks,
    exec: E,
    policy: Policy,
    /// Tokens per `prefill` call, within the manifest's bound.
    chunk: usize,
    plan: Plan,
    /// Draft acceptance, for a plan whose steps take several rows.
    counters: Option<SpecDecodeCounters>,
    waiting: VecDeque<QueuedRequest>,
    running: Vec<Seq>,
    /// Snapshots of finished prefixes, for the next prompt that shares
    /// one (see the module doc).
    prefix: Prefix<Snapshot>,
    /// Checkpoint at every page (a paged-only manifest) rather than only
    /// where a prompt's history and a request end (one with a recurrent state).
    every_page: bool,
    /// Every program that hands a token back draws one per sequence from
    /// logits it leaves readable: a request may ask for logprobs.
    scores: bool,
    warned_sampling: bool,
    stats: Stats,
    /// What the frontend's `/metrics` says of the snapshots: cumulative,
    /// where `stats` is the log line's window.
    prefix_cache: PrefixCacheCounters,
    pool: Option<Pooled>,
}

/// Rolling counters for the periodic log line, reset when it prints.
struct Stats {
    since: Instant,
    /// Steps and their time.
    steps: u64,
    step_ns: u128,
    /// Tokens emitted to the ledger.
    tokens: u64,
    /// Prompt tokens fed through the chunk forward, and their time.
    prefill_tokens: u64,
    prefill_ns: u128,
    /// Prompt tokens found in a snapshot, and snapshots evicted for room.
    prefix_hit_tokens: u64,
    evictions: u64,
    /// Requests whose prompt was found in a snapshot, with the tokens found.
    resident_hits: u64,
    resident_hit_tokens: u64,
    /// Prompts checkpointed where their history ends (a recurrent state),
    /// and those skipped for want of room.
    prompt_checkpoints: u64,
    prompt_skips: u64,
    /// The acceptance counters at the window's start, so the window's
    /// acceptance is reported rather than the process's.
    spec_at: (u64, u64, u64),
    /// The pooled tier: probes answered, of them hits (something to
    /// fetch), fetches that landed with the tokens they brought, fetches
    /// that did not, puts landed and puts that did not.
    pool_probes: u64,
    pool_hits: u64,
    pool_fetched: u64,
    pool_fetched_tokens: u64,
    pool_fetch_fails: u64,
    pool_puts: u64,
    pool_put_fails: u64,
}

impl Stats {
    fn new(counters: &Option<SpecDecodeCounters>) -> Stats {
        let spec_at =
            counters.as_ref().map_or((0, 0, 0), |c| (c.num_drafts, c.num_draft_tokens, c.num_accepted_tokens));
        Stats {
            since: Instant::now(),
            steps: 0,
            step_ns: 0,
            tokens: 0,
            prefill_tokens: 0,
            prefill_ns: 0,
            prefix_hit_tokens: 0,
            evictions: 0,
            resident_hits: 0,
            resident_hit_tokens: 0,
            prompt_checkpoints: 0,
            prompt_skips: 0,
            spec_at,
            pool_probes: 0,
            pool_hits: 0,
            pool_fetched: 0,
            pool_fetched_tokens: 0,
            pool_fetch_fails: 0,
            pool_puts: 0,
            pool_put_fails: 0,
        }
    }
}

/// Public facts the frontend wants at launch.
pub struct Facts {
    pub total_blocks: usize,
    pub block_size: usize,
    /// Longest request (prompt + completion) one sequence can hold.
    pub max_request_tokens: usize,
}

impl<E: Run> KernScheduler<E> {
    /// Wrap the loaded ranks (weights bound, peers connected, pads
    /// leased): settle how the head drives the manifest, within its
    /// bounds. `keys` is the pooled tier's namespace when the ranks joined one.
    pub fn new(ranks: Ranks, exec: E, policy: Policy, keys: Option<Keys>) -> Result<KernScheduler<E>> {
        let plan =
            Plan::check(ranks.protocol(), ranks.page(), ranks.seqs_max(), policy.rows, policy.widen, policy.max_seqs)?;
        if keys.is_some() && ranks.interleave().is_some() {
            bail!("a replicated group keeps nothing: it has nothing to share with a pooled tier");
        }
        let max = ranks.protocol().rows.max as usize;
        let chunk = match policy.chunk {
            None => max,
            Some(c) if (1..=max).contains(&c) => c,
            Some(c) => bail!("--chunk {c}: the manifest's `tokens` bound is {max}; a chunk can only be smaller"),
        };
        let policy = Policy { max_seqs: plan.max_seqs, ..policy };
        let counters = plan.counters();
        let stats = Stats::new(&counters);
        let every_page = !ranks.has_seq_state();
        let scores = scores(ranks.protocol(), Some(plan.rows), plan.wide.is_some());
        let prefix = Prefix::new(ranks.page());
        let s = KernScheduler {
            ranks,
            exec,
            policy,
            chunk,
            plan,
            counters,
            waiting: VecDeque::new(),
            running: Vec::new(),
            prefix,
            every_page,
            scores,
            warned_sampling: false,
            stats,
            prefix_cache: PrefixCacheCounters::default(),
            pool: keys.map(|keys| Pooled {
                keys,
                pending: BTreeMap::new(),
                puts: BTreeMap::new(),
                marks: BTreeMap::new(),
                inbox: Vec::new(),
            }),
        };
        s.log_ready();
        Ok(s)
    }

    /// What the frontend advertises at launch.
    pub fn facts(&self) -> Facts {
        // What admit() leases is `prompt + max_tokens + headroom`;
        // advertise the request-shaped remainder so the frontend clamps
        // `max_tokens` to something admissible instead of the scheduler
        // bouncing it (the wire turns a scheduler reject into a 500).
        Facts {
            total_blocks: self.ranks.pages_total(),
            block_size: self.ranks.page(),
            max_request_tokens: self.ranks.max_seq_tokens() - self.headroom(),
        }
    }

    fn headroom(&self) -> usize {
        self.plan.headroom()
    }

    fn log_ready(&self) {
        let (ranks, policy, plan, facts) = (&self.ranks, &self.policy, &self.plan, self.facts());
        let (slots, _) = ranks.seq_slots();
        // Pages: what requests can lease (one more per rank holds the
        // padding rows). Graphs are captured per bucket on first use
        // unless `eager`.
        info!(
            ranks = ranks.groups().ranks(),
            group = ranks.groups().size(),
            pages = facts.total_blocks,
            page = facts.block_size,
            seq_slots = (slots > 0).then_some(slots),
            max_seqs_per_rank = policy.max_seqs,
            max_request_tokens = facts.max_request_tokens,
            chunk = self.chunk,
            buckets = ?BUCKETS.iter().filter(|&&b| b <= policy.max_seqs).collect::<Vec<_>>(),
            rows = plan.rows,
            step = %plan.step.name,
            widen = ?plan.wide.as_ref().map(|(w, f)| format!("`{}` at {} rows after {} / {} accepted", f.name, w.rows, w.up, w.stay)),
            prefill = match plan.chunk.emits {
                Some(_) => format!("`{}`, emits the first token", plan.chunk.name),
                None => format!("`{}`, state only", plan.chunk.name),
            },
            checkpoints = if self.every_page { "every page" } else { "at history end and request end" },
            pooled = self.pool.is_some(),
            "scheduler ready"
        );
    }

    /// Rows each rank has running or waiting on the pooled tier.
    fn rows_per_rank(&self) -> Vec<usize> {
        let mut rows = vec![0usize; self.ranks.groups().ranks()];
        let pending = self.pool.iter().flat_map(|p| p.pending.values()).map(|p| p.row.owner());
        for owner in self.running.iter().map(|s| s.row.owner()).chain(pending) {
            rows[owner.index()] += 1;
        }
        rows
    }

    /// Admit waiting requests in order and prefill each (single sequence,
    /// chunked); one that cannot be seated stops the scan.
    fn admit(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        while let Some(q) = self.waiting.front() {
            let id = q.id;
            if ledger.is_aborted(id) {
                ledger.retire(id);
                self.waiting.pop_front();
                continue;
            }
            let cap = self.policy.max_seqs;
            let rows = self.rows_per_rank();
            if rows.iter().all(|&r| r >= cap) {
                break;
            }
            let prompt = q.request.prompt_tokens.len();
            let max_tokens = q.request.max_tokens;
            let worst = prompt + max_tokens + self.headroom();
            let limit = self.ranks.max_seq_tokens();
            if prompt == 0 || worst > limit {
                ledger.reject(id, RejectReason::ContextLength { prompt_tokens: prompt, max_tokens, limit });
                self.waiting.pop_front();
                continue;
            }
            if let Some(feature) = self.unscored(&q.request) {
                ledger.reject(id, RejectReason::Unsupported { feature });
                self.waiting.pop_front();
                continue;
            }
            let ids: Vec<i64> = q.request.prompt_tokens.iter().map(|&t| t as i64).collect();
            // A hit continues on the snapshot's owner, which must have a row free.
            let owner = self.prefix.lookup(&ids).map(|h| h.found.owner());
            if owner.is_some_and(|o| rows[o.index()] >= cap) {
                break;
            }
            // Room made for a retry may have dropped the snapshot hit
            // above: look it up again.
            let got = loop {
                let ranks = &mut self.ranks;
                let attempt = match self.prefix.lookup(&ids) {
                    Some(h) => ranks.lease_from(&h.found, h.len, worst).map(|row| (row, Some(h.found))),
                    None => ranks.lease(worst, |r| Some(rows[r.index()]).filter(|&n| n < cap)).map(|row| (row, None)),
                };
                match attempt {
                    Err(Denied::Busy) if self.make_room() => {}
                    r => break r,
                }
            };
            let (row, hit) = match got {
                Ok(got) => got,
                Err(Denied::Busy) => break, // wait for pages / a slot
                Err(Denied::ExceedsRow { limit }) => {
                    ledger.reject(id, RejectReason::ContextLength { prompt_tokens: prompt, max_tokens, limit });
                    self.waiting.pop_front();
                    continue;
                }
                Err(Denied::ExceedsPool) => {
                    ledger.reject(id, RejectReason::KvBudget { prompt_tokens: prompt, worst_case_tokens: worst });
                    self.waiting.pop_front();
                    continue;
                }
            };
            let q = self.waiting.pop_front().unwrap();
            let probe = self
                .pool
                .as_ref()
                .and_then(|_| Probe::plan(!self.every_page, self.ranks.page(), row.prefix(), prompt, None));
            match probe {
                Some(probe) => self.probe(q, row, hit, ids, probe),
                None => {
                    let device = row.prefix();
                    self.admit_one(q, row, device, ledger)?
                }
            }
        }
        Ok(())
    }

    /// Ask the pooled tier what it holds of `q`'s prompt past the device's
    /// `row.prefix()`; the answer admits it (`landed`).
    fn probe(&mut self, q: QueuedRequest, row: Row, hit: Option<Snapshot>, ids: Vec<i64>, probe: Probe) {
        let pool = self.pool.as_mut().expect("probing with a pool");
        let keys = probe.keys(&pool.keys, &Chain::of(self.ranks.page(), &ids));
        debug!(request = %q.id, device_hit = row.prefix(), pages = ?probe.pages, "probing");
        let id = self.ranks.probe(keys);
        pool.pending.insert(id, Pending { q, row, hit, ids, stage: Stage::Probing(probe) });
    }

    /// Act on every answer heard: a probe's choice becomes a fetch, a
    /// fetch landed (or not) admits its request, a put landed is marked.
    /// Admitting prefills, which hears more: the inbox is drained until
    /// nothing is left.
    fn drain(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        while let Some((rank, l)) = self.pool.as_mut().and_then(|p| p.inbox.pop()) {
            let pool = self.pool.as_mut().expect("an inbox needs a pool");
            let member = self.ranks.groups().member(rank.index());
            if let Some(mut p) = pool.pending.remove(&l.id) {
                // An aborted fetch keeps its row until every member's get
                // answered: the others may still be writing into it.
                let aborted = ledger.is_aborted(p.q.id);
                match p.stage.clone() {
                    Stage::Probing(_) if aborted => ledger.retire(p.q.id),
                    Stage::Probing(probe) => {
                        self.stats.pool_probes += 1;
                        self.prefix_cache.host_queries += (p.ids.len() - p.row.prefix()) as u64;
                        match probe.chosen(&l.ok) {
                            Some(len) => {
                                self.stats.pool_hits += 1;
                                self.fetch(p, len, probe.pages.start)
                            }
                            None => {
                                debug!(request = %p.q.id, "pool miss");
                                let device = p.row.prefix();
                                self.admit_one(p.q, p.row, device, ledger)?
                            }
                        }
                    }
                    Stage::Fetching { len, first, landing } => {
                        let got = landed(&l.ok, !self.every_page, len, first, self.ranks.page());
                        let landing = landing.heard(member, got).context("a fetch's landing")?;
                        match landing.done() {
                            None => {
                                p.stage = Stage::Fetching { len, first, landing };
                                pool.pending.insert(l.id, p);
                            }
                            Some(_) if aborted => ledger.retire(p.q.id),
                            Some(got) if got > p.row.prefix() => {
                                let device = p.row.prefix();
                                self.stats.pool_fetched += 1;
                                self.stats.pool_fetched_tokens += (got - device) as u64;
                                debug!(request = %p.q.id, device_hit = device, fetched = got, "pool hit");
                                p.row.filled(got);
                                self.admit_one(p.q, p.row, device, ledger)?
                            }
                            Some(_) => {
                                let device = p.row.prefix();
                                self.stats.pool_fetch_fails += 1;
                                debug!(request = %p.q.id, device_hit = device, asked = len, "pool fetch did not land");
                                self.ranks.restore(&p.row, p.hit.as_ref());
                                self.admit_one(p.q, p.row, device, ledger)?
                            }
                        }
                    }
                }
            } else if let Some(mut put) = pool.puts.remove(&l.id) {
                let whole = l.ok.iter().all(|&b| b);
                put.landing = put.landing.heard(member, if whole { put.len } else { 0 }).context("a put's landing")?;
                match put.landing.done() {
                    None => {
                        pool.puts.insert(l.id, put);
                    }
                    Some(got) if got == put.len => {
                        self.stats.pool_puts += 1;
                        if let Some(key) = put.mark {
                            let id = self.ranks.mark(key);
                            pool.marks.insert(id, put.snap);
                        }
                    }
                    Some(_) => {
                        self.stats.pool_put_fails += 1;
                        debug!(tokens = put.len, "pool put did not land");
                    }
                }
            } else if pool.marks.remove(&l.id).is_some() {
                if !l.ok.iter().all(|&b| b) {
                    self.stats.pool_put_fails += 1;
                }
            } else {
                bail!("rank {}: an answer to pooled act {} nobody asked", rank.index(), l.id);
            }
        }
        Ok(())
    }

    /// Fetch `len` tokens of `p`'s prompt into its row, pages `first..`.
    fn fetch(&mut self, p: Pending, len: usize, first: usize) {
        let pool = self.pool.as_mut().expect("fetching with a pool");
        let chain = Chain::of(self.ranks.page(), &p.ids[..len]);
        let me = p.row.me();
        let objects = p
            .row
            .parts()
            .iter()
            .enumerate()
            .map(|(m, l)| objects(&pool.keys, None, &chain, &p.ids[..len], first, m, me, l.page_ids(), l.seq_slot()))
            .collect();
        let (id, landing) = self.ranks.get(&p.row, objects);
        debug!(request = %p.q.id, device_hit = p.row.prefix(), len, "fetching");
        pool.pending.insert(id, Pending { stage: Stage::Fetching { len, first, landing }, ..p });
    }

    /// Put `snap`, which holds `tokens`, to the pooled tier: with a state,
    /// every whole page and each member's state object, marked once all
    /// landed; without, the last page alone (the earlier ones were put
    /// when they were sealed).
    fn put(&mut self, snap: &Snapshot, tokens: &[i64]) {
        let Some(pool) = self.pool.as_mut() else { return };
        let unit = self.ranks.page();
        let chain = Chain::of(unit, tokens);
        let (len, whole, me) = (tokens.len(), tokens.len() / unit, snap.me());
        let first = if self.every_page { whole } else { 1 };
        let objects = snap
            .parts()
            .iter()
            .enumerate()
            .map(|(m, cp)| objects(&pool.keys, None, &chain, tokens, first, m, me, &cp.page_ids(), cp.seq_slot()))
            .collect();
        let mark = (!self.every_page).then(|| pool.keys.mark(chain.at(whole)));
        let (id, landing) = self.ranks.put(snap, objects);
        pool.puts.insert(id, Putting { snap: snap.clone(), len, landing, mark });
    }

    /// Start `q` running in `row` (past the row's prefix): through the
    /// chunk forward when the manifest has one, else with the prompt
    /// queued for the steps. `device` is what the device held of the
    /// prefix before the pooled tier filled the rest, the prefix itself
    /// without one: what landed from the pool is checkpointed here too.
    fn admit_one(&mut self, q: QueuedRequest, mut row: Row, device: usize, ledger: &mut RequestLedger) -> Result<()> {
        let id = q.id;
        let prompt = q.request.prompt_tokens.len();
        let max_tokens = q.request.max_tokens;
        let ids: Vec<i64> = q.request.prompt_tokens.iter().map(|&t| t as i64).collect();
        let sampling = crate::ranks::sampling(&q.request.params);
        let logprobs = q.request.logprobs;
        if !q.request.params.is_greedy() && !self.ranks.protocol().samples() && !self.warned_sampling {
            warn!(
                request = %id,
                temperature = q.request.params.temperature,
                top_p = q.request.params.top_p,
                top_k = q.request.params.top_k,
                "non-greedy sampling params, but this manifest takes no sampling fills: served greedily; further requests are not warned about"
            );
            self.warned_sampling = true;
        }
        ledger.admit(id);
        let t0 = Instant::now();
        let start = row.prefix();
        // The prompt tokens this request did not pay for: its `usage` says so
        // (`prompt_tokens_details.cached_tokens`), zero included, so a caller
        // can tell a miss from an engine that does not report hits.
        ledger.set_cached_tokens(id, start);
        // Every prompt token goes through the chunk forward when it hands
        // the first generated token back itself; otherwise everything but
        // the last, which is the first step's input. A snapshot hit skips
        // its tokens (never the last one). A recurrent state is kept at the
        // page boundary before the frontend says the next turn parts from
        // this prompt, so the prefill stops there once; a state the pool
        // landed exactly there is kept too (nothing is prefilled for it),
        // and not put again.
        let parts = !self.every_page && q.request.history_tokens.is_some_and(|m| m < prompt);
        let f = self.plan.chunk.clone();
        let n_pre = if f.emits.is_some() { prompt } else { prompt - 1 };
        let unit = self.ranks.page();
        let mark = (!self.every_page)
            .then_some(q.request.history_tokens)
            .flatten()
            .map(|m| m / unit * unit)
            .filter(|&m| m > device && m >= start && m <= n_pre);
        let first = match mark {
            Some(m) => {
                let first = self.prefill(&f, &row, &ids[..m], start, sampling, logprobs.filter(|_| m == n_pre))?;
                self.keep_prompt(&mut row, &ids[..m], id, m > start)?;
                match m < n_pre {
                    true => self.prefill(&f, &row, &ids[..n_pre], m, sampling, logprobs)?,
                    false => first,
                }
            }
            None => self.prefill(&f, &row, &ids[..n_pre], start, sampling, logprobs)?,
        };
        self.stats.prefill_ns += t0.elapsed().as_nanos();
        self.stats.prefill_tokens += (n_pre - start) as u64;
        self.stats.prefix_hit_tokens += start as u64;
        if device > 0 {
            self.stats.resident_hits += 1;
            self.stats.resident_hit_tokens += device as u64;
        }
        let c = &mut self.prefix_cache;
        c.queries += prompt as u64;
        c.hits += start as u64;
        c.external_unspecified_hits += (start - device) as u64;
        debug!(
            request = %id,
            prompt,
            max_tokens,
            row = ?row,
            prefix_hit = start,
            prefill_ms = logline::ms(t0.elapsed()),
            "admitted"
        );
        let page = self.ranks.page();
        let mut seq = Seq {
            id,
            pos: n_pre,
            next: q.request.prompt_tokens[n_pre.min(prompt - 1)],
            generated: 0,
            emitted: 0,
            max_tokens,
            min_tokens: q.request.min_tokens,
            sampling,
            logprobs,
            stop: q.request.stop_policy.clone(),
            row,
            prompt_len: prompt,
            history: ids[..n_pre].to_vec(),
            checkpointed: device / page * page,
            parts,
            admitted: t0,
            wide: true,
        };
        self.checkpoint(&mut seq)?;
        if let (Some(tok), score) = first {
            let (emitted, done) = seq.emit(&[tok], vec![score], &mut self.scores, ledger);
            self.stats.tokens += emitted;
            if done {
                self.finish(seq);
                return Ok(());
            }
        }
        self.running.push(seq);
        Ok(())
    }

    /// The `key.len()` tokens `row` holds, which `key` names, as a snapshot
    /// of its recurrent state, put to the pooled tier when `put`. `Busy`
    /// makes room and retries; with nothing left to make room with or any
    /// other denial, the request runs on without it.
    fn keep_prompt(&mut self, row: &mut Row, key: &[i64], id: RequestId, put: bool) -> Result<()> {
        loop {
            match self.ranks.checkpoint(row, key.len()) {
                Ok(Some(snap)) => {
                    if put {
                        self.put(&snap, key);
                    }
                    self.prefix.insert(key, snap);
                    self.stats.prompt_checkpoints += 1;
                    return Ok(());
                }
                Ok(None) => return Ok(()),
                Err(Denied::Busy) if self.make_room() => {}
                Err(d) => {
                    debug!(request = %id, tokens = key.len(), denied = %d, "history not kept");
                    self.stats.prompt_skips += 1;
                    return Ok(());
                }
            }
        }
    }

    /// Hand every rank what is queued for it.
    fn poll(&mut self) -> Result<()> {
        let orders = self.ranks.orders(None);
        let answers = self.exec.run(orders)?;
        self.heard(&answers)
    }

    /// Run `f` over a staged step on every rank: what it handed each cell.
    /// Run `f` over a staged step on every rank: what it handed each
    /// cell, and each cell's score when it asked.
    fn run(&mut self, st: &mut Staged, f: &Forward) -> Result<(Vec<Vec<i64>>, Vec<Option<Score>>)> {
        let orders = self.ranks.orders(Some(st.items(f)));
        let answers = self.exec.run(orders)?;
        self.heard(&answers)?;
        Ok((st.emitted(self.ranks.protocol(), f, &answers)?, st.scores(&answers)?))
    }

    /// Why `r` asks for scores this scheduler cannot give, if it does:
    /// every prompt position's (the forwards score the drawn token only),
    /// more than [`MAX_TOP`] best tokens, or any from a plan that drafts.
    fn unscored(&self, r: &Request) -> Option<String> {
        match (r.prompt_logprobs, r.logprobs) {
            (Some(_), _) => Some("prompt_logprobs".into()),
            (_, Some(k)) if k > MAX_TOP => Some(format!("more than {MAX_TOP} top logprobs (asked {k})")),
            (_, Some(_)) if !self.scores => Some("logprobs with this manifest or speculative plan".into()),
            _ => None,
        }
    }

    /// What the pooled tier answered goes to the inbox, for `drain`.
    fn heard(&mut self, answers: &[crate::ranks::Answer]) -> Result<()> {
        let landed = self.ranks.heard(answers)?;
        match &mut self.pool {
            Some(p) => p.inbox.extend(landed.into_iter().rev()),
            None if !landed.is_empty() => bail!("a rank answered a pooled act, and no pooled tier was joined"),
            None => {}
        }
        Ok(())
    }

    /// Room for a `Busy` lease: the snapshot worth least is dropped.
    /// `false` when nothing is kept.
    fn make_room(&mut self) -> bool {
        match self.prefix.evict() {
            Some(key) => {
                debug!(tokens = key.len(), "dropped");
                self.stats.evictions += 1;
                true
            }
            None => false,
        }
    }

    /// Checkpoint every whole page of `s` not yet checkpointed, when the
    /// manifest checkpoints every page.
    fn checkpoint(&mut self, s: &mut Seq) -> Result<()> {
        if !self.every_page {
            return Ok(());
        }
        let unit = self.ranks.page();
        while s.checkpointed + unit <= s.pos {
            let len = s.checkpointed + unit;
            let Some(snap) = self.ranks.checkpoint(&mut s.row, len)? else { return Ok(()) };
            self.put(&snap, &s.history[..len]);
            self.prefix.insert(&s.history[..len], snap);
            s.checkpointed = len;
        }
        Ok(())
    }

    /// A sequence is done: with a recurrent state and no history point
    /// kept before its end, its whole context becomes a snapshot (the
    /// slots move, nothing is copied); without one, every whole page
    /// already is. A state holding tokens the client
    /// never got (a speculative round accepted past `max_tokens` or the
    /// stop) is a key no next turn can send: it returns to the pool.
    fn finish(&mut self, s: Seq) {
        if self.every_page || s.pos == 0 || s.parts {
            return;
        }
        // The last token is normally the next input, not in the state
        // yet; the stop token itself may be in it, and stays: a chat's
        // next turn ends the answer with it.
        let visible = s.prompt_len + s.emitted;
        let past = s.history.get(visible..).unwrap_or_default();
        if s.pos > visible + 1 || past.iter().any(|&t| s.stop.classify(t as u32, |_| false).is_none()) {
            debug!(request = %s.id, tokens = s.pos, visible, "not kept");
            return;
        }
        if let Some(snap) = self.ranks.retire(s.row, s.pos) {
            self.prefix.insert(&s.history, snap);
        }
    }

    /// Drop aborted sequences before a step so they neither pad nor compute.
    fn drop_aborted(&mut self, ledger: &mut RequestLedger) {
        let running = std::mem::take(&mut self.running);
        for s in running {
            if ledger.is_aborted(s.id) {
                ledger.retire(s.id);
                self.finish(s);
            } else {
                self.running.push(s);
            }
        }
    }

    /// Chunked single-sequence prefill of `ids[start..]` at positions
    /// `start..` of `row` (`start` is the row's prefix) through `f`; the
    /// first generated token when `f` hands it back.
    fn prefill(
        &mut self,
        f: &Forward,
        row: &Row,
        ids: &[i64],
        start: usize,
        sampling: Sampling,
        score: Option<usize>,
    ) -> Result<(Option<u32>, Option<Score>)> {
        let chunk = self.chunk;
        let mut first = (None, None);
        let mut pos = start;
        while pos < ids.len() {
            let c = (ids.len() - pos).min(chunk);
            let last = pos + c == ids.len();
            let score = score.filter(|_| last && f.emits.is_some());
            let cells = [Cell { row, ids: ids[pos..pos + c].to_vec(), pos, sampling, score }];
            let mut st = self.ranks.stage(&cells, c, |_| 1)?;
            let (out, mut scores) = self.run(&mut st, f)?;
            pos += c;
            if last {
                first = (out[0].first().map(|&t| t as u32), scores.swap_remove(0));
            }
        }
        Ok(first)
    }

    /// One step over every running sequence: `rows` rows per sequence at
    /// its position, the forward the protocol picks for the batch, and
    /// what it hands each sequence back.
    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        self.drop_aborted(ledger);
        if self.running.is_empty() {
            return Ok(());
        }
        let rows = self.plan.rows_for(self.running.iter().map(|s| s.wide));
        let t0 = Instant::now();
        let max_seqs = self.policy.max_seqs;
        // Each sequence feeds its next token `rows` times; a speculative
        // round drafts the rows past the first on the device.
        let cells: Vec<Cell> = self
            .running
            .iter()
            .map(|s| Cell {
                row: &s.row,
                ids: vec![s.next as i64; rows as usize],
                pos: s.pos,
                sampling: s.sampling,
                score: s.logprobs,
            })
            .collect();
        let mut st = self.ranks.stage(&cells, rows as usize, |k| bucket(k).min(max_seqs))?;
        drop(cells);
        let f = st.forward(self.ranks.protocol(), rows).expect("planned: every bucket up to max_seqs has a forward");
        let (out, mut scores) = self.run(&mut st, &f)?;
        self.stats.step_ns += t0.elapsed().as_nanos();
        self.stats.steps += 1;

        let running = std::mem::take(&mut self.running);
        for (i, mut s) in running.into_iter().enumerate() {
            let toks: Vec<u32> = out[i].iter().map(|&t| t as u32).collect();
            // The first token is the next input's answer; the rest are
            // accepted drafts.
            let accepted = toks.len().saturating_sub(1);
            s.wide = self.plan.wants_wide(rows, accepted as u64);
            if let Some(c) = &mut self.counters {
                for p in &mut c.num_accepted_tokens_per_pos[..accepted] {
                    *p += 1;
                }
                c.num_drafts += 1;
                c.num_draft_tokens += rows - 1;
                c.num_accepted_tokens += accepted as u64;
            }
            // The tokens taken are in the state now: what was fed and
            // every accepted one after it.
            let taken = toks.len().max(1);
            s.advance(std::iter::once(s.next).chain(toks[..taken - 1].iter().copied()));
            let (n, done) = s.emit(&toks, vec![scores[i].take()], &mut self.scores, ledger);
            self.stats.tokens += n;
            if done {
                self.finish(s);
            } else {
                self.checkpoint(&mut s)?;
                self.running.push(s);
            }
        }
        Ok(())
    }

    /// One line per 5 s window in which anything happened; a window that
    /// only idled is dropped (and restarted, so the next line's rates are
    /// over its own window). `accepted` / `accept_pct` are the window's.
    fn log_stats(&mut self) {
        let st = &self.stats;
        let dt = st.since.elapsed();
        if dt.as_secs() < 5 {
            return;
        }
        if st.tokens > 0 || st.prefill_tokens > 0 || st.pool_probes > 0 || st.pool_puts > 0 {
            let round = |x: f64, d: f64| (x * d).round() / d;
            let (slots, slots_used) = self.ranks.seq_slots();
            let (drafts, draft_tokens, accepted) = self.counters.as_ref().map_or((0, 0, 0), |c| {
                (c.num_drafts - st.spec_at.0, c.num_draft_tokens - st.spec_at.1, c.num_accepted_tokens - st.spec_at.2)
            });
            let pool = self.pool.as_ref();
            info!(
                running = self.running.len(),
                rows_per_rank = ?self.rows_per_rank(),
                waiting = self.waiting.len(),
                pooling = pool.map(|p| p.pending.len()),
                pool_probes = pool.map(|_| st.pool_probes),
                pool_hits = pool.map(|_| st.pool_hits),
                pool_fetched = pool.map(|_| st.pool_fetched),
                pool_fetched_tokens = pool.map(|_| st.pool_fetched_tokens),
                pool_fetch_fails = pool.map(|_| st.pool_fetch_fails),
                pool_puts = pool.map(|_| st.pool_puts),
                pool_put_fails = pool.map(|_| st.pool_put_fails),
                pool_putting = pool.map(|p| p.puts.len() + p.marks.len()),
                kv_pct = round(self.ranks.pages_used() as f64 * 100.0 / self.ranks.pages_total().max(1) as f64, 10.0),
                steps = st.steps,
                step_ms = round(st.step_ns as f64 / 1e6 / st.steps.max(1) as f64, 100.0),
                tok_s = round(st.tokens as f64 / dt.as_secs_f64(), 1.0),
                prefill_tokens = st.prefill_tokens,
                prefill_tok_s =
                    (st.prefill_ns > 0).then(|| round(st.prefill_tokens as f64 / (st.prefill_ns as f64 / 1e9), 1.0)),
                prefix_hit_tokens = st.prefix_hit_tokens,
                resident_hits = st.resident_hits,
                resident_hit_tokens = st.resident_hit_tokens,
                checkpoints = self.prefix.entries(),
                prompt_checkpoints = (!self.every_page).then_some(st.prompt_checkpoints),
                prompt_skips = (!self.every_page).then_some(st.prompt_skips),
                evictions = st.evictions,
                slots_used = self.ranks.has_seq_state().then_some(slots_used),
                slots = self.ranks.has_seq_state().then_some(slots),
                accepted = self.counters.as_ref().map(|_| round((accepted + drafts) as f64 / drafts.max(1) as f64, 100.0)),
                accept_pct =
                    self.counters.as_ref().map(|_| round(accepted as f64 * 100.0 / draft_tokens.max(1) as f64, 1.0)),
                "stats"
            );
        }
        self.stats = Stats::new(&self.counters);
    }
}

impl<E: Run + Send> Scheduler for KernScheduler<E> {
    fn submit(&mut self, request: QueuedRequest) {
        self.waiting.push_back(request);
    }

    /// Admit, then step. With nothing running, the ranks are polled for
    /// what is queued on them and, when only the pooled tier is awaited,
    /// after a moment rather than as fast as the loop turns.
    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        self.drain(ledger)?;
        self.admit(ledger)?;
        if self.running.is_empty() {
            let awaiting = self.pool.as_ref().is_some_and(Pooled::busy);
            if awaiting && !self.ranks.outstanding() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if awaiting || self.ranks.outstanding() {
                self.poll()?;
                self.drain(ledger)?;
            }
        }
        self.step(ledger)?;
        self.drain(ledger)?;
        self.log_stats();
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            kv_used_blocks: self.ranks.pages_used() as u64,
            kv_total_blocks: self.ranks.pages_total() as u64,
            num_running_reqs: self.running.len() as u64,
            num_waiting_reqs: (self.waiting.len() + self.pool.as_ref().map_or(0, |p| p.pending.len())) as u64,
            spec_decode: self.counters,
            prefix_cache: Some(self.prefix_cache),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_manifest::types::Manifest;
    use kern_manifest::verify;

    #[test]
    fn a_greedy_token_scored_below_its_rows_best_refuses_the_scores() {
        let scored = |logits: &[f32], token: u32, k: usize| Some(crate::logprobs::score(logits, token, k));
        let greedy = Sampling::GREEDY;
        assert_eq!(misread(&greedy, &[0], &[scored(&[2.0, 1.0], 0, 1)]), None);
        // Tied for the best, with no alternatives asked for: still the argmax.
        assert_eq!(misread(&greedy, &[0], &[scored(&[1.0, 1.0, 0.0], 0, 0)]), None);
        assert!(misread(&greedy, &[0, 2], &[scored(&[2.0, 1.0], 0, 0), scored(&[3.0, 1.0, 0.0], 2, 0)])
            .is_some_and(|m| m.contains("token 2 ranks 3")));
        let sampled = Sampling { temperature: 1.0, ..Sampling::GREEDY };
        assert_eq!(misread(&sampled, &[2], &[scored(&[3.0, 1.0, 0.0], 2, 0)]), None);
        assert_eq!(misread(&greedy, &[5], &[None]), None);
    }

    #[test]
    fn a_sequence_takes_tokens_through_its_stop_or_its_length() {
        use infront_engine::EosPolicy;
        let stop = StopPolicy::new(EosPolicy::Token(9), vec![7]);
        assert_eq!(cut(&[1, 2, 3], 0, 10, 0, &stop), (3, None));
        assert_eq!(cut(&[1, 9, 3], 0, 10, 0, &stop), (2, Some(End::Stop(StopCause::Eos(9)))));
        assert_eq!(cut(&[1, 2, 3], 8, 10, 0, &stop), (2, Some(End::Length)));
        assert_eq!(cut(&[1, 7], 8, 10, 0, &stop), (2, Some(End::Stop(StopCause::Token(7)))));
        assert_eq!(cut(&[9, 7, 1], 0, 10, 2, &stop), (3, None));
        assert_eq!(cut(&[9, 7, 9], 0, 10, 2, &stop), (3, Some(End::Stop(StopCause::Eos(9)))));
        assert_eq!(cut(&[9], 0, 1, 1, &stop), (1, Some(End::Length)));
        assert_eq!(cut(&[], 0, 10, 0, &stop), (0, None));
        // Every token string over {plain, stop, eos} up to four long, at
        // every count already generated short of the limit and every `min_tokens`.
        let alphabet = [1u32, 7, 9];
        let strings = (0..=4u32).flat_map(|n| {
            (0..3usize.pow(n)).map(move |k| (0..n).map(|i| alphabet[k / 3usize.pow(i) % 3]).collect::<Vec<_>>())
        });
        for toks in strings {
            for (generated, max) in (1..=5).flat_map(|m| (0..m).map(move |g| (g, m))) {
                for min in 0..=max {
                    let (taken, end) = cut(&toks, generated, max, min, &stop);
                    let active =
                        |s: &[u32]| s.iter().enumerate().filter(|&(i, &t)| generated + i >= min && t != 1).count();
                    let fact = match end {
                        None => taken == toks.len() && active(&toks) == 0 && generated + taken < max,
                        Some(End::Stop(_)) => {
                            active(&toks[..taken]) == 1
                                && generated + taken > min
                                && toks[taken - 1] != 1
                                && generated + taken <= max
                        }
                        Some(End::Length) => active(&toks[..taken]) == 0 && generated + taken == max,
                    };
                    assert!(fact, "{toks:?} at {generated}/{max} (min {min}): ({taken}, {end:?})");
                }
            }
        }
    }

    /// The plain contract of kern-manifest's own tests: a prefill chunk
    /// that only writes state, a one-row step for one sequence and one
    /// for four.
    fn plain() -> Manifest {
        Manifest::from_json(include_str!("../../kern-manifest/tests/fixtures/plain.json")).unwrap()
    }

    /// The same plus a speculative round: 4 rows per sequence for up to 2
    /// sequences, handing back 4 tokens and a count.
    fn speculative() -> Manifest {
        let mut v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&plain()).unwrap()).unwrap();
        v["buffers"]["verify_tokens"] =
            serde_json::json!({"kind": "output", "dtype": "i64", "shape": ["seqs", 4], "fill": "tokens"});
        v["buffers"]["nacc"] =
            serde_json::json!({"kind": "output", "dtype": "i32", "shape": ["seqs"], "fill": "count"});
        v["ops"]["accept"] = serde_json::json!({"params": ["out buffer<i64>", "out buffer<i32>"], "impl": {"launches": [{"entry": "extern:x"}]}});
        v["programs"]["round"] = serde_json::json!({"batch": {"groups": 2, "rows": 4}, "calls": [
            {"op": "accept", "args": [{"buf": "verify_tokens"}, {"buf": "nacc"}]}]});
        Manifest::from_json(&v.to_string()).unwrap()
    }

    fn check(m: &Manifest, page: usize, rows: Option<u64>, seqs: usize) -> Result<Plan> {
        Plan::check(&Protocol::check(&verify(m.clone())?)?, page, 4, rows, None, seqs)
    }

    fn rejects(m: &Manifest, page: usize, rows: Option<u64>, what: &str) {
        let Err(e) = check(m, page, rows, 4) else { panic!("accepted, expected `{what}`") };
        let e = format!("{e:#}");
        assert!(e.contains(what), "{e}");
    }

    #[test]
    fn a_round_never_driven_at_one_row_leaves_the_one_row_plan_scored() {
        let mut v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&speculative()).unwrap()).unwrap();
        v["buffers"]["embed"] = serde_json::json!({"kind": "input", "dtype": "bf16", "shape": [32, 8]});
        v["buffers"]["logits"] = serde_json::json!({"kind": "workspace", "dtype": "bf16", "shape": ["seqs", 32]});
        v["buffers"]["next_token"]["domain"] = serde_json::json!({"index_into": "embed"});
        v["ops"]["lm"] = serde_json::json!({"params": ["in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"entry": "extern:x"}]}});
        v["ops"]["draw"] = serde_json::json!({"params": ["in buffer<bf16>", "out buffer<i64>"], "impl": {"launches": [{"entry": "extern:x"}]}});
        let calls = v["programs"]["decode"]["calls"].as_array_mut().unwrap();
        calls.push(serde_json::json!({"op": "lm", "args": [{"buf": "embed"}, {"buf": "logits"}]}));
        calls.push(serde_json::json!({"op": "draw", "args": [{"buf": "logits"}, {"buf": "next_token"}]}));
        let p = Protocol::check(&verify(Manifest::from_json(&v.to_string()).unwrap()).unwrap()).unwrap();
        assert_eq!(
            (
                scores(&p, Some(1), false),
                scores(&p, Some(4), false),
                scores(&p, None, false),
                scores(&p, Some(1), true)
            ),
            (true, false, false, false)
        );
    }

    #[test]
    fn plain_plan() {
        let p = check(&plain(), 16, None, 4).unwrap();
        assert_eq!((p.rows, p.step.name.as_str(), p.chunk.name.as_str()), (1, "decode", "prefill"));
        assert_eq!((p.headroom(), p.counters().is_none(), p.chunk.emits), (0, true, None));
        // The operator's ask, within the sequences bound.
        assert_eq!(
            (check(&plain(), 16, None, 0).unwrap().max_seqs, check(&plain(), 16, None, 100).unwrap().max_seqs),
            (1, 4)
        );
    }

    #[test]
    fn the_widest_rows_by_default() {
        let p = check(&speculative(), 16, None, 4).unwrap();
        assert_eq!((p.rows, p.step.name.as_str(), p.headroom()), (4, "round", 3));
        assert_eq!(p.counters().map(|c| c.num_spec_tokens), Some(3));
        // Four rows per sequence fit twice in 8, and the round takes two sequences.
        assert_eq!(p.max_seqs, 2);
        // The plain step on the same manifest, on request.
        let p = check(&speculative(), 16, Some(1), 4).unwrap();
        assert_eq!((p.rows, p.step.name.as_str(), p.max_seqs), (1, "decode", 4));
    }

    /// `speculative` plus a second round: 8 rows for one
    /// sequence, with its own tokens output and the shared count.
    fn two_rounds() -> Manifest {
        let mut v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&speculative()).unwrap()).unwrap();
        v["buffers"]["verify_tokens8"] =
            serde_json::json!({"kind": "output", "dtype": "i64", "shape": ["seqs", 8], "fill": "tokens"});
        v["programs"]["round8"] = serde_json::json!({"batch": {"groups": 1, "rows": 8}, "calls": [
            {"op": "accept", "args": [{"buf": "verify_tokens8"}, {"buf": "nacc"}]}]});
        Manifest::from_json(&v.to_string()).unwrap()
    }

    fn widened(m: &Manifest, page: usize, rows: u64, widen: Widen) -> Result<Plan> {
        Plan::check(&Protocol::check(&verify(m.clone())?)?, page, 4, Some(rows), Some(widen), 4)
    }

    #[test]
    fn widening() {
        let w = Widen { rows: 8, up: 3, stay: 3 };
        let p = widened(&two_rounds(), 16, 4, w).unwrap();
        assert_eq!(
            (p.rows, p.step.name.as_str(), p.wide.as_ref().map(|(_, f)| f.name.as_str())),
            (4, "round", Some("round8"))
        );
        // Leases and counters are sized for the wider shape; 8 rows fit once in 8.
        assert_eq!((p.headroom(), p.counters().map(|c| c.num_spec_tokens), p.max_seqs), (7, Some(7), 1));
        // Up after every draft of a narrow round, stay while 3 of 7 land.
        assert_eq!(
            (p.wants_wide(4, 2), p.wants_wide(4, 3), p.wants_wide(8, 3), p.wants_wide(8, 2)),
            (false, true, true, false)
        );
        let p = widened(&two_rounds(), 16, 4, Widen { stay: 6, ..w }).unwrap();
        assert!(!p.wants_wide(8, 5) && p.wants_wide(8, 6));
        // A batch widens only when all of it does.
        assert_eq!((p.rows_for([true, true].into_iter()), p.rows_for([true, false].into_iter())), (8, 4));
        assert_eq!(check(&two_rounds(), 16, Some(4), 4).unwrap().rows_for([true].into_iter()), 4);
        let rejects = |w: Widen, what: &str| {
            let e = format!("{:#}", widened(&two_rounds(), 16, 4, w).unwrap_err());
            assert!(e.contains(what), "{e}");
        };
        rejects(Widen { rows: 4, ..w }, "must be wider");
        rejects(Widen { up: 4, ..w }, "more than a round drafts");
        rejects(Widen { stay: 8, ..w }, "more than a round drafts");
        rejects(Widen { rows: 6, ..w }, "no program takes one sequence of 6 rows");
        let e = format!("{:#}", widened(&two_rounds(), 4, 4, w).unwrap_err());
        assert!(e.contains("exceed the 4-token pad page"), "{e}");
    }

    #[test]
    fn plan_rejections() {
        rejects(&plain(), 16, Some(4), "no program takes one sequence of 4 rows; the manifest declares rows [1]");
        rejects(&speculative(), 2, Some(4), "exceed the 2-token pad page");
        let mut m = plain();
        m.programs.remove("prefill");
        m.ops.remove("write");
        rejects(&m, 16, None, "nothing to feed a prompt through");
        // Only a chunk forward, one that hands a token back: nothing to step with.
        let mut m = plain();
        let head = m.programs["decode"].calls[0].clone();
        m.programs.get_mut("prefill").unwrap().calls.push(head);
        m.programs.remove("decode");
        rejects(&m, 16, None, "no program takes a fixed number of rows");
    }
}
