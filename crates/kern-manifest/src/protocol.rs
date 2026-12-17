//! The serving protocol: what a manifest tells a driver about how to call
//! it, read off the manifest's own declarations and settled before any
//! GPU is touched.
//!
//! A manifest speaks to two readers. The runtime reads structure —
//! shapes, `index_into`, dataflow — and executes blindly. A serving loop
//! needs three more facts, and v4 puts each in the manifest rather than in
//! the loop's source: which buffer carries which role in a call (`fill`
//! on inputs and outputs), what shape of call each program accepts
//! (`batch` on programs: `groups` sequences of `rows` rows), and which
//! programs run once after load (`once`). Everything else the loop wants
//! — the var a call's rows go in, which buffers are page tables, which
//! outputs a program produces — follows from those and from structure the
//! runtime already reads, so the loop never names a buffer, a program or
//! a var: [`Protocol::check`] is the one place a name is read, and what
//! it hands out is typed.
//!
//! The axes. A call has `groups` sequences of `rows` rows each on this
//! rank, and the vars that count them are declared as such: the var with
//! `axis: rows` ([`Axis::Rows`]), the var with `axis: groups`
//! ([`Axis::Groups`]). A manifest whose batch spans several ranks (a
//! `tp` group) lays some buffers out over a third var, the rows of every
//! rank of the group with this rank's first, declared `axis: ranks`
//! ([`Axis::Ranks`]).
//! A fill or a line table is over one of these three; fixed lengths
//! ([`Axis::Fixed`]) are for what is declared at its bound: the
//! `cu_seqlens` buffer, the collectives' one-word `error` flag. The roles
//! say nothing about the axes: a manifest that reads no sequence length
//! still has a sequence axis, and a pipeline stage past the first takes
//! no tokens at all.
//!
//! A program with a `batch` is a [`Forward`]. Which tokens it hands back is
//! not a role but dataflow: the `tokens` output it writes (one per
//! sequence, or one per row when the buffer is `[groups, rows]`), and the
//! `count` output it writes, if any, says how many of a sequence's the
//! caller takes. A decode step, a prefill chunk and a speculative round
//! are the same call to the driver — stage `rows` rows per sequence, run,
//! read `tokens` and `count` — which is why there is no role: the shape
//! is the role. A row shape therefore names one program, which takes every
//! call up to its `groups` bound; kernels that differ with the batch are an
//! op's launches, each run over its range of a var (`when`), never a second
//! program for the same rows.
//!
//! A kernel sized by the context rather than by the call (a prefill that
//! expands every cached row of its sequence) runs over a var the program's
//! `batch` names as `context`: the call's sequences' lengths once their
//! rows are in, summed (a call of several sequences expands them all), which
//! the driver already knows from the lengths it stages. One var bounds every
//! context in a manifest.
//!
//! A rank group may split the states rather than the rows ([`Shards`]).
//! Paged states dealt by position over a group (decode context
//! parallelism) make the group's batch a replicated one: every member
//! takes the same rows in the same order, so the rows and groups axes are
//! the group's and there is no ranks axis; what differs per member is only
//! what addresses its own positions (its slots, local lengths, page and
//! line tables). A per-sequence state split by heads is each member's
//! part of every row of the state, whatever the batch.

use crate::types::*;
use crate::Verified;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The axis a caller-facing buffer's first dimension spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// One entry per row of this rank's call.
    Rows,
    /// One entry per sequence of this rank's call.
    Groups,
    /// One entry per row of every rank of the group: this rank's rows
    /// first, then the other members' in group order from it.
    Ranks,
    /// A fixed length declared at the bound.
    Fixed(u64),
}

/// A var a call is sized by, with its bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bound {
    pub var: String,
    pub max: u64,
}

/// A caller-facing buffer: its role, element type and layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filled {
    pub name: String,
    pub fill: Fill,
    pub dtype: DType,
    pub axis: Axis,
    /// Entries per axis element: `w` for a `[groups, w]` buffer, else 1.
    pub width: u64,
}

impl Filled {
    /// `v` as the buffer's element type, little-endian.
    pub fn encode(&self, v: &Values) -> Vec<u8> {
        v.encode(self.dtype)
    }

    /// The buffer's bytes as values.
    pub fn decode(&self, b: &[u8]) -> Vec<i64> {
        match self.dtype {
            DType::I32 => b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as i64).collect(),
            _ => b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect(),
        }
    }
}

/// What a caller stages into an input: the values in the role's own
/// domain, integers for most, floats for sampling's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Values {
    Ints(Vec<i64>),
    Floats(Vec<f32>),
}

impl Values {
    pub fn len(&self) -> usize {
        match self {
            Values::Ints(v) => v.len(),
            Values::Floats(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The integer column, `None` for a float one.
    pub fn ints(&self) -> Option<&[i64]> {
        match self {
            Values::Ints(v) => Some(v),
            Values::Floats(_) => None,
        }
    }

    /// The values as elements of `dtype`, little-endian: i32, f32 or
    /// else i64, each value converted as `as` does.
    pub fn encode(&self, dtype: DType) -> Vec<u8> {
        match (self, dtype) {
            (Values::Ints(v), DType::I32) => v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
            (Values::Ints(v), DType::F32) => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
            (Values::Ints(v), _) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            (Values::Floats(v), DType::I32) => v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
            (Values::Floats(v), DType::F32) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            (Values::Floats(v), _) => v.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect(),
        }
    }
}

/// One sequence's sampling parameters, what the sampling fills carry per
/// sequence: `temperature` 0 takes the most likely token, `top_k` under 1,
/// `top_p` 1 and `min_p` 0 keep every token, and the same `seed` over the
/// same batch draws the same tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: i64,
}

impl Sampling {
    /// The most likely token, every step.
    pub const GREEDY: Sampling = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0 };

    /// The roles that carry a [`Sampling`], one buffer each, all or none.
    pub const FILLS: [Fill; 5] = [Fill::Temperature, Fill::TopK, Fill::TopP, Fill::MinP, Fill::Seed];

    /// What the sampling fill `fill` reads over `seqs`, `None` for a role
    /// that is not sampling's.
    pub fn column(fill: Fill, seqs: &[Sampling]) -> Option<Values> {
        Some(match fill {
            Fill::Temperature => Values::Floats(seqs.iter().map(|s| s.temperature).collect()),
            Fill::TopK => Values::Ints(seqs.iter().map(|s| s.top_k as i64).collect()),
            Fill::TopP => Values::Floats(seqs.iter().map(|s| s.top_p).collect()),
            Fill::MinP => Values::Floats(seqs.iter().map(|s| s.min_p).collect()),
            Fill::Seed => Values::Ints(seqs.iter().map(|s| s.seed).collect()),
            _ => return None,
        })
    }
}

/// A page table: an `i32 [groups, width]` input indexing a paged state,
/// each sequence's row from its lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageTable {
    pub name: String,
    pub width: usize,
}

/// A line table: an `i32 [lines, cols]` or `[lines, cols, width]` input
/// indexing a per-sequence state, its columns the sequences of this rank
/// ([`Axis::Groups`]) or of every rank of the group ([`Axis::Ranks`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineTable {
    pub name: String,
    pub lines: usize,
    pub width: usize,
    pub axis: Axis,
}

/// Rows per sequence of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// Exactly this many, the layout the program's kernels expect.
    Const(u64),
    /// As many as the call feeds, the rows var set per call: one
    /// sequence's, or several back to back split by the `cu_seqlens` fill.
    Var,
}

/// A program a serving loop drives: the shape it accepts and what it hands back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Forward {
    pub name: String,
    /// Upper bound on sequences per call.
    pub groups: u64,
    pub rows: Rows,
    /// The `tokens` output it writes, as an index into [`Protocol::fills`];
    /// `None` for a call that only advances state.
    pub emits: Option<usize>,
    /// The `count` output it writes, likewise; without one the caller takes
    /// one token per sequence.
    pub count: Option<usize>,
    /// What its one token per sequence is drawn from, when that can be read back.
    pub logits: Option<Logits>,
}

/// The scores a forward draws its tokens from: a `[sequences, vocab]`
/// buffer the call writing the `tokens` output reads, row `r` sequence
/// `r`'s, still whole once the program is done (nothing after the draw
/// writes it). `vocab` is the rows of the table the tokens index; a
/// manifest that names no table has it found by shape: the one such float
/// input of the draw whose rows hold every token the domain's constant
/// `max` allows (no `max`, no guess).
/// Nothing proves a guess right, so a server checks it on every greedy
/// draw it scores (the drawn token must be its row's best).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Logits {
    pub buf: String,
    pub dtype: DType,
    pub vocab: u64,
}

impl Logits {
    pub fn row_bytes(&self) -> usize {
        (self.vocab * self.dtype.bytes()) as usize
    }
}

/// `p`'s logits when it draws one token per sequence from them: see [`Logits`].
fn logits_of(m: &Manifest, p: &Program, tokens: &str, width: u64) -> Option<Logits> {
    let buf = |n: &str| m.buffers.get(n);
    let domain = buf(tokens)?.domain.as_ref();
    let table = domain.and_then(|d| d.index_into.as_deref());
    let declared = match table {
        Some(t) => match buf(t)?.shape.first()? {
            Dim::Const(v) => Some(*v),
            Dim::Var(_) => return None,
        },
        None => None,
    };
    let past = match domain.and_then(|d| d.max.as_ref()) {
        Some(crate::types::Bound::Int(v)) => u64::try_from(*v).ok(),
        _ => None,
    };
    fn dirs<'a>(m: &'a Manifest, c: &'a Call) -> Vec<(&'a str, u64, Option<Dir>)> {
        let op = m.ops.get(&c.op);
        c.args
            .iter()
            .enumerate()
            .filter_map(|(j, a)| match a {
                Arg::Buf { buf, offset } => {
                    Some((buf.as_str(), *offset, op.and_then(|op| op.params.get(j)).and_then(|p| p.dir())))
                }
                _ => None,
            })
            .collect()
    }
    let writes =
        |c: &Call, b: &str| dirs(m, c).iter().any(|(n, _, d)| *n == b && matches!(d, Some(Dir::Out | Dir::InOut)));
    let at = p.calls.iter().rposition(|c| writes(c, tokens))?;
    let rows: Vec<(&str, DType, u64)> = dirs(m, &p.calls[at])
        .into_iter()
        .filter_map(|(n, offset, d)| {
            let b = buf(n)?;
            let scores = matches!(b.dtype, DType::Bf16 | DType::F16 | DType::F32);
            let whole = offset == 0 && d == Some(Dir::In) && b.shape.len() == 2;
            match b.shape.get(1) {
                Some(Dim::Const(v)) if scores && whole => Some((n, b.dtype, *v)),
                _ => None,
            }
        })
        .collect();
    let (name, dtype, vocab) = match declared {
        Some(v) => rows.into_iter().find(|r| r.2 == v)?,
        None => match rows.into_iter().filter(|r| past.is_some_and(|p| r.2 > p)).collect::<Vec<_>>()[..] {
            [r] => r,
            _ => return None,
        },
    };
    let untouched = p.calls[at + 1..].iter().all(|c| !writes(c, name));
    (width == 1 && untouched).then(|| Logits { buf: name.to_string(), dtype, vocab })
}

impl Forward {
    /// Whether the program accepts a call of `groups` sequences of `rows`.
    fn accepts(&self, groups: u64, rows: Rows) -> bool {
        self.rows == rows && groups <= self.groups
    }
}

/// Every reason a manifest does not fit the protocol, reported together.
#[derive(Debug)]
pub struct ProtocolErrors(pub Vec<String>);

impl std::fmt::Display for ProtocolErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("manifest does not fit the serving protocol:")?;
        for e in &self.0 {
            write!(f, "\n  - {e}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ProtocolErrors {}

impl std::ops::Deref for ProtocolErrors {
    type Target = [String];
    fn deref(&self) -> &[String] {
        &self.0
    }
}

/// The manifest's serving contract, checked once and read everywhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Protocol {
    /// The var a call's rows on this rank go in.
    pub rows: Bound,
    /// The var a call's sequences go in.
    pub groups: Bound,
    /// The var the rows of every rank of the group go in, for a manifest
    /// whose batch spans a rank group.
    pub ranks: Option<Bound>,
    /// The var the call's longest sequence length goes in, when some
    /// program is sized by its context.
    pub context: Option<Bound>,
    /// Every buffer with a fill, in name order.
    pub fills: Vec<Filled>,
    pub page_tables: Vec<PageTable>,
    pub line_tables: Vec<LineTable>,
    /// Every program with a batch, in name order.
    pub forwards: Vec<Forward>,
    /// Programs run once after load, in name order.
    pub once: Vec<String>,
    /// Programs the runtime runs inside weight loading, in name order: no
    /// caller runs them.
    pub derive: Vec<String>,
    /// Every other program, which a caller runs by name with no batch to
    /// shape it (a hosted manifest's `head`), in name order.
    pub others: Vec<String>,
    /// How a rank group splits the states among its members.
    pub shards: Shards,
}

/// The states' shard declarations, read once: a serving loop stages the
/// members by them and a push fills the members' shares by them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shards {
    /// The group the paged states deal their positions over, when they do.
    /// Set, it is the declaration that the group runs one replicated batch:
    /// every member takes the same rows in the same order, and only the
    /// fills that address a member's own positions differ.
    pub positions: Option<Positions>,
    /// Every per-sequence state split by heads, by name.
    pub heads: BTreeMap<String, Heads>,
}

/// Positions dealt round-robin over a group: position `p` on member
/// `p mod members`, at its local position `p / members`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Positions {
    pub group: String,
    pub members: u64,
}

/// A per-sequence state split by heads over a group's members: the whole
/// state of a sequence is `segments` (`(rows, width bytes)`) end to end,
/// and each member's slot its `1 / members` of every row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Heads {
    pub group: String,
    pub members: u64,
    pub segments: Vec<(u64, u64)>,
}

impl Shards {
    fn of(m: &Verified) -> Shards {
        let members = |g: &str| m.group_size(g).expect("verified: a shard names a declared group");
        Shards {
            positions: m.states.values().find_map(|s| match &s.shard {
                Some(Shard::Position { group }) => Some(Positions { group: group.clone(), members: members(group) }),
                _ => None,
            }),
            heads: m
                .states
                .iter()
                .filter_map(|(name, s)| match &s.shard {
                    Some(Shard::Heads { group, segments }) => Some((
                        name.clone(),
                        Heads { group: group.clone(), members: members(group), segments: segments.clone() },
                    )),
                    _ => None,
                })
                .collect(),
        }
    }
}

impl Protocol {
    /// Read the contract off a verified manifest, or say everything that
    /// is missing. Verification comes first: the protocol is built on
    /// buffers and programs that are already known to be consistent.
    pub fn check(m: &Verified) -> Result<Protocol, ProtocolErrors> {
        Protocol::check_with(m, true)
    }

    /// The contract of a manifest whose host samples: its forwards may hand
    /// back no token (a vLLM model's programs end at the hidden states). A
    /// measurement drives it; a serving loop needs [`Protocol::check`].
    pub fn check_unsampled(m: &Verified) -> Result<Protocol, ProtocolErrors> {
        Protocol::check_with(m, false)
    }

    fn check_with(m: &Verified, sampled: bool) -> Result<Protocol, ProtocolErrors> {
        let mut errs = Vec::new();
        let var_max = |v: &str| m.vars.get(v).map(|v| v.max);
        let one = |fill: Fill| -> Option<(&String, &Buffer)> {
            let mut it = m.buffers.iter().filter(|(_, b)| b.fill == Some(fill));
            let first = it.next();
            if it.next().is_some() {
                None
            } else {
                first
            }
        };

        // The axes are the vars declared to count them (verified: one each).
        let axis_var = |axis: VarAxis| -> Option<Bound> {
            m.vars.iter().find(|(_, v)| v.axis == Some(axis)).map(|(n, v)| Bound { var: n.clone(), max: v.max })
        };
        let (rows, groups, ranks) = (axis_var(VarAxis::Rows), axis_var(VarAxis::Groups), axis_var(VarAxis::Ranks));
        for (axis, found) in [(VarAxis::Rows, &rows), (VarAxis::Groups, &groups)] {
            if found.is_none() {
                errs.push(format!("no var has `axis: {axis}`: nothing counts a call's {axis}"));
            }
        }
        let (Some(rows), Some(groups)) = (rows, groups) else {
            return Err(ProtocolErrors(errs));
        };
        let classify = |v: &str| -> Option<Axis> {
            if v == rows.var {
                Some(Axis::Rows)
            } else if v == groups.var {
                Some(Axis::Groups)
            } else if ranks.as_ref().is_some_and(|t| t.var == v) {
                Some(Axis::Ranks)
            } else {
                None
            }
        };
        let axis_of = |name: &str, what: &str, v: &str, errs: &mut Vec<String>| -> Option<Axis> {
            let axis = classify(v);
            if axis.is_none() {
                errs.push(format!("{what} `{name}` is over var `{v}`, which counts no axis of a call"));
            }
            axis
        };

        // Fills.
        let mut fills: Vec<Filled> = Vec::new();
        for (name, b) in &m.buffers {
            let Some(fill) = b.fill else { continue };
            let what = format!("fill `{fill}`");
            let (axis, width) = match b.shape.as_slice() {
                [Dim::Var(v)] => (axis_of(name, &what, v, &mut errs), 1),
                [Dim::Const(c)] => (Some(Axis::Fixed(*c)), 1),
                [Dim::Var(v), Dim::Const(w)] => (axis_of(name, &what, v, &mut errs), *w),
                s => {
                    errs.push(format!(
                        "`{name}` (fill `{fill}`) is shaped {s:?}, expected [<axis>], [<n>] or [<axis>, w]"
                    ));
                    continue;
                }
            };
            let Some(axis) = axis else { continue };
            let ok = match fill {
                Fill::Token => width == 1 && matches!(axis, Axis::Rows | Axis::Ranks | Axis::Groups),
                Fill::Position | Fill::Valid | Fill::Slot => width == 1 && axis == Axis::Rows,
                Fill::SeqLen | Fill::Count => width == 1 && axis == Axis::Groups,
                Fill::Temperature | Fill::TopK | Fill::TopP | Fill::MinP | Fill::Seed => {
                    width == 1 && axis == Axis::Groups
                }
                Fill::CuSeqlens => matches!(axis, Axis::Fixed(n) if n > groups.max),
                Fill::Tokens => axis == Axis::Groups || (axis == Axis::Ranks && width == 1),
                Fill::Error => axis == Axis::Fixed(1) && b.dtype == DType::I32,
                Fill::Blocks => matches!(axis, Axis::Fixed(n) if n >= 2) && b.dtype == DType::I32,
            };
            if !ok {
                errs.push(format!(
                    "`{name}` (fill `{fill}`) is shaped {:?}: {}",
                    b.shape,
                    match fill {
                        Fill::Token => "expected [rows], [ranks] (one per row) or [groups] (each sequence's first)",
                        Fill::Position | Fill::Valid | Fill::Slot => "expected [rows]",
                        Fill::SeqLen
                        | Fill::Count
                        | Fill::Temperature
                        | Fill::TopK
                        | Fill::TopP
                        | Fill::MinP
                        | Fill::Seed => "expected [groups]",
                        Fill::CuSeqlens => "expected [n] with n >= groups + 1",
                        Fill::Tokens => "expected [groups], [groups, w] or [ranks]",
                        Fill::Error => "expected i32 [1]",
                        Fill::Blocks => "expected i32 [members + 1]",
                    }
                ));
                continue;
            }
            fills.push(Filled { name: name.clone(), fill, dtype: b.dtype, axis, width });
        }
        for (fill, axis) in [(Fill::Token, Axis::Rows), (Fill::Token, Axis::Ranks)] {
            let n = fills.iter().filter(|f| f.fill == fill && f.axis == axis).count();
            if n > 1 {
                errs.push(format!("fill `{fill}` over {axis:?} is on {n} buffers, expected one"));
            }
        }
        if fills.iter().filter(|f| f.fill == Fill::Token && f.axis == Axis::Groups).count() > 1 {
            errs.push("fill `token` over the sequences is on more than one buffer".into());
        }
        let single = [Fill::Position, Fill::Valid, Fill::CuSeqlens, Fill::Blocks, Fill::Count, Fill::Error];
        for fill in single.into_iter().chain(Sampling::FILLS) {
            if one(fill).is_none() && m.buffers.values().any(|b| b.fill == Some(fill)) {
                errs.push(format!("fill `{fill}` is on more than one buffer"));
            }
        }
        let sampling: Vec<Fill> = Sampling::FILLS.into_iter().filter(|&f| one(f).is_some()).collect();
        if !sampling.is_empty() && sampling.len() < Sampling::FILLS.len() {
            let missing: Vec<String> =
                Sampling::FILLS.iter().filter(|f| !sampling.contains(f)).map(|f| format!("`{f}`")).collect();
            errs.push(format!("the sampling fills come together, all or none; missing {}", missing.join(", ")));
        }
        if one(Fill::Blocks).is_some() && ranks.is_none() {
            errs.push("fill `blocks` without a var naming the rows of every rank".into());
        }

        // Tables: the inputs indexing a state that have no role of their own
        // (the `slot` fill indexes the paged state too, one slot per row).
        let mut page_tables = Vec::new();
        let mut line_tables = Vec::new();
        for (name, b) in &m.buffers {
            if b.kind != BufferKind::Input || b.fill.is_some() {
                continue;
            }
            let Some(st) = b.domain.as_ref().and_then(|d| d.index_into.as_deref()).and_then(|s| m.states.get(s)) else {
                continue;
            };
            if b.dtype != DType::I32 {
                errs.push(format!("table `{name}` is {}, the runtime hands out i32 page and line indices", b.dtype));
                continue;
            }
            if st.is_per_seq() {
                let (lines, cols, width) = match b.shape.as_slice() {
                    [Dim::Const(l), Dim::Var(c)] => (*l, c, 1),
                    [Dim::Const(l), Dim::Var(c), Dim::Const(w)] => (*l, c, *w),
                    s => {
                        errs.push(format!("line table `{name}` is shaped {s:?}, expected [lines, <groups|ranks>] or [lines, <groups|ranks>, w]"));
                        continue;
                    }
                };
                let Some(axis) = axis_of(name, "line table", cols, &mut errs) else { continue };
                if axis == Axis::Rows {
                    errs.push(format!("line table `{name}` has a column per row (`{cols}`); lines are per sequence"));
                    continue;
                }
                line_tables.push(LineTable { name: name.clone(), lines: lines as usize, width: width as usize, axis });
            } else {
                match b.shape.as_slice() {
                    [Dim::Var(g), Dim::Const(w)] if *g == groups.var => {
                        page_tables.push(PageTable { name: name.clone(), width: *w as usize });
                    }
                    s => errs.push(format!("page table `{name}` is shaped {s:?}, expected [<groups>, n]")),
                }
            }
        }

        // Forwards: the shape, and by dataflow what each hands back.
        let mut forwards: Vec<Forward> = Vec::new();
        let mut once = Vec::new();
        let derive = m.programs.iter().filter(|(_, p)| p.derive).map(|(n, _)| n.clone()).collect();
        let mut context_var: Option<Bound> = None;
        for (pname, p) in &m.programs {
            if p.once {
                once.push(pname.clone());
            }
            let Some(batch) = &p.batch else { continue };
            let ctx = format!("program `{pname}`");
            let rows_of = match &batch.rows {
                Dim::Const(r) => Rows::Const(*r),
                Dim::Var(v) => {
                    if *v != rows.var {
                        errs.push(format!(
                            "{ctx}: batch.rows is var `{v}`, but the rows of a call go in `{}`",
                            rows.var
                        ));
                    }
                    // A pipeline stage may have no local consumer of the
                    // row boundaries, so cutting drops that filled input.
                    if batch.groups != 1 && m.cut.is_none() && one(Fill::CuSeqlens).is_none() {
                        errs.push(format!(
                            "{ctx}: rows set per call over {} groups needs a `cu_seqlens` fill to split them",
                            batch.groups
                        ));
                    }
                    Rows::Var
                }
            };
            let written: BTreeSet<&str> = p
                .calls
                .iter()
                .flat_map(|c| {
                    let op = m.ops.get(&c.op);
                    c.args.iter().enumerate().filter_map(move |(j, a)| match a {
                        Arg::Buf { buf, .. }
                            if op.is_none_or(|op| {
                                matches!(op.params.get(j).and_then(|p| p.dir()), Some(Dir::Out | Dir::InOut) | None)
                            }) =>
                        {
                            Some(buf.as_str())
                        }
                        _ => None,
                    })
                })
                .collect();
            let writes = |fill: Fill| -> Vec<usize> {
                fills
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.fill == fill && written.contains(f.name.as_str()))
                    .map(|(i, _)| i)
                    .collect()
            };
            let emits = match writes(Fill::Tokens).as_slice() {
                [] => None,
                [i] => Some(*i),
                many => {
                    errs.push(format!(
                        "{ctx}: writes {} `tokens` outputs ({:?}); a call hands back one",
                        many.len(),
                        many.iter().map(|&i| &fills[i].name).collect::<Vec<_>>()
                    ));
                    None
                }
            };
            if let Some(i) = emits {
                let f = &fills[i];
                let ok = match rows_of {
                    Rows::Const(r) => f.width == 1 || f.width == r,
                    Rows::Var => f.width == 1,
                };
                if !ok {
                    errs.push(format!(
                        "{ctx}: hands back `{}` of {} per sequence, but a call has {} rows per sequence",
                        f.name,
                        f.width,
                        match rows_of {
                            Rows::Const(r) => r.to_string(),
                            Rows::Var => "a variable number of".into(),
                        }
                    ));
                }
            }
            let count = match writes(Fill::Count).as_slice() {
                [i] => Some(*i),
                _ => None,
            };
            if let Some(c) = count {
                match emits {
                    Some(i) if fills[i].width > 1 => {}
                    _ => errs.push(format!(
                        "{ctx}: writes `{}` (fill `count`) but no `tokens` output of several per sequence to count",
                        fills[c].name
                    )),
                }
            }
            if let Some(v) = &batch.context {
                if *v == rows.var || *v == groups.var {
                    errs.push(format!(
                        "{ctx}: batch.context is `{v}`, which sizes the call itself; the context needs its own var"
                    ));
                }
                // A verified manifest's batch.context names a declared var.
                let max = var_max(v).expect("verified: batch.context names a var");
                match &context_var {
                    Some(other) if other.var != *v => errs.push(format!(
                        "{ctx}: batch.context is `{v}`, but `{}` is the context in another program; one var bounds every context",
                        other.var
                    )),
                    Some(_) => {}
                    None => context_var = Some(Bound { var: v.clone(), max }),
                }
            }
            if let Some(same) = forwards.iter().find(|f| f.rows == rows_of) {
                errs.push(format!(
                    "{ctx} and `{}` take the same rows per sequence; a row shape names one program, and what differs with the batch is a launch's `when`",
                    same.name
                ));
            }
            let logits = emits.and_then(|i| logits_of(m, p, &fills[i].name, fills[i].width));
            forwards.push(Forward { name: pname.clone(), groups: batch.groups, rows: rows_of, emits, count, logits });
        }
        if forwards.is_empty() {
            errs.push("no program declares a `batch`: nothing for a serving loop to drive".into());
        } else if sampled && forwards.iter().all(|f| f.emits.is_none()) {
            errs.push("no program with a `batch` writes a `tokens` output: no call hands a token back".into());
        }

        let others = m
            .programs
            .iter()
            .filter(|(_, p)| p.batch.is_none() && !p.once && !p.derive)
            .map(|(n, _)| n.clone())
            .collect();
        if errs.is_empty() {
            Ok(Protocol {
                rows,
                groups,
                ranks,
                context: context_var,
                fills,
                page_tables,
                line_tables,
                forwards,
                once,
                derive,
                others,
                shards: Shards::of(m),
            })
        } else {
            Err(ProtocolErrors(errs))
        }
    }

    /// The program for a call of `groups` sequences of `rows`: the one its
    /// row shape names, when the call fits its bound.
    pub fn forward(&self, groups: u64, rows: Rows) -> Option<&Forward> {
        self.forwards.iter().find(|f| f.accepts(groups, rows))
    }

    /// The program that takes one sequence's rows as fed (a prefill chunk).
    pub fn chunk(&self) -> Option<&Forward> {
        self.forward(1, Rows::Var)
    }

    /// Every constant rows-per-sequence some program accepts, ascending.
    pub fn row_shapes(&self) -> Vec<u64> {
        let mut v: Vec<u64> =
            self.forwards.iter().filter_map(|f| if let Rows::Const(r) = f.rows { Some(r) } else { None }).collect();
        v.sort_unstable();
        v
    }

    /// Most sequences a call of `rows` per sequence takes.
    pub fn max_groups(&self, rows: Rows) -> u64 {
        self.forwards.iter().find(|f| f.rows == rows).map_or(0, |f| f.groups)
    }

    /// The var vars of a call: `b` sequences of `rows` rows in all on this
    /// rank, `ranks` rows over every rank of the group (the sum of its
    /// members' blocks; this rank's `rows` when it is alone), `context` the call's
    /// sequences' lengths once their rows are in, summed (only read into a
    /// context var).
    pub fn vars(&self, b: u64, rows: u64, ranks: u64, context: u64) -> BTreeMap<String, u64> {
        let mut vars = BTreeMap::from([(self.rows.var.clone(), rows), (self.groups.var.clone(), b)]);
        if let Some(t) = &self.ranks {
            vars.insert(t.var.clone(), ranks);
        }
        if let Some(c) = &self.context {
            vars.insert(c.var.clone(), context);
        }
        vars
    }

    /// The buffer carrying `fill` over `axis`, if any.
    pub fn filled(&self, fill: Fill, axis: Axis) -> Option<&Filled> {
        self.fills.iter().find(|f| f.fill == fill && f.axis == axis)
    }

    /// The one buffer carrying `fill`, whatever its axis (roles that sit on
    /// at most one buffer).
    pub fn any(&self, fill: Fill) -> Option<&Filled> {
        self.fills.iter().find(|f| f.fill == fill)
    }

    /// The tokens fed, one per row (over this rank's rows or the group's),
    /// when the manifest takes any: a pipeline stage past the first does not.
    pub fn token_rows(&self) -> Option<&Filled> {
        self.filled(Fill::Token, Axis::Rows).or_else(|| self.filled(Fill::Token, Axis::Ranks))
    }

    /// Whether the manifest samples: it reads a [`Sampling`] per sequence.
    /// Without, every step takes the most likely token.
    pub fn samples(&self) -> bool {
        self.any(Fill::Temperature).is_some()
    }
}
