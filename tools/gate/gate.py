"""The HTTP accuracy gate's pieces: a client for an OpenAI completions
endpoint, the recording a trusted endpoint leaves, the request plan that
drives a server through the states bugs live in, and the judge holding
every answer against the recording. `record.py` and `check.py` are the
commands over them (README.md)."""

from __future__ import annotations

import gzip
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

TOP = 20
VERSION = 1
REQUEST_TOKENS = 8
REQUEST_FLOOR = 0.01


# ---------------------------------------------------------------- the endpoint

@dataclass
class Answer:
    ids: list[int] | None
    lps: list[float] = field(default_factory=list)
    top: list[dict[int, float]] = field(default_factory=list)
    error: str | None = None


def token_id(t: str) -> int | str:
    return int(t[9:]) if t.startswith("token_id:") else t


def parse(choice: dict) -> Answer:
    """Token ids and, when served, their logprobs and each position's best
    (keyed by id: `return_tokens_as_token_ids`; by text where an endpoint
    ignores it)."""
    lp = choice.get("logprobs") or {}
    top = [{token_id(t): v for t, v in (row or {}).items()} for row in lp.get("top_logprobs") or []]
    return Answer(choice["token_ids"], lp.get("token_logprobs") or [], top)


@dataclass
class Client:
    """A completions endpoint. `scored` turns off for good once the
    endpoint refuses logprobs: its answers are then judged by token alone."""
    url: str
    model: str | None = None
    scored: bool = True

    def __post_init__(self):
        self.url = self.url.rstrip("/")
        if self.model is None:
            with urllib.request.urlopen(self.url + "/v1/models", timeout=30) as r:
                self.model = json.load(r)["data"][0]["id"]

    def post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def complete(self, prompt: list[int], max_tokens: int, timeout: float | None = None) -> Answer:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "return_token_ids": True}
        scores = {"logprobs": TOP, "return_tokens_as_token_ids": True}
        wait = timeout or 60 + len(prompt) / 1000 + max_tokens / 10
        try:
            return parse(self.post("/v1/completions", {**body, **scores} if self.scored else body, wait)["choices"][0])
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            if self.scored and e.code == 400 and "logprobs" in msg:
                self.scored = False
                return self.complete(prompt, max_tokens, timeout)
            return Answer(None, error=f"HTTP {e.code}: {msg[:200]}")
        except Exception as e:  # a dead or hung server is a finding
            return Answer(None, error=repr(e)[:200])

    def tokenize(self, text: str) -> list[int]:
        return self.post("/tokenize", {"model": self.model, "prompt": text}, 600)["tokens"]


# ---------------------------------------------------------------- the recording

@dataclass
class Entry:
    """A prompt and the trusted answer: greedy tokens, each one's logprob,
    each position's best `TOP` by id. The prompt is segments: a corpus
    slice `{"at", "n"}` or literal `{"ids"}`. Calibration measures, over
    the trusted endpoint's own replays, `slack` by position: how far they
    brought the recorded token toward losing its lead; and `wander` by
    ask (`j`): the largest mean drift an answer to it had."""
    key: str
    cls: str
    prompt: list[dict]
    max_tokens: int
    ids: list[int] = field(default_factory=list)
    lps: list[float] = field(default_factory=list)
    top: list[dict] = field(default_factory=list)
    slack: dict[int, float] = field(default_factory=dict)
    wander: dict[int, float] = field(default_factory=dict)


@dataclass
class Ask:
    """A request cut from an entry: its prompt with the first `j` answer
    tokens appended, answered by the rest. Every `j` is a prompt of its own
    length whose answer the recording holds."""
    entry: Entry
    j: int = 0

    @property
    def key(self) -> str:
        return self.entry.key + (f"+{self.j}" if self.j else "")

    def want(self) -> tuple[list[int], list[float], list[dict]]:
        e, j = self.entry, self.j
        return e.ids[j:], e.lps[j:], e.top[j:]


@dataclass
class Recording:
    header: dict
    corpus: list[int]
    entries: dict[str, Entry]

    def prompt(self, a: Ask) -> list[int]:
        seg = lambda s: s["ids"] if "ids" in s else self.corpus[s["at"]:s["at"] + s["n"]]
        return [t for s in a.entry.prompt for t in seg(s)] + a.entry.ids[:a.j]

    def of(self, cls: str) -> list[Entry]:
        return [e for e in self.entries.values() if e.cls == cls]

    def length(self, n: int) -> Ask | None:
        """A prompt of exactly `n` tokens the recording answers, at least 8
        tokens of it: an entry of that length, else the one whose answer
        reaches it soonest."""
        base = lambda e: sum(s.get("n", len(s.get("ids", []))) for s in e.prompt)
        fits = [Ask(e, n - base(e)) for e in self.of("short") + self.of("len") if 0 <= n - base(e) <= max(len(e.ids) - 8, 0)]
        return min(fits, key=lambda a: a.j, default=None)


def save(path: Path, r: Recording) -> None:
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({**r.header, "version": VERSION, "corpus": r.corpus}) + "\n")
        for e in r.entries.values():
            f.write(json.dumps({**e.__dict__, "top": [{str(k): v for k, v in t.items()} for t in e.top]}) + "\n")


def load(path: Path) -> Recording:
    with gzip.open(path, "rt") as f:
        head = json.loads(f.readline())
        corpus = head.pop("corpus")
        entries = {}
        for line in f:
            d = json.loads(line)
            d["top"] = [{token_id("token_id:" + k if k.lstrip("-").isdigit() else k): v for k, v in t.items()} for t in d["top"]]
            d["slack"] = {int(k): v for k, v in d.get("slack", {}).items()}
            d["wander"] = {int(k): v for k, v in d.get("wander", {}).items()}
            entries[d["key"]] = Entry(**d)
    if head.get("version") != VERSION:
        raise SystemExit(f"{path}: recording version {head.get('version')}, this gate reads {VERSION}")
    return Recording(head, corpus, entries)


def starts(chunk: int, longest: int, extra: list[int]) -> list[int]:
    """Where the recording's length entries start: every 16 tokens from 301
    through a chunk and a page past it (each answers 24 tokens, at least 8
    of them for any length up to 16 past its start: together, every
    length), then just before every 1024, every power of two (and its 3/2)
    up to `longest`, and at every `extra`: a length asked for is answered
    by an entry of its own, prefilled cold as the recording was."""
    dense = range(301, chunk + 81, 16)
    marks = {b << k for b in (2, 3) for k in range(30)} | set(range(1024, longest + 1, 1024))
    return sorted(set(dense) | {m - 1 for m in marks if chunk + 81 <= m <= longest} | {n for n in extra if 300 < n <= longest})


def plan(corpus_len: int, seed: int, chunk: int, longest: int, slots: int, extra: list[int]) -> list[Entry]:
    """Every prompt a recording answers, at fixed places in the corpus."""
    rng = random.Random(seed)
    at = lambda n: [{"at": rng.randrange(0, corpus_len - n - 1), "n": n}]
    short = [Entry(f"short/{n}", "short", at(n), 16) for n in range(1, 301)]
    pool = [Entry(f"pool/{i}", "pool", at(rng.randint(24, 200)), 64) for i in range(64)]
    churn = [Entry(f"churn/{i}", "churn", at(rng.randint(16, 64)), 2) for i in range(2 * slots + 64)]
    lengths = [Entry(f"len/{n}", "len", at(n), 24 if n <= 65536 else 8) for n in starts(chunk, longest, extra)]
    return short + pool + churn + lengths


def turn2(e: Entry, rng: random.Random, corpus_len: int) -> Entry:
    """A second turn on a pool prompt: it, its first 16 answer tokens, a follow-up."""
    n = rng.randint(8, 40)
    follow = {"at": rng.randrange(0, corpus_len - n - 1), "n": n}
    return Entry(e.key.replace("pool/", "turn2/"), "turn2", [*e.prompt, {"ids": e.ids[:16]}, follow], 16)


# ---------------------------------------------------------------- the judge

@dataclass
class Verdict:
    """`source`: an `answer` (`ids` as served, none on an error), the
    `drift` over the phases so far, or a length the recording lacks
    (`missing`); `step`: the plan step it came from, `slot` its place in
    that step's asks (those sent beside follow); `diverge`: where the
    answer first left the recording and the token it took there (none past
    its end)."""
    t: float
    phase: str
    key: str
    verdict: str  # same | near_tie | FAIL
    detail: str = ""
    alone: bool = False
    scored: bool = False
    drift: list[float] = field(default_factory=list)
    gap: float | None = None
    source: str = "answer"
    step: int | None = None
    n: int | None = None
    ids: list[int] | None = None
    diverge: list | None = None
    slot: int | None = None


def judge(want: tuple, got: Answer, n: int, tie: float | Callable[[int], float]) -> tuple[str, str, list[float], float | None]:
    """`got` against the first `n` recorded tokens: the verdict, why, each
    agreeing position's drift (how far the chosen token's logprob moved;
    none when the endpoint does not score), and at a different token how
    far the served one scores below the recorded one in the recording.
    Within `tie` nats (at that position) it is a near-tie; past it, or not
    among the recording's best, wrong."""
    bound = tie if callable(tie) else (lambda k: tie)
    ids, lps, top = want
    if got.ids is None:
        return "FAIL", f"no answer: {got.error}", [], None
    want_ids = ids[:n]
    k = next((i for i, (a, b) in enumerate(zip(got.ids, want_ids)) if a != b), None)
    m = min(len(got.ids), len(want_ids)) if k is None else k
    drift = [abs(a - b) for a, b in zip(got.lps[:m], lps[:m])]
    if k is None:
        if len(got.ids) != len(want_ids):
            return "FAIL", f"length {len(got.ids)} vs {len(want_ids)}", drift, None
        return "same", "", drift, None
    a, b, row = got.ids[k], want_ids[k], top[k]
    if a not in row:
        return "FAIL", f"token {k}: {a} vs {b}, not among the recording's best {len(row)}", drift, None
    gap = lps[k] - row[a]
    return ("near_tie" if gap <= bound(k) else "FAIL"), f"token {k}: {a} vs {b}, {gap:.4f} nats below (tie {bound(k):.4f})", drift, gap


def divergence(want: list[int], ids: list[int] | None) -> list | None:
    if ids is None:
        return None
    k = next((i for i, (x, y) in enumerate(zip(ids, want)) if x != y), None)
    if k is not None:
        return [k, ids[k]]
    return None if len(ids) == len(want) else [min(len(ids), len(want)), None]


def lead(lp: float, row: dict, tok) -> float:
    return lp - max((v for t, v in row.items() if t != tok), default=-math.inf)


def moves(a: Ask, got: Answer, n: int) -> dict[int, float]:
    """By position in the entry's answer: how much of the recorded token's
    lead over the runner-up `got` took away, through the first position it
    picked another token at (a replay of the trusted endpoint: its slack)."""
    ids, lps, top = a.want()
    out = {}
    for i, (x, y) in enumerate(zip(got.ids or [], ids[:n])):
        if i >= len(got.top):
            break
        if x == y:
            out[a.j + i] = lead(lps[i], top[i], y) - lead(got.lps[i], got.top[i], y)
        elif y in got.top[i]:
            out[a.j + i] = lead(lps[i], top[i], y) - (got.top[i][y] - got.top[i][x])
        if x != y:
            break
    return out


@dataclass
class Judge:
    t0: float
    tie: float
    exact: bool = False
    fail_fast: bool = False
    budget: float = 1.0
    wander: float | None = None
    verdicts: list[Verdict] = field(default_factory=list)
    slack: dict[tuple[str, int], float] = field(default_factory=dict)
    wanders: dict[tuple[str, int], float] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    failed: threading.Event = field(default_factory=threading.Event)
    hung: threading.Event = field(default_factory=threading.Event)

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 2)

    def record(self, phase: str, key: str, verdict: str, detail: str = "", **kw) -> None:
        v = Verdict(self.now(), phase, key, verdict, detail, **kw)
        with self.lock:
            self.verdicts.append(v)
        if verdict == "FAIL":
            print(f"  FAIL t={v.t}s {phase} {key}: {detail}", flush=True)
            self.failed.set()

    def fail(self, v: Verdict, detail: str) -> None:
        """`v`, judged again: a FAIL now."""
        with self.lock:
            self.verdicts[self.verdicts.index(v)] = replace(v, t=self.now(), verdict="FAIL", detail=detail)
        print(f"  FAIL t={self.now()}s {v.phase} {v.key}: {detail}", flush=True)
        self.failed.set()

    def compare(self, phase: str, a: Ask, got: Answer, n: int, alone: bool, step: int | None = None, slot: int | None = None) -> None:
        """`alone`: served by itself, cold, as the recording was; an ask that
        continues a recorded answer is prefilled where the recording decoded,
        and is judged as one under load. A position the trusted endpoint's
        replays moved toward a flip allows a flip by that much more, scaled
        as the drift budget scales load's drift. Under load, an answer's
        mean drift may reach half again `1 + budget` times the most its
        replays wandered (`wander`: the recording's worst for an ask it
        never replayed), so a state that is wrong for one request is not
        averaged away among thousands."""
        alone = alone and a.j == 0
        if got.ids is None and "timed out" in (got.error or ""):
            self.hung.set()
        slack = a.entry.slack
        verdict, detail, drift, gap = judge(a.want(), got, n, lambda k: self.tie + (1 + self.budget) * slack.get(a.j + k, 0.0))
        mean = sum(drift) / len(drift) if len(drift) >= REQUEST_TOKENS else None
        if mean is not None and not alone and self.wander is not None and verdict != "FAIL":
            seen = max(a.entry.wander.get(a.j, self.wander), REQUEST_FLOOR)
            limit = 1.5 * (1 + self.budget) * seen
            if mean > limit:
                verdict, detail = "FAIL", f"{detail + '; ' if detail else ''}mean drift {mean:.4f} over {len(drift)} tokens, limit {limit:.4f} (replays at most {seen:.4f})"
        with self.lock:
            for p, m in moves(a, got, n).items():
                self.slack[a.entry.key, p] = max(self.slack.get((a.entry.key, p), 0.0), m)
            if mean is not None:
                self.wanders[a.entry.key, a.j] = max(self.wanders.get((a.entry.key, a.j), 0.0), mean)
        if self.exact and alone and verdict != "FAIL" and (verdict == "near_tie" or any(drift)):
            verdict, detail = "FAIL", f"{detail or 'same tokens'}; served alone, not exact (max drift {max(drift, default=0):.2e})"
        self.record(phase, a.key, verdict, detail, alone=alone, scored=bool(got.lps), drift=drift, gap=gap, step=step, n=n, ids=got.ids,
                    diverge=divergence(a.want()[0][:n], got.ids), slot=slot)


# ---------------------------------------------------------------- drift

@dataclass
class Moments:
    n: int = 0
    s: float = 0.0
    ss: float = 0.0

    def add(self, xs) -> "Moments":
        xs = list(xs)
        return Moments(self.n + len(xs), self.s + sum(xs), self.ss + sum(x * x for x in xs))

    @property
    def mean(self) -> float:
        return self.s / self.n if self.n else 0.0

    @property
    def se(self) -> float:
        if self.n < 2:
            return math.inf
        var = max(self.ss / self.n - self.mean ** 2, 0.0) * self.n / (self.n - 1)
        return math.sqrt(var / self.n)


def cls(v: Verdict) -> str:
    return f"{v.phase}/{'alone' if v.alone else 'load'}"


def moments(verdicts: list[Verdict]) -> dict[str, Moments]:
    """Drift by phase and by whether the answer was served alone."""
    out: dict[str, Moments] = {}
    for v in verdicts:
        out[cls(v)] = out.get(cls(v), Moments()).add(v.drift)
    return out


def total(by: dict[str, Moments], keep=lambda k: True) -> Moments:
    m = Moments()
    for k, x in by.items():
        if keep(k):
            m = Moments(m.n + x.n, m.s + x.s, m.ss + x.ss)
    return m


def versus(got: Moments, limit: float, noise: Moments, scale: float, sigmas: float) -> tuple[bool, str]:
    """`got`'s mean drift past `limit` by more than `sigmas` standard errors
    (its own and `noise`'s, scaled as the limit is) is a FAIL."""
    if got.n == 0:
        return True, f"no positions against {noise.n}"
    if noise.n == 0:
        return False, f"{got.n} positions and no calibrated noise to hold them to: calibrate on this tier (check.py --calibrate --tier ...)"
    se = math.hypot(got.se, scale * noise.se)
    z = (got.mean - limit) / se if se > 0 else (math.inf if got.mean > limit else 0.0)
    return z <= sigmas, f"{got.mean:.3e} over {got.n} positions, limit {limit:.3e} ({z:+.1f} SE)"


def drift_verdict(got: dict[str, Moments], noise: dict[str, Moments], phases, budget: float = 1.0, sigmas: float = 3.0) -> tuple[bool, str]:
    """A numeric change may move answers by `budget` times what load moves
    the trusted endpoint's (the recording's replay, `d`). Served alone,
    where the recording's numerics reproduce exactly, the mean drift may
    reach `budget * d`; under load, where load's own drift comes on top,
    `(1 + budget) * d` over the same phases."""
    phases = set(phases)
    load = lambda k: k.endswith("/load")
    here = lambda k: k.split("/")[0] in phases
    d_all, d_here = total(noise, load), total(noise, lambda k: load(k) and here(k))
    ok1, why1 = versus(total(got, lambda k: load(k) and here(k)), (1 + budget) * d_here.mean, d_here, 1 + budget, sigmas)
    ok2, why2 = versus(total(got, lambda k: not load(k) and here(k)), budget * d_all.mean, d_all, budget, sigmas)
    return ok1 and ok2, f"mean drift under load {why1}; served alone {why2}"


# ---------------------------------------------------------------- the phases

@dataclass
class Shape:
    """What the server is cut to (its flags and manifest) and the integers
    its manifest is built from. Batch sizes are tried at every power of two
    and its 3/2 up to `max_seqs`, where graph buckets usually sit."""
    max_seqs: int = 128
    chunk: int = 8192
    slots: int = 258
    dictionary: frozenset = frozenset()

    @property
    def buckets(self) -> set[int]:
        return {n for b in (2, 3) for k in range(20) if (n := b << k >> 1) <= self.max_seqs} | {self.max_seqs}


PHASES = ("solo", "ladder", "churn", "prefix", "lengths", "alone", "long", "long_mixed", "longest")
TIERS = {"fast": PHASES[:6], "full": PHASES}


@dataclass(frozen=True)
class Step:
    """One request batch of a plan: `asks` (entry key, `j`) sent at once,
    each judged on its first `n` tokens; `alone`: a single ask served by
    itself, cold; `beside`: a batch sent while this one runs; `missing`: a
    length the recording lacks (a FAIL)."""
    phase: str
    asks: tuple[tuple[str, int], ...] = ()
    n: int | None = None
    alone: bool = False
    beside: "Step | None" = None
    missing: str | None = None

    def json(self) -> dict:
        d = {"phase": self.phase, "asks": [list(a) for a in self.asks], "n": self.n, "alone": self.alone}
        return {**d, **({"beside": self.beside.json()} if self.beside else {}), **({"missing": self.missing} if self.missing else {})}

    @staticmethod
    def of(d: dict) -> "Step":
        return Step(d["phase"], tuple((k, j) for k, j in d.get("asks", [])), d.get("n"), d.get("alone", False),
                    Step.of(d["beside"]) if d.get("beside") else None, d.get("missing"))


@dataclass(frozen=True)
class Plan:
    """Every request a check sends, in order, grouped by phase: a check of
    a plan sends the same requests whatever manifest is served."""
    tier: str
    seed: int
    steps: tuple[Step, ...]
    skipped: tuple[Step, ...] = ()

    def json(self) -> dict:
        return {"version": VERSION, "tier": self.tier, "seed": self.seed, "sha256": self.sha256,
                "steps": [s.json() for s in self.steps], "skipped": [s.json() for s in self.skipped]}

    @property
    def sha256(self) -> str:
        return digest([s.json() for s in self.steps])

    @staticmethod
    def of(d: dict) -> "Plan":
        return Plan(d["tier"], d["seed"], tuple(map(Step.of, d["steps"])), tuple(map(Step.of, d.get("skipped", []))))

    def retain(self, steps, rec: Recording) -> "Plan":
        """`steps` added to their own phases, each once: a request that
        failed once is sent again whatever later manifests name. A step of a
        phase this tier does not run is `skipped`, reported, not sent."""
        known = lambda st: st if all(k in rec.entries for k, _ in st.asks) else Step(st.phase, missing=next(k for k, _ in st.asks if k not in rec.entries))
        fresh = [known(st) for st in dict.fromkeys(steps) if st not in self.steps]
        run = [st for st in fresh if st.phase in TIERS[self.tier]]
        order = sorted([*self.steps, *run], key=lambda st: PHASES.index(st.phase))
        return replace(self, steps=tuple(order), skipped=tuple(dict.fromkeys([*self.skipped, *(st for st in fresh if st not in run)])))


def digest(x) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def edges(values, lo: int, hi: int) -> list[int]:
    return sorted({v + d for v in values for d in (-1, 0, 1) if lo <= v + d <= hi})


def build(rec: Recording, s: Shape, tier: str, seed: int, whole_pool: bool = False) -> Plan:
    """The plan for `s`: the states bugs live in, and the integers its manifests name (README.md)."""
    rng = random.Random(seed)

    def length(phase: str, n: int, alone: bool = True) -> Step:
        a = rec.length(n)
        return Step(phase, missing=f"len/{n}") if a is None else Step(phase, ((a.entry.key, a.j),), alone=alone)

    pools = rec.of("pool")
    pool = [(e.key, 0) for e in rng.sample(pools, len(pools) if whole_pool else 24)]
    batch = lambda n: tuple(pool[i % len(pool)] for i in range(n))
    longest = max(int(e.key.split("/")[1]) for e in rec.of("len"))
    churn = [(e.key, 0) for e in rng.sample(rec.of("churn"), min(2 * s.slots, len(rec.of("churn"))))]
    sizes = set(s.buckets) | ({v for v in s.dictionary if v <= s.max_seqs} if tier == "full" else set())
    turn = lambda k: k.replace("pool/", "turn2/")
    alone = rng.sample(pools, min(48, len(pools)))
    fast = [
        *(length("solo", n) for n in sorted(set(edges(s.dictionary, 1, 300)) | {1, 2})),
        *(Step("solo", (a,), 16, True) for a in pool[:6]),
        *(Step("ladder", batch(n), 16) for n in sorted({n for v in sizes for n in (v, v + 1) if 2 <= n <= s.max_seqs})),
        *(Step("churn", tuple(churn[i:i + s.max_seqs]), 2) for i in range(0, len(churn), s.max_seqs)),
        Step("churn", tuple(pool), 16),
        *(length("churn", n) for n in (1, 2, 3)),
        *(st for a in pool[:6] for st in [Step("prefix", (a,), 16)] + ([Step("prefix", ((turn(a[0]), 0),))] if turn(a[0]) in rec.entries else [])),
        *(length("lengths", n) for n in edges(s.dictionary | {s.chunk}, 301, s.chunk + 1)),
        *(Step("alone", ((e.key, 0),), None, True) for e in alone),
    ]
    if tier == "fast":
        return Plan(tier, seed, tuple(fast))
    far = edges(s.dictionary, s.chunk + 2, min(longest, 65536))
    full = [
        *(length("long", n) for n in sorted({s.chunk + 1, 2 * s.chunk + 1, 32769} | set(rng.sample(far, min(4, len(far)))))),
        replace(length("long_mixed", 2 * s.chunk + 1, alone=False), beside=Step("long_mixed", batch(16), 64)),
        length("longest", longest),
    ]
    return Plan(tier, seed, tuple(fast + full))


@dataclass
class Gate:
    client: Client
    rec: Recording
    judge: Judge
    after_phase: Callable[[str], None] | None = None

    def run(self, i: int, st: Step, offset: int = 0) -> None:
        """Step `i` of the plan: sent at once (with whatever runs beside it), each answer judged."""
        j = self.judge
        if j.hung.is_set() or (j.fail_fast and j.failed.is_set()):
            return
        if st.missing:
            j.record(st.phase, st.missing, "FAIL", f"the recording answers no prompt of {st.missing}: record it (record.py --extend --lengths N)",
                     source="missing", step=i)
            return
        side = threading.Thread(target=self.run, args=(i, st.beside, offset + len(st.asks))) if st.beside else None
        if side:
            side.start()
        asks = [Ask(self.rec.entries[k], jj) for k, jj in st.asks]
        prompts = [self.rec.prompt(a) for a in asks]
        take = [min(st.n or len(a.want()[0]), len(a.want()[0])) for a in asks]
        wait = 60 + len(prompts) + sum(map(len, prompts)) / 1000
        with ThreadPoolExecutor(len(asks)) as ex:
            gots = list(ex.map(lambda x: self.client.complete(prompts[x], take[x], wait), range(len(asks))))
        for x, (a, got, t) in enumerate(zip(asks, gots, take)):
            j.compare(st.phase, a, got, t, st.alone and len(asks) == 1, step=i, slot=offset + x)
        if side:
            side.join()

    def execute(self, plan: Plan, log) -> dict:
        """Every step in order; at the end of each phase, its mark and `after_phase`."""
        marks = {}
        for i, st in enumerate(plan.steps):
            self.run(i, st)
            if i + 1 == len(plan.steps) or plan.steps[i + 1].phase != st.phase:
                marks[st.phase] = self.judge.now()
                log(f"[{marks[st.phase]:7.1f}s] {st.phase} done")
                if self.after_phase:
                    self.after_phase(st.phase)
        if "alone" in marks:
            marks["fast_end"] = marks["alone"]
        return marks
