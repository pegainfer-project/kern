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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

TOP = 20
VERSION = 2
REQUEST_TOKENS = 8
REQUEST_FLOOR = 0.01


# ---------------------------------------------------------------- the endpoint

@dataclass
class Answer:
    ids: list[int] | None
    lps: list[float] = field(default_factory=list)
    top: list[dict[int, float]] = field(default_factory=list)
    error: str | None = None
    scored: bool | None = None  # the endpoint sent logprobs; by default, whether there are any

    def __post_init__(self):
        self.scored = bool(self.lps) if self.scored is None else self.scored


def token_id(t: str) -> int | str:
    return int(t[9:]) if t.startswith("token_id:") else t


def parse(choice: dict) -> Answer:
    """Token ids and, when served, their logprobs and each position's best
    (keyed by id: `return_tokens_as_token_ids`; by text where an endpoint
    ignores it)."""
    lp = choice.get("logprobs") or {}
    top = [{token_id(t): v for t, v in (row or {}).items()} for row in lp.get("top_logprobs") or []]
    return Answer(choice["token_ids"], lp.get("token_logprobs") or [], top, scored=choice.get("logprobs") is not None)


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
        scored = self.scored
        try:
            return parse(self.post("/v1/completions", {**body, **scores} if scored else body, wait)["choices"][0])
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            if scored and e.code == 400 and "logprobs" in msg:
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
    flips: float = 0.0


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
        raise SystemExit(f"{path}: recording version {head.get('version')}, this gate reads {VERSION}: rerecord it (record.py), then calibrate")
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
    t: float
    phase: str
    key: str
    verdict: str  # same | near_tie | FAIL
    detail: str = ""
    alone: bool = False
    scored: bool = False
    drift: list[float] = field(default_factory=list)
    gap: float | None = None
    batch: int = 1
    own: list[float | None] | None = None
    at: int | None = None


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


def parting(want_ids: list[int], got: Answer, n: int) -> int | None:
    """The first position `got` picks another token than the recording."""
    return next((i for i, (x, y) in enumerate(zip(got.ids or [], want_ids[:n])) if x != y), None)


def own(want_ids: list[int], got: Answer, n: int) -> list[float | None] | None:
    """At the first position `got` picks another token: its own logprobs of
    the recorded token and of the one it picked (None where not in its top)."""
    k = parting(want_ids, got, n)
    return None if k is None or k >= len(got.top) else [got.top[k].get(want_ids[k]), got.top[k].get(got.ids[k])]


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

    def record(self, phase: str, key: str, verdict: str, detail: str = "", **kw) -> None:
        v = Verdict(round(time.monotonic() - self.t0, 2), phase, key, verdict, detail, **kw)
        with self.lock:
            self.verdicts.append(v)
        if verdict == "FAIL":
            print(f"  FAIL t={v.t}s {phase} {key}: {detail}", flush=True)
            self.failed.set()

    def compare(self, phase: str, a: Ask, got: Answer, n: int, alone: bool, batch: int = 1) -> None:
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
        verdict, detail, drift, gap = judge(a.want(), got, n, lambda k: max(self.tie, 1.5 * a.entry.flips) + (1 + self.budget) * slack.get(a.j + k, 0.0))
        mean = sum(drift) / len(drift) if len(drift) >= REQUEST_TOKENS else None
        if mean is not None and not alone and self.wander is not None and verdict != "FAIL":
            seen = max(a.entry.wander.get(a.j, self.wander), REQUEST_FLOOR)
            limit = 1.5 * (1 + self.budget) * seen
            if mean > limit:
                verdict, detail = "FAIL", f"{detail + '; ' if detail else ''}mean drift {mean:.4f} over {len(drift)} tokens, limit {limit:.4f} (replays at most {seen:.4f})"
        with self.lock:
            for p, m in moves(a, got, n).items():
                self.slack[a.entry.key, p] = max(self.slack.get((a.entry.key, p), 0.0), m)
            if mean is not None and not alone:
                self.wanders[a.entry.key, a.j] = max(self.wanders.get((a.entry.key, a.j), 0.0), mean)
        if self.exact and alone and verdict != "FAIL" and (verdict == "near_tie" or any(drift)):
            verdict, detail = "FAIL", f"{detail or 'same tokens'}; served alone, not exact (max drift {max(drift, default=0):.2e})"
        self.record(phase, a.key, verdict, detail, alone=alone, scored=got.scored, drift=drift, gap=gap, batch=batch, own=own(a.want()[0], got, n),
                    at=None if (k := parting(a.want()[0], got, n)) is None else a.j + k)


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


@dataclass
class Gate:
    client: Client
    rec: Recording
    judge: Judge
    rng: random.Random
    shape: Shape
    after_phase: object = None
    whole_pool: bool = False

    def send(self, phase: str, asks: list[Ask], n: int | None = None, alone: bool = False) -> None:
        """`asks` all at once, each answer judged on its first `n` tokens."""
        if self.judge.hung.is_set() or (self.judge.fail_fast and self.judge.failed.is_set()):
            return
        prompts = [self.rec.prompt(a) for a in asks]
        take = [min(n or len(a.want()[0]), len(a.want()[0])) for a in asks]
        wait = 60 + len(prompts) + sum(map(len, prompts)) / 1000
        with ThreadPoolExecutor(len(asks)) as ex:
            gots = list(ex.map(lambda i: self.client.complete(prompts[i], take[i], wait), range(len(asks))))
        for a, g, t in zip(asks, gots, take):
            self.judge.compare(phase, a, g, t, alone and len(asks) == 1, len(asks))

    def solo(self, phase: str, a: Ask, n: int | None = None, cold: bool = True) -> None:
        self.send(phase, [a], n, alone=cold)

    def lengths(self, phase: str, ns, cold: bool = True) -> None:
        """Each length's prompt by itself; `cold`: and nothing else running."""
        for n in ns:
            a = self.rec.length(n)
            if a is None:
                self.judge.record(phase, f"len/{n}", "FAIL", f"the recording answers no prompt of {n} tokens: record it (record.py --extend --lengths {n})")
            else:
                self.solo(phase, a, cold=cold)


def edges(values, lo: int, hi: int) -> list[int]:
    return sorted({v + d for v in values for d in (-1, 0, 1) if lo <= v + d <= hi})


def run_phases(g: Gate, tier: str, log) -> dict:
    s, rec, rng = g.shape, g.rec, g.rng
    marks = {}

    def mark(name):
        marks[name] = round(time.monotonic() - g.judge.t0, 2)
        log(f"[{marks[name]:7.1f}s] {name} done")
        if g.after_phase:
            g.after_phase(name)

    pools = rec.of("pool")
    pool = [Ask(e) for e in rng.sample(pools, len(pools) if g.whole_pool else 24)]
    longest = max(int(e.key.split("/")[1]) for e in rec.of("len"))

    # 1. short prompts served alone, at the dictionary's small values
    near = edges(s.dictionary, 1, 300)
    g.lengths("solo", sorted(set(near) | {1, 2}))
    for a in pool[:6]:
        g.solo("solo", a, 16)
    mark("solo")

    # 2. the batch ladder: every bucket edge and the row after it
    sizes = set(s.buckets) | ({v for v in s.dictionary if v <= s.max_seqs} if tier == "full" else set())
    for n in sorted({n for v in sizes for n in (v, v + 1) if 2 <= n <= s.max_seqs}):
        for start in range(0, len(pool) if g.whole_pool else 1, n):
            g.send("ladder", [pool[(start + i) % len(pool)] for i in range(n)], 16)
    mark("ladder")

    # 3. churn: every state slot taken and recycled, then the pool again and one-token prompts
    churn = [Ask(e) for e in rng.sample(rec.of("churn"), min(2 * s.slots, len(rec.of("churn"))))]
    for i in range(0, len(churn), s.max_seqs):
        g.send("churn", churn[i:i + s.max_seqs], 2)
    g.send("churn", pool, 16)
    g.lengths("churn", (1, 2, 3))
    mark("churn")

    # 4. prefix resume: a repeated prompt and a second turn, chunked unlike the recording's cold prefill
    for a in pool[:6]:
        g.solo("prefix", a, 16, cold=False)
        t = rec.entries.get(a.entry.key.replace("pool/", "turn2/"))
        if t:
            g.solo("prefix", Ask(t), cold=False)
    mark("prefix")

    # 5. lengths within a chunk at the dictionary's values
    mids = edges(s.dictionary | {s.chunk}, 301, s.chunk + 1)
    g.lengths("lengths", mids)
    mark("lengths")

    # 6. pool prompts alone, their whole answers: the positions a numeric change is judged on
    for e in rng.sample(pools, min(48, len(pools))):
        g.solo("alone", Ask(e))
    mark("alone")
    marks["fast_end"] = marks["alone"]
    if tier == "fast":
        return marks

    # 7. past a chunk: its boundaries and the dictionary's values
    far = [v for v in edges(s.dictionary, s.chunk + 2, min(longest, 65536))]
    g.lengths("long", sorted({s.chunk + 1, 2 * s.chunk + 1, 32769} | set(rng.sample(far, min(4, len(far))))))
    mark("long")

    # 8. a long prompt beside a decoding batch
    side = threading.Thread(target=lambda: g.send("long_mixed", [pool[i % len(pool)] for i in range(16)], 64))
    side.start()
    g.lengths("long_mixed", [2 * s.chunk + 1], cold=False)
    side.join()
    mark("long_mixed")

    # 9. the longest recorded context
    g.lengths("longest", [longest])
    mark("longest")
    return marks
