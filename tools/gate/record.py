#!/usr/bin/env python3
"""Record a trusted endpoint's answers, one request at a time (README.md):

    python3 tools/gate/record.py --url http://host:port --corpus docs/*.md --out ref.json.gz
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import gate
from check import manifest_integers as integers


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="the trusted endpoint")
    ap.add_argument("--corpus", type=Path, nargs="+", required=True, help="text files, tokenized by the endpoint, prompts are cut from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=8192, help="the prefill chunk: every length up to a page past it is recorded")
    ap.add_argument("--longest", type=int, default=131073)
    ap.add_argument("--slots", type=int, required=True, help="the served state slots: churn needs twice as many prompts")
    ap.add_argument("--lengths", type=int, nargs="*", default=[], help="more prompt lengths to answer")
    ap.add_argument("--manifest", type=Path, nargs="*", default=[], help="manifests whose integers past a chunk are lengths to answer too")
    ap.add_argument("--extend", action="store_true", help="add what --out lacks to it (same corpus and seed), keeping its answers and its calibration")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    client = gate.Client(a.url)
    corpus = [t for f in a.corpus for t in client.tokenize(f.read_text(errors="replace"))]
    if len(corpus) < a.longest + 2:
        sys.exit(f"the corpus is {len(corpus)} tokens; --longest {a.longest} needs more")
    extra = a.lengths + [v + d for m in a.manifest for v in integers(json.loads(m.read_text())) for d in (-1, 0, 1)]
    entries = gate.plan(len(corpus), a.seed, a.chunk, a.longest, a.slots, extra)
    rec = gate.Recording({"model": client.model, "seed": a.seed, "chunk": a.chunk, "longest": a.longest,
                          "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, corpus, {})
    if a.extend:
        rec = gate.load(a.out)
        if rec.corpus != corpus or rec.header["seed"] != a.seed:
            sys.exit(f"{a.out} was cut from another corpus or seed")
        entries = [e for e in entries if e.key not in rec.entries]
    rng, t0 = random.Random(a.seed + 1), time.monotonic()

    def answer(e: gate.Entry) -> None:
        got = client.complete(rec.prompt(gate.Ask(e)), e.max_tokens, 1800)
        if got.ids is None or not client.scored or len(got.top) != len(got.ids):
            sys.exit(f"{e.key}: the reference must answer with logprobs: {got.error or 'none returned'}")
        e.ids, e.lps, e.top = got.ids, got.lps, got.top
        rec.entries[e.key] = e

    for i, e in enumerate(entries):
        answer(e)
        if i % 100 == 0:
            print(f"[{time.monotonic() - t0:7.1f}s] {i}/{len(entries)} {e.key}", flush=True)
    for e in rec.of("pool"):
        t = gate.turn2(e, rng, len(corpus))
        if t.key not in rec.entries:
            answer(t)
    gate.save(a.out, rec)
    print(f"{len(rec.entries)} answers in {time.monotonic() - t0:.0f}s -> {a.out}; calibrate it next (check.py --calibrate)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
