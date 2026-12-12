#!/usr/bin/env python3
"""Hold an endpoint's answers against a recording (README.md):

    python3 tools/gate/check.py --url http://host:port --record ref.json.gz --out results/ [--tier fast|full]
        [--manifest candidate.json] [--exact | --changed] [--fail-fast] [--seed N]

`--calibrate` runs the same plan against a freshly started trusted endpoint
and stores what its own answers drift by in the recording: the noise every
later check is held to.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import gate

NO_VERDICT = 2  # exit code of a check that judged nothing; 1 is a FAIL


def manifest_integers(manifest: dict) -> set[int]:
    """Every integer the manifest names: its constants and the literal
    arguments, grids and pack fields of its launches."""
    def walk(x):
        if isinstance(x, bool):
            return set()
        if isinstance(x, int):
            return {x}
        if isinstance(x, dict):
            return set().union(*(walk(v) for k, v in x.items() if k not in ("at", "sha256")))
        if isinstance(x, list):
            return set().union(*map(walk, x))
        return set()
    return walk(manifest.get("constants", {})) | walk(manifest.get("ops", {}))


def noise_of(rec: gate.Recording) -> tuple[dict[str, gate.Moments], float | None, float | None]:
    n = rec.header.get("noise")
    if not n:
        return {}, None, None
    return {k: gate.Moments(*m) for k, m in n["drift"].items()}, n["tie"], n["wander"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tier", choices=["fast", "full"], default="fast")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--manifest", type=Path, help="the candidate's manifest: its integers are lengths and batch sizes to try")
    ap.add_argument("--max-seqs", type=int, required=True, help="the server's concurrent sequences: the ladder climbs to it")
    ap.add_argument("--chunk", type=int, default=None, help="the server's prefill chunk (default: the recording's)")
    ap.add_argument("--slots", type=int, required=True, help="the server's state slots: churn takes twice as many prompts")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--exact", action="store_true", help="the candidate claims the recording's numerics: an answer served alone must match it exactly (default: once most do)")
    mode.add_argument("--changed", action="store_true", help="the candidate changes numerics on purpose: judge it on the budget even if most answers served alone match exactly")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--budget", type=float, default=1.0, help="how far a numeric change may move answers, in multiples of how far load moves the trusted endpoint's")
    ap.add_argument("--sigmas", type=float, default=3.0, help="standard errors past the limit before a mean drift fails")
    ap.add_argument("--calibrate", action="store_true", help="the endpoint is the trusted one, fresh: store its drift and near-tie gaps in the recording")
    a = ap.parse_args()

    rec = gate.load(a.record)
    noise, tie, wander = noise_of(rec)
    if a.calibrate:
        tie, wander = float("inf"), None
    elif tie is None:
        print(f"{a.record} is not calibrated: run check.py --calibrate against the trusted endpoint first", file=sys.stderr)
        return NO_VERDICT
    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    budget = a.budget
    chunk = a.chunk or rec.header["chunk"]
    dictionary = manifest_integers(json.loads(a.manifest.read_text())) if a.manifest else set()
    shape = gate.Shape(max_seqs=a.max_seqs, chunk=chunk, slots=a.slots, dictionary=frozenset(dictionary | {chunk, a.slots, 64}))
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "gate.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    client = gate.Client(a.url)
    judge = gate.Judge(time.monotonic(), tie, a.exact, a.fail_fast, budget, wander)
    g = gate.Gate(client, rec, judge, random.Random(seed), shape, whole_pool=a.calibrate)
    done: list[str] = []

    def after(phase: str) -> None:
        done.append(phase)
        if a.calibrate or any(v.phase == "drift" for v in judge.verdicts):
            return
        if not (a.changed or judge.exact):
            settle(judge, phase, log)
        ok, why = gate.drift_verdict(gate.moments(judge.verdicts), noise, done, judge.budget, a.sigmas)
        if not ok:
            judge.record("drift", "+".join(done), "FAIL", why)

    g.after_phase = after
    log(f"seed={seed} tier={a.tier} model={client.model} record={a.record.name}")
    if client.model != rec.header.get("model"):
        log(f"  the endpoint serves {client.model!r}, the recording is of {rec.header.get('model')!r}")
    marks = gate.run_phases(g, a.tier, log)
    lost = scores_lost(judge.verdicts)
    if lost:
        judge.record("scores", lost[0].key, "FAIL", f"the endpoint stopped scoring at t={lost[0].t}s after {lost[1]} scored answers; {lost[2]} answers from there on came back unscored and were judged by token alone")
    vs = judge.verdicts
    drift = gate.total(gate.moments(vs))
    fails = [v for v in vs if v.verdict == "FAIL"]
    summary = {
        "seed": seed, "tier": a.tier, "exact": judge.exact, "declared": "exact" if a.exact else "changed" if a.changed else None,
        "budget": judge.budget, "marks": marks,
        "record": {"sha256": hashlib.sha256(a.record.read_bytes()).hexdigest(), "calibrations": (rec.header.get("noise") or {}).get("runs", 0),
                   "tie": tie, "wander": wander},
        "comparisons": sum(v.phase not in ("drift", "scores") for v in vs), "scored": sum(v.scored for v in vs),
        "same": sum(v.verdict == "same" for v in vs), "near_tie": sum(v.verdict == "near_tie" for v in vs),
        "fail": len(fails), "first_fail": fails[0].__dict__ if fails else None,
        "drift": {"positions": drift.n, "mean": drift.mean, "se": drift.se if drift.n > 1 else None,
                  **drift_summary(a, vs, noise, done, judge)},
    }
    (a.out / "verdicts.jsonl").write_text("".join(json.dumps(v.__dict__) + "\n" for v in vs))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps({k: v for k, v in summary.items() if k != "first_fail"}))
    if fails:
        log(f"FIRST FAIL t={fails[0].t}s {fails[0].phase} {fails[0].key}: {fails[0].detail}")
    if a.calibrate and fails:
        log(f"not calibrated: the trusted endpoint failed {len(fails)} times; a run that fails is no measure of its noise")
    elif a.calibrate:
        calibrate(a.record, rec, vs, judge, {"seed": seed, "tier": a.tier})
    return 1 if fails else 0


def scores_lost(vs: list[gate.Verdict]) -> tuple[gate.Verdict, int, int] | None:
    """The first answer served without scores after one served with them, how many came scored before it, and how many came unscored from it on."""
    answered = sorted((v for v in vs if v.phase not in ("drift", "scores") and not v.detail.startswith("no answer")), key=lambda v: v.t)
    first = next((i for i, v in enumerate(answered) if v.scored), None)
    at = None if first is None else next((i for i in range(first, len(answered)) if not answered[i].scored), None)
    return None if at is None else (answered[at], sum(v.scored for v in answered[:at]), sum(not v.scored for v in answered[at:]))


def drift_summary(a, vs: list[gate.Verdict], noise, done: list[str], judge: gate.Judge) -> dict:
    """The drift verdict: a FAIL after any phase stands, though the mean may
    settle back under the limit by the end."""
    if a.calibrate:
        return {"failed": None, "verdict": None}
    failed = next((v for v in vs if v.phase == "drift"), None)
    end = gate.drift_verdict(gate.moments(vs), noise, done, judge.budget, a.sigmas)
    return {"failed": failed is not None or not end[0], "verdict": failed.key + ": " + failed.detail if failed else end[1], "at_end": end[1]}


def settle(judge: gate.Judge, phase: str, log) -> None:
    """A build most of whose answers served alone reproduce the recording
    exactly kept its numerics, whatever it says: from here on it is held to
    `--exact`, and an answer served alone that did not reproduce is a FAIL
    (answers under load keep the budget: load moves the trusted endpoint's
    own answers more from run to run than one run's spread says).
    A state only some requests reach (one length, one slot) then cannot
    hide its drift among the rest."""
    alone = [v for v in judge.verdicts if v.alone and v.scored]
    exact = sum(v.verdict == "same" and not any(v.drift) for v in alone)
    if len(alone) < 8 or 2 * exact <= len(alone):
        return
    judge.exact = True
    log(f"  {exact}/{len(alone)} answers served alone reproduce the recording exactly: judged as --exact from here")
    off = next((v for v in alone if v.verdict == "near_tie" or (v.verdict == "same" and any(v.drift))), None)
    if off:
        judge.record(phase, off.key, "FAIL", f"{exact}/{len(alone)} answers served alone reproduce the recording exactly, this one does not "
                     f"({off.verdict}, max drift {max(off.drift, default=0):.2e}): a numeric change in a state only some requests reach", alone=True)


def repeated(gaps: list[list]) -> dict[str, float]:
    """The widest near-tie of each request that more than one calibration run saw flip."""
    runs: dict[str, set] = {}
    for r, key, _, _ in gaps:
        runs.setdefault(key, set()).add(r)
    return {key: max(g for _, k, _, g in gaps if k == key) for key, rs in runs.items() if len(rs) > 1}


def tie_of(gaps: list[list], runs: int) -> float:
    """Half again the widest near-tie of a request no other calibration run
    saw flip: what coverage missed. A request flipping in several runs
    (where moves with the prefix cache and the batch) carries its own widest
    gap at every position instead. With one run, or none unique, the widest
    of all."""
    again = repeated(gaps)
    alone = [g for _, key, _, g in gaps if key not in again]
    return 1.5 * max(alone if runs > 1 and alone else [g for *_, g in gaps], default=0.0) or 0.1


def calibrate(path: Path, rec: gate.Recording, vs: list[gate.Verdict], judge: gate.Judge, run: dict) -> None:
    """Add this run's drift by phase, its near-tie gaps, each position's
    slack and each ask's wander to the recording's noise; the near-tie
    bound is half again the widest gap seen. Every bound is a maximum over
    the runs: each run can only widen them, so only clean runs count."""
    for (key, p), m in judge.slack.items():
        e = rec.entries[key]
        e.slack[p] = max(e.slack.get(p, 0.0), m)
    for (key, j), m in judge.wanders.items():
        e = rec.entries[key]
        e.wander[j] = max(e.wander.get(j, 0.0), m)
    old = rec.header.get("noise") or {"runs": 0, "drift": {}, "gaps": [], "of": []}
    drift = {k: gate.Moments(*m) for k, m in old["drift"].items()}
    for v in vs:
        drift[gate.cls(v)] = drift.get(gate.cls(v), gate.Moments()).add(v.drift)
    runs = old["runs"] + 1
    gaps = old["gaps"] + [[runs, v.key, v.at, v.gap] for v in vs if v.gap is not None]
    rec.header["noise"] = {"runs": old["runs"] + 1, "of": old.get("of", []) + [run], "drift": {k: [m.n, m.s, m.ss] for k, m in drift.items()},
                           "gaps": gaps, "tie": tie_of(gaps, runs),
                           "wander": max((m for e in rec.entries.values() for m in e.wander.values()), default=gate.REQUEST_FLOOR)}
    for key, g in repeated(gaps).items():
        rec.entries[key].flips = g
    gate.save(path, rec)
    moved = sorted((m for e in rec.entries.values() for m in e.slack.values()), reverse=True)
    print(f"calibrated {path}: {old['runs'] + 1} runs, {len(gaps)} near-ties, widest {max((g[3] for g in gaps), default=0):.4f} nats, tie bound {rec.header['noise']['tie']:.4f}; "
          f"{len(moved)} positions with slack, widest {moved[:5]}")


if __name__ == "__main__":
    sys.exit(main())
