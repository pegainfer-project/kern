#!/usr/bin/env python3
"""Hold an endpoint's answers against a recording (README.md):

    python3 tools/gate/check.py --url http://host:port --record ref.json.gz --out results/ [--tier fast|full]
        [--known known/<model>.json [--learn]] [--manifest candidate.json] [--plan base/plan.json]
        [--exact | --changed] [--fail-fast] [--seed N]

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


def load_known(path: Path | None) -> dict:
    """The model's committed coverage: every integer a manifest of it has
    named (they only grow), and the cases kept in every plan (README.md)."""
    return json.loads(path.read_text()) if path and path.exists() else {"integers": [], "cases": []}


def case_id(c: dict) -> str:
    """A kept case: the step it was sent in (by content), its slot there, and its prompt."""
    return f"{gate.digest(c['step'])[:16]}|{c['slot']}|{c['prompt']}"


def save_known(path: Path, known: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**known, "integers": sorted(set(known["integers"]))}, indent=1) + "\n")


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
    ap.add_argument("--manifest", type=Path, action="append", default=[], help="a manifest whose integers are lengths and batch sizes to try (repeatable)")
    ap.add_argument("--known", type=Path, help="the model's committed integers and kept cases: the plan covers all of them")
    ap.add_argument("--learn", action="store_true", help="add the manifests' integers to --known")
    ap.add_argument("--plan", type=Path, help="a baseline's plan.json: send its requests, and what this build's integers add")
    ap.add_argument("--max-seqs", type=int, required=True, help="the server's concurrent sequences: the ladder climbs to it")
    ap.add_argument("--chunk", type=int, default=None, help="the server's prefill chunk (default: the recording's)")
    ap.add_argument("--slots", type=int, required=True, help="the server's state slots: churn takes twice as many prompts")
    ap.add_argument("--rows", type=int, help="the server's rows per sequence, kept in the summary: compare.py pairs only checks of one shape")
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
    base = gate.Plan.of(json.loads(a.plan.read_text())) if a.plan else None
    if base and (a.calibrate or base.tier != a.tier):
        print(f"{a.plan} is a {base.tier} plan: check it on its own tier, and calibrate without one", file=sys.stderr)
        return NO_VERDICT
    seed = base.seed if base else a.seed if a.seed is not None else random.randrange(1 << 30)
    budget = a.budget
    chunk = a.chunk or rec.header["chunk"]
    known = load_known(a.known)
    named = set().union(*(manifest_integers(json.loads(m.read_text())) for m in a.manifest))
    unknown = named - set(known["integers"])
    if a.known and unknown and not a.learn:
        print(f"the manifests name {len(unknown)} integers {a.known} lacks (e.g. {sorted(unknown)[:8]}): pass --learn and commit it, "
              "or a later check stops covering them", file=sys.stderr)
        return NO_VERDICT
    if a.learn and a.known:
        known = {**known, "integers": sorted(set(known["integers"]) | named)}
        save_known(a.known, known)
    shape = gate.Shape(max_seqs=a.max_seqs, chunk=chunk, slots=a.slots, dictionary=frozenset(named | set(known["integers"]) | {chunk, a.slots, 64}))
    built = gate.build(rec, shape, a.tier, seed, whole_pool=a.calibrate)
    plan = (base.retain(built.steps, rec) if base else built).retain([gate.Step.of(c["step"]) for c in known["cases"]], rec)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "plan.json").write_text(json.dumps(plan.json()))
    logf = open(a.out / "gate.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    client = gate.Client(a.url)
    judge = gate.Judge(time.monotonic(), tie, a.exact, a.fail_fast, budget, wander)
    g = gate.Gate(client, rec, judge)
    done: list[str] = []

    def after(phase: str) -> None:
        done.append(phase)
        if a.calibrate or any(v.phase == "drift" for v in judge.verdicts):
            return
        if not (a.changed or judge.exact):
            settle(judge, phase, log)
        ok, why = gate.drift_verdict(gate.moments(judge.verdicts), noise, done, judge.budget, a.sigmas)
        if not ok:
            judge.record("drift", "drift", "FAIL", f"after {'+'.join(done)}: {why}", source="drift")

    g.after_phase = after
    log(f"seed={seed} tier={a.tier} model={client.model} record={a.record.name} plan={plan.sha256[:12]} "
        f"({len(plan.steps)} steps{f', {len(base.steps)} from {a.plan}' if base else ''}, {len(known['cases'])} kept cases, {len(plan.skipped)} skipped)")
    if client.model != rec.header.get("model"):
        log(f"  the endpoint serves {client.model!r}, the recording is of {rec.header.get('model')!r}")
    marks = g.execute(plan, log)
    vs = judge.verdicts
    drift = gate.total(gate.moments(vs))
    fails = sorted((v for v in vs if v.verdict == "FAIL"), key=lambda v: v.t)
    summary = {
        "seed": seed, "tier": a.tier, "exact": judge.exact, "declared": "exact" if a.exact else "changed" if a.changed else None,
        "budget": judge.budget, "marks": marks,
        "plan": {"sha256": plan.sha256, "steps": len(plan.steps), "base": base and base.sha256, "skipped": [st.json() for st in plan.skipped]},
        "model": client.model, "shape": {"max_seqs": a.max_seqs, "slots": a.slots, "chunk": chunk, "rows": a.rows},
        "known": {"integers": sorted(known["integers"]), "cases": sorted(map(case_id, known["cases"]))},
        "record": {"sha256": hashlib.sha256(a.record.read_bytes()).hexdigest(), "calibrations": (rec.header.get("noise") or {}).get("runs", 0),
                   "tie": tie, "wander": wander},
        "comparisons": sum(v.phase != "drift" for v in vs), "scored": sum(v.scored for v in vs),
        "same": sum(v.verdict == "same" for v in vs), "near_tie": sum(v.verdict == "near_tie" for v in vs),
        "fail": len(fails), "first_fail": fails[0].__dict__ if fails else None,
        "drift": {"positions": drift.n, "mean": drift.mean, "se": drift.se if drift.n > 1 else None,
                  "verdict": None if a.calibrate else gate.drift_verdict(gate.moments(vs), noise, done, judge.budget, a.sigmas)[1]},
    }
    (a.out / "verdicts.jsonl").write_text("".join(json.dumps({**v.__dict__, "prompt": prompt_sha(rec, v)}) + "\n" for v in vs))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps({k: v for k, v in summary.items() if k != "first_fail"}))
    if fails:
        log(f"FIRST FAIL t={fails[0].t}s {fails[0].phase} {fails[0].key}: {fails[0].detail}")
    if a.calibrate and fails:
        log(f"not calibrated: the trusted endpoint failed {len(fails)} times; a run that fails is no measure of its noise")
    elif a.calibrate:
        calibrate(a.record, rec, vs, judge, {"seed": seed, "tier": a.tier})
    return 1 if fails else 0


def prompt_sha(rec: gate.Recording, v: gate.Verdict) -> str | None:
    """What the answer was to: a recording cut elsewhere asks something else under the same key."""
    if v.source != "answer":
        return None
    key, _, j = v.key.partition("+")
    p = rec.prompt(gate.Ask(rec.entries[key], int(j or 0)))
    return hashlib.sha256(json.dumps(p).encode()).hexdigest()[:16]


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
        judge.fail(off, f"{exact}/{len(alone)} answers served alone reproduce the recording exactly, this one does not "
                   f"({off.verdict}, max drift {max(off.drift, default=0):.2e}): a numeric change in a state only some requests reach")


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
    gaps = old["gaps"] + [v.gap for v in vs if v.gap is not None]
    rec.header["noise"] = {"runs": old["runs"] + 1, "of": old.get("of", []) + [run], "drift": {k: [m.n, m.s, m.ss] for k, m in drift.items()},
                           "gaps": gaps, "tie": 1.5 * max(gaps, default=0.0) or 0.1,
                           "wander": max((m for e in rec.entries.values() for m in e.wander.values()), default=gate.REQUEST_FLOOR)}
    gate.save(path, rec)
    moved = sorted((m for e in rec.entries.values() for m in e.slack.values()), reverse=True)
    print(f"calibrated {path}: {old['runs'] + 1} runs, {len(gaps)} near-ties, widest {max(gaps, default=0):.4f} nats, tie bound {rec.header['noise']['tie']:.4f}; "
          f"{len(moved)} positions with slack, widest {moved[:5]}")


if __name__ == "__main__":
    sys.exit(main())
