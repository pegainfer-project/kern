#!/usr/bin/env python3
"""A candidate's check against a baseline's on the same plan (README.md):

    python3 tools/gate/compare.py --base master/ --cand pr/ --known known/<model>.json [--retain] [--accept KEY ...] [--rev REV]

Each request is paired by the plan step it answers, its slot there and its
occurrence, and is new, changed, unchanged, resolved or untested against the
baseline. That is the
report; what blocks is every FAIL of the candidate's except a case accepted
in the known file with the same prompt that leaves the recording at the same
position for the same token, and an accepted case the candidate now passes
(its acceptance must be cleared: `--retain`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import check
import gate



def incomparable(bs: dict, cs: dict, known: dict) -> list[str]:
    """Why two checks cannot be paired: another recording, model, shape or
    tier, a candidate not checked on the baseline's plan, or a known file
    (the candidate's, or the one on disk) that dropped what the baseline's held."""
    why = [] if cs["plan"]["base"] == bs["plan"]["sha256"] else [f"the candidate was not checked with --plan of the base's plan.json ({bs['plan']['sha256'][:12]})"]
    why += [f"{k}: base {f(bs)!r}, candidate {f(cs)!r}" for k, f in (
        ("recording", lambda s: s["record"]["sha256"]), ("model", lambda s: s.get("model")),
        ("shape", lambda s: s.get("shape")), ("tier", lambda s: s["tier"])) if f(bs) != f(cs)]
    held = lambda s, k: set(s.get("known", {}).get(k, []))
    disk = {"known": {"integers": known["integers"], "cases": [check.case_id(c) for c in known["cases"]]}}
    why += [f"the {who} known {k} lack {len(held(bs, k) - held(x, k))} of the base's: they only grow"
            for who, x in (("candidate's", cs), ("--known file's", disk)) for k in ("integers", "cases") if held(bs, k) - held(x, k)]
    return why


def verdicts(d: Path) -> list[dict]:
    return [json.loads(line) for line in (d / "verdicts.jsonl").read_text().splitlines()]


def paired(vs: list[dict], plan: dict) -> dict[tuple, dict]:
    """Each verdict by the step it answers (by content: a plan that adds
    steps keeps the others' identity), its slot in it and its occurrence."""
    seen: Counter = Counter()
    out = {}
    for v in vs:
        k = (v["source"], None if v["step"] is None else gate.digest(plan["steps"][v["step"]]), v["slot"])
        out[(*k, seen[k])] = v
        seen[k] += 1
    return out


def sig(v: dict):
    """What a FAIL is: the answer served (none on an error, which never
    matches), or the drift or missing length it reports."""
    if v["source"] != "answer":
        return v["source"]
    return (v["prompt"], tuple(v["ids"])) if v["ids"] is not None else None


def failed(v: dict | None) -> bool:
    return v is not None and v["verdict"] == "FAIL"


def relation(b: dict | None, c: dict | None) -> str:
    if b is None or c is None:
        return "new" if failed(c) else "untested"
    if failed(b) and failed(c):
        return "unchanged" if sig(c) is not None and sig(b) == sig(c) else "changed"
    if failed(c):
        return "new"
    if failed(b):
        return "resolved"
    return "same" if b["ids"] == c["ids"] else "moved"


def case_of(v: dict, plan: dict) -> str:
    return check.case_id({"step": plan["steps"][v["step"]], "slot": v["slot"], "prompt": v["prompt"]})


def accepted(known: dict) -> dict[str, dict]:
    return {check.case_id(c): c for c in known["cases"] if c.get("accepted") is not None}


def judged(v: dict | None) -> bool:
    return v is not None and v["source"] == "answer" and v["ids"] is not None


def judge(base: list[dict], cand: list[dict], known: dict, bplan: dict, cplan: dict) -> list[dict]:
    """Every request served by either side, related to the baseline, and
    whether the candidate's answer blocks."""
    b, c = paired(base, bplan), paired(cand, cplan)
    ok = accepted(known)
    rows = []
    for k in dict.fromkeys([*b, *c]):
        rel = relation(b.get(k), c.get(k))
        v = c.get(k)
        case = ok.get(case_of(v, cplan)) if judged(v) else None
        excused = failed(v) and case is not None and v["diverge"] == case["accepted"]
        stale = case is not None and not failed(v)
        same_split = rel == "changed" and judged(b.get(k)) and judged(v) and b[k]["diverge"] == v["diverge"]
        w = v or b[k]
        rows.append({"rel": "stale" if stale else rel, "phase": w["phase"], "key": w["key"], "n": w["n"], "step": w["step"], "slot": w["slot"],
                     "blocks": stale or (failed(v) and not excused), "accepted": case and case["since"],
                     "tail": (excused and v["ids"] != case["ids"]) or same_split, "base": b.get(k), "cand": v})
    return rows


def first_diff(x, y) -> int | None:
    if x is None or y is None:
        return None
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))


def report(rows: list[dict], bs: dict, cs: dict, known: dict, log) -> None:
    n = Counter(r["rel"] for r in rows)
    log(f"plan: base {bs['plan']['sha256'][:12]}, candidate {cs['plan']['sha256'][:12]}"
        f"{' (the same)' if bs['plan']['sha256'] == cs['plan']['sha256'] else ''}; candidate skipped {len(cs['plan']['skipped'])} kept steps outside its tier")
    log(f"against the recording: base {bs['fail']} FAIL / {bs['comparisons']}, candidate {cs['fail']} FAIL / {cs['comparisons']}")
    log("against the base: " + ", ".join(f"{k} {n[k]}" for k in ("new", "changed", "unchanged", "resolved", "stale", "untested", "moved", "same")))
    for r in rows:
        if not (failed(r["cand"]) or failed(r["base"]) or r["rel"] == "stale"):
            continue
        v = r["base"] if r["rel"] == "resolved" or r["cand"] is None else r["cand"]
        at = first_diff(r["base"] and r["base"]["ids"], r["cand"] and r["cand"]["ids"])
        tag = ("not served" if r["cand"] is None else "BLOCKS" if r["blocks"] else f"accepted {r['accepted'][:10]}" if r["accepted"] else "-")
        tag += ", same split, tail differs" if r["tail"] else ""
        why = "accepted, now passes: clear it (--retain)" if r["rel"] == "stale" else v["detail"][:140]
        log(f"  {r['rel']:9} {tag:28} {r['phase']} {r['key']} n={r['n']} step {r['step']}.{r['slot']}: {why}"
            + (f" (base and candidate differ from token {at})" if at is not None else ""))
    today = time.time()
    for c in known["cases"]:
        if c.get("accepted") is not None:
            days = (today - time.mktime(time.strptime(c["since"][:10], "%Y-%m-%d"))) / 86400
            log(f"  known difference {c['phase']} {c['key']} n={c['n']}: accepted {c['since']} ({days:.0f} days)"
                + "".join(f" {c[k]}" for k in ("rev", "note") if c.get(k)))


def case(v: dict, step: dict, rev: str | None, accept: bool) -> dict:
    return {"phase": v["phase"], "key": v["key"], "n": v["n"], "prompt": v["prompt"], "step": step, "slot": v["slot"],
            "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rev": rev,
            "accepted": v["diverge"] if accept else None, "ids": v["ids"] if accept else None, "detail": v["detail"][:200]}


def picks(spec: str, v: dict) -> bool:
    """`spec`: KEY, PHASE:KEY or PHASE:KEY@STEP.SLOT (as the report prints it)."""
    head, _, at = spec.partition("@")
    phase, _, key = head.rpartition(":")
    return key == v["key"] and phase in ("", v["phase"]) and at in ("", f"{v['step']}.{v['slot']}")


def update(known: dict, cand: list[dict], plan: dict, retain: bool, accept: list[str], rev: str | None, log=print) -> dict:
    """`retain`: every failed answer of the candidate's kept as a case, and
    the acceptance of every case it now passes cleared; `accept`: the failed
    answers those specs pick, accepted where they left the recording."""
    have = {check.case_id(c): c for c in known["cases"]}
    for v in filter(judged, cand):
        k, take = case_of(v, plan), failed(v) and any(picks(x, v) for x in accept)
        if take:
            log(f"accepting {v['phase']}:{v['key']}@{v['step']}.{v['slot']} n={v['n']}: leaves the recording at {v['diverge']}")
        if take or (retain and failed(v) and k not in have):
            have[k] = case(v, plan["steps"][v["step"]], rev, take)
        elif retain and k in have and not failed(v) and have[k].get("accepted") is not None:
            have[k] = {**have[k], "accepted": None, "ids": None, "cleared": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return {**known, "cases": list(have.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="the baseline's check directory (its plan.json, verdicts.jsonl, summary.json)")
    ap.add_argument("--cand", type=Path, required=True, help="the candidate's, checked with --plan base/plan.json")
    ap.add_argument("--known", type=Path, help="the model's committed integers and cases")
    ap.add_argument("--retain", action="store_true", help="keep every request the candidate failed as a case in --known")
    ap.add_argument("--accept", nargs="*", default=[], help="accept the failed answers these pick (KEY, PHASE:KEY or PHASE:KEY@STEP.SLOT) as known differences in --known")
    ap.add_argument("--rev", help="the candidate's revision, kept with what it adds to --known")
    ap.add_argument("--out", type=Path, help="write every paired row here (json)")
    a = ap.parse_args()
    try:
        bs, cs = (json.loads((d / "summary.json").read_text()) for d in (a.base, a.cand))
        base, cand = verdicts(a.base), verdicts(a.cand)
        bplan, plan = (json.loads((d / "plan.json").read_text()) for d in (a.base, a.cand))
    except (OSError, ValueError) as e:
        print(f"no verdict to compare: {e}", file=sys.stderr)
        return check.NO_VERDICT
    known = check.load_known(a.known)
    why = incomparable(bs, cs, known)
    if why:
        print("not comparable:\n  " + "\n  ".join(why), file=sys.stderr)
        return check.NO_VERDICT
    unsent = [r for r in judge(base, cand, known, bplan, plan) if r["cand"] is None and r["base"]["source"] != "drift"]
    if unsent:
        print(f"incomplete: the candidate has no verdict on {len(unsent)} requests of the base's plan (first {unsent[0]['phase']} {unsent[0]['key']}); "
              "check it without --fail-fast", file=sys.stderr)
        return check.NO_VERDICT
    if a.known and (a.retain or a.accept):
        known = update(known, cand, plan, a.retain, a.accept, a.rev)
        check.save_known(a.known, known)
    rows = judge(base, cand, known, bplan, plan)
    report(rows, bs, cs, known, print)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))
    blocks = [r for r in rows if r["blocks"]]
    stale = sum(r["rel"] == "stale" for r in blocks)
    print(f"{'BLOCKS' if blocks else 'passes'}: {len(blocks) - stale} failed answers of the candidate's are not accepted known differences, "
          f"{stale} accepted cases now pass")
    return 1 if blocks else 0


if __name__ == "__main__":
    sys.exit(main())
