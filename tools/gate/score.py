#!/usr/bin/env python3
"""Score the gate: serve each candidate manifest with kern-serve on one GPU,
check it against a recording, stop it; when each one was caught, timed from
the server's start, weights included (README.md):

    python3 tools/gate/score.py --kern-serve target/release/kern-serve --kernels K --weights W \\
        --record ref.json.gz --out results/ --gpu 0 --max-seqs 128 --slots 258 --seeds 41 42 43 [--tier fast] [--exact | --changed] -- mutants/*.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def serve(a, manifest: Path, log: Path) -> subprocess.Popen:
    cmd = [str(a.kern_serve), "--manifest", str(manifest), "--kernels", str(a.kernels), "--weights", str(a.weights),
           "--gpu", str(a.gpu), "--port", str(a.port)]
    env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "kern_serve=info")}
    p = subprocess.Popen(cmd, stdout=open(log, "wb"), stderr=subprocess.STDOUT, env=env)
    while p.poll() is None:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2)
            return p
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"kern-serve exited {p.returncode}: see {log}")


def stop(p: subprocess.Popen) -> None:
    """SIGTERM, then a kill: fit for a one-GPU server only, never one that
    exports or imports memory other processes map (a pooled tier)."""
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def one(a, manifest: Path, seed: int) -> dict:
    out = a.out / f"s{seed}" / manifest.stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").unlink(missing_ok=True)
    t0 = time.monotonic()
    p = serve(a, manifest, out / "server.log")
    load = time.monotonic() - t0
    cmd = [sys.executable, str(HERE / "check.py"), "--url", f"http://127.0.0.1:{a.port}", "--record", str(a.record),
           "--out", str(out), "--tier", a.tier, "--seed", str(seed), "--manifest", str(manifest),
           "--max-seqs", str(a.max_seqs), "--slots", str(a.slots)]
    cmd += ["--exact"] * a.exact + ["--changed"] * a.changed + ["--fail-fast"] * a.fail_fast + ["--calibrate"] * a.calibrate
    try:
        rc = subprocess.run(cmd, stdout=open(out / "check.out", "wb"), stderr=subprocess.STDOUT, timeout=a.timeout).returncode
    except subprocess.TimeoutExpired:
        rc = None
    finally:
        stop(p)
    s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    if rc not in (0, 1, None) or (not s and rc is not None):
        raise RuntimeError(f"the check exited {rc} without a verdict: see {out / 'check.out'}")
    f = s.get("first_fail") or ({"t": a.timeout, "phase": "check", "detail": f"the check did not finish in {a.timeout:.0f}s"} if not s else None)
    return {"candidate": manifest.stem, "seed": seed, "rc": rc, "record": s.get("record", {}).get("sha256"), "started": a.started, "load_s": round(load, 1),
            "caught_s": round(load + f["t"], 1) if f else None, "phase": f and f["phase"], "detail": f and f["detail"][:160],
            "drift": s.get("drift"), "scored": s.get("scored"), "comparisons": s.get("comparisons"), "exact": s.get("exact"),
            "end_s": round(load + max(s.get("marks", {"x": 0}).values()), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kern-serve", type=Path, required=True)
    ap.add_argument("--kernels", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=21950)
    ap.add_argument("--tier", choices=["fast", "full"], default="fast")
    ap.add_argument("--max-seqs", type=int, required=True, help="the concurrent sequences kern-serve runs the manifest at")
    ap.add_argument("--slots", type=int, required=True, help="the state slots kern-serve provisions for the manifest")
    ap.add_argument("--seeds", type=int, nargs="+", default=[41])
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="the candidates are the trusted build: each run, on a fresh server, adds to the recording's noise")
    ap.add_argument("--timeout", type=float, default=2700)
    ap.add_argument("candidates", type=Path, nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(a.out / "score.jsonl", "a") as f:
        for seed in a.seeds:
            for m in a.candidates:
                r = one(a, m, seed)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps({k: r[k] for k in ("candidate", "seed", "caught_s", "phase", "end_s")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
