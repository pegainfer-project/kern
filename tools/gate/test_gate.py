"""`python3 -m pytest tools/gate` (or `python3 tools/gate/test_gate.py`): the judge, the recording's lengths, the drift budget."""

import gzip
import json
import tempfile
from pathlib import Path

import gate


def want(ids, lps, top):
    return ids, lps, top


def test_same_tokens_report_drift_and_pass():
    w = want([5, 6], [-0.5, -0.1], [{5: -0.5, 7: -1.0}, {6: -0.1}])
    v, why, drift, gap = gate.judge(w, gate.Answer([5, 6], [-0.5, -0.3]), 2, 0.2)
    assert (v, gap) == ("same", None) and abs(drift[1] - 0.2) < 1e-9


def test_a_flip_within_the_tie_is_a_near_tie_and_past_it_or_outside_the_best_fails():
    w = want([5, 6], [-0.5, -0.1], [{5: -0.5, 7: -0.6}, {6: -0.1}])
    assert gate.judge(w, gate.Answer([7]), 2, 0.2)[0] == "near_tie"
    assert gate.judge(w, gate.Answer([7]), 2, 0.05)[0] == "FAIL"
    assert gate.judge(w, gate.Answer([9]), 2, 1.0)[0] == "FAIL"
    assert gate.judge(w, gate.Answer([5]), 2, 1.0)[0] == "FAIL"
    assert gate.judge(w, gate.Answer(None, error="timeout"), 2, 1.0)[0] == "FAIL"


def test_a_continued_answer_is_never_held_exact():
    e = gate.Entry("len/301", "len", [{"ids": [1]}], 3, [5, 6, 7], [-0.5, -0.1, -0.2], [{5: -0.5}, {6: -0.1, 8: -0.12}, {7: -0.2}])
    j = gate.Judge(0.0, 0.2, exact=True)
    j.compare("lengths", gate.Ask(e, 1), gate.Answer([8], [-0.12]), 2, alone=True)
    assert [(v.verdict, v.alone) for v in j.verdicts] == [("near_tie", False)]


def test_a_replay_measures_how_far_it_moved_each_lead_and_a_flip_there_gets_that_much_more_tie():
    e = gate.Entry("pool/0", "pool", [{"ids": [1]}], 3, [5, 6, 7], [-0.3, -0.1, -0.2], [{5: -0.3, 8: -1.5}, {6: -0.1, 9: -1.0}, {7: -0.2}])
    replay = gate.Answer([5, 9], [-0.6, -0.5], [{5: -0.6, 8: -0.9}, {9: -0.5, 6: -0.95}])
    m = gate.moves(gate.Ask(e), replay, 3)
    assert abs(m[0] - 0.9) < 1e-9 and abs(m[1] - 1.35) < 1e-9 and 2 not in m
    j = gate.Judge(0.0, 0.2, budget=1.0)
    j.compare("ladder", gate.Ask(e), gate.Answer([8]), 3, alone=False)
    e.slack = {0: 0.6}
    j.compare("ladder", gate.Ask(e), gate.Answer([8]), 3, alone=False)
    assert [v.verdict for v in j.verdicts] == ["FAIL", "near_tie"]


def test_an_answer_wandering_past_its_replays_fails_under_load_but_not_alone():
    e = gate.Entry("pool/0", "pool", [{"ids": [1]}], 8, list(range(8)), [-0.1] * 8, [{i: -0.1} for i in range(8)], wander={0: 0.02})
    j = gate.Judge(0.0, 0.2, budget=1.0, wander=0.05)
    within, past = gate.Answer(list(range(8)), [-0.15] * 8), gate.Answer(list(range(8)), [-0.17] * 8)
    j.compare("ladder", gate.Ask(e), within, 8, alone=False)
    j.compare("ladder", gate.Ask(e), past, 8, alone=False)
    j.compare("alone", gate.Ask(e), past, 8, alone=True)
    j.compare("ladder", gate.Ask(e, 1), gate.Answer(list(range(1, 8)) , [-0.17] * 7), 7, alone=False)
    assert [v.verdict for v in j.verdicts] == ["same", "FAIL", "same", "same"]
    assert j.wanders[("pool/0", 0)] > 0.069


def test_most_answers_served_alone_reproducing_exactly_hold_the_rest_to_exact():
    import check
    e = gate.Entry("short/2", "short", [{"ids": [1, 2]}], 2, [5, 6], [-0.5, -0.1], [{5: -0.5}, {6: -0.1}])
    j, log = gate.Judge(0.0, 0.2), []
    for _ in range(8):
        j.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.1], [{5: -0.5}, {6: -0.1}]), 2, alone=True)
    j.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.12], [{5: -0.5}, {6: -0.12}]), 2, alone=True)
    check.settle(j, "solo", log.append)
    assert j.exact and j.budget == 1.0 and [v.verdict for v in j.verdicts][-1] == "FAIL"
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.12]), 2, alone=False)
    assert j.verdicts[-1].verdict == "same"


def test_a_changed_build_is_not_held_exact_and_too_few_alone_answers_decide_nothing():
    import check
    e = gate.Entry("short/2", "short", [{"ids": [1, 2]}], 2, [5, 6], [-0.5, -0.1], [{5: -0.5}, {6: -0.1}])
    few, changed = gate.Judge(0.0, 0.2), gate.Judge(0.0, 0.2)
    for _ in range(7):
        few.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.1], [{}, {}]), 2, alone=True)
    for _ in range(9):
        changed.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.11], [{}, {}]), 2, alone=True)
    for j in (few, changed):
        check.settle(j, "solo", lambda m: None)
    assert not few.exact and not changed.exact and not any(v.verdict == "FAIL" for v in few.verdicts + changed.verdicts)


def test_a_length_served_beside_other_requests_is_judged_under_load():
    rec = recording()
    plan = gate.build(rec, gate.Shape(max_seqs=8, chunk=400, slots=4), "full", 1)
    mixed = [st for st in plan.steps if st.phase == "long_mixed"]
    assert [(st.alone, len(st.beside.asks)) for st in mixed] == [(False, 16)]
    assert all(st.alone or st.missing for st in plan.steps if st.phase == "long") and any(st.alone for st in plan.steps if st.phase == "long")


def test_exact_fails_any_drift_on_an_answer_served_alone():
    e = gate.Entry("short/2", "short", [{"ids": [1, 2]}], 2, [5, 6], [-0.5, -0.1], [{5: -0.5}, {6: -0.1}])
    j = gate.Judge(0.0, 0.2, exact=True)
    j.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.1]), 2, alone=True)
    j.compare("solo", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.11]), 2, alone=True)
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6], [-0.5, -0.11]), 2, alone=False)
    assert [v.verdict for v in j.verdicts] == ["same", "FAIL", "same"]


def test_a_length_entry_answers_its_own_length_and_the_ones_its_answer_extends_to():
    corpus = list(range(1000))
    e = gate.Entry("len/301", "len", [{"at": 10, "n": 301}], 24, list(range(500, 524)), [0.0] * 24, [{}] * 24)
    r = gate.Recording({}, corpus, {e.key: e})
    a = r.length(305)
    assert a.j == 4 and r.prompt(a) == corpus[10:311] + [500, 501, 502, 503] and a.want()[0][0] == 504
    assert r.length(317) is not None and r.length(318) is None and r.length(300) is None
    exact = gate.Entry("len/305", "len", [{"at": 0, "n": 305}], 24, list(range(24)), [0.0] * 24, [{}] * 24)
    r.entries[exact.key] = exact
    assert r.length(305).entry is exact and r.length(305).j == 0


def test_starts_answer_every_length_through_a_chunk_and_the_bounds_past_it():
    s = gate.starts(1024, 70000, [39999, 40000, 40001])
    cover = {n for b in s for n in range(b, b + 17)}
    assert set(range(301, 1024 + 66)) <= cover
    assert {2047, 2048, 2049, 32767, 32768, 32769, 39999, 40000, 40001} <= cover and {39999, 40000, 40001} <= set(s)


def test_a_numeric_change_gets_the_budget_load_moves_the_replay_by():
    noise = {"ladder/load": gate.Moments().add([0.01, 0.02, 0.03] * 100), "solo/alone": gate.Moments().add([0.0] * 300)}
    calm = {"ladder/load": gate.Moments().add([0.02, 0.03, 0.04] * 100), "solo/alone": gate.Moments().add([0.0, 0.02, 0.03] * 100)}
    hot = {"ladder/load": gate.Moments().add([0.05, 0.06, 0.07] * 100), "solo/alone": gate.Moments().add([0.0] * 300)}
    assert gate.drift_verdict(calm, noise, ["solo", "ladder"], budget=1.0)[0]
    assert not gate.drift_verdict(calm, noise, ["solo", "ladder"], budget=0.0)[0]
    assert not gate.drift_verdict(hot, noise, ["solo", "ladder"], budget=1.0)[0]
    assert not gate.drift_verdict({"solo/alone": gate.Moments().add([0.04, 0.05] * 100)}, noise, ["solo"], budget=1.0)[0]
    assert gate.drift_verdict(noise, noise, ["solo", "ladder"], budget=0.0)[0]
    assert not gate.drift_verdict({"long/load": gate.Moments().add([0.01] * 10)}, noise, ["long"], budget=1.0)[0]


def test_a_recording_round_trips():
    e = gate.Entry("pool/0", "pool", [{"at": 0, "n": 3}, {"ids": [9]}], 2, [1, 2], [-0.1, -0.2], [{1: -0.1, "x": -2.0}, {2: -0.2}], {1: 0.25})
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.json.gz"
        gate.save(p, gate.Recording({"model": "m"}, [7, 8, 9, 10], {e.key: e}))
        r = gate.load(p)
        assert r.entries["pool/0"] == e and r.prompt(gate.Ask(e)) == [7, 8, 9, 9]
        assert json.loads(gzip.open(p, "rt").readline())["version"] == gate.VERSION


def test_an_endpoint_refusing_logprobs_is_compared_by_tokens():
    import http.server
    import threading

    class Spec(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"data": [{"id": "m"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "logprobs" in body:
                self.reply(400, {"error": {"message": "logprobs is not supported by this engine", "code": 400}})
            else:
                self.reply(200, {"choices": [{"token_ids": [5, 6], "logprobs": None}]})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Spec)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = gate.Client(f"http://127.0.0.1:{server.server_address[1]}")
        got = c.complete([1, 2], 2)
        assert (c.scored, got.ids, got.lps) == (False, [5, 6], [])
        w = ([5, 7], [-0.5, -0.1], [{5: -0.5}, {7: -0.1, 6: -0.3}])
        assert gate.judge(w, got, 2, 0.25)[:2] == ("near_tie", "token 1: 6 vs 7, 0.2000 nats below (tie 0.2500)")
    finally:
        server.shutdown()


def test_token_ids_come_back_from_the_wire():
    c = {"token_ids": [11, 12], "logprobs": {"token_logprobs": [-0.1, -0.2],
         "top_logprobs": [{"token_id:11": -0.1, "token_id:3": -2.0}, {"token_id:12": -0.2}]}}
    a = gate.parse(c)
    assert a.ids == [11, 12] and a.top[0] == {11: -0.1, 3: -2.0}




# ---------------------------------------------------------------- plans and pairing, over a fake endpoint

def recording(chunk=400, slots=4, seed=0) -> gate.Recording:
    """A recording of a model whose answer to anything is a hash of it: every
    prompt a check can cut from it answers as the recording says."""
    import random
    rng = random.Random(seed)
    corpus = [rng.randrange(1000, 50000) for _ in range(4000)]
    rec = gate.Recording({"model": "m", "chunk": chunk, "longest": 600, "noise": {"runs": 1, "drift": {}, "gaps": [], "tie": 0.1, "wander": 0.01}}, corpus, {})
    for e in gate.plan(len(corpus), seed, chunk, 600, slots, []):
        e.ids = [rng.randrange(1000, 50000) for _ in range(e.max_tokens)]
        e.lps, e.top = [-0.1] * e.max_tokens, [{t: -0.1} for t in e.ids]
        rec.entries[e.key] = e
    for e in rec.of("pool"):
        t = gate.turn2(e, rng, len(corpus))
        t.ids = [rng.randrange(1000, 50000) for _ in range(t.max_tokens)]
        t.lps, t.top = [-0.1] * t.max_tokens, [{x: -0.1} for x in t.ids]
        rec.entries[t.key] = t
    return rec


class Fake:
    """A token-only endpoint (it refuses logprobs, as a speculative one
    does) answering from `rec`, except that every key in `bugs` takes
    token 7 of its answer elsewhere: `bugs[key]`."""

    def __init__(self, rec: gate.Recording):
        import http.server
        import threading
        self.rec, self.bugs, self.asked = rec, {}, []
        index = {tuple(rec.prompt(gate.Ask(e, j))): (e, j) for e in rec.entries.values() for j in range(len(e.ids))}
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply(200, {"data": [{"id": "m"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "logprobs" in body:
                    return self.reply(400, {"error": {"message": "logprobs is not supported by this engine"}})
                e, j = index[tuple(body["prompt"])]
                fake.asked.append(e.key)
                ids = list(e.ids[j:j + body["max_tokens"]])
                if e.key in fake.bugs and j <= 7 < j + len(ids):
                    ids[7 - j] = fake.bugs[e.key]
                self.reply(200, {"choices": [{"token_ids": ids, "logprobs": None}]})

        http.server.ThreadingHTTPServer.request_queue_size = 256
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


def check_run(fake: Fake, rec_path: Path, out: Path, integers, known: Path, plan: Path | None = None, learn=True) -> int:
    import check
    import sys
    m = out.with_suffix(".manifest.json")
    m.write_text(json.dumps({"constants": {"c": sorted(integers)}}))
    argv = ["check.py", "--url", fake.url, "--record", str(rec_path), "--out", str(out), "--tier", "fast", "--seed", "7",
            "--max-seqs", "8", "--slots", "4", "--manifest", str(m), "--known", str(known)] + ["--learn"] * learn + (["--plan", str(plan)] if plan else [])
    old, sys.argv = sys.argv, argv
    try:
        return check.main()
    finally:
        sys.argv = old


def compare_run(base: Path, cand: Path, known: Path, *extra) -> tuple[int, list[dict]]:
    import compare
    import sys
    rows = base.parent / "rows.json"
    old, sys.argv = sys.argv, ["compare.py", "--base", str(base), "--cand", str(cand), "--known", str(known), "--out", str(rows), *extra]
    try:
        rc = compare.main()
    finally:
        sys.argv = old
    return rc, json.loads(rows.read_text()) if rows.exists() else []


def rel(rows, key):
    return [(r["rel"], r["blocks"]) for r in rows if r["key"] == key and (r["cand"] or r["base"])["source"] == "answer" and r["phase"] == "solo"]


def test_a_case_stays_planned_after_the_manifests_stop_naming_it_and_an_unchanged_failure_blocks_until_accepted():
    """kern#188: step 15 fails short/102; step 16's manifest names no 101-103."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rec = recording()
        gate.save(d / "ref.json.gz", rec)
        known = d / "known.json"
        fake = Fake(rec)
        fake.bugs = {"short/102": 7}
        assert check_run(fake, d / "ref.json.gz", d / "s15", {101, 102, 64}, known) == 1
        assert check_run(fake, d / "ref.json.gz", d / "s16", {64, 77}, known, plan=d / "s15" / "plan.json") == 1
        rc, rows = compare_run(d / "s15", d / "s16", known, "--retain")
        assert rc == 1 and rel(rows, "short/102") == [("unchanged", True)]
        assert any(r["key"] == "short/77" and r["rel"] == "untested" for r in rows)
        rc, rows = compare_run(d / "s15", d / "s16", known, "--accept", "short/102", "--rev", "s16")
        assert rc == 0 and rel(rows, "short/102") == [("unchanged", False)]
        rc, rows = compare_run(d / "s15", d / "s16", known)
        assert rc == 0 and rel(rows, "short/102") == [("unchanged", False)]
        fake.bugs = {"short/102": 9}
        fake.asked.clear()
        assert check_run(fake, d / "ref.json.gz", d / "s17", {64}, known, plan=d / "s15" / "plan.json", learn=False) == 1
        assert "short/102" in fake.asked
        rc, rows = compare_run(d / "s15", d / "s17", known)
        assert rc == 1 and rel(rows, "short/102") == [("changed", True)]


def test_a_new_failure_blocks_though_the_count_falls_and_an_accepted_case_that_passes_must_be_cleared():
    """kern#188 step 8: two failures resolved, short/19 new."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rec = recording()
        gate.save(d / "ref.json.gz", rec)
        known = d / "known.json"
        fake = Fake(rec)
        fake.bugs = {"short/18": 7, "short/20": 7}
        assert check_run(fake, d / "ref.json.gz", d / "s7", {19}, known) == 1
        fake.bugs = {"short/19": 7}
        assert check_run(fake, d / "ref.json.gz", d / "s8", {19}, known, plan=d / "s7" / "plan.json") == 1
        rc, rows = compare_run(d / "s7", d / "s8", known)
        assert rc == 1 and [r["key"] for r in rows if r["blocks"]] == ["short/19"]
        assert rel(rows, "short/18") == [("resolved", False)] and rel(rows, "short/20") == [("resolved", False)]
        fake.bugs = {"short/18": 7, "short/20": 7}
        check_run(fake, d / "ref.json.gz", d / "s7b", {19}, known, plan=d / "s7" / "plan.json")
        assert compare_run(d / "s7", d / "s7b", known, "--accept", "short/18")[0] == 1
        rc, rows = compare_run(d / "s7", d / "s8", known)
        assert rel(rows, "short/18") == [("stale", True)]
        compare_run(d / "s7", d / "s8", known, "--retain")
        assert not any(c.get("accepted") for c in json.loads(known.read_text())["cases"])


def test_a_boundary_that_never_failed_stays_planned_once_any_manifest_named_it():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rec = recording()
        gate.save(d / "ref.json.gz", rec)
        known = d / "known.json"
        fake = Fake(rec)
        assert check_run(fake, d / "ref.json.gz", d / "s13", {150}, known) == 0
        fake.asked.clear()
        assert check_run(fake, d / "ref.json.gz", d / "s17", {64}, known) == 0
        assert {"short/149", "short/150", "short/151"} <= set(fake.asked)
        assert {150, 64} <= set(json.loads(known.read_text())["integers"])


def test_checks_of_another_shape_or_a_shrunk_known_file_are_not_compared():
    import compare
    s = {"plan": {"sha256": "a", "base": None}, "record": {"sha256": "r"}, "model": "m", "shape": {"max_seqs": 8}, "tier": "fast",
         "known": {"integers": [1, 2], "cases": []}}
    c = {**s, "plan": {"sha256": "b", "base": "a"}}
    disk = {"integers": [1, 2], "cases": []}
    assert compare.incomparable(s, c, disk) == []
    assert len(compare.incomparable(s, {**c, "shape": {"max_seqs": 16}}, disk)) == 1
    assert len(compare.incomparable(s, {**c, "plan": {"sha256": "b", "base": None}}, disk)) == 1
    assert len(compare.incomparable(s, {**c, "known": {"integers": [1], "cases": []}}, disk)) == 1
    assert len(compare.incomparable(s, c, {"integers": [2], "cases": []})) == 1


LADDER = {"steps": [{"phase": "ladder", "asks": [["pool/57", 0]] * k, "n": 16, "alone": False} for k in (2, 3, 4)]}


def lv(step, slot, ids, div, verdict="FAIL"):
    return {"source": "answer", "phase": "ladder", "key": "pool/57", "n": 16, "prompt": "p", "verdict": verdict,
            "ids": ids, "diverge": div, "detail": "", "step": step, "slot": slot}


def test_an_acceptance_covers_the_one_step_and_slot_it_was_accepted_in():
    """Noah on #189: one key in every ladder batch."""
    import compare
    base = [lv(0, 0, [1, 2], None, "same"), lv(1, 0, [1, 2], None, "same"), lv(2, 0, [1, 9], [1, 9])]
    known = compare.update({"integers": [], "cases": []}, base, LADDER, False, ["ladder:pool/57"], None, log=lambda m: None)
    assert [c["step"]["asks"] for c in known["cases"]] == [[["pool/57", 0]] * 4]
    rows = compare.judge(base, base, known, LADDER, LADDER)
    assert [(r["rel"], r["blocks"]) for r in rows] == [("same", False), ("same", False), ("unchanged", False)]
    spread = [lv(0, 0, [1, 9], [1, 9]), lv(1, 0, [1, 9], [1, 9]), lv(2, 0, [1, 9], [1, 9])]
    assert [(r["rel"], r["blocks"]) for r in compare.judge(base, spread, known, LADDER, LADDER)] == [("new", True), ("new", True), ("unchanged", False)]
    assert compare.picks("ladder:pool/57@2.0", base[2]) and not compare.picks("solo:pool/57", base[2]) and not compare.picks("pool/57@1.0", base[2])


def test_an_acceptance_holds_while_the_answer_leaves_the_recording_at_the_same_place_for_the_same_token():
    import compare
    known = {"integers": [], "cases": [{"phase": "ladder", "key": "pool/57", "n": 16, "prompt": "p", "step": LADDER["steps"][2], "slot": 0,
                                        "since": "2026-12-12", "accepted": [1, 9], "ids": [1, 9, 3]}]}
    rows = compare.judge([lv(2, 0, [1, 9, 3], [1, 9])], [lv(2, 0, [1, 9, 4], [1, 9])], known, LADDER, LADDER)
    assert [(r["rel"], r["blocks"], r["tail"]) for r in rows] == [("changed", False, True)]
    assert compare.judge([lv(2, 0, [1, 9, 3], [1, 9])], [lv(2, 0, [1, 8, 3], [1, 8])], known, LADDER, LADDER)[0]["blocks"]


def test_a_candidate_that_stopped_early_or_names_unlearned_integers_gets_no_verdict():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rec = recording()
        gate.save(d / "ref.json.gz", rec)
        known = d / "known.json"
        fake = Fake(rec)
        fake.bugs = {"short/2": 7}
        assert check_run(fake, d / "ref.json.gz", d / "base", {64}, known) == 1
        assert check_run(fake, d / "ref.json.gz", d / "new", {65}, known, plan=d / "base" / "plan.json", learn=False) == 2
        import check
        import sys
        m = d / "base.manifest.json"
        argv = ["check.py", "--url", fake.url, "--record", str(d / "ref.json.gz"), "--out", str(d / "ff"), "--tier", "fast", "--max-seqs", "8",
                "--slots", "4", "--manifest", str(m), "--known", str(known), "--plan", str(d / "base" / "plan.json"), "--fail-fast"]
        old, sys.argv = sys.argv, argv
        try:
            assert check.main() == 1
        finally:
            sys.argv = old
        assert compare_run(d / "base", d / "ff", known, "--accept", "short/2")[0] == 2
        assert not known.exists() or not json.loads(known.read_text())["cases"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
