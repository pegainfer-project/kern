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


def test_a_replay_served_alone_measures_no_wander():
    e = gate.Entry("pool/0", "pool", [{"ids": [1]}], 8, list(range(8)), [-0.1] * 8, [{i: -0.1} for i in range(8)])
    j = gate.Judge(0.0, 0.2, budget=1.0, wander=0.05)
    j.compare("alone", gate.Ask(e), gate.Answer(list(range(8)), [-0.1] * 8), 8, alone=True)
    assert j.wanders == {}
    j.compare("ladder", gate.Ask(e), gate.Answer(list(range(8)), [-0.2] * 8), 8, alone=False)
    assert j.wanders == {("pool/0", 0): 0.1} and [v.verdict for v in j.verdicts] == ["same", "same"]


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
    e = gate.Entry("len/301", "len", [{"at": 0, "n": 301}], 24, list(range(24)), [0.0] * 24, [{}] * 24)
    g = gate.Gate(None, gate.Recording({}, list(range(400)), {e.key: e}), gate.Judge(0.0, 0.2, exact=True), None, gate.Shape())
    sent = []
    g.send = lambda phase, asks, n=None, alone=False: sent.append(alone)
    g.lengths("long_mixed", [301], cold=False)
    g.lengths("long", [301])
    assert sent == [False, True]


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


def test_every_request_refused_at_once_is_retried_without_logprobs():
    import concurrent.futures
    import http.server
    import threading

    n = 8
    together = threading.Barrier(n, timeout=10)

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
                together.wait()
                self.reply(400, {"error": {"message": "logprobs is not supported by this engine", "code": 400}})
            else:
                self.reply(200, {"choices": [{"token_ids": [5, 6], "logprobs": None}]})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Spec)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = gate.Client(f"http://127.0.0.1:{server.server_address[1]}")
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            got = list(pool.map(lambda _: c.complete([1, 2], 2), range(n)))
        assert not c.scored and [(a.ids, a.error) for a in got] == [([5, 6], None)] * n
    finally:
        server.shutdown()


def test_token_ids_come_back_from_the_wire():
    c = {"token_ids": [11, 12], "logprobs": {"token_logprobs": [-0.1, -0.2],
         "top_logprobs": [{"token_id:11": -0.1, "token_id:3": -2.0}, {"token_id:12": -0.2}]}}
    a = gate.parse(c)
    assert a.ids == [11, 12] and a.top[0] == {11: -0.1, 3: -2.0} and a.scored
    assert gate.parse({"token_ids": [], "logprobs": {"token_logprobs": [], "top_logprobs": []}}).scored
    assert not gate.parse({"token_ids": [5], "logprobs": None}).scored


def test_an_endpoint_that_stops_scoring_midway_is_reported_where_it_stopped():
    import check
    V = gate.Verdict
    vs = [V(1.0, "solo", "short/1", "same", scored=True), V(2.0, "solo", "short/2", "same", scored=True),
          V(2.5, "ladder", "pool/3", "FAIL", "no answer: HTTP 500"), V(3.0, "ladder", "pool/4", "same"),
          V(4.0, "ladder", "pool/5", "same"), V(5.0, "drift", "solo", "FAIL", "mean drift")]
    lost, before, after = check.scores_lost(vs)
    assert (lost.key, before, after) == ("pool/4", 2, 2)
    back = vs[:4] + [V(4.0, "ladder", "pool/5", "same", scored=True)]
    assert check.scores_lost(back)[1:] == (2, 1)
    assert check.scores_lost([V(1.0, "solo", "short/1", "same"), V(2.0, "solo", "short/2", "same")]) is None
    assert check.scores_lost(vs[:2]) is None


def test_a_verdict_keeps_its_batch_and_the_candidates_own_scores_where_it_parts():
    e = gate.Entry("pool/0", "pool", [{"ids": [1]}], 3, [5, 7, 9], [-0.1] * 3, [{5: -0.1}, {7: -0.5, 6: -0.6}, {9: -0.1}])
    j = gate.Judge(0.0, 0.2)
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6, 9], [-0.1, -0.4, -0.1], [{5: -0.1}, {6: -0.4, 7: -0.45}, {9: -0.1}]), 3, alone=False, batch=24)
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 7, 9], [-0.1] * 3, [{5: -0.1}, {7: -0.5}, {9: -0.1}]), 3, alone=False, batch=24)
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6, 9]), 3, alone=False)
    assert [(v.batch, v.own) for v in j.verdicts] == [(24, [-0.45, -0.4]), (24, None), (1, None)]


def test_the_tie_bound_comes_from_requests_only_one_calibration_run_saw_flip():
    import check
    gaps = [[1, "pool/59", 13, 1.9], [2, "pool/59", 9, 1.3], [1, "pool/3", 4, 0.4], [2, "pool/8", 2, 0.2], [2, "pool/3", 5, 0.3]]
    assert abs(check.tie_of(gaps, 2) - 0.3) < 1e-9 and check.repeated(gaps) == {"pool/59": 1.9, "pool/3": 0.4}
    assert abs(check.tie_of(gaps[:1] + gaps[2:3], 1) - 2.85) < 1e-9
    assert abs(check.tie_of(gaps[:2], 2) - 2.85) < 1e-9


def test_a_request_that_flipped_in_several_calibrations_may_flip_anywhere_by_as_much():
    e = gate.Entry("pool/0", "pool", [{"ids": [1]}], 3, [5, 7, 9], [-0.1, -0.5, -0.1], [{5: -0.1}, {7: -0.5, 6: -1.0}, {9: -0.1}], flips=0.4)
    j = gate.Judge(0.0, 0.2)
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6, 9]), 3, alone=False)
    e.flips = 0.0
    j.compare("ladder", gate.Ask(e), gate.Answer([5, 6, 9]), 3, alone=False)
    assert [v.verdict for v in j.verdicts] == ["near_tie", "FAIL"]

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
