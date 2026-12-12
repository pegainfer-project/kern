# tools/gate: an accuracy gate over HTTP only

The gate checks an OpenAI completions endpoint by comparing its answers, token by token, with a **recording**: a trusted build's answers, each position holding its token and top 20 logprobs. A check needs only the candidate's URL and the recording file. It does not start a server or run `kern run`, and the trusted build does not need to be online. The trusted build can be the last kern-serve that passed, or vLLM / SGLang serving the same model (both have `/tokenize` and `logprobs`).

```
# 1. Record the trusted endpoint once, one request at a time (Qwen3.8-27B on one GPU: about 10 minutes)
python3 tools/gate/record.py --url http://127.0.0.1:8000 --corpus <text files> --slots 258 --manifest trusted.json --out ref.json.gz
# 2. Restart it (empty prefix cache) and measure its own noise with the same plan, written back into the recording.
#    Use several seeds, on the tier you will check with.
python3 tools/gate/check.py --url http://127.0.0.1:8000 --record ref.json.gz --out cal/ --calibrate --tier full --seed 1 \
    --max-seqs 128 --slots 258
#    (with kern-serve, score.py restarts it for every run: score.py ... --calibrate --tier full --seeds 1 2 3 -- trusted.json)
# 3. Check a candidate
python3 tools/gate/check.py --url http://127.0.0.1:8001 --record ref.json.gz --out out/ --tier fast \
    --max-seqs 128 --slots 258 --manifest candidate.json [--exact | --changed] [--fail-fast]
```

To judge what a PR changed, check the candidate on the baseline's plan and compare the two (see [PR checks](#pr-checks-a-baseline-a-plan-and-known-cases)).

`--max-seqs` and `--slots` are the server's: the ladder climbs to the first, and churn sends twice the second. They have no defaults, because the wrong values for another model would quietly cover less.

## The states it drives

Requests run from cheap to expensive. `fast` stops after step 6; `full` runs all of them.

1. Short prompts served alone, at every small integer in the manifest, ±1.
2. A batch ladder at n and n+1 for every power of two and its 3/2 up to `--max-seqs` (`full` adds the manifest's integers up to it).
3. Churn: twice as many distinct prompts as there are state slots, so every slot fills and recycles; then the pool again, and 1–3 token prompts.
4. Prefix resume: the same prompt again, and a second turn (prompt + answer + follow-up).
5. Every manifest integer ±1 within a chunk. These are not sampled per seed: a bug in one constant would otherwise be caught only by lucky seeds.
6. 48 of the 64 pool prompts (sampled per seed), each served alone for its whole 64-token answer. That is about 3,000 positions served alone, where numeric changes are judged.
7. Past a chunk: chunk+1, 2·chunk+1, 32769, and 4 manifest integers in (chunk, 65536]. `fast` covers no constant past one chunk.
8. A 16K prompt beside 16 decoding requests.
9. The longest recorded context.

With `--manifest` (repeatable), every integer in the manifests' constants, launch arguments, grids and pack fields becomes a length and a batch size to try; most historical bugs sat at a hard-coded number. With `--known`, so does every integer the model's known file holds, so a boundary stays covered after the manifests stop naming it.

A check writes its whole request list to `plan.json` before it sends anything. Each request is a step: the asks sent together, the tokens judged, whether it is served alone. `--plan` replays a saved plan, so the same requests are sent whatever the candidate's manifest says; steps for integers that only the candidate names are added to their phases.

The recording has to cover those lengths:
- Each integer (±1) in the manifests given to `record.py --manifest` gets an entry of its own, prefilled cold and judged as an answer served alone.
- Other lengths come from continuations. Each length entry generates 24 tokens, so "prompt + the first j answer tokens" is a prompt of length L+j, answered from position j on (at least 8 positions). These are judged as answers under load, because the recording decoded where the candidate prefills.
- An entry starts every 16 tokens up to a chunk plus a page, so any length in that range has an answer. Past it, only lengths near multiples of 1024, powers of two and their 3/2 are recorded.

A length the check needs but the recording lacks is a FAIL that names the fix (`record.py --extend --lengths N`). It is never skipped silently.

## PR checks: a baseline, a plan and known cases

A check against the recording says whether a build is right in absolute terms. To review a PR you also need what it changed relative to its parent. The baseline is a file: the check directory a run of the parent left (`plan.json`, `verdicts.jsonl` with every answer's token IDs, `summary.json`). Only the candidate is served.

```
# On the parent (e.g. master after a kernel change merged), once; run by hand, GPU replays are not in CI
python3 tools/gate/check.py --url ... --record ref.json.gz --out base/ --tier fast --max-seqs 8 --slots 32 --rows 8 \
    --known tools/gate/known/<model>.json --manifest parent.json
# The PR: the same plan, plus what its manifest adds; --learn writes its integers into the known file (commit it)
python3 tools/gate/check.py --url ... --record ref.json.gz --out pr/ --tier fast --max-seqs 8 --slots 32 --rows 8 \
    --known tools/gate/known/<model>.json --learn --manifest candidate.json --plan base/plan.json
python3 tools/gate/compare.py --base base/ --cand pr/ --known tools/gate/known/<model>.json [--retain] [--accept KEY ...] [--rev REV]
```

`compare.py` pairs each request by the plan step it was sent in (by the step's content, so steps a candidate adds don't shift the others), its slot in that step and its occurrence. It relates each one to the baseline:

| Relation | Baseline | Candidate |
|---|---|---|
| `new` | passed, or did not serve it | FAIL |
| `changed` | FAIL | FAIL with another answer (or no answer) |
| `unchanged` | FAIL | FAIL with the same token IDs |
| `resolved` | FAIL | passed |
| `untested` | served it | did not, or the other way round (and passed) |

These relations are the report, and none of them excuses a FAIL. Every FAIL of the candidate's blocks (exit 1), including an `unchanged` one, except a **known difference**: a case in the known file that someone accepted with `--accept KEY`, `PHASE:KEY` or `PHASE:KEY@STEP.SLOT` (the form the report prints). Each accepted answer is printed. A case is one step and slot: an entry that the ladder sends in every batch size is accepted only in the batch where it failed, and the same wrong token in another batch is `new` and blocks. Accepting is a change to a committed file, so it gets reviewed like code. An accepted case matches by where the answer first leaves the recording and the token it takes there. A different tail after that point is reported, but does not block. The report lists every accepted case and how long it has been accepted. An accepted case that the candidate now passes also blocks until its acceptance is cleared (`--retain` clears it), so a later regression to the same wrong token is not let through.

`tools/gate/known/<model>.json` holds:
- `integers`: every integer any manifest of the model has named. It only grows, through `--learn`.
- `cases`: requests kept in every plan, each with its prompt's hash, the step it was sent in, when it was added and, when accepted, the divergence and IDs. `--retain` adds every request the candidate failed. A case outside the tier being checked is listed as skipped in `summary.json`.

`compare.py` refuses to compare (exit 2) when:
- the two checks differ in recording, model, shape (`--max-seqs`, `--slots`, chunk, `--rows`) or tier;
- the candidate was not checked on the baseline's plan;
- the known integers or cases the candidate used, or those in the `--known` file, lack any of the baseline's;
- the candidate has no verdict on a request of the baseline's (it stopped early: don't use `--fail-fast` for PR checks).

`check.py --known` without `--learn` refuses to run (exit 2) when the manifests name integers the known file lacks.

When a `changed` answer leaves the recording at the same position for the same token as the baseline's, with a different tail, the report says so.

## How answers are judged

### A different token

Only the first differing position counts. Everything after it in that answer is not compared.

- **Near-tie, passes:** the served token is among the recording's top 20 at that position and scores at most the position's near-tie bound below the recorded one.
- **FAIL:** it is outside the top 20, or further below than the bound.

The bound is `tie + (1 + budget) × slack`:
- `tie` is 1.5 × the widest near-tie gap the trusted build's own replays showed during calibration. The recording holds log-softmax values, not raw logits, so a "4 bf16 ULPs" rule cannot be applied directly. `tie` moves with calibration (0.375 after one calibration of the same build, 0.28 after another), and `summary.json` records the value a check used. Treat a catch that hinges on a gap between such values as calibration-dependent.
- `slack` is kept per (entry, position): how much of the recorded token's lead over the runner-up the replays took away, measured with the replay's own top 20. Some positions lead by 0.9 nats when served alone, yet the trusted build itself is down to a step or two in a large batch; judging those positions by the gap served alone gives false failures. Calibration runs the ladder over every pool prompt so all of them get measured. A position never measured has slack 0.

### The same token

The gate compares each position's chosen-token logprob with the recording's: the **drift**. It judges the mean over positions, never a single position's maximum, because bf16 logits between 16 and 32 step by 0.125, and one position jumping a step or two is normal.

- **Answers under load:** the mean drift may exceed `(1 + budget)` × the trusted build's own mean drift over the same phases under load by at most 3 standard errors (`--sigmas`).
- **Answers served alone:** a build with the recording's numerics reproduces them bit for bit. A build that changed its numerics may drift on average by `budget` × the trusted build's drift under load, i.e. as much as batching itself moves answers.
- **Each request under load with ≥ 8 tokens** is also judged on its own: its mean drift may reach 1.5 × (1 + budget) × the largest mean drift that request had in the replays. Replay values below 0.01 count as 0.01; a request never replayed uses the largest of all. Its margin is thin, so it is a backstop.
- The gate judges after every phase, so a drift FAIL also has a catch time.
- A phase with answers but no calibrated noise to hold them to is a FAIL, not a pass: calibrate on the tier you check with.

**Prefill numerics:** once they change at all (even ×1.003), drift for answers served alone steps up by about as much as load noise. Changes within 3% are buried in that step and cannot be told apart; this is bf16's resolution. So there is no checkable "legitimate" dose, and false positives are counted on the trusted build only.

### Whether the numerics changed: the candidate shows it

At the end of each phase, if at least 8 answers have been served alone and most reproduce the recording bit for bit, the candidate is taken to keep its numerics and is held to `--exact` from then on. Any near-tie or drift in an answer served alone is then a FAIL, including earlier answers that did not reproduce. Answers under load keep the budget, because the trusted build's own drift under load varies far more from run to run than one run's standard error suggests.

This way a bug that only one length or one state slot reaches is not averaged away among thousands of normal positions. Measured: the trusted build and the bugs that only hit particular states reproduce almost every answer served alone; any change to prefill or decode numerics, even ×1.003, reproduces almost none. There is nothing in between.

- `--exact` forces bit-for-bit judging.
- `--changed` declares an intentional numeric change: the candidate is always judged on the budget.

### Errors and missing logprobs

- A timeout, an HTTP error or a wrong length is a FAIL. The first timed-out request ends the check: the server is taken to be hung.
- A candidate that refuses logprobs with an HTTP 400 (kern-serve's pp / dp modes and speculative or widened plans, or a third-party endpoint) is compared by tokens only: near-ties use the recording's top 20, and drift is not judged. `summary.json` reports how many comparisons were `scored`.

`check.py` exits 0 when everything passed, 1 on a FAIL, and 2 when it judged nothing (a bad flag, an uncalibrated recording). `summary.json` also names the recording it was judged against (`record.sha256`, its number of calibrations, `tie`). Calibration refuses to save a run that had a FAIL, since every bound is a maximum over runs and would only widen.

## kern-serve's logprobs

`logprobs` / `top_logprobs` (up to 20) and `return_tokens_as_token_ids` work under the group scheduler (`KernScheduler`). The scores come from the logits buffer the draw reads. After the program runs, the asked rows are copied back, and the host computes log-softmax, the top k and the rank. The device program is the same as without logprobs.

The protocol finds the buffer by itself: the `[sequences, vocab]` float input of the call that writes the `tokens` output, which no later call writes, at any offset. For a manifest where it finds none, or a speculative or widened plan, the endpoint refuses logprobs with a 400. `prompt_logprobs` is always refused, because prefill computes lm_head only for the last row.

## Scoring the gate

`mutants.py` builds two sets of candidates from the trusted Qwen3.8-27B manifest:
- 11 historical bug classes (M01–M11);
- 6 doses of each attention's softmax scale (G-dec / G-pre ×1.003 … ×2.0), which show how small a numeric change the gate sees.

`score.py` serves each candidate with kern-serve, runs the check, and stops the server. It reports when the candidate was caught, in seconds from the server's start, weights included. A check that does not finish counts as caught.

```
python3 tools/gate/mutants.py qwen3.8-27b.json mutants/
python3 tools/gate/score.py --kern-serve target/release/kern-serve --kernels <cubins> --weights <ckpt> \
    --record ref.json.gz --out score/ --gpu 0 --max-seqs 128 --slots 258 --seeds 41 42 43 -- mutants/*.json qwen3.8-27b.json
```

Unit tests: `cd tools/gate && python3 test_gate.py`.

## Not done yet

- **A speculative candidate's flips are judged by token only.** Against a recording of ordinary decode, a speculative endpoint refuses logprobs, so a flip is measured with the recording's top 20 and drift is not judged. Whether a flip is a numeric difference or a verify bug can't be told this way. Accepted cases can only be retired once the speculative path is scored too (its verify rows compute the target's logits).

- **`--changed` has no known passing case.** The limit for answers served alone is the load noise, which has nothing to do with where a legitimate numeric change lands. Setting it needs a real one as reference: a merged kernel optimization that changed numerics, run before and after.
- **Noise is stored per phase, not per request.** A prompt repeats within a run, so positions are not independent and the standard error under load is optimistic. Paired by (phase, prompt), trusted-against-trusted across seeds stays within ±1.2 SE. The default budget of 1.0 leaves enough margin; store noise per entry before tightening it.
- **Bugs that reach only one length or one state slot can hide in a `--changed` build.** There their drift is averaged among thousands of normal positions, and only flips and the per-request bound can catch them.
