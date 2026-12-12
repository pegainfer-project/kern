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

With `--manifest`, every integer in the candidate's constants, launch arguments, grids and pack fields becomes a length and a batch size to try; most historical bugs sat at a hard-coded number.

The recording has to cover those lengths:
- Each integer (±1) in the manifests given to `record.py --manifest` gets an entry of its own, prefilled cold and judged as an answer served alone.
- Other lengths come from continuations. Each length entry generates 24 tokens, so "prompt + the first j answer tokens" is a prompt of length L+j, answered from position j on (at least 8 positions). These are judged as answers under load, because the recording decoded where the candidate prefills.
- An entry starts every 16 tokens up to a chunk plus a page, so any length in that range has an answer. Past it, only lengths near multiples of 1024, powers of two and their 3/2 are recorded.

A length the check needs but the recording lacks is a FAIL that names the fix (`record.py --extend --lengths N`). It is never skipped silently.

## How answers are judged

### A different token

Only the first differing position counts. Everything after it in that answer is not compared.

- **Near-tie, passes:** the served token is among the recording's top 20 at that position and scores at most the position's near-tie bound below the recorded one.
- **FAIL:** it is outside the top 20, or further below than the bound.

The bound is `tie + (1 + budget) × slack`:
- `tie` is 1.5 × the widest near-tie gap of a request that only one calibration run saw flip: what calibration's coverage missed. A request that flips in several runs is a known near-tie; where it flips moves with the prefix cache and the batch, so it carries 1.5 × its own widest gap at every position (`flips`), on top of each position's `slack`. The bound is a maximum over a few rare flips, so calibrate four or five times (about two minutes each) and report held-out checks over several seeds. After a single calibration, or when no flip is unique to one run, it is 1.5 × the widest gap of all. Recordings from before this rule (version 1) must be rerecorded. The recording holds log-softmax values, not raw logits, so a "4 bf16 ULPs" rule cannot be applied directly. `tie` moves with calibration (0.375 after one calibration of the same build, 0.28 after another), and `summary.json` records the value a check used. Treat a catch that hinges on a gap between such values as calibration-dependent.
- Each verdict in `verdicts.jsonl` records `batch`, how many requests were sent with it, and `own`, the candidate's own logprobs of the recorded token and of the token it picked at the first position they part (when it scores).
- `slack` is kept per (entry, position): how much of the recorded token's lead over the runner-up the replays took away, measured with the replay's own top 20. Some positions lead by 0.9 nats when served alone, yet the trusted build itself is down to a step or two in a large batch; judging those positions by the gap served alone gives false failures. Calibration sends every pool prompt at every ladder size: a flip is decided by the request and its batch size (kernels switch tiers at batch edges), so a prompt measured at one size says nothing about the next tier. A position never measured has slack 0.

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
- A candidate that refuses logprobs with an HTTP 400 (kern-serve's pp / dp modes and speculative or widened plans, or a third-party endpoint) is compared by tokens only: near-ties use the recording's top 20, and drift is not judged. `summary.json` reports how many comparisons were `scored`. An endpoint that scored some answers and then stops (kern-serve's greedy self-check, below, firing, say) is a FAIL of its own, at the first answer that came back without scores.

`check.py` exits 0 when everything passed, 1 on a FAIL, and 2 when it judged nothing (a bad flag, an uncalibrated recording). `summary.json` also names the recording it was judged against (`record.sha256`, its number of calibrations, `tie`). Calibration refuses to save a run that had a FAIL, since every bound is a maximum over runs and would only widen.

## kern-serve's logprobs

`logprobs` / `top_logprobs` (up to 20) and `return_tokens_as_token_ids` work under the group scheduler (`KernScheduler`). The scores come from the logits buffer the draw reads. After the program runs, the asked rows are copied back, and the host computes log-softmax, the top k and the rank. The device program is the same as without logprobs.

The protocol finds the buffer by itself: the `[sequences, vocab]` float input of the call that writes the `tokens` output, which no later call writes, at any offset. `vocab` is the rows of the table the tokens' domain `index_into`s. A manifest that names no table (Inkling-2-Mini, Kimi-K3) has the buffer found by shape: the one such float input whose rows are wider than the domain's `max`. A domain without a constant `max` gets no guess. A guess can be wrong, so on every greedy request with logprobs the drawn token must score highest in its row (ties allowed). If it does not, the request fails with an error, and from then on the server refuses logprobs: every request still asking for them fails, and new ones get a 400. The check proves the argmax only. A monotone transform fused into the draw (a softcap, a temperature) keeps the order, so scores taken before it pass the check with the wrong scale. For a manifest where it finds none, or a speculative or widened plan, the endpoint refuses logprobs with a 400. `prompt_logprobs` is always refused, because prefill computes lm_head only for the last row.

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

- **`--changed` has no known passing case.** The limit for answers served alone is the load noise, which has nothing to do with where a legitimate numeric change lands. Setting it needs a real one as reference: a merged kernel optimization that changed numerics, run before and after.
- **Noise is stored per phase, not per request.** A prompt repeats within a run, so positions are not independent and the standard error under load is optimistic. Paired by (phase, prompt), trusted-against-trusted across seeds stays within ±1.2 SE. The default budget of 1.0 leaves enough margin; store noise per entry before tightening it.
- **Bugs that reach only one length or one state slot can hide in a `--changed` build.** There their drift is averaged among thousands of normal positions, and only flips and the per-request bound can catch them.
