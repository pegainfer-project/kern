# Running a kern manifest as an SGLang model

## Summary

A kern manifest can now run as the model inside an unmodified SGLang
nightly, loaded through a plugin, the way [vllm.md](vllm.md) does it for
vLLM. SGLang keeps everything outside the forward pass: scheduling, the
radix cache, the KV and recurrent-state pools, CUDA graphs, sampling and the
API. kern runs the forward pass on the tensors SGLang allocates.

```bash
pip install kern-llm
hf download Pegainfer/kern-qwen38-sm103 --local-dir kern-qwen38
KERN_MANIFEST=kern-qwen38/manifests/qwen3.8-27b-rsi-sglang.json KERN_KERNELS=kern-qwen38/cubins \
sglang serve --model-path Qwen/Qwen3.8-27B \
  --page-size 64 --attention-backend trtllm_mha --mamba-radix-cache-strategy extra_buffer \
  --disable-prefill-cuda-graph --max-running-requests 128 --cuda-graph-max-bs-decode 128 \
  --chunked-prefill-size 8192
```

There is no architecture override. The plugin registers kern's model class
under the checkpoint's own architecture name, `Qwen3_5ForConditionalGeneration`,
so SGLang still treats the model as what it is (pool layout, cache policy,
defaults) and only the class that runs the forward changes. It does nothing
unless `KERN_MANIFEST` is set. The page size and attention backend are set
explicitly because kern's attention kernels are TRT-LLM-gen's on 64-token
pages.

The manifest above is the one the [vLLM optimization loop](vllm-rsi-example.md)
ended with, rewritten for SGLang's memory. Nothing the loop optimized was
specific to vLLM: the base manifest it produced is the input to both
transforms.

State as of 2026-10-05, Qwen3.8-27B on one GB300, SGLang nightly `f70e8c68`:

- **Correct, prefix cache on.** `kern test` of the SGLang manifest against
  its vLLM twin is bit-identical at every span. Greedy output inside SGLang
  equals `kern run` for 48 of 48 tokens, and a request answered from cached
  GDN snapshots matches the same request computed cold.
- **Ahead on agent traffic.** In an hour of AgentX replay, SGLang + kern
  served 10.5% more requests and 7% more output tokens than SGLang running
  its own model with the same flags. Numbers are in [Results](#results).
- **Multi-rank.** Kimi-K3's 93-layer decode runs at TP8 / DCP8 over two
  4-GPU nodes, one kern rank per SGLang TP rank, and decodes 10–19% faster
  per step than SGLang's own K3 forward with the same flags
  ([Multi-rank: Kimi-K3 decode](#multi-rank-kimi-k3-decode)).
- **Scope.** Mixed chunks off. The adapter reads a small named contract
  from the manifest (see [Limits](#limits)).

The rest of this note explains what SGLang's model interface gives an
external runtime and where it differs from vLLM's, then what kern needed on
its side.

## How SGLang hosts it

SGLang's runner, like vLLM's, needs only a forward function from the model.
Three things differ from vLLM, and each decides part of the adapter. Source
excerpts are from SGLang `f70e8c68`, trimmed.

### 1. A plugin can replace a model class

`load_plugins()` runs every entry point in the group `sglang.srt.plugins` in
every process before the model loads (`srt/plugins/__init__.py`). A plugin
function can do anything; kern's puts its class into the model registry
under the checkpoint's architecture:

```python
# crates/kern-py/python/kern_sglang/__init__.py
def register() -> None:
    if not os.environ.get("KERN_MANIFEST"):
        return
    ModelRegistry.models[ARCHITECTURE] = KernForCausalLM
```

SGLang then builds the class with the HF config and calls
`forward(input_ids, positions, forward_batch)` every step. The batch's
lengths are on the host as `*_cpu` lists and its ids on the device. The
overlap scheduler runs the forward one step ahead on its own stream, so the
forward may read only the `*_cpu` fields on the host, never a device tensor.

### 2. Memory comes from the config, not from the model

vLLM asks every layer of the model for a cache spec, so the vLLM plugin's
stub layers declare kern's layout and vLLM allocates it. SGLang never asks
the model. It recognizes a hybrid GDN model by its config class and builds
the pools itself:

```python
# srt/configs/hybrid_arch.py
def hybrid_gdn_config(model_config: ModelConfig):
    config = model_config.hf_config.get_text_config()
    if isinstance(config, Qwen3NextConfig | Qwen3_5Config | Qwen3_5MoeConfig | ...):
        return config
    return None
```

For Qwen3.8 that gives a `HybridLinearKVPool` (16 full-attention layers) and
a `MambaPool` (48 GDN layers). A stub model that computes nothing, run in the
nightly with `--page-size 64`, dumped every tensor's shape and strides:

| tensor | per layer | layout | indexed by |
|---|---|---|---|
| K, V | two separate arrays | `[tokens, 4, 256]` bf16 | token slot; page = slot / 64 |
| conv | `[slots, 10240, 3]` bf16 | dim-major: the transpose of kern's `[3][10240]` | mamba slot (0 is a dummy) |
| ssm | `[slots, 48, 128, 128]` f32 | as kern's | the same slot |

The model class cannot change any of this, and several of SGLang's defaults
(page size, the mamba cache policy) key on the architecture name. So the
plugin keeps the name, and kern adapts to SGLang's tensors instead.

### 3. Prefix caching asks the model for snapshots

vLLM's align mode keeps one state page per block and copies state across
blocks itself; the model always runs on one page. SGLang's `extra_buffer`
mode, the only one that works with 64-token pages, splits the job between
the runner and the model.

Restoring is the runner's. Before an extend step it copies a cached state
into the request's working slot, and zeroes fresh slots:

```python
# srt/model_executor/model_runner.py
def _maybe_execute_deferred_mamba_cow_and_clear(self, forward_batch):
    if forward_batch.mamba_clear_indices is not None and len(...) > 0:
        pool.mamba_pool.clear_slots(pool.translate_mamba_indices(forward_batch.mamba_clear_indices))
    if forward_batch.mamba_cow_src_indices is not None and len(...) > 0:
        pool.copy_mamba_state(src, dst)
```

Saving is the model's. In an extend, the scheduler names per request a
position (64-aligned from the cached prefix) and a track slot, and the state
after that position must end up in the track slot. In a decode, every
request whose length crosses the 256-token track interval must have its
slot copied to its track slot. SGLang's own GDN backend does the decode copy
in one masked launch over all layers, which also runs inside a CUDA graph:

```python
# srt/layers/attention/hybrid_linear_attn_backend.py
track_mamba_states_all_layers(
    conv_pool, ssm_pool, cache_indices,
    forward_batch.mamba_track_mask,                  # which rows crossed the interval
    self.forward_metadata.mamba_track_indices,       # their track slots
    forward_batch.batch_size, ...)
```

Nothing checks either snapshot. A missing one is only seen when a later
request restores garbage from it, which is why the prefix-cache gate below
compares cached requests with cold ones.

SGLang's decode CUDA graph captures the whole `model.forward`, logits
included, so kern's launches join it through `enqueue_after`'s events as
they join vLLM's. Its prefill graph captures only a submodule with
`.layers` and is turned off.

## What kern needed

No change to the runtime or the manifest schema. Everything is a manifest
transform, a plugin, and layout builds of existing kernels.

### The manifest transform: `qwen38_sglang.py`

The transform lives with the model (kern-qwen38, `sm103/tools/`). Like
`qwen38_vllm.py`, it is a pure function of a base manifest, and
it shares the vLLM transform's program changes (programs stop at the hidden
states, `decode` runs at SGLang's width, logits come from a separate
`head` program). It takes either base: the model's `qwen3.8-27b.json`, or the
manifest the vLLM loop ended with. The memory changes:

- **States.** Four host states per layer instead of one: `k.l<L>` and
  `v.l<L>` as `[0, 64, 4, 256]` over SGLang's token arrays read as pages,
  `conv.l<L>` as `[0, 10240, 3]`, `ssm.l<L>` as `[0, 48, 128, 128]`.
- **Strides.** Rewritten launch by launch, keyed by the kernel it runs and
  checked against the base's value: the K and V tensormaps of both
  TRT-LLM-gen attention kernels, `attn_prep`'s KV strides, the GDN line
  strides (61,440 B for conv, 3,145,728 B for ssm, offset 0).
- **Tables.** Conv and ssm differ in layout, so each gets its own line table
  (`gdn.conv_index`, `gdn.ssm_index`) over the same slot ids.
- **Conv kernels.** Every kernel that touches the conv state reads it
  through a `CONV_AT` macro, which `-DCONV_DIM_MAJOR` switches to SGLang's
  layout. The fused decode kernel (conv and step in one launch) also takes
  the conv state as its own array then. Without the flag each builds to the
  same bytes as before; with it they are the `*_dm` modules, pinned by sha.
  The sources live with the cubins in the artifact repo, not here.

The generated manifests, the `*_dm` cubins and their sources are in the HF
repo [`Pegainfer/kern-qwen38-sm103`](https://huggingface.co/Pegainfer/kern-qwen38-sm103):
`qwen3.8-27b-sglang.json` from the examples base, `qwen3.8-27b-rsi-sglang.json`
from the loop's, next to its vLLM twin `qwen3.8-27b-rsi-vllm.json`.

### The plugin: `kern_sglang`

The model class does five things:

1. **Loads** the runtime in its constructor, inside SGLang's weight-loading
   window. SGLang measures free memory after loading to size its pools, so
   kern's weights (53.7 GB) are counted.
2. **Binds** in `prepare_before_cuda_graph_capture`, which SGLang calls once
   the pools exist and before any warmup forward, and again whenever the
   pools move: each host state gets its tensor from the runner's pools, then
   the manifest's `once` programs run. The hook runs outside any forward
   context, so the pools are read off the runner, not the context.
3. **Runs a decode step** as one `decode` over SGLang's padded batch.
   The page table is `req_to_token[:, ::64] / 64`; the slot ids come from
   the GDN backend's metadata, with padded rows at -1, which the kernels
   skip. After it, `track_mamba_states_all_layers` saves the decode
   snapshots, inside the graph.
4. **Splits an extend step** on the host's lengths: one-token rows go
   through `decode`, every longer row through its own `prefill`. A row
   with a snapshot position is two `prefill` calls cut there, with the copy
   to the track slot in between.
5. **Computes logits** through SGLang's `LogitsProcessor`, with kern's `head`
   program as the lm_head, so pruning, logprobs and hidden-state capture
   stay SGLang's.

SGLang still builds its attention and GDN metadata every step. The plugin
reads the slot ids from it and ignores the rest.

## Results

2026-10-05, tray04, one GB300 per server, SGLang nightly `f70e8c68`. Two
servers ran side by side:

- **SGLang + kern**: the plugin and the launch command at the top.
- **SGLang**: SGLang's own Qwen3.8 model with the same flags
  (`--page-size 64 --attention-backend trtllm_mha
  --mamba-radix-cache-strategy extra_buffer`). Attention runs the same
  TRT-LLM-gen kernels as kern's; GDN, gemms and the small ops are SGLang's.

Both use `--max-running-requests 128 --chunked-prefill-size 8192
--mem-fraction-static 0.85`.

### Correctness

On the loop's manifest (`qwen3.8-27b-rsi-sglang.json`):

- **Against its vLLM twin.** `kern test` replays the vLLM manifest's spans
  on the SGLang one: bit-identical at every span and in the logits. The
  layouts differ; the arithmetic does not.
- **Inside SGLang against `kern run`.** A 38-token prose prompt, 48 greedy
  tokens: identical.
- **Prefix cache.** Each case is compared with the same request after
  `/flush_cache`:
  - a snapshot taken in a prefill (192 of 345 tokens cached): 64 tokens identical;
  - snapshots taken in a 300-token decode (512 of 645 cached): 64 tokens identical;
  - 8 prompts at once, then 8 continuations (128 cached each): 6 identical,
    2 diverge at steps where the cold run's top two logprobs are equal.

The examples-base manifest passed the same gates with two differences. Its
greedy output follows `kern run` for 3 tokens: at the 4th, `kern run`'s own
top two are an exact tie, and the two runs take different sides. Its two
concurrent divergences are at top-1/top-2 margins of 0.125.

### AgentX, one hour

Each server was driven by the aiperf command of
[the vLLM RSI write-up](vllm-rsi-example.md#results) (AgentX replay,
concurrency 24, 3600 s, the same seed). Every server also ran with
`--served-model-name qwen38 --enable-cache-report --enable-metrics`.

| | SGLang | SGLang + kern |
|---|---|---|
| requests in 1 h (0 errors) | 970 | **1072** |
| output tok/s | 217.8 | **233.0** |
| ITL p50 / p99 ms | 26.8 / **146.4** | **25.2** / 179.5 |
| TTFT p50 / p99 ms | **548** / 59053 | 649 / **48720** |
| request latency p50 ms | 17418 | **16306** |
| prompt-cache hit | 74.0% | 72.1% |

A second SGLang + kern hour served 1070 requests at 235.2 tok/s (ITL p50
24.5 ms), so the column repeats within 1%.

- **kern served 10.5% more requests** and 7.0% more output tokens, with
  ITL p50 6% lower. Attention is the same kernel on both sides, so the
  difference is the rest of the step: kern's GDN, gemm and fused small ops
  against SGLang's. ITL p99 is worse (180 vs 146 ms) for the reason it is
  under vLLM: an extend step runs one eager `prefill` call per request.
- **Against vLLM.** The same manifest inside vLLM served 1528 requests in
  the loop's hour (on another tray, vLLM at 0.92 memory), with 93% of prompt
  tokens cached. Here both SGLang servers cache 72–74%, so the gap is in
  how SGLang's cache holds up under this traffic, not in kern. Not yet
  profiled.

### Multi-rank: Kimi-K3 decode

2026-10-13, two 4-GPU GB300 nodes over MNNVL, SGLang nightly `e6072935`
(torch 2.14.1). The manifest is kern-k3-pp-prefill's 93-layer D
(`gen_stage.py --layers 93 --tp 8 --experts 896 --max-ctx 327680 --seqs 64
--peer-ar`) moved onto SGLang's pools by its `k3_sglang.py`: the MLA latent
as 64-row pages over SGLang's token rows, a KDA layer's recurrent state and
conv window as SGLang's own ssm and conv arrays. The only kernel that
changes is `kda_core`, built to read the window in SGLang's
`[slot][tap][q | k | v]` order and to skip padded rows; it is bit-identical
to the D build on the same inputs. SGLang runs `--tp-size 8 --dcp-size 8
--nnodes 2`, page 64, bf16 KV, f32 KDA state, radix cache off,
`--max-running-requests 64`, decode graphs up to 64 rows;
and `--load-format dummy` (kern reads its slices from files in under 2
minutes).

- **Bind.** Every rank binds 162 host states (24 MLA, 69 × ssm and conv)
  against SGLang's pools. Eager steps with `KERN_CHECK_ERRORS=1` end with
  every error word 0. Each rank's `head` writes its slice of the vocab, and
  SGLang's logits processor gathers the slices over the TP group.
- **Agreement.** On a unified server (one-token prompts are a one-row
  extend, which runs as `decode` into a slot SGLang hands out zeroed),
  the vLLM gate's 64 prompts × 32 greedy tokens, twice per mode. Reruns
  agree on 20–21 of 64 requests and eager against graph on 18, every split
  at a top-1/top-2 margin ≤ 0.87 (median 0.07–0.15); 149 of the 256
  requests match one of the four vLLM-hosted runs token for token, and at
  equal batch shapes the margins are the same digits. The prompt behind the
  0.87 split flips three ways under vLLM too.
- **Decode A/B** against SGLang's own Kimi-K3 forward, same image and flags,
  as a fake-transfer decode server (`--disaggregation-mode decode
  --disaggregation-transfer-backend fake`: no prefill, the cache and the
  recurrent state are whatever the pools hold), each point one closed batch
  of 256 tokens a request. TPOT p50 in ms, kern / the better of SGLang's
  MegaMoE EP8 (production) and MoE-TP: 1 × 8k 11.62 / 14.39 (TP), 8 × 8k
  15.98 / 18.72 (TP), 32 × 8k 25.44 / 28.40 (TP; one ~0.4 s host stall in
  kern's batch, 24.0 without it), 64 × 8k 30.45 / 35.32 (EP), 32 × 32k
  23.40 / 29.05 (TP). kern's own step is within 1 ms of its step inside
  vLLM; SGLang's K3 is slower than vLLM's (MoE-TP 14.39 against 9.98 at one
  row), so the 27% kern lost at one row under vLLM is a 19% win here.

Scripts, logs and the gate and A/B tables:
`~/bench_results/2026-10-13-kern-sglang-k3-ab`.

## Tracing

With `KERN_TRACE_DIR` set, the plugin keeps every kernel the model's process
runs, stamped by the GPU itself (CUPTI's hardware event system,
[runtime.md](runtime.md) "Tracing"), in the Parquet files kern-serve's
`--trace-dir` writes ([serve.md](serve.md) "Tracing"): per rank and quarter
hour, a `kernels` file with one row per kernel and a `steps` file with one
row per program issue.

```bash
# libcupti 13.3 or newer, as the first libcupti.so on the library path (SGLang's image has 13.0 there); 13.4 is what was measured
pip install --no-deps --target /opt/cupti 'nvidia-cuda-cupti==13.4.*'
ln -s libcupti.so.13 /opt/cupti/nvidia/cu13/lib/libcupti.so
export LD_LIBRARY_PATH=/opt/cupti/nvidia/cu13/lib:$LD_LIBRARY_PATH

KERN_TRACE_DIR=/var/kern-trace KERN_MANIFEST=... sglang serve ...
touch /var/kern-trace/rotate    # close the files being written, to read them now
```

- **A prefill** is one eager `prefill` step per request, each kernel under
  the label of the manifest call that launched it.
- **A decode step** is SGLang's CUDA graph, which SGLang replays without
  calling the model. While SGLang captures, the runtime keeps which call
  added each kernel node; torch's graph hooks tell it when a graph is
  launched (`kern.trace`). Every replay is then one `decode` step and
  one `head` step, numbered in a row, `graph` true, with the kernels and
  labels of the same programs run eagerly.
- **SGLang's own kernels** are rows with a null `seq`: sampling, the
  metadata it updates per step, and the nodes it captures into the decode
  graph beside kern's (the attention metadata update, the recurrent-state
  tracking, a few elementwise ops).
- **Whether to believe a file** is in its metadata: `kern.hes` says the GPU
  stamped the kernels, `kern.dropped_records` how many records were lost.

The tracer starts in `register()`, which SGLang calls in every process
before it loads the model: the hardware event system is chosen before a
process's first CUDA context. A tracer that cannot start (an older
libcupti) stops the server at model load with its reason, instead of
serving untraced. A pair of files is readable once closed, at the quarter
hour or when `<dir>/rotate` is touched; a kernel reaches the files up to
about a second after it ran, so touch it a moment after the work of
interest. SGLang ends its scheduler process with a signal, so the pair
being written is lost unless it is rotated first; a process that exits by
itself (an offline engine, a script) closes its files as it exits.

With `--dp-size` above one, every replica is a group of its own running
the same manifest, so each writes under `<dir>/dp=<i>` and `rank` stays the
rank within its group. Each replica watches its own `rotate`:
`for d in <dir>/dp=*; do touch "$d/rotate"; done` closes them all.

A step the model enqueues has its `kv`: the plugin writes `seq_lens`
through a region, which the runtime does not see, so it tells the runtime
the call's summed lengths (`Runtime.tell_kv`, DCP-local, from
`ForwardBatch.seq_lens_cpu`). A decode graph SGLang replays without
calling the model, and nothing of the plugin's runs before the replay with
the batch's lengths, so a graph step's `kv` is null.

**Measured** (2026-11-10, one GB300, Qwen3.8-27B, SGLang nightly `f70e8c68`,
the launch command at the top). 384 requests of 2048 prompt tokens and 256
output tokens at 32 concurrent, twice per server with other prompts the
second time; a fresh server per arm, off / on / off / on, the same libcupti
13.4.92 on the path in every arm:

| | output tok/s, first load | second load | e2e p50 |
|---|---|---|---|
| tracer off | 1432.1, 1430.2 | 1447.2, 1448.3 | 5594–5601 ms |
| tracer on | 1425.3, 1424.0 | 1445.3, 1441.2 | 5619–5623 ms |
| on / off | 0.9955 | 0.9969 | |

A traced server kept 5.22 million kernels in 196 s (26.7 thousand a second)
in 22.5–23.1 MB (4.3–4.4 bytes a kernel), with HES on and no record
dropped. 99.0% of the kernel time is in a step: 768 `prefill` steps, and
6,153 launches of the decode graph, each one `decode` step and one
`head` step, whose 4,144,242 kernels all carry the label they have when the
same program runs eagerly at the same var values, in the same order. The
1.0% no step claims (260 thousand kernels, 1.43 s) is SGLang's own. One of
the two traced servers crossed a quarter hour and rotated by itself. A
server started with the image's libcupti 13.0 did not come up, and said
why. Scripts and results: `~/bench_results/2026-11-10-sglang-hes`.

**Measured on a group** (2026-11-10, two trays of 4 GB300, Kimi-K3.1-Pro's D
at TP8 / DCP8 in SGLang `afcd7d6b4`, whose image already has libcupti 13.4
first on the path). Closed batches of one-token prompts, 256 output tokens
each, twice per server; a fresh server per arm, off / on / off / on. The
step is SGLang's own decode log, running requests over generation
throughput:

| running requests | 1 | 32 | 64 | 128 |
|---|---|---|---|---|
| tracer off, ms a step | 9.60, 9.59 | 20.98, 21.01 | 27.55, 27.60 | 36.15, 36.14 |
| tracer on | 9.58, 9.58 | 20.94, 20.99 | 27.60, 27.60 | 36.13, 36.16 |

- **Every rank records for itself.** The eight ranks each wrote a
  `rank=<q>` directory with HES on and no record dropped: 36.6 million
  kernels in 171 MB over a server's 12 minutes (4.7 bytes a kernel), each
  rank rotating at the quarter hour on its own.
- **A graph step has its eager kernels under every call, not in eager
  order.** Each rank traced 3,153 launches of the decode graph as one
  `decode` step (1,286 to 1,446 kernels, by batch) and one `head`
  step. In all 50,448 of them every call has the kernels it has when the
  program runs eagerly at the same var values, and none is unnamed. K3.1's
  D runs its indexer beside its attention, and a replayed graph interleaves
  two lanes differently than an eager run does (as two eager runs do
  between themselves), so a step's rows are compared per call. 98.1% of
  the kernel time is in a step; the rest is SGLang's (the logits' gather
  over NCCL, the attention metadata, sampling).
- **An eager step pays per call, a graph step per launch.** The step that
  admits a request on a unified server is `decode` issued eagerly,
  1,354 calls each tagged by itself: 16.9 ms untraced, 18.2 to 18.4 ms
  traced (200 requests one at a time, twice per arm), about 1 µs a call.
  Output tokens were the same in every pair of arms wherever SGLang
  admitted the batch in the same pieces; where the pieces differ they
  differ between two untraced servers too.
- **Behind a prefill tier a traced D costs nothing measurable.** The same
  D as the decode tier of SGLang's P/D (SGLang's own prefill at TP8 on two
  more trays, Mooncake over NVLink, SGLang's router), under AgentX's replay
  of its 256k corpus at 4 concurrent sessions for 900 s, one traced server
  and then one untraced. D's step at 1 / 2 / 3 / 4 running requests is
  9.87 / 10.36 / 11.31 / 11.31 ms traced and 9.83 / 10.35 / 11.28 /
  11.29 ms untraced; the gap between output tokens is 11.28 and 11.22 ms
  at p50, TTFT 447 and 454 ms. The prefix hit is 93.0% and 92.8%, within
  1.3 points of an infinite cache both times. Every step D ran while
  serving was a graph step, 147,572 a rank: its eager steps are SGLang's
  warmups before each capture, so no step there pays per call. The traced
  server kept 792 million kernels in 2.83 GB (3.6 bytes a kernel), none
  dropped, 99.2% of the kernel time in a step.
- **A launch that stalls midway keeps its kernels.** In that run one rank
  compiled a Triton kernel at serving time for 9.7 s while the other seven
  sat in the decode graph's first kernel that waits on a peer. CUPTI
  delivers a launch's correlation record behind its kernel records, so
  the four kernels already done arrived long before their tag, and the
  tracer gave them up as SGLang's own. A graph's kernel now waits while a
  graph issued has no tag yet. Starving one node of CPU under load stalls
  every launch on the other the same way: before the change 8 steps came
  out four kernels short, after it none of 50,448.
- **Volume.** A decode rank at full duty writes 35 thousand rows a second
  at 157 running requests and 139 thousand at one: 14 to 55 GB a day, and
  32 GB under the replay above. Reducing a rank's file to a row per shape
  and call is issue #130.

Scripts and results: `~/bench_results/2026-11-10-sglang-hes-k31`.

Not traced yet: `kv` is null in the steps (under a host the sequence
lengths are the host's, written through `region`); SGLang's breakable /
deduplicated graph backend (`SGLANG_USE_BREAKABLE_CUDA_GRAPH`) launches its
graphs through cuda-python instead of `torch.cuda.CUDAGraph`, so its decode
steps would be rows no step claims.

## Limits

- **One program call per prefill request**, as under vLLM; a request with a
  snapshot position costs one more. An extend step with several new
  requests reads every weight once per request, where SGLang runs the batch
  in one pass. A ragged program over a whole extend step is not written.
- **Mixed chunks off.** With `--enable-mixed-chunk`, decode rows ride in
  extend steps, and their decode snapshots are not taken.
- **Prefix-cache hit below vLLM's** on AgentX (72% vs 93%), for SGLang's own
  model as well.
- **A decode-only manifest** (K3's D) takes no prompt longer than one token
  on a unified server; its prompts reach the cache through SGLang's P/D.
  Its batch is capped at the manifest's 64 rows.
- **SGLang internals.** The plugin reads the pools, the GDN backend's
  metadata and `track_mamba_states_all_layers` from SGLang's modules, so an
  SGLang bump is checked against the stub probe and the gates above.
- **Named contract.** As under vLLM, the adapter finds inputs and programs
  by name, documented at the top of `crates/kern-py/python/kern_sglang/model.py`.
  Another model needs a transform that produces the same contract.
