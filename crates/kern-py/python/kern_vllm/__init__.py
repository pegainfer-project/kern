"""A kern manifest as a vLLM model.

vLLM keeps everything it owns: the scheduler, the block pool and the KV
cache memory, the input buffers, the CUDA graphs, sampling. kern replaces
the model: its forward is one or more programs of a manifest whose states
are host states, bound to the pages vLLM allocated for each layer.

    pip install kern-llm
    KERN_MANIFEST=<manifest.json> KERN_KERNELS=<cubin dir> \\
      vllm serve <checkpoint> --hf-overrides '{"architectures": ["KernForCausalLM"]}' ...

The manifest (kern-qwen38's `qwen38_vllm.py` writes one) follows a small contract,
see `model.py`: host states `kv.l<i>` / `gdn.l<i>` per layer, programs
`prefill` (up to `batch.groups` sequences), `decode` (one row per sequence)
and `head`.

With `KERN_TRACE_DIR=<dir>` every kernel the model's process runs is kept
under that directory, in `dp=<i>` for data-parallel replica `i`, named by
the manifest call that launched it, in the files kern-serve's
`--trace-dir` writes (`kern.trace`). vLLM calls `register` in every
process, a worker before it makes its CUDA context, which is where the
tracer has to start. vLLM does not catch what `register` raises, and
processes that never load the model call it too, so the tracer that cannot
start here says nothing; the model asks for it again before it loads, and
then stops the server with the reason.
"""
import os


def register() -> None:
    from vllm import ModelRegistry

    if "KernForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("KernForCausalLM", "kern_vllm.model:KernForCausalLM")
    if os.environ.get("KERN_TRACE_DIR"):
        from kern import trace

        try:
            trace.start()
        except RuntimeError:
            pass
