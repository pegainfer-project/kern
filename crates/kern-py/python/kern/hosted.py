"""The memory layout a serving engine gives a manifest, and what a hosted
manifest must satisfy.

A hosted manifest does not own its KV cache: the engine allocates one pool and
hands every layer a view of it. This module is the part of that contract that
is the same for every model -- how the engine's hybrid page is derived from
the kernels' block size and the model's state size, the per-layer shapes and
strides that follow from it, and the checks a manifest must pass before a
plugin may trust it.

What stays with the model: which layers are attention and which are recurrent,
the kernels' offset and stride arguments, the state ABI, and where the program
stops (hidden states) and the head starts.

    from kern.hosted import hybrid_page, check_manifest
    page = hybrid_page(kernel_block=64, kv_heads=4, head_dim=256,
                       elem_bytes=2, state_bytes=1_634_304)
    page.manager_tokens          # 448
    page.page_bytes              # 1_835_008
    page.kv_host_state()         # {'dtype': 'bf16', 'shape': [0, 4, 64, 512], ...}
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class HybridPage:
    """One page of the engine's shared pool, in the size the kernels see."""

    kernel_block: int
    manager_tokens: int
    page_bytes: int
    attn_page_1_token: int
    kv_block_elems: int
    kv_token_elems: int
    kv_head_elems: int
    state_bytes: int

    def kv_host_state(self, dtype: str, kv_heads: int, head_dim: int) -> dict:
        """The `host` declaration of one attention layer: k | v inside C."""
        return {
            "dtype": dtype,
            "shape": [0, kv_heads, self.kernel_block, 2 * head_dim],
            "strides": [self.kv_block_elems, self.kv_head_elems, self.kv_token_elems, 1],
        }

    def state_host_state(self) -> dict:
        """The `host` declaration of one recurrent layer's state page."""
        return {"dtype": "u8", "shape": [0, self.state_bytes], "strides": [self.page_bytes, 1]}

    def v_offset_bytes(self, head_dim: int, elem_bytes: int) -> int:
        """Where V starts inside one (token, head) of the k | v packing."""
        return head_dim * elem_bytes


def hybrid_page(kernel_block: int, kv_heads: int, head_dim: int, elem_bytes: int,
                state_bytes: int) -> HybridPage:
    """The engine's page for a hybrid attention/recurrent model.

    The engine raises the attention block until one page covers the recurrent
    state page and is a multiple of the kernels' block; this is the same
    arithmetic, so a manifest can be generated against it instead of measured.
    """
    attn_page_1_token = kv_heads * 2 * head_dim * elem_bytes
    kernel_page = kernel_block * attn_page_1_token
    manager_tokens = kernel_block * -(-state_bytes // kernel_page)
    return HybridPage(
        kernel_block=kernel_block,
        manager_tokens=manager_tokens,
        page_bytes=manager_tokens * attn_page_1_token,
        attn_page_1_token=attn_page_1_token,
        kv_block_elems=kernel_block * kv_heads * 2 * head_dim,
        kv_token_elems=kv_heads * 2 * head_dim,
        kv_head_elems=2 * head_dim,
        state_bytes=state_bytes,
    )


def tokens_per_state_page(page: HybridPage) -> int:
    """How many tokens of context one recurrent state page covers.

    The engine's own `mamba_block_size` is *not* this number: it is the
    prefix-cache checkpoint granularity and defaults to the model's maximum
    length. A plugin that reads it as a page size gets page 0 for the whole
    sequence, which is only right while the state lives in one page.
    """
    return page.page_bytes // page.attn_page_1_token


def check_manifest(m: dict) -> list[str]:
    """What a hosted manifest must satisfy on its own terms.

    Returns a list of problems; empty means the widths and buffers agree with
    what the programs declare, so a plugin may take its widths from them.
    """
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    def integer(value):
        if isinstance(value, str):
            value = m.get("constants", {}).get(value)
        return value if type(value) is int else None

    if m.get("schema_version") != 7:
        problems.append(f"schema_version {m.get('schema_version')} != 7")

    progs = m.get("programs", {})
    dec = progs.get("decode", {}).get("batch")
    pre_program = progs.get("prefill")
    pre = pre_program.get("batch") if pre_program is not None else None
    head = progs.get("head", {}).get("batch") if "head" in progs else None
    seqs_value = (m.get("vars", {}).get("seqs") or {}).get("max")
    seqs = integer(seqs_value)
    dec_groups = integer(dec.get("groups")) if dec else None
    dec_rows = integer(dec.get("rows")) if dec else None
    pre_groups = integer(pre.get("groups")) if pre else None
    head_groups = integer(head.get("groups", 1)) if head else None

    if not dec:
        problems.append("no `decode` program with a batch")
    else:
        need(dec_rows == 1, f"decode rows {dec.get('rows')} != 1")
        need(dec_groups is not None and dec_groups >= 1, f"decode groups {dec.get('groups')} < 1")
        need(seqs is not None and dec_groups is not None and seqs >= dec_groups,
             f"vars.seqs.max {seqs_value} must cover decode.groups {dec.get('groups')}")

    if pre_program is not None and pre is None:
        problems.append("`prefill` program has no `batch`")
    if pre is not None:
        need(pre.get("rows") == "tokens", f"prefill rows {pre.get('rows')} != 'tokens'")
        need(pre_groups is not None and pre_groups >= 1, f"prefill groups {pre.get('groups')} < 1")
        need(seqs is not None and pre_groups is not None and seqs >= pre_groups,
             f"vars.seqs.max {seqs_value} must cover prefill.groups {pre.get('groups')}")

    if head is not None:
        need(head_groups == 1, f"head groups {head.get('groups', 1)} != 1")

    cu = m.get("buffers", {}).get("cu_seqlens_q")
    cu_n = integer(cu["shape"][0]) if cu and cu["shape"] else None
    decode_bound = dec_groups if dec_groups is not None else (1 if dec else 0)
    call_groups = max(decode_bound, pre_groups if pre_groups is not None else 0)
    need(cu_n is None or cu_n >= call_groups + 1,
         f"cu_seqlens_q has {cu_n} entries for {call_groups} groups")

    bad = [(n, d) for n, b in m.get("buffers", {}).items() for d in b["shape"]
           if isinstance(d, str) and d not in m.get("vars", {}) and d not in m.get("constants", {})]
    need(not bad, f"buffer dimensions that are not vars: {bad}")
    for name, want in (("head_in", "seqs"), ("logits", "seqs"), ("block_table", "seqs"),
                       ("hidden", "tokens"), ("token_ids", "tokens"), ("positions", "tokens")):
        b = m.get("buffers", {}).get(name)
        if b is not None:
            need(b["shape"][0] == want, f"{name} outer dim {b['shape'][0]} != {want}")

    pages, stride_bad = [], []
    for name, st in m.get("states", {}).items():
        host = st.get("host")
        if host is None:
            continue
        shape, strides = host["shape"], host["strides"]
        if len(shape) != len(strides):
            stride_bad.append(f"{name}: shape {shape} / strides {strides} rank mismatch")
            continue
        resolved_shape = [integer(value) for value in shape]
        resolved_strides = [integer(value) for value in strides]
        if any(value is None for value in (*resolved_shape, *resolved_strides)):
            stride_bad.append(f"{name}: shape {shape} / strides {strides} contain unresolved integer values")
            continue
        if any(stride <= 0 for stride in resolved_strides):
            stride_bad.append(f"{name}: non-positive stride {strides}")
        if resolved_shape[0] != 0:
            stride_bad.append(f"{name}: outer extent {shape[0]} != 0")
        if len(shape) == 2:
            pages.append(name)
    need(not stride_bad, f"host states: {stride_bad[:4]}")

    if pages:
        lines = next((n for n, b in m["buffers"].items()
                      if b["kind"] == "input" and b.get("domain", {}).get("index_into") in set(pages)), None)
        lb = m["buffers"].get(lines) if lines else None
        need(lb is not None and len(lb["shape"]) == 2 and lb["shape"][0] == len(pages)
             and lb["shape"][1] == "seqs",
             f"line table {lines} shape {lb and lb['shape']} for {len(pages)} state pages")

    return problems
