#!/usr/bin/env python3
"""Candidate manifests that score the gate: the trusted Qwen3.8-27B
manifest (kern-qwen38's sm103 example) with one historical bug class put
back in (M01..M11), and the softmax scale of either attention off by a
graded dose (G-*), the smallest of which stands for a numeric change a
kernel may legitimately make. Every mutation is a pure function of the
manifest; `python3 mutants.py <base.json> <out dir>` writes them all and
`index.json`, what triggers each."""

import copy
import json
import struct
import sys
from pathlib import Path


def f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<i", b))[0]


def clone_op(m: dict, op: str, new: str, program: str, edit) -> dict:
    """`program`'s calls to `op` go to a copy of it that `edit` changed; other programs keep the original."""
    m = copy.deepcopy(m)
    m["ops"][new] = edit(copy.deepcopy(m["ops"][op]))
    for c in m["programs"][program]["calls"]:
        if c.get("op") == op:
            c["op"] = new
    return m


def with_launch(op: dict, f) -> dict:
    op["impl"]["launches"] = [f(i, l) for i, l in enumerate(op["impl"]["launches"])]
    return op


def grid_x(n: int):
    return lambda i, l: {**l, "grid": [n] + l["grid"][1:]}


def pack_field(at: int, value):
    def f(i, l):
        if i == 0:
            for fld in l["args"][0]["pack"]["fields"]:
                if fld.get("at") == at:
                    fld.pop("i32", None)
                    fld.pop("expr", None)
                    fld["i32"] = value
        return l
    return f


def arg_value(index: int, kind: str, value):
    def f(i, l):
        if i == 0:
            l["args"][index] = {kind: value}
        return l
    return f


def scale_field(at: int, factor: float):
    def f(i, l):
        if i == 0:
            for fld in l["args"][0]["pack"]["fields"]:
                if fld.get("at") == at:
                    fld["i32"] = f32_bits(bits_f32(fld["i32"]) * factor)
        return l
    return f


MUTANTS = {
    # gemm16 (kern#75, qwen3.8): a decode kernel computes only the first 16 rows of the batch
    "M01-rowcap16": ("rows>16 in decode", lambda m: clone_op(m, "silu_mul", "silu_mul_m", "decode", lambda op: with_launch(op, grid_x(16)))),
    # k31 row caps (64-row argmax stage): rows past 64 keep a stale next token
    "M02-rowcap64": ("rows>64 in decode", lambda m: clone_op(m, "argmax", "argmax_m", "decode", lambda op: with_launch(op, grid_x(64)))),
    # conv num_cache_lines literal (kern2:107): the prefill conv takes line 130 for padding and skips it
    "M03-padline130": ("state line 130 used", lambda m: clone_op(m, "conv_fwd", "conv_fwd_m", "prefill", lambda op: with_launch(op, arg_value(9, "i32", 130)))),
    # FLA chunk count hard-coded 32 (kern2:95): a prefill chunk past 2048 tokens overruns the chunk tables
    "M04-flachunks32": ("prefill chunk > 2048 tokens", lambda m: {**copy.deepcopy(m), "constants": {**m["constants"], "MAX_FLA_CHUNKS": 32}}),
    # block-table stride from a different capacity: row r reads another row's pages
    "M05-blockstride": ("2+ sequences in decode", lambda m: clone_op(m, "attn", "attn_m", "decode", lambda op: with_launch(op, pack_field(1160, 2048)))),
    # rope table indexed wrong (kern2:139): decode takes sin for cos
    "M06-ropeswap": ("every decode step", lambda m: rope_swap(m)),
    # a precision shortcut in decode attention: softmax scale off by 3%
    "M07-decscale": ("every decode step (subtle)", lambda m: clone_op(m, "attn", "attn_m", "decode", lambda op: with_launch(op, scale_field(1220, 1.03)))),
    # the same shortcut in prefill attention
    "M08-prescale": ("every prefill (subtle)", lambda m: clone_op(m, "attn_prefill", "attn_prefill_m", "prefill", lambda op: with_launch(op, scale_field(1220, 1.03)))),
    # span_gather lost conv taps (k3:1): the prefill conv ignores the state a previous chunk or a kept prefix left
    "M09-noinitial": ("second prefill chunk or prefix resume", lambda m: no_initial(m)),
    # a table filled to a literal bound (K3.1 bootstrap exact only within 2048): rope only for positions < 4096
    "M10-rope4096": ("context > 4096", lambda m: clone_op(m, "rope_table", "rope_table_m", "load", lambda op: with_launch(op, grid_x(4096)))),
    # a kernel launched at a geometry it does not support (kern#197): decode attention with 4 of its 16 KV-split CTAs waits forever
    "M11-attnhang": ("decode past ~1023 tokens of context (hang)", lambda m: clone_op(m, "attn", "attn_m", "decode", lambda op: with_launch(op, lambda i, l: {**l, "grid": [4] + l["grid"][1:]} if i == 0 else l))),
}


def rope_swap(m: dict) -> dict:
    m = copy.deepcopy(m)
    for c in m["programs"]["decode"]["calls"]:
        if c.get("label") in ("rope_cos", "rope_sin"):
            c["args"][1] = {"buf": "rope.sin" if c["label"] == "rope_cos" else "rope.cos"}
    return m


def no_initial(m: dict) -> dict:
    m = copy.deepcopy(m)
    for c in m["programs"]["load"]["calls"]:
        if c.get("op") == "fill_u8" and c["args"][0].get("buf") == "gdn.has_initial":
            c["op"] = "fill_u8_zero"
    op = copy.deepcopy(m["ops"]["fill_u8"])
    op["impl"]["launches"][0]["args"][2] = {"i32": 0}
    m["ops"]["fill_u8_zero"] = op
    return m


def pruned(m: dict) -> dict:
    """Ops no program calls any more are dropped (the verifier refuses them)."""
    called = {c["op"] for p in m["programs"].values() for c in p["calls"]}
    return {**m, "ops": {k: v for k, v in m["ops"].items() if k in called}}


DOSES = (1.003, 1.01, 1.03, 1.1, 1.3, 2.0)
GRADED = {
    f"G-{site}-x{d}": (f"{program} softmax scale x{d}", lambda m, op=op, program=program, d=d: clone_op(m, op, op + "_m", program, lambda o: with_launch(o, scale_field(1220, d))))
    for site, (op, program) in {"dec": ("attn", "decode"), "pre": ("attn_prefill", "prefill")}.items()
    for d in DOSES
}


def main() -> None:
    base = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, (trigger, f) in {**MUTANTS, **GRADED}.items():
        (out / f"{name}.json").write_text(json.dumps(pruned(f(base)), indent=1))
        index[name] = trigger
    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False))
    print("\n".join(f"{k}: {v}" for k, v in index.items()))


if __name__ == "__main__":
    main()
