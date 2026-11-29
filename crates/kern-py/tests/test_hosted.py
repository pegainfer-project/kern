"""The hybrid page arithmetic and the hosted-manifest contract, without a GPU.

The numbers are the L20 / Qwen3.8-27B-FP8 ones measured on 2026-11-27: the
engine settled the attention block at 448 tokens so one page covers the 48
recurrent layers' 1,634,304-byte state, and padded the page to 1,835,008
bytes. A manifest generated from this module must come out the same.
"""
import unittest

try:
    from kern.hosted import HybridPage, check_manifest, hybrid_page, tokens_per_state_page
except ModuleNotFoundError:
    # Running from a source tree: `kern/__init__` needs the native extension,
    # `kern.hosted` does not.
    import importlib.util
    import pathlib
    _path = pathlib.Path(__file__).resolve().parents[1] / "python" / "kern" / "hosted.py"
    _spec = importlib.util.spec_from_file_location("kern_hosted", _path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    HybridPage = _mod.HybridPage
    check_manifest = _mod.check_manifest
    hybrid_page = _mod.hybrid_page
    tokens_per_state_page = _mod.tokens_per_state_page

QWEN38 = dict(kernel_block=64, kv_heads=4, head_dim=256, elem_bytes=2, state_bytes=1_634_304)


def hosted(*edits):
    m = {
        "schema_version": 7,
        "vars": {"tokens": {"max": 4096, "axis": "rows"}, "seqs": {"max": 8, "axis": "groups"}},
        "programs": {
            "decode": {"batch": {"groups": 8, "rows": 1}, "graph": True, "calls": []},
            "prefill": {"batch": {"groups": 1, "rows": "tokens"}, "calls": []},
            "head": {"calls": []},
        },
        "buffers": {
            "token_ids": {"kind": "input", "dtype": "i64", "shape": ["tokens"]},
            "positions": {"kind": "input", "dtype": "i64", "shape": ["tokens"]},
            "slot_mapping": {"kind": "input", "dtype": "i64", "shape": ["tokens"]},
            "seq_lens": {"kind": "input", "dtype": "i32", "shape": ["seqs"]},
            "cu_seqlens_q": {"kind": "input", "dtype": "i32", "shape": [17]},
            "block_table": {"kind": "input", "dtype": "i32", "shape": ["seqs", 64]},
            "hidden": {"kind": "output", "dtype": "bf16", "shape": ["tokens", 5120]},
            "head_in": {"kind": "input", "dtype": "bf16", "shape": ["seqs", 5120]},
            "logits": {"kind": "output", "dtype": "bf16", "shape": ["seqs", 248320]},
            "gdn.lines": {"kind": "input", "dtype": "i64", "shape": [2, "seqs"],
                          "domain": {"index_into": "gdn.l0", "stride": 1_835_008}},
        },
        "states": {
            "kv.l0": {"host": {"dtype": "bf16", "shape": [0, 4, 64, 512], "strides": [131072, 512, 2048, 1]}},
            "gdn.l0": {"host": {"dtype": "u8", "shape": [0, 1_634_304], "strides": [1_835_008, 1]}},
            "gdn.l1": {"host": {"dtype": "u8", "shape": [0, 1_634_304], "strides": [1_835_008, 1]}},
        },
    }
    for path, value in edits:
        node = m
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return m


class HybridPageTest(unittest.TestCase):
    def test_l20_qwen38_page(self):
        p = hybrid_page(**QWEN38)
        self.assertEqual(p.attn_page_1_token, 4096)
        self.assertEqual(p.manager_tokens, 448)
        self.assertEqual(p.page_bytes, 1_835_008)
        self.assertEqual((p.kv_block_elems, p.kv_token_elems, p.kv_head_elems), (131072, 2048, 512))
        self.assertEqual(tokens_per_state_page(p), 448)

    def test_page_covers_state(self):
        for state_bytes in (1_634_304, 3_207_168, 884_736, 1):
            p = hybrid_page(64, 4, 256, 2, state_bytes)
            self.assertGreaterEqual(p.page_bytes, state_bytes)
            self.assertEqual(p.page_bytes % 4096, 0)

    def test_host_states_round_trip(self):
        p = hybrid_page(**QWEN38)
        kv = p.kv_host_state("bf16", kv_heads=4, head_dim=256)
        self.assertEqual(kv, {"dtype": "bf16", "shape": [0, 4, 64, 512], "strides": [131072, 512, 2048, 1]})
        self.assertEqual(p.state_host_state(),
                         {"dtype": "u8", "shape": [0, 1_634_304], "strides": [1_835_008, 1]})
        self.assertEqual(p.v_offset_bytes(256, 2), 512)

    def test_a_smaller_kernel_block_needs_more_of_them(self):
        big, small = hybrid_page(64, 4, 256, 2, 1_634_304), hybrid_page(16, 4, 256, 2, 1_634_304)
        for p in (big, small):
            self.assertGreaterEqual(p.page_bytes, p.state_bytes)
            self.assertEqual(p.manager_tokens % p.kernel_block, 0)
        self.assertEqual(small.page_bytes // small.attn_page_1_token, 400)
        self.assertLess(small.page_bytes, big.page_bytes)


class ContractTest(unittest.TestCase):
    def test_measured_manifest_passes(self):
        self.assertEqual(check_manifest(hosted()), [])

    def test_wire_constants_in_batch_widths(self):
        m = hosted(
            (("vars", "seqs", "max"), "MAX_SEQS"),
            (("programs", "decode", "batch"), {"groups": "MAX_SEQS", "rows": "ONE"}),
            (("programs", "prefill", "batch"), {"groups": "PREFILL_GROUPS", "rows": "tokens"}),
        )
        m["constants"] = {"MAX_SEQS": 8, "ONE": 1, "PREFILL_GROUPS": 4}
        self.assertEqual(check_manifest(m), [])

    def test_prefill_program_requires_a_batch(self):
        m = hosted((("programs", "prefill"), {"calls": []}))
        problems = check_manifest(m)
        self.assertTrue(any("prefill" in p and "batch" in p for p in problems), problems)

    def test_unresolved_width_constants_are_reported(self):
        m = hosted((("programs", "prefill", "batch"), {
            "groups": "PREFILL_GROUPS", "rows": "tokens"}))
        problems = check_manifest(m)
        self.assertTrue(any("prefill groups PREFILL_GROUPS" in p for p in problems), problems)

    def test_prefill_wider_than_seqs(self):
        problems = check_manifest(hosted((("programs", "prefill", "batch"), {"groups": 9, "rows": "tokens"})))
        self.assertTrue(any("prefill.groups" in p for p in problems), problems)

    def test_cu_seqlens_too_short(self):
        problems = check_manifest(hosted((("buffers", "cu_seqlens_q"), {"kind": "input", "dtype": "i32", "shape": [2]})))
        self.assertTrue(any("cu_seqlens_q" in p for p in problems), problems)

    def test_host_state_with_fixed_block_count(self):
        bad = {"dtype": "u8", "shape": [4, 1_634_304], "strides": [1_835_008, 1]}
        problems = check_manifest(hosted((("states", "gdn.l0"), {"host": bad})))
        self.assertTrue(any("outer extent" in p for p in problems), problems)

    def test_host_state_shape_and_strides_resolve_constants(self):
        m = hosted(
            (("states", "gdn.l0", "host", "shape"), [0, "STATE_BYTES"]),
            (("states", "gdn.l0", "host", "strides"), ["PAGE_BYTES", 1]),
        )
        m["constants"] = {"STATE_BYTES": 1_634_304, "PAGE_BYTES": 1_835_008}
        self.assertEqual(check_manifest(m), [])

        m["states"]["gdn.l0"]["host"]["strides"][0] = "MISSING_PAGE_BYTES"
        problems = check_manifest(m)
        self.assertTrue(any("unresolved integer values" in p for p in problems), problems)

    def test_line_table_must_cover_every_page_layer(self):
        problems = check_manifest(hosted((("buffers", "gdn.lines"), {
            "kind": "input", "dtype": "i64", "shape": [1, "seqs"],
            "domain": {"index_into": "gdn.l0", "stride": 1_835_008}})))
        self.assertTrue(any("line table" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
