"""A step's program widths, read from the manifest without a GPU.

`prefill`'s width is the one its own `batch` declares, not the pool's
`vars.seqs.max`: a manifest that holds 8 sequence slots and declares a
`prefill` of 1 packs one sequence per call, and one that declares 4 packs
four. A batch the plugin cannot drive — rows that are not the `tokens` var,
`groups` outside the slots, no batch at all — is refused when the model is
built; a manifest without `prefill` decodes only and has width 0.

    python3 -m unittest discover -s crates/kern-py/tests -p test_batch.py
"""
import unittest

try:
    from kern_vllm.batch import prefill_seqs, runs
except ModuleNotFoundError:
    # Running from a source tree: `kern_vllm` is not installed, and `model`
    # needs vLLM. `batch` imports nothing, so it loads by path.
    import importlib.util
    import pathlib
    _path = pathlib.Path(__file__).resolve().parents[1] / "python" / "kern_vllm" / "batch.py"
    _spec = importlib.util.spec_from_file_location("kern_vllm_batch", _path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    prefill_seqs = _mod.prefill_seqs
    runs = _mod.runs

TOKENS = 4096


def resolve(m: dict, dim):
    """`kern.host.resolve`'s one line: `batch` takes it as an argument, so it
    can be driven here without torch, and a name the constants do not map
    comes back unchanged, as it does in the plugin."""
    return m.get("constants", {}).get(dim, dim) if isinstance(dim, str) else dim


def hosted(*edits) -> dict:
    """A manifest holding 8 sequence slots whose `prefill` declares 1."""
    m = {
        "schema_version": 7,
        "model": "batch-test",
        "constants": {},
        "vars": {"tokens": {"max": TOKENS, "axis": "rows"}, "seqs": {"max": 8, "axis": "groups"}},
        "programs": {
            "prefill": {"batch": {"groups": 1, "rows": "tokens"}, "calls": []},
            "decode": {"batch": {"groups": 8, "rows": 1}, "graph": True, "calls": []},
            "head": {"calls": []},
        },
    }
    for path, value in edits:
        node = m
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return m


class PrefillWidthTest(unittest.TestCase):
    def test_the_program_batch_is_the_width_not_the_pool(self):
        wider = hosted((("programs", "prefill", "batch"), {"groups": 4, "rows": "tokens"}))
        self.assertEqual((prefill_seqs(hosted(), resolve), prefill_seqs(wider, resolve)), (1, 4))

    def test_wire_constants_resolve(self):
        m = hosted((("programs", "prefill", "batch"), {"groups": "prefill_groups", "rows": "tokens"}),
                   (("vars", "seqs", "max"), "seq_slots"))
        m["constants"] = {"prefill_groups": 4, "seq_slots": 8}
        self.assertEqual(prefill_seqs(m, resolve), 4)

    def test_a_manifest_without_prefill_decodes_only(self):
        m = hosted()
        del m["programs"]["prefill"]
        self.assertEqual(prefill_seqs(m, resolve), 0)

    def test_rows_other_than_tokens_is_refused(self):
        m = hosted((("programs", "prefill", "batch"), {"groups": 1, "rows": 1}))
        with self.assertRaisesRegex(ValueError, "rows"):
            prefill_seqs(m, resolve)

    def test_groups_outside_the_slots_is_refused(self):
        for groups in (0, 9):
            m = hosted((("programs", "prefill", "batch"), {"groups": groups, "rows": "tokens"}))
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, "groups"):
                prefill_seqs(m, resolve)

    def test_prefill_without_a_batch_is_refused(self):
        m = hosted((("programs", "prefill"), {"calls": []}))
        with self.assertRaisesRegex(ValueError, "batch"):
            prefill_seqs(m, resolve)

    def test_a_constant_that_does_not_resolve_is_refused(self):
        m = hosted((("programs", "prefill", "batch"), {"groups": "prefill_groups", "rows": "tokens"}))
        with self.assertRaisesRegex(ValueError, "constants"):
            prefill_seqs(m, resolve)


class RunsTest(unittest.TestCase):
    def test_prefill_splits_at_the_declared_width(self):
        one = prefill_seqs(hosted(), resolve)
        four = prefill_seqs(hosted((("programs", "prefill", "batch"), {"groups": 4, "rows": "tokens"})), resolve)
        self.assertEqual((runs([4, 4, 4, 4], 8, one, TOKENS), runs([4, 4, 4, 4], 8, four, TOKENS)),
                         ([(0, 1), (1, 2), (2, 3), (3, 4)], [(0, 4)]))

    def test_decode_and_prefill_do_not_share_a_run(self):
        self.assertEqual(runs([1, 1, 5, 5], 8, 4, TOKENS), [(0, 2), (2, 4)])

    def test_a_run_stops_at_the_token_budget(self):
        self.assertEqual(runs([3, 3, 3], 1, 3, 6), [(0, 2), (2, 3)])

    def test_empty_rows_are_skipped(self):
        self.assertEqual(runs([0, 2, 0, 2], 1, 2, TOKENS), [(1, 2), (3, 4)])


if __name__ == "__main__":
    unittest.main()
