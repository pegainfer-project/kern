#!/usr/bin/env bash
# Prove a built kern-llm wheel installs into a clean Python without a GPU:
# the version the tag says, both engine plugins and their entry points, no
# CUDA library linked (the runtime dlopens them).
#
#   scripts/check_wheel.sh VERSION WHEEL
set -euo pipefail

[[ $# -eq 2 ]] || { echo "usage: $0 VERSION WHEEL" >&2; exit 2; }
version=${1#v}
wheel=$(realpath "$2")

fail() { echo "wheel: $*" >&2; exit 1; }

venv=$(mktemp -d)
trap 'rm -rf -- "$venv"' EXIT
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet "$wheel"

cd "$venv"
reported=$("$venv/bin/python" -c 'import kern; print(kern.__version__)')
[[ $reported == "$version" ]] || fail "kern reports $reported, release is $version"

points=$("$venv/bin/python" -c '
import importlib.metadata as m
print(" ".join(sorted(f"{e.group}={e.value}" for e in m.distribution("kern-llm").entry_points)))')
[[ $points == "sglang.srt.plugins=kern_sglang:register vllm.general_plugins=kern_vllm:register" ]] ||
  fail "entry points are: $points"

for plugin in kern_vllm kern_sglang; do
  "$venv/bin/python" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$plugin') is None)" ||
    fail "the wheel has no $plugin"
done

"$venv/bin/python" - <<'PY' || fail "kern.load_manifest verification failed"
import json, pathlib, tempfile, kern

m = {
    "schema_version": 7,
    "model": "wheel-check",
    "constants": {"MAX_TOKENS": 64, "MAX_SEQS": 8, "PREFILL_GROUPS": 4, "STATE_BYTES": 1024, "PAGE_BYTES": 2048},
    "vars": {"tokens": {"max": "MAX_TOKENS", "axis": "rows"}, "seqs": {"max": "MAX_SEQS", "axis": "groups"}},
    "states": {"gdn.l0": {"host": {"dtype": "u8", "shape": [0, "STATE_BYTES"], "strides": ["PAGE_BYTES", 1]}}},
    "buffers": {
        "x": {"dtype": "i32", "shape": ["tokens"], "kind": "input"},
        "s": {"dtype": "i32", "shape": ["seqs"], "kind": "input"},
        "y": {"dtype": "bf16", "shape": ["tokens"], "kind": "output"},
    },
    "modules": {},
    "ops": {
        "step": {
            "params": ["in buffer<i32>", "in buffer<i32>", "inout state", "out buffer<bf16>"],
            "impl": {"launches": [{"entry": "extern:x"}]},
        }
    },
    "programs": {
        "prefill": {
            "batch": {"groups": "PREFILL_GROUPS", "rows": "tokens"},
            "calls": [{"op": "step", "args": [{"buf": "x"}, {"buf": "s"}, {"state": "gdn.l0"}, {"buf": "y"}]}],
        }
    },
}

with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "m.json"
    p.write_text(json.dumps(m))
    got = kern.load_manifest(p)
    assert "constants" not in got, got
    assert got["vars"]["seqs"]["max"] == 8
    assert got["programs"]["prefill"]["batch"]["groups"] == 4
    assert got["states"]["gdn.l0"]["host"]["shape"] == [0, 1024]
    assert got["states"]["gdn.l0"]["host"]["strides"] == [2048, 1]

    m["programs"]["prefill"]["batch"]["groups"] = 9
    p.write_text(json.dumps(m))
    try:
        kern.load_manifest(p)
    except ValueError as e:
        assert "9 groups exceed the 8" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError when batch.groups exceeds groups var max")
PY

ext=$(find "$venv" -name '_kern*.so')
needed=$(objdump -p "$ext" | awk '$1 == "NEEDED" {print $2}')
if grep -Eq 'libcu|libnv' <<<"$needed"; then
  fail "$ext links a CUDA library:"$'\n'"$needed"
fi
echo "$wheel"
