//! Real CUDA replay from dumped before images: stateful calls, read-only
//! state, weights without the original checkpoint, aliased packed storage
//! beyond the live prefix, multiple outputs, and repeat stability.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{ensure, Context, Result};
use kern_manifest::Verified;
use kern_run::dump::replay::{CallFilter, Replacement, ReplayPlan, StorageDiff, Tolerance};
use serde_json::json;

#[path = "support/cuda.rs"]
mod cuda;

const SOURCE: &str = r#"
extern "C" __global__ void replay_prefix(
    const long long* ids, long long* work, unsigned long long* memory) {
    if (blockIdx.x || threadIdx.x) return;
    memory[0] += 1;
    for (int i = 0; i < 16; ++i)
        work[i] = 100 * i + ids[0] + memory[0];
}

extern "C" __global__ void replay_target(
    const long long* left, long long* right,
    const long long* weight, const unsigned long long* memory,
    long long* visits, long long* out, long long* other) {
    if (blockIdx.x || threadIdx.x) return;
    out[0] = left[0] + right[0] + weight[0] + memory[0];
    other[0] = left[0] - right[0] + weight[1] + memory[2];
    right[0] += 1000;
    visits[0] += 1;
}

extern "C" __global__ void replay_suffix(unsigned long long* memory, const long long* value) {
    if (blockIdx.x || threadIdx.x) return;
    memory[2] += value[0];
}
"#;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "kern-dump-replay-cuda-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).context("creating CUDA replay fixture directory"),
            }
        }
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safetensors_i64(name: &str, values: &[i64]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = json!({
        name: {"dtype": "I64", "shape": [values.len()], "data_offsets": [0, raw.len()]}
    })
    .to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&raw);
    out
}

fn build_fixture(gpu: usize) -> Result<Temp> {
    let temp = Temp::new()?;
    let sha = cuda::cubin(gpu, &temp.0, SOURCE)?;
    let launch = |entry: &str| json!({"module":"fixture","entry":entry,"grid":[1,1,1],"block":[1,1,1]});
    let manifest = json!({
        "schema_version": 7,
        "model": "dump-replay-cuda-fixture",
        "vars": {
            "rows": {"max": 4, "axis": "rows"},
            "groups": {"max": 1, "axis": "groups"}
        },
        "states": {
            "memory": {"bytes": 32}
        },
        "buffers": {
            "ids": {"kind": "input", "dtype": "i64", "shape": ["rows"], "fill": "token"},
            "weight": {"kind": "weight", "dtype": "i64", "shape": [2], "bind": [{"tensor": "w"}]},
            "work": {"kind": "workspace", "dtype": "i64", "shape": ["rows", 4]},
            "visits": {"kind": "carry", "dtype": "i64", "shape": [1]},
            "out": {"kind": "output", "dtype": "i64", "shape": ["groups"], "fill": "tokens"},
            "other": {"kind": "output", "dtype": "i64", "shape": ["groups"]}
        },
        "modules": {
            "fixture": {"source": "fixture.cubin", "sha256": sha}
        },
        "ops": {
            "prefix": {
                "params": ["in buffer<i64>", "out buffer<i64>", "inout state"],
                "impl": {"launches": [launch("replay_prefix")]}
            },
            "target": {
                "params": [
                    "in buffer<i64>", "inout buffer<i64>", "in buffer<i64>",
                    "in state", "inout buffer<i64>", "out buffer<i64>", "out buffer<i64>"
                ],
                "impl": {"launches": [launch("replay_target")]}
            },
            "suffix": {
                "params": ["inout state", "in buffer<i64>"],
                "impl": {"launches": [launch("replay_suffix")]}
            }
        },
        "programs": {
            "step": {
                "batch": {"groups": 1, "rows": 1},
                "graph": true,
                "calls": [
                    {"label": "prefix", "op": "prefix", "args": [{"buf": "ids"}, {"buf": "work"}, {"state": "memory"}]},
                    {"label": "target", "op": "target", "args": [
                        {"buf": "work", "offset": 64}, {"buf": "work", "offset": 96},
                        {"buf": "weight"}, {"state": "memory"},
                        {"buf": "visits"}, {"buf": "out"}, {"buf": "other"}
                    ]},
                    {"label": "suffix", "op": "suffix", "args": [{"state": "memory"}, {"buf": "visits"}]}
                ]
            }
        }
    })
    .to_string();
    Verified::from_json(&manifest)?;
    fs::write(temp.0.join("manifest.json"), manifest)?;
    fs::write(temp.0.join("weights.safetensors"), safetensors_i64("w", &[17, -23]))?;
    Ok(temp)
}

fn run_dump(dir: &PathBuf, gpu: usize, out: &str, extra: &[&str]) -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_kern"))
        .current_dir(dir)
        .args([
            "dump",
            "--manifest",
            "manifest.json",
            "--weights",
            "weights.safetensors",
            "--kernels",
            ".",
            "--program",
            "step",
            "--invocation",
            "1",
            "--prompt-ids",
            "7",
            "--steps",
            "2",
            "--eager",
            "--gpu",
            &gpu.to_string(),
            "--out",
            out,
        ])
        .args(extra)
        .output()?;
    ensure!(output.status.success(), "kern dump failed: {}", String::from_utf8_lossy(&output.stderr));
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and nvcc"]
fn dumped_stateful_and_packed_calls_replay_exact_without_checkpoint_weights() -> Result<()> {
    let gpu = cuda::gpu()?;
    let temp = build_fixture(gpu)?;

    run_dump(&temp.0, gpu, "full", &["--call-label", "target,suffix"])?;
    run_dump(&temp.0, gpu, "after-only", &["--call-label", "target", "--phase", "after"])?;
    run_dump(&temp.0, gpu, "partial", &["--call-label", "target", "--range", "state:memory=0:16"])?;

    // Replay must rely only on the dump's blobs, never on the original weights file.
    fs::remove_file(temp.0.join("weights.safetensors"))?;

    let plan = ReplayPlan::load(&temp.0.join("full"), &CallFilter::default(), &Replacement::None)?;
    let kernels = vec![temp.0.clone()];
    for _ in 0..2 {
        let report = plan.run(&kernels, gpu, Tolerance::default())?;
        assert!(report.passed, "{report:?}");
        assert_eq!(report.calls.iter().map(|c| c.index).collect::<Vec<_>>(), vec![1, 2]);
        for call in &report.calls {
            assert!(call.passed);
            for s in &call.storages {
                assert!(s.passed, "{s:?}");
                match &s.diff {
                    StorageDiff::Buffer { cmp } => assert!(cmp.identical(), "{s:?}"),
                    StorageDiff::State { diff_bytes, changed_blocks } => {
                        assert_eq!((*diff_bytes, changed_blocks.is_empty()), (0, true), "{s:?}");
                    }
                }
            }
        }
    }

    assert!(ReplayPlan::load(&temp.0.join("after-only"), &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("not self-contained"));
    assert!(ReplayPlan::load(&temp.0.join("partial"), &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("not self-contained"));
    Ok(())
}
