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
use serde_json::{json, Value};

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

#[test]
#[ignore = "requires a CUDA GPU and nvcc"]
fn replay_cli_judges_self_replay_candidate_swaps_and_read_only_violations() -> Result<()> {
    let gpu = cuda::gpu()?;
    let temp = build_fixture(gpu)?;
    run_dump(&temp.0, gpu, "full", &["--call-label", "target,suffix"])?;
    fs::remove_file(temp.0.join("weights.safetensors"))?;

    let replay_cmd = |extra: &[&str]| -> Result<std::process::Output> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kern"));
        cmd.current_dir(&temp.0).args(["replay", "full", "--kernels", ".", "--gpu", &gpu.to_string()]).args(extra);
        Ok(cmd.output()?)
    };

    // Text and JSON self-replay both exit 0.
    let ok = replay_cmd(&[])?;
    assert_eq!(ok.status.code(), Some(0), "{}", String::from_utf8_lossy(&ok.stderr));
    assert!(String::from_utf8_lossy(&ok.stdout).contains("PASS"));

    let ok_json = replay_cmd(&["--json"])?;
    assert_eq!(ok_json.status.code(), Some(0), "{}", String::from_utf8_lossy(&ok_json.stderr));
    let parsed: Value = serde_json::from_slice(&ok_json.stdout)?;
    assert_eq!((parsed["passed"].as_bool(), parsed["calls"].as_array().map(Vec::len)), (Some(true), Some(2)));

    // Build three candidate kernels in separate directories (also exercises repeatable --kernels).
    let cand_params = json!([
        "in buffer<i64>",
        "inout buffer<i64>",
        "in buffer<i64>",
        "in state",
        "inout buffer<i64>",
        "out buffer<i64>",
        "out buffer<i64>"
    ]);
    let variants = [
        (
            "equiv",
            r#"
extern "C" __global__ void cand_target(
    const long long* left, long long* right,
    const long long* weight, const unsigned long long* memory,
    long long* visits, long long* out, long long* other) {
    if (blockIdx.x || threadIdx.x) return;
    long long l = left[0], r = right[0];
    out[0] = (l + weight[0]) + (r + (long long)memory[0]);
    other[0] = (l - r) + (weight[1] + (long long)memory[2]);
    right[0] = r + 1000;
    visits[0] = visits[0] + 1;
}
"#,
        ),
        (
            "wrong_out",
            r#"
extern "C" __global__ void cand_target(
    const long long* left, long long* right,
    const long long* weight, const unsigned long long* memory,
    long long* visits, long long* out, long long* other) {
    if (blockIdx.x || threadIdx.x) return;
    out[0] = left[0] + right[0] + weight[0] + memory[0] + 1;
    other[0] = left[0] - right[0] + weight[1] + memory[2];
    right[0] += 1000;
    visits[0] += 1;
}
"#,
        ),
        (
            "mutates_ro_state",
            r#"
extern "C" __global__ void cand_target(
    const long long* left, long long* right,
    const long long* weight, unsigned long long* memory,
    long long* visits, long long* out, long long* other) {
    if (blockIdx.x || threadIdx.x) return;
    out[0] = left[0] + right[0] + weight[0] + memory[0];
    other[0] = left[0] - right[0] + weight[1] + memory[2];
    right[0] += 1000;
    visits[0] += 1;
    memory[1] ^= 1ULL;
}
"#,
        ),
    ];

    for (name, src) in variants {
        let dir = temp.0.join(format!("cand_{name}"));
        fs::create_dir(&dir)?;
        let sha = cuda::cubin(gpu, &dir, src)?;
        let cand_path = temp.0.join(format!("cand_{name}.json"));
        fs::write(
            &cand_path,
            json!({
                "modules": {"cand": {"source": "fixture.cubin", "sha256": sha}},
                "ops": {
                    "target": {
                        "params": cand_params,
                        "impl": {"launches": [{"module": "cand", "entry": "cand_target", "grid": [1,1,1], "block": [1,1,1]}]}
                    }
                }
            })
            .to_string(),
        )?;

        let out = replay_cmd(&[
            "--call-label",
            "target",
            "--kernels",
            dir.to_str().unwrap(),
            "--candidate",
            cand_path.to_str().unwrap(),
            "--json",
        ])?;
        let report: Value = serde_json::from_slice(&out.stdout).with_context(|| {
            format!(
                "{name}: stdout={}, stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        })?;
        let storages = report["calls"][0]["storages"].as_array().unwrap();
        let find = |id: &str| storages.iter().find(|s| s["id"] == id).unwrap();
        match name {
            "equiv" => assert_eq!((out.status.code(), report["passed"].as_bool()), (Some(0), Some(true))),
            "wrong_out" => {
                assert_eq!((out.status.code(), report["passed"].as_bool()), (Some(1), Some(false)));
                assert_eq!(
                    (find("buffer:out")["passed"].as_bool(), find("buffer:out")["diff"]["cmp"]["n_diff"].as_u64()),
                    (Some(false), Some(1))
                );
                assert_eq!(find("buffer:other")["passed"].as_bool(), Some(true));
            }
            "mutates_ro_state" => {
                assert_eq!((out.status.code(), report["passed"].as_bool()), (Some(1), Some(false)));
                assert_eq!(
                    (
                        find("state:memory")["read_only"].as_bool(),
                        find("state:memory")["passed"].as_bool(),
                        find("state:memory")["diff"]["diff_bytes"].as_u64()
                    ),
                    (Some(true), Some(false), Some(1))
                );
            }
            _ => unreachable!(),
        }
    }

    // Floating-point candidate tolerance: exact and tight fail (exit 1), loose passes (exit 0).
    let ftemp = Temp::new()?;
    let base_f32 = r#"
extern "C" __global__ void f_op(const long long* ids, float* out) {
    if (blockIdx.x || threadIdx.x) return;
    out[0] = (float)ids[0] + 0.25f;
}
"#;
    let cand_f32 = r#"
extern "C" __global__ void f_op_cand(const long long* ids, float* out) {
    if (blockIdx.x || threadIdx.x) return;
    out[0] = (float)ids[0] + 0.255f;
}
"#;
    let base_sha = cuda::cubin(gpu, &ftemp.0, base_f32)?;
    let fmanifest = json!({
        "schema_version": 7,
        "model": "replay-f32-fixture",
        "vars": {"rows": {"max": 1, "axis": "rows"}, "groups": {"max": 1, "axis": "groups"}},
        "states": {},
        "buffers": {
            "ids": {"kind": "input", "dtype": "i64", "shape": ["rows"], "fill": "token"},
            "out": {"kind": "output", "dtype": "f32", "shape": ["groups"]}
        },
        "modules": {"base": {"source": "fixture.cubin", "sha256": base_sha}},
        "ops": {
            "f": {
                "params": ["in buffer<i64>", "out buffer<f32>"],
                "impl": {"launches": [{"module": "base", "entry": "f_op", "grid": [1,1,1], "block": [1,1,1]}]}
            }
        },
        "programs": {
            "step": {
                "batch": {"groups": 1, "rows": 1},
                "calls": [{"label": "f", "op": "f", "args": [{"buf": "ids"}, {"buf": "out"}]}]
            }
        }
    })
    .to_string();
    Verified::from_json(&fmanifest)?;
    fs::write(ftemp.0.join("manifest.json"), fmanifest)?;
    fs::write(ftemp.0.join("empty.safetensors"), [2u64.to_le_bytes().as_slice(), b"{}"].concat())?;
    let dump_out = Command::new(env!("CARGO_BIN_EXE_kern"))
        .current_dir(&ftemp.0)
        .args([
            "dump",
            "--manifest",
            "manifest.json",
            "--weights",
            "empty.safetensors",
            "--kernels",
            ".",
            "--program",
            "step",
            "--invocation",
            "0",
            "--prompt-ids",
            "3",
            "--call-label",
            "f",
            "--gpu",
            &gpu.to_string(),
            "--out",
            "fdump",
        ])
        .output()?;
    ensure!(dump_out.status.success(), "f32 dump failed: {}", String::from_utf8_lossy(&dump_out.stderr));

    let cand_dir = ftemp.0.join("fcand");
    fs::create_dir(&cand_dir)?;
    let cand_sha = cuda::cubin(gpu, &cand_dir, cand_f32)?;
    let cand_json = ftemp.0.join("fcand.json");
    fs::write(
        &cand_json,
        json!({
            "modules": {"cand": {"source": "fixture.cubin", "sha256": cand_sha}},
            "ops": {
                "f": {
                    "params": ["in buffer<i64>", "out buffer<f32>"],
                    "impl": {"launches": [{"module": "cand", "entry": "f_op_cand", "grid": [1,1,1], "block": [1,1,1]}]}
                }
            }
        })
        .to_string(),
    )?;
    for (extra, expected_code) in [(&[][..], 1), (&["--max-abs", "0.001"][..], 1), (&["--max-abs", "0.01"][..], 0)] {
        let out = Command::new(env!("CARGO_BIN_EXE_kern"))
            .current_dir(&ftemp.0)
            .args([
                "replay",
                "fdump",
                "--kernels",
                ".",
                "--kernels",
                cand_dir.to_str().unwrap(),
                "--candidate",
                cand_json.to_str().unwrap(),
                "--gpu",
                &gpu.to_string(),
            ])
            .args(extra)
            .output()?;
        assert_eq!(out.status.code(), Some(expected_code), "{extra:?}: {}", String::from_utf8_lossy(&out.stdout));
    }
    Ok(())
}
