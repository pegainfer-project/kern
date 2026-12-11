//! Replay planning checks every dump invariant, replacement candidate or
//! manifest, pooled state capacity, and acceptance rule before CUDA is opened.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use kern_manifest::types::{DType, Dim, Dir, ParamType};
use kern_manifest::{Manifest, Verified};
use kern_run::dump::artifact::Writer;
use kern_run::dump::plan::{Argument, Phase, Storage, StorageKind};
use kern_run::dump::replay::{
    evaluate_storage, replay_capacity, CallFilter, Replacement, ReplayPlan, StorageDiff, Tolerance,
};
use kern_runtime::Capacity;
use kern_test::compare::Cmp;
use serde_json::{json, Value};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "kern-dump-replay-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("creating test directory: {e}"),
            }
        }
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn manifest_json() -> String {
    let value = json!({
        "schema_version": 7,
        "model": "replay-fixture",
        "vars": {
            "rows": {"max": 4, "axis": "rows"},
            "groups": {"max": 1, "axis": "groups"}
        },
        "states": {
            "cache": {"bytes_per_token": 16},
            "recurrent": {"bytes_per_seq": 32}
        },
        "buffers": {
            "ids": {"kind": "input", "dtype": "i64", "shape": ["rows"], "fill": "token"},
            "weight": {"kind": "weight", "dtype": "bf16", "shape": [4], "bind": [{"tensor": "w"}]},
            "work": {"kind": "workspace", "dtype": "bf16", "shape": ["rows", 2]},
            "out": {"kind": "output", "dtype": "i64", "shape": ["groups"], "fill": "tokens"}
        },
        "modules": {},
        "ops": {
            "first": {
                "params": ["in buffer<i64>", "in buffer<bf16>", "out buffer<bf16>", "inout state"],
                "impl": {"launches": [{"entry": "extern:first"}]}
            },
            "second": {
                "params": ["in buffer<bf16>", "in state", "inout state", "out buffer<i64>"],
                "impl": {"launches": [{"entry": "extern:second"}]}
            }
        },
        "programs": {
            "step": {
                "batch": {"groups": 1, "rows": 1},
                "calls": [
                    {"label": "first", "op": "first", "args": [
                        {"buf": "ids"}, {"buf": "weight"}, {"buf": "work"}, {"state": "cache"}
                    ]},
                    {"label": "second", "op": "second", "args": [
                        {"buf": "work"}, {"state": "cache"}, {"state": "recurrent"}, {"buf": "out"}
                    ]}
                ]
            }
        }
    });
    let text = value.to_string();
    Verified::from_json(&text).expect("fixture manifest must verify");
    text
}

fn write_dump(dir: &Path, phase: Phase, replay_requirements: Vec<String>, partial_range: bool) {
    let manifest = manifest_json();
    let mut writer = Writer::create(dir, &manifest, 1 << 20).unwrap();
    let mut add = |len: u64, byte: u8| writer.blob(len, |_, n| Ok(vec![byte; n])).unwrap();

    let ids_b = add(32, 1);
    let weight_b = add(8, 2);
    let work_b = add(16, 3);
    let work_a = add(16, 4);
    let cache_len = if partial_range { 16 } else { 64 };
    let cache_b = add(cache_len, 5);
    let cache_a = add(cache_len, 6);
    let rec_b = add(64, 7);
    let rec_a = add(64, 8);
    let out_b = add(8, 9);
    let out_a = add(8, 10);

    let buf_store = |name: &str, bytes: u64, dtype: DType, shape: Vec<u64>, param: ParamType, index: usize| Storage {
        name: name.into(),
        kind: StorageKind::Buffer,
        bytes,
        dtype: Some(dtype),
        declared_shape: Some(shape.iter().copied().map(Dim::Const).collect()),
        shape: Some(shape),
        arguments: vec![Argument { index, param, offset: 0 }],
    };
    let state_store = |name: &str, bytes: u64, param: ParamType, index: usize| Storage {
        name: name.into(),
        kind: StorageKind::State,
        bytes,
        dtype: None,
        declared_shape: None,
        shape: None,
        arguments: vec![Argument { index, param, offset: 0 }],
    };

    let c0_storages = vec![
        json!({"id":"buffer:ids","storage":buf_store("ids", 32, DType::I64, vec![1], ParamType::Buf { dir: Dir::In, dtype: DType::I64 }, 0),"range":[0,32]}),
        json!({"id":"buffer:weight","storage":buf_store("weight", 8, DType::Bf16, vec![4], ParamType::Buf { dir: Dir::In, dtype: DType::Bf16 }, 1),"range":[0,8]}),
        json!({"id":"buffer:work","storage":buf_store("work", 16, DType::Bf16, vec![1, 2], ParamType::Buf { dir: Dir::Out, dtype: DType::Bf16 }, 2),"range":[0,16]}),
        json!({"id":"state:cache","storage":state_store("cache", 64, ParamType::State { dir: Dir::InOut }, 3),"range":[0, cache_len]}),
    ];
    let c1_storages = vec![
        json!({"id":"buffer:work","storage":buf_store("work", 16, DType::Bf16, vec![1, 2], ParamType::Buf { dir: Dir::In, dtype: DType::Bf16 }, 0),"range":[0,16]}),
        json!({"id":"state:cache","storage":state_store("cache", 64, ParamType::State { dir: Dir::In }, 1),"range":[0, cache_len]}),
        json!({"id":"state:recurrent","storage":state_store("recurrent", 64, ParamType::State { dir: Dir::InOut }, 2),"range":[0,64]}),
        json!({"id":"buffer:out","storage":buf_store("out", 8, DType::I64, vec![1], ParamType::Buf { dir: Dir::Out, dtype: DType::I64 }, 3),"range":[0,8]}),
    ];

    let c0_before = json!({"buffer:ids":ids_b,"buffer:weight":weight_b,"buffer:work":work_b,"state:cache":cache_b});
    let c0_after = json!({"buffer:ids":ids_b,"buffer:weight":weight_b,"buffer:work":work_a,"state:cache":cache_a});
    let c1_before = json!({"buffer:work":work_a,"state:cache":cache_a,"state:recurrent":rec_b,"buffer:out":out_b});
    let c1_after = json!({"buffer:work":work_a,"state:cache":cache_a,"state:recurrent":rec_a,"buffer:out":out_a});

    let map_for = |present: bool, map: Value| if present { map } else { json!({}) };
    let metadata = json!({
        "capacity": 4,
        "sequence_slots": 2,
        "observation": {
            "program": "step",
            "invocation": 1,
            "cursor": 3,
            "vars": {"rows": 1, "groups": 1},
            "execution": "eager_serial",
            "rank": 0,
            "phase": phase,
            "replay_requirements": replay_requirements,
            "calls": [
                {
                    "index": 0,
                    "label": "first",
                    "storages": c0_storages,
                    "before": map_for(phase != Phase::After, c0_before),
                    "after": map_for(phase != Phase::Before, c0_after)
                },
                {
                    "index": 1,
                    "label": "second",
                    "storages": c1_storages,
                    "before": map_for(phase != Phase::After, c1_before),
                    "after": map_for(phase != Phase::Before, c1_after)
                }
            ]
        }
    });
    writer.finish(metadata).unwrap();
}

#[test]
fn valid_dump_resolves_all_calls_subsets_and_read_only_flags() {
    let temp = Temp::new();
    let dir = temp.0.join("dump");
    write_dump(&dir, Phase::Both, vec![], false);

    let all = ReplayPlan::load(&dir, &CallFilter::default(), &Replacement::None).unwrap();
    assert_eq!((all.program.as_str(), all.invocation, all.cursor), ("step", 1, 3));
    assert_eq!(all.capacity, Some(Capacity { tokens: Some(4), slots: 1, landings: 0 }));
    assert_eq!(all.calls.iter().map(|c| c.index).collect::<Vec<_>>(), vec![0, 1]);
    let c1_ro: Vec<(&str, bool)> = all.calls[1].storages.iter().map(|s| (s.id.as_str(), s.read_only)).collect();
    assert_eq!(
        c1_ro,
        vec![("buffer:work", true), ("state:cache", true), ("state:recurrent", false), ("buffer:out", false)]
    );

    let by_label =
        ReplayPlan::load(&dir, &CallFilter { labels: vec!["second".into()], indices: vec![] }, &Replacement::None)
            .unwrap();
    assert_eq!(by_label.calls.iter().map(|c| c.index).collect::<Vec<_>>(), vec![1]);

    let by_index =
        ReplayPlan::load(&dir, &CallFilter { labels: vec![], indices: vec![0, 0] }, &Replacement::None).unwrap();
    assert_eq!(by_index.calls.iter().map(|c| c.index).collect::<Vec<_>>(), vec![0]);

    let conflict =
        ReplayPlan::load(&dir, &CallFilter { labels: vec!["first".into()], indices: vec![1] }, &Replacement::None);
    assert!(conflict.unwrap_err().to_string().contains("mutually exclusive"));

    let missing_label =
        ReplayPlan::load(&dir, &CallFilter { labels: vec!["fir".into()], indices: vec![] }, &Replacement::None);
    assert!(missing_label.unwrap_err().to_string().contains("does not contain recorded call label `fir`"));

    let missing_index = ReplayPlan::load(&dir, &CallFilter { labels: vec![], indices: vec![9] }, &Replacement::None);
    assert!(missing_index.unwrap_err().to_string().contains("does not contain recorded call index 9"));
}

#[test]
fn incomplete_phase_partial_range_and_corrupt_dumps_are_refused() {
    let temp = Temp::new();

    let after_only = temp.0.join("after-only");
    write_dump(&after_only, Phase::After, vec!["before images were not captured".into()], false);
    assert!(ReplayPlan::load(&after_only, &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("not self-contained for replay"));

    let before_only = temp.0.join("before-only");
    write_dump(&before_only, Phase::Before, vec![], false);
    assert!(ReplayPlan::load(&before_only, &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("expected `both`"));

    let partial = temp.0.join("partial");
    write_dump(&partial, Phase::Both, vec![], true);
    assert!(ReplayPlan::load(&partial, &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("does not cover full allocation"));

    let corrupt = temp.0.join("corrupt");
    write_dump(&corrupt, Phase::Both, vec![], false);
    fs::write(corrupt.join("blobs/000001.bin"), vec![99u8; 32]).unwrap();
    assert!(ReplayPlan::load(&corrupt, &CallFilter::default(), &Replacement::None)
        .unwrap_err()
        .to_string()
        .contains("SHA-256 mismatch"));
}

#[test]
fn candidate_and_manifest_replacements_are_checked_before_cuda() {
    let temp = Temp::new();
    let dir = temp.0.join("dump");
    write_dump(&dir, Phase::Both, vec![], false);

    let good_cand = temp.0.join("good_cand.json");
    fs::write(
        &good_cand,
        json!({
            "modules": {},
            "ops": {
                "second": {
                    "params": ["in buffer<bf16>", "in state", "inout state", "out buffer<i64>"],
                    "impl": {"launches": [{"entry": "extern:second_fast"}]}
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    let swapped = ReplayPlan::load(&dir, &CallFilter::default(), &Replacement::Candidate(good_cand)).unwrap();
    assert_eq!(swapped.manifest.ops["second"].imp.launches[0].entry(), "extern:second_fast");

    let bad_cand = temp.0.join("bad_cand.json");
    fs::write(
        &bad_cand,
        json!({
            "modules": {},
            "ops": {
                "second": {
                    "params": ["in buffer<f32>", "in state", "inout state", "out buffer<i64>"],
                    "impl": {"launches": [{"entry": "extern:second_wrong"}]}
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    assert!(ReplayPlan::load(&dir, &CallFilter::default(), &Replacement::Candidate(bad_cand))
        .unwrap_err()
        .to_string()
        .contains("candidate does not fit"));

    let mut alt: Value = serde_json::from_str(&manifest_json()).unwrap();
    alt["buffers"]["extra"] = json!({"kind": "input", "dtype": "bf16", "shape": [4]});
    alt["ops"]["second"]["params"] =
        json!(["in buffer<bf16>", "in state", "inout state", "out buffer<i64>", "in buffer<bf16>"]);
    alt["programs"]["step"]["calls"][1]["args"].as_array_mut().unwrap().push(json!({"buf": "extra"}));
    let alt_text = alt.to_string();
    Verified::from_json(&alt_text).expect("replacement manifest must verify");
    let bad_manifest = temp.0.join("alt_missing_binding.json");
    fs::write(&bad_manifest, alt_text).unwrap();
    assert!(ReplayPlan::load(&dir, &CallFilter::default(), &Replacement::Manifest(bad_manifest))
        .unwrap_err()
        .to_string()
        .contains("binds `buffer:extra`, which is absent from the dump's before images"));
}

#[test]
fn capacity_conversion_subtracts_the_null_sequence_slot_when_per_seq_states_exist() {
    let base: Manifest = Manifest::from_json(&manifest_json()).unwrap();
    assert_eq!(replay_capacity(&base, 64, 2).unwrap(), Some(Capacity { tokens: Some(64), slots: 1, landings: 0 }));
    assert!(replay_capacity(&base, 0, 2).is_err());
    assert!(replay_capacity(&base, 64, 0).is_err());

    let mut paged_only = base.clone();
    paged_only.states.remove("recurrent");
    assert_eq!(
        replay_capacity(&paged_only, 32, 0).unwrap(),
        Some(Capacity { tokens: Some(32), slots: 0, landings: 0 })
    );

    let mut per_seq_only = base.clone();
    per_seq_only.states.remove("cache");
    assert_eq!(replay_capacity(&per_seq_only, 0, 5).unwrap(), Some(Capacity { tokens: None, slots: 4, landings: 0 }));

    let mut fixed_only = base;
    fixed_only.states.clear();
    assert_eq!(replay_capacity(&fixed_only, 0, 0).unwrap(), None);
}

#[test]
fn tolerance_judgment_keeps_states_integers_nans_and_read_only_exact() {
    assert!(Tolerance { max_abs: Some(-0.1), max_ulp: None }.check().is_err());
    assert!(Tolerance { max_abs: Some(f64::NAN), max_ulp: None }.check().is_err());
    assert!(Tolerance { max_abs: Some(f64::INFINITY), max_ulp: None }.check().is_err());
    assert!(Tolerance { max_abs: Some(0.0), max_ulp: Some(0) }.check().is_ok());

    let exact = Tolerance::default();
    let loose = Tolerance { max_abs: Some(1e-2), max_ulp: Some(2) };

    let identical = StorageDiff::Buffer { cmp: Cmp { n: 4, ..Default::default() } };
    let small_float = StorageDiff::Buffer {
        cmp: Cmp { n: 4, n_diff: 1, max_ulp: Some(2), max_abs: 5e-3, nan_only_one_side: 0, signed_zero: 0 },
    };
    let signed_zero_only = StorageDiff::Buffer {
        cmp: Cmp { n: 4, n_diff: 1, max_ulp: None, max_abs: 0.0, nan_only_one_side: 0, signed_zero: 1 },
    };
    let one_side_nan = StorageDiff::Buffer {
        cmp: Cmp { n: 4, n_diff: 1, max_ulp: None, max_abs: 0.0, nan_only_one_side: 1, signed_zero: 0 },
    };
    let inf_diff = StorageDiff::Buffer {
        cmp: Cmp { n: 4, n_diff: 1, max_ulp: None, max_abs: f64::INFINITY, nan_only_one_side: 0, signed_zero: 0 },
    };

    assert!(evaluate_storage(Some(DType::Bf16), false, &identical, exact));
    assert!(!evaluate_storage(Some(DType::Bf16), false, &small_float, exact));
    assert!(evaluate_storage(Some(DType::Bf16), false, &small_float, loose));
    assert!(!evaluate_storage(
        Some(DType::Bf16),
        false,
        &small_float,
        Tolerance { max_abs: Some(1e-3), max_ulp: None }
    ));
    assert!(!evaluate_storage(Some(DType::Bf16), false, &small_float, Tolerance { max_abs: None, max_ulp: Some(1) }));
    // Signed zero fails strict default, passes float tolerance.
    assert!(!evaluate_storage(Some(DType::Bf16), false, &signed_zero_only, exact));
    assert!(evaluate_storage(Some(DType::Bf16), false, &signed_zero_only, loose));
    // Read-only, integer buffers, one-sided NaNs, inf diffs, and states always fail even with loose tolerances.
    assert!(!evaluate_storage(Some(DType::Bf16), true, &small_float, loose));
    assert!(!evaluate_storage(Some(DType::I64), false, &small_float, loose));
    assert!(!evaluate_storage(Some(DType::Bf16), false, &one_side_nan, loose));
    assert!(!evaluate_storage(Some(DType::Bf16), false, &inf_diff, loose));
    assert!(evaluate_storage(None, false, &StorageDiff::State { diff_bytes: 0, changed_blocks: vec![] }, exact));
    assert!(!evaluate_storage(
        None,
        false,
        &StorageDiff::State { diff_bytes: 1, changed_blocks: vec![[0, 64]] },
        loose
    ));
}

#[test]
fn replay_cli_checks_flags_and_invalid_dumps_before_cuda() {
    let help = Command::new(env!("CARGO_BIN_EXE_kern")).args(["replay", "--help"]).output().unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for flag in
        ["--kernels", "--candidate", "--manifest", "--call-label", "--call-index", "--max-abs", "--max-ulp", "--json"]
    {
        assert!(text.contains(flag), "missing `{flag}` in replay --help");
    }

    let temp = Temp::new();
    let after_only = temp.0.join("after-only");
    write_dump(&after_only, Phase::After, vec!["before images were not captured".into()], false);

    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kern"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .arg("replay")
            .args(args)
            .output()
            .unwrap()
    };

    let cases: &[(&[&str], &str)] = &[
        (&["no-such-dump"], "dump is incomplete"),
        (&[after_only.to_str().unwrap()], "not self-contained for replay"),
        (&[after_only.to_str().unwrap(), "--max-abs=-1"], "non-negative"),
        (&[after_only.to_str().unwrap(), "--call-label", "a", "--call-index", "0"], "cannot be used with"),
        (&[after_only.to_str().unwrap(), "--candidate", "a.json", "--manifest", "b.json"], "cannot be used with"),
    ];
    for (args, expected) in cases {
        let out = run(args);
        let msg = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {msg}");
        assert!(msg.contains(expected), "{args:?}: missing `{expected}` in {msg}");
    }
}
