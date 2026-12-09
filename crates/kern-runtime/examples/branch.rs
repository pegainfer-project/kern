//! Branch gate: a program that branches on a flag a kernel wrote runs the
//! arm the flag names, eagerly and as one graph replayed across flips of
//! the flag, and the narrow arm sees its overridden var.
//!
//!   nvcc -cubin -arch=sm_103a -O3 -o target/cubins/branch.cubin tools/kernels-src/branch.cu
//!   cargo run --release -p kern-runtime --example branch -- --cubin target/cubins/branch.cubin [--gpu 0]
//!
//! `y` is zeroed, then the wide arm fills all `n` of it with 1 and the
//! narrow arm half of it with 2 (`n` overridden to `ceil(n / 2)`); a call
//! after the branch doubles `y` into `z` through a programmatic edge.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use kern_runtime::{Capacity, Runtime};
use serde_json::json;

const N: usize = 16;

fn main() {
    let mut cubin = PathBuf::from("target/cubins/branch.cubin");
    let mut gpu = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut v = || args.next().expect("value");
        match a.as_str() {
            "--cubin" => cubin = PathBuf::from(v()),
            "--gpu" => gpu = v().parse().unwrap(),
            _ => panic!("unknown arg {a}"),
        }
    }
    let bytes = std::fs::read(&cubin).expect("cubin");
    let sha = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&bytes));
    let kernels = std::env::temp_dir().join(format!("kern-branch-{}", std::process::id()));
    std::fs::create_dir_all(&kernels).unwrap();
    std::fs::write(kernels.join(format!("branch-{}.cubin", &sha[..12])), &bytes).unwrap();

    let kernel = |entry: &str, block: u32, params: serde_json::Value| {
        json!({"params": params, "impl": {"launches": [
            {"module": "branch", "entry": entry, "block": [block, 1, 1], "grid": [1, 1, 1], "pdl": true}]}})
    };
    let fill = |buf: &str, v: f32, set: Option<bool>| {
        let mut c = json!({"op": "fill", "args": [{"buf": buf}, {"var": "n"}, {"f32": v}]});
        if let Some(set) = set {
            c["on"] = json!({"flag": "wide", "set": set});
        }
        c
    };
    let mut narrow = fill("y", 2.0, Some(false));
    narrow["vars"] = json!({"n": {"ceil_div": ["n", 2]}});
    let calls = vec![
        fill("y", 0.0, None),
        json!({"op": "decide", "args": [{"buf": "x"}, {"buf": "wide"}]}),
        fill("y", 1.0, Some(true)),
        narrow,
        fill("w", 3.0, Some(true)),
        json!({"op": "double", "args": [{"buf": "y"}, {"buf": "z"}, {"var": "n"}]}),
    ];
    let f32n = |kind: &str| json!({"dtype": "f32", "shape": [N], "kind": kind});
    let manifest = json!({
        "schema_version": 7, "model": "branch",
        "vars": {"n": {"max": N}},
        "buffers": {
            "x": {"dtype": "f32", "shape": [1], "kind": "input"},
            "wide": {"dtype": "i32", "shape": [1], "kind": "workspace"},
            "y": f32n("output"), "z": f32n("output"), "w": f32n("output")
        },
        "modules": {"branch": {"source": "branch.cubin", "sha256": sha}},
        "ops": {
            "decide": kernel("kern_branch_decide", 32, json!(["in buffer<f32>", "out buffer<i32>"])),
            "fill": kernel("kern_branch_fill", 256, json!(["out buffer<f32>", "i32", "f32"])),
            "double": kernel("kern_branch_double", 256, json!(["in buffer<f32>", "out buffer<f32>", "i32"]))
        },
        "programs": {"round": {"batch": {"groups": 1, "rows": 1}, "graph": true, "calls": calls}}
    });
    let json = serde_json::to_string_pretty(&manifest).unwrap();
    let verified = kern_manifest::Verified::from_json(&json).unwrap_or_else(|e| panic!("{e}"));
    let capacity = Capacity { tokens: Some(1), slots: 1, landings: 0 };
    let mut rt = Runtime::load(&verified, &[&kernels], gpu, Some(capacity), None).unwrap();
    let vars = BTreeMap::from([("n".to_string(), N as u64)]);
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let mut ok = true;
    for graph in [false, true] {
        rt.set_eager(!graph);
        for run in 0..6 {
            let wide = run % 3 != 1;
            rt.write_input("x", &f32s(&[if wide { 1.0 } else { -1.0 }])).unwrap();
            rt.issue("round", &vars).unwrap();
            rt.synchronize().unwrap();
            let y: Vec<f32> = (0..N)
                .map(|i| {
                    if wide {
                        1.0
                    } else if i < N.div_ceil(2) {
                        2.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let z: Vec<f32> = y.iter().map(|v| 2.0 * v).collect();
            let got = |b: &str| rt.read_output(b).unwrap();
            if got("y") != f32s(&y) || got("z") != f32s(&z) {
                println!(
                    "{} run {run} (wide {wide}): y or z is not the {} arm's",
                    mode(graph),
                    if wide { "wide" } else { "narrow" }
                );
                ok = false;
            }
        }
        let runs = 200;
        let t = Instant::now();
        for _ in 0..runs {
            rt.issue("round", &vars).unwrap();
        }
        rt.synchronize().unwrap();
        println!("{}: {:.1} us a run", mode(graph), t.elapsed().as_secs_f64() * 1e6 / runs as f64);
    }
    if rt.read_output("w").unwrap() != f32s(&[3.0; N]) {
        println!("the wide arm's second call never ran");
        ok = false;
    }
    println!("{}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}

fn mode(graph: bool) -> &'static str {
    if graph {
        "graph"
    } else {
        "eager"
    }
}
