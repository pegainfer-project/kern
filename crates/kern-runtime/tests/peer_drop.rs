//! Ranks whose peers are mapped tear down together: each rank drops its
//! runtime on its own thread at the same moment, cycle after cycle.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Barrier, Mutex};

use kern_manifest::Verified;
use kern_runtime::{Capacity, PeerHandle, Runtime, Topology};

const CYCLES: usize = 64;

/// Rank `rank` marks its slot in every member's `flags`.
const TOUCH: &str = r#"
extern "C" __global__ void kern_peer_touch(unsigned* flags, const unsigned long long* peers, int rank, int n) {
    int q = threadIdx.x;
    if (q < n) reinterpret_cast<unsigned*>(peers[q])[rank] = 1u;
    if (q == 0) flags[n] = flags[n] + 1u;
}
"#;

fn cubin(dir: &Path) -> String {
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let (major, minor) = ctx.compute_capability().unwrap();
    let nvcc = ["CUDA_HOME", "CUDA_PATH"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|root| PathBuf::from(root).join("bin/nvcc"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| "nvcc".into());
    let (src, out) = (dir.join("touch.cu"), dir.join("touch.cubin"));
    std::fs::write(&src, TOUCH).unwrap();
    let built = Command::new(&nvcc)
        .args(["-cubin", "-arch", &format!("sm_{major}{minor}"), "-O2"])
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(built.status.success(), "nvcc: {}", String::from_utf8_lossy(&built.stderr));
    hex::encode(<sha2::Sha256 as sha2::Digest>::digest(std::fs::read(out).unwrap()))
}

fn manifest(n: usize, sha: &str) -> Verified {
    let m = serde_json::json!({
        "schema_version": 7, "model": "peer-drop", "vars": {}, "states": {},
        "topology": {"groups": {"tp": n}},
        "buffers": {
            "flags": {"kind": "carry", "dtype": "u32", "shape": [n + 1], "export": true},
            "flags_peers": {"kind": "peer", "dtype": "u64", "shape": [n], "of": "flags", "group": "tp"}
        },
        "modules": {"touch": {"source": "touch.cubin", "sha256": sha}},
        "ops": {"touch": {
            "params": ["inout buffer<u32>", "in buffer<u64>", "i32", "i32"],
            "impl": {"launches": [{"module": "touch", "entry": "kern_peer_touch", "block": [32, 1, 1], "grid": [1, 1, 1]}]}
        }},
        "programs": {"step": {"calls": [{"op": "touch", "args": [
            {"buf": "flags"}, {"buf": "flags_peers"}, {"rank": "tp"}, {"i32": n}
        ]}]}}
    });
    Verified::from_json(&m.to_string()).unwrap()
}

#[test]
#[ignore = "requires two CUDA GPUs and nvcc"]
fn ranks_with_mapped_peers_drop_together_on_their_own_threads() {
    let n = cudarc::driver::CudaContext::device_count().unwrap() as usize;
    assert!(n >= 2, "needs two GPUs, found {n}");
    let dir = std::env::temp_dir().join(format!("kern-peer-drop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let m = manifest(n, &cubin(&dir));
    for _ in 0..CYCLES {
        let posted: Mutex<Vec<Option<BTreeMap<String, PeerHandle>>>> = Mutex::new(vec![None; n]);
        let gate = Barrier::new(n);
        std::thread::scope(|s| {
            for rank in 0..n {
                let (m, dir, posted, gate) = (&m, &dir, &posted, &gate);
                s.spawn(move || {
                    let topo = Topology::one("tp", rank as u64, n as u64);
                    let cap = Capacity { tokens: Some(1), slots: 1, landings: 0 };
                    let mut rt = Runtime::load(m, &[dir], rank, Some(cap), Some(&topo)).unwrap();
                    posted.lock().unwrap()[rank] = Some(rt.export_handles().unwrap());
                    gate.wait();
                    let members: Vec<_> = posted.lock().unwrap().iter().map(|h| h.clone().unwrap()).collect();
                    rt.import_peers("tp", &members).unwrap();
                    gate.wait();
                    rt.run("step", &BTreeMap::new()).unwrap();
                    gate.wait();
                    drop(rt);
                });
            }
        });
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
