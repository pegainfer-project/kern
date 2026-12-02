//! Feed the cut head's live payloads back to the tail, including earlier invocations.

use std::process::Command;

use super::{cuda, fs, integers, json, payload, Artifact, Fixture};
use anyhow::{ensure, Context, Result};

fn run(cmd: &mut Command) -> Result<()> {
    let output = cmd.output()?;
    ensure!(output.status.success(), "{cmd:?}: {}", String::from_utf8_lossy(&output.stderr));
    Ok(())
}

fn cut_fixture(gpu: usize) -> Result<Fixture> {
    let fixture = Fixture::on_gpu(gpu, |m| {
        // Each stage owns its state. The tail adds the sampled token to its history.
        m["states"]["counter"] = json!({"bytes": 8});
        let calls = &mut m["programs"]["step"]["calls"];
        calls[0]["args"][2] = json!({"state": "counter"});
        calls[1]["args"][0] = json!({"buf": "work"});
        calls[1]["args"][1]["offset"] = json!(8); // Inside even a one-row transfer.
        calls[2]["args"][1] = json!({"buf": "out"});

        // A cut drops the whole model's row boundaries when no local call uses them.
        m["vars"]["groups"]["max"] = json!(2);
        m["programs"]["chunk"] = m["programs"]["step"].clone();
        m["programs"]["chunk"]["batch"] = json!({"groups":2,"rows":"rows"});
    })?;
    let mut cut = Command::new(env!("CARGO_BIN_EXE_kern"));
    run(cut.current_dir(&fixture.temp.0).args(["cut", "manifest.json", "--at", "1", "--out", "cut"]))?;
    Ok(fixture)
}

#[test]
#[ignore = "requires CUDA and nvcc; KERN_TEST_STAGE_GPU optionally selects a second device"]
fn cut_matches_the_whole_program_through_prompt_chunks_and_generated_steps() -> Result<()> {
    let gpu = cuda::gpu()?;
    let head = cut_fixture(gpu)?;
    let tail = cut_fixture(std::env::var("KERN_TEST_STAGE_GPU").ok().map(|v| v.parse()).transpose()?.unwrap_or(gpu))?;
    let prompt = "3,7,11";
    for program in ["chunk", "step"] {
        run(tail
            .dump("manifest.json", program, 1, prompt, &format!("whole-{program}"))
            .args(["--call-label", "target,suffix"]))?;
    }
    let whole = Artifact::read(&tail.temp.0.join("whole-step"))?;
    let samples = &whole.metadata["emitted"];
    let host_ids = format!("{prompt},{},{}", samples[1]["tokens"][0], samples[2]["tokens"][0]);

    // Point directly at each head dump's payload, relative to the input list.
    let list = head.temp.0.join("inputs.json");
    let mut bindings = Vec::new();
    for (program, i, bytes) in [("chunk", 0, 64), ("chunk", 1, 32), ("step", 0, 32), ("step", 1, 32)] {
        let out = format!("{program}-{i}");
        run(head
            .dump("cut/stage0.json", program, i, &host_ids, &out)
            .args(["--call-label", "prefix", "--prefill-tokens", "3", "--phase", "after"])
            .args(["--range", &format!("buffer:work=0:{bytes}")]))?;
        let dump = Artifact::read(&head.temp.0.join(&out))?;
        let blob = &dump.metadata["observation"]["calls"][0]["after"]["buffer:work"];
        let path = format!("{out}/{}", blob["path"].as_str().context("missing head payload")?);
        bindings.push(json!({"program":program, "invocation":i, "buffer":"work", "path":path}));
    }
    let replay = |program: &str, out: &str| {
        let mut cmd = tail.dump("cut/stage1.json", program, 1, prompt, out);
        cmd.args(["--call-label", "target,suffix", "--stage-inputs"]).arg(&list);
        cmd
    };

    fs::write(&list, serde_json::to_vec(&bindings[1..])?)?;
    for program in ["chunk", "step"] {
        let missing = replay(program, "missing").env("CUDA_VISIBLE_DEVICES", "").output()?;
        let err = String::from_utf8_lossy(&missing.stderr);
        assert!(
            !missing.status.success() && err.contains("missing stage input for `chunk` invocation 0, buffer `work`"),
            "{err}"
        );
        assert!(!tail.temp.0.join("missing").exists());
    }
    let mut short = bindings.clone();
    short[0]["path"] = bindings[1]["path"].clone();
    fs::write(&list, serde_json::to_vec(&short)?)?;
    let rejected = replay("chunk", "short").output()?;
    let err = String::from_utf8_lossy(&rejected.stderr);
    assert!(
        !rejected.status.success() && err.contains("invocation 0, buffer `work`: expected 64 bytes, got 32"),
        "{err}"
    );

    fs::write(&list, serde_json::to_vec(&bindings)?)?;
    // target sums the first two work values; suffix accumulates that token across invocations.
    for (program, cursor, activation, before, token) in [("chunk", 2, 13, 112, 126), ("step", 4, 362, 596, 824)] {
        run(&mut replay(program, &format!("split-{program}")))?;
        for tag in ["whole", "split"] {
            let dir = tail.temp.0.join(format!("{tag}-{program}"));
            let artifact = Artifact::read(&dir)?;
            let obs = &artifact.metadata["observation"];
            let target = &obs["calls"][0];
            let suffix = &obs["calls"][1];
            assert_eq!((&obs["cursor"], &obs["invocation"]), (&json!(cursor), &json!(1)));
            assert_eq!(integers(&payload(&dir, target, "before", "buffer:work")?)[0], activation);
            assert_eq!(integers(&payload(&dir, target, "after", "buffer:out")?)[0], token);
            assert_eq!(integers(&payload(&dir, suffix, "before", "state:memory")?), [0, 0, before, 0]);
            assert_eq!(integers(&payload(&dir, suffix, "after", "state:memory")?), [0, 0, before + token, 0]);
        }
    }
    Ok(())
}
