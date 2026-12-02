use std::process::Command;

use super::{fs, integers, json, payload, Artifact, Fixture, Result, Value};

fn cli(fixture: &Fixture, program: &str, ids: &str, invocation: u64, out: &str) -> Command {
    let mut cmd = fixture.dump("manifest.json", program, invocation, ids, out);
    cmd.args(["--call-label", "prefix", "--steps", "2"]);
    cmd
}

#[test]
#[ignore = "requires a CUDA GPU and nvcc"]
fn standalone_forwards_capture_real_prompt_tokens_or_sampled_continuations() -> Result<()> {
    let fixture = Fixture::new()?;
    // No tokenizer or EOS file. Every previous program increments the state
    // counter, including teacher-forced steps whose predictions are ignored.
    for (name, rows, samples, invocation, cursor, input) in [
        ("chunks", json!("rows"), false, 2, 4, 5),
        ("known", json!(1), false, 2, 2, 3),
        ("sampled", json!(1), true, 5, 5, 2025),
    ] {
        let mut manifest: Value = serde_json::from_str(&fixture.manifest)?;
        manifest["programs"]["step"]["batch"]["rows"] = rows;
        if !samples {
            manifest["buffers"]["out"].as_object_mut().unwrap().remove("fill");
        }
        fs::write(fixture.temp.0.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
        let output = cli(&fixture, "step", "1,2,3,4,5", invocation, name).output()?;
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
        let dir = fixture.temp.0.join(name);
        let artifact = Artifact::read(&dir)?;
        let observation = &artifact.metadata["observation"];
        let prefix = &observation["calls"][0];
        assert_eq!(
            (
                observation["invocation"].as_u64(),
                observation["cursor"].as_i64(),
                integers(&payload(&dir, prefix, "before", "buffer:ids")?)[0],
                integers(&payload(&dir, prefix, "before", "state:memory")?)[0]
            ),
            (Some(invocation), Some(cursor), input, invocation as i64),
            "{name}"
        );
        if name == "known" {
            let exhausted = cli(&fixture, "step", "1,2,3,4,5", 5, "exhausted").output()?;
            assert!(!exhausted.status.success());
            assert!(String::from_utf8_lossy(&exhausted.stderr).contains("no input is available for invocation 5"));
        }
    }
    // Each sequence can emit two tokens. The target writes work[0] - visits[0]
    // into the count, so prompt token 2 requests three from a four-token allocation.
    let mut round: Value = serde_json::from_str(&fixture.manifest)?;
    round["vars"]["groups"]["max"] = json!(2);
    round["programs"]["step"]["batch"]["rows"] = json!(2);
    round["buffers"]["out"]["shape"] = json!(["groups", 2]);
    round["buffers"]["other"]["fill"] = json!("count");
    let args = &mut round["programs"]["step"]["calls"][1]["args"];
    args[0] = json!({"buf":"work"});
    args[1] = json!({"buf":"visits"});
    fs::write(fixture.temp.0.join("manifest.json"), serde_json::to_vec(&round)?)?;
    let rejected = cli(&fixture, "step", "2", 0, "bad-count").output()?;
    let err = String::from_utf8_lossy(&rejected.stderr);
    assert!(!rejected.status.success() && err.contains("says 3 of the 2 rows are taken"), "{err}");
    assert!(!fixture.temp.0.join("bad-count/dump.json").exists());

    // The host schedules chunk and step even when a separate four-row round samples.
    let mut dual: Value = serde_json::from_str(&fixture.manifest)?;
    dual["programs"]["round"] = dual["programs"]["step"].clone();
    dual["programs"]["round"]["batch"]["rows"] = json!(4);
    dual["programs"]["step"]["calls"].as_array_mut().unwrap().truncate(1);
    dual["programs"]["chunk"] = dual["programs"]["step"].clone();
    dual["programs"]["chunk"]["batch"]["rows"] = json!("rows");
    fs::write(fixture.temp.0.join("manifest.json"), serde_json::to_vec(&dual)?)?;
    for (program, cursor, rows, token, previous) in [("chunk", 2, 1, 3, 1), ("step", 4, 1, 5, 3)] {
        let output = cli(&fixture, program, "1,2,3,4,5", 1, program)
            .args(["--rows", "1", "--prefill-tokens", "3", "--temperature", "0.8"])
            .output()?;
        assert!(output.status.success(), "{program}: {}", String::from_utf8_lossy(&output.stderr));
        let dir = fixture.temp.0.join(program);
        let artifact = Artifact::read(&dir)?;
        let observation = &artifact.metadata["observation"];
        let prefix = &observation["calls"][0];
        assert_eq!(
            (
                observation["cursor"].as_i64(),
                observation["vars"]["rows"].as_i64(),
                integers(&payload(&dir, prefix, "before", "buffer:ids")?)[0],
                integers(&payload(&dir, prefix, "before", "state:memory")?)[0]
            ),
            (Some(cursor), Some(rows), token, previous),
            "{program}"
        );
    }

    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU and nvcc"]
fn an_unreached_invocation_or_invalid_payload_leaves_its_destination_reusable() -> Result<()> {
    let fixture = Fixture::new()?;
    for (out, invocation, extra, reason) in [
        ("absent", 2, &[][..], "was not reached"),
        ("empty", 1, &["--stop-tokens", "2017"][..], "was not reached"),
        ("over-budget", 0, &["--max-bytes", "1"][..], "budget"),
        ("out-of-bounds", 0, &["--range", "state:memory=0:33"][..], "exceeds allocation"),
    ] {
        let path = fixture.temp.0.join(out);
        if out == "empty" {
            fs::create_dir(&path)?;
        }
        let rejected = cli(&fixture, "step", "7", invocation, out).args(extra).output()?;
        let stderr = String::from_utf8_lossy(&rejected.stderr);
        assert!(!rejected.status.success() && stderr.contains(reason), "{out}: {stderr}");
        assert!(rejected.stdout.is_empty(), "{out} printed generated text");
        if out == "empty" {
            assert!(fs::read_dir(&path)?.next().is_none());
        } else {
            assert!(!path.exists(), "{out} was created before capture");
        }
        let retry = cli(&fixture, "step", "7", 0, out).output()?;
        assert!(retry.status.success(), "retry {out}: {}", String::from_utf8_lossy(&retry.stderr));
        Artifact::read(&path)?;
    }
    Ok(())
}
