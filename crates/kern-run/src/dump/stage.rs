//! The values arriving from a preceding pipeline stage, in the same shape
//! and at the same program invocation as a live pipeline transfer.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use kern_manifest::{cut::live_in, Manifest, Protocol};
use kern_runtime::Runtime;
use serde::Deserialize;

use super::plan::Selection;
use crate::{arrivals, Vars};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    program: String,
    invocation: u64,
    buffer: String,
    path: PathBuf,
}

pub(super) struct StageInputs {
    files: BTreeMap<String, BTreeMap<String, BTreeMap<u64, PathBuf>>>,
}

impl StageInputs {
    pub(super) fn check(path: Option<&Path>, m: &Manifest, p: &Protocol, selection: &Selection) -> Result<Self> {
        let incoming: BTreeSet<_> = arrivals(m, p).into_iter().collect();
        let mut files = BTreeMap::new();
        if !incoming.is_empty() {
            for forward in &p.forwards {
                let required = live_in(m, &m.programs[&forward.name].calls)
                    .into_iter()
                    .filter(|&name| incoming.contains(name))
                    .map(|name| (name.to_owned(), BTreeMap::new()))
                    .collect::<BTreeMap<_, _>>();
                files.insert(forward.name.clone(), required);
            }
        }
        if let Some(path) = path {
            let read_list = || format!("reading stage inputs {}", path.display());
            let file = File::open(path).with_context(read_list)?;
            let bindings: Vec<Binding> = serde_json::from_reader(BufReader::new(file)).with_context(read_list)?;
            for Binding { program, invocation, buffer, path: file } in bindings {
                let ctx = format!("stage input for `{program}` invocation {invocation}, buffer `{buffer}`");
                let entries = files
                    .get_mut(&program)
                    .and_then(|required| required.get_mut(&buffer))
                    .with_context(|| format!("{ctx}: not an incoming buffer of this forward"))?;
                let file = path.parent().unwrap_or(Path::new("")).join(file);
                ensure!(
                    file.metadata().with_context(|| format!("{ctx}: {}", file.display()))?.is_file(),
                    "{ctx}: {} is not a regular file",
                    file.display()
                );
                ensure!(entries.insert(invocation, file).is_none(), "{ctx}: duplicate entry");
            }
        }
        let inputs = Self { files };
        inputs.require_invocations(&selection.program, 0..=selection.invocation)?;
        Ok(inputs)
    }

    /// Check the inputs needed to reach the selected invocation before loading the device.
    pub(super) fn require_invocations(&self, program: &str, invocations: impl Iterator<Item = u64>) -> Result<()> {
        if let Some(required) = self.files.get(program).filter(|buffers| !buffers.is_empty()) {
            for i in invocations {
                for (name, entries) in required {
                    ensure!(
                        entries.contains_key(&i),
                        "missing stage input for `{program}` invocation {i}, buffer `{name}`"
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn write(&self, rt: &mut Runtime, program: &str, invocation: u64, vars: &Vars) -> Result<()> {
        let Some(required) = self.files.get(program) else { return Ok(()) };
        for (name, entries) in required {
            let ctx = format!("stage input for `{program}` invocation {invocation}, buffer `{name}`");
            let path = entries.get(&invocation).with_context(|| format!("missing {ctx}"))?;
            let mut file = File::open(path).with_context(|| format!("{ctx}: {}", path.display()))?;
            let bytes = rt.buffer_bytes_at(name, vars).with_context(|| ctx.clone())?;
            let size = file.metadata()?.len();
            ensure!(size == bytes, "{ctx}: expected {bytes} bytes, got {size} in {}", path.display());
            let mut data = vec![0; usize::try_from(bytes)?];
            file.read_exact(&mut data).with_context(|| format!("{ctx}: reading {}", path.display()))?;
            rt.write_input_at(name, &data, vars).with_context(|| ctx)?;
        }
        Ok(())
    }
}
