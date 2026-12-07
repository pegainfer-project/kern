use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{ensure, Context, Result};
use cudarc::driver::CudaContext;
use sha2::{Digest, Sha256};

pub fn gpu() -> Result<usize> {
    env::var("KERN_TEST_GPU").as_deref().unwrap_or("0").parse().context("invalid KERN_TEST_GPU ordinal")
}

/// Compile the fixture for the same logical CUDA device that will load it.
pub fn cubin(gpu: usize, dir: &Path, source: &str) -> Result<String> {
    let device = CudaContext::new(gpu).with_context(|| format!("opening CUDA device {gpu}"))?;
    let (major, minor) = device.compute_capability()?;
    let arch = format!("sm_{major}{minor}");
    let nvcc = ["CUDA_HOME", "CUDA_PATH"]
        .into_iter()
        .filter_map(env::var_os)
        .map(|root| PathBuf::from(root).join("bin/nvcc"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| "nvcc".into());
    let input = dir.join("fixture.cu");
    let output = dir.join("fixture.cubin");
    fs::write(&input, source)?;
    let compiled = Command::new(&nvcc)
        .args(["-cubin", "-arch", &arch, "-O2"])
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .with_context(|| format!("running {} for {arch} on CUDA device {gpu}", nvcc.display()))?;
    ensure!(
        compiled.status.success(),
        "{} failed for {arch} on CUDA device {gpu}: {}",
        nvcc.display(),
        String::from_utf8_lossy(&compiled.stderr)
    );
    Ok(hex::encode(Sha256::digest(fs::read(output)?)))
}
