//! Assembling weight buffers out of checkpoint tensors. A weight buffer's
//! `bind` lists the tensors (or rectangles of them) that make it up, laid
//! end to end. [`Tensors`] is where they come from: safetensors or GGUF
//! artifacts, as files or as bytes in this process's memory. [`plan`] is the pure part: it turns
//! one buffer's segments into byte copies and checks that they tile the
//! buffer exactly, so the shell that runs them has nothing left to decide.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use kern_manifest::types::{Buffer, DType, Ranges, TensorSource};

use crate::error::{bail, Error, Result};
use crate::gguf;

/// Bytes a copy can read: a slice of this process's memory or a span of a
/// file. A file's bytes are read as they are copied, not mapped: a
/// `pread` is the page cache's own copy and scales with readers, where
/// memcpy out of a mapping pays a page fault per page on one lock (a
/// GB300 reading a checkpoint on Ceph: 32 readers 109 GiB/s against 27).
#[derive(Debug, Clone, Copy)]
pub enum Blob<'a> {
    Host(&'a [u8]),
    File { file: &'a File, at: u64, bytes: u64 },
}

impl PartialEq for Blob<'_> {
    fn eq(&self, other: &Self) -> bool {
        use std::os::unix::io::AsRawFd;
        match (self, other) {
            (Self::Host(a), Self::Host(b)) => a == b,
            (Self::File { file: f, at, bytes }, Self::File { file: g, at: at2, bytes: bytes2 }) => {
                (f.as_raw_fd(), at, bytes) == (g.as_raw_fd(), at2, bytes2)
            }
            _ => false,
        }
    }
}

impl Eq for Blob<'_> {}

impl<'a> Blob<'a> {
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Host(s) => s.len() as u64,
            Self::File { bytes, .. } => *bytes,
        }
    }

    /// `len` bytes from `at`; `None` past the end.
    pub fn slice(&self, at: u64, len: u64) -> Option<Blob<'a>> {
        if at.checked_add(len)? > self.bytes() {
            return None;
        }
        Some(match *self {
            Self::Host(s) => Self::Host(&s[at as usize..(at + len) as usize]),
            Self::File { file, at: from, .. } => Self::File { file, at: from + at, bytes: len },
        })
    }

    /// Bytes `from..from + out.len()` of host or file bytes into `out`.
    pub(crate) fn read(&self, from: u64, out: &mut [u8]) -> Result<()> {
        match *self {
            Self::Host(s) => out.copy_from_slice(&s[from as usize..from as usize + out.len()]),
            Self::File { file, at, .. } => file
                .read_exact_at(out, at + from)
                .map_err(|e| Error::WeightArtifact(format!("reading checkpoint bytes: {e}")))?,
        }
        Ok(())
    }
}

/// One checkpoint tensor: its dtype, its shape and its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor<'a> {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub data: Blob<'a>,
}

/// The tensors of a checkpoint's artifacts (a model's shards, a draft's
/// next to them): their headers parsed and every tensor name indexed. An artifact
/// is a safetensors file or a GGUF file, told apart by how it opens, and
/// one checkpoint may hold both. Only headers are read; a tensor's bytes
/// are a span of the artifact it is in, a file ([`Tensors::open`]) or
/// bytes already in memory ([`Tensors::parse`]). A name that appears
/// in more than one artifact is ambiguous and refused.
pub struct Tensors<'a> {
    sources: Vec<(Source<'a>, u64)>,
    tensors: BTreeMap<String, (usize, Info)>,
}

enum Source<'a> {
    Bytes(&'a [u8]),
    File(File),
}

/// A tensor as the header declares it: offsets are into the data section.
pub(crate) struct Info {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) at: u64,
    pub(crate) end: u64,
}

impl<'a> Tensors<'a> {
    pub fn parse(blobs: &[&'a [u8]]) -> Result<Self> {
        let sources = blobs
            .iter()
            .map(|b| {
                let read = |at: usize, out: &mut [u8]| {
                    out.copy_from_slice(b.get(at..at + out.len())?);
                    Some(())
                };
                let (data, tensors) = header(read, b.len())?;
                Ok(((Source::Bytes(b), data), tensors))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::index(sources)
    }

    /// Every path is one artifact, or a directory standing for every
    /// `.safetensors` in it (a checkpoint's shards) in name order. A GGUF
    /// file is always named itself, each shard of a split one too: a
    /// directory of them is as often a model, its draft and its
    /// projector, which reuse tensor names.
    pub fn open(paths: &[impl AsRef<Path>]) -> Result<Self> {
        let files = paths.iter().map(|p| shards(p.as_ref())).collect::<Result<Vec<_>>>()?;
        let sources = files
            .iter()
            .flatten()
            .map(|p| {
                let io = |e: std::io::Error| Error::WeightArtifact(format!("weights {}: {e}", p.display()));
                let file = File::open(p).map_err(io)?;
                let len = file.metadata().map_err(io)?.len() as usize;
                let (data, tensors) =
                    header(|at, out| file.read_exact_at(out, at as u64).ok(), len).map_err(|e| e.at(p))?;
                Ok(((Source::File(file), data), tensors))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::index(sources)
    }

    fn index(sources: Vec<((Source<'a>, u64), BTreeMap<String, Info>)>) -> Result<Self> {
        let n = sources.len();
        let mut tensors = BTreeMap::new();
        let (sources, headers): (Vec<_>, Vec<_>) = sources.into_iter().unzip();
        for (i, h) in headers.into_iter().enumerate() {
            for (name, info) in h {
                if tensors.insert(name.clone(), (i, info)).is_some() {
                    bail!(WeightArtifact, "tensor `{name}` is in more than one of the {n} artifact(s)");
                }
            }
        }
        Ok(Self { sources, tensors })
    }
}

fn shards(p: &Path) -> Result<Vec<PathBuf>> {
    if !p.is_dir() {
        return Ok(vec![p.to_path_buf()]);
    }
    let io = |e: std::io::Error| Error::WeightArtifact(format!("weights dir {}: {e}", p.display()));
    let mut files: Vec<PathBuf> = std::fs::read_dir(p)
        .map_err(io)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|f| f.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    if files.is_empty() {
        bail!(WeightArtifact, "weights dir {}: no .safetensors in it", p.display());
    }
    files.sort();
    Ok(files)
}

impl Error {
    fn at(self, p: &Path) -> Error {
        match self {
            Error::WeightArtifact(m) => Error::WeightArtifact(format!("{m} ({})", p.display())),
            e => e,
        }
    }
}

/// The header of an artifact `len` bytes long, read through `read` (bytes
/// at an offset, `None` past the end): where its data section starts, and
/// every tensor in it with its offsets checked against the section. An
/// artifact that opens with the GGUF magic is a GGUF file; anything else
/// is read as safetensors, which opens with its header's length and
/// would need a header of 1,179,993,927 bytes to open the same way.
fn header(read: impl Fn(usize, &mut [u8]) -> Option<()>, len: usize) -> Result<(u64, BTreeMap<String, Info>)> {
    let mut magic = [0u8; 4];
    if read(0, &mut magic).is_some() && magic == gguf::MAGIC {
        return gguf::header(read, len);
    }
    let bad = |what: &str| Error::WeightArtifact(format!("unparseable safetensors: {what}"));
    let mut n = [0u8; 8];
    read(0, &mut n).ok_or_else(|| bad("no header length"))?;
    let n = u64::from_le_bytes(n);
    if n > len.saturating_sub(8) as u64 {
        return Err(bad("header longer than the artifact"));
    }
    let mut json = vec![0u8; n as usize];
    read(8, &mut json).ok_or_else(|| bad("header longer than the artifact"))?;
    let data = 8 + n;
    let entries: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&json).map_err(|e| bad(&format!("header: {e}")))?;
    let mut tensors = BTreeMap::new();
    for (name, v) in entries.into_iter().filter(|(k, _)| k != "__metadata__") {
        let field = |k: &str| v.get(k).cloned().ok_or_else(|| bad(&format!("tensor `{name}` has no `{k}`")));
        let dtype = field("dtype")?.as_str().ok_or_else(|| bad(&format!("tensor `{name}`: dtype")))?.to_string();
        let shape: Vec<u64> =
            serde_json::from_value(field("shape")?).map_err(|_| bad(&format!("tensor `{name}`: shape")))?;
        let [at, end]: [u64; 2] = serde_json::from_value(field("data_offsets")?)
            .map_err(|_| bad(&format!("tensor `{name}`: data_offsets")))?;
        if at > end || data + end > len as u64 {
            return Err(bad(&format!("tensor `{name}`: data_offsets [{at}, {end}) outside the artifact")));
        }
        tensors.insert(name, Info { dtype, shape, at, end });
    }
    Ok((data, tensors))
}

impl Tensors<'_> {
    /// What identifies these artifacts without reading a tensor: a
    /// SHA-256 over each one's length and header (every tensor's dtype,
    /// shape and offset), in the order they were given. Two checkpoints
    /// with the same tensors laid out the same way but different values
    /// are told apart by nothing cheaper.
    pub fn digest(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for (source, data) in &self.sources {
            let mut header = vec![0u8; *data as usize];
            let len = match source {
                Source::Bytes(b) => {
                    header.copy_from_slice(&b[..*data as usize]);
                    b.len() as u64
                }
                Source::File(file) => {
                    let io = |e: std::io::Error| Error::WeightArtifact(format!("reading a checkpoint header: {e}"));
                    file.read_exact_at(&mut header, 0).map_err(io)?;
                    file.metadata().map_err(io)?.len()
                }
            };
            h.update(len.to_le_bytes());
            h.update(&header);
        }
        Ok(h.finalize().into())
    }

    /// Look up one tensor by name. Fails, naming the tensor, if it is
    /// missing or its dtype has no manifest equivalent; the bytes are
    /// the whole tensor, row-major.
    pub fn find(&self, name: &str) -> Result<Tensor<'_>> {
        let Some((i, t)) = self.tensors.get(name) else {
            bail!(WeightArtifact, "tensor `{name}` is in none of the {} artifact(s)", self.sources.len());
        };
        let Some(dtype) = dtype_named(&t.dtype) else {
            bail!(WeightArtifact, "tensor `{name}`: dtype {} has no manifest dtype", t.dtype);
        };
        let (source, data) = &self.sources[*i];
        let data = match source {
            Source::Bytes(b) => Blob::Host(&b[(data + t.at) as usize..(data + t.end) as usize]),
            Source::File(file) => Blob::File { file, at: data + t.at, bytes: t.end - t.at },
        };
        Ok(Tensor { dtype, shape: t.shape.clone(), data })
    }
}

/// The manifest dtype a checkpoint's dtype name (`BF16`, `F8_E4M3`, …)
/// stands for, safetensors and GGUF spelling the ones they share alike;
/// `None` for one the manifest has no word for.
fn dtype_named(name: &str) -> Option<DType> {
    Some(match name {
        "BF16" => DType::Bf16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F8_E4M3" => DType::Fp8E4m3,
        "F8_E8M0" => DType::Fp8E8m0,
        "I8" => DType::I8,
        "I32" => DType::I32,
        "U32" => DType::U32,
        "I64" => DType::I64,
        "U64" => DType::U64,
        "U8" => DType::U8,
        _ => return None,
    })
}

/// One copy: `rows` rows of `width` bytes, `pitch` apart in `src`, landing
/// contiguously at byte `dst` of the buffer. `pitch == width` is a plain
/// memcpy. `src` starts at the first byte copied and ends at the last.
/// `rows` rows of `width` bytes, `pitch` apart in the source, `dst_pitch`
/// apart in the buffer (`width` for a contiguous landing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Copy<'a> {
    pub dst: u64,
    pub src: Blob<'a>,
    pub width: u64,
    pub rows: u64,
    pub pitch: u64,
    pub dst_pitch: u64,
}

/// The copies that assemble weight buffer `name` (`bytes` long) from its
/// segments, looked up by tensor name. Every segment's dtype is the
/// buffer's, its tensor's bytes are its shape's worth, its ranges lie
/// inside the tensor read as `[rows, cols]`, and the segments add up to
/// the buffer exactly. A rank-selected tensor or range is this rank's
/// entry of its table. An interleaved segment is two copies, each landing
/// its blocks a stride of two apart.
pub(crate) fn plan<'a>(
    name: &str,
    b: &Buffer,
    bytes: u64,
    lookup: impl Fn(&str) -> Result<Tensor<'a>>,
    rank: impl Fn(&str) -> Option<u64>,
) -> Result<Vec<Copy<'a>>> {
    let elt = b.dtype.bytes();
    let mut copies = Vec::with_capacity(b.bind.len());
    let mut dst = 0u64;
    for (i, s) in b.bind.iter().enumerate() {
        let ctx = || format!("weight `{name}` bind[{i}] (`{}`)", s.tensor);
        let source = |t: &TensorSource| -> Result<Tensor<'a>> {
            let tensor = match t {
                TensorSource::Named(name) => name,
                TensorSource::Ranked { group, tensors } => select(&ctx, &rank, group, tensors, "tensor")?,
            };
            let t = lookup(tensor)?;
            if t.dtype != b.dtype {
                bail!(WeightArtifact, "{}: checkpoint tensor is {}, buffer declares {}", ctx(), t.dtype, b.dtype);
            }
            let (rows, cols) = matrix(&t.shape);
            if t.data.bytes() != rows * cols * elt {
                bail!(WeightArtifact, "{}: {} bytes for shape {:?} of {}", ctx(), t.data.bytes(), t.shape, t.dtype);
            }
            Ok(t)
        };
        let t = source(&s.tensor)?;
        let (rows, cols) = matrix(&t.shape);
        if let Some(il) = &s.interleave {
            let other = source(&il.with)?;
            if other.shape != t.shape {
                bail!(
                    WeightArtifact,
                    "{}: interleaves `{}` of shape {:?} with shape {:?}",
                    ctx(),
                    il.with,
                    other.shape,
                    t.shape
                );
            }
            if il.rows == 0 || rows % il.rows != 0 {
                bail!(WeightArtifact, "{}: {rows} rows are not blocks of {}", ctx(), il.rows);
            }
            let block = il.rows * cols * elt;
            let n = rows / il.rows;
            for (k, half) in [t, other].into_iter().enumerate() {
                let src = half.data.slice(0, block * n).expect("the whole tensor");
                copies.push(Copy {
                    dst: dst + k as u64 * block,
                    src,
                    width: block,
                    rows: n,
                    pitch: block,
                    dst_pitch: 2 * block,
                });
            }
            dst += 2 * block * n;
            continue;
        }
        let selected = |r: &Option<Ranges>, what: &str| -> Result<Option<[u64; 2]>> {
            Ok(match r {
                None => None,
                Some(Ranges::Range(r)) => Some(*r),
                Some(Ranges::Ranked { group, ranges }) => Some(*select(&ctx, &rank, group, ranges, what)?),
            })
        };
        let [r0, r1] = range(&ctx, "rows", selected(&s.rows, "row range")?, rows)?;
        let [c0, c1] = range(&ctx, "cols", selected(&s.cols, "column range")?, cols)?;
        let (width, pitch, rows) = ((c1 - c0) * elt, cols * elt, r1 - r0);
        let span = if rows == 0 { 0 } else { pitch * (rows - 1) + width };
        // The ranges were checked against the shape, and the bytes are
        // the shape's worth: the rectangle is inside the tensor.
        let src = t.data.slice(r0 * pitch + c0 * elt, span).expect("rectangle inside the tensor");
        copies.push(Copy { dst, src, width, rows, pitch, dst_pitch: width });
        dst += width * rows;
    }
    if dst != bytes {
        bail!(
            WeightArtifact,
            "weight `{name}`: its {} bound segment(s) total {dst} bytes, the buffer is {bytes}",
            b.bind.len()
        );
    }
    Ok(copies)
}

/// This rank's entry of a per-rank table (`what` names the entries).
fn select<'a, T>(
    ctx: &dyn Fn() -> String,
    rank: &dyn Fn(&str) -> Option<u64>,
    group: &str,
    table: &'a [T],
    what: &str,
) -> Result<&'a T> {
    let index = rank(group).ok_or_else(|| Error::WeightArtifact(format!("{}: no rank for `{group}`", ctx())))?;
    table
        .get(index as usize)
        .ok_or_else(|| Error::WeightArtifact(format!("{}: rank {index} outside {what} table", ctx())))
}

/// A tensor as a matrix: its first axis by the product of the rest (a
/// vector is one row).
fn matrix(shape: &[u64]) -> (u64, u64) {
    match shape {
        [] => (1, 1),
        [n] => (1, *n),
        [r, rest @ ..] => (*r, rest.iter().product()),
    }
}

fn range(ctx: &dyn Fn() -> String, axis: &str, r: Option<[u64; 2]>, extent: u64) -> Result<[u64; 2]> {
    match r {
        None => Ok([0, extent]),
        Some([from, to]) if to <= extent => Ok([from, to]),
        Some([from, to]) => {
            Err(Error::WeightArtifact(format!("{}: {axis} [{from}, {to}) outside the tensor's {extent}", ctx())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kern_manifest::types::{BufferKind, Dim, Interleave, Segment};

    fn weight(dtype: DType, shape: &[u64], bind: Vec<Segment>) -> Buffer {
        Buffer {
            dtype,
            shape: shape.iter().map(|&d| Dim::Const(d)).collect(),
            kind: BufferKind::Weight,
            placement: Default::default(),
            fill: None,
            domain: None,
            export: false,
            of: None,
            group: None,
            bind,
        }
    }

    fn seg(tensor: &str, rows: Option<[u64; 2]>, cols: Option<[u64; 2]>) -> Segment {
        Segment {
            tensor: tensor.to_string().into(),
            rows: rows.map(Into::into),
            cols: cols.map(Into::into),
            interleave: None,
        }
    }

    // One byte pool; every tensor's bytes are its offsets into it, so a
    // copy's `src` says where it starts.
    static POOL: [u8; 512] = {
        let mut p = [0u8; 512];
        let mut i = 0;
        while i < 512 {
            p[i] = i as u8;
            i += 1;
        }
        p
    };

    fn lookup(name: &str) -> Result<Tensor<'static>> {
        let (offset, dtype, shape): (usize, _, Vec<u64>) = match name {
            "q" => (0, DType::Bf16, vec![8, 4]),
            "k" => (64, DType::Bf16, vec![2, 4]),
            "fc" => (100, DType::Bf16, vec![4, 8]),
            "conv" => (200, DType::Bf16, vec![6, 1, 4]),
            "a_f32" => (300, DType::F32, vec![4]),
            "v" => (316, DType::Bf16, vec![8, 4]),
            "short" => (400, DType::Bf16, vec![8, 4]),
            _ => return Err(Error::WeightArtifact(format!("no `{name}`"))),
        };
        let bytes = if name == "short" { 60 } else { shape.iter().product::<u64>() as usize * dtype.bytes() as usize };
        Ok(Tensor { dtype, shape, data: Blob::Host(&POOL[offset..offset + bytes]) })
    }

    fn at(offset: usize, len: usize) -> Blob<'static> {
        Blob::Host(&POOL[offset..offset + len])
    }

    #[test]
    fn a_plan_is_one_copy_per_segment() {
        // Two whole tensors concatenated: contiguous copies end to end.
        let b = weight(DType::Bf16, &[10, 4], vec![seg("q", None, None), seg("k", None, None)]);
        assert_eq!(
            plan("qk", &b, 80, lookup, |_| None).unwrap(),
            [
                Copy { dst: 0, src: at(0, 64), width: 8, rows: 8, pitch: 8, dst_pitch: 8 },
                Copy { dst: 64, src: at(64, 16), width: 8, rows: 2, pitch: 8, dst_pitch: 8 },
            ]
        );
        // A column block is a strided copy: from its first byte to its last.
        let b = weight(DType::Bf16, &[4, 4], vec![seg("fc", None, Some([4, 8]))]);
        assert_eq!(
            plan("fc.1", &b, 32, lookup, |_| None).unwrap(),
            [Copy { dst: 0, src: at(108, 56), width: 8, rows: 4, pitch: 16, dst_pitch: 8 }]
        );
        // A row range skips the leading rows.
        let b = weight(DType::Bf16, &[3, 4], vec![seg("q", Some([5, 8]), None)]);
        assert_eq!(
            plan("q.tail", &b, 24, lookup, |_| None).unwrap(),
            [Copy { dst: 0, src: at(40, 24), width: 8, rows: 3, pitch: 8, dst_pitch: 8 }]
        );
        // Trailing axes fold into columns.
        let b = weight(DType::Bf16, &[6, 4], vec![seg("conv", None, None)]);
        assert_eq!(
            plan("conv", &b, 48, lookup, |_| None).unwrap(),
            [Copy { dst: 0, src: at(200, 48), width: 8, rows: 6, pitch: 8, dst_pitch: 8 }]
        );
    }

    #[test]
    fn a_plan_refuses_what_does_not_tile_the_buffer() {
        let err = |b: &Buffer, bytes| plan("w", b, bytes, lookup, |_| None).unwrap_err().to_string();
        // Wrong dtype.
        let b = weight(DType::Bf16, &[4], vec![seg("a_f32", None, None)]);
        assert!(err(&b, 8).contains("checkpoint tensor is f32, buffer declares bf16"));
        // Bytes that are not the shape's worth.
        let b = weight(DType::Bf16, &[8, 4], vec![seg("short", None, None)]);
        assert!(err(&b, 64).contains("60 bytes for shape [8, 4]"));
        // Ranges outside the tensor.
        let b = weight(DType::Bf16, &[8, 4], vec![seg("q", Some([4, 9]), None)]);
        assert!(err(&b, 64).contains("rows [4, 9) outside the tensor's 8"));
        let b = weight(DType::Bf16, &[8, 4], vec![seg("q", None, Some([2, 6]))]);
        assert!(err(&b, 64).contains("cols [2, 6) outside the tensor's 4"));
        // Segments that do not add up.
        let b = weight(DType::Bf16, &[8, 4], vec![seg("q", Some([0, 4]), None)]);
        assert!(err(&b, 64).contains("total 32 bytes, the buffer is 64"));
        // A tensor the checkpoint does not have.
        let b = weight(DType::Bf16, &[8, 4], vec![seg("missing", None, None)]);
        assert!(err(&b, 64).contains("no `missing`"));
    }

    #[test]
    fn ranked_segments_take_the_ranks_entry() {
        let mut b = weight(DType::Bf16, &[2, 4], vec![seg("q", None, None)]);
        b.bind[0].tensor = TensorSource::Ranked { group: "ep".into(), tensors: vec!["q".into(), "k".into()] };
        let rank = |g: &str| (g == "ep").then_some(1);
        assert_eq!(
            plan("e", &b, 16, lookup, rank).unwrap(),
            [Copy { dst: 0, src: at(64, 16), width: 8, rows: 2, pitch: 8, dst_pitch: 8 }]
        );
        b.bind[0].tensor = TensorSource::Named("q".into());
        b.bind[0].rows = Some(Ranges::Ranked { group: "ep".into(), ranges: vec![[0, 2], [2, 4]] });
        assert_eq!(
            plan("e", &b, 16, lookup, rank).unwrap(),
            [Copy { dst: 0, src: at(16, 16), width: 8, rows: 2, pitch: 8, dst_pitch: 8 }]
        );
        let e = plan("e", &b, 16, lookup, |_| None).unwrap_err().to_string();
        assert!(e.contains("no rank for `ep`"), "{e}");
        let e = plan("e", &b, 16, lookup, |_| Some(2)).unwrap_err().to_string();
        assert!(e.contains("rank 2 outside row range table"), "{e}");
        // A sharded table's last slice may overlap the one before it, so
        // every rank's slice is the same size.
        b.bind[0].rows = Some(Ranges::Ranked { group: "ep".into(), ranges: vec![[0, 3], [3, 6], [5, 8]] });
        let b = weight(DType::Bf16, &[3, 4], b.bind);
        let slice = |r| plan("shard", &b, 24, lookup, move |_| r).map(|c| c[0].src);
        assert_eq!(
            (slice(Some(0)).unwrap(), slice(Some(1)).unwrap(), slice(Some(2)).unwrap()),
            (at(0, 24), at(24, 24), at(40, 24))
        );
    }

    #[test]
    fn columns_select_by_rank_and_interleaves_alternate_blocks() {
        // Rank 1's right half of every row of fc: a strided rectangle.
        let mut b = weight(DType::Bf16, &[4, 4], vec![seg("fc", None, None)]);
        b.bind[0].cols = Some(Ranges::Ranked { group: "tp".into(), ranges: vec![[0, 4], [4, 8]] });
        let rank = |g: &str| (g == "tp").then_some(1);
        assert_eq!(
            plan("half", &b, 32, lookup, rank).unwrap(),
            [Copy { dst: 0, src: at(108, 56), width: 8, rows: 4, pitch: 16, dst_pitch: 8 }]
        );
        // q and v in blocks of 2 rows: two copies, each landing every other block.
        let mut b = weight(DType::Bf16, &[16, 4], vec![seg("q", None, None)]);
        b.bind[0].interleave = Some(Interleave { with: "v".to_string().into(), rows: 2 });
        assert_eq!(
            plan("qk", &b, 128, lookup, rank).unwrap(),
            [
                Copy { dst: 0, src: at(0, 64), width: 16, rows: 4, pitch: 16, dst_pitch: 32 },
                Copy { dst: 16, src: at(316, 64), width: 16, rows: 4, pitch: 16, dst_pitch: 32 },
            ]
        );
        b.bind[0].interleave = Some(Interleave { with: "v".to_string().into(), rows: 3 });
        let e = plan("qk", &b, 128, lookup, rank).unwrap_err().to_string();
        assert!(e.contains("8 rows are not blocks of 3"), "{e}");
        b.bind[0].interleave = Some(Interleave { with: "k".to_string().into(), rows: 2 });
        let e = plan("qk", &b, 128, lookup, rank).unwrap_err().to_string();
        assert!(e.contains("interleaves `k`"), "{e}");
    }

    #[test]
    fn checkpoint_dtypes_are_named_the_safetensors_way() {
        assert_eq!(dtype_named("BF16"), Some(DType::Bf16));
        assert_eq!(dtype_named("F8_E4M3"), Some(DType::Fp8E4m3));
        assert_eq!(dtype_named("F8_E8M0"), Some(DType::Fp8E8m0));
        assert_eq!((dtype_named("F64"), dtype_named("bf16")), (None, None));
    }
}
