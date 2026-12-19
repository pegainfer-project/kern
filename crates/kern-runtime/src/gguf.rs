//! The GGUF container as a weight artifact. A GGUF file is a header (a
//! version, metadata key/values, one record per tensor) and an aligned data
//! section; [`header`] reads the first and says where each tensor's bytes
//! are in the second, in the terms a safetensors header uses, so a bind
//! looks a tensor up the same way whichever container it came from.
//!
//! Two things are GGUF's own. Dimensions are stored innermost first and
//! padded with ones, so a `[rows, cols]` matrix arrives as
//! `[cols, rows, 1, 1]`; shapes leave here row-major. And most tensor
//! types are block-packed: a row of `n` values is `n / block` records of a
//! fixed size, each holding scales and codes for `block` values. Those
//! are sized here, so a file holding them opens and its other tensors
//! bind, but they keep their own type's name, which is no manifest dtype:
//! binding one is refused by name. Record sizes repeat across encodings
//! (a 256-value block is 144 bytes in four of them), so bytes alone
//! cannot say that a kernel is reading the encoding it was written for.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::weights::Info;

pub(crate) const MAGIC: [u8; 4] = *b"GGUF";

/// The alignment of the data section and of every tensor in it, unless
/// `general.alignment` says otherwise.
const ALIGNMENT: u64 = 32;

/// A tensor record carries at most this many dimensions.
const MAX_DIMS: u32 = 4;

/// Metadata arrays nest; a file nesting deeper than this is refused
/// rather than followed.
const MAX_NESTING: u32 = 8;

/// One tensor type: its id in the file, its name, and its block (how many
/// values a record holds, how many bytes a record is). An unpacked type is
/// a block of one value.
struct Type {
    id: u32,
    name: &'static str,
    values: u64,
    bytes: u64,
}

const fn ty(id: u32, name: &'static str, values: u64, bytes: u64) -> Type {
    Type { id, name, values, bytes }
}

/// Every tensor type ggml writes (`ggml_type` in ggml.h and its block
/// structs in ggml-common.h, mirrored by gguf-py's `GGML_QUANT_SIZES`).
/// The ids missing from the sequence were retired; a tensor of one is
/// refused like any unknown id.
const TYPES: &[Type] = &[
    ty(0, "F32", 1, 4),
    ty(1, "F16", 1, 2),
    ty(2, "Q4_0", 32, 18),
    ty(3, "Q4_1", 32, 20),
    ty(6, "Q5_0", 32, 22),
    ty(7, "Q5_1", 32, 24),
    ty(8, "Q8_0", 32, 34),
    ty(9, "Q8_1", 32, 36),
    ty(10, "Q2_K", 256, 84),
    ty(11, "Q3_K", 256, 110),
    ty(12, "Q4_K", 256, 144),
    ty(13, "Q5_K", 256, 176),
    ty(14, "Q6_K", 256, 210),
    ty(15, "Q8_K", 256, 292),
    ty(16, "IQ2_XXS", 256, 66),
    ty(17, "IQ2_XS", 256, 74),
    ty(18, "IQ3_XXS", 256, 98),
    ty(19, "IQ1_S", 256, 50),
    ty(20, "IQ4_NL", 32, 18),
    ty(21, "IQ3_S", 256, 110),
    ty(22, "IQ2_S", 256, 82),
    ty(23, "IQ4_XS", 256, 136),
    ty(24, "I8", 1, 1),
    ty(25, "I16", 1, 2),
    ty(26, "I32", 1, 4),
    ty(27, "I64", 1, 8),
    ty(28, "F64", 1, 8),
    ty(29, "IQ1_M", 256, 56),
    ty(30, "BF16", 1, 2),
    ty(34, "TQ1_0", 256, 54),
    ty(35, "TQ2_0", 256, 66),
    ty(39, "MXFP4", 32, 17),
    ty(40, "NVFP4", 64, 36),
    ty(41, "Q1_0", 128, 18),
    ty(42, "Q2_0", 64, 18),
    ty(43, "F8_E4M3", 1, 1),
    ty(143, "PTQ1_0", 128, 28),
];

/// The header of a GGUF artifact `len` bytes long, read through `read`
/// (bytes at an offset, `None` past the end): where its data section
/// starts, and every tensor in it with its offsets checked against the
/// section. A tensor keeps its type's name for a dtype, which a lookup
/// turns into a manifest dtype or refuses by name.
pub(crate) fn header(
    read: impl Fn(usize, &mut [u8]) -> Option<()>,
    len: usize,
) -> Result<(u64, BTreeMap<String, Info>)> {
    let bad = |what: &str| Error::WeightArtifact(format!("unparseable gguf: {what}"));
    let short = || bad("header runs past the end of the artifact");
    let mut c = Cursor { read, len: len as u64, at: 0, window: Vec::new(), window_at: 0 };
    if c.take(4).ok_or_else(short)? != MAGIC {
        return Err(bad("no GGUF magic"));
    }
    let version = c.u32().ok_or_else(short)?;
    if !(2..=3).contains(&version) {
        // A big-endian file's version reads as a multiple of 2^24.
        return Err(bad(&format!("version {version} (versions 2 and 3, little-endian, are read)")));
    }
    let tensors = c.u64().ok_or_else(short)?;
    let pairs = c.u64().ok_or_else(short)?;
    let mut alignment = ALIGNMENT;
    for _ in 0..pairs {
        let key = c.string().ok_or_else(short)?;
        let kind = c.u32().ok_or_else(short)?;
        if key == b"general.alignment" {
            if kind != UINT32 {
                return Err(bad("`general.alignment` is not a u32"));
            }
            alignment = c.u32().ok_or_else(short)? as u64;
            if !alignment.is_power_of_two() {
                return Err(bad(&format!("`general.alignment` {alignment} is not a power of two")));
            }
        } else {
            c.skip_value(kind, 0).map_err(|e| match e {
                Skip::Short => short(),
                Skip::Kind(k) => {
                    bad(&format!("metadata `{}` has unknown value type {k}", String::from_utf8_lossy(&key)))
                }
                Skip::Nested => bad(&format!("metadata `{}` nests arrays too deep", String::from_utf8_lossy(&key))),
            })?;
        }
    }
    let mut records = Vec::new();
    for _ in 0..tensors {
        let name = String::from_utf8(c.string().ok_or_else(short)?).map_err(|_| bad("a tensor name is not UTF-8"))?;
        let rank = c.u32().ok_or_else(short)?;
        if rank > MAX_DIMS {
            return Err(bad(&format!("tensor `{name}` has {rank} dimensions, at most {MAX_DIMS} are read")));
        }
        let dims = (0..rank).map(|_| c.u64()).collect::<Option<Vec<u64>>>().ok_or_else(short)?;
        let kind = c.u32().ok_or_else(short)?;
        let at = c.u64().ok_or_else(short)?;
        records.push((name, dims, kind, at));
    }
    let data = c.at.checked_next_multiple_of(alignment).filter(|d| *d <= len as u64).ok_or_else(short)?;
    let mut out = BTreeMap::new();
    for (name, dims, kind, at) in records {
        let (dtype, shape, bytes) = layout(&dims, kind).map_err(|why| bad(&format!("tensor `{name}`: {why}")))?;
        let end = at.checked_add(bytes).filter(|end| data.checked_add(*end).is_some_and(|e| e <= len as u64));
        let Some(end) = end.filter(|_| at.is_multiple_of(alignment)) else {
            return Err(bad(&format!(
                "tensor `{name}`: {bytes} bytes at offset {at} are outside the artifact or off its {alignment}-byte alignment"
            )));
        };
        if out.insert(name.clone(), Info { dtype, shape, at, end }).is_some() {
            return Err(bad(&format!("tensor `{name}` is recorded twice")));
        }
    }
    Ok((data, out))
}

/// A tensor record as a bind sees it: its type's name, its shape
/// row-major, and how many bytes it is. `dims` are as stored, innermost
/// first; the ones a writer pads the outer axes with are dropped, as ggml
/// drops them. A type the table does not know keeps its number for a name
/// and no bytes, so a file holding one still opens and only a bind of that
/// tensor is refused.
fn layout(dims: &[u64], kind: u32) -> std::result::Result<(String, Vec<u64>, u64), String> {
    let rank = dims.iter().rposition(|d| *d != 1).map_or(dims.len().min(1), |i| i + 1);
    let shape: Vec<u64> = dims[..rank].iter().rev().copied().collect();
    let Some(t) = TYPES.iter().find(|t| t.id == kind) else {
        return Ok((format!("GGML_TYPE_{kind}"), shape, 0));
    };
    let inner = shape.last().copied().unwrap_or(1);
    if !inner.is_multiple_of(t.values) {
        return Err(format!("{} rows of {inner} values are not whole blocks of {}", t.name, t.values));
    }
    let row = (inner / t.values).checked_mul(t.bytes);
    let outer = shape.iter().rev().skip(1).try_fold(1u64, |n, d| n.checked_mul(*d));
    let bytes = row.zip(outer).and_then(|(row, outer)| row.checked_mul(outer)).ok_or("its size overflows")?;
    Ok((t.name.to_string(), shape, bytes))
}

const UINT32: u32 = 4;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// The bytes a metadata value of a fixed-size type takes (`UINT8` to
/// `BOOL`, then `UINT64` to `FLOAT64`); `None` for a string, an array or
/// an unknown type.
fn fixed(kind: u32) -> Option<u64> {
    Some(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

enum Skip {
    Short,
    Kind(u32),
    Nested,
}

/// A read position in the header. The header is read in windows, not
/// value by value: a vocabulary is hundreds of thousands of strings, and
/// each would otherwise be two reads of the file.
struct Cursor<R> {
    read: R,
    len: u64,
    at: u64,
    window: Vec<u8>,
    window_at: u64,
}

impl<R: Fn(usize, &mut [u8]) -> Option<()>> Cursor<R> {
    const WINDOW: u64 = 1 << 20;

    /// The next `n` bytes, and past them; `None` if the artifact ends first.
    fn take(&mut self, n: u64) -> Option<&[u8]> {
        let end = self.at.checked_add(n).filter(|end| *end <= self.len)?;
        if self.at < self.window_at || end > self.window_at + self.window.len() as u64 {
            let size = n.max(Self::WINDOW).min(self.len - self.at);
            self.window.resize(usize::try_from(size).ok()?, 0);
            (self.read)(usize::try_from(self.at).ok()?, &mut self.window)?;
            self.window_at = self.at;
        }
        let from = (self.at - self.window_at) as usize;
        self.at = end;
        Some(&self.window[from..from + n as usize])
    }

    fn skip(&mut self, n: u64) -> Option<()> {
        self.at = self.at.checked_add(n).filter(|end| *end <= self.len)?;
        Some(())
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn string(&mut self) -> Option<Vec<u8>> {
        let n = self.u64()?;
        Some(self.take(n)?.to_vec())
    }

    /// Step over one metadata value of type `kind`.
    fn skip_value(&mut self, kind: u32, depth: u32) -> std::result::Result<(), Skip> {
        if let Some(n) = fixed(kind) {
            return self.skip(n).ok_or(Skip::Short);
        }
        match kind {
            STRING => {
                let n = self.u64().ok_or(Skip::Short)?;
                self.skip(n).ok_or(Skip::Short)
            }
            ARRAY if depth == MAX_NESTING => Err(Skip::Nested),
            ARRAY => {
                let of = self.u32().ok_or(Skip::Short)?;
                let n = self.u64().ok_or(Skip::Short)?;
                if let Some(each) = fixed(of) {
                    return self.skip(n.checked_mul(each).ok_or(Skip::Short)?).ok_or(Skip::Short);
                }
                // Every element takes bytes, so the artifact's end bounds the loop.
                for _ in 0..n {
                    self.skip_value(of, depth + 1)?;
                }
                Ok(())
            }
            k => Err(Skip::Kind(k)),
        }
    }
}
