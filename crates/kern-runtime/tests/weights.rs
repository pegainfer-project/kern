//! A checkpoint as the runtime sees it: safetensors or GGUF artifacts, in
//! memory or on disk, parsed into a `Tensors`, tensors found by name with
//! their bytes still where they were.

use kern_manifest::types::DType;
use kern_runtime::{Blob, Tensors};

fn blob(tensors: &[(&str, &str, &[u64], &[u8])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let at = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    }
    let mut header = serde_json::Value::Object(header).to_string().into_bytes();
    header.resize(header.len().div_ceil(8) * 8, b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    out
}

#[test]
fn tensors_are_found_by_name_across_blobs_with_their_bytes_in_place() {
    let a = blob(&[("q", "BF16", &[2, 2], &[1, 2, 3, 4, 5, 6, 7, 8]), ("scale", "F8_E8M0", &[3], &[9, 10, 11])]);
    let b = blob(&[("k", "F32", &[1], &[0, 0, 128, 63])]);
    let st = Tensors::parse(&[&a, &b]).unwrap();
    let q = st.find("q").unwrap();
    assert_eq!((q.dtype, q.shape.as_slice()), (DType::Bf16, &[2, 2][..]));
    let Blob::Host(bytes) = q.data else { panic!("safetensors bytes are host bytes") };
    assert_eq!(bytes, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(bytes.as_ptr() as usize - a.as_ptr() as usize, a.len() - 11, "a slice of the blob, not a copy");
    assert_eq!(st.find("scale").unwrap().dtype, DType::Fp8E8m0);
    let k = st.find("k").unwrap();
    assert_eq!((k.dtype, k.data.bytes()), (DType::F32, 4));
    assert_eq!(k.data.slice(2, 2), Some(Blob::Host(&[128, 63][..])));
    assert_eq!(k.data.slice(2, 3), None);
}

#[test]
fn what_the_checkpoint_cannot_answer_names_the_tensor() {
    let a = blob(&[("q", "BF16", &[2], &[1, 2, 3, 4]), ("wide", "F64", &[1], &[0; 8])]);
    let st = Tensors::parse(&[&a]).unwrap();
    let e = st.find("missing").unwrap_err().to_string();
    assert!(e.contains("tensor `missing` is in none of the 1 artifact(s)"), "{e}");
    let e = st.find("wide").unwrap_err().to_string();
    assert!(e.contains("tensor `wide`: dtype F64 has no manifest dtype"), "{e}");
    let e = Tensors::parse(&[&a, &a]).err().expect("refused").to_string();
    assert!(e.contains("tensor `q` is in more than one of the 2 artifact(s)"), "{e}");
    let e = Tensors::parse(&[b"not a checkpoint"]).err().expect("refused").to_string();
    assert!(e.contains("unparseable safetensors"), "{e}");
}

#[test]
fn a_shard_on_disk_hands_out_spans_of_the_file() {
    let a = blob(&[("q", "BF16", &[2, 2], &[1, 2, 3, 4, 5, 6, 7, 8]), ("k", "F32", &[1], &[0, 0, 128, 63])]);
    let dir = std::env::temp_dir().join(format!("kern-weights-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.safetensors");
    std::fs::write(&path, &a).unwrap();
    let st = Tensors::open(&[&path]).unwrap();
    let q = st.find("q").unwrap();
    let Blob::File { file, at, bytes } = q.data else { panic!("a shard's bytes are spans of the file") };
    assert_eq!((q.dtype, q.shape.as_slice(), at, bytes), (DType::Bf16, &[2, 2][..], a.len() as u64 - 12, 8));
    let mut out = [0u8; 8];
    std::os::unix::fs::FileExt::read_exact_at(file, &mut out, at).unwrap();
    assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
    let k = st.find("k").unwrap();
    assert_eq!(k.data.slice(2, 2), Some(Blob::File { file, at: a.len() as u64 - 2, bytes: 2 }));
    assert_eq!(k.data.slice(2, 3), None);
    let e = Tensors::open(&[&path, &path]).err().expect("refused").to_string();
    assert!(e.contains("tensor `k` is in more than one of the 2 artifact(s)"), "{e}");
    let e = Tensors::open(&[dir.join("missing.safetensors")]).err().expect("refused").to_string();
    assert!(e.contains("missing.safetensors"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// GGUF tensor type ids, as ggml numbers them.
const F32: u32 = 0;
const F16: u32 = 1;
const Q4_K: u32 = 12;
const I64: u32 = 27;
const F64: u32 = 28;
const BF16: u32 = 30;

fn text(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat()
}

/// One metadata pair: the key, a value type id, the value's bytes.
fn pair(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
    [&text(key)[..], &kind.to_le_bytes(), value].concat()
}

/// The metadata a model file carries around its tensors, one value of
/// each shape a reader has to step over: a scalar, a string, an array of
/// scalars, an array of strings and an array of arrays.
fn metadata() -> Vec<Vec<u8>> {
    let strings: Vec<u8> = ["<s>", "", "hello"].iter().flat_map(|s| text(s)).collect();
    let nested: Vec<u8> = [[4u32.to_le_bytes(), 1u64.to_le_bytes()[..4].try_into().unwrap()]].concat().concat();
    vec![
        pair("general.architecture", 8, &text("toy")),
        pair("toy.block_count", 4, &2u32.to_le_bytes()),
        pair("toy.scale", 12, &0.5f64.to_le_bytes()),
        pair("toy.window", 9, &[&2u32.to_le_bytes()[..], &3u64.to_le_bytes(), &[0u8; 6]].concat()),
        pair("tokenizer.tokens", 9, &[&8u32.to_le_bytes()[..], &3u64.to_le_bytes(), &strings].concat()),
        // An array of one array of one u32: the inner count is a u64, so this is its low half and a zero high half.
        pair(
            "toy.nested",
            9,
            &[&9u32.to_le_bytes()[..], &1u64.to_le_bytes(), &nested, &0u32.to_le_bytes(), &7u32.to_le_bytes()].concat(),
        ),
    ]
}

/// A GGUF file: `pairs` of metadata, then `tensors` as (name, dimensions
/// as stored, type id, bytes), each tensor's bytes at the next multiple
/// of `align` in the data section. Returns the file and where each
/// tensor's bytes are in it.
fn gguf(version: u32, align: u64, pairs: &[Vec<u8>], tensors: &[(&str, &[u64], u32, &[u8])]) -> (Vec<u8>, Vec<usize>) {
    let mut out = [&b"GGUF"[..], &version.to_le_bytes(), &(tensors.len() as u64).to_le_bytes()].concat();
    out.extend((pairs.len() as u64).to_le_bytes());
    out.extend(pairs.concat());
    let mut at = 0u64;
    let mut offsets = Vec::new();
    for (name, dims, kind, bytes) in tensors {
        out.extend(text(name));
        out.extend((dims.len() as u32).to_le_bytes());
        out.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        out.extend(kind.to_le_bytes());
        out.extend(at.to_le_bytes());
        offsets.push(at);
        at = (at + bytes.len() as u64).next_multiple_of(align);
    }
    out.resize(out.len().next_multiple_of(align as usize), 0);
    let data = out.len();
    for ((_, _, _, bytes), at) in tensors.iter().zip(&offsets) {
        out.resize(data + *at as usize, 0);
        out.extend_from_slice(bytes);
    }
    (out, offsets.into_iter().map(|at| data + at as usize).collect())
}

fn refusal(file: &[u8]) -> String {
    Tensors::parse(&[file]).err().expect("refused").to_string()
}

#[test]
fn a_gguf_file_s_tensors_are_found_by_name_row_major_with_their_bytes_in_place() {
    let w: Vec<u8> = (1..=12).collect();
    // A [2, 3] matrix is stored innermost axis first, and a writer may pad the outer axes with ones.
    let tensors: &[(&str, &[u64], u32, &[u8])] = &[
        ("w", &[3, 2, 1, 1], BF16, &w),
        ("bias", &[4], F32, &[0; 16]),
        ("ids", &[2, 1], I64, &[7; 16]),
        ("one", &[1, 1, 1, 1], F16, &[5, 6]),
        ("cube", &[2, 1, 3], F16, &[9; 12]),
    ];
    for (version, align) in [(3, 32), (2, 32), (3, 8), (3, 256)] {
        let pairs = [metadata(), vec![pair("general.alignment", 4, &(align as u32).to_le_bytes())]].concat();
        let (file, at) = gguf(version, align, if align == 32 { &pairs[..6] } else { &pairs }, tensors);
        let st = Tensors::parse(&[&file]).unwrap();
        let found = |name: &str| {
            let t = st.find(name).unwrap();
            let Blob::Host(bytes) = t.data else { panic!("a parsed file's bytes are host bytes") };
            (t.dtype, t.shape, bytes.as_ptr() as usize - file.as_ptr() as usize, bytes.len())
        };
        assert_eq!(found("w"), (DType::Bf16, vec![2, 3], at[0], 12), "v{version} align {align}");
        assert_eq!(found("bias"), (DType::F32, vec![4], at[1], 16));
        assert_eq!(found("ids"), (DType::I64, vec![2], at[2], 16));
        assert_eq!(found("one"), (DType::F16, vec![1], at[3], 2));
        assert_eq!(found("cube"), (DType::F16, vec![3, 1, 2], at[4], 12));
        assert!(at.iter().all(|at| (*at as u64).is_multiple_of(align)), "the fixture lays tensors on the alignment");
    }
}

#[test]
fn a_gguf_file_on_disk_and_a_safetensors_shard_make_one_checkpoint() {
    let (model, at) = gguf(3, 32, &metadata(), &[("blk.0.w", &[2, 2], BF16, &[1, 2, 3, 4, 5, 6, 7, 8])]);
    let extra = blob(&[("k", "F32", &[1], &[0, 0, 128, 63])]);
    let dir = std::env::temp_dir().join(format!("kern-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b) = (dir.join("model.gguf"), dir.join("extra.safetensors"));
    std::fs::write(&a, &model).unwrap();
    std::fs::write(&b, &extra).unwrap();
    let st = Tensors::open(&[&a, &b]).unwrap();
    let w = st.find("blk.0.w").unwrap();
    let Blob::File { file, at: from, bytes } = w.data else { panic!("a file's bytes are spans of it") };
    assert_eq!((w.dtype, w.shape.as_slice(), from, bytes), (DType::Bf16, &[2, 2][..], at[0] as u64, 8));
    let mut out = [0u8; 8];
    std::os::unix::fs::FileExt::read_exact_at(file, &mut out, from).unwrap();
    assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(st.find("k").unwrap().dtype, DType::F32);
    let e = Tensors::open(&[&a, &a]).err().expect("refused").to_string();
    assert!(e.contains("tensor `blk.0.w` is in more than one of the 2 artifact(s)"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_gguf_tensor_the_manifest_has_no_dtype_for_is_refused_by_name_and_the_rest_still_bind() {
    // Two rows of one 256-value Q4_K block each: 144 bytes a row.
    let (file, _) = gguf(
        3,
        32,
        &metadata(),
        &[
            ("blk.0.attn_q.weight", &[256, 2], Q4_K, &[0; 288]),
            ("wide", &[1], F64, &[0; 8]),
            ("future", &[3], 999, &[]),
            ("norm", &[2], F32, &[0; 8]),
        ],
    );
    let st = Tensors::parse(&[&file]).unwrap();
    let refused = |name: &str| st.find(name).unwrap_err().to_string();
    let e = refused("blk.0.attn_q.weight");
    assert!(e.contains("tensor `blk.0.attn_q.weight`: dtype Q4_K has no manifest dtype"), "{e}");
    assert!(refused("wide").contains("tensor `wide`: dtype F64 has no manifest dtype"));
    assert!(refused("future").contains("tensor `future`: dtype GGML_TYPE_999 has no manifest dtype"));
    assert!(refused("missing").contains("tensor `missing` is in none of the 1 artifact(s)"));
    assert_eq!(st.find("norm").unwrap().data.bytes(), 8);
}

#[test]
fn a_malformed_gguf_file_is_refused_with_what_is_wrong() {
    let w: &[(&str, &[u64], u32, &[u8])] = &[("w", &[2, 2], F16, &[0; 8]), ("v", &[4], F32, &[0; 16])];
    let (good, at) = gguf(3, 32, &metadata(), w);
    Tensors::parse(&[&good]).unwrap();
    let version = |v: u32| [&good[..4], &v.to_le_bytes(), &good[8..]].concat();
    // `v`'s record ends with its type and its offset: move the offset off the alignment.
    let record = good.windows(9).position(|w| w == text("v")).unwrap() + 9 + 4 + 8 + 4;
    let shifted = [&good[..record], &8u64.to_le_bytes(), &good[record + 8..]].concat();
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (version(1), "version 1 (versions 2 and 3, little-endian, are read)"),
        (version(3u32.to_be()), "version 50331648"),
        (good[..40].to_vec(), "header runs past the end of the artifact"),
        (good[..good.len() - 1].to_vec(), "tensor `v`: 16 bytes at offset 32 are outside the artifact"),
        (gguf(3, 32, &[], &[w[0], w[0]]).0, "tensor `w` is recorded twice"),
        (shifted, "tensor `v`: 16 bytes at offset 8 are outside the artifact or off its 32-byte alignment"),
        (
            gguf(3, 32, &[pair("general.alignment", 4, &24u32.to_le_bytes())], w).0,
            "`general.alignment` 24 is not a power of two",
        ),
        (gguf(3, 32, &[pair("general.alignment", 10, &32u64.to_le_bytes())], w).0, "`general.alignment` is not a u32"),
        (gguf(3, 32, &[pair("odd", 13, &[0; 4])], w).0, "metadata `odd` has unknown value type 13"),
        (
            gguf(3, 32, &[], &[("q", &[100, 2], Q4_K, &[0; 144])]).0,
            "tensor `q`: Q4_K rows of 100 values are not whole blocks of 256",
        ),
        (
            gguf(3, 32, &[], &[("deep", &[1, 1, 1, 1, 2], F16, &[0; 4])]).0,
            "tensor `deep` has 5 dimensions, at most 4 are read",
        ),
        (gguf(3, 32, &[], &[("huge", &[1 << 40, 1 << 40], F32, &[])]).0, "tensor `huge`: its size overflows"),
    ];
    for (file, why) in cases {
        let e = refusal(&file);
        assert!(e.contains("unparseable gguf") && e.contains(why), "expected `{why}`, got `{e}`");
    }
    assert_eq!(at, [good.len() - 48, good.len() - 16], "the last tensor ends the file, so one byte less cuts it");
}

/// What a row of `values` values takes in each tensor type: the fields of
/// its block, as ggml-common.h declares them (scales, then codes).
const BLOCKS: &[(u32, u64, u64)] = &[
    (F32, 1, 4),
    (F16, 1, 2),
    (2, 32, 2 + 16),                  // Q4_0: f16 scale, 32 nibbles
    (3, 32, 2 + 2 + 16),              // Q4_1: scale and minimum
    (6, 32, 2 + 4 + 16),              // Q5_0: scale, 32 high bits, 32 nibbles
    (7, 32, 2 + 2 + 4 + 16),          // Q5_1
    (8, 32, 2 + 32),                  // Q8_0
    (9, 32, 2 + 2 + 32),              // Q8_1
    (10, 256, 16 + 64 + 2 + 2),       // Q2_K: 16 scale bytes, 2 bits a value, two f16
    (11, 256, 32 + 64 + 12 + 2),      // Q3_K: high bits, 2 bits a value, 12 scale bytes, f16
    (Q4_K, 256, 2 + 2 + 12 + 128),    // Q4_K: two f16, 12 scale bytes, nibbles
    (13, 256, 2 + 2 + 12 + 32 + 128), // Q5_K
    (14, 256, 128 + 64 + 16 + 2),     // Q6_K
    (15, 256, 4 + 256 + 32),          // Q8_K: f32, bytes, 16 i16 sums
    (16, 256, 2 + 64),                // IQ2_XXS
    (17, 256, 2 + 64 + 8),            // IQ2_XS
    (18, 256, 2 + 96),                // IQ3_XXS
    (19, 256, 2 + 32 + 16),           // IQ1_S
    (20, 32, 2 + 16),                 // IQ4_NL
    (21, 256, 2 + 64 + 8 + 32 + 4),   // IQ3_S
    (22, 256, 2 + 64 + 16),           // IQ2_S
    (23, 256, 2 + 2 + 4 + 128),       // IQ4_XS
    (24, 1, 1),                       // I8
    (25, 1, 2),                       // I16
    (26, 1, 4),                       // I32
    (I64, 1, 8),
    (F64, 1, 8),
    (29, 256, 32 + 16 + 8), // IQ1_M
    (BF16, 1, 2),
    (34, 256, 48 + 4 + 2),  // TQ1_0
    (35, 256, 64 + 2),      // TQ2_0
    (39, 32, 1 + 16),       // MXFP4: one exponent byte, nibbles
    (40, 64, 4 + 32),       // NVFP4: four scale bytes, nibbles
    (41, 128, 2 + 16),      // Q1_0
    (42, 64, 2 + 16),       // Q2_0
    (43, 1, 1),             // F8_E4M3
    (143, 128, 2 + 24 + 2), // PTQ1_0
];

#[test]
fn every_tensor_type_is_sized_to_the_byte() {
    for &(kind, values, bytes) in BLOCKS {
        // Three rows of two blocks each. One byte fewer in the file cuts the tensor; the file as written holds it.
        let data = vec![0u8; (3 * 2 * bytes) as usize];
        let (file, _) = gguf(3, 32, &[], &[("t", &[2 * values, 3], kind, &data)]);
        assert!(Tensors::parse(&[&file]).is_ok(), "type {kind}: {} bytes are the whole tensor", data.len());
        let e = refusal(&file[..file.len() - 1]);
        assert!(e.contains("tensor `t`") && e.contains("outside the artifact"), "type {kind}: {e}");
    }
}

/// xorshift64: every draw is a function of the seed, so a failure names it.
struct Rand(u64);

impl Rand {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn any_gguf_directory_reads_back_as_written_and_no_prefix_of_it_is_taken_for_a_file() {
    for seed in 1..=60u64 {
        let mut rand = Rand(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let align = 1u64 << rand.below(8);
        let mut pairs = metadata();
        pairs.truncate(rand.below(7) as usize);
        if align != 32 || rand.below(2) == 0 {
            pairs.insert(
                rand.below(pairs.len() as u64 + 1) as usize,
                pair("general.alignment", 4, &(align as u32).to_le_bytes()),
            );
        }
        // (name, dimensions as stored, type, bytes, shape as a bind sees it)
        let made: Vec<(String, Vec<u64>, u32, Vec<u8>, Vec<u64>)> = (0..1 + rand.below(6))
            .map(|i| {
                let &(kind, values, bytes) = &BLOCKS[rand.below(BLOCKS.len() as u64) as usize];
                let rank = 1 + rand.below(3) as usize;
                let mut shape: Vec<u64> = (0..rank).map(|_| 1 + rand.below(3)).collect();
                *shape.last_mut().unwrap() *= values;
                let rows: u64 = shape[..rank - 1].iter().product();
                let size = rows * (shape[rank - 1] / values) * bytes;
                let mut dims: Vec<u64> = shape.iter().rev().copied().collect();
                dims.resize(rank + rand.below(5 - rank as u64) as usize, 1);
                while shape.len() > 1 && shape[0] == 1 {
                    shape.remove(0);
                }
                (format!("t{i}"), dims, kind, (0..size).map(|b| (b as u8) ^ (i as u8) << 5).collect(), shape)
            })
            .collect();
        let tensors: Vec<(&str, &[u64], u32, &[u8])> =
            made.iter().map(|(n, d, k, b, _)| (n.as_str(), &d[..], *k, &b[..])).collect();
        let (file, at) = gguf(2 + rand.below(2) as u32, align, &pairs, &tensors);
        let st = Tensors::parse(&[&file]).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        for ((name, _, kind, bytes, shape), at) in made.iter().zip(&at) {
            let dtype = match *kind {
                F32 => DType::F32,
                F16 => DType::F16,
                BF16 => DType::Bf16,
                24 => DType::I8,
                26 => DType::I32,
                I64 => DType::I64,
                43 => DType::Fp8E4m3,
                _ => {
                    let e = st.find(name).unwrap_err().to_string();
                    assert!(e.contains("has no manifest dtype"), "seed {seed}: {e}");
                    continue;
                }
            };
            let t = st.find(name).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            assert_eq!(
                (t.dtype, &t.shape, t.data),
                (dtype, shape, Blob::Host(&file[*at..*at + bytes.len()])),
                "seed {seed}"
            );
        }
        for cut in 0..file.len() {
            assert!(
                Tensors::parse(&[&file[..cut]]).is_err(),
                "seed {seed}: the first {cut} of {} bytes parsed",
                file.len()
            );
        }
    }
}

#[test]
fn a_digest_is_each_artifact_s_length_and_header_and_never_its_values() {
    use sha2::{Digest, Sha256};
    let st = blob(&[("q", "BF16", &[2], &[1, 2, 3, 4])]);
    let (model, at) = gguf(3, 32, &metadata(), &[("w", &[2, 2], F16, &[1; 8])]);
    let digest = |files: &[&[u8]]| Tensors::parse(files).unwrap().digest().unwrap();
    // A safetensors artifact's header is its length word and its JSON; a GGUF file's is everything before its data.
    let mut h = Sha256::new();
    h.update((st.len() as u64).to_le_bytes());
    h.update(&st[..st.len() - 4]);
    h.update((model.len() as u64).to_le_bytes());
    h.update(&model[..at[0]]);
    assert_eq!(digest(&[&st, &model]), <[u8; 32]>::from(h.finalize()));
    let other_values = gguf(3, 32, &metadata(), &[("w", &[2, 2], F16, &[9; 8])]).0;
    let other_shape = gguf(3, 32, &metadata(), &[("w", &[4, 1], F16, &[1; 8])]).0;
    assert_eq!(
        (digest(&[&model]) == digest(&[&other_values]), digest(&[&model]) == digest(&[&other_shape])),
        (true, false)
    );
    assert_ne!(digest(&[&st, &model]), digest(&[&model, &st]), "the order the artifacts were given in is part of it");
}
