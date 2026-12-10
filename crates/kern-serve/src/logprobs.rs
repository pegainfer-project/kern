//! Log-probabilities read back from the logits a token was drawn from:
//! the request's own row of the forward's [`Logits`], once the program is
//! done, scored on the host. The draw and the score share one buffer, so
//! what a client is told about a token is what it was chosen from.

use infront_engine::TokenLogprob;
use kern_manifest::protocol::Logits;
use kern_manifest::types::DType;
use serde::{Deserialize, Serialize};

/// The most alternatives a request may ask for, as vLLM's default `max_logprobs`.
pub const MAX_TOP: usize = 20;

/// A row's `k` best tokens to score with its own: `row` of the item's
/// sequences, as the `tokens` output lays them out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ask {
    pub row: usize,
    pub k: usize,
}

/// One token's log-probability under its row, its rank (vocabulary
/// entries scoring at least as high, itself included) and the row's best `k`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub logprob: f32,
    pub rank: u32,
    pub top: Vec<(u32, f32)>,
}

impl From<Score> for TokenLogprob {
    fn from(s: Score) -> TokenLogprob {
        TokenLogprob { logprob: s.logprob, rank: s.rank, top_logprobs: s.top }
    }
}

/// A row of `l` as `f32`.
pub fn row(l: &Logits, bytes: &[u8]) -> Vec<f32> {
    let half = |f: fn(u16) -> f32| bytes.as_chunks::<2>().0.iter().map(|&b| f(u16::from_le_bytes(b))).collect();
    match l.dtype {
        DType::Bf16 => half(|h| f32::from_bits(u32::from(h) << 16)),
        DType::F16 => half(|h| half::f16::from_bits(h).to_f32()),
        DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect(),
        d => unreachable!("the protocol takes logits as floats, not {d:?}"),
    }
}

/// Every ask's score, its row read from `bytes`, rows `lo..` of `l`; the
/// rows are scored on threads of their own, a full row being a pass over
/// the whole vocabulary.
pub fn scores(l: &Logits, bytes: &[u8], lo: usize, tokens: &[i64], asks: &[Ask]) -> Vec<Score> {
    let n = l.row_bytes();
    let one = |a: &Ask| score(&row(l, &bytes[(a.row - lo) * n..][..n]), tokens[a.row] as u32, a.k);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(asks.len()).max(1);
    let per = asks.len().div_ceil(threads);
    std::thread::scope(|s| {
        let parts: Vec<_> = asks.chunks(per).map(|c| s.spawn(move || c.iter().map(one).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|h| h.join().expect("scoring a row panicked")).collect()
    })
}

/// `token`'s score under `logits` with the best `k`, log-softmax in `f64`.
pub fn score(logits: &[f32], token: u32, k: usize) -> Score {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(max) + logits.iter().map(|&x| f64::from((x - max).exp())).sum::<f64>().ln();
    let lp = |x: f32| (f64::from(x) - lse) as f32;
    let at = logits[token as usize];
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let k = k.min(order.len());
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    if k > 0 && k < order.len() {
        order.select_nth_unstable_by(k - 1, by);
    }
    order.truncate(k);
    order.sort_by(by);
    Score {
        logprob: lp(at),
        rank: logits.iter().filter(|&&x| x >= at).count() as u32,
        top: order.into_iter().map(|t| (t, lp(logits[t as usize]))).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_score_is_the_log_softmax_with_the_best_k_in_order() {
        let s = score(&[1.0, 3.0, 2.0, 3.0], 2, 3);
        let lse = (1f64.exp() + 3f64.exp() + 2f64.exp() + 3f64.exp()).ln();
        assert!((f64::from(s.logprob) - (2.0 - lse)).abs() < 1e-6);
        assert_eq!(s.rank, 3);
        assert_eq!(s.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 3, 2]);
        assert!((f64::from(s.top[0].1) - (3.0 - lse)).abs() < 1e-6);
        assert!(score(&[0.0, 1.0], 1, 0).top.is_empty());
        assert_eq!(score(&[0.0, 1.0], 1, 5).top.len(), 2);
    }

    #[test]
    fn bf16_rows_widen_exactly() {
        let l = Logits { buf: "logits".into(), dtype: DType::Bf16, vocab: 2 };
        let bytes: Vec<u8> = [1.5f32, -2.25].iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        assert_eq!(row(&l, &bytes), [1.5, -2.25]);
    }
}
