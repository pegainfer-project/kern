use kern_manifest::protocol::Logits;
use kern_manifest::types::DType;
use kern_serve::logprobs::{row, score};

#[test]
fn a_score_is_the_log_softmax_with_the_best_k_in_order() {
    let s = score(&[1.0, 3.0, 2.0, 3.0], 2, 3);
    let lse = (1f64.exp() + 3f64.exp() + 2f64.exp() + 3f64.exp()).ln();
    assert!((f64::from(s.logprob) - (2.0 - lse)).abs() < 1e-6);
    assert!((f64::from(s.top[0].1) - (3.0 - lse)).abs() < 1e-6);
    assert_eq!((s.rank, s.top.iter().map(|t| t.0).collect::<Vec<_>>()), (3, vec![1, 3, 2]));
    assert_eq!((score(&[0.0, 1.0], 1, 0).top.len(), score(&[0.0, 1.0], 1, 5).top.len()), (0, 2));
}

#[test]
fn bf16_rows_widen_exactly() {
    let l = Logits { buf: "logits".into(), dtype: DType::Bf16, vocab: 2 };
    let bytes: Vec<u8> = [1.5f32, -2.25].iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
    assert_eq!(row(&l, &bytes), [1.5, -2.25]);
}
