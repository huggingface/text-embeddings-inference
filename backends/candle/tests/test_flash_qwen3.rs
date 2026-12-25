#![allow(dead_code, unused_imports)]
mod common;

use crate::common::{sort_embeddings, SnapshotEmbeddings};
use anyhow::Result;
use common::{batch, cosine_matcher, download_artifacts, load_tokenizer};
use text_embeddings_backend_candle::CandleBackend;
use text_embeddings_backend_core::{Backend, ModelType, Pool};

#[test]
#[serial_test::serial]
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
fn test_flash_qwen3() -> Result<()> {
    let (model_root, _) = download_artifacts("Qwen/Qwen3-Embedding-0.6B", None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;

    let backend = CandleBackend::new(
        &model_root,
        "float16".to_string(),
        ModelType::Embedding(Pool::LastToken),
        None,
    )?;

    let input_batch = batch(
        vec![
            tokenizer.encode("What is Deep Learning?", true).unwrap(),
            tokenizer.encode("Deep Learning is...", true).unwrap(),
            tokenizer.encode("What is Deep Learning?", true).unwrap(),
        ],
        [0, 1, 2].to_vec(),
        vec![],
    );

    let matcher = cosine_matcher();

    let (pooled_embeddings, _) = sort_embeddings(backend.embed(input_batch)?);
    let embeddings_batch = SnapshotEmbeddings::from(pooled_embeddings);
    insta::assert_yaml_snapshot!("qwen3_batch", embeddings_batch, &matcher);

    let input_single = batch(
        vec![tokenizer.encode("What is Deep Learning?", true).unwrap()],
        [0].to_vec(),
        vec![],
    );

    let (pooled_embeddings, _) = sort_embeddings(backend.embed(input_single)?);
    let embeddings_single = SnapshotEmbeddings::from(pooled_embeddings);

    insta::assert_yaml_snapshot!("qwen3_single", embeddings_single, &matcher);
    assert_eq!(embeddings_batch[0], embeddings_single[0]);
    assert_eq!(embeddings_batch[2], embeddings_single[0]);

    Ok(())
}

/// A batch of pooled requests alone computes the last layer for the last token of each
/// sequence only. A batch that also asks for token embeddings computes every row of every
/// layer. Both must give the same pooled embeddings, for short and long inputs and for a
/// batch of one.
#[test]
#[serial_test::serial]
#[cfg(all(
    feature = "cuda",
    any(feature = "flash-attn", feature = "flash-attn-v1")
))]
fn test_flash_qwen3_last_token_rows() -> Result<()> {
    use text_embeddings_backend_core::{Embedding, Embeddings};

    let (model_root, _) = download_artifacts("Qwen/Qwen3-Embedding-0.6B", None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;

    let backend = CandleBackend::new(
        &model_root,
        "float16".to_string(),
        ModelType::Embedding(Pool::LastToken),
        None,
    )?;

    // Longer than 256 tokens, so that flash attention v1 takes its multi-block path too.
    let long =
        "Deep Learning is a branch of machine learning that trains networks of many layers. "
            .repeat(40);
    let encodings = || {
        vec![
            tokenizer.encode("What is Deep Learning?", true).unwrap(),
            tokenizer.encode(long.as_str(), true).unwrap(),
            tokenizer.encode("Deep Learning is...", true).unwrap(),
        ]
    };
    // `SnapshotEmbeddings` compare by cosine similarity (above 0.999), not bit for bit: the
    // two paths agree up to fp16 rounding.
    let pooled = |embeddings: &Embeddings, i: usize| match &embeddings[&i] {
        Embedding::Pooled(e) => SnapshotEmbeddings::from(vec![e.clone()]),
        Embedding::All(_) => panic!("request {i} was not pooled"),
    };

    let pooled_only = backend.embed(batch(encodings(), vec![0, 1, 2], vec![]))?;
    let with_raw = backend.embed(batch(encodings(), vec![0, 1], vec![2]))?;
    assert!(matches!(with_raw[&2], Embedding::All(_)));
    for i in 0..2 {
        assert_eq!(pooled(&pooled_only, i), pooled(&with_raw, i));
    }

    let single = backend.embed(batch(
        vec![tokenizer.encode(long.as_str(), true).unwrap()],
        vec![0],
        vec![],
    ))?;
    assert_eq!(pooled(&single, 0), pooled(&with_raw, 1));

    Ok(())
}
