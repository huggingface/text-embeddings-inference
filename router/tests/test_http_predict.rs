#![cfg(all(feature = "http", feature = "candle"))]

mod common;

use anyhow::Result;
use serde::Deserialize;
use serde_json::json;
use text_embeddings_backend::DType;

#[derive(Debug, Deserialize)]
struct Prediction {
    label: String,
    score: f32,
}

#[tokio::test]
async fn multi_label_predictions_use_independent_sigmoids() -> Result<()> {
    // The local BERT fixture has a zero classifier weight matrix and biases of 1 and 2.
    let model_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/multi_label_bert"
    );
    let port = 8092;
    common::start_server_with_ports(model_path.to_owned(), None, DType::Float32, port, 9002)
        .await?;

    let client = reqwest::Client::new();
    for raw_scores in [true, false] {
        let predictions: Vec<Prediction> = client
            .post(format!("http://127.0.0.1:{port}/predict"))
            .json(&json!({"inputs": "a", "raw_scores": raw_scores}))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        assert_eq!(predictions.len(), 2);
        for (label, logit) in [("first", 1.0_f32), ("second", 2.0_f32)] {
            let prediction = predictions
                .iter()
                .find(|prediction| prediction.label == label)
                .unwrap_or_else(|| panic!("missing prediction for {label}"));
            let expected = if raw_scores {
                logit
            } else {
                1.0 / (1.0 + (-logit).exp())
            };
            assert!(
                (prediction.score - expected).abs() < 1e-6,
                "unexpected score for {label} with raw_scores={raw_scores}: {prediction:?}"
            );
        }
    }

    Ok(())
}
