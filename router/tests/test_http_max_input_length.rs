mod common;

use crate::common::{start_server_with_ports, Score};
use anyhow::Result;
use serde_json::json;
use text_embeddings_backend::DType;

#[tokio::test]
#[cfg(feature = "http")]
async fn test_max_input_length_override() -> Result<()> {
    // `all-MiniLM-L6-v2` reports `max_seq_length: 256`, but the model supports 512
    // positions, so the override raises the effective limit above the metadata.
    start_server_with_ports(
        "sentence-transformers/all-MiniLM-L6-v2".to_string(),
        None,
        DType::Float32,
        8092,
        9002,
        Some(512),
    )
    .await?;

    let client = reqwest::Client::new();
    let info = client
        .get("http://127.0.0.1:8092/info")
        .send()
        .await?
        .error_for_status()?
        .json::<serde_json::Value>()
        .await?;
    assert_eq!(info["max_input_length"], 512);

    // Longer than the derived 256-token limit, but within the override.
    let raised_input = "word ".repeat(300);
    let request = json!({
        "inputs": raised_input,
        "truncate": false,
    });
    let embeddings = client
        .post("http://127.0.0.1:8092/embed")
        .json(&request)
        .send()
        .await?
        .error_for_status()?
        .json::<Vec<Vec<Score>>>()
        .await?;
    assert_eq!(embeddings.len(), 1);
    assert_eq!(embeddings[0].len(), 384);

    // Longer than the override.
    let long_input = "word ".repeat(700);
    let request = json!({
        "inputs": long_input,
        "truncate": false,
    });
    let res = client
        .post("http://127.0.0.1:8092/embed")
        .json(&request)
        .send()
        .await?;
    assert_eq!(res.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);

    let request = json!({
        "inputs": long_input,
        "truncate": true,
    });
    let res = client
        .post("http://127.0.0.1:8092/embed")
        .json(&request)
        .send()
        .await?
        .error_for_status()?;
    let embeddings = res.json::<Vec<Vec<Score>>>().await?;
    assert_eq!(embeddings.len(), 1);
    assert_eq!(embeddings[0].len(), 384);

    Ok(())
}
