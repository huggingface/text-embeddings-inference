mod common;

use crate::common::{start_server, Score};
use anyhow::Result;
use insta::internals::YamlMatcher;
use serde_json::json;
use text_embeddings_backend::DType;

#[tokio::test]
#[cfg(feature = "http")]
async fn test_mrl_embeddings() -> Result<()> {
    start_server(
        "sentence-transformers/all-MiniLM-L6-v2".to_string(),
        None,
        DType::Float32,
    )
    .await?;

    let client = reqwest::Client::new();
    let metrics = client.get("http://127.0.0.1:9000/metrics").send().await?;
    assert_eq!(metrics.status(), reqwest::StatusCode::OK);
    let metrics = client.get("http://127.0.0.1:8090/metrics").send().await?;
    assert_eq!(metrics.status(), reqwest::StatusCode::NOT_FOUND);

    let request = json!({
        "inputs": "test",
        "dimensions": 128,
    });

    let client = reqwest::Client::new();
    let res = client
        .post("http://0.0.0.0:8090/embed")
        .json(&request)
        .send()
        .await?;

    assert_eq!(res.headers()["content-type"], "application/json");
    let embeddings_single = res.json::<Vec<Vec<Score>>>().await?;
    let matcher = YamlMatcher::<Vec<Vec<Score>>>::new();
    insta::assert_yaml_snapshot!("mrl_embeddings_single", embeddings_single, &matcher);

    let request = json!({
        "inputs": vec!["test", "test", "test"],
        "dimensions": 128,
    });

    let client = reqwest::Client::new();
    let res = client
        .post("http://0.0.0.0:8090/embed")
        .json(&request)
        .send()
        .await?;

    let embeddings_batch = res.json::<Vec<Vec<Score>>>().await?;
    insta::assert_yaml_snapshot!("mrl_embeddings_batch", embeddings_batch, &matcher);

    for embeddings in &embeddings_batch {
        assert_eq!(embeddings, &embeddings_single[0]);
    }

    check_binary_embeddings(&client).await?;

    Ok(())
}

#[cfg(feature = "http")]
async fn check_binary_embeddings(client: &reqwest::Client) -> Result<()> {
    let url = "http://127.0.0.1:8090/embed";
    for request in [
        json!({"inputs": "test"}),
        json!({"inputs": ["first", "second"], "dimensions": 128}),
    ] {
        let json = client
            .post(format!("{url}?format=json"))
            .json(&request)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(json.headers()["content-type"], "application/json");
        let tokens = json.headers()["x-compute-tokens"].clone();
        let expected = json.json::<Vec<Vec<f32>>>().await?;

        let binary = client
            .post(format!("{url}?format=binary"))
            .json(&request)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(binary.headers()["content-type"], "application/octet-stream");
        assert_eq!(binary.headers()["x-compute-tokens"], tokens);
        let bytes = binary.bytes().await?;
        assert_eq!(bytes.len(), expected.len() * expected[0].len() * 4);
        for (chunk, value) in bytes.chunks_exact(4).zip(expected.iter().flatten()) {
            let actual = f32::from_le_bytes(chunk.try_into()?);
            assert!((actual - value).abs() < 1e-5);
        }
    }

    let error = client
        .post(format!("{url}?format=binary"))
        .json(&json!({"inputs": "test", "dimensions": 0}))
        .send()
        .await?;
    assert_eq!(error.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(error.headers()["content-type"], "application/json");

    let invalid = client
        .post(format!("{url}?format=unknown"))
        .json(&json!({"inputs": "test"}))
        .send()
        .await?;
    assert_eq!(invalid.status(), reqwest::StatusCode::BAD_REQUEST);

    Ok(())
}
