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

    // This model has no named prompts. Both OpenAI input paths must reject
    // an unknown name just like /embed, rather than silently ignoring it.
    for input in [json!("test"), json!(["first", "second"])] {
        let native = client
            .post("http://127.0.0.1:8090/embed")
            .json(&json!({"inputs": input, "prompt_name": "missing"}))
            .send()
            .await?;
        let compat = client
            .post("http://127.0.0.1:8090/v1/embeddings")
            .json(&json!({"input": input, "prompt_name": "missing"}))
            .send()
            .await?;
        assert_eq!(native.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(compat.status(), native.status());
        let native = native.json::<serde_json::Value>().await?;
        let compat = compat.json::<serde_json::Value>().await?;
        assert_eq!(compat["message"], native["error"]);
    }

    Ok(())
}
