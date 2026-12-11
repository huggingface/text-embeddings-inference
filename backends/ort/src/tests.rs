use super::*;

// The synthetic graphs cast input_ids and attention_mask to f32 and concatenate them
// along the last axis. The token outputs contain [id, mask] per token. The sentence
// output sums both channels across the sequence, so it differs from mean pooling.
const DUAL_OUTPUTS: &[u8] = include_bytes!("../tests/fixtures/dual.onnx");
const POOLED_OUTPUT: &[u8] = include_bytes!("../tests/fixtures/pooled.onnx");
const TOKEN_OUTPUT: &[u8] = include_bytes!("../tests/fixtures/token-only.onnx");
// Same token output as above, plus `past_key_values.0.{key,value}` inputs of shape
// [batch, 2, past_sequence, 4] (2 key/value heads of size 4) whose sums are added to it.
const PAST_KEY_VALUES: &[u8] = include_bytes!("../tests/fixtures/past-key-values.onnx");

fn backend(graph: &[u8], padding_side: PaddingSide, pool: Pool) -> OrtBackend {
    let session = Session::builder()
        .unwrap()
        .with_intra_threads(1)
        .unwrap()
        .commit_from_memory(graph)
        .unwrap();
    OrtBackend {
        session: Mutex::new(session),
        config: Config {
            pad_token_id: Some(0),
            hidden_size: Some(2),
            num_hidden_layers: Some(1),
            ..Default::default()
        },
        tokenizer_config: TokenizerConfig { padding_side },
        token_type_ids: false,
        token_type_ids_key: String::from("token_type_ids"),
        position_ids: false,
        past_key_values: None,
        pool,
        dense_layers: Vec::new(),
    }
}

fn batch(pooled_indices: Vec<u32>, raw_indices: Vec<u32>) -> Batch {
    Batch {
        input_ids: vec![2, 3, 4, 4, 5, 2],
        token_type_ids: vec![0; 6],
        position_ids: vec![0, 1, 2, 0, 1, 0],
        cumulative_seq_lengths: vec![0, 3, 5, 6],
        max_length: 3,
        pooled_indices,
        raw_indices,
    }
}

fn assert_raw(embeddings: &Embeddings, row: usize, ids: &[f32]) {
    let expected: Vec<_> = ids.iter().map(|&id| vec![id, 1.0]).collect();
    let Some(Embedding::All(actual)) = embeddings.get(&row) else {
        panic!("Expected raw token embeddings for row {row}");
    };
    assert_eq!(actual, &expected);
}

fn assert_pooled(embeddings: &Embeddings, row: usize, expected: &[f32]) {
    let Some(Embedding::Pooled(actual)) = embeddings.get(&row) else {
        panic!("Expected pooled embedding for row {row}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn sentence_and_token_outputs_serve_the_requested_rows() {
    for padding_side in [PaddingSide::Left, PaddingSide::Right] {
        let backend = backend(DUAL_OUTPUTS, padding_side, Pool::Mean);
        assert!(backend.supports_token_embeddings());

        let mixed = backend.embed(batch(vec![1], vec![0, 2])).unwrap();
        assert_eq!(mixed.len(), 3);
        assert_pooled(&mixed, 1, &[9.0, 2.0]);
        assert_raw(&mixed, 0, &[2.0, 3.0, 4.0]);
        assert_raw(&mixed, 2, &[2.0]);

        let raw = backend.embed(batch(vec![], vec![0, 1, 2])).unwrap();
        assert_raw(&raw, 1, &[4.0, 5.0]);
        assert_raw(&raw, 2, &[2.0]);
    }
}

#[test]
fn sentence_only_output_cannot_serve_raw_embeddings() {
    let backend = backend(POOLED_OUTPUT, PaddingSide::Right, Pool::Mean);
    assert!(!backend.supports_token_embeddings());
    let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
    assert_pooled(&pooled, 0, &[9.0, 3.0]);
    assert_pooled(&pooled, 1, &[9.0, 2.0]);
    assert_pooled(&pooled, 2, &[2.0, 1.0]);
    assert!(matches!(
        backend.embed(batch(vec![], vec![0, 1, 2])),
        Err(BackendError::Inference(message)) if message.contains("does not provide token embeddings")
    ));
}

#[test]
fn pooled_output_can_have_singleton_dimensions() {
    let values = ndarray::array![[[9.0, 3.0]], [[9.0, 2.0]], [[2.0, 1.0]]];
    let mut embeddings = Embeddings::default();
    insert_pooled_embeddings(
        values.view().into_dyn(),
        &batch(vec![1], vec![0, 2]),
        &mut embeddings,
    )
    .unwrap();
    assert_eq!(embeddings.len(), 1);
    assert_pooled(&embeddings, 1, &[9.0, 2.0]);
}

#[test]
fn token_only_output_can_pool_mixed_batches() {
    for (padding_side, pool, expected) in [
        (PaddingSide::Left, Pool::Cls, [4.0, 1.0]),
        (PaddingSide::Right, Pool::LastToken, [5.0, 1.0]),
        (PaddingSide::Left, Pool::Mean, [4.5, 1.0]),
        (PaddingSide::Right, Pool::Mean, [4.5, 1.0]),
    ] {
        let backend = backend(TOKEN_OUTPUT, padding_side, pool);
        let mixed = backend.embed(batch(vec![1], vec![0, 2])).unwrap();
        assert_pooled(&mixed, 1, &expected);
        assert_raw(&mixed, 0, &[2.0, 3.0, 4.0]);
        assert_raw(&mixed, 2, &[2.0]);
    }
}

#[test]
fn past_key_values_use_the_attention_head_size() {
    // GQA with 4 attention heads of size 4 sharing 2 key/value heads, once with the head size
    // derived from `hidden_size` and once with an explicit `head_dim` as in Qwen3 configs
    for (hidden_size, num_attention_heads, head_dim) in [(16, 4, None), (64, 8, Some(4))] {
        let mut backend = backend(PAST_KEY_VALUES, PaddingSide::Right, Pool::Mean);
        backend.config.hidden_size = Some(hidden_size);
        backend.config.num_attention_heads = Some(num_attention_heads);
        backend.config.num_key_value_heads = Some(2);
        backend.config.head_dim = head_dim;
        backend.past_key_values = Some(backend.config.past_key_values_shape().unwrap());

        let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
        assert_pooled(&pooled, 0, &[3.0, 1.0]);
        assert_pooled(&pooled, 1, &[4.5, 1.0]);
        assert_pooled(&pooled, 2, &[2.0, 1.0]);
    }
}

#[test]
fn config_names_are_resolved_for_past_key_values() {
    // `nomic-ai/nomic-embed-text-v1.5` has both names of each field, GPT-2 style configs have only
    // `n_embd`, `n_layer`, and `n_head`
    for content in [
        r#"{"hidden_size": 16, "n_embd": 16, "num_hidden_layers": 1, "n_layer": 1, "num_attention_heads": 4, "n_head": 4, "num_key_value_heads": 2}"#,
        r#"{"n_embd": 16, "n_layer": 1, "n_head": 4, "num_key_value_heads": 2}"#,
    ] {
        let mut backend = backend(PAST_KEY_VALUES, PaddingSide::Right, Pool::Mean);
        backend.config = serde_json::from_str(content).unwrap();
        backend.past_key_values = Some(backend.config.past_key_values_shape().unwrap());

        let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
        assert_pooled(&pooled, 0, &[3.0, 1.0]);
    }

    // DistilBERT configs name none of them, which only the `past_key_values` inputs need
    let config: Config =
        serde_json::from_str(r#"{"dim": 768, "n_layers": 6, "n_heads": 12}"#).unwrap();
    assert!(matches!(
        config.past_key_values_shape(),
        Err(BackendError::Start(message))
            if message.contains("`num_hidden_layers` or `n_layer` is required")
    ));
}

/// Writes the Dense module `name` (`out` x `in` weights, optional bias) under `dir`
fn write_dense(
    dir: &std::path::Path,
    name: &str,
    activation: Option<&str>,
    weight: (&[f32], usize, usize),
    bias: Option<&[f32]>,
    dtype: safetensors::Dtype,
) {
    let (weight, out_features, in_features) = weight;
    std::fs::create_dir_all(dir.join(name)).unwrap();
    let config = serde_json::json!({
        "in_features": in_features,
        "out_features": out_features,
        "bias": bias.is_some(),
        "activation_function": activation,
    });
    std::fs::write(dir.join(name).join("config.json"), config.to_string()).unwrap();

    let bytes = |values: &[f32]| -> Vec<u8> {
        match dtype {
            safetensors::Dtype::F16 => values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect(),
            safetensors::Dtype::BF16 => values
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    };
    let (weight, bias) = (bytes(weight), bias.map(bytes));
    let view =
        |shape: Vec<usize>, data| safetensors::tensor::TensorView::new(dtype, shape, data).unwrap();
    let mut tensors = vec![(
        "linear.weight",
        view(vec![out_features, in_features], &weight),
    )];
    if let Some(bias) = &bias {
        tensors.push(("linear.bias", view(vec![out_features], bias)));
    }
    safetensors::serialize_to_file(tensors, &None, &dir.join(name).join("model.safetensors"))
        .unwrap();
}

fn model_dir(graph: &[u8]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.onnx"), graph).unwrap();
    std::fs::write(dir.path().join("config.json"), r#"{"pad_token_id": 0}"#).unwrap();
    dir
}

async fn start(dir: &std::path::Path, layers: &[&str]) -> Result<OrtBackend, BackendError> {
    OrtBackend::new(
        dir,
        "float32".to_string(),
        ModelType::Embedding(Pool::Mean),
        async { Ok(layers.iter().map(|&path| path.to_owned()).collect()) },
    )
    .await
}

fn assert_close(embeddings: &Embeddings, row: usize, expected: &[f32]) {
    let Some(Embedding::Pooled(actual)) = embeddings.get(&row) else {
        panic!("Expected pooled embedding for row {row}");
    };
    assert_eq!(actual.len(), expected.len(), "row {row}: {actual:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() < 1e-6,
            "row {row}: {actual:?} != {expected:?}"
        );
    }
}

const TANH: &str = "torch.nn.modules.activation.Tanh";

fn write_first_dense(dir: &std::path::Path, activation: Option<&str>, dtype: safetensors::Dtype) {
    write_dense(
        dir,
        "2_Dense",
        activation,
        (&[0.5, 0.25, 0.125, -0.5, 0.0, 1.0], 3, 2),
        Some(&[0.5, -0.25, 0.0]),
        dtype,
    );
}

#[tokio::test]
async fn dense_module_is_applied_to_the_pooled_embeddings() {
    use safetensors::Dtype::{BF16, F16, F32};

    for (activation, dtype) in [
        (Some(TANH), F32),
        (Some("torch.nn.modules.linear.Identity"), F16),
        (None, BF16),
    ] {
        let dir = model_dir(TOKEN_OUTPUT);
        write_first_dense(dir.path(), activation, dtype);
        let backend = start(dir.path(), &["2_Dense"]).await.unwrap();
        let embeddings = backend.embed(batch(vec![0, 1], vec![2])).unwrap();
        // The graph's token vectors mean-pool to [3, 1] and [4.5, 1].
        let expected = [[2.25, -0.375, 1.0], [3.0, -0.1875, 1.0]];
        for (row, values) in expected.into_iter().enumerate() {
            let values = if activation == Some(TANH) {
                values.map(f32::tanh)
            } else {
                values
            };
            assert_close(&embeddings, row, &values);
        }
        assert_raw(&embeddings, 2, &[2.0]);
    }
}

#[tokio::test]
async fn sentence_embedding_output_skips_dense_resolution() {
    let dir = model_dir(POOLED_OUTPUT);
    let backend = OrtBackend::new(
        dir.path(),
        "float32".to_string(),
        ModelType::Embedding(Pool::Mean),
        async { panic!("Graph-pooled embeddings do not need external Dense modules") },
    )
    .await
    .unwrap();
    let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
    assert_pooled(&pooled, 0, &[9.0, 3.0]);
    assert_pooled(&pooled, 2, &[2.0, 1.0]);
}

#[tokio::test]
async fn pytorch_only_dense_weights_are_reported_as_unsupported() {
    let dir = model_dir(TOKEN_OUTPUT);
    let dense = dir.path().join("2_Dense");
    std::fs::create_dir(&dense).unwrap();
    std::fs::write(
        dense.join("config.json"),
        r#"{"in_features":2,"out_features":3,"bias":false}"#,
    )
    .unwrap();

    std::fs::write(dense.join("pytorch_model.bin"), b"not read").unwrap();
    let result = start(dir.path(), &["2_Dense"]).await;
    assert!(matches!(
        result,
        Err(BackendError::Start(message)) if message.contains("`pytorch_model.bin`") && message.contains("only supports `model.safetensors`")
    ));
}

#[tokio::test]
async fn dense_modules_are_applied_in_order_and_without_bias() {
    let dir = model_dir(TOKEN_OUTPUT);
    write_first_dense(dir.path(), None, safetensors::Dtype::F32);
    write_dense(
        dir.path(),
        "3_Dense",
        Some(TANH),
        (&[1.0, 0.0, 1.0, 0.0, 1.0, -1.0], 2, 3),
        None,
        safetensors::Dtype::F32,
    );
    let backend = start(dir.path(), &["2_Dense", "3_Dense"]).await.unwrap();
    // The first layer maps [3, 1] to [2.25, -0.375, 1.0].
    let pooled = backend.embed(batch(vec![0], vec![])).unwrap();
    assert_close(&pooled, 0, &[f32::tanh(3.25), f32::tanh(-1.375)]);
}

#[tokio::test]
async fn dense_resolution_error_stops_host_pooled_graph() {
    let dir = model_dir(TOKEN_OUTPUT);
    let result = OrtBackend::new(
        dir.path(),
        "float32".to_string(),
        ModelType::Embedding(Pool::Mean),
        async { Err(BackendError::WeightsNotFound("no_such_Dense".to_string())) },
    )
    .await;
    assert!(matches!(
        result,
        Err(BackendError::WeightsNotFound(message)) if message == "no_such_Dense"
    ));
}
