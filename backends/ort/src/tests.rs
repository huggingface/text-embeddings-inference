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

// The quantized export is a separate graph from the float32 one, and the backend looks for it
// at the model root before the `onnx/` subdirectory, mirroring the downloader that fetched it.
#[test]
fn int8_serves_the_quantized_graph_from_the_root_or_onnx_directory() {
    let model_path = std::env::temp_dir().join(format!("tei-ort-int8-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&model_path);
    std::fs::create_dir_all(model_path.join("onnx")).unwrap();
    std::fs::write(
        model_path.join("config.json"),
        r#"{"pad_token_id": 0, "hidden_size": 2, "num_hidden_layers": 1}"#,
    )
    .unwrap();
    // Serving the float32 graph instead would change the embeddings, so the assertions below
    // identify which graph the backend actually loaded.
    std::fs::write(model_path.join("model.onnx"), POOLED_OUTPUT).unwrap();
    std::fs::write(model_path.join("onnx").join("model_int8.onnx"), DUAL_OUTPUTS).unwrap();

    let backend = match OrtBackend::new(
        &model_path,
        String::from("int8"),
        ModelType::Embedding(Pool::Mean),
    ) {
        Ok(backend) => backend,
        Err(error) => panic!("int8 should be served from onnx/model_int8.onnx: {error}"),
    };
    let mixed = backend.embed(batch(vec![1], vec![0, 2])).unwrap();
    assert_pooled(&mixed, 1, &[9.0, 2.0]);
    assert_raw(&mixed, 0, &[2.0, 3.0, 4.0]);

    // A quantized graph at the model root takes precedence over the nested one.
    std::fs::write(model_path.join("model_int8.onnx"), POOLED_OUTPUT).unwrap();
    let backend = match OrtBackend::new(
        &model_path,
        String::from("int8"),
        ModelType::Embedding(Pool::Mean),
    ) {
        Ok(backend) => backend,
        Err(error) => panic!("int8 should be served from model_int8.onnx: {error}"),
    };
    let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
    assert_pooled(&pooled, 0, &[9.0, 3.0]);
    assert_pooled(&pooled, 2, &[2.0, 1.0]);

    std::fs::remove_dir_all(&model_path).unwrap();
}
