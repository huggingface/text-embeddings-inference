use std::cmp::{max, min};
use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hf_hub::api::tokio::{ApiError, ApiRepo};
use rand::Rng;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{instrument, Span};

use text_embeddings_backend_core::{Backend as CoreBackend, Predictions};
pub use text_embeddings_backend_core::{
    BackendError, Batch, Embedding, Embeddings, ModelType, OtlpProtocol, Pool,
};

mod dtype;
pub use crate::dtype::DType;

#[cfg(any(feature = "candle", feature = "ort"))]
use serde::Deserialize;

#[cfg(feature = "candle")]
use text_embeddings_backend_candle::CandleBackend;

#[cfg(feature = "ort")]
use text_embeddings_backend_ort::OrtBackend;

#[cfg(feature = "python")]
use text_embeddings_backend_python::PythonBackend;

fn powers_of_two(max_value: usize) -> Vec<usize> {
    let mut result = Vec::new();
    let mut power: usize = 1;

    while power <= max_value {
        result.push(power);
        power *= 2;
    }

    result
}

fn generate_bucket_sizes(bucket_size: usize, max_s: usize, base_exp: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut current = bucket_size;

    while current <= max_s {
        sizes.push(current);
        match current.checked_mul(base_exp) {
            Some(next) => current = next,
            None => break,
        }
    }

    sizes
}

fn is_hpu() -> bool {
    match Command::new("hl-smi")
        .args(["-Q", "name", "-f", "csv"])
        .output()
    {
        Ok(output) => output.status.success(),
        Err(_) => false,
    }
}

fn is_rocm() -> bool {
    match Command::new("rocm-smi").output() {
        Ok(output) => output.status.success(),
        Err(_) => false,
    }
}

#[derive(Debug, Clone)]
pub struct Backend {
    /// Channel to communicate with the background thread
    backend_sender: mpsc::Sender<BackendCommand>,
    /// Health status
    health_receiver: watch::Receiver<bool>,
    _backend_thread: Arc<BackendThread>,
    pub padded_model: bool,
    pub max_batch_size: Option<usize>,
    pub supports_token_embeddings: bool,
    pub has_fixed_pooling: bool,
    pub model_type: ModelType,
}

impl Backend {
    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        model_path: PathBuf,
        api_repo: Option<ApiRepo>,
        dtype: DType,
        model_type: ModelType,
        dense_path: Option<String>,
        uds_path: String,
        otlp_endpoint: Option<String>,
        otlp_service_name: String,
        otlp_protocol: OtlpProtocol,
    ) -> Result<Self, BackendError> {
        let (backend_sender, backend_receiver) = mpsc::channel(8);

        let backend = init_backend(
            model_path,
            api_repo,
            dtype,
            model_type.clone(),
            dense_path,
            uds_path,
            otlp_endpoint,
            otlp_service_name,
            otlp_protocol,
        )
        .await?;
        let padded_model = backend.is_padded();
        let max_batch_size = backend.max_batch_size();
        let supports_token_embeddings = backend.supports_token_embeddings();
        let has_fixed_pooling = backend.has_fixed_pooling();

        let (health_sender, health_receiver) = watch::channel(false);
        let _backend_thread =
            Arc::new(BackendThread::new(backend, backend_receiver, health_sender));

        Ok(Self {
            backend_sender,
            health_receiver,
            _backend_thread,
            padded_model,
            max_batch_size,
            supports_token_embeddings,
            has_fixed_pooling,
            model_type,
        })
    }

    #[instrument(skip(self))]
    pub async fn warmup_hpu(
        &self,
        mut max_input_length: usize,
        max_token: usize,
        max_bs: Option<usize>,
    ) -> Result<(), BackendError> {
        let read_env_var = |key: &str, default: usize| -> usize {
            env::var(key)
                .ok()
                .map_or(default, |value| value.parse::<usize>().unwrap())
        };
        let seq_bucket_size: usize = read_env_var("PAD_SEQUENCE_TO_MULTIPLE_OF", 128);
        let max_warmup_length: usize = read_env_var("MAX_WARMUP_SEQUENCE_LENGTH", max_input_length);
        let seq_len_exp_base: usize = read_env_var("SEQ_LEN_EXPONENT_BASE", 2);
        let max_batch_size = max_bs.unwrap_or_else(|| read_env_var("MAX_WARMUP_BATCH_SIZE", 8));

        let mut batch_sizes: Vec<usize> = powers_of_two(max_batch_size);
        if let Some(&last) = batch_sizes.last() {
            if last < max_batch_size {
                batch_sizes.push(max_batch_size);
            }
        }
        if max_warmup_length > max_input_length {
            return Err(BackendError::Start(
                format!("max_warmup_length ({max_warmup_length}) exceeds model's max_input_length ({max_input_length}), you can modify this value adding `-e MAX_WARMUP_SEQUENCE_LENGTH=<new_warmup_length>` to your Docker run command")
            ));
        }
        if seq_bucket_size > max_warmup_length {
            return Err(BackendError::Start(
                format!("PAD_SEQUENCE_TO_MULTIPLE_OF ({seq_bucket_size}) exceeds model's max warmup length ({max_warmup_length}), you can modify these values adding `-e PAD_SEQUENCE_TO_MULTIPLE_OF=<new_value>` or `-e MAX_WARMUP_SEQUENCE_LENGTH=<new_value> to your Docker run command`")
            ));
        }

        max_input_length = std::cmp::min(max_input_length, max_warmup_length);
        let mut seq_lengths: Vec<usize> =
            generate_bucket_sizes(seq_bucket_size, max_input_length, seq_len_exp_base);
        if let Some(&last) = seq_lengths.last() {
            if last < max_input_length {
                seq_lengths.push(max_input_length);
            }
        }

        let mut shapes: Vec<(u32, u32)> = Vec::with_capacity(batch_sizes.len() * seq_lengths.len());
        for batch_size in &batch_sizes {
            for seq_length in &seq_lengths {
                shapes.push((*batch_size as u32, *seq_length as u32));
            }
        }
        for shape in shapes.iter() {
            let batch = self.create_warmup_batch(*shape, max_token as u32, seq_bucket_size as u32);
            match &self.model_type {
                ModelType::Classifier => self.predict(batch).await.map(|_| ()),
                ModelType::Embedding(_) => self.embed(batch).await.map(|_| ()),
            }?;
            tracing::info!("finish warmup for batch: {}, length: {}", shape.0, shape.1);
        }
        Ok(())
    }

    #[instrument(skip(self))]
    pub async fn warmup_rocm(
        &self,
        mut max_input_length: usize,
        max_token: usize,
        max_bs: Option<usize>,
    ) -> Result<(), BackendError> {
        let read_env_var = |key: &str, default: usize| -> usize {
            env::var(key)
                .ok()
                .map_or(default, |value| value.parse::<usize>().unwrap())
        };
        let seq_bucket_size: usize = read_env_var("PAD_SEQUENCE_TO_MULTIPLE_OF", 128);
        let max_warmup_length: usize = read_env_var("MAX_WARMUP_SEQUENCE_LENGTH", max_input_length);
        let seq_len_exp_base: usize = read_env_var("SEQ_LEN_EXPONENT_BASE", 2);
        let max_batch_size = max_bs.unwrap_or_else(|| read_env_var("MAX_WARMUP_BATCH_SIZE", 8));

        let mut batch_sizes: Vec<usize> = powers_of_two(max_batch_size);
        if let Some(&last) = batch_sizes.last() {
            if last < max_batch_size {
                batch_sizes.push(max_batch_size);
            }
        }
        if max_warmup_length > max_input_length {
            return Err(BackendError::Start(
                format!("max_warmup_length ({max_warmup_length}) exceeds model's max_input_length ({max_input_length}), you can modify this value adding `-e MAX_WARMUP_SEQUENCE_LENGTH=<new_warmup_length>` to your Docker run command")
            ));
        }
        if seq_bucket_size > max_warmup_length {
            return Err(BackendError::Start(
                format!("PAD_SEQUENCE_TO_MULTIPLE_OF ({seq_bucket_size}) exceeds model's max warmup length ({max_warmup_length}), you can modify these values adding `-e PAD_SEQUENCE_TO_MULTIPLE_OF=<new_value>` or `-e MAX_WARMUP_SEQUENCE_LENGTH=<new_value> to your Docker run command`")
            ));
        }

        max_input_length = std::cmp::min(max_input_length, max_warmup_length);
        let mut seq_lengths: Vec<usize> =
            generate_bucket_sizes(seq_bucket_size, max_input_length, seq_len_exp_base);
        if let Some(&last) = seq_lengths.last() {
            if last < max_input_length {
                seq_lengths.push(max_input_length);
            }
        }

        let mut shapes: Vec<(u32, u32)> = Vec::with_capacity(batch_sizes.len() * seq_lengths.len());
        for batch_size in &batch_sizes {
            for seq_length in &seq_lengths {
                shapes.push((*batch_size as u32, *seq_length as u32));
            }
        }
        for shape in shapes.iter() {
            let batch = self.create_warmup_batch(*shape, max_token as u32, seq_bucket_size as u32);
            match &self.model_type {
                ModelType::Classifier => self.predict(batch).await.map(|_| ()),
                ModelType::Embedding(_) => self.embed(batch).await.map(|_| ()),
            }?;
            tracing::info!(
                "finish rocm warmup for batch: {}, length: {}",
                shape.0,
                shape.1
            );
        }
        Ok(())
    }

    #[instrument(skip_all)]
    pub fn create_warmup_batch(
        &self,
        shape: (u32, u32),
        max_token: u32,
        seq_bucket_size: u32,
    ) -> Batch {
        let (batch_size, length) = shape;
        let min_length = length.saturating_sub(seq_bucket_size).saturating_add(1);
        let tmp_length = if min_length < length {
            rand::rng().random_range(min_length..length)
        } else {
            length
        };
        let mut batched_input_ids = Vec::new();
        let mut batched_token_type_ids = Vec::new();
        let mut batched_position_ids = Vec::new();
        let mut cumulative_seq_lengths = Vec::with_capacity(batch_size as usize + 1);
        let mut pooled_indices = Vec::with_capacity(batch_size as usize);
        cumulative_seq_lengths.push(0);
        let input_ids: Vec<u32> = (0..tmp_length)
            .map(|_| rand::rng().random_range(0..max_token))
            .collect();
        let token_type_ids: Vec<u32> = vec![0; tmp_length as usize];
        let position_ids: Vec<u32> = (0..tmp_length).collect();
        let mut current_length = 0;
        for batch_id in 0..batch_size {
            batched_input_ids.extend(input_ids.iter().cloned());
            batched_token_type_ids.extend(token_type_ids.iter().cloned());
            batched_position_ids.extend(position_ids.iter().cloned());
            current_length += input_ids.len();
            cumulative_seq_lengths.push(current_length as u32);
            pooled_indices.push(batch_id);
        }
        Batch {
            input_ids: batched_input_ids,
            token_type_ids: batched_token_type_ids,
            position_ids: batched_position_ids,
            cumulative_seq_lengths,
            max_length: tmp_length,
            pooled_indices,
            raw_indices: vec![],
        }
    }

    #[instrument(skip(self))]
    pub async fn warmup(
        &self,
        max_input_length: usize,
        max_batch_tokens: usize,
        max_batch_requests: Option<usize>,
        padded_model: bool,
    ) -> Result<(), BackendError> {
        if is_hpu() {
            return self
                .warmup_hpu(max_input_length, max_batch_tokens, max_batch_requests)
                .await;
        }

        if is_rocm() {
            return self
                .warmup_rocm(max_input_length, max_batch_tokens, max_batch_requests)
                .await;
        }

        // In padded_model (CPU), use minimal warmup size (max_input_length tokens) for fast startup
        // Non-padded (GPU), use full max_batch_tokens to exercise production batching limits
        let warmup_tokens = if padded_model {
            max_input_length.min(max_batch_tokens)
        } else {
            max_batch_tokens
        };

        let mut input_ids = Vec::with_capacity(warmup_tokens);
        let mut token_type_ids = Vec::with_capacity(warmup_tokens);
        let mut position_ids = Vec::with_capacity(warmup_tokens);

        let mut cumulative_seq_lengths = vec![0];
        let mut pooled_indices = Vec::new();

        let mut i = 0_u32;
        let mut remaining = warmup_tokens;
        let mut cumulative_length = 0;
        let mut max_length = 0;

        while remaining > 0 {
            let request_length = min(remaining, max_input_length);
            cumulative_length += request_length;
            max_length = max(max_length, request_length as u32);

            input_ids.extend(vec![0; request_length]);
            token_type_ids.extend(vec![0; request_length]);
            position_ids.extend((0..request_length as u32).collect::<Vec<u32>>());

            cumulative_seq_lengths.push(cumulative_length as u32);
            pooled_indices.push(i);

            i += 1;
            remaining = remaining.saturating_sub(max_input_length);
            if let Some(max_batch_requests) = &max_batch_requests {
                if i as usize == *max_batch_requests {
                    break;
                }
            }
        }

        let batch = Batch {
            input_ids,
            token_type_ids,
            position_ids,
            cumulative_seq_lengths,
            max_length,
            pooled_indices,
            raw_indices: vec![],
        };

        match &self.model_type {
            ModelType::Classifier => self.predict(batch).await.map(|_| ()),
            ModelType::Embedding(_) => self.embed(batch).await.map(|_| ()),
        }
    }

    #[instrument(skip(self))]
    pub async fn health(&self) -> Result<(), BackendError> {
        if *self.health_receiver.borrow() {
            // The backend is healthy. Only do a basic health check by calling the
            // the underlying health method.

            let (sender, receiver) = oneshot::channel();
            self.backend_sender
                .send(BackendCommand::Health(Span::current(), sender))
                .await
                .expect("No backend receiver. This is a bug.");
            receiver.await.expect(
                "Backend blocking task dropped the sender without sending a response. This is a bug.",
            )
        } else {
            // The backend is un-healthy or only just started. Do a more advanced health check
            // by calling the model forward on a test batch

            let batch = Batch {
                input_ids: vec![0],
                token_type_ids: vec![0],
                position_ids: vec![0],
                cumulative_seq_lengths: vec![0, 1],
                max_length: 1,
                pooled_indices: vec![0],
                raw_indices: vec![],
            };
            match &self.model_type {
                ModelType::Classifier => self.predict(batch).await.map(|_| ()),
                ModelType::Embedding(_) => self.embed(batch).await.map(|_| ()),
            }
        }
    }

    #[instrument(skip(self))]
    pub fn health_watcher(&self) -> watch::Receiver<bool> {
        self.health_receiver.clone()
    }

    #[instrument(skip_all)]
    pub async fn embed(&self, batch: Batch) -> Result<(Embeddings, Duration), BackendError> {
        let (sender, receiver) = oneshot::channel();

        self.backend_sender
            .send(BackendCommand::Embed(batch, Span::current(), sender))
            .await
            .expect("No backend receiver. This is a bug.");
        receiver.await.expect(
            "Backend blocking task dropped the sender without send a response. This is a bug.",
        )
    }

    #[instrument(skip_all)]
    pub async fn predict(&self, batch: Batch) -> Result<(Predictions, Duration), BackendError> {
        let (sender, receiver) = oneshot::channel();

        self.backend_sender
            .send(BackendCommand::Predict(batch, Span::current(), sender))
            .await
            .expect("No backend receiver. This is a bug.");
        receiver.await.expect(
            "Backend blocking task dropped the sender without send a response. This is a bug.",
        )
    }
}

#[allow(unused, clippy::too_many_arguments)]
async fn init_backend(
    model_path: PathBuf,
    api_repo: Option<ApiRepo>,
    dtype: DType,
    model_type: ModelType,
    dense_path: Option<String>,
    uds_path: String,
    otlp_endpoint: Option<String>,
    otlp_service_name: String,
    otlp_protocol: OtlpProtocol,
) -> Result<Box<dyn CoreBackend + Send>, BackendError> {
    let mut backend_start_failed = false;
    let api_repo = api_repo.map(Arc::new);

    #[cfg(feature = "ort")]
    {
        if let Some(api_repo) = api_repo.as_ref() {
            let start = std::time::Instant::now();
            let model_files = download_onnx(api_repo.clone())
                .await
                .map_err(|err| BackendError::WeightsNotFound(err.to_string()))?;
            match model_files.is_empty() {
                true => {
                    tracing::error!("Model ONNX files not found in the repository. You can easily create ONNX files using the following scripts: https://gist.github.com/tomaarsen/4b00b0e3be8884efa64cfab9230b161f, or use this Space: https://huggingface.co/spaces/sentence-transformers/backend-export")
                }
                false => {
                    tracing::info!("Model ONNX weights downloaded in {:?}", start.elapsed())
                }
            }
        }

        // NOTE: for ONNX we need to retrieve the `tokenizer_config.json` to identify which
        // `padding_side` needs to be applied for the input processing and the pooling
        if let Some(api_repo) = api_repo.as_ref() {
            tracing::info!("Downloading `tokenizer_config.json`");
            match api_repo.get("tokenizer_config.json").await {
                Ok(_) => (),
                Err(err) => {
                    tracing::warn!("Could not download `tokenizer_config.json`: {}", err)
                }
            }
        }

        let backend = OrtBackend::new(&model_path, dtype.to_string(), model_type.clone());
        match backend {
            Ok(mut b) => {
                if b.has_fixed_pooling()
                    && b.supports_token_embeddings()
                    && dense_path.is_none()
                    && can_pool_tokens(&model_path, api_repo.as_deref()).await
                {
                    b.use_token_pooling();
                }
                return Ok(Box::new(b));
            }
            Err(err) => {
                tracing::error!("Could not start ORT backend: {err}");
                backend_start_failed = true;
            }
        }
    }

    if let Some(api_repo) = api_repo.as_ref() {
        if cfg!(feature = "python") || cfg!(feature = "candle") {
            let start = std::time::Instant::now();
            if download_safetensors(api_repo.clone()).await.is_err() {
                tracing::warn!("safetensors weights not found. Using `pytorch_model.bin` instead. Model loading will be significantly slower.");
                tracing::info!("Downloading `pytorch_model.bin`");
                api_repo
                    .get("pytorch_model.bin")
                    .await
                    .map_err(|err| BackendError::WeightsNotFound(err.to_string()))?;
            }

            tracing::info!("Model weights downloaded in {:?}", start.elapsed());
        }
    }

    if cfg!(feature = "candle") {
        #[cfg(feature = "candle")]
        {
            let dense_paths = if let Some(api_repo) = api_repo.as_ref() {
                let start = std::time::Instant::now();
                let dense_paths = download_dense_modules(api_repo, dense_path)
                    .await
                    .map_err(|err| BackendError::WeightsNotFound(err.to_string()))?;
                tracing::info!("Dense modules downloaded in {:?}", start.elapsed());
                Some(dense_paths)
            } else {
                // TODO(alvarobartt): eventually detach the Sentence Transformers module handling
                // to prevent from duplicated code here and there
                // For local models, try to parse modules.json and handle dense_path logic
                let modules_json_path = model_path.join("modules.json");
                if modules_json_path.exists() {
                    match parse_dense_paths_from_modules(&modules_json_path).await {
                        Ok(module_paths) => match module_paths.len() {
                            0 => Some(vec![]),
                            1 => {
                                let path_to_use = if let Some(ref user_path) = dense_path {
                                    if user_path != &module_paths[0] {
                                        tracing::info!("`{}` found in `modules.json`, but using provided `--dense-path={user_path}` instead", module_paths[0]);
                                    }
                                    user_path.clone()
                                } else {
                                    module_paths[0].clone()
                                };
                                Some(vec![path_to_use])
                            }
                            _ => {
                                if dense_path.is_some() {
                                    tracing::warn!("A value for `--dense-path` was provided, but since there's more than one subsequent Dense module, then the provided value will be ignored.");
                                }
                                Some(module_paths)
                            }
                        },
                        Err(err) => {
                            tracing::warn!("Failed to parse local modules.json: {err}");
                            None
                        }
                    }
                } else {
                    None
                }
            };

            let backend = CandleBackend::new(
                &model_path,
                dtype.to_string(),
                model_type.clone(),
                dense_paths,
            );
            match backend {
                Ok(b) => return Ok(Box::new(b)),
                Err(err) => {
                    tracing::error!("Could not start Candle backend: {err}");
                    backend_start_failed = true;
                }
            }
        }
    }

    if cfg!(feature = "python") {
        #[cfg(feature = "python")]
        {
            let backend = std::thread::spawn(move || {
                PythonBackend::new(
                    model_path.to_str().unwrap().to_string(),
                    dtype.to_string(),
                    model_type,
                    uds_path,
                    otlp_endpoint,
                    otlp_service_name,
                    otlp_protocol,
                )
            })
            .join()
            .expect("Python Backend management thread failed");

            match backend {
                Ok(b) => return Ok(Box::new(b)),
                Err(err) => {
                    tracing::error!("Could not start Python backend: {err}");
                    backend_start_failed = true;
                }
            }
        }
    }

    if backend_start_failed {
        Err(BackendError::Start(
            "Could not start a suitable backend".to_string(),
        ))
    } else {
        Err(BackendError::NoBackend)
    }
}

#[derive(Debug)]
struct BackendThread(Option<JoinHandle<()>>);

impl BackendThread {
    fn new(
        backend: Box<dyn CoreBackend + Send>,
        mut backend_receiver: mpsc::Receiver<BackendCommand>,
        health_sender: watch::Sender<bool>,
    ) -> Self {
        let handle = std::thread::spawn(move || {
            while let Some(cmd) = backend_receiver.blocking_recv() {
                let start = Instant::now();
                let mut healthy = false;
                match cmd {
                    BackendCommand::Health(span, sender) => {
                        let _span = span.entered();
                        let _ = sender.send(backend.health().map(|_| healthy = true));
                    }
                    BackendCommand::Embed(batch, span, sender) => {
                        let _span = span.entered();
                        let _ = sender.send(backend.embed(batch).map(|e| {
                            healthy = true;
                            (e, start.elapsed())
                        }));
                    }
                    BackendCommand::Predict(batch, span, sender) => {
                        let _span = span.entered();
                        let _ = sender.send(backend.predict(batch).map(|e| {
                            healthy = true;
                            (e, start.elapsed())
                        }));
                    }
                };
                let _ = health_sender.send(healthy);
            }
        });
        Self(Some(handle))
    }
}

impl Drop for BackendThread {
    fn drop(&mut self) {
        self.0.take().unwrap().join().unwrap();
    }
}

enum BackendCommand {
    Health(Span, oneshot::Sender<Result<(), BackendError>>),
    Embed(
        Batch,
        Span,
        oneshot::Sender<Result<(Embeddings, Duration), BackendError>>,
    ),
    Predict(
        Batch,
        Span,
        #[allow(clippy::type_complexity)]
        oneshot::Sender<Result<(Predictions, Duration), BackendError>>,
    ),
}

async fn download_safetensors(api: Arc<ApiRepo>) -> Result<Vec<PathBuf>, ApiError> {
    // Single file
    tracing::info!("Downloading `model.safetensors`");
    match api.get("model.safetensors").await {
        Ok(p) => return Ok(vec![p]),
        Err(err) => tracing::warn!("Could not download `model.safetensors`: {}", err),
    };

    // Sharded weights
    // Download and parse index file
    tracing::info!("Downloading `model.safetensors.index.json`");
    let index_file = api.get("model.safetensors.index.json").await?;
    let index_file_string: String =
        std::fs::read_to_string(index_file).expect("model.safetensors.index.json is corrupted");
    let json: serde_json::Value = serde_json::from_str(&index_file_string)
        .expect("model.safetensors.index.json is corrupted");

    let weight_map = match json.get("weight_map") {
        Some(serde_json::Value::Object(map)) => map,
        _ => panic!("model.safetensors.index.json is corrupted"),
    };

    let mut safetensors_filenames = std::collections::HashSet::new();
    for value in weight_map.values() {
        if let Some(file) = value.as_str() {
            safetensors_filenames.insert(file.to_string());
        }
    }

    // Download weight files
    let handles: Vec<_> = safetensors_filenames
        .into_iter()
        .map(|n| {
            let api = Arc::clone(&api);
            tokio::spawn(async move {
                tracing::info!("Downloading `{}`", n);
                api.get(&n).await
            })
        })
        .collect();

    let mut safetensors_files = Vec::with_capacity(handles.len());
    for handle in handles {
        // Await the JoinHandle to get the result of the task,
        // then unpack the inner result from api.get()
        safetensors_files.push(handle.await??);
    }

    Ok(safetensors_files)
}

#[cfg(feature = "ort")]
async fn download_onnx(api: Arc<ApiRepo>) -> Result<Vec<PathBuf>, ApiError> {
    // TODO: Most likely all the download functions could benefit from the information defined in
    // `info()` so that we just need to run the HTTP GET request once (and more efficiently
    // download the required and existing files only).
    let filenames = match api.info().await {
        Ok(info) => Some(
            info.siblings
                .iter()
                .filter_map(|s| {
                    if s.rfilename.starts_with("model.onnx")
                        || s.rfilename.starts_with("onnx/model.onnx")
                    {
                        Some(s.rfilename.to_string())
                    } else {
                        None
                    }
                })
                .collect::<Vec<String>>(),
        ),
        Err(_) => None,
    };

    match filenames {
        Some(files) if !files.is_empty() => {
            let handles: Vec<_> = files
                .into_iter()
                .map(|file| {
                    let api = Arc::clone(&api);
                    tokio::spawn(async move {
                        tracing::info!("Downloading `{}`", file);
                        let time = std::time::Instant::now();
                        match api.get(&file).await {
                            Ok(f) => {
                                tracing::info!(
                                    "Successfully downloaded `{}` in {} s",
                                    file,
                                    time.elapsed().as_secs_f32()
                                );
                                Some(f)
                            }
                            Err(err) => {
                                tracing::warn!("Could not download `{file}`: {err}");
                                None
                            }
                        }
                    })
                })
                .collect();

            let mut downloaded_files = Vec::<PathBuf>::with_capacity(handles.len());
            for handle in handles {
                match handle.await {
                    Ok(Some(f)) => downloaded_files.push(f),
                    _ => (),
                }
            }
            Ok(downloaded_files)
        }
        _ => {
            let mut downloaded_files = Vec::<PathBuf>::new();

            tracing::info!("Downloading `onnx/model.onnx`");
            match api.get("onnx/model.onnx").await {
                Ok(p) => downloaded_files.push(p),
                Err(err) => {
                    tracing::warn!("Could not download `onnx/model.onnx`: {err}");
                    tracing::info!("Downloading `model.onnx`");

                    match api.get("model.onnx").await {
                        Ok(p) => downloaded_files.push(p),
                        Err(err) => tracing::warn!("Could not download `model.onnx`: {err}"),
                    };
                }
            };

            tracing::info!("Downloading `onnx/model.onnx_data`");
            match api.get("onnx/model.onnx_data").await {
                Ok(p) => downloaded_files.push(p),
                Err(err) => {
                    tracing::warn!("Could not download `onnx/model.onnx_data`: {err}");
                    tracing::info!("Downloading `model.onnx_data`");

                    match api.get("model.onnx_data").await {
                        Ok(p) => downloaded_files.push(p),
                        Err(err) => tracing::warn!("Could not download `model.onnx_data`: {err}"),
                    }
                }
            }

            Ok(downloaded_files)
        }
    }
}

#[cfg(any(feature = "candle", feature = "ort"))]
#[derive(Debug, Clone, Deserialize, PartialEq)]
enum ModuleType {
    #[serde(rename = "sentence_transformers.models.Dense")]
    #[serde(alias = "sentence_transformers.base.modules.dense.Dense")]
    Dense,
    #[serde(rename = "sentence_transformers.models.Normalize")]
    #[serde(alias = "sentence_transformers.base.modules.normalize.Normalize")]
    #[serde(alias = "sentence_transformers.sentence_transformer.modules.normalize.Normalize")]
    Normalize,
    #[serde(rename = "sentence_transformers.models.Pooling")]
    #[serde(alias = "sentence_transformers.sentence_transformer.modules.pooling.Pooling")]
    Pooling,
    #[serde(rename = "sentence_transformers.models.Transformer")]
    #[serde(alias = "sentence_transformers.base.modules.transformer.Transformer")]
    Transformer,
}

#[cfg(any(feature = "candle", feature = "ort"))]
#[derive(Debug, Clone, Deserialize)]
struct ModuleConfig {
    #[allow(dead_code)]
    idx: usize,
    #[allow(dead_code)]
    name: String,
    path: String,
    #[serde(rename = "type")]
    module_type: ModuleType,
}

// Re-pooling token embeddings must not silently skip a Dense projection or
// another transformation baked into the graph's sentence output.
#[cfg(feature = "ort")]
async fn can_pool_tokens(root: &std::path::Path, repo: Option<&ApiRepo>) -> bool {
    async fn read(root: &std::path::Path, repo: Option<&ApiRepo>, name: &str) -> Option<String> {
        let path = match repo {
            Some(repo) => repo.get(name).await.ok()?,
            None => root.join(name),
        };
        std::fs::read_to_string(path).ok()
    }

    let Some(content) = read(root, repo, "modules.json").await else {
        return false;
    };
    if !simple_sentence_head(&content) {
        return false;
    }
    read(root, repo, "1_Pooling/config.json")
        .await
        .is_some_and(|config| single_pooling_mode(&config))
}

#[cfg(feature = "ort")]
fn simple_sentence_head(content: &str) -> bool {
    let Ok(modules) = serde_json::from_str::<Vec<ModuleConfig>>(content) else {
        return false;
    };
    use ModuleType::{Normalize, Pooling, Transformer};
    let types: Vec<_> = modules.iter().map(|module| &module.module_type).collect();
    matches!(
        types.as_slice(),
        [Transformer, Pooling] | [Transformer, Pooling, Normalize]
    ) && modules[1].path == "1_Pooling"
}

// Sentence Transformers can concatenate several pooling modes. TEI applies just one.
#[cfg(feature = "ort")]
fn single_pooling_mode(content: &str) -> bool {
    let Ok(config) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(content)
    else {
        return false;
    };
    let mut modes = config
        .iter()
        .filter(|(key, value)| key.starts_with("pooling_mode_") && value.as_bool() == Some(true));
    match (modes.next(), modes.next(), config.get("pooling_mode")) {
        (Some((key, _)), None, None) => matches!(
            key.as_str(),
            "pooling_mode_cls_token" | "pooling_mode_mean_tokens" | "pooling_mode_lasttoken"
        ),
        (None, None, Some(mode)) => matches!(mode.as_str(), Some("cls" | "mean" | "lasttoken")),
        _ => false,
    }
}

#[cfg(feature = "candle")]
async fn download_file(api: &ApiRepo, file_path: &str) -> Result<PathBuf, ApiError> {
    tracing::info!("Downloading `{}`", file_path);
    api.get(file_path).await
}

#[cfg(feature = "candle")]
async fn parse_dense_paths_from_modules(
    modules_path: &PathBuf,
) -> Result<Vec<String>, std::io::Error> {
    let content = std::fs::read_to_string(modules_path)?;
    let modules: Vec<ModuleConfig> = serde_json::from_str(&content)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;

    Ok(modules
        .into_iter()
        .filter(|module| module.module_type == ModuleType::Dense)
        .map(|module| module.path)
        .collect::<Vec<String>>())
}

#[cfg(feature = "candle")]
#[instrument(skip_all)]
pub async fn download_dense_modules(
    api: &ApiRepo,
    dense_path: Option<String>,
) -> Result<Vec<String>, ApiError> {
    match download_file(api, "modules.json").await {
        Ok(modules_path) => {
            // If `modules.json` exists, then parse it to capture the Dense modules
            match parse_dense_paths_from_modules(&modules_path).await {
                Ok(module_paths) => {
                    match module_paths.len() {
                        0 => Ok(vec![]),
                        // NOTE: if there's only a single Dense module defined i.e., there are
                        // no sequential Dense modules to be applied, then the one defined in
                        // `modules.json` will be downloaded, unless the user has specified
                        // another valid `--dense-path` (that exists in the repository), e.g.
                        // defualt might be set to `2_Dense_1024/`, but the user might want to
                        // use `2_Dense/` instead (see https://huggingface.co/NovaSearch/stella_en_400M_v5)
                        1 => {
                            let path_to_use = if let Some(ref user_path) = dense_path {
                                if user_path != &module_paths[0] {
                                    tracing::info!("`{}` found in `modules.json`, but using provided `--dense-path={user_path}` instead", module_paths[0]);
                                }
                                user_path.clone()
                            } else {
                                module_paths[0].clone()
                            };

                            download_dense_module(api, &path_to_use)
                                .await
                                .map_err(|err| {
                                    tracing::error!(
                                        "Failed to download dense module {}: {}",
                                        path_to_use,
                                        err
                                    );
                                    err
                                })?;
                            Ok(vec![path_to_use])
                        }
                        // NOTE: in any other case i.e., more than 1 Dense module, then download
                        // them all, and then sort them to ensure those are applied sequentially
                        _ => {
                            if dense_path.is_some() {
                                tracing::warn!("A value for `--dense-path` was provided, but since there's more than one subsequent Dense module, then the provided value will be ignored.");
                            }

                            for module_path in &module_paths {
                                // NOTE: since the Dense modules here are specified in the
                                // `modules.json` file, then fail if any of those cannot be
                                // downloaded
                                download_dense_module(api, module_path)
                                    .await
                                    .map_err(|err| {
                                        tracing::error!(
                                            "Failed to download `{module_path}` file: {err}"
                                        );
                                        err
                                    })?;
                            }
                            Ok(module_paths)
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!("`modules.json` could be downloaded but parsing the modules failed: {err}; so no Dense modules will be downloaded.");
                    Ok(vec![])
                }
            }
        }
        // NOTE: if `modules.json` is not there, then no modules will be downloaded, which most
        // likely means that the model is not a Sentence Transformer model
        Err(_) => Ok(vec![]),
    }
}

#[cfg(feature = "candle")]
async fn download_dense_module(api: &ApiRepo, dense_path: &str) -> Result<PathBuf, ApiError> {
    // Download `config.json` for the Dense module
    let config_file = format!("{}/config.json", dense_path);
    let config_path = match download_file(api, &config_file).await {
        Ok(path) => path,
        Err(err) => {
            tracing::warn!("Failed to download `{config_file}` file: {err}");
            return Err(err);
        }
    };

    // Try to download the `model.safetensors` first
    let safetensors_file = format!("{}/model.safetensors", dense_path);
    if let Err(err) = download_file(api, &safetensors_file).await {
        tracing::warn!("Failed to download `{safetensors_file}` file: {err}");
        // Fallback to former `pytorch_model.bin`
        let pytorch_file = format!("{}/pytorch_model.bin", dense_path);
        if let Err(err) = download_file(api, &pytorch_file).await {
            tracing::warn!("Failed to download `{pytorch_file}` file: {err}");
            return Err(err);
        }
    }

    Ok(config_path.parent().unwrap().to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc as std_mpsc;
    use tokio::sync::mpsc::UnboundedSender;

    #[cfg(any(feature = "candle", feature = "ort"))]
    #[test]
    fn sentence_transformers_module_names_are_compatible() {
        for (names, expected) in [
            (
                vec![
                    "sentence_transformers.models.Dense",
                    "sentence_transformers.base.modules.dense.Dense",
                ],
                ModuleType::Dense,
            ),
            (
                vec![
                    "sentence_transformers.models.Normalize",
                    "sentence_transformers.base.modules.normalize.Normalize",
                    "sentence_transformers.sentence_transformer.modules.normalize.Normalize",
                ],
                ModuleType::Normalize,
            ),
            (
                vec![
                    "sentence_transformers.models.Pooling",
                    "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
                ],
                ModuleType::Pooling,
            ),
            (
                vec![
                    "sentence_transformers.models.Transformer",
                    "sentence_transformers.base.modules.transformer.Transformer",
                ],
                ModuleType::Transformer,
            ),
        ] {
            for name in names {
                let config: ModuleConfig = serde_json::from_value(serde_json::json!({
                    "idx": 2, "name": "2", "path": "2_Dense", "type": name
                }))
                .unwrap();
                assert_eq!(config.module_type, expected);
                assert_eq!(config.path, "2_Dense");
            }
        }
    }

    #[cfg(any(feature = "candle", feature = "ort"))]
    #[test]
    fn unsupported_sentence_transformers_modules_are_rejected() {
        let module = serde_json::json!({
            "idx": 2, "name": "2", "path": "2_Unknown", "type": "sentence_transformers.models.Unknown"
        });
        assert!(serde_json::from_value::<ModuleConfig>(module).is_err());
    }

    #[cfg(feature = "ort")]
    #[test]
    fn only_repool_plain_sentence_transformers_exports() {
        let pipeline = |names: &[&str]| {
            let modules: Vec<_> = names
                .iter()
                .enumerate()
                .map(|(idx, name)| {
                    serde_json::json!({
                        "idx": idx, "name": idx.to_string(), "path": format!("{idx}_{name}"),
                        "type": format!("sentence_transformers.models.{name}"),
                    })
                })
                .collect();
            simple_sentence_head(&serde_json::to_string(&modules).unwrap())
        };
        assert!(pipeline(&["Transformer", "Pooling"]));
        assert!(pipeline(&["Transformer", "Pooling", "Normalize"]));
        assert!(!pipeline(&["Transformer", "Pooling", "Dense", "Normalize"]));
        assert!(!pipeline(&["Transformer", "Pooling", "Custom"]));
        assert!(!simple_sentence_head("[]"));
        assert!(single_pooling_mode(r#"{"pooling_mode":"lasttoken"}"#));
        assert!(single_pooling_mode(
            r#"{"pooling_mode_cls_token":false,"pooling_mode_mean_tokens":true}"#
        ));
        assert!(!single_pooling_mode(
            r#"{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":true}"#
        ));
        assert!(!single_pooling_mode(r#"{"pooling_mode":"max"}"#));
        assert!(!single_pooling_mode("{}"));
    }

    /// Backend that blocks in `embed` and `predict` until the `release` channel is closed
    struct BlockedBackend {
        started: UnboundedSender<()>,
        release: std_mpsc::Receiver<()>,
    }

    impl CoreBackend for BlockedBackend {
        fn health(&self) -> Result<(), BackendError> {
            Ok(())
        }

        fn is_padded(&self) -> bool {
            false
        }

        fn embed(&self, _batch: Batch) -> Result<Embeddings, BackendError> {
            let _ = self.started.send(());
            let _ = self.release.recv();
            Ok(Embeddings::default())
        }

        fn predict(&self, _batch: Batch) -> Result<Predictions, BackendError> {
            let _ = self.started.send(());
            let _ = self.release.recv();
            Ok(Predictions::default())
        }
    }

    fn test_backend(backend: impl CoreBackend + Send + 'static) -> Backend {
        let (backend_sender, backend_receiver) = mpsc::channel(8);
        let (health_sender, health_receiver) = watch::channel(true);
        let supports_token_embeddings = backend.supports_token_embeddings();
        let has_fixed_pooling = backend.has_fixed_pooling();
        Backend {
            backend_sender,
            health_receiver,
            _backend_thread: Arc::new(BackendThread::new(
                Box::new(backend),
                backend_receiver,
                health_sender,
            )),
            padded_model: false,
            max_batch_size: None,
            supports_token_embeddings,
            has_fixed_pooling,
            model_type: ModelType::Embedding(Pool::Cls),
        }
    }

    fn test_batch() -> Batch {
        Batch {
            input_ids: vec![0],
            token_type_ids: vec![0],
            position_ids: vec![0],
            cumulative_seq_lengths: vec![0, 1],
            max_length: 1,
            pooled_indices: vec![0],
            raw_indices: vec![],
        }
    }

    /// Health checks queued behind a busy backend thread fill the backend channel. `embed` and
    /// `predict` must then wait for room in the channel instead of panicking with `Full(..)`.
    #[tokio::test]
    async fn embed_and_predict_wait_when_backend_channel_is_full() {
        let (started_sender, mut started_receiver) = tokio::sync::mpsc::unbounded_channel();
        let (release_sender, release_receiver) = std_mpsc::channel::<()>();
        let backend = test_backend(BlockedBackend {
            started: started_sender,
            release: release_receiver,
        });

        // Keep the backend thread busy with a first forward pass
        let first = tokio::spawn({
            let backend = backend.clone();
            async move { backend.embed(test_batch()).await.map(|_| ()) }
        });
        started_receiver.recv().await.unwrap();

        // Queue more health checks than the channel can hold
        let mut pending = Vec::new();
        for _ in 0..16 {
            let backend = backend.clone();
            pending.push(tokio::spawn(async move { backend.health().await }));
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            while backend.backend_sender.capacity() > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("backend channel did not fill up");

        let embed = tokio::spawn({
            let backend = backend.clone();
            async move { backend.embed(test_batch()).await.map(|_| ()) }
        });
        let predict = tokio::spawn({
            let backend = backend.clone();
            async move { backend.predict(test_batch()).await.map(|_| ()) }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!embed.is_finished(), "embed gave up on a full channel");
        assert!(!predict.is_finished(), "predict gave up on a full channel");

        // Unblock the backend thread: everything queued must now complete
        drop(release_sender);
        first.await.unwrap().unwrap();
        for health in pending {
            health.await.unwrap().unwrap();
        }
        embed.await.unwrap().unwrap();
        predict.await.unwrap().unwrap();
    }
}
