/// Text Embedding Inference Webserver
mod logging;
mod prometheus;

#[cfg(feature = "http")]
mod http;

#[cfg(feature = "http")]
use ::http::HeaderMap;

#[cfg(feature = "grpc")]
mod grpc;

#[cfg(feature = "grpc")]
use tonic::codegen::http::HeaderMap;

mod shutdown;

use anyhow::{anyhow, Context, Result};
use hf_hub::api::tokio::ApiBuilder;
use hf_hub::{Repo, RepoType};
use serde::Deserialize;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::time::{Duration, Instant};
use text_embeddings_backend::{DType, OtlpProtocol, Pool};
use text_embeddings_core::download::{download_artifacts, ST_CONFIG_NAMES};
use text_embeddings_core::infer::Infer;
use text_embeddings_core::queue::Queue;
use text_embeddings_core::tokenization::Tokenization;
use text_embeddings_core::TextEmbeddingsError;
use tokenizers::processors::sequence::Sequence;
use tokenizers::processors::template::TemplateProcessing;
use tokenizers::{PostProcessorWrapper, Tokenizer};
use tracing::Span;

pub use logging::init_logging;

const USER_AGENT_NAME: &str = "text-embeddings-inference";
const USER_AGENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Create entrypoint
#[allow(clippy::too_many_arguments)]
pub async fn run(
    model_id: String,
    revision: Option<String>,
    tokenization_workers: Option<usize>,
    dtype: Option<DType>,
    served_model_name: String,
    pooling: Option<text_embeddings_backend::Pool>,
    max_concurrent_requests: usize,
    max_batch_tokens: usize,
    max_batch_requests: Option<usize>,
    max_client_batch_size: usize,
    auto_truncate: bool,
    max_input_length: Option<usize>,
    default_prompt: Option<String>,
    default_prompt_name: Option<String>,
    dense_path: Option<String>,
    hf_token: Option<String>,
    hostname: Option<String>,
    port: u16,
    root_path: Option<String>,
    uds_path: Option<String>,
    huggingface_hub_cache: Option<String>,
    payload_limit: usize,
    api_key: Option<String>,
    otlp_endpoint: Option<String>,
    otlp_service_name: String,
    otlp_protocol: OtlpProtocol,
    prometheus_port: Option<u16>,
    cors_allow_origin: Option<Vec<String>>,
) -> Result<()> {
    let model_id_path = Path::new(&model_id);
    let (model_root, api_repo) = if model_id_path.exists() && model_id_path.is_dir() {
        // Using a local model
        (model_id_path.to_path_buf(), None)
    } else {
        let mut builder = ApiBuilder::from_env()
            .with_progress(false)
            .with_user_agent(USER_AGENT_NAME, USER_AGENT_VERSION);

        if let Some(cache_dir) = huggingface_hub_cache {
            builder = builder.with_cache_dir(cache_dir.into());
        }

        // NOTE: Only set the `token` if it's not None, otherwise leave it as default so that the
        // token from the cache location is pulled instead, if exists
        if hf_token.is_some() {
            builder = builder.with_token(hf_token);
        }

        if let Ok(origin) = std::env::var("HF_HUB_USER_AGENT_ORIGIN") {
            builder = builder.with_user_agent("origin", origin.as_str());
        }

        let api = builder.build().unwrap();
        let api_repo = api.repo(Repo::with_revision(
            model_id.clone(),
            RepoType::Model,
            revision.clone().unwrap_or("main".to_string()),
        ));

        // Download model from the Hub
        (
            download_artifacts(&api_repo, pooling.is_none())
                .await
                .context("Could not download model artifacts")?,
            Some(api_repo),
        )
    };

    // Load config
    let config_path = model_root.join("config.json");
    let config = fs::read_to_string(config_path).context("`config.json` not found")?;
    let config: ModelConfig =
        serde_json::from_str(&config).context("Failed to parse `config.json`")?;

    // Classification scores are independent sigmoids rather than a softmax for multi-label models
    let multi_label = config.problem_type.as_deref() == Some("multi_label_classification");

    // Set model type from config
    let backend_model_type = get_backend_model_type(&config, &model_root, pooling)?;

    // Info model type
    let model_type = match &backend_model_type {
        text_embeddings_backend::ModelType::Classifier => {
            let id2label = config
                .id2label
                .context("`config.json` does not contain `id2label`")?;
            let n_classes = id2label.len();
            let classifier_model = ClassifierModel {
                id2label,
                label2id: config
                    .label2id
                    .context("`config.json` does not contain `label2id`")?,
            };
            if n_classes > 1 {
                ModelType::Classifier(classifier_model)
            } else {
                ModelType::Reranker(classifier_model)
            }
        }
        text_embeddings_backend::ModelType::Embedding(pool) => {
            ModelType::Embedding(EmbeddingModel {
                pooling: pool.to_string(),
            })
        }
    };

    // Load tokenizer
    let tokenizer_path = model_root.join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(tokenizer_path).expect(
        "tokenizer.json not found. text-embeddings-inference only supports fast tokenizers",
    );
    tokenizer.with_padding(None);
    // Old Qwen2  repos updates the post processor manually instead of into the tokenizer.json.
    // Newer ones (https://huggingface.co/jinaai/jina-code-embeddings-0.5b/tree/main) have it in the tokenizer.json. This is to support both cases.
    // https://huggingface.co/Alibaba-NLP/gte-Qwen2-1.5B-instruct/blob/main/tokenization_qwen.py#L246
    if config.model_type == "qwen2"
        && config
            .auto_map
            .as_ref()
            .is_some_and(|m| m.get("AutoModel") == Some(&"modeling_qwen.Qwen2Model".to_string()))
    {
        tracing::warn!("Model is detected as a Qwen2 model with remote code. Adding a post processor manually as the tokenizer.json does not contain a post processor.");
        let template = TemplateProcessing::builder()
            .try_single("$A:0 <|endoftext|>:0")
            .unwrap()
            .try_pair("$A:0 <|endoftext|>:0 $B:1 <|endoftext|>:1")
            .unwrap()
            .special_tokens(vec![("<|endoftext|>", 151643)])
            .build()
            .unwrap();
        match tokenizer.get_post_processor() {
            None => tokenizer.with_post_processor(Some(template)),
            Some(post_processor) => {
                let post_processor = Sequence::new(vec![
                    post_processor.clone(),
                    PostProcessorWrapper::Template(template),
                ]);
                tokenizer.with_post_processor(Some(post_processor))
            }
        };
    }

    // Position IDs offset. Used for Roberta and camembert.
    let position_offset = if &config.model_type == "xlm-roberta"
        || &config.model_type == "camembert"
        || &config.model_type == "roberta"
    {
        config.pad_token_id.unwrap_or(0) + 1
    } else {
        0
    };

    // Try to load ST Config
    let mut st_config: Option<STConfig> = None;
    for name in ST_CONFIG_NAMES {
        let config_path = model_root.join(name);
        if let Ok(config) = fs::read_to_string(config_path) {
            st_config =
                Some(serde_json::from_str(&config).context(format!("Failed to parse `{}`", name))?);
            break;
        }
    }

    let max_position_embeddings = config
        .max_position_embeddings
        .or(config.max_trained_positions);

    let max_input_length = resolve_max_input_length(
        max_input_length,
        st_config.and_then(|config| config.max_seq_length),
        max_position_embeddings,
        position_offset,
        max_batch_tokens,
        auto_truncate,
    )?;
    tracing::info!("Maximum number of tokens per request: {max_input_length}");

    // fall-back to num_cpus - 1 to leave some CPU for the backend, and at most 64 workers.
    let tokenization_workers =
        tokenization_workers.unwrap_or_else(|| (num_cpus::get() - 1).clamp(1, 64));

    // Try to load new ST Config
    let mut new_st_config: Option<NewSTConfig> = None;
    let config_path = model_root.join("config_sentence_transformers.json");
    if let Ok(config) = fs::read_to_string(config_path) {
        new_st_config = Some(
            serde_json::from_str(&config)
                .context("Failed to parse `config_sentence_transformers.json`")?,
        );
    }
    let prompts = new_st_config.and_then(|c| c.prompts);
    let default_prompt = if let Some(default_prompt_name) = default_prompt_name.as_ref() {
        match &prompts {
            None => {
                anyhow::bail!(format!("`default-prompt-name` is set to `{default_prompt_name}` but no prompts were found in the Sentence Transformers configuration"));
            }
            Some(prompts) if !prompts.contains_key(default_prompt_name) => {
                anyhow::bail!(format!("`default-prompt-name` is set to `{default_prompt_name}` but it was not found in the Sentence Transformers prompts. Available prompts: {:?}", prompts.keys()));
            }
            Some(prompts) => prompts.get(default_prompt_name).cloned(),
        }
    } else {
        default_prompt
    };

    // Tokenization logic
    let tokenization = Tokenization::new(
        tokenization_workers,
        tokenizer,
        max_input_length,
        position_offset,
        default_prompt,
        prompts,
    );

    // NOTE: `gemma3_text` won't support Float16 but only Float32, given that with `candle-cuda`
    // feature, the default `Dtype::Float16` this overrides that to prevent issues when running a
    // `gemma3_text` model without specifying a `--dtype`
    let dtype = if dtype.is_none() && config.model_type == "gemma3_text" {
        DType::Float32
    } else {
        dtype.unwrap_or_default()
    };

    // Create backend
    tracing::info!("Starting model backend");
    let backend = text_embeddings_backend::Backend::new(
        model_root,
        api_repo,
        dtype.clone(),
        backend_model_type,
        dense_path,
        uds_path.unwrap_or("/tmp/text-embeddings-inference-server".to_string()),
        otlp_endpoint.clone(),
        otlp_service_name.clone(),
        otlp_protocol,
        max_input_length,
    )
    .await
    .context("Could not create backend")?;
    backend
        .health()
        .await
        .context("Model backend is not healthy")?;

    tracing::info!("Warming up model");
    backend
        .warmup(
            max_input_length,
            max_batch_tokens,
            max_batch_requests,
            backend.padded_model,
        )
        .await
        .context("Model backend is not healthy")?;

    let max_batch_requests = backend
        .max_batch_size
        .inspect(|&s| {
            tracing::warn!("Backend does not support a batch size > {s}");
            tracing::warn!("forcing `max_batch_requests={s}`");
        })
        .or(max_batch_requests);

    // Queue logic
    let queue = Queue::new(
        backend.padded_model,
        max_batch_tokens,
        max_batch_requests,
        max_concurrent_requests,
    );

    // Create infer task
    let infer = Infer::new(
        tokenization,
        queue,
        max_concurrent_requests,
        backend,
        multi_label,
    );

    // Endpoint info
    let info = Info {
        model_id,
        model_sha: revision,
        model_dtype: dtype.to_string(),
        served_model_name,
        model_type,
        max_concurrent_requests,
        max_input_length,
        max_batch_tokens,
        tokenization_workers,
        max_batch_requests,
        max_client_batch_size,
        auto_truncate,
        version: env!("CARGO_PKG_VERSION"),
        sha: option_env!("VERGEN_GIT_SHA"),
        docker_label: option_env!("DOCKER_LABEL"),
    };

    // use AIP_HTTP_PORT if google feature is enabled
    let port = if cfg!(feature = "google") {
        std::env::var("AIP_HTTP_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .inspect(|&p| {
                tracing::info!("`AIP_HTTP_PORT` is set: overriding port {port} by port {p}");
            })
            .unwrap_or(port)
    } else {
        port
    };

    let addr = match hostname.unwrap_or("0.0.0.0".to_string()).parse() {
        Ok(ip) => SocketAddr::new(ip, port),
        Err(_) => {
            tracing::warn!("Invalid hostname, defaulting to 0.0.0.0");
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)), port)
        }
    };

    let prom_builder = prometheus::prometheus_builer(
        addr,
        prometheus_port.unwrap_or(9000),
        info.max_input_length,
    )?;

    #[cfg(all(feature = "grpc", feature = "http"))]
    compile_error!("Features `http` and `grpc` cannot be enabled at the same time.");

    #[cfg(all(feature = "grpc", feature = "google"))]
    compile_error!("Features `http` and `google` cannot be enabled at the same time.");

    #[cfg(not(any(feature = "http", feature = "grpc")))]
    compile_error!("Either feature `http` or `grpc` must be enabled.");

    #[cfg(feature = "http")]
    {
        http::server::run(
            infer,
            info,
            addr,
            prom_builder,
            prometheus_port,
            payload_limit,
            api_key,
            cors_allow_origin,
            root_path,
        )
        .await
    }

    #[cfg(feature = "grpc")]
    {
        // cors_allow_origin, payload_limit and root_path are not used for gRPC servers
        let _ = cors_allow_origin;
        let _ = payload_limit;
        let _ = root_path;
        grpc::server::run(infer, info, addr, prom_builder, api_key).await
    }
}

/// Resolve the maximum input length in tokens.
///
/// `max_input_length` takes precedence over the Sentence Transformers configuration and the
/// model configuration, so deployments can override metadata that understates the supported
/// sequence length. The override is a token count and is applied as given, without subtracting
/// `position_offset`. The result is bounded by `max_batch_tokens`, since a single request must
/// fit in one batch.
fn resolve_max_input_length(
    max_input_length: Option<usize>,
    st_max_seq_length: Option<usize>,
    max_position_embeddings: Option<usize>,
    position_offset: usize,
    max_batch_tokens: usize,
    auto_truncate: bool,
) -> Result<usize> {
    if max_batch_tokens == 0 {
        anyhow::bail!("`--max-batch-tokens` must be at least 1 token");
    }

    let (base_input_length, source) = match max_input_length {
        Some(0) => anyhow::bail!("`--max-input-length` must be at least 1 token"),
        Some(max_input_length) => (max_input_length, "the `--max-input-length` option"),
        None => match st_max_seq_length {
            Some(max_seq_length) => (max_seq_length, "the Sentence Transformers config"),
            None => {
                tracing::warn!("Could not find `max_seq_length` in a Sentence Transformers config");
                let capacity = max_position_embeddings.context(
                    "None of `max_position_embeddings` or `max_trained_positions` is defined in `config.json`, and neither `max_seq_length` nor `--max-input-length` was provided",
                )?;
                let length = capacity.checked_sub(position_offset).with_context(|| {
                    format!(
                        "The maximum length from the model configuration ({capacity}) must be greater than the position offset ({position_offset})"
                    )
                })?;
                (length, "the model configuration")
            }
        },
    };

    if base_input_length == 0 {
        anyhow::bail!(
            "The maximum input length from {source} is 0 tokens. It must be at least 1 token."
        );
    }
    if max_position_embeddings.is_none() {
        tracing::warn!(
            "The model configuration does not define `max_position_embeddings` or `max_trained_positions`. Backends that require one of these fields may fail to start."
        );
    }
    tracing::info!("Using maximum input length of {base_input_length} tokens from {source}");

    let effective_length = if base_input_length > max_batch_tokens {
        if !auto_truncate {
            anyhow::bail!(
                "The maximum input length is `{base_input_length}` which exceeds `--max-batch-tokens={max_batch_tokens}`. Either increase `--max-batch-tokens` to at least `{base_input_length}`, or set `--auto-truncate true` so that regardless the maximum input length, those are truncated to `{max_batch_tokens}` tokens."
            );
        }
        tracing::warn!(
            "The maximum input length is `{base_input_length}` which exceeds `--max-batch-tokens={max_batch_tokens}`. Input sequences will be truncated to `{max_batch_tokens}` tokens, as `--auto-truncate` is either not provided (defaults to true) or provided as true. To avoid truncation, increase `--max-batch-tokens` to at least `{base_input_length}` and set `--auto-truncate false`."
        );
        max_batch_tokens
    } else {
        base_input_length
    };

    if let Some(capacity) =
        max_position_embeddings.map(|capacity| capacity.saturating_sub(position_offset))
    {
        if effective_length > capacity {
            tracing::warn!(
                "The effective maximum input length ({effective_length} tokens) exceeds the maximum length derived from the model configuration ({capacity} tokens). Longer inputs may produce incorrect embeddings or fail."
            );
        }
    }

    Ok(effective_length)
}

fn get_backend_model_type(
    config: &ModelConfig,
    model_root: &Path,
    pooling: Option<text_embeddings_backend::Pool>,
) -> Result<text_embeddings_backend::ModelType> {
    for arch in &config.architectures {
        // Edge case affecting `Alibaba-NLP/gte-multilingual-base` and possibly other fine-tunes of
        // the same base model. More context at https://huggingface.co/Alibaba-NLP/gte-multilingual-base/discussions/7
        if (arch == "NewForTokenClassification" || arch == "GteForTokenClassification")
            && (config.id2label.is_none() | config.label2id.is_none())
        {
            tracing::warn!("Provided `--model-id` is likely an AlibabaNLP GTE model, but the `config.json` contains the architecture `{arch}` but it doesn't contain the `id2label` and `label2id` mapping, so `{arch}` architecture will be ignored.");
            continue;
        }

        if Some(text_embeddings_backend::Pool::Splade) == pooling && arch.ends_with("MaskedLM") {
            return Ok(text_embeddings_backend::ModelType::Embedding(
                text_embeddings_backend::Pool::Splade,
            ));
        } else if arch.ends_with("Classification") {
            if pooling.is_some() {
                tracing::warn!(
                    "`--pooling` arg is set but model is a classifier. Ignoring `--pooling` arg."
                );
            }
            return Ok(text_embeddings_backend::ModelType::Classifier);
        }
    }

    if Some(text_embeddings_backend::Pool::Splade) == pooling {
        return Err(anyhow!(
            "Splade pooling is not supported: model is not a ForMaskedLM model"
        ));
    }

    // Set pooling
    let pool = match pooling {
        Some(pool) => pool,
        None => {
            // Load pooling config
            let config_path = model_root.join("1_Pooling/config.json");

            match fs::read_to_string(config_path) {
                Ok(config) => {
                    let config: PoolConfig = serde_json::from_str(&config)
                        .context("Failed to parse `1_Pooling/config.json`")?;
                    Pool::try_from(config)?
                }
                Err(err) => {
                    if !config.model_type.to_lowercase().contains("bert") {
                        return Err(err).context("The `--pooling` arg is not set and we could not find a pooling configuration (`1_Pooling/config.json`) for this model.");
                    }
                    tracing::warn!("The `--pooling` arg is not set and we could not find a pooling configuration (`1_Pooling/config.json`) for this model but the model is a BERT variant. Defaulting to `CLS` pooling.");
                    text_embeddings_backend::Pool::Cls
                }
            }
        }
    };

    Ok(text_embeddings_backend::ModelType::Embedding(pool))
}

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    // NOTE: `max_trained_positions` is specific for NomicBERT when it required custom code, but
    // since Transformers v5 it's no longer required, and it now defines `max_position_embeddings`
    // in the `config.json` instead. Not included as an `alias` since both can be present at the
    // same time, see https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/blob/e9b6763023c676ca8431644204f50c2b100d9aab/config.json#L33-L34
    pub max_trained_positions: Option<usize>,
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub pad_token_id: Option<usize>,
    pub id2label: Option<HashMap<String, String>>,
    pub label2id: Option<HashMap<String, usize>>,
    pub problem_type: Option<String>,
    pub auto_map: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PoolConfig {
    #[serde(default)]
    pooling_mode_cls_token: bool,
    #[serde(default)]
    pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pooling_mode_lasttoken: bool,
    #[serde(default)]
    pooling_mode: Option<String>,
}

impl TryFrom<PoolConfig> for Pool {
    type Error = anyhow::Error;

    fn try_from(config: PoolConfig) -> std::result::Result<Self, Self::Error> {
        if config.pooling_mode_cls_token {
            return Ok(Pool::Cls);
        }
        if config.pooling_mode_mean_tokens {
            return Ok(Pool::Mean);
        }
        if config.pooling_mode_lasttoken {
            return Ok(Pool::LastToken);
        }
        match config.pooling_mode.as_deref() {
            Some("cls") => return Ok(Pool::Cls),
            Some("mean") => return Ok(Pool::Mean),
            Some("lasttoken") => return Ok(Pool::LastToken),
            _ => {}
        }
        Err(anyhow!("Pooling config {config:?} is not supported"))
    }
}

#[derive(Debug, Deserialize)]
pub struct STConfig {
    pub max_seq_length: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct NewSTConfig {
    pub prompts: Option<HashMap<String, String>>,
}

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
pub struct EmbeddingModel {
    #[cfg_attr(feature = "http", schema(example = "cls"))]
    pub pooling: String,
}

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
pub struct ClassifierModel {
    #[cfg_attr(feature = "http", schema(example = json!({"0": "LABEL"})))]
    pub id2label: HashMap<String, String>,
    #[cfg_attr(feature = "http", schema(example = json!({"LABEL": 0})))]
    pub label2id: HashMap<String, usize>,
}

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum ModelType {
    Classifier(ClassifierModel),
    Embedding(EmbeddingModel),
    Reranker(ClassifierModel),
}

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
pub struct Info {
    /// Model info
    #[cfg_attr(feature = "http", schema(example = "thenlper/gte-base"))]
    pub model_id: String,
    #[cfg_attr(
        feature = "http",
        schema(nullable = true, example = "fca14538aa9956a46526bd1d0d11d69e19b5a101")
    )]
    pub model_sha: Option<String>,
    #[cfg_attr(feature = "http", schema(example = "float16"))]
    pub model_dtype: String,
    #[cfg_attr(feature = "http", schema(example = "thenlper/gte-base"))]
    pub served_model_name: String,
    pub model_type: ModelType,
    /// Router Parameters
    #[cfg_attr(feature = "http", schema(example = "128"))]
    pub max_concurrent_requests: usize,
    #[cfg_attr(feature = "http", schema(example = "512"))]
    pub max_input_length: usize,
    #[cfg_attr(feature = "http", schema(example = "2048"))]
    pub max_batch_tokens: usize,
    #[cfg_attr(
        feature = "http",
        schema(nullable = true, example = "null", default = "null")
    )]
    pub max_batch_requests: Option<usize>,
    #[cfg_attr(feature = "http", schema(example = "32"))]
    pub max_client_batch_size: usize,
    pub auto_truncate: bool,
    #[cfg_attr(feature = "http", schema(example = "4"))]
    pub tokenization_workers: usize,
    /// Router Info
    #[cfg_attr(feature = "http", schema(example = "0.5.0"))]
    pub version: &'static str,
    #[cfg_attr(feature = "http", schema(nullable = true, example = "null"))]
    pub sha: Option<&'static str>,
    #[cfg_attr(feature = "http", schema(nullable = true, example = "null"))]
    pub docker_label: Option<&'static str>,
}

#[derive(Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
pub enum ErrorType {
    Unhealthy,
    Backend,
    Overloaded,
    Validation,
    Tokenizer,
    Empty,
}

#[derive(Serialize)]
#[cfg_attr(feature = "http", derive(utoipa::ToSchema))]
pub struct ErrorResponse {
    pub error: String,
    pub error_type: ErrorType,
}

impl From<TextEmbeddingsError> for ErrorResponse {
    fn from(err: TextEmbeddingsError) -> Self {
        let error_type = match err {
            TextEmbeddingsError::Tokenizer(_) => ErrorType::Tokenizer,
            TextEmbeddingsError::Validation(_) => ErrorType::Validation,
            TextEmbeddingsError::Empty(_) => ErrorType::Empty,
            TextEmbeddingsError::Overloaded(_) => ErrorType::Overloaded,
            TextEmbeddingsError::Backend(_) => ErrorType::Backend,
        };
        Self {
            error: err.to_string(),
            error_type,
        }
    }
}

struct ResponseMetadata {
    compute_chars: usize,
    compute_tokens: usize,
    start_time: Instant,
    tokenization_time: Duration,
    queue_time: Duration,
    inference_time: Duration,
}

impl ResponseMetadata {
    fn new(
        compute_chars: usize,
        compute_tokens: usize,
        start_time: Instant,
        tokenization_time: Duration,
        queue_time: Duration,
        inference_time: Duration,
    ) -> Self {
        Self {
            compute_chars,
            compute_tokens,
            start_time,
            tokenization_time,
            queue_time,
            inference_time,
        }
    }

    fn record_span(&self, span: &Span) {
        // Tracing metadata
        span.record("compute_chars", self.compute_chars);
        span.record("compute_tokens", self.compute_tokens);
        span.record("total_time", format!("{:?}", self.start_time.elapsed()));
        span.record("tokenization_time", format!("{:?}", self.tokenization_time));
        span.record("queue_time", format!("{:?}", self.queue_time));
        span.record("inference_time", format!("{:?}", self.inference_time));
    }

    fn record_metrics(&self) {
        // Metrics
        let histogram = metrics::histogram!("te_request_duration");
        histogram.record(self.start_time.elapsed().as_secs_f64());
        let histogram = metrics::histogram!("te_request_tokenization_duration");
        histogram.record(self.tokenization_time.as_secs_f64());
        let histogram = metrics::histogram!("te_request_queue_duration");
        histogram.record(self.queue_time.as_secs_f64());
        let histogram = metrics::histogram!("te_request_inference_duration");
        histogram.record(self.inference_time.as_secs_f64());
    }
}

impl From<ResponseMetadata> for HeaderMap {
    fn from(value: ResponseMetadata) -> Self {
        // Headers
        let mut headers = HeaderMap::new();
        headers.insert("x-compute-type", "gpu+optimized".parse().unwrap());
        headers.insert(
            "x-compute-time",
            value
                .start_time
                .elapsed()
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-compute-characters",
            value.compute_chars.to_string().parse().unwrap(),
        );
        headers.insert(
            "x-compute-tokens",
            value.compute_tokens.to_string().parse().unwrap(),
        );
        headers.insert(
            "x-total-time",
            value
                .start_time
                .elapsed()
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-tokenization-time",
            value
                .tokenization_time
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-queue-time",
            value.queue_time.as_millis().to_string().parse().unwrap(),
        );
        headers.insert(
            "x-inference-time",
            value
                .inference_time
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers
    }
}

#[cfg(test)]
mod metadata_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_pooling_modes_are_preserved() {
        for (field, expected) in [
            ("pooling_mode_cls_token", Pool::Cls),
            ("pooling_mode_mean_tokens", Pool::Mean),
            ("pooling_mode_lasttoken", Pool::LastToken),
        ] {
            let mut value =
                json!({"pooling_mode_cls_token": false, "pooling_mode_mean_tokens": false});
            value[field] = json!(true);
            let config: PoolConfig = serde_json::from_value(value).unwrap();
            assert_eq!(Pool::try_from(config).unwrap(), expected);
        }
    }

    #[test]
    fn current_pooling_modes_are_supported() {
        for (mode, expected) in [
            ("cls", Pool::Cls),
            ("mean", Pool::Mean),
            ("lasttoken", Pool::LastToken),
        ] {
            let config: PoolConfig = serde_json::from_value(json!({"pooling_mode": mode})).unwrap();
            assert_eq!(Pool::try_from(config).unwrap(), expected);
        }
    }

    #[test]
    fn unsupported_or_missing_pooling_modes_are_rejected() {
        for value in [
            json!({}),
            json!({"pooling_mode": "max"}),
            json!({"pooling_mode": "unknown"}),
        ] {
            let config: PoolConfig = serde_json::from_value(value).unwrap();
            assert!(Pool::try_from(config).is_err());
        }
    }

    #[test]
    fn legacy_pooling_flags_keep_their_precedence() {
        let config: PoolConfig = serde_json::from_value(json!({
            "pooling_mode_cls_token": true, "pooling_mode_mean_tokens": true, "pooling_mode": "lasttoken"
        })).unwrap();
        assert_eq!(Pool::try_from(config).unwrap(), Pool::Cls);
    }

    #[test]
    fn sentence_transformers_length_can_be_omitted() {
        let legacy: STConfig = serde_json::from_value(json!({"max_seq_length": 256})).unwrap();
        assert_eq!(legacy.max_seq_length, Some(256));
        for value in [json!({}), json!({"max_seq_length": null})] {
            let config: STConfig = serde_json::from_value(value).unwrap();
            assert_eq!(config.max_seq_length, None);
        }
    }
}

#[cfg(test)]
mod max_input_length_tests {
    use super::*;

    #[test]
    fn max_input_length_override_wins_over_the_sentence_transformers_config() {
        let length =
            resolve_max_input_length(Some(1024), Some(512), Some(131072), 0, 16384, true).unwrap();
        assert_eq!(length, 1024);
    }

    #[test]
    fn max_input_length_falls_back_to_the_sentence_transformers_config() {
        let length =
            resolve_max_input_length(None, Some(512), Some(131072), 0, 16384, true).unwrap();
        assert_eq!(length, 512);
    }

    #[test]
    fn max_input_length_falls_back_to_the_model_config() {
        let length = resolve_max_input_length(None, None, Some(512), 1, 16384, true).unwrap();
        assert_eq!(length, 511);
    }

    #[test]
    fn max_input_length_is_capped_by_max_batch_tokens_when_truncating() {
        let length =
            resolve_max_input_length(Some(8192), None, Some(131072), 0, 4096, true).unwrap();
        assert_eq!(length, 4096);
    }

    #[test]
    fn max_input_length_above_max_batch_tokens_is_rejected_without_truncation() {
        let err =
            resolve_max_input_length(Some(8192), None, Some(131072), 0, 4096, false).unwrap_err();
        assert!(err.to_string().contains("--max-batch-tokens"));
    }

    #[test]
    fn max_input_length_zero_is_rejected() {
        let err =
            resolve_max_input_length(Some(0), None, Some(131072), 0, 16384, true).unwrap_err();
        assert!(err.to_string().contains("--max-input-length"));
    }

    #[test]
    fn max_input_length_equal_to_max_batch_tokens_is_not_clamped() {
        let length =
            resolve_max_input_length(Some(4096), None, Some(131072), 0, 4096, false).unwrap();
        assert_eq!(length, 4096);
    }

    #[test]
    fn sentence_transformers_length_above_capacity_warns_and_is_kept() {
        #[derive(Clone, Default)]
        struct Buffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

        impl std::io::Write for Buffer {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Buffer {
            type Writer = Buffer;

            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }

        let buffer = Buffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .without_time()
            .finish();
        let length = tracing::subscriber::with_default(subscriber, || {
            resolve_max_input_length(None, Some(1024), Some(512), 0, 16384, true).unwrap()
        });
        assert_eq!(length, 1024);

        let output = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("effective maximum input length (1024 tokens)"));
        assert!(output.contains("model configuration (512 tokens)"));
    }

    #[test]
    fn max_input_length_is_applied_as_given_with_a_position_offset() {
        let length = resolve_max_input_length(Some(512), None, Some(514), 2, 16384, true).unwrap();
        assert_eq!(length, 512);
    }

    #[test]
    fn zero_max_seq_length_from_the_sentence_transformers_config_is_rejected() {
        let err =
            resolve_max_input_length(None, Some(0), Some(131072), 0, 16384, true).unwrap_err();
        assert!(err.to_string().contains("0 tokens"));
    }

    #[test]
    fn fallback_rejects_capacity_at_or_below_the_position_offset() {
        let err = resolve_max_input_length(None, None, Some(1), 2, 16384, true).unwrap_err();
        assert!(err.to_string().contains("position offset"));

        let err = resolve_max_input_length(None, None, Some(2), 2, 16384, true).unwrap_err();
        assert!(err.to_string().contains("0 tokens"));
    }

    #[test]
    fn max_input_length_override_works_without_max_position_embeddings() {
        let length = resolve_max_input_length(Some(512), None, None, 0, 16384, true).unwrap();
        assert_eq!(length, 512);
    }

    #[test]
    fn missing_max_input_length_sources_are_rejected() {
        let err = resolve_max_input_length(None, None, None, 0, 16384, true).unwrap_err();
        assert!(err.to_string().contains("max_position_embeddings"));
    }

    #[test]
    fn zero_max_batch_tokens_is_rejected() {
        let err = resolve_max_input_length(None, Some(512), Some(512), 0, 0, true).unwrap_err();
        assert!(err.to_string().contains("--max-batch-tokens"));
    }
}
