use anyhow::Result;
use clap::Parser;
use opentelemetry::global;
use veil::Redact;

use text_embeddings_backend::{DType, OtlpProtocol};

#[cfg(not(target_os = "linux"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// App Configuration
#[derive(Parser, Redact)]
#[clap(author, version, about, long_about = None)]
struct Args {
    /// The Hugging Face model ID, can be any model listed on <https://huggingface.co/models> with
    /// the `text-embeddings-inference` tag (meaning it's compatible with Text Embeddings
    /// Inference).
    ///
    /// Alternatively, the specified ID can also be a path to a local directory containing the
    /// necessary model files saved by the `save_pretrained(...)` methods of either Transformers or
    /// Sentence Transformers.
    #[clap(long, env)]
    #[redact(partial)]
    model_id: String,

    /// The actual revision of the model if you're referring to a model
    /// on the hub. You can use a specific commit id or a branch like `refs/pr/2`.
    #[clap(long, env)]
    revision: Option<String>,

    /// Optionally control the number of tokenizer workers used for payload tokenization, validation
    /// and truncation.
    /// Default to the number of CPU cores on the machine.
    #[clap(long, env)]
    tokenization_workers: Option<usize>,

    /// The dtype to be forced upon the model.
    #[clap(long, env, value_enum)]
    dtype: Option<DType>,

    /// The name of the model that is being served. If not specified, defaults to `--model-id`. It
    /// is only used for the OpenAI-compatible endpoints via HTTP.
    #[clap(long, env)]
    served_model_name: Option<String>,

    /// Optionally control the pooling method for embedding models.
    ///
    /// If `pooling` is not set, the pooling configuration will be parsed from the
    /// model `1_Pooling/config.json` configuration.
    ///
    /// If `pooling` is set, it will override the model pooling configuration
    #[clap(long, env, value_enum)]
    pooling: Option<text_embeddings_backend::Pool>,

    /// The maximum amount of concurrent requests for this particular deployment.
    /// Having a low limit will refuse clients requests instead of having them
    /// wait for too long and is usually good to handle backpressure correctly.
    #[clap(default_value = "512", long, env)]
    max_concurrent_requests: usize,

    /// **IMPORTANT** This is one critical control to allow maximum usage
    /// of the available hardware.
    ///
    /// This represents the total amount of potential tokens within a batch.
    ///
    /// For `max_batch_tokens=1000`, you could fit `10` queries of `total_tokens=100`
    /// or a single query of `1000` tokens.
    ///
    /// Overall this number should be the largest possible until the model is compute bound.
    /// Since the actual memory overhead depends on the model implementation,
    /// text-embeddings-inference cannot infer this number automatically.
    #[clap(default_value = "16384", long, env)]
    max_batch_tokens: usize,

    /// Optionally control the maximum number of individual requests in a batch
    #[clap(long, env)]
    max_batch_requests: Option<usize>,

    /// Control the maximum number of inputs that a client can send in a single request
    #[clap(default_value = "32", long, env)]
    max_client_batch_size: usize,

    /// Control automatic truncation of inputs that exceed the model's maximum supported size.
    /// Defaults to `true` (truncation enabled). Set to `false` to disable truncation; when
    /// disabled and the model's maximum input length exceeds `--max-batch-tokens`, the server
    /// will refuse to start with an error instead of silently truncating sequences.
    ///
    /// Unused for gRPC servers
    #[clap(long, env, default_value = "true", num_args = 0..=1, default_missing_value = "true")]
    auto_truncate: bool,

    /// The name of the prompt that should be used by default for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``default_prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    ///
    /// The argument '--default-prompt-name <DEFAULT_PROMPT_NAME>' cannot be used with
    /// '--default-prompt <DEFAULT_PROMPT>`
    #[clap(long, env, conflicts_with = "default_prompt")]
    default_prompt_name: Option<String>,

    /// The prompt that should be used by default for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// For example if ``default_prompt`` is "query: " then the sentence "What is the capital of
    /// France?" will be encoded as "query: What is the capital of France?" because the prompt
    /// text will be prepended before any text to encode.
    ///
    /// The argument '--default-prompt <DEFAULT_PROMPT>' cannot be used with
    /// '--default-prompt-name <DEFAULT_PROMPT_NAME>`
    #[clap(long, env, conflicts_with = "default_prompt_name")]
    default_prompt: Option<String>,

    /// Optionally, define the path to the Dense module required for some embedding models.
    ///
    /// Some embedding models require an extra `Dense` module which contains a single Linear layer
    /// and an activation function. By default, those `Dense` modules are stored under the `2_Dense`
    /// directory, but there might be cases where different `Dense` modules are provided, to
    /// convert the pooled embeddings into different dimensions, available as `2_Dense_<dims>` e.g.
    /// https://huggingface.co/NovaSearch/stella_en_400M_v5.
    ///
    /// Note that this argument is optional, only required to be set if there is no `modules.json`
    /// file or when you want to override a single Dense module path, only when running with the
    /// `candle` backend.
    #[clap(long, env)]
    dense_path: Option<String>,

    /// [DEPRECATED IN FAVOR OF `--hf-token`] Your Hugging Face Hub token
    #[clap(long, env, hide = true)]
    #[redact(partial)]
    hf_api_token: Option<String>,

    /// Your Hugging Face Hub token. If neither `--hf-token` nor `HF_TOKEN` are set, the token
    /// will be read from the `$HF_HOME/token` path, if it exists. This ensures access to private
    /// or gated models, and allows for a more permissive rate limiting.
    #[clap(long, env, conflicts_with = "hf_api_token")]
    #[redact(partial)]
    hf_token: Option<String>,

    /// The IP address to listen on
    #[clap(default_value = "0.0.0.0", long, env)]
    hostname: String,

    /// The port to listen on.
    #[clap(default_value = "3000", long, short, env)]
    port: u16,

    /// Root path to mount all HTTP routes under.
    ///
    /// For example, `--root-path jinaai/jina-embeddings-v2-base-en` serves the
    /// OpenAI-compatible embeddings route at `/jinaai/jina-embeddings-v2-base-en/v1/embeddings`.
    ///
    /// Unused for gRPC servers.
    #[clap(long, env)]
    root_path: Option<String>,

    /// The name of the unix socket some text-embeddings-inference backends will use as they
    /// communicate internally with gRPC.
    #[clap(default_value = "/tmp/text-embeddings-inference-server", long, env)]
    uds_path: String,

    /// The location of the huggingface hub cache.
    /// Used to override the location if you want to provide a mounted disk for instance
    #[clap(long, env)]
    huggingface_hub_cache: Option<String>,

    /// Payload size limit in bytes
    ///
    /// Default is 2MB
    #[clap(default_value = "2000000", long, env)]
    payload_limit: usize,

    /// Set an api key for request authorization.
    ///
    /// By default the server responds to every request. With an api key set, the requests must have the Authorization header set with the api key as Bearer token.
    #[clap(long, env)]
    #[redact]
    api_key: Option<String>,

    /// Outputs the logs in JSON format (useful for telemetry).
    /// With an OTLP endpoint set, each log line also includes the trace_id and span_id of its span
    #[clap(long, env)]
    json_output: bool,

    /// Whether or not to include the log trace through spans
    #[clap(long, env)]
    disable_spans: bool,

    /// The endpoint for OpenTelemetry traces. Use `http://localhost:4317` for gRPC or
    /// `http://localhost:4318` for HTTP. With `http-proto`, `/v1/traces` is appended to the
    /// endpoint path unless already present
    #[clap(long, env)]
    otlp_endpoint: Option<String>,

    /// The service name for opentelemetry.
    /// e.g. `text-embeddings-inference.server`
    #[clap(default_value = "text-embeddings-inference.server", long, env)]
    otlp_service_name: String,

    /// The protocol used to export OTLP traces: gRPC or HTTP with protobuf encoding
    #[clap(default_value = "grpc", long, env, value_enum)]
    otlp_protocol: OtlpProtocol,

    /// The HTTP port for Prometheus metrics.
    ///
    /// HTTP servers share the API port by default. Set a different port to serve metrics
    /// separately and remove `/metrics` from the API port. gRPC servers default to 9000.
    #[clap(long, env)]
    prometheus_port: Option<u16>,

    /// Unused for gRPC servers
    #[clap(long, env)]
    cors_allow_origin: Option<Vec<String>>,
}

/// Unsets `PROMETHEUS_PORT` when it holds a URL instead of a port, and returns that URL.
///
/// Kubernetes sets it to e.g. `tcp://10.96.0.5:9090` in every pod that starts in a namespace with a
/// Service named `prometheus`:
/// <https://kubernetes.io/docs/concepts/services-networking/service/#environment-variables>
fn unset_kubernetes_prometheus_port() -> Option<String> {
    let url = std::env::var("PROMETHEUS_PORT")
        .ok()
        .filter(|value| value.contains("://"))?;
    std::env::remove_var("PROMETHEUS_PORT");
    Some(url)
}

#[tokio::main]
async fn main() -> Result<()> {
    let kubernetes_prometheus_port = unset_kubernetes_prometheus_port();

    // Pattern match configuration
    let args: Args = Args::parse();

    // Initialize logging and telemetry
    let global_tracer = text_embeddings_router::init_logging(
        args.otlp_endpoint.as_ref(),
        args.otlp_service_name.clone(),
        args.otlp_protocol,
        args.json_output,
        args.disable_spans,
    );

    tracing::info!("{args:?}");

    if let Some(url) = kubernetes_prometheus_port {
        tracing::warn!("Ignoring `PROMETHEUS_PORT={url}`, which Kubernetes sets for a Service named `prometheus`. Use `--prometheus-port` to set the metrics port.");
    }

    // Hack to trim pages regularly
    // see: https://www.algolia.com/blog/engineering/when-allocators-are-hoarding-your-precious-memory/
    // and: https://github.com/huggingface/text-embeddings-inference/issues/156
    #[cfg(target_os = "linux")]
    tokio::spawn(async move {
        use tokio::time::Duration;
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            unsafe {
                libc::malloc_trim(0);
            }
        }
    });

    // Since `--hf-api-token` is deprecated in favor of `--hf-token`, we need to still make sure
    // that if the user provides the token with `--hf-api-token` the token is still parsed properly
    if args.hf_api_token.is_some() {
        tracing::warn!("The `--hf-api-token` argument (and the `HF_API_TOKEN` env var) is deprecated and will be removed in a future version. Please use `--hf-token` (or the `HF_TOKEN` env var) instead.");
    }
    let token = args.hf_token.or(args.hf_api_token);

    let served_model_name = args
        .served_model_name
        .unwrap_or_else(|| args.model_id.clone());

    text_embeddings_router::run(
        args.model_id,
        args.revision,
        args.tokenization_workers,
        args.dtype,
        served_model_name,
        args.pooling,
        args.max_concurrent_requests,
        args.max_batch_tokens,
        args.max_batch_requests,
        args.max_client_batch_size,
        args.auto_truncate,
        args.default_prompt,
        args.default_prompt_name,
        args.dense_path,
        token,
        Some(args.hostname),
        args.port,
        args.root_path,
        Some(args.uds_path),
        args.huggingface_hub_cache,
        args.payload_limit,
        args.api_key,
        args.otlp_endpoint,
        args.otlp_service_name,
        args.otlp_protocol,
        args.prometheus_port,
        args.cors_allow_origin,
    )
    .await?;

    if global_tracer {
        // Shutdown tracer
        global::shutdown_tracer_provider();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn prometheus_port_ignores_the_kubernetes_service_url() {
        let parse = |value: &str| {
            std::env::set_var("PROMETHEUS_PORT", value);
            let url = unset_kubernetes_prometheus_port();
            let args = Args::try_parse_from(["text-embeddings-router", "--model-id", "my-model"]);
            std::env::remove_var("PROMETHEUS_PORT");
            (url, args.map(|args| args.prometheus_port).ok())
        };

        let url = "tcp://10.96.0.5:9090";
        assert_eq!(parse(url), (Some(url.to_string()), Some(None)));
        assert_eq!(parse("9000"), (None, Some(Some(9000))));
        assert_eq!(parse("not-a-port"), (None, None));
    }

    #[test]
    #[serial]
    fn debug_output_redacts_api_key() {
        let args = Args::parse_from([
            "text-embeddings-router",
            "--model-id",
            "my-model",
            "--api-key",
            "super-secret-api-key",
        ]);
        let rendered = format!("{args:?}");
        assert!(!rendered.contains("super-secret-api-key"), "{rendered}");
    }
}
