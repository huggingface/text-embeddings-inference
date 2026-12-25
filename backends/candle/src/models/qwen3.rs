use crate::layers::{
    apply_rotary, get_cos_sin, get_cublas_lt_wrapper, get_inv_freqs, HiddenAct, Linear, RMSNorm,
    RopeParameters,
};
use crate::models::Model;

use candle::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{Embedding, Module, VarBuilder};
use serde::Deserialize;

use text_embeddings_backend_core::{Batch, ModelType, Pool};

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen3Config {
    pub attention_bias: bool,
    pub vocab_size: usize,
    pub head_dim: Option<usize>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub hidden_act: HiddenAct,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<RopeParameters>,
    pub sliding_window: Option<usize>,
    pub use_sliding_window: bool,
    pub eos_token_id: usize,
    // TODO(alvarobartt): Migrate to `is_causal` instead
    // https://github.com/huggingface/transformers/pull/43705
    #[serde(default)]
    pub use_bidirectional_attention: Option<bool>,
    #[serde(default)]
    pub num_labels: Option<usize>,
}

struct Qwen3Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    attention_head_size: usize,

    softmax_scale: f64,

    span: tracing::Span,
}

impl Qwen3Attention {
    pub fn load(vb: VarBuilder, config: &Qwen3Config) -> Result<Self> {
        if config.use_sliding_window {
            candle::bail!("Sliding window is not supported for Qwen3");
        }

        let num_attention_heads = config.num_attention_heads;
        let attention_head_size = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);
        let num_key_value_heads = config.num_key_value_heads;
        let hidden_size = config.hidden_size;

        let query_weight = vb.pp("q_proj").get(
            (num_attention_heads * attention_head_size, hidden_size),
            "weight",
        )?;
        let query_bias = if config.attention_bias {
            Some(
                vb.pp("q_proj")
                    .get(num_attention_heads * attention_head_size, "bias")?,
            )
        } else {
            None
        };
        let q_proj = Linear::new(query_weight, query_bias, None);

        let key_weight = vb.pp("k_proj").get(
            (num_key_value_heads * attention_head_size, hidden_size),
            "weight",
        )?;
        let key_bias = if config.attention_bias {
            Some(
                vb.pp("k_proj")
                    .get(num_key_value_heads * attention_head_size, "bias")?,
            )
        } else {
            None
        };
        let k_proj = Linear::new(key_weight, key_bias, None);

        let value_weight = vb.pp("v_proj").get(
            (num_key_value_heads * attention_head_size, hidden_size),
            "weight",
        )?;
        let value_bias = if config.attention_bias {
            Some(
                vb.pp("v_proj")
                    .get(num_key_value_heads * attention_head_size, "bias")?,
            )
        } else {
            None
        };
        let v_proj = Linear::new(value_weight, value_bias, None);

        let o_proj_weight = vb.pp("o_proj").get(
            (hidden_size, num_attention_heads * attention_head_size),
            "weight",
        )?;
        let o_proj = Linear::new(o_proj_weight, None, None);

        let q_norm = RMSNorm::load(vb.pp("q_norm"), attention_head_size, config.rms_norm_eps)?;
        let k_norm = RMSNorm::load(vb.pp("k_norm"), attention_head_size, config.rms_norm_eps)?;

        let softmax_scale = 1.0 / (attention_head_size as f64).sqrt();

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_attention_heads,
            num_key_value_heads,
            attention_head_size,
            softmax_scale,
            span: tracing::span!(tracing::Level::TRACE, "attention"),
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Qwen3AttentionBias,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let device = hidden_states.device();

        let q = self.q_proj.forward(hidden_states)?;
        let k = self.k_proj.forward(hidden_states)?;
        let v = self.v_proj.forward(hidden_states)?;

        let input_dims = hidden_states.dims();
        let input_shape = &input_dims[..input_dims.len() - 1];

        // Reshape to [batch, seq_len, heads, head_dim]
        let q = q.reshape(
            [
                input_shape,
                &[self.num_attention_heads, self.attention_head_size],
            ]
            .concat(),
        )?;
        let k = k.reshape(
            [
                input_shape,
                &[self.num_key_value_heads, self.attention_head_size],
            ]
            .concat(),
        )?;
        let v = v.reshape(
            [
                input_shape,
                &[self.num_key_value_heads, self.attention_head_size],
            ]
            .concat(),
        )?;

        let (q, _) = self.q_norm.forward(&q, None)?;
        let (k, _) = self.k_norm.forward(&k, None)?;

        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;

        let q = apply_rotary(&q, cos, sin, self.attention_head_size)?;
        let k = apply_rotary(&k, cos, sin, self.attention_head_size)?;

        // For simplicity, expand k and v to match number of q heads if needed (GQA)
        let k = if self.num_key_value_heads != self.num_attention_heads {
            let repeat_factor = self.num_attention_heads / self.num_key_value_heads;
            let (b, h, s, d) = k.shape().dims4()?;
            let k = k.unsqueeze(2)?.expand((b, h, repeat_factor, s, d))?;
            k.reshape((b, h * repeat_factor, s, d))?
        } else {
            k
        };

        let v = if self.num_key_value_heads != self.num_attention_heads {
            let repeat_factor = self.num_attention_heads / self.num_key_value_heads;
            let (b, h, s, d) = v.shape().dims4()?;
            let v = v.unsqueeze(2)?.expand((b, h, repeat_factor, s, d))?;
            v.reshape((b, h * repeat_factor, s, d))?
        } else {
            v
        };

        let (batch_size, _, seq_len, _) = k.shape().dims4()?;
        let cublaslt = match device {
            Device::Cuda(_) => get_cublas_lt_wrapper(),
            _ => None,
        };

        // NOTE: The attention scores are `(batch_size, num_heads, seq_len, seq_len)`, which for
        // long sequences is far larger than the weights (4 GiB per tensor in half precision for
        // 8192 tokens and 32 heads), so the queries are processed in chunks of rows and only
        // `(batch_size, num_heads, rows, keys)` is alive at any time. With a causal mask the rows
        // of a chunk can't attend to the keys after the chunk, so those keys are left out too.
        let mut chunks = Vec::with_capacity(attention_bias.chunks.len());
        for chunk in &attention_bias.chunks {
            let rows = chunk.end - chunk.start;
            let q = q.narrow(2, chunk.start, rows)?;
            let k = k.narrow(2, 0, chunk.keys)?;
            let v = v.narrow(2, 0, chunk.keys)?;

            // `(batch_size, num_heads, rows, keys)` or `None` when nothing is masked
            let bias = chunk
                .bias
                .as_ref()
                .map(|bias| {
                    bias.broadcast_as((batch_size, self.num_attention_heads, rows, chunk.keys))?
                        .contiguous()
                })
                .transpose()?;

            #[allow(unused_variables)]
            let context_layer = if let Some(cublaslt) = cublaslt {
                #[cfg(feature = "cuda")]
                {
                    let q = q.contiguous()?.flatten(0, 1)?;
                    let k = k.contiguous()?.flatten(0, 1)?;
                    let v = v.contiguous()?.flatten(0, 1)?;
                    let bias = bias.map(|bias| bias.flatten(0, 1)).transpose()?;

                    let beta = match bias.is_some() {
                        true => Some(1.0),
                        false => None,
                    };

                    let attention_scores = cublaslt.batch_matmul(
                        &k,
                        &q,
                        bias.as_ref(),
                        Some(self.softmax_scale as f32),
                        beta,
                        None,
                        None,
                    )?;
                    drop(bias);

                    let attention_probs = candle_nn::ops::softmax_last_dim(&attention_scores)?;
                    drop(attention_scores);

                    let context_layer = cublaslt.batch_matmul(
                        &v.t()?.contiguous()?,
                        &attention_probs,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )?;

                    context_layer.reshape((
                        batch_size,
                        self.num_attention_heads,
                        rows,
                        self.attention_head_size,
                    ))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    candle::bail!("`cuda` feature is not enabled")
                }
            } else {
                let attn_weights = q.contiguous()?.matmul(&k.t()?.contiguous()?)?;
                let mut attn_weights = (attn_weights * self.softmax_scale)?;

                if let Some(bias) = bias {
                    attn_weights = attn_weights.add(&bias)?;
                }

                let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
                attn_weights.matmul(&v.contiguous()?)
            }?;

            chunks.push(context_layer);
        }

        let context_layer = match chunks.len() {
            1 => chunks.remove(0),
            _ => Tensor::cat(&chunks, 2)?,
        };
        debug_assert!(context_layer.dim(2)? <= seq_len);

        let context_layer = context_layer.transpose(1, 2)?.flatten_from(D::Minus2)?;

        self.o_proj.forward(&context_layer)
    }
}

/// Upper bound in bytes for one chunk of attention scores, i.e. for a tensor of shape
/// `(batch_size, num_heads, rows, keys)`; can be set with `ATTENTION_CHUNK_SIZE_MB`.
///
/// Up to three tensors of this size are alive while a chunk is computed (the bias, the scores
/// and the probabilities).
fn attention_chunk_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("ATTENTION_CHUNK_SIZE_MB")
            .ok()
            .and_then(|mb| mb.parse::<usize>().ok())
            .filter(|mb| *mb > 0)
            .unwrap_or(512)
            * 1024
            * 1024
    })
}

/// The rows `start..end` of the queries, that attend to the keys `0..keys`
struct Qwen3AttentionBiasChunk {
    start: usize,
    end: usize,
    keys: usize,
    /// `(batch_size | 1, 1, end - start, keys)`, or `None` when nothing is masked
    bias: Option<Tensor>,
}

/// The attention bias, i.e. the padding mask plus the causal mask (unless bidirectional), split
/// in chunks of query rows so that it's never held as `(batch_size, num_heads, seq_len, seq_len)`
pub(crate) struct Qwen3AttentionBias {
    chunks: Vec<Qwen3AttentionBiasChunk>,
}

impl Qwen3AttentionBias {
    /// * `padding_bias` - `(batch_size, 1, 1, seq_len)` with `-inf` on the (left) padding, if any
    /// * `max_padding` - the longest padding in the batch
    /// * `chunk_bytes` - upper bound for `batch_size * num_heads * rows * keys * dtype.size`
    #[allow(clippy::too_many_arguments)]
    fn new(
        padding_bias: Option<&Tensor>,
        causal: bool,
        batch_size: usize,
        num_heads: usize,
        seq_len: usize,
        max_padding: usize,
        chunk_bytes: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let min_value = match dtype {
            DType::F32 => f32::MIN,
            _ => -65504.0, // f16 minimum value
        };

        let row_bytes = batch_size * num_heads * seq_len * dtype.size_in_bytes();
        let max_rows = (chunk_bytes / row_bytes.max(1)).clamp(1, seq_len.max(1));

        let mut chunks = Vec::with_capacity(seq_len.div_ceil(max_rows));
        let mut start = 0;
        while start < seq_len {
            let end = (start + max_rows).min(seq_len);
            let rows = end - start;

            // NOTE: With a causal mask the keys after the last row of the chunk are masked for
            // every row, so they are left out. A row within the (left) padding only has masked
            // keys before it, and attends to the tokens that follow instead, as it does when the
            // mask is applied in full; so the first token of every sequence is kept for the
            // softmax of those rows to stay finite. The outputs for the padding are never read.
            let keys = match causal {
                true => end.max((max_padding + 1).min(seq_len)),
                false => seq_len,
            };

            let causal_bias = if causal {
                let row_ids =
                    Tensor::arange(start as u32, end as u32, device)?.reshape((rows, 1))?;
                let key_ids = Tensor::arange(0u32, keys as u32, device)?.reshape((1, keys))?;
                let bias = key_ids
                    .broadcast_gt(&row_ids)?
                    .to_dtype(DType::F32)?
                    .affine(min_value as f64, 0.)?
                    .to_dtype(dtype)?;
                Some(bias.reshape((1, 1, rows, keys))?)
            } else {
                None
            };

            let padding_bias = padding_bias
                .map(|bias| bias.narrow(D::Minus1, 0, keys))
                .transpose()?;

            let bias = match (padding_bias, causal_bias) {
                (Some(padding), Some(causal)) => Some(padding.broadcast_add(&causal)?),
                (Some(padding), None) => Some(padding),
                (None, causal) => causal,
            };

            chunks.push(Qwen3AttentionBiasChunk {
                start,
                end,
                keys,
                bias,
            });
            start = end;
        }

        Ok(Self { chunks })
    }

    /// The attention bias for the last token of each sequence alone, i.e. for one row of queries
    /// that attends to every key but the padding, causal or not; the sequences are left padded,
    /// so that row is the last one for all of them.
    ///
    /// * `padding_bias` - `(batch_size, 1, 1, seq_len)` with `-inf` on the (left) padding, if any
    fn last_tokens(padding_bias: Option<&Tensor>, seq_len: usize) -> Self {
        Self {
            chunks: vec![Qwen3AttentionBiasChunk {
                start: seq_len.saturating_sub(1),
                end: seq_len,
                keys: seq_len,
                bias: padding_bias.cloned(),
            }],
        }
    }
}

struct Qwen3MLP {
    gate_up_proj: Linear,
    down_proj: Linear,

    activation: HiddenAct,
    intermediate_size: usize,

    span: tracing::Span,
}

impl Qwen3MLP {
    pub fn load(vb: VarBuilder, config: &Qwen3Config) -> Result<Self> {
        let intermediate_size = config.intermediate_size;

        let gate_proj_weight = vb
            .pp("gate_proj")
            .get((intermediate_size, config.hidden_size), "weight")?;

        let up_proj_weight = vb
            .pp("up_proj")
            .get((intermediate_size, config.hidden_size), "weight")?;

        let gate_up_proj_weight = Tensor::cat(&[&gate_proj_weight, &up_proj_weight], 0)?;
        let gate_up_proj = Linear::new(gate_up_proj_weight, None, None);

        let down_proj_weight = vb
            .pp("down_proj")
            .get((config.hidden_size, intermediate_size), "weight")?;
        let down_proj = Linear::new(down_proj_weight, None, None);

        Ok(Self {
            gate_up_proj,
            down_proj,
            activation: config.hidden_act.clone(),
            intermediate_size,
            span: tracing::span!(tracing::Level::TRACE, "mlp"),
        })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        let gate_up_states = self.gate_up_proj.forward(hidden_states)?;
        let gate_states = gate_up_states.narrow(D::Minus1, 0, self.intermediate_size)?;
        let up_states =
            gate_up_states.narrow(D::Minus1, self.intermediate_size, self.intermediate_size)?;

        let gate_states = self.activation.forward(&gate_states)?;
        self.down_proj.forward(&(gate_states * up_states)?)
    }
}

struct Qwen3Layer {
    attention: Qwen3Attention,
    mlp: Qwen3MLP,
    input_layer_norm: RMSNorm,
    post_attention_layer_norm: RMSNorm,

    span: tracing::Span,
}

impl Qwen3Layer {
    pub fn load(vb: VarBuilder, config: &Qwen3Config) -> Result<Self> {
        let attention = Qwen3Attention::load(vb.pp("self_attn"), config)?;
        let mlp = Qwen3MLP::load(vb.pp("mlp"), config)?;

        let input_layer_norm = RMSNorm::load(
            vb.pp("input_layernorm"),
            config.hidden_size,
            config.rms_norm_eps,
        )?;
        let post_attention_layer_norm = RMSNorm::load(
            vb.pp("post_attention_layernorm"),
            config.hidden_size,
            config.rms_norm_eps,
        )?;

        Ok(Self {
            attention,
            mlp,
            input_layer_norm,
            post_attention_layer_norm,
            span: tracing::span!(tracing::Level::TRACE, "layer"),
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Qwen3AttentionBias,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let (normed_hidden_states, residual) =
            self.input_layer_norm.forward(hidden_states, None)?;

        let attn_output =
            self.attention
                .forward(&normed_hidden_states, attention_bias, cos, sin)?;

        let (normed_attn_res_output, attn_res) = self
            .post_attention_layer_norm
            .forward(&attn_output, Some(&residual))?;

        let mlp_output = self.mlp.forward(&normed_attn_res_output)?;

        let output = (&mlp_output + &attn_res)?;

        Ok(output)
    }

    /// The layer's output for the last token of each sequence only, `(batch_size, 1, hidden)`.
    /// The keys and the values still come from every token; the output projection, the residual
    /// and the MLP, most of the layer's work, run on one row per sequence.
    pub fn forward_last_tokens(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Qwen3AttentionBias,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let (normed_hidden_states, residual) =
            self.input_layer_norm.forward(hidden_states, None)?;

        let attn_output =
            self.attention
                .forward(&normed_hidden_states, attention_bias, cos, sin)?;
        let residual = residual.narrow(1, residual.dim(1)? - 1, 1)?;

        let (normed_attn_res_output, attn_res) = self
            .post_attention_layer_norm
            .forward(&attn_output, Some(&residual))?;

        let mlp_output = self.mlp.forward(&normed_attn_res_output)?;

        &mlp_output + &attn_res
    }
}

pub struct Qwen3Model {
    embeddings: Embedding,
    layers: Vec<Qwen3Layer>,
    norm: RMSNorm,
    // TODO(alvarobartt): Eventually extend Qwen3 for Voyage instead of adding `projection` here
    projection: Option<Linear>,
    rotary_cache: (Tensor, Tensor),
    rotary_dim: usize,
    pool: Pool,
    num_attention_heads: usize,
    pad_token_id: u32,

    use_bidirectional_attention: bool,

    dtype: DType,
    device: Device,

    span: tracing::Span,
}

impl Qwen3Model {
    pub fn load(vb: VarBuilder, config: &Qwen3Config, model_type: ModelType) -> Result<Self> {
        let pool = match model_type {
            ModelType::Classifier => {
                candle::bail!("`classifier` model type is not supported for Qwen3")
            }
            ModelType::Embedding(pool) => pool,
        };

        // The Qwen3-Reranker models contain the `model` key
        // https://huggingface.co/collections/Qwen/qwen3-reranker-6841b22d0192d7ade9cdefea
        let model_prefix = if vb.contains_tensor("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };

        let embeddings = Embedding::new(
            vb.pp(format!("{model_prefix}embed_tokens"))
                .get((config.vocab_size, config.hidden_size), "weight")?,
            config.hidden_size,
        );

        let layers = (0..config.num_hidden_layers)
            .map(|index| Qwen3Layer::load(vb.pp(format!("{model_prefix}layers.{index}")), config))
            .collect::<Result<Vec<_>>>()?;

        let norm = RMSNorm::load(
            vb.pp(format!("{model_prefix}norm")),
            config.hidden_size,
            config.rms_norm_eps,
        )?;

        let projection = if let Some(num_labels) = config.num_labels {
            if vb.contains_tensor("linear.weight") {
                let projection_weight =
                    vb.get((num_labels, config.hidden_size), "linear.weight")?;
                Some(Linear::new(projection_weight, None, None))
            } else {
                tracing::warn!(
                    "num_labels is set but linear.weight not found, skipping projection layer"
                );
                None
            }
        } else {
            None
        };

        let rotary_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);

        // NOTE: https://github.com/huggingface/transformers/pull/39847
        let rope_theta = match config.rope_theta {
            Some(rope_theta) => rope_theta,
            None => match &config.rope_parameters {
                Some(rope_parameters) => rope_parameters.rope_theta,
                None => candle::bail!("Neither `rope_theta` nor `rope_parameters.rope_theta` are defined in the `config.json`"),
            },
        };

        let inv_freqs = get_inv_freqs(rotary_dim, rope_theta, vb.device(), None)?;

        let rotary_cache =
            get_cos_sin(config.max_position_embeddings, &inv_freqs, vb.dtype(), true)?;

        Ok(Self {
            embeddings,
            layers,
            norm,
            projection,
            rotary_cache,
            rotary_dim,
            pool,
            pad_token_id: config.eos_token_id as u32,
            num_attention_heads: config.num_attention_heads,
            use_bidirectional_attention: config.use_bidirectional_attention.unwrap_or(false),
            dtype: vb.dtype(),
            device: vb.device().clone(),
            span: tracing::span!(tracing::Level::TRACE, "model"),
        })
    }

    pub fn forward(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let _enter = self.span.enter();

        let batch_size = batch.len();
        let max_length = batch.max_length as usize;

        let shape = (batch_size, max_length);

        let (input_ids, position_ids, input_lengths, attention_bias) = if batch_size > 1 {
            // Prepare padded batch
            let elems = batch_size * max_length;

            let mut input_ids = Vec::with_capacity(elems);
            let mut position_ids = Vec::with_capacity(elems);
            let mut attention_bias = Vec::with_capacity(elems);
            let mut input_lengths = Vec::with_capacity(batch_size);
            let mut masking = false;

            for i in 0..batch_size {
                let start = batch.cumulative_seq_lengths[i] as usize;
                let end = batch.cumulative_seq_lengths[i + 1] as usize;
                let seq_length = end - start;
                input_lengths.push(seq_length);

                // Left padding for Qwen3-Embedding (pad at the beginning)
                let padding = max_length - seq_length;
                if padding > 0 {
                    masking = true;
                    for _ in 0..padding {
                        input_ids.push(self.pad_token_id);
                        position_ids.push(0);
                        attention_bias.push(f32::NEG_INFINITY);
                    }
                }

                // Then add the actual sequence
                for j in start..end {
                    input_ids.push(batch.input_ids[j]);
                    position_ids.push(batch.position_ids[j]);
                    attention_bias.push(0.0);
                }
            }

            let input_ids = Tensor::from_vec(input_ids, shape, &self.device)?;
            let position_ids = Tensor::from_vec(position_ids, shape, &self.device)?;

            let attention_bias = if masking {
                let attention_bias =
                    Tensor::from_vec(attention_bias, (batch_size, 1, 1, max_length), &self.device)?
                        .to_dtype(self.dtype)?;
                Some(attention_bias)
            } else {
                None
            };

            (input_ids, position_ids, input_lengths, attention_bias)
        } else {
            let input_ids = Tensor::from_vec(
                batch.input_ids.clone(),
                (1, batch.input_ids.len()),
                &self.device,
            )?;
            let position_ids = Tensor::from_vec(
                batch.position_ids.clone(),
                (1, batch.position_ids.len()),
                &self.device,
            )?;
            let input_lengths = vec![batch.input_ids.len()];

            (input_ids, position_ids, input_lengths, None)
        };

        // NOTE: The attention bias has shape `(batch_size, 1, 1, max_length)`, and it's never
        // expanded to `(batch_size, num_heads, max_length, max_length)` but in chunks of rows
        let max_padding = input_lengths
            .iter()
            .map(|length| max_length - length)
            .max()
            .unwrap_or(0);
        let padding_bias = attention_bias;
        let attention_bias = Qwen3AttentionBias::new(
            padding_bias.as_ref(),
            !self.use_bidirectional_attention,
            batch_size,
            self.num_attention_heads,
            max_length,
            max_padding,
            attention_chunk_bytes(),
            self.dtype,
            &self.device,
        )?;

        let mut hidden_states = self.embeddings.forward(&input_ids)?;

        let cos = self
            .rotary_cache
            .0
            .index_select(&position_ids.flatten_all()?, 0)?;
        let sin = self
            .rotary_cache
            .1
            .index_select(&position_ids.flatten_all()?, 0)?;

        let cos = cos.reshape((batch_size, 1, max_length, self.rotary_dim))?;
        let sin = sin.reshape((batch_size, 1, max_length, self.rotary_dim))?;

        // With last-token pooling and no request for the token embeddings, only the last
        // token of each sequence leaves the model, so the last layer computes those rows alone.
        let last_tokens = self.pool == Pool::LastToken
            && batch.raw_indices.is_empty()
            && !self.layers.is_empty()
            && max_length > 0;
        let full_layers = self.layers.len() - last_tokens as usize;

        for layer in &self.layers[..full_layers] {
            hidden_states = layer.forward(&hidden_states, &attention_bias, &cos, &sin)?;
        }

        if last_tokens {
            let attention_bias = Qwen3AttentionBias::last_tokens(padding_bias.as_ref(), max_length);
            hidden_states = self.layers[full_layers].forward_last_tokens(
                &hidden_states,
                &attention_bias,
                &cos,
                &sin,
            )?;
        }

        let (outputs, _) = self.norm.forward(&hidden_states, None)?;

        let outputs = if let Some(ref projection) = self.projection {
            projection.forward(&outputs)?
        } else {
            outputs
        };

        let has_pooling_requests = !batch.pooled_indices.is_empty();
        let has_raw_requests = !batch.raw_indices.is_empty();

        let pooled_embeddings = if last_tokens {
            // One row per sequence already, in the order of the batch
            Some(outputs.squeeze(1)?)
        } else if has_pooling_requests {
            match self.pool {
                Pool::Cls => {
                    if batch_size > 1 {
                        let pooled_indices = Tensor::from_vec(
                            batch.pooled_indices.clone(),
                            batch.pooled_indices.len(),
                            &self.device,
                        )?;

                        let cls_indices = if has_raw_requests {
                            Tensor::zeros(
                                batch.pooled_indices.len(),
                                candle::DType::U32,
                                &self.device,
                            )?
                        } else {
                            Tensor::arange(0u32, batch_size as u32, &self.device)?
                        };

                        Some(outputs.i((&pooled_indices, &cls_indices))?)
                    } else {
                        Some(outputs.i((0, 0))?.unsqueeze(0)?)
                    }
                }
                Pool::LastToken => {
                    if batch_size > 1 {
                        let results: Result<Vec<Tensor>> = batch
                            .pooled_indices
                            .iter()
                            .map(|&i| {
                                let i = i as usize;
                                // With left padding, the last token is always at max_length - 1
                                let last_token_idx = max_length - 1;
                                outputs.i((i, last_token_idx))?.unsqueeze(0)
                            })
                            .collect();

                        Some(Tensor::cat(&results?, 0)?)
                    } else {
                        // For single inference, use the actual last token position from cumulative_seq_lengths
                        let last_idx = batch.cumulative_seq_lengths[1] as usize - 1;
                        Some(outputs.i((0, last_idx))?.unsqueeze(0)?)
                    }
                }
                Pool::Mean => {
                    if batch_size > 1 {
                        let results: Result<Vec<Tensor>> = batch
                            .pooled_indices
                            .iter()
                            .map(|&i| {
                                let i = i as usize;
                                let length = input_lengths[i];

                                // With left padding, actual tokens are at the end
                                let padding = max_length - length;
                                let embeddings = outputs.i((i, padding..))?;
                                let sum = embeddings.sum_keepdim(0)?;
                                sum / (length as f64)
                            })
                            .collect();

                        Some(Tensor::cat(&results?, 0)?)
                    } else {
                        let length = input_lengths[0] as f64;
                        let embeddings = outputs.i((0, ..input_lengths[0]))?;
                        Some((embeddings.sum_keepdim(0)? / length)?)
                    }
                }
                Pool::Splade => {
                    unreachable!("Splade is not supported for Qwen3");
                }
            }
        } else {
            None
        };

        let raw_embeddings = if has_raw_requests {
            if batch_size > 1 && has_pooling_requests {
                let mut final_embeddings = Vec::new();
                for &i in &batch.raw_indices {
                    let i = i as usize;
                    let length = input_lengths[i];
                    final_embeddings.push(outputs.i((i, max_length - length..))?);
                }
                Some(Tensor::cat(&final_embeddings, 0)?)
            } else {
                // Single batch or all raw requests
                if batch_size == 1 {
                    let length = input_lengths[0];
                    Some(outputs.i((0, ..length))?)
                } else {
                    // Multiple sequences, all raw
                    let mut all_embeddings = Vec::new();
                    for (i, &length) in input_lengths.iter().enumerate().take(batch_size) {
                        all_embeddings.push(outputs.i((i, max_length - length..))?);
                    }
                    Some(Tensor::cat(&all_embeddings, 0)?)
                }
            }
        } else {
            None
        };

        Ok((pooled_embeddings, raw_embeddings))
    }
}

impl Model for Qwen3Model {
    fn is_padded(&self) -> bool {
        true
    }

    fn embed(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        self.forward(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const HIDDEN: usize = 32;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 8;

    fn attention(device: &Device) -> Result<Qwen3Attention> {
        let config: Qwen3Config = serde_json::from_value(serde_json::json!({
            "attention_bias": false,
            "vocab_size": 16,
            "head_dim": HEAD_DIM,
            "hidden_size": HIDDEN,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "use_sliding_window": false,
            "eos_token_id": 0,
        }))
        .map_err(candle::Error::wrap)?;

        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("q_proj.weight", (HEADS * HEAD_DIM, HIDDEN)),
            ("k_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN)),
            ("v_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN)),
            ("o_proj.weight", (HIDDEN, HEADS * HEAD_DIM)),
        ] {
            tensors.insert(name.to_string(), Tensor::randn(0f32, 1f32, shape, device)?);
        }
        for name in ["q_norm.weight", "k_norm.weight"] {
            tensors.insert(
                name.to_string(),
                Tensor::ones(HEAD_DIM, DType::F32, device)?,
            );
        }

        Qwen3Attention::load(
            VarBuilder::from_tensors(tensors, DType::F32, device),
            &config,
        )
    }

    /// `(batch_size, 1, 1, seq_len)` with `-inf` on the left padding, if any
    fn padding_bias(paddings: &[usize], seq_len: usize, device: &Device) -> Result<Option<Tensor>> {
        if paddings.iter().all(|padding| *padding == 0) {
            return Ok(None);
        }
        let bias: Vec<f32> = paddings
            .iter()
            .flat_map(|padding| {
                (0..seq_len).map(move |i| match i < *padding {
                    true => f32::NEG_INFINITY,
                    false => 0.,
                })
            })
            .collect();
        Ok(Some(Tensor::from_vec(
            bias,
            (paddings.len(), 1, 1, seq_len),
            device,
        )?))
    }

    fn cos_sin(paddings: &[usize], seq_len: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let batch_size = paddings.len();
        let inv_freqs = get_inv_freqs(HEAD_DIM, 10000., device, None)?;
        let (cos, sin) = get_cos_sin(seq_len, &inv_freqs, DType::F32, true)?;
        let position_ids: Vec<u32> = paddings
            .iter()
            .flat_map(|padding| (0..seq_len).map(move |i| i.saturating_sub(*padding) as u32))
            .collect();
        let position_ids = Tensor::from_vec(position_ids, batch_size * seq_len, device)?;
        let cos = cos
            .index_select(&position_ids, 0)?
            .reshape((batch_size, 1, seq_len, HEAD_DIM))?;
        let sin = sin
            .index_select(&position_ids, 0)?
            .reshape((batch_size, 1, seq_len, HEAD_DIM))?;
        Ok((cos, sin))
    }

    /// The attention as it's computed without chunks, with the mask applied in full, for the
    /// sequences left padded by `paddings`; returns the outputs of every sequence without padding
    fn forward(
        attention: &Qwen3Attention,
        hidden_states: &Tensor,
        paddings: &[usize],
        causal: bool,
        chunk_bytes: usize,
    ) -> Result<(Vec<Tensor>, usize)> {
        let device = hidden_states.device();
        let (batch_size, seq_len, _) = hidden_states.dims3()?;

        let padding_bias = padding_bias(paddings, seq_len, device)?;

        let attention_bias = Qwen3AttentionBias::new(
            padding_bias.as_ref(),
            causal,
            batch_size,
            HEADS,
            seq_len,
            paddings.iter().copied().max().unwrap_or(0),
            chunk_bytes,
            DType::F32,
            device,
        )?;

        let (cos, sin) = cos_sin(paddings, seq_len, device)?;

        let outputs = attention.forward(hidden_states, &attention_bias, &cos, &sin)?;
        let outputs = paddings
            .iter()
            .enumerate()
            .map(|(i, padding)| outputs.i((i, *padding..)))
            .collect::<Result<Vec<_>>>()?;

        Ok((outputs, attention_bias.chunks.len()))
    }

    fn max_abs_diff(a: &[Tensor], b: &[Tensor]) -> Result<f32> {
        let mut max = 0f32;
        for (a, b) in a.iter().zip(b) {
            let diff = (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(diff.is_finite());
            max = max.max(diff);
        }
        Ok(max)
    }

    #[test]
    fn test_chunked_attention_matches_full_attention() -> Result<()> {
        let device = Device::Cpu;
        let attention = attention(&device)?;
        let seq_len = 23;

        for paddings in [vec![0], vec![0, 0, 0], vec![0, 5, 22], vec![3, 0, 9, 1]] {
            let batch_size = paddings.len();
            let hidden_states = Tensor::randn(0f32, 1f32, (batch_size, seq_len, HIDDEN), &device)?;
            let row_bytes = batch_size * HEADS * seq_len * DType::F32.size_in_bytes();

            for causal in [true, false] {
                // One chunk, i.e. every row attends to every key with the mask applied in full
                let (expected, chunks) =
                    forward(&attention, &hidden_states, &paddings, causal, usize::MAX)?;
                assert_eq!(chunks, 1);

                for (rows, expected_chunks) in [(1, 23), (4, 6), (7, 4), (22, 2), (23, 1)] {
                    let (outputs, chunks) = forward(
                        &attention,
                        &hidden_states,
                        &paddings,
                        causal,
                        rows * row_bytes,
                    )?;
                    assert_eq!(chunks, expected_chunks);
                    let diff = max_abs_diff(&outputs, &expected)?;
                    assert!(
                        diff < 1e-4,
                        "{paddings:?} causal={causal} rows={rows}: {diff}"
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn test_causal_attention_ignores_the_tokens_that_follow() -> Result<()> {
        let device = Device::Cpu;
        let attention = attention(&device)?;
        let (seq_len, prefix) = (23, 11);

        // Equal-length sequences that share a prefix and have no padding, hence no padding bias
        let shared = Tensor::randn(0f32, 1f32, (1, prefix, HIDDEN), &device)?;
        let hidden_states = Tensor::cat(
            &[
                shared.broadcast_as((2, prefix, HIDDEN))?,
                Tensor::randn(0f32, 1f32, (2, seq_len - prefix, HIDDEN), &device)?,
            ],
            1,
        )?;
        let row_bytes = 2 * HEADS * seq_len * DType::F32.size_in_bytes();

        for rows in [4, seq_len] {
            let (outputs, _) =
                forward(&attention, &hidden_states, &[0, 0], true, rows * row_bytes)?;
            let diff = max_abs_diff(
                &[outputs[0].narrow(0, 0, prefix)?],
                &[outputs[1].narrow(0, 0, prefix)?],
            )?;
            assert!(diff < 1e-4, "rows={rows}: {diff}");

            let (outputs, _) =
                forward(&attention, &hidden_states, &[0, 0], false, rows * row_bytes)?;
            let diff = max_abs_diff(
                &[outputs[0].narrow(0, 0, prefix)?],
                &[outputs[1].narrow(0, 0, prefix)?],
            )?;
            assert!(diff > 1e-3, "bidirectional rows={rows}: {diff}");
        }

        Ok(())
    }

    #[test]
    fn test_last_tokens_attention_matches_the_last_row() -> Result<()> {
        let device = Device::Cpu;
        let attention = attention(&device)?;
        let seq_len = 23;

        for paddings in [vec![0], vec![0, 0, 0], vec![0, 5, 22], vec![3, 0, 9, 1]] {
            let batch_size = paddings.len();
            let hidden_states = Tensor::randn(0f32, 1f32, (batch_size, seq_len, HIDDEN), &device)?;

            let padding_bias = padding_bias(&paddings, seq_len, &device)?;
            let (cos, sin) = cos_sin(&paddings, seq_len, &device)?;
            let last_tokens = Qwen3AttentionBias::last_tokens(padding_bias.as_ref(), seq_len);
            let outputs = attention.forward(&hidden_states, &last_tokens, &cos, &sin)?;
            assert_eq!(outputs.dims3()?, (batch_size, 1, HIDDEN));
            let outputs: Vec<Tensor> = (0..batch_size)
                .map(|i| outputs.i(i))
                .collect::<Result<_>>()?;

            for causal in [true, false] {
                let (expected, _) =
                    forward(&attention, &hidden_states, &paddings, causal, usize::MAX)?;
                let expected: Vec<Tensor> = expected
                    .iter()
                    .map(|expected| expected.narrow(0, expected.dim(0)? - 1, 1))
                    .collect::<Result<_>>()?;
                let diff = max_abs_diff(&outputs, &expected)?;
                assert!(diff < 1e-4, "{paddings:?} causal={causal}: {diff}");
            }
        }

        Ok(())
    }
}
