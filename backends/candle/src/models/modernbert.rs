use crate::layers::{
    apply_rotary, get_cos_sin, get_cublas_lt_wrapper, get_inv_freqs, HiddenAct, LayerNormNoBias,
    Linear,
};
use crate::models::{AttentionType, Model, RopeParametersByAttention};
use candle::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Embedding, VarBuilder};
use serde::Deserialize;
use std::collections::HashMap;
use text_embeddings_backend_core::{Batch, ModelType, Pool};

// https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/configuration_modernbert.py
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub hidden_activation: HiddenAct,
    pub max_position_embeddings: usize,
    pub initializer_range: f64,
    pub initializer_cutoff_factor: f64,
    pub norm_eps: f64,
    pub norm_bias: bool,
    pub pad_token_id: usize,
    pub eos_token_id: usize,
    pub bos_token_id: usize,
    pub cls_token_id: usize,
    pub sep_token_id: usize,
    pub global_rope_theta: Option<f32>,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub global_attn_every_n_layers: Option<usize>,
    layer_types: Option<Vec<AttentionType>>,
    pub local_attention: usize,
    pub local_rope_theta: Option<f32>,
    rope_parameters: Option<RopeParametersByAttention>,
    pub embedding_dropout: Option<f64>,
    pub mlp_bias: Option<bool>,
    pub mlp_dropout: Option<f64>,
    pub decoder_bias: Option<bool>,
    pub classifier_pooling: Option<Pool>,
    pub classifier_dropout: Option<f64>,
    pub classifier_bias: Option<bool>,
    pub classifier_activation: HiddenAct,
    pub deterministic_flash_attn: Option<bool>,
    pub sparse_prediction: Option<bool>,
    pub sparse_pred_ignore_index: Option<i64>,
    pub reference_compile: Option<bool>,
    pub id2label: Option<HashMap<String, String>>,
}

impl ModernBertConfig {
    pub(super) fn use_local_attention(&self, index: usize) -> Result<bool> {
        if let Some(layer_types) = &self.layer_types {
            if layer_types.len() != self.num_hidden_layers {
                candle::bail!("`layer_types` must contain one entry per ModernBERT layer");
            }
            return Ok(matches!(
                layer_types[index],
                AttentionType::SlidingAttention
            ));
        }

        let global_interval = self.global_attn_every_n_layers.unwrap_or(3);
        if global_interval == 0 {
            candle::bail!("`global_attn_every_n_layers` must be greater than zero");
        }
        Ok(!index.is_multiple_of(global_interval))
    }

    pub(super) fn rotary_inv_freqs(&self, device: &Device, local: bool) -> Result<Tensor> {
        let dim = self.hidden_size / self.num_attention_heads;
        let (attention_type, theta) = if local {
            (
                AttentionType::SlidingAttention,
                self.local_rope_theta.unwrap_or(10_000.0),
            )
        } else {
            (
                AttentionType::FullAttention,
                self.global_rope_theta.unwrap_or(160_000.0),
            )
        };
        let params = self
            .rope_parameters
            .as_ref()
            .and_then(|p| p.get(attention_type));
        match params {
            Some(params) => params.scale(get_inv_freqs(dim, params.rope_theta, device, None)?),
            None => get_inv_freqs(dim, theta, device, None),
        }
    }
}

#[derive(Debug)]
pub struct ModernBertEmbeddings {
    tok_embeddings: Embedding,
    norm: LayerNormNoBias,
    span: tracing::Span,
}

impl ModernBertEmbeddings {
    pub fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        Ok(Self {
            tok_embeddings: Embedding::new(
                vb.pp("tok_embeddings")
                    .get((config.vocab_size, config.hidden_size), "weight")?,
                config.hidden_size,
            ),
            norm: LayerNormNoBias::load(vb.pp("norm"), config.hidden_size, config.norm_eps as f32)?,
            span: tracing::span!(tracing::Level::TRACE, "embeddings"),
        })
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        self.norm
            .forward(&self.tok_embeddings.forward(input_ids)?, None)
    }
}

pub struct ModernBertMLP {
    wi: Linear,
    gate: Option<Linear>,
    wo: Linear,
    activation: HiddenAct,
    intermediate_size: usize,
    span: tracing::Span,
}

fn should_split_wi(device: &Device, activation: &HiddenAct) -> bool {
    matches!(device, Device::Cuda(_))
        && matches!(activation, HiddenAct::Gelu)
        && get_cublas_lt_wrapper().is_some()
}

impl ModernBertMLP {
    pub fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let wi_weight = vb
            .pp("Wi")
            .get((config.intermediate_size * 2, config.hidden_size), "weight")?;
        let wi_bias = vb.pp("Wi").get(config.intermediate_size * 2, "bias").ok();

        // Split the CUDA GELU projection, but keep GELU separate to preserve the
        // original FP16 rounding. CPU, Metal, and non-GELU paths stay unsplit.
        let (wi, gate) = if should_split_wi(vb.device(), &config.hidden_activation) {
            let wi = Linear::new(
                wi_weight.narrow(0, 0, config.intermediate_size)?,
                wi_bias
                    .as_ref()
                    .map(|bias| bias.narrow(0, 0, config.intermediate_size))
                    .transpose()?,
                None,
            );
            let gate = Linear::new(
                wi_weight.narrow(0, config.intermediate_size, config.intermediate_size)?,
                wi_bias
                    .as_ref()
                    .map(|bias| bias.narrow(0, config.intermediate_size, config.intermediate_size))
                    .transpose()?,
                None,
            );
            (wi, Some(gate))
        } else {
            (Linear::new(wi_weight, wi_bias, None), None)
        };

        let wo_weight = vb
            .pp("Wo")
            .get((config.hidden_size, config.intermediate_size), "weight")?;
        let wo_bias = vb.pp("Wo").get(config.hidden_size, "bias").ok();

        let wo = Linear::new(wo_weight, wo_bias, None);

        Ok(Self {
            wi,
            gate,
            wo,
            activation: config.hidden_activation.clone(),
            intermediate_size: config.intermediate_size,
            span: tracing::span!(tracing::Level::TRACE, "mlp"),
        })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        let (input, gate) = if let Some(gate) = &self.gate {
            (
                self.wi.forward(hidden_states)?,
                gate.forward(hidden_states)?,
            )
        } else {
            let hidden_states = self.wi.forward(hidden_states)?;
            (
                hidden_states.narrow(D::Minus1, 0, self.intermediate_size)?,
                hidden_states.narrow(D::Minus1, self.intermediate_size, self.intermediate_size)?,
            )
        };
        let input = self.activation.forward(&input)?;
        self.wo.forward(&(input * gate)?)
    }
}

struct ModernBertAttention {
    wqkv: Linear,
    wo: Linear,

    num_attention_heads: usize,
    attention_head_size: usize,
    softmax_scale: f64,

    span: tracing::Span,
}

impl ModernBertAttention {
    pub fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        let hidden_size = config.hidden_size;

        let wqkv_weight = vb
            .pp("Wqkv")
            .get((hidden_size * 3, hidden_size), "weight")?;
        let wqkv_bias = if config.attention_bias {
            vb.pp("Wqkv").get(hidden_size * 3, "bias").ok()
        } else {
            None
        };
        let wqkv: Linear = Linear::new(wqkv_weight, wqkv_bias, None);

        let wo_weight = vb.pp("Wo").get((hidden_size, hidden_size), "weight")?;
        let wo_bias = if config.attention_bias {
            vb.pp("Wo").get(hidden_size, "bias").ok()
        } else {
            None
        };
        let wo = Linear::new(wo_weight, wo_bias, None);

        let softmax_scale = 1. / (attention_head_size as f64).sqrt();

        Ok(Self {
            wqkv,
            wo,
            num_attention_heads: config.num_attention_heads,
            attention_head_size,
            softmax_scale,
            span: tracing::span!(tracing::Level::TRACE, "attention"),
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
        rotary_cache: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let device = hidden_states.device();

        let qkv = self.wqkv.forward(hidden_states)?;

        let mut new_qkv_shape = qkv.dims().to_vec();
        new_qkv_shape.pop();
        new_qkv_shape.push(self.num_attention_heads * 3);
        new_qkv_shape.push(self.attention_head_size);
        let qkv = qkv.reshape(new_qkv_shape.as_slice())?.transpose(1, 2)?;

        let qkv = qkv.chunk(3, 1)?;
        let query_layer = &qkv[0].contiguous()?;
        let key_layer = &qkv[1].contiguous()?;
        let value_layer = &qkv[2];

        let query_layer = apply_rotary(
            query_layer,
            &rotary_cache.0,
            &rotary_cache.1,
            self.attention_head_size,
        )?;
        let key_layer = apply_rotary(
            key_layer,
            &rotary_cache.0,
            &rotary_cache.1,
            self.attention_head_size,
        )?;

        #[allow(unused_variables)]
        let context_layer =
            if let (Device::Cuda(_), Some(cublaslt)) = (device, get_cublas_lt_wrapper()) {
                #[cfg(feature = "cuda")]
                {
                    let (batch_size, _, seq_len, _) = key_layer.shape().dims4()?;
                    let key_layer = key_layer.flatten(0, 1)?;
                    let query_layer = query_layer.flatten(0, 1)?;
                    let value_layer = value_layer.flatten(0, 1)?;
                    let attention_mask = attention_mask.flatten(0, 1)?;

                    let attention_scores = cublaslt.batch_matmul(
                        &key_layer,
                        &query_layer,
                        Some(attention_mask.as_ref()),
                        Some(self.softmax_scale as f32),
                        Some(1.0),
                        None,
                        None,
                    )?;
                    let attention_probs = candle_nn::ops::softmax_last_dim(&attention_scores)?;

                    let context_layer = cublaslt.batch_matmul(
                        &value_layer.t()?.contiguous()?,
                        &attention_probs,
                        Some(&query_layer),
                        None,
                        None,
                        None,
                        None,
                    )?;

                    context_layer.reshape((
                        batch_size,
                        self.num_attention_heads,
                        seq_len,
                        self.attention_head_size,
                    ))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    candle::bail!("`cuda` feature is not enabled")
                }
            } else {
                let attn_weights = query_layer.matmul(&key_layer.t()?)?;
                let attn_weights = (attn_weights * self.softmax_scale)?;
                let attn_weights = attn_weights.add(attention_mask)?;
                let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
                attn_weights.matmul(&value_layer.contiguous()?)
            }?;

        let hidden_states = context_layer.transpose(1, 2)?.flatten_from(D::Minus2)?;
        let hidden_states = self.wo.forward(&hidden_states)?;

        Ok(hidden_states)
    }
}

struct ModernBertEncoderLayer {
    attn_norm: Option<LayerNormNoBias>,
    attn: ModernBertAttention,
    mlp_norm: LayerNormNoBias,
    mlp: ModernBertMLP,
    use_local_attention: bool,

    span: tracing::Span,
}

impl ModernBertEncoderLayer {
    pub fn load(vb: VarBuilder, index: usize, config: &ModernBertConfig) -> Result<Self> {
        let attn_norm = if index != 0 {
            Some(LayerNormNoBias::load(
                vb.pp("attn_norm"),
                config.hidden_size,
                config.norm_eps as f32,
            )?)
        } else {
            None
        };

        let attn = ModernBertAttention::load(vb.pp("attn"), config)?;

        let mlp_norm = LayerNormNoBias::load(
            vb.pp("mlp_norm"),
            config.hidden_size,
            config.norm_eps as f32,
        )?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;

        let span = tracing::span!(tracing::Level::TRACE, "layer");

        Ok(ModernBertEncoderLayer {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
            use_local_attention: config.use_local_attention(index)?,
            span,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
        rotary_cache: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let residual = hidden_states.clone();

        let attn_norm = if let Some(attn_norm) = &self.attn_norm {
            attn_norm.forward(hidden_states, None)?
        } else {
            hidden_states.clone()
        };

        let attn_outputs = self
            .attn
            .forward(&attn_norm, attention_mask, rotary_cache)?;

        let hidden_states = residual.add(&attn_outputs)?;

        let mlp_output = self
            .mlp
            .forward(&self.mlp_norm.forward(&hidden_states, None)?)?;

        let hidden_states = hidden_states.add(&mlp_output)?;

        Ok(hidden_states)
    }
}

struct ModernBertEncoder {
    layers: Vec<ModernBertEncoderLayer>,

    span: tracing::Span,
}

impl ModernBertEncoder {
    pub fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let layers = (0..config.num_hidden_layers)
            .map(|index| ModernBertEncoderLayer::load(vb.pp(format!("{index}")), index, config))
            .collect::<Result<Vec<_>>>()?;

        let span = tracing::span!(tracing::Level::TRACE, "encoder");

        Ok(ModernBertEncoder { layers, span })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        global_attention_mask: &Tensor,
        local_attention_mask: &Tensor,
        global_rotaray_cache: &(Tensor, Tensor),
        local_rotaray_cache: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let mut hidden_states = hidden_states.clone();

        for layer in &self.layers {
            let (attention_mask, rotary_cache) = if layer.use_local_attention {
                (local_attention_mask, local_rotaray_cache)
            } else {
                (global_attention_mask, global_rotaray_cache)
            };

            hidden_states = layer.forward(&hidden_states, attention_mask, rotary_cache)?;
        }

        Ok(hidden_states)
    }
}

pub trait ClassificationHead {
    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor>;
}

pub struct ModernBertClassificationHead {
    dense: Linear,
    norm: LayerNormNoBias,
    classifier: Linear,
    span: tracing::Span,
}

impl ModernBertClassificationHead {
    pub(crate) fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let n_classes = match &config.id2label {
            None => candle::bail!("`id2label` must be set for classifier models"),
            Some(id2label) => id2label.len(),
        };

        let dense_weight = vb
            .pp("head.dense")
            .get((config.hidden_size, config.hidden_size), "weight")?;
        let dense = Linear::new(
            dense_weight,
            None,
            Some(config.classifier_activation.clone()),
        );

        let norm = LayerNormNoBias::load(
            vb.pp("head.norm"),
            config.hidden_size,
            config.norm_eps as f32,
        )?;

        let classifier_weight = vb
            .pp("classifier")
            .get((n_classes, config.hidden_size), "weight")?;
        let classifier_bias = vb.pp("classifier").get(n_classes, "bias")?;
        let classifier = Linear::new(classifier_weight, Some(classifier_bias), None);

        Ok(Self {
            dense,
            norm,
            classifier,
            span: tracing::span!(tracing::Level::TRACE, "classifier"),
        })
    }
}

impl ClassificationHead for ModernBertClassificationHead {
    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        let hidden_states = hidden_states.unsqueeze(1)?;

        let hidden_states = self.dense.forward(&hidden_states)?;
        let hidden_states = self.norm.forward(&hidden_states, None)?;
        let hidden_states = self.classifier.forward(&hidden_states)?;

        let hidden_states = hidden_states.squeeze(1)?;

        Ok(hidden_states)
    }
}

pub struct ModernBertModel {
    embeddings: ModernBertEmbeddings,
    encoder: ModernBertEncoder,
    final_norm: LayerNormNoBias,
    pool: Pool,
    classifier: Option<Box<dyn ClassificationHead + Send>>,

    local_attention: usize,
    global_inv_freqs: Tensor,
    local_inv_freqs: Tensor,
    rotary_dim: usize,
    pad_token_id: u32,
    num_attention_heads: usize,

    device: Device,
    dtype: DType,

    span: tracing::Span,
}

impl ModernBertModel {
    pub fn load(vb: VarBuilder, config: &ModernBertConfig, model_type: ModelType) -> Result<Self> {
        let (pool, classifier) = match model_type {
            ModelType::Classifier => {
                let pool: Pool = config.classifier_pooling.clone().unwrap_or(Pool::Cls);

                let classifier: Box<dyn ClassificationHead + Send> =
                    Box::new(ModernBertClassificationHead::load(vb.clone(), config)?);

                (pool, Some(classifier))
            }
            ModelType::Embedding(pool) => {
                if pool == Pool::Splade {
                    candle::bail!("`splade` is not supported for ModernBert")
                }

                if pool == Pool::LastToken {
                    candle::bail!("`LastToken` is not supported for ModernBert")
                }

                (pool, None)
            }
        };

        let embeddings = ModernBertEmbeddings::load(vb.pp("model.embeddings"), config)
            .or_else(|_| ModernBertEmbeddings::load(vb.pp("embeddings"), config))?;
        let encoder = ModernBertEncoder::load(vb.pp("model.layers"), config)
            .or_else(|_| ModernBertEncoder::load(vb.pp("layers"), config))?;
        let final_norm = LayerNormNoBias::load(
            vb.pp("model.final_norm"),
            config.hidden_size,
            config.norm_eps as f32,
        )
        .or_else(|_| {
            LayerNormNoBias::load(
                vb.pp("final_norm"),
                config.hidden_size,
                config.norm_eps as f32,
            )
        })?;

        let attention_head_size = config.hidden_size / config.num_attention_heads;

        let global_inv_freqs = config.rotary_inv_freqs(vb.device(), false)?;
        let local_inv_freqs = config.rotary_inv_freqs(vb.device(), true)?;

        Ok(Self {
            embeddings,
            encoder,
            final_norm,
            pool,
            classifier,
            local_attention: config.local_attention,
            global_inv_freqs,
            local_inv_freqs,
            rotary_dim: attention_head_size,
            pad_token_id: config.pad_token_id as u32,
            num_attention_heads: config.num_attention_heads,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            span: tracing::span!(tracing::Level::TRACE, "model"),
        })
    }

    fn get_global_attention_mask(
        &self,
        attention_mask: Option<&Tensor>,
        input_shape: &(usize, usize),
    ) -> Result<Tensor> {
        let extended_attention_mask = if let Some(attention_mask) = attention_mask {
            attention_mask.squeeze(2)?
        } else {
            Tensor::ones(*input_shape, DType::F32, &self.device)?
        }
        .unsqueeze(1)?
        .unsqueeze(1)?;

        let (bs, seq_len) = *input_shape;
        let extended_attention_mask = extended_attention_mask.broadcast_as((
            bs,
            self.num_attention_heads,
            seq_len,
            seq_len,
        ))?;

        Ok(extended_attention_mask)
    }

    fn get_local_attention_mask(&self, attention_mask: &Tensor) -> Result<Tensor> {
        let dev = attention_mask.device();
        let attention_mask = attention_mask
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U8)?;

        let mask_shape = attention_mask.shape();
        let (_, _, seq_len, _) = mask_shape.dims4()?;

        let rows = Tensor::arange(0, seq_len as i64, attention_mask.device())?.unsqueeze(0)?;
        let rows = rows.broadcast_as((seq_len, seq_len))?;

        let distance = (&rows - &rows.t()?)?.abs()?;

        let window_size = (self.local_attention / 2) as i64;
        let window_mask = distance
            .le(window_size)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_as(mask_shape)?;

        let zero_tensor = Tensor::zeros_like(&attention_mask)?;
        let local_attention_mask = attention_mask.where_cond(&window_mask, &zero_tensor)?;
        let local_attention_mask = local_attention_mask.to_device(dev)?;

        Ok(local_attention_mask)
    }

    fn forward(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let _enter = self.span.enter();

        let batch_size = batch.len();
        let max_length = batch.max_length as usize;

        let shape = (batch_size, max_length);

        let (input_ids, input_lengths, position_ids, attention_mask) = if batch_size > 1 {
            let elems = batch_size * max_length;

            let mut input_ids = Vec::with_capacity(elems);
            let mut position_ids = Vec::with_capacity(elems);
            let mut attention_mask = Vec::with_capacity(elems);
            let mut input_lengths = Vec::with_capacity(batch_size);

            let mut masking = false;

            for i in 0..batch_size {
                let start = batch.cumulative_seq_lengths[i] as usize;
                let end = batch.cumulative_seq_lengths[i + 1] as usize;
                let seq_length = (end - start) as u32;
                input_lengths.push(seq_length as f32);

                for j in start..end {
                    input_ids.push(batch.input_ids[j]);
                    position_ids.push(batch.position_ids[j]);
                    attention_mask.push(1.0_f32);
                }

                let padding = batch.max_length - seq_length;
                if padding > 0 {
                    masking = true;
                    for _ in 0..padding {
                        input_ids.push(self.pad_token_id);
                        position_ids.push(0);
                        attention_mask.push(0.0_f32);
                    }
                }
            }

            let attention_mask = match masking {
                true => {
                    let attention_mask = Tensor::from_vec(
                        attention_mask,
                        (batch_size, max_length, 1),
                        &self.device,
                    )?
                    .to_dtype(self.dtype)?;

                    Some(attention_mask)
                }
                false => None,
            };

            (input_ids, input_lengths, position_ids, attention_mask)
        } else {
            (
                batch.input_ids,
                vec![max_length as f32],
                batch.position_ids,
                None,
            )
        };

        let input_ids = Tensor::from_vec(input_ids, shape, &self.device)?;
        let position_ids = Tensor::from_vec(position_ids, batch_size * max_length, &self.device)?;
        let mut input_lengths =
            Tensor::from_vec(input_lengths, (batch_size, 1), &self.device)?.to_dtype(self.dtype)?;

        let global_attention_mask = self
            .get_global_attention_mask(attention_mask.as_ref(), &shape)?
            .to_dtype(self.dtype)?;
        let local_attention_mask = self
            .get_local_attention_mask(&global_attention_mask)?
            .to_dtype(self.dtype)?;

        let min_value = match self.dtype {
            DType::F32 => f32::MIN as f64,
            _ => -65504.0, // f16 minimum value
        };

        let global_attention_mask = ((1.0 - global_attention_mask)? * min_value)?;
        let local_attention_mask = ((1.0 - local_attention_mask)? * min_value)?;

        let global_rotary_cache =
            get_cos_sin(max_length, &self.global_inv_freqs, self.dtype, true)?;
        let local_rotary_cache = get_cos_sin(max_length, &self.local_inv_freqs, self.dtype, true)?;

        let global_rotary_cache = (
            global_rotary_cache
                .0
                .index_select(&position_ids, 0)?
                .reshape((batch_size, 1, max_length, self.rotary_dim))?,
            global_rotary_cache
                .1
                .index_select(&position_ids, 0)?
                .reshape((batch_size, 1, max_length, self.rotary_dim))?,
        );

        let local_rotary_cache = (
            local_rotary_cache
                .0
                .index_select(&position_ids, 0)?
                .reshape((batch_size, 1, max_length, self.rotary_dim))?,
            local_rotary_cache
                .1
                .index_select(&position_ids, 0)?
                .reshape((batch_size, 1, max_length, self.rotary_dim))?,
        );

        let hidden_states = self.embeddings.forward(&input_ids)?;

        let hidden_states = self.encoder.forward(
            &hidden_states,
            &global_attention_mask,
            &local_attention_mask,
            &global_rotary_cache,
            &local_rotary_cache,
        )?;
        let outputs = self.final_norm.forward(&hidden_states, None)?;

        let has_pooling_requests = !batch.pooled_indices.is_empty();
        let has_raw_requests = !batch.raw_indices.is_empty();

        let pooled_embeddings = if has_pooling_requests {
            let pooled_indices_length = batch.pooled_indices.len();
            let mut outputs = outputs.clone();

            let pooled_indices = if has_raw_requests {
                let pooled_indices =
                    Tensor::from_vec(batch.pooled_indices, pooled_indices_length, &self.device)?;

                outputs = outputs.index_select(&pooled_indices, 0)?;
                input_lengths = input_lengths.index_select(&pooled_indices, 0)?;
                Some(pooled_indices)
            } else {
                None
            };

            let pooled_embeddings = match self.pool {
                Pool::Cls => outputs.i((.., 0))?,
                Pool::LastToken | Pool::Splade => unreachable!(),
                Pool::Mean => {
                    if let Some(ref attention_mask) = attention_mask {
                        let mut attention_mask = attention_mask.clone();

                        if let Some(pooled_indices) = pooled_indices {
                            attention_mask = attention_mask.index_select(&pooled_indices, 0)?;
                        };

                        outputs = outputs.broadcast_mul(&attention_mask)?;
                    }

                    (outputs.sum(1)?.broadcast_div(&input_lengths))?
                }
            };
            Some(pooled_embeddings)
        } else {
            None
        };

        let raw_embeddings = if has_raw_requests {
            let (b, l, h) = outputs.shape().dims3()?;
            let outputs = outputs.reshape((b * l, h))?;

            // We need to remove the padding tokens only if batch_size > 1 and there are some
            // member of the batch that require pooling
            // or if batch_size > 1 and the members of the batch have different lengths
            if (attention_mask.is_some() || has_pooling_requests) && batch_size > 1 {
                let mut final_indices: Vec<u32> = Vec::with_capacity(batch_size * max_length);

                for i in batch.raw_indices.into_iter() {
                    let start = i * batch.max_length;
                    let i = i as usize;
                    let length =
                        batch.cumulative_seq_lengths[i + 1] - batch.cumulative_seq_lengths[i];

                    for j in start..start + length {
                        // Add indices for the tokens of this specific member of the batch
                        final_indices.push(j);
                    }
                }

                let final_indices_length = final_indices.len();
                let final_indices =
                    Tensor::from_vec(final_indices, final_indices_length, &self.device)?;

                // Select the tokens with final indices
                Some(outputs.index_select(&final_indices, 0)?)
            } else {
                Some(outputs)
            }
        } else {
            None
        };

        Ok((pooled_embeddings, raw_embeddings))
    }
}

impl Model for ModernBertModel {
    fn is_padded(&self) -> bool {
        true
    }

    fn embed(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        self.forward(batch)
    }

    fn predict(&self, batch: Batch) -> Result<Tensor> {
        match &self.classifier {
            None => candle::bail!("`predict` is not implemented for this model"),
            Some(classifier) => {
                let (pooled_embeddings, _raw_embeddings) = self.forward(batch)?;
                let pooled_embeddings =
                    pooled_embeddings.expect("pooled_embeddings is empty. This is a bug.");
                classifier.forward(&pooled_embeddings)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only hidden_size, intermediate_size, and hidden_activation affect the MLP
    // path. The remaining fields are valid values needed to build the config.
    fn cpu_test_config() -> ModernBertConfig {
        ModernBertConfig {
            vocab_size: 1,
            hidden_size: 2,
            intermediate_size: 2,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            hidden_activation: HiddenAct::Gelu,
            max_position_embeddings: 2,
            initializer_range: 0.02,
            initializer_cutoff_factor: 3.0,
            norm_eps: 1e-5,
            norm_bias: false,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            cls_token_id: 0,
            sep_token_id: 0,
            global_rope_theta: Some(10_000.0),
            attention_bias: false,
            attention_dropout: 0.0,
            global_attn_every_n_layers: Some(1),
            layer_types: None,
            local_attention: 128,
            local_rope_theta: Some(10_000.0),
            rope_parameters: None,
            embedding_dropout: None,
            mlp_bias: None,
            mlp_dropout: None,
            decoder_bias: None,
            classifier_pooling: None,
            classifier_dropout: None,
            classifier_bias: None,
            classifier_activation: HiddenAct::Gelu,
            deterministic_flash_attn: None,
            sparse_prediction: None,
            sparse_pred_ignore_index: None,
            reference_compile: None,
            id2label: None,
        }
    }

    #[test]
    fn modernbert_uses_native_rope_and_attention_pattern() -> Result<()> {
        let mut config = cpu_test_config();
        config.hidden_size = 8;
        config.num_hidden_layers = 3;
        config.global_rope_theta = Some(80_000.0);
        config.local_rope_theta = Some(5_000.0);
        config.global_attn_every_n_layers = Some(2);
        let device = Device::Cpu;

        let legacy_global = config.rotary_inv_freqs(&device, false)?.to_vec2::<f32>()?;
        let legacy_local = config.rotary_inv_freqs(&device, true)?.to_vec2::<f32>()?;
        assert!(config.use_local_attention(1)?);
        assert!(!config.use_local_attention(2)?);

        config.layer_types =
            serde_json::from_str(r#"["full_attention", "full_attention", "sliding_attention"]"#)
                .unwrap();
        config.rope_parameters = serde_json::from_str(
            r#"{
                "full_attention": {"rope_type": "default", "rope_theta": 80000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 5000.0}
            }"#,
        )
        .unwrap();
        config.global_rope_theta = None;
        config.local_rope_theta = None;

        assert!(!config.use_local_attention(1)?);
        assert!(config.use_local_attention(2)?);
        assert_eq!(
            config.rotary_inv_freqs(&device, false)?.to_vec2::<f32>()?,
            legacy_global
        );
        assert_eq!(
            config.rotary_inv_freqs(&device, true)?.to_vec2::<f32>()?,
            legacy_local
        );
        Ok(())
    }

    // Transformers saves `id2label` but not `num_labels` in the `config.json`
    #[test]
    fn modernbert_classifier_has_one_output_per_label() -> Result<()> {
        let config: ModernBertConfig = serde_json::from_str(
            r#"{
                "vocab_size": 1, "hidden_size": 2, "intermediate_size": 2, "num_hidden_layers": 1,
                "num_attention_heads": 1, "hidden_activation": "gelu", "max_position_embeddings": 2,
                "initializer_range": 0.02, "initializer_cutoff_factor": 2.0, "norm_eps": 1e-05,
                "norm_bias": false, "pad_token_id": 0, "eos_token_id": 0, "bos_token_id": 0,
                "cls_token_id": 0, "sep_token_id": 0, "attention_bias": false,
                "attention_dropout": 0.0, "local_attention": 128, "classifier_activation": "relu",
                "id2label": {"0": "negative", "1": "neutral", "2": "positive"}
            }"#,
        )
        .unwrap();

        let device = &Device::Cpu;
        let vb = VarBuilder::from_tensors(
            HashMap::from([
                (
                    "head.dense.weight".to_string(),
                    Tensor::eye(2, DType::F32, device)?,
                ),
                (
                    "head.norm.weight".to_string(),
                    Tensor::ones(2, DType::F32, device)?,
                ),
                (
                    "classifier.weight".to_string(),
                    Tensor::from_slice(&[1f32, 0., 0., 1., 1., 1.], (3, 2), device)?,
                ),
                (
                    "classifier.bias".to_string(),
                    Tensor::from_slice(&[0f32, 0., 5.], 3, device)?,
                ),
            ]),
            DType::F32,
            device,
        );
        let classifier = ModernBertClassificationHead::load(vb, &config)?;

        // The layer norm maps `[1, 3]` to `[-1, 1]`
        let hidden_states = Tensor::from_slice(&[1f32, 3., 3., 1.], (2, 2), device)?;
        let scores = classifier.forward(&hidden_states)?.to_vec2::<f32>()?;

        let expected = [[-1f32, 1., 5.], [1., -1., 5.]];
        assert_eq!(scores.len(), expected.len());
        for (scores, expected) in scores.iter().zip(expected) {
            assert_eq!(scores.len(), expected.len());
            for (score, expected) in scores.iter().zip(expected) {
                assert!((score - expected).abs() < 1e-4, "{score} != {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_modernbert_uses_unsplit_gelu_projection() -> Result<()> {
        let mlp = ModernBertMLP::load(
            VarBuilder::zeros(DType::F32, &Device::Cpu),
            &cpu_test_config(),
        )?;

        // The Wi split is a CUDA optimization. CPU must keep the original
        // full-width projection followed by the separate GELU path.
        assert!(mlp.gate.is_none());
        assert_eq!(mlp.activation, HiddenAct::Gelu);
        Ok(())
    }

    #[test]
    fn modernbert_split_mlp_matches_unsplit_mlp() -> Result<()> {
        let device = Device::Cpu;
        let wi_weight = Tensor::from_slice(
            &[
                0.2f32, -0.3, 0.4, 0.5, // GELU projection
                -0.6, 0.7, 0.8, -0.9, // gate projection
            ],
            (4, 2),
            &device,
        )?;
        let wo_weight = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 1.0], (2, 2), &device)?;
        let hidden_states = Tensor::from_slice(&[0.1f32, -0.2, 0.3, 0.4], (2, 2), &device)?;

        let unsplit = ModernBertMLP {
            wi: Linear::new(wi_weight.clone(), None, None),
            gate: None,
            wo: Linear::new(wo_weight.clone(), None, None),
            activation: HiddenAct::Gelu,
            intermediate_size: 2,
            span: tracing::span!(tracing::Level::TRACE, "mlp"),
        };
        let split = ModernBertMLP {
            wi: Linear::new(wi_weight.narrow(0, 0, 2)?, None, None),
            gate: Some(Linear::new(wi_weight.narrow(0, 2, 2)?, None, None)),
            wo: Linear::new(wo_weight, None, None),
            activation: HiddenAct::Gelu,
            intermediate_size: 2,
            span: tracing::span!(tracing::Level::TRACE, "mlp"),
        };

        let expected = unsplit.forward(&hidden_states)?.to_vec2::<f32>()?;
        let actual = split.forward(&hidden_states)?.to_vec2::<f32>()?;

        for (expected_row, actual_row) in expected.iter().zip(actual.iter()) {
            for (expected, actual) in expected_row.iter().zip(actual_row.iter()) {
                assert!((expected - actual).abs() < 1e-6);
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_attention_mask_tests {
    use super::*;

    #[test]
    fn cuda_attention_preserves_padding_and_local_masks() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        assert!(get_cublas_lt_wrapper().is_some());
        let run = |device: &Device, mask: &[f32]| -> Result<Tensor> {
            let identity = Tensor::eye(8, DType::F32, device)?;
            // Zero queries/keys and symmetric values isolate mask semantics from TF32 rounding.
            let zero = Tensor::zeros((8, 8), DType::F32, device)?;
            let attention = ModernBertAttention {
                wqkv: Linear::new(Tensor::cat(&[&zero, &zero, &identity], 0)?, None, None),
                wo: Linear::new(identity, None, None),
                num_attention_heads: 2,
                attention_head_size: 4,
                softmax_scale: 0.5,
                span: tracing::Span::none(),
            };
            let input = Tensor::from_slice(
                &[
                    -1.0f32, 2.0, -3.0, 4.0, -0.5, 0.25, -0.75, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, -2.0, 3.0, -4.0, 0.5, -0.25, 0.75, -1.5,
                ],
                (1, 3, 8),
                device,
            )?;
            let mask = Tensor::from_slice(mask, (1, 2, 3, 3), device)?;
            let original = mask.flatten_all()?.to_vec1::<f32>()?;
            let rotary = (
                Tensor::ones((1, 1, 3, 4), DType::F32, device)?,
                Tensor::zeros((1, 1, 3, 4), DType::F32, device)?,
            );
            let result = attention.forward(&input, &mask, &rotary)?;
            assert_eq!(original, mask.flatten_all()?.to_vec1::<f32>()?);
            Ok(result)
        };
        for (name, one_head) in [
            (
                "padding",
                [0.0, 0.0, -10000.0, 0.0, 0.0, -10000.0, 0.0, 0.0, -10000.0],
            ),
            (
                "local",
                [0.0, 0.0, -10000.0, 0.0, 0.0, 0.0, -10000.0, 0.0, 0.0],
            ),
        ] {
            let mask = [one_head, one_head].concat();
            let expected = run(&Device::Cpu, &mask)?.to_device(&cuda)?;
            let actual = run(&cuda, &mask)?;
            let error = (&actual - &expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            println!("{name} attention maximum error: {error}");
            assert!(error < 1e-5, "{name} attention disagrees with CPU: {error}");
        }
        Ok(())
    }
}
