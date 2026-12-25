/// Payload tokenization logic
use crate::TextEmbeddingsError;
use std::collections::HashMap;
use tokenizers::tokenizer::Tokenizer;
pub use tokenizers::Encoding as RawEncoding;
use tokenizers::{TruncationDirection, TruncationParams, TruncationStrategy};
use tokio::sync::oneshot;
use tracing::{instrument, Span};

static MAX_CHAR_MULTIPLIER: usize = 250;

/// Validation
#[derive(Debug, Clone)]
pub struct Tokenization {
    /// Channel to communicate with the background tokenization task
    sender: async_channel::Sender<TokenizerRequest>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub struct SimpleToken {
    pub id: u32,
    pub text: String,
    pub special: bool,
    pub start: Option<usize>,
    pub stop: Option<usize>,
}

impl Tokenization {
    pub fn new(
        workers: usize,
        tokenizer: Tokenizer,
        max_input_length: usize,
        position_offset: usize,
        default_prompt: Option<String>,
        prompts: Option<HashMap<String, String>>,
    ) -> Self {
        tracing::info!("Starting {workers} tokenization workers");

        // Create channel
        let (sender, receiver) = async_channel::bounded(workers * 4);

        // Spawn a background thread that creates all workers
        // since tokenizer.clone() require 0.2s.
        std::thread::spawn(move || {
            for _ in 0..workers {
                let tokenizer_clone = tokenizer.clone();
                let receiver_clone = receiver.clone();
                let default_prompt_clone = default_prompt.clone();
                let prompts_clone = prompts.clone();
                std::thread::spawn(move || {
                    tokenizer_worker(
                        tokenizer_clone,
                        max_input_length,
                        position_offset,
                        default_prompt_clone,
                        prompts_clone,
                        receiver_clone,
                    )
                });
            }
        });

        Self { sender }
    }

    #[instrument(skip_all)]
    pub async fn encode(
        &self,
        inputs: EncodingInput,
        truncate: bool,
        truncation_direction: TruncationDirection,
        prompt_name: Option<String>,
    ) -> Result<ValidEncoding, TextEmbeddingsError> {
        // Check if inputs is empty
        if inputs.is_empty() {
            return Err(TextEmbeddingsError::Empty(
                "`inputs` cannot be empty".to_string(),
            ));
        }

        // Create response channel
        let (response_sender, response_receiver) = oneshot::channel();
        // Send request to the background validation task
        // Unwrap is safe here
        self.sender
            .send(TokenizerRequest::Encode(
                inputs,
                truncate,
                truncation_direction,
                prompt_name,
                response_sender,
                Span::current(),
            ))
            .await
            .expect("Tokenization background task dropped the receiver. This is a bug.");

        // Await on response channel
        // Unwrap is safe here
        response_receiver.await.expect("Tokenization background task dropped the sender without sending a response. This is a bug.")
    }

    #[instrument(skip_all)]
    pub async fn tokenize(
        &self,
        inputs: EncodingInput,
        add_special_tokens: bool,
        prompt_name: Option<String>,
    ) -> Result<(Option<String>, RawEncoding), TextEmbeddingsError> {
        // Check if inputs is empty
        if inputs.is_empty() {
            return Err(TextEmbeddingsError::Empty(
                "`inputs` cannot be empty".to_string(),
            ));
        }

        // Create response channel
        let (response_sender, response_receiver) = oneshot::channel();
        // Send request to the background validation task
        // Unwrap is safe here
        self.sender
            .send(TokenizerRequest::Tokenize(
                inputs,
                add_special_tokens,
                prompt_name,
                response_sender,
                Span::current(),
            ))
            .await
            .expect("Tokenization background task dropped the receiver. This is a bug.");

        // Await on response channel
        // Unwrap is safe here
        response_receiver.await.expect("Tokenization background task dropped the sender without sending a response. This is a bug.")
    }

    #[instrument(skip_all)]
    pub async fn decode(
        &self,
        ids: Vec<u32>,
        skip_special_tokens: bool,
    ) -> Result<String, TextEmbeddingsError> {
        // Check if input_ids is empty
        if ids.is_empty() {
            return Err(TextEmbeddingsError::Empty(
                "`input_ids` cannot be empty".to_string(),
            ));
        }

        // Create response channel
        let (response_sender, response_receiver) = oneshot::channel();
        // Send request to the background validation task
        // Unwrap is safe here
        self.sender
            .send(TokenizerRequest::Decode(
                ids,
                skip_special_tokens,
                response_sender,
                Span::current(),
            ))
            .await
            .expect("Tokenization background task dropped the receiver. This is a bug.");

        // Await on response channel
        // Unwrap is safe here
        response_receiver.await.expect("Tokenization background task dropped the sender without sending a response. This is a bug.")
    }
}

/// Start tokenization workers
fn tokenizer_worker(
    mut tokenizer: Tokenizer,
    max_input_length: usize,
    position_offset: usize,
    default_prompt: Option<String>,
    prompts: Option<HashMap<String, String>>,
    receiver: async_channel::Receiver<TokenizerRequest>,
) {
    // Loop over requests
    while let Ok(request) = receiver.recv_blocking() {
        match request {
            TokenizerRequest::Encode(
                inputs,
                truncate,
                truncation_direction,
                prompt_name,
                response_tx,
                parent_span,
            ) => {
                parent_span.in_scope(|| {
                    if !response_tx.is_closed() {
                        let default_prompt_clone = match prompt_name {
                            None => default_prompt.clone(),
                            Some(_) => None,
                        };

                        // It's possible that the user dropped its request resulting in a send error.
                        // We just discard the error
                        let _ = response_tx.send(encode_input(
                            inputs,
                            truncate,
                            truncation_direction,
                            max_input_length,
                            position_offset,
                            default_prompt_clone,
                            prompt_name,
                            prompts.as_ref(),
                            &mut tokenizer,
                        ));
                    }
                })
            }
            TokenizerRequest::Tokenize(
                inputs,
                add_special_tokens,
                prompt_name,
                response_tx,
                parent_span,
            ) => {
                parent_span.in_scope(|| {
                    if !response_tx.is_closed() {
                        let default_prompt_clone = match prompt_name {
                            None => default_prompt.clone(),
                            Some(_) => None,
                        };

                        // It's possible that the user dropped its request resulting in a send error.
                        // We just discard the error
                        let _ = response_tx.send(tokenize_input(
                            inputs,
                            add_special_tokens,
                            max_input_length,
                            None,
                            default_prompt_clone,
                            prompt_name,
                            prompts.as_ref(),
                            &mut tokenizer,
                        ));
                    }
                })
            }
            TokenizerRequest::Decode(ids, skip_special_tokens, response_tx, parent_span) => {
                parent_span.in_scope(|| {
                    if !response_tx.is_closed() {
                        // It's possible that the user dropped its request resulting in a send error.
                        // We just discard the error
                        let _ =
                            response_tx.send(decode_ids(ids, skip_special_tokens, &mut tokenizer));
                    }
                })
            }
        }
    }
}

fn decode_ids(
    ids: Vec<u32>,
    skip_special_tokens: bool,
    tokenizer: &mut Tokenizer,
) -> Result<String, TextEmbeddingsError> {
    Ok(tokenizer
        .with_truncation(None)?
        .decode(&ids, skip_special_tokens)?)
}

fn prepare_pre_prompt(
    default_prompt: Option<String>,
    prompt_name: Option<String>,
    prompts: Option<&HashMap<String, String>>,
) -> Result<Option<String>, TextEmbeddingsError> {
    let pre_prompt = if let Some(prompt_name) = prompt_name.as_ref() {
        match prompts {
            None => {
                return Err(TextEmbeddingsError::Validation(format!("`default-prompt-name` is set to `{prompt_name}` but no prompts were found in the Sentence Transformers configuration")));
            }
            Some(prompts) if !prompts.contains_key(prompt_name) => {
                return Err(TextEmbeddingsError::Validation(format!("`default-prompt-name` is set to `{prompt_name}` but it was not found in the Sentence Transformers prompts. Available prompts: {:?}", prompts.keys())));
            }
            Some(prompts) => prompts.get(prompt_name).cloned(),
        }
    } else {
        default_prompt
    };
    Ok(pre_prompt)
}

#[allow(clippy::too_many_arguments)]
fn tokenize_input(
    mut inputs: EncodingInput,
    add_special_tokens: bool,
    max_input_length: usize,
    truncate_params: Option<TruncationParams>,
    default_prompt: Option<String>,
    prompt_name: Option<String>,
    prompts: Option<&HashMap<String, String>>,
    tokenizer: &mut Tokenizer,
) -> Result<(Option<String>, RawEncoding), TextEmbeddingsError> {
    let pre_prompt = prepare_pre_prompt(default_prompt, prompt_name, prompts)?;

    let input_chars = inputs.count_chars();
    let limit = max_input_length * MAX_CHAR_MULTIPLIER;
    if input_chars > limit {
        match truncate_params.as_ref() {
            None => {
                return Err(TextEmbeddingsError::Validation(format!(
                    "`inputs` must have less than {limit} characters. Given: {input_chars}"
                )));
            }
            Some(truncate_params) => inputs.apply_limit(limit, truncate_params.direction),
        }
    }

    let encoding = match inputs {
        // encode input
        EncodingInput::Single(s) => {
            let s = if let Some(mut pre_prompt) = pre_prompt {
                pre_prompt.push_str(&s);
                pre_prompt
            } else {
                s
            };

            let encoding = tokenizer
                .with_truncation(truncate_params)?
                .encode::<&str>(&s, add_special_tokens)?;

            (Some(s), encoding)
        }
        EncodingInput::Dual(s1, s2) => {
            if pre_prompt.is_some() {
                return Err(TextEmbeddingsError::Validation(
                    "`prompt_name` cannot be set with dual inputs".to_string(),
                ));
            }

            (
                None,
                tokenizer
                    .with_truncation(truncate_params)?
                    .encode::<(String, String)>((s1, s2), add_special_tokens)?,
            )
        }
        EncodingInput::Framed {
            prefix,
            head,
            document,
            suffix,
        } => {
            if pre_prompt.is_some() {
                return Err(TextEmbeddingsError::Validation(
                    "`prompt_name` cannot be set with framed inputs".to_string(),
                ));
            }

            // The framing is tokenized on its own and never truncated; the document gets
            // whatever budget is left. Special tokens in the framing (`<|im_start|>`...) are
            // added tokens, so they are recognized without the post-processor; the
            // post-processor itself is not applied, as the framing is the whole template.
            let prefix_encoding = tokenizer
                .with_truncation(None)?
                .encode::<&str>(&prefix, false)?;
            let head_encoding = tokenizer.encode::<&str>(&head, false)?;
            let suffix_encoding = tokenizer.encode::<&str>(&suffix, false)?;
            let framing = prefix_encoding.len() + head_encoding.len() + suffix_encoding.len();

            let document_encoding = match truncate_params {
                Some(params) => {
                    let budget = params.max_length.saturating_sub(framing);
                    if budget == 0 {
                        return Err(TextEmbeddingsError::Validation(format!(
                            "the prompt framing (instruction and query) takes {framing} tokens, \
                             leaving no room for the document within {} tokens",
                            params.max_length
                        )));
                    }
                    tokenizer
                        .with_truncation(Some(TruncationParams {
                            max_length: budget,
                            ..params
                        }))?
                        .encode::<&str>(&document, false)?
                }
                None => tokenizer
                    .with_truncation(None)?
                    .encode::<&str>(&document, false)?,
            };

            (
                None,
                RawEncoding::merge(
                    vec![
                        prefix_encoding,
                        head_encoding,
                        document_encoding,
                        suffix_encoding,
                    ],
                    false,
                ),
            )
        }
        // input is encoded -> convert to tokenizers Encoding
        EncodingInput::Ids(ids) => {
            if let Some(mut pre_prompt) = pre_prompt {
                let text = tokenizer.decode(&ids, true)?;
                pre_prompt.push_str(&text);

                let encoding = tokenizer
                    .with_truncation(truncate_params)?
                    .encode::<&str>(&pre_prompt, true)?;

                (Some(pre_prompt), encoding)
            } else {
                let text = tokenizer.decode(&ids, false)?;

                let encoding = tokenizer
                    .with_truncation(truncate_params)?
                    .encode::<&str>(&text, false)?;

                (Some(text), encoding)
            }
        }
    };
    Ok(encoding)
}

/// Get input length and optionally truncate it
#[allow(clippy::too_many_arguments)]
fn encode_input(
    inputs: EncodingInput,
    truncate: bool,
    truncation_direction: TruncationDirection,
    max_input_length: usize,
    position_offset: usize,
    default_prompt: Option<String>,
    prompt_name: Option<String>,
    prompts: Option<&HashMap<String, String>>,
    tokenizer: &mut Tokenizer,
) -> Result<ValidEncoding, TextEmbeddingsError> {
    // Default truncation params
    let truncate_params = truncate.then_some(TruncationParams {
        direction: truncation_direction,
        max_length: max_input_length,
        strategy: TruncationStrategy::LongestFirst,
        stride: 0,
    });

    let (_, encoding) = tokenize_input(
        inputs,
        true,
        max_input_length,
        truncate_params,
        default_prompt,
        prompt_name,
        prompts,
        tokenizer,
    )?;
    let seq_len = encoding.len();

    if seq_len > max_input_length {
        return Err(TextEmbeddingsError::Validation(format!(
            "`inputs` must have less than {max_input_length} tokens. Given: {seq_len}"
        )));
    }
    let histogram = metrics::histogram!("te_request_input_length");
    histogram.record(seq_len as f64);
    Ok(ValidEncoding {
        input_ids: encoding.get_ids().to_vec(),
        token_type_ids: encoding.get_type_ids().to_vec(),
        position_ids: (position_offset as u32..(seq_len + position_offset) as u32)
            .collect::<Vec<_>>(),
    })
}

#[derive(Debug)]
pub struct ValidEncoding {
    pub input_ids: Vec<u32>,
    pub token_type_ids: Vec<u32>,
    pub position_ids: Vec<u32>,
}

#[derive(Debug)]
pub enum EncodingInput {
    Single(String),
    Dual(String, String),
    Ids(Vec<u32>),
    /// A prompt whose framing must survive truncation: `prefix`, `head` and `suffix` are
    /// tokenized as they are and only `document` is ever truncated, so a long document can
    /// never push the scoring position (the suffix) or the query (the head) out of the
    /// window. This is how the Qwen3-Reranker reference tokenizes: prefix tokens, body
    /// tokens cut to the remaining budget, suffix tokens.
    Framed {
        prefix: String,
        head: String,
        document: String,
        suffix: String,
    },
}

impl EncodingInput {
    fn is_empty(&self) -> bool {
        match self {
            EncodingInput::Single(s) => s.is_empty(),
            EncodingInput::Dual(s1, s2) => s1.is_empty() && s2.is_empty(),
            EncodingInput::Ids(v) => v.is_empty(),
            EncodingInput::Framed { head, document, .. } => head.is_empty() && document.is_empty(),
        }
    }

    fn count_chars(&self) -> usize {
        match self {
            EncodingInput::Single(s) => s.chars().count(),
            EncodingInput::Dual(s1, s2) => s1.chars().count() + s2.chars().count(),
            EncodingInput::Ids(v) => v.len(),
            EncodingInput::Framed {
                prefix,
                head,
                document,
                suffix,
            } => {
                prefix.chars().count()
                    + head.chars().count()
                    + document.chars().count()
                    + suffix.chars().count()
            }
        }
    }

    /// Keep at most `limit` characters, on the side kept by `direction`
    fn apply_limit(&mut self, limit: usize, direction: TruncationDirection) {
        let truncate_string = |s: &mut String, limit: usize| match direction {
            TruncationDirection::Right => {
                if let Some((end, _)) = s.char_indices().nth(limit) {
                    s.truncate(end);
                }
            }
            TruncationDirection::Left => {
                let num_chars = s.chars().count();
                if num_chars > limit {
                    if let Some((start, _)) = s.char_indices().nth(num_chars - limit) {
                        s.drain(..start);
                    }
                }
            }
        };

        match self {
            EncodingInput::Single(s) => {
                truncate_string(s, limit);
            }
            EncodingInput::Dual(s1, s2) => {
                let first_limit = (limit / 2).max(limit.saturating_sub(s2.chars().count()));
                truncate_string(s1, first_limit);
                truncate_string(s2, limit - s1.chars().count());
            }
            EncodingInput::Ids(_) => {}
            EncodingInput::Framed {
                prefix,
                head,
                document,
                suffix,
            } => {
                // Only the document gives way; the framing is part of the prompt.
                let framing = prefix.len() + head.len() + suffix.len();
                truncate_string(document, limit.saturating_sub(framing));
            }
        }
    }
}

impl From<String> for EncodingInput {
    fn from(value: String) -> Self {
        Self::Single(value)
    }
}

impl From<(String, String)> for EncodingInput {
    fn from(value: (String, String)) -> Self {
        Self::Dual(value.0, value.1)
    }
}

enum TokenizerRequest {
    Encode(
        EncodingInput,
        bool,
        TruncationDirection,
        Option<String>,
        oneshot::Sender<Result<ValidEncoding, TextEmbeddingsError>>,
        Span,
    ),
    Tokenize(
        EncodingInput,
        bool,
        Option<String>,
        oneshot::Sender<Result<(Option<String>, RawEncoding), TextEmbeddingsError>>,
        Span,
    ),
    Decode(
        Vec<u32>,
        bool,
        oneshot::Sender<Result<String, TextEmbeddingsError>>,
        Span,
    ),
}

pub fn into_tokens(encoding: tokenizers::Encoding, input: &str) -> Vec<SimpleToken> {
    encoding
        .get_ids()
        .iter()
        .zip(encoding.get_offsets())
        .zip(encoding.get_special_tokens_mask())
        .zip(encoding.get_tokens())
        .map(|(((&id, &(start, stop)), special), token)| {
            let special = *special == 1;
            match special {
                true => SimpleToken {
                    id,
                    text: token.clone(),
                    special,
                    start: None,
                    stop: None,
                },
                false => {
                    let text: Vec<u8> = input.bytes().skip(start).take(stop - start).collect();
                    let text: String = String::from_utf8_lossy(&text).to_string();
                    SimpleToken {
                        id,
                        text,
                        special,
                        start: Some(start),
                        stop: Some(stop),
                    }
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hf_hub::api::sync::ApiBuilder;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    #[test]
    fn apply_limit_keeps_truncation_side() {
        let mut input = EncodingInput::Single("ééabcdé".to_string());
        input.apply_limit(3, TruncationDirection::Right);
        assert!(matches!(input, EncodingInput::Single(s) if s == "ééa"));

        let mut input = EncodingInput::Single("ééabcdé".to_string());
        input.apply_limit(3, TruncationDirection::Left);
        assert!(matches!(input, EncodingInput::Single(s) if s == "cdé"));

        let mut input = EncodingInput::Dual("abcdé".to_string(), "éabcd".to_string());
        input.apply_limit(4, TruncationDirection::Left);
        assert!(matches!(input, EncodingInput::Dual(s1, s2) if s1 == "dé" && s2 == "cd"));
    }

    #[test]
    fn left_truncation_of_long_input_keeps_the_end() {
        let vocab = [
            ("a".to_string(), 0),
            ("b".to_string(), 1),
            ("[UNK]".to_string(), 2),
        ];
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));

        // Longer than `max_input_length * MAX_CHAR_MULTIPLIER` characters, so the
        // input is cut before tokenization
        let max_input_length = 4;
        let text = format!(
            "{}b b b b",
            "a ".repeat(max_input_length * MAX_CHAR_MULTIPLIER)
        );

        let encode = |direction, tokenizer: &mut Tokenizer| {
            encode_input(
                text.clone().into(),
                true,
                direction,
                max_input_length,
                0,
                None,
                None,
                None,
                tokenizer,
            )
            .unwrap()
            .input_ids
        };
        assert_eq!(
            encode(TruncationDirection::Right, &mut tokenizer),
            vec![0; 4]
        );
        assert_eq!(
            encode(TruncationDirection::Left, &mut tokenizer),
            vec![1; 4]
        );
    }

    #[test]
    fn long_pair_uses_the_shorter_inputs_unused_character_budget() {
        let model = WordLevel::builder()
            .vocab(
                [("a".to_string(), 0), ("b".to_string(), 1)]
                    .into_iter()
                    .collect(),
            )
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        let document = format!("{}b b{}", " ".repeat(750), " ".repeat(750));

        for direction in [TruncationDirection::Left, TruncationDirection::Right] {
            for (first, second, expected) in [
                ("a".to_string(), document.clone(), vec![0, 1, 1]),
                (document.clone(), "a".to_string(), vec![1, 1, 0]),
                (String::new(), document.clone(), vec![1, 1]),
                (document.clone(), String::new(), vec![1, 1]),
            ] {
                let encoding = encode_input(
                    EncodingInput::Dual(first, second),
                    true,
                    direction,
                    4,
                    0,
                    None,
                    None,
                    None,
                    &mut tokenizer,
                )
                .unwrap();
                assert_eq!(encoding.input_ids, expected);
            }
        }
    }

    #[test]
    fn tokenizer() {
        let api = ApiBuilder::from_env().build().unwrap();
        let filename = api
            .model("BAAI/bge-m3".to_string())
            .get("tokenizer.json")
            .unwrap();
        let string = "这是一个文本向量化的测试句子";
        let tokenizer = Tokenizer::from_file(filename).unwrap();

        let encoded = tokenizer.encode(string, true).unwrap();
        assert_eq!(
            encoded.get_offsets(),
            vec![
                (0, 0),
                (0, 3),
                (0, 12),
                (12, 18),
                (18, 21),
                (21, 24),
                (24, 30),
                (30, 36),
                (36, 39),
                (39, 42),
                (0, 0)
            ]
        );

        let tokens = into_tokens(encoded, string);
        assert_eq!(
            tokens,
            vec![
                SimpleToken {
                    id: 0,
                    text: "<s>".to_string(),
                    special: true,
                    start: None,
                    stop: None
                },
                SimpleToken {
                    id: 6,
                    text: "这".to_string(),
                    special: false,
                    start: Some(0),
                    stop: Some(3)
                },
                SimpleToken {
                    id: 100013,
                    text: "这是一个".to_string(),
                    special: false,
                    start: Some(0),
                    stop: Some(12)
                },
                SimpleToken {
                    id: 189061,
                    text: "文本".to_string(),
                    special: false,
                    start: Some(12),
                    stop: Some(18)
                },
                SimpleToken {
                    id: 2110,
                    text: "向".to_string(),
                    special: false,
                    start: Some(18),
                    stop: Some(21)
                },
                SimpleToken {
                    id: 3272,
                    text: "量".to_string(),
                    special: false,
                    start: Some(21),
                    stop: Some(24)
                },
                SimpleToken {
                    id: 41904,
                    text: "化的".to_string(),
                    special: false,
                    start: Some(24),
                    stop: Some(30)
                },
                SimpleToken {
                    id: 49125,
                    text: "测试".to_string(),
                    special: false,
                    start: Some(30),
                    stop: Some(36)
                },
                SimpleToken {
                    id: 27683,
                    text: "句".to_string(),
                    special: false,
                    start: Some(36),
                    stop: Some(39)
                },
                SimpleToken {
                    id: 1344,
                    text: "子".to_string(),
                    special: false,
                    start: Some(39),
                    stop: Some(42)
                },
                SimpleToken {
                    id: 2,
                    text: "</s>".to_string(),
                    special: true,
                    start: None,
                    stop: None
                }
            ]
        );
    }

    #[test]
    fn framed_input_truncates_only_the_document() {
        let vocab = [
            ("p".to_string(), 0),
            ("h".to_string(), 1),
            ("d".to_string(), 2),
            ("e".to_string(), 3),
            ("s".to_string(), 4),
            ("[UNK]".to_string(), 5),
        ];
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));

        // 5 framing tokens (2 prefix, 2 head, 1 suffix) and a 5-token document
        let encode = |truncate, direction, max_input_length, tokenizer: &mut Tokenizer| {
            encode_input(
                EncodingInput::Framed {
                    prefix: "p p".to_string(),
                    head: "h h".to_string(),
                    document: " d d d d e".to_string(),
                    suffix: "s".to_string(),
                },
                truncate,
                direction,
                max_input_length,
                0,
                None,
                None,
                None,
                tokenizer,
            )
            .map(|encoding| encoding.input_ids)
        };

        // Everything fits: the parts are concatenated in order
        assert_eq!(
            encode(true, TruncationDirection::Right, 10, &mut tokenizer).unwrap(),
            vec![0, 0, 1, 1, 2, 2, 2, 2, 3, 4]
        );

        // The document gets the 3 tokens the framing leaves, whatever the direction
        assert_eq!(
            encode(true, TruncationDirection::Right, 8, &mut tokenizer).unwrap(),
            vec![0, 0, 1, 1, 2, 2, 2, 4]
        );
        assert_eq!(
            encode(true, TruncationDirection::Left, 8, &mut tokenizer).unwrap(),
            vec![0, 0, 1, 1, 2, 2, 3, 4]
        );

        // The framing alone fills the window: nothing is left for the document
        let err = encode(true, TruncationDirection::Right, 5, &mut tokenizer).unwrap_err();
        assert!(
            matches!(&err, TextEmbeddingsError::Validation(m) if m.contains("leaving no room")),
            "{err:?}"
        );

        // Without truncation a too long input is still rejected
        assert!(matches!(
            encode(false, TruncationDirection::Right, 8, &mut tokenizer),
            Err(TextEmbeddingsError::Validation(_))
        ));
    }
}
