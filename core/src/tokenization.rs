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
    let validate_length = |seq_len| {
        if seq_len > max_input_length {
            return Err(TextEmbeddingsError::Validation(format!(
                "`inputs` must have less than {max_input_length} tokens. Given: {seq_len}"
            )));
        }
        Ok(())
    };

    let (input_ids, token_type_ids) = match inputs {
        // Decoding to text and encoding it again can change the supplied IDs.
        EncodingInput::Ids(mut ids) if default_prompt.is_none() && prompt_name.is_none() => {
            if truncate && ids.len() > max_input_length {
                match truncation_direction {
                    TruncationDirection::Right => ids.truncate(max_input_length),
                    TruncationDirection::Left => {
                        ids.drain(..ids.len() - max_input_length);
                    }
                }
            }
            validate_length(ids.len())?;
            if let Some(id) = ids.iter().find(|&&id| tokenizer.id_to_token(id).is_none()) {
                return Err(TextEmbeddingsError::Validation(format!(
                    "Token ID {id} is not in the tokenizer vocabulary"
                )));
            }
            let token_type_ids = vec![0; ids.len()];
            (ids, token_type_ids)
        }
        inputs => {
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
            validate_length(encoding.len())?;
            (
                encoding.get_ids().to_vec(),
                encoding.get_type_ids().to_vec(),
            )
        }
    };
    let seq_len = input_ids.len();
    let histogram = metrics::histogram!("te_request_input_length");
    histogram.record(seq_len as f64);
    Ok(ValidEncoding {
        input_ids,
        token_type_ids,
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
}

impl EncodingInput {
    fn is_empty(&self) -> bool {
        match self {
            EncodingInput::Single(s) => s.is_empty(),
            EncodingInput::Dual(s1, s2) => s1.is_empty() && s2.is_empty(),
            EncodingInput::Ids(v) => v.is_empty(),
        }
    }

    fn count_chars(&self) -> usize {
        match self {
            EncodingInput::Single(s) => s.chars().count(),
            EncodingInput::Dual(s1, s2) => s1.chars().count() + s2.chars().count(),
            EncodingInput::Ids(v) => v.len(),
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

    fn token_id_fixture() -> Tokenizer {
        let model = WordLevel::builder()
            .vocab(
                [("a-b", 0), ("a", 1), ("-", 2), ("b", 3), ("query", 4)]
                    .into_iter()
                    .map(|(token, id)| (token.to_string(), id))
                    .collect(),
            )
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer
    }

    #[tokio::test]
    async fn pretokenized_ids_keep_their_original_ids_and_positions() {
        let tokenizer = Tokenization::new(1, token_id_fixture(), 8, 2, None, None);
        let encoding = tokenizer
            .encode(
                EncodingInput::Ids(vec![0, 3]),
                false,
                TruncationDirection::Right,
                None,
            )
            .await
            .unwrap();

        assert_eq!(encoding.input_ids, vec![0, 3]);
        assert_eq!(encoding.token_type_ids, vec![0, 0]);
        assert_eq!(encoding.position_ids, vec![2, 3]);
    }

    #[tokio::test]
    async fn pretokenized_ids_are_truncated_without_retokenizing() {
        let tokenizer = Tokenization::new(1, token_id_fixture(), 2, 0, None, None);
        for (direction, expected) in [
            (TruncationDirection::Right, vec![0, 1]),
            (TruncationDirection::Left, vec![1, 0]),
        ] {
            let encoding = tokenizer
                .encode(EncodingInput::Ids(vec![0, 1, 0]), true, direction, None)
                .await
                .unwrap();
            assert_eq!(encoding.input_ids, expected);
        }

        let error = tokenizer
            .encode(
                EncodingInput::Ids(vec![0, 1, 0]),
                false,
                TruncationDirection::Right,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, TextEmbeddingsError::Validation(message) if message.ends_with("Given: 3"))
        );
    }

    #[tokio::test]
    async fn pretokenized_ids_reject_unknown_tokens() {
        let tokenizer = Tokenization::new(1, token_id_fixture(), 8, 0, None, None);
        let error = tokenizer
            .encode(
                EncodingInput::Ids(vec![0, 999]),
                false,
                TruncationDirection::Right,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, TextEmbeddingsError::Validation(message) if message.contains("999"))
        );
    }

    #[tokio::test]
    async fn pretokenized_ids_with_a_default_prompt_keep_using_the_template() {
        let tokenizer = Tokenization::new(1, token_id_fixture(), 8, 0, Some("query ".into()), None);
        let encoding = tokenizer
            .encode(
                EncodingInput::Ids(vec![0]),
                false,
                TruncationDirection::Right,
                None,
            )
            .await
            .unwrap();

        assert_eq!(encoding.input_ids, vec![4, 1, 2, 3]);
    }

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
}
