use crate::queue::{record_batch_dispatched, Entry, Metadata, NextBatch, Queue, QueuePolicy};
use crate::tokenization::{EncodingInput, RawEncoding, Tokenization};
use crate::TextEmbeddingsError;
use std::sync::Arc;
use std::time::{Duration, Instant};
use text_embeddings_backend::{Backend, BackendError, Embedding, ModelType};
use tokenizers::TruncationDirection;
use tokio::sync::{mpsc, oneshot, watch, Notify, OwnedSemaphorePermit, Semaphore};
use tracing::instrument;

/// Inference struct
#[derive(Debug, Clone)]
pub struct Infer {
    tokenization: Tokenization,
    queue: Queue,
    /// Shared notify
    notify_batching_task: Arc<Notify>,
    /// Inference limit
    limit_concurrent_requests: Arc<Semaphore>,
    backend: Backend,
    /// Apply a sigmoid to each class score instead of a softmax over all of them
    /// (`problem_type: multi_label_classification`)
    multi_label: bool,
}

impl Infer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokenization: Tokenization,
        queue: Queue,
        max_concurrent_requests: usize,
        backend: Backend,
        multi_label: bool,
    ) -> Self {
        let notify_batching_task = Arc::new(Notify::new());

        // Bound channel to 1 to be able to prefetch one batch
        let (embed_sender, embed_receiver) = mpsc::channel(1);

        // A prefetched batch cannot be overtaken by the requests queued while it waits for the
        // backend: with `QueuePolicy::ShortestFirst`, the backend task signals when it is done
        // with a batch and the next one is only formed at that point
        let backend_ready = match queue.policy() {
            QueuePolicy::Fifo => None,
            QueuePolicy::ShortestFirst { .. } => Some(Arc::new(Notify::new())),
        };

        // Batching task
        tokio::spawn(batching_task(
            queue.clone(),
            notify_batching_task.clone(),
            embed_sender,
            backend_ready.clone(),
        ));

        // Create embed task to communicate with backend
        tokio::spawn(backend_task(backend.clone(), embed_receiver, backend_ready));

        // Inference limit with a semaphore
        let semaphore = Arc::new(Semaphore::new(max_concurrent_requests));

        Self {
            tokenization,
            queue,
            notify_batching_task,
            limit_concurrent_requests: semaphore,
            backend,
            multi_label,
        }
    }

    #[instrument(skip(self, inputs))]
    pub async fn tokenize<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        add_special_tokens: bool,
        prompt_name: Option<String>,
    ) -> Result<(Option<String>, RawEncoding), TextEmbeddingsError> {
        self.tokenization
            .tokenize(inputs.into(), add_special_tokens, prompt_name)
            .await
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "tokenization");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })
    }

    #[instrument(skip(self, ids))]
    pub async fn decode(
        &self,
        ids: Vec<u32>,
        skip_special_tokens: bool,
    ) -> Result<String, TextEmbeddingsError> {
        self.tokenization
            .decode(ids, skip_special_tokens)
            .await
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "tokenization");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })
    }

    #[instrument(skip(self))]
    pub fn try_acquire_permit(&self) -> Result<OwnedSemaphorePermit, TextEmbeddingsError> {
        // Limit concurrent requests by acquiring a permit from the semaphore
        self.clone()
            .limit_concurrent_requests
            .try_acquire_owned()
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "overloaded");
                counter.increment(1);
                tracing::error!("{err}");
                TextEmbeddingsError::from(err)
            })
    }

    #[instrument(skip(self))]
    pub async fn acquire_permit(&self) -> OwnedSemaphorePermit {
        // Limit concurrent requests by acquiring a permit from the semaphore
        self.clone()
            .limit_concurrent_requests
            .acquire_owned()
            .await
            .expect("Semaphore has been closed. This is a bug.")
    }

    #[instrument(skip(self, inputs, permit))]
    pub async fn embed_all<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        truncate: bool,
        truncation_direction: TruncationDirection,
        prompt_name: Option<String>,
        permit: OwnedSemaphorePermit,
    ) -> Result<AllEmbeddingsInferResponse, TextEmbeddingsError> {
        let start_time = Instant::now();

        if self.is_splade() {
            let counter = metrics::counter!("te_request_failure", "err" => "model_type");
            counter.increment(1);
            let message = "`embed_all` is not available for SPLADE models".to_string();
            tracing::error!("{message}");
            return Err(TextEmbeddingsError::Backend(BackendError::Inference(
                message,
            )));
        }

        let results = self
            .embed(
                inputs,
                truncate,
                truncation_direction,
                prompt_name,
                false,
                &start_time,
                permit,
            )
            .await?;

        let InferResult::AllEmbedding(response) = results else {
            let message = "The backend did not return token embeddings".to_string();
            metrics::counter!("te_request_failure", "err" => "inference").increment(1);
            tracing::error!("{message}");
            return Err(BackendError::Inference(message).into());
        };

        let total_time = start_time.elapsed();

        metrics::counter!("te_embed_success").increment(1);
        metrics::histogram!("te_embed_duration").record(total_time.as_secs_f64());
        metrics::histogram!("te_embed_tokenization_duration")
            .record(response.metadata.tokenization.as_secs_f64());
        metrics::histogram!("te_embed_queue_duration")
            .record(response.metadata.queue.as_secs_f64());
        metrics::histogram!("te_embed_inference_duration")
            .record(response.metadata.inference.as_secs_f64());

        Ok(response)
    }

    #[instrument(skip(self, inputs, permit))]
    pub async fn embed_sparse<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        truncate: bool,
        truncation_direction: TruncationDirection,
        prompt_name: Option<String>,
        permit: OwnedSemaphorePermit,
    ) -> Result<PooledEmbeddingsInferResponse, TextEmbeddingsError> {
        let start_time = Instant::now();

        if !self.is_splade() {
            let counter = metrics::counter!("te_request_failure", "err" => "model_type");
            counter.increment(1);
            let message = "Model is not an embedding model with SPLADE pooling".to_string();
            tracing::error!("{message}");
            return Err(TextEmbeddingsError::Backend(BackendError::Inference(
                message,
            )));
        }

        let results = self
            .embed(
                inputs,
                truncate,
                truncation_direction,
                prompt_name,
                true,
                &start_time,
                permit,
            )
            .await?;

        let InferResult::PooledEmbedding(response) = results else {
            panic!("unexpected enum variant")
        };

        // Timings
        let total_time = start_time.elapsed();

        // Metrics
        let counter = metrics::counter!("te_embed_success");
        counter.increment(1);
        let histogram = metrics::histogram!("te_embed_duration");
        histogram.record(total_time.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_tokenization_duration");
        histogram.record(response.metadata.tokenization.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_queue_duration");
        histogram.record(response.metadata.queue.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_inference_duration");
        histogram.record(response.metadata.inference.as_secs_f64());

        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    #[instrument(skip(self, inputs, permit))]
    pub async fn embed_pooled<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        truncate: bool,
        truncation_direction: TruncationDirection,
        prompt_name: Option<String>,
        normalize: bool,
        dimensions: Option<usize>,
        permit: OwnedSemaphorePermit,
    ) -> Result<PooledEmbeddingsInferResponse, TextEmbeddingsError> {
        let start_time = Instant::now();

        if self.is_splade() && normalize {
            let counter = metrics::counter!("te_request_failure", "err" => "model_type");
            counter.increment(1);

            let message = "`normalize` is not available for SPLADE models".to_string();
            tracing::error!("{message}");
            return Err(TextEmbeddingsError::Backend(BackendError::Inference(
                message,
            )));
        }

        if let Some(dimensions) = dimensions {
            if dimensions == 0 {
                metrics::counter!("te_request_failure", "err" => "validation").increment(1);
                let message = "`dimensions` should be positive".to_string();
                tracing::error!("{message}");
                return Err(TextEmbeddingsError::Validation(message));
            }
        }

        let results = self
            .embed(
                inputs,
                truncate,
                truncation_direction,
                prompt_name,
                true,
                &start_time,
                permit,
            )
            .await?;

        let InferResult::PooledEmbedding(mut response) = results else {
            panic!("unexpected enum variant")
        };

        if let Some(mrl_dimensions) = dimensions {
            if mrl_dimensions > response.results.len() {
                metrics::counter!("te_request_failure", "err" => "validation").increment(1);

                let message =
                    "`dimensions` should be smaller than the maximum embedding dimension."
                        .to_string();
                tracing::error!("{message}");

                return Err(TextEmbeddingsError::Validation(message));
            }

            response.results.truncate(mrl_dimensions);
        }

        if normalize {
            normalize_embedding(&mut response.results);
        }

        // Timings
        let total_time = start_time.elapsed();

        // Metrics
        let counter = metrics::counter!("te_embed_success");
        counter.increment(1);
        let histogram = metrics::histogram!("te_embed_duration");
        histogram.record(total_time.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_tokenization_duration");
        histogram.record(response.metadata.tokenization.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_queue_duration");
        histogram.record(response.metadata.queue.as_secs_f64());
        let histogram = metrics::histogram!("te_embed_inference_duration");
        histogram.record(response.metadata.inference.as_secs_f64());

        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    async fn embed<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        truncate: bool,
        truncation_direction: TruncationDirection,
        prompt_name: Option<String>,
        pooling: bool,
        start_time: &Instant,
        _permit: OwnedSemaphorePermit,
    ) -> Result<InferResult, TextEmbeddingsError> {
        if self.is_classifier() {
            let counter = metrics::counter!("te_request_failure", "err" => "model_type");
            counter.increment(1);
            let message = "Model is not an embedding model".to_string();
            tracing::error!("{message}");
            return Err(TextEmbeddingsError::Backend(BackendError::Inference(
                message,
            )));
        }
        if !pooling && !self.backend.supports_token_embeddings {
            let message = "The model does not provide token embeddings for `embed_all`".to_string();
            metrics::counter!("te_request_failure", "err" => "model_type").increment(1);
            tracing::error!("{message}");
            return Err(BackendError::Inference(message).into());
        }

        let counter = metrics::counter!("te_embed_count");
        counter.increment(1);

        // Tokenization
        let encoding = self
            .tokenization
            .encode(inputs.into(), truncate, truncation_direction, prompt_name)
            .await
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "tokenization");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })?;

        // MPSC channel to communicate with the background batching task
        let (response_tx, response_rx) = oneshot::channel();

        // Append the request to the queue
        self.queue.append(Entry {
            metadata: Metadata {
                response_tx,
                tokenization: start_time.elapsed(),
                queue_time: Instant::now(),
                prompt_tokens: encoding.input_ids.len(),
                pooling,
            },
            encoding,
        });

        self.notify_batching_task.notify_one();

        let response = response_rx
            .await
            .expect(
                "Infer batching task dropped the sender without sending a response. This is a bug.",
            )
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "inference");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })?;

        Ok(response)
    }

    #[instrument(skip(self, inputs, _permit))]
    pub async fn predict<I: Into<EncodingInput> + std::fmt::Debug>(
        &self,
        inputs: I,
        truncate: bool,
        truncation_direction: TruncationDirection,
        raw_scores: bool,
        _permit: OwnedSemaphorePermit,
    ) -> Result<ClassificationInferResponse, TextEmbeddingsError> {
        if !self.is_classifier() {
            let counter = metrics::counter!("te_request_failure", "err" => "model_type");
            counter.increment(1);
            let message = "Model is not a classifier model".to_string();
            return Err(TextEmbeddingsError::Backend(BackendError::Inference(
                message,
            )));
        }

        let start_time = Instant::now();
        let counter = metrics::counter!("te_predict_count");
        counter.increment(1);

        // Tokenization
        let encoding = self
            .tokenization
            .encode(inputs.into(), truncate, truncation_direction, None)
            .await
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "tokenization");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })?;

        // MPSC channel to communicate with the background batching task
        let (response_tx, response_rx) = oneshot::channel();

        // Append the request to the queue
        self.queue.append(Entry {
            metadata: Metadata {
                response_tx,
                tokenization: start_time.elapsed(),
                queue_time: Instant::now(),
                prompt_tokens: encoding.input_ids.len(),
                pooling: true,
            },
            encoding,
        });

        self.notify_batching_task.notify_one();

        let response = response_rx
            .await
            .expect(
                "Infer batching task dropped the sender without sending a response. This is a bug.",
            )
            .map_err(|err| {
                let counter = metrics::counter!("te_request_failure", "err" => "inference");
                counter.increment(1);
                tracing::error!("{err}");
                err
            })?;

        let InferResult::Classification(mut response) = response else {
            panic!("unexpected enum variant")
        };

        if !raw_scores {
            if let Err(err) = apply_activation(&mut response.results, self.multi_label) {
                let counter = metrics::counter!("te_request_failure", "err" => "inference");
                counter.increment(1);
                tracing::error!("{err}");
                return Err(TextEmbeddingsError::Backend(err));
            }
        }

        // Timings
        let total_time = start_time.elapsed();

        // Metrics
        let counter = metrics::counter!("te_predict_success");
        counter.increment(1);
        let histogram = metrics::histogram!("te_predict_duration");
        histogram.record(total_time.as_secs_f64());
        let histogram = metrics::histogram!("te_predict_tokenization_duration");
        histogram.record(response.metadata.tokenization.as_secs_f64());
        let histogram = metrics::histogram!("te_predict_queue_duration");
        histogram.record(response.metadata.queue.as_secs_f64());
        let histogram = metrics::histogram!("te_predict_inference_duration");
        histogram.record(response.metadata.inference.as_secs_f64());

        Ok(response)
    }

    #[instrument(skip(self))]
    pub fn is_classifier(&self) -> bool {
        matches!(self.backend.model_type, ModelType::Classifier)
    }

    #[instrument(skip(self))]
    pub fn is_splade(&self) -> bool {
        matches!(
            self.backend.model_type,
            ModelType::Embedding(text_embeddings_backend::Pool::Splade)
        )
    }

    #[instrument(skip(self))]
    pub async fn health(&self) -> bool {
        self.backend.health().await.is_ok()
    }

    #[instrument(skip(self))]
    pub fn health_watcher(&self) -> watch::Receiver<bool> {
        self.backend.health_watcher()
    }
}

#[instrument(skip_all)]
async fn batching_task(
    queue: Queue,
    notify: Arc<Notify>,
    embed_sender: mpsc::Sender<NextBatch>,
    backend_ready: Option<Arc<Notify>>,
) {
    loop {
        notify.notified().await;

        {
            let mut permit = embed_sender
                .reserve()
                .await
                .expect("embed receiver was dropped. This is a bug.");

            while let Some(next_batch) = queue.next_batch().await {
                permit.send(next_batch);

                // Do not prefetch the next batch: wait for the backend to be done with this one
                if let Some(backend_ready) = &backend_ready {
                    backend_ready.notified().await;
                }

                permit = embed_sender
                    .reserve()
                    .await
                    .expect("embed receiver was dropped. This is a bug.");
            }
        }
    }
}

#[instrument(skip_all)]
async fn backend_task(
    backend: Backend,
    mut embed_receiver: mpsc::Receiver<NextBatch>,
    backend_ready: Option<Arc<Notify>>,
) {
    while let Some(batch) = embed_receiver.recv().await {
        record_batch_dispatched(batch.0.len());

        match &backend.model_type {
            ModelType::Classifier => {
                let results = backend.predict(batch.1).await;

                // Handle sending responses in a blocking task to avoid starving the backend
                tokio::task::spawn_blocking(move || match results {
                    Ok((mut predictions, inference_duration)) => {
                        batch.0.into_iter().enumerate().for_each(|(i, m)| {
                            let infer_metadata = InferMetadata {
                                prompt_tokens: m.prompt_tokens,
                                tokenization: m.tokenization,
                                queue: m.queue_time.elapsed() - inference_duration,
                                inference: inference_duration,
                            };

                            let _ = m.response_tx.send(Ok(InferResult::Classification(
                                ClassificationInferResponse {
                                    results: predictions.remove(&i).expect(
                                        "prediction not found in results. This is a backend bug.",
                                    ),
                                    metadata: infer_metadata,
                                },
                            )));
                        });
                    }
                    Err(err) => {
                        batch.0.into_iter().for_each(|m| {
                            let _ = m.response_tx.send(Err(err.clone()));
                        });
                    }
                });
            }
            ModelType::Embedding(_) => {
                let results = backend.embed(batch.1).await;

                // Handle sending responses in a blocking task to avoid starving the backend
                tokio::task::spawn_blocking(move || match results {
                    Ok((mut embeddings, inference_duration)) => {
                        batch.0.into_iter().enumerate().for_each(|(i, m)| {
                            let metadata = InferMetadata {
                                prompt_tokens: m.prompt_tokens,
                                tokenization: m.tokenization,
                                queue: m.queue_time.elapsed() - inference_duration,
                                inference: inference_duration,
                            };

                            let results = match embeddings
                                .remove(&i)
                                .expect("embedding not found in results. This is a backend bug.")
                            {
                                Embedding::Pooled(e) => {
                                    InferResult::PooledEmbedding(PooledEmbeddingsInferResponse {
                                        results: e,
                                        metadata,
                                    })
                                }
                                Embedding::All(e) => {
                                    InferResult::AllEmbedding(AllEmbeddingsInferResponse {
                                        results: e,
                                        metadata,
                                    })
                                }
                            };

                            let _ = m.response_tx.send(Ok(results));
                        })
                    }
                    Err(err) => {
                        batch.0.into_iter().for_each(|m| {
                            let _ = m.response_tx.send(Err(err.clone()));
                        });
                    }
                });
            }
        };

        // The batching task can form the next batch
        if let Some(backend_ready) = &backend_ready {
            backend_ready.notify_one();
        }
    }
}

fn normalize_embedding(values: &mut [f32]) {
    let norm = values
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return;
    }
    let scale = norm.recip();
    for v in values {
        *v = (f64::from(*v) * scale) as f32;
    }
}

/// In-place activation over classification scores.
///
/// A sigmoid is applied to every score for a single-class model or when `multi_label` is set,
/// otherwise a softmax over all the scores.
fn apply_activation(scores: &mut [f32], multi_label: bool) -> Result<(), BackendError> {
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(BackendError::Inference("score is not finite".to_string()));
    }

    if multi_label || scores.len() == 1 {
        for v in scores.iter_mut() {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
        Ok(())
    } else {
        softmax(scores)
    }
}

/// In-place softmax over classification scores.
///
/// Returns an error if any score is not finite.
fn softmax(scores: &mut [f32]) -> Result<(), BackendError> {
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(BackendError::Inference("score is not finite".to_string()));
    }

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut den = 0.0;
    for v in scores.iter_mut() {
        *v = (*v - max).exp();
        den += *v;
    }
    for v in scores.iter_mut() {
        *v /= den;
    }
    Ok(())
}

#[derive(Debug)]
pub struct InferMetadata {
    pub prompt_tokens: usize,
    pub tokenization: Duration,
    pub queue: Duration,
    pub inference: Duration,
}

#[derive(Debug)]
pub(crate) enum InferResult {
    Classification(ClassificationInferResponse),
    PooledEmbedding(PooledEmbeddingsInferResponse),
    AllEmbedding(AllEmbeddingsInferResponse),
}

#[derive(Debug)]
pub struct ClassificationInferResponse {
    pub results: Vec<f32>,
    pub metadata: InferMetadata,
}

#[derive(Debug)]
pub struct PooledEmbeddingsInferResponse {
    pub results: Vec<f32>,
    pub metadata: InferMetadata,
}

#[derive(Debug)]
pub struct AllEmbeddingsInferResponse {
    pub results: Vec<Vec<f32>>,
    pub metadata: InferMetadata,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::tests::{append, queue_size_lock};
    use tokio::runtime::Runtime;

    /// Spawn the batching task of `queue`, the test plays the role of the backend task
    fn spawn_batching_task(
        runtime: &Runtime,
        queue: &Queue,
        backend_ready: Option<Arc<Notify>>,
    ) -> (Arc<Notify>, mpsc::Receiver<NextBatch>) {
        let notify = Arc::new(Notify::new());
        let (embed_sender, embed_receiver) = mpsc::channel(1);
        runtime.spawn(batching_task(
            queue.clone(),
            notify.clone(),
            embed_sender,
            backend_ready,
        ));
        (notify, embed_receiver)
    }

    /// Number of tokens of each request of a batch, in batch order
    fn batch_tokens((metadata, _): NextBatch) -> Vec<usize> {
        // Keep `te_queue_size` balanced for the tests reading it
        record_batch_dispatched(metadata.len());
        metadata.iter().map(|m| m.prompt_tokens).collect()
    }

    /// Let the queue and the batching task process what was sent to them
    fn settle() {
        std::thread::sleep(Duration::from_millis(100));
    }

    #[test]
    fn batching_task_prefetches_one_batch_with_fifo() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = Queue::new(false, 16, None, 16, QueuePolicy::Fifo);
        let (notify, mut embed_receiver) = spawn_batching_task(&runtime, &queue, None);

        // The backend starts to process a first batch
        let _first = append(&queue, 16);
        notify.notify_one();
        assert_eq!(batch_tokens(embed_receiver.blocking_recv().unwrap()), [16]);

        // Requests queued while the backend is busy
        let _second = append(&queue, 8);
        notify.notify_one();
        settle();
        let _third = append(&queue, 2);
        notify.notify_one();
        settle();

        // The second request was batched as soon as it was queued: the batch is already waiting
        // for the backend, and the third request could not join it
        assert_eq!(batch_tokens(embed_receiver.try_recv().unwrap()), [8]);
        assert_eq!(batch_tokens(embed_receiver.blocking_recv().unwrap()), [2]);

        settle();
        assert!(embed_receiver.try_recv().is_err());
    }

    #[test]
    fn batching_task_waits_for_the_backend_with_shortest_first() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let policy = QueuePolicy::ShortestFirst {
            max_wait: Duration::from_secs(3600),
        };
        let queue = Queue::new(false, 16, None, 16, policy);
        let backend_ready = Arc::new(Notify::new());
        let (notify, mut embed_receiver) =
            spawn_batching_task(&runtime, &queue, Some(backend_ready.clone()));

        // The backend starts to process a first batch
        let _first = append(&queue, 16);
        notify.notify_one();
        assert_eq!(batch_tokens(embed_receiver.blocking_recv().unwrap()), [16]);

        // Requests queued while the backend is busy: two long ones, then a short one
        let _second = append(&queue, 16);
        notify.notify_one();
        settle();
        let _third = append(&queue, 8);
        let _fourth = append(&queue, 2);
        notify.notify_one();
        settle();

        // No batch is formed until the backend is done with the first one
        assert!(embed_receiver.try_recv().is_err());

        // The short request is served in the very next batch, ahead of the long ones that were
        // queued before it
        backend_ready.notify_one();
        assert_eq!(
            batch_tokens(embed_receiver.blocking_recv().unwrap()),
            [2, 8]
        );
        settle();
        assert!(embed_receiver.try_recv().is_err());

        backend_ready.notify_one();
        assert_eq!(batch_tokens(embed_receiver.blocking_recv().unwrap()), [16]);

        backend_ready.notify_one();
        settle();
        assert!(embed_receiver.try_recv().is_err());
    }

    #[test]
    fn normalize_zero_embedding() {
        let mut values = [0.0, 0.0];
        normalize_embedding(&mut values);
        assert_eq!(values, [0.0, 0.0]);
    }

    #[test]
    fn normalize_small_nonzero_embedding() {
        let mut values = [f32::from_bits(1), 0.0];
        normalize_embedding(&mut values);
        assert_eq!(values, [1.0, 0.0]);
    }

    #[test]
    fn activation_rejects_non_finite_scores() {
        for multi_label in [false, true] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for mut scores in [vec![value], vec![1.0, value, 3.0]] {
                    let original: Vec<_> = scores.iter().map(|s| s.to_bits()).collect();
                    let error = apply_activation(&mut scores, multi_label).unwrap_err();
                    assert!(matches!(error, BackendError::Inference(_)));
                    assert_eq!(
                        scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                        original
                    );
                }
            }
        }
    }

    #[test]
    fn multi_label_handles_large_finite_scores() {
        let mut scores = [-1000.0, 0.0, 1000.0];
        apply_activation(&mut scores, true).unwrap();
        assert_eq!(scores, [0.0, 0.5, 1.0]);
    }

    #[test]
    fn multi_label_applies_sigmoid_to_each_score() {
        let mut scores = vec![2.0, -1.0, 0.5];
        apply_activation(&mut scores, true).unwrap();
        for (actual, expected) in scores.iter().zip([0.8807971, 0.26894143, 0.62245935]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!((scores.iter().sum::<f32>() - 1.0).abs() > 0.1);
    }

    #[test]
    fn single_label_applies_sigmoid() {
        for multi_label in [false, true] {
            let mut scores = vec![0.0];
            apply_activation(&mut scores, multi_label).unwrap();
            assert!((scores[0] - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn multi_class_applies_softmax() {
        let mut scores = vec![2.0, -1.0, 0.5];
        apply_activation(&mut scores, false).unwrap();
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_normalizes_scores() {
        let mut scores = vec![1.0, 2.0, 3.0];
        softmax(&mut scores).unwrap();
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(scores[0] < scores[1] && scores[1] < scores[2]);
    }

    #[test]
    fn softmax_handles_large_mixed_sign_scores() {
        for (mut scores, expected) in [
            (vec![-100.0, 0.0], [0.0, 1.0]),
            (vec![100.0, -200.0], [1.0, 0.0]),
            (vec![-1000.0, -1001.0], [0.7310586, 0.26894143]),
            (vec![1000.0, 1001.0], [0.26894143, 0.7310586]),
        ] {
            softmax(&mut scores).unwrap();
            assert!(scores.iter().all(|score| score.is_finite()));
            assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            for (actual, expected) in scores.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn softmax_rejects_non_finite_scores() {
        for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut scores = vec![1.0, score, 3.0];
            let err = softmax(&mut scores).unwrap_err();
            assert!(matches!(&err, BackendError::Inference(m) if m == "score is not finite"));
        }
    }
}
