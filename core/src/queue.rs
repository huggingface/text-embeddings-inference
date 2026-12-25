use crate::infer::InferResult;
use crate::tokenization::ValidEncoding;
use std::cmp::max;
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use text_embeddings_backend::{BackendError, Batch};
use tokio::sync::{mpsc, oneshot};
use tracing::{instrument, Span};

/// Queue entry
#[derive(Debug)]
pub struct Entry {
    /// Payload
    pub encoding: ValidEncoding,
    /// Entry metadata
    pub metadata: Metadata,
}

/// Entry metadata
#[derive(Debug)]
pub struct Metadata {
    /// InferResponse sender to communicate between the Infer struct and the batching_task
    pub(crate) response_tx: oneshot::Sender<Result<InferResult, BackendError>>,
    /// Tokenization duration
    pub(crate) tokenization: Duration,
    /// Instant when this entry was queued
    pub(crate) queue_time: Instant,
    /// Number of tokens in the prompt
    pub(crate) prompt_tokens: usize,
    /// Pooled embedding
    pub(crate) pooling: bool,
}

/// Order in which queued requests are selected to form the next batch
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QueuePolicy {
    /// Requests are batched in their arrival order
    #[default]
    Fifo,
    /// The requests with the fewest tokens are batched first, so that a short request does not
    /// wait behind a backlog of long ones.
    ///
    /// A request that has been waiting for more than `max_wait` is overdue: overdue requests are
    /// batched first, in their arrival order, at least every other batch, which bounds the time a
    /// long request can be overtaken. The batches in between are still formed shortest first so
    /// that a backlog of overdue requests cannot hold back the short ones either.
    ///
    /// With this policy a batch is only formed once the backend is ready to process it, instead
    /// of being prefetched while the previous one is processed: a prefetched batch could not be
    /// overtaken anymore.
    ShortestFirst { max_wait: Duration },
}

/// Request Queue
#[derive(Debug, Clone)]
pub struct Queue {
    /// Channel to communicate with the background queue task
    queue_sender: mpsc::Sender<QueueCommand>,
    /// Order in which queued requests are selected to form the next batch
    policy: QueuePolicy,
}

impl Queue {
    pub fn new(
        padded_model: bool,
        max_batch_tokens: usize,
        max_batch_requests: Option<usize>,
        max_concurrent_requests: usize,
        policy: QueuePolicy,
    ) -> Self {
        // Create channels
        // The queue rarely fails to send the QueueCommand due to a lack of buffer size.
        // So, naively increasing the buffer size to twice than `max_concurrent_requests` to prevent the failure temporarily
        let (queue_sender, queue_receiver) = mpsc::channel(2 * max_concurrent_requests);

        // Launch background queue task
        std::thread::spawn(move || {
            queue_blocking_task(
                padded_model,
                max_batch_tokens,
                max_batch_requests,
                max_concurrent_requests,
                policy,
                queue_receiver,
            )
        });

        Self {
            queue_sender,
            policy,
        }
    }

    /// Order in which queued requests are selected to form the next batch
    pub fn policy(&self) -> QueuePolicy {
        self.policy
    }

    /// Append an entry to the queue
    #[instrument(skip_all)]
    pub fn append(&self, entry: Entry) {
        // Send append command to the background task managing the state
        // Unwrap is safe here
        self.queue_sender
            .try_send(QueueCommand::Append(Box::new(entry), Span::current()))
            .expect("Queue background task dropped the receiver or the receiver is too behind. This is a bug.");
    }

    /// Get the next batch from the queue
    #[instrument(skip(self))]
    pub async fn next_batch(&self) -> Option<NextBatch> {
        let (response_sender, response_receiver) = oneshot::channel();

        // Send next batch command to the background task managing the state
        // Unwrap is safe here
        self.queue_sender
            .try_send(QueueCommand::NextBatch {
                response_sender,
                span: Span::current(),
            })
            .expect("Queue background task dropped the receiver or the receiver is too behind. This is a bug.");
        // Await on response channel
        // Unwrap is safe here
        response_receiver.await.expect(
            "Queue background task dropped the sender without sending a new batch. This is a bug.",
        )
    }
}

// Background task responsible of the queue state
fn queue_blocking_task(
    padded_model: bool,
    max_batch_tokens: usize,
    max_batch_requests: Option<usize>,
    max_concurrent_requests: usize,
    policy: QueuePolicy,
    mut queue_receiver: mpsc::Receiver<QueueCommand>,
) {
    let capacity = max_batch_requests.unwrap_or(max_concurrent_requests);

    let mut entries: VecDeque<Entry> = VecDeque::with_capacity(max_concurrent_requests);
    // `QueuePolicy::ShortestFirst` only: whether the previous batch was led by overdue entries
    let mut overdue_first = false;

    while let Some(cmd) = queue_receiver.blocking_recv() {
        match cmd {
            QueueCommand::Append(entry, span) => {
                let _span = span.entered();
                entries.push_back(*entry);
                // The entry is counted as queued until it is either dropped by the client or
                // handed over to the backend as part of a batch (see `record_batch_dispatched`)
                let gauge = metrics::gauge!("te_queue_size");
                gauge.increment(1.0);
            }
            QueueCommand::NextBatch {
                response_sender,
                span,
            } => {
                let _span = span.entered();

                let mut input_ids = Vec::with_capacity(max_batch_tokens);
                let mut token_type_ids = Vec::with_capacity(max_batch_tokens);
                let mut position_ids = Vec::with_capacity(max_batch_tokens);

                let mut pooled_indices = Vec::with_capacity(capacity);
                let mut raw_indices = Vec::with_capacity(capacity);
                let mut metadata = Vec::with_capacity(capacity);
                let mut cu_seq_lengths = Vec::with_capacity(capacity);
                cu_seq_lengths.push(0);

                let mut current_tokens = 0;
                let mut max_length = 0;

                let mut entry_index = 0;

                // `QueuePolicy::ShortestFirst` only: entries that do not fit in this batch but do
                // not prevent the following ones from being considered
                let mut skipped = Vec::new();

                if let QueuePolicy::ShortestFirst { max_wait } = policy {
                    overdue_first =
                        order_shortest_first(&mut entries, max_wait, Instant::now(), overdue_first);
                }

                while let Some(entry) = entries.pop_front() {
                    // Filter entries where the response receiver was dropped (== entries where the request
                    // was dropped by the client)
                    if entry.metadata.response_tx.is_closed() {
                        let counter = metrics::counter!("te_request_failure", "err" => "dropped");
                        counter.increment(1);
                        let gauge = metrics::gauge!("te_queue_size");
                        gauge.decrement(1.0);
                        continue;
                    }

                    let entry_tokens = entry.encoding.input_ids.len();

                    let total_tokens = if padded_model {
                        (max(max_length, entry_tokens as u32) * (metadata.len() + 1) as u32)
                            as usize
                    } else {
                        current_tokens + entry_tokens
                    };

                    if total_tokens > max_batch_tokens {
                        // The entries are not ordered by length when overdue ones are served
                        // first: keep looking for entries that fit in the remaining budget
                        if matches!(policy, QueuePolicy::ShortestFirst { .. }) {
                            skipped.push(entry);
                            continue;
                        }

                        entries.push_front(entry);
                        break;
                    }

                    match entry.metadata.pooling {
                        true => pooled_indices.push(entry_index),
                        false => raw_indices.push(entry_index),
                    }

                    max_length = max(max_length, entry_tokens as u32);

                    input_ids.extend(entry.encoding.input_ids);
                    token_type_ids.extend(entry.encoding.token_type_ids);
                    position_ids.extend(entry.encoding.position_ids);

                    current_tokens += entry_tokens;
                    metadata.push(entry.metadata);
                    cu_seq_lengths.push(current_tokens as u32);

                    entry_index += 1;

                    if Some(metadata.len()) == max_batch_requests {
                        break;
                    }
                }

                // The order of the remaining entries is computed again for the next batch
                entries.extend(skipped);

                let batch_size = metadata.len();
                let next_batch = if metadata.is_empty() {
                    None
                } else {
                    Some((
                        metadata,
                        Batch {
                            input_ids,
                            token_type_ids,
                            position_ids,
                            cumulative_seq_lengths: cu_seq_lengths,
                            max_length,
                            pooled_indices,
                            raw_indices,
                        },
                    ))
                };

                let _ = response_sender.send(next_batch);

                let histogram = metrics::histogram!("te_batch_next_size");
                histogram.record(batch_size as f64);
                let histogram = metrics::histogram!("te_batch_next_tokens");
                histogram.record(current_tokens as f64);
            }
        }
    }
}

/// Order `entries` for `QueuePolicy::ShortestFirst`: overdue entries first in their arrival order
/// if they are served first in this batch, then the other entries by increasing number of tokens.
///
/// Overdue entries are served first when the previous batch did not serve them first
/// (`overdue_first`), or when every entry is overdue. Returns whether they are for this batch.
fn order_shortest_first(
    entries: &mut VecDeque<Entry>,
    max_wait: Duration,
    now: Instant,
    overdue_first: bool,
) -> bool {
    let entries = entries.make_contiguous();

    // Arrival order: the entries waiting for the longest time come first
    entries.sort_by_key(|entry| entry.metadata.queue_time);
    let overdue = entries.partition_point(|entry| {
        now.saturating_duration_since(entry.metadata.queue_time) >= max_wait
    });
    let overdue_first = overdue > 0 && (!overdue_first || overdue == entries.len());

    // The sort is stable: entries with the same length stay in their arrival order
    let by_length = if overdue_first { overdue } else { 0 };
    entries[by_length..].sort_by_key(|entry| entry.encoding.input_ids.len());

    overdue_first
}

/// Record that a batch pulled from the queue was handed over to the backend for inference.
///
/// `te_queue_size` tracks the number of requests waiting for inference: a request is counted from
/// the moment it is appended to the queue until the batch it belongs to is dispatched to the
/// backend. Batches are pulled from the queue as soon as one can be prefetched, so the requests of
/// a prefetched batch are still waiting and must not be removed from the gauge before this point.
pub(crate) fn record_batch_dispatched(batch_size: usize) {
    let gauge = metrics::gauge!("te_queue_size");
    gauge.decrement(batch_size as f64);
}

pub type NextBatch = (Vec<Metadata>, Batch);

#[derive(Debug)]
enum QueueCommand {
    Append(Box<Entry>, Span),
    NextBatch {
        response_sender: oneshot::Sender<Option<NextBatch>>,
        span: Span,
    },
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use tokio::runtime::Runtime;
    use tokio::sync::oneshot::Receiver;

    /// Install a debugging recorder as the global metrics recorder (once per test binary) and
    /// return its snapshotter
    fn snapshotter() -> &'static Snapshotter {
        static SNAPSHOTTER: OnceLock<Snapshotter> = OnceLock::new();
        SNAPSHOTTER.get_or_init(|| {
            let recorder = DebuggingRecorder::new();
            let snapshotter = recorder.snapshotter();
            recorder
                .install()
                .expect("failed to install the debugging metrics recorder");
            snapshotter
        })
    }

    /// `te_queue_size` is global to the test binary: tests reading it must not run concurrently
    pub(crate) fn queue_size_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        snapshotter();
        guard
    }

    /// Current value of the `te_queue_size` gauge
    fn queue_size() -> f64 {
        snapshotter()
            .snapshot()
            .into_vec()
            .into_iter()
            .find(|(key, _, _, _)| key.key().name() == "te_queue_size")
            .map(|(_, _, _, value)| match value {
                DebugValue::Gauge(value) => value.0,
                other => panic!("te_queue_size is not a gauge: {other:?}"),
            })
            .unwrap_or(0.0)
    }

    /// Appends are processed by the background queue task: wait for the gauge to reach `expected`
    fn wait_for_queue_size(expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let value = queue_size();
            if value == expected as f64 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "te_queue_size is {value}, expected {expected}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub(crate) fn append(
        queue: &Queue,
        n_tokens: usize,
    ) -> Receiver<Result<InferResult, BackendError>> {
        append_queued_for(queue, n_tokens, Duration::ZERO)
    }

    /// Append a request that has already been waiting for `waiting`
    fn append_queued_for(
        queue: &Queue,
        n_tokens: usize,
        waiting: Duration,
    ) -> Receiver<Result<InferResult, BackendError>> {
        let (response_tx, response_rx) = oneshot::channel();
        queue.append(Entry {
            encoding: ValidEncoding {
                input_ids: vec![1; n_tokens],
                token_type_ids: vec![0; n_tokens],
                position_ids: (0..n_tokens as u32).collect(),
            },
            metadata: Metadata {
                response_tx,
                tokenization: Duration::ZERO,
                queue_time: Instant::now().checked_sub(waiting).unwrap(),
                prompt_tokens: n_tokens,
                pooling: true,
            },
        });
        response_rx
    }

    /// Number of tokens of each request of the next batch, in batch order
    fn next_batch_tokens(runtime: &Runtime, queue: &Queue) -> Vec<usize> {
        match runtime.block_on(queue.next_batch()) {
            None => vec![],
            Some((metadata, batch)) => {
                // Keep `te_queue_size` balanced for the tests reading it
                record_batch_dispatched(metadata.len());
                assert_eq!(batch.len(), metadata.len());
                metadata.iter().map(|m| m.prompt_tokens).collect()
            }
        }
    }

    #[test]
    fn test_fifo_batches_requests_in_arrival_order() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = Queue::new(false, 16, None, 16, QueuePolicy::Fifo);

        let _receivers = [append(&queue, 12), append(&queue, 10), append(&queue, 2)];

        // The short request waits behind the long ones, even if it fits in the first batch
        assert_eq!(next_batch_tokens(&runtime, &queue), [12]);
        assert_eq!(next_batch_tokens(&runtime, &queue), [10, 2]);
        assert!(next_batch_tokens(&runtime, &queue).is_empty());
    }

    #[test]
    fn test_shortest_first_batches_short_requests_first() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let policy = QueuePolicy::ShortestFirst {
            max_wait: Duration::from_secs(3600),
        };
        let queue = Queue::new(false, 16, None, 16, policy);

        let _receivers = [
            append(&queue, 16),
            append(&queue, 12),
            append(&queue, 3),
            append(&queue, 16),
            append(&queue, 2),
        ];

        assert_eq!(next_batch_tokens(&runtime, &queue), [2, 3]);
        assert_eq!(next_batch_tokens(&runtime, &queue), [12]);
        // Requests of the same length keep their arrival order
        assert_eq!(next_batch_tokens(&runtime, &queue), [16]);
        assert_eq!(next_batch_tokens(&runtime, &queue), [16]);
        assert!(next_batch_tokens(&runtime, &queue).is_empty());
    }

    #[test]
    fn test_shortest_first_respects_max_batch_requests_and_padding() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let policy = QueuePolicy::ShortestFirst {
            max_wait: Duration::from_secs(3600),
        };
        // Padded model: a batch costs `max_length * batch_size` tokens
        let queue = Queue::new(true, 16, Some(3), 16, policy);

        let _receivers = [
            append(&queue, 8),
            append(&queue, 2),
            append(&queue, 2),
            append(&queue, 2),
            append(&queue, 2),
        ];

        assert_eq!(next_batch_tokens(&runtime, &queue), [2, 2, 2]);
        // 2 requests padded to 8 tokens
        assert_eq!(next_batch_tokens(&runtime, &queue), [2, 8]);
        assert!(next_batch_tokens(&runtime, &queue).is_empty());
    }

    #[test]
    fn test_shortest_first_does_not_starve_long_requests() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let policy = QueuePolicy::ShortestFirst {
            max_wait: Duration::from_secs(60),
        };
        let queue = Queue::new(false, 16, None, 16, policy);

        let _receivers = [
            // Overdue requests, the oldest one was appended last
            append_queued_for(&queue, 14, Duration::from_secs(100)),
            append_queued_for(&queue, 15, Duration::from_secs(200)),
            append_queued_for(&queue, 16, Duration::from_secs(300)),
            append(&queue, 3),
            append(&queue, 2),
            append(&queue, 1),
        ];

        // Overdue requests are served first, the oldest one first. The remaining budget is given
        // to the requests that fit, shortest first
        assert_eq!(next_batch_tokens(&runtime, &queue), [16]);
        // ... but not twice in a row, otherwise a backlog of overdue requests would turn the
        // queue into a FIFO again
        assert_eq!(next_batch_tokens(&runtime, &queue), [1, 2, 3]);
        // The second overdue request does not fit with the first one and is skipped
        assert_eq!(next_batch_tokens(&runtime, &queue), [15]);
        // Not led by the overdue request this time: a new short request still goes first
        let _late = append(&queue, 1);
        assert_eq!(next_batch_tokens(&runtime, &queue), [1, 14]);
        assert!(next_batch_tokens(&runtime, &queue).is_empty());
    }

    #[test]
    fn test_shortest_first_fills_overdue_batches_with_short_requests() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let policy = QueuePolicy::ShortestFirst {
            max_wait: Duration::from_secs(60),
        };
        let queue = Queue::new(false, 16, None, 16, policy);

        let _receivers = [
            append_queued_for(&queue, 10, Duration::from_secs(200)),
            append_queued_for(&queue, 10, Duration::from_secs(100)),
            append(&queue, 8),
            append(&queue, 4),
        ];

        assert_eq!(next_batch_tokens(&runtime, &queue), [10, 4]);
        assert_eq!(next_batch_tokens(&runtime, &queue), [8]);
        assert_eq!(next_batch_tokens(&runtime, &queue), [10]);
        assert!(next_batch_tokens(&runtime, &queue).is_empty());
    }

    #[test]
    fn test_queue_size_counts_batched_requests_until_dispatched() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        let queue = Queue::new(false, 1024, None, 16, QueuePolicy::Fifo);

        let _receivers: Vec<_> = (0..4).map(|_| append(&queue, 8)).collect();
        wait_for_queue_size(4);

        // The batching task pulls every queued request into a single batch as soon as it can
        // prefetch one, but the requests are still waiting for the backend
        let (metadata, batch) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 4);
        assert_eq!(batch.input_ids.len(), 32);
        // The queue task processes commands in order: once this second `next_batch` returns, the
        // metric updates of the first one have been applied
        assert!(runtime.block_on(queue.next_batch()).is_none());
        assert_eq!(queue_size(), 4.0);

        // The requests leave the queue once the batch is handed over to the backend
        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }

    #[test]
    fn test_queue_size_accounts_for_partial_batches_and_dropped_requests() {
        let _lock = queue_size_lock();
        let runtime = Runtime::new().unwrap();
        // Room for two 8 tokens requests per batch
        let queue = Queue::new(false, 16, None, 16, QueuePolicy::Fifo);

        let _first = append(&queue, 8);
        let dropped = append(&queue, 8);
        let _second = append(&queue, 8);
        let _third = append(&queue, 8);
        wait_for_queue_size(4);

        // The client of the second request went away before it could be batched
        drop(dropped);

        let (metadata, _) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 2);
        record_batch_dispatched(metadata.len());

        // Only the third request is left in the queue
        let (metadata, _) = runtime.block_on(queue.next_batch()).unwrap();
        assert_eq!(metadata.len(), 1);
        assert!(runtime.block_on(queue.next_batch()).is_none());
        assert_eq!(queue_size(), 1.0);

        record_batch_dispatched(metadata.len());
        assert_eq!(queue_size(), 0.0);
    }
}
