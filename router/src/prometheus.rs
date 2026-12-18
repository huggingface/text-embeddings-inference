use std::net::SocketAddr;

use metrics_exporter_prometheus::{BuildError, Matcher, PrometheusBuilder};

use crate::ModelType;

pub(crate) fn prometheus_builer(
    addr: SocketAddr,
    port: u16,
    max_input_length: usize,
) -> Result<PrometheusBuilder, BuildError> {
    let mut addr = addr;
    addr.set_port(port);

    // Duration buckets
    let duration_matcher = Matcher::Suffix(String::from("duration"));
    let n_duration_buckets = 35;
    let mut duration_buckets = Vec::with_capacity(n_duration_buckets);
    // Minimum duration in seconds
    let mut value = 0.00001;
    for _ in 0..n_duration_buckets {
        // geometric sequence
        value *= 1.5;
        duration_buckets.push(value);
    }

    // Input Length buckets: half-steps up to 32k, then powers of 2
    let input_length_matcher = Matcher::Full(String::from("te_request_input_length"));
    let input_length_buckets: Vec<f64> = [
        1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0,
        3072.0, 4096.0, 6144.0, 8192.0, 12288.0, 16384.0, 24576.0, 32768.0, 65536.0, 131072.0,
        262144.0, 524288.0,
    ]
    .into_iter()
    .filter(|x| (*x as usize) <= max_input_length)
    .collect();

    // Batch size buckets: 1-32 (all integers), then powers of 2
    let batch_size_matcher = Matcher::Full(String::from("te_batch_next_size"));
    let batch_size_buckets: Vec<f64> = (1..=32)
        .map(|x| x as f64)
        .chain((6..13).map(|x| 2.0_f64.powi(x)))
        .collect();

    // Batch tokens buckets: half-steps up to 32k, then powers of 2
    let batch_tokens_matcher = Matcher::Full(String::from("te_batch_next_tokens"));
    let batch_tokens_buckets: Vec<f64> = [
        1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0,
        3072.0, 4096.0, 6144.0, 8192.0, 12288.0, 16384.0, 24576.0, 32768.0, 65536.0, 131072.0,
        262144.0, 524288.0, 1048576.0,
    ]
    .into_iter()
    .collect();

    // Prometheus handler
    PrometheusBuilder::new()
        .with_http_listener(addr)
        .set_buckets_for_metric(duration_matcher, &duration_buckets)?
        .set_buckets_for_metric(input_length_matcher, &input_length_buckets)?
        .set_buckets_for_metric(batch_size_matcher, &batch_size_buckets)?
        .set_buckets_for_metric(batch_tokens_matcher, &batch_tokens_buckets)
}

/// Registers every metric the server can record with the installed recorder, so that a fresh server exports
/// counters and gauges at zero and histograms with no observations, instead of leaving each series out until it is
/// first recorded. The embedding metrics are only registered for embedding models and the prediction metrics only
/// for classifier and reranker models, since the other model types never record them.
/// Registering does not change a value. Keep this list in sync with `docs/source/en/metrics.md`.
pub(crate) fn register_metrics(model_type: &ModelType) {
    for method in ["single", "batch"] {
        let _ = metrics::counter!("te_request_count", "method" => method);
        let _ = metrics::counter!("te_request_success", "method" => method);
    }

    let errs = [
        "validation",
        "batch_size",
        "tokenization",
        "model_type",
        "overloaded",
        "inference",
        "dropped",
        #[cfg(feature = "grpc")]
        "missing_values",
    ];
    for err in errs {
        let _ = metrics::counter!("te_request_failure", "err" => err);
    }

    let _ = metrics::gauge!("te_queue_size");

    for name in [
        "te_request_duration",
        "te_request_tokenization_duration",
        "te_request_queue_duration",
        "te_request_inference_duration",
        "te_request_input_length",
        "te_batch_next_size",
        "te_batch_next_tokens",
    ] {
        let _ = metrics::histogram!(name);
    }

    let (counters, histograms) = match model_type {
        ModelType::Embedding(_) => (
            ["te_embed_count", "te_embed_success"],
            [
                "te_embed_duration",
                "te_embed_tokenization_duration",
                "te_embed_queue_duration",
                "te_embed_inference_duration",
            ],
        ),
        ModelType::Classifier(_) | ModelType::Reranker(_) => (
            ["te_predict_count", "te_predict_success"],
            [
                "te_predict_duration",
                "te_predict_tokenization_duration",
                "te_predict_queue_duration",
                "te_predict_inference_duration",
            ],
        ),
    };
    for name in counters {
        let _ = metrics::counter!(name);
    }
    for name in histograms {
        let _ = metrics::histogram!(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClassifierModel, EmbeddingModel};
    use std::collections::HashMap;

    /// Backticked words of a Markdown table cell or line, e.g. "`te_queue_size`" -> ["te_queue_size"].
    fn code_spans(text: &str) -> Vec<&str> {
        text.split('`').skip(1).step_by(2).collect()
    }

    /// Whether a metric listed under the given `##` section of the docs is exported for `model_type`.
    fn exported_for(section: &str, model_type: &ModelType) -> bool {
        match section {
            "## Embedding metrics" => matches!(model_type, ModelType::Embedding(_)),
            "## Prediction metrics" => !matches!(model_type, ModelType::Embedding(_)),
            _ => true,
        }
    }

    #[test]
    fn documented_metrics_are_exported_before_first_use() {
        let docs = include_str!("../../docs/source/en/metrics.md");

        let methods: Vec<&str> = docs
            .lines()
            .find(|line| line.starts_with("The `method` label is"))
            .map(code_spans)
            .unwrap()
            .into_iter()
            .filter(|word| *word != "method")
            .collect();
        assert!(!methods.is_empty());

        // (name, type, section) of every documented metric, and the documented `err` values.
        let mut documented = Vec::new();
        let mut errs = Vec::new();
        let mut section = "";
        // Body rows of the Markdown tables: the rows below a `|---|` separator.
        let mut in_body = false;
        for row in docs.lines() {
            if row.starts_with("## ") {
                section = row;
            }
            if !row.starts_with('|') || row.starts_with("|-") {
                in_body = row.starts_with("|-");
                continue;
            }
            if !in_body {
                continue;
            }
            let cells: Vec<&str> = row.split('|').map(str::trim).collect();
            let [name] = code_spans(cells[1])[..] else {
                continue;
            };
            if cells[1] != format!("`{name}`") {
                continue;
            }
            if let Some(kind) = ["Counter", "Gauge", "Histogram"]
                .into_iter()
                .find(|kind| cells[2] == *kind)
            {
                documented.push((name, kind.to_lowercase(), section));
            } else if cells.len() == 4 && !name.starts_with("te_") {
                // A row of the `err` table: | `err` | Cause |
                let grpc_only = cells[2].starts_with("gRPC only");
                if !grpc_only || cfg!(feature = "grpc") {
                    errs.push(name);
                }
            }
        }
        assert!(documented
            .iter()
            .any(|(_, _, s)| *s == "## Embedding metrics"));
        assert!(documented
            .iter()
            .any(|(_, _, s)| *s == "## Prediction metrics"));
        assert!(!errs.is_empty());

        let classifier = ClassifierModel {
            id2label: HashMap::new(),
            label2id: HashMap::new(),
        };
        for model_type in [
            ModelType::Embedding(EmbeddingModel {
                pooling: "cls".to_string(),
            }),
            ModelType::Classifier(classifier.clone()),
            ModelType::Reranker(classifier),
        ] {
            let recorder = prometheus_builer("127.0.0.1:0".parse().unwrap(), 0, 32768)
                .unwrap()
                .build_recorder();
            metrics::with_local_recorder(&recorder, || register_metrics(&model_type));
            let rendered = recorder.handle().render();
            let lines: Vec<&str> = rendered.lines().collect();
            let has = |line: &str| lines.contains(&line);

            let expected: Vec<&(&str, String, &str)> = documented
                .iter()
                .filter(|(_, _, section)| exported_for(section, &model_type))
                .collect();
            for (name, kind, _) in &expected {
                assert!(
                    has(&format!("# TYPE {name} {kind}")),
                    "{model_type:?}: {name} missing:\n{rendered}"
                );
                match (kind.as_str(), *name) {
                    (_, "te_request_count" | "te_request_success") => {
                        for method in &methods {
                            assert!(
                                has(&format!("{name}{{method=\"{method}\"}} 0")),
                                "{name} {method}"
                            );
                        }
                    }
                    (_, "te_request_failure") => {}
                    ("histogram", _) => assert!(has(&format!("{name}_count 0")), "{name}"),
                    _ => assert!(has(&format!("{name} 0")), "{name}"),
                }
            }
            for err in &errs {
                assert!(
                    has(&format!("te_request_failure{{err=\"{err}\"}} 0")),
                    "err {err}"
                );
            }

            // Nothing else is registered: no undocumented metric, and nothing for another model type.
            for line in &lines {
                if let Some(rest) = line.strip_prefix("# TYPE ") {
                    let name = rest.split(' ').next().unwrap();
                    assert!(
                        expected.iter().any(|(n, _, _)| *n == name),
                        "{model_type:?}: {name} is exported but not expected"
                    );
                }
            }
            let failures = lines
                .iter()
                .filter(|line| line.starts_with("te_request_failure{"))
                .count();
            assert_eq!(
                failures,
                errs.len(),
                "te_request_failure has undocumented err values"
            );
        }
    }

    #[test]
    fn histogram_boundaries_preserve_existing_buckets() {
        let recorder = prometheus_builer("127.0.0.1:0".parse().unwrap(), 0, 32768)
            .unwrap()
            .build_recorder();
        metrics::with_local_recorder(&recorder, || {
            metrics::histogram!("te_batch_next_size").record(3.0);
            metrics::histogram!("te_batch_next_tokens").record(1536.0);
            metrics::histogram!("te_request_input_length").record(768.0);
        });
        let rendered = recorder.handle().render();
        for (name, highest_power, added_boundary) in [
            ("te_batch_next_size", 12, 3.0),
            ("te_batch_next_tokens", 20, 1536.0),
            ("te_request_input_length", 15, 768.0),
        ] {
            let prefix = format!("{name}_bucket{{le=\"");
            let boundaries: Vec<f64> = rendered
                .lines()
                .filter_map(|line| line.strip_prefix(&prefix))
                .map(|line| line.split('"').next().unwrap().parse().unwrap())
                .filter(|value: &f64| value.is_finite())
                .collect();
            assert!(boundaries.windows(2).all(|pair| pair[0] < pair[1]));
            for power in 0..=highest_power {
                assert!(boundaries.contains(&2.0_f64.powi(power)), "{name}: {power}");
            }
            assert!(boundaries.contains(&added_boundary));
            if name == "te_request_input_length" {
                assert!(boundaries.iter().all(|value| *value <= 32768.0));
            }
        }
    }
}
