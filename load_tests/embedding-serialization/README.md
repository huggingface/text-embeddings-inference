# Dense embedding serialization benchmark

This model-free benchmark compares the JSON array used by TEI's `/embed` route
with the little-endian float32 payload proposed in
[#864](https://github.com/huggingface/text-embeddings-inference/issues/864).
It uses TEI's JSON serializer version and deterministic synthetic dense vectors.
Run it from the repository root with the pinned Rust toolchain:

```sh
cargo run --locked --release --manifest-path load_tests/embedding-serialization/Cargo.toml
cargo run --locked --release --manifest-path load_tests/embedding-serialization/Cargo.toml -- 128 1536 200
cargo test --locked --manifest-path load_tests/embedding-serialization/Cargo.toml
```

The three optional arguments are batch size, vector dimensions, and timed
iterations. The default is 32 embeddings of 768 dimensions over 200 iterations.
The benchmark prints bytes and median encode and decode time in microseconds.
It verifies that both formats round-trip to the same vectors before timing.
Both decoders build an owned matrix of floats. The binary decoder receives the
shape out of band and checks the payload length before decoding.

These measurements isolate serialization on the machine running the benchmark.
They exclude inference, network latency, HTTP headers, compression, and OpenAI
or gRPC envelopes. The binary format is a benchmark fixture.
