use std::{env, hint::black_box, mem::size_of, time::Instant};

const FLOAT_BYTES: usize = size_of::<f32>();

fn synthetic_embeddings(rows: usize, dimensions: usize) -> Vec<Vec<f32>> {
    let mut state = 42u32;
    (0..rows)
        .map(|_| {
            (0..dimensions)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // The high 24 bits are exactly representable as f32.
                    ((state >> 8) as f32 / 8_388_608.0 - 1.0) / (dimensions as f32).sqrt()
                })
                .collect()
        })
        .collect()
}

fn encode_binary(embeddings: &[Vec<f32>]) -> Vec<u8> {
    let count = embeddings.iter().map(Vec::len).sum::<usize>();
    let mut bytes = Vec::with_capacity(count * FLOAT_BYTES);
    for value in embeddings.iter().flatten() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn decode_binary(bytes: &[u8], rows: usize, dimensions: usize) -> Option<Vec<Vec<f32>>> {
    let row_bytes = dimensions.checked_mul(FLOAT_BYTES)?;
    if row_bytes == 0 || bytes.len() != rows.checked_mul(row_bytes)? {
        return None;
    }
    Some(
        bytes
            .chunks_exact(row_bytes)
            .map(|row| {
                row.chunks_exact(FLOAT_BYTES)
                    .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
                    .collect()
            })
            .collect(),
    )
}

fn median_us<T>(iterations: usize, mut run: impl FnMut() -> T) -> f64 {
    for _ in 0..10 {
        black_box(run());
    }
    let mut times = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let result = black_box(run());
        times.push(start.elapsed());
        drop(result);
    }
    times.sort_unstable();
    let lower = times[(times.len() - 1) / 2].as_secs_f64();
    let upper = times[times.len() / 2].as_secs_f64();
    (lower + upper) * 500_000.0
}

fn parse() -> Result<(usize, usize, usize), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.is_empty() {
        return Ok((32, 768, 200));
    }
    let usage = "Usage: tei-embedding-serialization [ROWS DIMENSIONS ITERATIONS]";
    let [rows, dimensions, iterations] = arguments.as_slice() else {
        return Err(usage.into());
    };
    let positive = |value: &str| {
        value
            .parse::<usize>()
            .ok()
            .filter(|number| *number > 0)
            .ok_or_else(|| usage.to_string())
    };
    Ok((
        positive(rows)?,
        positive(dimensions)?,
        positive(iterations)?,
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (rows, dimensions, iterations) = parse()?;
    let embeddings = synthetic_embeddings(rows, dimensions);
    let json = serde_json::to_vec(&embeddings)?;
    let binary = encode_binary(&embeddings);
    assert_eq!(serde_json::from_slice::<Vec<Vec<f32>>>(&json)?, embeddings);
    assert_eq!(
        decode_binary(&binary, rows, dimensions),
        Some(embeddings.clone())
    );

    let json_encode = median_us(iterations, || {
        serde_json::to_vec(black_box(&embeddings)).unwrap()
    });
    let json_decode = median_us(iterations, || {
        serde_json::from_slice::<Vec<Vec<f32>>>(black_box(&json)).unwrap()
    });
    let binary_encode = median_us(iterations, || encode_binary(black_box(&embeddings)));
    let binary_decode = median_us(iterations, || {
        decode_binary(black_box(&binary), rows, dimensions).unwrap()
    });

    println!("{rows} × {dimensions} float32 values, {iterations} iterations per operation");
    println!("format,bytes,encode_median_us,decode_median_us");
    println!("json,{},{json_encode:.2},{json_decode:.2}", json.len());
    println!(
        "binary-f32le,{},{binary_encode:.2},{binary_decode:.2}",
        binary.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_is_row_major_little_endian() {
        let embeddings = vec![vec![1.0, -2.0], vec![0.5, -0.0]];
        let bytes = encode_binary(&embeddings);
        assert_eq!(
            bytes,
            [0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 0, 63, 0, 0, 0, 128]
        );
        assert_eq!(decode_binary(&bytes, 2, 2), Some(embeddings));
    }

    #[test]
    fn binary_rejects_invalid_payload_lengths() {
        assert_eq!(decode_binary(&[0; 7], 1, 2), None);
        assert_eq!(decode_binary(&[0; 9], 1, 2), None);
        assert_eq!(decode_binary(&[], 1, 0), None);
        assert_eq!(decode_binary(&[], 2, usize::MAX), None);
    }
}
