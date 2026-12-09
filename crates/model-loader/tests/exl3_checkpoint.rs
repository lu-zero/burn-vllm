use std::env;
use std::path::Path;

use model_loader::{Exl3Tensor, ShardedSafeTensors};

fn checkpoint() -> Option<ShardedSafeTensors> {
    let Ok(directory) = env::var("EXL3_CHECKPOINT") else {
        eprintln!("skipping: EXL3_CHECKPOINT is not set");
        return None;
    };
    Some(ShardedSafeTensors::open(Path::new(&directory)).unwrap())
}

#[test]
fn decodes_the_smallest_exl3_tensor() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };

    let mut best: Option<(String, usize, usize)> = None;
    for shard in checkpoint.shards() {
        for tensor in shard.tensors() {
            let Some(prefix) = tensor.name.strip_suffix(".trellis") else {
                continue;
            };
            if tensor.shape.len() != 3 {
                continue;
            }
            let k = tensor.shape[0] * 16;
            let n = tensor.shape[1] * 16;
            if best
                .as_ref()
                .is_none_or(|(_, best_k, best_n)| k * n < best_k * best_n)
            {
                best = Some((prefix.to_string(), k, n));
            }
        }
    }
    let (prefix, k, n) = best.expect("no EXL3 tensors found");
    let shard = checkpoint
        .shards()
        .iter()
        .find(|shard| shard.tensor(&format!("{prefix}.trellis")).is_some())
        .expect("trellis shard");
    let tensor = Exl3Tensor::from_shard(shard, &prefix).unwrap();
    let mut out = vec![0.0f32; k * n];
    tensor.dequantize(&mut out).unwrap();

    assert!(out.iter().all(|value| value.is_finite()));
    let min = out.iter().copied().fold(f32::INFINITY, f32::min);
    let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean = out.iter().sum::<f32>() / out.len() as f32;
    eprintln!(
        "{prefix}: k={k} n={n} bits={} range=[{min}, {max}] mean={mean}",
        tensor.bits
    );
}

/// One real tensor per bit width (3, 4, 5 and 6 all occur in the checkpoint).
/// The smallest tensor of each width is decoded whole, except when it is too
/// large for a test: lm_head is 5120x248320 at 6 bits (5 GiB of f32), so a
/// 128x128 sub-block of its real tiles is decoded instead. Tiles are
/// independent tail-biting streams and 16 divides the Hadamard block size, so
/// the sub-block is a valid EXL3 tensor.
#[test]
fn decodes_every_bit_width() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };

    let mut smallest: [Option<(String, usize, usize, usize)>; 9] = std::array::from_fn(|_| None);
    for shard in checkpoint.shards() {
        for tensor in shard.tensors() {
            let Some(prefix) = tensor.name.strip_suffix(".trellis") else {
                continue;
            };
            if tensor.shape.len() != 3 {
                continue;
            }
            let bits = tensor.shape[2] / 16;
            let k = tensor.shape[0] * 16;
            let n = tensor.shape[1] * 16;
            let slot = &mut smallest[bits];
            if slot
                .as_ref()
                .is_none_or(|(_, best_k, best_n, _)| k * n < best_k * best_n)
            {
                *slot = Some((prefix.to_string(), k, n, bits));
            }
        }
    }

    for (prefix, k, n, bits) in smallest.into_iter().flatten() {
        let shard = checkpoint
            .shards()
            .iter()
            .find(|shard| shard.tensor(&format!("{prefix}.trellis")).is_some())
            .expect("trellis shard");
        let tensor = Exl3Tensor::from_shard(shard, &prefix).unwrap();
        assert_eq!(tensor.bits, bits);

        // Decode whole small tensors; only take a 128x128 sub-block of the
        // huge one (the 6-bit lm_head).
        let sub_trellis: Vec<u8>;
        let mut out;
        let decoded: &[f32] = if k * n <= 100_000_000 {
            out = vec![0.0f32; k * n];
            tensor.dequantize(&mut out).unwrap();
            &out
        } else {
            let (tile_rows, tile_cols) = (8, 8);
            let tile_bytes = 16 * bits * 2;
            let tiles_n = n / 16;
            let mut trellis = Vec::with_capacity(tile_rows * tile_cols * tile_bytes);
            for i in 0..tile_rows {
                for j in 0..tile_cols {
                    let start = (i * tiles_n + j) * tile_bytes;
                    trellis.extend_from_slice(&tensor.trellis[start..start + tile_bytes]);
                }
            }
            sub_trellis = trellis;
            let sub_k = tile_rows * 16;
            let sub_n = tile_cols * 16;
            let sub = Exl3Tensor {
                trellis: &sub_trellis,
                suh: tensor.suh[..sub_k].to_vec(),
                svh: tensor.svh[..sub_n].to_vec(),
                k: sub_k,
                n: sub_n,
                bits,
                codebook: tensor.codebook,
            };
            out = vec![0.0f32; sub_k * sub_n];
            sub.dequantize(&mut out).unwrap();
            &out
        };

        assert!(decoded.iter().all(|value| value.is_finite()));
        let min = decoded.iter().copied().fold(f32::INFINITY, f32::min);
        let max = decoded.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean = decoded.iter().sum::<f32>() / decoded.len() as f32;
        eprintln!(
            "{prefix}: bits={bits} k={k} n={n} decoded={} range=[{min}, {max}] mean={mean}",
            decoded.len()
        );
    }
}
