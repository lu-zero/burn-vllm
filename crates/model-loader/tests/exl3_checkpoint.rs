use std::env;
use std::path::Path;

use model_loader::{Exl3Tensor, ShardedSafeTensors};

#[test]
fn decodes_the_smallest_exl3_tensor() {
    let Ok(directory) = env::var("EXL3_CHECKPOINT") else {
        eprintln!("skipping: EXL3_CHECKPOINT is not set");
        return;
    };
    let checkpoint = ShardedSafeTensors::open(Path::new(&directory)).unwrap();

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
