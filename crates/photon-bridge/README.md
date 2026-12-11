# photon-bridge

Small bridge that runs the PHOTON reference model from a `burn-vllm`
checkout on Burn's pure-Rust `flex` backend.

```sh
cargo run                     # tiny random PHOTON forward pass
cargo run -- --bundle model.photon
cargo run -- --bundle model.json --strict
cargo test                    # JSON and binary bundle round-trip
```

This crate has its own Cargo workspace so PHOTON's Burn `0.23.0-pre.3`
dependency does not change the `burn-vllm` root package's `0.23.0-pre.2`
graph. On aarch64, `.cargo/config.toml` enables the `fp16` target feature
required by Burn's `gemm-f16` dependency; `burn-vllm`'s own kernels do not
need it.
