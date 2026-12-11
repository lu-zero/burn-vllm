# kq_tile reference fixtures

Reference byte streams produced by a python mirror of ggml's K-quant repack,
from the deterministic xorshift inputs built by `fixture_q4` / `fixture_q6` in
`src/kq_tile.rs` (seed `0x243F6A8885A308D3`). They are checked in so the tests
compare against a stable source instead of a local `/tmp` scratch directory.

Regenerate them with `python3 generate.py` (standard library only).

| File | Contents | SHA-256 |
|---|---|---|
| `syn-gate-tile.bin` | repacked q4_K 8x8 tile, gate fixture | `b7dc2339398db4634978867ed910b669affc92bc3ad6202b14c1d21f81814e32` |
| `syn-down-tile.bin` | repacked q6_K 8x8 tile, down fixture | `2cc98dbfc51c8bbc7fbe2616a9200a382e6204476136a089dddb8dfd3c5df0c9` |
| `syn-down-plain8.bin` | plain q6_K bytes, down fixture | `31df88fee6a1e8e9b12760db60684ef4a210090f57f0a33979ce510cd268c480` |
