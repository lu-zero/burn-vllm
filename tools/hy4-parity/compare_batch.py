#!/usr/bin/env python3
"""Compare oracle batch-prefill dumps ([K, T] tensors) against burn-vllm's
per-position dumps for one position.

usage: compare_batch.py ORACLE_DIR RUST_DIR POS [T] [--layer N] [--pat TEXT]
Oracle files:  s0_<name>-<il>.bin (raw f32 / f16-widened, token dim = ne1).
Rust files:    rust_s0_<name>_l<il>.bin (text, one f32 per line).
The oracle tensor is reshaped (X, T, K) with K inferred from the rust size and
the token slice [:, pos, :] compared bit-for-bit.
"""
import numpy as np
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def read_rust(path):
    return np.loadtxt(path, dtype="<f4", ndmin=1)


def main():
    odir, rdir, pos = sys.argv[1], sys.argv[2], int(sys.argv[3])
    T = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 5
    layer = None
    pat = None
    args = sys.argv[5:]
    for i, a in enumerate(args):
        if a == "--layer":
            layer = int(args[i + 1])
        if a == "--pat":
            pat = args[i + 1]

    total = exact = differing = missing = shapemismatch = 0
    first_bad = None
    for f in sorted(os.listdir(rdir)):
        if not f.startswith("rust_s0_") or not f.endswith(".bin"):
            continue
        base = f[len("rust_s0_"):-len(".bin")]
        if base.endswith(".bin"):
            continue
        if "_l" in base:
            name, ils = base.rsplit("_l", 1)
            if not ils.isdigit():
                continue
            candidates = [f"s0_{name}-{ils}.bin"]
        else:
            name, ils, candidates = base, None, [f"s0_{base}.bin"]
        if layer is not None and ils is not None and int(ils) != layer:
            continue
        if pat is not None and pat not in name:
            continue
        opath = next((os.path.join(odir, c) for c in candidates if os.path.exists(os.path.join(odir, c))), None)
        if opath is None:
            missing += 1
            if first_bad is None:
                first_bad = (base, "missing oracle counterpart")
            continue
        rust = read_rust(os.path.join(rdir, f))
        orc = np.fromfile(opath, dtype="<f4")
        total += 1
        if orc.size % (rust.size * T) != 0:
            shapemismatch += 1
            if first_bad is None:
                first_bad = (base, f"size {orc.size} not {rust.size}*{T}*X")
            continue
        K = rust.size
        X = orc.size // (K * T)
        # Token dim can be ne1 (matmul outputs: [K, T, X]) or the last dim
        # (flash tensors: [K, X, T]). Try both de-interleaves.
        got_a = orc.reshape(X, T, K)[:, pos, :].ravel()
        got_b = orc.reshape(K * X, T)[:, pos]
        na = int((got_a.view("<u4") != rust.view("<u4")).sum())
        nb = int((got_b.view("<u4") != rust.view("<u4")).sum())
        n, got, how = (na, got_a, "ne1") if na <= nb else (nb, got_b, "last")
        if n == 0:
            exact += 1
        else:
            differing += 1
            if first_bad is None:
                first_bad = (f"{base} (layer {ils}) [{how}]", f"{n}/{K} differ, max {float(np.abs(got - rust).max()):.3e}")
    print(f"pos {pos}: compared {total}  exact {exact}  differing {differing}  "
          f"missing {missing}  shape-mismatch {shapemismatch}")
    if first_bad:
        print("first:", first_bad[0], "->", first_bad[1])


if __name__ == "__main__":
    main()
