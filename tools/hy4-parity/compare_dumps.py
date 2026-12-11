#!/usr/bin/env python3
"""Compare llama.cpp single-decode tensor dumps with burn-vllm's, bit for bit.

usage: compare_dumps.py ORACLE_DIR RUST_DIR
  ORACLE_DIR  output of dump_single (s0_<name>-<layer>.bin, raw f32)
  RUST_DIR    burn-vllm's HY4_DUMP directory (rust_s0_<name>_l<layer>.bin, text)

Exit status is nonzero when any compared tensor differs. Two tensors are
compared when both sides dump them under the same name and layer:

- the oracle's `engram_out` is the residual AFTER the Engram delta was added;
  burn-vllm dumps the delta itself as `engram_delta`, which has no counterpart
  on the oracle side under that name, so `engram_out` is skipped;
- KV cache cells are compared when the oracle directory holds the widened
  `fa_k-<layer>` tensors, which need `oracle_debug_callbacks.patch`.

Tensors only one side dumps are listed, not compared.
"""
import os
import re
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')


def oracle_key(fname):
    n = fname[len('s0_'):-4]
    m = re.match(r'^(.*)-(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)


def rust_key(fname):
    n = fname[len('rust_s0_'):-4]
    m = re.match(r'^(.*)_l(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)


def layer_order(key):
    return (key[1] if key[1] is not None else -1, key[0])


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    od, rd = sys.argv[1], sys.argv[2]
    om = {oracle_key(f): f for f in os.listdir(od) if f.startswith('s0_') and f.endswith('.bin')}
    rm = {rust_key(f): f for f in os.listdir(rd) if f.startswith('rust_s0_') and f.endswith('.bin')}
    common = sorted(set(om) & set(rm), key=layer_order)
    common = [k for k in common if k[0] != 'engram_out']

    exact, bad, shape = 0, [], []
    for k in common:
        a = np.fromfile(os.path.join(od, om[k]), dtype='<f4')
        b = np.loadtxt(os.path.join(rd, rm[k]), dtype=np.float32).ravel()
        if a.size != b.size:
            shape.append((k, a.size, b.size))
            continue
        if a.size and (a.view('<u4') != b.view('<u4')).any():
            bad.append((k, int((a.view('<u4') != b.view('<u4')).sum()), a.size, float(np.abs(a - b).max())))
        else:
            exact += 1

    kv_bad, kv_n = [], 0
    for layer in range(512):
        op = os.path.join(od, 's0_fa_k-%d.bin' % layer)
        rp = os.path.join(rd, 'rust_s0_kvcell_%d_l41.bin' % layer)
        if not (os.path.exists(op) and os.path.exists(rp)):
            continue
        k = np.fromfile(op, dtype='<f4').reshape(-1, 576)
        ours = np.loadtxt(rp, dtype=np.float32).reshape(-1, 576)
        for cell in range(min(len(k), len(ours))):
            kv_n += 1
            if (k[cell].view('<u4') != ours[cell].view('<u4')).any():
                kv_bad.append((layer, cell))

    print('tensors compared: %d   exact: %d   differing: %d   shape mismatch: %d'
          % (exact + len(bad), exact, len(bad), len(shape)))
    for k, n, size, mx in bad[:12]:
        print('   %-24s layer %-3s bitdiff %d/%d  max %.3e' % (k[0], k[1], n, size, mx))
    if shape:
        print('   shape mismatches (not compared): %s' % ', '.join('%s/%s' % k for k, _, _ in shape[:8]))
    if kv_n:
        print('KV cells compared: %d   differing: %d %s' % (kv_n, len(kv_bad), kv_bad[:8]))
    return 1 if bad or kv_bad else 0


if __name__ == '__main__':
    sys.exit(main())
