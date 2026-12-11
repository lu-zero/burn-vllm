#!/usr/bin/env python3
"""Generate the flash-attention golden cases for `hy4_model`'s unit test.

usage: gen_flash_fixtures.py FA_KERNEL_ONE [SCRATCH_DIR]
  FA_KERNEL_ONE  tools/hy4-parity/fa_kernel_one, built against the pinned oracle

The input stream must match `unit_stream` in src/hy4_model.rs exactly: splitmix64,
state += GOLDEN before each output, top 24 bits -> f32 in [0, 1). A case is a
query of 576 values and four cached cells, rounded to f16 as the KV cache stores
them. The expected output is the real kernel's (`ggml_flash_attn_ext` with sinks,
one thread), taken as the FNV-1a of the 512 output bits plus the first four.

The oracle's compiler contracts the running sum inside the key loop but not for
the sink. Each case is chosen so that the WRONG contraction for it visibly
disagrees with the kernel; that is checked here with a small model of the kernel.

Prints the Rust literals for `flash_attention_matches_ggml_kernel`.
"""
import ctypes
import os
import subprocess
import sys
from math import fma

import numpy as np

f32 = np.float32
M64 = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15
SCALE = f32(0.0625)          # 1 / sqrt(key_len_mla = 256)


def units(seed):
    s = seed
    while True:
        s = (s + GOLDEN) & M64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        z ^= z >> 31
        yield f32((z >> 40) / (1 << 24))


def case(seed):
    u = units(seed)
    q = np.array([f32(f32(f32(next(u)) * 2) - 1) * f32(0.3) for _ in range(576)], np.float32)
    k = np.array([f32(f32(next(u) * 2) - 1) for _ in range(4 * 576)], np.float32).reshape(4, 576)
    return q, k.astype(np.float16).astype(np.float32)


def expf(v):
    return f32(_libm.expf(float(v)))


_libm = ctypes.CDLL('libm.so.6')
_libm.expf.restype = ctypes.c_float
_libm.expf.argtypes = [ctypes.c_float]


def dot_chunk(a, b):
    """One 64-wide chunk of ggml_vec_dot_f32 on NEON: four accumulators over
    16-element blocks, lane (j, l) taking element 4*j + l of each block."""
    acc = np.zeros((4, 4), np.float32)
    for i in range(0, 64, 16):
        for j in range(4):
            for l in range(4):
                k = i + 4 * j + l
                acc[j, l] = f32(fma(a[k], b[k], acc[j, l]))
    for j in range(2):
        acc[j] = f32(acc[j] + acc[j + 2])
    acc[0] = f32(acc[0] + acc[1])
    return f32(f32(acc[0, 0] + acc[0, 1]) + f32(acc[0, 2] + acc[0, 3]))


def logits(q, cells):
    """ggml_vec_dot_f16_f32 per cell: 64-wide chunks summed in a double accumulator."""
    out = []
    for cell in cells:
        total = 0.0
        for i in range(0, 576, 64):
            total += float(dot_chunk(cell[i:i + 64], q[i:i + 64]))
        out.append(f32(f32(total) * SCALE))
    return out


def model(scores, values, sink, loop_fused, sink_fused):
    """The kernel with the two running-sum contractions chosen independently."""
    m = f32(-np.inf)
    total = f32(0)
    vkq = np.zeros(512, np.float32)
    for s, v in zip(scores, values):
        ms, vs = f32(1), f32(1)
        if s > m:
            old, m = m, s
            ms = expf(old - m)
            vkq = np.array([f32(x * ms) for x in vkq], np.float32)
        else:
            vs = expf(s - m)
        vkq = np.array([np.float32(fma(np.float32(v[i]), vs, vkq[i])) for i in range(512)], np.float32)
        total = np.float32(fma(total, ms, vs)) if loop_fused else f32(total * ms + vs)
    ms, vs = f32(1), f32(1)
    if sink > m:
        ms = expf(m - sink)
        vkq = np.array([f32(x * ms) for x in vkq], np.float32)
    else:
        vs = expf(sink - m)
    total = np.float32(fma(total, ms, vs)) if sink_fused else f32(total * ms + vs)
    return np.array([f32(x * f32(1.0 / total)) for x in vkq], np.float32)


def events(scores, sink):
    m, ev = f32(-np.inf), []
    for j, s in enumerate(scores):
        ev.append(('raise', j) if s > m else ('acc', j))
        m = max(m, s)
    return ev + ([('sink-raise',)] if sink > m else [])


def fnv1a(data):
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & M64
    return h


def kernel(fa_one, scratch, q, cells, sink, tag):
    q.tofile(os.path.join(scratch, tag + '_q.bin'))
    np.float16(cells).view('<u2').tofile(os.path.join(scratch, tag + '_k.bin'))
    np.float16(cells[:, :512]).view('<u2').tofile(os.path.join(scratch, tag + '_v.bin'))
    np.array([sink], np.float32).tofile(os.path.join(scratch, tag + '_s.bin'))
    d = scratch
    subprocess.run([fa_one, f'{d}/{tag}_q.bin', f'{d}/{tag}_k.bin', f'{d}/{tag}_v.bin', f'{d}/{tag}_s.bin',
                    '4', f'{d}/{tag}_o.bin'], check=True, capture_output=True)
    return np.fromfile(f'{d}/{tag}_o.bin', dtype='<f4')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    fa_one = sys.argv[1]
    scratch = sys.argv[2] if len(sys.argv) > 2 else '.'
    os.makedirs(scratch, exist_ok=True)
    found = {}
    # A: the maximum rises again at cell 2 after another cell was accumulated and
    #    the sink stays below it -> only the fused in-loop sum can match.
    # B: four accumulated cells, then the sink raises the maximum -> only the
    #    plain sink sum can match.
    for seed in range(1, 5000):
        q, cells = case(seed)
        scores = logits(q, cells)
        for tag, sink in (('A', f32(-3.0)), ('B', f32(1.0))):
            if tag in found:
                continue
            ev = events(scores, sink)
            pattern = (ev == [('raise', 0), ('acc', 1), ('raise', 2), ('acc', 3)] if tag == 'A' else
                       ev[:3] == [('raise', 0), ('acc', 1), ('acc', 2)] and ('sink-raise',) in ev)
            if not pattern:
                continue
            out = kernel(fa_one, scratch, q, cells, sink, tag)
            if int((model(scores, cells[:, :512], sink, True, False).view('<u4') != out.view('<u4')).sum()):
                continue            # our model must reproduce the kernel first
            wrong = model(scores, cells[:, :512], sink, loop_fused=(tag == 'B'), sink_fused=(tag == 'B'))
            if int((wrong.view('<u4') != out.view('<u4')).sum()) > 100:
                found[tag] = (seed, sink, ev, '0x%016x' % fnv1a(out.tobytes()),
                              ['0x%08x' % u for u in out.view('<u4')[:4]])
        if len(found) == 2:
            break
    for tag in 'AB':
        print(tag, found.get(tag, 'NOT FOUND'))


if __name__ == '__main__':
    main()
