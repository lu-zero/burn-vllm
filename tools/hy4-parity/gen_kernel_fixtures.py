#!/usr/bin/env python3
"""Generate the kernel golden fixtures embedded in src/cpu_moe.rs's tests.

usage: gen_kernel_fixtures.py MM_REPACK DOT32_REF RMS_REF

Each argument is the tool of that name from this directory, built against the pinned
oracle (see README.md).
Prints Rust hex literals for:

- Q8_0_ROWS, Q8_0_ACT, Q8_0_GEMV_OUT, Q8_0_PLAIN_OUT: four Q8_0 rows of five
  blocks and a 160-wide activation, chosen so that each wrong variant of both
  kernels (unfused accumulate; fused pair update, unfused tail or shifted lanes
  in the plain dot) changes some output. An odd block count leaves the plain dot
  a scalar tail; five blocks give its lane accumulators a second update.
- DOT32: two 37-wide f32 vectors and the result of `ggml_vec_dot_f32` on them,
  picked so that credible rewrites of its reduction (lane pairing, no fma,
  sequential sum) all change the result.
- RMS: an `rms_norm` of [4096, 1, 1], whose squares lose their low bits in an
  f32 running sum.

Streams are splitmix64: state += GOLDEN before each output, top 24 bits -> f32.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

f32 = np.float32
M64 = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15


def units(seed):
    s = seed
    while True:
        s = (s + GOLDEN) & M64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        z ^= z >> 31
        yield (z >> 40) / (1 << 24)          # exact in f32


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def quantize_q8_0(x):
    """ggml's quantize_row_q8_0: per 32, d = amax / 127 stored as f16, codes to nearest-even."""
    codes = np.zeros((len(x) // 32, 32), np.int64)
    scales = np.zeros(len(x) // 32, np.float32)
    for b in range(len(x) // 32):
        block = x[32 * b:32 * b + 32]
        d = f32(np.abs(block).max() / 127)
        scales[b] = np.float16(d).astype(np.float32)
        inv = f32(1) / d if d else f32(0)
        codes[b] = [int(np.rint(f32(v * inv))) for v in block]      # np.rint: half to even
    return scales, codes


NB = 5          # blocks per row: two pair iterations and an odd tail


def q8_0_models(rows, act):
    """Both kernels for one (weights, activation), plus wrong variants of each.

    Returns {variant: [4 outputs]}; `gemv` and `plain` are the real kernels' arithmetic.
    Five blocks per row give each lane accumulator of the plain dot two updates
    in its pair loop, which is where a fused update would round differently from
    the kernel's rounded one.
    """
    from math import fma
    w = np.frombuffer(bytes(rows), np.uint8).reshape(4, NB, 34)

    def wd(r, b):                                   # the block's f16 scale, little-endian
        return np.frombuffer(w[r, b, 0:2].tobytes(), '<f2')[0].astype(np.float32)

    def wq(r, b):                                   # the block's 32 signed quants
        return [int(c) - 256 if c > 127 else int(c) for c in w[r, b, 2:34]]

    scales, codes = quantize_q8_0(act)
    out = {}
    for name, fused in (('gemv', True), ('gemv_unfused', False)):
        res = []
        for r in range(4):
            acc = f32(0)
            for b in range(NB):
                dot = sum(q * c for q, c in zip(wq(r, b), codes[b]))
                sc = f32(wd(r, b) * scales[b])
                acc = f32(fma(sc, f32(dot), acc)) if fused else f32(acc + f32(sc * f32(dot)))
            res.append(acc)
        out[name] = res
    variants = (('plain', False, True, lambda j: (j // 4) % 4),
                ('plain_pair_fused', True, True, lambda j: (j // 4) % 4),
                ('plain_tail_unfused', False, False, lambda j: (j // 4) % 4),
                ('plain_lanes', False, True, lambda j: j % 4))
    for name, pair_fused, tail_fused, lane in variants:
        res = []
        for r in range(4):
            s0, s1 = np.zeros(4, np.float32), np.zeros(4, np.float32)
            for b in range(0, NB - 1, 2):
                for acc, bi in ((s0, b), (s1, b + 1)):
                    v = np.zeros(4, np.int64)
                    for j in range(32):
                        v[lane(j)] += wq(r, bi)[j] * codes[bi][j]
                    sc = f32(wd(r, bi) * scales[bi])
                    for l in range(4):
                        acc[l] = f32(fma(f32(v[l]), sc, acc[l])) if pair_fused else f32(acc[l] + f32(f32(v[l]) * sc))
            total = f32(f32(f32(s0[0] + s0[1]) + f32(s0[2] + s0[3])) + f32(f32(s1[0] + s1[1]) + f32(s1[2] + s1[3])))
            t = NB - 1
            dot = sum(q * c for q, c in zip(wq(r, t), codes[t]))
            total = f32(fma(f32(dot), f32(wd(r, t) * scales[t]), total)) if tail_fused else f32(total + f32(f32(dot) * f32(wd(r, t) * scales[t])))
            res.append(total)
        out[name] = res
    return out


def q8_0_fixture(mm_repack, work):
    """Random rows and activation until every wrong variant visibly disagrees."""
    for seed in range(1, 4000):
        u = units(seed)
        w = bytearray()
        for _ in range(4 * NB):
            w += np.float16(f32(0.001 + 0.099 * next(u))).view('<u2').tobytes()
            w += bytes(int(next(u) * 256) for _ in range(32))
        act = np.array([f32(next(u) * 2 - 1) for _ in range(32 * NB)], np.float32)
        models = q8_0_models(bytes(w), act)
        wf, af = os.path.join(work, 'q80_w.bin'), os.path.join(work, 'q80_a.bin')
        open(wf, 'wb').write(w)
        act.tofile(af)
        k = str(32 * NB)
        run([mm_repack, 'q8_0', k, '4', wf, af, os.path.join(work, 'q80_repack.bin')])
        run([mm_repack, 'q8_0', k, '4', wf, af, os.path.join(work, 'q80_plain.bin'), 'plain'])
        gemv = np.frombuffer(open(os.path.join(work, 'q80_repack.bin'), 'rb').read(), '<f4')
        plain = np.frombuffer(open(os.path.join(work, 'q80_plain.bin'), 'rb').read(), '<f4')

        def bits(v):
            return np.array([f32(x).view('<u4') for x in v], np.uint32)

        if not (np.array_equal(bits(models['gemv']), gemv.view('<u4')) and np.array_equal(bits(models['plain']), plain.view('<u4'))):
            continue            # the models must reproduce the kernels first
        wrong = all(not np.array_equal(bits(models[k]), ref.view('<u4'))
                    for k, ref in (('gemv_unfused', gemv), ('plain_pair_fused', plain),
                                   ('plain_tail_unfused', plain), ('plain_lanes', plain)))
        if wrong:
            return [('Q8_0_ROWS', w.hex()), ('Q8_0_ACT', act.tobytes().hex()),
                    ('Q8_0_GEMV_OUT', gemv.tobytes().hex()), ('Q8_0_PLAIN_OUT', plain.tobytes().hex())]
    raise SystemExit('no discriminating Q8_0 fixture found')


def red(acc, pairing):
    if pairing == 'ggml':
        s = f32(f32(acc[0] + acc[2]) + f32(acc[1] + acc[3]))
    else:
        s = f32(f32(acc[0] + acc[1]) + f32(acc[2] + acc[3]))
    return f32(f32(s[0] + s[1]) + f32(s[2] + s[3]))


def dot32(a, b, pairing='ggml', fused=True, sequential=False):
    from math import fma
    if sequential:
        t = f32(0)
        for x, y in zip(a, b):
            t = f32(t + f32(x * y))
        return t
    acc = np.zeros((4, 4), np.float32)
    for i in range(0, 32, 16):
        for j in range(4):
            for l in range(4):
                k = i + 4 * j + l
                acc[j, l] = f32(fma(a[k], b[k], acc[j, l])) if fused else f32(acc[j, l] + f32(a[k] * b[k]))
    s = red(acc, pairing)
    for k in range(32, 37):
        s = f32(s + f32(a[k] * b[k]))
    return s


def dot32_fixture(dot32_ref, work):
    path = os.path.join(work, 'dot32.bin')
    for seed in range(1, 1000):
        u = units(seed)
        a = np.array([f32(f32(next(u) * 4) - 2) for _ in range(37)], np.float32)
        b = np.array([f32(f32(next(u) * 4) - 2) for _ in range(37)], np.float32)
        open(path, 'wb').write(a.tobytes() + b.tobytes())
        want = int(run([dot32_ref, path]).strip(), 16)
        if int(dot32(a, b).view('<u4')) != want:
            continue            # the model must reproduce the kernel first
        rewrites = [dot32(a, b, 'alt'), dot32(a, b, fused=False), dot32(a, b, sequential=True)]
        if all(int(r.view('<u4')) != want for r in rewrites):
            return 'DOT32', a.tobytes().hex() + b.tobytes().hex(), '0x%08x' % want
    raise SystemExit('no discriminating f32 dot fixture found')


def rms_fixture(rms_ref):
    return 'RMS', [int(x, 16) for x in run([rms_ref]).split()]


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    mm_repack, dot32_ref, rms_ref = sys.argv[1:4]
    with tempfile.TemporaryDirectory(prefix='hy4-fixtures-') as work:
        for name, hex_ in q8_0_fixture(mm_repack, work):
            print('const %s: &str = "%s";' % (name, hex_))
        name, hex_, want = dot32_fixture(dot32_ref, work)
        print('%s: %s' % (name, hex_))
        print('dot32 want %s' % want)
        name, bits = rms_fixture(rms_ref)
        print('%s want bits %s' % (name, ['0x%08x' % b for b in bits]))


if __name__ == '__main__':
    main()
