#!/usr/bin/env python3
"""Systematic Hy4 numeric parity: compare per-op dumps, report first divergence.

Oracle dumps are binary f32 (`s0_<name>-<layer>.bin`, under `l<layer>/` when
per-layer). Our dumps are `{v:.7}` text (`rust_s0_<name>_l<layer>.bin`).
`l_out` order is already `[stream, hidden]` in both; other tensors need explicit
layout normalization before trusting ULP numbers.
"""
import os, struct, sys, math

def rd_bin(p):
    b = open(p, 'rb').read()
    n = len(b) // 4
    return list(struct.unpack('<%df' % n, b))

def rd_txt(p):
    out = []
    for tok in open(p, 'r').read().replace(',', ' ').split():
        try: out.append(float(tok))
        except ValueError: pass
    return out

ORACLE_NAME = {
    'hc_attn_pre': 'hc_pre',
    'hc_attn_post_gate': 'hc_post_gate',
}

def oracle_path(root, name, layer):
    name = ORACLE_NAME.get(name, name)
    a = os.path.join(root, 'l%d' % layer, 's0_%s-%d.bin' % (name, layer))
    b = os.path.join(root, 's0_%s-%d.bin' % (name, layer))
    return a if os.path.exists(a) else (b if os.path.exists(b) else None)

def rust_path(root, name, layer):
    a = os.path.join(root, 'rust_s0_%s_l%d.bin' % (name, layer))
    b = os.path.join(root, 'rust_s0_%s.bin' % name)
    return a if os.path.exists(a) else (b if os.path.exists(b) else None)

def ulp_diff(a, b):
    # max |float32 bit distance| for finite equal-length sequences
    n = min(len(a), len(b)); worst = 0
    for i in range(n):
        if a[i] == b[i]: continue
        xa = struct.pack('<f', a[i]); xb = struct.pack('<f', b[i])
        ia = struct.unpack('<i', xa)[0]; ib = struct.unpack('<i', xb)[0]
        if ia < 0: ia = -0x80000000 - ia
        if ib < 0: ib = -0x80000000 - ib
        worst = max(worst, abs(ia - ib))
    return worst

def compare(name, layer, op, rp):
    a, b = rd_bin(op), rd_txt(rp)
    # Oracle dumps the whole prefill batch; our per-position dump is one token.
    # Take the last token of the oracle tensor when it is a multiple of ours.
    if len(b) and len(a) > len(b) and len(a) % len(b) == 0:
        a = a[-len(b):]
    n = min(len(a), len(b))
    if len(a) != len(b):
        print('LEN  %-12s l%-3d oracle=%d rust=%d' % (name, layer, len(a), len(b)))
    if not n: return None
    x, y = a[:n], b[:n]
    maxabs = max(abs(p-q) for p, q in zip(x, y))
    num = sum(p*q for p, q in zip(x, y))
    den = math.sqrt(sum(p*p for p in x)) * math.sqrt(sum(q*q for q in y)) + 1e-30
    cos = num / den
    # first element not bit-identical
    first = next((i for i, (p, q) in enumerate(zip(x, y)) if struct.pack('<f', p) != struct.pack('<f', q)), None)
    print('%-12s l%-3d n=%-6d max=%.9g ulp=%d cos=%.9f first=%s' %
          (name, layer, n, maxabs, ulp_diff(x, y), cos, str(first)))
    return maxabs, cos, first

def main():
    root_o = os.environ['ORACLE_DIR']; root_r = os.environ['RUST_DIR']
    names = os.environ.get('NAMES', 'l_out').split(',')
    layers = [int(x) for x in os.environ.get('LAYERS', '0,1,5,10,18,20,24,30,41').split(',')]
    print('# name layer n maxabs ulp cos firstdiff')
    for name in names:
        for l in layers:
            op, rp = oracle_path(root_o, name, l), rust_path(root_r, name, l)
            if not op or not rp:
                print('SKIP %-12s l%-3d oracle=%s rust=%s' % (name, l, bool(op), bool(rp))); continue
            compare(name, l, op, rp)

if __name__ == '__main__':
    main()
