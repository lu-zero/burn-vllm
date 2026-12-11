#!/usr/bin/env python3
"""Regenerate the checked-in kq_tile reference fixtures.

These are the bytes produced by the python mirror of ggml's K-quant repack from
the deterministic xorshift64 inputs used by `fixture_q4` / `fixture_q6` in
`src/kq_tile.rs`. Run from anywhere:

    python3 tests/fixtures/kq_tile/generate.py

It rewrites the three .bin files next to this script. Requires Python 3.6+
(`struct` half-float support); no third-party packages.
"""

import hashlib
import pathlib
import struct

SEED = 0x243F6A8885A308D3
MASK64 = (1 << 64) - 1
NB = 6  # COLS (1536) / QK_K (256)
Q4_KX8_TILE = 1152
Q6_KX8_TILE = 1680


class Rng:
    """xorshift64, matching the Rust test generator."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        s = self.state
        s ^= (s << 13) & MASK64
        s ^= s >> 7
        s ^= (s << 17) & MASK64
        self.state = s & MASK64
        return self.state


def f16_bits(x):
    """IEEE half bits, round-to-nearest-even (like half::f16::from_f32)."""
    return struct.unpack("<H", struct.pack("<e", x))[0]


def fixture_q4(nb):
    """8 plain q4_K rows (nb superblocks each) with plausible d/dmin."""
    rng = Rng(SEED)
    rows = bytearray()
    for _ in range(8):
        for _ in range(nb):
            rows += struct.pack("<H", f16_bits(0.001 * (1.0 + rng.next() % 1000)))
            rows += struct.pack("<H", f16_bits(0.0001 * (1.0 + rng.next() % 1000)))
            for _ in range(12):
                rows.append(rng.next() & 0xFF)
            for _ in range(128):
                rows.append(rng.next() & 0xFF)
    return bytes(rows)


def fixture_q6(nb):
    """8 plain q6_K rows; the q4 draws are replayed so the streams line up."""
    rng = Rng(SEED)
    for _ in range(8 * nb * 142):
        rng.next()
    rows = bytearray()
    for _ in range(8):
        for _ in range(nb):
            for _ in range(128):
                rows.append(rng.next() & 0xFF)
            for _ in range(64):
                rows.append(rng.next() & 0xFF)
            for _ in range(16):
                rows.append(rng.next() & 0xFF)
            rows += struct.pack("<H", f16_bits(0.001 * (1.0 + rng.next() % 1000)))
    return bytes(rows)


def pack_scales_6bit(out, off, s, m):
    """8 six-bit scales + 8 six-bit mins -> 12 bytes at out[off:off+12]."""
    for i in range(4):
        out[off + i] = (s[i] + ((s[i + 4] & 48) << 2)) & 0xFF
        out[off + i + 4] = (m[i] + ((m[i + 4] & 48) << 2)) & 0xFF
        out[off + i + 8] = ((s[i + 4] & 15) + ((m[i + 4] & 15) << 4)) & 0xFF


def repack_q4_k_8x8(rows, nb):
    row = nb * 144
    assert len(rows) == 8 * row
    tile = bytearray(nb * Q4_KX8_TILE)
    for sb in range(nb):
        t = bytearray(Q4_KX8_TILE)
        for r in range(8):
            base = r * row + sb * 144
            t[r * 2:r * 2 + 2] = rows[base:base + 2]
            t[16 + r * 2:16 + r * 2 + 2] = rows[base + 2:base + 4]
        for i in range(4):
            s = [rows[j * row + sb * 144 + 4 + i] for j in range(8)]
            m = [rows[j * row + sb * 144 + 4 + 4 + i] for j in range(8)]
            s0 = [v & 63 for v in s]
            m0 = [v & 63 for v in m]
            pack_scales_6bit(t, 32 + i * 12, s0, m0)
            s1 = [
                ((s[j] & 192) >> 2) | (rows[j * row + sb * 144 + 4 + 8 + i] & 15)
                for j in range(8)
            ]
            m1 = [
                ((m[j] & 192) >> 2) | ((rows[j * row + sb * 144 + 4 + 8 + i] & 240) >> 4)
                for j in range(8)
            ]
            pack_scales_6bit(t, 32 + 48 + i * 12, s1, m1)
        for i in range(128):
            src = (i % 8) * row + sb * 144 + 16 + (i // 8) * 8
            t[128 + i * 8:128 + i * 8 + 8] = rows[src:src + 8]
        tile[sb * Q4_KX8_TILE:(sb + 1) * Q4_KX8_TILE] = t
    return bytes(tile)


def repack_q6_k_8x8(rows, nb):
    row = nb * 210
    assert len(rows) == 8 * row
    tile = bytearray(nb * Q6_KX8_TILE)
    for sb in range(nb):
        t = bytearray(Q6_KX8_TILE)
        for r in range(8):
            base = r * row + sb * 210 + 208  # plain d at the end of the block
            t[r * 2:r * 2 + 2] = rows[base:base + 2]
        for i in range(8):
            for j in range(16):
                t[16 + j * 8 + i] = rows[i * row + sb * 210 + 192 + j]
        for i in range(128):
            src = (i % 8) * row + sb * 210 + (i // 8) * 8
            t[144 + i * 8:144 + i * 8 + 8] = rows[src:src + 8]
        for i in range(64):
            src = (i % 8) * row + sb * 210 + 128 + (i // 8) * 8
            t[1168 + i * 8:1168 + i * 8 + 8] = rows[src:src + 8]
        tile[sb * Q6_KX8_TILE:(sb + 1) * Q6_KX8_TILE] = t
    return bytes(tile)


def main():
    out = pathlib.Path(__file__).resolve().parent
    files = {
        "syn-gate-tile.bin": repack_q4_k_8x8(fixture_q4(NB), NB),
        "syn-down-tile.bin": repack_q6_k_8x8(fixture_q6(NB), NB),
        "syn-down-plain8.bin": fixture_q6(NB),
    }
    for name, data in files.items():
        (out / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes  sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
