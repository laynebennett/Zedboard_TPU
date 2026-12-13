"""Generate jobs for hw/tb/integration/tpu_core_tb.vhd.

Each job is a G x F grid of tiles over random int8 activations (PB8 words in A_BUF), random int8
weights (FB8 words in W_BUF) and random per-channel requant parameters (P_BUF entries). The
expected O_BUF words come from a plain Python matrix product followed by TFLite's requant
(the same reference gen_requant_vectors.py checks against the real model). Output words between
F*8 and O_STRIDE of every pixel group must keep the sentinel byte the testbench fills them with.

File format (all decimal, whitespace separated):
    njobs
    per job:
        G K F a_base w_base o_base o_stride p_base zp act_min act_max
        na, then na lines:  word_addr b0 .. b7        (A_BUF, b_i = pixel i)
        nw, then nw lines:  word_addr b0 .. b7        (W_BUF, b_j = filter j)
        np, then np lines:  entry bias mult rshift    (P_BUF)
        no, then no lines:  word_addr b0 .. b7        (expected O_BUF, b_i = pixel i)

Run from the repo root:
    .venv/Scripts/python.exe hw/tb/gen/gen_tpu_core_vectors.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_requant_vectors import requant  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "hw" / "tb" / "vectors" / "tpu_core_vectors.txt"
SEED = 487
SENTINEL = 90  # 0x5a, written by the testbench into o_buf before every job

# name, G, K, F, a_base, w_base, o_base, o_stride extra, p_base, (zp, act_min, act_max)
JOBS = [
    ("one tile", 1, 8, 1, 0, 0, 0, 0, 0, (0, -128, 127)),
    ("toy layer 4x6x8 -> 4x6x16", 3, 8, 2, 0, 0, 0, 0, 0, (-5, -128, 127)),
    ("im2col first layer, offset bases, gaps", 4, 27, 4, 100, 200, 300, 8, 16, (-128, -128, 127)),
    ("k = 8, new filter group every tile", 8, 8, 8, 1000, 2000, 3000, 0, 64, (3, -128, 127)),
    ("layer-3 shape", 6, 32, 8, 4000, 5000, 6000, 0, 128, (-128, -128, 127)),
    ("one filter group, relu clamp", 16, 8, 1, 7000, 7500, 8000, 0, 200, (-20, -20, 127)),
    ("large k", 2, 300, 3, 9000, 10000, 11000, 4, 300, (10, -100, 100)),
]


def rshift_for(k):
    # aim |output| around tens: acc ~ 74*74*sqrt(k), times mult/2^31 ~ 0.75
    base = max(4, round((74 * 74 * k ** 0.5 * 0.75 / 40)).bit_length() + 1)
    return base


def main():
    rng = random.Random(SEED)
    lines = [str(len(JOBS))]
    for name, G, K, F, a_base, w_base, o_base, o_extra, p_base, (zp, lo, hi) in JOBS:
        o_stride = F * 8 + o_extra
        A = [[rng.randrange(-128, 128) for _ in range(8)] for _ in range(G * K)]  # word g*K+k, byte i
        W = [[rng.randrange(-128, 128) for _ in range(8)] for _ in range(F * K)]  # word f*K+k, byte j
        rs = rshift_for(K)
        P = [(rng.randrange(-(1 << 16), 1 << 16), rng.randrange(1 << 30, 1 << 31), rng.randrange(rs - 2, rs + 3))
             for _ in range(F * 8)]

        lines.append(f"{G} {K} {F} {a_base} {w_base} {o_base} {o_stride} {p_base} {zp} {lo} {hi}")
        lines.append(str(len(A)))
        lines += [f"{a_base + n} " + " ".join(map(str, w)) for n, w in enumerate(A)]
        lines.append(str(len(W)))
        lines += [f"{w_base + n} " + " ".join(map(str, w)) for n, w in enumerate(W)]
        lines.append(str(len(P)))
        lines += [f"{p_base + n} {b} {m} {r}" for n, (b, m, r) in enumerate(P)]

        out = []
        clamped = 0
        for g in range(G):
            for off in range(o_stride):
                if off >= F * 8:
                    out.append((o_base + g * o_stride + off, [SENTINEL] * 8))
                    continue
                f, c = divmod(off, 8)
                bias, mult, rsh = P[f * 8 + c]
                word = []
                for i in range(8):
                    acc = sum(A[g * K + k][i] * W[f * K + k][c] for k in range(K))
                    y = requant(acc, bias, mult, rsh, zp, lo, hi)
                    clamped += y in (lo, hi)
                    word.append(y)
                out.append((o_base + g * o_stride + off, word))
        lines.append(str(len(out)))
        lines += [f"{a} " + " ".join(map(str, w)) for a, w in out]
        total = G * F * 64
        print(f"{name}: G={G} K={K} F={F}, {G * F} tiles, {total} outputs, {100 * clamped / total:.0f}% clamped")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
