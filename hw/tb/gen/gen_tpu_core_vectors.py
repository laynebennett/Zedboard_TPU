"""Generate jobs for hw/tb/integration/tpu_core_tb.vhd.

1x1 jobs: a G x F grid of tiles over random int8 activations (PB8 words in A_BUF), random int8
weights (FB8 words in W_BUF) and random per-channel requant parameters (P_BUF entries). The
expected O_BUF words come from a plain Python matrix product followed by TFLite's requant
(the same reference gen_requant_vectors.py checks against the real model).

Depthwise jobs (docs/architecture/tpu_architecture.md section 13): a random image in row-aligned
PB8 (word (y - y0, xw, c) at a_base + ((y - y0)*in_wg + xw)*C + c, byte i = pixel x = 8*xw + i;
the pixels past in_w in the last word of a row are random junk the hardware must mask), random
3x3 kernels written as block-diagonal W_BUF words (word f*72 + 9*c + 3*dy + dx has byte c =
kernel of channel 8f + c at (dy, dx), the other bytes 0), and the expected output from a plain
3x3 convolution in which every pixel outside the image reads as in_zp. Only rows y0 .. y0+rows-1
are written to A_BUF (a band), so a job that reads outside its band fails.

Output words between F*8 and O_STRIDE of every pixel group must keep the sentinel byte the
testbench fills them with.

File format (all decimal, whitespace separated):
    njobs
    per job:
        mode G K F a_base w_base o_base o_stride p_base zp act_min act_max      (mode 0 = 1x1, 1 = depthwise)
        if mode = 1:  in_w in_h stride pad in_zp in_wg out_wg y0 out_y0 chans
        na, then na lines:  word_addr b0 .. b7        (A_BUF, b_i = pixel i)
        nw, then nw lines:  word_addr b0 .. b7        (W_BUF, b_j = filter / channel j)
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

# 1x1: name, G, K, F, a_base, w_base, o_base, o_stride extra, p_base, (zp, act_min, act_max)
# depthwise: name, "dw", dict of the layer and job (see DW_KEYS)
DW_KEYS = ("in_w", "in_h", "C", "stride", "out_y0", "out_rows", "y0", "rows", "a_base", "w_base", "o_base",
           "o_extra", "p_base", "q", "in_zp")


def dw(name, **kw):
    assert set(kw) == set(DW_KEYS), set(kw) ^ set(DW_KEYS)
    return (name, "dw", kw)


JOBS = [
    ("one tile", 1, 8, 1, 0, 0, 0, 0, 0, (0, -128, 127)),
    ("toy layer 4x6x8 -> 4x6x16", 3, 8, 2, 0, 0, 0, 0, 0, (-5, -128, 127)),
    dw("depthwise toy 3x8x8, stride 1", in_w=8, in_h=3, C=8, stride=1, out_y0=0, out_rows=3, y0=0, rows=3,
       a_base=12000, w_base=12000, o_base=12000, o_extra=0, p_base=400, q=(0, -128, 127), in_zp=-128),
    ("im2col first layer, offset bases, gaps", 4, 27, 4, 100, 200, 300, 8, 16, (-128, -128, 127)),
    ("k = 8, new filter group every tile", 8, 8, 8, 1000, 2000, 3000, 0, 64, (3, -128, 127)),
    dw("depthwise 5x14x16, stride 1, row padding, gaps", in_w=14, in_h=5, C=16, stride=1, out_y0=0, out_rows=5,
       y0=0, rows=5, a_base=12500, w_base=12500, o_base=12500, o_extra=4, p_base=420, q=(-3, -128, 127),
       in_zp=-128),
    ("layer-3 shape", 6, 32, 8, 4000, 5000, 6000, 0, 128, (-128, -128, 127)),
    ("one filter group, relu clamp", 16, 8, 1, 7000, 7500, 8000, 0, 200, (-20, -20, 127)),
    dw("depthwise stride 2, 8x28x8 -> 4x14", in_w=28, in_h=8, C=8, stride=2, out_y0=0, out_rows=4, y0=0, rows=8,
       a_base=13000, w_base=13000, o_base=13000, o_extra=0, p_base=450, q=(5, -128, 127), in_zp=-128),
    ("large k", 2, 300, 3, 9000, 10000, 11000, 4, 300, (10, -100, 100)),
    dw("depthwise band: output rows 3-5 of 9x16x24, y0 = 2, in_zp = -1", in_w=16, in_h=9, C=24, stride=1,
       out_y0=3, out_rows=3, y0=2, rows=5, a_base=13500, w_base=13500, o_base=13500, o_extra=0, p_base=480,
       q=(0, -128, 127), in_zp=-1),
    dw("depthwise stride 2, bottom band: rows 4-6 of 14x14x8 -> 7x7", in_w=14, in_h=14, C=8, stride=2, out_y0=4,
       out_rows=3, y0=8, rows=6, a_base=14000, w_base=14000, o_base=14000, o_extra=0, p_base=500,
       q=(0, -90, 100), in_zp=-128),
    dw("depthwise 7x7x32, stride 1, relu", in_w=7, in_h=7, C=32, stride=1, out_y0=0, out_rows=7, y0=0, rows=7,
       a_base=14500, w_base=14500, o_base=14500, o_extra=0, p_base=520, q=(20, -20, 127), in_zp=-128),
]


def rshift_for(k):
    # aim |output| around tens: acc ~ 74*74*sqrt(k), times mult/2^31 ~ 0.75
    base = max(4, round((74 * 74 * k ** 0.5 * 0.75 / 40)).bit_length() + 1)
    return base


def pw_job(rng, job):
    name, G, K, F, a_base, w_base, o_base, o_extra, p_base, (zp, lo, hi) = job
    o_stride = F * 8 + o_extra
    A = [[rng.randrange(-128, 128) for _ in range(8)] for _ in range(G * K)]  # word g*K+k, byte i
    W = [[rng.randrange(-128, 128) for _ in range(8)] for _ in range(F * K)]  # word f*K+k, byte j
    rs = rshift_for(K)
    P = [(rng.randrange(-(1 << 16), 1 << 16), rng.randrange(1 << 30, 1 << 31), rng.randrange(rs - 2, rs + 3))
         for _ in range(F * 8)]

    lines = [f"0 {G} {K} {F} {a_base} {w_base} {o_base} {o_stride} {p_base} {zp} {lo} {hi}"]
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
    return lines


def dw_job(rng, job):
    name, _, d = job
    in_w, in_h, C, s, y0, rows = d["in_w"], d["in_h"], d["C"], d["stride"], d["y0"], d["rows"]
    zp, lo, hi = d["q"]
    in_zp = d["in_zp"]
    assert C % 8 == 0 and s in (1, 2)
    pad = 1 if s == 1 else 0                     # tflite SAME: stride 1 pads all sides, stride 2 bottom/right
    out_w = in_w if s == 1 else in_w // 2
    in_wg, out_wg = -(-in_w // 8), -(-out_w // 8)
    F, K = C // 8, 72
    G = d["out_rows"] * out_wg
    o_stride = C + d["o_extra"]
    a_base, w_base, o_base, p_base = d["a_base"], d["w_base"], d["o_base"], d["p_base"]

    # image, including the junk pixels past in_w in the last word of each row
    X = [[[rng.randrange(-128, 128) for _ in range(C)] for _ in range(in_wg * 8)] for _ in range(in_h)]
    Wk = [[[rng.randrange(-128, 128) for _ in range(3)] for _ in range(3)] for _ in range(C)]
    rs = rshift_for(9)
    P = [(rng.randrange(-(1 << 16), 1 << 16), rng.randrange(1 << 30, 1 << 31), rng.randrange(rs - 2, rs + 3))
         for _ in range(C)]

    def pix(y, x, c):
        if 0 <= y < in_h and 0 <= x < in_w:
            assert y0 <= y < y0 + rows, f"{name}: needs input row {y}, outside the band"
            return X[y][x][c]
        return in_zp

    A = []
    for yr in range(rows):
        for xw in range(in_wg):
            for c in range(C):
                A.append((a_base + (yr * in_wg + xw) * C + c, [X[y0 + yr][8 * xw + i][c] for i in range(8)]))
    Wb = []
    for f in range(F):
        for k in range(K):
            cl, tap = divmod(k, 9)
            dy, dx = divmod(tap, 3)
            Wb.append((w_base + f * K + k, [Wk[8 * f + cl][dy][dx] if j == cl else 0 for j in range(8)]))
    assert max(a for a, _ in A) < 16384 and max(a for a, _ in Wb) < 16384

    lines = [f"1 {G} {K} {F} {a_base} {w_base} {o_base} {o_stride} {p_base} {zp} {lo} {hi}",
             f"{in_w} {in_h} {s} {pad} {in_zp} {in_wg} {out_wg} {y0} {d['out_y0']} {C}"]
    lines.append(str(len(A)))
    lines += [f"{a} " + " ".join(map(str, w)) for a, w in A]
    lines.append(str(len(Wb)))
    lines += [f"{a} " + " ".join(map(str, w)) for a, w in Wb]
    lines.append(str(len(P)))
    lines += [f"{p_base + n} {b} {m} {r}" for n, (b, m, r) in enumerate(P)]

    out = []
    clamped = 0
    for g in range(G):
        yo, xw = d["out_y0"] + g // out_wg, g % out_wg
        for off in range(o_stride):
            if off >= C:
                out.append((o_base + g * o_stride + off, [SENTINEL] * 8))
                continue
            bias, mult, rsh = P[off]
            word = []
            for i in range(8):
                xo = 8 * xw + i
                acc = sum(pix(s * yo + dy - pad, s * xo + dx - pad, off) * Wk[off][dy][dx]
                          for dy in range(3) for dx in range(3))
                y = requant(acc, bias, mult, rsh, zp, lo, hi)
                clamped += y in (lo, hi)
                word.append(y)
            out.append((o_base + g * o_stride + off, word))
    assert max(a for a, _ in out) < 16384
    lines.append(str(len(out)))
    lines += [f"{a} " + " ".join(map(str, w)) for a, w in out]
    total = G * F * 64
    print(f"{name}: G={G} K={K} F={F}, {G * F} tiles, {total} outputs, {100 * clamped / total:.0f}% clamped")
    return lines


def main():
    rng = random.Random(SEED)
    lines = [str(len(JOBS))]
    for job in JOBS:
        lines += dw_job(rng, job) if job[1] == "dw" else pw_job(rng, job)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
