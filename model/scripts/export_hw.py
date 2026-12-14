"""Plan an exported int8 model for the TPU and check the plan bit-for-bit against the golden data.

Reads what export_tflite.py wrote (weights/<name>.json + .bin, golden/<sample>/) and writes, in
<out>/hw/:
    <name>_hw.bin    the TPU blob: per TPU layer its W_BUF words (FB8, im2col FB8 or
                     block-diagonal depthwise words) and its P_BUF entries {bias, mult, rshift, 0},
                     64-byte aligned, ready to copy into the buffers unchanged
    <name>_hw.h      C tables for the board: layers, tpu jobs and the step list
    <name>_hw.json   the same, for Python tools
    <name>_hw_load.tcl  xsct script that downloads the blob, one golden sample's input and its
                     golden outputs into ddr at 0x10000000 over jtag, for the board run

The plan is a flat list of steps the board walks in order:
    COPY dst_space dst_off src_space src_off len   (cdma; spaces BLOB, ACT, ABUF, WBUF, OBUF, PBUF)
    RUN  job                                       (tpu_start + tpu_wait)
    CPU  layer                                     (quantize, im2col, mean: the few cpu steps)
ACT is one DDR arena holding the model input and every layer's output.

Layouts (docs/architecture/tpu_architecture.md sections 3 and 13.4):
    activations: row-aligned PB8, [H][ceil(W/8)][C][8], byte i of word (y, xw, c) = pixel 8*xw + i
    1x1 weights: FB8, [ceil(N/8)][K][8]; depthwise: block-diagonal, word f*72 + 9c + 3dy + dx
    has byte c = kernel of channel 8f + c at (dy, dx), the other bytes 0

The self-check runs every step on a NumPy model of the DDR arena, the four buffers and the TPU job
semantics (the same as tpu_core_tb's expected outputs) and compares every layer's output with
TFLite's golden output. Exit code 1 on any difference.

Usage (from the repo root):
    .venv/Scripts/python.exe model/scripts/export_hw.py model/mobilenet_v1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORDS = 16384            # 64-bit words in A_BUF, W_BUF and O_BUF
P_ENTRIES = 1024         # 128-bit entries in P_BUF
SPACES = ["BLOB", "ACT", "ABUF", "WBUF", "OBUF", "PBUF"]
STEP_COPY, STEP_RUN, STEP_CPU = 1, 2, 3
KINDS = ["CPU_QUANTIZE", "TPU_IM2COL", "TPU_1X1", "TPU_DEPTHWISE", "CPU_MEAN", "TPU_FC", "CPU_NONE"]
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def cdiv(a, b):
    return -(-a // b)


def align(n, a=64):
    return cdiv(n, a) * a


# --------------------------------------------------------------------------------------------
# fixed-point helpers (same as export_tflite.py, repeated so this script needs no tensorflow)
# --------------------------------------------------------------------------------------------
def srdhm(a, b):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    ab = a * b
    s = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    res = np.where(s >= 0, s >> 31, -((-s) >> 31))
    return np.where((a == INT32_MIN) & (b == INT32_MIN), INT32_MAX, res)


def rdbpot(x, e):
    x = np.asarray(x, dtype=np.int64)
    e = np.asarray(e, dtype=np.int64)
    mask = (np.int64(1) << e) - 1
    return (x >> e) + ((x & mask) > ((mask >> 1) + (x < 0)))


def mbqm(x, mult, shift):
    shift = np.asarray(shift, dtype=np.int64)
    x = np.asarray(x, dtype=np.int64) * (np.int64(1) << np.maximum(shift, 0))
    return rdbpot(srdhm(x, mult), np.maximum(-shift, 0))


def quantize_multiplier(real):
    import math
    if real == 0.0:
        return 0, 0
    m, shift = math.frexp(real)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        shift += 1
    return q, shift


def hw_requant(acc, bias, mult, rshift, zp, lo, hi):
    """The tpu's requant lane: 32-bit wrapping bias add, srdhm, rounding right shift, zp, clamp."""
    x = (np.asarray(acc, dtype=np.int64) + bias + (1 << 31)) % (1 << 32) - (1 << 31)
    y = rdbpot(srdhm(x, mult), rshift) + zp
    return np.clip(y, lo, hi).astype(np.int8)


# --------------------------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------------------------
def to_pb8(t, cpad):
    """HxWxC int8 -> row-aligned PB8 bytes [H][WG][Cpad][8] (padding pixels and channels are 0)."""
    H, W, C = t.shape
    WG = cdiv(W, 8)
    big = np.zeros((H, WG * 8, cpad), dtype=np.int8)
    big[:, :W, :C] = t
    return big.reshape(H, WG, 8, cpad).transpose(0, 1, 3, 2).copy()


def from_pb8(buf, H, W, C, cpad):
    WG = cdiv(W, 8)
    t = np.asarray(buf, dtype=np.int8).reshape(H, WG, cpad, 8).transpose(0, 1, 3, 2).reshape(H, WG * 8, cpad)
    return t[:, :W, :C]


# --------------------------------------------------------------------------------------------
# planning
# --------------------------------------------------------------------------------------------
class Plan:
    def __init__(self):
        self.blob = bytearray()
        self.act_bytes = 0
        self.layers = []
        self.jobs = []
        self.steps = []
        self.cur = 0        # layer the next steps belong to

    def blob_add(self, arr):
        off = align(len(self.blob))
        self.blob += bytes(off - len(self.blob))
        self.blob += np.ascontiguousarray(arr).tobytes()
        return off

    def act_alloc(self, n):
        off = align(self.act_bytes)
        self.act_bytes = off + n
        return off

    def copy(self, dst, dst_off, src, src_off, n):
        assert n > 0 and n % 8 == 0
        self.steps.append(dict(type=STEP_COPY, layer=self.cur, dst=SPACES.index(dst), dst_off=dst_off,
                               src=SPACES.index(src), src_off=src_off, len=n))

    def run(self, **job):
        full = dict(num_g=0, num_k=0, num_f=0, a_base=0, w_base=0, o_base=0, o_stride=0, p_base=0,
                    out_zp=0, act_min=-128, act_max=127, mode=0, in_w=0, in_h=0, stride=0, in_zp=0,
                    y0=0, out_y0=0)
        assert set(job) <= set(full), set(job) - set(full)
        full.update(job)
        self.jobs.append(full)
        self.steps.append(dict(type=STEP_RUN, layer=self.cur, job=len(self.jobs) - 1))

    def cpu(self, layer):
        self.steps.append(dict(type=STEP_CPU, layer=layer))  # layer is also the cpu step's argument


def p_entries(bf, mult, shift, cpad):
    assert np.all(shift <= 0) and np.all(-shift <= 31), "the tpu only has right shifts"
    p = np.zeros((cpad, 4), dtype=np.int32)
    n = len(bf)
    p[:n, 0] = bf
    p[:n, 1] = mult
    p[:n, 2] = -shift
    return p.astype("<i4")


def plan_matmul(P, L, G, K, F, a_off, w_off, p_off, out_off):
    """g x f grid of 1x1-style tiles: A words g*K + k at ACT a_off, output row-aligned with 8F channels."""
    o_stride = 8 * F
    assert 8 * F <= P_ENTRIES
    P.copy("PBUF", 0, "BLOB", p_off, 16 * 8 * F)
    fc = min(F, WORDS // K, 128)
    gc = min(G, WORDS // K, WORDS // o_stride)
    assert fc >= 1 and gc >= 1, f"layer {L['index']} does not fit the buffers"
    if fc == F:
        P.copy("WBUF", 0, "BLOB", w_off, 8 * F * K)
    q = dict(out_zp=L["out_zp"], act_min=L["act_min"], act_max=L["act_max"])
    for g0 in range(0, G, gc):
        gn = min(gc, G - g0)
        P.copy("ABUF", 0, "ACT", a_off + 8 * g0 * K, 8 * gn * K)
        for f0 in range(0, F, fc):
            fn = min(fc, F - f0)
            if fc < F:
                P.copy("WBUF", 0, "BLOB", w_off + 8 * f0 * K, 8 * fn * K)
            P.run(num_g=gn, num_k=K, num_f=fn, a_base=0, w_base=0, o_base=8 * f0, o_stride=o_stride,
                  p_base=8 * f0, **q)
        P.copy("ACT", out_off + 8 * g0 * o_stride, "OBUF", 0, 8 * gn * o_stride)


def plan_depthwise(P, L, in_off, w_off, p_off, out_off):
    _, H, W, C = L["in_shape"]
    _, OH, OW, _ = L["out_shape"]
    s = L["stride_h"]
    pad = 1 if s == 1 else 0
    assert C % 8 == 0 and L["pad_top"] == pad and L["pad_left"] == pad and L["k_h"] == 3 and s in (1, 2)
    assert OW == cdiv(W, s)
    in_row, out_row = cdiv(W, 8) * C, cdiv(OW, 8) * C
    F = C // 8
    P.copy("WBUF", 0, "BLOB", w_off, 8 * F * 72)
    P.copy("PBUF", 0, "BLOB", p_off, 16 * C)
    R = 1
    while R < OH and (s * R + 3) * in_row <= WORDS and (R + 1) * out_row <= WORDS:
        R += 1
    assert (s * (R - 1) + 3) * in_row <= WORDS and R * out_row <= WORDS, f"layer {L['index']}: no band fits"
    for oy0 in range(0, OH, R):
        rn = min(R, OH - oy0)
        y0 = max(0, s * oy0 - pad)
        y1 = min(H, s * (oy0 + rn - 1) - pad + 3)
        P.copy("ABUF", 0, "ACT", in_off + 8 * y0 * in_row, 8 * (y1 - y0) * in_row)
        P.run(num_g=rn * cdiv(OW, 8), num_k=72, num_f=F, o_stride=C, out_zp=L["out_zp"], act_min=L["act_min"],
              act_max=L["act_max"], mode=1, in_w=W, in_h=H, stride=s, in_zp=L["in_zp"], y0=y0, out_y0=oy0)
        P.copy("ACT", out_off + 8 * oy0 * out_row, "OBUF", 0, 8 * rn * out_row)


def build(layers, blob):
    def arr(L, off_key, dtype, shape=None):
        n = int(np.prod(shape)) if shape else L["w_bytes"] if off_key == "w_off" else None
        if n is None:
            n = L["out_shape"][-1]
        a = np.frombuffer(blob, dtype=np.dtype(dtype).newbyteorder("<"), count=n, offset=L[off_key])
        return a.reshape(shape) if shape else a

    P = Plan()
    producer = {}
    for L in layers:
        k = L["index"]
        P.cur = k
        op = L["op"]
        src = producer.get(L["input_tensor"])
        h = dict(index=k, op=op, kind="CPU_NONE", in_layer=-1 if src is None else src["index"],
                 in_off=-1 if src is None else src["out_off"], out_off=-1, layout="none",
                 out_h=0, out_w=0, out_c=0, out_cpad=0, in_zp=L["in_zp"], out_zp=L["out_zp"],
                 q_mult=0, q_shift=0, im2col_off=-1, k=L["k_h"], stride=L["stride_h"], pad_top=L["pad_top"],
                 pad_left=L["pad_left"])
        if op == "QUANTIZE" and not P.layers:                  # the model input
            _, H, W, C = L["out_shape"]
            h["in_off"] = P.act_alloc(H * W * C)            # the uint8 model input
            h.update(kind="CPU_QUANTIZE", layout="nhwc", out_h=H, out_w=W, out_c=C, out_cpad=C,
                     out_off=P.act_alloc(H * W * C))
            h["q_mult"], h["q_shift"] = quantize_multiplier(L["in_scale"] / L["out_scale"])
            P.cpu(k)
        elif op == "CONV_2D" and L["k_h"] > 1:             # first layer: im2col on the cpu, then 1x1 jobs
            assert src["layout"] == "nhwc"
            _, OH, OW, N = L["out_shape"]
            K = L["k_h"] * L["k_w"] * L["in_shape"][3]
            F = cdiv(N, 8)
            G = OH * cdiv(OW, 8)
            w = arr(L, "w_off", np.int8, L["w_shape"]).reshape(N, K)
            fb8 = np.zeros((F * 8, K), dtype=np.int8)
            fb8[:N] = w
            fb8 = fb8.reshape(F, 8, K).transpose(0, 2, 1)
            bf, mult, shift = arr(L, "bf_off", np.int32), arr(L, "mult_off", np.int32), arr(L, "shift_off", np.int32)
            w_off = P.blob_add(fb8)
            p_off = P.blob_add(p_entries(bf, mult, shift, F * 8))
            h.update(kind="TPU_IM2COL", layout="pb8", out_h=OH, out_w=OW, out_c=N, out_cpad=F * 8,
                     im2col_off=P.act_alloc(8 * G * K), out_off=P.act_alloc(8 * G * F * 8))
            P.cpu(k)
            plan_matmul(P, L, G, K, F, h["im2col_off"], w_off, p_off, h["out_off"])
        elif op == "CONV_2D":                               # 1x1 conv, including the classifier
            _, OH, OW, N = L["out_shape"]
            K = L["in_shape"][3]
            F = cdiv(N, 8)
            G = OH * cdiv(OW, 8)
            assert src["layout"] == "pb8" and src["out_cpad"] == K and L["k_h"] == 1
            w = arr(L, "w_off", np.int8, L["w_shape"]).reshape(N, K)
            fb8 = np.zeros((F * 8, K), dtype=np.int8)
            fb8[:N] = w
            fb8 = fb8.reshape(F, 8, K).transpose(0, 2, 1)
            bf, mult, shift = arr(L, "bf_off", np.int32), arr(L, "mult_off", np.int32), arr(L, "shift_off", np.int32)
            w_off = P.blob_add(fb8)
            p_off = P.blob_add(p_entries(bf, mult, shift, F * 8))
            h.update(kind="TPU_FC" if OH * OW == 1 else "TPU_1X1", layout="pb8", out_h=OH, out_w=OW, out_c=N,
                     out_cpad=F * 8, out_off=P.act_alloc(8 * G * F * 8))
            plan_matmul(P, L, G, K, F, h["in_off"], w_off, p_off, h["out_off"])
        elif op == "DEPTHWISE_CONV_2D":
            _, OH, OW, C = L["out_shape"]
            F = C // 8
            assert src["layout"] == "pb8" and src["out_cpad"] == C
            w = arr(L, "w_off", np.int8, L["w_shape"])[0]   # 3 x 3 x C
            bd = np.zeros((F, 8, 9, 8), dtype=np.int8)      # [f][c][tap][byte]
            for c in range(8):
                bd[:, c, :, c] = w.reshape(9, F, 8)[:, :, c].T
            bf, mult, shift = arr(L, "bf_off", np.int32), arr(L, "mult_off", np.int32), arr(L, "shift_off", np.int32)
            w_off = P.blob_add(bd.reshape(F, 72, 8))
            p_off = P.blob_add(p_entries(bf, mult, shift, C))
            h.update(kind="TPU_DEPTHWISE", layout="pb8", out_h=OH, out_w=OW, out_c=C, out_cpad=C,
                     out_off=P.act_alloc(8 * OH * cdiv(OW, 8) * C))
            plan_depthwise(P, L, h["in_off"], w_off, p_off, h["out_off"])
        elif op == "MEAN":
            assert src["layout"] == "pb8" and L["axes"] == [1, 2]
            C = L["out_shape"][-1]
            # tflite's integer mean folds 1/n into the multiplier (reduce.cc): sum(x - in_zp) is then
            # requantized once with (mult << sh) / n and shift - sh
            n = src["out_h"] * src["out_w"]
            m, sft = quantize_multiplier(L["in_scale"] / L["out_scale"])
            sh = min(int(n).bit_length() - 1, 32, 31 + sft)
            h.update(kind="CPU_MEAN", layout="pb8", out_h=1, out_w=1, out_c=C, out_cpad=src["out_cpad"],
                     out_off=P.act_alloc(8 * src["out_cpad"]), q_mult=(m << sh) // n, q_shift=sft - sh)
            P.cpu(k)
        else:                                               # reshape, softmax, output quantize: not needed
            pass                                            # for the class ranking (taken from the logits)
        P.layers.append(h)
        if h["out_off"] >= 0:
            producer[L["output_tensor"]] = h
    return P


# --------------------------------------------------------------------------------------------
# numpy model of the board running the plan
# --------------------------------------------------------------------------------------------
def cpu_step(h, L, src, act):
    if h["kind"] == "CPU_QUANTIZE":
        n = h["out_h"] * h["out_w"] * h["out_c"]
        x = act[h["in_off"]:h["in_off"] + n].view(np.uint8).astype(np.int64)
        y = mbqm(x - L["in_zp"], h["q_mult"], h["q_shift"]) + L["out_zp"]
        act[h["out_off"]:h["out_off"] + n] = np.clip(y, -128, 127).astype(np.int8)
    elif h["kind"] == "TPU_IM2COL":
        _, H, W, C = L["in_shape"]
        OH, OW = h["out_h"], h["out_w"]
        s, kh, kw = L["stride_h"], L["k_h"], L["k_w"]
        x = act[src["out_off"]:src["out_off"] + H * W * C].reshape(H, W, C)
        big = np.full((H + kh + s * 8, W + kw + s * 8, C), L["in_zp"], dtype=np.int8)
        big[L["pad_top"]:L["pad_top"] + H, L["pad_left"]:L["pad_left"] + W] = x
        OWp = cdiv(OW, 8) * 8
        cols = np.stack([big[dy:dy + s * OH:s, dx:dx + s * OWp:s, :] for dy in range(kh) for dx in range(kw)],
                        axis=2)                              # OH x OWp x taps x C
        K = kh * kw * C
        a = cols.reshape(OH, OWp // 8, 8, K).transpose(0, 1, 3, 2)   # [yo][xw][k][i]
        act[h["im2col_off"]:h["im2col_off"] + a.size] = a.reshape(-1)
    elif h["kind"] == "CPU_MEAN":
        H, W, cp = src["out_h"], src["out_w"], src["out_cpad"]
        n = 8 * H * cdiv(W, 8) * cp
        x = from_pb8(act[src["out_off"]:src["out_off"] + n], H, W, cp, cp).astype(np.int64)
        acc = (x - L["in_zp"]).sum(axis=(0, 1))
        acc = mbqm(acc, h["q_mult"], h["q_shift"])
        y = np.clip(acc + L["out_zp"], L["act_min"], L["act_max"]).astype(np.int8)
        act[h["out_off"]:h["out_off"] + 8 * cp] = to_pb8(y.reshape(1, 1, cp), cp).reshape(-1)


def run_job(j, bufs, a_valid):
    abuf, wbuf, obuf, pbuf = bufs
    G, K, F = j["num_g"], j["num_k"], j["num_f"]
    p = pbuf[j["p_base"]:j["p_base"] + 8 * F]
    bias, mult, rsh = p[:, 0].astype(np.int64), p[:, 1].astype(np.int64), p[:, 2].astype(np.int64)
    if j["mode"] == 0:
        assert a_valid[0] <= j["a_base"] and j["a_base"] + G * K <= a_valid[1], "1x1 job reads unloaded a_buf words"
        A = abuf[j["a_base"]:j["a_base"] + G * K].reshape(G, K, 8).astype(np.float64)
        W = wbuf[j["w_base"]:j["w_base"] + F * K].reshape(F, K, 8).astype(np.float64)
        acc = np.einsum("gki,fkc->gfci", A, W, optimize=True).round().astype(np.int64)   # exact below 2^53
        acc = acc.reshape(G, 8 * F, 8)
    else:
        s, in_w, in_h, C = j["stride"], j["in_w"], j["in_h"], 8 * F
        pad = 1 if s == 1 else 0
        in_wg, out_wg = cdiv(in_w, 8), cdiv(cdiv(in_w, s), 8)
        g = np.arange(G)
        yo = j["out_y0"] + g // out_wg
        xo = 8 * (g % out_wg)[:, None] + np.arange(8)[None, :]                 # G x 8
        t = np.arange(9)
        y = (s * yo - pad)[:, None, None] + (t // 3)[None, None, :]            # G x 1 x 9
        x = (s * xo - pad)[:, :, None] + (t % 3)[None, None, :]                # G x 8 x 9
        y = np.broadcast_to(y, x.shape)
        inside = (y >= 0) & (y < in_h) & (x >= 0) & (x < in_w)
        word = j["a_base"] + ((y - j["y0"]) * in_wg + np.where(inside, x, 0) // 8) * C
        assert np.all(~inside | ((word >= a_valid[0]) & (word + C <= a_valid[1]))), "depthwise reads outside its band"
        px = abuf[np.where(inside, word, 0)[..., None] + np.arange(C), np.where(inside, x, 0)[..., None] % 8]
        px = np.where(inside[..., None], px.astype(np.int64), j["in_zp"])        # G x 8 x 9 x C
        ch = np.arange(C)
        wt = wbuf[j["w_base"] + (ch // 8)[:, None] * 72 + 9 * (ch % 8)[:, None] + t[None, :], (ch % 8)[:, None]]
        acc = np.einsum("gitc,ct->gci", px, wt.astype(np.int64))              # G x C x 8
    out = hw_requant(acc, bias[None, :, None], mult[None, :, None], rsh[None, :, None], j["out_zp"],
                     j["act_min"], j["act_max"])
    rows = j["o_base"] + np.arange(G)[:, None] * j["o_stride"] + np.arange(8 * F)[None, :]
    obuf[rows] = out


def simulate(P, layers, sample_dir):
    act = np.zeros(P.act_bytes, dtype=np.int8)
    blob = np.frombuffer(bytes(P.blob), dtype=np.int8)
    abuf = np.zeros((WORDS, 8), dtype=np.int8)
    wbuf = np.zeros((WORDS, 8), dtype=np.int8)
    obuf = np.zeros((WORDS, 8), dtype=np.int8)
    pbuf = np.zeros((P_ENTRIES, 4), dtype=np.int32)
    a_valid = [0, 0]
    first = P.layers[0]
    x = np.fromfile(sample_dir / "input.bin", dtype=np.uint8)
    act[first["in_off"]:first["in_off"] + x.size] = x.view(np.int8)
    by_index = {h["index"]: h for h in P.layers}

    def flat(space):
        return {"BLOB": blob, "ACT": act, "ABUF": abuf.reshape(-1), "WBUF": wbuf.reshape(-1),
                "OBUF": obuf.reshape(-1), "PBUF": pbuf.view(np.int8).reshape(-1)}[space]

    for st in P.steps:
        if st["type"] == STEP_COPY:
            d, s_ = SPACES[st["dst"]], SPACES[st["src"]]
            flat(d)[st["dst_off"]:st["dst_off"] + st["len"]] = flat(s_)[st["src_off"]:st["src_off"] + st["len"]]
            if d == "ABUF":
                a_valid = [st["dst_off"] // 8, (st["dst_off"] + st["len"]) // 8]
        elif st["type"] == STEP_RUN:
            run_job(P.jobs[st["job"]], (abuf, wbuf, obuf, pbuf), a_valid)
        else:
            h = by_index[st["layer"]]
            src = by_index.get(h["in_layer"])
            cpu_step(h, layers[st["layer"]], src, act)

    bad = 0
    for h in P.layers:
        if h["out_off"] < 0:
            continue
        gold = np.fromfile(sample_dir / f"{h['index']:02d}_{h['op'].lower()}.bin", dtype=np.int8)
        gold = gold.reshape(h["out_h"], h["out_w"], h["out_c"])
        if h["layout"] == "nhwc":
            got = act[h["out_off"]:h["out_off"] + gold.size].reshape(gold.shape)
        else:
            n = 8 * h["out_h"] * cdiv(h["out_w"], 8) * h["out_cpad"]
            got = from_pb8(act[h["out_off"]:h["out_off"] + n], h["out_h"], h["out_w"], h["out_c"], h["out_cpad"])
        diff = int(np.count_nonzero(got != gold))
        if diff:
            bad += 1
            print(f"   MISMATCH layer {h['index']:2d} {h['kind']}: {diff}/{gold.size} bytes differ")
    logits_layer = [h for h in P.layers if h["kind"] == "TPU_FC"][-1]
    n = 8 * logits_layer["out_cpad"]
    logits = from_pb8(act[logits_layer["out_off"]:logits_layer["out_off"] + n], 1, 1, logits_layer["out_c"],
                      logits_layer["out_cpad"]).reshape(-1)
    top5 = np.argsort(-logits.astype(np.int32), kind="stable")[:5]
    return bad, [int(c) for c in top5]


# --------------------------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------------------------
def byte_sum(b):
    return int(np.frombuffer(b, dtype=np.uint8).sum(dtype=np.uint64)) & 0xffffffff


def board_data(model_dir, name, P, sample):
    """Where the blob, one sample's input and its golden outputs go in ddr (offsets from DATA_BASE)."""
    sdir = model_dir / "golden" / sample
    files = [("blob", model_dir / "hw" / f"{name}_hw.bin", -1), ("input", sdir / "input.bin", -1)]
    for h in P.layers:
        if h["out_off"] >= 0:
            files.append(("golden", sdir / f"{h['index']:02d}_{h['op'].lower()}.bin", h["index"]))
    off = 0
    out = []
    for what, f, layer in files:
        data = bytes(P.blob) if what == "blob" else f.read_bytes()
        out.append(dict(what=what, file=f, layer=layer, off=off, bytes=len(data), sum=byte_sum(data)))
        off = align(off + len(data), 4096)
    return dict(sample=sample, files=out, total=off)


def board_data_c(name, P, board):
    N = name.upper() + "_HW"
    blob, inp = board["files"][0], board["files"][1]
    gold = board["files"][2:]
    out = [
        "//board data: export_hw.py also writes <name>_hw_load.tcl, which downloads these files into ddr",
        "//at DATA_BASE over jtag (flash_vitis -load_tcl ...); offsets are from DATA_BASE",
        f"//golden sample: {board['sample']}",
        f"#ifndef {N}_DATA_BASE",
        f"#define {N}_DATA_BASE 0x10000000u",
        "#endif",
        f"#define {N}_DATA_BYTES {board['total']}u",
        f"#define {N}_BLOB_OFF {blob['off']}u",
        f"#define {N}_BLOB_SUM {blob['sum']}u//sum of the bytes, mod 2^32",
        f"#define {N}_INPUT_OFF {inp['off']}u",
        f"#define {N}_INPUT_BYTES {inp['bytes']}u",
        f"#define {N}_INPUT_SUM {inp['sum']}u",
        f"#define {N}_NUM_GOLDEN {len(gold)}u",
        "",
        "#ifndef TPU_PLAN_GOLDEN_TYPE",
        "#define TPU_PLAN_GOLDEN_TYPE",
        "typedef struct {",
        "    int32_t layer;",
        "    uint32_t off;//ddr offset from DATA_BASE",
        "    uint32_t bytes;//out_h*out_w*out_c, int8 nhwc as tflite writes it",
        "    const char* file;//the same data, relative to the repo root",
        "} tpu_plan_golden;",
        "#endif",
        "",
        f"static const tpu_plan_golden {name}_hw_golden[{N}_NUM_GOLDEN] = {{",
    ]
    root = board["root"]
    for g in gold:
        out.append(f'    {{{g["layer"]}, {g["off"]}u, {g["bytes"]}u, "{g["file"].resolve().relative_to(root).as_posix()}"}},')
    out += ["};", f'#define {N}_BLOB_FILE "{blob["file"].resolve().relative_to(root).as_posix()}"',
            f'#define {N}_INPUT_FILE "{inp["file"].resolve().relative_to(root).as_posix()}"', ""]
    return out


def write_load_tcl(path, board):
    lines = ["# generated by model/scripts/export_hw.py, do not edit",
             f"# downloads the tpu plan's data into ddr over jtag (golden sample {board['sample']})",
             "# sourced by software_testing/scripts/flash_only_vitis -load_tcl <this file>, after ps7_init",
             "set here [file dirname [file normalize [info script]]]",
             "set base 0x10000000",
             'puts "Downloading model data into ddr"']
    for f in board["files"]:
        rel = Path(__import__("os").path.relpath(f["file"].resolve(), path.parent.resolve())).as_posix()
        lines.append(f"dow -data [file join $here {rel}] [expr {{$base + {f['off']}}}]")
    path.write_text("\n".join(lines) + "\n", newline="\n")


LAYER_FIELDS = ["index", "kind", "in_layer", "in_off", "out_off", "im2col_off", "out_h", "out_w", "out_c",
                "out_cpad", "in_zp", "out_zp", "q_mult", "q_shift", "k", "stride", "pad_top", "pad_left"]
JOB_FIELDS = ["num_g", "num_k", "num_f", "a_base", "w_base", "o_base", "o_stride", "p_base", "out_zp", "act_min",
              "act_max", "mode", "in_w", "in_h", "stride", "in_zp", "y0", "out_y0"]


def write_c(path, name, P, meta, board):
    N = name.upper() + "_HW"
    n_copy = sum(s["type"] == STEP_COPY for s in P.steps)
    out = [
        "//generated by model/scripts/export_hw.py, do not edit",
        f"//tpu plan for {meta['model']}: layers, tpu jobs and the step list the board walks in order",
        "//offsets are bytes: blob offsets into the hw blob, act offsets into one ddr activation arena,",
        "//buffer offsets into a_buf / w_buf / o_buf (8 bytes a word) and p_buf (16 bytes an entry)",
        "",
        f"#ifndef {name}_hw_h",
        f"#define {name}_hw_h",
        "",
        "#include <stdint.h>",
        '#include "tpu.h"',
        "",
        "#ifndef TPU_PLAN_TYPES",
        "#define TPU_PLAN_TYPES",
        "enum { " + ", ".join(f"SPACE_{s} = {k}" for k, s in enumerate(SPACES)) + " };",
        f"enum {{ STEP_COPY = {STEP_COPY}, STEP_RUN = {STEP_RUN}, STEP_CPU = {STEP_CPU} }};",
        "enum { " + ", ".join(f"{k} = {n}" for n, k in enumerate(KINDS)) + " };",
        "",
        "typedef struct {",
        "    int32_t index;//tflite operator index",
        "    int32_t kind;//CPU_QUANTIZE, TPU_IM2COL, TPU_1X1, TPU_DEPTHWISE, CPU_MEAN, TPU_FC or CPU_NONE",
        "    int32_t in_layer;//layer whose output feeds this one, -1 = model input",
        "    int32_t in_off;//act offset of the input (for CPU_QUANTIZE: the uint8 model input)",
        "    int32_t out_off;//act offset of the output, -1 = none",
        "    int32_t im2col_off;//TPU_IM2COL: act offset the cpu writes the im2col words to",
        "    int32_t out_h;",
        "    int32_t out_w;",
        "    int32_t out_c;",
        "    int32_t out_cpad;//channels padded to 8: words per pixel group",
        "    int32_t in_zp;",
        "    int32_t out_zp;",
        "    int32_t q_mult;//CPU_QUANTIZE, CPU_MEAN: multiplier and shift (shift > 0 = left)",
        "    int32_t q_shift;",
        "    int32_t k;//kernel size, stride and padding (TPU_IM2COL builds its im2col words from them)",
        "    int32_t stride;",
        "    int32_t pad_top;",
        "    int32_t pad_left;",
        "} tpu_plan_layer;",
        "",
        "typedef struct {",
        "    uint8_t type;//STEP_COPY, STEP_RUN or STEP_CPU",
        "    uint8_t dst;//STEP_COPY: SPACE_*",
        "    uint8_t src;",
        "    uint8_t layer;//layer the step belongs to",
        "    uint32_t dst_off;//STEP_COPY: byte offsets and length; STEP_RUN: dst_off = job; STEP_CPU: dst_off = layer",
        "    uint32_t src_off;",
        "    uint32_t len;",
        "} tpu_plan_step;",
        "#endif",
        "",
        f"#define {N}_BLOB_BYTES {len(P.blob)}u",
        f"#define {N}_ACT_BYTES {P.act_bytes}u",
        f"#define {N}_NUM_LAYERS {len(P.layers)}u",
        f"#define {N}_NUM_JOBS {len(P.jobs)}u",
        f"#define {N}_NUM_STEPS {len(P.steps)}u//{n_copy} copies",
        "",
        f"static const tpu_plan_layer {name}_hw_layers[{N}_NUM_LAYERS] = {{",
        "    //" + ", ".join(LAYER_FIELDS),
    ]
    for h in P.layers:
        out.append("    {" + ", ".join(str(h[f]) for f in LAYER_FIELDS) + "},")
    out += ["};", "", f"static const tpu_job {name}_hw_jobs[{N}_NUM_JOBS] = {{", "    //" + ", ".join(JOB_FIELDS)]
    for j in P.jobs:
        out.append("    {" + ", ".join(str(j[f]) for f in JOB_FIELDS) + "},")
    out += ["};", "", f"static const tpu_plan_step {name}_hw_steps[{N}_NUM_STEPS] = {{"]
    for s in P.steps:
        if s["type"] == STEP_COPY:
            out.append(f"    {{STEP_COPY, SPACE_{SPACES[s['dst']]}, SPACE_{SPACES[s['src']]}, {s['layer']}, "
                       f"{s['dst_off']}u, {s['src_off']}u, {s['len']}u}},")
        elif s["type"] == STEP_RUN:
            out.append(f"    {{STEP_RUN, 0, 0, {s['layer']}, {s['job']}u, 0u, 0u}},")
        else:
            out.append(f"    {{STEP_CPU, 0, 0, {s['layer']}, {s['layer']}u, 0u, 0u}},")
    out += ["};", ""]
    out += board_data_c(name, P, board)
    out += ["#endif", ""]
    path.write_text("\n".join(out), newline="\n")


def export(model_dir, name=None, board_sample="grace_hopper"):
    """Plan, self-check and write <model_dir>/hw/. Returns the number of layers that differ."""
    wdir = model_dir / "weights"
    name = name or next(wdir.glob("*.json")).stem
    d = json.loads((wdir / f"{name}.json").read_text())
    layers, meta = d["layers"], d["meta"]
    blob = (wdir / f"{name}.bin").read_bytes()

    P = build(layers, blob)
    kinds = [h["kind"] for h in P.layers]
    print(f"plan: {sum(k.startswith('TPU') for k in kinds)} tpu layers, {len(P.jobs)} jobs, "
          f"{len(P.steps)} steps; hw blob {len(P.blob):,} bytes, activation arena {P.act_bytes:,} bytes")

    total = 0
    for sdir in sorted((model_dir / "golden").iterdir()):
        if not (sdir / "index.json").exists():
            continue
        bad, top5 = simulate(P, layers, sdir)
        gold5 = [t["cls"] for t in json.loads((sdir / "index.json").read_text())["top5"]]
        total += bad
        print(f"  golden/{sdir.name}: {'every layer bit-exact' if bad == 0 else f'{bad} layer(s) differ'}; "
              f"top-5 from the logits {top5}, golden {gold5}")

    hdir = model_dir / "hw"
    hdir.mkdir(exist_ok=True)
    (hdir / f"{name}_hw.bin").write_bytes(bytes(P.blob))
    board = board_data(model_dir, name, P, board_sample)
    board["root"] = Path(__file__).resolve().parents[2]
    write_load_tcl(hdir / f"{name}_hw_load.tcl", board)
    layers_json = [dict(h) for h in P.layers]
    (hdir / f"{name}_hw.json").write_text(json.dumps(dict(model=meta["model"], spaces=SPACES, kinds=KINDS,
                                                          blob_bytes=len(P.blob), act_bytes=P.act_bytes,
                                                          layers=layers_json, jobs=P.jobs, steps=P.steps), indent=1))
    write_c(hdir / f"{name}_hw.h", name, P, meta, board)
    print(f"wrote {hdir}")
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path, help="export_tflite.py --out directory (weights/, golden/)")
    ap.add_argument("--name", help="base name (default: the only weights/*.json)")
    ap.add_argument("--board-sample", default="grace_hopper", help="golden sample the board run checks against")
    args = ap.parse_args()
    if export(args.model_dir, args.name, args.board_sample):
        sys.exit(1)


if __name__ == "__main__":
    main()
