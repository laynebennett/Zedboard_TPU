"""Generate test vectors for hw/rtl/postproc/requant.vhd.

Two kinds of vectors, one per line, all decimal:

    acc bias mult rshift zp act_min act_max expected

* real:  sampled outputs of every CONV_2D / DEPTHWISE_CONV_2D layer of MobileNet V1 and V2.
         acc is the raw sum of w*x the systolic array produces (x padded with the input zero
         point), bias is the exported folded bias, and expected is TFLite's own output byte from
         the golden dump. These prove the hardware path (raw acc + folded bias) is bit-exact.
* synth: random and corner-case values (rounding ties, every shift 0..31, int32 extremes,
         clamping), with expected from a pure-Python copy of TFLite's integer math.

Run from the repo root with the project venv:
    .venv/Scripts/python.exe hw/tb/gen/gen_requant_vectors.py
"""
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "hw" / "tb" / "vectors" / "requant_vectors.txt"
SEED = 487
REAL_SAMPLES = {"mobilenet_v1": 120, "mobilenet_v2": 40}  # per layer
SYNTH_COUNT = 2500

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def srdhm(a, b):
    """SaturatingRoundingDoublingHighMul (gemmlowp / TFLite), exact Python ints."""
    if a == INT32_MIN and b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    s = ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))
    return s >> 31 if s >= 0 else -((-s) >> 31)


def rdbpot(x, e):
    """RoundingDivideByPOT on an int32 value."""
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)


def wrap32(x):
    return (x + (1 << 31)) % (1 << 32) - (1 << 31)


def requant(acc, bias, mult, rshift, zp, lo, hi):
    x = wrap32(acc + bias)
    y = rdbpot(srdhm(x, mult), rshift) + zp
    return min(max(y, lo), hi)


def real_vectors(model, per_layer, rng):
    d = json.loads((ROOT / "model" / model / "weights" / f"{model}.json").read_text())
    blob = (ROOT / "model" / model / "weights" / f"{model}.bin").read_bytes()
    gdir = ROOT / "model" / model / "golden" / "grace_hopper"
    gidx = json.loads((gdir / "index.json").read_text())
    files = {g["layer"]: gdir / g["file"] for g in gidx["layers"]}
    producer = {L["output_tensor"]: L["index"] for L in d["layers"]}

    def golden(i):
        shape = d["layers"][i]["out_shape"]
        return np.fromfile(files[i], dtype=np.int8).reshape(shape)[0].astype(np.int64)

    rows = []
    for L in d["layers"]:
        if L["op"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            continue
        oc_n = L["out_shape"][-1]
        w = np.frombuffer(blob, np.int8, L["w_bytes"], L["w_off"]).reshape(L["w_shape"]).astype(np.int64)
        bf = np.frombuffer(blob, np.int32, oc_n, L["bf_off"]).astype(np.int64)
        mult = np.frombuffer(blob, np.int32, oc_n, L["mult_off"]).astype(np.int64)
        shift = np.frombuffer(blob, np.int32, oc_n, L["shift_off"]).astype(np.int64)
        x = golden(producer[L["input_tensor"]])
        y = golden(L["index"])
        H, W, _ = x.shape
        OH, OW, _ = y.shape
        for _ in range(per_layer):
            oy, ox, oc = rng.randrange(OH), rng.randrange(OW), rng.randrange(oc_n)
            acc = 0
            for dy in range(L["k_h"]):
                for dx in range(L["k_w"]):
                    iy = oy * L["stride_h"] + dy - L["pad_top"]
                    ix = ox * L["stride_w"] + dx - L["pad_left"]
                    if 0 <= iy < H and 0 <= ix < W:
                        px = x[iy, ix]
                    else:
                        px = np.full(x.shape[2], L["in_zp"], dtype=np.int64)  # pad with the zero point
                    if L["op"] == "CONV_2D":
                        acc += int(np.dot(w[oc, dy, dx, :], px))
                    else:
                        acc += int(w[0, dy, dx, oc] * px[oc])
            assert -shift[oc] >= 0, "requant.vhd only supports right shifts"
            row = (acc, int(bf[oc]), int(mult[oc]), int(-shift[oc]), L["out_zp"], L["act_min"], L["act_max"])
            exp = int(y[oy, ox, oc])
            assert requant(*row) == exp, f"{model} layer {L['index']}: model disagrees with TFLite golden"
            rows.append((*row, exp))
    return rows


def synth_vectors(n, rng):
    rows = []

    def add(acc, bias, mult, rshift, zp, lo, hi):
        rows.append((acc, bias, mult, rshift, zp, lo, hi, requant(acc, bias, mult, rshift, zp, lo, hi)))

    def rand_mult():
        return rng.randrange(1 << 30, 1 << 31)

    # corner cases: extremes, every shift, exact rounding ties on both signs
    for e in range(32):
        for acc in (INT32_MIN, INT32_MAX, 0, 1, -1):
            add(acc, 0, (1 << 31) - 1, e, 0, -128, 127)
            add(acc, 0, 1 << 30, e, -128, -128, 127)
        if e > 0:
            for sign in (1, -1):
                # x * mult = (k*2^e + 2^(e-1)) * 2^31 lands exactly on a tie in both rounding steps
                k = rng.randrange(0, 1 << max(0, 20 - e))
                add(sign * ((k << e) + (1 << (e - 1))), 0, 1 << 30, e - 1 if e > 1 else 0, 0, -128, 127)
    # random: full-range x, realistic multipliers, every shift, random clamp windows
    while len(rows) < n:
        x = rng.randrange(INT32_MIN, INT32_MAX + 1) >> rng.randrange(0, 31)
        bias = rng.randrange(-(1 << 24), 1 << 24)
        acc = max(INT32_MIN, min(INT32_MAX, x - bias))
        lo, hi = sorted((rng.randrange(-128, 128), rng.randrange(-128, 128)))
        if rng.random() < 0.5:
            lo, hi = -128, 127
        add(acc, bias, rand_mult(), rng.randrange(0, 32), rng.randrange(-128, 128), lo, hi)
    return rows


def main():
    rng = random.Random(SEED)
    rows = []
    for model, per in REAL_SAMPLES.items():
        r = real_vectors(model, per, rng)
        print(f"{model}: {len(r)} real vectors (all match the TFLite golden dump)")
        rows += r
    s = synth_vectors(SYNTH_COUNT, rng)
    print(f"synthetic: {len(s)} vectors")
    rows += s
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="\n") as f:
        for row in rows:
            f.write(" ".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} vectors to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
