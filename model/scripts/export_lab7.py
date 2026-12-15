"""Export the lab 7 CNN (64x64x3, six convolutions, three max pools, two dense layers) for the TPU.

    .venv/Scripts/python.exe model/scripts/export_lab7.py

Reads the course's FP32 model and images from lab7_model/data/ and quantizes them exactly as lab 7's
lab7_model/software/export_course_model.py does (same scales, same int8 weights, same folded int32
biases; checked against lab7_model/software/real_model_data.h when it is there).

One difference from lab 7 is unavoidable: lab 7 requantizes each int32 sum on the CPU in float
(round(sum * gain) + zero point). The TPU requantizes in fixed point, like TFLite: the gain becomes a
31-bit multiplier and a right shift. The two agree except where a product lands within float32's
rounding error of a .5 tie, so a handful of int8 activations can differ by 1. The script runs both
versions and prints how many bytes differ per layer and whether every image keeps lab 7's top-1 class.

On the TPU: the six convolutions and dense 1 run as im2col jobs (the CPU builds the im2col words, the
TPU does every multiply-accumulate and the requant); the max pools run on the CPU on int8 (pooling
commutes with the monotonic requant); dense 2 runs on the CPU in int32, because lab 7's logits are its
raw int32 sums and the TPU only outputs int8. Dense 2 is 51,200 of the model's 131.6 M MACs.

Writes model/lab7_cnn/hw/:
    lab7_cnn_hw.h          layer table, golden table, offsets (for sw/app/lab7_tests.cpp)
    lab7_cnn_hw_data.bin   per layer FB8 weights and P_BUF entries, dense 2 weights and bias, the 3 int8
                           images, and every stage's golden output for each image (the TPU's math)
"""
import hashlib
import math
import re
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "lab7_model" / "data"
REF_HEADER = ROOT / "lab7_model" / "software" / "real_model_data.h"
OUT = ROOT / "model" / "lab7_cnn" / "hw"
NAME = "lab7_cnn_hw"

# from export_course_model.py: (kernel, in channels, out channels, (input max, input avg, weight max))
CONVS = [(5, 3, 32, (1.0, .44, .30)), (5, 32, 32, (1.67, .03, .49)),
         (3, 32, 64, (4.17, .05, .69)), (3, 64, 64, (3.59, .03, .54)),
         (3, 64, 64, (3.62, .07, .54)), (3, 64, 128, (5.99, .13, .51))]
DENSE = [(2048, 256, (9.14, .16, .56)), (256, 200, (16.14, .57, 1.32))]
IN_HW = [64, 60, 28, 26, 12, 10]  # input height = width of each convolution
POOL_AFTER = {1, 3, 5}
IMAGES = 3
WORDS = 16384  # 64-bit words in a_buf, w_buf, o_buf
LAB7_TOP1 = [163, 160, 40]  # lab 7's int8 board run (lab7_model/verification/)


# --------------------------------------------------------------------------------------------
# lab 7's quantization (export_course_model.py), unchanged
# --------------------------------------------------------------------------------------------
def round_away(x):
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


def clamp8(x):
    return min(127, max(-128, int(x)))


def get_params(q):
    ixmax, ixavg, wxmax = q
    si = 127. / max(ixavg, abs(ixmax - ixavg))
    sw = 127. / wxmax
    sb = si * sw
    zi = clamp8(-round_away(ixavg * si))
    return si, sw, sb, zi


def read_floats(p, n):
    data = p.read_bytes()
    assert len(data) == 4 * n, (p, len(data), 4 * n)
    return struct.unpack("<%df" % n, data)


def quantize():
    scal = [get_params(c[3]) for c in CONVS] + [get_params(d[2]) for d in DENSE]
    layers = []
    for l, (k, c, m, _) in enumerate(CONVS):
        si, sw, sb, zi = scal[l]
        w = [clamp8(round_away(x * sw)) for x in read_floats(SRC / "model" / f"conv{l + 1}_weights.bin", k * k * c * m)]
        b = read_floats(SRC / "model" / f"conv{l + 1}_biases.bin", m)
        w = np.array(w, dtype=np.int64).reshape(k * k * c, m)
        bias = [round_away(b[j] * sb) - zi * int(w[:, j].sum()) for j in range(m)]
        layers.append(dict(kind="conv", k=k, c=c, m=m, in_hw=IN_HW[l], w=w.astype(np.int8),
                           bias=np.array(bias, dtype=np.int64), gain=scal[l + 1][0] / sb, out_zp=scal[l + 1][3]))
    for l, (cin, cout, _) in enumerate(DENSE):
        si, sw, sb, zi = scal[l + 6]
        w = [clamp8(round_away(x * sw)) for x in read_floats(SRC / "model" / f"dense{l + 1}_weights.bin", cin * cout)]
        b = read_floats(SRC / "model" / f"dense{l + 1}_biases.bin", cout)
        w = np.array(w, dtype=np.int64).reshape(cin, cout)
        bias = [round_away(b[j] * sb) - zi * int(w[:, j].sum()) for j in range(cout)]
        gain, zp = (scal[7][0] / sb, scal[7][3]) if l == 0 else (1.0 / sb, 0)
        layers.append(dict(kind="dense", k=1, c=cin, m=cout, w=w.astype(np.int8), bias=np.array(bias, dtype=np.int64),
                           gain=gain, out_zp=zp))
    si, _, _, zi = scal[0]
    images = [np.array([clamp8(round_away(x * si) + zi) for x in read_floats(SRC / f"image_{n}.bin", 64 * 64 * 3)],
                       dtype=np.int8).reshape(64, 64, 3) for n in range(IMAGES)]
    return layers, images


def check_against_lab7(layers, images):
    """Compares the quantized model with the arrays lab 7 compiled into its board program."""
    if not REF_HEADER.exists():
        print(f"  {REF_HEADER.name} not found; skipping the comparison with lab 7's arrays")
        return
    text = REF_HEADER.read_text()

    def arr(name):
        m = re.search(name + r"\[[^\]]*\](?:\[[^\]]*\])?\s*=\s*\{(.*?)\};", text, re.S)
        return np.array([int(v) for v in re.findall(r"-?\d+", m.group(1))], dtype=np.int64)
    conv_w = np.concatenate([L["w"].reshape(-1).astype(np.int64) for L in layers[:6]])
    conv_b = np.concatenate([np.pad(L["bias"], (0, 128 - L["m"])) for L in layers[:6]])
    checks = [("conv weights", conv_w, arr("model_conv_weights")), ("conv biases", conv_b, arr("model_conv_biases")),
              ("dense 1 weights", layers[6]["w"].reshape(-1), arr("model_dense1_weights")),
              ("dense 2 weights", layers[7]["w"].reshape(-1), arr("model_dense2_weights")),
              ("dense 1 bias", layers[6]["bias"], arr("model_dense1_bias")),
              ("dense 2 bias", layers[7]["bias"], arr("model_dense2_bias")),
              ("images", np.concatenate([im.reshape(-1) for im in images]).astype(np.int64), arr("model_images"))]
    for name, mine, theirs in checks:
        assert mine.shape == theirs.shape and np.array_equal(mine.astype(np.int64), theirs), f"{name} differ from lab 7"
    print("  quantized weights, biases and images are identical to lab 7's real_model_data.h")


# --------------------------------------------------------------------------------------------
# the two requantizations
# --------------------------------------------------------------------------------------------
def quantize_multiplier(real):
    m, shift = math.frexp(real)
    q = int(round(m * (1 << 31)))
    if q == 1 << 31:
        q //= 2
        shift += 1
    assert -31 <= shift <= 0 and (1 << 30) <= q < (1 << 31), (real, q, shift)
    return q, -shift  # multiplier in [2^30, 2^31), right shift


def srdhm(a, b):
    ab = a.astype(np.int64) * np.int64(b)
    s = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    return np.where(s >= 0, s >> 31, -((-s) >> 31))


def rdbpot(x, e):
    mask = (1 << e) - 1
    return (x >> e) + ((x & mask) > ((mask >> 1) + (x < 0)))


def requant_tpu(acc, bias, mult, rshift, zp, lo):
    """tpu_ref_requant: fixed point, as the requant lanes do it."""
    x = (acc + bias).astype(np.int64)
    x = ((x + (1 << 31)) % (1 << 32)) - (1 << 31)  # 32-bit adder
    y = np.stack([rdbpot(srdhm(x[..., j], mult[j]), rshift[j]) for j in range(x.shape[-1])], axis=-1) + zp
    return np.clip(y, lo, 127).astype(np.int8)


def requant_lab7(acc, bias, gain, zp):
    """lab 7's activation_for_next / dense_activation: relu, then float32 multiply, + 0.5, truncate."""
    s = np.maximum(acc + bias, 0).astype(np.float32)
    g = np.float32(float(f"{gain:.12g}"))  # the C literal lab 7 compiles
    x = np.trunc((s * g + np.float32(0.5)).astype(np.float32)).astype(np.int64) + zp
    return np.clip(x, -128, 127).astype(np.int8)


# --------------------------------------------------------------------------------------------
# reference inference
# --------------------------------------------------------------------------------------------
def im2col(x, k):
    h, w, c = x.shape
    oh, ow = h - k + 1, w - k + 1
    cols = np.empty((oh, ow, k, k, c), dtype=np.int64)
    for dy in range(k):
        for dx in range(k):
            cols[:, :, dy, dx, :] = x[dy:dy + oh, dx:dx + ow, :]
    return cols.reshape(oh * ow, k * k * c), oh, ow


def maxpool(x):
    h, w, c = x.shape
    return x[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def infer(layers, image, tpu):
    """Returns the stages: (name, array) for every conv output, pool output, dense 1 and the logits."""
    stages = []
    x = image
    for l, L in enumerate(layers[:6]):
        a, oh, ow = im2col(x.astype(np.int64), L["k"])
        acc = a @ L["w"].astype(np.int64)
        y = (requant_tpu(acc, L["bias"], L["mult"], L["rshift"], L["out_zp"], L["out_zp"]) if tpu
             else requant_lab7(acc, L["bias"], L["gain"], L["out_zp"]))
        x = y.reshape(oh, ow, L["m"])
        stages.append((f"conv{l + 1}", x))
        if l in POOL_AFTER:
            x = maxpool(x)
            stages.append((f"pool{len([s for s in stages if s[0].startswith('pool')]) + 1}", x))
    d1 = layers[6]
    acc = x.reshape(1, -1).astype(np.int64) @ d1["w"].astype(np.int64)
    h = (requant_tpu(acc, d1["bias"], d1["mult"], d1["rshift"], d1["out_zp"], d1["out_zp"]) if tpu
         else requant_lab7(acc, d1["bias"], d1["gain"], d1["out_zp"])).reshape(-1)
    stages.append(("dense1", h))
    d2 = layers[7]
    logits = (h.astype(np.int64) @ d2["w"].astype(np.int64) + d2["bias"]).astype(np.int32)
    stages.append(("dense2", logits))
    return stages


# --------------------------------------------------------------------------------------------
# board data
# --------------------------------------------------------------------------------------------
def fb8(w):
    """FB8: word f*K + kk, byte j = weight of output channel 8f+j at beat kk."""
    kk, m = w.shape
    f = -(-m // 8)
    wp = np.zeros((kk, 8 * f), dtype=np.int8)
    wp[:, :m] = w
    return wp.reshape(kk, f, 8).transpose(1, 0, 2).copy()


def params(L):
    p = np.zeros((L["m"], 4), dtype=np.int32)
    p[:, 0] = L["bias"]
    p[:, 1] = L["mult"]
    p[:, 2] = L["rshift"]
    return p


def main():
    layers, images = quantize()
    check_against_lab7(layers, images)
    for L in layers[:7]:
        q, r = quantize_multiplier(L["gain"])
        L["mult"], L["rshift"] = [q] * L["m"], [r] * L["m"]

    # the TPU's version against lab 7's float requant
    print("  TPU fixed-point requant vs lab 7's float requant (int8 bytes that differ):")
    golden = []
    for n, im in enumerate(images):
        mine, theirs = infer(layers, im, True), infer(layers, im, False)
        golden.append(mine)
        diffs = ", ".join(f"{a[0]} {int(np.count_nonzero(a[1] != b[1]))}" for a, b in zip(mine, theirs) if a[0] != "dense2")
        top_mine = int(np.argmax(mine[-1][1]))
        top_lab7 = int(np.argmax(theirs[-1][1]))
        print(f"    image {n}: {diffs}; top-1 TPU {top_mine}, lab 7 math {top_lab7}, lab 7 board {LAB7_TOP1[n]}")
        assert top_lab7 == LAB7_TOP1[n], "the lab 7 port does not reproduce lab 7's own result"
        assert top_mine == LAB7_TOP1[n], "the TPU's requant changed the top-1 class"

    # blob, images, golden outputs
    blob = bytearray()

    def put(b, align=64):
        nonlocal blob
        blob += b"\0" * (-len(blob) % align)
        off = len(blob)
        blob += b
        return off

    rows = []
    macs = 0
    for l, L in enumerate(layers):
        if L["kind"] == "conv":
            oh = L["in_hw"] - L["k"] + 1
            pix = oh * oh
        else:
            oh, pix = 1, 1
        num_k = L["k"] * L["k"] * L["c"]
        num_f = -(-L["m"] // 8)
        macs += pix * num_k * L["m"]
        if l < 7:
            g = -(-pix // 8)
            g_chunk = min(g, WORDS // num_k, WORDS // (8 * num_f))
            f_chunk = min(num_f, WORDS // num_k)
            assert 8 <= num_k <= 4095 and g_chunk >= 1 and f_chunk >= 1
            w_off = put(fb8(L["w"]).tobytes())
            p_off = put(params(L).tobytes())
            rows.append((l, oh, num_k, num_f, g, g_chunk, f_chunk, w_off, p_off, L["out_zp"]))
        else:
            d2w_off = put(L["w"].tobytes())
            d2b_off = put(L["bias"].astype(np.int32).tobytes())
    blob_bytes = len(blob)
    img_off = [put(im.tobytes()) for im in images]
    gold_rows = []
    for n, st in enumerate(golden):
        for s, (name, arr) in enumerate(st):
            gold_rows.append((n, s, name, put(arr.tobytes()), arr.nbytes))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{NAME}_data.bin").write_bytes(bytes(blob))

    stage_names = [name for name, _ in golden[0]]
    lines = [
        "//generated by model/scripts/export_lab7.py, do not edit",
        "//the lab 7 cnn (64x64x3, six valid convolutions, three 2x2 max pools, dense 2048->256->200) on the tpu",
        "//data file offsets are bytes; weights are fb8 (word f*num_k + kk, byte j = channel 8f+j), the im2col",
        "//words the cpu builds are word g*num_k + kk, byte i = output pixel 8g+i, kk = (dy*k + dx)*in_c + c",
        "",
        "#ifndef lab7_cnn_hw_h",
        "#define lab7_cnn_hw_h",
        "",
        "#include <stdint.h>",
        "",
        "typedef struct {",
        "    int32_t layer;//0..5 = conv1..conv6, 6 = dense 1",
        "    int32_t k;//kernel size (1 for dense 1)",
        "    int32_t in_hw;//input height = width (1 for dense 1)",
        "    int32_t in_c;//input channels (2048 for dense 1: the flattened 4x4x128 pool output)",
        "    int32_t out_hw;//output height = width",
        "    int32_t out_c;",
        "    int32_t num_k;//beats: k*k*in_c",
        "    int32_t num_f;//filter groups",
        "    int32_t num_g;//pixel groups: ceil(out_hw*out_hw/8)",
        "    int32_t g_chunk;//pixel groups per job (a_buf and o_buf hold 16384 words)",
        "    int32_t f_chunk;//filter groups per job (w_buf holds 16384 words)",
        "    int32_t pool;//1 = a 2x2 max pool follows on the cpu",
        "    uint32_t w_off;//fb8 weights, num_f*num_k words",
        "    uint32_t p_off;//p_buf entries, out_c of 16 bytes",
        "    int32_t out_zp;//requant zero point; relu = clamp at out_zp",
        "} lab7_layer;",
        "",
        "typedef struct {",
        "    int32_t image;",
        "    int32_t stage;//index into lab7_cnn_hw_stage_names",
        "    uint32_t off;",
        "    uint32_t bytes;",
        "} lab7_golden;",
        "",
        f'#define LAB7_CNN_HW_DATA_FILE "model/lab7_cnn/hw/{NAME}_data.bin"',
        f"#define LAB7_CNN_HW_DATA_BYTES {len(blob)}u",
        f"#define LAB7_CNN_HW_BLOB_BYTES {blob_bytes}u",
        f"#define LAB7_CNN_HW_BLOB_SUM {sum(blob[:blob_bytes]) & 0xffffffff}u",
        f"#define LAB7_CNN_HW_NUM_IMAGES {IMAGES}u",
        f"#define LAB7_CNN_HW_NUM_STAGES {len(stage_names)}u",
        f"#define LAB7_CNN_HW_NUM_GOLDEN {len(gold_rows)}u",
        f"#define LAB7_CNN_HW_DENSE2_W_OFF {d2w_off}u//int8 [256][200]",
        f"#define LAB7_CNN_HW_DENSE2_B_OFF {d2b_off}u//int32 [200]",
        f"#define LAB7_CNN_HW_MACS {macs}u",
        "",
        "static const uint32_t lab7_cnn_hw_image_off[LAB7_CNN_HW_NUM_IMAGES] = {" + ", ".join(f"{o}u" for o in img_off) + "};",
        "static const int32_t lab7_cnn_hw_top1[LAB7_CNN_HW_NUM_IMAGES] = {" + ", ".join(map(str, LAB7_TOP1)) + "};//lab 7's board result",
        "static const char* const lab7_cnn_hw_stage_names[LAB7_CNN_HW_NUM_STAGES] = {"
        + ", ".join(f'"{s}"' for s in stage_names) + "};",
        "",
        "static const lab7_layer lab7_cnn_hw_layers[7] = {",
        "    //layer, k, in_hw, in_c, out_hw, out_c, num_k, num_f, num_g, g_chunk, f_chunk, pool, w_off, p_off, out_zp",
    ]
    for (l, oh, num_k, num_f, g, gc, fc, w_off, p_off, zp) in rows:
        L = layers[l]
        lines.append(f"    {{{l}, {L['k']}, {L.get('in_hw', 1)}, {L['c']}, {oh}, {L['m']}, {num_k}, {num_f}, {g}, {gc}, {fc}, "
                     f"{1 if l in POOL_AFTER else 0}, {w_off}u, {p_off}u, {zp}}},")
    lines += ["};", "", "static const lab7_golden lab7_cnn_hw_golden[LAB7_CNN_HW_NUM_GOLDEN] = {"]
    lines += [f"    {{{n}, {s}, {off}u, {b}u}},//{name}" for (n, s, name, off, b) in gold_rows]
    lines += ["};", "", "#endif", ""]
    (OUT / f"{NAME}.h").write_text("\n".join(lines), newline="\n")
    print(f"wrote {OUT / (NAME + '.h')} and {NAME}_data.bin ({len(blob):,} bytes; {macs:,} MACs per inference, "
          f"{macs - 256 * 200:,} of them on the TPU)")


if __name__ == "__main__":
    main()
