"""Export a full-integer INT8 .tflite model (e.g. Coral's tf2_mobilenet_v1_1.0_224_ptq) for the
ZedBoard: weights/biases/requant params as a binary blob plus a C header layer table, plus golden
per-layer activations computed with TFLite's *reference* kernels (BUILTIN_REF).

Every CONV_2D / DEPTHWISE_CONV_2D / ADD layer is then re-computed in NumPy from the exported
parameters only and checked bit-for-bit against TFLite. This proves the exported params are
complete and gives a readable model of the arithmetic the C++ reference and the hardware
must implement.

Usage (from the repo root, with the project venv):
    .venv/Scripts/python model/scripts/export_tflite.py model/mobilenet_v1/tf2_mobilenet_v1_1.0_224_ptq.tflite \
        --out model/mobilenet_v1 --image model/test_images/grace_hopper.bmp --random 1

Outputs (in --out):
    weights/<name>.bin        little-endian blob: int8 weights, int32 bias, int32 folded bias,
                              int32 multiplier, int32 shift per layer (16-byte aligned)
    weights/<name>.h          C/C++ header: enum, struct, layer table with blob offsets
    weights/<name>.json       same table, for Python tools
    golden/<sample>/          input.bin (model input, uint8), NN_<op>.bin (each layer output),
                              index.json (shapes, dtypes, top-5)
    hw/                       with --hw: the TPU plan (buffer-layout blob, jobs, steps), checked
                              bit-for-bit against the golden data; see export_hw.py
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf
import tflite
from tflite.BuiltinOperator import BuiltinOperator
from tflite.BuiltinOptions import BuiltinOptions
from tflite.Conv2DOptions import Conv2DOptions
from tflite.DepthwiseConv2DOptions import DepthwiseConv2DOptions
from tflite.AddOptions import AddOptions
from tflite.ActivationFunctionType import ActivationFunctionType
from tflite.Padding import Padding

OP_NAMES = {v: k for k, v in BuiltinOperator.__dict__.items() if not k.startswith("_")}
ACT_NAMES = {v: k for k, v in ActivationFunctionType.__dict__.items() if not k.startswith("_")}

# Order matters: it is the C enum.
OP_ENUM = ["QUANTIZE", "CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "MEAN", "RESHAPE", "SOFTMAX"]
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


# --------------------------------------------------------------------------------------------
# TFLite fixed-point helpers (tensorflow/lite/kernels/internal/quantization_util.cc, common.h)
# --------------------------------------------------------------------------------------------
def quantize_multiplier(real: float):
    """QuantizeMultiplier(): real = q * 2^(shift-31), q in [2^30, 2^31). shift>0 = left shift."""
    if real == 0.0:
        return 0, 0
    m, shift = math.frexp(real)  # real = m * 2^shift, m in [0.5, 1)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        shift += 1
    if shift < -31:
        shift, q = 0, 0
    return q, shift


def srdhm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SaturatingRoundingDoublingHighMul for int32 (vectorised, int64 math)."""
    a = a.astype(np.int64)
    b = np.asarray(b, dtype=np.int64)
    ab = a * b
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    s = ab + nudge
    # C integer division truncates toward zero.
    res = np.where(s >= 0, s >> 31, -((-s) >> 31))
    overflow = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(overflow, INT32_MAX, res)


def rounding_divide_by_pot(x: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    x = x.astype(np.int64)
    exponent = np.asarray(exponent, dtype=np.int64)
    mask = (np.int64(1) << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0)
    return (x >> exponent) + (remainder > threshold)


def multiply_by_quantized_multiplier(x, multiplier, shift):
    """TFLite MultiplyByQuantizedMultiplier (double-rounding variant, the TFLite default)."""
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    x = x.astype(np.int64) * (np.int64(1) << left)
    return rounding_divide_by_pot(srdhm(x, multiplier), right)


def activation_range(act: str, scale: float, zp: int, qmin=-128, qmax=127):
    """CalculateActivationRangeQuantized()."""
    def q(v):
        return zp + int(round(v / scale))
    if act == "NONE":
        return qmin, qmax
    if act == "RELU":
        return max(qmin, q(0.0)), qmax
    if act == "RELU6":
        return max(qmin, q(0.0)), min(qmax, q(6.0))
    if act == "RELU_N1_TO_1":
        return max(qmin, q(-1.0)), min(qmax, q(1.0))
    raise ValueError(f"unsupported fused activation {act}")


def same_padding(in_size, k, stride, dilation=1):
    """ComputePaddingHeightWidth() for SAME padding -> (pad_before, extra_after)."""
    eff_k = (k - 1) * dilation + 1
    out = (in_size + stride - 1) // stride
    total = max((out - 1) * stride + eff_k - in_size, 0)
    return total // 2, total % 2, out


# --------------------------------------------------------------------------------------------
# Model parsing
# --------------------------------------------------------------------------------------------
class Blob:
    def __init__(self):
        self.buf = bytearray()

    def add(self, arr: np.ndarray) -> int:
        while len(self.buf) % 16:
            self.buf.append(0)
        off = len(self.buf)
        self.buf += np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes()
        return off


def qparams(detail):
    q = detail["quantization_parameters"]
    return np.asarray(q["scales"], dtype=np.float64), np.asarray(q["zero_points"], dtype=np.int64)


def parse(model_path: Path):
    interp = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=True,
    )
    interp.allocate_tensors()
    tdetails = {d["index"]: d for d in interp.get_tensor_details()}

    fb = tflite.Model.GetRootAsModel(model_path.read_bytes(), 0)
    sg = fb.Subgraphs(0)
    blob = Blob()
    layers = []

    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oc = fb.OperatorCodes(op.OpcodeIndex())
        name = OP_NAMES[max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())]
        if name not in OP_ENUM:
            raise NotImplementedError(f"op {i}: {name} is not supported by this exporter")
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        outs = [op.Outputs(j) for j in range(op.OutputsLength())]
        tin, tout = tdetails[ins[0]], tdetails[outs[0]]
        in_s, in_zp = qparams(tin)
        out_s, out_zp = qparams(tout)
        L = dict(
            index=i, op=name,
            input_tensor=int(ins[0]), output_tensor=int(outs[0]),
            in_shape=[int(x) for x in tin["shape"]], out_shape=[int(x) for x in tout["shape"]],
            in_dtype=np.dtype(tin["dtype"]).name, out_dtype=np.dtype(tout["dtype"]).name,
            in_scale=float(in_s[0]) if len(in_s) else 0.0, in_zp=int(in_zp[0]) if len(in_zp) else 0,
            out_scale=float(out_s[0]) if len(out_s) else 0.0, out_zp=int(out_zp[0]) if len(out_zp) else 0,
            k_h=0, k_w=0, stride_h=1, stride_w=1, pad_top=0, pad_left=0, act="NONE",
            act_min=-128, act_max=127,
            w_off=-1, w_bytes=0, b_off=-1, bf_off=-1, mult_off=-1, shift_off=-1,
            in2_tensor=-1, in2_scale=0.0, in2_zp=0, add=None,
        )

        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            opts_tab = op.BuiltinOptions()
            if name == "CONV_2D":
                o = Conv2DOptions()
            else:
                o = DepthwiseConv2DOptions()
            o.Init(opts_tab.Bytes, opts_tab.Pos)
            if o.DilationHFactor() != 1 or o.DilationWFactor() != 1:
                raise NotImplementedError("dilation != 1")
            if name == "DEPTHWISE_CONV_2D" and o.DepthMultiplier() not in (0, 1):
                # depth_multiplier is redundant in TF2 models; channel counts below are authoritative
                pass
            act = ACT_NAMES[o.FusedActivationFunction()]
            w_d, b_d = tdetails[ins[1]], tdetails[ins[2]]
            w = interp.get_tensor(ins[1])              # CONV: OHWI, DW: 1HWC
            b = interp.get_tensor(ins[2]).astype(np.int32)
            w_s, w_zp = qparams(w_d)
            assert w.dtype == np.int8 and np.all(w_zp == 0), "expect symmetric int8 weights"
            k_h, k_w = int(w.shape[1]), int(w.shape[2])
            n_out = int(w.shape[0] if name == "CONV_2D" else w.shape[3])
            if len(w_s) == 1:
                w_s = np.full(n_out, w_s[0])
            sh, sw = o.StrideH(), o.StrideW()
            if o.Padding() == Padding.SAME:
                pt, _, oh = same_padding(L["in_shape"][1], k_h, sh)
                pl, _, ow = same_padding(L["in_shape"][2], k_w, sw)
            else:
                pt = pl = 0
                oh = (L["in_shape"][1] - k_h) // sh + 1
                ow = (L["in_shape"][2] - k_w) // sw + 1
            assert [oh, ow] == L["out_shape"][1:3], "padding/output size mismatch"

            mults, shifts = zip(*(quantize_multiplier(L["in_scale"] * float(ws) / L["out_scale"]) for ws in w_s))
            mult = np.asarray(mults, dtype=np.int32)
            shift = np.asarray(shifts, dtype=np.int32)
            # Folded bias: sum_k w*(x + in_off) + b == sum_k w*x + (b + in_off*sum_k w)
            in_off = -L["in_zp"]
            if name == "CONV_2D":
                wsum = w.astype(np.int64).reshape(n_out, -1).sum(axis=1)
            else:
                wsum = w.astype(np.int64).reshape(-1, n_out).sum(axis=0)
            bf = (b.astype(np.int64) + in_off * wsum)
            assert bf.min() >= INT32_MIN and bf.max() <= INT32_MAX
            amin, amax = activation_range(act, L["out_scale"], L["out_zp"])
            L.update(
                k_h=k_h, k_w=k_w, stride_h=sh, stride_w=sw, pad_top=pt, pad_left=pl, act=act,
                act_min=amin, act_max=amax, w_shape=[int(x) for x in w.shape],
                w_off=blob.add(w), w_bytes=int(w.size),
                b_off=blob.add(b), bf_off=blob.add(bf.astype(np.int32)),
                mult_off=blob.add(mult), shift_off=blob.add(shift),
            )
            L["_w"], L["_b"], L["_mult"], L["_shift"] = w, b, mult, shift

        elif name == "ADD":
            o = AddOptions()
            o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            act = ACT_NAMES[o.FusedActivationFunction()]
            t2 = tdetails[ins[1]]
            s2, z2 = qparams(t2)
            left_shift = 20  # int8 / uint8 in add.cc
            twice_max = 2.0 * max(L["in_scale"], float(s2[0]))
            m1, sh1 = quantize_multiplier(L["in_scale"] / twice_max)
            m2, sh2 = quantize_multiplier(float(s2[0]) / twice_max)
            mo, sho = quantize_multiplier(twice_max / ((1 << left_shift) * L["out_scale"]))
            amin, amax = activation_range(act, L["out_scale"], L["out_zp"])
            L.update(act=act, act_min=amin, act_max=amax, in2_tensor=int(ins[1]),
                     in2_scale=float(s2[0]), in2_zp=int(z2[0]),
                     add=dict(left_shift=left_shift, in1_mult=m1, in1_shift=sh1,
                              in2_mult=m2, in2_shift=sh2, out_mult=mo, out_shift=sho))

        elif name == "MEAN":
            axes = interp.get_tensor(ins[1]).tolist()
            L["axes"] = axes
            m, s = quantize_multiplier(L["in_scale"] / L["out_scale"])
            L["mean"] = dict(mult=m, shift=s, num_elements=int(np.prod([L["in_shape"][a] for a in axes])))

        layers.append(L)

    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    meta = dict(
        model=model_path.name,
        input=dict(tensor=int(inp["index"]), shape=[int(x) for x in inp["shape"]],
                   dtype=np.dtype(inp["dtype"]).name,
                   scale=float(inp["quantization"][0]), zp=int(inp["quantization"][1])),
        output=dict(tensor=int(out["index"]), shape=[int(x) for x in out["shape"]],
                    dtype=np.dtype(out["dtype"]).name,
                    scale=float(out["quantization"][0]), zp=int(out["quantization"][1])),
        blob_bytes=len(blob.buf),
    )
    return interp, layers, blob, meta


# --------------------------------------------------------------------------------------------
# NumPy reference of the integer kernels (mirrors reference_integer_ops::*PerChannel / Add)
# --------------------------------------------------------------------------------------------
def np_conv(L, x):
    """x: int8 NHWC (N=1). Returns int8 output computed from exported params only."""
    w, b, mult, shift = L["_w"], L["_b"], L["_mult"], L["_shift"]
    in_off = -L["in_zp"]
    _, H, W, C = x.shape
    _, OH, OW, OC = L["out_shape"]
    kh, kw, sh, sw = L["k_h"], L["k_w"], L["stride_h"], L["stride_w"]
    # Pad with the value that makes (x + in_off) == 0, i.e. TFLite's "skip out-of-bounds taps".
    big = np.full((H + kh + sh, W + kw + sw, C), L["in_zp"], dtype=np.int64)
    big[L["pad_top"]:L["pad_top"] + H, L["pad_left"]:L["pad_left"] + W] = x[0]
    xin = big + in_off
    acc = np.zeros((OH, OW, OC), dtype=np.int64)
    for dy in range(kh):
        for dx in range(kw):
            patch = xin[dy:dy + sh * OH:sh, dx:dx + sw * OW:sw, :]   # OH x OW x C
            if L["op"] == "CONV_2D":
                acc += (patch.reshape(-1, C) @ w[:, dy, dx, :].astype(np.int64).T).reshape(OH, OW, OC)
            else:
                acc += patch * w[0, dy, dx, :].astype(np.int64)
    assert acc.min() >= INT32_MIN and acc.max() <= INT32_MAX
    acc += b.astype(np.int64)
    acc = multiply_by_quantized_multiplier(acc, mult, shift)
    acc += L["out_zp"]
    return np.clip(acc, L["act_min"], L["act_max"]).astype(np.int8)[None]


def np_add(L, x1, x2):
    a = L["add"]
    s1 = (x1.astype(np.int64) - L["in_zp"]) * (1 << a["left_shift"])
    s2 = (x2.astype(np.int64) - L["in2_zp"]) * (1 << a["left_shift"])
    s1 = multiply_by_quantized_multiplier(s1, a["in1_mult"], a["in1_shift"])
    s2 = multiply_by_quantized_multiplier(s2, a["in2_mult"], a["in2_shift"])
    out = multiply_by_quantized_multiplier(s1 + s2, a["out_mult"], a["out_shift"]) + L["out_zp"]
    return np.clip(out, L["act_min"], L["act_max"]).astype(np.int8)


# --------------------------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------------------------
HEADER_FIELDS = [
    ("uint8_t", "op"), ("uint8_t", "act"),
    ("uint16_t", "in_h"), ("uint16_t", "in_w"), ("uint16_t", "in_c"),
    ("uint16_t", "out_h"), ("uint16_t", "out_w"), ("uint16_t", "out_c"),
    ("uint8_t", "k_h"), ("uint8_t", "k_w"), ("uint8_t", "stride_h"), ("uint8_t", "stride_w"),
    ("uint8_t", "pad_top"), ("uint8_t", "pad_left"),
    ("int16_t", "input_layer"), ("int16_t", "input2_layer"),
    ("int32_t", "in_zp"), ("int32_t", "in2_zp"), ("int32_t", "out_zp"),
    ("int32_t", "act_min"), ("int32_t", "act_max"),
    ("float", "in_scale"), ("float", "in2_scale"), ("float", "out_scale"),
    ("int32_t", "w_off"), ("int32_t", "w_bytes"), ("int32_t", "b_off"), ("int32_t", "bf_off"),
    ("int32_t", "mult_off"), ("int32_t", "shift_off"),
    ("int32_t", "p_mult"), ("int32_t", "p_shift"),
    ("int32_t", "p2_mult"), ("int32_t", "p2_shift"),
    ("int32_t", "p3_mult"), ("int32_t", "p3_shift"),
]


def shape4(s):
    s = list(s)
    if len(s) == 2:  # [N, C]
        return 1, 1, s[1]
    return s[1], s[2], s[3]


def header_row(L, producer):
    ih, iw, ic = shape4(L["in_shape"])
    oh, ow, oc = shape4(L["out_shape"])
    p = [0] * 6
    if L["op"] == "ADD":
        a = L["add"]
        p = [a["in1_mult"], a["in1_shift"], a["in2_mult"], a["in2_shift"], a["out_mult"], a["out_shift"]]
    elif L["op"] == "MEAN":
        p = [L["mean"]["mult"], L["mean"]["shift"], L["mean"]["num_elements"], 0, 0, 0]
    vals = [
        f"OP_{L['op']}", f"ACT_{L['act']}", ih, iw, ic, oh, ow, oc,
        L["k_h"], L["k_w"], L["stride_h"], L["stride_w"], L["pad_top"], L["pad_left"],
        producer.get(L["input_tensor"], -1), producer.get(L["in2_tensor"], -1),
        L["in_zp"], L["in2_zp"], L["out_zp"], L["act_min"], L["act_max"],
        f"{L['in_scale']:.9e}f", f"{L['in2_scale']:.9e}f", f"{L['out_scale']:.9e}f",
        L["w_off"], L["w_bytes"], L["b_off"], L["bf_off"], L["mult_off"], L["shift_off"], *p,
    ]
    return "    { " + ", ".join(str(v) for v in vals) + " },"


def write_header(path: Path, prefix: str, layers, meta):
    producer = {L["output_tensor"]: k for k, L in enumerate(layers)}
    acts = sorted({L["act"] for L in layers} | {"NONE", "RELU", "RELU6"})
    P = prefix.upper()
    lines = [
        "// Auto-generated by model/scripts/export_tflite.py -- do not edit.",
        f"// Source model: {meta['model']}",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "#ifndef TFLITE_EXPORT_TYPES",
        "#define TFLITE_EXPORT_TYPES",
        "typedef enum { " + ", ".join(f"OP_{n} = {k}" for k, n in enumerate(OP_ENUM)) + " } tfl_op_t;",
        "typedef enum { " + ", ".join(f"ACT_{n} = {k}" for k, n in enumerate(acts)) + " } tfl_act_t;",
        "",
        "// One entry per TFLite operator, in execution order. Offsets are byte offsets into the",
        "// weight blob (<model>.bin), -1 if unused. input_layer / input2_layer: index of the layer",
        "// whose output feeds this one (-1 = model input). Requant: per-channel int32 arrays at",
        "// mult_off / shift_off (shift > 0 = left shift), TFLite MultiplyByQuantizedMultiplier.",
        "// bf_off = bias folded with the input zero point: bias[c] - in_zp * sum(w[c]).",
        "// ADD:  p_* = input1, p2_* = input2, p3_* = output multiplier/shift (left_shift = 20).",
        "// MEAN: p_mult/p_shift = in_scale/out_scale multiplier, p2_mult = number of elements.",
        "typedef struct {",
        *[f"    {t} {n};" for t, n in HEADER_FIELDS],
        "} tfl_layer_t;",
        "#endif",
        "",
        f"#define {P}_NUM_LAYERS   {len(layers)}",
        f"#define {P}_BLOB_BYTES   {meta['blob_bytes']}u",
        f"#define {P}_INPUT_H      {meta['input']['shape'][1]}",
        f"#define {P}_INPUT_W      {meta['input']['shape'][2]}",
        f"#define {P}_INPUT_C      {meta['input']['shape'][3]}",
        f"#define {P}_INPUT_ZP     {meta['input']['zp']}   /* model input is {meta['input']['dtype']} */",
        f"#define {P}_INPUT_SCALE  {meta['input']['scale']:.9e}f",
        f"#define {P}_NUM_CLASSES  {meta['output']['shape'][-1]}",
        "",
        f"static const tfl_layer_t {prefix}_layers[{P}_NUM_LAYERS] = {{",
        "    // " + ", ".join(n for _, n in HEADER_FIELDS),
        *[header_row(L, producer) for L in layers],
        "};",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def public(L):
    return {k: v for k, v in L.items() if not k.startswith("_")}


# --------------------------------------------------------------------------------------------
# Golden data
# --------------------------------------------------------------------------------------------
def load_image(path: Path, h, w):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)[None]


def run_and_check(interp, layers, meta, x, sample_dir: Path, labels):
    interp.set_tensor(meta["input"]["tensor"], x.astype(meta["input"]["dtype"]))
    interp.invoke()
    sample_dir.mkdir(parents=True, exist_ok=True)
    x.astype(meta["input"]["dtype"]).tofile(sample_dir / "input.bin")
    index = dict(input=dict(file="input.bin", shape=list(x.shape), dtype=meta["input"]["dtype"]), layers=[])
    mismatches = 0
    for k, L in enumerate(layers):
        y = interp.get_tensor(L["output_tensor"])
        fname = f"{k:02d}_{L['op'].lower()}.bin"
        y.tofile(sample_dir / fname)
        entry = dict(layer=k, op=L["op"], file=fname, shape=list(y.shape), dtype=y.dtype.name)
        mine = None
        if L["op"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            mine = np_conv(L, interp.get_tensor(L["input_tensor"]))
        elif L["op"] == "ADD":
            mine = np_add(L, interp.get_tensor(L["input_tensor"]), interp.get_tensor(L["in2_tensor"]))
        if mine is not None:
            diff = int(np.abs(mine.astype(np.int32) - y.astype(np.int32)).max())
            entry["numpy_max_abs_diff"] = diff
            if diff:
                mismatches += 1
                print(f"   MISMATCH layer {k:2d} {L['op']}: max |diff| = {diff}, "
                      f"{int((mine != y).sum())}/{y.size} elements differ")
        index["layers"].append(entry)
    out = interp.get_tensor(meta["output"]["tensor"]).reshape(-1)
    top = np.argsort(-out.astype(np.int32), kind="stable")[:5]
    index["top5"] = [dict(cls=int(c), label=labels[c] if labels else None, score_q=int(out[c])) for c in top]
    (sample_dir / "index.json").write_text(json.dumps(index, indent=1))
    return mismatches, index["top5"]


def read_labels(path):
    if not path or not Path(path).exists():
        return None
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = {}
    for n, line in enumerate(lines):
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():   # "<id> <label>" format
            labels[int(parts[0])] = parts[1]
        else:                                         # one label per line, line number = id
            labels[n] = line
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output dir (weights/ and golden/ go here)")
    ap.add_argument("--name", help="base name / C prefix (default: derived from model file)")
    ap.add_argument("--image", type=Path, action="append", default=[], help="image(s) for golden data")
    ap.add_argument("--random", type=int, default=1, help="number of seeded random inputs for golden data")
    ap.add_argument("--labels", type=Path, help="imagenet_labels.txt (default: <out>/imagenet_labels.txt)")
    ap.add_argument("--hw", action="store_true", help="also write the TPU plan (export_hw.py) into <out>/hw")
    args = ap.parse_args()

    name = args.name or args.model.stem.replace(".", "_").replace("-", "_")
    interp, layers, blob, meta = parse(args.model)

    wdir = args.out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / f"{name}.bin").write_bytes(bytes(blob.buf))
    write_header(wdir / f"{name}.h", name, layers, meta)
    (wdir / f"{name}.json").write_text(json.dumps(dict(meta=meta, layers=[public(L) for L in layers]), indent=1))
    n_conv = sum(L["op"] in ("CONV_2D", "DEPTHWISE_CONV_2D") for L in layers)
    print(f"Exported {len(layers)} layers ({n_conv} conv/dw), blob {len(blob.buf):,} bytes -> {wdir}")

    labels = read_labels(args.labels or args.out / "imagenet_labels.txt")
    h, w = meta["input"]["shape"][1:3]
    samples = [(p.stem, load_image(p, h, w)) for p in args.image]
    rng = np.random.default_rng(487)
    lo, hi = (0, 255) if meta["input"]["dtype"] == "uint8" else (-128, 127)
    samples += [(f"random{k}", rng.integers(lo, hi + 1, size=meta["input"]["shape"])) for k in range(args.random)]

    total_bad = 0
    for sname, x in samples:
        bad, top5 = run_and_check(interp, layers, meta, x, args.out / "golden" / sname, labels)
        total_bad += bad
        best = top5[0]
        print(f"  golden/{sname}: top-1 = {best['cls']} {best['label'] or ''} (q={best['score_q']}); "
              f"numpy check: {'OK, bit-exact' if bad == 0 else f'{bad} layer(s) differ'}")
    if total_bad:
        sys.exit(1)
    if args.hw:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from export_hw import export
        if export(args.out, name):
            sys.exit(1)


if __name__ == "__main__":
    main()
