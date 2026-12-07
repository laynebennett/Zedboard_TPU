"""Inspect a .tflite model: tensor types, quantization scheme and per-layer MAC counts.

Usage:  python model/scripts/inspect_tflite.py model/mobilenet_v1/tf2_mobilenet_v1_1.0_224_ptq.tflite
Needs:  pip install tflite numpy   (no TensorFlow required)
"""
import sys
from collections import Counter

import numpy as np
import tflite
from tflite.BuiltinOperator import BuiltinOperator
from tflite.TensorType import TensorType
from tflite.BuiltinOptions import BuiltinOptions
from tflite.Conv2DOptions import Conv2DOptions
from tflite.DepthwiseConv2DOptions import DepthwiseConv2DOptions
from tflite.ActivationFunctionType import ActivationFunctionType
from tflite.Padding import Padding

OP_NAMES = {v: k for k, v in BuiltinOperator.__dict__.items() if not k.startswith("_")}
TYPE_NAMES = {v: k for k, v in TensorType.__dict__.items() if not k.startswith("_")}
ACT_NAMES = {v: k for k, v in ActivationFunctionType.__dict__.items() if not k.startswith("_")}
PAD_NAMES = {v: k for k, v in Padding.__dict__.items() if not k.startswith("_")}


def tensor_info(sg, idx):
    t = sg.Tensors(idx)
    q = t.Quantization()
    scales = q.ScaleAsNumpy() if q is not None and q.ScaleLength() else np.array([])
    zps = q.ZeroPointAsNumpy() if q is not None and q.ZeroPointLength() else np.array([])
    return dict(
        name=t.Name().decode(),
        type=TYPE_NAMES.get(t.Type(), t.Type()),
        shape=[int(x) for x in t.ShapeAsNumpy()] if t.ShapeLength() else [],
        n_scales=len(scales),
        zp=sorted(set(int(z) for z in zps)),
        scale0=float(scales[0]) if len(scales) else None,
        qdim=q.QuantizedDimension() if q is not None else None,
    )


def opcode_name(model, op):
    oc = model.OperatorCodes(op.OpcodeIndex())
    code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
    return OP_NAMES.get(code, str(code))


def main(path):
    buf = open(path, "rb").read()
    model = tflite.Model.GetRootAsModel(buf, 0)
    sg = model.Subgraphs(0)
    print(f"== {path}")
    print(f"subgraphs={model.SubgraphsLength()} operators={sg.OperatorsLength()} tensors={sg.TensorsLength()}")
    for kind, n, get in (("INPUT", sg.InputsLength(), sg.Inputs), ("OUTPUT", sg.OutputsLength(), sg.Outputs)):
        for i in range(n):
            ti = tensor_info(sg, get(i))
            print(f"  model {kind}: {ti['name']} {ti['type']} {ti['shape']} scale={ti['scale0']} zp={ti['zp']}")

    ops = Counter()
    total_macs = 0
    macs_by_op = Counter()
    weight_bytes = 0
    print(f"\n{'#':>3} {'op':<18} {'in':<20} {'out':<20} {'weights':<22} {'w-quant':<26} {'act':<6} {'stride':<6} {'MACs':>12}")
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        name = opcode_name(model, op)
        ops[name] += 1
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        outs = [op.Outputs(j) for j in range(op.OutputsLength())]
        tin = tensor_info(sg, ins[0]) if ins and ins[0] >= 0 else None
        tout = tensor_info(sg, outs[0])
        w = tensor_info(sg, ins[1]) if len(ins) > 1 and ins[1] >= 0 else None
        b = tensor_info(sg, ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        act, stride = "", ""
        opt_t = op.BuiltinOptionsType()
        if opt_t == BuiltinOptions.Conv2DOptions:
            o = Conv2DOptions(); o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            act, stride = ACT_NAMES[o.FusedActivationFunction()], f"{o.StrideH()}{PAD_NAMES[o.Padding()][0]}"
        elif opt_t == BuiltinOptions.DepthwiseConv2DOptions:
            o = DepthwiseConv2DOptions(); o.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            act, stride = ACT_NAMES[o.FusedActivationFunction()], f"{o.StrideH()}{PAD_NAMES[o.Padding()][0]}"
        macs = 0
        oshape = tout["shape"]
        if name == "CONV_2D":
            oc, kh, kw, ic = w["shape"]
            macs = int(np.prod(oshape[1:3])) * oc * kh * kw * ic
            if kh == 1 and kw == 1:
                name_k = "CONV_2D(1x1)"
            else:
                name_k = f"CONV_2D({kh}x{kw})"
            macs_by_op[name_k] += int(macs)
        elif name == "DEPTHWISE_CONV_2D":
            _, kh, kw, oc = w["shape"]
            macs = int(np.prod(oshape[1:3])) * oc * kh * kw
            macs_by_op[name] += int(macs)
        elif name == "FULLY_CONNECTED":
            macs = int(np.prod(w["shape"]))
            macs_by_op[name] += int(macs)
        total_macs += int(macs)
        wq = ""
        if w is not None and name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            weight_bytes += int(np.prod(w["shape"]))
            wq = f"{w['type']} nS={w['n_scales']} zp={w['zp'][:2]}"
            if b is not None:
                wq += f" b:{b['type']}"
        print(f"{i:>3} {name:<18} {str(tin['shape'] if tin else ''):<20} {str(oshape):<20} "
              f"{str(w['shape'] if w else ''):<22} {wq:<26} {act[:6]:<6} {stride:<6} {macs:>12,}")

    print("\nOp counts:", dict(ops))
    print(f"Total MACs: {total_macs:,}   Weight bytes (int8): {weight_bytes:,}")
    for k, v in macs_by_op.most_common():
        print(f"  {k:<20} {v:>14,}  {100*v/total_macs:5.1f}%")
    # Activation tensor types used anywhere
    types = Counter(tensor_info(sg, i)["type"] for i in range(sg.TensorsLength()))
    print("Tensor types:", dict(types))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
