"""First-order design-space sweep: which systolic array size fits MobileNet V1 on the ZedBoard?

Model (TPU-style weight-stationary array, R rows x C cols):
  * Each GEMM layer: out[M x N] = act[M x K] @ w[K x N].
      pointwise 1x1 conv : M = H*W, K = C_in, N = C_out
      first 3x3 conv     : im2col, K = 3*3*3 = 27
      classifier         : M = 1, K = 1024, N = 1001
  * Rows hold a K-slice, columns an N-slice. A tile = R x C weights, kept while Mt activation
    rows stream through. Cycles per tile = Mt + R + C - 1 (stream + pipeline fill/drain).
    Weight loads are double-buffered (hidden) unless Mt < R.
  * M is split into chunks of at most ACC_DEPTH rows (the int32 accumulator buffer depth).
  * Depthwise 3x3 layers do not map onto this array; they are reported separately.
  * DSPs: 1 DSP48E1 per PE (8x8 multiply + 32-bit accumulate), plus REQ_DSP_PER_COL
    for the int32 requantizer on each column output.
  * DDR traffic: each layer's input + output activations once, plus all weights/bias/requant
    params once (the large-weight layers have small M, so their weights are never re-fetched).

Usage:  python model/scripts/array_sweep.py [model/mobilenet_v1/weights/mobilenet_v1.json]
"""
import json
import math
import sys
from pathlib import Path

DSP_TOTAL = 220          # XC7Z020
BRAM_KB = 630            # 140 x 36 Kb
REQ_DSP_PER_COL = 3      # 32x32 high-multiply for MultiplyByQuantizedMultiplier, approx.
ACC_DEPTH = 1024         # rows per M-chunk in the accumulator buffer
CLOCKS_MHZ = [100, 150]
DDR_MBPS = [400, 1000]   # ~CDMA as in lab 7 / ~well-used 64-bit HP port

CANDIDATES = [  # (R rows -> K, C cols -> N)
    (8, 8), (16, 4), (4, 16), (16, 8), (8, 16), (32, 4), (4, 32),
    (12, 12), (32, 8), (8, 32), (16, 16), (32, 32),
]


def load_layers(path):
    d = json.loads(Path(path).read_text())
    gemms, dw, traffic = [], [], 0
    for L in d["layers"]:
        if L["op"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            continue
        _, ih, iw, ic = L["in_shape"]
        _, oh, ow, oc = L["out_shape"]
        traffic += ih * iw * ic + oh * ow * oc + L["w_bytes"] + 12 * oc
        if L["op"] == "DEPTHWISE_CONV_2D":
            dw.append(oh * ow * oc * L["k_h"] * L["k_w"])
        else:
            gemms.append((oh * ow, L["k_h"] * L["k_w"] * ic, oc))
    return gemms, dw, traffic


def gemm_cycles(M, K, N, R, C):
    cycles = 0
    for m0 in range(0, M, ACC_DEPTH):
        mt = min(ACC_DEPTH, M - m0)
        per_tile = mt + R + C - 1 + max(0, R - mt)
        cycles += math.ceil(K / R) * math.ceil(N / C) * per_tile
    return cycles


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "model/mobilenet_v1/weights/mobilenet_v1.json"
    gemms, dw, traffic = load_layers(path)
    gemm_macs = sum(M * K * N for M, K, N in gemms)
    dw_macs = sum(dw)
    print(f"GEMM MACs {gemm_macs/1e6:.1f} M ({len(gemms)} layers), depthwise MACs {dw_macs/1e6:.1f} M, "
          f"DDR traffic {traffic/1e6:.2f} MB/inference")
    for bw in DDR_MBPS:
        print(f"  DDR floor at {bw} MB/s: {traffic/bw/1e3:.1f} ms")
    print()
    hdr = (f"{'R x C':>7} {'PEs':>4} {'DSPs':>5} {'fits':>5} {'util':>6} {'Mcycles':>8} "
           + " ".join(f"{f'@{f}MHz ms':>10}" for f in CLOCKS_MHZ)
           + f" {'GOPS@150':>9} {'acc KB':>7}")
    print(hdr)
    for R, C in CANDIDATES:
        cyc = sum(gemm_cycles(M, K, N, R, C) for M, K, N in gemms)
        util = gemm_macs / (cyc * R * C)
        dsps = R * C + REQ_DSP_PER_COL * C
        fits = "yes" if dsps <= DSP_TOTAL else "NO"
        times = [cyc / (f * 1e3) for f in CLOCKS_MHZ]
        gops = 2 * gemm_macs / (cyc / 150e6) / 1e9
        acc_kb = ACC_DEPTH * C * 4 / 1024 * 2  # double-buffered int32 accumulators
        print(f"{R:>3} x {C:<3} {R*C:>4} {dsps:>5} {fits:>5} {util:>6.1%} {cyc/1e6:>8.2f} "
              + " ".join(f"{t:>10.2f}" for t in times)
              + f" {gops:>9.1f} {acc_kb:>7.0f}")


if __name__ == "__main__":
    main()
