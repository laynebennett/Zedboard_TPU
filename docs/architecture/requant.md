# Requantization unit (`hw/rtl/postproc/requant.vhd`)

Turns each 32-bit array result into the int8 activation the next layer reads. The output is
bit-exact with TFLite's int8 `ConvPerChannel` / `DepthwiseConvPerChannel` kernels.

## What it computes

For one output value of channel `c`:

```
x = acc + bias[c]                                   (int32, wraps like C)
y = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, mult[c]), rshift[c])
out = clamp(y + out_zp, act_min, act_max)           (int8)
```

- **`acc`**: the raw systolic-array sum of `w * x` over the int8 inputs. Padded taps must use the
  input zero point.
- **`bias[c]`**: the **folded bias** `b + in_off * sum(w)` from `export_tflite.py` (`bf_off` in the
  blob). It accounts for the input zero point, so the array never subtracts it.
- **`mult[c]`, `rshift[c]`**: the per-channel quantized multiplier (in [2^30, 2^31)) and right
  shift (`-shift` from the blob).
- **`out_zp`, `act_min`, `act_max`**: per layer. ReLU and ReLU6 are just the clamp range.

Only right shifts are supported. Every layer of MobileNet V1 (shift −18…−1) and V2 (−21…−1)
needs only right shifts.

## Interface and timing

| port | width | meaning |
|---|---|---|
| `in_valid`, `in_last` | 1 | one value per clock; `last` passes through |
| `in_acc`, `in_bias`, `in_mult` | 32 | signed |
| `in_rshift` | 5 | unsigned, 0–31 |
| `in_zp`, `in_min`, `in_max` | 8 | signed |
| `out_valid`, `out_last`, `out_data` | 1, 1, 8 | int8 result |

- **Throughput:** one value per clock.
- **Latency:** 11 clocks.
- **No back-pressure,** same as the array.
- **Parameters travel with each value,** so the channel or layer can change on any clock.
- **Width:** a single lane. The array outputs 8 channels per clock, so the accelerator needs
  8 of these side by side to keep up.

The pipeline:

| stages | work |
|---|---|
| 1 | input registers |
| 2 | `acc + bias` |
| 3–5 | 32×32 multiply, with registers for the DSP cascade |
| 6 | rounding nudge |
| 7 | truncating ÷2^31, plus the saturation case |
| 8 | arithmetic shift and remainder test |
| 9 | round |
| 10 | add the zero point |
| 11 | clamp |

## Verification

The testbench is `hw/tb/unit/requant_tb.vhd`, with vectors in `hw/tb/vectors/requant_vectors.txt`.
To regenerate the vectors, run `hw/tb/gen/gen_requant_vectors.py`.

There are 7,980 vectors:

- **5,480 real outputs** sampled from every conv and depthwise layer of MobileNet V1 and V2 on the
  Grace Hopper image. Each vector's `acc` is the raw array sum and its expected value is TFLite's
  byte from the golden dump, so these vectors check the raw-sum plus folded-bias path end to end.
- **2,500 synthetic vectors:**
  - every shift from 0 to 31
  - int32 extremes
  - exact rounding ties on both signs
  - random clamp windows

The driver inserts random idle clocks and checks that `last` passes through. All 7,980 pass in
GHDL (`hw/scripts/sim_ghdl.ps1 -Top requant_tb`).

These deliberate bugs are each caught:

| mutation | mismatches |
|---|---|
| no negative-threshold +1 | 26 |
| floor instead of truncation | 17 |
| no rounding nudge | 23 |
| `>=` instead of `>` | 85 |
| no clamp | 2,461 |
| zero point one stage late | 1,319 |

## Synthesis result

Out-of-context implementation of one lane in Vivado 2020.1 (xc7z020-1, 150 MHz clock):
**4 DSP48E1** for the 32×32 multiply, and **WNS positive**, so it meets 150 MHz.

DSP budget with 8 full-rate lanes:

| block | DSPs |
|---|---|
| 8×8 array (2 per PE) | 128 |
| 8 requant lanes (4 each) | 32 |
| **total** | **160 of 220 (73%)** |
| left for everything else | 60 |
