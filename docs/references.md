# References

## Google Coral Edge TPU benchmarks
<https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/benchmarks> (page dated 2020)

Time per inference (ms), TensorFlow Lite models, ImageNet 1000-class, model execution only
(no image pre-processing), measured with C++ benchmarks:

| Model | Desktop CPU¹ | Desktop CPU + USB Accel (Edge TPU) | Embedded CPU² | Dev Board³ (Edge TPU) |
|---|---|---|---|---|
| MobileNet v1 (224×224) | 53 | 2.4 | 164 | 2.4 |
| MobileNet v2 (224×224) | 51 | 2.6 | 122 | 2.6 |

1. Single Intel Xeon Gold 6154 @ 3.00 GHz
2. Quad-core Cortex-A53 @ 1.5 GHz
3. Quad-core Cortex-A53 @ 1.5 GHz + Edge TPU

Edge TPU peak: 4 TOPS (INT8) at 2 TOPS/W (0.5 W per TOPS).

## Coral model files (chosen model)
Coral image-classification models page: <https://gweb-coral-full.uc.r.appspot.com/models/image-classification/>
Files: <https://github.com/google-coral/test_data> (Apache 2.0, archived and read-only)

| Model file (CPU / `_edgetpu`) | TF | Top-1 / Top-5 | Edge TPU latency (USB Accel) | Size |
|---|---|---|---|---|
| `mobilenet_v1_1.0_224_quant` | 1 | 69.5% / 90.6% | 2.8 ms | 4.4 MB |
| **`tf2_mobilenet_v1_1.0_224_ptq`** (primary) | 2 | 69.5% / 89.8% | 2.8 ms | 4.5 MB |
| `mobilenet_v2_1.0_224_quant` | 1 | 73.2% / 90.0% | 2.9 ms | 4.0 MB |
| `tf2_mobilenet_v2_1.0_224_ptq` (stretch) | 2 | 73.2% / 91.8% | 3.0 ms | 4.1 MB |

## TFLite int8 reference kernels (C++ software reference)
<https://github.com/tensorflow/tensorflow/tree/master/tensorflow/lite/kernels/internal/reference/integer_ops> (Apache 2.0)
Header-only: `conv.h` (`ConvPerChannel`), `depthwise_conv.h` (`DepthwiseConvPerChannel`), `fully_connected.h`, `pooling.h`, `mean.h`, `add.h`, and others.
Int8 spec: <https://www.tensorflow.org/lite/performance/quantization_spec>

## MobileNetV2 HLS reference (superseded, see docs/research/model_selection.md)
<https://github.com/ignperez-udec/MobileNet-V2-inference-HLS>
- Layout: `Hardware/{HLS/{src_hw,src_tb},Vitis,Vivado}`, `Python/{functions.py, model_mobilenet.py, test_CNN.py, uart_image.py, imagenet_class.txt}`, `Weights/{mobilenet.pth, weights.dat, bias.dat}`.
- Precision: **per-layer fixed-point, not INT8**. `model_mobilenet.py` is a NumPy model with per-layer fractional-bit tables.
- No published results and **no license file**. Treat it as all rights reserved: use it for reference and keep it out of our repo (see `third_party/`).

## Google TPU v1
Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit," ISCA 2017.
256×256 INT8 systolic array, 24 MiB unified buffer, weight-stationary.

## ZedBoard / XC7Z020
53,200 LUTs, 106,400 FFs, 220 DSP48E1, 140 × 36 Kb BRAM (≈ 630 KB), dual Cortex-A9 @ 667 MHz, 512 MB DDR3.
