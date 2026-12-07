# Model selection: what to benchmark against the Coral Edge TPU

**Recommendation:** use **MobileNet V1 1.0 224, TF2 post-training-quantized INT8**
(`tf2_mobilenet_v1_1.0_224_ptq.tflite`) as the primary model. Use the **TFLite reference integer
kernels** (C++, header-only, Apache 2.0) as the bit-exact software reference. MobileNetV2
(`tf2_mobilenet_v2_1.0_224_ptq.tflite`) becomes the stretch goal.

## Verified model contents (2026-12-06)

Inspected with `model/scripts/inspect_tflite.py` (needs only `pip install tflite numpy`).

| | `tf2_mobilenet_v1_1.0_224_ptq` | `tf2_mobilenet_v2_1.0_224_ptq` |
|---|---|---|
| File size | 4,603,838 B (`_edgetpu`: 4,848,278 B) | 4,070,174 B (`_edgetpu`: 4,430,486 B) |
| Model input | **UINT8** [1,224,224,3], scale 1/127.5, zp 127 → `QUANTIZE` op → int8 | same |
| Model output | **UINT8** [1,1001], scale 1/256, zp 0 (after int8 `SOFTMAX` → `QUANTIZE`) | same |
| Internal tensors | all INT8 activations, INT8 weights, INT32 biases | same |
| Weights | INT8, **per-channel** (one scale per output channel), zero point 0 | same |
| Operators | 15 `CONV_2D`, 13 `DEPTHWISE_CONV_2D`, `MEAN`, `RESHAPE`, `SOFTMAX`, 2 `QUANTIZE` (33 total) | 36 `CONV_2D`, 17 `DEPTHWISE_CONV_2D`, **10 `ADD`**, `MEAN`, `RESHAPE`, `SOFTMAX`, 2 `QUANTIZE` (68 total) |
| Fused activation | RELU6 on every conv except the classifier | RELU6 or none |
| Classifier | a **1×1 `CONV_2D`** 1024→1001 (not `FULLY_CONNECTED`); 1001 classes incl. background | same |
| Global pool | `MEAN` over 7×7 | same |
| Total MACs | **568,741,376** | **300,775,552** |
| 1×1 conv MACs | 540,517,376 (**95.0%**) | 269,221,120 (89.5%) |
| Depthwise MACs | 17,385,984 (3.1%) | 20,716,416 (6.9%) |
| First 3×3 conv MACs | 10,838,016 (1.9%) | 10,838,016 (3.6%) |
| INT8 weight bytes | 4,210,112 | 3,471,040 |

What this means for the design:
- **A GEMM-only array covers 95% of V1's MACs**, including the classifier, because it is also a 1×1 conv.
- Only three op kinds besides conv are needed, and all are cheap enough for the ARM core: the
  input `QUANTIZE` (uint8 → int8 is `x − 128`, since zp 127 → −1 with the same scale), `MEAN`, and `SOFTMAX`.
  The output `QUANTIZE` is optional: argmax can be taken on the int8 softmax or even on the
  classifier logits.
- The first 3×3 conv (3 input channels) can run on the array as a GEMM via im2col (K = 27), or on the CPU.

## Why this model

1. **It is the exact file Coral benchmarks.** Coral publishes the CPU `.tflite` and the compiled
   `_edgetpu.tflite` of the same model (google-coral/test_data, Apache 2.0). Running the same
   weights on our accelerator gives a like-for-like comparison: same network, same quantization,
   same accuracy target.
2. **It is true INT8.** Coral offers two versions of each MobileNet:

   | Coral file | TF | Quantization | Top-1 / Top-5 | Edge TPU latency |
   |---|---|---|---|---|
   | `mobilenet_v1_1.0_224_quant.tflite` | 1 | QAT, uint8 per-tensor (older format) | 69.5% / 90.6% | 2.8 ms |
   | **`tf2_mobilenet_v1_1.0_224_ptq.tflite`** | 2 | **PTQ, int8 per-channel weights (verified)** | 69.5% / 89.8% | 2.8 ms |
   | `mobilenet_v2_1.0_224_quant.tflite` | 1 | QAT, uint8 per-tensor | 73.2% / 90.0% | 2.9 ms |
   | `tf2_mobilenet_v2_1.0_224_ptq.tflite` | 2 | PTQ, int8 per-channel (verified) | 73.2% / 91.8% | 3.0 ms |

   Latency and accuracy come from the Coral models page (USB Accelerator on a desktop host). The
   benchmarks page gives 2.4 ms (V1) and 2.6 ms (V2) on the Edge TPU, 164 ms / 122 ms on a
   Cortex-A53, and 53 ms / 51 ms on a Xeon.
   The TF2 files match the TFLite int8 spec used by the reference kernels below:
   per-channel symmetric weights in [-127, 127], asymmetric per-tensor activations in
   [-128, 127], int32 bias. Verified below.

3. **V1 is much easier to implement than V2, and it suits a systolic array better.**

   | | MobileNet V1 | MobileNet V2 |
   |---|---|---|
   | Layer types | 3×3 conv, 3×3 depthwise, 1×1 pointwise, avg-pool, FC | the same, **plus** residual adds, linear (no-activation) bottlenecks, expansion layers |
   | Structure | Straight chain: 1 conv + 13 × (dw + pw) + pool + FC (28 layers) | 17 inverted-residual blocks of 3 layers, with skip connections |
   | Activation | ReLU6 everywhere (a clamp in int8) | ReLU6 or none per layer |
   | Ops needing extra HW/SW | none | int8 residual **Add** with two input scales; must keep the skip tensor alive |
   | MACs / params | ~569 M / 4.2 M | ~300 M / 3.4 M |
   | Share of MACs in 1×1 convs | ~95% (MobileNet paper) | lower; depthwise is a larger share |

   With V1, a systolic array that only does **1×1 convolutions (a plain GEMM)** covers about 95%
   of the work. The first 3×3 conv, the depthwise layers, the pooling and the FC can stay on the
   ARM core at first. V1 also does more MACs per inference, which makes the effective GOPS higher
   and the comparison easier to read.

## C++ reference implementation

**TensorFlow Lite reference integer kernels**
(`tensorflow/lite/kernels/internal/reference/integer_ops/`, Apache 2.0):

- `conv.h` → `reference_integer_ops::ConvPerChannel(...)`
- `depthwise_conv.h` → `reference_integer_ops::DepthwiseConvPerChannel(...)`
- also `fully_connected.h`, `pooling.h`, `mean.h`, `add.h` (for V2)
- Header-only inline functions. They depend only on `<algorithm>` and `internal/common.h`
  (`MultiplyByQuantizedMultiplier`, shape helpers), so they can be vendored into `sw/reference/`
  and built bare-metal on the Cortex-A9 without the TFLite runtime.

The int8 inner loop is the exact datapath our hardware must implement:

```
acc  = Σ filter[k] * (input[k] + input_offset)      // int8×int8 → int32 accumulate
acc += bias[oc]                                     // int32 per-channel bias
acc  = MultiplyByQuantizedMultiplier(acc, M[oc], shift[oc])   // per-channel requant
acc += output_offset
out  = clamp(acc, act_min, act_max)                 // ReLU6 = clamp in int8 units
```

So the plan is:
- **PE array** = the MAC and accumulate part. The `input_offset` term can be folded into the
  bias ahead of time, because weights are symmetric:
  `Σ w·(x+o) = Σ w·x + o·Σ w`.
- **Post-processing block** = requant + offset + clamp. This replaces the lab 7
  `dequantization` (lab 7 uses a single scale; here each output channel has its own
  multiplier and shift).

### Model loading (no flatbuffer parsing on the board)
A Python script (`model/scripts/export_tflite.py`) uses `tf.lite.Interpreter`:
- reads each tensor's int8 weights, int32 biases, scales and zero points
- computes the per-channel `(multiplier, shift)` pairs the same way TFLite does
- writes a binary blob plus a C header with the layer table
- dumps golden per-layer activations for a few images (`experimental_preserve_all_tensors=True`)

The board code then only `memcpy`s weights and never parses `.tflite`.

## Alternatives considered

| Option | Verdict |
|---|---|
| ignperez-udec/MobileNet-V2-inference-HLS | Fixed-point (not INT8), no license, no published results, and its weights don't match Coral's. Keep it as a structural reference only. |
| Full TFLite / TFLite Micro runtime on the ZedBoard | Possible for an extra CPU baseline under Linux, but heavy for bare-metal and not needed. We take the kernels, not the runtime. |
| CMSIS-NN | Targets Cortex-M (Helium/DSP extensions), not the Cortex-A9. Same int8 math as TFLite, so it adds nothing for us. |
| TF1 `*_quant.tflite` (uint8) models | They also work (uint8 → int8 is a −128 offset), but the TF2 per-channel int8 files match the current kernels directly. |
| Small V1 variants (`mobilenet_v1_0.25_128_quant`, etc.) | Useful for fast simulation and debug. Coral lists their latency on the models page, so they are also valid comparison points if 224 is too slow. |

## Sources
- Coral benchmarks: https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/benchmarks
- Coral image-classification models: https://gweb-coral-full.uc.r.appspot.com/models/image-classification/
- Model files: https://github.com/google-coral/test_data (Apache 2.0, archived/read-only)
- TFLite int8 reference kernels: https://github.com/tensorflow/tensorflow/tree/master/tensorflow/lite/kernels/internal/reference/integer_ops
- TFLite int8 quantization spec: https://www.tensorflow.org/lite/performance/quantization_spec
- Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," 2017
