# model/ — networks, weights, quantization

| Folder | Contents |
|---|---|
| `class_cnn/` | The CNN used in the CprE 487/587 labs (weights + INT8 export), for comparing against labs 2–7. |
| `mobilenet_v1/` | **Primary model.** Coral's `tf2_mobilenet_v1_1.0_224_ptq.tflite` (INT8, ImageNet 224×224). `weights/` holds exported int8 weights, int32 biases and per-channel requant params. `golden/` holds per-layer reference activations. |
| `mobilenet_v2/` | Stretch goal: `tf2_mobilenet_v2_1.0_224_ptq.tflite`. |
| `scripts/` | `inspect_tflite.py` prints tensor types, quantization and per-layer MACs (`pip install tflite numpy`). Python: load model, quantize to INT8, export binary/header weights, dump golden activations, measure accuracy. |

Large binaries (`*.pth`, `*.tflite`, `*.bin`, `*.dat`) are git-ignored. Regenerate them with `scripts/`.

## Getting the Coral models (Apache 2.0, google-coral/test_data)
```powershell
$base = "https://github.com/google-coral/test_data/raw/master"
foreach ($f in "tf2_mobilenet_v1_1.0_224_ptq.tflite","tf2_mobilenet_v1_1.0_224_ptq_edgetpu.tflite","imagenet_labels.txt") { Invoke-WebRequest "$base/$f" -OutFile "model/mobilenet_v1/$f" }
```
See `docs/research/model_selection.md` for why this model was chosen.

## Python environment
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r modelequirements.txt
```

## Export weights + golden data
```powershell
.venv\Scripts\python model\scripts\export_tflite.py model\mobilenet_v1\tf2_mobilenet_v1_1.0_224_ptq.tflite --out model\mobilenet_v1 --name mobilenet_v1 --image model\test_images\grace_hopper.bmp --random 2 --hw
```
Writes:
- `weights/mobilenet_v1.bin`: 4.4 MB blob (16-byte aligned, little-endian). Per conv layer it holds int8 weights, int32 bias, int32 folded bias, int32 multiplier and int32 shift.
- `weights/mobilenet_v1.h`: `tfl_layer_t mobilenet_v1_layers[33]` with shapes, strides, padding, zero points, clamp range and blob offsets.
- `weights/mobilenet_v1.json`: the same table for Python tools.
- `golden/<sample>/`: `input.bin` (uint8 224×224×3), `NN_<op>.bin` (each layer's raw output) and `index.json` (shapes, top-5).

The script exits non-zero if its NumPy re-implementation of any conv/depthwise/add layer differs
from TFLite's reference kernels. It is bit-exact for both MobileNet V1 and V2.
`model/test_images/grace_hopper.bmp` comes from google-coral/test_data. Its expected top-1 is 653, "military uniform".

## TPU plan (`--hw`)
`--hw` also runs `model/scripts/export_hw.py`, which can run on its own (it needs no TensorFlow, only
the files above):
```powershell
.venv\Scripts\python model\scripts\export_hw.py model\mobilenet_v1
```
It writes `hw/`:
- `mobilenet_v1_hw.bin`: 4.7 MB TPU blob. Per TPU layer, its W_BUF words (FB8 for 1×1 and the
  classifier, FB8 over the 27 im2col taps for layer 1, block-diagonal words for depthwise) and its
  P_BUF entries `{folded bias, mult, rshift, 0}`, 64-byte aligned and copied into the buffers as they are.
- `mobilenet_v1_hw.h`: three tables for the board. `mobilenet_v1_hw_layers` (what each layer is and
  where its output lives in the DDR activation arena), `mobilenet_v1_hw_jobs` (84 `tpu_job`s) and
  `mobilenet_v1_hw_steps` (289 steps: CDMA copies, job runs, and 3 CPU steps: input quantize,
  layer 1 im2col, mean). The board walks the steps in order.
- `mobilenet_v1_hw.json`: the same, for Python tools.

All activations use row-aligned PB8 (`[H][ceil(W/8)][C][8]`, docs/architecture/tpu_architecture.md
§13.4), so one layer's output is the next layer's input with no repacking. Depthwise layers run in
row bands with halo rows; 1×1 layers split into pixel chunks (and filter chunks when the weights
don't fit W_BUF). In total that's 12.0 M array clocks (about 80 ms at 150 MHz) and 15.8 MB of copies.

The script then runs every step on a NumPy model of the DDR arena, the four buffers and the TPU job
semantics, and compares every layer with TFLite's golden output. It is bit-exact on all 28 TPU layers
and the CPU steps for all three samples, and exits non-zero otherwise. The class ranking is taken from
the classifier's logits (layer 29); the softmax is left out because it doesn't change the order. Ranks
4 and 5 of `grace_hopper` differ from `index.json` only because those classes tie at 1/256 after the
softmax.
