# model/ — MobileNet V1: model, weights, golden data and the TPU plan

| path | contents |
|---|---|
| `mobilenet_v1/tf2_mobilenet_v1_1.0_224_ptq.tflite` | Coral's INT8 MobileNet V1 (ImageNet, 224×224), the model the TPU runs. `_edgetpu.tflite` is the Coral-compiled version, kept for the comparison; `imagenet_labels.txt` maps class numbers to names |
| `mobilenet_v1/weights/` | the int8 weights, int32 biases and per-channel requant parameters, exported from the `.tflite` |
| `mobilenet_v1/golden/` | TFLite's output of every layer for three inputs (`grace_hopper` and two random images): what the board's output is compared with |
| `mobilenet_v1/hw/` | **the TPU plan** the board runs: TPU blob, layer/job/step tables (`mobilenet_v1_hw.h`) and the board data image (`mobilenet_v1_hw_data.bin`) built into the board program |
| `test_images/grace_hopper.bmp` | the test image (from google-coral/test_data); expected top-1 is 653, "military uniform" |
| `scripts/export_tflite.py` | exports `weights/` and `golden/` from the `.tflite`, checked bit-exact against TFLite; `--hw` also runs `export_hw.py` |
| `scripts/export_hw.py` | turns the weights and golden data into the TPU plan in `hw/`, checked bit-exact in NumPy |
| `scripts/export_lab7.py` | the lab 7 CNN for the TPU: quantizes `lab7_model/data/` exactly as lab 7 did (checked against lab 7's arrays), turns its float requant into the TPU's fixed-point one, checks all 3 images keep lab 7's top-1 class, and writes `lab7_cnn/hw/` (weights in FB8, P_BUF entries, images, golden outputs of every layer) |
| `scripts/make_image_set.py` | makes `TPU_SET.BIN`, the benchmark's 1000 Imagenette photos with TFLite's expected outputs and true classes, for the SD card (written to the git-ignored `datasets/`; see the root README) |
| `scripts/inspect_tflite.py`, `scripts/array_sweep.py` | print the model's layers and MACs; estimate cycles for other array sizes |

All of these files are committed, so running on the board needs no Python. The steps below are only
needed to regenerate them.

## Python environment
Python 3.10+ with the packages in `requirements.txt` (TensorFlow is only needed by
`export_tflite.py`). From the repository root:
```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r model/requirements.txt
```
(On Windows: `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r model\requirements.txt`.)

The commands below use `.venv/bin/python`; on Windows, use `.venv\Scripts\python` and backslashes.

## Getting the Coral models (Apache 2.0, google-coral/test_data)
They're already in `mobilenet_v1/`. To download them again:
```sh
base=https://github.com/google-coral/test_data/raw/master
for f in tf2_mobilenet_v1_1.0_224_ptq.tflite tf2_mobilenet_v1_1.0_224_ptq_edgetpu.tflite imagenet_labels.txt; do
    curl -L -o model/mobilenet_v1/$f $base/$f
done
```
See `docs/research/model_selection.md` for why this model was chosen.

## Export weights + golden data
```sh
.venv/bin/python model/scripts/export_tflite.py model/mobilenet_v1/tf2_mobilenet_v1_1.0_224_ptq.tflite \
    --out model/mobilenet_v1 --name mobilenet_v1 --image model/test_images/grace_hopper.bmp --random 2 --hw
```
Writes:
- `weights/mobilenet_v1.bin`: 4.4 MB blob (16-byte aligned, little-endian). Per conv layer it holds int8 weights, int32 bias, int32 folded bias, int32 multiplier and int32 shift.
- `weights/mobilenet_v1.h`: `tfl_layer_t mobilenet_v1_layers[33]` with shapes, strides, padding, zero points, clamp range and blob offsets.
- `weights/mobilenet_v1.json`: the same table for Python tools.
- `golden/<sample>/`: `input.bin` (uint8 224×224×3), `NN_<op>.bin` (each layer's raw output) and `index.json` (shapes, top-5).

The script exits non-zero if its NumPy re-implementation of any conv/depthwise/add layer differs
from TFLite's reference kernels.
`model/test_images/grace_hopper.bmp` comes from google-coral/test_data. Its expected top-1 is 653, "military uniform".

## TPU plan (`--hw`)
`--hw` also runs `model/scripts/export_hw.py`, which can run on its own (it needs no TensorFlow, only
the files above):
```sh
.venv/bin/python model/scripts/export_hw.py model/mobilenet_v1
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
- `mobilenet_v1_hw_data.bin`: about 10 MB, the blob, the Grace Hopper input and its golden outputs
  in one image, at the offsets in `mobilenet_v1_hw.h`. The board program embeds it
  (`sw/app/model_data.cpp`) and the PC build reads it.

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
