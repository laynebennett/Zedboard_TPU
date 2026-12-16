# INT8 TPU-Style DNN Accelerator on the ZedBoard

CprE 487/587 Group 3 final project (Layne Bennett & Sumedh Singh).

An 8×8 INT8 systolic-array accelerator (a small TPU) for the ZedBoard's Zynq-7020, written in VHDL.
It runs all of **MobileNet V1** (Coral's `tf2_mobilenet_v1_1.0_224_ptq.tflite`), including the
depthwise layers, **bit-exact against TFLite on every layer**, in about 138 ms per image.

## Run it on a lab ZedBoard

You need a CprE 487/587 lab machine (Linux, Vitis 2020.1 under `/remote/Xilinx/2020.1`) and a
ZedBoard. Nothing has to be built in Vivado: the finished hardware is in the repo as
[`hw/vivado/tpu_accelerator.xsa`](hw/vivado/tpu_accelerator.xsa).

**1. Set up the board.**
- Boot-mode jumpers (JP7–JP11, "MIO 2–6") all on **GND**: that selects JTAG boot.
- Micro-USB cable from the PC to the **PROG** port (J17, next to the power switch). The other
  micro-USB port (UART, J14) isn't needed.
- Power cable in, power switch (SW8) **on**. The green POWER LED lights up.

**2. Clone and run.**
```sh
git clone -b demo https://git.ece.iastate.edu/layneben/cpre487.git
cd cpre487
./run_on_fpga.sh
```

`-b demo` gets this branch, the ready-to-run version; `main` has an older layout without `run_on_fpga.sh`.

That one script:
1. creates a Vitis workspace from `tpu_accelerator.xsa` (a few minutes, first run only)
2. builds the program in `sw/app/`
3. programs the FPGA and downloads the program over JTAG. The program has the MobileNet V1 weights,
   test image and expected outputs built in (about 10 MB), so this takes a minute or so
4. runs it and prints its output until it reports a result

**3. Read the result.** The output has three parts:
- **TPU tests:** 13 test jobs (1×1 and depthwise convolutions) run on the TPU, every output byte
  compared with the simulation's expected values, plus register, error and reset checks. Ends with
  `ALL TPU TESTS PASSED`.
- **MobileNet V1:** the whole network on the Grace Hopper test image, one line per layer with its
  TPU jobs, TPU clocks, time and `ok` when it matches TFLite. Then the top-5 classes (top-1 should
  be **653, military uniform**) and the total time.
- **Lab 7 CNN:** the course's 64×64 CNN from lab 7 on its 3 images, with its six convolutions and
  first dense layer on the TPU. Each image is checked layer by layer, and its top-1 class must match
  lab 7's (163, 160, 40). Then the average time per inference and per layer. With `--runs N` it
  runs N inferences through the 3 images for a steadier average.

The last line is `RESULT: PASS` (or `RESULT: FAIL`), and the script exits with 0 when everything
passed. The full output is saved in `sw/workspace/last_run.log`.

### Options
| command | does |
|---|---|
| `./run_on_fpga.sh --runs 1000` | benchmark on 1 to 1000 different real photos from the SD card (see [Benchmark](#benchmark-on-real-photos)): average time per inference and per layer, bit-exactness on every photo, top-1/top-5 accuracy |
| `./run_on_fpga.sh --fresh` | delete and recreate the Vitis workspace (after a Vitis error, or to start clean) |
| `./run_on_fpga.sh --xsa other.xsa` | use different hardware (the workspace is recreated automatically when the XSA changes) |
| `./run_on_fpga.sh --build-only` | create and build only, no board needed |
| `./run_on_fpga.sh --pc` | build and run the same tests on the PC with a software model of the TPU (no board, no Vitis) |
| `./run_on_fpga.sh --help` | all options |

### Using the Vitis GUI instead
After the script has created the workspace once (`./run_on_fpga.sh --build-only` is enough):
1. Open it in Vitis: `/remote/Xilinx/2020.1/Vitis/2020.1/bin/vitis -workspace sw/workspace`, and
   close the Welcome tab.
2. Right-click `tpu_app` → **Run As → Launch on Hardware (Single Application Debug)**. Vitis
   builds it, programs the board and runs it.
3. The output goes to its own console page. In the Console tab, click the arrow next to the
   monitor icon ("Display Selected Console") and pick **TCF Debug Virtual Terminal - ARM Cortex-A9
   MPCore #0**. The default page stays empty.

The program is the same one the script runs, model data included, so nothing else is needed. For the
benchmark from the GUI, change `model_runs = 1` near the top of `sw/app/main.cpp` to the number of
photos (up to 1000) and run again. Close
Vitis before using `./run_on_fpga.sh` again: only one of them can use the workspace at a time.

If Vitis 2020.1 is installed somewhere else, point the script at it:
`XILINX_VITIS=/path/to/Vitis/2020.1 ./run_on_fpga.sh`.

### Benchmark on real photos
`--runs N` runs MobileNet V1 on N different photos (up to 1000) read from the ZedBoard's SD card, and
prints the average, minimum and maximum time per inference, the average time per layer, how many
photos gave exactly TFLite's output, and top-1/top-5 accuracy against the photos' true classes.

The photos are 1000 ImageNet validation photos of 10 classes from
[Imagenette](https://github.com/fastai/imagenette) (Apache 2.0), 100 per class, in one 152 MB file,
`TPU_SET.BIN`, together with TFLite's expected output and the true class of each.

1. **Make `TPU_SET.BIN`** (once, on a machine with the Python environment from
   [`model/README.md`](model/README.md); TensorFlow computes the expected outputs):
   ```sh
   curl -L -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
   .venv/bin/python model/scripts/make_image_set.py imagenette2-320.tgz --out model/datasets/imagenette_set --count 1000
   ```
2. **Copy it** to the root of a FAT32 SD card (any size; the ZedBoard takes full-size SD cards) with a
   card reader, and put the card in the ZedBoard's SD slot (J12).
3. **Run** `./run_on_fpga.sh --runs 1000` (or fewer). Reading a photo from the card and checking its
   result are not part of the timing.

The PC build (`./run_on_fpga.sh --pc --runs N`) reads `model/datasets/imagenette_set/TPU_SET.BIN`
instead, slowly.

### If it doesn't work
| symptom | fix |
|---|---|
| `xsct not found` | not a lab machine, or Vitis is elsewhere: set `XILINX_VITIS` (see above) |
| `No ZedBoard found over JTAG` / `no targets found` | power, the PROG cable (J17, not J14), or try another cable/USB port. Close Vivado's Hardware Manager and the Vitis GUI if either is connected to the board |
| program starts, but no output | boot jumpers not all on GND |
| errors while creating the workspace | `./run_on_fpga.sh --fresh` |
| `no sd card` / `TPU_SET.BIN not found on the sd card` (with `--runs`) | the card isn't FAT32, isn't fully inserted, or `TPU_SET.BIN` isn't in its root folder |
| `model data does not match mobilenet_v1_hw.h` | the model files changed after the last build: `./run_on_fpga.sh --fresh` |
| `no RESULT line after 600 s` | the board hung; power-cycle it and run again |
| a layer shows `FAIL` | the line names the first wrong pixel and channel; `sw/workspace/last_run.log` has the whole run |

The lines `flatpak: ... libxml2.so.2: no version information available` that the lab machines
print are harmless; the script hides them (run with `SHOW_ALL=1 ./run_on_fpga.sh` to see
everything).

## What's in the repository

| folder | contents |
|---|---|
| [`run_on_fpga.sh`](run_on_fpga.sh) | the one script above |
| [`hw/`](hw/README.md) | the accelerator in VHDL (`rtl/`), its testbenches (`tb/`) and the finished hardware (`vivado/tpu_accelerator.xsa`) |
| [`sw/`](sw/README.md) | the program that runs on the ZedBoard's ARM core: driver (`driver/`), tests and MobileNet runner (`app/`), Vitis scripts (`vitis/`), PC build (`Makefile`) |
| [`model/`](model/README.md) | MobileNet V1: the TFLite model, the exported weights, TFLite's per-layer outputs (golden data) and the TPU plan (`mobilenet_v1/hw/`); the lab 7 CNN's TPU data (`lab7_cnn/hw/`); the Python scripts that make them |
| `lab7_model/` | lab 7's CNN as handed in: the course's FP32 model and images (`data/`), its software, hardware and results; `model/scripts/export_lab7.py` reads it |
| [`docs/`](docs/README.md) | design documents; [`docs/architecture/tpu_architecture.md`](docs/architecture/tpu_architecture.md) is the main one (register map, data layouts, measured results) |
| [`animations/`](animations/README.md) | Manim videos of how the systolic array computes a 1×1 and a depthwise layer |
| [`PROJECT_PLAN.md`](PROJECT_PLAN.md) | the project plan and progress |

## How it works, briefly
- **Hardware** (`hw/rtl/`): an 8×8 output-stationary systolic array of INT8 MACs, eight
  requantization lanes (bit-exact TFLite int32 → int8), a tile sequencer that walks a whole layer
  slice per start, and a depthwise window fetcher. It sits in a Zynq block design with four on-chip
  buffers (activations, weights, outputs, parameters), an AXI CDMA that copies between DDR and the
  buffers, and an AXI-Lite register interface, all at 150 MHz.
- **Software** (`sw/app/`): the ARM walks a precomputed plan of 289 steps: CDMA copies, 84 TPU jobs,
  and three small CPU steps (input quantization, the first layer's im2col, the average pool).
- **Model** (`model/`): `model/scripts/export_hw.py` turns the TFLite model into that plan and checks
  it bit-exact against TFLite in NumPy before anything runs on the board.

Measured on the board: 138.1 ms per image, of which the TPU is busy for 80.2 ms (58%); details in
[`docs/architecture/tpu_architecture.md`](docs/architecture/tpu_architecture.md).

## Rebuilding things (not needed to run it)
- **Simulation:** `hw/scripts/sim_ghdl.ps1` runs every testbench in GHDL (Windows PowerShell; see
  [`hw/README.md`](hw/README.md)).
- **Model data:** `model/scripts/export_tflite.py --hw` regenerates the weights, golden data and TPU
  plan (needs Python with TensorFlow; see [`model/README.md`](model/README.md)).
  `model/scripts/export_lab7.py` does the same for the lab 7 CNN (needs only NumPy).
- **Hardware:** the block design is described in `docs/architecture/tpu_architecture.md` §6, and
  `hw/rtl/top/tpu_core.vhd` is added to it as a module reference. Export the hardware with the
  bitstream included, then run `./run_on_fpga.sh --xsa <new xsa>`.
