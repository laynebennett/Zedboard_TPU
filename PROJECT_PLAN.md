# Project Plan — INT8 TPU-Style DNN Accelerator on the ZedBoard

Group 3 · Layne Bennett & Sumedh Singh · CprE 487/587
Source: `docs/proposal/Group 3 Project Proposal-1.pdf`

> **Status:** the TPU architecture (array shape, dataflow, buffer sizes) is **still being researched**.
> This plan fixes the scope, interfaces, milestones and evaluation method. Steps that depend on the
> architecture choice are marked **[ARCH]**.

---

## 1. Goals (from the proposal and course guidelines)

**Hardware**
- H1. VHDL INT8 MAC unit (starting from the lab 7 MAC).
- H2. Configurable MAC array or small systolic array.
- H3. Control logic and data buffering.
- H4. Synthesis and implementation on the ZedBoard (XC7Z020).
- H5. HW/SW integration with a C/C++ control program on the ARM core.

**Model and inference**
- M1. A suitable INT8 network: **MobileNet V1 1.0 224, the TF2 INT8 model Coral benchmarks** (`tf2_mobilenet_v1_1.0_224_ptq.tflite`), plus the class CNN. MobileNetV2 (`tf2_mobilenet_v2_1.0_224_ptq.tflite`) is the stretch goal. Rationale: `docs/research/model_selection.md`.
- M2. Quantize weights and activations. Build a software INT8 reference that matches the hardware bit for bit.
- M3. Benchmark the class model and compare with our earlier labs (CPU-only lab, lab 7 accelerator).
- M4. Benchmark MobileNet V1 (and V2 if time allows) and compare with the published Google Coral Edge TPU numbers for the **same model file**.

**Evaluation**
- Latency, throughput (GOPS), resource utilization (LUT/FF/DSP/BRAM), power and energy per inference, accuracy, and comparison with other accelerators.

---

## 2. Key constraints that shape the design (inputs to the architecture research)

| Fact | Consequence |
|---|---|
| XC7Z020: 220 DSP48E1, 53.2 k LUT, 140 × 36 Kb BRAM (~630 KB) | Roughly 200–400 INT8 MACs are realistic (≤ 1 DSP per MAC, or 2 INT8 MACs packed per DSP). Compare: TPU v1 has 65,536. |
| MobileNet V1-224: ~569 M MACs, ~4.2 M parameters | INT8 weights (~4.2 MB) **do not fit in BRAM**. Weights must stream from DDR layer by layer or tile by tile, so DMA bandwidth is a first-order design concern. |
| Largest V1 activation: 112×112×64 ≈ 0.8 MB (INT8) | Activations also need tiling or DDR staging. They do not all fit on-chip at once. |
| ~95% of V1's MACs are 1×1 pointwise convs (a plain GEMM); the rest is one 3×3 conv, 13 depthwise 3×3, avg-pool, FC | A systolic array that only does GEMM covers almost all the work. Depthwise layers map poorly, so run them on the ARM core first and treat a depthwise path as optional. |
| V1 is a straight chain with ReLU6 (a clamp in int8) and no residual adds | Post-processing = per-channel requant + output offset + clamp. V2 would also need an int8 residual Add, which is why it is the stretch goal. |
| We use **Coral's own INT8 model file** and the **TFLite int8 reference kernels** (Apache 2.0) | The hardware must reproduce TFLite's arithmetic exactly: int8×int8→int32, per-channel `MultiplyByQuantizedMultiplier`, offsets, clamp. Accuracy then matches Coral's 69.5% top-1 by construction. |
| The MobileNet-V2-inference-HLS repo is fixed-point, not INT8, with no license | Keep it as an optional structural reference only, in `third_party/` (git-ignored). |

---

## 3. Repository layout

```
CPRE487/
├── PROJECT_PLAN.md          ← this file
├── README.md                how to run it on a lab ZedBoard
├── run_on_fpga.sh           create the Vitis workspace, build, program the board, run (one command)
├── docs/
│   ├── proposal/            project proposal PDF
│   ├── architecture/        tpu_architecture.md (the main spec) + design notes and diagrams
│   ├── research/            model selection
│   └── references.md        Coral numbers, published CPU numbers, board specs
├── hw/
│   ├── rtl/{mac,array,control,postproc,top}/   the TPU (tpu_core.vhd is the top)
│   ├── tb/{unit,integration,common,gen,vectors}/
│   ├── scripts/             sim_ghdl.ps1 (GHDL testbench runner)
│   └── vivado/              tpu_accelerator.xsa (finished hardware with bitstream)
├── sw/
│   ├── driver/              tpu.h/tpu.c: register map, CDMA, start/poll
│   ├── app/                 TPU tests, MobileNet V1 runner, software model of a job
│   ├── vitis/               xsct scripts: create the workspace, program the board
│   └── Makefile             PC build (no board)
├── model/
│   ├── mobilenet_v1/{weights,golden,hw}/   exported weights, TFLite golden outputs, TPU plan
│   ├── test_images/
│   └── scripts/             export_tflite.py, export_hw.py, inspection tools
└── animations/              Manim scenes and the rendered videos
```

### What was reused from lab 7
The project started from the lab 7 template: its Zynq PS + AXI CDMA + BRAM block design, its
`MLP.h` CDMA helpers (the basis of `sw/driver/tpu.c`), its AXI-Lite register pattern and its
`bram_rtl` interface attributes. The lab 7 files themselves were removed in the layout cleanup once
the TPU replaced them; they are in the git history.

---|---|---|
| `axis_utils`, `bram_connect/mux/read_delay/slice_fetcher/switch` | `hw/rtl/common/` | Complete, reusable as-is |
| `conv_config.vhd` (AXI-Lite register file) | `hw/rtl/control/` | Complete. Extend its register map for the TPU. |
| `mac_stream_provider.vhd` | `hw/rtl/control/` | Complete. Reference for operand streaming. |
| `conv_accelerator(_wrapper).vhd` | `hw/rtl/top/` | Complete. Starting skeleton for the new top level. |
| `conv_mac`, `index_gen`, `output_storage`, `dequantization` | `mac/`, `control/`, `buffers/`, `postproc/` | **Template stubs.** Swap in our completed lab 7 code. |
| `conv_accelerator_tb.vhd`, `gen_conv_accelerator_tb.py` | `hw/tb/integration/`, `hw/tb/gen/` | Testbench pattern for Python-generated vectors |
| `lab6_template.tcl` | `hw/vivado/lab7_base_bd.tcl` | Zynq PS + AXI CDMA + BRAM block design |
| `MLP.h` | `sw/driver/lab7_mlp_driver.h` | CDMA helpers, register-access pattern, memory test |
| `diagram.md/.svg` | `docs/architecture/lab7_accelerator_diagram.*` | Baseline architecture picture |

---

## 4. Phased plan

The proposal schedule is 5 weeks. Phases overlap. Two people can split the work along the
**HW track** (VHDL, Vivado) and the **SW/model track** (Python, C++), which meet at the register
map and the golden test vectors.

### Phase 0 — Setup (Week 1, first days)
- [ ] Copy our **completed** lab 7 VHDL (MAC, index_gen, output_storage, dequantization) and lab C++ framework into this repo.
- [x] Download `tf2_mobilenet_v1_1.0_224_ptq.tflite` (+ `_edgetpu`, V2 equivalents, `imagenet_labels.txt`) from google-coral/test_data into `model/mobilenet_v1/` (see `model/README.md`). 
- [ ] Vendor the TFLite `reference/integer_ops` headers + `common.h` into `sw/reference/tflite/` with the Apache 2.0 license.
- [x] Confirm the Vivado/Vitis version on the lab machines: **Vivado 2020.1 / Vitis 2020.1**, the same version that generated `lab7_base_bd.tcl`.
- [x] Regenerate the lab 7 block design to check that the toolchain works (superseded: the TPU block design was built in 2020.1).
- [ ] Make the first commit on a feature branch and agree on branch and code-review conventions.
- **Done when:** the lab 7 accelerator rebuilds from this repo and runs on the board.

### Phase 1 — Research and architecture decision (Week 1) **[ARCH]**
- [ ] Research notes in `docs/research/`: TPU v1 (weight-stationary systolic array, unified buffer, accumulators), output- vs weight-stationary trade-offs, how to map depthwise convs, DSP48 INT8 packing.
- [ ] Profile MobileNet V1 (and V2) per layer (MACs, weight bytes, activation bytes, arithmetic intensity) with a script in `model/scripts/`. This shows which layers dominate and what bandwidth is needed.
- [ ] Back-of-envelope sweep: array size (e.g. 8×8, 16×16, 32×8) vs DSP/BRAM budget vs DDR bandwidth (HP port ≈ 1.2 GB/s per port at 150 MHz × 64-bit).
- [ ] Decide: array shape and size, dataflow, on-chip buffer sizes and tiling, which layer types run in HW vs SW, target clock.
- [ ] Write `docs/architecture/tpu_architecture.md`: block diagram, register map, memory map, tiling scheme. **Drafted** (layer split, PB8/FB8 layouts, W-/A-resident tiling, blocks, register + memory map, per-layer estimate, §11 decisions) — awaiting partner sign-off.
- **Done when:** both partners sign off on the architecture doc and the register map is frozen as v1.

### Phase 2 — Model, quantization and software reference (Weeks 1–2, SW track)
- [ ] **Class CNN:** reuse the lab model and INT8 export, and record the baseline accuracy.
- [x] **MobileNet V1 INT8:** uses Coral's `tf2_mobilenet_v1_1.0_224_ptq.tflite` (downloaded to `model/mobilenet_v1/`). Verified with `model/scripts/inspect_tflite.py`: int8 per-channel weights (zp 0), int32 bias, int8 activations; **uint8 model input/output** with `QUANTIZE` ops at the edges; the classifier is a 1×1 `CONV_2D`; 568.7 M MACs, 95.0% in 1×1 convs. Details: `docs/research/model_selection.md`.
- [x] `model/scripts/export_tflite.py`: exports per-layer int8 weights (TFLite OHWI / 1HWC layout), int32 bias, int32 **folded bias** (bias − in_zp·Σw, for the HW), per-channel int32 (multiplier, shift), zero points, padding, activation clamp range, and ADD/MEAN params → `model/<model>/weights/<model>.{bin,h,json}`. The board never parses `.tflite`.
- [x] Golden dumps: every layer's output for `grace_hopper.bmp` and seeded random inputs, from TFLite's **reference** kernels (`BUILTIN_REF`) → `model/<model>/golden/<sample>/`. The script also re-computes every conv/depthwise/add layer in NumPy from the exported params only: **bit-exact on all 28 V1 and 63 V2 layers.** Top-1 on Grace Hopper = 653 "military uniform" for both models.
- [ ] `sw/reference/`: C++ MobileNet V1 built on the vendored TFLite `ConvPerChannel` / `DepthwiseConvPerChannel` / pooling / FC kernels. Output must **match the TFLite interpreter bit for bit**. Test it on PC first.
- [ ] Accuracy: top-1/top-5 on an ImageNet validation subset (e.g. 500–1000 images). It should reproduce Coral's 69.5% / 89.8%.
- [ ] Stretch: repeat for `tf2_mobilenet_v2_1.0_224_ptq.tflite` (adds the int8 `add.h` kernel).
- **Done when:** the C++ reference matches the golden dumps exactly and accuracy is recorded.

### Phase 3 — Hardware building blocks (Week 2, HW track)
- [x] `hw/rtl/mac/piped_mac.vhd`: pipelined INT8 MAC from the lab 3 template (signed 8×8 → int32 accumulate, II = 1, 3-clock latency, AXI-Stream back-pressure). Chosen over `staged_mac`; see `docs/architecture/mac_selection.md`. Self-checking testbench `hw/tb/unit/piped_mac_tb.vhd` **passes in GHDL** (408 results, incl. random back-pressure); run `hw/scripts/sim_ghdl.ps1`.
- [ ] Adapt `piped_mac` into the array PE once the dataflow is chosen **[ARCH]** (int32 bias load, operand forwarding to neighbours).
- [x] `hw/rtl/postproc/requant.vhd`: per-channel requantization, bit-exact with TFLite `MultiplyByQuantizedMultiplier` (saturating rounding doubling high-mul + rounding shift), + output offset, clamp (ReLU6 = clamp). One value/clock, 11-clock latency, right shifts only (all V1/V2 layers). `requant_tb` **passes in GHDL** on 7,980 vectors from `hw/tb/gen/gen_requant_vectors.py`, incl. 5,480 real V1/V2 outputs checked against the TFLite golden dumps. See `docs/architecture/requant.md`. OOC implementation (Vivado 2020.1, 150 MHz): **4 DSP48E1, WNS positive**. 8 full-rate lanes = 32 DSPs → 160 of 220 with the array.
- [x] `hw/rtl/control/tpu_regs.vhd`: v1 register map (§7 of the architecture doc), AXI-Lite handshake from lab 7 `conv_config.vhd`, plus STATUS.ERROR.
- [x] Python vector generators in `hw/tb/gen/`: `gen_requant_vectors.py`, `gen_tpu_core_vectors.py` (whole jobs → expected PB8 output).
- **Done when:** each block passes its unit testbench against Python-generated expected values.

### Phase 4 — Array, buffering and control (Week 3) **[ARCH]**
- [x] `hw/rtl/array/`: generic-sized (default 8×8) output-stationary systolic array of `piped_mac` PEs (input skew, PE grid, column collectors, output deskew); passes `systolic_array_tb` in GHDL (202 tiles). See `docs/architecture/systolic_array.md`.
- [x] Buffers: A/W/O/P_BUF are `blk_mem_gen` IP in the block design (Phase 5), not RTL. `tpu_core` drives their port B; `hw/tb/common/tb_bram.vhd` models them in simulation.
- [x] `hw/rtl/control/`: `tile_sequencer.vhd` (g/f/k loops, A/W addresses, BRAM latency matching) and `param_loader.vhd` (3-bank P_BUF prefetch for the 8 requant lanes); `hw/rtl/postproc/out_transpose.vhd` (rows → PB8 words into O_BUF).
- [x] `hw/rtl/top/tpu_core.vhd`: regs + sequencer + array + param loader + 8 requant + transpose, with `bram_rtl` ports for the four buffers (module-reference ready). Start/done/busy, CYCLES/TILES, soft reset. OOC implementation (Vivado 2020.1, 150 MHz): **WNS positive, 160 DSP48E1**.
- [ ] Integration testbench: one full MobileNet V1 pointwise layer, then one tiled layer, compared with golden data. **Partly done:** `hw/tb/integration/tpu_core_tb.vhd` passes 7 random jobs + a soft-reset rerun (1,352 O_BUF words) at BRAM latency 1 and 2; `export_tflite.py --hw` (`model/scripts/export_hw.py`) now writes the full MobileNet V1 TPU plan, bit-exact against the golden data in its NumPy model; the board run needs the layer scheduler.
- [x] Run out-of-context synthesis early to check timing and resource use at the target array size. 8×8 OOC implementation, Vivado 2020.1, xc7z020-1 @ 150 MHz: **WNS = +1.064 ns** (≈ 178 MHz max), **128 DSP48E1** (2 per PE: multiply + accumulator adder).
- **Done when:** whole-layer simulation matches the golden activations and OOC synthesis meets timing.

### Phase 5 — ZedBoard integration (Week 4)
- [x] Block design: PS7 + Clocking Wizard (150 MHz) + 64-bit CDMA on HP0 + SmartConnect + 4 BRAM controllers/buffers + `tpu_core` module reference. Bitstream: **WNS +0.096 ns**, no critical warnings, 160 DSPs, ~100 BRAM36. XSA exported. Block design TCL to save as `hw/vivado/tpu_bd.tcl`.
- [x] `sw/driver/`: register map header, DMA helpers (from `lab7_mlp_driver.h`), cache flush/invalidate, start and poll (`tpu.h`/`tpu.c`).
- [x] Board test through the lab Vitis harness (now `sw/app/tpu_tests.cpp`, run by `run_on_fpga.sh`): all 7 `tpu_core_tb` jobs bit-exact on the ZedBoard, overhead exactly 38 cycles as in simulation, 41–184× faster than the plain C++ model on the ARM. Per-job CPU cost about 4 µs and 2–3 µs per CDMA copy, so jobs must be large and loads overlapped (numbers in `tpu_architecture.md`).
- [x] Layer scheduler (`sw/app/model_tests.cpp`, walking the `export_hw.py` plan): **MobileNet V1 bit-exact on the ZedBoard on every layer, top-1 653, 138.1 ms end to end** (80.2 ms TPU, 26.5 ms CPU steps, 31.4 ms copies and cache maintenance): the TPU is busy for only 58% of the time. Depthwise runs on the TPU (v2 register map). Breakdown in `tpu_architecture.md`.
- [ ] Bring-up order: memory test → single layer vs golden → full class CNN → full MobileNet V1 (→ V2 stretch).
- [ ] Timing harness: ARM global timer, separating compute, DMA, and CPU-fallback time per layer.
- **Done when:** MobileNet V1 and the class CNN both produce bit-exact outputs on the board using the accelerator.

### Phase 6 — Benchmarking and comparison (Weeks 4–5)
Collect into `bench/results/raw/`, then use `bench/scripts/` to make the tables and plots.

| Configuration | Class CNN | MobileNet V1-224 | MobileNet V2-224 (stretch) |
|---|---|---|---|
| ZedBoard ARM Cortex-A9, software only (our reference) | ✓ (≈ earlier labs) | ✓ | ✓ |
| ZedBoard + lab 7 accelerator | ✓ (from lab 7 results) | — | — |
| **ZedBoard + our TPU** | ✓ | ✓ | ✓ |
| Coral Edge TPU (benchmarks page / models page) | — | 2.4 ms / 2.8 ms | 2.6 ms / 3.0 ms |
| Cortex-A53 @ 1.5 GHz, CPU only (published) | — | 164 ms | 122 ms |
| Xeon Gold 6154, CPU only (published) | — | 53 ms | 51 ms |
| Top-1 accuracy (Coral, TF2 PTQ) | — | 69.5% | 73.2% |
| TPU v1 (paper) | — | peak-TOPS / efficiency only |

Metrics: end-to-end latency, accelerated-layer latency, effective GOPS (2 × MACs / time),
array utilization (achieved ÷ peak MAC/cycle), LUT/FF/DSP/BRAM, power (Vivado `report_power`
estimate, plus a board measurement if possible), energy per inference, top-1/top-5 accuracy.
Normalize where it helps (GOPS per DSP, GOPS/W) and state the platform, precision and
measurement-method differences explicitly, as the proposal requires.

- [ ] Optional design-space sweep: 2–3 array sizes, to show how throughput and resources scale.
- **Done when:** every table cell has a value or a stated reason it is missing, and the plots are generated.

### Phase 7 — Documentation and presentation (Week 5)
- [ ] Final report in `report/` (architecture, implementation, evaluation, conclusions, lessons learned).
- [ ] Slides in `slides/`.
- [ ] Reproduction instructions in `README.md` (rebuild HW, build SW, regenerate weights, run benchmarks).

---

## 5. Week-by-week summary

| Week | HW track | SW / model track | Milestone |
|---|---|---|---|
| 1 | Phase 0 setup, TPU research | MobileNet V1 profiling, TFLite weight export | Architecture doc + register map v1 |
| 2 | MAC/PE, requant, config regs + unit TBs | C++ INT8 reference matches golden data; accuracy | Verified blocks + bit-exact SW reference |
| 3 | Array, buffers, sequencer, integration TB | Driver and layer scheduler (against the register map) | Full-layer simulation passes |
| 4 | Block design, bitstream, timing closure | Board bring-up, benchmark harness | MobileNet V1 runs on the board |
| 5 | Design-space sweep (optional), power | Data collection, plots | Report + slides |

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Depthwise layers are a poor fit for the array | Run them on the ARM core first. Report the HW/SW split and add a depthwise path only if time allows. |
| DDR bandwidth limits throughput for weight-heavy 1×1 layers | Use HP ports and burst DMA, double-buffer the weights, and report bandwidth-bound vs compute-bound layers. |
| The reference model does not match TFLite exactly (rounding) | Implement TFLite's exact fixed-point requantization and test each layer against golden dumps. |
| Timing closure at the target array size | Pipeline the PEs, register the edges, and fall back to a smaller array or lower clock. Keep the array generic-sized. |
| Full MobileNet V1 on HW slips | Minimum deliverable is the class CNN end to end plus the V1 pointwise layers on HW (~95% of the MACs; the proposal's "at least the computationally intensive layers"). |
| 224×224 simulation is too slow | Debug with Coral's smaller V1 variants (`mobilenet_v1_0.25_128_quant`, etc.), which use the same layer types. |
| Licensing | Coral models and TFLite kernels are Apache 2.0: keep the license file with the vendored headers. Do not copy code from the unlicensed HLS repo. |
