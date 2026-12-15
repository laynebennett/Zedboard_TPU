# TPU architecture (v1 draft, for partner sign-off)

**Status: DRAFT.** Phase 1 ends when both partners sign off on this document and the register map
in §7 is frozen as v1. The open decisions are listed in §11.

This document covers the full accelerator around the parts already built and checked:

| block | file | status |
|---|---|---|
| 8×8 output-stationary systolic array | `hw/rtl/array/systolic_array.vhd` | simulated; out-of-context build meets 150 MHz (WNS +1.064 ns), 128 DSPs |
| requantization lane | `hw/rtl/postproc/requant.vhd` | bit-exact against TFLite; out-of-context build meets 150 MHz, 4 DSPs |
| register file | `hw/rtl/control/tpu_regs.vhd` | simulated in `tpu_core_tb`; built inside `tpu_core` |
| tile sequencer | `hw/rtl/control/tile_sequencer.vhd` | simulated in `tpu_core_tb`; built inside `tpu_core` |
| parameter loader | `hw/rtl/control/param_loader.vhd` | simulated in `tpu_core_tb`; built inside `tpu_core` |
| output transposer | `hw/rtl/postproc/out_transpose.vhd` | simulated in `tpu_core_tb`; built inside `tpu_core` |
| core top level (all of the above + 8 requant lanes) | `hw/rtl/top/tpu_core.vhd` | `tpu_core_tb` passes at BRAM latency 1 and 2; out-of-context build meets 150 MHz (WNS positive), 160 DSPs |

**Block design built** (§6): bitstream generated in Vivado 2020.1 with WNS **+0.096 ns** at 150 MHz,
no critical warnings, 160 DSPs and about 100 BRAM36 as estimated in §10. Addresses as in §8.

**Works on the ZedBoard** (`sw/app/`, driver `sw/driver/tpu.c`, run by `run_on_fpga.sh`): all 7 `tpu_core_tb`
jobs give bit-exact outputs on the board, with every byte of O_BUF checked. The rejected start
(K = 4) and the soft reset mid-job also behave as in simulation. Measured on the board:

| job | G·K·F | cycles (ideal + overhead) | TPU | ARM model | speedup | A/W/P load | start → done seen by CPU |
|---|---|---|---|---|---|---|---|
| one tile | 1·8·1 | 46 (8 + 38) | 0.31 µs | 12.7 µs | 41× | 8 µs | 4.6 µs |
| toy layer | 3·8·2 | 86 (48 + 38) | 0.57 µs | 63.9 µs | 111× | 8 µs | 4.6 µs |
| im2col first layer | 4·27·4 | 470 (432 + 38) | 3.13 µs | 269.6 µs | 86× | 11 µs | 7.1 µs |
| new filter group every tile | 8·8·8 | 550 (512 + 38) | 3.67 µs | 673.7 µs | 184× | 11 µs | 7.8 µs |
| layer-3 shape | 6·32·8 | 1574 (1536 + 38) | 10.49 µs | 901.4 µs | 86× | 16 µs | 14.5 µs |
| one filter group | 16·8·1 | 166 (128 + 38) | 1.11 µs | 166.9 µs | 151× | 9 µs | 5.2 µs |
| large K | 2·300·3 | 1838 (1800 + 38) | 12.25 µs | 676.5 µs | 55× | 31 µs | 16.2 µs |

- The overhead is exactly 38 cycles on every job, as in simulation.
- The "ARM model" is the plain C++ model in `sw/app/tpu_ref.cpp` (-O3), not an
  optimized CPU baseline, so the speedups are upper bounds.
- **Fixed costs dominate at these sizes:**
  - Each job costs the CPU about 4 µs beyond the TPU's own time: 10 AXI-Lite register writes plus
    polling.
  - Each CDMA copy costs 2–3 µs to set up.
  - Reading back 128 KB of O_BUF takes 392 µs (about 335 MB/s), but that includes the cache
    flush/invalidate of 128 KB. The CDMA's own bandwidth (link limit 1.2 GB/s at 64 bits ×
    150 MHz) is still to be measured.
- For MobileNet that means large jobs (a layer, or a big slice of one, per start), and loading the
  next job's data while the current job runs.

With the v2 bitstream (depthwise, §13) the board test runs 13 jobs, including 6 depthwise jobs,
all bit-exact; the depthwise overhead is exactly 45 cycles, as in simulation.

**MobileNet V1 runs on the ZedBoard, bit-exact against TFLite on every layer.** The layer
scheduler (`sw/app/model_tests.cpp`) walks the `--hw` plan: 289 steps, 84 TPU jobs,
CDMA copies through the buffers and 3 CPU steps. All 28 TPU layers (including the 13 depthwise
layers) and the CPU steps match the golden output for the Grace Hopper image; top-1 is 653
(military uniform). Measured on the board:

**The TPU is busy for only 58% of the end-to-end time.** The other 42% is the CPU steps and
moving data (copies and cache maintenance), not the array.

| | time | share |
|---|---|---|
| **whole network, end to end** | **138.1 ms** | 100% |
| TPU busy (12.03 M clocks at 150 MHz) | 80.2 ms | 58% |
| of which 1×1 layers / depthwise / first layer / classifier | 62.7 / 15.5 / 1.1 / 0.9 ms | |
| CPU input quantize (layer 0) | 9.0 ms | 7% |
| CPU im2col and its copies (layer 1, without its TPU time) | 15.9 ms | 12% |
| CPU average pool (layer 28) | 1.6 ms | 1% |
| everything else: CDMA copies, cache maintenance, job starts | 31.4 ms | 23% |

- **Throughput:** 569 M MACs per inference = 1.14 GOP. That is 8.2 GOPS end to end and 14.2 GOPS
  while the TPU runs, against a peak of 19.2 GOPS (64 MACs × 150 MHz). The array does useful work
  on 74% of its busy clocks; the rest is depthwise's 1/8 use of the columns (§13.2) and the
  per-job overhead.
- **Depthwise:** 15.5 ms of TPU time, exactly the §13.8 estimate; 29.1 ms wall time with copies.
- **Per layer:** a 14×14×512 1×1 layer takes 7.0 ms (6.1 ms on the TPU); the 112×112 layers spend
  about half their time copying activations.
- **For comparison:** the published CPU-only time on a 1.5 GHz Cortex-A53 is 164 ms; the Coral
  Edge TPU takes 2.4 ms.
- **Where the next speedups are:**
  - the CPU steps (26.5 ms), which are plain loops: the input quantize is a 256-entry table lookup,
    and the im2col could write words instead of bytes;
  - the copies and cache maintenance (31.4 ms), which ping-pong buffer halves would overlap with
    TPU time (§4, §13.7).

## 1. Goals and fixed choices

| item | choice | where it was decided |
|---|---|---|
| model | Coral `tf2_mobilenet_v1_1.0_224_ptq.tflite`, int8, bit-exact with TFLite | `docs/research/model_selection.md` |
| array | 8×8, output-stationary, 1 MAC per PE per clock | `docs/architecture/dataflow_comparison.md` |
| clock | one 150 MHz fabric clock for the whole accelerator | `systolic_array.md` |
| DSPs | 2 per PE (128) + 4 per requant lane | synthesis, Vivado 2020.1 |
| tools | Vivado / Vitis 2020.1, ZedBoard (xc7z020clg484-1) | lab machines |

## 2. Which layers run where

| layer type | MACs (share) | runs on | how |
|---|---|---|---|
| 1×1 conv (13 layers) | 539.5 M (94.9%) | **array** | direct: K = C_in |
| first 3×3 conv, stride 2 | 10.8 M (1.9%) | **array** | CPU builds im2col rows (K = 27), then the array runs it like a 1×1 conv |
| classifier (1×1 conv, 1024 → 1001, 1 pixel) | 1.0 M (0.2%) | **array** | a 1×1 conv on one pixel; 7 of 8 rows idle, but memory-bound anyway |
| depthwise 3×3 (13 layers) | 17.4 M (3.1%) | **CPU** (v1); **array** proposed (§13) | v1: TFLite reference kernel on the blocked layout (§3). Proposed: K = 72 tiles with block-diagonal weights and a `window_fetch` block, ~15.5 ms (§13) |
| QUANTIZE in (uint8 → int8) | — | CPU | `x − 128`, folded into the im2col pass |
| MEAN (global average pool) | — | CPU | 7×7×1024 → 1024 |
| reshape, softmax, QUANTIZE out | — | CPU | reference kernels on 1001 values |

Depthwise can't keep an output-stationary array busy. Each output depends on one channel only, so
a PE row can't share one activation across 8 filters. On the array it would run at 1/8 use with a
9× im2col blow-up, so v1 leaves it on the CPU. **It is the main risk to end-to-end latency** (§9).
§13 proposes running it on the array anyway, still at 1/8 use, but without the im2col copy:
the hardware reads the 3×3 window straight from A_BUF.

## 3. Data layouts

The array consumes, per clock, one 64-bit word of activations and one 64-bit word of weights,
and produces 8 int8 values per clock after requant. The layouts below make every one of those
words a plain sequential BRAM read or write, with no reordering in hardware on the input side.

**Activations: pixel-blocked, "PB8".** An H×W×C int8 tensor is stored as
`[ceil(H·W/8)][C][8]`. Pixel `p` (flattened row-major, `p = y·W + x`), channel `c` is at byte
`((p div 8)·C + c)·8 + (p mod 8)`.

- One 64-bit word = 8 consecutive pixels of one channel = one beat of `in_a` (byte *i* → array row *i*).
- Pixel counts that aren't a multiple of 8 (49 → 56, 1 → 8) get pad pixels. Their values don't
  matter and their outputs are ignored.
- The array's outputs come back out in PB8, so a layer's output is directly the next layer's input.
- The CPU kernels (depthwise, mean, im2col) read and write PB8 with plain index math.

**Weights: filter-blocked, "FB8".** An N×K weight matrix (K = kh·kw·C_in in TFLite OHWI order)
is stored as `[ceil(N/8)][K][8]`. Filter `n`, tap `k` is at byte `((n div 8)·K + k)·8 + (n mod 8)`.

- One 64-bit word = tap *k* of 8 consecutive filters = one beat of `in_b` (byte *j* → array column *j*).
- Pad filters (1001 → 1008) are zero.
- Built offline. `export_tflite.py` gets an `--hw` option that writes FB8 weights and the
  per-channel parameter table (§5) into the blob, so the board does no repacking.

**First-layer im2col.** For each output pixel, the CPU writes the 27 values `(dy·3 + dx)·3 + c`
in PB8 order, so K = 27. Padded taps use the input zero point (−1). The folded bias already
assumes padded taps equal the zero point, which is what makes this bit-exact (the same rule
`gen_requant_vectors.py` checks).

## 4. Tiling: jobs, and one resident operand per layer

The array computes one **tile**, 8 pixels × 8 output channels, in K back-to-back beats. A **job**
is what the CPU starts with one register write. It is a G × F grid of tiles (G pixel groups ×
F filter groups) over operands already in the on-chip buffers:

```
for g in 0 .. G-1:            -- pixel group
  for f in 0 .. F-1:          -- filter group
    for k in 0 .. K-1:        -- one beat per clock, in_last on k = K-1
      in_a <= A_BUF[A_BASE + g*K + k]
      in_b <= W_BUF[W_BASE + f*K + k]
    -- 8 result rows → 8 requant lanes → transpose → 8 words:
    O_BUF[O_BASE + g*O_STRIDE + f*8 + c], c = 0..7
```

Tiles run back to back. In output-stationary mode each PE starts the next tile on the clock after
`tlast`, so the array only fills once per job. The weights of one filter group are re-read for
every pixel group, but from BRAM, not DDR.

**Each byte crosses DDR once.** Per layer, one operand stays resident on chip and the other
streams through in chunks:

| mode | used when | resident (whole buffer) | streamed (ping-pong halves) | one job = |
|---|---|---|---|---|
| **W-resident** | layer weights ≤ 128 KB (layers 1–13) | all weights in W_BUF | input pixel chunks in A_BUF, output chunks in O_BUF | a pixel chunk × all filters |
| **A-resident** | layer weights > 128 KB (layers 15–29) | whole input in A_BUF, whole output in O_BUF | weight filter-chunks in W_BUF | all pixels × a filter chunk |

Every MobileNet V1 layer fits one of the two. In A-resident layers the input is at most 100 KB
and the output at most 100 KB.

## 5. Hardware blocks

```
             AXI-Lite (GP0)                          AXI (CDMA ↔ DDR via HP0, 64-bit)
                   │                                    │         │         │        │
            ┌──────▼──────┐                         ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌──▼──┐
            │  tpu_regs   │                         │ A_BUF │ │ W_BUF │ │ O_BUF │ │P_BUF│
            └──────┬──────┘                         └───┬───┘ └───┬───┘ └───▲───┘ └──┬──┘
                   │ job params, start/done             │ 64b     │ 64b     │ 64b    │ 128b
            ┌──────▼─────────────────────────────────────▼─────────▼──┐      │        │
            │ tile_sequencer (g, f, k loops, BRAM addresses, in_last) │      │        │
            └──────┬───────────────────────────┬──────────────────────┘      │        │
                   │ tile tags (g, f)          │ in_a, in_b, valid, last     │        │
                   │                    ┌──────▼──────┐                      │        │
                   │                    │ 8×8 systolic│                      │        │
                   │                    │    array    │                      │        │
                   │                    └──────┬──────┘                      │        │
                   │                           │ 8 × int32 per row           │        │
            ┌──────▼──────┐  8 × params ┌──────▼──────┐  8 × int8   ┌───────┴─────┐  │
            │ param_loader│────────────►│ 8 × requant │────────────►│ out_transpose│  │
            └──────▲──────┘             └─────────────┘             └─────────────┘  │
                   └───────────────────────────────────────────────────────────────┘
```

| block | job | notes |
|---|---|---|
| **A_BUF, W_BUF, O_BUF** | 128 KB each, 64-bit wide, true dual port | port A: AXI BRAM controller (CPU/CDMA); port B: accelerator. `blk_mem_gen` in the block design, as in lab 7. 32 BRAM36 each. |
| **P_BUF** | 16 KB, one 128-bit entry per output channel: `bias[31:0]`, `mult[63:32]`, `rshift[68:64]` | holds a whole layer (≤ 1024 channels). Loaded once per layer. 4 BRAM36. |
| **tpu_regs** | AXI-Lite registers (§7) | grows from lab 7 `conv_config.vhd` |
| **tile_sequencer** | runs the loops in §4: reads A/W, drives the array, pushes a tag (g, f) per tile | BRAM read latency is matched by delaying `valid`/`last` |
| **param_loader** | per tile, reads the 8 P_BUF entries of filter group f into double-buffered registers for the 8 requant lanes | 8 reads per tile; K ≥ 8 (min real K = 27) leaves time |
| **8 × requant** | done. Per-layer `zp/min/max` come from tpu_regs | 32 DSPs total |
| **out_transpose** | 8×8 byte transpose: 8 rows (pixels) in → 8 words (channels) out, PB8 order; writes O_BUF at `O_BASE + g·O_STRIDE + f·8 + c` | double-buffered; a tile's rows arrive on 8 consecutive clocks |
| **systolic_array** | done | |

The array has no back-pressure and BRAM writes never stall, so the whole pipeline is
fixed-latency and the sequencer never waits inside a job.

**As built** (`hw/rtl/top/tpu_core.vhd`):

- Tiles finish in the order they start, so instead of a tag FIFO the param loader and the
  transposer each keep their own (g, f) counters, reset by the job's start.
- The param loader holds **3 banks** of 8 entries and reads them back to back (8 clocks each).
  At K = 8 a new bank is needed every 8 clocks, so the loader runs at exactly the rate needed.
  A row that arrives before its bank is full sets STATUS.ERROR (it never happens in simulation).
- The transposer is double-buffered: it writes a tile's 8 words on the 8 clocks after its last row.
- The buffers are not in the core. It drives each buffer's port B with a lab 7-style `bram_rtl`
  interface (`BRAM_A/W/O/P`). With the default `byte_addr = true` the addresses are byte addresses,
  as `blk_mem_gen` uses in BRAM-controller mode (needed for an AXI BRAM controller on port A).
  `bram_lat` (default 1) must match the port B read latency.
- P_BUF is 128 bits wide, so its AXI BRAM controller is 128 bits wide (the interconnect converts
  from the 64-bit CDMA side).
- A job takes about G·F·K + 38 clocks at `bram_lat` = 1. For example, 48 tiles at K = 32 took 1,574 clocks
  for 1,536 clocks of beats.

## 6. System (block design)

**As built:** Zynq PS (ZedBoard preset, GP0 + 64-bit HP0), Clocking Wizard 100 → 150 MHz from
FCLK0, one Processor System Reset, AXI CDMA (simple mode, 64-bit), one AXI SmartConnect
(2 masters: GP0 and CDMA; 7 slaves: `tpu_core`, CDMA registers, 4 BRAM controllers, HP0), four
AXI BRAM controllers (64-bit A/W/O, 128-bit P) and four `blk_mem_gen` buffers in BRAM Controller
mode, true dual port, with `tpu_core` on port B. Everything runs on the 150 MHz clock.
Timing margin is small (+0.096 ns). If later changes break it, the first fixes are register
slices in the SmartConnect, or dropping to FCLK1 at about 142.9 MHz.

Starting point: the lab 7 block design (`lab7_base_bd.tcl`, removed in the layout cleanup; in the git history), with these changes:

| item | lab 7 | v1 |
|---|---|---|
| fabric clock | FCLK0 50 MHz | 150 MHz from a Clocking Wizard (exact). FCLK1 can only give ≈ 142.9 MHz, which would also meet timing. |
| DMA | AXI CDMA, simple mode, 32-bit | AXI CDMA, simple mode, **64-bit** |
| HP0 | 32-bit | **64-bit** (≈ 1.2 GB/s peak at 150 MHz) |
| BRAM controllers | 32-bit | 64-bit for A/W/O/P buffers |
| interrupt | none | optional: `done` → `IRQ_F2P` (v1 polls) |

Software orchestration follows the lab 7 pattern. The CPU issues CDMA copies between DDR and the
buffers, programs a job, polls `done`, and overlaps the next copy with the current job using the
ping-pong halves.

## 7. Register map (AXI-Lite, 32-bit registers), v2

| offset | name | access | bits |
|---|---|---|---|
| 0x00 | CTRL | W | [0] START (self-clearing, also clears DONE), [1] SOFT_RESET (clears the datapath, keeps the registers) |
| 0x04 | STATUS | R / W1C | [0] BUSY, [1] DONE (sticky, write 1 to clear), [2] ERROR (sticky, write 1 to clear: START while busy or with G = 0, F = 0 or K < 8, or a parameter underrun) |
| 0x08 | VERSION | R | 0x0002_0000 (v2.0: v1 plus depthwise, §13) |
| 0x0C | CONFIG | R | [7:0] rows = 8, [15:8] cols = 8 |
| 0x10 | NUM_G | RW | pixel groups in the job (G ≥ 1) |
| 0x14 | NUM_K | RW | beats per tile (8 ≤ K ≤ 4095); ignored in depthwise mode (K = 72) |
| 0x18 | NUM_F | RW | filter groups in the job (F ≥ 1) |
| 0x1C | A_BASE | RW | A_BUF word address (64-bit words) |
| 0x20 | W_BASE | RW | W_BUF word address |
| 0x24 | O_BASE | RW | O_BUF word address |
| 0x28 | O_STRIDE | RW | output words per pixel group (= layer C_out padded to 8) |
| 0x2C | P_BASE | RW | first P_BUF entry (filter-group index × 8) |
| 0x30 | QPARAM | RW | [7:0] out_zp, [15:8] act_min, [23:16] act_max (all signed) |
| 0x34 | CYCLES | R | clocks from START to DONE of the last job |
| 0x38 | TILES | R | tiles completed in the last job |
| 0x3C | MODE | RW | [0] 0 = 1×1 / im2col (v1 behaviour), 1 = depthwise 3×3 |
| 0x40 | IN_W | RW | depthwise: input width in pixels |
| 0x44 | IN_H | RW | depthwise: input height in pixels |
| 0x48 | STRIDE | RW | depthwise: 1 (padding 1 on every side) or 2 (padding bottom/right only) |
| 0x4C | IN_ZP | RW | depthwise: [7:0] value of a pixel outside the image (signed) |
| 0x50 | Y0 | RW | depthwise: image row held at A_BASE (first row of the band) |
| 0x54 | OUT_Y0 | RW | depthwise: first output row of the job |

The AXI-Lite address is 7 bits (32 slots). A v1 driver that never writes MODE keeps working.

## 8. Memory map (GP0 view; CDMA uses the same addresses)

| base | size | what |
|---|---|---|
| 0x4000_0000 | 4 KB | tpu_regs |
| 0x4040_0000 | 64 KB | AXI CDMA registers |
| 0x4200_0000 | 128 KB | A_BUF |
| 0x4202_0000 | 128 KB | W_BUF |
| 0x4204_0000 | 128 KB | O_BUF |
| 0x4206_0000 | 16 KB | P_BUF |
| 0x0000_0000 | 512 MB | DDR (CDMA through HP0) |

## 9. Per-layer plan and performance estimate (MobileNet V1, 150 MHz)

Array time = (pixel groups) × (filter groups) × K clocks. Traffic = input + weights + output + params,
each crossing DDR once. "Needs" = traffic ÷ array time, the DMA rate that keeps the array busy.

| layer | mode | pixels | K | N | array (ms) | DDR traffic (KB) | needs (MB/s) | jobs |
|---|---|---|---|---|---|---|---|---|
| 1 (3×3, im2col) | W-res | 12,544 | 27 | 32 | 1.13 | 724 | 657 | 7 |
| 3 | W-res | 12,544 | 32 | 64 | 2.68 | 1,179 | 451 | 13 |
| 5 | W-res | 3,136 | 64 | 128 | 2.68 | 598 | 229 | 7 |
| 7 | W-res | 3,136 | 128 | 128 | 5.35 | 802 | 153 | 7 |
| 9 | W-res | 784 | 128 | 256 | 2.68 | 329 | 126 | 4 |
| 11 | W-res | 784 | 256 | 256 | 5.35 | 459 | 88 | 4 |
| 13 | W-res | 196 | 256 | 512 | 2.73 | 284 | 106 | 2 |
| 15, 17, 19, 21, 23 | A-res | 196 | 512 | 512 | 5.46 each | 462 each | 87 | 4 each |
| 25 | A-res | 49 | 512 | 1024 | 3.06 | 608 | 204 | 8 |
| 27 | A-res | 49 | 1024 | 1024 | 6.12 | 1,148 | 192 | 16 |
| 29 (classifier) | A-res | 1 | 1024 | 1001 | 0.86 | 1,036 | 1,233 | 16 |
| **total** | | | | | **59.9** | **9,700** | avg 162 | **104** |

Reading the table:

- **Array:** 59.9 ms for the 551 M MACs on the array, about 96% PE utilization. The losses come from
  pixel counts like 49 that aren't a multiple of 8.
- **DMA:** only layers 1, 3 and the classifier need more than about 450 MB/s. If CDMA sustains
  about 600 MB/s, everything except the classifier is compute-bound. The classifier is bound by
  its 1 MB of weights, about 1.7 ms instead of 0.86.
- **CPU overhead:** 104 jobs per inference. At around 10 µs of driver work each, that's about 1 ms.
- **CPU layers:** depthwise (17.4 M MACs), im2col, mean and softmax. Not estimated here. The
  reference depthwise kernel on one 667 MHz Cortex-A9 core may well take longer than the whole
  array, so **measuring it is the first board experiment** (Phase 5).

Expected accelerator-side latency is about 61–63 ms plus CPU layers, against Coral's 2.4 ms
(Edge TPU) and 164 ms (Cortex-A53, CPU only).

## 10. Resource budget (xc7z020)

| resource | used | of | notes |
|---|---|---|---|
| DSP48E1 | 160 | 220 (73%) | array 128 + requant 32; confirmed by the `tpu_core` out-of-context build |
| BRAM36 | ≈ 100 | 140 (71%) | A/W/O 32 each, P 4; CDMA and interconnect FIFOs extra |
| LUT / FF | not yet measured | 53,200 / 106,400 | array + requant are small next to the block design |

## 11. Decisions to sign off

1. **Depthwise on the CPU for v1.** Options if it turns out too slow: a NEON-optimized kernel,
   running it on the second A9 core, or a small dedicated depthwise unit (stretch).
   **Now proposed instead:** depthwise on the array (§13). The project's focus is the
   accelerator, not an optimized CPU kernel. To decide: §13 as v2, including row-aligned PB8
   (§13.4) and the register map growing to `addr_w = 7`.
2. **PB8 / FB8 layouts** (§3), and adding FB8 + parameter-table output to `export_tflite.py`.
3. **Buffer sizes:** 3 × 128 KB + 16 KB (about 100 BRAM36). Smaller buffers break the
   "every layer fits W-resident or A-resident" rule. Larger ones don't fit next to the block
   design's FIFOs.
4. **CDMA in simple mode** with CPU-driven copies (lab 7 pattern), rather than scatter-gather DMA
   or a custom AXI master. The simplest option, at the cost of about 1 ms of CPU overhead.
5. **Clock source:** Clocking Wizard at exactly 150 MHz, or FCLK1 at about 142.9 MHz. The built
   block design uses the Clocking Wizard and meets timing (WNS +0.096 ns).
6. **Register map** (§7) frozen as v1.
7. **Polling for done** in v1; interrupt later if it helps.

## 12. Build order after sign-off

1. `export_tflite.py --hw`: **done** (`model/scripts/export_hw.py`). FB8, im2col and
   block-diagonal weights, the P_BUF table, 84 jobs and a 289-step plan (CDMA copies, job runs,
   3 CPU steps). A NumPy model of the board running the plan is bit-exact against TFLite on every
   layer for all three golden samples. 12.0 M array clocks per inference, about 80 ms at 150 MHz.
2. `out_transpose`, `param_loader`, `tile_sequencer`, `tpu_regs`. **Done**, tested together
   through `tpu_core_tb` rather than one unit testbench each.
3. `tpu_core`: **done** with random jobs (`hw/tb/gen/gen_tpu_core_vectors.py`: 7 1×1 jobs including
   K = 8 with a new filter group on every tile, K = 27 with offset bases and output gaps, K = 300,
   plus a soft reset mid-job). Still to do: run one whole 1×1 layer (layer 3) from PB8 golden input
   to PB8 golden output, then an A-resident layer (layer 15), once step 1 exists. The out-of-context
   build of `tpu_core` is **done**: WNS positive at 150 MHz, 160 DSPs (LUT/FF not recorded yet).
4. Block design changes (§6), bitstream, driver (`sw/driver/`), memory/CDMA bandwidth test on the board.
5. Layer scheduler: **done; MobileNet V1 is bit-exact on the board in 138.1 ms.**
   `sw/app/model_tests.cpp` walks the `--hw` plan (CDMA copies, TPU jobs, CPU
   quantize / im2col / mean; depthwise runs on the TPU, §13) and checks every layer against the
   golden data, which is built into the board program (`sw/app/model_data.cpp`). Results at the top of
   this document.

## 13. Depthwise on the TPU (proposed v2, for review)

**Status: BUILT and working on the board** (13-job board test and the full MobileNet V1 run,
both bit-exact; the 13 depthwise layers take 15.5 ms of TPU time, as estimated). Originally: `window_fetch.vhd`, the
sequencer's depthwise mode and the v2 registers pass `tpu_core_tb` at BRAM latency 1 and 2, with 6
depthwise jobs (stride 1 and 2, row padding, output gaps, two band jobs with Y0 ≠ 0, a non-default
IN_ZP) mixed among the 7 1×1 jobs, and six deliberate bugs are all caught. Depthwise overhead is
45 clocks per job (38 as for 1×1, plus 3 setup clocks and 4 for `window_fetch`). Still to do: an
out-of-context build, the block design rebuild, and the board run. It replaces "depthwise on the
CPU" (§2, decision 1 in §11). The project's focus is the accelerator, not an optimized CPU kernel,
so this section runs the 13 depthwise layers on the existing array with as few changes as
possible.

**Unchanged:** the systolic array, the 8 requant lanes, `param_loader`, `out_transpose`, the
O_BUF layout and the W-side addressing. **Changed:**
- the A side, through a new `window_fetch` block
- a depthwise address loop in `tile_sequencer`
- new registers
- how depthwise layers are scheduled
- the offline weight layout

### 13.1 The depthwise layers in the model

All 13 come in two kinds, read from `model/mobilenet_v1/weights/mobilenet_v1.json`:

| kind | layers | padding | sizes (in → out) |
|---|---|---|---|
| stride 1 | 2, 6, 10, 14–22, 26 | 1 pixel on every side | 112²×32, 56²×128, 28²×256, 14²×512 (×5), 7²×1024 |
| stride 2 | 4, 8, 12, 24 | bottom and right only (`pad_top = pad_left = 0`) | 112²×64 → 56², 56²×128 → 28², 28²×256 → 14², 14²×512 → 7² |

Every depthwise layer fits the existing requant hardware:
- input zero point −128
- per-channel right shifts of 1–10
- multipliers ≥ 2³⁰

### 13.2 The idea: the same tile, with K = 72

Diagram: [`systolic_array_depthwise.drawio`](systolic_array_depthwise.drawio) (the array with the
depthwise A and W paths, and the block-diagonal beat schedule).

A depthwise tile is the same tile as a 1×1 conv: **8 pixels (rows) × 8 channels (columns)**. Only
the beats change:

```
1x1 conv:   K = C_in beats, one input channel per beat, all 8 columns use it
depthwise:  K = 72 beats = 8 channels x 9 taps

  beats  0..8    channel 0's 9 taps   -> only column 0 has nonzero weights
  beats  9..17   channel 1's 9 taps   -> only column 1
  ...
  beats 63..71   channel 7's 9 taps   -> only column 7
```

During channel *c*'s 9 beats, the other 7 columns multiply by zero, so their sums don't move.
After 72 beats, column *c* holds channel *c*'s depthwise sum. The finish (`in_last` on beat 71),
requant, transpose and O_BUF write are the same as for a 1×1 tile.

**Why 1/8 speed:** each row hands one activation to all 8 columns, and in depthwise only one
column (that channel) wants it. The limit comes from how the array is wired, not from memory
bandwidth, so better addressing can't remove it. §13.8 describes the engine that would.

### 13.3 Weights: block-diagonal (offline, no hardware)

For channel group *f*, W_BUF holds 72 words in beat order. Word `f*72 + (c*9 + dy*3 + dx)` has
byte *c* = weight of channel `8f + c` at tap `(dy, dx)`; the other 7 bytes are 0. The W side reads
them sequentially as today (`W_BASE + f*K + k` with K = 72). A layer's weights are 72·C bytes,
at most 72 KB (C = 1024), so they always fit W_BUF at once. P_BUF holds C entries, at most
1024, exactly its size.

The folded bias is computed as for the first layer: `bias − in_zp·Σw` over all 9 taps. Pad pixels
must therefore read as `in_zp`, which `window_fetch` does (§13.5).

### 13.4 Activation layout: every image row starts a new pixel group

In PB8 (§3), a group of 8 pixels can run from the end of one image row into the next. For a
stride-2 tile, the input window would then be in two separate pieces. One rule fixes it: **pad
every image row to a multiple of 8 pixels** ("row-aligned PB8"). The group for output row *yo*,
word *xw* holds pixels `(yo, 8·xw .. 8·xw + 7)`.

| width | padded to | extra pixels |
|---|---|---|
| 112, 56 | same | none |
| 28 | 32 | +14% |
| 14 | 16 | +14% (196 → 224 pixels, 25 → 28 groups) |
| 7 | 8 | none (49 pixels already round up to 56) |

The 1×1 layers don't care which pixels share a group, so they need no change. They compute
garbage for the pad pixels, which `window_fetch` masks and the CPU mean skips. Cost: about
**+5 ms** of array time on the 28×28 and 14×14 layers.

### 13.5 New block: `window_fetch`

`window_fetch` sits between A_BUF's read data and the array's `in_a`. For each (channel *c*,
tap row *dy*) of a tile, the sequencer reads **3 consecutive A_BUF words** (24 bytes of one input
row of channel *c*). `window_fetch` then sends **3 beats**, one per *dx*:

```
lane i of beat dx = window[s*i + dx + off]      s = stride; off = 7 for stride 1, 0 for stride 2
                  = in_zp   if input pixel (y, x) is outside the image:
                              x = s*xo + i + dx - pad < 0 or >= IN_W, or y outside 0 .. IN_H-1
```

- **Which 3 words:**
  - stride 1: input words `xw-1, xw, xw+1` (the window starts 8 pixels left of the group)
  - stride 2: words `2xw, 2xw+1, 2xw+2` (17 bytes needed)

  A word left of the image (`xw-1` when `xw = 0`) or a row outside the image isn't read; all its
  lanes are masked.
- **Throughput:** 3 reads feed 3 beats, so it's still one A_BUF read per clock, as today. There are
  two 24-byte windows: one fills while the other sends beats.
- **Size:** 8 byte multiplexers with 24 inputs each, one bounds compare per lane, and the window
  registers. **No DSPs.**
- **Timing:** it adds a fixed delay to the A side. `tile_sequencer` delays the W side, `valid` and
  `last` by the same amount, the same way it already matches the BRAM latency.

### 13.6 Sequencer and registers

In depthwise mode, `tile_sequencer` keeps its g and f loops and swaps the A-address loop:

```
for g in 0 .. G-1:                      -- output group: output row yo, word xw (row-aligned)
  for f in 0 .. F-1:                    -- channel group, F = C/8
    for c in 0 .. 7, dy in 0 .. 2:      -- 24 window loads per tile
      for w in 0 .. 2:
        A_BUF[A_BASE + ((s*yo + dy - pad - Y0)*IN_WG + xw0 + w)*C + 8f + c]
                                        -- xw0 = xw - 1 (stride 1) or 2*xw (stride 2)
      -> window_fetch sends beats dx = 0, 1, 2
    O_BUF[O_BASE + g*C + f*8 + c], c = 0..7            -- unchanged
```

- K is fixed at 72.
- `in_last` comes on beat 71.
- The param loader reads `P_BASE + f*8 + c` as now.

New registers (full list in §7): MODE, IN_W, IN_H, STRIDE, IN_ZP, Y0 and OUT_Y0. Fewer than first
proposed, because the hardware works the rest out itself:
- **C** is 8·NUM_F.
- **PAD** follows from STRIDE (1 → padding 1 on every side, 2 → bottom/right only), which is what
  TFLite's SAME padding gives for every depthwise layer in this model.
- **IN_WG, OUT_WG** are ceil(IN_W/8) and ceil(ceil(IN_W/STRIDE)/8).
- **The row stride and first address** take two multiplies, done once in 3 setup clocks after
  START.

OUT_Y0 is new: it tells the sequencer which output row the job starts at, so a band job knows its
real image rows (for the top/bottom masks). NUM_G = output rows × OUT_WG. VERSION is
`0x0002_0000`; the 1×1 registers and their behaviour stay the same.

### 13.7 Scheduling: row bands

The largest depthwise input, 112×112×64 at 784 KB, is far bigger than A_BUF. So a depthwise layer
runs in **bands of output rows**:
- **Once per layer:** the block-diagonal weights go into W_BUF and the C parameter entries into
  P_BUF.
- **Each band:**
  - The CDMA copies the band's input rows into one half of A_BUF, plus the **halo rows** the
    window needs: 1 above and 1 below for stride 1, 1 below for stride 2.
  - Y0 tells `window_fetch` which image row the band starts at, so only the real image edges are
    padded.
  - One job computes the band; the outputs go to O_BUF and back to DDR.
- **Overlap:** while one band computes, the next band's input loads into the other half of A_BUF,
  the same ping-pong as the 1×1 W-resident mode (§4).

### 13.8 What it buys, and the step after it

| depthwise time per inference | estimate |
|---|---|
| CPU, plain C loop (rate measured on the board, ~9 ns/MAC) | ~160 ms |
| **TPU, this design** (2.32 M clocks at 150 MHz) | **~15.5 ms** |

Clocks per layer = output groups × C/8 × 72, with row-aligned groups:

| layer | clocks |
|---|---|
| 2 | 451,584 |
| 4 | 225,792 |
| 6 | 451,584 |
| 8 | 129,024 |
| 10 | 258,048 |
| 12 | 64,512 |
| 14–22 | 129,024 each |
| 24 | 32,256 |
| 26 | 64,512 |

- **Data:** each depthwise input and output crosses DDR once, about 5.4 MB in total. With band
  ping-pong that's under the compute time if the CDMA reaches about 600 MB/s. The CDMA's own
  bandwidth is still to be measured (§6).
- **Whole network:** about 60 ms of 1×1 (§9), plus 5 ms of row padding, plus 15.5 ms of depthwise,
  so **about 80 ms on the TPU**. The CPU keeps only the input quantize, the average pool, softmax
  and the first-layer im2col.

**The step after this** removes the 1/8 limit: a dedicated depthwise engine with 3-row line
buffers and a 3×3 multiply tree per channel lane, feeding the existing requant lanes. About
2–3 ms instead of 15.5, but it needs new DSPs (about 60 are free, §10) and a new datapath. It's
only worth considering once this design works.

### 13.9 Build and verification order

1. **Export: done.** `export_tflite.py --hw` writes the block-diagonal weights, the row-aligned
   layout and the band plans. Its NumPy model runs every depthwise layer the TPU way and matches
   TFLite's golden outputs bit for bit on all 13 depthwise layers.
2. **`window_fetch`, sequencer mode, registers, `tpu_core_tb`: done.** Random depthwise jobs
   from the vector generator cover stride 1 and 2, all four image edges, band boundaries and BRAM
   latency 1 and 2, all through `tpu_core_tb` (no separate unit testbench). Still to do: the
   out-of-context build, which must still meet 150 MHz.
3. **Board:** the board test (`sw/app/tpu_tests.cpp`), which now includes the depthwise jobs, then
   one real depthwise layer against its golden output.

Effort: about one week, mostly `window_fetch`, the sequencer mode and the tests.
