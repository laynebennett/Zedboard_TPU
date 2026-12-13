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

**Works on the ZedBoard** (`software_testing/`, driver `sw/driver/tpu.c`): all 7 `tpu_core_tb`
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
- The "ARM model" is the plain C++ model in `software_testing/src/tpu_ref.cpp` (-O3), not an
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

`tpu_core_tb` and the board test use random operands and parameters. The first real MobileNet layer
test still needs `export_tflite.py --hw` (§12).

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
| depthwise 3×3 (13 layers) | 17.4 M (3.1%) | **CPU** (v1) | TFLite reference kernel on the blocked layout (§3) |
| QUANTIZE in (uint8 → int8) | — | CPU | `x − 128`, folded into the im2col pass |
| MEAN (global average pool) | — | CPU | 7×7×1024 → 1024 |
| reshape, softmax, QUANTIZE out | — | CPU | reference kernels on 1001 values |

Depthwise can't keep an output-stationary array busy. Each output depends on one channel only, so
a PE row can't share one activation across 8 filters. On the array it would run at 1/8 use with a
9× im2col blow-up, so v1 leaves it on the CPU. **It is the main risk to end-to-end latency** (§9).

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

Starting point: the lab 7 block design (`hw/vivado/lab7_base_bd.tcl`), with these changes:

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

## 7. Register map (AXI-Lite, 32-bit registers) — to freeze as v1

| offset | name | access | bits |
|---|---|---|---|
| 0x00 | CTRL | W | [0] START (self-clearing, also clears DONE), [1] SOFT_RESET (clears the datapath, keeps the registers) |
| 0x04 | STATUS | R / W1C | [0] BUSY, [1] DONE (sticky, write 1 to clear), [2] ERROR (sticky, write 1 to clear: START while busy or with G = 0, F = 0 or K < 8, or a parameter underrun) |
| 0x08 | VERSION | R | 0x0001_0000 (v1.0) |
| 0x0C | CONFIG | R | [7:0] rows = 8, [15:8] cols = 8 |
| 0x10 | NUM_G | RW | pixel groups in the job (G ≥ 1) |
| 0x14 | NUM_K | RW | beats per tile (8 ≤ K ≤ 4095) |
| 0x18 | NUM_F | RW | filter groups in the job (F ≥ 1) |
| 0x1C | A_BASE | RW | A_BUF word address (64-bit words) |
| 0x20 | W_BASE | RW | W_BUF word address |
| 0x24 | O_BASE | RW | O_BUF word address |
| 0x28 | O_STRIDE | RW | output words per pixel group (= layer C_out padded to 8) |
| 0x2C | P_BASE | RW | first P_BUF entry (filter-group index × 8) |
| 0x30 | QPARAM | RW | [7:0] out_zp, [15:8] act_min, [23:16] act_max (all signed) |
| 0x34 | CYCLES | R | clocks from START to DONE of the last job |
| 0x38 | TILES | R | tiles completed in the last job |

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

1. `export_tflite.py --hw`: FB8 weights + P_BUF table; golden PB8 activations.
2. `out_transpose`, `param_loader`, `tile_sequencer`, `tpu_regs`. **Done**, tested together
   through `tpu_core_tb` rather than one unit testbench each.
3. `tpu_core`: **done** with random jobs (`hw/tb/gen/gen_tpu_core_vectors.py`: 7 jobs including
   K = 8 with a new filter group on every tile, K = 27 with offset bases and output gaps, K = 300,
   plus a soft reset mid-job). Still to do: run one whole 1×1 layer (layer 3) from PB8 golden input
   to PB8 golden output, then an A-resident layer (layer 15), once step 1 exists. The out-of-context
   build of `tpu_core` is **done**: WNS positive at 150 MHz, 160 DSPs (LUT/FF not recorded yet).
4. Block design changes (§6), bitstream, driver (`sw/driver/`), memory/CDMA bandwidth test on the board.
5. Layer scheduler in `sw/app/` with CPU depthwise, mean and softmax. Full MobileNet V1 bit-exact.
