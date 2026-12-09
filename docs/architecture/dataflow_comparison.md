# Output-stationary vs weight-stationary dataflow

This compares the two dataflows for our 8×8 INT8 systolic array running MobileNet V1, and explains
why the array in `hw/rtl/array/` is output-stationary.

Notation: every convolution the array runs is a matrix multiply C = A·B, where
A = activations (M pixels × K input channels), B = weights (K × N output channels), C = outputs (M × N).

## How the two dataflows work

| | **Output-stationary (our design)** | **Weight-stationary (Google TPU v1)** |
|---|---|---|
| What stays in each PE | One output sum C[i][j] (int32) | One weight B[k][j] (int8) |
| What moves between PEs | Activations right, **weights down** (8-bit each) | Activations right, **partial sums down** (32-bit) |
| What streams through over time | K (input channels) | M (pixels) |
| One tile covers | 8 pixels × 8 output channels, any K | 8 input channels × 8 output channels, any M |
| Inputs per clock | 8 activations + 8 weights (16 bytes) | 8 activations; the 64 weights load separately per tile |
| Outputs | Finished sums: 8 rows of 8 per tile, once every K clocks | 8 partial sums every clock from the bottom row |
| PE logic | Multiply + **local** accumulate (`piped_mac`) | Multiply + add the partial sum **from above**, pass it down |

## MobileNet V1 on an 8×8 array at 150 MHz

The 15 matrix-multiply layers (551.4 M of the model's 568.7 M MACs). The depthwise layers fit
neither dataflow and are not included.

| | Utilization | Compute time | On-chip weight reads | Accumulator memory traffic |
|---|---|---|---|---|
| Output-stationary | 95.8% | 59.9 ms | 71.9 MB | none |
| Weight-stationary, tiles overlapped (TPU-style shadow weights) | **98.3%** | **58.4 ms** | 4.2 MB | 528.5 MB |
| Weight-stationary, simple (stop, load weights, restart each tile) | 89.5% | 64.2 ms | 4.2 MB | 528.5 MB |

With equally good control logic, the two are within about 2.5% of each other.
Weight-stationary is slightly faster, but only with the extra hardware listed in its cons below.

Utilization on selected layers:

| Layer | M (pixels) | K | N | Output-stationary | Weight-stationary (overlapped) | Weight-stationary (simple) |
|---|---|---|---|---|---|---|
| First 3×3 conv | 12,544 | 27 | 32 | 100% | 84% | 84% |
| First 1×1 conv | 12,544 | 32 | 64 | 100% | 100% | 100% |
| Last 1×1 conv (7×7) | 49 | 1024 | 1024 | 88% | 100% | 77% |
| Classifier | 1 | 1024 | 1001 | 12% | 12% | 6% |

Model assumptions:
- **Output-stationary:** tiles run back to back and the array fills once per layer. That works because each PE starts the next tile's sum on the clock after `tlast` and hands its result sideways to the column collector, so draining never occupies a PE. Waste comes from M or N not dividing by 8.
- **Weight-stationary, overlapped:** the next tile's 64 weights preload into shadow registers, and a swap signal travels diagonally with the data, so tiles also run back to back. A tile lasts at least R clocks, the weight-load time. Waste comes from K or N not dividing by 8.
- **Weight-stationary, simple:** each tile pays a start-up and drain cost of R + C − 1 clocks.
- **Both weight-stationary variants:** partial sums go through an int32 accumulator memory (one read and one write) for every 8-channel slice of K after the first.
- **Both:** on-chip reads are from BRAM. Each weight is read from DDR only once in either case.

## Output-stationary

**Pros**
- **Works with the lab 3 `piped_mac` as is.** It already accumulates locally and releases its sum on `tlast`.
- **No accumulator memory.** All of K accumulates inside each PE, so finished sums leave the array and can be converted to INT8 immediately.
- **Only 8-bit values move between PEs.** The 32-bit sums stay put, so the wiring is narrower and switches less.
- **No separate weight-loading path** and no shadow registers: weights stream in alongside the activations.
- **High utilization without extra control hardware:** 95.8%. Tiles overlap naturally, with no shadow registers or swap signal. Weight-stationary needs both to reach 98.3%, and gets only 89.5% without them.
- **Any K runs in one pass.** Long dot products such as K = 1024 cost no extra overhead.

**Cons**
- **Weights are re-read from on-chip memory once per 8-pixel tile** (71.9 MB of BRAM reads per inference vs 4.2 MB). To fetch each weight from DDR only once, the loop must keep one column's weights (K×8 bytes, at most 8 KB) on chip while it steps through the pixel tiles.
- **Every tile needs K ≥ 8 beats.** Otherwise two results reach a column collector in the same clock. MobileNet's smallest case is K = 27.
- **Results come in bursts with no back-pressure.** The consumer must take a row of 8 int32 values every clock for 8 clocks.
- **Waste when M (pixels) isn't a multiple of 8:** the 49-pixel layers reach 88%, against 100% for overlapped weight-stationary. This is why it ends up about 2.5% slower overall.
- **Twice the input bandwidth into the array:** 16 bytes per clock (activations plus weights) vs 8.

## Weight-stationary

**Pros**
- **Best weight reuse.** Each weight is loaded into a PE once and used for every pixel. This is why the TPU uses it: large batches give huge M.
- **Low input bandwidth while streaming:** only 8 activation bytes per clock.
- **Maps onto the DSP48E1's dedicated cascade** (PCOUT → PCIN), which is built for passing partial sums down a column.
- **Results come out steadily**, 8 partial sums every clock, not in bursts.
- **Slightly higher utilization when tiles overlap:** 98.3% vs 95.8%. It streams exactly M pixels, so the 49-pixel layers reach 100%.

**Cons**
- **Needs an int32 accumulator memory.** When K is larger than the array height, partial sums leave after each 8-channel slice and must be added into a buffer of up to M×8 entries, with a read and a write every clock. That's 528.5 MB of traffic per inference, about 64 bytes per clock, which costs BRAM ports and adders. The TPU's 4 MiB of accumulators exist for this.
- **Needs a new MAC.** `piped_mac` has no partial-sum input, so each PE needs a 32-bit partial-sum port, a stored weight, and a shadow register to swap in the next weight.
- **Needs a weight-loading path** that can preload the next 64 weights without stalling the array.
- **To overlap tiles it needs shadow weight registers and a diagonal swap signal.** Without them, every weight tile pays a start-up and drain cost (R + C − 1 clocks): 77% on the 7×7 layers and 89.5% overall.
- **Waste when K isn't a multiple of 8:** the first conv has K = 27, which wastes 5 of 32 rows (84%).
- **Bias and the conversion to INT8 must wait** until the last K slice has gone through the accumulator memory.

## Issues neither dataflow solves
- **Depthwise layers** (17.4 M MACs). In this array every column of a row sees the same activation, but depthwise needs a different channel per column. They need their own small unit or the CPU.
- **The classifier** has one pixel, so both dataflows leave most of the array idle. It is only 1.0 M MACs, so the effect is small.

## Decision
**Output-stationary.** Speed is roughly a tie: 59.9 ms vs 58.4 ms for the best weight-stationary design. Output-stationary reaches that speed with far less hardware:
- it reuses the lab 3 `piped_mac` as is
- it needs no int32 accumulator memory
- it needs no shadow weight registers or swap control

This means the rest of the design should:
- choose a loop order that keeps the activation tile and one column of weights on chip
- feed a requantizer per output column directly from `out_data`
- guarantee every tile has at least 8 beats

See `systolic_array.md` for the array's interface and verification.
