# 8×8 systolic array (`hw/rtl/array/`)

> **Quick reference**
> 1. **A tile** = 8 pixels (rows) × 8 output channels (columns).
> 2. **K beats**: each clock, one input channel goes in, and every PE multiplies its pair and adds it to its own sum.
> 3. **Finishing**: after K beats each PE's sum is done. It sends the result straight down its own wire to the column collect, then starts the next tile.
> 4. **Out**: one pixel per clock, all 8 of its channels together, which then go through the 8 requant lanes.
>
> Everything else (skew, deskew, tile tags, the param loader) keeps these four steps lined up in time.

An **output-stationary** INT8 systolic array of 64 `piped_mac` PEs. One tile computes
`C[8×8] = A[8×K] · B[K×8]` with int32 results.

For a 1×1 convolution in MobileNet V1:
- row *i* = one output pixel
- column *j* = one output channel
- *K* = the input channels, streamed one per clock

## Why output-stationary

`piped_mac` keeps its own running sum and releases it on `tlast`. That is exactly an
output-stationary PE: each PE owns one `C[i][j]`, activations flow right and weights flow down.
The weight-stationary layout used in the sizing model (`model/scripts/array_sweep.py`) would
pass partial sums between PEs, and `piped_mac` has no partial-sum input. With back-to-back
tiles, every PE does a useful MAC every clock once the array has filled.

## Files

| File | Role |
|---|---|
| `systolic_array.vhd` | Top level: input skew, 8×8 PE grid, column collectors, output deskew |
| `systolic_pe.vhd` | One `piped_mac` plus registers that forward the activation (with valid/last) right and the weight down |
| `skew_buffer.vhd` | Per-lane delay line: lane *i* delayed by *i* clocks, or by *lanes−1−i* when `reverse = true` |
| `column_collect.vhd` | Merges a column's results onto one output. At most one PE per column finishes in any clock. Includes a simulation-only check for collisions. |
| `../mac/piped_mac.vhd` | The lab 3 pipelined MAC (II = 1, 3-clock latency) |

## Interface

| Port | Meaning |
|---|---|
| `in_valid`, `in_last` | Beat *k* of a tile; `in_last` on beat *K−1* |
| `in_a` (8 × 8 bit) | `A[i][k]` for rows 0..7 (one column of A) |
| `in_b` (8 × 8 bit) | `B[k][j]` for columns 0..7 (one row of B) |
| `out_valid`, `out_row`, `out_last` | One row of C per clock, rows 0..7 in order; `out_last` on row 7 |
| `out_data` (8 × 32 bit) | `C[out_row][j]`, column *j* at bits `(j+1)*32-1 downto j*32` |

Rules for the controller that drives it:
- **Every tile needs K ≥ 8 beats.** Otherwise two results meet in one column collector. MobileNet's smallest GEMM has K = 27.
- Tiles may follow each other with no gap, and `in_valid` may drop at any time to insert bubbles.
- **No back-pressure:** the consumer must take a result row every clock `out_valid` is high (8 rows per tile).
- Bias and requantization happen after the array.

Resources: 64 DSP48E1 (one per PE). Input bandwidth is 16 bytes per clock: 8 activations plus 8 weights.

## Verification (GHDL 6.1.0, VHDL-2008)

`hw/tb/unit/systolic_array_tb.vhd` covers:
- an identity tile, where C must equal B
- an all −128 tile with K = 48 (the largest products)
- 200 random tiles with K = 8..48, random bubbles, and both back-to-back and gapped tiles

**Result: 202 tiles and 12,928 results, all correct.** Run every testbench with:

```powershell
powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1
```

Faults injected into scratch copies, each caught:

| Injected bug | Caught by |
|---|---|
| Weights not skewed by column | tile 0 C[0][0]: got 0, expected 127 |
| Output deskew in the wrong direction | tile 0 C[0][1]: got 0, expected −4 |
| PE drops `valid` when forwarding | tile 0 C[0][1]: got 0, expected −4 |
| A 4-beat tile right after another tile | `column_collect` collision check |
