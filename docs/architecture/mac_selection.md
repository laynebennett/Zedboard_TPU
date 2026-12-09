# MAC unit selection: lab 3 `piped_mac`

Lab 3 provides two INT8 AXI-Stream MAC designs with the same ports:

| | `staged_mac` | `piped_mac` (chosen) |
|---|---|---|
| Structure | One FSM (`WAIT_FOR_VALUES` → multiply → accumulate → output) | Separate pipeline registers per stage |
| Throughput | One beat every few clocks: the FSM is busy until the beat finishes | **One beat per clock (II = 1)** |
| Latency | A few clocks per beat | 3 clocks, overlapped |
| DSP48E1 mapping | Multiplier sits idle most cycles | Input reg → multiply (MREG) → accumulate (PREG) is the DSP48E1's own pipeline |
| Fmax | Limited by FSM decode around the multiplier | Short register-to-register paths |

**Note:** both files in `cpre487-587-lab3.zip` are the unfilled course templates. The zip's
`staged_mac` Vivado run reports 0 LUTs and 0 registers. `hw/rtl/mac/piped_mac.vhd` is therefore a
new implementation of the lab 3 template. Its entity and ports are unchanged, so the lab 3 test
scripts still apply.

## Why `piped_mac`

1. **A systolic array needs one operand pair per PE per clock.** In a TPU-style array every PE
   multiplies and accumulates on every cycle while data flows to its neighbours. A MAC that
   needs several clocks per input would cut the array's throughput by that factor.
   Example: 196 DSPs at 1 MAC per 3 clocks ≈ 65 effective MACs; pipelined, all 196 work.
2. **It matches the DSP48E1.** The ZedBoard's 220 DSP slices have optional input, multiplier
   and accumulator registers and a built-in `P = P + A×B` feedback path. The 3-stage pipeline
   maps onto exactly those registers, so each MAC costs one DSP slice and almost no LUTs.
3. **Throughput sets the numbers we compare against Coral.** MobileNet V1 needs 568.7 M MACs.
   At 1 MAC/clock/PE, effective GOPS = 2 × PEs × f_clk × utilization. A staged MAC would
   divide that by its cycles per beat.
4. **The same contract as lab 7.** It takes packed `{a, b}` int8 on AXI-Stream, accumulates
   until `TLAST`, and starts from a bias via `TUSER`. That is the same streaming contract as lab 7's `conv_mac`, so the
   lab 7 stream provider and output path can drive it directly.

## Behaviour (`hw/rtl/mac/piped_mac.vhd`)

- `SD_AXIS_TDATA = {a[15:8], b[7:0]}`, both signed int8. The accumulator is int32 and wraps like C `int32_t`, matching TFLite.
- A `TUSER` beat adds the sign-extended 16-bit `TDATA` instead of `a×b`. It is used as the initial value.
- On the `TLAST` beat the sum is output with `MO_AXIS_TLAST = 1` and the `TID` of that beat. The next packet starts from 0.
- Back-pressure (`MO_AXIS_TREADY = 0`) stalls every stage and drops `SD_AXIS_TREADY`. No beat is lost.

## What changes for the TPU array
`piped_mac` is the **PE core**. The array design still has to decide how operands move between
PEs (weight-stationary vs output-stationary) and how the int32 bias is loaded. The TFLite bias
is 32-bit, but `TUSER` only carries 16 bits. Likely options are a 32-bit bias port (like lab 7's
`conv_mac`) or pre-loading the accumulator. In both cases the multiply → accumulate pipeline
above stays the same.

## Verification

**Status: passes in GHDL 6.1.0 (VHDL-2008), 2026-12-07.** 408 results checked: 8 directed and
400 random, over 129.8 µs of simulated time. Re-run with:

```powershell
powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1
```

To check that the testbench catches real bugs, three faults were injected into copies of the
RTL. Each one made the testbench fail:

| Injected bug | Caught by |
|---|---|
| Accumulator never cleared between packets | result 1: got 3, expected 2 |
| Pipeline ignores output back-pressure | "output changed or dropped while stalled" |
| Unsigned instead of signed multiply | result 7: got 32640, expected 128 |

- `hw/tb/unit/piped_mac_tb.vhd`: self-checking. It runs the lab 3 directed cases plus a
  signed-extremes case, then 400 random packets (1–40 beats, random TUSER init, random input
  gaps, random output back-pressure). It also checks that the output holds stable while stalled.
- `hw/tb/unit/piped_mac_tb.do` (ModelSim) and `piped_mac_tb.tcl` (Vivado xsim) are the lab 3
  8-bit scripts, retargeted to `piped_mac`, for inspecting the waveform by hand. The original
  `piped_mac_tb.tcl` in the lab 3 zip is an older 32-bit fixed-point version and doesn't match the 8-bit MAC.
