# hw/ — the INT8 TPU-style accelerator (VHDL)

| folder | contents |
|---|---|
| `rtl/mac/` | **`piped_mac.vhd`**: pipelined INT8 MAC, 1 MAC/clock, the PE core (see `docs/architecture/mac_selection.md`) |
| `rtl/array/` | 8×8 output-stationary systolic array: `systolic_array`, `systolic_pe`, `skew_buffer`, `column_collect` (see `docs/architecture/systolic_array.md`) |
| `rtl/control/` | **`tpu_regs.vhd`**: AXI-Lite v2 register map. **`tile_sequencer.vhd`**: job loops and A/W_BUF reads, 1×1 and depthwise. **`window_fetch.vhd`**: depthwise 3×3 windows and edge masks. **`param_loader.vhd`**: P_BUF → requant lane parameters |
| `rtl/postproc/` | **`requant.vhd`**: bit-exact TFLite int32 → int8 requant, 1 value/clock (see `docs/architecture/requant.md`). **`out_transpose.vhd`**: tile rows → PB8 words into O_BUF |
| `rtl/top/` | **`tpu_core.vhd`**: the accelerator (registers, sequencer, array, param loader, 8 requant lanes, transpose) with `bram_rtl` ports for the four `blk_mem_gen` buffers, added to the block design as a module reference |
| `tb/unit/` | self-checking testbenches: `piped_mac_tb`, `systolic_array_tb`, `requant_tb` |
| `tb/integration/` | **`tpu_core_tb.vhd`**: plays the CPU over AXI-Lite, loads the buffers (`tb/common/tb_bram.vhd`), runs 13 jobs (7 1×1, 6 depthwise) + a soft reset and checks every O_BUF word |
| `tb/gen/` | Python generators: `gen_requant_vectors.py`, `gen_tpu_core_vectors.py` (→ `tb/vectors/`) and `gen_tpu_core_c_header.py` (→ `sw/app/tpu_core_jobs.h`) |
| `scripts/` | `sim_ghdl.ps1`: compiles the RTL and runs every testbench in GHDL |
| `vivado/` | **`tpu_accelerator.xsa`**: the finished hardware (block design + bitstream, 150 MHz) that `run_on_fpga.sh` uses |

## Simulation
`hw/scripts/sim_ghdl.ps1` is a Windows PowerShell script. It expects GHDL (mcode build) unpacked in
the git-ignored `tools/ghdl/` folder at the repository root. From the repository root:
```powershell
powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1                  # all testbenches
powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1 -Top tpu_core_tb  # one
```
`tpu_core_tb` runs twice, at BRAM read latency 1 and 2. Outputs go to the git-ignored `build/`.

The test vectors in `tb/vectors/` are committed; regenerate them with the Python scripts in
`tb/gen/` (they need the project's Python environment, see `model/README.md`).

## Hardware build
The block design (Zynq PS, clocking wizard at 150 MHz, 64-bit AXI CDMA on HP0, SmartConnect, four
BRAM controllers and `blk_mem_gen` buffers, and `tpu_core` as a module reference) is described in
`docs/architecture/tpu_architecture.md` §6, with the address map in §8. When adding the RTL to a
Vivado 2020.1 project, add every file under `rtl/`; `tpu_core` is the top. Export the hardware with
the bitstream included and run it with `./run_on_fpga.sh --xsa <file>`.

Synthesizable RTL stays VHDL-93-safe for Vivado 2020.1. `tpu_core.vhd` keeps its
`X_INTERFACE_INFO` / `X_INTERFACE_MODE` / `X_INTERFACE_PARAMETER` attributes in the architecture and
in uppercase: that's where Vivado's module reference finds them, and it's what turns the BRAM ports
into the `BRAM_A`/`BRAM_W`/`BRAM_O`/`BRAM_P` interfaces.
