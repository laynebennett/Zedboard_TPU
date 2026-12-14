# hw/ — INT8 TPU-style accelerator (VHDL)

| Folder | Contents |
|---|---|
| `rtl/common/` | AXI-Stream and BRAM plumbing, copied unchanged from lab 7 (`axis_utils`, `bram_*`). |
| `rtl/mac/` | INT8 MAC / processing element (PE). **`piped_mac.vhd`**: pipelined lab 3 MAC, 1 MAC/clock, chosen as the PE core (see `docs/architecture/mac_selection.md`). `conv_mac.vhd` is the lab 7 stub. |
| `rtl/array/` | 8×8 output-stationary systolic array of `piped_mac` PEs: `systolic_array`, `systolic_pe`, `skew_buffer`, `column_collect` (see `docs/architecture/systolic_array.md`). |
| `rtl/control/` | **`tpu_regs.vhd`**: AXI-Lite v2 register map. **`tile_sequencer.vhd`**: job loops and A/W_BUF reads, 1×1 and depthwise. **`window_fetch.vhd`**: depthwise 3×3 windows and edge masks. **`param_loader.vhd`**: P_BUF → requant lane parameters. Lab 7 `conv_config`, `index_gen`, `mac_stream_provider` kept for reference. |
| `rtl/buffers/` | On-chip weight / activation / accumulator buffers and output write-back. |
| `rtl/postproc/` | **`requant.vhd`**: bit-exact TFLite int32 → int8 requant, 1 value/clock (see `docs/architecture/requant.md`). **`out_transpose.vhd`**: tile rows → PB8 words into O_BUF. `dequantization.vhd` is the lab 7 stub. |
| `rtl/top/` | **`tpu_core.vhd`**: the accelerator (registers, sequencer, array, param loader, 8 requant lanes, transpose) with `bram_rtl` ports for the four `blk_mem_gen` buffers, ready to add to the block design as a module reference. `conv_accelerator*` are the lab 7 versions. |
| `tb/unit/` | One testbench per block. `piped_mac_tb.vhd` and `systolic_array_tb.vhd` are self-checking; `piped_mac_tb.do/.tcl` are the lab 3 waveform scripts. |
| `tb/integration/` | **`tpu_core_tb.vhd`**: plays the CPU over AXI-Lite, loads the buffers (`tb/common/tb_bram.vhd`), runs 13 jobs (7 1×1, 6 depthwise) + a soft reset and checks every O_BUF word. Lab 7 `conv_accelerator_tb.vhd` kept for reference. |
| `tb/gen/` | Python vector generators: `gen_requant_vectors.py`, `gen_tpu_core_vectors.py` (→ `tb/vectors/`), and lab 7 `gen_conv_accelerator_tb.py`. |
| `constraints/` | `zedboard.xdc` (from lab 7). |
| `vivado/` | Block-design / project TCL. `lab7_base_bd.tcl` is the lab 7 Zynq PS + CDMA + BRAM design. |
| `scripts/` | `sim_ghdl.ps1` runs every self-checking testbench in GHDL (installed under git-ignored `tools/ghdl/`). Planned: build automation (create project, synth, impl, export XSA, report utilization/timing/power). |

## Note on the lab 7 copies
The files copied into `rtl/mac`, `rtl/control/index_gen.vhd`, `rtl/buffers/output_storage.vhd` and
`rtl/postproc/dequantization.vhd` are the **template stubs** (they still contain `-- TODO`).
Replace them with our completed lab 7 implementations before building on them.
