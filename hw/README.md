# hw/ — INT8 TPU-style accelerator (VHDL)

| Folder | Contents |
|---|---|
| `rtl/common/` | AXI-Stream and BRAM plumbing, copied unchanged from lab 7 (`axis_utils`, `bram_*`). |
| `rtl/mac/` | INT8 MAC / processing element (PE). **`piped_mac.vhd`**: pipelined lab 3 MAC, 1 MAC/clock, chosen as the PE core (see `docs/architecture/mac_selection.md`). `conv_mac.vhd` is the lab 7 stub. |
| `rtl/array/` | 8×8 output-stationary systolic array of `piped_mac` PEs: `systolic_array`, `systolic_pe`, `skew_buffer`, `column_collect` (see `docs/architecture/systolic_array.md`). |
| `rtl/control/` | AXI-Lite register file (`conv_config`), address/index generation, operand streaming. |
| `rtl/buffers/` | On-chip weight / activation / accumulator buffers and output write-back. |
| `rtl/postproc/` | Requantization (scale, zero point, ReLU/ReLU6, saturate). **`requant.vhd`**: bit-exact TFLite int32 → int8 requant, 1 value/clock (see `docs/architecture/requant.md`). `dequantization.vhd` is the lab 7 stub. |
| `rtl/top/` | Accelerator top level and block-design wrapper. Currently the lab 7 versions. |
| `tb/unit/` | One testbench per block. `piped_mac_tb.vhd` and `systolic_array_tb.vhd` are self-checking; `piped_mac_tb.do/.tcl` are the lab 3 waveform scripts. |
| `tb/integration/` | Whole-accelerator testbenches. Lab 7 `conv_accelerator_tb.vhd` is here as a starting point. |
| `tb/gen/` | Python generators for test vectors / testbenches (lab 7 `gen_conv_accelerator_tb.py`). |
| `constraints/` | `zedboard.xdc` (from lab 7). |
| `vivado/` | Block-design / project TCL. `lab7_base_bd.tcl` is the lab 7 Zynq PS + CDMA + BRAM design. |
| `scripts/` | `sim_ghdl.ps1` runs every self-checking testbench in GHDL (installed under git-ignored `tools/ghdl/`). Planned: build automation (create project, synth, impl, export XSA, report utilization/timing/power). |

## Note on the lab 7 copies
The files copied into `rtl/mac`, `rtl/control/index_gen.vhd`, `rtl/buffers/output_storage.vhd` and
`rtl/postproc/dequantization.vhd` are the **template stubs** (they still contain `-- TODO`).
Replace them with our completed lab 7 implementations before building on them.
