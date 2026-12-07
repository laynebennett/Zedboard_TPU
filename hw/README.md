# hw/ — INT8 TPU-style accelerator (VHDL)

| Folder | Contents |
|---|---|
| `rtl/common/` | AXI-Stream and BRAM plumbing, copied unchanged from lab 7 (`axis_utils`, `bram_*`). |
| `rtl/mac/` | INT8 MAC / processing element (PE). Starts from lab 7 `conv_mac.vhd`. |
| `rtl/array/` | Configurable MAC array or systolic array. **Empty until the architecture is chosen.** |
| `rtl/control/` | AXI-Lite register file (`conv_config`), address/index generation, operand streaming. |
| `rtl/buffers/` | On-chip weight / activation / accumulator buffers and output write-back. |
| `rtl/postproc/` | Requantization (scale, zero point, ReLU/ReLU6, saturate). Starts from lab 7 `dequantization.vhd`. |
| `rtl/top/` | Accelerator top level and block-design wrapper. Currently the lab 7 versions. |
| `tb/unit/` | One testbench per block (MAC, PE, array, requant). |
| `tb/integration/` | Whole-accelerator testbenches. Lab 7 `conv_accelerator_tb.vhd` is here as a starting point. |
| `tb/gen/` | Python generators for test vectors / testbenches (lab 7 `gen_conv_accelerator_tb.py`). |
| `constraints/` | `zedboard.xdc` (from lab 7). |
| `vivado/` | Block-design / project TCL. `lab7_base_bd.tcl` is the lab 7 Zynq PS + CDMA + BRAM design. |
| `scripts/` | Build automation (create project, synth, impl, export XSA, report utilization/timing/power). |

## Note on the lab 7 copies
The files copied into `rtl/mac`, `rtl/control/index_gen.vhd`, `rtl/buffers/output_storage.vhd` and
`rtl/postproc/dequantization.vhd` are the **template stubs** (they still contain `-- TODO`).
Replace them with our completed lab 7 implementations before building on them.
