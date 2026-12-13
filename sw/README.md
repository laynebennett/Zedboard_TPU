# sw/ — ARM-side C/C++ software

| Folder | Contents |
|---|---|
| `common/` | Shared types, INT8 tensor helpers, quantization math (bit-exact with the hardware). |
| `driver/` | Bare-metal accelerator driver: `tpu.h`/`tpu.c` (register map, CDMA copies, start/wait, buffer addresses). `lab7_mlp_driver.h` is the lab 7 driver kept for reference. |
| `reference/` | Pure-software INT8 inference (golden model). Runs on PC and on the ARM core; it is both the correctness reference and the CPU baseline. |
| `app/` | ZedBoard applications: class CNN inference, MobileNetV2 inference, benchmark harness (cycle-counter timing). |
| `tests/` | Board tests. `tpu_core_board_test.c` runs the `tpu_core_tb` jobs on the ZedBoard (see `tests/README.md` for the Vitis steps). Later: layer-level tests comparing accelerator output with `reference/` output. |

Port the C++ DNN framework from our earlier labs (layers, quantization functions, model loading)
into `common/` and `reference/`.
