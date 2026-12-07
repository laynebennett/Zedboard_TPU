# sw/ — ARM-side C/C++ software

| Folder | Contents |
|---|---|
| `common/` | Shared types, INT8 tensor helpers, quantization math (bit-exact with the hardware). |
| `driver/` | Bare-metal accelerator driver: register map, CDMA transfers, start/poll. `lab7_mlp_driver.h` is the lab 7 driver kept for reference. |
| `reference/` | Pure-software INT8 inference (golden model). Runs on PC and on the ARM core; it is both the correctness reference and the CPU baseline. |
| `app/` | ZedBoard applications: class CNN inference, MobileNetV2 inference, benchmark harness (cycle-counter timing). |
| `tests/` | Layer-level tests comparing accelerator output with `reference/` output. |

Port the C++ DNN framework from our earlier labs (layers, quantization functions, model loading)
into `common/` and `reference/`.
