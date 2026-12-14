# CprE 4870 / 5870 Basic MAC software testing
Written by: Calvin Smith (based on the DNN framework by Matt Dwyer)

This repository contains the source code for the C++ ML framework.


## Building
Get started by running `make help`. This will display a list of make targets:
```shell
4870/5870 Framework Help:
        Usage: make <target> [params]

 Targets:
        build:          Builds the framework (same as 'make')
                        NOTE: header files (.h/.hpp) changes are not detected, please 'clean' first
        rebuild:        Performs a 'clean' then 'build'
        build_debug:    Same as 'build', but with without optimizations and debug information
        redebug:        Performs a 'clean' then 'debug' build
        clean:          Cleans all build artifacts
        update:         Checks for a framework update. If one is found, it is pulled
        submit:         Zips directory for submission
        help:           Shows this help message
```
To build the framework, run `make build`. To run the build binary, run `./build/main`. This will run some basic checks to ensure that your framework is built correctly.

## Building for zedboard
From the framework folder, run `./scripts/create_vitis -xsa_path path/to/hardware.xsa`. It will create a Vitis workspace in `workspace` and compile the project. To just compile the project without regenerating the entire workspace, run `./scripts/flash_vitis`.

If you update the hardware xsa, just rerun the create script again and delete the workspace.

1) Flash the file transfer application to the zedboard and copy the data folder over
```sh
./scripts/file_transfer_vitis
```
Then, while the server script _is still running_, once it says that the HTTP server has started, run
```sh
./scripts/upload_data
```
in a separate terminal to reformat the SD card and upload the data folder. 

Then, kill the file transfer server on the zedboard script by pressing Ctrl-C in that terminal. Only one *_vitis script should be running at a time.

2) Create Vitis workspace for your project. There is a default xsa with no special hardware in `scripts/test_hardware.xsa`
```sh
./scripts/create_vitis -xsa_path path/to/hardware.xsa
```
This must be done only when the XSA changes

3) Build and flash the FPGA
```sh
./scripts/flash_vitis
```
Press Ctrl-C to stop uart output.
NOTE: Program on zedboard will hang on std::cout or xil_printf after killing this command and will stop running.

4) Once inference completes, the file transfer server (same as step #1 above) will start. See zedboard/file_transfer/README.md for the cURL api for accessing files. Again, if you kill `./scripts/flash_vitis`, the file transfer server will stop responding.

5) If code changes, run #3 again, if xsa changes, run #2 and #3 again.

## TPU tests
`src/main.cpp` runs `tpu_tests()` (`src/tpu_tests.cpp`). It uses the job data in
`../sw/tests/tpu_core_jobs.h`: the 13 jobs (7 1×1, 6 depthwise) `tpu_core_tb` checks in simulation.

On the lab computer (`make build`, then `./build/main`), it runs the software model of a TPU job
(`src/tpu_ref.cpp`, bit-exact with the hardware) on every job and compares the result with the
expected outputs. That checks the job data and the requant math with no board.

On the ZedBoard it runs the same model check, then:
- VERSION/CONFIG, and a rejected start (K = 4 must set ERROR)
- every job on the TPU, with the CDMA copying A/W/P in. Before each job all of O_BUF is filled
  with a sentinel; afterwards all 128 KB are read back and every byte compared: the job's outputs,
  the stride gaps, and everything outside the job.
- CYCLES/TILES for each job (simulation gives G·F·K + 38 for 1×1 jobs, G·F·72 + 45 for depthwise), and the time on the TPU against the
  software model on the ARM
- a soft reset in the middle of a job, then a rerun

It ends with `ALL TPU TESTS PASSED` or the number of failures.

Steps, from this folder on the lab machine:
1. Export the hardware from Vivado with the bitstream included, then create the workspace once per
   XSA:
   ```sh
   ./scripts/create_vitis -xsa_path path/to/tpu_bd.xsa
   ```
   This also adds `../sw/driver` and `../sw/tests` to the include path; `src/tpu_driver.cpp`
   compiles the driver `../sw/driver/tpu.c` into the app.
2. Build, program and run (JTAG jumpers, board powered on, one USB cable to PROG):
   ```sh
   ./scripts/flash_vitis
   ```
   The output arrives over the JTAG UART in that terminal. Press Ctrl-C when it has printed the
   result.
3. After code changes, run step 2 again. After a new XSA, run step 1 again and let it delete the
   old workspace.

The driver uses the addresses in `docs/architecture/tpu_architecture.md` §8. If the Address Editor
changes, update the `TPU_*_BASE` defines at the top of `../sw/driver/tpu.h`.

If it fails:
- Version is not `0x00020000`: the wrong bitstream or addresses. Re-export the XSA with the
  bitstream and rerun `create_vitis`.
- `cdma error`: a buffer or DDR isn't mapped in the CDMA's address space in the Address Editor.
- `timeout`: the core never finished. Check tpu_core's clock and reset in the block design.
- The model check fails on the lab computer: the job data or `tpu_ref.cpp` is wrong, not the
  hardware.
- Wrong O_BUF bytes: send the full output. The first wrong word and byte point to the part that
  broke.

## MobileNet V1 on the TPU
After the TPU tests, `src/main.cpp` runs `model_tests()` (`src/model_tests.cpp`). It walks the TPU
plan that `model/scripts/export_hw.py` wrote (`../model/mobilenet_v1/hw/mobilenet_v1_hw.h`, reached
through `../sw/tests/mobilenet_v1_hw_plan.h`): 289 steps of CDMA copies, 84 TPU jobs and 3 CPU steps
(input quantize, first-layer im2col, average pool). Every layer's output stays in a 6 MB activation
arena and is compared with TFLite's golden output for the Grace Hopper image. It prints, per layer,
the jobs, TPU clocks, time and the result, then the top-5 classes (653 = military uniform) and the
total time.

On the lab computer (`make build`, then `./build/main`) the same steps run with `memcpy` and the
software model of a job, reading the data from `../model/`. That checks the plan and the CPU steps
with no board.

On the ZedBoard the blob (4.7 MB), the input image and the golden outputs have to be in DDR first.
`flash_vitis` downloads them over JTAG (about 10 MB, so it takes a little longer) with:
```sh
./scripts/flash_vitis -load_tcl ../model/mobilenet_v1/hw/mobilenet_v1_hw_load.tcl
```
They go to `0x10000000`, well above the program. Without `-load_tcl` the TPU tests still run and the
model test reports that the data isn't loaded. If you rerun `export_hw.py`, rebuild too: the
program checks the data against checksums in the header.

If a layer fails, the first wrong byte (y, x, channel) and the layer's kind point at the cause:
a CPU step, a 1×1 job, or a depthwise band.

## Help! Zedboard library header files are not found!
Make sure the `workspace` has been created using `./scripts/create_vitis ...` and make sure the C++ extension by Microsoft is installed and the Configuration Provider (bottom right corner) says `Zedboard`, not `Local`.
