# sw/tests — board tests

## tpu_core_board_test.c

Runs, on the ZedBoard, the same 7 jobs that `tpu_core_tb` checks in simulation. For each job it:
1. fills all of O_BUF with the sentinel `0x5a`
2. copies A/W/P from DDR into the buffers with the CDMA
3. runs the job
4. copies all 128 KB of O_BUF back and compares every byte: the job's outputs, the stride gaps, and
   everything outside the job, which must still be the sentinel

It also checks VERSION and CONFIG, a rejected start (K = 4 sets ERROR), and the CYCLES and TILES
registers (the simulation gives G·F·K + 38). It ends with a soft reset in the middle of a job
followed by a rerun.

Files:
- `../driver/tpu.h`, `../driver/tpu.c`: the driver (registers, CDMA copies, buffer addresses)
- `tpu_core_board_test.c`: the test
- `tpu_core_jobs.h`: the job data, generated; don't edit it. To regenerate it after changing the
  jobs, run from the repo root:
  ```
  .venv/Scripts/python.exe hw/tb/gen/gen_tpu_core_vectors.py
  .venv/Scripts/python.exe hw/tb/gen/gen_tpu_core_c_header.py
  ```

The driver uses the addresses in `docs/architecture/tpu_architecture.md` §8. If the Address Editor
changes, update the `TPU_*_BASE` defines at the top of `tpu.h`, or override them with `-D`.

## Running it (Vitis 2020.1)

**Create the platform and app (once)**
1. Open Vitis and choose a workspace outside the repo, for example `C:\vitis_ws\tpu`.
2. File → New → **Application Project** → Next.
3. **Create a new platform from hardware (XSA)** → Browse → the `.xsa` exported from Vivado (with
   bitstream). Next.
4. Application project name: `tpu_board_test`. Processor `ps7_cortexa9_0`. Next.
5. Domain: OS **standalone**, language **C**. Next.
6. Template: **Empty Application**. Finish.

**Add the sources, linked so edits in the repo show up in Vitis**
1. In the Explorer, expand `tpu_board_test` and right-click `src` → New → **Folder** → Advanced >> →
   **Link to alternate location** → Browse to `<repo>\sw\driver`. Finish.
2. Do the same for `<repo>\sw\tests`.
3. Right-click `tpu_board_test` → C/C++ Build Settings → ARM v7 gcc compiler → Directories → add
   both linked folders as include paths: `"${workspace_loc:/${ProjName}/src/driver}"` and
   `"${workspace_loc:/${ProjName}/src/tests}"`.
4. Build: right-click `tpu_board_test` → **Build Project**.

**Run it**
1. Set the ZedBoard boot jumpers to JTAG (MIO 2–6 all to GND). Connect both micro-USB cables (PROG
   and UART), then power on.
2. Open a serial terminal on the UART's COM port at **115200 8N1**. Vitis has one under
   Window → Show View → Vitis → Vitis Serial Terminal, or use PuTTY.
3. Right-click `tpu_board_test` → Run As → **Launch on Hardware (Single Application Debug)**. This
   programs the bitstream, runs `ps7_init` and starts the app.

**Expected output** (cycle counts and times will vary a little):
```
tpu board test
version 0x00010000, config 0x00000808 (array 8 x 8)
bad start (k = 4)
  rejected, error bit set and cleared
job 0: one tile (g 1, k 8, f 1)
  46 cycles (ideal 8, overhead 38), 1 tiles, ...
  o_buf ok (8 output words, 128 KB read back in ... us)
...
soft reset during a job, then rerun
  o_buf ok (56 output words, ...)

ALL PASSED (7 jobs)
```

**If it fails**
- Version is not `0x00010000`: the app is running against the wrong bitstream or addresses.
  Re-export the XSA with the bitstream included, then update the platform (right-click the platform
  → Update Hardware Specification).
- `cdma error`: one of the buffers or DDR isn't mapped in the CDMA's address space in the Address
  Editor.
- `timeout`: the core never finished. Check that tpu_core's clock and reset are connected in the
  block design.
- Wrong O_BUF bytes: send the full log. The first wrong word and byte point to the part that broke.
