# sw/tests — test data

`tpu_core_jobs.h` holds the 7 jobs `tpu_core_tb` checks in simulation, as C arrays: A/W/P data and
the expected O_BUF words for each job. It is generated, so don't edit it. To regenerate it after
changing the jobs, run from the repo root:
```
.venv/Scripts/python.exe hw/tb/gen/gen_tpu_core_vectors.py
.venv/Scripts/python.exe hw/tb/gen/gen_tpu_core_c_header.py
```

The tests that use it live in `software_testing/src/tpu_tests.cpp` and run with the lab Vitis
harness. See the "TPU tests" section of `software_testing/README.md`.
