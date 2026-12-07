# INT8 TPU-Style DNN Accelerator on the ZedBoard

CprE 487/587 Group 3 final project (Layne Bennett & Sumedh Singh).

- **Plan:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Proposal:** [docs/proposal/](docs/proposal/)
- **References and published comparison numbers:** [docs/references.md](docs/references.md)

| Area | What lives there |
|---|---|
| [hw/](hw/README.md) | VHDL accelerator, testbenches, constraints, Vivado scripts |
| [sw/](sw/README.md) | ARM-side driver, INT8 software reference, apps, benchmark harness |
| [model/](model/README.md) | Class CNN and MobileNetV2: quantization, weight export, golden data |
| [bench/](bench/README.md) | Benchmark logs, Vivado reports, plots |
| `report/`, `slides/` | Final deliverables |
| `third_party/` | Git-ignored external repos (MobileNet-V2-inference-HLS) |
| `cpre-487-587-lab7-main/` | Original lab 7 template, kept unchanged |

Reproduction steps will be added here as each phase is completed.
