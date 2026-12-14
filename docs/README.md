# docs/

- `architecture/tpu_architecture.md`: **the main design document**: which layers run where, data
  layouts, tiling, the hardware blocks, block design, register map (§7), memory map (§8), the
  per-layer plan, the depthwise design (§13) and the results measured on the board.
- `architecture/`: the other design notes: `mac_selection.md` (PE choice), `systolic_array.md`,
  `requant.md`, `dataflow_comparison.md`, and draw.io diagrams.
- `research/model_selection.md`: why MobileNet V1 (Coral's TF2 INT8 model).
- `references.md`: links and published numbers used for comparisons (Coral, CPUs, TPU v1).
- `proposal/`: the project proposal.
