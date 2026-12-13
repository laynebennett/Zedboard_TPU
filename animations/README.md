# Animations

Manim (Community Edition) videos of the 8×8 systolic array, in the style of 3Blue1Brown.

| scene | shows |
|---|---|
| `TilePass` | one tile, clock by clock: skewed activations and weights, the diagonal wave of beats, each PE handing its sum to the column collect, and pixel rows leaving one per clock |
| `LayerTiles` | a toy 1×1 conv layer (4×6×8 → 4×6×16) run as 6 back-to-back tiles, with input pixels, weights and every output channel cell lighting up |
| `LayerJob` | the same toy layer (4×6×K → 4×6×16) clock by clock, like the interactive version: input pixels, the input channel being fed, the 16×K weight grid, the array with row/column headers and per-PE beat counts, and all 384 output cells |

## Setup (once)

Manim needs Python 3.9+ and FFmpeg. From the repo root in PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install manim
```

`pip install manim` pulls in its own FFmpeg bindings, so no separate FFmpeg install is needed on recent versions. LaTeX isn't needed: the scenes only use `Text`.

## Render

```powershell
cd animations
..\.venv\Scripts\manim.exe -pql systolic_tile.py TilePass
```

- `-p` opens the video when it's done, `-ql` is a quick 480p preview.
- Use `-qh` for 1080p or `-qk` for 4K once it looks right.
- Swap `TilePass` for `LayerTiles` or `LayerJob` for the other scenes, or use `-a` to render all three.

Videos are written to `animations/media/videos/systolic_tile/<quality>/`. The `media/` folder is ignored by git.

To change the beats per tile, edit the constants at the top of `systolic_tile.py`: `K` for `TilePass`, `LAYER_K` for `LayerJob` (try 16 or 32; the video gets longer).
