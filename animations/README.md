# Animations

Manim (Community Edition) videos of the 8×8 systolic array, in the style of 3Blue1Brown.

**The finished videos are in [`videos/`](videos/):** `LayerJob.mp4` (a 1×1 layer) and
`DepthwiseJob.mp4` (a depthwise layer), both 1080p60. The rest of this page is only needed to
render them again.

| scene | shows |
|---|---|
| `TilePass` | one tile, clock by clock: skewed activations and weights, the diagonal wave of beats, each PE handing its sum to the column collect, and pixel rows leaving one per clock |
| `LayerTiles` | a toy 1×1 conv layer (4×6×8 → 4×6×16) run as 6 back-to-back tiles, with input pixels, weights and every output channel cell lighting up |
| `LayerJob` | the same toy layer (4×6×K → 4×6×16) clock by clock, like the interactive version: input pixels, the input channel being fed, the 16×K weight grid, the array with row/column headers and per-PE beat counts, and all 384 output cells |
| `DepthwiseJob` (`depthwise_tile.py`) | the depthwise mode (`docs/architecture/tpu_architecture.md` §13) on a toy 3×8×8 → 3×8×8 layer, clock by clock in the `LayerJob` layout: the input channel with its zp padding ring, the per-channel 3×3 kernels, `window_fetch` picking 8 lanes out of 3 A_BUF words, the block-diagonal `in_b` word, the array with per-PE tap counts (only column *c* accumulates during channel *c*'s 9 beats), and all 192 output cells |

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

For the depthwise scene:

```powershell
..\.venv\Scripts\manim.exe -pqh depthwise_tile.py DepthwiseJob
```

It has about 230 clocks (3 tiles × 72 beats), so it renders much more slowly than the other scenes: several minutes at 480p, longer at 1080p. The first tile plays clock by clock, the middle speeds up, and the last tile's drain slows down again.

Videos are written to `animations/media/videos/<file name>/<quality>/`. The `media/` folder (Manim's
cache and partial clips) is ignored by git; copy a finished video into `videos/` to keep it.

To change the beats per tile, edit the constants at the top of `systolic_tile.py`: `K` for `TilePass`, `LAYER_K` for `LayerJob` (try 16 or 32; the video gets longer).
