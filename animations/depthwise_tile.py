"""Manim (Community Edition) animation of a depthwise 3x3 layer on the 8x8 array (proposal: tpu_architecture.md §13).

Scene:
    DepthwiseJob  a toy 3x8x8 -> 3x8x8 depthwise layer (stride 1, zp padding), clock by clock, in the same
                  layout as LayerJob: the input channel being fed with its padding ring, the per-channel 3x3
                  kernels, the window_fetch block (3 A_BUF words -> 8 lanes), the block-diagonal in_b word,
                  the array with per-PE tap counts, and all 192 output cells

Each tile is the usual 8 pixels x 8 channels, but K = 72 beats = 8 channels x 9 taps. During channel c's
9 beats only column c gets a nonzero weight, so only column c accumulates.

Render (see animations/README.md):
    manim -pql depthwise_tile.py DepthwiseJob     # quick 480p preview
    manim -pqh depthwise_tile.py DepthwiseJob     # 1080p
"""
from manim import *

N = 8           # array rows / columns
H, W, C = 3, 8, 8   # toy layer: 3 rows x 8 pixels x 8 channels (W = 8: every output row is one pixel group)
TAPS = 9
K = C * TAPS    # beats per tile (one channel group: 8 channels x 9 taps)

A_COL = BLUE_C      # activations
W_COL = ORANGE      # weights
ACT_COL = BLUE_E    # PE accumulating
DONE_COL = GREEN_C  # finished results
IDLE_COL = GREY_E
PAD_COL = PURPLE_B  # zero-point padding
HOT = YELLOW

SLOW = 0.3      # seconds per clock for the first tile and the final drain
FAST = 0.06     # seconds per clock in between


def lane_source(yo, k, i):
    """Input pixel (y, x) that in_a lane i carries on beat k of output row yo, and whether it is padding.

    Computed the way window_fetch does it: 3 A_BUF words (xw-1, xw, xw+1 with xw = 0) of input row
    y = yo + dy - 1, then lane i = window[i + dx + 7]."""
    c, tap = divmod(k, TAPS)
    dy, dx = divmod(tap, 3)
    y = yo + dy - 1
    widx = i + dx + 7               # position in the 24-byte window
    x = (0 - 1) * 8 + widx          # the window starts at word xw - 1 = -1, i.e. x = -8
    pad = not (0 <= y < H and 0 <= x < W)
    return y, x, pad, widx


def _check():
    #the window_fetch selection must be plain 3x3 indexing with padding
    for yo in range(H):
        for k in range(K):
            dy, dx = divmod(k % TAPS, 3)
            for i in range(N):
                y, x, pad, _ = lane_source(yo, k, i)
                assert (y, x) == (yo + dy - 1, i + dx - 1)
                assert pad == (not (0 <= yo + dy - 1 < H and 0 <= i + dx - 1 < W))


_check()


class DepthwiseJob(Scene):
    def construct(self):
        G = H                       # one pixel group per output row
        T = G                       # tiles (one channel group)
        IDLE = (IDLE_COL, 0.35)

        title = Text("A depthwise 3×3 layer on the 8×8 array", font_size=28).to_edge(UP, buff=0.2)
        sub = Text(f"input 3×8×8 → output 3×8×8, stride 1    ·    {T} tiles × {K} beats "
                   f"(8 channels × 9 taps)", font_size=17, color=GREY_B).next_to(title, DOWN, buff=0.1)

        # ---- left: the input channel being fed, with its zero-point ring ----
        IC = 0.27
        in_grid = [[Square(IC).set_stroke(GREY_B, 0.8) for _ in range(W + 2)] for _ in range(H + 2)]
        in_rows = VGroup(*[VGroup(*r).arrange(RIGHT, buff=0.03) for r in in_grid]).arrange(DOWN, buff=0.03)
        in_rows.move_to([-5.35, 1.75, 0])

        def in_cell(y, x):          # image coordinates, -1 .. H / -1 .. W
            return in_grid[y + 1][x + 1]

        def is_pad(y, x):
            return not (0 <= y < H and 0 <= x < W)

        for y in range(-1, H + 1):
            for x in range(-1, W + 1):
                in_cell(y, x).set_fill(PAD_COL, 0.25) if is_pad(y, x) else in_cell(y, x).set_fill(*IDLE)
        in_lab = Text("input channel 0", font_size=14).next_to(in_rows, UP, buff=0.1)
        in_lab_pos = in_lab.get_center()

        # channel strip: which input channel is being fed
        ch_cells = VGroup(*[Square(0.27).set_stroke(GREY_B, 0.6).set_fill(*IDLE) for _ in range(C)]) \
            .arrange(RIGHT, buff=0.06).next_to(in_rows, DOWN, buff=0.42)
        ch_nums = VGroup(*[Text(str(c), font_size=11, color=GREY_B).move_to(ch_cells[c]) for c in range(C)])
        ch_lab = Text("input channel c", font_size=13, color=GREY_B).next_to(ch_cells, UP, buff=0.07)

        # the 8 per-channel 3x3 kernels
        KC = 0.15
        kern = [[Square(KC).set_stroke(GREY_B, 0.5).set_fill(*IDLE) for _ in range(TAPS)] for _ in range(C)]
        kgroups = VGroup(*[VGroup(*kern[c]).arrange_in_grid(rows=3, cols=3, buff=0.02) for c in range(C)])
        kgroups.arrange_in_grid(rows=2, cols=4, buff=(0.22, 0.28)).next_to(ch_cells, DOWN, buff=0.5)
        k_nums = VGroup(*[Text(f"ch {c}", font_size=10, color=W_COL).next_to(kgroups[c], DOWN, buff=0.05)
                          for c in range(C)])
        k_lab = Text("3×3 kernels, one per channel", font_size=13, color=GREY_B).next_to(kgroups, UP, buff=0.08)

        # ---- the array, with in_a lanes on the left and the in_b word on top ----
        P = 0.44
        org = np.array([0.8, 1.1, 0.0])

        def pos(i, j):
            return org + RIGHT * j * P + DOWN * i * P

        pes = [[Square(P * 0.9).set_stroke(GREY_B, 1).set_fill(*IDLE).move_to(pos(i, j)) for j in range(N)]
               for i in range(N)]
        cnt = [[Text("0", font_size=12, color=GREY_B).move_to(pos(i, j)) for j in range(N)] for i in range(N)]
        col_h = VGroup(*[Text(f"ch {j}", font_size=11, color=W_COL).move_to(pos(0, j) + UP * P * 0.85)
                         for j in range(N)])
        row_pos = [pos(i, 0) + LEFT * P * 1.15 for i in range(N)]
        row_h = [Text(f"x {i}", font_size=11, color=A_COL).move_to(row_pos[i]) for i in range(N)]
        arr_lab = Text("8×8 array (taps done per PE)", font_size=14, color=GREY_B) \
            .next_to(pes[N - 1][3], DOWN, buff=0.22).set_x(pos(0, 3.5)[0])

        LA = 0.26
        a_pos = [pos(i, 0) + LEFT * P * 2.35 for i in range(N)]
        a_cells = [Square(LA).set_stroke(GREY_B, 0.6).set_fill(*IDLE).move_to(a_pos[i]) for i in range(N)]
        a_txt = [Text("", font_size=10).move_to(a_pos[i]) for i in range(N)]
        a_lab = Text("in_a", font_size=13, color=A_COL).next_to(a_cells[0], UP, buff=0.1)

        b_pos = [pos(0, j) + UP * P * 1.85 for j in range(N)]
        b_cells = [Square(LA).set_stroke(GREY_B, 0.6).set_fill(*IDLE).move_to(b_pos[j]) for j in range(N)]
        b_txt = [Text("", font_size=11).move_to(b_pos[j]) for j in range(N)]
        b_lab = Text("in_b (W word)", font_size=13, color=W_COL).next_to(b_cells[0], LEFT, buff=0.15)

        # ---- middle: window_fetch, 3 A_BUF words of one input row ----
        WC = 0.105
        win = [Square(WC).set_stroke(GREY_B, 0.4) for _ in range(24)]
        words = VGroup(*[VGroup(*win[w * 8:(w + 1) * 8]).arrange(RIGHT, buff=0.012) for w in range(3)]) \
            .arrange(RIGHT, buff=0.07).move_to([-2.25, 2.3, 0])
        for widx in range(24):
            x = widx - 8
            win[widx].set_fill(PAD_COL, 0.25) if not 0 <= x < W else win[widx].set_fill(*IDLE)
        w_labs = VGroup(*[Text(s, font_size=10, color=GREY_B).next_to(words[w], DOWN, buff=0.06)
                          for w, s in enumerate(["word xw−1", "word xw", "word xw+1"])])
        wf_lab = Text("window_fetch: 3 A_BUF words of row y", font_size=13).next_to(words, UP, buff=0.12)
        wf_lab_pos = wf_lab.get_center()
        sel = SurroundingRectangle(VGroup(*win[7:15]), color=HOT, buff=0.025, stroke_width=2)

        # formula panel
        panel_org = np.array([-3.65, 1.15, 0])
        panel = [Text(" ", font_size=14).move_to(panel_org, aligned_edge=LEFT) for _ in range(5)]

        # ---- right: output 3 rows x 8 pixels x 8 channels ----
        oc = [[Square(0.1).set_stroke(GREY_B, 0.4).set_fill(*IDLE) for _ in range(C)] for _ in range(G * N)]
        orows = VGroup(*[VGroup(*oc[p]).arrange(RIGHT, buff=0.025) for p in range(G * N)]).arrange(DOWN, buff=0.025)
        for g in range(1, G):
            orows[g * N:].shift(DOWN * 0.14)
        orows.move_to([5.75, 0.05, 0])
        o_lab = Text("output 3×8×8", font_size=16).next_to(orows, UP, buff=0.3)
        o_ch = Text("ch 0–7", font_size=11, color=W_COL).next_to(orows, UP, buff=0.06)
        o_px = VGroup(*[Text(f"y {g}", font_size=11, color=A_COL).next_to(orows[g * N], LEFT, buff=0.1)
                        for g in range(G)])

        def swatch(c, op, s):
            return VGroup(Square(0.14).set_stroke(GREY_B, 0.5).set_fill(c, op), Text(s, font_size=12)) \
                .arrange(RIGHT, buff=0.08)
        legend = VGroup(swatch(HOT, 0.9, "this beat"), swatch(PAD_COL, 0.6, "zp padding (ring)"),
                        swatch(ACT_COL, 0.85, "accumulating"), swatch(DONE_COL, 0.9, "output written")) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(orows, DOWN, buff=0.3)

        status = Text(" ", font_size=18).to_edge(DOWN, buff=0.25)

        def caption(s, color=WHITE):
            return Text(s, font_size=18, color=color).to_edge(DOWN, buff=0.25)

        # ---- intro ----
        self.play(Write(title), FadeIn(sub), run_time=1.2)
        self.add(status)
        cap = caption("Depthwise: output channel c uses only input channel c, with its own 3×3 kernel")
        self.play(FadeIn(in_rows), FadeIn(in_lab), FadeIn(ch_cells), FadeIn(ch_nums), FadeIn(ch_lab),
                  FadeIn(kgroups), FadeIn(k_nums), FadeIn(k_lab), FadeTransform(status, cap), run_time=1.2)
        status = cap
        self.wait(1.5)

        cap = caption("Same tile as a 1×1 conv: 8 pixels × 8 channels.  K = 72 beats: channel 0's 9 taps, "
                      "then channel 1's, ...")
        self.play(FadeIn(VGroup(*[p for r in pes for p in r])), FadeIn(VGroup(*[c for r in cnt for c in r])),
                  FadeIn(col_h), FadeIn(VGroup(*row_h)), FadeIn(arr_lab),
                  FadeIn(VGroup(*a_cells)), FadeIn(a_lab), FadeIn(VGroup(*b_cells)), FadeIn(b_lab),
                  FadeTransform(status, cap), run_time=1.2)
        status = cap
        self.wait(1.8)

        cap = caption("window_fetch reads 3 A_BUF words per tap row; each beat takes 8 neighbours, "
                      "and pixels outside the image read as zp")
        self.play(FadeIn(words), FadeIn(w_labs), FadeIn(wf_lab), Create(sel),
                  FadeIn(orows), FadeIn(o_lab), FadeIn(o_ch), FadeIn(o_px), FadeIn(legend),
                  FadeTransform(status, cap), run_time=1.2)
        status = cap
        self.wait(1.8)
        self.add(*panel, *a_txt, *b_txt)

        # ---- clock by clock ----
        state = {}

        def paint(anims, mob, color, op):
            if state.get(id(mob)) != (color, op):
                state[id(mob)] = (color, op)
                anims.append(mob.animate.set_fill(color, op))

        texts = {}

        def retext(mob, center, s, size, color, left=False):
            if texts.get(id(mob)) != (s, color):
                texts[id(mob)] = (s, color)
                t = Text(s, font_size=size, color=color, line_spacing=0.7)
                mob.become(t.move_to(center, aligned_edge=LEFT) if left else t.move_to(center))

        end_t = T * K + 2 * N
        fast_tag = Text("▶▶ faster", font_size=16, color=GREY_B).next_to(arr_lab, DOWN, buff=0.12)
        showing_fast = False

        for t in range(end_t + 1):
            anims = []
            n0, k0 = divmod(t, K)
            feeding = n0 < T
            g0 = n0 if feeding else -1
            c0, tap0 = divmod(k0, TAPS) if feeding else (-1, -1)
            dy0, dx0 = divmod(tap0, 3) if feeding else (-1, -1)
            yin = g0 + dy0 - 1

            # input channel image: the 3 rows the tile reads, the window row, and the 8 lanes of this beat
            picked = set()
            if feeding:
                for i in range(N):
                    y, x, _, _ = lane_source(g0, k0, i)
                    picked.add((y, x))
            for y in range(-1, H + 1):
                for x in range(-1, W + 1):
                    pad = is_pad(y, x)
                    if (y, x) in picked:
                        paint(anims, in_cell(y, x), *((PAD_COL, 0.95) if pad else (HOT, 0.95)))
                    elif feeding and y == yin:
                        paint(anims, in_cell(y, x), *((PAD_COL, 0.5) if pad else (A_COL, 0.75)))
                    elif feeding and g0 - 1 <= y <= g0 + 1:
                        paint(anims, in_cell(y, x), *((PAD_COL, 0.35) if pad else (A_COL, 0.35)))
                    else:
                        paint(anims, in_cell(y, x), *((PAD_COL, 0.2) if pad else IDLE))
            retext(in_lab, in_lab_pos, f"input channel {c0}" if feeding else "input channel c", 14, WHITE)

            for c in range(C):
                if feeding and c == c0:
                    paint(anims, ch_cells[c], HOT, 0.95)
                elif feeding and c < c0:
                    paint(anims, ch_cells[c], A_COL, 0.5)
                else:
                    paint(anims, ch_cells[c], *IDLE)
            for c in range(C):
                for tp in range(TAPS):
                    if feeding and c == c0:
                        paint(anims, kern[c][tp], *((HOT, 0.95) if tp == tap0 else
                                                    (W_COL, 0.85) if tp < tap0 else (W_COL, 0.35)))
                    elif feeding and c < c0:
                        paint(anims, kern[c][tp], W_COL, 0.2)
                    else:
                        paint(anims, kern[c][tp], *IDLE)

            # window_fetch: which input row is loaded, and the 8 lanes this beat takes
            row_out = feeding and not 0 <= yin < H
            for widx in range(24):
                x = widx - 8
                pad = row_out or not 0 <= x < W
                if feeding and dx0 + 7 <= widx < dx0 + 15:
                    paint(anims, win[widx], *((PAD_COL, 0.95) if pad else (HOT, 0.95)))
                elif feeding:
                    paint(anims, win[widx], *((PAD_COL, 0.4) if pad else (A_COL, 0.7)))
                else:
                    paint(anims, win[widx], *((PAD_COL, 0.2) if not 0 <= x < W else IDLE))
            if feeding:
                tgt = VGroup(*win[dx0 + 7:dx0 + 15])
                anims.append(sel.animate.move_to(tgt.get_center()))
                wl = (f"window_fetch: 3 A_BUF words of row y = {yin}" if 0 <= yin < H else
                      f"window_fetch: row y = {yin} is outside → all zp")
            else:
                wl = "window_fetch: 3 A_BUF words of row y"
            retext(wf_lab, wf_lab_pos, wl, 13, WHITE)

            # in_a lanes and the block-diagonal in_b word
            for i in range(N):
                if feeding:
                    y, x, pad, _ = lane_source(g0, k0, i)
                    paint(anims, a_cells[i], *((PAD_COL, 0.9) if pad else (HOT, 0.9)))
                    retext(a_txt[i], a_pos[i], "zp" if pad else f"{y},{x}", 9, WHITE if pad else BLACK)
                else:
                    paint(anims, a_cells[i], *IDLE)
                    retext(a_txt[i], a_pos[i], "", 9, WHITE)
            for j in range(N):
                if feeding and j == c0:
                    paint(anims, b_cells[j], HOT, 0.95)
                    retext(b_txt[j], b_pos[j], "w", 12, BLACK)
                elif feeding:
                    paint(anims, b_cells[j], IDLE_COL, 0.6)
                    retext(b_txt[j], b_pos[j], "0", 11, GREY_B)
                else:
                    paint(anims, b_cells[j], *IDLE)
                    retext(b_txt[j], b_pos[j], "", 11, GREY_B)

            # formula panel
            if feeding:
                lines = [(f"k = 9·{c0} + 3·{dy0} + {dx0} = {k0}", WHITE),
                         (f"in_a[i] = window[i + {dx0 + 7}]", A_COL),
                         (f"in_b: byte {c0} = w{c0}[{dy0}][{dx0}], rest 0", W_COL),
                         (f"→ only column {c0} accumulates", ACT_COL),
                         ("   (8 of 64 PEs useful)", GREY_B)]
            else:
                lines = [(" ", WHITE)] * 5
            for li, (s, col) in enumerate(lines):
                retext(panel[li], panel_org + DOWN * 0.32 * li, s, 13, col, left=True)

            # PEs: with the array's skew, PE(i, j) sees beat t - i - j
            for i in range(N):
                for j in range(N):
                    mm = t - i - j
                    if mm < 0:
                        paint(anims, pes[i][j], *IDLE)
                        retext(cnt[i][j], pos(i, j), "0", 12, GREY_B)
                    elif mm < T * K:
                        k = mm % K
                        ch, tp = divmod(k, TAPS)
                        done_taps = tp + 1 if ch == j else (TAPS if ch > j else 0)
                        if k == 0 and mm > 0:      # previous tile's sum handed to the column collect
                            paint(anims, pes[i][j], HOT, 0.9)
                        elif ch == j:
                            paint(anims, pes[i][j], ACT_COL, 0.9)
                        elif ch > j:
                            paint(anims, pes[i][j], ACT_COL, 0.4)   # holding its finished sum, adding w = 0
                        else:
                            paint(anims, pes[i][j], IDLE_COL, 0.55)  # waiting, adding w = 0
                        retext(cnt[i][j], pos(i, j), str(done_taps), 12, WHITE if ch == j else GREY_B)
                    elif mm == T * K:
                        paint(anims, pes[i][j], HOT, 0.9)
                        retext(cnt[i][j], pos(i, j), str(TAPS), 12, WHITE)
                    else:
                        paint(anims, pes[i][j], DONE_COL, 0.45)

            # outputs: pixel row i of tile g leaves the deskew at clock (g + 1)·K + i + N
            for p in range(G * N):
                g, i = divmod(p, N)
                leave = (g + 1) * K + i + N
                for c in range(C):
                    if t == leave:
                        paint(anims, oc[p][c], HOT, 0.95)
                    elif t > leave:
                        paint(anims, oc[p][c], DONE_COL, 0.9)
                    elif g == g0 and c <= c0:
                        paint(anims, oc[p][c], ACT_COL, 0.75)
                    elif g == g0:
                        paint(anims, oc[p][c], ACT_COL, 0.3)
                    else:
                        paint(anims, oc[p][c], *IDLE)

            if feeding:
                s = (f"clock {t}    tile {n0 + 1} of {T}: output row y = {g0}, x 0–7  ·  "
                     f"channel {c0}, tap (dy={dy0}, dx={dx0}),  beat k = {k0}")
            elif t < end_t:
                s = f"clock {t}    all beats in; the last tile is draining"
            else:
                s = (f"done: {G * N * C} outputs in {t} clocks.  Each beat only 1 of 8 columns does useful work "
                     f"→ 1/8 of a 1×1 layer's speed")
            status.become(Text(s, font_size=17, color=DONE_COL if t == end_t else WHITE).to_edge(DOWN, buff=0.25))

            fast = K + 2 * N + 2 < t < end_t - 2 * N - 2
            if fast != showing_fast:
                (self.add if fast else self.remove)(fast_tag)
                showing_fast = fast
            rt = FAST if fast else SLOW
            if anims:
                self.play(*anims, run_time=rt, rate_func=smooth)
            else:
                self.wait(rt)

        self.wait(3)
