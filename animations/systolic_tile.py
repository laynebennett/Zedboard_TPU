"""Manim (Community Edition) animations of our 8x8 output-stationary systolic array.

Scenes:
    TilePass    one tile, clock by clock: skewed inputs, the diagonal wave, results draining
    LayerTiles  a toy 1x1 conv layer (4x6 pixels, 16 output channels) run as 6 back-to-back tiles
    LayerJob    the same toy layer (4x6xK -> 4x6x16) clock by clock: input pixels, the channel being fed,
                the 16xK weight grid, the array with per-PE beat counts, and all 384 output cells

Render (see animations/README.md):
    manim -pql systolic_tile.py TilePass      # quick 480p preview
    manim -pqh systolic_tile.py LayerTiles    # 1080p
"""
from manim import *

N = 8          # array rows / columns
K = 8          # beats per tile (input channels) for TilePass
LAYER_K = 8    # input channels of the LayerJob toy layer (= beats per tile); try 16 or 32
CELL = 0.55    # PE pitch in scene units

A_COL = BLUE_C      # activations (move right)
W_COL = ORANGE      # weights (move down)
ACT_COL = BLUE_E    # PE accumulating
DONE_COL = GREEN_C  # finished results
IDLE_COL = GREY_E


class TilePass(Scene):
    def construct(self):
        title = Text("One tile through the 8×8 output-stationary array", font_size=30).to_edge(UP, buff=0.25)
        self.play(Write(title), run_time=1.2)

        center = np.array([0.9, -0.55, 0.0])
        origin = center + LEFT * 3.5 * CELL + UP * 3.5 * CELL

        def pos(i, j):
            return origin + RIGHT * j * CELL + DOWN * i * CELL

        # PE grid with a beat counter in each cell
        pes = [[Square(CELL * 0.92).set_stroke(GREY_B, 1.5).set_fill(IDLE_COL, 0.35).move_to(pos(i, j))
                for j in range(N)] for i in range(N)]
        counts = [[Text("0", font_size=14, color=GREY_B).move_to(pos(i, j)) for j in range(N)] for i in range(N)]
        grid = VGroup(*[p for row in pes for p in row])
        row_labels = VGroup(*[Text(f"px {i}", font_size=16, color=A_COL).next_to(pes[i][N - 1], RIGHT, buff=0.15)
                              for i in range(N)])

        # column collect + deskew boxes under each column
        collect_y = pos(N - 1, 0)[1] - CELL * 1.25
        boxes = [Rectangle(width=CELL * 0.92, height=CELL * 0.7).set_stroke(GREY_B, 1.5)
                 .move_to([pos(0, j)[0], collect_y, 0]) for j in range(N)]
        box_labels = VGroup(*[Text(f"ch {j}", font_size=12, color=W_COL).next_to(boxes[j], DOWN, buff=0.06)
                              for j in range(N)])
        collect_label = Text("column collect\n+ deskew", font_size=14, color=GREY_B, line_spacing=0.8) \
            .next_to(boxes[0], LEFT, buff=0.25)

        self.play(Create(grid), run_time=1.5)
        self.play(FadeIn(VGroup(*[c for row in counts for c in row])), FadeIn(row_labels),
                  *[Create(b) for b in boxes], FadeIn(box_labels), FadeIn(collect_label))

        legend = VGroup(
            VGroup(Dot(radius=0.08, color=A_COL), Text("activation x[pixel][k]  →", font_size=16)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(radius=0.08, color=W_COL), Text("weight w[k][channel]  ↓", font_size=16)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(radius=0.08, color=DONE_COL), Text("finished sum", font_size=16)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_corner(UR, buff=0.4).shift(DOWN * 0.5)
        clock = Text("clock 0", font_size=24).next_to(legend, DOWN, buff=0.35, aligned_edge=LEFT)
        note = Text(f"K = {K} beats per tile", font_size=16, color=GREY_B).next_to(clock, DOWN, buff=0.12, aligned_edge=LEFT)
        self.play(FadeIn(legend), FadeIn(clock), FadeIn(note))

        a_off = UL * 0.13
        w_off = DR * 0.13

        def a_pos(i, k, t):
            return pos(i, t - k - i) + a_off

        def w_pos(k, j, t):
            return pos(t - k - j, j) + w_off

        # every operand token exists from the start, waiting in its skew queue
        a_tok = {(i, k): Dot(radius=0.07, color=A_COL).move_to(a_pos(i, k, 0)) for i in range(N) for k in range(K)}
        w_tok = {(k, j): Dot(radius=0.07, color=W_COL).move_to(w_pos(k, j, 0)) for k in range(K) for j in range(N)}
        self.add(*a_tok.values(), *w_tok.values())
        self.add_foreground_mobjects(title)
        self.wait(0.5)

        out_rows = VGroup()
        waiting = {}  # (i, j) -> result dot sitting in a collect box
        last_t = K + 2 * (N - 1) + 1

        for t in range(1, last_t + 1):
            anims = []
            new_clock = Text(f"clock {t}", font_size=24).move_to(clock, aligned_edge=LEFT)
            clock.become(new_clock)

            for (i, k), d in list(a_tok.items()):
                j = t - k - i
                if j >= N:
                    anims.append(d.animate.move_to(a_pos(i, k, t)).set_opacity(0))
                    del a_tok[(i, k)]
                else:
                    anims.append(d.animate.move_to(a_pos(i, k, t)))
            for (k, j), d in list(w_tok.items()):
                i = t - k - j
                if i >= N:
                    anims.append(d.animate.move_to(w_pos(k, j, t)).set_opacity(0))
                    del w_tok[(k, j)]
                else:
                    anims.append(d.animate.move_to(w_pos(k, j, t)))

            for i in range(N):
                for j in range(N):
                    m = t - i - j          # beat index arriving at PE(i, j) this clock
                    n = min(K, max(0, m + 1))
                    if 0 <= m < K:
                        anims.append(pes[i][j].animate.set_fill(ACT_COL, 0.8))
                        new_c = Text(str(n), font_size=14, color=WHITE).move_to(pos(i, j))
                        counts[i][j].become(new_c)
                    elif m == K:           # sum complete: hand it straight to the column collect
                        anims.append(pes[i][j].animate.set_fill(DONE_COL, 0.45))
                        r = Dot(radius=0.05, color=DONE_COL).move_to(pos(i, j))
                        self.add(r)
                        if j < N - 1:  # the last column's result leaves for the output row this same clock
                            target = boxes[j].get_center() + RIGHT * (i - 3.5) * 0.055
                            anims.append(r.animate.move_to(target))
                        waiting[(i, j)] = r

            # deskew: a pixel row leaves once its last column (j = 7) has delivered
            i_out = t - K - (N - 1)
            if 0 <= i_out < N:
                row_sq = VGroup(*[Square(0.16).set_fill(DONE_COL, 0.9).set_stroke(WHITE, 0.5) for _ in range(N)]) \
                    .arrange(RIGHT, buff=0.03)
                row_txt = Text(f"px {i_out}", font_size=14)
                row = VGroup(row_txt, row_sq).arrange(RIGHT, buff=0.12)
                if len(out_rows) == 0:
                    row.next_to(note, DOWN, buff=0.4, aligned_edge=LEFT)
                else:
                    row.next_to(out_rows[-1], DOWN, buff=0.08, aligned_edge=LEFT)
                for j in range(N):
                    d = waiting.pop((i_out, j))
                    anims.append(d.animate.move_to(row_sq[j].get_center()).set_opacity(0))
                anims.append(FadeIn(row, shift=RIGHT * 0.2))
                out_rows.add(row)

            if anims:
                self.play(*anims, run_time=0.55, rate_func=linear)
            else:
                self.wait(0.55)

        done = Text(f"64 results in {last_t} clocks. The next tile's beats start at clock {K}.",
                    font_size=20, color=DONE_COL).to_edge(DOWN, buff=0.15)
        self.play(Write(done))
        self.wait(2)


class LayerTiles(Scene):
    def construct(self):
        W, H, COUT, KL = 6, 4, 16, 8
        PX = W * H
        G, F = PX // 8, COUT // 8

        title = Text("A toy 1×1 conv layer as back-to-back tiles", font_size=30).to_edge(UP, buff=0.25)
        dims = Text("input 4×6×8  →  output 4×6×16      3 pixel groups × 2 filter groups = 6 tiles",
                    font_size=18, color=GREY_B).next_to(title, DOWN, buff=0.15)
        self.play(Write(title), FadeIn(dims))

        # input pixels (6 wide x 4 tall), numbered in flattened order
        in_cells = VGroup(*[Square(0.45).set_stroke(GREY_B, 1).set_fill(IDLE_COL, 0.4) for _ in range(PX)]) \
            .arrange_in_grid(rows=H, cols=W, buff=0.05).move_to([-5.0, 0.2, 0])
        in_nums = VGroup(*[Text(str(p), font_size=14).move_to(in_cells[p]) for p in range(PX)])
        in_lab = Text("input pixels", font_size=18).next_to(in_cells, UP, buff=0.2)

        # weights: 16 filters x K
        w_cells = VGroup(*[Square(0.14).set_stroke(GREY_B, 0.5).set_fill(IDLE_COL, 0.4) for _ in range(COUT * KL)]) \
            .arrange_in_grid(rows=COUT, cols=KL, buff=0.02).move_to([-2.3, 0.0, 0])
        w_lab = Text("weights\n16 filters × K", font_size=16, line_spacing=0.8).next_to(w_cells, UP, buff=0.2)

        # array icon
        arr = VGroup(*[Square(0.2).set_stroke(GREY_B, 0.8).set_fill(IDLE_COL, 0.4) for _ in range(64)]) \
            .arrange_in_grid(rows=8, cols=8, buff=0.03).move_to([0.6, 0.0, 0])
        arr_lab = Text("8×8 array", font_size=18).next_to(arr, UP, buff=0.2)

        # output: 24 pixel rows x 16 channel columns, gap between channel groups
        out_cells = [[Square(0.12).set_stroke(GREY_B, 0.4).set_fill(IDLE_COL, 0.4) for _ in range(COUT)] for _ in range(PX)]
        out_rows = VGroup()
        for p in range(PX):
            left = VGroup(*out_cells[p][:8]).arrange(RIGHT, buff=0.02)
            right = VGroup(*out_cells[p][8:]).arrange(RIGHT, buff=0.02)
            out_rows.add(VGroup(left, right).arrange(RIGHT, buff=0.12))
        out_rows.arrange(DOWN, buff=0.02)
        for g in range(1, G):
            for p in range(g * 8, PX):
                out_rows[p].shift(DOWN * 0.1)
        out_rows.move_to([4.3, -0.1, 0])
        out_lab = Text("output: 24 pixels × 16 channels", font_size=16).next_to(out_rows, UP, buff=0.2)
        ch_lab = VGroup(Text("ch 0–7", font_size=12, color=W_COL).next_to(out_rows[PX - 1][0], DOWN, buff=0.1),
                        Text("ch 8–15", font_size=12, color=W_COL).next_to(out_rows[PX - 1][1], DOWN, buff=0.1))

        self.play(FadeIn(in_cells), FadeIn(in_nums), FadeIn(in_lab),
                  FadeIn(w_cells), FadeIn(w_lab), FadeIn(arr), FadeIn(arr_lab),
                  FadeIn(out_rows), FadeIn(out_lab), FadeIn(ch_lab), run_time=1.5)

        caption = Text(" ", font_size=20).to_edge(DOWN, buff=0.3)
        self.add(caption)

        for n in range(G * F):
            g, f = n // F, n % F
            pix = range(g * 8, g * 8 + 8)
            fil = range(f * 8, f * 8 + 8)
            new_cap = Text(f"tile {n}: pixels {g*8}–{g*8+7}  ×  channels {f*8}–{f*8+7}   ({KL} beats)",
                           font_size=20).to_edge(DOWN, buff=0.3)

            hi = [in_cells[p].animate.set_fill(A_COL, 0.8) for p in pix]
            hi += [w_cells[r * KL + c].animate.set_fill(W_COL, 0.85) for r in fil for c in range(KL)]
            hi += [out_cells[p][c].animate.set_fill(ACT_COL, 0.6) for p in pix for c in fil]
            self.play(FadeTransform(caption, new_cap), *hi, run_time=0.6)
            caption = new_cap

            # K beats: the array pulses while the tile accumulates
            self.play(arr.animate.set_fill(ACT_COL, 0.9), run_time=0.35)
            self.play(arr.animate.set_fill(IDLE_COL, 0.4), run_time=0.35)

            # drain: one pixel row per clock, all 8 of its channels at once
            for p in pix:
                self.play(*[out_cells[p][c].animate.set_fill(DONE_COL, 0.95) for c in fil], run_time=0.12)

            lo = [in_cells[p].animate.set_fill(IDLE_COL, 0.4) for p in pix]
            lo += [w_cells[r * KL + c].animate.set_fill(IDLE_COL, 0.4) for r in fil for c in range(KL)]
            self.play(*lo, run_time=0.3)

        end = Text("Layer 3 is the same pattern: 1,568 pixel groups × 8 filter groups = 12,544 tiles",
                   font_size=20, color=DONE_COL).to_edge(DOWN, buff=0.3)
        self.play(FadeTransform(caption, end))
        self.wait(2)


class LayerJob(Scene):
    def construct(self):
        K = LAYER_K
        W, H, COUT = 6, 4, 16
        PX = W * H
        G, F = PX // N, COUT // N
        T = G * F
        HOT = YELLOW
        IDLE = (IDLE_COL, 0.35)

        title = Text(f"A 4×6×{K} → 4×6×16 layer on the 8×8 array", font_size=28).to_edge(UP, buff=0.2)
        sub = Text(f"{G} pixel groups × {F} filter groups = {T} tiles, {K} beats each",
                   font_size=17, color=GREY_B).next_to(title, DOWN, buff=0.1)

        # input pixels, numbered in flattened order
        in_cells = VGroup(*[Square(0.36).set_stroke(GREY_B, 1).set_fill(*IDLE) for _ in range(PX)]) \
            .arrange_in_grid(rows=H, cols=W, buff=0.04).move_to([-5.3, 1.45, 0])
        in_nums = VGroup(*[Text(str(p), font_size=13).move_to(in_cells[p]) for p in range(PX)])
        in_lab = Text("input pixels (4×6)", font_size=16).next_to(in_cells, UP, buff=0.12)

        # channel strip: which input channel k is entering the array this clock
        cw = min(0.26, 2.3 / K)
        ch_cells = VGroup(*[Square(cw * 0.85).set_stroke(GREY_B, 0.6).set_fill(*IDLE) for _ in range(K)]) \
            .arrange(RIGHT, buff=cw * 0.15).next_to(in_cells, DOWN, buff=0.45)
        ch_lab = Text("input channel k", font_size=14, color=GREY_B).next_to(ch_cells, UP, buff=0.08)

        # weights: 16 filters (rows) x K channels (columns), split into the two filter groups
        w_cells = [[Rectangle(width=cw * 0.85, height=0.11).set_stroke(GREY_B, 0.5).set_fill(*IDLE)
                    for _ in range(K)] for _ in range(COUT)]
        w_rows = VGroup(*[VGroup(*r).arrange(RIGHT, buff=cw * 0.15) for r in w_cells]).arrange(DOWN, buff=0.03)
        w_rows[N:].shift(DOWN * 0.1)
        w_rows.next_to(ch_cells, DOWN, buff=0.42).set_x(ch_cells.get_x())
        w_lab = Text(f"weights: 16 filters × {K}", font_size=14, color=GREY_B).next_to(w_rows, UP, buff=0.08)
        w_glab = VGroup(Text("f 0–7", font_size=12, color=W_COL).next_to(w_rows[3], LEFT, buff=0.12),
                        Text("f 8–15", font_size=12, color=W_COL).next_to(w_rows[11], LEFT, buff=0.12))

        # the array, with row (pixel) and column (filter) headers
        P = 0.44
        org = np.array([-0.9, 1.0, 0.0])

        def pos(i, j):
            return org + RIGHT * j * P + DOWN * i * P

        pes = [[Square(P * 0.9).set_stroke(GREY_B, 1).set_fill(*IDLE).move_to(pos(i, j)) for j in range(N)]
               for i in range(N)]
        cnt = [[Text("0", font_size=12, color=GREY_B).move_to(pos(i, j)) for j in range(N)] for i in range(N)]
        col_pos = [pos(0, j) + UP * P * 0.95 for j in range(N)]
        row_pos = [pos(i, 0) + LEFT * P * 1.25 for i in range(N)]
        col_h = [Text(f"col {j}", font_size=11, color=GREY_B).move_to(col_pos[j]) for j in range(N)]
        row_h = [Text(f"row {i}", font_size=11, color=GREY_B).move_to(row_pos[i]) for i in range(N)]
        arr_lab = Text("8×8 array (beats done per PE)", font_size=14, color=GREY_B) \
            .next_to(pes[N - 1][3], DOWN, buff=0.25).set_x(pos(0, 3.5)[0])

        # output: 24 pixel rows x 16 channel columns
        oc = [[Square(0.1).set_stroke(GREY_B, 0.4).set_fill(*IDLE) for _ in range(COUT)] for _ in range(PX)]
        orows = VGroup()
        for p in range(PX):
            orows.add(VGroup(VGroup(*oc[p][:N]).arrange(RIGHT, buff=0.025),
                             VGroup(*oc[p][N:]).arrange(RIGHT, buff=0.025)).arrange(RIGHT, buff=0.12))
        orows.arrange(DOWN, buff=0.025)
        for g in range(1, G):
            orows[g * N:].shift(DOWN * 0.12)
        orows.move_to([5.3, -0.15, 0])
        o_lab = Text("output 4×6×16", font_size=16).next_to(orows, UP, buff=0.32)
        o_ch = VGroup(Text("ch 0–7", font_size=11, color=W_COL).next_to(orows[0][0], UP, buff=0.06),
                      Text("ch 8–15", font_size=11, color=W_COL).next_to(orows[0][1], UP, buff=0.06))
        o_px = VGroup(*[Text(f"px {g * N}", font_size=11, color=A_COL).next_to(orows[g * N], LEFT, buff=0.1)
                        for g in range(G)])

        def swatch(c, op, s):
            return VGroup(Square(0.14).set_stroke(GREY_B, 0.5).set_fill(c, op), Text(s, font_size=12)) \
                .arrange(RIGHT, buff=0.08)
        legend = VGroup(swatch(A_COL, 0.8, "current tile"), swatch(HOT, 0.9, "beat k / result out"),
                        swatch(ACT_COL, 0.8, "accumulating"), swatch(DONE_COL, 0.9, "output written")) \
            .arrange_in_grid(rows=2, cols=2, buff=(0.25, 0.1), col_alignments="ll").next_to(orows, DOWN, buff=0.25)

        status = Text(" ", font_size=18).to_edge(DOWN, buff=0.25)

        self.play(Write(title), FadeIn(sub), run_time=1.2)
        self.play(FadeIn(in_cells), FadeIn(in_nums), FadeIn(in_lab), FadeIn(ch_cells), FadeIn(ch_lab),
                  FadeIn(w_rows), FadeIn(w_lab), FadeIn(w_glab), run_time=1.0)
        self.play(FadeIn(VGroup(*[p for r in pes for p in r])), FadeIn(VGroup(*[c for r in cnt for c in r])),
                  FadeIn(VGroup(*col_h, *row_h)), FadeIn(arr_lab), run_time=1.0)
        self.play(FadeIn(orows), FadeIn(o_lab), FadeIn(o_ch), FadeIn(o_px), FadeIn(legend), run_time=1.0)
        self.add(status)
        self.wait(0.5)

        state = {}

        def paint(anims, mob, color, op):
            if state.get(id(mob), IDLE) != (color, op):
                state[id(mob)] = (color, op)
                anims.append(mob.animate.set_fill(color, op))

        texts = {}

        def retext(mob, center, s, size, color):
            if texts.get(id(mob)) != (s, color):
                texts[id(mob)] = (s, color)
                mob.become(Text(s, font_size=size, color=color, line_spacing=0.7).move_to(center))

        end_t = T * K + 2 * N
        for t in range(end_t + 1):
            anims = []
            n0, k0 = divmod(t, K)
            feeding = n0 < T
            g0, f0 = divmod(n0, F) if feeding else (-1, -1)

            for p in range(PX):
                paint(anims, in_cells[p], *((A_COL, 0.8) if p // N == g0 else IDLE))
            for k in range(K):
                if feeding and k == k0:
                    paint(anims, ch_cells[k], HOT, 0.95)
                elif feeding and k < k0:
                    paint(anims, ch_cells[k], A_COL, 0.5)
                else:
                    paint(anims, ch_cells[k], *IDLE)
            for r in range(COUT):
                for k in range(K):
                    if r // N == f0:
                        paint(anims, w_cells[r][k], *((HOT, 0.95) if k == k0 else (W_COL, 0.55)))
                    else:
                        paint(anims, w_cells[r][k], *IDLE)

            for j in range(N):
                m = t - j
                if 0 <= m < T * K:
                    n, k = divmod(m, K)
                    retext(col_h[j], col_pos[j], f"ch {(n % F) * N + j}\nk={k}", 11, W_COL)
                else:
                    retext(col_h[j], col_pos[j], f"col {j}", 11, GREY_B)
            for i in range(N):
                m = t - i
                if 0 <= m < T * K:
                    n, k = divmod(m, K)
                    retext(row_h[i], row_pos[i], f"px {(n // F) * N + i}\nk={k}", 11, A_COL)
                else:
                    retext(row_h[i], row_pos[i], f"row {i}", 11, GREY_B)
                for j in range(N):
                    mm = t - i - j
                    if mm < 0:
                        paint(anims, pes[i][j], *IDLE)
                        retext(cnt[i][j], pos(i, j), "0", 12, GREY_B)
                    elif mm < T * K:
                        n, k = divmod(mm, K)
                        if k == 0 and n > 0:  # previous tile's sum handed to the column collect
                            paint(anims, pes[i][j], HOT, 0.9)
                        else:
                            paint(anims, pes[i][j], ACT_COL, 0.85)
                        retext(cnt[i][j], pos(i, j), str(k + 1), 12, WHITE)
                    elif mm == T * K:
                        paint(anims, pes[i][j], HOT, 0.9)
                        retext(cnt[i][j], pos(i, j), str(K), 12, WHITE)
                    else:
                        paint(anims, pes[i][j], DONE_COL, 0.45)

            for p in range(PX):
                g = p // N
                for c in range(COUT):
                    f = c // N
                    w = (g * F + f + 1) * K + (p % N) + N  # clock this pixel row leaves the deskew
                    if t == w:
                        paint(anims, oc[p][c], HOT, 0.95)
                    elif t > w:
                        paint(anims, oc[p][c], DONE_COL, 0.9)
                    elif g == g0 and f == f0:
                        paint(anims, oc[p][c], ACT_COL, 0.7)
                    else:
                        paint(anims, oc[p][c], *IDLE)

            if feeding:
                s = (f"clock {t}    tile {n0 + 1} of {T}: pixels {g0 * N}–{g0 * N + N - 1}"
                     f" × channels {f0 * N}–{f0 * N + N - 1},  beat k = {k0}")
            elif t < end_t:
                s = f"clock {t}    all beats in; the last tile is draining"
            else:
                s = f"done: {PX * COUT} outputs in {t} clocks ({T * K} clocks of beats + {t - T * K} to drain)"
            status.become(Text(s, font_size=18, color=DONE_COL if t == end_t else WHITE).to_edge(DOWN, buff=0.25))

            if anims:
                self.play(*anims, run_time=0.4, rate_func=smooth)
            else:
                self.wait(0.4)

        self.wait(2.5)
