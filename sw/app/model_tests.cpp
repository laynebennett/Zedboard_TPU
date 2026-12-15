#include "model_tests.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "image_set.h"
#include "mobilenet_v1_hw.h"
#include "tpu.h"
#include "tpu_ref.h"

#ifdef ZEDBOARD
#include <xil_cache.h>
#include <xtime_l.h>
#else
#include <chrono>
#include <fstream>
#include <iterator>
#include <string>
#endif

namespace {

const tpu_plan_layer* const layers = mobilenet_v1_hw_layers;
const tpu_plan_step* const steps = mobilenet_v1_hw_steps;
const tpu_job* const jobs = mobilenet_v1_hw_jobs;
const uint32_t num_layers = MOBILENET_V1_HW_NUM_LAYERS;
const char* const kind_names[] = {"cpu quantize", "tpu im2col", "tpu 1x1", "tpu depthwise", "cpu mean", "tpu fc",
                                  "none"};

int8_t arena[MOBILENET_V1_HW_ACT_BYTES] __attribute__((aligned(64)));//ddr activation arena

struct layer_stats {
    uint32_t jobs;
    uint64_t tpu_clocks;
    double us;
};
layer_stats stats[MOBILENET_V1_HW_NUM_LAYERS];

//time, in microseconds since an arbitrary start
#ifdef ZEDBOARD
double now_us() {
    XTime t;
    XTime_GetTime(&t);
    return (double)t*1e6/(double)COUNTS_PER_SECOND;
}
#else
double now_us() {
    return (double)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

//the model data: one image of the blob, the input image and the golden outputs (offsets in the header)
#ifdef ZEDBOARD
extern "C" const uint8_t model_data[];//embedded in the program by model_data.cpp

const int8_t* data_base() {
    return (const int8_t*)model_data;
}

bool read_data() {
    return true;
}
#else
std::vector<int8_t> data_file;

//paths are relative to the repository root; the pc build may run from the root, sw/ or sw/build/
bool read_data() {
    const char* const prefixes[] = {"", "../", "../../"};
    std::ifstream f;
    for (const char* p : prefixes) {
        f.open(std::string(p)+MOBILENET_V1_HW_DATA_FILE, std::ios::binary);
        if (f) {
            break;
        }
        f.clear();
    }
    if (!f) {
        std::printf("  cannot open %s (run from the repository root or sw/)\n", MOBILENET_V1_HW_DATA_FILE);
        return false;
    }
    data_file.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return data_file.size() == MOBILENET_V1_HW_DATA_BYTES;
}

const int8_t* data_base() {
    return data_file.data();
}
#endif

const int8_t* data_at(uint32_t off) {
    return data_base()+off;
}

const int8_t* blob_data() {
    return data_at(MOBILENET_V1_HW_BLOB_OFF);
}

const uint8_t* input_data() {
    return (const uint8_t*)data_at(MOBILENET_V1_HW_INPUT_OFF);
}

const int8_t* golden_data(uint32_t n) {
    return data_at(mobilenet_v1_hw_golden[n].off);
}

uint32_t byte_sum(const void* p, uint32_t n) {
    const uint8_t* b = (const uint8_t*)p;
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i++) {
        s += b[i];
    }
    return s;
}

//the checksums catch a data file that doesn't match the header (export_hw.py rerun without a rebuild)
bool load_data() {
    if (!read_data()) {
        return false;
    }
    if (byte_sum(blob_data(), MOBILENET_V1_HW_BLOB_BYTES) != MOBILENET_V1_HW_BLOB_SUM
        || byte_sum(input_data(), MOBILENET_V1_HW_INPUT_BYTES) != MOBILENET_V1_HW_INPUT_SUM) {
        std::printf("  model data does not match mobilenet_v1_hw.h; rebuild after rerunning export_hw.py\n");
        return false;
    }
    return true;
}

//copy steps and jobs
#ifdef ZEDBOARD
uint32_t space_addr(uint32_t space, uint32_t off) {
    switch (space) {
    case SPACE_BLOB: return (uint32_t)(uintptr_t)blob_data()+off;
    case SPACE_ACT: return (uint32_t)(uintptr_t)arena+off;
    case SPACE_ABUF: return TPU_ABUF_BASE+off;
    case SPACE_WBUF: return TPU_WBUF_BASE+off;
    case SPACE_OBUF: return TPU_OBUF_BASE+off;
    default: return TPU_PBUF_BASE+off;
    }
}

//the cdma sees ddr, not the caches: flush what the cpu wrote before it is read, and keep the cpu from
//reading stale lines of what the cdma wrote
bool do_copy(const tpu_plan_step& s) {
    uint32_t dst = space_addr(s.dst, s.dst_off);
    uint32_t src = space_addr(s.src, s.src_off);
    if (s.src == SPACE_ACT) {
        Xil_DCacheFlushRange((INTPTR)src, s.len);
    }
    if (s.dst == SPACE_ACT) {
        Xil_DCacheFlushRange((INTPTR)dst, s.len);
    }
    int r = tpu_cdma_copy(dst, src, s.len);
    if (s.dst == SPACE_ACT) {
        Xil_DCacheInvalidateRange((INTPTR)dst, s.len);
    }
    return r == 0;
}

bool do_job(const tpu_job& j, uint64_t* clocks) {
    if (tpu_start(&j) != 0 || tpu_wait(1000000u) != 0) {
        return false;
    }
    *clocks += tpu_cycles();
    return true;
}
#else
int8_t abuf[8u*TPU_ABUF_WORDS] __attribute__((aligned(64)));
int8_t wbuf[8u*TPU_ABUF_WORDS] __attribute__((aligned(64)));
int8_t obuf[8u*TPU_ABUF_WORDS] __attribute__((aligned(64)));
tpu_param pbuf[TPU_PBUF_ENTRIES];

uint8_t* space_ptr(uint32_t space, uint32_t off) {
    switch (space) {
    case SPACE_BLOB: return (uint8_t*)blob_data()+off;
    case SPACE_ACT: return (uint8_t*)arena+off;
    case SPACE_ABUF: return (uint8_t*)abuf+off;
    case SPACE_WBUF: return (uint8_t*)wbuf+off;
    case SPACE_OBUF: return (uint8_t*)obuf+off;
    default: return (uint8_t*)pbuf+off;
    }
}

bool do_copy(const tpu_plan_step& s) {
    std::memcpy(space_ptr(s.dst, s.dst_off), space_ptr(s.src, s.src_off), s.len);
    return true;
}

bool do_job(const tpu_job& j, uint64_t* clocks) {
    tpu_ref_job(j, abuf+8u*j.a_base, wbuf+8u*j.w_base, pbuf+j.p_base, obuf+8u*j.o_base);
    *clocks += (uint64_t)j.num_g*j.num_f*(j.mode == TPU_MODE_DEPTHWISE ? 72u : j.num_k);//beats only
    return true;
}
#endif

int8_t clamp8(int32_t v, int lo, int hi) {
    return (int8_t)(v < lo ? lo : v > hi ? hi : v);
}

//pixel (y, x), channel c of a layer's row-aligned pb8 output
int8_t& pb8_at(const tpu_plan_layer& l, int y, int x, int c) {
    const int wg = (l.out_w+7)/8;
    return arena[l.out_off+8*((y*wg+x/8)*l.out_cpad+c)+x%8];
}

//the cpu steps
void cpu_quantize(const tpu_plan_layer& l) {
    const uint8_t* x = (const uint8_t*)arena+l.in_off;
    int8_t* y = arena+l.out_off;
    const int n = l.out_h*l.out_w*l.out_c;
    for (int i = 0; i < n; i++) {
        y[i] = clamp8(l.out_zp+tpu_ref_mbqm((int32_t)x[i]-l.in_zp, l.q_mult, l.q_shift), -128, 127);
    }
}

//first layer: im2col words for 1x1 jobs, word ((yo*wg + xw)*k + kk) byte i = tap kk of output pixel
//(yo, 8*xw + i), kk = (dy*kernel + dx)*c_in + c; taps outside the image read as the input zero point
void cpu_im2col(const tpu_plan_layer& l) {
    const tpu_plan_layer& src = layers[l.in_layer];
    const int ih = src.out_h, iw = src.out_w, ic = src.out_c;
    const int wg = (l.out_w+7)/8;
    const int kn = l.k*l.k*ic;
    const int8_t* x = arena+src.out_off;
    int8_t* a = arena+l.im2col_off;
    for (int yo = 0; yo < l.out_h; yo++) {
        for (int xw = 0; xw < wg; xw++) {
            for (int kk = 0; kk < kn; kk++) {
                const int tap = kk/ic, c = kk%ic;
                const int y = l.stride*yo+tap/l.k-l.pad_top;
                for (int i = 0; i < 8; i++) {
                    const int xi = l.stride*(8*xw+i)+tap%l.k-l.pad_left;
                    a[8*((yo*wg+xw)*kn+kk)+i] = (y >= 0 && y < ih && xi >= 0 && xi < iw)
                        ? x[(y*iw+xi)*ic+c] : (int8_t)l.in_zp;
                }
            }
        }
    }
}

//global average pool: tflite's integer mean, 1/n folded into q_mult / q_shift by export_hw.py
void cpu_mean(const tpu_plan_layer& l) {
    const tpu_plan_layer& src = layers[l.in_layer];
    std::memset(arena+l.out_off, 0, 8u*l.out_cpad);
    for (int c = 0; c < l.out_c; c++) {
        int32_t acc = 0;
        for (int y = 0; y < src.out_h; y++) {
            for (int x = 0; x < src.out_w; x++) {
                acc += (int32_t)pb8_at(src, y, x, c)-l.in_zp;
            }
        }
        arena[l.out_off+8*c] = clamp8(l.out_zp+tpu_ref_mbqm(acc, l.q_mult, l.q_shift), -128, 127);
    }
}

bool do_cpu(uint32_t n) {
    const tpu_plan_layer& l = layers[n];
    switch (l.kind) {
    case CPU_QUANTIZE: cpu_quantize(l); return true;
    case TPU_IM2COL: cpu_im2col(l); return true;
    case CPU_MEAN: cpu_mean(l); return true;
    default: return false;
    }
}

//bytes of a layer's output that differ from the golden output; the first goes to *first
uint32_t compare(const tpu_plan_layer& l, const int8_t* gold, uint32_t* first) {
    uint32_t bad = 0;
    for (int y = 0; y < l.out_h; y++) {
        for (int x = 0; x < l.out_w; x++) {
            for (int c = 0; c < l.out_c; c++) {
                const uint32_t i = (uint32_t)((y*l.out_w+x)*l.out_c+c);
                const int8_t got = l.kind == CPU_QUANTIZE ? arena[l.out_off+i] : pb8_at(l, y, x, c);
                if (got != gold[i]) {
                    if (bad == 0) {
                        *first = i;
                    }
                    bad++;
                }
            }
        }
    }
    return bad;
}

//one inference: the input image into the arena, then every step of the plan; per-layer times and tpu clocks
//go into stats (cleared first), the whole step walk into *total_us
bool run_inference(const uint8_t* input, double* total_us) {
    std::memset(stats, 0, sizeof(stats));
    std::memcpy(arena+layers[0].in_off, input, MOBILENET_V1_HW_INPUT_BYTES);
    const double t_start = now_us();
    for (uint32_t n = 0; n < MOBILENET_V1_HW_NUM_STEPS; n++) {
        const tpu_plan_step& s = steps[n];
        const double t0 = now_us();
        bool ok = true;
        if (s.type == STEP_COPY) {
            ok = do_copy(s);
        } else if (s.type == STEP_RUN) {
            ok = do_job(jobs[s.dst_off], &stats[s.layer].tpu_clocks);
            stats[s.layer].jobs++;
        } else {
            ok = do_cpu(s.dst_off);
        }
        stats[s.layer].us += now_us()-t0;
        if (!ok) {
            std::printf("  FAIL: step %lu (layer %u, %s) failed\n", (unsigned long)n, (unsigned)s.layer,
                s.type == STEP_COPY ? "cdma copy" : s.type == STEP_RUN ? "tpu job" : "cpu step");
#ifdef ZEDBOARD
            tpu_soft_reset();
#endif
            return false;
        }
    }
    *total_us = now_us()-t_start;
    return true;
}

//layers whose output differs from the golden output; with print, one line per layer
int check_layers(bool print) {
    int errors = 0;
    if (print) {
        std::printf("  layer  kind            jobs  tpu clocks   time (us)  vs golden\n");
    }
    for (uint32_t g = 0; g < MOBILENET_V1_HW_NUM_GOLDEN; g++) {
        const tpu_plan_layer& l = layers[mobilenet_v1_hw_golden[g].layer];
        const layer_stats& st = stats[l.index];
        uint32_t first = 0;
        uint32_t bad = compare(l, golden_data(g), &first);
        if (bad != 0) {
            errors++;
        }
        if (!print && bad == 0) {
            continue;
        }
        std::printf("  %5ld  %-14s %5lu %11llu %11.0f  ", (long)l.index, kind_names[l.kind],
            (unsigned long)st.jobs, (unsigned long long)st.tpu_clocks, st.us);
        if (bad == 0) {
            std::printf("ok\n");
        } else {
            std::printf("FAIL: %lu of %ld bytes differ, first at y %ld x %ld c %ld (got %d, want %d)\n",
                (unsigned long)bad, (long)(l.out_h*l.out_w*l.out_c), (long)(first/l.out_c/l.out_w),
                (long)(first/l.out_c%l.out_w), (long)(first%l.out_c),
                (int)(l.kind == CPU_QUANTIZE ? arena[l.out_off+first]
                      : pb8_at(l, (int)(first/l.out_c/l.out_w), (int)(first/l.out_c%l.out_w), (int)(first%l.out_c))),
                (int)golden_data(g)[first]);
        }
    }
    return errors;
}

const tpu_plan_layer* classifier() {
    const tpu_plan_layer* fc = nullptr;
    for (uint32_t n = 0; n < num_layers; n++) {
        if (layers[n].kind == TPU_FC) {
            fc = &layers[n];
        }
    }
    return fc;
}

//the 5 highest logits of the last inference, highest first (ties: lower class first, as numpy's stable sort)
void top5_of(int top[5]) {
    const tpu_plan_layer* fc = classifier();
    for (int r = 0; r < 5; r++) {
        top[r] = -1;
    }
    for (int r = 0; r < 5 && fc; r++) {
        for (int c = 0; c < fc->out_c; c++) {
            bool used = false;
            for (int q = 0; q < r; q++) {
                used = used || top[q] == c;
            }
            if (!used && (top[r] < 0 || pb8_at(*fc, 0, 0, c) > pb8_at(*fc, 0, 0, top[r]))) {
                top[r] = c;
            }
        }
    }
}

void print_top5() {
    int top[5];
    top5_of(top);
    std::printf("  top-5 classes from the logits: %d %d %d %d %d (grace hopper: 653 = military uniform)\n",
        top[0], top[1], top[2], top[3], top[4]);
}

uint64_t total_tpu_clocks() {
    uint64_t c = 0;
    for (uint32_t n = 0; n < num_layers; n++) {
        c += stats[n].tpu_clocks;
    }
    return c;
}

}

int model_tests(uint32_t runs) {
    std::printf("\nmobilenet v1 on the tpu plan (%lu layers, %lu jobs, %lu steps)\n", (unsigned long)num_layers,
        (unsigned long)MOBILENET_V1_HW_NUM_JOBS, (unsigned long)MOBILENET_V1_HW_NUM_STEPS);
    if (!load_data()) {
        std::printf("  FAIL: no usable model data\n");
        return 1;
    }
#ifdef ZEDBOARD
    tpu_cdma_reset();
    tpu_soft_reset();
#endif
    runs = runs < 1 ? 1 : runs > MODEL_MAX_RUNS ? MODEL_MAX_RUNS : runs;

    //first inference: every layer checked and printed
    double first_us = 0;
    if (!run_inference(input_data(), &first_us)) {
        return 1;
    }
    int errors = check_layers(true);
    print_top5();
    const uint64_t clocks = total_tpu_clocks();//the same on every inference
    std::printf("  total: %.0f us for the whole network, %llu tpu clocks (%.0f us of tpu time at 150 MHz)\n",
        first_us, (unsigned long long)clocks, (double)clocks/150.0);
#ifndef ZEDBOARD
    std::printf("  (lab computer: jobs ran on the software model, tpu clocks are beats only)\n");
#endif
    if (errors == 0) {
        std::printf("  every layer matches tflite\n");
    }
    if (runs == 1) {
        return errors;
    }

    //benchmark: runs different images from the image set (the sd card on the board), one timed inference each;
    //reading an image and checking its result are not timed
    const tpu_plan_layer* fc = classifier();
    const uint32_t have = image_set_open();
    if (have == 0 || fc == nullptr) {
        std::printf("  FAIL: no image set for the benchmark\n");
        return errors+1;
    }
    if (runs > have) {
        std::printf("  the image set has %lu images; running those\n", (unsigned long)have);
        runs = have;
    }
    std::printf("\nbenchmark: %lu different images\n", (unsigned long)runs);
    layer_stats sum[MOBILENET_V1_HW_NUM_LAYERS];
    std::memset(sum, 0, sizeof(sum));
    double sum_us = 0, min_us = 1e30, max_us = 0;
    uint32_t differ = 0, top1_ok = 0, top5_ok = 0, tflite_top1_ok = 0;
    for (uint32_t r = 0; r < runs; r++) {
        image_record rec;
        if (!image_set_read(r, &rec)) {
            std::printf("  FAIL: cannot read image %lu of the set\n", (unsigned long)r);
            return errors+1;
        }
        double us = 0;
        if (!run_inference(rec.input, &us)) {
            return errors+1;
        }
        sum_us += us;
        min_us = us < min_us ? us : min_us;
        max_us = us > max_us ? us : max_us;
        for (uint32_t n = 0; n < num_layers; n++) {
            sum[n].us += stats[n].us;
            sum[n].tpu_clocks += stats[n].tpu_clocks;
        }
        int wrong = -1;
        for (int c = 0; c < fc->out_c && wrong < 0; c++) {
            if (pb8_at(*fc, 0, 0, c) != rec.logits[c]) {
                wrong = c;
            }
        }
        if (wrong >= 0) {
            if (differ < 5) {
                std::printf("  FAIL: image %lu: logit %d is %d, tflite has %d\n", (unsigned long)r, wrong,
                    (int)pb8_at(*fc, 0, 0, wrong), (int)rec.logits[wrong]);
            }
            differ++;
        }
        int top[5];
        top5_of(top);
        top1_ok += top[0] == rec.label;
        top5_ok += top[0] == rec.label || top[1] == rec.label || top[2] == rec.label || top[3] == rec.label
            || top[4] == rec.label;
        tflite_top1_ok += rec.tflite_top1 == rec.label;
        if ((r+1)%100 == 0 && r+1 < runs) {
            std::printf("  %lu done\n", (unsigned long)(r+1));
        }
    }
    errors += differ;

    const double avg_us = sum_us/runs;
    std::printf("  layer  kind            avg time (us)  share  tpu clocks\n");
    for (uint32_t n = 0; n < num_layers; n++) {
        const tpu_plan_layer& l = layers[n];
        if (l.kind == CPU_NONE || (sum[n].us == 0 && sum[n].tpu_clocks == 0)) {
            continue;
        }
        const double us = sum[n].us/runs;
        std::printf("  %5ld  %-14s %13.1f %5.1f%% %11llu\n", (long)l.index, kind_names[l.kind], us, 100.0*us/avg_us,
            (unsigned long long)(sum[n].tpu_clocks/runs));
    }
    std::printf("  average per inference: %.0f us (min %.0f, max %.0f), %.2f inferences/s\n", avg_us, min_us,
        max_us, 1e6/avg_us);
    std::printf("  tpu busy: %.0f us per inference (%.0f%% of the average, at 150 MHz)\n", (double)clocks/150.0,
        100.0*(double)clocks/150.0/avg_us);
    std::printf("  bit-exact: %lu of %lu images give exactly tflite's logits\n", (unsigned long)(runs-differ),
        (unsigned long)runs);
    std::printf("  accuracy on these images: top-1 %lu/%lu (%.1f%%), top-5 %lu/%lu (%.1f%%); tflite top-1 %.1f%%\n",
        (unsigned long)top1_ok, (unsigned long)runs, 100.0*top1_ok/runs, (unsigned long)top5_ok,
        (unsigned long)runs, 100.0*top5_ok/runs, 100.0*tflite_top1_ok/runs);
    return errors;
}
