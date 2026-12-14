#include "model_tests.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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

//the model data: blob, input image, golden outputs
#ifdef ZEDBOARD
const int8_t* data_at(uint32_t off) {
    return (const int8_t*)(uintptr_t)(MOBILENET_V1_HW_DATA_BASE+off);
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

bool load_data() {
    if (byte_sum(blob_data(), MOBILENET_V1_HW_BLOB_BYTES) != MOBILENET_V1_HW_BLOB_SUM
        || byte_sum(input_data(), MOBILENET_V1_HW_INPUT_BYTES) != MOBILENET_V1_HW_INPUT_SUM) {
        std::printf("  model data is not in ddr; run\n"
                    "    ./run_on_fpga.sh (it downloads the data; --no-model skips this test)\n");
        return false;
    }
    return true;
}
#else
std::vector<int8_t> blob_file, input_file;
std::vector<std::vector<int8_t>> golden_files;

//paths are relative to the repository root; the pc build may run from the root, sw/ or sw/build/
bool read_file(const char* rel, std::vector<int8_t>& out) {
    const char* const prefixes[] = {"", "../", "../../"};
    std::ifstream f;
    for (const char* p : prefixes) {
        f.open(std::string(p)+rel, std::ios::binary);
        if (f) {
            break;
        }
        f.clear();
    }
    if (!f) {
        std::printf("  cannot open %s (run from the repository root or sw/)\n", rel);
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool load_data() {
    if (!read_file(MOBILENET_V1_HW_BLOB_FILE, blob_file) || !read_file(MOBILENET_V1_HW_INPUT_FILE, input_file)) {
        return false;
    }
    golden_files.resize(MOBILENET_V1_HW_NUM_GOLDEN);
    for (uint32_t n = 0; n < MOBILENET_V1_HW_NUM_GOLDEN; n++) {
        if (!read_file(mobilenet_v1_hw_golden[n].file, golden_files[n])) {
            return false;
        }
    }
    return blob_file.size() == MOBILENET_V1_HW_BLOB_BYTES && input_file.size() == MOBILENET_V1_HW_INPUT_BYTES;
}

const uint8_t* input_data() {
    return (const uint8_t*)input_file.data();
}

const int8_t* golden_data(uint32_t n) {
    return golden_files[n].data();
}
#endif

//copy steps and jobs
#ifdef ZEDBOARD
uint32_t space_addr(uint32_t space, uint32_t off) {
    switch (space) {
    case SPACE_BLOB: return MOBILENET_V1_HW_DATA_BASE+MOBILENET_V1_HW_BLOB_OFF+off;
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
    case SPACE_BLOB: return (uint8_t*)blob_file.data()+off;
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

}

int model_tests() {
    std::printf("\nmobilenet v1 on the tpu plan (%lu layers, %lu jobs, %lu steps)\n", (unsigned long)num_layers,
        (unsigned long)MOBILENET_V1_HW_NUM_JOBS, (unsigned long)MOBILENET_V1_HW_NUM_STEPS);
    if (!load_data()) {
        std::printf("  skipped\n");
        return 0;
    }
    std::memset(stats, 0, sizeof(stats));
    std::memcpy(arena+layers[0].in_off, input_data(), MOBILENET_V1_HW_INPUT_BYTES);
#ifdef ZEDBOARD
    tpu_cdma_reset();
    tpu_soft_reset();
#endif

    int errors = 0;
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
            return 1;
        }
    }
    const double total_us = now_us()-t_start;

    uint64_t total_clocks = 0;
    std::printf("  layer  kind            jobs  tpu clocks   time (us)  vs golden\n");
    for (uint32_t g = 0; g < MOBILENET_V1_HW_NUM_GOLDEN; g++) {
        const tpu_plan_layer& l = layers[mobilenet_v1_hw_golden[g].layer];
        const layer_stats& st = stats[l.index];
        uint32_t first = 0;
        uint32_t bad = compare(l, golden_data(g), &first);
        total_clocks += st.tpu_clocks;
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
            errors++;
        }
    }

    const tpu_plan_layer* fc = nullptr;
    for (uint32_t n = 0; n < num_layers; n++) {
        if (layers[n].kind == TPU_FC) {
            fc = &layers[n];
        }
    }
    int top[5] = {-1, -1, -1, -1, -1};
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
    std::printf("  top-5 classes from the logits: %d %d %d %d %d (grace hopper: 653 = military uniform)\n",
        top[0], top[1], top[2], top[3], top[4]);
    std::printf("  total: %.0f us for the whole network, %llu tpu clocks (%.0f us of tpu time at 150 MHz)\n",
        total_us, (unsigned long long)total_clocks, (double)total_clocks/150.0);
#ifndef ZEDBOARD
    std::printf("  (lab computer: jobs ran on the software model, tpu clocks are beats only)\n");
#endif
    if (errors == 0) {
        std::printf("  every layer matches tflite\n");
    }
    return errors;
}
