#include "lab7_tests.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "lab7_cnn_hw.h"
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

const uint32_t WORDS = TPU_ABUF_WORDS;
const int NUM_TPU_LAYERS = 7;//conv1 .. conv6, dense 1
const int NUM_ROWS = 9;//timing rows: the 7 tpu layers (pools counted with their conv), dense 2, total
const char* const row_names[NUM_ROWS] = {"conv1", "conv2 + pool", "conv3", "conv4 + pool", "conv5", "conv6 + pool",
                                         "dense1", "dense2 (cpu)", "total"};

//staging buffers in ddr: the im2col words for a_buf, the words read back from o_buf
uint8_t a_stage[8u*WORDS] __attribute__((aligned(64)));
uint8_t o_stage[8u*WORDS] __attribute__((aligned(64)));
//activations, hwc int8 (largest: conv1's 60x60x32 output)
int8_t act_a[60*60*32] __attribute__((aligned(64)));
int8_t act_b[60*60*32] __attribute__((aligned(64)));
const int8_t zeros[8192] = {0};//lanes past the last pixel read from here
int32_t logits[200];

struct row_stats {
    double us;
    uint64_t clocks;
};
row_stats stats[NUM_ROWS];

#ifdef ZEDBOARD
double now_us() {
    XTime t;
    XTime_GetTime(&t);
    return (double)t*1e6/(double)COUNTS_PER_SECOND;
}

extern "C" const uint8_t lab7_data[];//embedded by model_data.cpp

const uint8_t* data_base() {
    return lab7_data;
}

bool read_data() {
    return true;
}

bool cdma(uint32_t dst, uint32_t src, uint32_t len) {
    return tpu_cdma_copy(dst, src, len) == 0;
}

//ddr -> buffer: flush the cpu's writes first
bool to_buf(uint32_t buf_addr, const void* src, uint32_t len, bool cpu_written) {
    if (cpu_written) {
        Xil_DCacheFlushRange((INTPTR)src, len);
    }
    return cdma(buf_addr, (uint32_t)(uintptr_t)src, len);
}

//buffer -> ddr: no dirty lines over the destination, and no stale ones afterwards
bool from_buf(void* dst, uint32_t buf_addr, uint32_t len) {
    Xil_DCacheFlushRange((INTPTR)dst, len);
    const bool ok = cdma((uint32_t)(uintptr_t)dst, buf_addr, len);
    Xil_DCacheInvalidateRange((INTPTR)dst, len);
    return ok;
}

bool run_job(const tpu_job& j, uint64_t* clocks) {
    if (tpu_start(&j) != 0 || tpu_wait(1000000u) != 0) {
        std::printf("  FAIL: tpu job did not finish (g %lu, k %lu, f %lu)\n", (unsigned long)j.num_g,
            (unsigned long)j.num_k, (unsigned long)j.num_f);
        return false;
    }
    *clocks += tpu_cycles();
    return true;
}
#else
double now_us() {
    return (double)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<uint8_t> data_file;

bool read_data() {
    const char* const prefixes[] = {"", "../", "../../"};
    std::ifstream f;
    for (const char* p : prefixes) {
        f.open(std::string(p)+LAB7_CNN_HW_DATA_FILE, std::ios::binary);
        if (f) {
            break;
        }
        f.clear();
    }
    if (!f) {
        std::printf("  cannot open %s (run from the repository root or sw/)\n", LAB7_CNN_HW_DATA_FILE);
        return false;
    }
    data_file.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return data_file.size() == LAB7_CNN_HW_DATA_BYTES;
}

const uint8_t* data_base() {
    return data_file.data();
}

//the buffers, with the software model of a job in place of the hardware
int8_t abuf[8u*WORDS], wbuf[8u*WORDS], obuf[8u*WORDS];
tpu_param pbuf[TPU_PBUF_ENTRIES];

uint8_t* buf_ptr(uint32_t addr) {
    if (addr >= TPU_PBUF_BASE) {
        return (uint8_t*)pbuf+(addr-TPU_PBUF_BASE);
    }
    if (addr >= TPU_OBUF_BASE) {
        return (uint8_t*)obuf+(addr-TPU_OBUF_BASE);
    }
    if (addr >= TPU_WBUF_BASE) {
        return (uint8_t*)wbuf+(addr-TPU_WBUF_BASE);
    }
    return (uint8_t*)abuf+(addr-TPU_ABUF_BASE);
}

bool to_buf(uint32_t buf_addr, const void* src, uint32_t len, bool) {
    std::memcpy(buf_ptr(buf_addr), src, len);
    return true;
}

bool from_buf(void* dst, uint32_t buf_addr, uint32_t len) {
    std::memcpy(dst, buf_ptr(buf_addr), len);
    return true;
}

bool run_job(const tpu_job& j, uint64_t* clocks) {
    tpu_ref_job(j, abuf+8u*j.a_base, wbuf+8u*j.w_base, pbuf+j.p_base, obuf+8u*j.o_base);
    *clocks += (uint64_t)j.num_g*j.num_f*j.num_k;//beats only
    return true;
}
#endif

const uint8_t* data_at(uint32_t off) {
    return data_base()+off;
}

//im2col words for pixel groups g0 .. g0+gn-1 of a layer into a_stage: word gl*num_k + kk, byte i = tap kk
//of output pixel 8(g0+gl)+i, kk = (dy*k + dx)*in_c + c (valid convolution, stride 1)
void im2col(const lab7_layer& l, const int8_t* x, int g0, int gn) {
    const int npix = l.out_hw*l.out_hw;
    for (int gl = 0; gl < gn; gl++) {
        const int8_t* lane[8];
        for (int i = 0; i < 8; i++) {
            const int p = 8*(g0+gl)+i;
            lane[i] = p < npix ? x+((p/l.out_hw)*l.in_hw+p%l.out_hw)*l.in_c : zeros;
        }
        uint8_t* out = a_stage+8u*(uint32_t)gl*(uint32_t)l.num_k;
        for (int dy = 0; dy < l.k; dy++) {
            for (int dx = 0; dx < l.k; dx++) {
                const int off = (dy*l.in_hw+dx)*l.in_c;
                for (int c = 0; c < l.in_c; c++) {
                    out[0] = (uint8_t)lane[0][off+c];
                    out[1] = (uint8_t)lane[1][off+c];
                    out[2] = (uint8_t)lane[2][off+c];
                    out[3] = (uint8_t)lane[3][off+c];
                    out[4] = (uint8_t)lane[4][off+c];
                    out[5] = (uint8_t)lane[5][off+c];
                    out[6] = (uint8_t)lane[6][off+c];
                    out[7] = (uint8_t)lane[7][off+c];
                    out += 8;
                }
            }
        }
    }
}

//one tpu layer: weights and params into w_buf / p_buf, then for each chunk of pixel groups: im2col words
//into a_buf, a job per chunk of filter groups, and the outputs back into y (hwc)
bool tpu_layer(const lab7_layer& l, const int8_t* x, int8_t* y, uint64_t* clocks) {
    const uint32_t m = (uint32_t)l.out_c;
    const int npix = l.out_hw*l.out_hw;
    const bool w_once = l.f_chunk == l.num_f;
    if (!to_buf(TPU_PBUF_ADDR(0), data_at(l.p_off), 16u*m, false)) {
        return false;
    }
    if (w_once && !to_buf(TPU_WBUF_ADDR(0), data_at(l.w_off), 8u*(uint32_t)(l.num_f*l.num_k), false)) {
        return false;
    }
    for (int g0 = 0; g0 < l.num_g; g0 += l.g_chunk) {
        const int gn = l.num_g-g0 < l.g_chunk ? l.num_g-g0 : l.g_chunk;
        im2col(l, x, g0, gn);
        if (!to_buf(TPU_ABUF_ADDR(0), a_stage, 8u*(uint32_t)(gn*l.num_k), true)) {
            return false;
        }
        for (int f0 = 0; f0 < l.num_f; f0 += l.f_chunk) {
            const int fn = l.num_f-f0 < l.f_chunk ? l.num_f-f0 : l.f_chunk;
            if (!w_once && !to_buf(TPU_WBUF_ADDR(0), data_at(l.w_off+8u*(uint32_t)(f0*l.num_k)),
                                   8u*(uint32_t)(fn*l.num_k), false)) {
                return false;
            }
            tpu_job j;
            std::memset(&j, 0, sizeof(j));
            j.num_g = (uint32_t)gn;
            j.num_k = (uint32_t)l.num_k;
            j.num_f = (uint32_t)fn;
            j.a_base = 0;
            j.w_base = 0;
            j.o_base = 8u*(uint32_t)f0;
            j.o_stride = m;
            j.p_base = 8u*(uint32_t)f0;
            j.out_zp = (int8_t)l.out_zp;
            j.act_min = (int8_t)l.out_zp;//relu
            j.act_max = 127;
            j.mode = TPU_MODE_1X1;
            if (!run_job(j, clocks)) {
                return false;
            }
        }
        if (!from_buf(o_stage, TPU_OBUF_ADDR(0), 8u*(uint32_t)gn*m)) {
            return false;
        }
        for (int gl = 0; gl < gn; gl++) {
            for (int i = 0; i < 8; i++) {
                const int p = 8*(g0+gl)+i;
                if (p >= npix) {
                    break;
                }
                const uint8_t* w = o_stage+8u*(uint32_t)gl*m+(uint32_t)i;
                int8_t* d = y+(uint32_t)p*m;
                for (uint32_t c = 0; c < m; c++) {
                    d[c] = (int8_t)w[8u*c];
                }
            }
        }
    }
    return true;
}

//2x2 max pool, stride 2, hwc int8 (floor sizes)
void maxpool(const int8_t* x, int hw, int c, int8_t* y) {
    const int o = hw/2;
    for (int py = 0; py < o; py++) {
        for (int px = 0; px < o; px++) {
            const int8_t* a = x+((2*py)*hw+2*px)*c;
            const int8_t* b = a+hw*c;
            int8_t* d = y+(py*o+px)*c;
            for (int k = 0; k < c; k++) {
                int8_t v = a[k];
                v = a[c+k] > v ? a[c+k] : v;
                v = b[k] > v ? b[k] : v;
                v = b[c+k] > v ? b[c+k] : v;
                d[k] = v;
            }
        }
    }
}

//dense 2 on the cpu: lab 7's logits are its raw int32 sums
void dense2(const int8_t* h) {
    const int8_t* w = (const int8_t*)data_at(LAB7_CNN_HW_DENSE2_W_OFF);
    const int32_t* b = (const int32_t*)data_at(LAB7_CNN_HW_DENSE2_B_OFF);
    for (int o = 0; o < 200; o++) {
        logits[o] = b[o];
    }
    for (int i = 0; i < 256; i++) {
        const int32_t v = h[i];
        const int8_t* wr = w+i*200;
        for (int o = 0; o < 200; o++) {
            logits[o] += v*(int32_t)wr[o];
        }
    }
}

int top1() {
    int best = 0;
    for (int o = 1; o < 200; o++) {
        if (logits[o] > logits[best]) {
            best = o;
        }
    }
    return best;
}

//the golden entry of an image's stage
const lab7_golden* golden(int image, int stage) {
    for (uint32_t n = 0; n < LAB7_CNN_HW_NUM_GOLDEN; n++) {
        if (lab7_cnn_hw_golden[n].image == image && lab7_cnn_hw_golden[n].stage == stage) {
            return &lab7_cnn_hw_golden[n];
        }
    }
    return nullptr;
}

//stage outputs of the last inference, kept for checking (hwc int8; dense 2 is the logits)
std::vector<int8_t> stage_out[LAB7_CNN_HW_NUM_STAGES];

void keep(int stage, const void* p, uint32_t bytes, bool check) {
    if (check) {
        stage_out[stage].assign((const int8_t*)p, (const int8_t*)p+bytes);
    }
}

//one inference of image n; per-row times and clocks are added to stats; check = keep every stage's output
bool run_inference(int n, bool check, double* total_us) {
    const lab7_layer* L = lab7_cnn_hw_layers;
    int8_t* x = act_a;
    int8_t* y = act_b;
    std::memcpy(x, data_at(lab7_cnn_hw_image_off[n]), 64*64*3);
    int stage = 0;
    const double t_start = now_us();
    for (int l = 0; l < NUM_TPU_LAYERS; l++) {
        const double t0 = now_us();
        uint64_t clocks = 0;
        if (!tpu_layer(L[l], x, y, &clocks)) {
            return false;
        }
        const uint32_t out_bytes = (uint32_t)(L[l].out_hw*L[l].out_hw*L[l].out_c);
        int8_t* t = x;
        x = y;
        y = t;
        if (check) {
            keep(stage, x, out_bytes, true);
        }
        stage++;
        if (L[l].pool) {
            maxpool(x, L[l].out_hw, L[l].out_c, y);
            t = x;
            x = y;
            y = t;
            if (check) {
                keep(stage, x, out_bytes/4, true);
            }
            stage++;
        }
        stats[l].us += now_us()-t0;
        stats[l].clocks += clocks;
    }
    const double t0 = now_us();
    dense2(x);
    stats[7].us += now_us()-t0;
    *total_us = now_us()-t_start;
    stats[8].us += *total_us;
    keep(stage, logits, sizeof(logits), check);
    return true;
}

//bytes of the checked stages that differ from the golden outputs of image n
int check_stages(int n) {
    int bad_stages = 0;
    for (uint32_t s = 0; s < LAB7_CNN_HW_NUM_STAGES; s++) {
        const lab7_golden* g = golden(n, (int)s);
        if (g == nullptr || stage_out[s].size() != g->bytes) {
            std::printf("  FAIL: image %d %s: no golden output or wrong size\n", n, lab7_cnn_hw_stage_names[s]);
            bad_stages++;
            continue;
        }
        const int8_t* want = (const int8_t*)data_at(g->off);
        uint32_t bad = 0, first = 0;
        for (uint32_t i = 0; i < g->bytes; i++) {
            if (stage_out[s][i] != want[i]) {
                if (bad == 0) {
                    first = i;
                }
                bad++;
            }
        }
        if (bad) {
            std::printf("  FAIL: image %d %s: %lu of %lu bytes differ (first at %lu: %d, expected %d)\n", n,
                lab7_cnn_hw_stage_names[s], (unsigned long)bad, (unsigned long)g->bytes, (unsigned long)first,
                (int)stage_out[s][first], (int)want[first]);
            bad_stages++;
        }
    }
    return bad_stages;
}

bool logits_match(int n) {
    const lab7_golden* g = golden(n, (int)LAB7_CNN_HW_NUM_STAGES-1);
    return g != nullptr && std::memcmp(logits, data_at(g->off), sizeof(logits)) == 0;
}

uint32_t byte_sum(const uint8_t* p, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; i++) {
        s += p[i];
    }
    return s;
}

}

int lab7_tests(uint32_t runs) {
    std::printf("\nlab 7 cnn on the tpu (6 convolutions + dense 1 on the tpu, pools and dense 2 on the cpu)\n");
    if (!read_data() || byte_sum(data_at(0), LAB7_CNN_HW_BLOB_BYTES) != LAB7_CNN_HW_BLOB_SUM) {
        std::printf("  FAIL: lab 7 data missing or does not match lab7_cnn_hw.h (rerun export_lab7.py, rebuild)\n");
        return 1;
    }
    const uint32_t images = LAB7_CNN_HW_NUM_IMAGES;
    runs = runs < images ? images : runs > LAB7_MAX_RUNS ? LAB7_MAX_RUNS : runs;
    std::memset(stats, 0, sizeof(stats));
    int errors = 0;
    double min_us = 1e30, max_us = 0;
    uint32_t wrong_logits = 0;

    //every image once, checked layer by layer
    for (uint32_t n = 0; n < images; n++) {
        double us = 0;
        if (!run_inference((int)n, true, &us)) {
            return errors+1;
        }
        min_us = us < min_us ? us : min_us;
        max_us = us > max_us ? us : max_us;
        const int bad = check_stages((int)n);
        const int cls = top1();
        const bool cls_ok = cls == lab7_cnn_hw_top1[n];
        std::printf("  image %lu: %.0f us, top-1 %d (lab 7: %d) %s, %s\n", (unsigned long)n, us, cls,
            (int)lab7_cnn_hw_top1[n], cls_ok ? "ok" : "WRONG",
            bad == 0 ? "every layer matches" : "layers differ");
        errors += bad+(cls_ok ? 0 : 1);
    }
    //more inferences through the same images, logits checked
    for (uint32_t r = images; r < runs; r++) {
        double us = 0;
        const int n = (int)(r%images);
        if (!run_inference(n, false, &us)) {
            return errors+1;
        }
        min_us = us < min_us ? us : min_us;
        max_us = us > max_us ? us : max_us;
        if (!logits_match(n)) {
            if (wrong_logits < 5) {
                std::printf("  FAIL: inference %lu (image %d): logits differ\n", (unsigned long)r, n);
            }
            wrong_logits++;
        }
    }
    errors += (int)wrong_logits;

    const double avg_us = stats[8].us/runs;
    uint64_t clocks = 0;
    std::printf("  %lu inferences; per layer:\n", (unsigned long)runs);
    std::printf("  layer          avg time (us)  share  tpu clocks\n");
    for (int r = 0; r < NUM_ROWS-1; r++) {
        const double us = stats[r].us/runs;
        clocks += stats[r].clocks/runs;
        std::printf("  %-14s %13.1f %5.1f%% %11llu\n", row_names[r], us, 100.0*us/avg_us,
            (unsigned long long)(stats[r].clocks/runs));
    }
    std::printf("  average per inference: %.0f us (min %.0f, max %.0f), %.1f inferences/s\n", avg_us, min_us, max_us,
        1e6/avg_us);
    std::printf("  tpu busy: %.0f us per inference (%.0f%% of the average, at 150 MHz); %.1f M macs, %.2f gops\n",
        (double)clocks/150.0, 100.0*(double)clocks/150.0/avg_us, LAB7_CNN_HW_MACS/1e6,
        2.0*LAB7_CNN_HW_MACS/avg_us/1e3);
    if (errors == 0) {
        std::printf("  every image matches; lab 7's own board run took 281.7 ms (its accelerator) and 934.1 ms (cpu)\n");
    }
    return errors;
}
