#include "tpu_tests.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tpu.h"
#include "tpu_core_jobs.h"
#include "tpu_ref.h"

#ifdef ZEDBOARD
#include <xil_cache.h>
#include <xtime_l.h>
#endif

namespace {

int errors = 0;
const int8_t sentinel = (int8_t)(TPU_TEST_SENTINEL & 0xffu);

//runs the model on one job into a sentinel-filled copy of its o_buf region
void ref_run(const tpu_test_job& t, std::vector<int8_t>& o) {
    o.assign(8u*t.o_words, sentinel);
    tpu_ref_job(t.job, t.a, t.w, t.p, o.data());
}

//number of bytes that differ from the expected region; the first one goes to *first
uint32_t count_diff(const int8_t* got, const tpu_test_job& t, uint32_t* first) {
    uint32_t bad = 0;
    for (uint32_t i = 0; i < 8u*t.o_words; i++) {
        if (got[i] != t.o[i]) {
            if (bad == 0) {
                *first = i;
            }
            bad++;
        }
    }
    return bad;
}

void ref_tests() {
    std::vector<int8_t> o;
    uint32_t first = 0;
    std::printf("software model vs expected outputs\n");
    for (uint32_t n = 0; n < TPU_TEST_NUM_JOBS; n++) {
        const tpu_test_job& t = tpu_test_jobs[n];
        ref_run(t, o);
        uint32_t bad = count_diff(o.data(), t, &first);
        if (bad != 0) {
            std::printf("  FAIL: job %lu (%s): %lu wrong bytes, first at word %lu byte %lu (got %d, want %d)\n",
                (unsigned long)n, t.name, (unsigned long)bad, (unsigned long)(first/8u), (unsigned long)(first%8u),
                (int)o[first], (int)t.o[first]);
            errors++;
        } else {
            std::printf("  job %lu ok: %s\n", (unsigned long)n, t.name);
        }
    }
}

#ifdef ZEDBOARD

void fail(const char* what) {
    std::printf("  FAIL: %s\n", what);
    errors++;
}

const uint32_t obuf_bytes = 8u*TPU_ABUF_WORDS;
uint8_t o_back[8u*TPU_ABUF_WORDS] __attribute__((aligned(64)));//o_buf copied back to ddr
uint8_t o_fill[8u*TPU_ABUF_WORDS] __attribute__((aligned(64)));//sentinel source for the cdma

double us_since(XTime t0) {
    XTime t;
    XTime_GetTime(&t);
    return (double)(t-t0)*1e6/(double)COUNTS_PER_SECOND;
}

//ddr -> buffer copy; flush first so the cdma reads what the cpu wrote
int to_buf(uint32_t dst, const void* src, uint32_t len) {
    Xil_DCacheFlushRange((INTPTR)src, len);
    return tpu_cdma_copy(dst, (uint32_t)(uintptr_t)src, len);
}

//buffer -> ddr copy; invalidate after so the cpu reads what the cdma wrote
int from_buf(void* dst, uint32_t src, uint32_t len) {
    Xil_DCacheFlushRange((INTPTR)dst, len);//no dirty line may be written back over the copy
    int r = tpu_cdma_copy((uint32_t)(uintptr_t)dst, src, len);
    Xil_DCacheInvalidateRange((INTPTR)dst, len);
    return r;
}

void fill_obuf() {
    if (to_buf(TPU_OBUF_BASE, o_fill, obuf_bytes) != 0) {
        fail("cdma error while filling o_buf");
    }
}

//copies a job's a/w/p data into the buffers, returns the time in us
double load_job(const tpu_test_job& t) {
    XTime t0;
    XTime_GetTime(&t0);
    if (to_buf(TPU_ABUF_ADDR(t.job.a_base), t.a, 8u*t.a_words) != 0
        || to_buf(TPU_WBUF_ADDR(t.job.w_base), t.w, 8u*t.w_words) != 0
        || to_buf(TPU_PBUF_ADDR(t.job.p_base), t.p, 16u*t.p_entries) != 0) {
        fail("cdma error while loading a/w/p");
    }
    return us_since(t0);
}

//reads back all of o_buf and compares the job's region with the expected output
//and every other byte with the sentinel
void check_obuf(const tpu_test_job& t) {
    const uint32_t lo = 8u*t.job.o_base;
    const uint32_t hi = lo+8u*t.o_words;
    XTime t0;
    XTime_GetTime(&t0);
    if (from_buf(o_back, TPU_OBUF_BASE, obuf_bytes) != 0) {
        fail("cdma error while reading o_buf");
        return;
    }
    double us = us_since(t0);
    uint32_t bad = 0, first = 0;
    for (uint32_t i = 0; i < obuf_bytes; i++) {
        int8_t want = (i >= lo && i < hi) ? t.o[i-lo] : sentinel;
        if ((int8_t)o_back[i] != want) {
            if (bad == 0) {
                first = i;
            }
            bad++;
        }
    }
    if (bad != 0) {
        int8_t want = (first >= lo && first < hi) ? t.o[first-lo] : sentinel;
        std::printf("  FAIL: %lu wrong o_buf bytes, first at o_buf word %lu byte %lu (got %d, want %d)%s\n",
            (unsigned long)bad, (unsigned long)(first/8u), (unsigned long)(first%8u), (int)(int8_t)o_back[first],
            (int)want, (first >= lo && first < hi) ? "" : ", outside the job's outputs");
        errors++;
    } else {
        std::printf("  o_buf ok (%lu output words; all 128 KB read back in %.0f us)\n", (unsigned long)t.o_words, us);
    }
}

void run_job(uint32_t n) {
    const tpu_test_job& t = tpu_test_jobs[n];
    const tpu_job& j = t.job;
    const uint32_t want_tiles = j.num_g*j.num_f;
    const uint32_t k = j.mode == TPU_MODE_DEPTHWISE ? 72u : j.num_k;
    const uint32_t ideal = want_tiles*k;
    std::vector<int8_t> o;
    XTime t0;

    std::printf("job %lu: %s (%s, g %lu, k %lu, f %lu)\n", (unsigned long)n, t.name,
        j.mode == TPU_MODE_DEPTHWISE ? "depthwise" : "1x1", (unsigned long)j.num_g, (unsigned long)k,
        (unsigned long)j.num_f);
    fill_obuf();
    double load_us = load_job(t);

    XTime_GetTime(&t0);
    if (tpu_start(&j) != 0) {
        fail("start rejected");
        return;
    }
    int r = tpu_wait(100000u);
    double run_us = us_since(t0);
    if (r == -2) {
        fail("timeout, done never set");
        tpu_soft_reset();
        return;
    }
    if (r == -1) {
        fail("error bit set during the job (param underrun?)");
    }

    XTime_GetTime(&t0);
    ref_run(t, o);
    double cpu_us = us_since(t0);

    uint32_t cycles = tpu_cycles();
    uint32_t tiles = tpu_tiles();
    double tpu_us = (double)cycles/(TPU_CLOCK_HZ/1e6);
    std::printf("  %lu cycles (ideal %lu, overhead %ld), %lu tiles\n", (unsigned long)cycles, (unsigned long)ideal,
        (long)cycles-(long)ideal, (unsigned long)tiles);
    std::printf("  tpu %.2f us, cpu model %.1f us (%.0fx); a/w/p load %.0f us, start to done seen by cpu %.1f us\n",
        tpu_us, cpu_us, cpu_us/tpu_us, load_us, run_us);
    if (tiles != want_tiles) {
        fail("tiles register wrong");
    }
    if (cycles < ideal || cycles > ideal+64u) {//simulation: ideal + 38 (1x1) or + 45 (depthwise) at bram latency 1
        fail("cycles out of range");
    }
    check_obuf(t);
}

void test_bad_start() {
    tpu_job j = tpu_test_jobs[0].job;
    std::printf("bad start (k = 4)\n");
    j.num_k = 4;
    if (tpu_start(&j) != -1) {
        fail("k = 4 was not rejected");
    } else if (tpu_busy()) {
        fail("core busy after a rejected start");
    } else {
        std::printf("  rejected, error bit set and cleared\n");
    }
}

void test_soft_reset() {
    const tpu_test_job& t = tpu_test_jobs[TPU_TEST_NUM_JOBS-1];//the longest job
    std::printf("soft reset during a job, then rerun\n");
    fill_obuf();
    load_job(t);
    if (tpu_start(&t.job) != 0) {
        fail("start rejected");
        return;
    }
    tpu_soft_reset();
    if (tpu_busy()) {
        fail("still busy after soft reset");
        return;
    }
    fill_obuf();
    if (tpu_start(&t.job) != 0 || tpu_wait(100000u) != 0) {
        fail("rerun after soft reset failed");
        return;
    }
    check_obuf(t);
}

void hw_tests() {
    std::printf("tpu hardware\n");
    std::memset(o_fill, (int)(uint8_t)sentinel, sizeof(o_fill));
    tpu_cdma_reset();
    tpu_soft_reset();

    uint32_t version = tpu_version();
    uint32_t config = tpu_read(TPU_CONFIG);
    std::printf("version 0x%08lx, config 0x%08lx (array %lu x %lu)\n", (unsigned long)version,
        (unsigned long)config, (unsigned long)(config & 0xffu), (unsigned long)((config >> 8) & 0xffu));
    if (version != TPU_VERSION_V2) {
        fail("unexpected version (wrong bitstream or address map?)");
        return;//the rest would only hang or fail
    }

    test_bad_start();
    for (uint32_t n = 0; n < TPU_TEST_NUM_JOBS; n++) {
        run_job(n);
    }
    test_soft_reset();
}

#endif

}

int tpu_tests() {
    errors = 0;
    ref_tests();
#ifdef ZEDBOARD
    hw_tests();
#endif
    if (errors == 0) {
        std::printf("\nALL TPU TESTS PASSED\n");
    } else {
        std::printf("\n%d TPU TEST FAILURES\n", errors);
    }
    return errors;
}
