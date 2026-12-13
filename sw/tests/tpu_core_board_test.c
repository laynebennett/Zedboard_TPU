//board test for the tpu block design: runs the 7 jobs tpu_core_tb checks in simulation, on the zedboard
//for every job: fill all of o_buf with a sentinel, copy a/w/p from ddr with the cdma, run the job,
//copy all of o_buf back and compare it word for word (job outputs, stride gaps and every word outside the job)
//also checks version/config, a rejected start (k = 4), cycles/tiles, and a soft reset in the middle of a job
//output goes to the uart (115200 8n1)

#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include <xil_cache.h>
#include <xtime_l.h>

#include "tpu.h"
#include "tpu_core_jobs.h"

#define OBUF_BYTES (8u*TPU_ABUF_WORDS)

static uint8_t o_back[OBUF_BYTES] __attribute__((aligned(64)));//o_buf copied back to ddr
static uint8_t o_fill[OBUF_BYTES] __attribute__((aligned(64)));//sentinel source for the cdma

static int errors;

static double us_since(XTime t0) {
    XTime t;
    XTime_GetTime(&t);
    return (double)(t-t0)*1e6/(double)COUNTS_PER_SECOND;
}

static void fail(const char* what) {
    printf("  FAIL: %s\r\n", what);
    errors++;
}

//ddr -> buffer copy; flush first so the cdma reads what the cpu wrote
static int to_buf(uint32_t dst, const void* src, uint32_t len) {
    Xil_DCacheFlushRange((INTPTR)src, len);
    return tpu_cdma_copy(dst, (uint32_t)(uintptr_t)src, len);
}

//buffer -> ddr copy; invalidate after so the cpu reads what the cdma wrote
static int from_buf(void* dst, uint32_t src, uint32_t len) {
    int r;
    Xil_DCacheFlushRange((INTPTR)dst, len);//no dirty lines may be written back over the copy
    r = tpu_cdma_copy((uint32_t)(uintptr_t)dst, src, len);
    Xil_DCacheInvalidateRange((INTPTR)dst, len);
    return r;
}

static void fill_obuf(void) {
    if (to_buf(TPU_OBUF_BASE, o_fill, OBUF_BYTES) != 0) {
        fail("cdma error while filling o_buf");
    }
}

//loads a job's a/w/p data, returns the copy time in us
static double load_job(const tpu_test_job* t) {
    XTime t0;
    XTime_GetTime(&t0);
    if (to_buf(TPU_ABUF_ADDR(t->job.a_base), t->a, 8u*t->a_words) != 0
        || to_buf(TPU_WBUF_ADDR(t->job.w_base), t->w, 8u*t->w_words) != 0
        || to_buf(TPU_PBUF_ADDR(t->job.p_base), t->p, 16u*t->p_entries) != 0) {
        fail("cdma error while loading a/w/p");
    }
    return us_since(t0);
}

//compares all of o_buf with the expected job output and the sentinel everywhere else
static void check_obuf(const tpu_test_job* t) {
    uint32_t lo = 8u*t->job.o_base;
    uint32_t hi = lo+8u*t->o_words;
    uint32_t i, bad = 0, first = 0;
    int8_t want;
    double us;
    XTime t0;
    XTime_GetTime(&t0);
    if (from_buf(o_back, TPU_OBUF_BASE, OBUF_BYTES) != 0) {
        fail("cdma error while reading o_buf");
        return;
    }
    us = us_since(t0);
    for (i = 0; i < OBUF_BYTES; i++) {
        want = (i >= lo && i < hi) ? t->o[i-lo] : (int8_t)(TPU_TEST_SENTINEL & 0xffu);
        if ((int8_t)o_back[i] != want) {
            if (bad == 0) {
                first = i;
            }
            bad++;
        }
    }
    if (bad != 0) {
        printf("  FAIL: %lu wrong o_buf bytes, first at word %lu byte %lu (got %d, want %d)\r\n",
            (unsigned long)bad, (unsigned long)(first/8u), (unsigned long)(first%8u), (int)(int8_t)o_back[first],
            (int)((first >= lo && first < hi) ? t->o[first-lo] : (int8_t)(TPU_TEST_SENTINEL & 0xffu)));
        errors++;
    } else {
        printf("  o_buf ok (%lu output words, 128 KB read back in %.0f us)\r\n", (unsigned long)t->o_words, us);
    }
}

static void run_job(uint32_t n) {
    const tpu_test_job* t = &tpu_test_jobs[n];
    const tpu_job* j = &t->job;
    uint32_t want_tiles = j->num_g*j->num_f;
    uint32_t ideal = want_tiles*j->num_k;
    uint32_t cycles, tiles;
    double load_us, run_us;
    XTime t0;
    int r;

    printf("job %lu: %s (g %lu, k %lu, f %lu)\r\n", (unsigned long)n, t->name,
        (unsigned long)j->num_g, (unsigned long)j->num_k, (unsigned long)j->num_f);
    fill_obuf();
    load_us = load_job(t);

    XTime_GetTime(&t0);
    if (tpu_start(j) != 0) {
        fail("start rejected");
        return;
    }
    r = tpu_wait(100000u);
    run_us = us_since(t0);
    if (r == -2) {
        fail("timeout, done never set");
        tpu_soft_reset();
        return;
    }
    if (r == -1) {
        fail("error bit set during the job (param underrun?)");
    }

    cycles = tpu_cycles();
    tiles = tpu_tiles();
    printf("  %lu cycles (ideal %lu, overhead %ld), %lu tiles, %.2f us at 150 MHz; "
        "a/w/p load %.0f us, start to done seen by cpu %.1f us\r\n",
        (unsigned long)cycles, (unsigned long)ideal, (long)cycles-(long)ideal, (unsigned long)tiles,
        (double)cycles/150.0, load_us, run_us);
    if (tiles != want_tiles) {
        fail("tiles register wrong");
    }
    if (cycles < ideal || cycles > ideal+64u) {//simulation gives ideal + 38 at bram latency 1
        fail("cycles out of range");
    }
    check_obuf(t);
}

static void test_bad_start(void) {
    tpu_job j = tpu_test_jobs[0].job;
    printf("bad start (k = 4)\r\n");
    j.num_k = 4;
    if (tpu_start(&j) != -1) {
        fail("k = 4 was not rejected");
    } else if (tpu_busy()) {
        fail("core busy after a rejected start");
    } else {
        printf("  rejected, error bit set and cleared\r\n");
    }
}

static void test_soft_reset(void) {
    const tpu_test_job* t = &tpu_test_jobs[6];//the longest job
    printf("soft reset during a job, then rerun\r\n");
    fill_obuf();
    load_job(t);
    if (tpu_start(&t->job) != 0) {
        fail("start rejected");
        return;
    }
    tpu_soft_reset();
    if (tpu_busy()) {
        fail("still busy after soft reset");
        return;
    }
    fill_obuf();
    if (tpu_start(&t->job) != 0 || tpu_wait(100000u) != 0) {
        fail("rerun after soft reset failed");
        return;
    }
    check_obuf(t);
}

int main(void) {
    uint32_t n, version, config;

    printf("\r\ntpu board test\r\n");
    memset(o_fill, (int)(TPU_TEST_SENTINEL & 0xffu), sizeof(o_fill));
    tpu_cdma_reset();
    tpu_soft_reset();

    version = tpu_version();
    config = tpu_read(TPU_CONFIG);
    printf("version 0x%08lx, config 0x%08lx (array %lu x %lu)\r\n", (unsigned long)version,
        (unsigned long)config, (unsigned long)(config & 0xffu), (unsigned long)((config >> 8) & 0xffu));
    if (version != 0x00010000u) {
        fail("unexpected version (wrong address map or bitstream?)");
    }

    test_bad_start();
    for (n = 0; n < TPU_TEST_NUM_JOBS; n++) {
        run_job(n);
    }
    test_soft_reset();

    if (errors == 0) {
        printf("\r\nALL PASSED (%lu jobs)\r\n", (unsigned long)TPU_TEST_NUM_JOBS);
    } else {
        printf("\r\n%d FAILURES\r\n", errors);
    }
    return 0;
}
