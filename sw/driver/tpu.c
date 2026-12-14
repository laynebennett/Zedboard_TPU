//bare-metal driver for the tpu block design, see tpu.h

#include "tpu.h"

#include <xil_io.h>
#include <xaxicdma_hw.h>
#include <xtime_l.h>

uint32_t tpu_read(uint32_t offset) {
    return Xil_In32(TPU_REGS_BASE+offset);
}

void tpu_write(uint32_t offset, uint32_t value) {
    Xil_Out32(TPU_REGS_BASE+offset, value);
}

uint32_t tpu_version(void) {
    return tpu_read(TPU_VERSION);
}

void tpu_soft_reset(void) {
    tpu_write(TPU_CTRL, TPU_CTRL_SOFT_RESET);
    tpu_write(TPU_STATUS, TPU_STATUS_DONE | TPU_STATUS_ERROR);
}

int tpu_start(const tpu_job* job) {
    uint32_t q = (uint32_t)(uint8_t)job->out_zp
        | ((uint32_t)(uint8_t)job->act_min << 8)
        | ((uint32_t)(uint8_t)job->act_max << 16);
    tpu_write(TPU_STATUS, TPU_STATUS_DONE | TPU_STATUS_ERROR);
    tpu_write(TPU_NUM_G, job->num_g);
    tpu_write(TPU_NUM_K, job->num_k);
    tpu_write(TPU_NUM_F, job->num_f);
    tpu_write(TPU_A_BASE, job->a_base);
    tpu_write(TPU_W_BASE, job->w_base);
    tpu_write(TPU_O_BASE, job->o_base);
    tpu_write(TPU_O_STRIDE, job->o_stride);
    tpu_write(TPU_P_BASE, job->p_base);
    tpu_write(TPU_QPARAM, q);
    tpu_write(TPU_MODE, job->mode);
    if (job->mode == TPU_MODE_DEPTHWISE) {
        tpu_write(TPU_IN_W, job->in_w);
        tpu_write(TPU_IN_H, job->in_h);
        tpu_write(TPU_STRIDE, job->stride);
        tpu_write(TPU_IN_ZP, (uint32_t)(uint8_t)job->in_zp);
        tpu_write(TPU_Y0, job->y0);
        tpu_write(TPU_OUT_Y0, job->out_y0);
    }
    tpu_write(TPU_CTRL, TPU_CTRL_START);
    if (tpu_read(TPU_STATUS) & TPU_STATUS_ERROR) {//the core rejects a start while busy or with g/f = 0 or k < 8
        tpu_write(TPU_STATUS, TPU_STATUS_ERROR);
        return -1;
    }
    return 0;
}

int tpu_busy(void) {
    return (tpu_read(TPU_STATUS) & TPU_STATUS_BUSY) != 0;
}

int tpu_wait(uint32_t timeout_us) {
    XTime t0, t;
    XTime limit = (XTime)timeout_us*(COUNTS_PER_SECOND/1000000u);
    uint32_t s;
    XTime_GetTime(&t0);
    for (;;) {
        s = tpu_read(TPU_STATUS);
        if (s & TPU_STATUS_DONE) {
            break;
        }
        XTime_GetTime(&t);
        if (t-t0 > limit) {
            return -2;
        }
    }
    tpu_write(TPU_STATUS, TPU_STATUS_DONE | TPU_STATUS_ERROR);
    return (s & TPU_STATUS_ERROR) ? -1 : 0;
}

uint32_t tpu_cycles(void) {
    return tpu_read(TPU_CYCLES);
}

uint32_t tpu_tiles(void) {
    return tpu_read(TPU_TILES);
}

void tpu_cdma_reset(void) {
    Xil_Out32(TPU_CDMA_BASE+XAXICDMA_CR_OFFSET, XAXICDMA_CR_RESET_MASK);
    while (Xil_In32(TPU_CDMA_BASE+XAXICDMA_CR_OFFSET) & XAXICDMA_CR_RESET_MASK) {
    }
}

int tpu_cdma_copy(uint32_t dst, uint32_t src, uint32_t len) {
    uint32_t s;
    while (!(Xil_In32(TPU_CDMA_BASE+XAXICDMA_SR_OFFSET) & XAXICDMA_SR_IDLE_MASK)) {
    }
    Xil_Out32(TPU_CDMA_BASE+XAXICDMA_DSTADDR_OFFSET, dst);
    Xil_Out32(TPU_CDMA_BASE+XAXICDMA_SRCADDR_OFFSET, src);
    Xil_Out32(TPU_CDMA_BASE+XAXICDMA_BTT_OFFSET, len);//writing btt starts the copy
    do {
        s = Xil_In32(TPU_CDMA_BASE+XAXICDMA_SR_OFFSET);
    } while (!(s & XAXICDMA_SR_IDLE_MASK));
    if (s & XAXICDMA_SR_ERR_ALL_MASK) {
        tpu_cdma_reset();//an error halts the cdma until it is reset
        return -1;
    }
    return 0;
}

void tpu_buf_write(uint32_t dst, const void* src, uint32_t len) {
    const uint32_t* p = (const uint32_t*)src;
    uint32_t i;
    for (i = 0; i < len/4u; i++) {
        Xil_Out32(dst+4u*i, p[i]);
    }
}

void tpu_buf_read(void* dst, uint32_t src, uint32_t len) {
    uint32_t* p = (uint32_t*)dst;
    uint32_t i;
    for (i = 0; i < len/4u; i++) {
        p[i] = Xil_In32(src+4u*i);
    }
}

void tpu_buf_fill(uint32_t dst, uint32_t value, uint32_t len) {
    uint32_t i;
    for (i = 0; i < len/4u; i++) {
        Xil_Out32(dst+4u*i, value);
    }
}
