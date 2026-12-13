#include "tpu_ref.h"

#include <cstdint>

namespace {

//saturating rounding doubling high multiply (gemmlowp / tflite)
int32_t srdhm(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) {
        return INT32_MAX;
    }
    int64_t ab = (int64_t)a*(int64_t)b;
    int64_t s = ab+(ab >= 0 ? ((int64_t)1 << 30) : (1-((int64_t)1 << 30)));
    return (int32_t)(s >= 0 ? (s >> 31) : -((-s) >> 31));//divide by 2^31 rounding toward zero
}

//rounding divide by a power of two (round half away from zero)
int32_t rdbpot(int32_t x, uint32_t e) {
    int32_t mask = (int32_t)((1u << e)-1u);
    int32_t rem = x & mask;
    int32_t thr = (mask >> 1)+(x < 0 ? 1 : 0);
    return (x >> e)+(rem > thr ? 1 : 0);//arithmetic shift, as in gcc
}

}

int8_t tpu_ref_requant(int32_t acc, int32_t bias, int32_t mult, uint32_t rshift, int zp, int lo, int hi) {
    int32_t x = (int32_t)((uint32_t)acc+(uint32_t)bias);//32-bit wraparound, like the hardware adder
    int64_t y = (int64_t)rdbpot(srdhm(x, mult), rshift & 31u)+zp;
    if (y < lo) {
        y = lo;
    }
    if (y > hi) {
        y = hi;
    }
    return (int8_t)y;
}

void tpu_ref_job(const tpu_job& job, const int8_t* a, const int8_t* w, const tpu_param* p, int8_t* o) {
    const uint32_t k_n = job.num_k;
    for (uint32_t g = 0; g < job.num_g; g++) {
        for (uint32_t f = 0; f < job.num_f; f++) {
            for (uint32_t c = 0; c < 8; c++) {
                const tpu_param& q = p[f*8+c];
                int8_t* word = o+8u*(g*job.o_stride+f*8+c);
                for (uint32_t i = 0; i < 8; i++) {
                    int32_t acc = 0;
                    for (uint32_t k = 0; k < k_n; k++) {
                        acc += (int32_t)a[8u*(g*k_n+k)+i]*(int32_t)w[8u*(f*k_n+k)+c];
                    }
                    word[i] = tpu_ref_requant(acc, q.bias, q.mult, q.rshift, job.out_zp, job.act_min, job.act_max);
                }
            }
        }
    }
}
