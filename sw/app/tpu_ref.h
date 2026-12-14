#pragma once

#include <cstdint>

#include "tpu.h"

//software model of one tpu job, bit-exact with the hardware
//(the same math as hw/tb/gen/gen_requant_vectors.py, which matches tflite)
//a: num_g*num_k words of 8 bytes, word g*k+kk byte i = pixel i of pixel group g, beat kk
//w: num_f*num_k words of 8 bytes, word f*k+kk byte j = filter j of filter group f, beat kk
//p: num_f*8 entries, entry f*8+j = output channel f*8+j
//depthwise jobs (job.mode = TPU_MODE_DEPTHWISE): a holds input rows y0 .. in row-aligned pb8, word
//((y-y0)*ceil(in_w/8) + x/8)*channels + c, byte x%8; w the block-diagonal words, word f*72 + 9c + 3dy + dx,
//byte c; pixels outside the image read as in_zp
//o: num_g*o_stride words of 8 bytes; writes only the num_f*8 output words of each pixel group
//and leaves the stride gap untouched, like the hardware
void tpu_ref_job(const tpu_job& job, const int8_t* a, const int8_t* w, const tpu_param* p, int8_t* o);

//tflite MultiplyByQuantizedMultiplier: x * mult * 2^(shift-31), shift > 0 = left shift
int32_t tpu_ref_mbqm(int32_t x, int32_t mult, int shift);

//one output: tflite requant of an int32 accumulator
int8_t tpu_ref_requant(int32_t acc, int32_t bias, int32_t mult, uint32_t rshift, int zp, int lo, int hi);
