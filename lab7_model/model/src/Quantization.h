#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace quant {

struct QuantParams {
    float IxMax;
    float IxAvg;
    float WxMax;
};

void setBits(int bits);   // 2..8 for quantized, 32 for plain fp32
int getBits();

// Clip the calibrated max before computing the scales, only used below 8 bits (1.0 = no clipping).
// With a plain max the few big values set the scale and most values round to 0 at 4 and 2 bits.
void setClip(float act, float weight);
float getClipAct();
float getClipWeight();

QuantParams makeQuantParams(float ixMax, float ixAvg, float wxMax);

float computeSi(float IxMax, float IxAvg);

float computeSw(float WxMax);

float computeSb(float Si, float Sw);

int8_t quantizezi(float IxAvg, float Si);

int8_t quantizeix(float Si, float Ix, int8_t zi);

int8_t quantizewx(float Sw, float Wx);

int32_t quantizebx(float Sb, float Bx);

float dequantizeIx(float Si, int8_t ix, int8_t zi);

}  // namespace quant