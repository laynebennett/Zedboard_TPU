#include "Quantization.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace quant {


// - Ix input elements of the layer (fp32)
// - Wx weight elements of the layer (fp32)
// - Bx bias elements of the layer (fp32)
// - Si scale of the input of the layer (fp32)
// - Sw scale of weights of the layer (fp32)
// - Sb scale of biases of the layer (fp32)

QuantParams makeQuantParams(float ixMax, float ixAvg, float wxMax) {
    QuantParams qp{};
    qp.IxMax = ixMax;
    qp.IxAvg = ixAvg;
    qp.WxMax = wxMax;
    return qp;
}

static int g_bits = 8;

void setBits(int bits) { g_bits = bits; }
int getBits() { return g_bits; }

static float g_clipAct = 1.0f;
static float g_clipW = 1.0f;
void setClip(float act, float weight) {
    g_clipAct = act;
    g_clipW = weight;
}
float getClipAct() { return g_clipAct; }
float getClipWeight() { return g_clipW; }
static float clipAct() { return g_bits < 8 ? g_clipAct : 1.0f; }
static float clipW() { return g_bits < 8 ? g_clipW : 1.0f; }

// Signed range for the current width: 8 bit -> [-128, 127], 4 bit -> [-8, 7], 2 bit -> [-2, 1]
static float qmax() { return static_cast<float>((1 << (g_bits - 1)) - 1); }
static float qmin() { return -static_cast<float>(1 << (g_bits - 1)); }

// ---------- Parameter computation ----------

float computeSi(float IxMax, float IxAvg) {

    float max = std::max(IxAvg, std::fabs(IxMax-IxAvg)) * clipAct();

    return qmax()/max;
}

float computeSw(float WxMax) {

    return qmax()/(WxMax * clipW());
}

float computeSb(float Si, float Sw) {

    return Si * Sw;
}

// ---------- Quantize ----------

int8_t quantizezi(float IxAvg, float Si) {

    float rounded = (-1 * std::round(IxAvg*Si));

    return static_cast<int8_t>(std::clamp(rounded, qmin(), qmax()));
}

int8_t quantizeix(float Si, float Ix, int8_t zi) {

    float rounded = (std::round(Si*Ix) + zi);

    return static_cast<int8_t>(std::clamp(rounded, qmin(), qmax()));
}

int8_t quantizewx(float Sw, float Wx) {

    float rounded = std::round(Sw*Wx);

    return static_cast<int8_t>(std::clamp(rounded, qmin(), qmax()));

}

int32_t quantizebx(float Sb, float Bx) {

    return static_cast<int32_t>(std::lround(Sb * Bx));

}

// ---------- Dequantize -----------

float dequantizeIx(float Si, int8_t ix, int8_t zi){

    return static_cast<float>((ix-zi)/Si);

}


}  // namespace quant