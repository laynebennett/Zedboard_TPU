#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "Quantization.h"

namespace ML {
// Per-layer data that only depends on the weights and the quantization settings. Built on the first
// accelerated call, so repeated inferences do not pay for re-quantizing weights.
//
// The MAC multiplies raw quantized activation x weight. The zero point is folded into the bias:
//   sum((xq - zi) * w) + bq  ==  sum(xq * w) + (bq - zi * sum(w))
// so the hardware inputs stay N bits wide (xq - zi would need N+1 bits) and results match computeNaive exactly.
struct AccelCache {
    bool valid = false;
    int bits = 0;
    quant::QuantParams qp{};
    float Si = 0.0f, invSb = 1.0f;
    int8_t zi = 0;
    size_t n = 0;                // length of each dot product
    size_t M = 0;                // output channels / neurons
    std::vector<int8_t> wT;      // [M][n]: weights of each output channel, contiguous
    std::vector<int32_t> bias;   // bq[m] - zi * sum(wT[m])

    bool matches(int b, const quant::QuantParams& q) const {
        return valid && b == bits && q.IxMax == qp.IxMax && q.IxAvg == qp.IxAvg && q.WxMax == qp.WxMax;
    }
};
}  // namespace ML
