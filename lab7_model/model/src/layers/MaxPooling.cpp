#include "MaxPooling.h"

#include <iostream>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

// Compute the MaxPooling for the layer data
void MaxPoolingLayer::computeNaive(const LayerData& dataIn) const {
    const auto& inDims = dataIn.getParams().dims;   // H, W, C
    const auto& outDims = getOutputParams().dims;   // outH, outW, C

    const size_t H = inDims[0];
    const size_t W = inDims[1];
    const size_t C = inDims[2];

    const size_t outH = outDims[0];
    const size_t outW = outDims[1];

    for (size_t p = 0; p < outH; ++p) {
        for (size_t q = 0; q < outW; ++q) {
            for (size_t c = 0; c < C; ++c) {
                fp32 maxVal = -std::numeric_limits<fp32>::infinity();

                for (size_t r = 0; r < 2; ++r) {
                    for (size_t s = 0; s < 2; ++s) {
                        const size_t y = p * 2 + r;
                        const size_t x = q * 2 + s;

                        if (y < H && x < W) {
                            const size_t inIdx = ((y * W + x) * C + c);
                            const fp32 val = dataIn.get<fp32>(inIdx);
                            if (val > maxVal) maxVal = val;
                        }
                    }
                }

                const size_t outIdx = ((p * outW + q) * C + c);
                getOutputData().get<fp32>(outIdx) = maxVal;
            }
        }
    }
}
// Compute the convolution using threads
void MaxPoolingLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using a tiled approach
void MaxPoolingLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void MaxPoolingLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}
// No multiply-accumulate in this layer: reuse the naive implementation (softmax stays fp32)
void MaxPoolingLayer::computeAccelerated(const LayerData& dataIn) const {
    computeNaive(dataIn);
}
}  // namespace ML
