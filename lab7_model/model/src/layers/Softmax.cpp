#include "Softmax.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

void SoftmaxLayer::applyActivation(std::vector<fp32>& logits) const {
    const fp32 maxLogit = *std::max_element(logits.begin(), logits.end());
    fp32 denom = 0.0f;

    for (fp32& value : logits) {
        value = std::exp(value - maxLogit);
        denom += value;
    }

    for (fp32& value : logits) {
        value /= denom;
    }
}

void SoftmaxLayer::computeNaive(const LayerData& dataIn) const {
    const std::size_t numElements = getOutputParams().flat_count();

    std::vector<fp32> logits(numElements);
    for (std::size_t i = 0; i < numElements; i++) {
        logits[i] = dataIn.get<fp32>(i);
    }

    applyActivation(logits);

    LayerData& outData = getOutputData();
    for (std::size_t i = 0; i < numElements; i++) {
        outData.get<fp32>(i) = logits[i];
    }
}

// Compute the dense layer using threads
void SoftmaxLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the dense layer using a tiled approach
void SoftmaxLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the dense layer using SIMD
void SoftmaxLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// No multiply-accumulate in this layer: reuse the naive implementation (softmax stays fp32)
void SoftmaxLayer::computeAccelerated(const LayerData& dataIn) const {
    computeNaive(dataIn);
}
}  // namespace ML
