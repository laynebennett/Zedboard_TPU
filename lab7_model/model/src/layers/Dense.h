#pragma once

#include <vector>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"
#include "../AccelCache.h"

namespace ML {
class DenseLayer : public Layer {
   public:
    enum class ActivationType { NONE, RELU, SOFTMAX };

    DenseLayer(const LayerParams inParams,
               const LayerParams outParams,
               const LayerParams weightParams,
               const LayerParams biasParams,
               const ActivationType activation = ActivationType::NONE)
        : Layer(inParams, outParams, LayerType::DENSE),
          activationType(activation),
          weightParam(weightParams),
          weightData(weightParams),
          biasParam(biasParams),
          biasData(biasParams) {}

    // Getters
    ActivationType getActivationType() const { return activationType; }
    const LayerParams& getWeightParams() const { return weightParam; }
    const LayerParams& getBiasParams() const { return biasParam; }
    const LayerData& getWeightData() const { return weightData; }
    const LayerData& getBiasData() const { return biasData; }

    virtual void allocLayer() override {
        Layer::allocLayer();
        weightData.loadData();
        biasData.loadData();
    }

    virtual void freeLayer() override {
        Layer::freeLayer();
        weightData.freeData();
        biasData.freeData();
    }

    // Virtual functions
    virtual void computeNaive(const LayerData& dataIn) const override;
    virtual void computeThreaded(const LayerData& dataIn) const override;
    virtual void computeTiled(const LayerData& dataIn) const override;
    virtual void computeSIMD(const LayerData& dataIn) const override;
    virtual void computeAccelerated(const LayerData& dataIn) const override;

   private:
    void applyActivation(std::vector<fp32>& logits) const;

    ActivationType activationType;

    LayerParams weightParam;
    LayerData weightData;

    LayerParams biasParam;
    LayerData biasData;

    mutable AccelCache accel;  // quantized weights/bias for the MAC path, built on first use
};

}  // namespace ML