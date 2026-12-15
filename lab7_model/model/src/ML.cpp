#include <iostream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <chrono>
#include <limits>
#include <iomanip>

#include "MacDriver.h"
#include "Config.h"
#include "Model.h"
#include "Types.h"
#include "Utils.h"
#include "layers/Convolutional.h"
//#include "layers/Dense.h"
//#include "layers/Layer.h"
//#include "layers/MaxPooling.h"
//#include "layers/Softmax.h"
//#include "layers/FlattenLayer.h"
#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
#endif

#if __has_include("QuantDefault.h")
#include "QuantDefault.h"  // written by "make submission", sets DEFAULT_QBITS
#endif
#ifndef DEFAULT_QBITS
#define DEFAULT_QBITS 8
#endif

namespace ML {

// Build our ML toy model
Model buildToyModel(const Path modelPath) {
    Model model;
    logInfo("--- Building Toy Model ---");

    // --- Conv 1: L1 ---
    // Input shape: 64x64x3
    // Output shape: 60x60x32

    // You can pick how you want to implement your layers, both are allowed:

    // LayerParams conv1_inDataParam(sizeof(fp32), {64, 64, 3});
    // LayerParams conv1_outDataParam(sizeof(fp32), {60, 60, 32});
    // LayerParams conv1_weightParam(sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin");
    // LayerParams conv1_biasParam(sizeof(fp32), {32}, modelPath / "conv1_biases.bin");
    // auto conv1 = new ConvolutionalLayer(conv1_inDataParam, conv1_outDataParam, conv1_weightParam, conv1_biasParam);

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {64, 64, 3}},                                    // Input Data
        LayerParams{sizeof(fp32), {60, 60, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv1_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(1.00f, 0.44f, 0.30f));
    
    // --- Conv 2: L2 ---
    // Input shape: 60x60x32
    // Output shape: 56x56x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {60, 60, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {56, 56, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 32, 32}, modelPath / "conv2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv2_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(1.67f, 0.03f, 0.49f));

    // --- MPL 1: L3 ---
    // Input shape: 56x56x32
    // Output shape: 28x28x32

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {56, 56, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {28, 28, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl1_weights.bin"}           // Weights
    );
    // --- Conv 3: L4 ---
    // Input shape: 28x28x32
    // Output shape: 26x26x64
    
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {28, 28, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 32, 64}, modelPath / "conv3_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv3_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(4.17f, 0.05f, 0.69f));

  
    // --- Conv 4: L5 ---
    // Input shape: 26x26x64
    // Output shape: 24x24x64
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {24, 24, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv4_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv4_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(3.59f, 0.03f, 0.54f));


    // --- MPL 2: L6 ---
    // Input shape: 24x24x64
    // Output shape: 12x12x64

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {24, 24, 64}},                                    // Input Data
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl2_weights.bin"}           // Weights
    );
    // --- Conv 5: L7 ---
    // Input shape: 12x12x64
    // Output shape: 10x10x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv5_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv5_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(3.62f, 0.07f, 0.54f));

    // --- Conv 6: L8 ---
    // Input shape: 10x10x64
    // Output shape: 8x8x128

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {8, 8, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 128}, modelPath / "conv6_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {128}, modelPath / "conv6_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(5.99f, 0.13f, 0.51f));


    // --- MPL 3: L9 ---
    // Input shape: 8x8x128
    // Output shape: 4x4x128
    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {8, 8, 128}},                                     // Input Data
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl3_weights.bin"}           // Weights
    );
    // --- Flatten 1: L10 ---
    // Input shape: 4x4x128
    // Output shape: 2048

    // --- Dense 1: L11 ---
    // Input shape: 4x4x128 -> flatten to 2048
    // Output shape: 256
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Input Data (flattened implicitly before multiply)
        LayerParams{sizeof(fp32), {256}},                                         // Output Data
        LayerParams{sizeof(fp32), {2048, 256}, modelPath / "dense1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {256}, modelPath / "dense1_biases.bin"},       // Bias
        DenseLayer::ActivationType::RELU                                           // Activation
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(9.14f, 0.16f, 0.56f));


    // --- Dense 2: L12 ---
    // Input shape: 256
    // Output shape: 200
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {256}},                                         // Input Data
        LayerParams{sizeof(fp32), {200}},                                         // Output Data
        LayerParams{sizeof(fp32), {256, 200}, modelPath / "dense2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {200}, modelPath / "dense2_biases.bin"},      // Bias
        DenseLayer::ActivationType::SOFTMAX                                       // Activation
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(16.14f, 0.57f, 1.32f));

    // --- Softmax 1: L13 ---
    // Input shape: 200
    // Output shape: 200
    //model.addLayer<SoftmaxLayer>(
    //    LayerParams{sizeof(fp32), {200}},
    //    LayerParams{sizeof(fp32), {200}}
    //);
    
    return model;
}
/*
void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}
*/
void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}
/*
void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    dimVec inDims = {64, 64, 3};
    LayerData img({sizeof(fp32), inDims, basePath / "image_0.bin"});
    img.loadData();

    Timer timer("Layer Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    // Debug: print first few elements of actual vs expected to inspect differences
    std::cout << "--- Debug: first 20 elements of actual output ---" << std::endl;
    size_t flat = output.getParams().flat_count();
    for (size_t i = 0; i < 20 && i < flat; ++i) {
        std::cout << i << ": " << output.get<fp32>(i) << std::endl;
    }
    std::cout << "--- Debug: first 20 elements of expected output ---" << std::endl;
    size_t flatExp = expected.getParams().flat_count();
    for (size_t i = 0; i < 20 && i < flatExp; ++i) {
        std::cout << i << ": " << expected.get<fp32>(i) << std::endl;
    }

    output.compareWithinPrint<fp32>(expected);
}
*/

void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    dimVec inDims = {64, 64, 3};
    LayerData img({sizeof(fp32), inDims, basePath / "image_0.bin"});
    img.loadData();

    Timer timer("Layer Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    output.compareWithinPrint<fp32>(expected);
}

void runInferenceTest(const Model& model, const Path& basePath) {
    // Load an image
    logInfo("--- Running Inference Test ---");

    // Construct a LayerData object from a LayerParams one
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");
    img.loadData();

    Timer timer("Full Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inference(img, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(model.getOutputLayer().getOutputParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    output.compareWithinPrint<fp32>(expected);
}
//CHAT. I WAS NOT WRITING A TEST CASE NGL


// Writes one channel of a layer output as a greyscale PGM. The intensity range comes from the
// fp32 reference, so every bit width is drawn on the same scale. 1D outputs (dense) are drawn
// as a roughly square grid.
/*
static void dumpLayerPGM(const LayerData& out, const LayerData& ref, std::size_t layerNum, const int tag) {
    const auto& dims = out.getParams().dims;
    const std::size_t n = out.getParams().flat_count();

    std::size_t H, W, M, ch;
    if (dims.size() == 3) {
        H = dims[0];
        W = dims[1];
        M = dims[2];
        ch = std::min(kVizChannel, M - 1);
    } else {
        W = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(n))));
        H = (n + W - 1) / W;
        M = 1;
        ch = 0;
    }

    auto idxOf = [&](std::size_t y, std::size_t x) { return (y * W + x) * M + ch; };

    // Intensity range from the fp32 reference
    float lo = 1e30f, hi = -1e30f;
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            const std::size_t i = idxOf(y, x);
            if (i >= n) continue;
            const float v = ref.get<fp32>(i);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    if (hi - lo < 1e-12f) hi = lo + 1.0f;

    // Upscale small maps to roughly 256 px, nearest neighbor so quantization steps stay visible
    const std::size_t scale = std::max<std::size_t>(1, 256 / std::max(H, W));

    std::filesystem::create_directories("output");
    const std::string path = "output/layer" + std::to_string(layerNum) + "_ch" + std::to_string(ch) + "_" + std::to_string(tag) + ".pgm";

    std::ofstream f(path, std::ios::binary);
    f << "P5\n" << W * scale << " " << H * scale << "\n255\n";
    for (std::size_t y = 0; y < H * scale; ++y) {
        for (std::size_t x = 0; x < W * scale; ++x) {
            const std::size_t i = idxOf(y / scale, x / scale);
            float t = 0.0f;
            if (i < n) t = std::clamp((out.get<fp32>(i) - lo) / (hi - lo), 0.0f, 1.0f);
            f.put(static_cast<char>(static_cast<unsigned char>(t * 255.0f + 0.5f)));
        }
    }
    std::cout << "Wrote " << path << std::endl;
}
*/

// Separate progressive layer-by-layer validation that uses the actual input/output shapes for
// each stage. This keeps the original test code available for reference while allowing step-by-step
// validation as each layer is implemented.
void runProgressiveLayerTests(const Model& model, const Path& basePath) {
    logInfo("--- Running Progressive Layer Tests ---");

    // The dataset includes a separate flattened reference output before the dense layers, but the
    // framework has no explicit FLATTEN layer type. That means the dense head references are offset
    // by one compared to the in-memory layer numbering used here.
    auto expectedRefForLayer = [&](const std::size_t layerNum) {
        std::ostringstream expectedPath;
        const std::size_t refLayerNum = (layerNum >= 9) ? (layerNum + 1) : layerNum;
        expectedPath << basePath << "/image_0_data/layer_" << refLayerNum << "_output.bin";
        return expectedPath.str();
    };

    std::vector<LayerData> stageInputs;
    stageInputs.emplace_back(model[0].getInputParams(), basePath / "image_0.bin");
    stageInputs.back().loadData();

    for (std::size_t layerNum = 0; layerNum < model.getNumLayers(); ++layerNum) {
        LayerData& input = stageInputs.back();

        logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + " (progressive) ---");

        Timer timer("Layer Inference");
        timer.start();
        const LayerData& output = model.inferenceLayer(input, static_cast<int>(layerNum), Layer::InfType::NAIVE);
        timer.stop();

        const Path expectedFile = expectedRefForLayer(layerNum);
        LayerData expected(output.getParams(), expectedFile);
        expected.loadData();

        std::cout << "Layer " << layerNum << " input shape: ";
        for (std::size_t i = 0; i < input.getParams().dims.size(); ++i) {
            std::cout << input.getParams().dims[i] << (i + 1 < input.getParams().dims.size() ? "x" : "");
        }
        std::cout << " -> output shape: ";
        for (std::size_t i = 0; i < output.getParams().dims.size(); ++i) {
            std::cout << output.getParams().dims[i] << (i + 1 < output.getParams().dims.size() ? "x" : "");
        }
        std::cout << std::endl;

        output.compareWithinPrint<fp32>(expected);
        //dumpLayerPGM(output, expected, layerNum, quant::getBits());

        if (layerNum + 1 < model.getNumLayers()) {
            stageInputs.emplace_back(output);
        }
    }
}


// Layer-by-layer check of the MAC path against computeNaive, with per-layer timing.
// Both paths get the same input (the naive output of the previous layer), so an error cannot hide behind
// or compound through later layers. Conv/Dense must match EXACTLY (same integer math, same dequantize).
static int runAcceleratedTests(const Model& model, const Path& basePath) {
    logInfo("--- Running Accelerated (MAC) vs Naive Layer Tests ---");
    const std::size_t numLayers = model.getNumLayers();

    std::vector<LayerData> stage;
    stage.reserve(numLayers + 1);
    stage.emplace_back(model[0].getInputParams(), basePath / "image_0.bin");
    stage.back().loadData();

    int bad = 0;
    float totNaive = 0.0f, totAccel = 0.0f;
    for (std::size_t i = 0; i < numLayers; ++i) {
        Timer tn(std::string("Naive layer ") + std::to_string(i));
        tn.start();
        const LayerData& nOut = model.inferenceLayer(stage.back(), static_cast<int>(i), Layer::InfType::NAIVE);
        tn.stop();
        LayerData naiveCopy(nOut);

        Timer ta(std::string("Accelerated layer ") + std::to_string(i));
        ta.start();
        const LayerData& aOut = model.inferenceLayer(stage.back(), static_cast<int>(i), Layer::InfType::ACCELERATED);
        ta.stop();

        const float md = aOut.maxDiff<fp32>(naiveCopy);
        std::cout << "Layer " << i << ": max |accel - naive| = " << md << (md == 0.0f ? "  [EXACT]" : "  [MISMATCH]")
                  << "   naive " << tn.milliseconds << " ms, accel " << ta.milliseconds << " ms" << std::endl;
        if (md != 0.0f) ++bad;
        totNaive += tn.milliseconds;
        totAccel += ta.milliseconds;

        stage.emplace_back(naiveCopy);
    }

    // Final classification: naive vs accelerated vs the fp32 reference from the dataset
    const LayerData& last = stage.back();
    LayerData expected(last.getParams(), basePath / "image_0_data" / "layer_11_output.bin");
    expected.loadData();
    auto argmax = [](const LayerData& d) {
        std::size_t best = 0;
        for (std::size_t k = 1; k < d.getParams().flat_count(); ++k)
            if (d.get<fp32>(k) > d.get<fp32>(best)) best = k;
        return best;
    };
    std::cout << "Top-1 class: accelerated/naive = " << argmax(last) << ", fp32 reference = " << argmax(expected) << std::endl;
    last.compareWithinPrint<fp32>(expected);
    std::cout << "Total: naive " << totNaive << " ms, accelerated " << totAccel << " ms, bits=" << quant::getBits() << std::endl;
    std::cout << (bad ? "ACCELERATED PATH: MISMATCH in " + std::to_string(bad) + " layer(s)" : std::string("ACCELERATED PATH: all layers match naive exactly")) << std::endl;
    return bad;
}


static std::vector<int> parseBits(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(std::atoi(tok.c_str()));
    return v;
}

struct EvalResult {
    double cosine = 0.0;  // average over the images
    int top1 = 0;         // images where the top class matches the fp32 reference
    int n = 0;
};

// Whole network on every image with the given bits per layer, compared with the fp32 reference output
static EvalResult evalConfig(Model& model, const Path& basePath, const std::vector<int>& bits, int numImages) {
    model.setLayerBits(bits);
    EvalResult r;
    for (int k = 0; k < numImages; ++k) {
        const std::string name = "image_" + std::to_string(k);
        LayerData img(model[0].getInputParams(), basePath / (name + ".bin"));
        img.loadData();
        const LayerData& out = model.inference(img, Layer::InfType::NAIVE);
        LayerData ref(out.getParams(), basePath / (name + "_data") / "layer_11_output.bin");
        ref.loadData();

        const std::size_t n = out.getParams().flat_count();
        double dot = 0.0, na = 0.0, nb = 0.0;
        std::size_t best = 0, bestRef = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double a = out.get<fp32>(i), b = ref.get<fp32>(i);
            dot += a * b;
            na += a * a;
            nb += b * b;
            if (out.get<fp32>(i) > out.get<fp32>(best)) best = i;
            if (ref.get<fp32>(i) > ref.get<fp32>(bestRef)) bestRef = i;
        }
        r.cosine += (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
        r.top1 += (best == bestRef) ? 1 : 0;
        r.n++;
    }
    r.cosine /= r.n;
    return r;
}

// Which bit width can each layer take? First one layer at a time (the rest stay at 8 bit), then a greedy
// pass that starts from all 8 bit and lowers the layers with the most MACs first while the result still
// matches the 8 bit one. SWEEP_TOL is how much cosine similarity it may lose (default 0.02).
static void runPrecisionSweep(Model& model, const Path& basePath) {
    const int numImages = 3;
    const char* tolEnv = std::getenv("SWEEP_TOL");
    const double tol = tolEnv ? std::atof(tolEnv) : 0.02;
    const std::vector<std::string> names = {"conv1", "conv2", "maxpool1", "conv3", "conv4", "maxpool2",
                                            "conv5", "conv6", "maxpool3", "dense1", "dense2"};
    const std::vector<int> computeLayers = {0, 1, 3, 4, 6, 7, 9, 10};
    const std::vector<int> byMacs = {1, 4, 3, 7, 6, 0, 9, 10};  // most MACs first
    const std::size_t n = model.getNumLayers();

    std::filesystem::create_directories("output");
    std::ofstream csv("output/precision_sweep.csv");
    csv << "config,layer,bits,cosine,top1_matches,images\n";

    std::vector<int> base(n, 8);
    const EvalResult b8 = evalConfig(model, basePath, base, numImages);

    // Pick the clip for 4 and 2 bit by trying a few values with every layer at that width
    // (the clip only touches widths below 8, so it is one pair for both here).
    const std::vector<float> grid = {1.0f, 0.7f, 0.5f, 0.35f, 0.25f, 0.15f};
    float bestA = 1.0f, bestW = 1.0f;
    double bestScore = -1.0;
    std::cout << "Clip search (all layers 4 bit, then 2 bit; score = mean cosine):" << std::endl;
    for (float a : grid) {
        for (float w : grid) {
            quant::setClip(a, w);
            const double s4 = evalConfig(model, basePath, std::vector<int>(n, 4), numImages).cosine;
            if (s4 > bestScore) {
                bestScore = s4;
                bestA = a;
                bestW = w;
            }
        }
    }
    std::cout << "  best for 4 bit: act clip " << bestA << ", weight clip " << bestW << " (cosine " << bestScore << ")" << std::endl;
    if (!std::getenv("CLIP_ACT") && !std::getenv("CLIP_W")) quant::setClip(bestA, bestW);
    csv << "clip,act," << quant::getClipAct() << ",,,\n";
    csv << "clip,weight," << quant::getClipWeight() << ",,,\n";
    std::cout << "All layers 8 bit: cosine " << b8.cosine << ", top-1 " << b8.top1 << "/" << b8.n << std::endl;
    for (int b : {4, 2}) {
        const EvalResult r = evalConfig(model, basePath, std::vector<int>(n, b), numImages);
        std::cout << "All layers " << b << " bit: cosine " << r.cosine << ", top-1 " << r.top1 << "/" << r.n << std::endl;
        csv << "all," << "all," << b << "," << r.cosine << "," << r.top1 << "," << r.n << "\n";
    }

    std::cout << "\nOne layer lowered, the rest 8 bit:" << std::endl;
    for (int L : computeLayers) {
        for (int b : {4, 2}) {
            std::vector<int> cfg = base;
            cfg[L] = b;
            const EvalResult r = evalConfig(model, basePath, cfg, numImages);
            std::cout << "  " << names[L] << " @ " << b << " bit: cosine " << r.cosine << ", top-1 " << r.top1 << "/" << r.n << std::endl;
            csv << "single," << names[L] << "," << b << "," << r.cosine << "," << r.top1 << "," << r.n << "\n";
        }
    }

    std::vector<int> cfg = base;
    for (int L : byMacs) {
        for (int b : {2, 4}) {  // try the lowest first
            std::vector<int> trial = cfg;
            trial[L] = b;
            const EvalResult r = evalConfig(model, basePath, trial, numImages);
            if (r.top1 == r.n && r.cosine >= b8.cosine - tol) {
                cfg = trial;
                break;
            }
        }
    }
    if (const char* lb = std::getenv("LAYER_BITS")) {  // also report the config given on the command line
        const EvalResult r = evalConfig(model, basePath, parseBits(lb), numImages);
        std::cout << "\nLAYER_BITS=" << lb << ": cosine " << r.cosine << ", top-1 " << r.top1 << "/" << r.n << std::endl;
    }
    const EvalResult fin = evalConfig(model, basePath, cfg, numImages);
    std::cout << "\nGreedy choice (tolerance " << tol << "): ";
    for (int L : computeLayers) std::cout << names[L] << "=" << cfg[L] << " ";
    std::cout << "\n  cosine " << fin.cosine << ", top-1 " << fin.top1 << "/" << fin.n << std::endl;
    std::cout << "  LAYER_BITS=";
    for (std::size_t i = 0; i < n; ++i) std::cout << cfg[i] << (i + 1 < n ? "," : "\n");
    csv << "greedy,all,mixed," << fin.cosine << "," << fin.top1 << "," << fin.n << "\n";
    model.setLayerBits({});
}

static int check(const char* name, int32_t got, int32_t want) {
    printf("%-28s got %ld, want %ld  %s\n", name, (long)got, (long)want,
           got == want ? "PASS" : "FAIL");
    return got == want;
}

void macSelfTest() {
    int ok = 1;

    mac::resetFifo();

    // 1. 8 bit baseline: 5 - 12 - 21 + 32 = 4
    int8_t w[4] = {1, -2, 3, 4}, x[4] = {5, 6, -7, 8};
    mac::setPrecision(8);
    ok &= check("8-bit dot", mac::dot(w, x, 4), 4);

    int8_t a2[2] = {3, 3}, b2[2] = {3, 3};
    mac::setPrecision(2);
    ok &= check("2-bit wrap", mac::dot(a2, b2, 2), 2);     // 3 reads as -1, so 1+1

    int8_t c2[2] = {9, 9}, d2[2] = {9, 9};
    mac::setPrecision(4);
    ok &= check("4-bit wrap", mac::dot(c2, d2, 2), 98);    // 9 reads as -7, so 49+49

    mac::setPrecision(8);
    ok &= check("8-bit (9*9)", mac::dot(c2, d2, 2), 162);

    // 5. Accumulator restarts between packets: repeat test 1, expect 4 again
    ok &= check("repeat 8-bit dot", mac::dot(w, x, 4), 4);

    // 6. Longer vector crossing a packet boundary (MAX_PKT = 256)
    static int8_t lw[300], lx[300];
    int32_t ref = 0;
    for (int i = 0; i < 300; ++i) { lw[i] = (i % 7) - 3; lx[i] = (i % 5) - 2; ref += lw[i] * lx[i]; }
    ok &= check("300-element dot", mac::dot(lw, lx, 300), ref);

    printf("MAC self test: %s\n", ok ? "ALL PASS" : "FAILURES");
}

#ifdef ZEDBOARD
static void macProbe() {
    const uint32_t B = XPAR_AXI_FIFO_0_BASEADDR;
    auto dump = [&](const char* tag) {
        printf("%s ISR=0x%08lx TDFV=%lu RDFO=%lu\n", tag,
               (unsigned long)Xil_In32(B + XLLF_ISR_OFFSET),
               (unsigned long)Xil_In32(B + XLLF_TDFV_OFFSET),
               (unsigned long)Xil_In32(B + XLLF_RDFO_OFFSET));
    };
    Xil_Out32(B + XLLF_TDFR_OFFSET, 0xA5);   // reset TX side
    Xil_Out32(B + XLLF_RDFR_OFFSET, 0xA5);   // reset RX side
    Xil_Out32(B + XLLF_ISR_OFFSET, 0xFFFFFFFF);  // clear status
    dump("before:");
    int8_t a = 3, b = 3;
    mac::sendPacket(&a, &b, 1);
    for (volatile int i = 0; i < 2000000; ++i) {}
    dump("after: ");
}
#endif

static double measureModeTime(const Model& model, const LayerData& img, const Layer::InfType infType, const int repeats) {
    double best = std::numeric_limits<double>::max();
    for (int i = 0; i < repeats; ++i) {
#ifdef ZEDBOARD
        XTime t0, t1;
        XTime_GetTime(&t0);
        const LayerData& out = model.inference(img, infType);
        XTime_GetTime(&t1);
        const double ms = static_cast<double>((t1 - t0) * 1000) / COUNTS_PER_SECOND;
        best = std::min(best, ms);
        (void)out;
#else
        const auto t0 = std::chrono::steady_clock::now();
        const LayerData& out = model.inference(img, infType);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms);
        (void)out;
#endif
    }
    return best;
}

static double measureLayerTime(const Model& model, const LayerData& input, const std::size_t layerIndex,
                              const Layer::InfType infType, const int repeats) {
    double best = std::numeric_limits<double>::max();
    for (int i = 0; i < repeats; ++i) {
#ifdef ZEDBOARD
        XTime t0, t1;
        XTime_GetTime(&t0);
        const LayerData& out = model.inferenceLayer(input, static_cast<int>(layerIndex), infType);
        XTime_GetTime(&t1);
        const double ms = static_cast<double>((t1 - t0) * 1000) / COUNTS_PER_SECOND;
        best = std::min(best, ms);
        (void)out;
#else
        const auto t0 = std::chrono::steady_clock::now();
        const LayerData& out = model.inferenceLayer(input, static_cast<int>(layerIndex), infType);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms);
        (void)out;
#endif
    }
    return best;
}

static void runDense1Benchmark(const Model& model, const Path& basePath, const int repeats = 5) {
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");
    img.loadData();

    std::vector<LayerData> stage;
    stage.reserve(10);
    stage.emplace_back(img);
    for (std::size_t i = 0; i < 9; ++i) {
        const LayerData& prev = stage.back();
        stage.emplace_back(model.inferenceLayer(prev, static_cast<int>(i), Layer::InfType::NAIVE));
    }
    const LayerData& denseInput = stage.back();

    struct ModeResult {
        std::string name;
        int bits;
        Layer::InfType type;
        double ms = 0.0;
    };

    std::vector<ModeResult> modes = {
        {"dense1-native", 8, Layer::InfType::NAIVE, 0.0},
        {"dense1-threaded", 8, Layer::InfType::THREADED, 0.0},
        {"dense1-avx2-simd", 8, Layer::InfType::SIMD, 0.0},
    };

    double refMs = std::numeric_limits<double>::max();
    for (auto& mode : modes) {
        quant::setBits(mode.bits);
        for (int warm = 0; warm < 2; ++warm) {
            model.inferenceLayer(denseInput, 9, mode.type);
        }
        mode.ms = measureLayerTime(model, denseInput, 9, mode.type, repeats);
        if (mode.name == "dense1-native") refMs = mode.ms;
    }

    const auto fastest = std::min_element(modes.begin(), modes.end(), [](const ModeResult& a, const ModeResult& b) {
        return a.ms < b.ms;
    });

    std::cout << "\n--- Dense1-only benchmark (best of " << repeats << " runs) ---\n";
    std::cout << "Mode                            Bits   Time (ms)   Speedup vs dense1-native\n";
    std::cout << "--------------------------------------------------------------------\n";
    for (const auto& mode : modes) {
        const double ratio = refMs > 0.0 ? refMs / mode.ms : 1.0;
        std::cout << std::left << std::setw(30) << mode.name << std::right
                  << std::setw(6) << mode.bits << std::setw(12) << std::fixed << std::setprecision(2) << mode.ms
                  << std::setw(18) << std::fixed << std::setprecision(2) << ratio << "x\n";
    }
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << "Fastest dense1 mode: " << fastest->name << " at " << std::fixed << std::setprecision(2) << fastest->ms << " ms\n";
    std::cout << "--------------------------------------------------------------------\n";

    quant::setBits(DEFAULT_QBITS);
}

static void runModeBenchmark(const Model& model, const Path& basePath, const int repeats = 5) {
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");
    img.loadData();

    struct ModeResult {
        std::string name;
        int bits;
        Layer::InfType type;
        double ms = 0.0;
    };

    std::vector<ModeResult> modes = {
        {"native (fp32)", 32, Layer::InfType::NAIVE, 0.0},
        {"quantized-8b", 8, Layer::InfType::NAIVE, 0.0},
        {"tiled", 8, Layer::InfType::TILED, 0.0},
        {"threaded", 8, Layer::InfType::THREADED, 0.0},
        {"avx2-simd", 8, Layer::InfType::SIMD, 0.0},
    };

    double nativeMs = std::numeric_limits<double>::max();
    for (auto& mode : modes) {
        quant::setBits(mode.bits);
        for (int warm = 0; warm < 2; ++warm) {
            model.inference(img, mode.type);
        }
        mode.ms = measureModeTime(model, img, mode.type, repeats);
        if (mode.name == "native (fp32)") nativeMs = mode.ms;
    }

    const auto fastest = std::min_element(modes.begin(), modes.end(), [](const ModeResult& a, const ModeResult& b) {
        return a.ms < b.ms;
    });

    std::cout << "\n--- Performance comparison (best of " << repeats << " runs) ---\n";
    std::cout << "Mode                            Bits   Time (ms)   Speedup vs native\n";
    std::cout << "--------------------------------------------------------------------\n";
    for (const auto& mode : modes) {
        const double ratio = nativeMs > 0.0 ? nativeMs / mode.ms : 1.0;
        std::cout << std::left << std::setw(30) << mode.name << std::right
                  << std::setw(6) << mode.bits << std::setw(12) << std::fixed << std::setprecision(2) << mode.ms
                  << std::setw(18) << std::fixed << std::setprecision(2) << ratio << "x\n";
    }
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << "Fastest mode: " << fastest->name << " at " << std::fixed << std::setprecision(2) << fastest->ms << " ms\n";
    std::cout << "--------------------------------------------------------------------\n";

    quant::setBits(DEFAULT_QBITS);
}

void runTests() {

    const char* env = std::getenv("QBITS");
    const int bits = env ? std::atoi(env) : DEFAULT_QBITS;
    quant::setBits(bits);

    // Base input data path (determined from current directory of where you are running the command)
    Path basePath("data");  // May need to be altered for zedboards loading from SD Cards

    // Build the model and allocate the buffers
    Model model = buildToyModel(basePath / "model");
    model.allocLayers();

    // Clipping for the low bit widths: CLIP_ACT / CLIP_W (1.0 = off), or DEFAULT_CLIP_ACT / DEFAULT_CLIP_W
#ifndef DEFAULT_CLIP_ACT
#define DEFAULT_CLIP_ACT 1.0f
#endif
#ifndef DEFAULT_CLIP_W
#define DEFAULT_CLIP_W 1.0f
#endif
    float clipA = DEFAULT_CLIP_ACT, clipW = DEFAULT_CLIP_W;
    if (const char* c = std::getenv("CLIP_ACT")) clipA = std::atof(c);
    if (const char* c = std::getenv("CLIP_W")) clipW = std::atof(c);
    quant::setClip(clipA, clipW);

    // Bits per layer: LAYER_BITS=8,4,8,... (one entry per layer, pooling entries are ignored)
#ifdef DEFAULT_LAYER_BITS
    std::string layerBitsStr = DEFAULT_LAYER_BITS;
#else
    std::string layerBitsStr;
#endif
    if (const char* lb = std::getenv("LAYER_BITS")) layerBitsStr = lb;
    if (!layerBitsStr.empty()) model.setLayerBits(parseBits(layerBitsStr));

    // Legacy tests kept for reference while incrementally implementing each layer.
     //runBasicTest(model, basePath);
    // runLayerTest(0, model, basePath);
    // runLayerTest(1, model, basePath);
    //runInferenceTest(model, basePath);

#ifdef ZEDBOARD
    runAcceleratedTests(model, basePath);  // no extra selection on board
    runModeBenchmark(model, basePath);  
#else
    if (std::getenv("BENCHMARK_DENSE")) {
        runDense1Benchmark(model, basePath);  // BENCHMARK_DENSE=1 QBITS=8 ./build/ml
    } else if (std::getenv("BENCHMARK")) {
        runModeBenchmark(model, basePath);  // BENCHMARK=1 QBITS=8 ./build/ml
    } else if (std::getenv("SWEEP")) {
        runPrecisionSweep(model, basePath);  // SWEEP=1 ./build/ml
    } else {
        const bool accel = std::getenv("ACCEL") != nullptr;
        if (accel) {
            runAcceleratedTests(model, basePath);  // QBITS=8|4|2 ACCEL=1 ./build/ml
        } else {
            runProgressiveLayerTests(model, basePath);
        }
    }
#endif

    // Clean up
    model.freeLayers();
    std::cout << "\n\n----- ML::runTests() COMPLETE -----\n";
}

} // namespace ML

#ifdef ZEDBOARD
extern "C"
int main() {
    try {
        static FATFS fatfs;
        if (f_mount(&fatfs, "/", 1) != FR_OK) {
            throw std::runtime_error("Failed to mount SD card. Is it plugged in?");
        }
        //ML::macProbe();
        ML::macSelfTest();
        ML::runTests();
    } catch (const std::exception& e) {
        std::cerr << "\n\n----- EXCEPTION THROWN -----\n" << e.what() << '\n';
    }
    std::cout << "\n\n----- STARTING FILE TRANSFER SERVER -----\n";
    FileServer::start_file_transfer_server();
}
#else
int main() {
    ML::runTests();
}
#endif