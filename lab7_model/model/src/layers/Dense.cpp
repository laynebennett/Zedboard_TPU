#include "Dense.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#elif defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"
#include "../MacDriver.h"

namespace ML {
// --- Begin Student Code ---

namespace {

#if defined(_GLIBCXX_HAS_GTHREADS)
class ThreadPool {
public:
    static ThreadPool& get() {
        static ThreadPool pool;
        return pool;
    }

    size_t threads() const { return workers_.size() + 1; }

    void run(size_t parts, const std::function<void(size_t)>& fn) {
        if (parts == 0) return;
        if (parts == 1 || workers_.empty()) {
            for (size_t i = 0; i < parts; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> serial(runMutex_);
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn;
            parts_ = parts;
            next_ = 0;
            pending_ = parts;
            ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return pending_ == 0; });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }

private:
    ThreadPool() {
        const size_t n = std::max<size_t>(1, std::thread::hardware_concurrency());
        for (size_t i = 0; i + 1 < n; ++i) workers_.emplace_back([this] { loop(); });
    }

    void loop() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            work();
        }
    }

    void work() {
        for (;;) {
            size_t i;
            const std::function<void(size_t)>* f;
            {
                std::lock_guard<std::mutex> lk(m_);
                if (next_ >= parts_) return;
                i = next_++;
                f = fn_;
            }
            (*f)(i);
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--pending_ == 0) done_.notify_all();
            }
        }
    }

    std::mutex runMutex_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(size_t)>* fn_ = nullptr;
    size_t parts_ = 0, next_ = 0, pending_ = 0, gen_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};
#else
class ThreadPool {
public:
    static ThreadPool& get() {
        static ThreadPool pool;
        return pool;
    }

    size_t threads() const { return 1; }

    void run(size_t parts, const std::function<void(size_t)>& fn) {
        for (size_t i = 0; i < parts; ++i) fn(i);
    }
};
#endif

void parallelFor(size_t total, size_t minChunk, const std::function<void(size_t, size_t)>& fn) {
    if (total == 0) return;
    auto& pool = ThreadPool::get();
    const size_t maxParts = (total + minChunk - 1) / minChunk;
    const size_t parts = std::max<size_t>(1, std::min(pool.threads() * 4, maxParts));
    pool.run(parts, [&](size_t t) {
        const size_t b = (t * total) / parts;
        const size_t e = ((t + 1) * total) / parts;
        if (b < e) fn(b, e);
    });
}

struct DenseCache {
    int bits = 0;
    size_t inCount = 0, outCount = 0;
    float Si = 0.0f, invSb = 0.0f;
    int8_t zi = 0;
    std::vector<int8_t> wq;
    std::vector<int32_t> bq;
    std::vector<int8_t> wT;
    std::vector<int32_t> biasFold;
    bool simd = false;
};

template <class QP>
bool denseCacheMatches(const DenseCache& c, int bits, const QP& qp, size_t inCount, size_t outCount,
                      bool wantSimd) {
    if (c.bits != bits || c.inCount != inCount || c.outCount != outCount) return false;
    if (bits < 32) {
        if (c.Si != quant::computeSi(qp.IxMax, qp.IxAvg) || c.invSb != 1.0f / quant::computeSb(quant::computeSi(qp.IxMax, qp.IxAvg), quant::computeSw(qp.WxMax)))
            return false;
        if (wantSimd && !c.simd) return false;
    }
    return true;
}

template <class WD, class BD, class QP>
std::shared_ptr<const DenseCache> getDenseCache(const void* key, const WD& weights, const BD& bias,
                                               size_t inCount, size_t outCount, const QP& qp, int bits,
                                               bool wantSimd) {
#if defined(_GLIBCXX_HAS_GTHREADS)
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
#endif
    static std::unordered_map<const void*, std::shared_ptr<const DenseCache>> cache;

    const size_t total = inCount * outCount;

    auto& slot = cache[key];

    if (slot && denseCacheMatches(*slot, bits, qp, inCount, outCount, wantSimd)) return slot;

    auto c = std::make_shared<DenseCache>();
    c->bits = bits;
    c->inCount = inCount;
    c->outCount = outCount;

    if (bits >= 32) {
        slot = c;
        return slot;
    }

    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    c->Si = Si;
    c->invSb = 1.0f / Sb;
    c->zi = quant::quantizezi(qp.IxAvg, Si);

    c->wq.resize(total);
    for (size_t i = 0; i < total; ++i) c->wq[i] = quant::quantizewx(Sw, weights.template get<fp32>(i));
    c->bq.resize(outCount);
    for (size_t j = 0; j < outCount; ++j) c->bq[j] = quant::quantizebx(Sb, bias.template get<fp32>(j));

    if (wantSimd) {
        c->wT.assign(outCount * inCount, 0);
        c->biasFold.assign(outCount, 0);
        for (size_t j = 0; j < outCount; ++j) {
            int32_t sumW = 0;
            for (size_t i = 0; i < inCount; ++i) {
                const int8_t w = c->wq[i * outCount + j];
                c->wT[j * inCount + i] = w;
                sumW += w;
            }
            c->biasFold[j] = c->bq[j] - static_cast<int32_t>(c->zi) * sumW;
        }
        c->simd = true;
    }

    slot = c;
    return slot;
}

}  // namespace

void DenseLayer::applyActivation(std::vector<fp32>& logits) const {
    switch (activationType) {
        case ActivationType::RELU:
            for (fp32& value : logits) {
                value = std::max(0.0f, value);
            }
            break;

        case ActivationType::SOFTMAX: {
            const fp32 maxLogit = *std::max_element(logits.begin(), logits.end());
            fp32 denom = 0.0f;

            for (fp32& value : logits) {
                value = std::exp(value - maxLogit);
                denom += value;
            }

            for (fp32& value : logits) {
                value /= denom;
            }
            break;
        }

        case ActivationType::NONE:
        default:
            break;
    }
}

// Dense layer: y = X * W + b
// Flatten is handled implicitly by reading the underlying data in row-major order.
// A feature map like (H, W, C) is treated as a 1D vector of length H*W*C before the multiply.
void DenseLayer::computeNaive(const LayerData& dataIn) const {
    const quant::QuantParams& qp = getQuantParams();

    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    // Basic sanity check; dense weights are usually organized as [in_features, out_features].
    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    std::vector<fp32> logits(outCount, 0.0f);

    if (quant::getBits() >= 32) {
    
        for (size_t j = 0; j < outCount; ++j) {
    
            fp32 sum = biasData.get<fp32>(j);

            for (size_t i = 0; i < inCount; ++i) {
                const size_t wIdx = i * outCount + j;
                sum += dataIn.get<fp32>(i) * weightData.get<fp32>(wIdx);
            }

            logits[j] = sum;
        }

        applyActivation(logits);

        for (size_t j = 0; j < outCount; ++j) {
            getOutputData().get<fp32>(j) = logits[j];
        }
    
        return;
    }

    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    const int8_t zi = quant::quantizezi(qp.IxAvg, Si);
    const float invSb = 1.0f / Sb;

    // Quantize once, up front, instead of inside the loops
    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        xq[i] = quant::quantizeix(Si, dataIn.get<fp32>(i), zi);
    }

    std::vector<int8_t> wq(inCount * outCount);
    for (size_t i = 0; i < wq.size(); ++i) {
        wq[i] = quant::quantizewx(Sw, weightData.get<fp32>(i));
    }

    std::vector<int32_t> bq(outCount);
    for (size_t j = 0; j < outCount; ++j) {
        bq[j] = quant::quantizebx(Sb, biasData.get<fp32>(j));
    }

    for (size_t j = 0; j < outCount; ++j) {
        int32_t sum = 0;  // integer accumulator (the fp32 bias was being added on top of bq)

        for (size_t i = 0; i < inCount; ++i) {
            const size_t wIdx = i * outCount + j;

            const int32_t xc = static_cast<int32_t>(xq[i]) - static_cast<int32_t>(zi);
            sum += xc * static_cast<int32_t>(wq[wIdx]);
        }

        sum += bq[j]; 

        // Dequantize back to fp32
        logits[j] = static_cast<fp32>(sum) * invSb;
    }

    applyActivation(logits);

    for (size_t j = 0; j < outCount; ++j) {
        getOutputData().get<fp32>(j) = logits[j];
    }
}

// Compute the dense layer using threads
void DenseLayer::computeThreaded(const LayerData& dataIn) const {
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    const int bits = quant::getBits();
    const quant::QuantParams& qp = getQuantParams();

    if (bits >= 32) {
        parallelFor(outCount, 64, [&](size_t b, size_t e) {
            for (size_t j = b; j < e; ++j) {
                fp32 sum = biasData.get<fp32>(j);
                for (size_t i = 0; i < inCount; ++i) {
                    const size_t wIdx = i * outCount + j;
                    sum += dataIn.get<fp32>(i) * weightData.get<fp32>(wIdx);
                }
                getOutputData().get<fp32>(j) = std::max(0.0f, sum);
            }
        });
        return;
    }

    const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount, qp, bits, false);
    std::vector<int8_t> xq(inCount);
    parallelFor(inCount, 1 << 15, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) xq[i] = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
    });

    parallelFor(outCount, 64, [&](size_t b, size_t e) {
        for (size_t j = b; j < e; ++j) {
            int32_t sum = qc->bq[j];
            for (size_t i = 0; i < inCount; ++i) {
                const int32_t xc = static_cast<int32_t>(xq[i]) - static_cast<int32_t>(qc->zi);
                sum += xc * static_cast<int32_t>(qc->wq[i * outCount + j]);
            }
            const float val = static_cast<float>(sum) * qc->invSb;
            getOutputData().get<fp32>(j) = (val < 0.0f) ? 0.0f : val;
        }
    });
}

// Compute the dense layer using a tiled approach
void DenseLayer::computeTiled(const LayerData& dataIn) const {
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    constexpr size_t tileIn = 64;
    constexpr size_t tileOut = 64;
    std::vector<fp32> logits(outCount, 0.0f);

    if (quant::getBits() >= 32) {
        for (size_t j0 = 0; j0 < outCount; j0 += tileOut) {
            const size_t jEnd = std::min(outCount, j0 + tileOut);
            for (size_t i0 = 0; i0 < inCount; i0 += tileIn) {
                const size_t iEnd = std::min(inCount, i0 + tileIn);
                for (size_t i = i0; i < iEnd; ++i) {
                    const fp32 x = dataIn.get<fp32>(i);
                    for (size_t j = j0; j < jEnd; ++j) {
                        logits[j] += x * weightData.get<fp32>(i * outCount + j);
                    }
                }
            }
        }

        for (size_t j = 0; j < outCount; ++j) {
            logits[j] += biasData.get<fp32>(j);
        }

        applyActivation(logits);
        for (size_t j = 0; j < outCount; ++j) {
            getOutputData().get<fp32>(j) = logits[j];
        }
        return;
    }

    const quant::QuantParams& qp = getQuantParams();
    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    const float invSb = 1.0f / Sb;
    const int8_t zi = quant::quantizezi(qp.IxAvg, Si);

    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        xq[i] = quant::quantizeix(Si, dataIn.get<fp32>(i), zi);
    }

    std::vector<int8_t> wq(inCount * outCount);
    for (size_t i = 0; i < wq.size(); ++i) {
        wq[i] = quant::quantizewx(Sw, weightData.get<fp32>(i));
    }

    std::vector<int32_t> bq(outCount);
    for (size_t j = 0; j < outCount; ++j) {
        bq[j] = quant::quantizebx(Sb, biasData.get<fp32>(j));
    }

    for (size_t j0 = 0; j0 < outCount; j0 += tileOut) {
        const size_t jEnd = std::min(outCount, j0 + tileOut);
        for (size_t i0 = 0; i0 < inCount; i0 += tileIn) {
            const size_t iEnd = std::min(inCount, i0 + tileIn);
            for (size_t j = j0; j < jEnd; ++j) {
                for (size_t i = i0; i < iEnd; ++i) {
                    const int32_t xc = static_cast<int32_t>(xq[i]) - static_cast<int32_t>(zi);
                    logits[j] += static_cast<fp32>(xc * static_cast<int32_t>(wq[i * outCount + j]));
                }
            }
        }
    }

    for (size_t j = 0; j < outCount; ++j) {
        logits[j] = static_cast<fp32>(bq[j]) + logits[j];
        logits[j] *= invSb;
    }

    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j) {
        getOutputData().get<fp32>(j) = logits[j];
    }
}

// Compute the dense layer using SIMD
void DenseLayer::computeSIMD(const LayerData& dataIn) const {
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    defined(__AVX2__) && defined(__AVXVNNI__)
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1]) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    const int bits = quant::getBits();
    const quant::QuantParams& qp = getQuantParams();
    const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount, qp, bits, true);

    std::vector<int8_t> xq(inCount);
    parallelFor(inCount, 1 << 15, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) xq[i] = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
    });

    parallelFor((outCount + 7) / 8, 1, [&](size_t b, size_t e) {
        for (size_t block = b; block < e; ++block) {
            const size_t j0 = block * 8;
            int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (size_t i0 = 0; i0 < inCount; i0 += 32) {
                const size_t iLimit = std::min<size_t>(inCount, i0 + 32);
                alignas(32) int8_t xbuf[32] = {0};
                for (size_t i = i0; i < iLimit; ++i) xbuf[i - i0] = xq[i];
                const __m256i xvec = _mm256_load_si256(reinterpret_cast<const __m256i*>(xbuf));

                for (size_t lane = 0; lane < 8; ++lane) {
                    const size_t outCh = j0 + lane;
                    if (outCh >= outCount) continue;

                    const int8_t* wptr = qc->wT.data() + (outCh * inCount) + i0;
                    const __m256i wvec = _mm256_load_si256(reinterpret_cast<const __m256i*>(wptr));
                    const __m256i sum = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xvec, wvec);
                    int32_t tmp[8];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), sum);

                    acc[lane] += tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
                }
            }

            for (size_t lane = 0; lane < 8; ++lane) {
                const size_t outCh = j0 + lane;
                if (outCh >= outCount) continue;
                const int32_t sum = acc[lane] + qc->biasFold[outCh];
                const float val = static_cast<float>(sum) * qc->invSb;
                getOutputData().get<fp32>(outCh) = (val < 0.0f) ? 0.0f : val;
            }
        }
    });
    return;
#elif defined(__ARM_NEON__) || defined(__aarch64__)
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1]) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    const int bits = quant::getBits();
    const quant::QuantParams& qp = getQuantParams();
    const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount, qp, bits, true);

    std::vector<int8_t> xq(inCount);
    parallelFor(inCount, 1 << 15, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) xq[i] = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
    });

    parallelFor((outCount + 7) / 8, 1, [&](size_t b, size_t e) {
        for (size_t block = b; block < e; ++block) {
            const size_t j0 = block * 8;
            int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (size_t i0 = 0; i0 < inCount; i0 += 16) {
                const size_t iLimit = std::min<size_t>(inCount, i0 + 16);
                int8_t xbuf[16] = {0};
                int8_t wbuf[16] = {0};
                for (size_t i = i0; i < iLimit; ++i) {
                    xbuf[i - i0] = xq[i];
                }

                const int8x16_t xvec = vld1q_s8(xbuf);

                for (size_t lane = 0; lane < 8; ++lane) {
                    const size_t outCh = j0 + lane;
                    if (outCh >= outCount) continue;

                    const int8_t* wptr = qc->wT.data() + (outCh * inCount) + i0;
                    for (size_t i = i0; i < iLimit; ++i) wbuf[i - i0] = wptr[i - i0];
                    const int8x16_t wvec = vld1q_s8(wbuf);

#if defined(__aarch64__)
                    const int32x4_t sum = vdotq_s32(vdupq_n_s32(0), xvec, wvec);
                    int32_t tmp[4];
                    vst1q_s32(tmp, sum);
                    acc[lane] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
                    const int8x8_t xLow = vget_low_s8(xvec);
                    const int8x8_t xHigh = vget_high_s8(xvec);
                    const int8x8_t wLow = vget_low_s8(wvec);
                    const int8x8_t wHigh = vget_high_s8(wvec);
                    const int16x8_t pLow = vmull_s8(xLow, wLow);
                    const int16x8_t pHigh = vmull_s8(xHigh, wHigh);
                    acc[lane] += static_cast<int32_t>(vaddlv_s16(pLow) + vaddlv_s16(pHigh));
#endif
                }
            }

            for (size_t lane = 0; lane < 8; ++lane) {
                const size_t outCh = j0 + lane;
                if (outCh >= outCount) continue;
                const int32_t sum = acc[lane] + qc->biasFold[outCh];
                const float val = static_cast<float>(sum) * qc->invSb;
                getOutputData().get<fp32>(outCh) = (val < 0.0f) ? 0.0f : val;
            }
        }
    });
    return;
#else
    computeThreaded(dataIn);
#endif
}

// Dense layer with every multiply-accumulate done on the MAC (softmax/ReLU stay in fp32 on the ARM core).
void DenseLayer::computeAccelerated(const LayerData& dataIn) const {
    if (quant::getBits() >= 32) {
        computeNaive(dataIn);
        return;
    }
    mac::setPrecision(quant::getBits());

    const quant::QuantParams& qp = getQuantParams();
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1]) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    if (!accel.matches(quant::getBits(), qp)) {
        const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
        const float Sw = quant::computeSw(qp.WxMax);
        const float Sb = quant::computeSb(Si, Sw);
        accel.Si = Si;
        accel.invSb = 1.0f / Sb;
        accel.zi = quant::quantizezi(qp.IxAvg, Si);
        accel.n = inCount;
        accel.M = outCount;
        accel.wT.assign(outCount * inCount, 0);
        accel.bias.assign(outCount, 0);
        for (size_t j = 0; j < outCount; ++j) {
            int32_t sumW = 0;
            for (size_t i = 0; i < inCount; ++i) {
                const int8_t w = quant::quantizewx(Sw, weightData.get<fp32>(i * outCount + j));
                accel.wT[j * inCount + i] = w;
                sumW += w;
            }
            accel.bias[j] = quant::quantizebx(Sb, biasData.get<fp32>(j)) - static_cast<int32_t>(accel.zi) * sumW;
        }
        accel.bits = quant::getBits();
        accel.qp = qp;
        accel.valid = true;
    }

    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) xq[i] = quant::quantizeix(accel.Si, dataIn.get<fp32>(i), accel.zi);

    std::vector<fp32> logits(outCount, 0.0f);
    for (size_t j = 0; j < outCount; ++j) {
        const int32_t sum = mac::dot(&accel.wT[j * inCount], xq.data(), inCount) + accel.bias[j];
        logits[j] = static_cast<fp32>(sum) * accel.invSb;
    }

    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j) getOutputData().get<fp32>(j) = logits[j];
}
}  // namespace ML
