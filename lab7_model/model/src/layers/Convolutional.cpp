#include "Convolutional.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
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

// Enabled on ARM targets that have NEON (build with -mfpu=neon on ARMv7 / Cortex-A9)
#if defined(__ARM_NEON__) && !(defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#define CONV_NEON 1
#endif

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"
#include "../MacDriver.h"

namespace ML {
// --- Begin Student Code ---

namespace {

// ---------------------------------------------------------------------------
// Persistent thread pool (workers are created once, reused for every layer call)
// ---------------------------------------------------------------------------
#if defined(_GLIBCXX_HAS_GTHREADS)
class ThreadPool {
public:
    static ThreadPool& get() {
        static ThreadPool pool;
        return pool;
    }

    // Number of threads that participate in a run (workers + the calling thread)
    size_t threads() const { return workers_.size() + 1; }

    // Run fn(0..parts-1) across the pool; the caller helps and blocks until done.
    void run(size_t parts, const std::function<void(size_t)>& fn) {
        if (parts == 0) return;
        if (parts == 1 || workers_.empty()) {
            for (size_t i = 0; i < parts; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> serial(runMutex_);  // one run at a time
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

// Split [0,total) into chunks (a few per thread, for load balance) and run fn(begin,end).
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

// ---------------------------------------------------------------------------
// Per-layer cache of quantized (or fp32 copied) weights, so they are built once
// instead of on every forward pass.
// ---------------------------------------------------------------------------
struct QuantCache {
    // key
    int bits = 0;
    float ixMax = 0, ixAvg = 0, wxMax = 0;
    size_t R = 0, S = 0, C = 0, M = 0;
    float sig[4] = {0, 0, 0, 0};  // cheap fingerprint of the weights/bias

    // int path
    float Si = 0, invSb = 0;
    int8_t zi = 0;
    std::vector<int8_t> wq;   // [r][s][c][m]
    std::vector<int32_t> bq;  // [m]

    // fp32 path
    std::vector<float> wf, bf;

    // SIMD path.
    //  x86 VNNI: weights packed [Mb][n4][8 lanes][4 bytes], bias folded for unsigned input
    //  ARM NEON: weights packed [Mb][k][8 channels] (int8), plain bias (input is signed x - zi)
    std::vector<int8_t> wp;
    std::vector<int32_t> biasFold;  // padded to Mb*8
    size_t n4 = 0, Mb = 0;
    bool simd = false;
};

template <class QP>
bool cacheMatches(const QuantCache& c, int bits, const QP& qp, size_t R, size_t S, size_t C, size_t M,
                  const float* sig, bool wantSimd) {
    if (c.bits != bits || c.R != R || c.S != S || c.C != C || c.M != M) return false;
    for (int i = 0; i < 4; ++i)
        if (c.sig[i] != sig[i]) return false;
    if (bits < 32) {
        if (c.ixMax != static_cast<float>(qp.IxMax) || c.ixAvg != static_cast<float>(qp.IxAvg) ||
            c.wxMax != static_cast<float>(qp.WxMax))
            return false;
        if (wantSimd && !c.simd) return false;
    }
    return true;
}

template <class WD, class BD, class QP>
std::shared_ptr<const QuantCache> getCache(const void* key, const WD& weights, const BD& bias, size_t R, size_t S,
                                           size_t C, size_t M, const QP& qp, int bits, bool wantSimd) {
#if defined(_GLIBCXX_HAS_GTHREADS)
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
#endif
    static std::unordered_map<const void*, std::shared_ptr<const QuantCache>> cache;

    const size_t N = R * S * C * M;
    const float sig[4] = {weights.template get<fp32>(0), weights.template get<fp32>(N - 1),
                          bias.template get<fp32>(0), bias.template get<fp32>(M - 1)};

    auto& slot = cache[key];
    if (slot && cacheMatches(*slot, bits, qp, R, S, C, M, sig, wantSimd)) return slot;

    auto c = std::make_shared<QuantCache>();
    c->bits = bits;
    c->R = R;
    c->S = S;
    c->C = C;
    c->M = M;
    for (int i = 0; i < 4; ++i) c->sig[i] = sig[i];

    if (bits >= 32) {
        c->wf.resize(N);
        for (size_t i = 0; i < N; ++i) c->wf[i] = weights.template get<fp32>(i);
        c->bf.resize(M);
        for (size_t m = 0; m < M; ++m) c->bf[m] = bias.template get<fp32>(m);
    } else {
        c->ixMax = static_cast<float>(qp.IxMax);
        c->ixAvg = static_cast<float>(qp.IxAvg);
        c->wxMax = static_cast<float>(qp.WxMax);

        const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
        const float Sw = quant::computeSw(qp.WxMax);
        const float Sb = quant::computeSb(Si, Sw);
        c->Si = Si;
        c->invSb = 1.0f / Sb;
        c->zi = quant::quantizezi(qp.IxAvg, Si);

        c->wq.resize(N);
        for (size_t i = 0; i < N; ++i) c->wq[i] = quant::quantizewx(Sw, weights.template get<fp32>(i));
        c->bq.resize(M);
        for (size_t m = 0; m < M; ++m) c->bq[m] = quant::quantizebx(Sb, bias.template get<fp32>(m));

        if (wantSimd) {
            const size_t n = R * S * C;
#if defined(CONV_NEON)
            // NEON packing: [mb][k][8 channels], int8, zero padded.
            // Input is kept signed (x - zi), so the bias needs no folding.
            c->Mb = (M + 7) / 8;
            c->wp.assign(c->Mb * n * 8, 0);
            c->biasFold.assign(c->Mb * 8, 0);
            for (size_t k = 0; k < n; ++k)
                for (size_t m = 0; m < M; ++m)
                    c->wp[((m / 8) * n + k) * 8 + (m % 8)] = c->wq[k * M + m];
            for (size_t m = 0; m < M; ++m) c->biasFold[m] = c->bq[m];
            c->simd = true;
#else
            c->n4 = (n + 3) / 4;
            c->Mb = (M + 7) / 8;
            c->wp.assign(c->Mb * c->n4 * 32, 0);
            c->biasFold.assign(c->Mb * 8, 0);
            for (size_t m = 0; m < M; ++m) {
                int32_t sumW = 0;
                for (size_t k = 0; k < n; ++k) {
                    // flat k = (r*S+s)*C+c matches the wq layout row index
                    const int8_t w = c->wq[k * M + m];
                    sumW += w;
                    c->wp[(((m / 8) * c->n4 + k / 4) * 8 + (m % 8)) * 4 + (k % 4)] = w;
                }
                // input is stored as (x + 128) unsigned, so subtract (zi + 128) * sum(w)
                c->biasFold[m] = c->bq[m] - (static_cast<int32_t>(c->zi) + 128) * sumW;
            }
            c->simd = true;
#endif
        }
    }

    slot = c;
    return slot;
}

struct ConvDims {
    size_t H, W, C, outH, outW, M, R, S;
};

// Quantize (or copy) the layer input in parallel.
void prepareInput(const LayerData& in, const QuantCache& qc, bool fp, size_t N, std::vector<int8_t>& xq,
                  std::vector<float>& xf) {
    if (fp) {
        xf.resize(N);
        parallelFor(N, 1 << 15, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) xf[i] = in.get<fp32>(i);
        });
    } else {
        xq.resize(N);
        parallelFor(N, 1 << 15, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) xq[i] = quant::quantizeix(qc.Si, in.get<fp32>(i), qc.zi);
        });
    }
}

// Scalar kernel for one output pixel and channels [m0, m0+mn).
// Loop order is r, (s,c), m with m innermost over contiguous weights -> auto-vectorizes.
// No padding is assumed (valid convolution), so no bounds checks are needed.
template <class Store>
inline void convPixel(const ConvDims& d, const QuantCache& qc, const int8_t* xq, const float* xf, size_t idx,
                      size_t m0, size_t mn, int32_t* acci, float* accf, Store& store) {
    const size_t p = idx / d.outW, q = idx % d.outW;
    const size_t SC = d.S * d.C;

    if (xf) {
        for (size_t m = 0; m < mn; ++m) accf[m] = qc.bf[m0 + m];
        for (size_t r = 0; r < d.R; ++r) {
            const float* x = xf + ((p + r) * d.W + q) * d.C;
            const float* w = qc.wf.data() + r * SC * d.M + m0;
            for (size_t i = 0; i < SC; ++i) {
                const float xv = x[i];
                const float* wr = w + i * d.M;
                for (size_t m = 0; m < mn; ++m) accf[m] += xv * wr[m];
            }
        }
        for (size_t m = 0; m < mn; ++m) store(idx, m0 + m, std::max(0.0f, accf[m]));
    } else {
        const int32_t zi = static_cast<int32_t>(qc.zi);
        for (size_t m = 0; m < mn; ++m) acci[m] = qc.bq[m0 + m];
        for (size_t r = 0; r < d.R; ++r) {
            const int8_t* x = xq + ((p + r) * d.W + q) * d.C;
            const int8_t* w = qc.wq.data() + r * SC * d.M + m0;
            for (size_t i = 0; i < SC; ++i) {
                const int32_t xc = static_cast<int32_t>(x[i]) - zi;
                const int8_t* wr = w + i * d.M;
                for (size_t m = 0; m < mn; ++m) acci[m] += xc * static_cast<int32_t>(wr[m]);
            }
        }
        for (size_t m = 0; m < mn; ++m) {
            const float val = static_cast<float>(acci[m]) * qc.invSb;
            store(idx, m0 + m, (val < 0.0f) ? 0.0f : val);
        }
    }
}

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    defined(__AVX2__) && defined(__AVXVNNI__)
// Pick the right intrinsic name for the toolchain / target:
//  - AVX512-VNNI+VL builds expose _mm256_dpbusd_epi32
//  - AVX-VNNI-only builds (GCC 11+/Clang 16+) expose _mm256_dpbusd_avx_epi32
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define CONV_DPBUSD(acc, a, b) _mm256_dpbusd_epi32((acc), (a), (b))
#else
#define CONV_DPBUSD(acc, a, b) _mm256_dpbusd_avx_epi32((acc), (a), (b))
#endif

// PB output pixels at once: every packed-weight load is reused PB times.
// win:   PB windows of winStride bytes each (unsigned input, zero padded)
// out:   PB*M floats, pixel j at out + j*M
template <int PB>
inline void vnniBlock(const uint8_t* win, size_t winStride, size_t n4, size_t Mb, const int8_t* wp,
                      const int32_t* bias, float invSb, size_t M, float* out) {
    const __m256 vinv = _mm256_set1_ps(invSb);
    const __m256 zero = _mm256_setzero_ps();

    for (size_t mb = 0; mb < Mb; ++mb) {
        __m256i acc[PB];
        for (int j = 0; j < PB; ++j) acc[j] = _mm256_setzero_si256();

        const int8_t* wptr = wp + mb * n4 * 32;
        for (size_t kk = 0; kk < n4; ++kk) {
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wptr + kk * 32));
            for (int j = 0; j < PB; ++j) {
                int32_t four;
                std::memcpy(&four, win + j * winStride + kk * 4, 4);
                acc[j] = CONV_DPBUSD(acc[j], _mm256_set1_epi32(four), wv);
            }
        }

        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + mb * 8));
        const size_t m = mb * 8;
        for (int j = 0; j < PB; ++j) {
            __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(acc[j], bv)), vinv);
            v = _mm256_max_ps(v, zero);  // ReLU
            if (m + 8 <= M) {
                _mm256_storeu_ps(out + j * M + m, v);
            } else {
                float tmp[8];
                _mm256_storeu_ps(tmp, v);
                for (size_t l = 0; m + l < M; ++l) out[j * M + m + l] = tmp[l];
            }
        }
    }
}
#endif

#if defined(CONV_NEON)
// ARMv7 / Cortex-A9 NEON kernel.
// No sdot on A9, so weights are widened to s16 and multiplied with vmlal.s16 (s16 x s16 -> s32).
// Exact: (x - zi) fits in int16 and the accumulators are int32.
// Input values are loaded 4 at a time into a D register and used through vmlal_lane_s16,
// which avoids ARM->NEON register transfers (slow on A9).
// PB adjacent output pixels (same row) x 8 channels per accumulator set; every weight load is
// reused PB times.
//   xs:  int16 (x - zi) input, H*W*C
//   wp:  [mb][k][8] int8 packed weights
//   out: PB * Mp floats (Mp = Mb*8), pixel j at out + j*Mp
template <int PB>
inline void neonBlock(const ConvDims& d, const int16_t* xs, size_t p, size_t q, size_t Mb, const int8_t* wp,
                      const int32_t* bias, float invSb, float* out) {
    const size_t SC = d.S * d.C;
    const size_t n = d.R * SC;
    const size_t Mp = Mb * 8;
    const float32x4_t vinv = vdupq_n_f32(invSb);
    const float32x4_t zero = vdupq_n_f32(0.0f);

    for (size_t mb = 0; mb < Mb; ++mb) {
        int32x4_t lo[PB], hi[PB];
        const int32x4_t b0 = vld1q_s32(bias + mb * 8);
        const int32x4_t b1 = vld1q_s32(bias + mb * 8 + 4);
        for (int j = 0; j < PB; ++j) {
            lo[j] = b0;
            hi[j] = b1;
        }

        const int8_t* wmb = wp + mb * n * 8;
        for (size_t r = 0; r < d.R; ++r) {
            const int16_t* x[PB];
            for (int j = 0; j < PB; ++j) x[j] = xs + ((p + r) * d.W + (q + j)) * d.C;
            const int8_t* w = wmb + r * SC * 8;

            size_t i = 0;
#define NEON_STEP(L)                                                                      \
    {                                                                                     \
        const int16x8_t w16 = vmovl_s8(vld1_s8(w + (i + (L)) * 8));                       \
        for (int j = 0; j < PB; ++j) {                                                    \
            lo[j] = vmlal_lane_s16(lo[j], vget_low_s16(w16), xv[j], (L));                 \
            hi[j] = vmlal_lane_s16(hi[j], vget_high_s16(w16), xv[j], (L));                \
        }                                                                                 \
    }
            for (; i + 4 <= SC; i += 4) {
                int16x4_t xv[PB];
                for (int j = 0; j < PB; ++j) xv[j] = vld1_s16(x[j] + i);
                __builtin_prefetch(w + (i + 16) * 8);
                NEON_STEP(0) NEON_STEP(1) NEON_STEP(2) NEON_STEP(3)
            }
#undef NEON_STEP
            for (; i < SC; ++i) {
                const int16x8_t w16 = vmovl_s8(vld1_s8(w + i * 8));
                for (int j = 0; j < PB; ++j) {
                    lo[j] = vmlal_n_s16(lo[j], vget_low_s16(w16), x[j][i]);
                    hi[j] = vmlal_n_s16(hi[j], vget_high_s16(w16), x[j][i]);
                }
            }
        }

        for (int j = 0; j < PB; ++j) {
            float32x4_t a = vmulq_f32(vcvtq_f32_s32(lo[j]), vinv);
            float32x4_t b = vmulq_f32(vcvtq_f32_s32(hi[j]), vinv);
            a = vmaxq_f32(a, zero);  // ReLU
            b = vmaxq_f32(b, zero);
            vst1q_f32(out + j * Mp + mb * 8, a);
            vst1q_f32(out + j * Mp + mb * 8 + 4, b);
        }
    }
}
#endif

}  // namespace

// Compute the convolution for the layer data (reference implementation, unchanged)
void ConvolutionalLayer::computeNaive(const LayerData& dataIn) const {

    const auto& inDims = dataIn.getParams().dims;        // H, W, C
    const auto& outDims = getOutputParams().dims;       // outH, outW, M
    const auto& wDims = weightData.getParams().dims;    // R, S, C, M
    const quant::QuantParams& qp = getQuantParams();

    const size_t H = inDims[0];
    const size_t W = inDims[1];
    const size_t C = inDims[2];

    const size_t outH = outDims[0];
    const size_t outW = outDims[1];
    const size_t M = outDims[2];

    const size_t R = wDims[0];
    const size_t S = wDims[1];



    if (quant::getBits() >= 32) {
    for (size_t p = 0; p < outH; ++p)
        for (size_t q = 0; q < outW; ++q)
            for (size_t m = 0; m < M; ++m) {
                float sum = biasData.get<fp32>(m);
                for (size_t c = 0; c < C; ++c)
                    for (size_t r = 0; r < R; ++r)
                        for (size_t s = 0; s < S; ++s)
                            sum += dataIn.get<fp32>(((p + r) * W + (q + s)) * C + c) *
                                   weightData.get<fp32>(((r * S + s) * C + c) * M + m);
                getOutputData().get<fp32>((p * outW + q) * M + m) = std::max(0.0f, sum);
            }
    return;
    }

    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    const float invSb = 1.0f/Sb;
    const int8_t zi = quant::quantizezi(qp.IxAvg, Si);

    // Quantize once, up front, instead of inside the loops
    std::vector<int8_t> xq(H * W * C);
    for (size_t i = 0; i < xq.size(); ++i){
        xq[i] = quant::quantizeix(Si, dataIn.get<fp32>(i), zi);
    }

    std::vector<int8_t> wq(R * S * C * M);
    for (size_t i = 0; i < wq.size(); ++i){
        wq[i] = quant::quantizewx(Sw, weightData.get<fp32>(i));
    }

    std::vector<int32_t> bq(M);
    for (size_t m = 0; m < M; ++m){
        bq[m] = quant::quantizebx(Sb, biasData.get<fp32>(m));
    }

     
    for (size_t p = 0; p < outH; ++p) {
        for (size_t q = 0; q < outW; ++q) {
            for (size_t m = 0; m < M; ++m) {
                int32_t sum = 0;

                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        for (size_t s = 0; s < S; ++s) {
                            const size_t y = p + r;
                            const size_t x = q + s;

                            if (y < H && x < W) {
                                const size_t inIdx = ((y * W + x) * C + c);
                                const size_t wIdx = (((r * S + s) * C + c) * M + m);

                                const int32_t xc = static_cast<int32_t>(xq[inIdx] - static_cast<int32_t>(zi));
                                sum += xc * static_cast<int32_t>(wq[wIdx]);
                            }
                        }
                    }
                }

                
                sum += bq[m];
                
                // Apply ReLU activation
                float val = static_cast<float>(sum) * invSb;
                if (val < 0.0f) val = 0.0f;
                
                const size_t outIdx = ((p * outW + q) * M + m);
                getOutputData().get<fp32>(outIdx) = val;
            }
        }
    }

}

// Compute the convolution using threads (persistent pool, cached weights, vectorizable inner loop)
void ConvolutionalLayer::computeThreaded(const LayerData& dataIn) const {
    const auto& inDims = dataIn.getParams().dims;
    const auto& outDims = getOutputParams().dims;
    const auto& wDims = weightData.getParams().dims;
    const quant::QuantParams& qp = getQuantParams();

    const ConvDims d{inDims[0], inDims[1], inDims[2], outDims[0], outDims[1], outDims[2], wDims[0], wDims[1]};
    const int bits = quant::getBits();
    const bool fp = bits >= 32;

    const auto qc = getCache(this, weightData, biasData, d.R, d.S, d.C, d.M, qp, bits, false);

    std::vector<int8_t> xq;
    std::vector<float> xf;
    prepareInput(dataIn, *qc, fp, d.H * d.W * d.C, xq, xf);
    const int8_t* xqp = fp ? nullptr : xq.data();
    const float* xfp = fp ? xf.data() : nullptr;

    auto store = [&](size_t idx, size_t m, float v) { getOutputData().get<fp32>(idx * d.M + m) = v; };

    parallelFor(d.outH * d.outW, 4, [&](size_t b, size_t e) {
        std::vector<int32_t> ai(d.M);
        std::vector<float> af(d.M);
        for (size_t idx = b; idx < e; ++idx)
            convPixel(d, *qc, xqp, xfp, idx, 0, d.M, ai.data(), af.data(), store);
    });
}

// Compute the convolution using a tiled approach (single threaded)
void ConvolutionalLayer::computeTiled(const LayerData& dataIn) const {
    const auto& inDims = dataIn.getParams().dims;
    const auto& outDims = getOutputParams().dims;
    const auto& wDims = weightData.getParams().dims;
    const quant::QuantParams& qp = getQuantParams();

    const ConvDims d{inDims[0], inDims[1], inDims[2], outDims[0], outDims[1], outDims[2], wDims[0], wDims[1]};
    const int bits = quant::getBits();
    const bool fp = bits >= 32;

    const auto qc = getCache(this, weightData, biasData, d.R, d.S, d.C, d.M, qp, bits, false);

    std::vector<int8_t> xq;
    std::vector<float> xf;
    prepareInput(dataIn, *qc, fp, d.H * d.W * d.C, xq, xf);
    const int8_t* xqp = fp ? nullptr : xq.data();
    const float* xfp = fp ? xf.data() : nullptr;

    auto store = [&](size_t idx, size_t m, float v) { getOutputData().get<fp32>(idx * d.M + m) = v; };

    constexpr size_t tileP = 8;
    constexpr size_t tileQ = 8;
    constexpr size_t tileM = 32;  // channel tile: weight slice stays hot while we sweep the pixel tile

    std::vector<int32_t> ai(std::min(tileM, d.M));
    std::vector<float> af(std::min(tileM, d.M));

    for (size_t p0 = 0; p0 < d.outH; p0 += tileP) {
        const size_t pEnd = std::min(d.outH, p0 + tileP);
        for (size_t q0 = 0; q0 < d.outW; q0 += tileQ) {
            const size_t qEnd = std::min(d.outW, q0 + tileQ);
            for (size_t m0 = 0; m0 < d.M; m0 += tileM) {
                const size_t mn = std::min(tileM, d.M - m0);
                for (size_t p = p0; p < pEnd; ++p)
                    for (size_t q = q0; q < qEnd; ++q)
                        convPixel(d, *qc, xqp, xfp, p * d.outW + q, m0, mn, ai.data(), af.data(), store);
            }
        }
    }
}

// Compute the convolution using SIMD (AVX-VNNI on x86, NEON on ARM), threaded over output pixels
void ConvolutionalLayer::computeSIMD(const LayerData& dataIn) const {
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    defined(__AVX2__) && defined(__AVXVNNI__)
    if (quant::getBits() >= 32) {  // VNNI path is int8 only
        computeThreaded(dataIn);
        return;
    }

    const auto& inDims = dataIn.getParams().dims;
    const auto& outDims = getOutputParams().dims;
    const auto& wDims = weightData.getParams().dims;
    const quant::QuantParams& qp = getQuantParams();

    const ConvDims d{inDims[0], inDims[1], inDims[2], outDims[0], outDims[1], outDims[2], wDims[0], wDims[1]};
    const int bits = quant::getBits();

    const auto qc = getCache(this, weightData, biasData, d.R, d.S, d.C, d.M, qp, bits, true);

    // Inputs as unsigned (x + 128): dpbusd wants u8 x s8. The +128 is cancelled in biasFold.
    const size_t N = d.H * d.W * d.C;
    std::vector<uint8_t> xu(N);
    parallelFor(N, 1 << 15, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            const int8_t v = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
            xu[i] = static_cast<uint8_t>(static_cast<uint8_t>(v) ^ 0x80u);
        }
    });

    const size_t SC = d.S * d.C;
    const size_t n4 = qc->n4;
    const size_t Mb = qc->Mb;
    const size_t winStride = n4 * 4;
    const size_t M = d.M;

    auto store = [&](size_t idx, size_t m, float v) { getOutputData().get<fp32>(idx * M + m) = v; };

    parallelFor(d.outH * d.outW, 8, [&](size_t b, size_t e) {
        std::vector<uint8_t> win(4 * winStride, 0);  // padding bytes stay zero
        std::vector<float> out(4 * M);

        size_t idx = b;
        while (idx < e) {
            const size_t p = idx / d.outW, q = idx % d.outW;
            const size_t avail = std::min(e, (p + 1) * d.outW) - idx;  // stay within one output row
            const size_t pb = (avail >= 4) ? 4 : (avail >= 2 ? 2 : 1);

            for (size_t j = 0; j < pb; ++j)
                for (size_t r = 0; r < d.R; ++r)
                    std::memcpy(&win[j * winStride + r * SC], &xu[((p + r) * d.W + (q + j)) * d.C], SC);

            switch (pb) {
                case 4:
                    vnniBlock<4>(win.data(), winStride, n4, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, M,
                                 out.data());
                    break;
                case 2:
                    vnniBlock<2>(win.data(), winStride, n4, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, M,
                                 out.data());
                    break;
                default:
                    vnniBlock<1>(win.data(), winStride, n4, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, M,
                                 out.data());
                    break;
            }

            for (size_t j = 0; j < pb; ++j)
                for (size_t m = 0; m < M; ++m) store(idx + j, m, out[j * M + m]);

            idx += pb;
        }
    });
#elif defined(CONV_NEON)
#ifndef CONV_NEON
#warning "CONV_NEON not defined: NEON disabled, computeSIMD will fall back to computeThreaded"
#endif
    // ARMv7 NEON path (Cortex-A9 / Zynq-7000): int16 (x - zi) inputs, vmlal.s16 multiply-accumulate.
    if (quant::getBits() >= 32) {  // int8 path only; fp32 uses the auto-vectorized threaded kernel
        computeThreaded(dataIn);
        return;
    }

    const auto& inDims = dataIn.getParams().dims;
    const auto& outDims = getOutputParams().dims;
    const auto& wDims = weightData.getParams().dims;
    const quant::QuantParams& qp = getQuantParams();

    const ConvDims d{inDims[0], inDims[1], inDims[2], outDims[0], outDims[1], outDims[2], wDims[0], wDims[1]};
    const auto qc = getCache(this, weightData, biasData, d.R, d.S, d.C, d.M, qp, quant::getBits(), true);

    // signed 16-bit (x - zi): removes the subtract from the inner loop
    const size_t N = d.H * d.W * d.C;
    std::vector<int16_t> xs(N);
    const int16_t zi16 = static_cast<int16_t>(qc->zi);
    parallelFor(N, 1 << 14, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i)
            xs[i] = static_cast<int16_t>(
                static_cast<int16_t>(quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi)) - zi16);
    });

    const size_t Mb = qc->Mb, Mp = Mb * 8, M = d.M;
    auto store = [&](size_t idx, size_t m, float v) { getOutputData().get<fp32>(idx * M + m) = v; };

    parallelFor(d.outH * d.outW, 8, [&](size_t b, size_t e) {
        std::vector<float> out(4 * Mp);
        size_t idx = b;
        while (idx < e) {
            const size_t p = idx / d.outW, q = idx % d.outW;
            const size_t avail = std::min(e, (p + 1) * d.outW) - idx;  // stay within one output row
            const size_t pb = (avail >= 4) ? 4 : (avail >= 2 ? 2 : 1);

            switch (pb) {
                case 4:
                    neonBlock<4>(d, xs.data(), p, q, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, out.data());
                    break;
                case 2:
                    neonBlock<2>(d, xs.data(), p, q, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, out.data());
                    break;
                default:
                    neonBlock<1>(d, xs.data(), p, q, Mb, qc->wp.data(), qc->biasFold.data(), qc->invSb, out.data());
                    break;
            }

            for (size_t j = 0; j < pb; ++j)
                for (size_t m = 0; m < M; ++m) store(idx + j, m, out[j * Mp + m]);

            idx += pb;
        }
    });
#else
    computeThreaded(dataIn);
#endif
}

// Convolution with every multiply-accumulate done on the MAC (one packet per dot product).
void ConvolutionalLayer::computeAccelerated(const LayerData& dataIn) const {
    if (quant::getBits() >= 32) {  // fp32 reference: nothing to offload
        computeNaive(dataIn);
        return;
    }
    mac::setPrecision(quant::getBits());

    const auto& inDims = dataIn.getParams().dims;   // H, W, C
    const auto& outDims = getOutputParams().dims;   // outH, outW, M
    const auto& wDims = weightData.getParams().dims;  // R, S, C, M
    const quant::QuantParams& qp = getQuantParams();

    const size_t W = inDims[1], C = inDims[2];
    const size_t H = inDims[0];
    const size_t outH = outDims[0], outW = outDims[1], M = outDims[2];
    const size_t R = wDims[0], S = wDims[1];
    const size_t n = R * S * C;

    if (!accel.matches(quant::getBits(), qp)) {
        const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
        const float Sw = quant::computeSw(qp.WxMax);
        const float Sb = quant::computeSb(Si, Sw);
        accel.Si = Si;
        accel.invSb = 1.0f / Sb;
        accel.zi = quant::quantizezi(qp.IxAvg, Si);
        accel.n = n;
        accel.M = M;
        accel.wT.assign(M * n, 0);
        accel.bias.assign(M, 0);
        for (size_t m = 0; m < M; ++m) {
            int32_t sumW = 0;
            size_t k = 0;
            for (size_t r = 0; r < R; ++r)
                for (size_t s = 0; s < S; ++s)
                    for (size_t c = 0; c < C; ++c) {
                        const int8_t w = quant::quantizewx(Sw, weightData.get<fp32>(((r * S + s) * C + c) * M + m));
                        accel.wT[m * n + k++] = w;
                        sumW += w;
                    }
            accel.bias[m] = quant::quantizebx(Sb, biasData.get<fp32>(m)) - static_cast<int32_t>(accel.zi) * sumW;
        }
        accel.bits = quant::getBits();
        accel.qp = qp;
        accel.valid = true;
    }

    std::vector<int8_t> xq(H * W * C);
    for (size_t i = 0; i < xq.size(); ++i) xq[i] = quant::quantizeix(accel.Si, dataIn.get<fp32>(i), accel.zi);

    const size_t SC = S * C;
    std::vector<int8_t> window(n);
    for (size_t p = 0; p < outH; ++p) {
        for (size_t q = 0; q < outW; ++q) {
            // gather the R x S x C input window once (each row is S*C contiguous bytes), reuse for every channel
            for (size_t r = 0; r < R; ++r)
                std::memcpy(&window[r * SC], &xq[((p + r) * W + q) * C], SC);

            for (size_t m = 0; m < M; ++m) {
                const int32_t sum = mac::dot(&accel.wT[m * n], window.data(), n) + accel.bias[m];
                float val = static_cast<float>(sum) * accel.invSb;
                if (val < 0.0f) val = 0.0f;  // ReLU
                getOutputData().get<fp32>((p * outW + q) * M + m) = val;
            }
        }
    }
}
}  // namespace ML