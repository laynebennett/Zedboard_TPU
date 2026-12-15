#pragma once
// Driver for the Lab 3 block design: Processor -> AXI Stream FIFO -> Subset Converter -> MAC -> FIFO.
// On the ZedBoard (-DZEDBOARD) it talks to the real FIFO. On a PC it talks to a software model of the
// FIFO + MAC so the layer code can be checked before touching hardware.
//
// Word sent to the FIFO: {weight lane, activation lane}. Each lane is MAC_LANE_BITS wide (8 by default, so
// the word is {w[7:0], x[7:0]} exactly like mac_test.cpp). A 4-bit / 2-bit MAC reads only the low N bits of
// each lane, so the same packing works for every bit width. If your RTL packs the lanes tightly instead
// (e.g. 4-bit MAC with C_DATA_WIDTH=4), build with -DMAC_LANE_BITS=4.
// The MAC returns one 32-bit running sum per input pair; the last word of a packet is the dot product.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifndef MAC_LANE_BITS
#define MAC_LANE_BITS 8
#endif

#ifdef ZEDBOARD
#include "xil_io.h"
#include "xllfifo_hw.h"
#include "xparameters.h"
#define MAC_FIFO_BASE XPAR_AXI_FIFO_0_BASEADDR
#ifndef MAC_MODE_BASE
#define MAC_MODE_BASE XPAR_AXI_GPIO_0_BASEADDR
#endif
#else
#include "Quantization.h"
#endif

namespace mac {

constexpr size_t MAX_PKT = 256;  // pairs per packet; keep well under the FIFO depth

#ifdef ZEDBOARD
constexpr uint32_t TDFD = XLLF_TDFD_OFFSET, TLF = XLLF_TLF_OFFSET, RDFO = XLLF_RDFO_OFFSET,
                   RLF = XLLF_RLF_OFFSET, RDFD = XLLF_RDFD_OFFSET;
inline void wr(uint32_t off, uint32_t v) { Xil_Out32(MAC_FIFO_BASE + off, v); }
inline uint32_t rd(uint32_t off) { return Xil_In32(MAC_FIFO_BASE + off); }
#else
constexpr uint32_t TDFD = 1, TLF = 2, RDFO = 3, RLF = 4, RDFD = 5;

struct Model {
    std::vector<uint32_t> tx, rx;
    size_t rxPos = 0;
    uint32_t txBytes = 0;
};
inline Model& model() { static Model m; return m; }

// Sign extend the low `bits` bits of v (what the N-bit MAC does to each lane)
inline int32_t sext(uint32_t v, int bits) {
    const uint32_t m = (1u << bits) - 1u, s = 1u << (bits - 1);
    return static_cast<int32_t>(((v & m) ^ s) - s);
}

inline void wr(uint32_t off, uint32_t v) {
    Model& m = model();
    if (off == TDFD) {
        m.tx.push_back(v);
    } else if (off == TLF) {
        int bits = quant::getBits();
        if (bits < 2) bits = 2;
        if (bits > 8) bits = 8;
        int32_t acc = 0;
        for (uint32_t w : m.tx) {
            acc += sext(w >> MAC_LANE_BITS, bits) * sext(w, bits);
            m.rx.push_back(static_cast<uint32_t>(acc));
        }
        m.tx.clear();
    }
}
inline uint32_t rd(uint32_t off) {
    Model& m = model();
    if (off == RDFO) return static_cast<uint32_t>(m.rx.size() - m.rxPos);
    if (off == RLF) return static_cast<uint32_t>((m.rx.size() - m.rxPos) * 4) | 0x80000000u;
    if (off == RDFD) {
        uint32_t v = m.rx[m.rxPos++];
        if (m.rxPos == m.rx.size()) { m.rx.clear(); m.rxPos = 0; }
        return v;
    }
    return 0;
}
#endif

inline uint32_t pack(int8_t w, int8_t x) {
    const uint32_t m = (1u << MAC_LANE_BITS) - 1u;
    return (((uint32_t)(uint8_t)w & m) << MAC_LANE_BITS) | ((uint32_t)(uint8_t)x & m);
}

/*
// Send one packet of n pairs. TLF (length in BYTES) must be written BEFORE the last word.
inline void sendPacket(const int8_t* w, const int8_t* x, size_t n) {
    for (size_t i = 0; i + 1 < n; ++i) wr(TDFD, pack(w[i], x[i]));
    wr(TLF, static_cast<uint32_t>(n * 4));
    wr(TDFD, pack(w[n - 1], x[n - 1]));
}
*/

inline void sendPacket(const int8_t* w, const int8_t* x, size_t n) {
    for (size_t i = 0; i < n; ++i) wr(TDFD, pack(w[i], x[i]));
    wr(TLF, static_cast<uint32_t>(n * 4));   // length goes LAST
}

/*
// Read the n result words of a packet (one running sum per input pair)
inline bool recvPacket(int32_t* out, size_t n) {
    size_t count = 0;
    long spins = 0;
    while (count < n) {
        if (rd(RDFO) == 0) {
            if (++spins > 50000000L) return false;
            continue;
        }
        const uint32_t bytes = rd(RLF) & 0x7FFFFFFFu;  // pops the length entry
        for (uint32_t i = 0; i < bytes && count < n; i += 4) out[count++] = static_cast<int32_t>(rd(RDFD));
    }
    return true;
}
*/

inline bool recvPacket(int32_t* out, size_t n) {
    size_t count = 0;
    long spins = 0;
    while (rd(RDFO) == 0) {
        if (++spins > 50000000L) return false;
    }
    while (true) {
        const uint32_t len = rd(RLF);
        const uint32_t bytes = len & 0x7FFFFFFFu;
        for (uint32_t i = 0; i < bytes; i += 4) {
            const int32_t v = static_cast<int32_t>(rd(RDFD));
            if (count < n) out[count] = v;
            ++count;
        }
        if (len & 0x80000000u) break;                 // whole packet received
        if (bytes == 0 && ++spins > 50000000L) return false;
    }
    return count == n;
}

// Dot product of any length: chunks of <= MAX_PKT pairs, each chunk restarts the accumulator in hardware.
inline int32_t dot(const int8_t* w, const int8_t* x, size_t n) {
    static int32_t buf[MAX_PKT];
    int32_t total = 0;
    for (size_t off = 0; off < n; off += MAX_PKT) {
        const size_t len = (n - off < MAX_PKT) ? (n - off) : MAX_PKT;
        sendPacket(w + off, x + off, len);
        if (!recvPacket(buf, len)) throw std::runtime_error("MAC timeout: no result from the FIFO");
        total += buf[len - 1];
    }
    return total;
}

inline void resetFifo() {
#ifdef ZEDBOARD
    wr(XLLF_TDFR_OFFSET, 0xA5);
    wr(XLLF_RDFR_OFFSET, 0xA5);
    wr(XLLF_ISR_OFFSET, 0xFFFFFFFF);
#endif
}

// Precision of the variable precision MAC. The MAC reads it from an AXI GPIO, build with
// -DMAC_MODE_BASE=XPAR_AXI_GPIO_0_BASEADDR (or whatever your block design calls it) to turn this on.
// Code: 0 = 2 bit, 1 = 4 bit, 2 = 8 bit. The fixed width MACs have no register, so this does nothing there.
// On a PC the software model just uses quant::getBits().
inline void setPrecision(int bits) {
#if defined(ZEDBOARD) && defined(MAC_MODE_BASE)
    Xil_Out32(MAC_MODE_BASE, bits <= 2 ? 0u : (bits <= 4 ? 1u : 2u));
#else
    (void)bits;
#endif
}

}  // namespace mac
