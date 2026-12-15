#ifndef LAB7_HW_H
#define LAB7_HW_H
#include <stdint.h>
#define INT8_BASE       0x44A00000u
#define AXI_DMA_BASE    0x44C00000u
#define INT8_CTRL       0x0000u
#define INT8_MAC_VERSION 0x0040u
#define INT8_POOL_VERSION 0x0044u
#define INT8_POOL_VERSION_EXPECTED 0x504f4f4cu
#define INT8_CMD_START 1u
#define INT8_CMD_RELU 2u
#define INT8_CMD_POOL 4u
#define INT8_CMD_ACCUMULATE 8u
#define INT8_MAC_VERSION_EXPECTED 0x4d414332u
#define INT8_STATUS     0x0004u
#define INT8_H          0x0008u
#define INT8_W          0x000Cu
#define INT8_CIN        0x0010u
#define INT8_COUT       0x0014u
#define INT8_KH         0x0018u
#define INT8_KW         0x001Cu
#define INT8_INPUT(i)   (0x10000u + (uint32_t)(i)*4u)
#define INT8_WEIGHT(t,c)(0x20000u + ((uint32_t)(t)*16u+(uint32_t)(c))*4u)
#define INT8_BIAS(c)    (0x30000u + (uint32_t)(c)*4u)
#define INT8_OUTPUT(p,c)(0x40000u + ((uint32_t)(p)*16u+(uint32_t)(c))*4u)
#define INT8_DMA_TARGET       0x0020u
#define INT8_DMA_WORDS        0x0024u
#define INT8_DMA_COUT         0x0028u
#define INT8_DMA_OUT_WORDS    0x002Cu
#define INT8_DMA_STATUS       0x0030u
#define INT8_DMA_SIGNATURE    0x0034u
#define INT8_DMA_IN_COMPLETED 0x0038u
#define INT8_DMA_OUT_COMPLETED 0x003Cu
#define INT8_DMA_SIGNATURE_EXPECTED 0x444D4131u
#define INT8_DMA_INPUT  1u
#define INT8_DMA_WEIGHT 2u
#define INT8_DMA_BIAS   3u
#define INT8_BUSY  1u
#define INT8_DONE  2u
#define INT8_ERROR 4u
#endif
