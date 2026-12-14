//bare-metal driver for the tpu block design (docs/architecture/tpu_architecture.md sections 7 and 8)
//registers over axi-lite, buffers through their axi bram controllers, ddr <-> buffer copies with the cdma
//all addresses are physical (standalone bsp, no mmu remapping)

#ifndef tpu_driver_h
#define tpu_driver_h

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//memory map (address editor of hw/vivado tpu_bd); override with -d if the block design changes
#ifndef TPU_REGS_BASE
#define TPU_REGS_BASE 0x40000000u
#endif
#ifndef TPU_CDMA_BASE
#define TPU_CDMA_BASE 0x40400000u
#endif
#ifndef TPU_ABUF_BASE
#define TPU_ABUF_BASE 0x42000000u
#endif
#ifndef TPU_WBUF_BASE
#define TPU_WBUF_BASE 0x42020000u
#endif
#ifndef TPU_OBUF_BASE
#define TPU_OBUF_BASE 0x42040000u
#endif
#ifndef TPU_PBUF_BASE
#define TPU_PBUF_BASE 0x42060000u
#endif

#define TPU_ABUF_WORDS 16384u//64-bit words per a/w/o buffer (128 KB)
#define TPU_PBUF_ENTRIES 1024u//128-bit entries in p_buf (16 KB)

//byte address of a buffer word / p_buf entry
#define TPU_ABUF_ADDR(word) (TPU_ABUF_BASE+8u*(uint32_t)(word))
#define TPU_WBUF_ADDR(word) (TPU_WBUF_BASE+8u*(uint32_t)(word))
#define TPU_OBUF_ADDR(word) (TPU_OBUF_BASE+8u*(uint32_t)(word))
#define TPU_PBUF_ADDR(entry) (TPU_PBUF_BASE+16u*(uint32_t)(entry))

//register offsets
#define TPU_CTRL 0x00u
#define TPU_STATUS 0x04u
#define TPU_VERSION 0x08u
#define TPU_CONFIG 0x0cu
#define TPU_NUM_G 0x10u
#define TPU_NUM_K 0x14u
#define TPU_NUM_F 0x18u
#define TPU_A_BASE 0x1cu
#define TPU_W_BASE 0x20u
#define TPU_O_BASE 0x24u
#define TPU_O_STRIDE 0x28u
#define TPU_P_BASE 0x2cu
#define TPU_QPARAM 0x30u
#define TPU_CYCLES 0x34u
#define TPU_TILES 0x38u
#define TPU_MODE 0x3cu//register map v2 (version 0x00020000): depthwise jobs, section 13
#define TPU_IN_W 0x40u
#define TPU_IN_H 0x44u
#define TPU_STRIDE 0x48u
#define TPU_IN_ZP 0x4cu
#define TPU_Y0 0x50u
#define TPU_OUT_Y0 0x54u

#define TPU_CTRL_START (1u << 0)
#define TPU_CTRL_SOFT_RESET (1u << 1)
#define TPU_STATUS_BUSY (1u << 0)
#define TPU_STATUS_DONE (1u << 1)
#define TPU_STATUS_ERROR (1u << 2)
#define TPU_MODE_1X1 0u
#define TPU_MODE_DEPTHWISE 1u
#define TPU_VERSION_V2 0x00020000u

#define TPU_CLOCK_HZ 150000000u

//one job: a g x f grid of tiles, k beats each (section 4)
//depthwise 3x3 (mode = TPU_MODE_DEPTHWISE, section 13): num_k is ignored (always 72), num_f = channels/8,
//num_g = output rows of the job * output groups per row; a_buf holds input rows y0 .. in row-aligned pb8
//(word ((y-y0)*ceil(in_w/8) + x/8)*channels + c), w_buf the block-diagonal kernels
typedef struct {
    uint32_t num_g;//pixel groups (>= 1)
    uint32_t num_k;//beats per tile (8..4095)
    uint32_t num_f;//filter groups (>= 1)
    uint32_t a_base;//a_buf word address of pixel group 0, beat 0
    uint32_t w_base;//w_buf word address of filter group 0, beat 0
    uint32_t o_base;//o_buf word address of the first output word
    uint32_t o_stride;//output words per pixel group (>= 8*num_f)
    uint32_t p_base;//p_buf entry of the first output channel
    int8_t out_zp;
    int8_t act_min;
    int8_t act_max;
    uint32_t mode;//TPU_MODE_1X1 or TPU_MODE_DEPTHWISE; the fields below are for depthwise only
    uint32_t in_w;//input width and height in pixels
    uint32_t in_h;
    uint32_t stride;//1 (padding 1 on every side) or 2 (padding bottom and right)
    int8_t in_zp;//value of a pixel outside the image
    uint32_t y0;//image row held at a_base
    uint32_t out_y0;//first output row of the job
} tpu_job;

//one p_buf entry, laid out exactly as the 128-bit buffer word (little endian)
typedef struct {
    int32_t bias;//folded bias
    int32_t mult;//quantized multiplier, in [2^30, 2^31)
    uint32_t rshift;//right shift, 0..31 (bits 4:0)
    uint32_t pad;
} tpu_param;

//registers
uint32_t tpu_read(uint32_t offset);
void tpu_write(uint32_t offset, uint32_t value);
uint32_t tpu_version(void);
void tpu_soft_reset(void);
int tpu_start(const tpu_job* job);//0 = started, -1 = the core flagged an error (bad job or busy)
int tpu_busy(void);
int tpu_wait(uint32_t timeout_us);//0 = done, -1 = error bit set, -2 = timeout; clears done/error
uint32_t tpu_cycles(void);//clocks of the last job
uint32_t tpu_tiles(void);//tiles of the last job

//cdma: copy len bytes between any two addresses it can reach (ddr through hp0, the four buffers)
//the caller keeps the cpu caches coherent: flush a ddr source before, invalidate a ddr destination after
int tpu_cdma_copy(uint32_t dst, uint32_t src, uint32_t len);//0 = ok, -1 = cdma error
void tpu_cdma_reset(void);

//cpu access to the buffers (slow, through gp0; fine for small amounts and debugging)
void tpu_buf_write(uint32_t dst, const void* src, uint32_t len);//len a multiple of 4
void tpu_buf_read(void* dst, uint32_t src, uint32_t len);//len a multiple of 4
void tpu_buf_fill(uint32_t dst, uint32_t value, uint32_t len);//len a multiple of 4

#ifdef __cplusplus
}
#endif

#endif
