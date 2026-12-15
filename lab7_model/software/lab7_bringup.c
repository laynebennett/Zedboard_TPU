#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <limits.h>
#include "lab7_hw.h"

#ifdef HOST_TEST
#include <stdio.h>
#include <time.h>
typedef uint64_t XTime;
#define XTime_GetTime(p) (*(p)=(uint64_t)clock())
#define COUNTS_PER_SECOND CLOCKS_PER_SEC
#define xil_printf printf
#define HOST_EMU 1
#define UINTPTR uintptr_t
#else
#include "xparameters.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xtime_l.h"
#include "xaxidma.h"
#include "xaxidma_hw.h"
#include "lab7_hw.h"
#if defined(XPAR_AXIDMA_0_DEVICE_ID)
#define Z_DMA_DEVICE_ID XPAR_AXIDMA_0_DEVICE_ID
#elif defined(XPAR_AXI_DMA_0_DEVICE_ID)
#define Z_DMA_DEVICE_ID XPAR_AXI_DMA_0_DEVICE_ID
#else
#error "AXI DMA absent: rebuild the Vitis platform using the optimized project's new XSA"
#endif
#endif

#if defined(__has_include)
#if __has_include("real_model_data.h")
#include "real_model_data.h"
#define USE_REAL_MODEL_DATA 1
#endif
#endif
#ifndef USE_REAL_MODEL_DATA
#define USE_REAL_MODEL_DATA 0
#endif
#ifndef HOST_TEST
#define REG8(off) Xil_In32((UINTPTR)(INT8_BASE+(off)))
#define WR8(off,v) Xil_Out32((UINTPTR)(INT8_BASE+(off)),(uint32_t)(v))
#endif

#define CONV_N 6
#define MAX_CORE_INPUT 4096
#define MAX_TAPS 144
#define MAX_PIXELS 1024
#define MAX_OUTC 16
#define MAX_FRAME (60*60*32)
#define MAX_WEIGHTS (3*3*64*128)
#define MAX_DMA_RX (MAX_PIXELS*MAX_OUTC)
#define MAX_DENSE_W (2048*256 + 256*200)
#define DMA_POLL 40000000u
#define CORE_POLL 20000000u

static const int conv_H[CONV_N]={64,60,28,26,12,10};
static const int conv_W[CONV_N]={64,60,28,26,12,10};
static const int conv_C[CONV_N]={3,32,32,64,64,64};
static const int conv_M[CONV_N]={32,32,64,64,64,128};
static const int conv_K[CONV_N]={5,5,3,3,3,3};
static const int conv_weight_count[CONV_N]={2400,25600,18432,36864,36864,73728};
static const int conv_weight_offsets[CONV_N]={0,2400,28000,46432,83296,120160};
#define ALL_CONV_WEIGHTS 193888

static int8_t weights[ALL_CONV_WEIGHTS];
static int32_t biases[CONV_N][128];
static int8_t dense1_weights[2048*256];
static int8_t dense2_weights[256*200];
static int32_t dense1_bias[256],dense2_bias[200];
static int8_t image_input[64*64*3];
static int8_t data_a[MAX_FRAME],data_b[MAX_FRAME];
static int32_t cpu_sum[MAX_FRAME],hw_sum[MAX_FRAME],pooled_sum[MAX_FRAME];
static int32_t logits[2][200];
static uint32_t tx_words[MAX_CORE_INPUT] __attribute__((aligned(64)));
static uint32_t rx_words[MAX_DMA_RX] __attribute__((aligned(64)));
#if !defined(HOST_TEST)
static XAxiDma dma;
static int has_mac2=0;
static int has_pool=0;
#endif
#if defined(HOST_TEST)
#ifdef HOST_FORCE_LEGACY
static int has_mac2=0;
static int has_pool=1;
#else
static int has_mac2=1;
static int has_pool=1;  
#endif
#endif
static unsigned tiles=0,channel_passes=0;
static uint64_t upload_ticks=0,kernel_ticks=0,read_ticks=0;
static volatile uint32_t run_checksum=0;

static int8_t clamp8(int32_t a){return a>127?127:(a< -128?-128:(int8_t)a);}
static int32_t add_sat(int32_t a,int32_t b){int64_t c=(int64_t)a+b;return (c>INT32_MAX)?INT32_MAX:(c<INT32_MIN)?INT32_MIN:(int32_t)c;}
static uint64_t elapsed_us(uint64_t ticks){return ticks*1000000ULL/(uint64_t)COUNTS_PER_SECOND;}
#if !USE_REAL_MODEL_DATA
static uint32_t hash32(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
static int8_t pseudo(int idx,int salt){return (int8_t)((int)(hash32((uint32_t)idx*271u+salt*977u)%9u)-4);}
#endif
static void init_data(void){
#if USE_REAL_MODEL_DATA
  
 memcpy(weights,model_conv_weights,sizeof(weights));
 memcpy(biases,model_conv_biases,sizeof(biases));
 memcpy(dense1_weights,model_dense1_weights,sizeof(dense1_weights));
 memcpy(dense2_weights,model_dense2_weights,sizeof(dense2_weights));
 memcpy(dense1_bias,model_dense1_bias,sizeof(dense1_bias));
 memcpy(dense2_bias,model_dense2_bias,sizeof(dense2_bias));
 memcpy(image_input,model_image,sizeof(image_input));
#else
 int l,i;
 for(i=0;i<ALL_CONV_WEIGHTS;++i)weights[i]=pseudo(i,21);
 for(l=0;l<CONV_N;++l)for(i=0;i<conv_M[l];++i)biases[l][i]=(int)((hash32(i+41u*l)%7u))-1;
 for(i=0;i<(int)sizeof(dense1_weights);++i)dense1_weights[i]=pseudo(i,81);
 for(i=0;i<(int)sizeof(dense2_weights);++i)dense2_weights[i]=pseudo(i,82);
 for(i=0;i<256;++i)dense1_bias[i]=(i*7%9)-4;
 for(i=0;i<200;++i)dense2_bias[i]=(i*11%7)-3;
 for(i=0;i<(int)sizeof(image_input);++i)image_input[i]=(int8_t)((int)(hash32(i*11u+543u)%21u)-10);
#endif
}

 
static int8_t activation_for_next(int l,int32_t sum){
 if(sum<0)sum=0;
#if USE_REAL_MODEL_DATA
 { float f=(float)sum*model_conv_gain[l];
   int32_t x=(int32_t)(f+0.5f)+model_conv_next_zi[l]; return clamp8(x); }
#else
 { int shift=(l==0)?4:6;
   return clamp8((sum+(1<<(shift-1)))>>shift); }
#endif
}
static int8_t dense_activation(int layer,int32_t sum){
 if(sum<0)sum=0;
#if USE_REAL_MODEL_DATA
 {float f=(float)sum*model_dense_gain[layer];return clamp8((int32_t)(f+0.5f)+model_dense_next_zi[layer]);}
#else
 (void)layer;
 return clamp8((sum+63)>>7);
#endif
}

#if defined(HOST_TEST)
 
 
static uint32_t mock_regs[32];
static int8_t emu_input[MAX_CORE_INPUT], emu_w[MAX_TAPS*16];
static int32_t emu_bias[16],emu_out[MAX_PIXELS*16];
static uint32_t REG8(uint32_t off){
 if(off==INT8_MAC_VERSION)return INT8_MAC_VERSION_EXPECTED;
 if(off==INT8_POOL_VERSION)return INT8_POOL_VERSION_EXPECTED;
 return mock_regs[off/4];
}
static void WR8(uint32_t off,uint32_t val);
static void emu_compute(int accumulate, int relu){
 int H=mock_regs[2],W=mock_regs[3],C=mock_regs[4],M=mock_regs[5];
 int KH=mock_regs[6],KW=mock_regs[7],OH=H-KH+1,OW=W-KW+1;
 int y,x,m,ky,kx,c;
 for(y=0;y<OH;++y)for(x=0;x<OW;++x)for(m=0;m<M;++m){
  int32_t sum=emu_bias[m];
  for(ky=0;ky<KH;++ky)for(kx=0;kx<KW;++kx)for(c=0;c<C;++c){
   int tap=(ky*KW+kx)*C+c;
   sum+=(int32_t)emu_input[((y+ky)*W+x+kx)*C+c]*(int32_t)emu_w[tap*16+m];
  }
  if(accumulate)sum+=emu_out[(y*OW+x)*16+m];
  emu_out[(y*OW+x)*16+m]=(relu && sum<0)?0:sum;
 }
 mock_regs[1]=2;
}
static void emu_pool(int relu){
 int H=mock_regs[2],W=mock_regs[3],KH=mock_regs[6],KW=mock_regs[7];
 int OH=H-KH+1, OW=W-KW+1, M=mock_regs[5];
 int y,x,m,dy,dx,idx;
 for(y=0;y<OH/2;++y)for(x=0;x<OW/2;++x)for(m=0;m<M;++m){
  int32_t mx=INT32_MIN;
  for(dy=0;dy<2;++dy)for(dx=0;dx<2;++dx){
   int32_t v=emu_out[(((2*y+dy)*OW)+(2*x+dx))*16+m];
   if(v>mx)mx=v;
  }
  idx=(y*(OW/2)+x)*16+m;
  emu_out[idx]=(relu && mx<0)?0:mx;
 }
}
static void WR8(uint32_t off,uint32_t val){
 if(off==0){
   if(val&INT8_CMD_POOL)emu_pool(!!(val&INT8_CMD_RELU));
   else if(val&INT8_CMD_START)emu_compute(!!(val&INT8_CMD_ACCUMULATE),!!(val&INT8_CMD_RELU));
 }
 else if(off/4<32)mock_regs[off/4]=val;
}
static int dma_send(int target,int n){
 int i;
 if(target==1){for(i=0;i<n;++i)emu_input[i]=(int8_t)tx_words[i];}
 else if(target==2){for(i=0;i<n;++i)emu_w[i]=(int8_t)tx_words[i];}
 else if(target==3){for(i=0;i<n;++i)emu_bias[i]=(int32_t)tx_words[i];}
 else return 0;
 return 1;
}
static int dma_receive(int ch,int n){int i;for(i=0;i<n;++i)rx_words[i]=emu_out[(i/ch)*16+i%ch];return 1;}
#else
static void diagnose_dma(const char *name){
 xil_printf("[DMA %s] tx=%08x rx=%08x bridge=%08x in=%u out=%u\r\n",name,
    XAxiDma_ReadReg(dma.RegBase,XAXIDMA_TX_OFFSET+XAXIDMA_SR_OFFSET),
    XAxiDma_ReadReg(dma.RegBase,XAXIDMA_RX_OFFSET+XAXIDMA_SR_OFFSET),
    REG8(INT8_DMA_STATUS),REG8(INT8_DMA_IN_COMPLETED),REG8(INT8_DMA_OUT_COMPLETED));
}
static int dma_init(void){
 XAxiDma_Config *cfg=XAxiDma_LookupConfig(Z_DMA_DEVICE_ID);
 if(!cfg||XAxiDma_CfgInitialize(&dma,cfg)!=XST_SUCCESS||XAxiDma_HasSg(&dma)){
  xil_printf("[FAIL] AXI DMA init or wrong SG configuration\r\n");return 0;
 }
 XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DMA_TO_DEVICE);
 XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DEVICE_TO_DMA);
 return 1;
}
static int dma_send(int target,int n){
 unsigned j;int rc;
 if(n<=0||n>MAX_CORE_INPUT){xil_printf("[BUG] dma_send size=%d\r\n",n);return 0;}
 WR8(INT8_DMA_TARGET,target);WR8(INT8_DMA_WORDS,n);
 Xil_DCacheFlushRange((INTPTR)tx_words,(uint32_t)n*4u);
 rc=XAxiDma_SimpleTransfer(&dma,(UINTPTR)tx_words,(uint32_t)n*4u,XAXIDMA_DMA_TO_DEVICE);
 if(rc!=XST_SUCCESS){diagnose_dma("start MM2S");return 0;}
 for(j=0;j<DMA_POLL;++j)if(!XAxiDma_Busy(&dma,XAXIDMA_DMA_TO_DEVICE))break;
 if(j==DMA_POLL||REG8(INT8_DMA_IN_COMPLETED)!=(uint32_t)n||(REG8(INT8_DMA_STATUS)&4u)){
  diagnose_dma("end MM2S");return 0;
 }
 return 1;
}
static int dma_receive(int channels,int n){
 unsigned j;int rc;
 if(n<=0||n>MAX_DMA_RX){xil_printf("[BUG] dma_receive size=%d\r\n",n);return 0;}
 Xil_DCacheInvalidateRange((INTPTR)rx_words,(uint32_t)n*4u);
 WR8(INT8_DMA_COUT,channels);WR8(INT8_DMA_OUT_WORDS,n);
 rc=XAxiDma_SimpleTransfer(&dma,(UINTPTR)rx_words,(uint32_t)n*4u,XAXIDMA_DEVICE_TO_DMA);
 if(rc!=XST_SUCCESS){diagnose_dma("start S2MM");return 0;}
 for(j=0;j<DMA_POLL;++j)if(!XAxiDma_Busy(&dma,XAXIDMA_DEVICE_TO_DMA))break;
 Xil_DCacheInvalidateRange((INTPTR)rx_words,(uint32_t)n*4u);
 if(j==DMA_POLL||REG8(INT8_DMA_OUT_COMPLETED)!=(uint32_t)n||(REG8(INT8_DMA_STATUS)&4u)){
  diagnose_dma("end S2MM");return 0;
 }
 return 1;
}
#endif

static void conv_reference(int l,const int8_t *src,int32_t *out){
 int H=conv_H[l],W=conv_W[l],C=conv_C[l],M=conv_M[l],K=conv_K[l];
 int OH=H-K+1,OW=W-K+1,oy,ox,kx,ky,ic,oc;
 const int8_t *weights_here=weights+conv_weight_offsets[l];
 for(oy=0;oy<OH;++oy)for(ox=0;ox<OW;++ox){
  for(oc=0;oc<M;++oc)out[(oy*OW+ox)*M+oc]=biases[l][oc];
  for(ky=0;ky<K;++ky)for(kx=0;kx<K;++kx)for(ic=0;ic<C;++ic){
   int x=src[((oy+ky)*W+ox+kx)*C+ic];
   const int8_t *wk=weights_here+((ky*K+kx)*C+ic)*M;
   for(oc=0;oc<M;++oc)
    out[(oy*OW+ox)*M+oc]+=x*(int)wk[oc];
  }
 }
 for(oy=0;oy<OH*OW*M;++oy)if(out[oy]<0)out[oy]=0;
}
static int conv_fpga_tiled(int l,const int8_t *src,int32_t *out){
 const int H=conv_H[l],W=conv_W[l],C=conv_C[l],M=conv_M[l],K=conv_K[l];
 const int OH=H-K+1,OW=W-K+1;
 const int groupMax=MAX_TAPS/(K*K);
 int oc0,ic0,yy,co,ci,tn,tile_rows,rs,iy,xx,ic,p,outn;
 uint32_t st;unsigned spins;
 XTime t0,t1;
 const int8_t *wk=weights+conv_weight_offsets[l];
 for(p=0;p<OH*OW*M;++p)out[p]=0;
 for(oc0=0;oc0<M;oc0+=MAX_OUTC){
  co=(M-oc0>MAX_OUTC)?MAX_OUTC:(M-oc0);
  for(ic0=0;ic0<C;ic0+=groupMax){
   ci=(C-ic0>groupMax)?groupMax:(C-ic0);
    
   tn=K*K*ci;
   for(p=0;p<tn;++p)for(ic=0;ic<16;++ic){
    int global=(p/ci)*C+(ic0+p%ci);
    tx_words[p*16+ic]=(ic<co)?(uint32_t)(int32_t)wk[global*M+oc0+ic]:0;
   }
   XTime_GetTime(&t0);
   if(!dma_send(INT8_DMA_WEIGHT,tn*16))return 0;
   for(ic=0;ic<16;++ic)tx_words[ic]=0;
   if(!dma_send(INT8_DMA_BIAS,16))return 0;
   XTime_GetTime(&t1);upload_ticks+=(uint64_t)(t1-t0);
   yy=0;
   while(yy<OH){
     
     
    tile_rows=(has_mac2?MAX_CORE_INPUT:4000)/(W*ci)-(K-1);
    if(tile_rows>(has_mac2?MAX_PIXELS:4000/co)/OW)
       tile_rows=(has_mac2?MAX_PIXELS:4000/co)/OW;
    if(tile_rows>OH-yy)tile_rows=OH-yy;
    if(tile_rows<=0){xil_printf("[BUG] invalid tile rows layer=%d ci=%d\r\n",l,ci);return 0;}
    rs=tile_rows+K-1;
    for(iy=0;iy<rs;++iy)for(xx=0;xx<W;++xx)for(ic=0;ic<ci;++ic){
     p=(iy*W+xx)*ci+ic;
     tx_words[p]=(uint32_t)(int32_t)src[((yy+iy)*W+xx)*C+ic0+ic];
    }
    WR8(INT8_H,rs);WR8(INT8_W,W);WR8(INT8_CIN,ci);WR8(INT8_COUT,co);
    WR8(INT8_KH,K);WR8(INT8_KW,K);
    XTime_GetTime(&t0);
    if(!dma_send(INT8_DMA_INPUT,rs*W*ci))return 0;
    XTime_GetTime(&t1);upload_ticks+=(uint64_t)(t1-t0);
    WR8(INT8_CTRL,1u);  
    XTime_GetTime(&t0);
    for(spins=0;spins<CORE_POLL;++spins){st=REG8(INT8_STATUS);if(st&(INT8_DONE|INT8_ERROR))break;}
    if(spins==CORE_POLL || !(st&INT8_DONE) || (st&INT8_ERROR)){
     xil_printf("[FAIL] conv layer=%d oc=%d ic=%d row=%d status=%08x\r\n",l,oc0,ic0,yy,st);return 0;
    }
    XTime_GetTime(&t1);kernel_ticks+=(uint64_t)(t1-t0);
    outn=tile_rows*OW*co;
    XTime_GetTime(&t0);
    if(!dma_receive(co,outn))return 0;
    for(p=0;p<tile_rows*OW;++p)for(ic=0;ic<co;++ic){
     int global=((yy*OW+p)*M+oc0+ic);
     out[global]=add_sat(out[global],(int32_t)rx_words[p*co+ic]);
    }
    XTime_GetTime(&t1);read_ticks+=(uint64_t)(t1-t0);
    ++tiles;
    yy+=tile_rows;
   }
   ++channel_passes;
  }
 }
 for(p=0;p<OH*OW;++p)for(ic=0;ic<M;++ic){
  int idx=p*M+ic;
  out[idx]=add_sat(out[idx],biases[l][ic]);
  if(out[idx]<0)out[idx]=0;
 }
 return 1;
}


static int poll_core(int layer){
 uint32_t st=0;unsigned spin;
 for(spin=0;spin<CORE_POLL;++spin){st=REG8(INT8_STATUS);if(st&(INT8_DONE|INT8_ERROR))break;}
 if(spin==CORE_POLL || !(st&INT8_DONE) || (st&INT8_ERROR)){
  xil_printf("[FAIL] core op layer=%d status=%08x\r\n",layer,st);return 0;
 }
 return 1;
}

static int conv_fpga_fused(int l,const int8_t *src,int32_t *out){
 const int H=conv_H[l],W=conv_W[l],C=conv_C[l],M=conv_M[l],K=conv_K[l];
 const int OH=H-K+1,OW=W-K+1, pooled=(l==1 || l==3 || l==5);
 const int G=MAX_TAPS/(K*K);
 const int dstw=pooled?OW/2:OW;
 const int max_ci=(C<G)?C:G;
 const int max_input=MAX_CORE_INPUT/(W*max_ci)-(K-1);
 const int max_output=MAX_PIXELS/OW;
 const int8_t *wk=weights+conv_weight_offsets[l];
 int oc0,yy,ic0,co,ci,rows,rs,iy,x,c,t,o,q,global,count,nout,out_y;
 XTime t0,t1;
 if(pooled && (OH&1 || OW&1))return 0;
 rows=max_input<max_output?max_input:max_output;
 if(rows>OH)rows=OH;
 if(pooled)rows&=~1;
 if(rows<1)return 0;
 for(oc0=0;oc0<M;oc0+=MAX_OUTC){
  co=(M-oc0<MAX_OUTC)?M-oc0:MAX_OUTC;
  for(yy=0;yy<OH;yy+=rows){
   int tile_rows=(OH-yy<rows)?OH-yy:rows;
   rs=tile_rows+K-1;
   for(ic0=0;ic0<C;ic0+=G){
    ci=(C-ic0<G)?C-ic0:G;
    count=K*K*ci;
    for(t=0;t<count;++t)for(o=0;o<16;++o){
     global=(t/ci)*C+(ic0+t%ci);
     tx_words[t*16+o]=(o<co)?(uint32_t)(int32_t)wk[global*M+oc0+o]:0;
    }
    XTime_GetTime(&t0);
    if(!dma_send(INT8_DMA_WEIGHT,count*16))return 0;
    for(o=0;o<16;++o)tx_words[o]=(o<co && ic0==0)?(uint32_t)biases[l][oc0+o]:0;
    if(!dma_send(INT8_DMA_BIAS,16))return 0;
    XTime_GetTime(&t1);upload_ticks+=(uint64_t)(t1-t0);
    for(iy=0;iy<rs;++iy)for(x=0;x<W;++x)for(c=0;c<ci;++c){
     t=(iy*W+x)*ci+c;
     tx_words[t]=(uint32_t)(int32_t)src[((yy+iy)*W+x)*C+ic0+c];
    }
    WR8(INT8_H,rs);WR8(INT8_W,W);WR8(INT8_CIN,ci);WR8(INT8_COUT,co);
    WR8(INT8_KH,K);WR8(INT8_KW,K);
    XTime_GetTime(&t0);
    if(!dma_send(INT8_DMA_INPUT,rs*W*ci))return 0;
    XTime_GetTime(&t1);upload_ticks+=(uint64_t)(t1-t0);
    WR8(INT8_CTRL,INT8_CMD_START|(ic0?INT8_CMD_ACCUMULATE:0));
    XTime_GetTime(&t0);
    if(!poll_core(l))return 0;
    XTime_GetTime(&t1);kernel_ticks+=(uint64_t)(t1-t0);
    ++tiles;
   }
   if(pooled){
    WR8(INT8_CTRL,INT8_CMD_POOL|INT8_CMD_RELU);
    XTime_GetTime(&t0);
    if(!poll_core(l))return 0;
    XTime_GetTime(&t1);kernel_ticks+=(uint64_t)(t1-t0);
   }
   nout=(pooled?tile_rows/2:tile_rows)*dstw*co;
   XTime_GetTime(&t0);
   if(!dma_receive(co,nout))return 0;
   out_y=pooled?yy/2:yy;
   for(q=0;q<nout/co;++q)for(o=0;o<co;++o){
    global=((out_y*dstw+q)*M)+oc0+o;
    out[global]=(int32_t)rx_words[q*co+o];
    if(out[global]<0)out[global]=0;
   }
   XTime_GetTime(&t1);read_ticks+=(uint64_t)(t1-t0);
  }
  channel_passes+=(C+G-1)/G;
 }
 return 1;
}

static void pool_raw_ref(const int32_t *src,int32_t *dst,int H,int W,int C){
 int y,x,c,dy,dx;int W2=W/2;
 for(y=0;y<H/2;++y)for(x=0;x<W2;++x)for(c=0;c<C;++c){
  int32_t mx=INT32_MIN;
  for(dy=0;dy<2;++dy)for(dx=0;dx<2;++dx){
   int32_t v=src[((2*y+dy)*W+2*x+dx)*C+c];
   if(v>mx)mx=v;
  }
  dst[(y*W2+x)*C+c]=mx<0?0:mx;
 }
}

static int dense_fpga(const int8_t *src,int nin,int nout,
 const int8_t *w,const int32_t *bias,int8_t *dst,int32_t *logits,int layer){
 int oc0,ic0,co,ci,t,j;
 XTime t0,t1;
 for(oc0=0;oc0<nout;oc0+=16){
  co=(nout-oc0<16)?nout-oc0:16;
  for(ic0=0;ic0<nin;ic0+=MAX_TAPS){
   ci=(nin-ic0<MAX_TAPS)?nin-ic0:MAX_TAPS;
   for(t=0;t<ci;++t)for(j=0;j<16;++j){
    tx_words[t*16+j]=j<co?(uint32_t)(int32_t)w[(ic0+t)*nout+oc0+j]:0;
   }
   XTime_GetTime(&t0);
   if(!dma_send(INT8_DMA_WEIGHT,ci*16))return 0;
   for(j=0;j<16;++j)tx_words[j]=j<co && ic0==0?(uint32_t)bias[oc0+j]:0;
   if(!dma_send(INT8_DMA_BIAS,16))return 0;
   for(t=0;t<ci;++t)tx_words[t]=(uint32_t)(int32_t)src[ic0+t];
   WR8(INT8_H,1);WR8(INT8_W,1);WR8(INT8_CIN,ci);
   WR8(INT8_COUT,co);WR8(INT8_KH,1);WR8(INT8_KW,1);
   if(!dma_send(INT8_DMA_INPUT,ci))return 0;
   XTime_GetTime(&t1);upload_ticks+=(uint64_t)(t1-t0);
   WR8(INT8_CTRL,INT8_CMD_START|(ic0?INT8_CMD_ACCUMULATE:0));
   XTime_GetTime(&t0);
   if(!poll_core(10+layer))return 0;
   XTime_GetTime(&t1);kernel_ticks+=(uint64_t)(t1-t0);
   ++tiles;
  }
  XTime_GetTime(&t0);
  if(!dma_receive(co,co))return 0;
  for(j=0;j<co;++j){
   int32_t sum=(int32_t)rx_words[j];
   if(logits)logits[oc0+j]=sum;
   else dst[oc0+j]=dense_activation(layer,sum);
  }
  XTime_GetTime(&t1);read_ticks+=(uint64_t)(t1-t0);
  ++channel_passes;
 }
 return 1;
}

static void maxpool2(const int8_t *src,int8_t *dst,int H,int W,int C){
 int y,x,c,dy,dx,outW=W/2;
 for(y=0;y<H/2;++y)for(x=0;x<W/2;++x)for(c=0;c<C;++c){
  int8_t mx=-128;
  for(dy=0;dy<2;++dy)for(dx=0;dx<2;++dx){
   int8_t a=src[((2*y+dy)*W+(2*x+dx))*C+c];if(a>mx)mx=a;
  }
  dst[(y*outW+x)*C+c]=mx;
 }
}
static void dense_reference(const int8_t *src,int size_in,int size_out,
 const int8_t *w,const int32_t *bias,int8_t *out,int layer){
 int o,i;
 for(o=0;o<size_out;++o){
  int32_t sum=bias[o];
  for(i=0;i<size_in;++i)sum+=(int32_t)src[i]*(int32_t)w[i*size_out+o];
  out[o]=dense_activation(layer,sum);
 }
}
static void dense_logits(const int8_t *src,const int8_t *w,const int32_t *bias,int32_t *out){
 int j,i;
 for(j=0;j<200;++j){
  int32_t acc=bias[j];
  for(i=0;i<256;++i)acc+=(int32_t)src[i]*(int32_t)w[i*200+j];
  out[j]=acc;
 }
}
static float approx_exp_negative(float x){
 const float ln2=0.69314718056f;
 int k;float r,r2,p;
 if(x<=-48.0f)return 0.0f;
 if(x>=0.0f)return 1.0f;
 k=(int)(x/ln2);r=x-(float)k*ln2;
 r2=r*r;
 p=1.0f+r+r2*0.5f+r2*r*(1.0f/6.0f)+r2*r2*(1.0f/24.0f)
   +r2*r2*r*(1.0f/120.0f)+r2*r2*r2*(1.0f/720.0f);
 while(k<0){p*=0.5f;++k;}
 return p;
}
static int softmax_top(const int32_t *out,float *confidence){
 int i,best=0;float sum=0.0f,maxlog;
#if USE_REAL_MODEL_DATA
 const float gain=model_dense_gain[1];
#else
 const float gain=1.0f/128.0f;
#endif
 for(i=1;i<200;++i)if(out[i]>out[best])best=i;
 maxlog=(float)out[best];
 for(i=0;i<200;++i)sum+=approx_exp_negative(((float)out[i]-maxlog)*gain);
 *confidence=(sum>0.0f)?1.0f/sum:0.0f;
 return best;
}
static int run_network(int mode,int32_t out[200],int check_layers){
 int l,i,n,OH,OW,pooled;int8_t dense_mid[256];
 int8_t *src=data_a,*dst=data_b,*temp;
 memcpy(src,image_input,sizeof(image_input));
 for(l=0;l<CONV_N;++l){
  OH=conv_H[l]-conv_K[l]+1; OW=conv_W[l]-conv_K[l]+1;
  pooled=(l==1 || l==3 || l==5);
  n=OH*OW*conv_M[l];
  if(mode==0)conv_reference(l,src,hw_sum);
  else if(mode==1){if(!conv_fpga_tiled(l,src,hw_sum))return 0;}
  else if(!conv_fpga_fused(l,src,hw_sum))return 0;
  if(mode==2 && pooled)n=(OH/2)*(OW/2)*conv_M[l];
  if(mode!=0 && check_layers){
   int mismatch=0;
   conv_reference(l,src,cpu_sum);
   if(mode==2 && pooled)pool_raw_ref(cpu_sum,pooled_sum,OH,OW,conv_M[l]);
   const int32_t *expected=(mode==2 && pooled)?pooled_sum:cpu_sum;
   for(i=0;i<n;++i)if(expected[i]!=hw_sum[i]){
    if(mismatch<5)xil_printf("  mismatch [%d] expected=%d FPGA=%d\r\n",i,expected[i],hw_sum[i]);
    ++mismatch;
   }
   if(mismatch){xil_printf("[FAIL] CONV%d mismatches=%d mode=%d\r\n",l+1,mismatch,mode);return 0;}
   xil_printf("[PASS] CONV%d %d/%d values mode=%d%s\r\n",l+1,n,n,mode,mode==2&&pooled?" fused maxpool":"");
  }
  for(i=0;i<n;++i)dst[i]=activation_for_next(l,hw_sum[i]);
  temp=dst;dst=src;src=temp;
  if(mode!=2){
   if(l==1){maxpool2(src,dst,56,56,32);temp=dst;dst=src;src=temp;}
   if(l==3){maxpool2(src,dst,24,24,64);temp=dst;dst=src;src=temp;}
   if(l==5){maxpool2(src,dst,8,8,128);temp=dst;dst=src;src=temp;}
  }
 }
 if(mode==2){
  if(!dense_fpga(src,2048,256,dense1_weights,dense1_bias,dense_mid,0,0))return 0;
  if(!dense_fpga(dense_mid,256,200,dense2_weights,dense2_bias,0,out,1))return 0;
 } else {
  dense_reference(src,2048,256,dense1_weights,dense1_bias,dense_mid,0);
  dense_logits(dense_mid,dense2_weights,dense2_bias,out);
 }
 return 1;
}
static int check_logits(const int32_t *a,const int32_t *b,const char *name){
 int i,mis=0;
 for(i=0;i<200;++i)if(a[i]!=b[i]){
  if(mis<8)xil_printf("[MISMATCH] %s class=%d CPU=%d FPGA=%d\r\n",name,i,a[i],b[i]);
  ++mis;
 }
 if(mis){xil_printf("[FAIL] %s mismatched=%d\r\n",name,mis);return 0;}
 xil_printf("[PASS] %s 200/200 logits identical\r\n",name);return 1;
}
static int topclass(const int32_t *v){int i,best=0;for(i=1;i<200;++i)if(v[i]>v[best])best=i;return best;}
int main(void){
 int i, mode, image_idx, image_count=1;
 int fp32_agreement=0, measured_images=0;
 int32_t check_out[200];
 float confidence=0.0f;
 XTime t0,t1;
 uint64_t times[3]={0,0,0};
 uint64_t totals[3]={0,0,0};
 int32_t full_out[200];
 xil_printf("\r\n=== LAB7 ACTUAL MODEL DATA: FPGA INT8 DMA VALIDATION ===\r\n");
 xil_printf("64x64x3, six convolutions, three pools, two dense layers\r\n");
 xil_printf("Parameters: %s\r\n",USE_REAL_MODEL_DATA?"FP32 course model quantized to INT8":"deterministic test fixtures");
#ifndef HOST_TEST
 if(REG8(INT8_DMA_SIGNATURE)!=INT8_DMA_SIGNATURE_EXPECTED){
  xil_printf("[FAIL] INT8 DMA bridge not found; program the Lab 7 bitstream.\r\n");
  return 1;
 }
 has_mac2=(REG8(INT8_MAC_VERSION)==INT8_MAC_VERSION_EXPECTED);
 has_pool=(REG8(INT8_POOL_VERSION)==INT8_POOL_VERSION_EXPECTED);
 xil_printf("[HW] INT8 MAC=%s DMA active, fused pool/accumulate=%s\r\n",has_mac2?"pipelined":"legacy",has_pool?"yes":"no");
 if(!dma_init())return 1;
#endif
 init_data();
#if USE_REAL_MODEL_DATA
 image_count=REAL_MODEL_IMAGE_COUNT;
#endif
 for(image_idx=0;image_idx<image_count;++image_idx){
  xil_printf("\r\n--- IMAGE %d / %d ---\r\n",image_idx+1,image_count);
#if USE_REAL_MODEL_DATA
  memcpy(image_input,model_images[image_idx],sizeof(image_input));
#if HAS_FP32_REFERENCES
  { int refcls=model_reference_topclass[image_idx];
    unsigned milli=(unsigned)(model_reference_probabilities[image_idx][refcls]*1000.0f+0.5f);
    xil_printf("[FP32 reference] image_%d: class=%d probability=%u.%03u\r\n",image_idx,refcls,milli/1000u,milli%1000u);
  }
#endif
#endif
  if(!run_network(0,logits[0],0))return 1;
  if(!run_network(1,check_out,1))return 1;
  if(!check_logits(logits[0],check_out,"INT8_DMA_PRECHECK"))return 1;
  if(has_pool){
   if(!run_network(2,full_out,1))return 1;
   if(!check_logits(logits[0],full_out,"INT8_DMA_FULL_PRECHECK"))return 1;
  } else xil_printf("[SKIP] Full hardware path needs fused pool/accumulate core.\r\n");
  for(mode=0;mode<(has_pool?3:2);++mode){
   tiles=channel_passes=0;
   upload_ticks=kernel_ticks=read_ticks=0;
   XTime_GetTime(&t0);
   if(!run_network(mode,mode==2?full_out:logits[mode],0))return 1;
   (void)softmax_top(mode==2?full_out:logits[mode],&confidence);
   XTime_GetTime(&t1);
   times[mode]=(uint64_t)(t1-t0);
   totals[mode]+=times[mode];
   if(mode && !check_logits(logits[0],mode==2?full_out:logits[1],
                 mode==2?"INT8_DMA_FULL":"INT8_DMA_CONV"))return 1;
   xil_printf("[RESULT] image=%d mode=%d time=%u us tiles=%u channel_passes=%u topclass=%d\r\n",
      image_idx,mode,(unsigned)elapsed_us(times[mode]),tiles,channel_passes,topclass(mode==2?full_out:logits[mode]));
   xil_printf("  INT8 softmax topclass probability=%u.%03u\r\n",(unsigned)confidence,(unsigned)(confidence*1000.0f)%1000u);
   if(mode) xil_printf("  upload=%u us execute=%u us readback=%u us\r\n",
      (unsigned)elapsed_us(upload_ticks),(unsigned)elapsed_us(kernel_ticks),
      (unsigned)elapsed_us(read_ticks));
  }
#if USE_REAL_MODEL_DATA && HAS_FP32_REFERENCES
  { int refcls=model_reference_topclass[image_idx];
    int quantcls=topclass(logits[0]);
    if(refcls==quantcls){
      ++fp32_agreement;
      xil_printf("[MATCH] image_%d INT8 class %d matches original FP32 prediction\r\n",image_idx,quantcls);
    } else {
      xil_printf("[QUANTIZATION DIFFERENCE] image_%d INT8 class=%d vs FP32 class=%d\r\n",image_idx,quantcls,refcls);
    }
  }
#endif
  for(i=0;i<200;++i)run_checksum+=((uint32_t)logits[0][i]&255u);
  ++measured_images;
 }
 xil_printf("\r\n[SUMMARY] image_count=%d CPU/FPGA numerical equivalence=PASS\r\n",measured_images);
 xil_printf("[SUMMARY] cumulative CPU=%u us DMA conv=%u us DMA full=%u us\r\n",
    (unsigned)elapsed_us(totals[0]),(unsigned)elapsed_us(totals[1]),(unsigned)elapsed_us(totals[2]));
#if USE_REAL_MODEL_DATA && HAS_FP32_REFERENCES
 xil_printf("[SUMMARY] FP32-to-INT8 top-1 prediction agreement=%d/%d (NOT classification accuracy)\r\n",
    fp32_agreement,image_count);
#endif
 xil_printf("RESULT: PASS: %d images, all FPGA outputs match INT8 CPU reference; checksum=%08x\r\n",measured_images,run_checksum);
 return 0;
}
