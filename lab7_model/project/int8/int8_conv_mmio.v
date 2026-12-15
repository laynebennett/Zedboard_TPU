`timescale 1ns/1ps
 
 
 
 
module int8_conv_mmio #(
 parameter integer MAX_INPUT=4096, MAX_TAPS=144, MAX_PIXELS=1024
)(
 input wire clk, rst,
 input wire bus_valid, bus_we,
 input wire [18:0] bus_addr,
 input wire [31:0] bus_wdata,
 output reg [31:0] bus_rdata,
 output wire bus_ready,
 output wire busy,
 output reg done, error
);
 localparam IDLE=4'd0, PREP=4'd1, FETCH=4'd2, MAC=4'd3, STORE=4'd4,
            ACC_READ=4'd5, POOL_READ=4'd6, POOL_CAPTURE=4'd7, POOL_WRITE=4'd8;
 reg [3:0] state;
 reg [7:0] cfg_h,cfg_w,cfg_cin,cfg_cout,cfg_kh,cfg_kw;
 reg cfg_relu, cfg_accumulate;
 reg [15:0] pool_index, pool_x, pool_y, pool_row_base, pool_pixels;
 reg [1:0] pool_phase;
 reg signed [31:0] pool_max[0:15];
 wire [15:0] pool_source = pool_row_base + (pool_phase[1] ? out_w : 16'd0)
                             + (pool_x << 1) + pool_phase[0];
 reg [15:0] pix,tap;
 reg [15:0] oy,ox,ky,kx,ic;
 reg [15:0] out_w,out_h,num_pixels,num_taps;
 reg [15:0] in_base; // pixel base for current output position
 wire [15:0] in_addr = (((oy+ky)*cfg_w+(ox+kx))*cfg_cin+ic);
 // One-cycle look-ahead: each MAC consumes the synchronous RAM read from
 // the previous cycle, while the RAM ports load the next tap.
 wire [15:0] next_ic = (ic==cfg_cin-1) ? 16'd0 : (ic+16'd1);
 wire [15:0] next_kx = (ic==cfg_cin-1 && kx==cfg_kw-1) ? 16'd0 :
                       ((ic==cfg_cin-1) ? (kx+16'd1) : kx);
 wire [15:0] next_ky = (ic==cfg_cin-1 && kx==cfg_kw-1) ? (ky+16'd1) : ky;
 wire [15:0] next_in_addr = (((oy+next_ky)*cfg_w+(ox+next_kx))*cfg_cin+next_ic);
 wire prefetch_next = state==MAC && (tap+16'd1<num_taps);
 wire [15:0] bank_idx=bus_addr[15:2];
 wire [3:0] bank=bank_idx[3:0];
 wire [15:0] bank_offset=bank_idx>>4;
 wire rd_req=bus_valid && !bus_we;
 wire wr_req=bus_valid && bus_we;
 wire [2:0] region=bus_addr[18:16];
 wire input_rd=rd_req && region==3'd1;
 wire wt_rd=rd_req && region==3'd2;
 wire result_rd=rd_req && region==3'd4;
 reg [31:0] ctrl_read;
 reg [2:0] rd_region;
 reg [3:0] rd_bank;
 reg signed [31:0] acc[0:15];
 reg signed [31:0] biases[0:15];
 reg signed [7:0] in_data;
 reg signed [7:0] weight_data[0:15];
 reg signed [31:0] output_data[0:15];
  
 (* ram_style = "block" *) reg signed [7:0] input_mem[0:MAX_INPUT-1];
 genvar g;
 generate for(g=0;g<16;g=g+1) begin: BANKS
   (* ram_style = "block" *) reg signed [7:0] weights[0:MAX_TAPS-1];
   (* ram_style = "block" *) reg [31:0] outputs[0:MAX_PIXELS-1];
   wire mem_wr=wr_req && state==IDLE && bank==g;
   wire [15:0] weight_addr=(state==FETCH) ? tap : (prefetch_next ? tap+16'd1 : bank_offset);
   wire write_output=(state==STORE || state==POOL_WRITE) && (g<cfg_cout);
   wire [15:0] out_write_addr=(state==POOL_WRITE)?pool_index:pix;
   wire [15:0] out_read_addr=(state==ACC_READ) ? pix :
                             (state==POOL_READ) ? pool_source : bank_offset;
   wire out_read_en=(state==ACC_READ || state==POOL_READ || result_rd);
   wire signed [31:0] accumulated=acc[g]+(cfg_accumulate ? output_data[g] : 32'sd0);
   wire signed [31:0] raw_write=(state==POOL_WRITE)?pool_max[g]:accumulated;
   wire [31:0] out_write_data=(cfg_relu && raw_write<0)?32'd0:raw_write;
   always @(posedge clk) begin
     if(mem_wr && region==3'd2 && bank_offset<MAX_TAPS) weights[bank_offset]<=bus_wdata[7:0];
     if(state==FETCH || prefetch_next || wt_rd) weight_data[g]<=weights[weight_addr];
     if(write_output) outputs[out_write_addr]<=out_write_data;
     if(out_read_en) output_data[g]<=outputs[out_read_addr];
   end
 end endgenerate
 wire [15:0] input_addr=(state==FETCH) ? in_addr : (prefetch_next ? next_in_addr : bank_idx);
 always @(posedge clk) begin
   if(wr_req && region==3'd1 && state==IDLE && bank_idx<MAX_INPUT) input_mem[bank_idx]<=bus_wdata[7:0];
   if(state==FETCH || prefetch_next || input_rd) in_data<=input_mem[input_addr];
 end
 assign busy=(state!=IDLE);
 assign bus_ready=bus_valid;
 integer k;
 always @* begin
   case(rd_region)
    3'd1:bus_rdata={{24{in_data[7]}},in_data};
    3'd2:bus_rdata={{24{weight_data[rd_bank][7]}},weight_data[rd_bank]};
    3'd4:bus_rdata=output_data[rd_bank];
    default:bus_rdata=ctrl_read;
   endcase
 end
 always @(posedge clk) begin
  if(rst) begin
   state<=IDLE; done<=0;error<=0;
   cfg_h<=0;cfg_w<=0;cfg_cin<=0;cfg_cout<=0;cfg_kh<=0;cfg_kw<=0;cfg_relu<=0;cfg_accumulate<=0;
   pool_index<=0;pool_x<=0;pool_y<=0;pool_row_base<=0;pool_pixels<=0;pool_phase<=0;
   pix<=0;tap<=0;oy<=0;ox<=0;ky<=0;kx<=0;ic<=0;
   out_w<=0;out_h<=0;num_pixels<=0;num_taps<=0;in_base<=0;
   ctrl_read<=0; rd_region<=0;rd_bank<=0;
   for(k=0;k<16;k=k+1)begin acc[k]<=0; biases[k]<=0;pool_max[k]<=32'sh80000000;end
  end else begin
   if(rd_req) begin
    rd_region<=region;rd_bank<=bank;
    case(region)
     3'd0:case(bus_addr[7:2])
       0:ctrl_read<={30'd0,cfg_relu,1'b0};
       1:ctrl_read<={29'd0,error,done,busy};
       2:ctrl_read<=cfg_h; 3:ctrl_read<=cfg_w;
       4:ctrl_read<=cfg_cin;5:ctrl_read<=cfg_cout;
       6:ctrl_read<=cfg_kh;7:ctrl_read<=cfg_kw;
       16:ctrl_read<=32'h4d414332;
       17:ctrl_read<=32'h504f4f4c;  
       default:ctrl_read<=0;
      endcase
     3'd1:ctrl_read<=0; // input RAM read port value available via in_data next cycle
     3'd2:ctrl_read<=0;  
     3'd3:ctrl_read<=biases[bank];
     3'd4:ctrl_read<=0;  
     default:ctrl_read<=0;
    endcase
   end
   if(wr_req)begin
    case(region)
      3'd0:case(bus_addr[7:2])
       0:begin
        cfg_relu<=bus_wdata[1];
        if(bus_wdata[2]) begin
         done<=0;error<=0;
         if(state!=IDLE || out_w==0 || out_h==0 || out_w[0] || out_h[0]) error<=1;
         else begin
          pool_index<=0;pool_x<=0;pool_y<=0;pool_row_base<=0;pool_phase<=0;
          pool_pixels<=(out_w >> 1)*(out_h >> 1);
          for(k=0;k<16;k=k+1) pool_max[k]<=32'sh80000000;
          state<=POOL_READ;
         end
        end else if(bus_wdata[0])begin
         done<=0;error<=0;
         if(state!=IDLE || cfg_h==0 || cfg_w==0 || cfg_cin==0 || cfg_cout==0 || cfg_cout>16 ||
            cfg_kh==0 || cfg_kw==0 || cfg_kh>cfg_h || cfg_kw>cfg_w ||
            cfg_h*cfg_w*cfg_cin>MAX_INPUT || cfg_kh*cfg_kw*cfg_cin>MAX_TAPS ||
            (cfg_h-cfg_kh+1)*(cfg_w-cfg_kw+1)>MAX_PIXELS) error<=1;
         else begin
          cfg_accumulate<=bus_wdata[3];
          pix<=0;tap<=0;oy<=0;ox<=0;ky<=0;kx<=0;ic<=0;
          out_w<=cfg_w-cfg_kw+1;out_h<=cfg_h-cfg_kh+1;
          num_pixels<=(cfg_h-cfg_kh+1)*(cfg_w-cfg_kw+1);
          num_taps<=cfg_kh*cfg_kw*cfg_cin;
          state<=PREP;
         end
        end
       end
       2:if(state==IDLE)cfg_h<=bus_wdata[7:0];
       3:if(state==IDLE)cfg_w<=bus_wdata[7:0];
       4:if(state==IDLE)cfg_cin<=bus_wdata[7:0];
       5:if(state==IDLE)cfg_cout<=bus_wdata[7:0];
       6:if(state==IDLE)cfg_kh<=bus_wdata[7:0];
       7:if(state==IDLE)cfg_kw<=bus_wdata[7:0];
       default:;
      endcase
      3'd3:if(state==IDLE)biases[bank]<=bus_wdata;
      default:;
    endcase
   end
   case(state)
     IDLE:;
     PREP:begin
       for(k=0;k<16;k=k+1)acc[k]<=biases[k];
       tap<=0;ky<=0;kx<=0;ic<=0;state<=FETCH;
     end
     FETCH:state<=MAC;
     MAC:begin
       for(k=0;k<16;k=k+1)
         if(k<cfg_cout) acc[k]<=acc[k]+$signed(in_data)*$signed(weight_data[k]);
       if(tap==num_taps-1)state<=cfg_accumulate ? ACC_READ : STORE;
       else begin
        tap<=tap+1;
        ic<=next_ic;
        kx<=next_kx;
        ky<=next_ky;
        state<=MAC;
       end
     end
     ACC_READ:state<=STORE;
     STORE:begin
       if(pix==num_pixels-1)begin state<=IDLE;done<=1;end
       else begin
        pix<=pix+1;
        if(ox==out_w-1)begin ox<=0;oy<=oy+1;end
        else ox<=ox+1;
        state<=PREP;
       end
     end
     POOL_READ:state<=POOL_CAPTURE;
     POOL_CAPTURE:begin
       for(k=0;k<16;k=k+1)
         if(k<cfg_cout && $signed(output_data[k])>pool_max[k]) pool_max[k]<=output_data[k];
       if(pool_phase==2'd3) state<=POOL_WRITE;
       else begin pool_phase<=pool_phase+2'd1;state<=POOL_READ;end
     end
     POOL_WRITE:begin
       if(pool_index==pool_pixels-1) begin state<=IDLE;done<=1;end
       else begin
        pool_index<=pool_index+16'd1;
        if(pool_x==(out_w>>1)-1)begin
          pool_x<=0;pool_y<=pool_y+16'd1;pool_row_base<=pool_row_base+(out_w<<1);
        end else pool_x<=pool_x+16'd1;
        pool_phase<=0;
        for(k=0;k<16;k=k+1)pool_max[k]<=32'sh80000000;
        state<=POOL_READ;
       end
     end
     default:state<=IDLE;
   endcase
  end
 end
endmodule
