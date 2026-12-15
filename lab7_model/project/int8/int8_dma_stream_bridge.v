`timescale 1ns/1ps
 
 
 
 
 
 
 
module int8_dma_stream_bridge (
 input wire clk, input wire rst, input wire conv_busy,
 input wire reg_wr, input wire [7:0] reg_addr, input wire [31:0] reg_wdata,
 input wire [7:0] reg_rdaddr, output reg [31:0] reg_rdata,
 input wire host_core_valid,
 output wire bridge_core_valid, output wire bridge_core_we,
 output wire [18:0] bridge_core_addr, output wire [31:0] bridge_core_wdata,
 input wire [31:0] core_rdata,
 input wire [31:0] s_axis_tdata, input wire [3:0] s_axis_tkeep,
 input wire s_axis_tlast, input wire s_axis_tvalid, output wire s_axis_tready,
 output reg [31:0] m_axis_tdata, output wire [3:0] m_axis_tkeep,
 output wire m_axis_tlast, output wire m_axis_tvalid, input wire m_axis_tready
);
 reg [1:0] input_target;
 reg [15:0] input_left, output_left;
 reg [15:0] input_index, output_pixel;
 reg [4:0] output_channel, output_channels;
 reg [31:0] input_completed, output_completed;
 reg error_sticky;
 reg [1:0] out_state;  
 wire cfg_target = reg_wr && reg_addr==8'h20;
 wire cfg_input  = reg_wr && reg_addr==8'h24;
 wire cfg_cout   = reg_wr && reg_addr==8'h28;
 wire cfg_output = reg_wr && reg_addr==8'h2c;
  
 assign s_axis_tready = !rst && !conv_busy && !host_core_valid &&
              !(cfg_target || cfg_input || cfg_cout || cfg_output) &&
              (input_left!=0) && (input_target>=1 && input_target<=3) &&
              (output_left==0) && (out_state==0);
 wire input_fire=s_axis_tvalid && s_axis_tready;
  
 wire output_req= !rst && !conv_busy && !host_core_valid && !input_fire &&
                   (input_left==0) && (output_left!=0) && (out_state==0) &&
                   !(cfg_target || cfg_input || cfg_cout || cfg_output);
 assign bridge_core_valid = input_fire || output_req;
 assign bridge_core_we = input_fire;
 wire [18:0] input_base=(input_target==2'd1) ? 19'h10000 :
                        (input_target==2'd2) ? 19'h20000 : 19'h30000;
 wire [18:0] output_word_index=({3'd0,output_pixel}<<4)+{14'd0,output_channel};
 assign bridge_core_addr=input_fire ? (input_base+({1'b0,input_index,2'b00})) :
                                      (19'h40000+(output_word_index<<2));
 assign bridge_core_wdata=s_axis_tdata;
 assign m_axis_tvalid=(out_state==2);
 assign m_axis_tkeep=4'hf;
 assign m_axis_tlast=(out_state==2 && output_left==16'd1);
 always @* begin
  case(reg_rdaddr)
   8'h20:reg_rdata={30'd0,input_target};
   8'h24:reg_rdata={16'd0,input_left};
   8'h28:reg_rdata={27'd0,output_channels};
   8'h2c:reg_rdata={16'd0,output_left};
   8'h30:reg_rdata={29'd0,error_sticky,(output_left!=0),(input_left!=0)};
   8'h34:reg_rdata=32'h444d4131;
   8'h38:reg_rdata=input_completed;
   8'h3c:reg_rdata=output_completed;
   default:reg_rdata=32'd0;
  endcase
 end
 always @(posedge clk) begin
  if(rst) begin
   input_target<=0;input_left<=0;output_left<=0;input_index<=0;
   output_pixel<=0;output_channel<=0;output_channels<=0;out_state<=0;
   m_axis_tdata<=0;error_sticky<=0;input_completed<=0;output_completed<=0;
  end else begin
   if(cfg_target) begin
    input_target<=reg_wdata[1:0];
    if(input_left!=0 || output_left!=0) error_sticky<=1;
   end
   if(cfg_cout) begin
    if(reg_wdata==0 || reg_wdata>16) error_sticky<=1;
    else output_channels<=reg_wdata[4:0];
   end
   if(cfg_input) begin
    if(conv_busy || output_left!=0 || input_left!=0 || reg_wdata>16'hffff ||
       input_target==0 || (input_target==3 && reg_wdata>16) ||
       (input_target==2 && reg_wdata>2304) ||
       (input_target==1 && reg_wdata>4096)) error_sticky<=1;
    else begin input_left<=reg_wdata[15:0];input_index<=0;input_completed<=0;error_sticky<=0;end
   end else if(input_fire) begin
    input_left<=input_left-16'd1;
    input_index<=input_index+16'd1;
    input_completed<=input_completed+32'd1;
    if(s_axis_tkeep!=4'hf || s_axis_tlast!=(input_left==16'd1)) error_sticky<=1;
   end
   if(cfg_output) begin
    if(conv_busy || input_left!=0 || output_left!=0 || out_state!=0 ||
       output_channels==0 || reg_wdata>16'hffff || reg_wdata>16384) error_sticky<=1;
    else begin
      output_left<=reg_wdata[15:0];output_pixel<=0;output_channel<=0;
      output_completed<=0;out_state<=0;error_sticky<=0;
    end
   end else if(out_state==0) begin
    if(output_req)out_state<=1;
   end else if(out_state==1) begin
     
    m_axis_tdata<=core_rdata;
    out_state<=2;
   end else if(out_state==2 && m_axis_tready) begin
    out_state<=0;
    output_left<=output_left-16'd1;
    output_completed<=output_completed+32'd1;
    if(output_channel+5'd1==output_channels)begin
     output_channel<=0;output_pixel<=output_pixel+16'd1;
    end else output_channel<=output_channel+5'd1;
   end
  end
 end
endmodule
