`timescale 1ns/1ps
 
 
module int8_conv_axi_lite #(
 parameter integer ADDR_WIDTH = 19,
 parameter integer MAX_INPUT = 4096,
 parameter integer MAX_TAPS = 144,
 parameter integer MAX_PIXELS = 1024
)(
 input wire aclk, input wire aresetn,
 input wire [ADDR_WIDTH-1:0] s_axi_awaddr, input wire s_axi_awvalid, output wire s_axi_awready,
 input wire [31:0] s_axi_wdata, input wire [3:0] s_axi_wstrb, input wire s_axi_wvalid, output wire s_axi_wready,
 output reg [1:0] s_axi_bresp, output reg s_axi_bvalid, input wire s_axi_bready,
 input wire [ADDR_WIDTH-1:0] s_axi_araddr, input wire s_axi_arvalid, output wire s_axi_arready,
 output reg [31:0] s_axi_rdata, output reg [1:0] s_axi_rresp, output reg s_axi_rvalid, input wire s_axi_rready,
 output wire conv_busy, output wire conv_done, output wire conv_error,
 input wire [31:0] s_axis_dma_in_tdata, input wire [3:0] s_axis_dma_in_tkeep,
 input wire s_axis_dma_in_tlast, input wire s_axis_dma_in_tvalid,
 output wire s_axis_dma_in_tready,
 output wire [31:0] m_axis_dma_out_tdata, output wire [3:0] m_axis_dma_out_tkeep,
 output wire m_axis_dma_out_tlast, output wire m_axis_dma_out_tvalid,
 input wire m_axis_dma_out_tready
);
 reg aw_pending, w_pending;
 reg read_pending;
 reg [ADDR_WIDTH-1:0] aw_hold;
 reg [31:0] w_hold;
 reg [3:0] strb_hold;
 assign s_axi_awready = !aw_pending && !s_axi_bvalid;
 assign s_axi_wready  = !w_pending && !s_axi_bvalid;
 assign s_axi_arready = !s_axi_rvalid && !read_pending;
 wire aw_fire = s_axi_awvalid && s_axi_awready;
 wire w_fire = s_axi_wvalid && s_axi_wready;
 wire ar_fire = s_axi_arvalid && s_axi_arready;
  
 wire commit = aw_pending && w_pending && !s_axi_bvalid;
 wire aligned_write = (aw_hold[1:0] == 2'b00);
 wire full_word = (strb_hold == 4'b1111);
 wire core_write = commit && aligned_write && full_word;
 wire core_read = ar_fire && s_axi_araddr[1:0] == 2'b00;
 function is_dma_reg;
  input [ADDR_WIDTH-1:0] addr;
  begin is_dma_reg=(addr[ADDR_WIDTH-1:8]==0 && addr[7:2]>=6'h08 && addr[7:2]<=6'h0f);end
 endfunction
 wire dma_core_host_write=core_write && !is_dma_reg(aw_hold);
 wire dma_core_host_read=core_read && !is_dma_reg(s_axi_araddr);
 wire host_core_valid=dma_core_host_write || dma_core_host_read;
 wire bridge_valid,bridge_we;
 wire [18:0] bridge_addr;
 wire [31:0] bridge_wdata,bridge_reg_rdata;
 wire [31:0] core_rdata;
 reg rd_dma_reg;
 reg [31:0] rd_dma_value;
 int8_dma_stream_bridge dma_bridge(
   .clk(aclk),.rst(!aresetn),.conv_busy(conv_busy),
   .reg_wr(core_write && is_dma_reg(aw_hold)),.reg_addr(aw_hold[7:0]),.reg_wdata(w_hold),
   .reg_rdaddr(s_axi_araddr[7:0]),.reg_rdata(bridge_reg_rdata),
   .host_core_valid(host_core_valid),
   .bridge_core_valid(bridge_valid),.bridge_core_we(bridge_we),
   .bridge_core_addr(bridge_addr),.bridge_core_wdata(bridge_wdata),
   .core_rdata(core_rdata),
   .s_axis_tdata(s_axis_dma_in_tdata),.s_axis_tkeep(s_axis_dma_in_tkeep),
   .s_axis_tlast(s_axis_dma_in_tlast),.s_axis_tvalid(s_axis_dma_in_tvalid),
   .s_axis_tready(s_axis_dma_in_tready),
   .m_axis_tdata(m_axis_dma_out_tdata),.m_axis_tkeep(m_axis_dma_out_tkeep),
   .m_axis_tlast(m_axis_dma_out_tlast),.m_axis_tvalid(m_axis_dma_out_tvalid),
   .m_axis_tready(m_axis_dma_out_tready));
 wire core_ready_unused;
 int8_conv_mmio #(.MAX_INPUT(MAX_INPUT),.MAX_TAPS(MAX_TAPS),.MAX_PIXELS(MAX_PIXELS)) core (
  .clk(aclk),.rst(!aresetn),.bus_valid(host_core_valid || bridge_valid),
  .bus_we(bridge_valid ? bridge_we : dma_core_host_write),
  .bus_addr(bridge_valid ? bridge_addr : (dma_core_host_write ? aw_hold : s_axi_araddr)),
  .bus_wdata(bridge_valid ? bridge_wdata : w_hold),
  .bus_rdata(core_rdata),.bus_ready(core_ready_unused),
  .busy(conv_busy),.done(conv_done),.error(conv_error));
 always @(posedge aclk) begin
  if(!aresetn) begin
   aw_pending<=0;w_pending<=0;read_pending<=0;aw_hold<=0;w_hold<=0;strb_hold<=0;
   s_axi_bresp<=0;s_axi_bvalid<=0;s_axi_rdata<=0;s_axi_rresp<=0;s_axi_rvalid<=0;
   rd_dma_reg<=0;rd_dma_value<=0;
  end else begin
   if(aw_fire) begin aw_hold<=s_axi_awaddr;aw_pending<=1;end
   if(w_fire) begin w_hold<=s_axi_wdata;strb_hold<=s_axi_wstrb;w_pending<=1;end
   if(commit) begin
    aw_pending<=0;w_pending<=0;s_axi_bvalid<=1;
    s_axi_bresp<=aligned_write && full_word ? 2'b00 : 2'b10;
   end
   if(s_axi_bvalid && s_axi_bready) s_axi_bvalid<=0;
   if(ar_fire) begin
    rd_dma_reg<=is_dma_reg(s_axi_araddr);
    rd_dma_value<=bridge_reg_rdata;
    read_pending<=1;
    s_axi_rresp<=s_axi_araddr[1:0] == 2'b00 ? 2'b00 : 2'b10;
   end
   if(read_pending) begin
    read_pending<=0;
    s_axi_rvalid<=1;
    s_axi_rdata<=rd_dma_reg ? rd_dma_value : core_rdata;
   end
   if(s_axi_rvalid && s_axi_rready) s_axi_rvalid<=0;
  end
 end
endmodule
