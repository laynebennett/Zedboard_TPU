`timescale 1ns/1ps
 
 
module tb_dma_bridge;
 reg clk=0,rst=1,conv_busy=0;
 always #5 clk=~clk;
 reg reg_wr=0,host_core_valid=0;
 reg [7:0] reg_addr=0,reg_rdaddr=0;
 reg [31:0] reg_wdata=0;
 wire [31:0] reg_rdata;
 wire core_valid,core_we;
 wire [18:0] core_addr;
 wire [31:0] core_wdata;
 reg [31:0] core_rdata=0;
 reg [31:0] sdata=0;
 reg [3:0] skeep=4'hf;
 reg slast=0,svalid=0;
 wire sready;
 wire [31:0] mdata;
 wire [3:0] mkeep;
 wire mlast,mvalid;
 reg mready=0;
 reg [31:0] ram_input[0:15],ram_weight[0:31],ram_bias[0:15],ram_output[0:31];
 integer i,got,watchdog=0;
 int8_dma_stream_bridge dut(
  .clk(clk),.rst(rst),.conv_busy(conv_busy),.reg_wr(reg_wr),.reg_addr(reg_addr),
  .reg_wdata(reg_wdata),.reg_rdaddr(reg_rdaddr),.reg_rdata(reg_rdata),
  .host_core_valid(host_core_valid),.bridge_core_valid(core_valid),
  .bridge_core_we(core_we),.bridge_core_addr(core_addr),.bridge_core_wdata(core_wdata),
  .core_rdata(core_rdata),.s_axis_tdata(sdata),.s_axis_tkeep(skeep),
  .s_axis_tlast(slast),.s_axis_tvalid(svalid),.s_axis_tready(sready),
  .m_axis_tdata(mdata),.m_axis_tkeep(mkeep),.m_axis_tlast(mlast),
  .m_axis_tvalid(mvalid),.m_axis_tready(mready));
 // Models a synchronous one-cycle MMIO RAM read; old MMIO core registers
 // the read region, bank and memory data at the read-request rising edge.
 always @(posedge clk) if(!rst && core_valid) begin
  if(core_we)begin
   case(core_addr[18:16])
     1:ram_input[core_addr[5:2]]<=core_wdata;
     2:ram_weight[core_addr[6:2]]<=core_wdata;
     3:ram_bias[core_addr[5:2]]<=core_wdata;
     default:$fatal(1,"bad write region %05h",core_addr);
   endcase
  end else begin
   if(core_addr[18:16]!=4)$fatal(1,"bad read region %05h",core_addr);
   core_rdata<=ram_output[core_addr[6:2]];
  end
 end
 task automatic cfg(input [7:0] addr,input [31:0] data);
  @(negedge clk);reg_addr=addr;reg_wdata=data;reg_wr=1;
  @(negedge clk);reg_wr=0;
 endtask
 task automatic send_word(input [31:0] data,input bit last);
  @(negedge clk);sdata=data;slast=last;svalid=1;
  do @(posedge clk); while(!sready);
  @(negedge clk);svalid=0;slast=0;
 endtask
 initial begin
  #200000;
  $fatal(1,"DMA bridge test timed out");
 end
 initial begin
  for(i=0;i<32;i=i+1)ram_output[i]=i*11-6;
  repeat(4)@(negedge clk);rst=0;
  cfg('h20,1); cfg('h24,4);
  send_word(32'hfffffffe,0);send_word(3,0);send_word(4,0);send_word(32'hffffffff,1);
  if(ram_input[0]!==32'hfffffffe || ram_input[1]!==3 ||
     ram_input[2]!==4 || ram_input[3]!==32'hffffffff) $fatal(1,"input stream corruption");
  cfg('h20,2);cfg('h24,16);
  for(i=0;i<16;i=i+1)send_word(i==0 ? 32'hfffffffd : 0,i==15);
  if(ram_weight[0]!==32'hfffffffd || ram_weight[15]!==0)$fatal(1,"weight stream corruption");
  cfg('h20,3);cfg('h24,1);send_word(2,1);
  if(ram_bias[0]!==2)$fatal(1,"bias corruption");
  cfg('h28,2);cfg('h2c,4); // 2 pixels * 2 output channels
  // output[0,0], [0,1], [1,0], [1,1] -> RAM addresses 0,1,16,17
  for(got=0;got<4;got=got+1)begin
   repeat(2)@(negedge clk); mready=0;
   do @(negedge clk);while(!mvalid);
   if(got==0 && mdata!==ram_output[0])$fatal(1,"output 0 mismatch");
   if(got==1 && mdata!==ram_output[1])$fatal(1,"output 1 mismatch");
   if(got==2 && mdata!==ram_output[16])$fatal(1,"output 2 mismatch");
   if(got==3 && mdata!==ram_output[17])$fatal(1,"output 3 mismatch");
   if(mkeep!==4'hf || mlast!==(got==3))$fatal(1,"bad output sidebands");
   mready=1;
   @(negedge clk);mready=0;
  end
  reg_rdaddr='h30;#1;
  if(reg_rdata!==0)$fatal(1,"unexpected DMA bridge status=%08h",reg_rdata);
  $display("DMA_BRIDGE_PASS");$finish;
 end
endmodule
