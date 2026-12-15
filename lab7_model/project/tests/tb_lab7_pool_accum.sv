`timescale 1ns/1ps
module tb_lab7_pool_accum;
 reg clk=0,rst=1,bus_valid=0,bus_we=0;
 reg [18:0] bus_addr=0;
 reg [31:0] bus_wdata=0;
 wire [31:0] bus_rdata;
 wire ready,busy,done,error;
 int8_conv_mmio core(.clk(clk),.rst(rst),.bus_valid(bus_valid),.bus_we(bus_we),
 .bus_addr(bus_addr),.bus_wdata(bus_wdata),.bus_rdata(bus_rdata),
 .bus_ready(ready),.busy(busy),.done(done),.error(error));
 always #10 clk=~clk;
 task automatic wr(input [18:0] a,input [31:0] d);
 begin @(negedge clk);bus_addr=a;bus_wdata=d;bus_valid=1;bus_we=1;
 @(negedge clk);bus_valid=0;bus_we=0;end endtask
 task automatic rd(input [18:0] a,output [31:0] d);
 begin @(negedge clk);bus_addr=a;bus_valid=1;bus_we=0;
 @(negedge clk);bus_valid=0;#1;d=bus_rdata;end endtask
 task automatic wait_done;
 integer t;
 begin t=0;
  // Allow the control write to clear DONE before polling.
  repeat(2)@(negedge clk);
  while(!done && t<5000)begin @(negedge clk);t=t+1;end
  if(t==5000 || error || !done)$fatal(1,"timeout/error t=%0d done=%0d error=%0d",t,done,error);
 end endtask
 integer i;
 reg [31:0] readback;
 reg signed [31:0] ch0,ch1;
 initial begin
  repeat(5)@(negedge clk);rst=0;
  wr(19'h0008,4);wr(19'h000c,4);wr(19'h0010,1);
  wr(19'h0014,2);wr(19'h0018,1);wr(19'h001c,1);
  for(i=0;i<16;i=i+1)wr(19'h10000+i*4,i+1);
  wr(19'h20000,1);wr(19'h20004,32'hffffffff);
  wr(19'h30000,3);wr(19'h30004,40);
  wr(19'h0000,1);wait_done();
  rd(19'h40000,readback);if($signed(readback)!==4)$fatal(1,"first conv error");
  wr(19'h20000,2);wr(19'h20004,3);
  wr(19'h30000,0);wr(19'h30004,0);
  wr(19'h0000,9);wait_done();
  for(i=0;i<16;i=i+1)begin
   rd(19'h40000+i*64,readback);
   if($signed(readback)!==3*(i+1)+3)$fatal(1,"accum bank0 pixel %d got %d",i,$signed(readback));
   rd(19'h40004+i*64,readback);
   if($signed(readback)!==40+2*(i+1))$fatal(1,"accum bank1 pixel %d got %d",i,$signed(readback));
  end
  wr(19'h0000,6);wait_done();
  for(i=0;i<4;i=i+1)begin
   case(i)
    0:begin ch0=21;ch1=52;end
    1:begin ch0=27;ch1=56;end
    2:begin ch0=45;ch1=68;end
    3:begin ch0=51;ch1=72;end
   endcase
   rd(19'h40000+i*64,readback);
   if($signed(readback)!==ch0)$fatal(1,"pool ch0 pixel %d: %0d expected %0d",i,$signed(readback),ch0);
   rd(19'h40004+i*64,readback);
   if($signed(readback)!==ch1)$fatal(1,"pool ch1 pixel %d: %0d expected %0d",i,$signed(readback),ch1);
  end
  rd(19'h0044,readback);
  if(readback!==32'h504f4f4c)$fatal(1,"pool version got=%h",readback);
  $display("LAB7_POOL_ACCUM_PASS");
  $finish;
 end
endmodule
