`timescale 1ns/1ps
 
 
module tb_int8_mac2;
 reg clk=0,rst=1,bus_valid=0,bus_we=0;
 reg [18:0] bus_addr=0;
 reg [31:0] bus_wdata=0;
 wire [31:0] bus_rdata;
 wire bus_ready,busy,done,error;
 int8_conv_mmio u(.clk(clk),.rst(rst),.bus_valid(bus_valid),.bus_we(bus_we),
   .bus_addr(bus_addr),.bus_wdata(bus_wdata),.bus_rdata(bus_rdata),
   .bus_ready(bus_ready),.busy(busy),.done(done),.error(error));
 always #10 clk=~clk;
 task automatic write_reg(input [18:0] a, input [31:0] v);
 begin
  @(negedge clk);bus_addr=a;bus_wdata=v;bus_we=1;bus_valid=1;
  @(negedge clk);bus_valid=0;bus_we=0;
 end
 endtask
 task automatic read_reg(input [18:0] a,output [31:0] v);
 begin
  @(negedge clk);bus_addr=a;bus_we=0;bus_valid=1;
  @(negedge clk);bus_valid=0;
  #1;v=bus_rdata;
 end
 endtask
 integer i,p,c,cycles;
 reg [31:0] val;
 reg signed [31:0] expected;
 initial begin
  repeat(6)@(posedge clk);rst=0;
  write_reg(19'h00008,3); // 3x3 input, 2x2 kernel, 1 cin, 2 cout
  write_reg(19'h0000c,3);
  write_reg(19'h00010,1);
  write_reg(19'h00014,2);
  write_reg(19'h00018,2);
  write_reg(19'h0001c,2);
   
  for(i=0;i<9;i=i+1)write_reg(19'h10000+i*4,i+1);
  // ch0 = tl+br. ch1 = -tl+tr+bl-br = 0 for this test.
  for(i=0;i<4;i=i+1) begin
   case(i)
    0:begin write_reg(19'h20000+i*64+0,1);write_reg(19'h20000+i*64+4,-1);end
    1:begin write_reg(19'h20000+i*64+0,0);write_reg(19'h20000+i*64+4,1);end
    2:begin write_reg(19'h20000+i*64+0,0);write_reg(19'h20000+i*64+4,1);end
    3:begin write_reg(19'h20000+i*64+0,1);write_reg(19'h20000+i*64+4,-1);end
   endcase
  end
  write_reg(19'h30000+0,0);
  write_reg(19'h30000+4,0);
  write_reg(19'h00000,1);
  cycles=0;
  while(!done && cycles<200)begin @(posedge clk);cycles=cycles+1;end
  if(!done||error)$fatal(1,"bad status done=%d error=%d",done,error);
  if(cycles>45)$fatal(1,"MAC prefetch not active cycles=%d",cycles);
  for(p=0;p<4;p=p+1)begin
    read_reg(19'h40000+p*64+0,val);
    case(p)
     0:expected=6;
     1:expected=8;
     2:expected=12;
     default:expected=14;
    endcase
    if($signed(val)!==expected)$fatal(1,"output[%d].ch0 got=%0d exp=%0d",p,$signed(val),expected);
    read_reg(19'h40000+p*64+4,val);
    if($signed(val)!==0)$fatal(1,"output[%d].ch1 got=%0d exp=0",p,$signed(val));
  end
  read_reg(19'h00040,val);
  if(val!==32'h4d414332)$fatal(1,"MAC version mismatch %08x",val);
  $display("INT8_MAC2_PASS cycles=%0d",cycles);
  $finish;
 end
endmodule
