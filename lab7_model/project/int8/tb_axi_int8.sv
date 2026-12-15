`timescale 1ns/1ps
module tb_axi_int8;
  reg clk=0, resetn=0;
  always #5 clk=~clk;
  reg [18:0] awaddr=0, araddr=0;
  reg awvalid=0, wvalid=0, arvalid=0, bready=0, rready=0;
  reg [31:0] wdata=0;
  reg [3:0] wstrb=4'hf;
  wire awready,wready,arready,bvalid,rvalid,busy,done,error;
  wire [1:0] bresp,rresp;
  wire [31:0] rdata;
  integer fd,checks=0,failures=0,i,cycles,got,expected,transactions=0;
  integer signedA[0:8],signedW[0:8];

  int8_conv_axi_lite dut(.aclk(clk),.aresetn(resetn),
   .s_axi_awaddr(awaddr),.s_axi_awvalid(awvalid),.s_axi_awready(awready),
   .s_axi_wdata(wdata),.s_axi_wstrb(wstrb),.s_axi_wvalid(wvalid),.s_axi_wready(wready),
   .s_axi_bresp(bresp),.s_axi_bvalid(bvalid),.s_axi_bready(bready),
   .s_axi_araddr(araddr),.s_axi_arvalid(arvalid),.s_axi_arready(arready),
   .s_axi_rdata(rdata),.s_axi_rresp(rresp),.s_axi_rvalid(rvalid),.s_axi_rready(rready),
   .conv_busy(busy),.conv_done(done),.conv_error(error),
   .s_axis_dma_in_tdata(32'd0),.s_axis_dma_in_tkeep(4'd0),
   .s_axis_dma_in_tlast(1'b0),.s_axis_dma_in_tvalid(1'b0),
   .s_axis_dma_in_tready(),.m_axis_dma_out_tdata(),.m_axis_dma_out_tkeep(),
   .m_axis_dma_out_tlast(),.m_axis_dma_out_tvalid(),.m_axis_dma_out_tready(1'b1));

  task automatic die(input string what);
    begin
      failures=failures+1;
      $fdisplay(fd,"TIMEOUT %s time=%0t AWVALID=%b AWREADY=%b WVALID=%b WREADY=%b BVALID=%b BREADY=%b ARVALID=%b ARREADY=%b RVALID=%b RREADY=%b",what,$time,awvalid,awready,wvalid,wready,bvalid,bready,arvalid,arready,rvalid,rready);
      $fdisplay(fd,"SUMMARY checks=%0d failures=%0d",checks,failures);
      $fdisplay(fd,"AXI_INT8_FAIL");
      $fclose(fd);
      $fatal(1,"AXI transaction timeout: %s",what);
    end
  endtask

   
   
  task automatic wr(input integer address,input integer value,input integer skew);
    integer t;
    bit got_aw,got_w;
    begin
      transactions=transactions+1;
      $fdisplay(fd,"WRITE_BEGIN n=%0d addr=%05h data=%08h skew=%0d",transactions,address,value,skew);
      got_aw=0; got_w=0;
      @(negedge clk);
      awaddr=address;wdata=value;awvalid=1;wvalid=(skew==0);bready=0;
      t=0;
      while(!got_aw || !got_w) begin
         
        @(negedge clk);
        t=t+1;
        if(t>40) die($sformatf("write handshake addr=%05h",address));
         
         
         
        if(dut.aw_pending) got_aw=1;
        if(dut.w_pending) got_w=1;
        if(got_aw) awvalid=0;
        if(skew!=0 && got_aw) wvalid=1;
        if(got_w) wvalid=0;
      end
      t=0;
      while(bvalid!==1'b1) begin
        @(negedge clk);t=t+1;
        if(t>40) die($sformatf("write response addr=%05h",address));
      end
      if(bresp!==2'b00) begin
        failures=failures+1;
        $fdisplay(fd,"FAIL write_addr=%05h resp=%h",address,bresp);
      end
      $fdisplay(fd,"WRITE_OK addr=%05h resp=%h",address,bresp);
      bready=1;
      @(negedge clk);
      bready=0;
    end
  endtask

  task automatic rd(input integer address,output integer value);
    integer t;
    begin
      transactions=transactions+1;
      $fdisplay(fd,"READ_BEGIN n=%0d addr=%05h",transactions,address);
      @(negedge clk);
      araddr=address;arvalid=1;rready=0;
      t=0;
      while(rvalid!==1'b1) begin
        @(negedge clk);t=t+1;
        if(t>40) die($sformatf("read response addr=%05h",address));
        // RVALID implies AR was accepted. With RREADY=0 it remains stable.
      end
      arvalid=0;
      value=$signed(rdata);
      if(rresp!==2'b00)begin
        failures=failures+1;
        $fdisplay(fd,"FAIL read_addr=%05h resp=%h",address,rresp);
      end
      $fdisplay(fd,"READ_OK addr=%05h data=%08h",address,rdata);
      rready=1;
      @(negedge clk);
      rready=0;
    end
  endtask

  initial begin : overall_watchdog
    #100000;
    die("global watchdog (100us)");
  end

  initial begin
    fd=$fopen("axi_int8_results.txt","w");
    if(fd==0) $fatal(1,"Cannot open axi_int8_results.txt");
    $fdisplay(fd,"AXI_INT8_START fixed_bready_rready_and_watchdogs");
    repeat(4) @(negedge clk);resetn=1;
    wr('h8,3,1);wr('hc,3,0);wr('h10,1,1);wr('h14,1,0);wr('h18,3,1);wr('h1c,3,0);
    expected=-37;
    for(i=0;i<9;i=i+1) begin
      signedA[i]=(i%2)?-i-1:i+1;
      signedW[i]=(i%3)?-2:3;
      expected=expected+signedA[i]*signedW[i];
      wr('h10000+4*i,signedA[i],i%2);
      wr('h20000+4*(i*16),signedW[i],(i+1)%2);
    end
    wr('h30000,-37,1);
    rd('h30000,got);checks=checks+1;
    if(got!==-37)begin failures=failures+1;$fdisplay(fd,"FAIL bias_read expected=-37 actual=%0d",got);end
    wr(0,1,0);
    cycles=0;
    while(!done && !error && cycles<100)begin @(negedge clk);cycles=cycles+1;end
    if(!done || error)begin failures=failures+1;$fdisplay(fd,"FAIL execution done=%b error=%b",done,error);end
    rd('h40000,got);checks=checks+1;
    if(got!==expected)begin failures=failures+1;$fdisplay(fd,"FAIL conv expected=%0d actual=%0d",expected,got);end
    else $fdisplay(fd,"PASS conv expected=%0d actual=%0d cycles=%0d",expected,got,cycles);
    $fdisplay(fd,"SUMMARY checks=%0d failures=%0d",checks,failures);
    if(failures==0)$fdisplay(fd,"AXI_INT8_PASS");else $fdisplay(fd,"AXI_INT8_FAIL");
    $fclose(fd);$finish;
  end
endmodule
