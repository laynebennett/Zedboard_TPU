if {![file isdirectory work]} {vlib work}
vmap work work
if {[catch {vlog -sv int8_conv_mmio.v int8_conv_axi_lite.v tb_axi_int8.sv} err]} {puts "COMPILE_FAILED: $err"; return}
if {[catch {vsim work.tb_axi_int8} err]} {puts "LOAD_FAILED: $err"; return}
run 100 us
puts "Inspect axi_int8_results.txt for AXI_INT8_PASS or diagnostic failures"
