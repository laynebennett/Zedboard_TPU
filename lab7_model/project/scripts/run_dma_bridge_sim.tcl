# Vivado 2020.1: vivado -mode batch -source project/scripts/run_dma_bridge_sim.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
set testdir [file join $root tests]
set workdir [file join $root dma_xsim]
file mkdir $workdir
cd $workdir
exec xvlog -sv [file join $root int8 int8_dma_stream_bridge.v] [file join $testdir tb_dma_bridge.sv]
exec xelab tb_dma_bridge -s tb_dma_bridge_snapshot
set output [exec xsim tb_dma_bridge_snapshot -runall]
puts $output
if {[string first "DMA_BRIDGE_PASS" $output]<0} {error "DMA bridge simulation failed: $output"}
puts "DMA_BRIDGE_XSIM_PASS"
