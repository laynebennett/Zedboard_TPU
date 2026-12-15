# Functional simulation of the one-MAC-per-cycle input/weight prefetch.
set root [file normalize [file join [file dirname [info script]] ..]]
set workdir [file join $root mac2_xsim]
file mkdir $workdir
cd $workdir
exec xvlog -sv [file join $root int8 int8_conv_mmio.v] [file join $root tests tb_int8_mac2.sv]
exec xelab tb_int8_mac2 -s tb_int8_mac2_snapshot
set output [exec xsim tb_int8_mac2_snapshot -runall]
puts $output
if {[string first "INT8_MAC2_PASS" $output]<0} {error "MAC2 simulation failed: $output"}
puts "MAC2_XSIM_PASS"
