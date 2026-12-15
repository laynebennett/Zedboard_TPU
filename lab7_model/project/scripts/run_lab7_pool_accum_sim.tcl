set root [file normalize [file join [file dirname [info script]] ..]]
set simdir [file join $root sim_pool_accum]
file mkdir $simdir
cd $simdir
exec xvlog -sv [file join $root int8 int8_conv_mmio.v] [file join $root tests tb_lab7_pool_accum.sv]
exec xelab tb_lab7_pool_accum -s pool_accum_snap
set trace [exec xsim pool_accum_snap -runall]
puts $trace
if {[string first "LAB7_POOL_ACCUM_PASS" $trace] < 0} {error "Pool/accumulate test did not pass"}
puts "LAB7_POOL_ACCUM_XSIM_PASS"
