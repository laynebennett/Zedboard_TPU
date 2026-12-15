set root [file normalize [file join [file dirname [info script]] ..]]
set bd [get_files -quiet *conv_accelerator_bd.bd]
if {[llength $bd] != 1} {error "Block design missing"}
open_bd_design [lindex $bd 0]
foreach name {int8_conv_0 axi_dma_0} {
 if {![llength [get_bd_cells -quiet /$name]]} {error "Block design missing $name"}
}
validate_bd_design
generate_target all $bd
set wrappers [make_wrapper -files $bd -top]
foreach f $wrappers {
 if {![llength [get_files -quiet $f]]} {add_files -fileset sources_1 -norecurse $f}
}
set_property top conv_accelerator_bd_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
set out [file join $root build_reports]
file mkdir $out
reset_run synth_1
launch_runs synth_1 -jobs 4
wait_on_run synth_1
set status [get_property STATUS [get_runs synth_1]]
puts "SYNTH_STATUS $status"
if {![string match {*Complete*} $status]} {error "Synthesis failed: see synth_1/runme.log"}
open_run synth_1
report_utilization -hierarchical -file [file join $out synth_hier_utilization.rpt]
report_utilization -file [file join $out synth_utilization.rpt]
close_design
if {[info exists ::env(LAB7_SYNTH_ONLY)] && $::env(LAB7_SYNTH_ONLY) eq "1"} {return}
reset_run impl_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
set status [get_property STATUS [get_runs impl_1]]
puts "IMPLEMENTATION_STATUS $status"
if {![string match {*Complete*} $status]} {error "Implementation failed: see impl_1/runme.log"}
open_run impl_1
report_utilization -hierarchical -file [file join $out implementation_hier_utilization.rpt]
report_timing_summary -file [file join $out implementation_timing.rpt]
report_drc -file [file join $out implementation_drc.rpt]
puts "LAB7_INT8_DMA_IMPLEMENTATION_COMPLETE"
