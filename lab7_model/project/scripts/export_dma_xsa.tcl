set root [file normalize [file join [file dirname [info script]] ..]]
open_project [file join $root vivado lab6_template lab6_template.xpr]
open_run impl_1
set out [file join $root build_reports lab7_int8_dma.xsa]
file mkdir [file dirname $out]
write_hw_platform -fixed -include_bit -force -file $out
puts "LAB7_INT8_DMA_XSA $out"
