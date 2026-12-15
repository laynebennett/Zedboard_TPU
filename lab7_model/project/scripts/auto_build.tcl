set root [file normalize [file join [file dirname [info script]] ..]]
open_project [file join $root vivado lab6_template lab6_template.xpr]
source [file join $root scripts build_lab7_int8_dma.tcl]
source [file join $root scripts synthesize_implement_int8_dma.tcl]
