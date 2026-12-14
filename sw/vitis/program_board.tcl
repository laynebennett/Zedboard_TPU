# Programs the ZedBoard with the bitstream, optionally downloads data into DDR, starts the application
# and prints its output (JTAG UART) until stopped. Run with xsct, usually through run_on_fpga.sh:
#   xsct sw/vitis/program_board.tcl [-load_tcl model/mobilenet_v1/hw/mobilenet_v1_hw_load.tcl]
# The board needs power, the PROG micro-USB cable (J17) and the boot jumpers set to JTAG.

source [file join [file dirname [file normalize [info script]]] args.tcl]

set app_dir [file join $params(workspace_dir) $params(project_name)]
set elf [file join $app_dir Debug $params(project_name).elf]
if {![file exists $elf]} {
  puts "Program not built: $elf (run ./run_on_fpga.sh, which creates and builds the workspace)"
  exit 1
}

puts "Connecting to the hardware server"
if {[catch {connect -url tcp:localhost:3121}]} {
  puts "No hardware server running, starting a local one"
  connect
}
if {[catch {targets -set -filter {name =~ "APU*"}}]} {
  puts "No ZedBoard found over JTAG: check power, the PROG micro-USB cable (J17) and the boot jumpers (JTAG)"
  exit 1
}

puts "Programming the FPGA"
rst -system
after 1000
targets -set -filter {name =~ "xc7z020"}
fpga [lindex [glob [file join $app_dir _ide bitstream *.bit]] 0]

puts "Initializing the processing system"
targets -set -filter {name =~ "APU*"}
loadhw -hw [file join $params(workspace_dir) hw $params(platform_name).xsa] -regs
configparams force-mem-access 1
source [file join $app_dir _ide psinit ps7_init.tcl]
ps7_init
ps7_post_config

if {[string length $params(load_tcl)] != 0} {
  targets -set -filter {name =~ "*A9*#0"}
  source [file normalize $params(load_tcl)]
}

if {[string is true $params(prepare_debug)]} {
  puts "Ready to attach GDB and download the program"
} else {
  targets -set -filter {name =~ "*A9*#0"}
  dow $elf
  configparams force-mem-access 0
  puts "Program downloaded"

  puts "Reading from the JTAG UART, press Ctrl-C to stop"
  readjtaguart -start -handle stdout
  con
  close stderr
  vwait forever
}
