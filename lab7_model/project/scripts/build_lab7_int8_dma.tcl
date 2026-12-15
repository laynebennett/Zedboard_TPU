set root [file normalize [file join [file dirname [info script]] ..]]
set bdfile [get_files -quiet *conv_accelerator_bd.bd]
if {[current_project -quiet] eq "" || [llength $bdfile] != 1} {
 error "Open project/vivado/lab6_template/lab6_template.xpr before sourcing this script"
}
foreach leaf {int8_conv_mmio.v int8_dma_stream_bridge.v int8_conv_axi_lite.v int8_conv_vivado.v} {
 set src [file join $root int8 $leaf]
 if {![file isfile $src]} {error "Missing Verilog source $src"}
 add_files -fileset sources_1 -norecurse $src
 set_property file_type Verilog [get_files $src]
}
update_compile_order -fileset sources_1
open_bd_design [lindex $bdfile 0]
current_bd_instance /
if {[llength [get_bd_cells -quiet int8_conv_0]] || [llength [get_bd_cells -quiet axi_dma_0]]} {
 error "Block design already modified: extract the archive into a fresh directory"
}
foreach name {processing_system7_0 rst_ps7_0_200M axi_protocol_convert_0 axi_protocol_convert_3 axi_crossbar_0 axi_crossbar_1} {
 if {![llength [get_bd_cells -quiet $name]]} {error "Missing template BD cell $name"}
}
foreach name {conv_accelerator_wra_0 bram axi_cdma_0} {
 set c [get_bd_cells -quiet $name]
 if {[llength $c]} {delete_bd_objs $c}
}
set ps [get_bd_cells processing_system7_0]
set_property CONFIG.PCW_USE_S_AXI_HP0 {1} $ps
set cross [get_bd_cells axi_crossbar_0]
set_property CONFIG.NUM_MI {2} $cross
set hpcross [get_bd_cells axi_crossbar_1]
delete_bd_objs $hpcross
set hp [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_hp0_smartconnect_0]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $hp
connect_bd_intf_net [get_bd_intf_pins axi_hp0_smartconnect_0/M00_AXI] [get_bd_intf_pins axi_protocol_convert_3/S_AXI]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins axi_hp0_smartconnect_0/aclk]
connect_bd_net [get_bd_pins rst_ps7_0_200M/peripheral_aresetn] [get_bd_pins axi_hp0_smartconnect_0/aresetn]
set accel [create_bd_cell -type module -reference int8_conv_vivado int8_conv_0]
set accelbus [get_bd_intf_pins -quiet int8_conv_0/S_AXI]
if {[llength $accelbus] != 1} {error "INT8 AXI-Lite interface could not be inferred"}
connect_bd_intf_net [get_bd_intf_pins axi_crossbar_0/M00_AXI] $accelbus
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins int8_conv_0/aclk]
connect_bd_net [get_bd_pins rst_ps7_0_200M/peripheral_aresetn] [get_bd_pins int8_conv_0/aresetn]
set accel_seg [get_bd_addr_segs -quiet int8_conv_0/S_AXI/reg0]
if {[llength $accel_seg] != 1} {error "INT8 AXI-Lite address segment missing"}
assign_bd_address -target_address_space [get_bd_addr_spaces processing_system7_0/Data] -offset 0x44A00000 -range 512K $accel_seg
set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
 CONFIG.c_include_sg {0} \
 CONFIG.c_sg_length_width {23} \
 CONFIG.c_include_mm2s {1} \
 CONFIG.c_include_s2mm {1} \
 CONFIG.c_m_axi_mm2s_data_width {32} \
 CONFIG.c_m_axi_s2mm_data_width {32} \
 CONFIG.c_m_axis_mm2s_tdata_width {32} \
 CONFIG.c_s_axis_s2mm_tdata_width {32}] $dma
foreach {from to} {
 axi_crossbar_0/M01_AXI axi_dma_0/S_AXI_LITE
 axi_dma_0/M_AXI_MM2S axi_hp0_smartconnect_0/S00_AXI
 axi_dma_0/M_AXI_S2MM axi_hp0_smartconnect_0/S01_AXI
 axi_dma_0/M_AXIS_MM2S int8_conv_0/S_AXIS_DMA_IN
 int8_conv_0/M_AXIS_DMA_OUT axi_dma_0/S_AXIS_S2MM
} {
 if {[llength [get_bd_intf_pins -quiet $from]] != 1 || [llength [get_bd_intf_pins -quiet $to]] != 1} {
  error "DMA interface missing: $from -> $to"
 }
 connect_bd_intf_net [get_bd_intf_pins $from] [get_bd_intf_pins $to]
}
foreach pin {s_axi_lite_aclk m_axi_mm2s_aclk m_axi_s2mm_aclk m_axi_sg_aclk} {
 if {[llength [get_bd_pins -quiet axi_dma_0/$pin]]} {
  connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins axi_dma_0/$pin]
 }
}
if {[llength [get_bd_pins -quiet axi_dma_0/axi_resetn]]} {
 connect_bd_net [get_bd_pins rst_ps7_0_200M/peripheral_aresetn] [get_bd_pins axi_dma_0/axi_resetn]
}
set dma_reg [get_bd_addr_segs -quiet axi_dma_0/S_AXI_LITE/Reg]
if {[llength $dma_reg] != 1} {error "AXI DMA control segment missing"}
assign_bd_address -offset 0x44C00000 -range 64K -target_address_space [get_bd_addr_spaces processing_system7_0/Data] $dma_reg
set ddr_seg [get_bd_addr_segs -quiet processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM]
if {[llength $ddr_seg] != 1} {error "Zynq HP0 DDR segment missing"}
foreach space {axi_dma_0/Data_MM2S axi_dma_0/Data_S2MM} {
 if {[llength [get_bd_addr_spaces -quiet $space]] != 1} {error "DMA address space missing: $space"}
 assign_bd_address -offset 0x00000000 -range 0x20000000 -target_address_space [get_bd_addr_spaces $space] $ddr_seg -force
}
validate_bd_design
save_bd_design
puts "LAB7_INT8_DMA_BLOCK_DESIGN_OK"
