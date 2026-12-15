//embeds the mobilenet v1 board data (model/mobilenet_v1/hw/mobilenet_v1_hw_data.bin: tpu blob, input image,
//golden outputs) in the zedboard program as model_data, so a plain run (run_on_fpga.sh or the vitis gui) has
//it in ddr. create_workspace.tcl puts model/mobilenet_v1/hw on the assembler's search path (-Wa,-I...)
//the pc build reads the file instead (model_tests.cpp)
#ifdef ZEDBOARD
__asm__(
    ".section .rodata.model_data,\"a\"\n"
    ".balign 64\n"
    ".global model_data\n"
    "model_data:\n"
    ".incbin \"mobilenet_v1_hw_data.bin\"\n"
    ".previous\n");
#endif
