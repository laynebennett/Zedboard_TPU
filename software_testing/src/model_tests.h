#pragma once

//runs mobilenet v1 by walking the tpu plan from model/scripts/export_hw.py
//(../sw/tests/mobilenet_v1_hw_plan.h) and checks every layer against tflite's golden output
//zedboard: cdma copies and tpu jobs, data downloaded into ddr by flash_vitis -load_tcl
//lab computer: memcpy and the bit-exact software model of a job (tpu_ref.cpp), data read from files
//returns the number of failures; a missing data set is reported and counts as none
int model_tests();
