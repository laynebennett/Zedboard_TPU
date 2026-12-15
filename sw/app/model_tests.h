#pragma once

//runs mobilenet v1 by walking the tpu plan from model/scripts/export_hw.py
//(model/mobilenet_v1/hw/mobilenet_v1_hw.h) and checks every layer against tflite's golden output
//zedboard: cdma copies and tpu jobs, with the model data embedded in the program (model_data.cpp)
//lab computer: memcpy and the bit-exact software model of a job (tpu_ref.cpp), data read from
//model/mobilenet_v1/hw/mobilenet_v1_hw_data.bin
//returns the number of failures (missing or mismatched model data counts as one)
int model_tests();
