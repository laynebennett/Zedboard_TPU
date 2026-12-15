#pragma once

//runs mobilenet v1 by walking the tpu plan from model/scripts/export_hw.py
//(model/mobilenet_v1/hw/mobilenet_v1_hw.h) and checks every layer against tflite's golden output
//zedboard: cdma copies and tpu jobs, with the model data embedded in the program (model_data.cpp)
//lab computer: memcpy and the bit-exact software model of a job (tpu_ref.cpp), data read from
//model/mobilenet_v1/hw/mobilenet_v1_hw_data.bin
#include <cstdint>

#define MODEL_MAX_RUNS 1000u

//runs > 1: after the checked first inference, a benchmark of runs different images (at most MODEL_MAX_RUNS)
//from the image set (image_set.h): each one's logits must match tflite's exactly; then the average time per
//inference and per layer, and the top-1 / top-5 accuracy against the true classes, are printed
//returns the number of failures (missing or mismatched model data counts as one)
int model_tests(uint32_t runs = 1);
