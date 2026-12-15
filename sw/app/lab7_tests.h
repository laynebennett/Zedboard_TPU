#pragma once

#include <cstdint>

//the lab 7 cnn on the tpu (model/lab7_cnn/hw/lab7_cnn_hw.h, made by model/scripts/export_lab7.py)
//runs lab 7's 3 images, checks every layer of each against the golden outputs and the top-1 class
//against lab 7's board result, and prints the average time per inference and per layer
//runs > 3: keeps going through the 3 images until runs inferences have run (at most LAB7_MAX_RUNS), checking
//each one's logits, for a steadier average
//returns the number of failures
#define LAB7_MAX_RUNS 3000u

int lab7_tests(uint32_t runs = 3);
