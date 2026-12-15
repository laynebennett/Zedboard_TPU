#pragma once

#include <cstdint>

//the benchmark's image set, TPU_SET.BIN, written by model/scripts/make_image_set.py: real photos, each with
//tflite's expected classifier output (layer 29 logits) and its true class
//zedboard: read from the root of the sd card (xilffs / fatfs)
//lab computer: read from model/datasets/imagenette_set/TPU_SET.BIN
struct image_record {
    const uint8_t* input;//224x224x3 uint8, the model input
    const int8_t* logits;//1001 int8, tflite's layer 29 output for it
    int32_t label;//true class (index into imagenet_labels.txt, 0 = background)
    int32_t tflite_top1;
};

//opens the set and returns how many images it holds, or 0 (with a message) when it isn't there
uint32_t image_set_open();

//reads image n (0 <= n < image_set_open()) into an internal buffer; false on a read error
bool image_set_read(uint32_t n, image_record* r);
