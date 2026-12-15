#pragma once
// Board defaults for ML.cpp (the ZedBoard has no environment variables).
// Only 2, 4 and 8 bit are real on the temporal MAC: 3 runs as 4 bit, 5 to 7 run as 8 bit.

// Global bit width, used by every layer that has no entry in DEFAULT_LAYER_BITS
#define DEFAULT_QBITS 8

// Clipping for widths below 8 bit (1.0 = off)
#define DEFAULT_CLIP_ACT 1.0f
#define DEFAULT_CLIP_W 1.0f

// One entry per layer, 11 in total (pooling entries are ignored):
// conv1, conv2, maxpool1, conv3, conv4, maxpool2, conv5, conv6, maxpool3, dense1, dense2
// All 8 bit is the configuration verified on hardware. Edit to mix widths, for example:
//   "8,4,8,4,4,8,4,4,8,8,8"
#define DEFAULT_LAYER_BITS "2,2,2,2,2,2,2,2,2,2,2"
