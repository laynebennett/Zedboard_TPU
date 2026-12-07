# third_party/

External repositories are cloned here and **git-ignored**.

- Optional structural reference (fixed-point, **unlicensed**, do not copy code):
  ```powershell
  git clone https://github.com/ignperez-udec/MobileNet-V2-inference-HLS third_party/MobileNet-V2-inference-HLS
  ```
- TensorFlow source, used only to copy the Apache-2.0 int8 reference kernels
  (`tensorflow/lite/kernels/internal/reference/integer_ops/*.h`, `internal/common.h` and their
  small dependencies) into `sw/reference/tflite/`, together with the LICENSE file:
  ```powershell
  git clone --depth 1 https://github.com/tensorflow/tensorflow third_party/tensorflow
  ```
