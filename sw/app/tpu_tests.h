#pragma once

//runs the tpu tests and returns the number of failures
//everywhere: the software model (tpu_ref) against the expected outputs of the 7 tpu_core_tb jobs
//on the zedboard: also runs the jobs on the tpu, checks all of o_buf, the registers, a rejected start
//and a soft reset, and times each job against the software model on the arm
int tpu_tests();
