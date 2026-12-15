#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "tpu_tests.h"
#include "model_tests.h"
#include "lab7_tests.h"

//how many mobilenet v1 inferences to run: 1 checks one inference; more also prints the average time per
//inference and per layer (at most MODEL_MAX_RUNS). on the zedboard, run_on_fpga.sh --runs N writes this
//variable after downloading the program; from the vitis gui, change it here and rebuild.
//it must stay initialized to a nonzero value, so it lives in .data (startup code clears .bss)
extern "C" {
volatile uint32_t model_runs = 1;
}

//run_on_fpga.sh waits for the RESULT line
//the lab 7 cnn runs its 3 images, or runs inferences through them when runs is larger
int run_tests(uint32_t runs){
	const int failures = tpu_tests() + model_tests(runs) + lab7_tests(runs);
	if (failures == 0) {
		std::cout << "\nRESULT: PASS" << std::endl;
	} else {
		std::cout << "\nRESULT: FAIL (" << failures << " failures)" << std::endl;
	}
	return failures;
}

#ifdef ZEDBOARD
int main() {
	std::cout << "Running on the ZEDBoard..." << std::endl;
	run_tests(model_runs);
	return 0;
}
#else
//./build/main [--runs N]
int main(int argc, char** argv) {
	std::cout << "Running on the Lab computer..." << std::endl;
	uint32_t runs = model_runs;
	for (int i = 1; i+1 < argc; i++) {
		if (std::strcmp(argv[i], "--runs") == 0) {
			runs = (uint32_t)std::strtoul(argv[i+1], nullptr, 10);
		}
	}
	return run_tests(runs) == 0 ? 0 : 1;
}
#endif
