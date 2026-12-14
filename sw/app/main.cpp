#include <iostream>
#include "tpu_tests.h"
#include "model_tests.h"

//run_on_fpga.sh waits for the RESULT line
int run_tests(){
	const int failures = tpu_tests() + model_tests();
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
	run_tests();
	return 0;
}
#else
int main() {
	std::cout << "Running on the Lab computer..." << std::endl;
	return run_tests() == 0 ? 0 : 1;
}
#endif

