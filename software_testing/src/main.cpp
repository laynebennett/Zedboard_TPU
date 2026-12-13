#include <iostream>
#include "Types.h"
#include "tpu_tests.h"

void run_tests(){
	tpu_tests();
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
	run_tests();
	return 0;
}
#endif

