//builds the c driver in sw/driver into the zedboard app (create_workspace.tcl puts sw/driver on the include path)
//the lab computer build has no xilinx headers, so there it is empty
#ifdef ZEDBOARD
#include "tpu.c"
#endif
