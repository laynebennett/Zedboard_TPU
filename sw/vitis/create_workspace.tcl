# Creates the Vitis workspace (platform + application) for the TPU, then builds the application.
# Run with xsct, usually through run_on_fpga.sh:
#   xsct sw/vitis/create_workspace.tcl [-xsa_path hw/vivado/tpu_accelerator.xsa] [-workspace_dir sw/workspace]
# The application sources are not copied: the workspace links to sw/app, so edits there are picked
# up by the next build. The workspace must not exist yet (run_on_fpga.sh deletes an old one).

source [file join [file dirname [file normalize [info script]]] args.tcl]

if {![file exists $params(xsa_path)]} {
  puts "XSA not found: $params(xsa_path)"
  exit 1
}
if {[file exists $params(workspace_dir)]} {
  puts "Workspace already exists at $params(workspace_dir); delete it first (or run ./run_on_fpga.sh --fresh)"
  exit 1
}

puts "Copying hardware design $params(xsa_path)"
file mkdir [file join $params(workspace_dir) hw]
set xsa [file join $params(workspace_dir) hw $params(platform_name).xsa]
file copy $params(xsa_path) $xsa

puts "Creating application project $params(project_name) in $params(workspace_dir)"
setws $params(workspace_dir)
app create -name $params(project_name) -hw $xsa -proc $params(proc_name) -template "Empty Application (C++)" -lang c++

# xsct cannot import linked sources, so link the source folder itself
set app_dir [file join $params(workspace_dir) $params(project_name)]
exec ln -s $params(source_dir) [file join $app_dir src app]

# include paths are relative to the build folder (Debug), or absolute
app config -name $params(project_name) -add include-path "../src/app"
app config -name $params(project_name) -add include-path [file join $repo_dir sw driver]
app config -name $params(project_name) -add include-path [file join $repo_dir model mobilenet_v1 hw]
app config -name $params(project_name) -add include-path [file join $repo_dir model lab7_cnn hw]

# model_data.cpp embeds mobilenet_v1_hw_data.bin and lab7_cnn_hw_data.bin with .incbin, found through the
# assembler's search path
app config -name $params(project_name) -add compiler-misc "-std=c++17 -O3 -Wa,-I[file join $repo_dir model mobilenet_v1 hw] -Wa,-I[file join $repo_dir model lab7_cnn hw]"
app config -name $params(project_name) -add define-compiler-symbols "ZEDBOARD"
app config -name $params(project_name) -add linker-misc "-Wl,--defsym=_HEAP_SIZE=0x8000000"

# without this, -lxil sometimes does not resolve
app config -name $params(project_name) -add library-search-path "$params(workspace_dir)/$params(platform_name)/export/$params(platform_name)/sw/$params(platform_name)/standalone_domain/bsplib/lib"

puts "Generating the platform"
platform active $params(platform_name)
platform generate

# the benchmark reads its image set (TPU_SET.BIN) from the sd card through fatfs
bsp setlib xilffs
bsp config enable_exfat true
bsp config set_fs_rpath 2
bsp config use_lfn 3

# printf goes to the jtag uart, which program_board.tcl reads
bsp config stdin ps7_coresight_comp_0
bsp config stdout ps7_coresight_comp_0
bsp regenerate

puts "Building the application"
app build -name $params(project_name)
