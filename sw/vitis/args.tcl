# Shared arguments of create_workspace.tcl and program_board.tcl (run them with xsct, usually through
# run_on_fpga.sh at the repository root). Every path defaults to a place inside this repository, so
# the scripts work from any folder and on any lab machine.

set vitis_dir [file dirname [file normalize [info script]]]
set repo_dir [file normalize [file join $vitis_dir .. ..]]

set option [list \
  [list xsa_path.arg      [file join $repo_dir hw vivado tpu_accelerator.xsa] "hardware (XSA with bitstream)"] \
  [list workspace_dir.arg [file join $repo_dir sw workspace]                  "vitis workspace directory"] \
  [list source_dir.arg    [file join $repo_dir sw app]                        "application sources"] \
  [list project_name.arg  "tpu_app"                                           "application project name"] \
  [list proc_name.arg     "ps7_cortexa9_0"                                    "processor name"] \
  [list runs.arg          ""                                                  "(program) value for the program's model_runs variable"] \
  [list runs_addr.arg     ""                                                  "(program) address of model_runs in the elf"] \
  [list prepare_debug.arg "no"                                                "(program) stop before downloading the program, for gdb"] \
]

set usage "<arguments>"
array set params [cmdline::getoptions argv $option $usage]

foreach p {xsa_path workspace_dir source_dir} {
  set params($p) [file normalize $params($p)]
}
set params(platform_name) "$params(project_name)_platform"
