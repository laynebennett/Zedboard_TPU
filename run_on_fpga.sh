#!/bin/bash
# Runs the TPU on a ZedBoard from a fresh clone, on the CprE 487/587 lab machines (Vitis 2020.1):
#   1. creates the Vitis workspace from hw/vivado/tpu_accelerator.xsa (first run, or when the XSA changes)
#   2. builds the application (sw/app)
#   3. programs the FPGA, downloads the MobileNet V1 data into DDR over JTAG and starts the program
#   4. prints the board's output until it reports RESULT: PASS or RESULT: FAIL
# The board needs power, the PROG micro-USB cable (J17) and the boot jumpers set to JTAG.
# Exit status: 0 when every check passed.

set -eo pipefail

usage() {
    cat <<'EOF'
usage: ./run_on_fpga.sh [options]

  --xsa PATH      hardware to use (default: hw/vivado/tpu_accelerator.xsa)
  --fresh         delete and recreate the Vitis workspace first
  --no-model      skip MobileNet V1 (no 10 MB data download); runs only the TPU tests
  --build-only    create/build the workspace, do not touch the board
  --pc            run the PC (no board) build instead: make -C sw run
  --timeout SEC   give up waiting for the board after SEC seconds (default: 600)
  -h, --help      show this help

Vitis is taken from $XILINX_VITIS if set, else /remote/Xilinx/2020.1/Vitis/2020.1 (the lab install).
EOF
}

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xsa="$repo/hw/vivado/tpu_accelerator.xsa"
workspace="$repo/sw/workspace"
project="tpu_app"
load_tcl="$repo/model/mobilenet_v1/hw/mobilenet_v1_hw_load.tcl"
fresh=0; no_model=0; build_only=0; pc=0; timeout=600

while [[ $# -gt 0 ]]; do
    case "$1" in
        --xsa) xsa="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift ;;
        --fresh) fresh=1 ;;
        --no-model) no_model=1 ;;
        --build-only) build_only=1 ;;
        --pc) pc=1 ;;
        --timeout) timeout="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1"; usage; exit 2 ;;
    esac
    shift
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# the lab machines' tools print harmless "flatpak: ... libxml2.so.2: no version information available"
# warnings; drop them from everything this script prints (set SHOW_ALL=1 to keep them)
noise='libxml2\.so\.2: no version information available'
if [[ "${SHOW_ALL:-0}" != 1 ]]; then
    exec > >(sed -u "/$noise/d") 2>&1
    filter_pid=$!
    trap 'exec >&- 2>&-; wait "$filter_pid" 2>/dev/null' EXIT
fi

if [[ $pc -eq 1 ]]; then
    step "PC build and run (software model of the TPU, no board)"
    make -C "$repo/sw" run
    exit $?
fi

vitis="${XILINX_VITIS:-/remote/Xilinx/2020.1/Vitis/2020.1}"
xsct="$vitis/bin/xsct"
[[ -x "$xsct" ]] || die "xsct not found at $xsct. Set XILINX_VITIS to your Vitis 2020.1 folder (the one with settings64.sh)."
[[ -f "$xsa" ]] || die "XSA not found: $xsa"

# 1. workspace: recreate when asked, when missing, or when it was made from a different XSA
copied_xsa="$workspace/hw/${project}_platform.xsa"
if [[ $fresh -eq 1 && -d "$workspace" ]]; then
    step "Deleting the old workspace ($workspace)"
    rm -rf "$workspace"
elif [[ -d "$workspace" ]] && ! cmp -s "$xsa" "$copied_xsa"; then
    step "The XSA changed since the workspace was made; recreating it"
    rm -rf "$workspace"
fi
if [[ ! -d "$workspace" ]]; then
    step "Creating the Vitis workspace from $(basename "$xsa") (takes a few minutes the first time)"
    "$xsct" "$repo/sw/vitis/create_workspace.tcl" -xsa_path "$xsa" -workspace_dir "$workspace" \
        || { rm -rf "$workspace"; die "creating the workspace failed (see above)"; }
fi

# 2. build (incremental; picks up any change in sw/app or sw/driver)
step "Building the application"
# shellcheck disable=SC1090,SC1091
source "$vitis/settings64.sh" >/dev/null
make --no-print-directory -C "$workspace/$project/Debug" "$project.elf" || die "build failed (see above)"

if [[ $build_only -eq 1 ]]; then
    step "Built $workspace/$project/Debug/$project.elf"
    exit 0
fi

# 3. program the board and start the program; 4. print its output until the RESULT line
args=(-xsa_path "$xsa" -workspace_dir "$workspace")
if [[ $no_model -eq 0 ]]; then
    args+=(-load_tcl "$load_tcl")
    step "Programming the board, downloading the model data (about 10 MB, takes a minute) and running"
else
    step "Programming the board and running the TPU tests"
fi

log="$workspace/last_run.log"
: > "$log"
"$xsct" "$repo/sw/vitis/program_board.tcl" "${args[@]}" > "$log" 2>&1 &
xsct_pid=$!
tail -n +1 -f --pid="$xsct_pid" "$log" | sed -u -e 's/xsdb% *//g' -e "/$noise/d" &
printer_pid=$!

stop() {
    kill "$xsct_pid" 2>/dev/null || true
    wait "$xsct_pid" 2>/dev/null || true
    sleep 1
    kill "$printer_pid" 2>/dev/null || true
}
trap 'stop; exit 130' INT TERM

start=$SECONDS
while kill -0 "$xsct_pid" 2>/dev/null; do
    grep -q "RESULT: " "$log" && break
    if (( SECONDS - start > timeout )); then
        stop
        die "no RESULT line after ${timeout} s; output saved in $log"
    fi
    sleep 1
done
sleep 1
stop
trap - INT TERM

echo
if grep -q "RESULT: PASS" "$log"; then
    echo "All checks passed. Full output: $log"
    exit 0
elif grep -q "RESULT: FAIL" "$log"; then
    die "some checks failed (see above). Full output: $log"
else
    die "the program stopped before finishing (see above). Full output: $log"
fi
