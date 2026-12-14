# Run the self-checking VHDL testbenches with GHDL.
#
#   powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1                    # every testbench
#   powershell -ExecutionPolicy Bypass -File hw\scripts\sim_ghdl.ps1 -Top systolic_array_tb
#
# GHDL is expected at tools\ghdl\bin\ghdl.exe (git-ignored). To install it:
#   ghdl-mcode-6.1.0-ucrt64.zip from https://github.com/ghdl/ghdl/releases, unzip into tools\ghdl
# Waveforms go to build\ghdl\<top>.ghw (open with GTKWave).
param(
    [string]$Top = "all"
)
$ErrorActionPreference = "Stop"

# RTL in dependency order, then each testbench.
$Rtl = @(
    "hw\rtl\mac\piped_mac.vhd",
    "hw\rtl\array\skew_buffer.vhd",
    "hw\rtl\array\systolic_pe.vhd",
    "hw\rtl\array\column_collect.vhd",
    "hw\rtl\array\systolic_array.vhd",
    "hw\rtl\postproc\requant.vhd",
    "hw\rtl\control\tpu_regs.vhd",
    "hw\rtl\control\window_fetch.vhd",
    "hw\rtl\control\tile_sequencer.vhd",
    "hw\rtl\control\param_loader.vhd",
    "hw\rtl\postproc\out_transpose.vhd",
    "hw\rtl\top\tpu_core.vhd",
    "hw\tb\common\tb_bram.vhd"
)
# name = source, entity, extra run arguments
# tpu_core_tb runs twice: bram read latency 1 (blk_mem_gen without output register) and 2.
# Its numeric_std warnings are off because the array's outputs are undefined until reset ends.
$Benches = [ordered]@{
    "piped_mac_tb"      = @("hw\tb\unit\piped_mac_tb.vhd", "piped_mac_tb", @())
    "systolic_array_tb" = @("hw\tb\unit\systolic_array_tb.vhd", "systolic_array_tb", @())
    "requant_tb"        = @("hw\tb\unit\requant_tb.vhd", "requant_tb", @())
    "tpu_core_tb"       = @("hw\tb\integration\tpu_core_tb.vhd", "tpu_core_tb", @("-gbram_lat=1", "--ieee-asserts=disable"))
    "tpu_core_tb_lat2"  = @("hw\tb\integration\tpu_core_tb.vhd", "tpu_core_tb", @("-gbram_lat=2", "--ieee-asserts=disable"))
}

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$ghdl = Join-Path $root "tools\ghdl\bin\ghdl.exe"
if (-not (Test-Path $ghdl)) { throw "GHDL not found at $ghdl (see the header of this script)" }
$work = Join-Path $root "build\ghdl"
New-Item -ItemType Directory -Force $work | Out-Null
Remove-Item (Join-Path $work "work-obj08.cf") -ErrorAction SilentlyContinue  # fresh library each run

if ($Top -eq "all") { $tops = @($Benches.Keys) } else { $tops = @($Top) }
foreach ($t in $tops) {
    if (-not $Benches.Contains($t)) { throw "unknown testbench: $t (known: $($Benches.Keys -join ', '))" }
}
$sources = $Rtl + @($tops | ForEach-Object { $Benches[$_][0] } | Select-Object -Unique)
# -frelaxed: tpu_core.vhd puts its vivado interface attributes in the architecture (where vivado's
# module reference reads them); strict vhdl-2008 wants port attributes in the entity
foreach ($src in $sources) {
    & $ghdl -a --std=08 -frelaxed -Wno-specs "--workdir=$work" $src
    if ($LASTEXITCODE -ne 0) { throw "analysis failed: $src" }
}
$failed = @()
foreach ($t in $tops) {
    $entity = $Benches[$t][1]
    $runArgs = @($Benches[$t][2])
    & $ghdl -r --std=08 -frelaxed -Wno-specs "--workdir=$work" $entity @runArgs "--wave=$work\$t.ghw"
    if ($LASTEXITCODE -ne 0) { $failed += $t }
}
if ($failed) { throw "simulation FAILED: $($failed -join ', ')" }
Write-Host "all testbenches passed: $($tops -join ', ')"
