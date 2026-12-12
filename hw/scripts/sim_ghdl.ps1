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
    "hw\rtl\postproc\requant.vhd"
)
$Benches = [ordered]@{
    "piped_mac_tb"      = "hw\tb\unit\piped_mac_tb.vhd"
    "systolic_array_tb" = "hw\tb\unit\systolic_array_tb.vhd"
    "requant_tb"        = "hw\tb\unit\requant_tb.vhd"
}

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$ghdl = Join-Path $root "tools\ghdl\bin\ghdl.exe"
if (-not (Test-Path $ghdl)) { throw "GHDL not found at $ghdl (see the header of this script)" }
$work = Join-Path $root "build\ghdl"
New-Item -ItemType Directory -Force $work | Out-Null
Remove-Item (Join-Path $work "work-obj08.cf") -ErrorAction SilentlyContinue  # fresh library each run

if ($Top -eq "all") { $tops = @($Benches.Keys) } else { $tops = @($Top) }
foreach ($src in $Rtl + @($tops | ForEach-Object { $Benches[$_] })) {
    if (-not $src) { throw "unknown testbench: $Top (known: $($Benches.Keys -join ', '))" }
    & $ghdl -a --std=08 "--workdir=$work" $src
    if ($LASTEXITCODE -ne 0) { throw "analysis failed: $src" }
}
$failed = @()
foreach ($t in $tops) {
    & $ghdl -r --std=08 "--workdir=$work" $t "--wave=$work\$t.ghw"
    if ($LASTEXITCODE -ne 0) { $failed += $t }
}
if ($failed) { throw "simulation FAILED: $($failed -join ', ')" }
Write-Host "all testbenches passed: $($tops -join ', ')"
