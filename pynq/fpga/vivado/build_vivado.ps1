$ErrorActionPreference = "Stop"
$VivadoDir = $PSScriptRoot
$FpgaDir = Resolve-Path (Join-Path $VivadoDir "..")
$WorkDir = "G:\_fpga_build\vivado"
$IpRepo = Join-Path $WorkDir "ip_repo"
$OutBitDir = Join-Path $FpgaDir "bitstream"

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
if (Test-Path $IpRepo) { Remove-Item -Recurse -Force $IpRepo }
New-Item -ItemType Directory -Force -Path $IpRepo | Out-Null
New-Item -ItemType Directory -Force -Path $OutBitDir | Out-Null

$IpZip = Join-Path $FpgaDir "hls\export\q8_gemv_ip.zip"
if (-not (Test-Path $IpZip)) {
    throw "HLS IP zip not found: $IpZip. Run pynq/fpga/hls/build_hls.ps1 first."
}
Expand-Archive -Force -Path $IpZip -DestinationPath (Join-Path $IpRepo "q8_gemv_accel")
Copy-Item -Force (Join-Path $FpgaDir "rtl\gemv_activity_led.v") $WorkDir
Copy-Item -Force (Join-Path $FpgaDir "constraints\pynq_z2.xdc") $WorkDir
Copy-Item -Force (Join-Path $VivadoDir "build_bitstream.tcl") $WorkDir

Push-Location $WorkDir
try {
    & "G:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat" -mode batch -nojournal -nolog -source build_bitstream.tcl
    if ($LASTEXITCODE -ne 0) {
        throw "Vivado build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$BitSrc = Join-Path $WorkDir "vivado_proj\pynq_q8_gemv.runs\impl_1\design_1_wrapper.bit"
$HwhSrc = Join-Path $WorkDir "vivado_proj\pynq_q8_gemv.gen\sources_1\bd\design_1\hw_handoff\design_1.hwh"
Copy-Item -Force $BitSrc (Join-Path $OutBitDir "q8_gemv_4hp.bit")
Copy-Item -Force $HwhSrc (Join-Path $OutBitDir "q8_gemv_4hp.hwh")
Copy-Item -Force (Join-Path $WorkDir "timing_summary.rpt") (Join-Path $OutBitDir "timing_summary.rpt")
Copy-Item -Force (Join-Path $WorkDir "utilization.rpt") (Join-Path $OutBitDir "utilization.rpt")
Write-Host "[OK] Exported q8_gemv_4hp.bit, q8_gemv_4hp.hwh, and timing/utilization reports to $OutBitDir"
