$ErrorActionPreference = "Stop"
$HlsSrc = $PSScriptRoot
$WorkDir = "G:\_fpga_build\hls"
$ExportDir = Join-Path $HlsSrc "export"

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
New-Item -ItemType Directory -Force -Path $ExportDir | Out-Null

Copy-Item -Force (Join-Path $HlsSrc "q8_gemv_accel.hpp") $WorkDir
Copy-Item -Force (Join-Path $HlsSrc "q8_gemv_accel.cpp") $WorkDir
Copy-Item -Force (Join-Path $HlsSrc "tb_q8_gemv.cpp") $WorkDir
Copy-Item -Force (Join-Path $HlsSrc "run_hls.tcl") $WorkDir

Push-Location $WorkDir
try {
    & "G:\AMDDesignTools\2026.1\Vitis\bin\vitis-run.bat" --mode hls --tcl run_hls.tcl
    if ($LASTEXITCODE -ne 0) {
        throw "Vitis HLS failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Copy-Item -Force (Join-Path $WorkDir "proj_q8_gemv\sol1\impl\q8_gemv_ip.zip") (Join-Path $ExportDir "q8_gemv_ip.zip") -ErrorAction SilentlyContinue
if (-not (Test-Path (Join-Path $ExportDir "q8_gemv_ip.zip"))) {
    Copy-Item -Force (Join-Path $WorkDir "q8_gemv_ip.zip") (Join-Path $ExportDir "q8_gemv_ip.zip")
}
Copy-Item -Force (Join-Path $WorkDir "proj_q8_gemv\sol1\syn\report\q8_gemv_accel_csynth.rpt") (Join-Path $ExportDir "q8_gemv_accel_csynth.rpt")
$hwHeader = Get-ChildItem -Path (Join-Path $WorkDir "proj_q8_gemv\sol1\impl\ip\drivers") -Recurse -Filter "*_hw.h" | Select-Object -First 1
if ($hwHeader) {
    Copy-Item -Force $hwHeader.FullName (Join-Path $ExportDir "xq8_gemv_accel_hw.h")
}
Write-Host "[OK] Exported HLS IP, synthesis report, and register map to $ExportDir"
