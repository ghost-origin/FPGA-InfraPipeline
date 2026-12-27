param(
    [int]$Port = 8765,
    [switch]$DeployBoard,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PyExe = if (Test-Path "E:\anaconda\envs\mineru\python.exe") { "E:\anaconda\envs\mineru\python.exe" } else { "python" }

if ($DeployBoard) {
    Write-Host "[1/2] Flashing bitstream and starting PYNQ-Z2 tensor_server..."
    & (Join-Path $RepoRoot "pynq\src\scripts\deploy_pynq1.ps1") -SkipBuild -FlashBitstream -StartTensorServer
}

Write-Host "[2/2] Launching FPGA-InfraPipeline live dashboard on http://127.0.0.1:$Port ..."
$dashArgs = @((Join-Path $RepoRoot "src\pipeline\live_demo_dashboard.py"), "--port", "$Port")
if ($NoBrowser) { $dashArgs += "--no-browser" }
& $PyExe @dashArgs
