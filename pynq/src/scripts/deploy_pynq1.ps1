param(
    [string]$BoardHost = "pynq1",
    [switch]$SkipBuild,
    [switch]$FlashBitstream,
    [switch]$StartTensorServer,
    [int]$TensorPort = 5001,
    [int]$CmaMb = 100
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")

$CppFiles = @(
    "Makefile",
    "tensor_protocol.hpp",
    "gemv_backend.hpp",
    "fpga_gemv_driver.hpp",
    "compact_graph_engine.hpp",
    "unimer_neon_kernels.hpp",
    "unimer_decoder_engine.hpp",
    "tensor_server.cpp"
)
$ScriptFiles = @("load_bitstream.py", "pin_static_ip.sh")
$BitFiles = @("q8_gemv_4hp.bit", "q8_gemv_4hp.hwh")

function Get-NormalizedSha256 {
    param([string]$Path, [bool]$IsBinary)
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if (-not $IsBinary) {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes(
            [System.Text.Encoding]::UTF8.GetString($bytes).Replace("`r`n", "`n")
        )
    }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").ToLowerInvariant() }
    finally { $sha.Dispose() }
}

Write-Host "[1/6] Preparing remote directories on $BoardHost..."
ssh $BoardHost "mkdir -p ~/llm_infra/src ~/llm_infra/bin ~/llm_infra/bitstream ~/llm_infra/scripts"
if ($LASTEXITCODE -ne 0) { throw "Failed to prepare remote directories on $BoardHost" }

Write-Host "[2/6] Uploading board C++ engine, scripts, and bitstream..."
scp ($CppFiles | ForEach-Object { Join-Path $RepoRoot "pynq\src\cpp_engine\$_" }) "${BoardHost}:~/llm_infra/src/"
if ($LASTEXITCODE -ne 0) { throw "Failed to upload C++ sources" }
scp ($ScriptFiles | ForEach-Object { Join-Path $RepoRoot "pynq\src\scripts\$_" }) "${BoardHost}:~/llm_infra/scripts/"
if ($LASTEXITCODE -ne 0) { throw "Failed to upload PYNQ scripts" }
$existingBits = $BitFiles | ForEach-Object { Join-Path $RepoRoot "pynq\fpga\bitstream\$_" } | Where-Object { Test-Path $_ }
if ($existingBits.Count -gt 0) {
    scp $existingBits "${BoardHost}:~/llm_infra/bitstream/"
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload bitstream files" }
}

Write-Host "[3/6] Normalizing LF line endings and permissions on $BoardHost..."
$srcTargets = ($CppFiles | ForEach-Object { "~/llm_infra/src/$_" }) -join " "
$scrTargets = ($ScriptFiles | ForEach-Object { "~/llm_infra/scripts/$_" }) -join " "
ssh $BoardHost "sed -i 's/\r$//' $srcTargets $scrTargets && chmod +x ~/llm_infra/scripts/*.sh ~/llm_infra/scripts/*.py"
if ($LASTEXITCODE -ne 0) { throw "Failed to normalize remote line endings" }

if ($FlashBitstream -or (-not $SkipBuild) -or $StartTensorServer) {
    Write-Host "[4/6] Stopping tensor_server and verifying CMA free pages..."
    @'
echo xilinx | sudo -S killall -15 tensor_server 2>/dev/null || true
for _ in 1 2 3 4 5 6 7 8; do pgrep -x tensor_server >/dev/null || break; sleep 0.25; done
pgrep -x tensor_server >/dev/null && { echo xilinx | sudo -S killall -9 tensor_server 2>/dev/null || true; sleep 0.4; }
cma_free=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
echo "CmaFree=${cma_free} kB"
if [ "${cma_free:-0}" -lt 120000 ]; then
    echo xilinx | sudo -S bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true'
    echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
    sleep 0.3
fi
'@ | ssh $BoardHost "tr -d '\r' | bash -s"
    if ($LASTEXITCODE -ne 0) { throw "Failed during daemon stop or CMA check" }
}

if ($FlashBitstream) {
    Write-Host "[4.5/6] Flashing q8_gemv_4hp.bit onto PL at 100.0 MHz..."
    ssh $BoardHost "echo xilinx | sudo -S python3 ~/llm_infra/scripts/load_bitstream.py ~/llm_infra/bitstream/q8_gemv_4hp.bit 100.0"
    if ($LASTEXITCODE -ne 0) { throw "Bitstream flash failed" }
}

if (-not $SkipBuild) {
    Write-Host "[5/6] Building tensor_server natively on $BoardHost..."
    ssh $BoardHost "cd ~/llm_infra/src && make clean && make -j2 tensor_server && install -m 755 tensor_server ~/llm_infra/bin/tensor_server"
    if ($LASTEXITCODE -ne 0) { throw "Native C++ build failed" }
}

if ($StartTensorServer) {
    Write-Host "[5.5/6] Starting tensor_server on port $TensorPort (${CmaMb} MB CMA)..."
    $startScript = @'
echo xilinx | sudo -S bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
for mb in __CMAMB__ 96 92 88 80; do
    echo xilinx | sudo -S bash -c "OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/tensor_server --port __PORT__ --cma-mb ${mb} > /home/xilinx/llm_infra/tensor_server.log 2>&1 < /dev/null &"
    sleep 1.2
    ss -tln | grep -q ':__PORT__ ' && break
done
cat /home/xilinx/llm_infra/tensor_server.log
ss -tln | grep ':__PORT__ '
'@
    $startScript.Replace("__CMAMB__", [string]$CmaMb).Replace("__PORT__", [string]$TensorPort) | ssh $BoardHost "tr -d '\r' | bash -s"
    if ($LASTEXITCODE -ne 0) { throw "tensor_server failed to start on port $TensorPort" }
}

Write-Host "[6/6] Verifying SHA256 parity between PC repo and ${BoardHost}:~/llm_infra/..."
$pairs = @()
$CppFiles | ForEach-Object { $pairs += @{ Local = (Join-Path $RepoRoot "pynq\src\cpp_engine\$_"); Remote = "~/llm_infra/src/$_"; IsBin = $false } }
$ScriptFiles | ForEach-Object { $pairs += @{ Local = (Join-Path $RepoRoot "pynq\src\scripts\$_"); Remote = "~/llm_infra/scripts/$_"; IsBin = $false } }
$BitFiles | ForEach-Object {
    $p = Join-Path $RepoRoot "pynq\fpga\bitstream\$_"
    if (Test-Path $p) { $pairs += @{ Local = $p; Remote = "~/llm_infra/bitstream/$_"; IsBin = $true } }
}
$remoteLines = ssh $BoardHost ("sha256sum " + (($pairs | ForEach-Object { $_.Remote }) -join " "))
if ($LASTEXITCODE -ne 0) { throw "Remote sha256sum failed" }
$remoteMap = @{}
foreach ($line in $remoteLines) {
    if ($line -match '^([0-9a-f]{64})\s+(.+)$') { $remoteMap[$matches[2].Replace("/home/xilinx", "~")] = $matches[1] }
}
$mismatch = 0
foreach ($p in $pairs) {
    $lh = Get-NormalizedSha256 -Path $p.Local -IsBinary $p.IsBin
    $rh = $remoteMap[$p.Remote]
    if ($rh -eq $lh) { Write-Host ("  MATCH  {0}" -f $p.Remote) }
    else { Write-Host ("  DIFF   {0} (pc={1}, board={2})" -f $p.Remote, $lh, $rh); $mismatch++ }
}
if ($mismatch -gt 0) { throw "SHA256 parity check failed for $mismatch file(s)" }
