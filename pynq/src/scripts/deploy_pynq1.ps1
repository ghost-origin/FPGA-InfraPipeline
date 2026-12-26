param(
    [string]$BoardHost = "pynq1",
    [switch]$SkipModels,
    [switch]$SkipBuild,
    [switch]$FlashBitstream,
    [switch]$StartTensorServer,
    [switch]$StartDecodeServer,
    [int]$TensorPort = 5001,
    [int]$DecodePort = 5000,
    [int]$CmaMb = 100,
    [switch]$VerifySync
)

$ErrorActionPreference = "Stop"
if ($StartTensorServer -and $StartDecodeServer) {
    throw "Cannot specify both -StartTensorServer and -StartDecodeServer (shared PL & CMA)."
}
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")

$CppFiles = @(
    "Makefile",
    "protocol.hpp",
    "tensor_protocol.hpp",
    "gemv_backend.hpp",
    "fpga_gemv_driver.hpp",
    "compact_graph_engine.hpp",
    "unimer_decoder_engine.hpp",
    "llama_engine.hpp",
    "decode_server.cpp",
    "tensor_server.cpp",
    "profile_critical_path.cpp"
)
$ScriptFiles = @(
    "load_bitstream.py",
    "pin_static_ip.sh"
)
$BitFiles = @(
    "q8_gemv_4hp.bit",
    "q8_gemv_4hp.hwh"
)

function Get-NormalizedSha256 {
    param([string]$Path, [bool]$IsBinary)
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if (-not $IsBinary) {
        $text = [System.Text.Encoding]::UTF8.GetString($bytes).Replace("`r`n", "`n")
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($text)
    }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

Write-Host "[1/6] Preparing remote directories on $BoardHost..."
ssh $BoardHost "mkdir -p ~/llm_infra/src ~/llm_infra/models/tinystories15m ~/llm_infra/bin ~/llm_infra/bitstream ~/llm_infra/scripts"
if ($LASTEXITCODE -ne 0) { throw "Failed to prepare remote directories on $BoardHost" }

Write-Host "[2/6] Uploading PC-managed C++ sources, scripts, and bitstream files..."
$cppPaths = $CppFiles | ForEach-Object { Join-Path $RepoRoot "pynq\src\cpp_engine\$_" }
scp $cppPaths "${BoardHost}:~/llm_infra/src/"
if ($LASTEXITCODE -ne 0) { throw "Failed to upload C++ sources" }

$scriptPaths = $ScriptFiles | ForEach-Object { Join-Path $RepoRoot "pynq\src\scripts\$_" }
scp $scriptPaths "${BoardHost}:~/llm_infra/scripts/"
if ($LASTEXITCODE -ne 0) { throw "Failed to upload PYNQ scripts" }

$existingBitPaths = $BitFiles | ForEach-Object { Join-Path $RepoRoot "pynq\fpga\bitstream\$_" } | Where-Object { Test-Path $_ }
if ($existingBitPaths.Count -gt 0) {
    scp $existingBitPaths "${BoardHost}:~/llm_infra/bitstream/"
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload bitstream files" }
}

if (-not $SkipModels) {
    Write-Host "[2.5/6] Uploading TinyStories-15M FP32 and Q8_0 weights..."
    scp (Join-Path $RepoRoot "models\tinystories15m\stories15M.bin") `
        (Join-Path $RepoRoot "models\tinystories15m\stories15M_q80.bin") `
        "${BoardHost}:~/llm_infra/models/tinystories15m/"
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload model weights" }
}

Write-Host "[3/6] Normalizing LF line endings and permissions on $BoardHost..."
$srcSedTargets = ($CppFiles | ForEach-Object { "~/llm_infra/src/$_" }) -join " "
$scrSedTargets = ($ScriptFiles | ForEach-Object { "~/llm_infra/scripts/$_" }) -join " "
ssh $BoardHost "sed -i 's/\r$//' $srcSedTargets $scrSedTargets && chmod +x ~/llm_infra/scripts/*.sh ~/llm_infra/scripts/*.py"
if ($LASTEXITCODE -ne 0) { throw "Failed to normalize remote line endings" }

if ($FlashBitstream -or (-not $SkipBuild) -or $StartTensorServer -or $StartDecodeServer) {
    Write-Host "[4/6] Gracefully stopping daemons and checking zero PIDs + CMA free pages..."
    $stopCmd = @'
echo xilinx | sudo -S killall -15 decode_server tensor_server 2>/dev/null || true
for _ in 1 2 3 4 5 6 7 8; do
    pgrep -x decode_server >/dev/null || pgrep -x tensor_server >/dev/null || break
    sleep 0.25
done
if pgrep -x decode_server >/dev/null || pgrep -x tensor_server >/dev/null; then
    echo "Fallback SIGKILL for legacy blocking daemon..."
    echo xilinx | sudo -S killall -9 decode_server tensor_server 2>/dev/null || true
    sleep 0.4
fi
pgrep -x decode_server >/dev/null && { echo "ERROR: decode_server still running"; exit 1; }
pgrep -x tensor_server >/dev/null && { echo "ERROR: tensor_server still running"; exit 1; }
cma_free=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
echo "CmaFree=${cma_free} kB"
if [ "${cma_free:-0}" -lt 120000 ]; then
    echo xilinx | sudo -S bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true'
    echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
    sleep 0.3
    cma_free=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
    echo "CmaFree_after_reset=${cma_free} kB"
    [ "${cma_free:-0}" -ge 115000 ] || { echo "ERROR: CmaFree still below 115000 kB"; exit 1; }
fi
'@
    $stopCmd | ssh $BoardHost "tr -d '\r' | bash -s"
    if ($LASTEXITCODE -ne 0) { throw "Failed during graceful daemon stop or CMA check" }
}

if ($FlashBitstream) {
    Write-Host "[4.5/6] Flashing q8_gemv_4hp.bit onto PL at 100.0 MHz..."
    ssh $BoardHost "echo xilinx | sudo -S python3 ~/llm_infra/scripts/load_bitstream.py ~/llm_infra/bitstream/q8_gemv_4hp.bit 100.0"
    if ($LASTEXITCODE -ne 0) { throw "Bitstream flash failed" }
}

if (-not $SkipBuild) {
    Write-Host "[5/6] Building decode_server and tensor_server natively on $BoardHost..."
    ssh $BoardHost "cd ~/llm_infra/src && make clean && make -j2 decode_server tensor_server && install -m 755 decode_server ~/llm_infra/bin/decode_server && install -m 755 tensor_server ~/llm_infra/bin/tensor_server && ls -lh ~/llm_infra/bin/"
    if ($LASTEXITCODE -ne 0) { throw "Native C++ build failed" }
} else {
    Write-Host "[5/6] Skipping native build (-SkipBuild)."
}

if ($StartTensorServer) {
    Write-Host "[5.5/6] Starting tensor_server on port $TensorPort with ${CmaMb} MB CMA (xlnk_reset + ladder fallback)..."
    $startScript = @'
echo xilinx | sudo -S bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
for mb in __CMAMB__ 96 92 88 80; do
    echo xilinx | sudo -S bash -c "OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/tensor_server --port __PORT__ --cma-mb ${mb} > /home/xilinx/llm_infra/tensor_server.log 2>&1 < /dev/null &"
    sleep 1.2
    ss -tln | grep -q ':__PORT__ ' && break
done
cat /home/xilinx/llm_infra/tensor_server.log
ps -ef | grep '[t]ensor_server'
ss -tln | grep ':__PORT__ '
'@
    $startScript = $startScript.Replace("__CMAMB__", [string]$CmaMb).Replace("__PORT__", [string]$TensorPort)
    $startScript | ssh $BoardHost "tr -d '\r' | bash -s"
    if ($LASTEXITCODE -ne 0) { throw "tensor_server failed to start or is not listening on port $TensorPort" }
}

if ($StartDecodeServer) {
    Write-Host "[5.5/6] Starting decode_server (v4 FPGA ARMED) on port $DecodePort..."
    $startDec = "echo xilinx | sudo -S bash -c 'OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/decode_server --fp32 /home/xilinx/llm_infra/models/tinystories15m/stories15M.bin --q8 /home/xilinx/llm_infra/models/tinystories15m/stories15M_q80.bin --port $DecodePort --fpga > /home/xilinx/llm_infra/decode_server.log 2>&1 < /dev/null &'; for _ in 1 2 3 4 5 6 7 8 9 10; do grep -q 'LISTEN' /home/xilinx/llm_infra/decode_server.log 2>/dev/null && break; sleep 0.5; done; cat /home/xilinx/llm_infra/decode_server.log; grep -q 'ARMED!' /home/xilinx/llm_infra/decode_server.log && ss -tln | grep ':$DecodePort '"
    ssh $BoardHost $startDec
    if ($LASTEXITCODE -ne 0) { throw "decode_server failed to ARM FPGA or listen on port $DecodePort" }
}

Write-Host "[6/6] Verifying SHA256 parity between PC repo and ${BoardHost}:~/llm_infra/..."
$pairs = @()
foreach ($f in $CppFiles) {
    $pairs += @{ Local = (Join-Path $RepoRoot "pynq\src\cpp_engine\$f"); Remote = "~/llm_infra/src/$f"; IsBin = $false }
}
foreach ($f in $ScriptFiles) {
    $pairs += @{ Local = (Join-Path $RepoRoot "pynq\src\scripts\$f"); Remote = "~/llm_infra/scripts/$f"; IsBin = $false }
}
foreach ($f in $BitFiles) {
    $localBit = Join-Path $RepoRoot "pynq\fpga\bitstream\$f"
    if (Test-Path $localBit) {
        $pairs += @{ Local = $localBit; Remote = "~/llm_infra/bitstream/$f"; IsBin = $true }
    }
}

$remoteTargets = ($pairs | ForEach-Object { $_.Remote }) -join " "
$remoteLines = ssh $BoardHost "sha256sum $remoteTargets"
if ($LASTEXITCODE -ne 0) { throw "Remote sha256sum failed" }

$remoteMap = @{}
foreach ($line in $remoteLines) {
    if ($line -match '^([0-9a-f]{64})\s+(.+)$') {
        $key = $matches[2].Replace("/home/xilinx", "~")
        $remoteMap[$key] = $matches[1]
    }
}

$mismatch = 0
foreach ($p in $pairs) {
    $lh = Get-NormalizedSha256 -Path $p.Local -IsBinary $p.IsBin
    $rh = $remoteMap[$p.Remote]
    if ($rh -eq $lh) {
        Write-Host ("  MATCH  {0}" -f $p.Remote)
    } else {
        Write-Host ("  DIFF   {0} (pc={1}, board={2})" -f $p.Remote, $lh, $rh)
        $mismatch++
    }
}
if ($mismatch -gt 0) {
    throw "SHA256 parity check failed for $mismatch file(s)"
}
Write-Host ("[DONE] Synced and verified {0}/{0} PC-managed files on {1}." -f $pairs.Count, $BoardHost)
