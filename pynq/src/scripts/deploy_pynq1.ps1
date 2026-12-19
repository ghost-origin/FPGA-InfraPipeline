param(
    [string]$BoardHost = "pynq1",
    [switch]$SkipModels,
    [switch]$SkipBuild,
    [switch]$FlashBitstream,
    [switch]$StartTensorServer,
    [int]$TensorPort = 5001,
    [int]$CmaMb = 100,
    [switch]$VerifySync
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")

$CppFiles = @(
    "Makefile",
    "protocol.hpp",
    "tensor_protocol.hpp",
    "gemv_backend.hpp",
    "fpga_gemv_driver.hpp",
    "compact_graph_engine.hpp",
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

if ($FlashBitstream -or (-not $SkipBuild) -or $StartTensorServer) {
    Write-Host "[4/6] Gracefully stopping daemons and checking CMA free pages..."
    $stopCmd = @'
echo xilinx | sudo -S killall -15 decode_server tensor_server 2>/dev/null || true
sleep 0.6
cma_free=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
echo "CmaFree=${cma_free} kB"
if [ "${cma_free:-0}" -lt 120000 ]; then
    echo "CmaFree below 120000 kB, running Xlnk reset..."
    echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
    awk '/^CmaFree:/ {print "CmaFree_after_reset=" $2 " kB"}' /proc/meminfo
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
    ssh $BoardHost "cd ~/llm_infra/src && make -j2 decode_server tensor_server && install -m 755 decode_server ~/llm_infra/bin/decode_server && install -m 755 tensor_server ~/llm_infra/bin/tensor_server && ls -lh ~/llm_infra/bin/"
    if ($LASTEXITCODE -ne 0) { throw "Native C++ build failed" }
} else {
    Write-Host "[5/6] Skipping native build (-SkipBuild)."
}

if ($StartTensorServer) {
    Write-Host "[5.5/6] Starting tensor_server on port $TensorPort with ${CmaMb} MB CMA..."
    $startCmd = "echo xilinx | sudo -S bash -c 'OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/tensor_server --port $TensorPort --cma-mb $CmaMb > /home/xilinx/llm_infra/tensor_server.log 2>&1 < /dev/null &'; sleep 1.2; cat /home/xilinx/llm_infra/tensor_server.log; ps -ef | grep '[t]ensor_server'; ss -tln | grep ':$TensorPort '"
    ssh $BoardHost $startCmd
    if ($LASTEXITCODE -ne 0) { throw "tensor_server failed to start or is not listening on port $TensorPort" }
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
