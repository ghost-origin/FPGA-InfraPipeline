param(
    [string]$BoardHost = "pynq1",
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")

Write-Host "[1/4] Preparing remote directories on $BoardHost..."
ssh $BoardHost "mkdir -p ~/llm_infra/src ~/llm_infra/models/tinystories15m ~/llm_infra/bin"

Write-Host "[2/4] Uploading C++ decode server source..."
scp (Join-Path $RepoRoot "pynq\src\cpp_engine\Makefile") `
    (Join-Path $RepoRoot "pynq\src\cpp_engine\protocol.hpp") `
    (Join-Path $RepoRoot "pynq\src\cpp_engine\gemv_backend.hpp") `
    (Join-Path $RepoRoot "pynq\src\cpp_engine\fpga_gemv_driver.hpp") `
    (Join-Path $RepoRoot "pynq\src\cpp_engine\llama_engine.hpp") `
    (Join-Path $RepoRoot "pynq\src\cpp_engine\decode_server.cpp") `
    "${BoardHost}:~/llm_infra/src/"

if (-not $SkipModels) {
    Write-Host "[3/4] Uploading TinyStories-15M FP32 + Q8_0 weights..."
    scp (Join-Path $RepoRoot "models\tinystories15m\stories15M.bin") `
        (Join-Path $RepoRoot "models\tinystories15m\stories15M_q80.bin") `
        "${BoardHost}:~/llm_infra/models/tinystories15m/"
}

Write-Host "[4/4] Building decode_server natively with ARMv7 NEON + OpenMP..."
ssh $BoardHost "pkill -x decode_server 2>/dev/null || true; sleep 0.2; cd ~/llm_infra/src && sed -i 's/\r$//' Makefile *.hpp *.cpp && make clean && make -j2 && install -m 755 decode_server ~/llm_infra/bin/decode_server && ls -lh ~/llm_infra/bin/decode_server"
Write-Host "[DONE] Deployed decode_server to $BoardHost."
