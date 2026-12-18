param(
    [string]$BoardHost = "pynq1",
    [double]$FclkMhz = 111.1,
    [int]$GatewayPort = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

Write-Host "[1/3] Flashing q8_gemv_4hp.bit onto $BoardHost at ${FclkMhz} MHz..."
ssh $BoardHost "echo xilinx | sudo -S killall -9 decode_server 2>/dev/null || true; sleep 0.3; echo xilinx | sudo -S python3 /home/xilinx/llm_infra/scripts/load_bitstream.py /home/xilinx/llm_infra/bitstream/q8_gemv_4hp.bit ${FclkMhz}"

Write-Host "[2/3] Launching C++ FPGA Decode Server on ${BoardHost}:5000..."
ssh $BoardHost "echo xilinx | sudo -S bash -c 'OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/decode_server --fp32 /home/xilinx/llm_infra/models/tinystories15m/stories15M.bin --q8 /home/xilinx/llm_infra/models/tinystories15m/stories15M_q80.bin --port 5000 --fpga > /home/xilinx/llm_infra/server.log 2>&1 < /dev/null &'; sleep 4; cat /home/xilinx/llm_infra/server.log"

Write-Host "[3/3] Starting Host RTX 4060 + PYNQ-Z2 Gateway on http://127.0.0.1:${GatewayPort} ..."
Set-Location $RepoRoot
& "E:\anaconda\envs\mineru\python.exe" -m uvicorn src.gateway.app:app --host 127.0.0.1 --port $GatewayPort
