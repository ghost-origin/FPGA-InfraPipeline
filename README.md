# FPGA-InfraPipeline

基于赛灵思 PYNQ-Z2 开发板 Zynq-7020 片上系统的零独立显卡纯 FPGA 文档版面检测与数学公式识别异构加速系统，同时提供可复用的 PyTorch 外挂加速库 `fpga_torch` 与实时遥测可视化看板。

## 1. 系统核心特性

1. **零显卡与零主机回退双网络同驻**：在单片 XC7Z020 芯片的 100 MB 连续物理内存池中同时驻留 81.28 MB 量化权重，覆盖版面检测 `PP-DocLayoutV2` 的 6 层 RT-DETR 前馈网络及 `HGNetv2 stages.3` 一乘一聚合卷积，以及公式识别 `UniMERNet-small` 的全部 8 层解码器与 50,000 词表 `lm_head` 输出头，全程独立显卡显存占用为 0.0 MB 且主机版面回退次数为 0。
2. **百兆赫兹四通道混合精度计算内核**：Vitis HLS 硬件内核支持 Q8_0 与 W4A8 两种分组量化模式，通过四路 64 位 AXI-HP 端口并行读数、片上 256 段查表激活电路与无除法尾数倒数上界量化机制，在 100.000 MHz 主频下实现零时序违例收敛。
3. **板端闭环连续批处理与双槽深层重叠**：板端 `tensor_server` 实现仅头尾两次网络通信的 8 层闭环公式解码器，结合对称拆分交叉注意力双槽乒乓调度、按需动态增长紧凑键值缓存以及 ARM NEON 向量化核，在 `pi0.6_origin.pdf` 十八页实测中将核心执行耗时由初始逐层调用的 702.22 s 压降至 226.26 s，整机板端占空比达 95.3%，同芯片相对缓存双核 ARM NEON 实现 12.96x 至 14.16x 实测加速。
4. **轻量 PyTorch 外挂加速库 `fpga_torch`**：提供 `FpgaDevice`、`FpgaLinear`、`FusedFFN`、`FusedMLP`、`CompactSubgraph`、`FpgaLayerNorm`、`FpgaConv2d` 以及自动图替换接口 `offload_module` 与 `offload_conv2d`。

## 2. 仓库目录结构

1. `pynq/fpga/`：存放 FPGA 硬件源码、约束与交付比特流，包含 `hls/` 内 Vitis HLS 加速核源码与仿真台、`rtl/` 内 LED 指示模块、`constraints/` 内引脚约束、`vivado/` 内综合脚本，以及 `bitstream/` 内锁版 `q8_gemv_4hp.bit`、`q8_gemv_4hp.hwh` 与时序资源报告。
2. `pynq/src/`：存放板端 ARM Linux C++ 驱动与解码引擎及部署脚本，包含 `cpp_engine/` 与 `scripts/` 两个子目录。
3. `src/fpga_torch/`：主机侧 PyTorch 外挂加速库，包含 `client.py`、`nn.py`、`offload.py`、`quant.py`、`functional.py` 与 `exceptions.py`。
4. `src/pipeline/`：纯 FPGA 文档解析主流水线 `fpga_pure_demo.py`、板端闭环调度器 `fpga_onboard_unimer.py`、标注渲染 `fpga_demo_render.py`、权重打包 `export_unimer_decoder_bin.py` 与实时看板 `live_demo_dashboard.py`、`live_demo_ui.html`、`live_trace_recorder.py`。
5. `test/`：统一存放单元测试与全部实机基准脚本，包括 `test_fpga_torch.py`、`bench_v6_features.py`、`bench_unimer_pl_vs_arm.py` 与 `bench_git_evolution_pi06.py`。
6. `docs/`：仅保留核心展示文档 [EDA_FINAL_REPORT.md](docs/EDA_FINAL_REPORT.md) 及其配图与 [DEMO_ACCEPTANCE_GUIDE.md](docs/DEMO_ACCEPTANCE_GUIDE.md)；原始 CSV、JSON 轨迹、Word 成品与 MATLAB 绘图脚本均已通过 `.gitignore` 隔离于本地。

## 3. 快速部署与复现

1. 部署并启动 PYNQ-Z2 板端加速服务，板卡固定以太网地址为 `192.168.2.99` 且服务监听端口 `5001`：
   ```powershell
   powershell -ExecutionPolicy Bypass -File pynq/src/scripts/deploy_pynq1.ps1 -FlashBitstream -StartTensorServer
   ```
2. 启动实时遥测看板并在浏览器访问 `http://127.0.0.1:8765`：
   ```powershell
   powershell -ExecutionPolicy Bypass -File src/start_demo.ps1
   ```
3. 运行 `fpga_torch` 算子单元测试、同芯片等价验证与硬件算子压测：
   ```powershell
   E:/anaconda/envs/mineru/python.exe test/test_fpga_torch.py
   E:/anaconda/envs/mineru/python.exe test/bench_unimer_pl_vs_arm.py
   E:/anaconda/envs/mineru/python.exe test/bench_v6_features.py
   ```
4. 如需从源码重建硬件比特流，依次执行 `pynq/fpga/hls/build_hls.ps1` 与 `pynq/fpga/vivado/build_vivado.ps1`。
