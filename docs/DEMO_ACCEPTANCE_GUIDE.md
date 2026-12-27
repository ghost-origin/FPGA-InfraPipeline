# 现场验收与实时演示手册

本手册用于三至五分钟内向老师现场展示基于 PYNQ-Z2 开发板 Zynq-7020 芯片的零显卡纯 FPGA 文档版面检测与数学公式识别异构加速系统。

## 1. 上电与一键启动

1. 接通 PYNQ-Z2 开发板电源与千兆网线，确认静态以太网地址 `192.168.2.99` 正常连通。
2. 烧录 100.000 MHz 全功能比特流并启动板端 `tensor_server` 服务，观察日志确认 `arena=100 MB`、端口 `5001` 处于监听状态且板载绿灯 `LD0` 以 1 Hz 闪烁：
   ```powershell
   powershell -ExecutionPolicy Bypass -File pynq/src/scripts/deploy_pynq1.ps1 -SkipBuild -FlashBitstream -StartTensorServer
   ```
3. 启动本地实时验收看板并在浏览器访问 `http://127.0.0.1:8765`：
   ```powershell
   powershell -ExecutionPolicy Bypass -File src/start_demo.ps1
   ```

## 2. 现场核心演示路径

1. **拖拽任意密集公式 PDF 实时解析**：在看板中部拖拽区拖入目标 PDF 文档或选择本地样例，点击绿色按钮启动纯 FPGA 高占空解析，全程独立显卡显存占用与算力负载均为零，左侧显示原文档，右侧实时刷新彩色版面检测框与 LaTeX 公式源码。
2. **命令行同口径完整实测**：如需在终端直接复现单篇文档解析或同芯片双核向量对照验证，执行以下命令：
   ```powershell
   E:/anaconda/envs/mineru/python.exe src/pipeline/fpga_pure_demo.py --pdf samples/02_hamiltonian_nn_16p.pdf --chunk-pages 4 --rtdetr-precision w4 --cpu-threads 6
   E:/anaconda/envs/mineru/python.exe test/bench_unimer_pl_vs_arm.py
   ```
3. **五秒纯硬件算子压测与单元测试**：点击看板黄色按钮或执行以下脚本，现场展示 W4A8 融合直通、半精度网络回传与零连续内存泄漏验证：
   ```powershell
   E:/anaconda/envs/mineru/python.exe test/bench_v6_features.py
   E:/anaconda/envs/mineru/python.exe test/test_fpga_torch.py
   ```

## 3. 现场答辩核心观测点

1. **观察板载四颗绿色指示灯**：`LD0` 为 1 Hz 硬件时钟心跳，`LD1` 在推理期间保持高占空常亮，`LD2` 与 `LD3` 随矩阵核调用高频翻转，直观证实可编程逻辑正在持续执行矩阵计算。
2. **观察实时硬件波形与资源卡片**：独立显卡显存占用为 0 MB，板卡累计占空比快速攀升至 95% 左右，18 页 `pi0.6_origin.pdf` 核心耗时 226.26 秒、219 条公式零乱码且主机版面回退次数为 0。
3. **观察单芯片对比指标**：同芯片 Zynq-7020 上可编程逻辑闭环相对缓存双核 ARM NEON 实现 12.96x 行间加速与 14.16x 行内加速，16 页跨文档复测核心耗时 81.13 秒。
