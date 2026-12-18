# Heterogeneous GPU + PYNQ-Z2 LLM Inference Infra

基于 RTX 4060 与 PYNQ-Z2 异构协同的大语言模型推理基础设施，北京邮电大学人工智能学院 EDA 技术课程期末大作业工程。

## 1. 代码工程管理规范与目录结构

为了清晰解耦主机端、PYNQ 端软件以及 FPGA 硬件工程，并避免 Vivado 中间编译产物污染 Git 仓库，本项目统一采用如下目录规范：

1. `models/`：存放模型下载与量化导出脚本，以及下载后的模型权重与分词器二进制文件。权重二进制文件由 `.gitignore` 忽略不入库，仅提交脚本与校验说明。
2. `src/`：存放主机 PC 端源码，包含 RTX 4060 预填充与参考推理引擎、异构 PD 分离调度网关、压测基准脚本以及前端实时监控界面。
3. `pynq/fpga/`：独立存放全部 FPGA 硬件相关工程与产物，与电脑端代码严格分离。
   1. `pynq/fpga/hls/`：Vitis HLS C++ 加速核源码与仿真测试台。
   2. `pynq/fpga/rtl/`：Verilog 顶层封装、AXI 接口与 LED 负载指示模块。
   3. `pynq/fpga/constraints/`：板卡引脚与时序约束文件即 XDC 文件。
   4. `pynq/fpga/vivado/`：Vivado Tcl 自动化建工程与综合脚本；临时编译目录 `build/` 被 Git 忽略，保证仓库轻量可复现。
   5. `pynq/fpga/bitstream/`：最终验证通过、可直接部署上板的 `.bit` 与 `.hwh` 硬件镜像产物。
4. `pynq/src/`：存放 PYNQ-Z2 ARM Linux 端的非 FPGA 源码，包含零依赖 C++ 异构解码服务端、AXI DMA 驱动封装以及板卡静态 IP 与部署脚本。
5. `docs/`：设计方案文档、测试日志、性能图表与期末报告素材。

## 2. 局域网固定拓扑

1. 主机有线网口 `以太网`：`192.168.2.1/24`，不设默认网关，保持 Wi-Fi 正常联网。
2. 一号板卡 `pynq1`：`192.168.2.99/24`，SSH 免密登录，解码服务端口 `5000`。
3. 二号板卡 `pynq2`：`192.168.2.100/24`，二阶段接入交换机后启用。

## 3. 一键启动与基准复现

1. 一键烧录比特流、拉起板端 FPGA 解码服务并启动本机监控网页：`powershell -ExecutionPolicy Bypass -File src/start_demo.ps1`，随后访问 `http://127.0.0.1:8000`。
2. 完整硬件加速与并发聚合吞吐压测：`E:/anaconda/envs/mineru/python.exe src/bench/bench_fpga_accel.py`。
3. 重建 FPGA 硬件镜像：先运行 `pynq/fpga/hls/build_hls.ps1`，再运行 `pynq/fpga/vivado/build_vivado.ps1`。

