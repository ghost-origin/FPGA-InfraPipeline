# Heterogeneous GPU + PYNQ-Z2 LLM Inference Infra

基于 RTX 4060 与 PYNQ-Z2 异构协同的大语言模型推理基础设施，北京邮电大学人工智能学院 EDA 技术课程期末大作业工程。

## 1. 目录结构

1. `docs/`：总体方案文档、架构设计、实测数据与期末报告素材。
2. `hw/hls/`：Vitis HLS 量化矩阵乘向量加速核源码与测试台。
3. `hw/rtl/`：Verilog 顶层封装、AXI 接口逻辑与板载状态指示模块。
4. `hw/vivado/`：Vivado 2026.1 Tcl 自动化建工程与比特流综合脚本。
5. `hw/bitstream/`：最终验证通过并部署上板的 `.bit` 与 `.hwh` 硬件镜像。
6. `board/cpp_engine/`：PYNQ-Z2 ARM 端零依赖 C++ 解码服务与 AXI-DMA 驱动。
7. `board/scripts/`：板卡静态 IP 固化、环境检测与单板基准测试脚本。
8. `host/gateway/`：RTX 4060 主机端 Prefill 引擎与异构 PD 分离调度网关。
9. `host/bench/`：纯 GPU、单板协同与双板扩展的 TPS、TTFT 与尾延迟压测脚本。
10. `host/ui/`：实时推理演示与硬件指标监控前端界面。

## 2. 局域网固定拓扑规划

1. 主机有线网口 `以太网`：`192.168.2.1/24`，不配置默认网关，保持主机 Wi-Fi 独立联网。
2. 一号 PYNQ-Z2 节点：`192.168.2.99/24`，默认 SSH 用户 `xilinx`，作为第一阶段主力解码加速节点。
3. 二号 PYNQ-Z2 节点：`192.168.2.100/24`，第二阶段接入千兆交换机后启用，用于双板并发扩容或流水线并行。
