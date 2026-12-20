# EDA 技术期末大作业报告初稿

**题目**：基于 PYNQ-Z2 FPGA 与消费级 GPU 异构协同的大模型及 MinerU 流水推理加速系统设计

**平台**：Xilinx Zynq-7020 PYNQ-Z2 开发板、NVIDIA RTX 4060 Laptop 8 GB 显卡、千兆以太网互联

**版本状态**：初稿第一版，完整收录全部 90 页三基线对照及调度优化后 `99.6%` 零气泡流水实测数据

## 目录

1. 第一章 实验目的
2. 第二章 实验内容和原理
   1. 2.1 实验内容
   2. 2.2 实验原理
3. 第三章 系统架构与程序框图
   1. 3.1 总体异构协同系统架构框图
   2. 3.2 PL 第四版双精度硬件数据流框图
   3. 3.3 MinerU 三级异构并行流水时序框图
4. 第四章 源程序与核心模块逻辑解释
   1. 4.1 PL 第四版加速核顶层模块 `q8_gemv_accel`
   2. 4.2 PL 硬件运行状态监测模块 `gemv_activity_led`
   3. 4.3 PS 端零拷贝驱动与第六版张量服务模块
   4. 4.4 主机侧算子库 `fpga_torch` 与 MinerU 异构流水调度模块
5. 第五章 测试用例、测试目的与实测结果
   1. 5.1 硬件综合时序与片上资源验证
   2. 5.2 同板语言模型端到端解码验证
   3. 5.3 第六版算子库与板端特性专项验证
   4. 5.4 MinerU 全量 90 页三基线对照与 Slack Time 归因验证
6. 第六章 实验中遇到的问题和解决办法

## 第一章 实验目的

1. 掌握 Xilinx Zynq-7020 异构片上系统的软硬件协同开发全流程，深入理解处理器端 PS 与可编程逻辑端 PL 之间基于 AXI-Lite 控制总线与四路 64 位高性能 AXI-HP 数据总线的高带宽交互机制。
2. 针对大语言模型解码与多模态文档解析中普遍存在的访存带宽瓶颈，设计并实现支持对称分组 INT8 与 W4A8 双精度权重复用、片上激活查找表以及流式重定量的专用 FPGA 硬件加速核，并在 100.000 MHz 时钟下达成零时序违例收敛。
3. 解决消费级 8 GB 显卡在运行 MinerU 多模态文档解析系统时面临的显存逼近红线与跨阶段串行空转难题，构建基于千兆以太网、连续物理内存 CMA 与双槽乒乓缓冲的通用 PyTorch 硬件卸载库 `fpga_torch`。
4. 基于关键路径法 CPM 设计显卡、主机处理器与 FPGA 三端异构并行流水线，并通过原始串行脚本、纯 CPU 并行流水与 FPGA 并行流水三基线严格对照，实证检验 FPGA 协处理器在端到端提速、显存安全、主机资源卸载与后续 GPU 压缩潜能释放上的核心价值。
5. 熟悉高层次综合 Vitis HLS、手写 Verilog RTL、Vivado 综合布局布线、嵌入式 ARM NEON 向量化及自动化软硬件回归验证流程，形成工程级可复现的端到端系统作品。

## 第二章 实验内容和原理

### 2.1 实验内容

本作品以一块基于 Xilinx `xc7z020clg400-1` 芯片的 PYNQ-Z2 开发板与一台配备 NVIDIA RTX 4060 Laptop 8 GB 显卡及 Intel i9-13980HX 处理器的主机作为异构实验平台，通过千兆以太网互联，自底向上完成五层全栈设计与实机验证：

1. 可编程逻辑端 PL 第四版加速核：基于 Vitis HLS 与手写 Verilog RTL 设计四通道 64 位 AXI-HP 权重复用加速核 `q8_gemv_accel` 与板载 LED 实时状态指示模块 `gemv_activity_led`，支持 Q8_0 与 W4A8 双精度权重、最大 4 路批量权重复用、片上偏置叠加、片上 ReLU、GELU 与 SiLU 激活以及流式组 32 Q8_0 输出重定量。
2. 处理器端 PS 第六版嵌入式运行时：在双核 ARM Cortex-A9 Linux 平台上采用 C++17、ARM NEON 向量指令集与 OpenMP 实现零拷贝 CMA 驱动 `FpgaGemvDriver`、紧凑子图引擎 `CompactGraphEngine` 与持久连接张量服务 `tensor_server`。
3. 主机侧通用 PyTorch 加速库 `fpga_torch 0.7.0`：封装二进制张量协议、向量化量化打包、无感知模型替换接口 `offload_module`、`FusedFFN` 与 `CompactSubgraph`，支持断线自动熔断回退 CPU FP32 及独立主机流水线子包 `fpga_torch.pipeline`。
4. 独立语言模型全流程解码验证：在单块 PYNQ-Z2 上部署 `TinyStories-15M` 完整自回归解码与逐层流式预填充解码拆分协同，作为同板纯硬件算力标尺。
5. MinerU 多模态文档解析三基线异构并行流水系统：在 90 页四篇真实工程与学术 PDF 测试集上构建并实测原始串行、纯主机 CPU 并行与单卡 FPGA 第六版并行三组对照，全面量化端到端速度、显存安全、主机内存负载与非关键路径 `slack time`。

### 2.2 实验原理

#### 2.2.1 MinerU 多模态文档解析系统及其计算瓶颈

MinerU 是一套面向科研文献、工程手册与扫描文档的高精度开源 PDF 转结构化 Markdown 解析引擎。与传统仅抽取文本流的 PDF 工具不同，MinerU 必须同时识别双栏复杂版面、跨页表格、嵌入式插图以及高密度行内与行间 LaTeX 数学公式，其混合解析管线由六个顺序阶段串联构成：

1. 阶段 S0 为文档光栅化渲染：利用 `pypdfium2` 在主机 CPU 上按分块将 PDF 矢量页渲染为高分辨率位图图像。
2. 阶段 S1 为视觉语言大模型主干推理：在 GPU 上运行基于 TurboMind 引擎的视觉语言大模型 VLM，负责整页语义结构理解、正文抽取与块级区域定位。
3. 阶段 S2 为版面与阅读顺序细化：运行 `PP-DocLayoutV2` 检测器及其 39 层 Transformer 阅读顺序网络，精确定位行内公式区域并掩蔽图表与行间公式。
4. 阶段 S3 为数学公式识别 MFR：运行 `UniMERNet-small` 编解码器，其 8 层 Transformer 解码器以自回归方式将公式图像逐词元解码为 LaTeX 源码，该解码器包含 80 个线性投影层与 8 个融合前馈网络 FFN。
5. 阶段 S4 为文字检测与识别 OCR：运行 PaddleOCR 检测与识别子模型，补全插图题注与扫描文字块。
6. 阶段 S5 与 S6 为结构合并与排版渲染：将全部识别框回填至统一中间 JSON 并渲染最终 Markdown 文档。

在 8 GB 消费级显卡上，原始 MinerU 存在显存触顶与串行空转两类结构性瓶颈：

1. 显存容量触顶瓶颈：VLM 权重、KV 缓存与 S2 至 S4 侧车模型全部驻留于 8188 MB 显卡内，90 页实测显存峰值高达 `8179.6 MB` 达到 `99.9%` 红线，在 Windows WDDM 机制下极易触发系统内存换页。
2. 串行空转与纯 CPU 卸载失效瓶颈：原始脚本按分块顺序等待 S0 与 S2 至 S5，使主力 VLM 占空比仅有 `84.7%`；若不使用 FPGA 而将侧车迁至纯 CPU 并行，虽然可释放显存，但主机处理器吞吐远低于 GPU 出图速率，会迅速顶满队列引发长达百秒级的反压饿死。

#### 2.2.2 对称分组低比特量化原理 Q8_0 与 W4A8

语言模型解码与 Transformer 前馈层的小批量推理属于典型的访存密集型负载，每完成一次矩阵向量乘法 $y = W x + b$ 都需要从片外 DDR3 完整读取一次权重矩阵 $W \in \mathbb{R}^{d \times n}$。PYNQ-Z2 搭载的 16 位 525 MHz DDR3 内存理论峰值带宽约为 `2.10 GB/s`，若直接采用 32 位浮点权重存储，访存开销将成为绝对性能天花板。因此本系统采用分组长度 $G = 32$ 的对称分组量化格式，实现高保真压缩与整型乘加硬件映射：

1. Q8_0 权重量化与激活量化：将每行维度为 $n$ 的向量划分为 $n/32$ 个连续分组，对第 $g$ 组元素 $v_g \in \mathbb{R}^{32}$ 计算最大绝对值并确定 32 位浮点缩放因子 $s_g = \max |v_g| / 127$，再将每个元素映射为闭区间 $[-127, 127]$ 内的 8 位有符号整数 $q_{g,k} = \mathrm{clip}(\mathrm{round}(v_{g,k} / s_g), -127, 127)$。每 32 个元素仅占 36 字节，相较 FP32 压缩 3.56 倍。
2. W4A8 混合精度权重量化：面向更高带宽需求的 FFN 大矩阵，保持输入激活为 Q8_0 格式以维持动态范围，同时将权重压缩为 4 位有符号整数 $w_{g,k} \in [-7, 7]$ 与 16 位 BF16 缩放因子 $s^{(w)}_g$。每两个 4 位权重拼装为 1 字节，每 4 个 BF16 缩放因子拼装为一个 64 位字，每 32 个权重仅占 18 字节，相较 Q8_0 再减半 50% 的 DDR3 带宽与 CMA 容量需求。
3. 分组整型点积规约公式：矩阵第 $r$ 行与输入向量 $x$ 的内积可精确分解为组内整型乘加与组间缩放乘加之和，即

$$y_r = b_r + \sum_{g=0}^{n/32 - 1} \left( s^{(w)}_{r,g} \cdot s^{(x)}_g \right) \sum_{k=0}^{31} q^{(w)}_{r,g,k} \cdot q^{(x)}_{g,k}$$

该分解将绝大部分乘加运算转化为廉价的 `INT8 x INT8` 或 `INT4 x INT8` 整型点积，每 32 个元素仅需一次浮点缩放乘法，完美契合 Zynq-7020 片上 220 个 DSP48E1 硬核资源。

#### 2.2.3 Zynq-7020 四通道 AXI-HP 权重复用与片上硬件融合原理

为将 PYNQ-Z2 的片外访存带宽与片上逻辑潜能压榨至极致，本系统在第四版加速核中融合了四项核心微架构原理：

1. 四通道并行分条与无气泡四级数据流：将输出行维度 $d$ 均分为 4 个连续条带并绑定至 Zynq-7020 全部 4 个 64 位高性能从接口 `S_AXI_HP0` 至 `S_AXI_HP3`。核内构建跨行 `DATAFLOW` 四级流水，依次完成权重长突发流读取、组内整型点积、定点缩放累加与后处理写回，持续发起 256 拍连续 AXI 突发传输，彻底消除行间重启气泡，实测物理读带宽达到 DDR3 理论上限的 `89.0%`。
2. 4 路批量片上权重复用：在计算启动前将最多 $B = 4$ 个样本的量化输入 `xq` 与缩放因子 `xs` 一次性预装入片上双口 BRAM。随后每从 DDR3 读取 1 次权重行，片上阵列同时驱动 4 路激活并行乘加，使单次访存产生 4 倍计算吞吐，结合 W4A8 压缩后等效 Q8 复用带宽实测达到 `12.29 GB/s`。
3. 单周期定点数累加与片上 256 项 PWL 激活查找表：以单周期 `ap_fixed<36, 16>` 定点累加器替代高延迟浮点加法反馈回路，确保内层循环达成严格 `II = 1`；在写回级内置 256 项分段线性查找表直接完成片上偏置叠加、ReLU、GELU 与 SiLU 非线性激活，消除软件后处理开销。
4. 流式片上 `out_q8` 硬件直通与片上 Argmax：在 FFN 两层连续矩阵乘之间启用 `out_q8` 标志位，由 PL 直接按 32 维分组计算最大绝对值与 Q8_0 量化打包后写入输出缓冲，省去中间层的 FP32 回写与 PS 端 CPU 重定量；在词表投影层启用 `argmax_only` 跳过 128 KB 浮点 logits 写回，由片上直接归并四通道最大索引。

#### 2.2.4 连续物理内存 CMA 与双槽乒乓零拷贝机制

Zynq-7020 的 PS 与 PL 共享 512 MB 板载 DDR3 物理内存，但 Linux 虚拟地址空间不连续且 ARM Cortex-A9 带有 L1 与 L2 数据缓存。为实现零拷贝高频调用，板端运行时通过 `libxlnk_cma` 预分配四块物理地址连续的 CMA 内存池：

1. 非缓存权重池 `w_pool_` 容量 100 MB 与非缓存偏置池 `bias_pool_` 容量 2 MB：权重与偏置在模型加载期按 4 通道 64 位对齐一次排布写入并执行 `dsb sy` 内存屏障，推理期间全程常驻 DDR3 零拷贝直读。
2. 双槽非缓存输入池 `x_buf_` 容量 64 KB：划分为槽位 0 与槽位 1 各 32 KB，支持按 64 位严格线性顺序写入以最大化写合并突发。
3. 双槽独立页对齐缓存输出池 `y_buf_[0]` 与 `y_buf_[1]`：分别独立分配并按 4 KB 页边界对齐，硬件写回完成后对对应槽位精准执行 `cma_invalidate_cache`，确保双槽乒乓重叠上一分块 ARM NEON 解交织与下一分块 PL DMA 计算时缓存严格一致。

#### 2.2.5 千兆以太网二进制张量协议与主机算子库抽象

上位机与 PYNQ-Z2 之间采用基于千兆以太网 TCP 长连接的极简二进制张量协议，关闭 Nagle 算法即开启 `TCP_NODELAY`，并在第六版协议中达成全向后兼容升级：

1. 定长 24 字节请求头 `TensorReqHeader` 包含魔数 `0x46504741`、指令码 `cmd` 及四个 32 位参数，完整支持权重加载 `TCMD_LOAD_WEIGHT`、融合图注册 `TCMD_REGISTER_GRAPH`、持久化图执行 `TCMD_EXEC_REG_GRAPH`、16 维对齐紧凑子图 `TCMD_EXEC_COMPACT_GRAPH` 以及能力探测 `TCMD_QUERY_CAPS`。
2. 零拷贝与零拆包通信：主机侧在载荷不大于 256 KB 时将请求头与张量数据合并至单一复用缓冲区一次 `sendall`，板端使用 `sendmsg` 合并 16 字节响应头与输出数据一次回传，主机接收侧通过 `recv_into` 直接写入 PyTorch 目标张量底层存储。
3. 融合 NEON 无分支半精度回传：针对 Zynq-7020 Cortex-A9 缺乏硬件 FP16 指令的特性，板端在解交织写出阶段内联 12 条 NEONv1 无分支整数位运算直接产出 IEEE FP16，在不增加内存二次扫描的前提下将大输出块网络流量减半。
4. 主机侧透明算子库 `fpga_torch 0.7.0`：通过 `offload_module` 自动扫描任意 PyTorch 网络并将目标 `nn.Linear`、成对 FFN 或残差层归一化块无缝替换为 `FusedFFN` 与 `CompactSubgraph`，超过单卡最优批阈值时自动切换至主机 CPU 回退副本且不在 GPU 滞留任何冗余权重，遇到板卡掉线时一键触发熔断回退 CPU FP32 保障任务零中断。

#### 2.2.6 关键路径法 CPM 异构并行流水与 Slack Time 模型

针对 MinerU 六阶段混合计算图，系统首先通过解耦 S3 公式识别与 S4 文字识别对版面框的虚假数据依赖，将串行执行重构为三级异步生产者消费者流水线：

1. 预取级由独立后台线程执行 S0 PDF 光栅化，输出送入有界队列 `q0`。
2. 主干关键路径级由主线程独占执行 S1 GPU TurboMind VLM，结果送入有界队列 `q1`。
3. 异构侧车级由后台线程与单卡 PYNQ-Z2 协同完成 S2 版面、S3 融合 FFN 硬件卸载、S4 OCR 以及 S5 与 S6 文档排版，并在多文档调度时采用 Johnson 流水车间排序优先运行侧车重负载文档、末尾安排纯 VLM 扫描文档吸收尾部延迟。

定义全局非关键路径时间余量即 `Slack Time` 为 VLM 累计耗时与侧车累计耗时之差：

$$\mathrm{Slack\ Time} = T_{\mathrm{VLM}} - \left( T_{\mathrm{S2}} + T_{\mathrm{S3}} + T_{\mathrm{S4}} + T_{\mathrm{S5}} \right)$$

当 $\mathrm{Slack\ Time} > 0$ 且各局部不触发队列反压时，侧车与 FPGA 计算完全被隐藏在 VLM 并发阴影中，整机执行时间收敛至 $T_{\mathrm{VLM}}$；反之若纯 CPU 侧车令 $\mathrm{Slack\ Time} \ll 0$，队列反压将迫使 GPU 长期空转并锁死端到端性能。FPGA 将卸载算子耗时压缩得越短，非关键路径 `Slack Time` 越充裕，未来针对主干 GPU VLM 做量化与合批优化所释放的端到端加速空间就越大。

## 第三章 系统架构与程序框图

### 3.1 总体异构协同系统架构框图

本系统采用上位机 GPU 与 CPU 主控加千兆以太网加 PYNQ-Z2 嵌入式异构片上系统的三端协同架构，总体硬件与软件分层连接关系如图 3-1 所示。

```mermaid
flowchart LR
    subgraph Host["上位机节点 RTX 4060 8GB + i9-13980HX"]
        direction TB
        App["MinerU CPM 三级异构流水调度器"]
        GPU["RTX 4060 GPU\nTurboMind VLM + 轻量检测"]
        Lib["fpga_torch 0.7.0 算子库\n零拷贝量化 + 熔断回退"]
        App --> GPU
        App --> Lib
    end

    ETH["千兆以太网 TCP\n第六版 24B 定长二进制协议"]

    subgraph Board["PYNQ-Z2 Zynq-7020 开发板"]
        direction TB
        PS["PS 双核 ARM Cortex-A9\ntensor_server v6 + 双核 NEON/OpenMP"]
        CMA["512 MB DDR3 连续物理内存池\n100MB 权重 + 2MB 偏置 + 双槽输入输出"]
        AXI["AXI-Lite 控制 0x43C00000\n4 路 64位 AXI-HP0 至 HP3"]
        PL["PL 第四版脉动加速核 q8_gemv_accel\n100 MHz + Q8/W4A8 + LUT 激活 + out_q8"]
        LED["手写 Verilog 状态指示\ngemv_activity_led LD0 至 LD3"]
        PS <--> CMA
        PS --> AXI
        CMA <--> AXI
        AXI <--> PL
        PL --> LED
    end

    Lib <--> ETH
    ETH <--> PS
```

图 3-1 总体异构协同系统架构框图

### 3.2 PL 第四版双精度硬件数据流框图

可编程逻辑端 `q8_gemv_accel` 在单核内并行部署 4 条完全对称的处理通道，分别挂接 `S_AXI_HP0` 至 `S_AXI_HP3`。计算开始前由 `load_input_and_bias` 将最多 4 路激活与偏置预加载至片上双口 BRAM，随后 4 通道同步启动零气泡四级 `DATAFLOW` 流水，结构如图 3-2 所示。

```mermaid
flowchart LR
    XIN["x_in 与 bias_in\nAXI-HP0 预加载"] --> BRAM["片上双口 BRAM\n4 路激活 xq/xs + 偏置"]
    WCH["w0..w3 四路权重条带\nAXI-HP0..HP3 256拍突发"] --> S1["第一级 权重流读取\nQ8_0 与 W4A8 解包"]
    BRAM --> S2
    S1 --> S2["第二级 4路批量点积\n32路 INT8/INT4 x INT8"]
    S2 --> S3["第三级 定点规约\nap_fixed 单周期累加 + 偏置"]
    S3 --> S4["第四级 片上融合输出\n256项 PWL GELU/SiLU + out_q8/Argmax"]
    S4 --> YCH["y0..y3 四路回写 DDR3\n或寄存器输出 best_idx0..3"]
```

图 3-2 PL 第四版双精度硬件数据流框图

### 3.3 MinerU 三级异构并行流水时序框图

MinerU 异构并行流水通过有界队列 `q0` 与扩容至 8 的 `q1` 解耦文档渲染、VLM 推理与侧车后处理，结合单卡 PYNQ-Z2 硬件卸载与文档级显存门控实现三端重叠执行，结构如图 3-3 所示。

```mermaid
flowchart LR
    PDF["多篇 PDF 队列\nJohnson 流水排序"] --> S0["后台线程 S0\nPDF 光栅化渲染"]
    S0 --> Q0["队列 q0\n容量 2"]
    Q0 --> S1["主线程 S1\nRTX 4060 TurboMind VLM"]
    S1 --> Q1["队列 q1\n容量 8"]
    Q1 --> SC["后台侧车线程\n安全默认流 + 阈值门控清缓存"]
    SC --> S2["S2 版面与阅读顺序\nPP-DocLayoutV2"]
    S2 --> S3["S3 数学公式识别\nUniMERNet 解码器"]
    S3 <--> FPGA["PYNQ-Z2 第六版\nW4A8 FusedFFN 硬件卸载"]
    S3 --> S4["S4 文字识别\nPaddleOCR"]
    S4 --> S56["S5 与 S6\nJSON 合并与 Markdown 渲染"]
```

图 3-3 MinerU 三级异构并行流水时序框图

## 第四章 源程序与核心模块逻辑解释

本章对应仓库完整受控源码，精选四个核心软硬件模块的关键代码并逐一说明其工作逻辑与接口定义。

### 4.1 PL 第四版加速核顶层模块 `q8_gemv_accel`

#### 4.1.1 核心接口与存储绑定代码

源文件位于 `pynq/fpga/hls/q8_gemv_accel.hpp` 与 `pynq/fpga/hls/q8_gemv_accel.cpp`，顶层接口与片上存储绑定核心片段如下：

```cpp
extern "C" void q8_gemv_accel(
    const ap_uint<64>* x_in, const ap_uint<64>* bias_in,
    const ap_uint<64>* w0, const ap_uint<64>* w1,
    const ap_uint<64>* w2, const ap_uint<64>* w3,
    ap_uint<64>* y0, ap_uint<64>* y1, ap_uint<64>* y2, ap_uint<64>* y3,
    int n, int rows_per_ch, int batch_size, int act_mode, int flags,
    int* best_idx0, int* best_idx1, int* best_idx2, int* best_idx3
) {
#pragma HLS INTERFACE m_axi port=w0 bundle=gmem0 offset=slave max_read_burst_length=256 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w1 bundle=gmem1 offset=slave max_read_burst_length=256 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w2 bundle=gmem2 offset=slave max_read_burst_length=256 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w3 bundle=gmem3 offset=slave max_read_burst_length=256 num_read_outstanding=8
#pragma HLS INTERFACE s_axilite port=return bundle=control
    float xs0[MAX_BATCH][MAX_GROUPS];
#pragma HLS ARRAY_PARTITION variable=xs0 dim=1 complete
#pragma HLS BIND_STORAGE variable=xs0 type=ram_2p impl=bram
    ap_uint<128> xq0[MAX_BATCH][MAX_W_WORDS / 2];
#pragma HLS ARRAY_PARTITION variable=xq0 dim=1 complete
#pragma HLS BIND_STORAGE variable=xq0 type=ram_2p impl=bram
    const int w4_mode  = (flags & 1);
    const int has_bias = ((flags >> 1) & 1);
    const int out_q8   = ((flags >> 2) & 1) && (act_mode != 2) && ((rows_per_ch & 31) == 0);
    load_input_and_bias(x_in, bias_in, ...);
    compute_all_channels(w0, w1, w2, w3, y0, y1, y2, y3, ...);
    *best_idx0 = merge_4ch_best(rows_per_ch, br00, bv00, br10, bv10, br20, bv20, br30, bv30);
}
```

#### 4.1.2 工作逻辑解释

1. 启动解析阶段：核收到 AXI-Lite 启动信号后解析 `flags` 位域，确定权重格式为 Q8_0 或 W4A8、是否叠加片上偏置及是否开启组 32 流式输出重定量 `out_q8`。
2. 激活预装阶段：`load_input_and_bias` 将最多 4 路激活加载至四份片上双口 BRAM，并对批量维完全分区，保障每拍 4 路并行读取零端口冲突。
3. 四通道流式并行阶段：`compute_all_channels` 驱动四个对称数据流通道，按 256 拍突发流式读权重并完成 32 路整型点积、`ap_fixed<36, 16>` 单周期累加、偏置及 256 项 PWL LUT 激活，按模式写回 DDR3 或归并输出四路最大索引。

#### 4.1.3 模块接口与参数内容解释

1. 数据端口 `w0` 至 `w3` 与 `y0` 至 `y3` 分别绑定四个独立 AXI Master 组，在 Vivado 中一一直连 Zynq PS 的 `S_AXI_HP0` 至 `S_AXI_HP3`，实现四路并行无竞争访存。
2. 控制寄存器位于基地址 `0x43C00000`，其中 `n` 为 32 对齐输入宽上限 5120，`rows_per_ch` 为单通道行数，`batch_size` 取 1 至 4，`act_mode` 支持线性、ReLU、Argmax、GELU 与 SiLU 五种模式。

### 4.2 PL 硬件运行状态监测模块 `gemv_activity_led`

#### 4.2.1 手写 Verilog RTL 源码

源文件位于 `pynq/fpga/rtl/gemv_activity_led.v`，完整可综合 RTL 代码如下：

```verilog
`timescale 1ns / 1ps
module gemv_activity_led #(
    parameter integer CLK_FREQ_HZ = 100_000_000
)(
    input  wire       aclk,
    input  wire       aresetn,
    input  wire       kernel_irq,
    output wire [3:0] led
);
    localparam integer HALF_SEC = CLK_FREQ_HZ / 2;
    localparam integer STRETCH_CYCLES = (CLK_FREQ_HZ / 100) * 15;
    reg [26:0] hb_cnt;
    reg        hb_led;
    reg [24:0] act_stretch;
    reg        irq_prev;
    reg [4:0]  call_cnt;

    always @(posedge aclk) begin
        if (!aresetn) begin
            hb_cnt <= 27'd0; hb_led <= 1'b0;
            act_stretch <= 25'd0; irq_prev <= 1'b0; call_cnt <= 5'd0;
        end else begin
            if (hb_cnt >= HALF_SEC - 1) begin
                hb_cnt <= 27'd0; hb_led <= ~hb_led;
            end else begin
                hb_cnt <= hb_cnt + 27'd1;
            end
            irq_prev <= kernel_irq;
            if (kernel_irq && !irq_prev) begin
                act_stretch <= STRETCH_CYCLES;
                call_cnt    <= call_cnt + 5'd1;
            end else if (act_stretch != 25'd0) begin
                act_stretch <= act_stretch - 25'd1;
            end
        end
    end

    assign led[0] = hb_led;
    assign led[1] = (act_stretch != 25'd0);
    assign led[2] = call_cnt[0];
    assign led[3] = call_cnt[4];
endmodule
```

#### 4.2.2 工作逻辑解释

1. 时钟心跳分频逻辑：在 100 MHz 主时钟 `aclk` 下通过 27 位计数器每计数 50,000,000 拍翻转一次 `hb_led`，在板载指示灯 LD0 上形成稳定的 1 Hz 心跳闪烁，直观确认比特流烧录成功且 PL 时钟树正常工作。
2. 硬件中断上升沿检测与脉宽展宽逻辑：利用单拍寄存 `irq_prev` 捕获 `q8_gemv_accel` 完成中断 `kernel_irq` 的上升沿。由于单次矩阵运算仅耗时百微秒至毫秒级，人眼无法分辨微秒级脉冲，因此模块将每次上升沿展宽为 150 ms 有效高电平点亮 LD1，同时令 5 位调用计数器 `call_cnt` 加 1。

#### 4.2.3 端口与物理约束内容解释

1. 物理引脚绑定位于 `pynq/fpga/constraints/pynq_z2.xdc`，将 `led[0]` 至 `led[3]` 绑定至 PYNQ-Z2 板载四颗绿色指示灯管脚。
2. `led[2]` 与 `led[3]` 分别输出 `call_cnt[0]` 与 `call_cnt[4]`，用于实时观察单次推理调用与每 16 次核调用的硬件吞吐节拍，为实机答辩演示提供可观测硬件证据。

### 4.3 PS 端零拷贝驱动与第六版张量服务模块

#### 4.3.1 核心顺序写与 NEON 无分支半精度代码

源文件位于 `pynq/src/cpp_engine/fpga_gemv_driver.hpp` 与 `pynq/src/cpp_engine/tensor_server.cpp`，第六版核心优化片段如下：

```cpp
// 按样本行 64 位顺序回填 out_q8 输出至非缓存输入槽位
void stage_q8_output_to_x_slot(int y_slot, int x_slot, int d, int batch_size) {
    const int num_grps_ch = d >> 7, s_words = d >> 6, x_stride = s_words + (d >> 3);
    const size_t y_ch_words = static_cast<size_t>(num_grps_ch) * batch_size * 5u;
    const uint64_t* y_base = reinterpret_cast<const uint64_t*>(y_slot_ptr(y_slot));
    uint64_t* x_base = x_slot_ptr(x_slot);
    for (int b = 0; b < batch_size; ++b) {
        uint64_t* xrow = x_base + static_cast<size_t>(b) * x_stride;
        uint32_t s_lo = 0u;
        int gg = 0;
        for (int ch = 0; ch < 4; ++ch) {
            const uint64_t* yc = y_base + static_cast<size_t>(ch) * y_ch_words;
            for (int grp = 0; grp < num_grps_ch; ++grp, ++gg) {
                const uint32_t s = static_cast<uint32_t>(yc[(static_cast<size_t>(grp) * batch_size + b) * 5u]);
                if ((gg & 1) == 0) s_lo = s;
                else xrow[gg >> 1] = static_cast<uint64_t>(s_lo) | (static_cast<uint64_t>(s) << 32);
            }
        }
        uint64_t* qdst = xrow + s_words;
        for (int ch = 0; ch < 4; ++ch) {
            const uint64_t* yc = y_base + static_cast<size_t>(ch) * y_ch_words;
            for (int grp = 0; grp < num_grps_ch; ++grp, qdst += 4) {
                const uint64_t* src = yc + (static_cast<size_t>(grp) * batch_size + b) * 5u;
                qdst[0] = src[1]; qdst[1] = src[2]; qdst[2] = src[3]; qdst[3] = src[4];
            }
        }
    }
}

// 适配 Cortex-A9 NEONv1 的 12 条无分支 FP32 转 FP16 向量转换
static inline uint16x4_t f32x4_to_f16x4(float32x4_t vf) {
    uint32x4_t x = vreinterpretq_u32_f32(vf);
    uint32x4_t sign = vshrq_n_u32(vandq_u32(x, vdupq_n_u32(0x80000000u)), 16);
    uint32x4_t absx = vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t norm = vshrq_n_u32(vaddq_u32(vsubq_u32(absx, vdupq_n_u32(0x38000000u)), vdupq_n_u32(0x00001000u)), 13);
    uint32x4_t mag = vbslq_u32(vcltq_u32(absx, vdupq_n_u32(0x38800000u)), vdupq_n_u32(0u), norm);
    mag = vbslq_u32(vcgeq_u32(absx, vdupq_n_u32(0x477FE000u)), vdupq_n_u32(0x7BFFu), mag);
    mag = vbslq_u32(vcgtq_u32(absx, vdupq_n_u32(0x7F800000u)), vdupq_n_u32(0x7E00u), mag);
    return vmovn_u32(vorrq_u32(sign, mag));
}
```

#### 4.3.2 工作逻辑解释

1. 线性 64 位顺序写合并：上一层 PL 输出的 `out_q8` 位于缓存输出槽位，`stage_q8_output_to_x_slot` 按样本行顺序先将相邻两组 32 位缩放因子拼装为 64 位字写入，再顺序拷贝全部整型权重块，消除跨行随机写对非缓存 CMA 总线的带宽损耗。
2. 融合解交织与无分支半精度写出：当上位机开启 `rx_fp16` 时，`untile_and_postprocess_f16` 在 `vld4q_f32` 解交织后直接于 NEON 寄存器内完成 FP16 转换并写出，避免二次扫描内存，并与下一分块 PL DMA 重叠执行后通过 `sendmsg` 合并头体一次回传。
3. 流式收包与紧凑子图链式直通：在大批量输入超过 16 KB 时，`StreamTileReceiver` 在另一核心按 4 行分块异步收包并与 PL 计算重叠；`CompactGraphEngine` 自动识别连续线性层并激活 W4A8 与片上 `out_q8` 硬件直通。

#### 4.3.3 第六版协议与指令内容解释

协议定义位于 `pynq/src/cpp_engine/tensor_protocol.hpp`，保持 24 字节定长请求头与 16 字节响应头向后兼容。核心指令涵盖连接探测 `TCMD_PING`、能力查询 `TCMD_QUERY_CAPS`、池重置 `TCMD_RESET_POOL`、双精度权重加载 `TCMD_LOAD_WEIGHT`、持久化图注册与执行 `TCMD_REGISTER_GRAPH` 及 `TCMD_EXEC_REG_GRAPH`，以及紧凑子图执行 `TCMD_EXEC_COMPACT_GRAPH`。

### 4.4 主机侧算子库 `fpga_torch` 与 MinerU 异构流水调度模块

#### 4.4.1 核心卸载与三级流水调度代码

源文件位于 `src/fpga_torch/nn.py`、`src/fpga_torch/offload.py` 与 `src/mdtrans_pipe/cpm_pipeline.py`，异构卸载与三级流水的核心控制逻辑如下：

```python
# 透明卸载 UniMERNet 解码器融合前馈层并释放 GPU 权重，回退副本仅驻留 CPU
dec_rep = offload_module(
    dec_core, fpga_device, min_params=65536, fuse_ffn=True,
    only_fused_ffn=True, max_ffn_blocks=max_ffn_blocks, max_cma_mb=98.0,
    fpga_max_batch=4, precision="w4", fallback_device="cpu", keep_originals=False,
)

# MinerU CPM 三级并行流水：安全默认流 + 有界队列 q0/q1=8 + 文档级显存门控
q0, q1 = queue.Queue(maxsize=2), queue.Queue(maxsize=8)
sidecar_stream = None
# 主线程持续消费 q0 专攻 S1 GPU VLM 并推送至 q1；侧车线程异步执行 S2->S3(FPGA)->S4->S5/S6
```

#### 4.4.2 工作逻辑解释

1. 零显存滞留透明卸载：`offload_module` 识别目标模块内成对线性层并上传 W4A8 权重至板端 CMA，将模块原地替换为 `FusedFFN`。当 `keep_originals` 为假时立即释放原 GPU 张量，且可选的 CPU 回退副本封装在普通元组中不注册为 PyTorch 子模块，彻底防止调用 `.cuda()` 时误将回退权重重新拉回显存。
2. 零全局同步与断线熔断保护：量化打包函数 `pack_input_q8_view` 复用线程局部锁页缓冲并在当前流记录事件完成非阻塞拷贝，避免阻断其他 CUDA 流；若执行期捕获网络或协议异常且启用回退，模块一键置位熔断开关并在 CPU FP32 上无缝接管后续计算。
3. 异构三级流水与显存安全门控：后台线程在安全默认流上异步推进未卸载侧车并在 S3 阶段卸载融合 FFN 至 FPGA；同时将中游队列 `q1` 扩至 8 以消除前重后轻分块反压，取消逐分块全局 `empty_cache` 并改为文档收尾且 PyTorch 保留缓存超过 1.5 GiB 时按需释放。

#### 4.4.3 模块接口与内容解释

1. `fpga_torch 0.7.0` 公开核心类包括设备句柄 `FpgaDevice`、能力信息 `CapsInfo`、单层算子 `FpgaLinear`、融合前馈 `FusedFFN`、紧凑子图 `CompactSubgraph`、函数式接口 `functional` 以及主机侧通用流水线子包 `fpga_torch.pipeline`。
2. `cpm_pipeline.py` 对外暴露统一评测入口 `run_baseline`、`run_cpm_cpu` 与 `run_cpm_fpga`，三者共享相同文档规划、分块切分与 Markdown 渲染模块，仅在执行拓扑与硬件后端上做严格单变量切换。

## 第五章 测试用例、测试目的与实测结果

### 5.1 硬件综合时序与片上资源验证

测试目的为验证第四版双精度加速核在 `xc7z020clg400-1` 芯片与 `100.000 MHz` 目标时钟下能否实现全零时序违例收敛，并与早期第一至第三版比特流对比片上资源与功能演进。实测 Vivado 2026.1 布局布线结果如下表所示，全部 146,699 个时序终点零违例，与预期完全一致。

| 硬件指标项 | v1 比特流 | v2 比特流 | v3 比特流 | v4 比特流 | 芯片上限 | v4 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Slice LUTs | 18,477 | 22,601 | 28,860 | 39,870 | 53,200 | 74.94% |
| Flip Flops | 22,400 | 24,047 | 31,116 | 46,403 | 106,400 | 43.61% |
| Register as Latch | 0 | 0 | 0 | 0 | 106,400 | 0.00% |
| Block RAM Tile | 28 | 28 | 66 | 120 | 140 | 85.71% |
| DSP48E1 | 68 | 76 | 176 | 212 | 220 | 96.36% |
| 建立裕量 WNS | +1.216 ns | +0.329 ns | +0.590 ns | +0.435 ns | 不小于 0 | 零违例 |
| 保持裕量 WHS | +0.017 ns | +0.008 ns | +0.011 ns | +0.017 ns | 不小于 0 | 零违例 |
| 失败时序端点 | 0 | 0 | 0 | 0 / 146,699 | 0 | 通过 |

### 5.2 同板语言模型端到端解码验证

测试目的为在相同 PYNQ-Z2 开发板上运行 `TinyStories-15M` 完整自回归文本生成与预填充解码拆分协同，消除外部设备干扰，纯硬件量化 PL 加速核相对板载双核 ARM Cortex-A9 软件实现的真实提速与带宽利用率。测试结果来自 `docs/FPGA_ARCHITECTURE_NOTE.md` 与 `docs/bench_phase2_fpga_accel.json`，全部生成词元与参考实现严格对齐：

1. 同板端到端 64 词完整解码吞吐：ARM FP32 软件基线为 `10.88 tok/s`，ARM INT8 NEON 向量优化为 `23.25 tok/s`，FPGA 第一版为 `43.75 tok/s`，升级零气泡四级数据流与片上 Argmax 后的 FPGA 第二版达到 `89.36 tok/s`，相较 ARM FP32 提速 `8.26` 倍，相较 ARM INT8 NEON 提速 `3.78` 倍。
2. 词表头实测物理带宽：32000 维 `wcls` 投影含片上 Argmax 耗时由 `11.87 ms` 压至 `5.23 ms`，物理读带宽达 `1.868 GB/s`，逼近 16 位 525 MHz DDR3 物理上限 `2.10 GB/s` 的 `89.0%`。
3. 异构拆分协同解码与流式预填充：将词表投影与主干层异构拆分后吞吐达到 `126.44 tok/s`，较板端 ARM NEON 提速 `5.35` 倍且零占显卡；68 词长提示词逐层流式 PD 就绪时延从串行 `76.26 ms` 降至 `45.28 ms`，暴露 KV 气泡缩减 `79.3%`。

### 5.3 第六版算子库与板端特性专项验证

测试目的为验证 `fpga_torch 0.7.0` 与板端 `tensor_server v6` 在批复用带宽、紧凑子图 `W4A8` 加 `out_q8` 硬件链式直通、融合 NEON 半精度回传、零 CMA 泄漏及断线熔断回退上的实机表现。全部单元测试与压测数据来自 `docs/bench_fpga_torch_unit_v4.json`、`docs/bench_v6_features.json` 与离线测试集，各项均一次全绿通过：

| 测试用例 | 实测基线或旧版 | 第六版实机结果 | 精度或泄漏指标 |
| :--- | :---: | :---: | :---: |
| `768->3072` Q8_0 批量 `16` | v3 实测 `8.064 ms` | `6.451 ms` 板端，带宽 `6.58 GB/s` | 余弦相似度 `0.999979` |
| `W4A8 FusedFFN` 批量 `4` | v3 Q8 实测 `8.418 ms` | `1.790 ms` 板端 / `2.873 ms` 墙上 | 等效带宽 `11.86 GB/s`，余弦 `0.995557` |
| `W4A8 FusedFFN` 批量 `16` | 未支持 | `6.912 ms` 板端，等效 `12.29 GB/s` | 余弦相似度 `0.995448` |
| 紧凑子图 `PreLN-FFN B=64` | Q8 `16.73 ms` / `0.56 MB` | W4 加 `out_q8` `9.00 ms` / `0.28 MB` | 提速 `1.86x`，CMA 减半，余弦 `0.999842` |
| 融合 NEON `rx_fp16 B=256` | FP32 墙上 `132.85 ms` | FP16 墙上 `121.08 ms`，提速 `8.9%` | FP32 与 FP16 余弦 `0.999998` |
| 函数式 `fpga_linear` 50 次循环 | 旧版持续递增泄漏 | 第 1 次与第 50 次均 `0.0352 MB` | 增量严格 `0.000000 MB` |
| 断线故障注入与离线回退 | 旧版直接抛错中断 | 自动熔断无缝切换至 CPU FP32 | 输出绝对误差 `0.000000` |

### 5.4 MinerU 全量 90 页三基线对照与 Slack Time 归因验证

测试目的为在全部 4 篇工程与学术 PDF 共 90 页、分块大小统一为 12 页的真实工作负载上，以全新独立隔离子进程实测原始串行基线、纯主机 CPU 并行基线、单卡 FPGA 第六版基础并行基线以及完成 `q1=8` 扩容与取消逐块清缓存后的单卡 FPGA 调度优化版，完整验证端到端速度、显存安全、主机内存与公式一致性。数据源自 `docs/bench_three_baselines_all.json` 与 `docs/bench_b3_fpga_cpm_v6_q8opt.json`。

| 评测维度 | 基线一 原始串行 | 基线二 CPU 并行 | 基线三 FPGA v6 基础 | 基线三 FPGA v6 调度优化 | 最优相对串行 / CPU 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 总墙上耗时 | `192.828 s` | `349.203 s` | `176.156 s` | `171.211 s` | 省 `21.62 s` / 快 `2.040x` |
| 核心执行耗时 | `182.677 s` | `339.332 s` | `164.152 s` | `160.935 s` | 快 `1.135x` / 快 `2.108x` |
| 单页执行均耗 | `2.030 s/页` | `3.770 s/页` | `1.824 s/页` | `1.788 s/页` | 降 `11.9%` / 降 `52.6%` |
| GPU VLM 占空比 | `84.7%` | `45.2%` | `97.6%` | `99.6%` | `+14.9%` / `+54.4%` |
| GPU 峰值显存 | `8179.6 MB` | `6479.6 MB` | `7683.6 MB` | `7601.6 MB` | 实降 `578.0 MB` 离红线 |
| 主机峰值 RAM | `5186.6 MB` | `5552.8 MB` | `4474.3 MB` | `4497.0 MB` | 省 `689.6 MB` / 省 `1055.8 MB` |
| 进程平均 CPU | `136.6%` | `1478.1%` | `162.2%` | `164.2%` | 较 CPU 并行降 `9.0x` |
| 公式 行内 / 行间 | `212 / 52` | `207 / 51` | `212 / 52` | `212 / 52` | 逐文档 100% 零损失 |

实测结果清晰支撑三项核心工程结论：

1. 无 FPGA 的纯 CPU 并行流水在工程上不成立：基线二虽把显存降至 `6479.6 MB`，但在时间轴 `94.29 s` 至 `215.63 s` 间产生 `121.34 s` 队列反压饿死与 `64.14 s` 尾阻塞，吃满 `14.8` 核并把主机内存推高至 `5552.8 MB`，执行耗时倒退至串行的 `0.538` 倍。
2. 单卡 FPGA 第六版加调度优化达成零气泡满载流水：优化后全部 9 个分块从 `0.35 s` 至 `160.70 s` 实现严格零间隙无缝衔接，GPU VLM 占空比攀升至 `99.6%`，执行耗时压至 `160.935 s` 较串行快 `1.135` 倍且较纯 CPU 并行快 `2.108` 倍，同时显存较串行实降 `578.0 MB`，单卡 `pynq1` 以 `5.06 MB` CMA 在板端仅 `0.980 s` 内完成全部 1268 次矩阵算子。
3. 非关键路径 `Slack Time` 归因与双卡演进动因：在默认 CUDA 流下，当 VLM 达到 `99.6%` 持续满载时，留在 GPU 上的未卸载侧车总耗时仍达 `141.77 s` 使全局 `Slack Time` 为 `+18.58 s`。这定量证明后续接入第二块 PYNQ-Z2 将 UniMERNet 全部 8 个 FFN 进一步剥离出 GPU，将直接释放更多非关键路径余量，为未来压缩 GPU VLM 推理耗时打开更大端到端收益空间。

## 第六章 实验中遇到的问题和解决办法

### 6.1 Zynq-7020 组合逻辑 LUT 超限与五轮 HLS 综合收敛

在将第四版双精度 `W4A8` 解包、256 项片上激活查找表以及流式组 32 `out_q8` 重定量链路同步合入单核时，早期综合曾出现 DSP 达 392 个且 Vivado 组合 LUT 达 58,049 个超出芯片上限 53,200 个的严重溢出。经逐级拆解关键路径后采取四项硬件重构措施：将 8 路展开重定量改为单元素流水，以 `ap_fixed<36, 16>` 定点累加器移除浮点扩张逻辑，用 256 项查找表替代双路浮点除法，并将查找表与激活缓冲全部显式绑定至双口 BRAM。经五轮迭代后最终将资源精准压入芯片红线内，达成 `100.000 MHz` 下 `+0.435 ns` 建立裕量与 `0 / 146,699` 零违例收敛。

### 6.2 双槽 CMA 输出缓冲偏移失效导致的缓存一致性脏读

在实现双槽乒乓重叠加隐藏 PS 后处理时，早期将两块输出槽位合在单次 `cma_alloc` 连续区域内仅靠地址偏移区分。实机测试发现当批量大于 4 切换至槽位 1 时，输出最大误差由 `0.0174` 骤升至 `3.20`。经排查 `libxlnk_cma` 底层驱动确认，其 `cma_invalidate_cache` 仅接受分配基址，对偏移地址的缓存失效调用静默无效导致 ARM 读出过期 L2 缓存脏数据。随后将 `y_buf_[0]` 与 `y_buf_[1]` 改为两块独立 4 KB 页对齐的 `cma_alloc` 分配并分别失效，误差立即恢复至 `0.0174`。

### 6.3 Cortex-A9 缺少硬件 FP16 指令导致的半精度回传负收益

在开启半精度网络回传 `rx_fp16` 以节省千兆网口传输耗时时，旧版采用逐元素带分支标量转换，实测在 78 万元素输出块上转换本身消耗约 `36 ms`，远高于千兆网口省下的 `12.5 ms`，造成 `-23.5 ms` 净负收益。读取板端 `/proc/cpuinfo` 确认 Zynq-7020 的 Cortex-A9 仅支持 `neon` 与 `vfpv3` 而不含硬件 FP16 扩展指令。为此在第六版服务端设计了 12 条 NEONv1 无分支整数位运算 `f32x4_to_f16x4` 并直接融合进 `untile_and_postprocess_f16` 寄存器写回路径，消除二次内存扫描并彻底扭转为正收益，批量 `256` 实测净提速 `8.9%`。

### 6.4 算子库回退副本滞留显卡与函数式 CMA 句柄泄漏

代码审计发现早期 `fpga_torch` 存在两类隐蔽内存缺陷：其一，`FusedFFN` 与 `offload_module` 在 `keep_originals` 设为假时仍将原权重作为回退子模块保留在 GPU 显存内，导致卸载后并未真正释放显存；其二，函数式接口 `functional.py` 每次前向调用均向板端申请全新句柄，长期运行会逐步耗尽 100 MB CMA 池。修复方案将回退副本全部迁移至主机 CPU 并封装在普通元组中避免随 `.cuda()` 回流，仅在 `keep_originals` 为真时挂载还原信息；同时在 `FpgaDevice` 中维护按形状与精度键索引的临时句柄复用池，复用板端同形原地覆写能力，实测连续调用 50 次 CMA 增量严格为 `0.000000 MB`。

### 6.5 纯 CPU 并行流水队列反压与 8 GB 显卡 WDDM 显存撞顶

在全量 90 页四文档对比测试中发现，原始串行脚本虽无队列阻塞，但全模型挤在 8188 MB 显卡上导致显存峰达 `8179.6 MB` 触发换页；而无 FPGA 的纯 CPU 并行基线虽把显存降至 `6479.6 MB`，却因 CPU 侧车与收尾吞吐过低顶满队列，在时间轴 `94.29 s` 至 `215.63 s` 间造成长达 `121.34 s` 的 GPU 空转与 `64.14 s` 尾阻塞。采用优先加载侧车清理碎片后再按低缓存比加载 TurboMind VLM 的初始化顺序，并结合单卡 PYNQ-Z2 W4A8 硬件卸载与 Johnson 流水车间排序后，既将峰值显存压离红线 `496.0 MB`、主机内存降至全场最低 `4474.3 MB`，又将 GPU VLM 占空比推高至 `97.6%` 以上。

### 6.6 侧车跨流兼容性冲突与逐分块全局清缓存阻塞

通过将并行模式与串行模式的逐阶段耗时对拍发现，在默认配置下每 12 页分块调用一次全局同步的 `torch.cuda.empty_cache()` 且中游队列 `q1` 仅设容量 3，既频繁打断 VLM 推理又在公式密集文档处造成 `3.45 s` 反压气泡。当尝试为侧车开启独立非阻塞 CUDA 流 `torch.cuda.Stream(priority=0)` 时，实机复测暴露出 Windows WDDM 下 PyTorch 独立流与 TurboMind C++ 引擎并发时会在 `UniMERNet` 公式推理首个批次发生跨流阻塞并静默退出。因此最终收敛为稳定方案：在 Windows 平台保留安全默认流，将 `q1` 扩容至 8 以彻底吸收文档波动，移除逐分块全局 `empty_cache` 改为文档收尾 1.5 GiB 阈值门控，并修正主线程 VLM 锁内精确计时。
