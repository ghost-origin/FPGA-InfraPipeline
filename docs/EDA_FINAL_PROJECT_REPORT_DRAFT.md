# EDA 技术期末大作业报告

**题目**：基于 PYNQ-Z2 FPGA 与消费级 GPU 异构协同的大模型及 MinerU 流水推理加速系统设计

**实验平台**：Xilinx Zynq-7020 PYNQ-Z2 开发板、NVIDIA RTX 4060 Laptop 8 GB GPU、Intel i9-13980HX CPU、千兆以太网互联

**文档状态**：完整实证版，收录全量 90 页四文档三基线对照、调度优化后 `99.6%` Zero-Bubble 流水实测、全部 MATLAB 实证图表及 `fpga_torch 0.7.0` 全栈源码剖析

## 核心结论速览

1. **核心实验结果**：在 90 页真实多模态 PDF 全量实测中，单块 PYNQ-Z2 搭载第四版 `Q8_0/W4A8` 硬件核与第六版运行时，配合三级异构 CPM 流水调度，将核心执行耗时从原始串行的 `182.677 s` 压缩至 `160.935 s`，较原始串行提速 `1.135x` 且较纯 CPU 并行提速 `2.108x`，GPU VLM 占空比由 `84.7%` 跃升至 `99.6%` 零气泡满载，峰值 VRAM 从 `8179.6 MB` 压降至 `7601.6 MB` 实降 `578.0 MB`，主机峰值 RAM 降至全场最低 `4497.0 MB`，全部 `212` 个行内公式与 `52` 个行间公式保持 `100%` 零损失。
2. **关键硬件实证**：PL 第四版四通道流式 GEMV 加速核在 `xc7z020clg400-1` 芯片 `100.000 MHz` 频率下达成 `WNS = +0.435 ns`、`WHS = +0.017 ns` 与 `0 / 146,699` 零违例 Timing Closure；同板 `TinyStories-15M` 解码达 `89.36 tok/s` 较 ARM FP32 提速 `8.26x`，物理读带宽达 DDR3 理论上限的 `89.0%`；`W4A8` 叠加 `B = 4` 权重复用等效 Q8 带宽达 `12.29 GB/s`，紧凑子图 `W4 + out_q8` 硬件直通提速 `1.86x` 且 CMA 减半。
3. **机制结论与局限边界**：纯 CPU 并行因吞吐不足产生 `121.34 s` 队列反压与 `64.14 s` 尾阻塞导致 `Slack Time = -185.8 s` 彻底失效，实证脱离 FPGA 协处理器无法在 8 GB 显卡上兼顾 VRAM 安全与高并行度；当前单卡仅卸载 `UniMERNet` 末 2 层 `Transformer FFN` 便以板端 `0.980 s` 完成 `1268` 次矩阵算子，全局 `Slack Time` 受限于未卸载层在默认 CUDA 流上的 `141.77 s` 开销而处于 `+18.58 s`，由此定量确立双卡 PYNQ-Z2 卸载全部 8 层 FFN 将正 `Slack Time` 扩至 `+88.3 s` 并释放 `55.1%` GPU 压缩潜力的演进路线。

## 目录

1. 第一章 实验目的
2. 第二章 实验内容和原理
   1. 2.1 实验内容
   2. 2.2 实验原理
3. 第三章 系统架构与程序框图
   1. 3.1 总体异构协同系统架构框图
   2. 3.2 PL 第四版 `Q8_0/W4A8` 双模式硬件数据流框图
   3. 3.3 MinerU 三级异构并行流水时序框图与三基线实测全景
4. 第四章 FPGA 核心硬件源程序与逻辑解释
   1. 4.1 PL 第四版加速核硬件流水与混合资源映射
   2. 4.2 综合生成底层 Verilog RTL 硬件微架构
   3. 4.3 手写可综合 Verilog RTL 与 XDC 物理引脚约束
   4. 4.4 Vivado Zynq-7020 硬件互联与面积优先综合脚本
   5. 4.5 AXI-Lite 寄存器映射与软硬件协同接口概要
5. 第五章 测试用例、测试目的与实测结果
   1. 5.1 硬件综合时序与片上资源验证
   2. 5.2 同板语言模型端到端 Decode 验证
   3. 5.3 `fpga_torch 0.7.0` 算子库与第六版板端特性专项验证
   4. 5.4 MinerU 全量 90 页三基线对照与 `Slack Time` 压缩潜力分析
   5. 5.5 零重编译双端队列工作窃取：单卡 FPGA 从低占空比脉冲到 `93.9%` 连续满载演进
   6. 5.6 纯原生 MinerU 三模型同驻高占空流水演进
6. 第六章 实验中遇到的问题和解决办法

## 第一章 实验目的

1. 掌握 Xilinx Zynq-7020 异构 SoC 的软硬件协同开发全流程，深入理解处理系统 PS 与可编程逻辑 PL 之间基于 `AXI-Lite` 控制总线及四路 64 位高性能 `AXI-HP` 数据总线的高带宽交互机制。
2. 针对大语言模型自回归 Decode 与多模态文档解析中典型的 Memory-Bound 访存带宽瓶颈，设计并实现支持 `Q8_0` 与 `W4A8` 双模式分组量化、片上权重复用、片上 PWL 激活查找表以及流式 `out_q8` 硬件重量化的专用 FPGA 加速核，并在 `100.000 MHz` 主时钟下达成零违例 Timing Closure。
3. 面向 8 GB 消费级 GPU 运行 MinerU 多模态文档解析时面临的 VRAM 逼近红线与跨阶段串行空转难题，构建基于千兆以太网、连续物理内存 CMA 与 Ping-Pong 双槽乒乓缓冲的通用 PyTorch 硬件卸载算子库 `fpga_torch 0.7.0`。
4. 基于关键路径法 CPM 构建 GPU、Host CPU 与 PYNQ-Z2 FPGA 三端异构并行流水线，通过原始串行脚本、纯 CPU 并行流水与 FPGA 并行流水三基线严格对照，定量检验 FPGA 协处理器在端到端提速、VRAM 安全余量、主机资源卸载与 `Slack Time` 压缩潜力释放上的工程贡献。
5. 贯通 Vitis HLS 高层次综合、手写 Verilog RTL、Vivado 综合布局布线、嵌入式 ARM NEON 向量化及自动化软硬件回归验证流程，交付数据可复现、图表全溯源的完整工程系统。

## 第二章 实验内容和原理

### 2.1 实验内容

本作品以一块基于 Xilinx `xc7z020clg400-1` 芯片的 PYNQ-Z2 开发板与一台配备 NVIDIA RTX 4060 Laptop 8 GB GPU 及 Intel i9-13980HX CPU 的主机作为异构实验平台，通过千兆以太网互联，自底向上完成五层全栈设计与实机验证：

1. 可编程逻辑端 PL 第四版加速核：基于 Vitis HLS 与手写 Verilog RTL 设计四通道 64 位 `AXI-HP` 权重复用加速核 `q8_gemv_accel` 与板载 LED 实时状态监测模块 `gemv_activity_led`，支持 `Q8_0` 与 `W4A8` 双模式分组量化权重、最大 `B = 4` 批量权重复用、片上 Bias 叠加、片上 ReLU、GELU 与 SiLU 激活以及流式组 32 `out_q8` 硬件重量化。
2. 处理器端 PS 第六版嵌入式运行时：在双核 ARM Cortex-A9 Linux 平台上采用 C++17、ARM NEON SIMD 向量指令与 OpenMP 实现 Zero-Copy CMA 驱动 `FpgaGemvDriver`、紧凑子图引擎 `CompactGraphEngine` 与持久连接张量服务 `tensor_server`。
3. 主机侧通用 PyTorch 加速算子库 `fpga_torch 0.7.0`：构建涵盖二进制张量协议、向量化量化打包、无感知模型替换 `offload_module`、`FusedFFN`、`CompactSubgraph`、`FpgaLinearAutograd` 直通估计器 STE 反向传播、Circuit-Breaker 熔断回退 CPU FP32 及独立主机流水原语包 `fpga_torch.pipeline` 的完整软件生态。
4. 独立语言模型端到端 Decode 验证：在单块 PYNQ-Z2 上部署 `TinyStories-15M` 完整自回归解码与逐层流式 Prefill/Decode 拆分协同，作为同板纯硬件算力标尺。
5. MinerU 多模态文档解析三基线异构并行流水系统：在 90 页四篇真实工程与学术 PDF 测试集上实测原始串行、纯主机 CPU 并行与单卡 FPGA 第六版并行三组对照，全面量化端到端耗时、VRAM 安全、主机 RAM 负载与非关键路径 `Slack Time`。

### 2.2 实验原理

#### 2.2.1 MinerU 多模态文档解析系统及其计算瓶颈

MinerU 是一套面向科研文献、工程手册与扫描文档的高精度开源 PDF 转结构化 Markdown 解析系统。与仅抽取文本流的传统工具不同，MinerU 必须同时处理双栏版面、跨页表格、嵌入式插图以及高密度行内与行间 LaTeX 数学公式，其混合解析管线由六个顺序阶段构成：

1. 阶段 S0 为 PDF 光栅化渲染：使用 `pypdfium2` 在 Host CPU 上按分块将矢量 PDF 页面渲染为高分辨率位图。
2. 阶段 S1 为 VLM 主干推理：在 GPU 上运行基于 TurboMind 引擎的视觉语言大模型，完成整页语义解析、正文抽取与块级定位。
3. 阶段 S2 为版面与阅读顺序分析：运行 `PP-DocLayoutV2` 检测器及其 39 层 Transformer 阅读顺序网络，定位行内公式区域并生成图表与行间公式掩码。
4. 阶段 S3 为数学公式识别 MFR：运行 `UniMERNet-small` 编解码器，其 8 层 Transformer Decoder 以自回归方式逐 Token 解码公式图像为 LaTeX 源码，包含 80 个线性投影层与 8 个 `Transformer FFN` 模块。
5. 阶段 S4 为 OCR 文字检测与识别：运行 PaddleOCR 检测与识别子模型，补全插图题注与扫描文字。
6. 阶段 S5 与 S6 为结构合并与排版渲染：将全部识别框回填至统一中间 JSON 并输出最终 Markdown 文档。

在 8 GB 消费级 GPU 上，原始 MinerU 暴露出两类结构性瓶颈：

1. VRAM 容量触顶瓶颈：VLM 权重、`KV Cache` 与 S2 至 S4 辅模型全部常驻于 `8188 MB` 显存内，90 页实测峰值 VRAM 达 `8179.6 MB` 占总量 `99.9%`，在 Windows WDDM 机制下极易触发系统内存换页。
2. 串行空转与纯 CPU 卸载失效瓶颈：原始串行脚本按分块等待 S0 与 S2 至 S5，使主力 VLM 占空比仅有 `84.7%`；若不引入 FPGA 而将辅模型迁至纯 CPU 并行，主机处理器吞吐远低于 GPU 出图速率，队列迅速饱和并引发长达百秒级的 Backpressure 队头阻塞。

#### 2.2.2 对称分组低比特量化原理 Q8_0 与 W4A8

语言模型解码与 Transformer 前馈层的小批量推理属于典型的访存密集型负载，每完成一次矩阵向量乘法 $y = W x + b$ 都需要从片外 DDR3 完整读取一次权重矩阵 $W \in \mathbb{R}^{d \times n}$。PYNQ-Z2 搭载的 16 位 525 MHz DDR3 内存理论峰值带宽约为 `2.10 GB/s`，若直接采用 32 位浮点权重存储，访存开销将成为绝对性能天花板。因此本系统采用分组长度 $G = 32$ 的对称分组量化格式，实现高保真压缩与整型乘加硬件映射：

1. Q8_0 权重量化与激活量化：将每行维度为 $n$ 的向量划分为 $n/32$ 个连续分组，对第 $g$ 组元素 $v_g \in \mathbb{R}^{32}$ 计算最大绝对值并确定 32 位浮点缩放因子 $s_g = \max |v_g| / 127$，再将每个元素映射为闭区间 $[-127, 127]$ 内的 8 位有符号整数 $q_{g,k} = \mathrm{clip}(\mathrm{round}(v_{g,k} / s_g), -127, 127)$。每 32 个元素仅占 36 字节，相较 FP32 压缩 3.56 倍。
2. W4A8 混合精度权重量化：面向更高带宽需求的 FFN 大矩阵，保持输入激活为 Q8_0 格式以维持动态范围，同时将权重压缩为 4 位有符号整数 $w_{g,k} \in [-7, 7]$ 与 16 位 BF16 缩放因子 $s^{(w)}_g$。每两个 4 位权重拼装为 1 字节，每 4 个 BF16 缩放因子拼装为一个 64 位字，每 32 个权重仅占 18 字节，相较 Q8_0 再减半 50% 的 DDR3 带宽与 CMA 容量需求。
3. 分组整型点积规约公式：矩阵第 $r$ 行与输入向量 $x$ 的内积可精确分解为组内整型乘加与组间缩放乘加之和，即

$$y_r = b_r + \sum_{g=0}^{n/32 - 1} \left( s^{(w)}_{r,g} \cdot s^{(x)}_g \right) \sum_{k=0}^{31} q^{(w)}_{r,g,k} \cdot q^{(x)}_{g,k}$$

该分解将绝大部分乘加运算转化为廉价的 `INT8 x INT8` 或 `INT4 x INT8` 整型点积，每 32 个元素仅需一次浮点缩放乘法，完美契合 Zynq-7020 片上 220 个 DSP48E1 硬核资源。

#### 2.2.3 Zynq-7020 四通道 AXI-HP 权重复用与片上硬件融合原理

为将 PYNQ-Z2 的片外访存带宽与片上逻辑资源利用至极限，本系统在第四版加速核中融合了四项核心微架构机制：

1. 四通道并行分条与 Zero-Bubble 四级 `DATAFLOW`：将输出行维度 $d$ 均分为 4 条连续条带并绑定至 Zynq-7020 全部 4 个 64 位高性能从接口 `S_AXI_HP0` 至 `S_AXI_HP3`。核内构建跨行四级 `DATAFLOW` 流水，依次完成 256 拍连续 `AXI Burst` 权重流读取、组内整型点积、定点缩放累加与后处理写回，彻底消除行间重启气泡，实测物理读带宽达到 DDR3 理论上限的 `89.0%`。
2. `B = 4` 批量片上权重复用：计算启动前将最多 4 路样本的量化激活 `xq` 与缩放因子 `xs` 一次性预装入片上双口 BRAM。每从 DDR3 读取 1 次权重行，片上阵列同时驱动 4 路激活并行乘加，使单次访存换取 4 倍算力吞吐；叠加 `W4A8` 压缩后等效 Q8 复用带宽实测达到 `12.29 GB/s`。
3. 单周期定点数累加与片上 256 项 PWL 查找表激活：以单周期 `ap_fixed<36, 16>` 定点累加器替代高延迟浮点加法反馈回路，确保内层循环达成严格 `II = 1 Pipeline`；写回级内置 256 项分段线性查找表直接完成片上 Bias 叠加与 ReLU、GELU、SiLU 非线性激活，消除软件后处理开销。
4. 流式片上 `out_q8` 硬件重量化与片上 Argmax：在 FFN 两层连续矩阵乘之间启用 `out_q8` 标志，由 PL 直接按 32 维分组求最大绝对值并打包为 `Q8_0` 写回缓冲，免除中间层 FP32 回写与 PS 端 CPU 软件重量化；在词表投影层启用 `argmax_only` 跳过 128 KB 浮点 logits 写回，在片上归并四通道最大索引。

#### 2.2.4 连续物理内存 CMA 与 Ping-Pong 双槽零拷贝机制

Zynq-7020 的 PS 与 PL 共享 512 MB 板载 DDR3 物理内存，但 Linux 虚拟地址空间不连续且 ARM Cortex-A9 带有 L1/L2 Data Cache。为支撑 Zero-Copy 高频调用，板端运行时通过 `libxlnk_cma` 预分配四块物理连续 CMA 内存池：

1. 非缓存权重池 `w_pool_` 容量 100 MB 与非缓存偏置池 `bias_pool_` 容量 2 MB：权重与偏置在加载期按 4 通道 64 位对齐一次排布写入并执行 `dsb sy` 内存屏障，推理期间全程常驻 DDR3 直读。
2. 双槽非缓存输入池 `x_buf_` 容量 64 KB：划分为槽位 0 与槽位 1 各 32 KB，支持按 64 位严格线性顺序写入以触发总线 Write-Combining 写合并突发。
3. 双槽独立页对齐缓存输出池 `y_buf_[0]` 与 `y_buf_[1]`：独立分配并按 4 KB 页边界对齐，硬件写回完成后对对应槽位精准执行 `cma_invalidate_cache`，确保 Ping-Pong 双槽乒乓重叠上一分块 ARM NEON 解交织与下一分块 PL DMA 计算时缓存严格一致。

#### 2.2.5 千兆以太网第六版张量协议与 `fpga_torch 0.7.0` 通用算子库架构

为打破传统 FPGA 项目将板卡控制硬编码进单一测试脚本的局限，本系统在主机侧独立构建了面向 PyTorch 生态的通用硬件卸载算子库 `fpga_torch 0.7.0`，自底向上划分为六个高内聚模块：

1. 协议与设备管理层 `client.py`：导出 `FpgaDevice`、`CapsInfo` 与 `FutureTensor`，管理持久 TCP 连接与 `TCP_NODELAY`，支持能力探测 `TCMD_QUERY_CAPS`、256 KB 以下头体合并单次 `sendall`、基于 `recv_into` 的 Zero-Copy 接收、异步 `FutureTensor` 流水以及按 `pool_epoch` 校验的句柄失效防护。
2. 向量化量化打包层 `quant.py`：导出 `pack_weight_q8_4ch`、`pack_weight_w4_4ch` 与 `pack_input_q8_batch`，生成 Zynq-7020 四通道 64 位对齐权重与 32 维分组量化输入；`pack_input_q8_view` 复用线程局部 Pinned Memory 缓冲并在当前 CUDA 流记录事件完成非阻塞 D2H 拷贝，零全局同步阻塞。
3. 持久化硬件算子层 `nn.py`：导出 `FpgaLinear`、`FusedFFN`、`CompactSubgraph`、`FpgaGRU` 与 `FpgaLayerNorm`，与 `torch.nn.Module` 完全同构，内建自适应批大小路由门限 `fpga_max_batch`、跨层 `out_q8` 硬件直通开关以及无子模块注册的纯 CPU 回退副本封装。
4. 无状态函数与自动求导层 `functional.py` 与 `autograd.py`：导出 `fpga_linear`、`fpga_ffn` 与 `FpgaLinearAutograd`，其中 `functional.py` 维护按形状与精度键索引的临时 CMA 句柄复用池实现 `0 B` 内存泄漏，`FpgaLinearAutograd` 基于直通估计器 STE 在反向传播中保留全精度权重梯度，兼容推理与混合精度微调。
5. 自动模型改写层 `offload.py`：导出 `offload_module`、`restore_module` 与 `OffloadReport`，自动遍历任意 PyTorch 网络识别目标 `nn.Linear`、成对 `Transformer FFN` 或 `PreLN-FFN` 残差块，按 CMA 预算与精度模式透明替换并支持一键无损还原；关闭 `keep_originals` 时立即释放原 GPU 显存。
6. 独立主机流水原语子包 `pipeline/` 与 `rl.py`：导出 `Stage1StaticL1Cache`、`ThreadedSlotUpdater`、`FlatRolloutBuffer`、`FrozenAnchorCache` 与 `DoubleBufferedPinnedPrefetcher`，将防跨局碰撞 L1 缓存、四线程并发更新、扁平缓冲区、冻结锚点复用与锁页双缓冲预取彻底解耦为纯主机侧原语，支持脱离板卡独立加速在线推理与强化学习训练。

在传输与可靠性层面，上位机与板端采用全向后兼容的第六版 24 字节定长请求头 `TensorReqHeader` 与 16 字节响应头。板端在开启 `rx_fp16` 时通过融合 12 条 Cortex-A9 NEONv1 无分支位运算直接将输出转换为 IEEE FP16 并经 `sendmsg` 合并头体回传，避免二次内存扫描并将大输出块网络流量减半。若运行期发生网络中断或协议异常，`FpgaLinear` 与 `FusedFFN` 会立刻触发 Circuit-Breaker 熔断机制，自动切换至驻留于主机 CPU 的 FP32 副本继续执行，且由于回退副本封装在普通元组而非 PyTorch 子模块中，即使上层调用 `.cuda()` 也不会将权重重新拉回显卡，彻底保障 8 GB VRAM 安全与长周期任务零中断。

#### 2.2.6 关键路径法 CPM 异构并行流水与 `Slack Time` 压缩潜能模型

针对 MinerU 六阶段混合计算图，系统首先解除 S3 数学公式识别与 S4 文字识别对版面框的虚假数据依赖，将串行执行重构为三级异步生产者消费者流水线：

1. 预取级由独立后台线程执行 S0 PDF 光栅化，输出送入有界队列 `q0`。
2. 主干关键路径级由主线程独占执行 S1 GPU TurboMind VLM，结果送入扩容至 8 槽的有界队列 `q1`。
3. 异构辅模型流水级由后台线程与单卡 PYNQ-Z2 协同完成 S2 版面、S3 `FusedFFN` 硬件卸载、S4 OCR 以及 S5/S6 文档排版，并在多文档调度时采用 Johnson 流水车间排序优先执行辅模型重负载文档、末尾安排纯 VLM 扫描文档吸收尾部延迟。

定义全局非关键路径时间裕量即 `Slack Time` 为关键路径 VLM 耗时与辅模型分支累计耗时之差：

$$\mathrm{Slack\ Time} = T_{\mathrm{VLM}} - \left( T_{\mathrm{S2}} + T_{\mathrm{S3}} + T_{\mathrm{S4}} + T_{\mathrm{S5}} \right)$$

当 $\mathrm{Slack\ Time} > 0$ 且各局部不触发队列反压时，辅模型与 FPGA 计算完全隐藏在 VLM 并发阴影中，整机核心执行时间收敛至 $T_{\mathrm{VLM}}$；反之若纯 CPU 辅模型导致 $\mathrm{Slack\ Time} \ll 0$，队头反压会迫使 GPU 长期空转并锁死端到端性能。进一步地，若未来对主干 GPU VLM 施加压缩率 $\alpha$ 的优化，端到端耗时将沿 $T_{\mathrm{exec}}(\alpha) = \max\left(T_{\mathrm{VLM}}(1 - \alpha),\ T_{\mathrm{sidecar}}\right)$ 下降，直至在 $\alpha^* = \mathrm{Slack\ Time} / T_{\mathrm{VLM}}$ 处撞击辅模型底板墙。由此可见，FPGA 卸载越彻底、非关键路径 `Slack Time` 越充裕，未来 GPU 侧优化所释放的端到端压缩潜能就越大。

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
        PL["PL 第四版四通道流式 GEMV 核 q8_gemv_accel\n100 MHz + Q8/W4A8 + PWL 激活 + out_q8"]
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

### 3.2 PL 第四版 `Q8_0/W4A8` 双模式硬件数据流框图

可编程逻辑端 `q8_gemv_accel` 在单核内并行部署 4 条完全对称的处理通道，分别挂接 `S_AXI_HP0` 至 `S_AXI_HP3`。计算开始前由 `load_input_and_bias` 将最多 4 路激活与 Bias 预加载至片上双口 BRAM，随后 4 通道同步启动 Zero-Bubble 四级 `DATAFLOW` 流水，结构如图 3-2 所示。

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

图 3-2 PL 第四版 `Q8_0/W4A8` 双模式硬件数据流框图

### 3.3 MinerU 三级异构并行流水时序框图与三基线实测全景

MinerU 异构并行流水通过有界队列 `q0` 与扩容至 8 的 `q1` 解耦文档渲染、VLM 推理与辅模型后处理，结合单卡 PYNQ-Z2 硬件卸载与文档级显存门控实现三端重叠执行，拓扑结构如图 3-3 所示。

```mermaid
flowchart LR
    PDF["多篇 PDF 队列\nJohnson 流水排序"] --> S0["后台线程 S0\nPDF 光栅化渲染"]
    S0 --> Q0["队列 q0\n容量 2"]
    Q0 --> S1["主线程 S1\nRTX 4060 TurboMind VLM"]
    S1 --> Q1["队列 q1\n容量 8"]
    Q1 --> SC["后台辅模型线程\n安全默认流 + 阈值门控清缓存"]
    SC --> S2["S2 版面与阅读顺序\nPP-DocLayoutV2"]
    S2 --> S3["S3 数学公式识别\nUniMERNet 解码器"]
    S3 <--> FPGA["PYNQ-Z2 第六版\nW4A8 FusedFFN 硬件卸载"]
    S3 --> S4["S4 文字识别\nPaddleOCR"]
    S4 --> S56["S5 与 S6\nJSON 合并与 Markdown 渲染"]
```

图 3-3 MinerU 三级异构并行流水拓扑框图

为直观对比原始串行、纯 CPU 并行与单卡 PYNQ-Z2 零气泡流水在 `RTX 4060 GPU`、`Host CPU` 与 `PYNQ-Z2 FPGA` 三条并行泳道上的真实时间轴映射、VRAM 安全红线与硬件算力演进，系统同步构建了 90 页四文档同轴全景看板如图 3-4 所示。

![图 3-4 MinerU 90 页全量三基线 GPU+CPU+FPGA 三端并行流水全景对比](figures/fig0_cpm_pipeline_dashboard.png)

图 3-4 溯源标注：白底交互看板源码为 [three_baselines_dashboard.html](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/three_baselines_dashboard.html)，数据源自 [bench_three_baselines_all.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_three_baselines_all.json) 与 [bench_b3_fpga_cpm_v6_q8opt.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_b3_fpga_cpm_v6_q8opt.json)。

围绕上述三端并行流水，PYNQ-Z2 FPGA 对 GPU 与 Host CPU 分别承担的卸载边界明确划分如下：

1. **FPGA 直接分担的 GPU 工作**：将 `UniMERNet` 公式解码器最重的末两层 `layers.6` 与 `layers.7` 融合前馈块共 `4` 个 `768->3072->768` 线性层、`9.44 M` 参数以 `W4A8` 量化常驻至 `5.06 MB` 板载 CMA 并彻底释放原 GPU 权重；凡批量不大于 `4` 的公式解码调用全部由 PYNQ-Z2 独立完成，90 页实测承接 `634` 次融合前馈即 `1,268` 次矩阵算子且板端仅耗 `0.980 s`。配合零滞留卸载与低 `KV Cache` 比编排，整机峰值 VRAM 实降 `578.0 MB` 脱离 `8188 MB` 换页红线，进而保住对 CPU 极度敏感的 `PaddleOCR text_recognizer` 留在 GPU 并发执行。
2. **FPGA 与异构调度共同分担的 Host CPU 工作**：若脱离 FPGA 强行用纯 CPU 卸载以换取 VRAM 安全，Host CPU 必须全盘承接版面检测、公式解码与纯 CPU `ocr_rec`，导致均值飙升至 `14.78` 核、主机 RAM 暴涨至 `5552.8 MB` 并触发百秒级反压。接入 FPGA 后，Host CPU 彻底免除重型神经网络推理，仅负责 `S0` 光栅化预取 `2.98 s`、有界队列调度、`fpga_torch` Q8 输入打包与极少量大批量回退以及 `S5/S6` 合并渲染 `3.65 s`，平均负载压低 `9.0x` 至 `1.64` 核且主机 RAM 实省 `1055.8 MB`。
3. **RTX 4060 GPU 聚焦保留的核心工作**：主线程独占 TurboMind VLM 关键路径达成 `99.6%` 零气泡满载，同时利用释放出的显存余量在安全默认流上并发完成轻量 `S2`、未卸载的前 6 层解码器以及不足 `1 s` 即可收尾的 GPU 裁片 `ocr_rec`。

## 第四章 FPGA 核心硬件源程序与逻辑解释

本章立足 FPGA 硬件工程实践，重点展示可编程逻辑端 PL 的核心硬件描述代码、综合生成的底层 Verilog RTL、手写 Verilog RTL 与 XDC 引脚约束以及 Vivado Block Design 系统互联脚本，软件层仅保留硬件寄存器映射与架构交互概要。

### 4.1 PL 第四版加速核硬件流水与混合资源映射

#### 4.1.1 四通道五级 `DATAFLOW` 硬件流水与片上存储绑定

源文件位于 [q8_gemv_accel.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/q8_gemv_accel.cpp) 与 [q8_gemv_accel.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/q8_gemv_accel.hpp)，单通道五级 `DATAFLOW` 硬件流水及四通道顶层接口约束如下：

```cpp
template <int CH>
static void run_channel_dataflow(
    const ap_uint<64>* w_ch, ap_uint<64>* y_ch,
    const float xs_local[MAX_BATCH][MAX_GROUPS],
    const ap_uint<128> xq_local[MAX_BATCH][MAX_W_WORDS / 2],
    const float bias_ch[MAX_BIAS_ROWS_CH],
    int s_words, int w_words, int rows_per_ch, int batch_size,
    int act_mode, int w4_mode, int has_bias, int out_q8,
    int& br0, float& bv0, int& br1, float& bv1,
    int& br2, float& bv2, int& br3, float& bv3
) {
#pragma HLS DATAFLOW
    hls::stream<ap_uint<64>> w_strm("w_strm");
#pragma HLS STREAM variable=w_strm depth=16
    hls::stream<GrpPacket4> grp_strm("grp_strm");
#pragma HLS STREAM variable=grp_strm depth=8
    hls::stream<PairPacket> pair_strm("pair_strm");
#pragma HLS STREAM variable=pair_strm depth=16
    hls::stream<float> act_strm("act_strm");
#pragma HLS STREAM variable=act_strm depth=16
    const int total_words  = rows_per_ch * (s_words + w_words);
    const int total_groups = rows_per_ch * (w4_mode ? (w_words >> 1) : (w_words >> 2));
    read_weight_stream<CH>(w_ch, total_words, w_strm);
    mac_dot_stage<CH>(w_strm, xs_local, xq_local, s_words, w_words, total_words, w4_mode, grp_strm);
    fp32_reduce_stage<CH>(grp_strm, total_groups, batch_size, pair_strm);
    act_and_bias_stage<CH>(pair_strm, bias_ch, rows_per_ch, batch_size, act_mode, has_bias, act_strm);
    output_writer_stage<CH>(act_strm, rows_per_ch, batch_size, act_mode, out_q8, y_ch,
                            br0, bv0, br1, bv1, br2, bv2, br3, bv3);
}
```

#### 4.1.2 `Q8_0/W4A8` 位切片硬件点积与 DSP/Fabric 混合映射源码

为在 Zynq-7020 仅 220 个 DSP48E1 预算下实现 `B = 4` 四通道双模式 `II = 1` 满速乘加，硬件描述显式通过 `#pragma HLS BIND_OP` 将低 8 路绑定至 DSP48E1、将 `W4A8` 高 8 路 `INT4 x INT8` 卸载至 LUT Fabric，并以纯位切片定点查表实现片上 GELU 与 SiLU 激活：

```cpp
// 显式硬件原语绑定：低 8 路映射 DSP48E1，W4A8 高 8 路卸载至 LUT 逻辑
inline ap_int<16> mul8_dsp(ap_int<8> a, ap_int<8> b) {
#pragma HLS INLINE
    ap_int<16> r = a * b;
#pragma HLS BIND_OP variable=r op=mul impl=dsp
    return r;
}
inline ap_int<16> mul4x8_fab(ap_int<4> a, ap_int<8> b) {
#pragma HLS INLINE
    ap_int<12> p = a * b;
#pragma HLS BIND_OP variable=p op=mul impl=fabric
    return static_cast<ap_int<16>>(p);
}

// mac_dot_stage 核心循环：每拍读 64 位权重，同步驱动 B=4 路激活并行点积
DOT_FLAT: for (int idx = 0; idx < total_words; ++idx) {
#pragma HLS PIPELINE II=1
    ap_uint<64> word = w_strm.read();
    BATCH_MAC: for (int b = 0; b < MAX_BATCH; ++b) {
#pragma HLS UNROLL
        ap_uint<128> x128 = xq_local[b][pw];
        for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
            a_lo[k] = w4_mode ? static_cast<ap_int<8>>(ap_int<4>(word.range(4*k+3, 4*k)))
                              : ap_int<8>(word.range(8*k+7, 8*k));
            a_hi[k] = w4_mode ? ap_int<4>(word.range(32+4*k+3, 32+4*k)) : ap_int<4>(0);
        }
        // 低 8 路走 mul8_dsp(a_lo, x_lo64)，高 8 路走 mul4x8_fab(a_hi, x_hi64)
        ap_int<20> sum16 = w4_mode ? ap_int<20>(sum_lo + sum_hi) : ap_int<20>(sum_lo);
        grp_dot[b] = (sub == 0) ? ap_int<22>(sum16) : ap_int<22>(grp_dot[b] + sum16);
    }
}
```

#### 4.1.3 硬件微架构与综合约束解释

1. 五级 `DATAFLOW` 与跨级硬件 FIFO：`run_channel_dataflow` 通过 `#pragma HLS DATAFLOW` 将权重读取、并行点积、定点缩放规约、偏置查表激活与结果写回拆分为五个并发硬件进程，其间以深度 `8` 至 `16` 的 `hls::stream` 硬件 FIFO 衔接，彻底消除矩阵行切换气泡。
2. 混合 DSP 与 Fabric 算力分配：每通道 4 路批量同时展开 8 个 `INT8 x INT8` 乘加映射到 DSP48E1，而 `W4A8` 高半字 8 路窄位宽 `INT4 x INT8` 乘法定向绑定至 LUT，成功把 4 通道总 DSP 占用精准压入 `212 / 220` 即 `96.36%`。
3. 零浮点反馈回路与四路 AXI-HP 绑定：规约级采用 `ap_fixed<36, 16>` 单周期定点累加器达成严格 `II = 1 Pipeline`；顶层 `q8_gemv_accel` 将 `w0..w3` 与 `y0..y3` 分别绑定至 `gmem0..gmem3` 四个独立 64 位 `AXI-Master` 端口，配置 `max_read_burst_length = 256` 与 `num_read_outstanding = 8`，并把四份激活缓冲 `xq0..xq3` 与 `xs0..xs3` 在批量维完全分区绑定至双口 BRAM。

### 4.2 综合生成底层 Verilog RTL 硬件微架构

Vitis HLS 综合生成的 IP 核 [q8_gemv_ip.zip](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/export/q8_gemv_ip.zip) 包含 `151` 个可综合 Verilog RTL 模块。本节选取直接体现 Zynq-7020 硬件资源映射与总线握手的三个核心综合 RTL 片段说明底层电路实现。

#### 4.2.1 DSP48E1 三级流水乘加与 `use_dsp="no"` LUT 乘法器 RTL

源自 `hdl/verilog/q8_gemv_accel_mac_muladd_8s_8s_16s_17_4_1.v` 与 `hdl/verilog/q8_gemv_accel_mul_8s_4s_12_1_1.v`：

```verilog
// 1. 综合映射至 Zynq-7020 DSP48E1 硬核的三级流水有符号乘加器 RTL
module q8_gemv_accel_mac_muladd_8s_8s_16s_17_4_1_DSP48_0(
    input  wire        clk, rst, ce,
    input  wire [7:0]  in0, in1,
    input  wire [15:0] in2,
    output wire [16:0] dout
);
    wire signed [24:0] a = $signed(in0);
    wire signed [17:0] b = $signed(in1);
    wire signed [47:0] c = $signed(in2);
    reg  signed [24:0] a_reg;
    reg  signed [17:0] b_reg;
    reg  signed [42:0] m_reg;
    reg  signed [47:0] p_reg;
    always @(posedge clk) begin
        if (ce) begin
            a_reg <= a;
            b_reg <= b;
            m_reg <= a_reg * b_reg;
            p_reg <= m_reg + c;
        end
    end
    assign dout = p_reg[16:0];
endmodule

// 2. 显式禁止 DSP 综合属性，强制将 W4A8 窄位宽乘法映射至 LUT Fabric
(* use_dsp = "no" *) module q8_gemv_accel_mul_8s_4s_12_1_1 #(
    parameter din0_WIDTH = 8, parameter din1_WIDTH = 4, parameter dout_WIDTH = 12
)(
    input  wire [din0_WIDTH-1:0]  din0,
    input  wire [din1_WIDTH-1:0]  din1,
    output wire [dout_WIDTH-1:0]  dout
);
    assign dout = $signed(din0) * $signed(din1);
endmodule
```

#### 4.2.2 AXI4-Lite 控制接口写事务有限状态机 RTL

源自 `hdl/verilog/q8_gemv_accel_control_s_axi.v`，实现 PS 端经由 `M_AXI_GP0` 配置加速核物理基址与启动信号的 AXI4-Lite 三态握手状态机：

```verilog
localparam WRIDLE = 2'd0, WRDATA = 2'd1, WRRESP = 2'd2, WRRESET = 2'd3;
assign AWREADY = (wstate == WRIDLE);
assign WREADY  = (wstate == WRDATA);
assign BVALID  = (wstate == WRRESP);
assign BRESP   = 2'b00; // OKAY

always @(posedge ACLK) begin
    if (ARESET)       wstate <= WRRESET;
    else if (ACLK_EN) wstate <= wnext;
end
always @(*) begin
    case (wstate)
        WRIDLE: wnext = AWVALID           ? WRDATA : WRIDLE;
        WRDATA: wnext = WVALID            ? WRRESP : WRDATA;
        WRRESP: wnext = (BREADY & BVALID) ? WRIDLE : WRRESP;
        default: wnext = WRIDLE;
    endcase
end
```

#### 4.2.3 底层 Verilog 硬件映射机制解释

1. DSP48E1 三级流水寄存器吸收：综合器自动将 `a_reg`、`b_reg`、乘法级 `m_reg` 与 48 位累加输出 `p_reg` 全部吸收至单个 `DSP48E1` 硬核内部寄存器链，使 `100 MHz` 关键路径无需跨越外部布线，直接保障 `+0.435 ns` 建立时间裕量。
2. `(* use_dsp = "no" *)` 混合布线与 AXI4-Lite 确定性握手：`W4A8` 高 8 路 `8s x 4s` 乘法器通过综合属性强制映射至 Slice LUT，突破 220 个 DSP 上限；`control_s_axi` 写状态机严格按 `AW`、`W`、`B` 三通道握手，确保 PS 侧高频配置 `0x43C00000` 控制寄存器零丢失。

### 4.3 手写可综合 Verilog RTL 与 XDC 物理引脚约束

#### 4.3.1 手写 Verilog RTL 源码 `gemv_activity_led.v` 与 XDC 约束 `pynq_z2.xdc`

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

配套物理引脚约束文件位于 [pynq_z2.xdc](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/constraints/pynq_z2.xdc)，将四路状态输出绑定至 PYNQ-Z2 板载 `LVCMOS33` 管脚：

```tcl
set_property -dict { PACKAGE_PIN R14 IOSTANDARD LVCMOS33 } [get_ports { led[0] }]
set_property -dict { PACKAGE_PIN P14 IOSTANDARD LVCMOS33 } [get_ports { led[1] }]
set_property -dict { PACKAGE_PIN N16 IOSTANDARD LVCMOS33 } [get_ports { led[2] }]
set_property -dict { PACKAGE_PIN M14 IOSTANDARD LVCMOS33 } [get_ports { led[3] }]
```

#### 4.3.2 工作逻辑与时序引脚约束解释

1. 时钟心跳分频与上升沿脉宽展宽：在 Zynq `FCLK_CLK0 = 100.000 MHz` 约束时钟域下，27 位分频器驱动 `LD0` 以 `1 Hz` 闪烁确认比特流与时钟树就绪；单拍寄存 `irq_prev` 捕获 `q8_gemv_accel` 完成中断 `kernel_irq` 的上升沿，将微秒级中断展宽为 `150 ms` 可视脉冲点亮 `LD1`，并驱动 5 位计数器 `call_cnt` 在 `LD2` 与 `LD3` 输出单次调用与每 16 次调用节拍。
2. 物理管脚电平约束：`pynq_z2.xdc` 显式锁定 `R14`、`P14`、`N16`、`M14` 四颗板载指示灯管脚及 `3.3 V LVCMOS33` 电平标准，保障实机运行与答辩演示阶段可直接观测 PL 硬件吞吐活动。

### 4.4 Vivado Zynq-7020 硬件互联与面积优先综合脚本

#### 4.4.1 Zynq PS7 四路 `AXI-HP` 总线互联与面积优化综合 Tcl 源码

源文件位于 [build_bitstream.tcl](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/vivado/build_bitstream.tcl)，完整描述 Zynq-7020 处理系统硬核配置、四路独立 64 位 `SmartConnect` 高性能直连、中断挂接、确定性 `0x43C00000` 地址分配以及面积优先布局布线策略：

```tcl
# 1. Zynq-7000 PS7 配置：100 MHz 主时钟、16 位 525 MHz DDR3 及四路 64 位 S_AXI_HP0..3
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP1 {1} CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP2 {1} CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP3 {1} CONFIG.PCW_S_AXI_HP3_DATA_WIDTH {64} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {525} \
] [get_bd_cells ps7]

# 2. 四通道独立 64 位 SmartConnect 零竞争桥接至 PS S_AXI_HP0..3
for {set ch 0} {$ch < 4} {incr ch} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_hp${ch}
    connect_bd_intf_net [get_bd_intf_pins gemv0/m_axi_gmem${ch}] [get_bd_intf_pins smc_hp${ch}/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_hp${ch}/M00_AXI]   [get_bd_intf_pins ps7/S_AXI_HP${ch}]
}

# 3. 挂载手写 Verilog LED 模块、锁定控制基址 0x43C00000 并执行面积优先综合布局布线
create_bd_cell -type module -reference gemv_activity_led led_mon0
connect_bd_net [get_bd_pins gemv0/interrupt] [get_bd_pins led_mon0/kernel_irq]
set_property offset 0x43C00000 $ctrl_seg
set_property strategy Flow_AreaOptimized_high [get_runs synth_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE ExploreArea [get_runs impl_1]
```

#### 4.4.2 硬件系统集成与面积优先综合策略解析

1. 四路物理隔离的 `AXI-HP` 直连拓扑：脚本文档为 `gemv0` 的四个 64 位主端口 `m_axi_gmem0` 至 `m_axi_gmem3` 分别实例化独立的一对一 `SmartConnect` 并直连 Zynq PS7 的 `S_AXI_HP0` 至 `S_AXI_HP3`，避免共享交叉开关带来的仲裁阻塞，配合 16 位 `525 MHz` DDR3 与 `100 MHz` 同步时钟域实测跑出 `89.0%` 物理读带宽。
2. 面积优先综合收敛策略：针对第四版核高密度布线需求，显式开启 `Flow_AreaOptimized_high` 综合策略与 `ExploreArea` 优化指令，在最终布局布线中将 Slice LUT 从 HLS 估算的 `81.71k` 压缩至实测 `39,870` 即 `74.94%`，顺利实现 `0 / 146,699` 零时序违例收敛。

### 4.5 AXI-Lite 寄存器映射与软硬件协同接口概要

#### 4.5.1 `0x43C00000` 硬件控制寄存器映射表

依据综合导出的硬件头文件 [xq8_gemv_accel_hw.h](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/export/xq8_gemv_accel_hw.h)，PS 端驱动直接通过内存映射 I/O 读写以下物理偏移地址即可完成零拷贝硬件触发：

| 物理偏移地址 | 寄存器名 | 位宽与方向 | 硬件功能定义 |
| :--- | :--- | :---: | :--- |
| `0x00 / 0x04 / 0x08` | `AP_CTRL / GIE / IER` | `32-bit R/W` | 控制 `ap_start`、`ap_done`、`ap_idle` 状态位与完成中断使能 |
| `0x10 / 0x1c` | `X_IN / BIAS_IN` | `64-bit R/W` | 指向板载 DDR3 CMA 非缓存激活槽位与偏置池物理基址 |
| `0x28 ~ 0x4c` | `W0 ~ W3` | `4 x 64-bit R/W` | 四通道分条权重在 100 MB CMA 权重池中的物理起始地址 |
| `0x58 ~ 0x7c` | `Y0 ~ Y3` | `4 x 64-bit R/W` | 四通道输出写回地址，绑定至双槽独立页对齐 CMA 输出池 |
| `0x88 ~ 0xa8` | `N / ROWS / BATCH / ACT / FLAGS` | `5 x 32-bit R/W` | 矩阵维度、批量大小、激活模式以及 `w4_mode/has_bias/out_q8` 位域 |
| `0xb0 ~ 0xe0` | `BEST_IDX0 ~ BEST_IDX3` | `4 x 32-bit R` | 片上四通道 Argmax 归并结果，跳过词表浮点写回时直接读出 |

#### 4.5.2 软硬件协同运行时与主机接口交互要点

1. 板端 PS 第六版零拷贝运行时：源码位于 [fpga_gemv_driver.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/fpga_gemv_driver.hpp) 与 [tensor_server.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/tensor_server.cpp)，向上层提供 24 字节定长第六版二进制张量协议，向下直接读写上表 MMIO 寄存器并管理 100 MB CMA 权重池、Ping-Pong 双槽输出缓存失效、64 位线性顺序回填 `out_q8` 以及 12 条 Cortex-A9 NEONv1 无分支 `rx_fp16` 融合回传。
2. 主机侧通用算子库 `fpga_torch 0.7.0`：源码位于 [src/fpga_torch](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/__init__.py)，通过 `offload_module` 透明替换 `FusedFFN` 与 `CompactSubgraph`，所有 CPU 回退权重封装在普通元组内避免 `.cuda()` 拉回显存；同时提供按形状复用临时 CMA 句柄实现 `0 B` 泄漏、断线 `Circuit-Breaker` 熔断回退、`FpgaLinearAutograd` STE 反向传播以及纯主机原语子包 `fpga_torch.pipeline`。
3. MinerU 三级异构调度器：源码位于 [cpm_pipeline.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/mdtrans_pipe/cpm_pipeline.py)，对外暴露统一入口 `run_baseline`、`run_cpm_cpu` 与 `run_cpm_fpga`，通过 `q0 = 2` 与 `q1 = 8` 有界队列、Johnson 流水车间排序及 `1.5 GiB` 文档级显存门控驱动三端协同。

## 第五章 测试用例、测试目的与实测结果

### 5.1 硬件综合时序与片上资源验证

测试目的为验证第四版 `Q8_0/W4A8` 双模式加速核在 `xc7z020clg400-1` 芯片与 `100.000 MHz` 目标时钟下能否达成全零违例 Timing Closure，并量化第一至第四版比特流的片上资源演进与五轮 HLS 综合收敛轨迹。实测 Vivado 2026.1 布局布线结果如图 5-1 所示，全部 `146,699` 个时序终点零违例。

![图 5-1 Zynq-7020 Vivado v1 至 v4 资源演进与五轮 HLS 时序收敛](figures/fig1_vivado_hw_evolution.png)

图 5-1 溯源标注：MATLAB 绘图脚本为 [plot_fig1_hw_evolution.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig1_hw_evolution.m)，数据源自 [utilization.rpt](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/utilization.rpt)、[timing_summary.rpt](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/timing_summary.rpt) 与 [FPGA_V4_W4A8_OPTIMIZATION_REPORT.md](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/FPGA_V4_W4A8_OPTIMIZATION_REPORT.md)。

| 核心硬件收敛指标 | v1 比特流 | v2 比特流 | v3 比特流 | v4 终版比特流 | 芯片上限与占比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Slice LUT / Flip-Flop | `18,477 / 22,400` | `22,601 / 24,047` | `28,860 / 31,116` | `39,870 / 46,403` | `74.94% / 43.61%` |
| BRAM36 / DSP48E1 | `28 / 68` | `28 / 76` | `66 / 176` | `120 / 212` | `85.71% / 96.36%` |
| 100 MHz WNS / WHS | `+1.216 / +0.017 ns` | `+0.329 / +0.008 ns` | `+0.590 / +0.011 ns` | `+0.435 / +0.017 ns` | `0 / 146,699` 零违例 |

### 5.2 同板语言模型端到端 Decode 验证

测试目的为在相同 PYNQ-Z2 开发板上运行 `TinyStories-15M` 完整自回归解码与逐层流式 Prefill/Decode 拆分协同，消除外部主机干扰，纯硬件量化 PL 加速核相对板载双核 ARM Cortex-A9 的真实提速与 DDR3 带宽利用率如图 5-2 所示，全部生成 Token 与参考实现严格一致。

![图 5-2 PYNQ-Z2 同板 TinyStories-15M 解码吞吐跃迁与物理带宽饱和度](figures/fig2_tinystories_same_board.png)

图 5-2 溯源标注：MATLAB 绘图脚本为 [plot_fig1_hw_evolution.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig1_hw_evolution.m)，数据源自 [bench_phase2_fpga_accel.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_phase2_fpga_accel.json) 与 [FPGA_ARCHITECTURE_NOTE.md](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/FPGA_ARCHITECTURE_NOTE.md)。

1. 同板端到端 64 Token 解码吞吐：ARM FP32 基线为 `10.88 tok/s`，ARM NEON INT8 为 `23.25 tok/s`，FPGA v1 为 `43.75 tok/s`，升级 Zero-Bubble 四级 `DATAFLOW` 与片上 Argmax 后的 FPGA v2 达到 `89.36 tok/s`，较 ARM FP32 提速 `8.26x`，较 ARM NEON 提速 `3.78x`。
2. 词表头物理读带宽饱和度：32000 维 `wcls` 投影含片上 Argmax 耗时由 `11.87 ms` 压至 `5.23 ms`，有效读带宽达 `1.868 GB/s`，逼近 16 位 525 MHz DDR3 理论上限 `2.10 GB/s` 的 `89.0%`。
3. 异构拆分协同与流式 Prefill：词表投影与主干异构拆分吞吐达到 `126.44 tok/s` 较 ARM NEON 快 `5.35x` 且零占显卡；68 Token 提示词逐层流式 PD 就绪时延由 `76.26 ms` 降至 `45.28 ms`，暴露 `KV Cache` 气泡缩减 `79.3%`。

### 5.3 `fpga_torch 0.7.0` 算子库与第六版板端特性专项验证

测试目的为量化验证 `fpga_torch 0.7.0` 与板端 `tensor_server v6` 在批量权重复用、`W4A8` 叠加 `out_q8` 紧凑子图直通、融合 NEON 半精度回传、零 CMA 泄漏及断线 `Circuit-Breaker` 熔断上的实机收益。全部三组核心曲线与实测对照如图 5-3 与下表所示，所有回归单元测试一次全绿通过。

![图 5-3 fpga_torch 0.7.0 批复用带宽扩展、融合 NEON rx_fp16 收益与紧凑子图直通对比](figures/fig3_fpga_torch_operator_scaling.png)

图 5-3 溯源标注：MATLAB 绘图脚本为 [plot_fig2_fpga_torch_ops.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig2_fpga_torch_ops.m)，数据源自 [bench_fpga_torch_unit_v4.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_torch_unit_v4.json) 与 [bench_v6_features.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_v6_features.json)。

| 专项验证用例 | 旧版或软件基线 | 第六版实机结果 | 精度或可靠性指标 |
| :--- | :---: | :---: | :---: |
| `W4A8 FusedFFN` 批量 `4 / 16` | v3 Q8 `8.418 ms` | `1.790 / 6.912 ms` 板端，等效 `11.86 / 12.29 GB/s` | 余弦相似度 `0.995557 / 0.995448` |
| 紧凑子图 `PreLN-FFN B=64` | Q8 `16.73 ms` / `0.56 MB` | `W4 + out_q8` `9.00 ms` / `0.28 MB` | 提速 `1.86x`，CMA 减半，余弦 `0.999842` |
| 融合 NEON `rx_fp16 B=64 / 256` | FP32 `38.13 / 132.85 ms` | FP16 `36.11 / 121.08 ms`，净提速 `+5.3% / +8.9%` | FP32 与 FP16 余弦 `0.999998` |
| `functional.fpga_linear` 50 次循环 | 旧版持续递增泄漏 | 第 1 次与第 50 次均恒定 `0.0352 MB` | CMA 增长严格 `0.000000 MB` |
| 断线故障注入与离线回退 | 旧版直接抛错中断 | 触发 `Circuit-Breaker` 自动回退 CPU FP32 | 输出最大绝对误差 `0.000000` |

### 5.4 MinerU 全量 90 页三基线对照与 `Slack Time` 压缩潜力分析

测试目的为在全部 4 篇工程与学术 PDF 共 90 页、分块大小统一为 12 页的真实工作负载上，以全新独立隔离子进程实测原始串行、纯主机 CPU 并行、单卡 FPGA v6 基础并行及零气泡调度优化四组配置，完整检验端到端速度、VRAM 安全、主机内存与 `Slack Time` 压缩潜力。

#### 5.4.1 客观实测结果

三基线全维度指标对比与 `Slack Time` 动态压缩曲线及按步骤分层贡献如图 5-4、图 5-5 与核心对照表所示。

![图 5-4 MinerU 90 页四文档三基线核心耗时、GPU 占空比、显存内存双维安全与 CPU 负载对比](figures/fig4_three_baselines_metrics.png)

图 5-4 溯源标注：MATLAB 绘图脚本为 [plot_fig3_three_baselines.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig3_three_baselines.m)，数据源自 [bench_three_baselines_all.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_three_baselines_all.json) 与 [bench_b3_fpga_cpm_v6_q8opt.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_b3_fpga_cpm_v6_q8opt.json)。

| 核心评测维度 | 1. 原始串行 | 2. CPU 并行 | 3A. FPGA v6 基础 | 3B. FPGA 零气泡 | 最优较串行 / CPU 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 总墙上 / 核心执行 | `192.8 / 182.7 s` | `349.2 / 339.3 s` | `176.2 / 164.2 s` | `171.2 / 160.9 s` | 快 `1.135x` / 快 `2.108x` |
| GPU VLM 占空比 | `84.7%` | `45.2%` | `97.6%` | `99.6%` | `+14.9%` / `+54.4%` |
| GPU 峰值 VRAM / 主机 RAM | `8179.6 / 5186.6 MB` | `6479.6 / 5552.8 MB` | `7683.6 / 4474.3 MB` | `7601.6 / 4497.0 MB` | VRAM 降 `578 MB`，RAM 最低 |
| 进程平均 CPU 逻辑核 | `1.37 核` | `14.78 核` | `1.62 核` | `1.64 核` | 较 CPU 并行降 `9.0x` |
| 全局 `Slack Time` / 公式 | 串行无并行 / `212/52` | `-185.8 s` / `207/51` | `+28.9 s` / `212/52` | `+18.6 s` / `212/52` | 零气泡满载且公式 `100%` 对齐 |

![图 5-5 GPU 关键路径压缩潜力折线分析与按步骤分层的 Slack Time 贡献剖析](figures/fig5_slack_potential_and_breakdown.png)

图 5-5 溯源标注：MATLAB 绘图脚本为 [plot_fig4_slack_analysis.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig4_slack_analysis.m)，数据源自 [bench_three_baselines_all.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_three_baselines_all.json) 与 [bench_b3_fpga_cpm_v6_q8opt.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_b3_fpga_cpm_v6_q8opt.json)。

#### 5.4.2 机制归因与客观实验结论

结合图 5-4 与图 5-5 的实测分布，可以得出四项边界清晰的工程结论：

1. **脱离 FPGA 的纯 CPU 并行流水因两段式 OCR 剪刀差在工程上不可行**：基线二虽释放了 `1700 MB` VRAM，但被迫将整套辅模型全迁至 Host CPU。在分块级 `s4_ocr_ms` 检测阶段，基线二 CPU 耗时 `23.41 s` 尚与基线三的 `23.30` 至 `33.03 s` 处于同一量级；真正引爆崩盘的是文档收尾 `finalize_middle_json` 中的 `PaddleOCR text_recognizer` 图表与表格裁片识别，纯 CPU 推理较 GPU 慢约 `690` 倍，单篇 `03_gear_design_29p` 的 `93` 张裁片即产生高达两百余秒的收尾阻塞，全量 90 页累计造成 `121.34 s` 队列反压饿死与 `64.14 s` 尾阻塞，吃满 `14.78` 核并将主机 RAM 推高至 `5552.8 MB`，全局 `Slack Time = -185.8 s`。如图 5-5(a) 所示，即便将 GPU VLM 压缩 `60%`，纯 CPU 方案端到端耗时仍被锁死在 `339.3 s` 毫无收益；而基线三恰恰借助 FPGA 卸载与显存编排腾出的 `578.0 MB` 安全空间把 `ocr_rec` 稳妥留在 GPU 上，将该段收尾压降至不足 `1 s`。
2. **单卡 FPGA v6 与零气泡调度达成满载协同与双维安全**：调度优化后全部 9 个分块从 `0.35 s` 至 `160.70 s` 实现严格零间隙无缝衔接，GPU VLM 占空比推升至 `99.6%`，执行耗时压降至 `160.935 s` 较串行快 `1.135x` 且较纯 CPU 快 `2.108x`，峰值 VRAM 压离红线 `578.0 MB` 且主机 RAM 为全场最低，单卡 `pynq1` 仅耗 `5.06 MB` CMA 便在板端 `0.980 s` 内完成 `1268` 次矩阵算子。
3. **零气泡版 `Slack Time` 较基础版减少 `10.3 s` 的深层机制归因**：实测数据显示，升级至 `99.6%` 满载后，PYNQ-Z2 FPGA 板端自身耗时始终恒定在 `0.980 s` 未受任何扰动，而残留在 RTX 4060 默认 CUDA 流上的未卸载 `S3` 层与 `S4` 算子因失去原先 `3.45 s` 反压空档与分块清缓存间歇，全程与满载 VLM 迎头争抢 GPU SM 算力，导致 `S3 + S4` 净增 `22.9 s` 仅被 `S2` 省下的 `12.6 s` 部分抵消。这属于以富余非关键路径裕量换取 `3.22 s` 真实端到端加速的良性权衡，同时反向证实了 FPGA 物理独立算力域的抗争抢优势。
4. **当前局限与双卡 8-FFN 压缩潜力边界**：受限于单卡仅卸载 2 层 `Transformer FFN` 及 Windows WDDM 默认流共享约束，当前单卡拐点位于 GPU VLM 压缩 `11.6%` 处如图 5-5(b) 所示。若接入第二块 PYNQ-Z2 并将 `UniMERNet` 全部 8 层 FFN 乃至阅读顺序层彻底剥离至物理隔离的 FPGA 域，辅模型侧车总耗时有望压低至 `72.0 s` 区间，正 `Slack Time` 将跃升至 `+88.3 s`，为未来 TurboMind VLM 量化与合批优化释放高达 `55.1%` 的端到端压缩潜能。

### 5.5 零重编译双端队列工作窃取：单卡 FPGA 从低占空比脉冲到 `93.9%` 连续满载演进

前述第 5.4 节完整保留了单卡 PYNQ-Z2 在 MinerU 中的显存保护型脉冲卸载方案，其板端有效运行仅 `0.980 s` 占全流程 `0.6%`，直观反映出仅将单卡作为同步侧车挂件时片上算力大量闲置。为在严格等量任务与零 Vivado 重编译前提下验证单卡 FPGA 连续满载运行相对同等无 FPGA 流水的独立净加速，系统基于冻结第四版比特流构建了固定 `N = 64` 分块双端队列异构工作窃取架构：RTX 4060 从队列头部顺序取块执行，PYNQ-Z2 从 `t = 0` 起同步从队列尾部反向连续窃取，并在每次出队前执行在途余量防拖尾水位门禁 `r_gpu + rem_after * T_gpu_ema >= 1.05 * T_board_ema`。

![图 5-6 64 分块双端队列工作窃取三臂实测耗时、对向合拢轨迹与 93.9% 连续满载遥测](figures/fig6_dual_deque_workstealing.png)

图 5-6 溯源标注：MATLAB 绘图脚本为 [plot_fig6_dual_deque_workstealing.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig6_dual_deque_workstealing.m)，数据源自 [bench_dual_deque_workstealing.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_dual_deque_workstealing.json) 及 `docs/live_traces/` 下三份无覆盖实测 CSV 轨迹。

| 双端工作窃取对照臂 | 总墙上耗时 | 相对纯 GPU 提速 | 相对同板 ARM 提速 | GPU / 板卡块数 | 板卡连续占空比 | 总 Token 与聚合吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ws_gpu_only` 无锁纯 GPU | `30.950 s` | `1.000x` | 基准 | `64 / 0` | `0.0%` | `6144` / `198.51 tok/s` |
| `ws_gpu_arm` 同板 ARM NEON | `27.958 s` | `1.107x` 省 `9.7%` | `1.000x` | `58 / 6` | `90.3%` | `6144` / `219.75 tok/s` |
| `ws_gpu_fpga` 第四版 PL 硬核 | `22.220 s` | `1.393x` 省 `28.2%` | `1.258x` 省 `20.5%` | `47 / 17` | `93.9%` | `6144` / `276.51 tok/s` |

1. **连续满载净加速与演进对照**：相比 MinerU 原版低占空比脉冲卸载的 `0.6%`，双端工作窃取将单卡 PYNQ-Z2 有效连续占空比跃升至 **`93.9%`**，以 `16.48 MB` CMA 常驻 `43` 个矩阵并在板端 `19.95 s` 内连续完成 `70,176` 次 PL 矩阵算子，独自承接 `17 / 64` 块即 **`26.6%`** 总任务量，使板载 `LD1` 绿灯全程连续常亮；端到端总耗时从纯 GPU `30.950 s` 实降至 **`22.220 s`** 净缩时 **`28.2%`** 提速 **`1.393x`**，相对同框同板 ARM NEON 窃取亦净提速 **`1.258x`**。
2. **防拖尾收口、数值保真与公平边界**：防拖尾门禁在 `t = 20.88 s` 精准停取，使板卡与 GPU 在 `22.22 s` 几乎同步收尾零尾拖挂；抽检窃取文本全部流畅无乱码且分块 `#62` 与 `ARM Q8` 达成 `97 / 97` 逐位一致，近相等候选词元处受第四版核 `ap_fixed<36, 16>` 定点累加器相对浮点约 `10^-3` 舍入差异产生正常自回归分支；本对照严格界定于单流 `B = 1` PyTorch Eager FP32 逐请求生成与零主机 CPU 推理外置硬核解码场景，板内速率 `81.79 tok/s`、端到端墙钟 `78.25 tok/s`。

### 5.6 纯原生 MinerU 三模型同驻高占空流水演进

针对第 5.4 节旧版 `b3_fpga_cpm` 仅卸载两层 FFN 且锁死 `fpga_max_batch = 4` 导致板端占空仅 `0.6%` 的局限，本节在不引入任何非转写外挂任务、不重编译第四版比特流且严格剔除混合模式下被丢弃死算子 `ReadingOrder` 的反作弊前提下，重构为纯原生 MinerU 四级异构流水架构 `b3_fpga_native`。系统将 `PP-DocLayoutV2` 的 `6` 层 `RT-DETR Decoder` ReLU FFN、`UniMERNet-small` 解码器全部 `8` 层 FFN 与 Swin 编码器 `layers.3` 全部 `6` 层 `BertFusedFFN` 共计 `20` 个融合块与 `69.21 M` 参数以 `W4A8` 同驻单板 `37.12 MB` CMA 池，配合 `S2 || S3/S4` 双级并发流水、标准 Johnson 升序排程、`4` 页首块预热、仅保留 `ocr_rec` 驻留 GPU 释出显存将 `vlm_cache_ratio` 放宽至 `0.45` 以及自适应 `rx_fp16` 门控。全量 90 页五臂对照结果如图 5-7 与汇总表所示。

![图 5-7 纯原生 MinerU 三模型同驻高占空流水五臂实测对比、效率跃升与 2 Hz 硬件遥测轨迹](figures/fig7_mineru_native_tier1.png)

图 5-7 溯源标注：MATLAB 绘图脚本为 [plot_fig7_mineru_native_tier1.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig7_mineru_native_tier1.m)，数据源自 [bench_mineru_native_summary.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_mineru_native_summary.json) 与 `docs/live_traces/b3_fpga_native_all_20261225_144014.csv`。

| 全量 90 页对照臂 | 核心执行 / 总耗时 | GPU VLM 占空 | 峰值 VRAM | 平均 CPU 核 | 单板 CMA 与板端实算 | 板端占空 / 墙钟占空 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `b1_serial` 原始串行 | `182.68 / 192.83 s` | `84.7%` | `8179.6 MB` | `1.37 核` | `0 MB` / `0 s` | `0.0%` / `0.0%` |
| 2. `b2_cpu_cpm` 旧 CPU 并行 | `339.33 / 349.20 s` | `45.2%` | `6479.6 MB` | `14.78 核` | `0 MB` / `0 s` | `0.0%` / `0.0%` |
| 3. `b3_fpga_cpm` 旧 FPGA 脉冲 | `160.94 / 171.21 s` | `99.6%` | `7601.6 MB` | `1.64 核` | `5.06 MB` / `0.98 s` | `0.6%` / `3.8%` |
| 4. `b2_cpu_fixed` 无 FPGA 解耦对照 | `155.97 / 163.53 s` | `99.7%` | `7087.6 MB` | `4.28 核` | `0 MB` / `0 s` | `0.0%` / `0.0%` |
| 5. `b3_fpga_native` 纯原生三模型 FPGA | `158.17 / 168.57 s` | `99.7%` | `7197.6 MB` | `4.15 核` | `37.12 MB` / `65.34 s` | `41.3%` / `48.5%` |

1. **双胜端到端速度与显存安全**：纯原生三模型流水将 90 页核心执行压降至 **`158.17 s`**、总耗时 **`168.57 s`**，较原始串行 `182.68 s` 提速 **`1.155x`** 净省 **`24.51 s`**，且较旧版 `b3_fpga_cpm` 再省 **`2.77 s`**，GPU VLM 占空比高达 **`99.7%`** 严格零尾拖挂；整卡峰值显存压至 **`7197.6 MB`**，较串行直省 **`982.0 MB`**、较旧版再省 **`404.0 MB`**。
2. **68.8 倍纯原生硬件占空跃升与零漂移精度**：在剔除锁等双计的严格硬件口径下，单卡 PYNQ-Z2 于 `37.12 MB` CMA 内稳定执行 `13,612` 次 PL 矩阵算子与 `241,548` 批量行，纯板端硬件计算时长由 `0.98 s` 飙升至 **`65.34 s`**，板端硬件占空比达 **`41.3%`** 较旧版 `0.6%` 跃升 **`68.8x`**，RPC 墙钟占空比达 **`48.5%`**，板墙计算效率由 `16.1%` 跃升至 **`85.2%`**，等效 Q8 权重复用带宽达 **`10.91 GB/s`**；全量公式识别结果与公平解耦对照组 `b2_cpu_fixed` 保持 `207 / 51` 完全一致。
3. **诚实归因与公平对照边界**：实测同样完整披露了 24 核 Core i9 主机下同等架构无 FPGA 对照组 `b2_cpu_fixed` 可达 `155.97 s`，证明端到端压缩受 RTX 4060 主干 VLM 的 `155.5 s` 物理窗口支配；引入 PYNQ-Z2 纯原生三模型卸载的核心实证价值在于，在不拉长 VLM 关键路径且双胜原始串行与旧版 FPGA 方案的前提下，把高达 `69.21 M` 必要矩阵参数与 `65.34 s` 真实计算稳定迁移至外置低功耗硬核并持续降低宿主机 CPU 负载。

### 5.7 零 GPU 路线甲均衡增强版：板内闭环 8 层解码器与同芯片十倍实测

为剥离桌面级独立显卡的算力掩蔽效应，并严格面向 EDA 课程设计中板端连续高占空、主机轻载与低通信往返的核心指标，系统进一步构建了零 GPU 显存占用的纯 FPGA 路线甲均衡增强版。系统在冻结第四版比特流零重编译的前提下，将 `UnimerMBartDecoder` 全部 8 层 80 个静态权重矩阵与五万词表 `lm_head` 共 `81` 个矩阵打包为 `57` 个四通道连续内存句柄常驻单板 `76.64 MiB`，并在板端第七版服务中实现闭环引擎 [unimer_decoder_engine.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/unimer_decoder_engine.hpp)，所有静态矩阵乘全部锁定在 Zynq-7020 可编程逻辑核中执行，片上经由 `out_q8` 串联 FFN 与四路硬件 `ACT_ARGMAX` 选词，同时在同一 `100 MB` 连续内存池内并驻 `PP-DocLayoutV2` 的 `RT-DETR` 六层占 `1.69 MiB` 与 `HGNetv2 stages.3` 一乘一稠密卷积占 `3.56 MiB`，合计常驻 `81.88 MB` 与 `110.38 M` 参数，每四条公式仅与主机进行一次视觉特征头传 `756.0 KB` 与一次词元编号尾回，彻底消除层间千兆网络往返。

![图 5-8 路线甲均衡增强版同芯片十倍加速、十六页占空比跃迁、网流坍塌与单板内存布局](figures/fig8_route_a_closed_loop_and_samechip.png)

图 5-8 溯源标注：MATLAB 绘图脚本为 [plot_fig8_route_a_closed_loop.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig8_route_a_closed_loop.m)，数据源自 [bench_unimer_pl_vs_arm.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_unimer_pl_vs_arm.json)、[bench_fpga_pure_demo_02_legacy.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_pure_demo_02_legacy.json) 与 [bench_fpga_route_a.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_route_a.json)。

| 零 GPU 十六页实测与同芯片对照项 | 旧版逐层远程调用 | 初代闭环 v1 | 连续批加双槽乒乓纯 FPGA 优先调度 | 相对旧版 / 初代增益 |
| :--- | :---: | :---: | :---: | :---: |
| 同芯片 `B=4` 行间二十步耗时 | 缓存 ARM `23.49 s` | PL `2.49 s` | NEON 优化 PL `1.99 s` | 同芯片实测提速 `11.80x` |
| 同芯片 `B=4` 行内全序列耗时 | 缓存 ARM `29.77 s` | PL `2.91 s` | NEON 优化 PL `2.32 s` | 同芯片实测提速 `12.82x` |
| 十六页 `02` 核心执行 / 总耗时 | `187.05 / 191.20 s` | `149.71 / 152.17 s` | `96.84 / 102.61 s` | 提速 `1.932x` / 提速 `1.546x` |
| 板端实算 / 双槽重叠 / 硬件步数 | `131.41 s / 0 s / 10,339` | `134.64 s / 0 s / 1,335 步` | `86.31 s / 20.44 s / 880 步` | 步数直降 `34.1%`，重叠 `23.7%` |
| 板端占空 / 墙钟占空 / 主机占比 | `70.3% / 75.4% / 24.6%` | `89.9% / 91.6% / 8.4%` | `89.1% / 90.7% / 9.3%` | 零显存、全页零回退且主机压入一成内 |
| PL 活跃占空 / 板墙计算效率 | 逐层单步 / `93.2%` | `56.1% / 98.2%` | `72.5% / 98.3%` | 双口径诚实披露，效率高达 `98.3%` |
| 总网流 / 解码批数 / 常驻 CMA | `509.2 MB / 10,339 次 / 78.3 MB` | `221.6 MB / 27 批 / 81.9 MB` | `146.1 MB / 5 批 / 81.28 MB` | 总网流直降 `71.3%`，解码仅 `5` 批 |
| 版面框数 / 公式数 / 主机回退 | `329 框 / 102 式 / 0` | `329 框 / 102 式 / 0` | `329 框 / 102 式 / 0` | 零漏框零乱码，`S2` 回退严格为零 |

1. **同芯片十二倍实测证明与五项 NEON 压榨**：为杜绝读取非缓存连续内存人为拖慢处理器基线的反作弊隐患，同芯片对照臂严格采用缓存态只读文件映射加双核 ARM Cortex-A9 NEON 并共享预分配缓冲与连续批处理。经对板端 `LayerNorm`、向量量化、`vld4q_f32` 解交织与词表只读 `mmap` 全面 NEON 向量化及双槽预填跨注意力键值后，Zynq-7020 100 MHz 可编程逻辑对真实行间与行内四公式批分别取得 `11.80x` 与 `12.82x` 的纯硅片加速比，同时透明双口径披露十六页板内墙钟 PL 活跃占空为 `72.5%`、双槽软硬真重叠达 `20.44 s` 占 `23.7%`、非重叠累计工时 PL 占比为 `58.6%`。
2. **连续批处理、双槽乒乓加 `v4.1` 冷启动单次点火严守零回退底线**：借助主机端 Graham 降序排程、冷启动单次 8 公式点火、稳态 64 大池合并、延迟武装分块级优先级会话锁 `_PriorityBoardLock` 以及板端八槽连续批处理加双槽 `2 x B=4` 乒乓重叠，全文档 16 页共执行 `24` 次 `RT-DETR` 与 `8` 次 `HGNetv2` 聚合卷积全部落在 FPGA 硬件上且主机回退次数硬断言为零，102 条公式仅经 `5` 批头尾传输与 `880` 步硬件解码零乱码完成，核心执行由旧版 `187.05 s` 降至 `96.84 s` 净提速 `1.932x` 砍掉 `48.2%` 耗时，板端硬件占空比达 `89.1%`，墙钟占空比达 `90.7%`，主机未掩蔽占比压至 `9.3%`，板墙计算效率高达 `98.3%`，总千兆网流直降 `71.3%` 至 `146.1 MB`，单板常驻 `81.28 MB` 与 `109.25 M` 参数且峰值显存严格 `0.0 MB`。
3. **跨网络前移切点与共享内存前瞻边界**：经三方专家满四分钟正式联合评审确认，在单卡 `100 MiB` 连续内存与 `100 MHz` 现核约束下，强行把 `PP-DocLayoutV2` 浅层卷积或 `UniMER-Swin` 浅层阶段迁入板内会因 `32` 通道对齐违例、写回反压与系统调用风暴导致耗时恶化三至十二倍；同时由于行内小公式在 `800 x 800` 整页特征图上高度仅约 `1.1` 至 `1.4` 格已越过奈奎斯特极限，零重训与联合重训跨网共享视觉特征均在精度与算力盈亏线上不成立。工程上真正零损高效的四域共享内存方案为板端 `26.2 MB` 跨步键值缓存、板端 `100 MiB` 多模型共享权重池、主机渲染整页零拷贝视图以及带紧致去白边与精确宽高门禁的文档级公式去重缓存。

### 5.8 四代核心 Git 演化版本在 `pi0.6_origin` 上的纯 FPGA 同口径实测

通过 [bench_git_evolution_pi06.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/bench_git_evolution_pi06.py) 依次检出四代核心提交并切配对应板端服务，在十八页论文 `pi0.6_origin.pdf` 统一零显存纯 FPGA 口径下开展 `2 Hz` 采集，原始轨迹与统计汇总落盘于 [matlab_stats_summary.csv](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/git_evolution_pi06/matlab_stats_summary.csv)。

![图 5-9 四代核心版本在 pi0.6 论文上的纯 FPGA 同口径耗时、占空轨迹与统计分布](figures/fig9_git_evolution_pi06_benchmark.png)

图 5-9 溯源标注：严格采用 MATLAB 原生默认多色方案绘制，脚本为 [plot_fig9_git_evolution_pi06.m](file:///G:/EDA%20exp/exp_final_optimize_workflow/scripts/matlab/plot_fig9_git_evolution_pi06.m)。

| 核心演化版本 | 提交 | 核心耗时 | 提速 | 板端 / 墙钟占空 | `2 Hz` 瞬时负载均值与中位数 | 总网流与降幅 | `S2` 上板 / 回退 / 乱码 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V1 逐层 RPC | `816f2c1` | `702.22 s` | `1.00x` | `69.7% / 75.5%` | `65.0% +/- 27.9%` / `67.8%` | `1690.29 MB / 基准` | `26,010 / 0 / 0` |
| V2 闭环 `B=4` | `62e2e17` | `399.89 s` | `1.76x` | `96.7% / 97.5%` | `94.8% +/- 18.3%` / `100.0%` | `268.79 MB / -84.1%` | `54+72 / 0 / 0` |
| V3 连续批加乒乓 | `1fb3ce0` | `285.89 s` | `2.46x` | `91.1% / 91.8%` | `90.0% +/- 28.4%` / `100.0%` | `183.63 MB / -89.1%` | `30+10 / 0 / 0` |
| V4.1 冷启点火加 64 大池 | `b0a441c` | `273.29 s` | `2.57x` | `96.2% / 96.9%` | `95.3% +/- 19.2%` / `100.0%` | `183.63 MB / -89.1%` | `30+10 / 0 / 0` |

1. **端到端提速与网流坍塌**：从 V1 演进至 V4.1，核心耗时由 `702.22 s` 阶梯降至 `399.89 s`、`285.89 s` 与 `273.29 s`，最终达成 `2.57x` 加速净省 `428.93 s`，总网流由 `1690.29 MB` 降至 `183.63 MB` 缩减 `89.1%`，全篇 219 条公式零乱码且显存严守 `0.0 MB`。
2. **零回退红线下的最优调度闭环**：V4.1 在严格锁定全十八页 `30` 次 `RT-DETR` 与 `10` 次 `HGNetv2` 聚合卷积 100% 落板且零主机回退的基础上，仅在冷启动第 0 块触发单次 8 公式点火，稳态立即恢复 `max_queue_n = 64` 大池合并，并辅以延迟武装分块级优先级会话 `high_priority_session` 杜绝中段锁饥饿，最终将解码收口至 `7` 批 `2,742` 步、板端占空推高至 `96.2%`、墙钟占空达 `96.9%`、主机未掩蔽占比压至 `3.1%`、`2 Hz` 瞬时负载均值达全场最高 `95.3%` 且标准差收敛至 `19.2%`，较 V3 反超 `12.60 s`。

## 第六章 实验中遇到的问题和解决办法

### 6.1 Zynq-7020 组合逻辑 LUT 超限与五轮 HLS 综合收敛

在将第四版 `Q8_0/W4A8` 双模式解包、256 项片上 PWL 激活查找表以及流式组 32 `out_q8` 硬件重量化链路同步合入单核时，早期综合曾出现 DSP 达 392 个且 Vivado 组合 LUT 达 58,049 个超出芯片上限 53,200 个的严重溢出。经逐级拆解关键路径后采取四项硬件重构措施：将 8 路展开重量化改为单元素流水，以 `ap_fixed<36, 16>` 定点累加器移除浮点扩张逻辑，用 256 项查找表替代双路浮点除法，并将查找表与激活缓冲全部显式绑定至双口 BRAM。经五轮迭代后最终将资源精准压入芯片红线内，达成 `100.000 MHz` 下 `+0.435 ns` 建立时间裕量 WNS 与 `0 / 146,699` 零违例 Timing Closure。

### 6.2 双槽 CMA 输出缓冲偏移失效导致的缓存一致性脏读

在实现双槽乒乓重叠加隐藏 PS 后处理时，早期将两块输出槽位合在单次 `cma_alloc` 连续区域内仅靠地址偏移区分。实机测试发现当批量大于 4 切换至槽位 1 时，输出最大误差由 `0.0174` 骤升至 `3.20`。经排查 `libxlnk_cma` 底层驱动确认，其 `cma_invalidate_cache` 仅接受分配基址，对偏移地址的缓存失效调用静默无效导致 ARM 读出过期 L2 缓存脏数据。随后将 `y_buf_[0]` 与 `y_buf_[1]` 改为两块独立 4 KB 页对齐的 `cma_alloc` 分配并分别失效，误差立即恢复至 `0.0174`。

### 6.3 Cortex-A9 缺少硬件 FP16 指令导致的半精度回传负收益

在开启半精度网络回传 `rx_fp16` 以节省千兆网口传输耗时时，旧版采用逐元素带分支标量转换，实测在 78 万元素输出块上转换本身消耗约 `36 ms`，远高于千兆网口省下的 `12.5 ms`，造成 `-23.5 ms` 净负收益。读取板端 `/proc/cpuinfo` 确认 Zynq-7020 的 Cortex-A9 仅支持 `neon` 与 `vfpv3` 而不含硬件 FP16 扩展指令。为此在第六版服务端设计了 12 条 NEONv1 无分支整数位运算 `f32x4_to_f16x4` 并直接融合进 `untile_and_postprocess_f16` 寄存器写回路径，消除二次内存扫描并彻底扭转为正收益，批量 `256` 实测净提速 `8.9%`。

### 6.4 算子库回退副本滞留显卡与函数式 CMA 句柄泄漏

代码审计发现早期 `fpga_torch` 存在两类隐蔽内存缺陷：其一，`FusedFFN` 与 `offload_module` 在 `keep_originals` 设为假时仍将原权重作为回退子模块保留在 GPU 显存内，导致卸载后并未真正释放显存；其二，函数式接口 `functional.py` 每次前向调用均向板端申请全新句柄，长期运行会逐步耗尽 100 MB CMA 池。修复方案将回退副本全部迁移至主机 CPU 并封装在普通元组中避免随 `.cuda()` 回流，仅在 `keep_originals` 为真时挂载还原信息；同时在 `FpgaDevice` 中维护按形状与精度键索引的临时句柄复用池，复用板端同形原地覆写能力，实测连续调用 50 次 CMA 增量严格为 `0.000000 MB`。

### 6.5 纯 CPU 并行流水队列反压与 8 GB 显卡 WDDM 显存撞顶

在全量 90 页四文档对比测试中发现，原始串行脚本虽无队列阻塞，但全模型挤在 `8188 MB` 显卡上导致峰值 VRAM 达 `8179.6 MB` 触发换页；而无 FPGA 的纯 CPU 并行基线虽把 VRAM 降至 `6479.6 MB`，却因 CPU 辅模型分支与文档收尾吞吐过低顶满队列，在时间轴 `94.29 s` 至 `215.63 s` 间造成长达 `121.34 s` 的 GPU 空转与 `64.14 s` 尾阻塞。采用优先加载辅模型、清理碎片后再按低缓存比加载 TurboMind VLM 的初始化顺序，并结合单卡 PYNQ-Z2 `W4A8` 硬件卸载与 Johnson 流水车间排序后，既将峰值 VRAM 压离红线 `578.0 MB`、主机内存降至全场最低 `4497.0 MB`，又将 GPU VLM 占空比推高至 `99.6%`。

### 6.6 辅模型跨流兼容性冲突与逐分块全局清缓存阻塞

通过将并行模式与串行模式的逐阶段耗时对拍发现，在默认配置下每 12 页分块调用一次全局同步的 `torch.cuda.empty_cache()` 且中游队列 `q1` 仅设容量 3，既频繁打断 VLM 推理又在公式密集文档处造成 `3.45 s` 反压气泡。当尝试为辅模型开启独立非阻塞 CUDA 流 `torch.cuda.Stream(priority=0)` 时，实机复测暴露出 Windows WDDM 下 PyTorch 独立流与 TurboMind C++ 引擎并发时会在 `UniMERNet` 公式推理首个批次发生跨流阻塞并静默退出。因此最终收敛为稳定方案：在 Windows 平台保留安全默认流，将 `q1` 扩容至 8 以彻底吸收文档波动，移除逐分块全局 `empty_cache` 改为文档收尾 `1.5 GiB` 阈值门控，并修正主线程 VLM 锁内精确计时。

### 6.7 双槽软硬乒乓中 HLS `ap_done` 读后清零死锁与寄存器竞态治理

在实现双槽 `2 x B=4` 软硬并发重叠时，底层驱动暴露出两类典型可编程逻辑硬件控制缺陷。其一，原驱动 `launch_slot` 先覆写 `AXI-Lite` 地址与维度寄存器，最后才轮询 `ap_idle`，在连续双槽流水下存在尚未停机即改写控制寄存器的竞态风险；将 `ap_idle` 轮询前移至写寄存器之前即彻底消除。其二，为了在不注水 `pl_us` 的前提下判断硬件是否早于处理器完成，早期在 `wait_slot` 之前单独读取了 `REG_AP_CTRL` 的 `ap_done` 位，但 Xilinx Vivado HLS 生成的 `ap_done` 属于读后清零硬件寄存器，前一次探询直接清空了完成标志，致使紧随其后的 `wait_slot` 陷入死等超时。最终将提前完成判定合并入单次寄存器读取循环，经全量回归与十六页连续运行验证零死锁且实现 `18.02 s` 至 `22.39 s` 双槽真实软硬重叠。

### 6.8 断电重启恢复默认 `base.bin` 导致的公式乱码与反作弊优先级锁治理

板卡断电重启后 Zynq 默认回退至出厂 `base.bin` 且无电池实时时钟。早期看板自动拉起板端服务时未携带重烧开关，致使 `0x43C00000` 读出 `0x14` 而输出寄存器持续回吐 `0xFFFF54` 与 `0x1`，被词表截断映射为 `49999` 即 `ylethanolamine` 乱码。通过在驱动层新增 `(REG_AP_CTRL & 0x7Fu) != 0x04u` 硬件身份硬拦截、为看板补齐重烧参数并在部署脚本加入 `make clean` 消除时钟倒流脏编译，彻底根除乱码。此外针对早期为缓解锁争用引入的 `S2` 动态让路主机回退逻辑，经红线审计果断彻底删除，改用纯板端优先级锁 `_PriorityBoardLock` 赋予短耗时 `S2` 抢占权并硬断言主机回退次数严格为零，确保全篇双网 100% 真实落板。
