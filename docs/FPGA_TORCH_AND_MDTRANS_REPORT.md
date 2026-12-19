# PYNQ-Z2 v3 批复用加速核、`fpga_torch` 异构库与纯 `MdTrans` 流水线报告

## 1. 工程范围、安全边界与 PC 端单源管理

本阶段工作全部在独立 Git 工作树 `G:/EDA exp/exp_final_optimize_workflow` 的 `optimize-workflow` 分支上完成，原仓库主分支 `main` 保持不变。

1. 桌面原始目录 `C:/Users/77665/Desktop/learning_notes/PDFTools/src/MdTrans` 全程严格只读，未修改、移动、重命名或删除任何文件。
2. 新流水线模块 [cpm_pipeline.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/mdtrans_pipe/cpm_pipeline.py) 与桌面端 AI 总结及自动分类流程完全解耦，不导入也不调用 `run_mineru_pipeline.py`、`classify_with_agent.py`、`agent_move_mineru_output.py`、`check_headless_updates.py`、`dsh` 或 `pending.txt`，全部产物严格输出到工作树下的 `output/` 目录。
3. 四份压测样本共 90 页仅作本地只读复制至 `samples/` 目录，并通过 `.gitignore` 屏蔽 `samples/*.pdf`、`output/` 和 `tmp/`，避免大体积中间产物进入版本库。
4. 所有 PYNQ 端 FPGA 工程、RTL/HLS 源码、约束与编译产物集中存放在 `pynq/fpga/`，PYNQ 端 C++ 引擎与运维脚本集中存放在 `pynq/src/`，统一由 PC 端 Git 仓库管理。
5. 部署脚本 [deploy_pynq1.ps1](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1) 是 PC 到 `pynq1` 的唯一同步入口，内置 LF 换行规范化、优雅 `SIGTERM` 停服、CMA 空闲页检测与异常复位、本地原生编译、服务拉起以及全量 SHA256 一致性校验。实测 PC 端与 `pynq1:~/llm_infra/` 全部 13 个受管文件校验结果为 `13/13 MATCH`，涵盖 9 个 C++ 源码与构建文件、2 个运维脚本以及 `q8_gemv_4hp.bit` 和 `q8_gemv_4hp.hwh` 比特流文件。

## 2. v3 批复用硬件核与时序收敛

v3 硬件加速核源码位于 [q8_gemv_accel.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/q8_gemv_accel.hpp) 与 [q8_gemv_accel.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/hls/q8_gemv_accel.cpp)，保持顶层符号 `q8_gemv_accel` 与 4 路 AXI HP 通道拓扑不变。设计支持 `batch_size` 取值 1 至 4 的权重一次读取多批复用，并支持片上融合 ReLU 激活与分批 Argmax 输出。

1. 硬件乘法资源采用 `mul8_dsp` 与 `mul8_fab` 混合映射方案，前 3 个批槽位走 DSP48E1，第 4 个批槽位走查找表逻辑，成功避免纯织物映射的 LUT 溢出问题。
2. 4 项 Vitis HLS 2026.1 C 仿真用例全部通过，覆盖 `288x288 B=1`、`768x3072 B=4`、`512x256 B=3 ReLU` 以及 `768x4096 B=4 Argmax`。
3. Vivado 2026.1 布局布线后时序报告 [timing_summary.rpt](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/timing_summary.rpt) 显示，在 `clk_fpga_0 = 100.000 MHz` 下，`WNS = +0.590 ns`，`WHS = +0.011 ns`，`0 / 131634` 条违例路径，`WPWS = +3.750 ns`，全部时序指标收敛。
4. 资源报告 [utilization.rpt](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/utilization.rpt) 显示，Slice LUT 占用 `28860 / 53200` 即 `54.25%`，触发器占用 `31116 / 106400` 即 `29.24%`，锁存器为 0，BRAM Tile 占用 `66 / 140` 即 `47.14%`，DSP48E1 占用 `176 / 220` 即 `80.00%`。

| 硬件指标 | 实测数值 | 说明 |
| --- | --- | --- |
| 主时钟频率 | 100.000 MHz | `clk_fpga_0` 实测锁定 |
| 最差建立裕量 WNS | +0.590 ns | 0 / 131634 违例 |
| 最差保持裕量 WHS | +0.011 ns | 0 违例 |
| Slice LUT | 28860 / 53200 | 占比 54.25% |
| Slice Registers | 31116 / 106400 | 占比 29.24%，0 锁存器 |
| Block RAM Tile | 66 / 140 | 占比 47.14% |
| DSP48E1 | 176 / 220 | 占比 80.00% |
| 千兆网口链路 | 1000 Mbps | 全双工直连 |
| 常驻 CMA 权重池 | 104.00 MB | 输出缓冲 0.76 MB |

## 3. 通用外挂加速库 `fpga_torch` 与关键缺陷根治

加速库位于 [client.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/client.py)、[nn.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/nn.py)、[offload.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/offload.py)、[autograd.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/autograd.py) 与 [quant.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/fpga_torch/quant.py)，板端常驻服务端位于 [tensor_server.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/tensor_server.cpp) 与 [fpga_gemv_driver.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/fpga_gemv_driver.hpp)。

1. 非对齐权重池缓存一致性根治：早期压测中 `RL MLP` 第 3 通道尾部行出现固定数值错误，定位根因为对 `cached w_pool_` 非页对齐切片执行 `cma_flush_cache` 导致约 10 KB 脏行留在 Cortex-A9 缓存中。将 `w_pool_` 改为 `uncached` 分配并在写入与启动前后加入 `dsb sy` 内存屏障后，连续 10 轮 `reset_pool()` 权重重载压测全部通过，`Q8Linear` 最小余弦相似度为 `0.999976` 且最大误差 `0.0139`，`FusedMLP` 最小余弦相似度为 `0.999950` 且最大误差 `0.0080`。
2. 优雅停服与零泄漏保障：新增 `SIGTERM` 信号处理和 `drv.cleanup()` 释放 CMA，后续全部重部署统一使用 `killall -15`，停服后空闲 CMA 稳定保持在 `128156 kB` 至 `128320 kB`。
3. 千兆网口 FP16 回传压缩对比实验：在 `tensor_server.cpp` 和 `client.py` 中实现了可选协议标志 `TFLAG_RX_FP16`，确实将回传字节数精确减半，但在 1000 Mbps 链路实测中，`Q8Linear 768x3072 B=4` 从 `3.11 ms` 升至 `3.37 ms`，`B=16` 从 `11.08 ms` 升至 `12.14 ms`，`ReadingOrder FusedFFN B=1208` 从 `1296.1 ms` 升至 `1301.9 ms`。原因是 Cortex-A9 软件 FP16 转换耗时高于千兆网口节省的传输时间，因此默认保持 `rx_fp16=False`，将 `TFLAG_RX_FP16` 保留给百兆链路按需启用。
4. 多架构 FFN 融合与 Roofline 批量分派：在 `offload.py` 中同时支持 mBART 风格与 BERT 风格 `FusedFFN` 融合，并在 `FusedFFN` 中加入 `fpga_max_batch` 阈值开关，允许单瓦片小批量 `B<=4` 走 PYNQ-Z2 v3 而大批量回退至宿主显卡。
5. 单元测试与未来强化学习训练验证：执行 [test_fpga_torch.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/test_fpga_torch.py) 全部 6 项通过，数据保存于 [bench_fpga_torch_unit.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_torch_unit.json)。其中 `UniMERNet FFN 768x3072` 在 `B=4/8/16` 下有效权重复用带宽稳定达到 `5.27 GB/s`，`RL MLP 17x256x256x6 B=16` 融合图较逐层 RPC 提速 `1.70x` 且余弦相似度为 `0.999951`，`UniMERNet FusedFFN B=4` 提速 `1.17x` 且余弦相似度为 `0.999944`，片上 `B=4` Argmax 索引全部匹配，`FutureTensor` 异步重叠通过，20 步强化学习策略网络混合训练损失由 `18.9887` 单调降至 `0.5196`。此外 `PP-DocLayoutV2 ReadingOrder` 39 层加 `UniMERNet-small` 解码器 80 层完整卸载总计占用 `92.04 MB` CMA，可完整容纳于 `104.00 MB` 权重池中。

| `768x3072` 批量规模 | 板端耗时 ms | 端到端耗时 ms | 有效复用带宽 GB/s | 余弦相似度 | 最大绝对误差 |
| --- | --- | --- | --- | --- | --- |
| B=1 | 1.49 | 2.58 | 1.78 | 0.999978 | 0.0127 |
| B=2 | 1.71 | 3.05 | 3.10 | 0.999978 | 0.0141 |
| B=4 | 2.01 | 3.43 | 5.27 | 0.999978 | 0.0161 |
| B=8 | 4.03 | 6.38 | 5.27 | 0.999978 | 0.0148 |
| B=16 | 8.06 | 12.26 | 5.27 | 0.999979 | 0.0174 |

## 4. 纯 `MdTrans` 三级异构流水线 5 点消融分析

测试基准脚本位于 [bench_mdtrans_pipeline.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/bench_mdtrans_pipeline.py)，所有模式均在独立子进程中运行并由后台 `pynvml` 采样真实整卡峰值显存。汇总数据保存在 [bench_phase4_mdtrans_fpga_torch.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_phase4_mdtrans_fpga_torch.json)。

`core` 样本包含 `01_control_stability_23p.pdf` 与 `02_hamiltonian_nn_16p.pdf` 共 39 页。其中 `01` 走纯 VLM OCR 路径，无侧车开销；`02` 触发 `PP-DocLayoutV2`、`UniMERNet` 与 `OCR-det` 三路侧车。基于关键路径分析与 Roofline 约束，我们对 5 种配置进行了严格对照。

| `core` 39 页模式 | init s | exec s | total s | VLM 占空比 | 峰值显存 MB | 相对基线显存变化 MB | FPGA 卸载配置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` 串行全 GPU | 11.37 | 91.42 | 103.49 | 90.4% | 7183.6 | 0.0 | 无 |
| `cpm_max_vram_fpga` 全卸载 | 11.40 | 253.39 | 265.33 | 32.5% | 6239.6 | -944.0 | 119 层，92.04 MB CMA |
| `cpm_slack_2ffn_alpha` 字母序 | 7.87 | 95.10 | 103.50 | 85.3% | 6919.6 | -264.0 | RO 第 5 层 + Uni 第 7 层 FFN |
| `cpm_slack_uni_alpha` 字母序 | 9.31 | 93.09 | 102.92 | 88.0% | 6899.6 | -284.0 | Uni 第 7 层 FusedFFN |
| `cpm_slack_johnson_fpga` | 7.02 | 85.49 | 92.94 | 99.4% | 6997.6 | -186.0 | Uni 第 7 层 FusedFFN + Johnson |

1. 极限省显存点 `cpm_max_vram_fpga` 将全部侧车移离显卡并将 119 层卸载至 PYNQ-Z2，峰值显存直降 `944.0 MB`，且实现 `S1` 块间零气泡衔接。然而 CPU 版面主干与 Swin 编码器较 GPU 慢 30 倍以上，交叉注意力 `k_proj/v_proj` 产生 `1.22 GB` float32 网络回传，导致总执行时间膨胀至 `253.39 s`。
2. 热点剖析表明 `PP-DocLayoutV2 ReadingOrder` 单次调用高达 `1208` 行，属于预填充级大矩阵，违背 Zynq-7020 面向 `B<=64` 解码级算子的 Roofline 定位。移除 `RO layer.5` 并仅保留解码阶段 `UniMERNet layers.7 FusedFFN` 后，字母序端到端耗时从 `103.50 s` 降至 `102.92 s`，峰值显存再降 `20 MB` 至 `6899.6 MB`，有效复用带宽达到 `3.158 GB/s`。
3. 引入 Johnson 双机流水调度，在多文档批处理时优先执行含侧车的文档，将纯 VLM 文档置于尾部吸收侧车排空开销。在 `core` 39 页上，`init_s` 缩短至 `7.02 s`，`exec_s` 缩短至 `85.49 s`，`total_wall_s` 降至 `92.94 s`，相对基线净提速 `10.2%`，VLM 占空比由 `90.4%` 拉升至 `99.4%`，峰值显存下降 `186.0 MB`。两份文档公式数严格保持 `139/15` 与 `56/7`，且 `02_hamiltonian_nn_16p` 输出长度 `47961` 字符与基线完全一致。

## 5. 90 页四文档压测、关键系统发现与结论

全量压测 `all` 涵盖 4 份真实 PDF 共 90 页：`01_control_stability_23p.pdf`、`02_hamiltonian_nn_16p.pdf`、`03_gear_design_29p.pdf` 与 `04_eda_lab2_22p.pdf`。其中除 `01` 外其余 3 份共 67 页均触发侧车流程。

1. `ocr_rec` CPU 回退陷阱：早期在 `core` 上未被触发的 `PaddleOCR ocr_rec` 于 `03_gear_design_29p` 的 `finalize_middle_json` 阶段对 93 个裁剪图块执行识别，CPU 路径单批 6 图耗时 `2.74 s`，全量约 `255 s`，而 GPU 路径达 `244.64 it/s`，耗时不足 `0.4 s`，慢约 690 倍。及时将 `ocr_rec` 移回 CUDA 并归入独立 `sidecar_stream` 消除了该瓶颈。
2. 单张 8 GB 笔记本 GPU 的并发竞争拐点：90 页全量三模式结果如下表所示。

| `all` 90 页模式 | init s | exec s | total s | VLM busy s | VLM 占空比 | 峰值显存 MB | FPGA 遥测摘要 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` 串行全 GPU | 8.03 | 168.85 | 177.90 | 148.87 | 88.2% | 7183.6 | 无 |
| `cpm_concurrent_fpga` | 8.93 | 180.34 | 190.19 | 179.74 | 99.7% | 7849.4 | 1500 ops，12.19 s，26.66 MB |
| `cpm_gpulock_roofline_fpga` | 9.62 | 175.45 | 186.14 | 169.64 | 96.7% | 7863.1 | 634 ops，1.34 s，2.02 MB |

3. 实测证明，并发 `cpm_concurrent_fpga` 虽然将非 VLM 间隙从 `19.98 s` 压缩至 `0.60 s`，使占空比高达 `99.7%`，但 TurboMind 与 PyTorch 侧车同时抢占 RTX 4060 的 SM 与显存控制器，导致 `VLM busy` 本身从 `148.87 s` 拉长至 `179.74 s`，增加 `30.87 s`，并把峰值显存推高至 `7849.4 MB`。
4. 启用 `gpu_lock` 与 Roofline 批量阈值 `fpga_max_batch=4` 后，`cpm_gpulock_roofline_fpga` 较并发模式节省 `4.89 s` 执行时间，且将 FPGA 板端耗时从 `12190.69 ms` 骤降至 `1337.99 ms`，提速 `9.11x`，物理权重带宽提升至 `1.258 GB/s`，网络总流量从 `26.66 MB` 降至 `2.02 MB`，压缩 `13.2x`。不过由于 `gpu_lock` 仅消除 SM 并发而未释放双模型并存的 CUDA 上下文及分配器缓存，峰值显存仍停留在 `7863.1 MB`，逼近 8188 MB 上限并诱发 WDDM 调度开销，使 `exec_s` 停留在 `175.45 s`。
5. 四文档质量核验方面，`cpm_gpulock_roofline_fpga` 在全部 90 页上与基线实现完全一致的页数与公式计数，见下表。

| 文档名称 | 页数 基线/优化 | 字符数 基线/优化 | 行内公式 基线/优化 | 独立公式 基线/优化 |
| --- | --- | --- | --- | --- |
| `01_control_stability_23p` | 23 / 23 | 11963 / 12073 | 139 / 139 | 15 / 15 |
| `02_hamiltonian_nn_16p` | 16 / 16 | 47959 / 47961 | 56 / 56 | 7 / 7 |
| `03_gear_design_29p` | 29 / 29 | 12946 / 13114 | 12 / 12 | 28 / 28 |
| `04_eda_lab2_22p` | 22 / 22 | 3671 / 3672 | 0 / 0 | 1 / 1 |

6. 综合工程结论：在单张 PYNQ-Z2 与单张 8 GB RTX 4060 平台上，当异构算子严格遵守 Roofline 边界且存在纯 VLM 文档吸收侧车排空尾时，`cpm_slack_johnson_fpga` 可在 39 页任务上同时取得总耗时缩短 `10.2%` 与峰值显存下降 `186.0 MB` 的双赢，而 `cpm_max_vram_fpga` 则验证了极限卸载可释放 `944.0 MB` 显存。在 90 页连续重侧车压测中，Roofline `B<=4` 自动分派成功将板端耗时与网络流量压低一个数量级，但受限于单卡 WDDM 显存容量边界，后续若要进一步突破 90 页总耗时上限，建议引入第二块 PYNQ-Z2 板卡分担侧车或将侧车迁移至独立进程并设定显存上限，从根本上避免 8 GB 显卡上的跨引擎分配器争用。
