# PYNQ-Z2 v4 双精度算子与 PS 端双槽流水优化报告

## 1. 优化目标与架构总览

本阶段围绕单板 `PYNQ-Z2` 即 `xc7z020clg400-1` 与本地 `RTX 4060 Laptop 8 GB` 协同推理场景，同步落地两项架构升级。硬件侧升级至 v4 双精度 `Q8_0` 与 `W4A8` 脉动流水核，在芯片内部集成偏置叠加、`ReLU`、256 项分段线性 `GELU` 与 `SiLU` 查找表以及流式组 32 `Q8_0` 输出重定量能力。软件侧升级板卡 PS 运行时与主机 `fpga_torch` 调用库，引入双槽页对齐 CMA 乒乓缓冲、持久化图注册、`ARM NEON vld4q_f32` 与双核 `OpenMP` 后处理。

1. 硬件端源码与约束统一受控于 PC 仓库 [pynq/fpga](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga)，导出比特流与时序报告落盘于 [pynq/fpga/bitstream](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream)。
2. 板卡端非 FPGA 代码统一受控于 [pynq/src](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src)，通过 [deploy_pynq1.ps1](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1) 完成烧录、原生编译与 13 项文件 SHA256 一致性校验。
3. 桌面原始工程目录保持严格只读，端到端工作流仅执行纯 PDF 转 Markdown，未触发任何 AI 总结或自动分类任务。

## 2. HLS v4 双精度算子与 Vivado 资源时序迭代

为在 `Zynq-7020` 有限的 53,200 个 Slice LUT 内塞入双精度 `Q8_0` 与 `W4A8` 数据流以及片上激活和重定量链路，工程经历了五轮 HLS 综合与两轮 Vivado 实现迭代，最终以零吞吐损失实现 100.000 MHz 时序收敛。

| 迭代阶段 | HLS DSP | HLS LUT | HLS BRAM_18K | 估算周期 | 关键改动与结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Run 1 | 392 | 152,797 | 未收敛 | 16.233 ns | 8 路展开重定量占用过高，改为单元素流水 |
| Run 2 | 212 | 105,297 | 216 | 8.695 ns | 消除浮点最大比较，但仍含 `fpext` 与浮点激活 |
| Run 3 | 176 | 99,313 | 200 | 8.695 ns | 切换 Q5.11 激活表与 LUTRAM，仍保留双路 `fdiv` |
| Run 4 | 196 | 85,637 | 216 | 8.695 ns | 改用 `ap_fixed<36,16>` 并移除 `fpext`，Vivado 组合 LUT 达 58,049 超限 |
| Run 5 | 220 | 81,709 | 288 | 8.695 ns | 全量 BRAM 替代 LUTRAM，全批绑定 DSP，256 项表移除 `fdiv`，子核减至 4 个 |

### 2.1 Vivado v4 与 v3 布线后资源与时序对比

| 指标项 | v3 比特流 | v4 比特流 | 芯片上限 | v4 占比 |
| :--- | :---: | :---: | :---: | :---: |
| Slice LUTs | 28,860 | 39,870 | 53,200 | 74.94% |
| Flip Flops | 31,116 | 46,403 | 106,400 | 43.61% |
| Register as Latch | 0 | 0 | 106,400 | 0.00% |
| Block RAM Tile | 66 | 120 | 140 | 85.71% |
| DSP48E1 | 176 | 212 | 220 | 96.36% |
| `clk_fpga_0` 频率 | 100.000 MHz | 100.000 MHz | 目标 100 MHz | 达成 |
| 最差建立裕量 WNS | +0.590 ns | +0.435 ns | 不小于 0 | 零违例 |
| 最差保持裕量 WHS | +0.011 ns | +0.017 ns | 不小于 0 | 零违例 |
| 失败时序端点 | 0 | 0 / 146,699 | 0 | 通过 |

全部七项 HLS C 仿真测试均零错误通过，其中 `Q8_288x288_B1_lin` 余弦相似度 0.999976，`Q8_768x3072_B4_b_gelu` 为 0.999971，`Q8_512x256_B3_b_relu` 为 0.999975，`Q8_512x256_B3_b_silu` 为 0.999967，`Q8_FFN_768_3072_outq8` 为 0.999930，`W4_FFN_768_3072_outq8` 为 0.990133。

## 3. PS 端双槽乒乓与持久化图运行时

在 `Cortex-A9` 双核 PS 端，[fpga_gemv_driver.hpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/fpga_gemv_driver.hpp) 与 [tensor_server.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/tensor_server.cpp) 完成五项关键升级。

1. 预分配四块固定 CMA 区域，包含 100 MB 非缓存权重池 `w_pool_`、2 MB 非缓存偏置池 `bias_pool_`、64 KB 双槽非缓存输入缓冲 `x_buf_` 与两块独立页对齐缓存输出缓冲 `y_buf_[0]` 及 `y_buf_[1]`。实测修复了早期单块偏移导致 `cma_invalidate_cache` 对槽位 1 静默失效的缓存一致性缺陷，双槽复用最大误差由 3.20 降回 0.0174。
2. 新增 `TCMD_REGISTER_GRAPH` 与 `TCMD_EXEC_REG_GRAPH` 持久化图命令，同时将 `ops_buf` 提升至客户端循环外复用，消除每次 RPC 的堆分配与描述符重传开销。
3. 中间层在满足维度对齐且无残差相加时启用 PL 端 `out_q8` 流式输出，并通过 `stage_q8_output_to_x_slot` 按 5 个 64 位字直接回填输入槽位，跳过 PS 端反平铺与 `quantize_vec_q8`。
4. 对于批次大于 4 的张量，按双槽乒乓调度重叠上一分块的 `ARM NEON vld4q_f32` 解交织后处理与下一分块首层的 PL 计算，并在输出维度达到 2,048 时启用双核 `OpenMP` 并行。
5. 保持 `decode_server` 兼容旧版零标志位路径，`decode_server` 与 `tensor_server` 均在 `-Wall -Wextra` 下零警告编译通过。

## 4. `fpga_torch` v4 算子与 W4A8 实测对比

全部板卡单元指标来自 [bench_fpga_torch_unit.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_torch_unit.json) 与 [bench_fpga_torch_unit_v4.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_fpga_torch_unit_v4.json)。

| 测试项目 | v3 实测 | v4 实测 | 提升幅度 | 余弦相似度 |
| :--- | :---: | :---: | :---: | :---: |
| `768->3072` Q8_0 `B=4` | 2.015 ms / 5.269 GB/s | 1.680 ms / 6.321 GB/s | 带宽 +20.0% | 0.999978 |
| `768->3072` Q8_0 `B=8` | 4.032 ms / 5.266 GB/s | 3.237 ms / 6.559 GB/s | 带宽 +24.6% | 0.999979 |
| `768->3072` Q8_0 `B=16` | 8.064 ms / 5.267 GB/s | 6.441 ms / 6.593 GB/s | 带宽 +25.2% | 0.999979 |
| `RL MLP B=16` | 2.002 ms / 1.70x | 1.373 ms / 1.98x | 提速 1.46x | 0.999948 |
| `FusedFFN Q8_0 B=4` | 8.418 ms | 4.087 ms | 提速 2.06x | 0.999943 |
| `FusedFFN W4A8 B=4` | 未支持 | 1.796 ms 板卡 / 2.898 ms 端到端 | 较 v3 提速 2.90x | 0.995557 |
| `FusedFFN W4A8 B=16` | 未支持 | 6.982 ms 板卡 / 8.989 ms 端到端 | 等效 Q8 12.164 GB/s | 0.995448 |

十次池重置与重载压力测试中，`Q8_0` 最低余弦相似度为 0.999975，`W4A8` 最低余弦相似度为 0.997448；硬件 `Argmax B=4` 与 `FutureTensor` 异步重叠均通过校验；20 步强化学习策略训练损失由 20.3694 收敛至 0.5140；真实 `PP-DocLayoutV2 ReadingOrder` 39 层与 `UniMERNet-small Decoder` 80 层共 85.79M 参数可完整装入 92.04 MB CMA。

## 5. `MdTrans` 端到端基准与显存尖峰治理

针对 90 页全集压测中早期出现的 8,089.6 MB WDDM 显存尖峰，分阶段 `pynvml` 剖面证实先加载 `lmdeploy` 配以 `0.35` 缓存比时常驻显存达 6,323.6 MB，仅余 1,864 MB 动态空间。调整 [cpm_pipeline.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/mdtrans_pipe/cpm_pipeline.py) 优先加载 `HybridModel` 并立即清理冗余缓存、再以 `0.20` 至 `0.25` 缓存比初始化 `lmdeploy`、收敛至默认 CUDA 流并顺序执行 S3 与 S4 后，常驻显存降至 5,479.6 MB 以下，腾出超过 2,700 MB 动态余量。

| 测试集与模式 | 初始化 | 执行耗时 | 总耗时 | VLM 占空比 | 显存峰值 | 板卡卸载统计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 39 页基线串行 GPU | 12.07 s | 91.42 s | 103.49 s | 90.4% | 7,183.6 MB | 未启用 |
| 39 页 v3 `cpm_slack` | 7.44 s | 85.49 s | 92.94 s | 99.4% | 6,997.6 MB | 单层 Q8_0 |
| 39 页 v4 `cpm_slack` W4A8 | 6.88 s | 84.11 s | 91.34 s | 99.4% | 7,847.6 MB | 双层 112 算子 / 86 ms |
| 90 页基线串行 GPU | 8.03 s | 168.85 s | 177.90 s | 88.2% | 7,183.6 MB | 未启用 |
| 90 页 v3 `cpm_concurrent` | 8.93 s | 180.34 s | 190.19 s | 99.7% | 7,849.4 MB | 单层 1,500 算子 / 12,191 ms |
| 90 页 v3 `cpm_gpulock` | 9.62 s | 175.45 s | 186.14 s | 96.7% | 7,863.1 MB | 单层 634 算子 / 1,338 ms |
| 90 页 v4 `cpm_gpulock` W4A8 | 7.04 s | 167.16 s | 174.89 s | 96.1% | 7,691.6 MB | 双层 1,268 算子 / 981 ms |
| 90 页 v4 `cpm_slack` W4A8 | 6.92 s | 159.61 s | 167.27 s | 98.2% | 7,563.6 MB | 双层 1,268 算子 / 981 ms |

1. 39 页核心集 v4 `cpm_slack` 总耗时较基线缩短 12.15 s 即 11.74%，执行耗时缩短 7.31 s 即 7.99%，`01` 与 `02` 两份文档页数与公式计数完全一致。
2. 90 页全集 v4 `cpm_slack` 总耗时较基线缩短 10.63 s 即 5.98%，执行耗时缩短 9.24 s 即 5.47%，较 v3 `cpm_concurrent` 缩短 22.92 s；双层 `W4A8` 卸载板卡计算总耗时仅 981 ms，等效 Q8 复用带宽 5.745 GB/s，CMA 仅占 5.06 MB。
3. 文档一致性方面，90 页 `01` 为 23 页 139 行内 15 行间、`02` 为 16 页 56 行内 7 行间且字符数 47,961、`04` 为 22 页 0 行内 1 行间均完全匹配基线；`03` 在缓存比 0.35 的 `W4A8` 实测中精确匹配 12 行内与 28 行间，而在缓存比 0.20 与 0.25 下随 TurboMind 解码采样差异波动至 17 行内与 29 行间。

## 6. 单源治理与复现命令清单

1. PC 端综合导出 HLS IP 命令为在仓库根目录运行 `powershell -ExecutionPolicy Bypass -File "pynq/fpga/hls/build_hls.ps1"`。
2. PC 端构建 Vivado 比特流命令为运行 `powershell -ExecutionPolicy Bypass -File "pynq/fpga/vivado/build_vivado.ps1"`。
3. 板卡端一键烧录、原生编译、启动服务与 13 项 SHA256 校验命令为运行 `powershell -ExecutionPolicy Bypass -File "pynq/src/scripts/deploy_pynq1.ps1" -SkipModels -FlashBitstream -StartTensorServer -VerifySync`。
4. 主机端 `fpga_torch` v4 基准测试命令为运行 `E:/anaconda/envs/mineru/python.exe src/bench/test_fpga_torch.py`。
5. 端到端 90 页最优异构流水线复现命令为运行 `E:/anaconda/envs/mineru/python.exe src/bench/bench_mdtrans_pipeline.py --mode cpm_slack --docs all --precision w4 --max-ffn-blocks 2 --vlm-cache-ratio 0.20`。
6. 全套汇总实测数据落盘于 [bench_phase5_v4_w4a8.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_phase5_v4_w4a8.json)。
