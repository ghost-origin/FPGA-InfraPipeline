# 异构模块化并行流水线方案与联合会商提案

## 1. 背景与现状关键路径拆解

六组预实验已在本机完成实测，主机配备二十四物理核、三十二逻辑线程、15.63 GB 内存与 RTX 4060 Laptop 8 GB 显卡，外接 PYNQ-Z2 开发板运行 `tensor_server v5` 服务于 `192.168.2.99:5001`。全部原始数据落盘于 [bench_pipeline_preexp.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_pipeline_preexp.json)，原型代码位于 [preexp_fast_ops.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/preexp_fast_ops.py) 与 [bench_pipeline_preexp.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/bench_pipeline_preexp.py)。

在两轮合计七百六十八步的忠实复刻基线 `Arm0_Faithful_PPO_Baseline` 中，总墙钟为 `21.351 s`，吞吐为 `35.97 env_steps/s`，各阶段真实耗时占比如下。

1. `build_step_dict` 特征打包耗时 `6.357 s`，占 `29.8%`。其中 `belief_bridge.py` 第 312 行调用 `b.global_evidence["p_blocked"]` 浪费了 `1.920 ms`，占单次 `4.405 ms` 耗时的 `43.6%`，用于计算未被读取的三维体素网格。
2. `policy_infer` 策略与锚点前向耗时 `6.299 s`，占 `29.5%`。小批量 `B=1` 下 RTX 4060 端到端耗时 `13.151 ms`，而单线程 CPU 仅 `4.565 ms`，显卡在批量不大于十二时完全受限于核函数启动开销。
3. `ppo_update` 离线更新耗时 `3.150 s`，占 `14.8%`。真实 `train_v3_ppo._ppo_update_chunks` 在六轮迭代中对同一冻结锚点 `bc_anchor` 重复计算六次，同时使用四层嵌套循环打包字典特征。
4. `slot_update` 信念更新耗时 `2.534 s`，占 `11.9%`。阶段零单步调用 `ContinuousBeliefModel` 约 `4.419 ms`，实测在多线程下可释放全局解释器锁。
5. `mujoco_wait` 物理仿真等待耗时 `0.645 s`，占 `3.0%`；`reset` 轮间重置耗时 `0.443 s`，占 `2.1%`；其余控制与采样调度约 `1.923 s`，占 `9.0%`。


## 2. 通用模块化库与薄适配器两层架构

为确保所有改进可复用于 WorkV5 强化学习、离线行为克隆、通用大批量强化学习及后续 `MdTrans` 工作流，方案将通用硬件与流水优化能力下沉至 `fpga_torch 0.7.0`，严禁将领域业务逻辑写入通用库。

1. `fpga_torch` 算子与设备层，包含既有 `CompactSubgraph`、`FpgaGRU`、`FpgaLayerNorm`、`offload_module`，以及增强后的 `AsyncAnchorRunner` 熔断回退与新模块 `FrozenAnchorCache`、`HeterogeneousInferenceRouter`。
2. `fpga_torch.pipeline` 通用流水优化层，新增四个领域无关可插拔组件，分别为预分配扁平缓冲区 `FlatRolloutBuffer`、带内存守护与延迟重置的异步环境适配器 `DeferredResetScheduler`、单次拷贝影子策略镜像 `CpuMirrorPolicySync`、以及双流锁页预取器 `DualStreamPinnedPrefetcher`。
3. `workv5_b1/learning/` 领域薄适配器，由对方线程科研代码与工程专家协作接入，仅通过默认关闭的开关 `--pipeline-mode` 挂载 `belief_bridge.py` 直算 `p_blocked`、批量打包 `build_step_dict`、阶段一静态 L1 缓存与可选多线程信念更新。

```mermaid
flowchart LR
    W["12 Zero-Torch MuJoCo Workers"] -->|"async ready tau=0ms"| B["Host CPU: Batched Feature Pack + 4T Belief Update"]
    B -->|"B=1..12 FP32"| P["CpuMirrorPolicySync: Shadow Policy"]
    P -->|"actions"| W
    B -->|"clone snapshot, no race"| F["PYNQ-Z2 FPGA: AsyncAnchorRunner"]
    F -.->|"disconnect circuit-breaker"| H["Host FP32 Fallback"]
    B -->|"FlatRolloutBuffer"| G["RTX 4060 GPU: FP32 BPTT + 1x/0x Anchor KL"]
    R["DeferredResetScheduler"] -->|"overlap next wave reset"| G
    G -->|"3.37 ms one-shot sync"| P
    M["DualStreamPinnedPrefetcher"] -->|"pinned H2D stream, -23.6% VRAM"| G
```


## 3. 六组预实验实测证据与取舍清单

下表汇总全部实测数据，严格区分采纳、条件采纳与否决项，杜绝无依据预设。

| 预实验模块 | 关键实测指标 | 对照基线 | 相对变化或误差 | 处置判定 |
| :--- | :--- | :--- | :--- | :--- |
| 1. `fast_build_step_dict_batched` 阶段零 | `9.486 ms` 十二环境 | `55.694 ms` | `5.87x` 加速，最大误差 `0.0` | 采纳 |
| 2. 阶段一静态 L1 缓存 | `2.126 ms` 十二环境 | `55.694 ms` | `26.2x` 加速，最大误差 `0.0` | 采纳 |
| 3. `slot.update` 四线程并发 | `11.398 ms` 十二环境 | `25.439 ms` 单线程 | `2.23x` 加速，验证释放 GIL | 条件采纳 |
| 4. L1 `event_encoder` 卸载至 FPGA | FPGA `1.483 ms` | CPU `0.051 ms` | 慢 `29.1x`，余弦 `0.999941` | 否决 |
| 5. `CpuMirrorPolicySync` 影子推理 | `B=1` CPU `4.565 ms` | GPU `13.151 ms` | `2.88x` 加速，同步仅 `3.366 ms` | 采纳 |
| 6. 异步即时派发 `tau=0 ms` | `142.48 env_steps/s` | 同步 `118.68/s` | `+20.1%` 吞吐 | 采纳 |
| 7. 人为微批凑包 `tau=3/6 ms` | `141.92 / 139.25/s` | `tau=0 ms` 为 `142.48/s` | 吞吐轻微下降 | 否决 |
| 8. 扩至十四或十六工作进程 | `158.86 / 177.88/s` | 十二进程 `142.48/s` | 峰值 RSS 达 `5123 / 5626 MiB` 超上限 | 否决 |
| 9. `FlatRolloutBuffer` 加 `1x` FP32 锚点 | `0.3171 s` | `2.4705 s` 六次重算 | `7.79x`，KL 漂移 `0.0001%` | 采纳 |
| 10. `FrozenAnchorCache` 零次重算 FP32 | `0.1053 s` | `2.4705 s` | `23.46x`，KL 漂移 `0.0001%` | 采纳 |
| 11. Q8 FPGA 锚点直喂 KL 罚项 | `0.1105 s` | KL `0.049048` | KL 漂移 `0.9496%` 越过 `0.5%` 门禁 | 否决 |
| 12. `DualStreamPinnedPrefetcher` N=576 | 显存 `4531.58 MiB` | 全预装 `5927.91 MiB` | 显存降 `23.56%`，损失差 `3e-6` | 采纳 |
| 13. 端到端 `Arm1` 主机模块化十二进程 | `15.630 s`，`49.14/s` | `Arm0` 为 `21.351 s` | `+36.61%` 吞吐，重置降 `91.6%` | 采纳 |
| 14. 端到端 `Arm2` 加四线程信念更新 | `14.114 s`，`54.41/s` | `Arm0` 为 `21.351 s` | `+51.26%` 吞吐 | 条件采纳 |
| 15. 端到端 `Arm3` 三端异步 FPGA 锚点 | `14.030 s`，`54.74/s` | `Arm1` 为 `15.630 s` | 较 `Arm0` 增 `52.18%`，较 `Arm1` 增 `11.40%` | 条件采纳 |


## 4. 已知测量口径说明与待裁决问题清单

在提请会商前，主动披露三项已观测到的口径细节，避免专家组误判。

1. 预实验六中 `Arm1`、`Arm2` 与 `Arm3` 的 `kl_bc` 同为 `0.026029`，较 `Arm0` 的 `0.026280` 偏差 `0.9551%`。根因是 `Arm0` 在显卡运行策略采样，而 `Arm1` 至 `Arm3` 切换为 `CpuMirrorPolicySync` 在处理器端运行 FP32 采样并配合异步调度顺序，导致两轮轨迹产生微小浮点分叉。预实验四已在完全一致轨迹上证实 `1x` 与 `0x` FP32 锚点相对 `6x` 重算基线的 KL 漂移仅为 `0.0001%`。
2. 预实验六在同一 Python 进程内连续执行预实验四、五与六，未重启进程清理分片数据残留，导致峰值 RSS 由 `Arm0` 的 `6671.0 MiB` 单调回落至 `Arm3` 的 `4724.98 MiB`。独立洁净进程基线已在第二阶段报告核实为约 `3550.2 MiB`，后续验收必须在独立子进程中复测真实 RSS。
3. 预实验二报告中 `n_offloaded_subgraphs` 为 `0` 系 `OffloadReport` 字段名读取偏差，实测 `fpga_compact_ms` 为 `14.605 ms` 至 `71.044 ms`，且预实验四与预实验六已实际调用 PYNQ-Z2 硬件。

请三位专家针对下列六个问题逐项给出明确裁决，标签限定为 `APPROVE`、`APPROVE_WITH_CONDITIONS` 或 `VETO`。

1. `Q1` 数值等价与特征红线：请审查 [preexp_fast_ops.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/preexp_fast_ops.py) 中直算 `p_blocked` 替代 `b.global_evidence["p_blocked"]`、批量特征打包及以三元组 `(theta0, len(events), map_n_valid)` 为键的阶段一静态 L1 缓存是否完全等价且不触碰红线模块。
2. `Q2` 锚点缓存与量化 KL 门禁：请裁决 `FrozenAnchorCache` 零次重算与一次预计算模式是否满足数学等价性，以及维持否决 Q8 FPGA 输出直喂 WorkV5 KL 罚项的 `0.9496%` 漂移判定是否合理。
3. `Q3` 严格同策略与延迟重置安全：请审查 `DeferredResetScheduler` 仅在轮间将下一波环境重置与当前 `ppo_update` 重叠是否保持零策略陈旧性及超鞅 `F_{m-1}` 因果律，同时确认拒绝引入一轮滞后异策略流水线。
4. `Q4` 进程数、线程并发与内存硬门禁：请裁决维持十二个零 `torch` 工作进程、拒绝十四与十六进程及 `tau=3/6 ms` 人为凑包的决定，并评估 `slot.update` 四线程并发在 `OMP_NUM_THREADS=1` 下是否存在线程竞争隐患。
5. `Q5` 单板 PYNQ-Z2 真实增量边界：预实验六显示 `Arm3` 相对 `Arm1` 缩短了 `1.600 s` 即 `policy_infer` 由 `5.742 s` 降至 `4.318 s` 且 `anchor_wait` 仅 `0.101 s`，较 `Arm1` 提速 `11.40%`。请审计该收益是纯异步重叠红利还是存在其他变量干扰，并界定单板 FPGA 在 WorkV5、`Arm3` 叠加四线程更新及后续通用宽矩阵强化学习与端侧闭环中的合理定位。
6. `Q6` 通用库封装与跨线程分工：请确认 `fpga_torch 0.7.0` 通用层、`fpga_torch.pipeline` 流水层与 `workv5_b1/learning/` 默认关闭薄适配器的解耦边界是否清晰，以及与对方线程科研代码与工程专家协作落地推理训练流水的先后顺序与验收门禁。
