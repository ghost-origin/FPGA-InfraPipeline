# 三方联合会商共识与模块化并行流水线定案

## 1. 会商闭环状态与 `Q5` 否决项清零

本次联合会商由己方数学与理论推理专家、己方硬件流水线与系统工程专家以及 [螺丝迷宫目标重拟](t3-thread://v2/bd568125-1876-4d55-abb1-f76e4a26b190/4bb30ab3-c76f-4f16-951c-52378ecedd29) 常驻科研代码与工程专家 E2 共同完成两轮评审与交叉互审。当前 `veto_count` 为零，全员签字记录于 [council_ledger.json](file:///C:/Users/77665/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/27422029-c8b5-4186-8dc5-3eebd8962019/scratch/council_ledger.json)。

1. `Q1` 数值等价与特征缓存：三方均为 `APPROVE_WITH_CONDITIONS`。已在 [preexp_fast_ops.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/preexp_fast_ops.py) 为阶段一缓存键补齐 `episode_id` 与三维位姿，待 R2 锁版后实跑非零事件与跨局重置校验，并同步对齐阶段零 `waveform` 与 `screw_public_norm` 清零规则。
2. `Q2` 锚点缓存与 KL 门禁：硬件专家与 E2 为 `APPROVE`，数学专家为 `APPROVE_WITH_CONDITIONS`。全员支持 `FrozenAnchorCache` 零次与一次 FP32 模式，一致维持否决 Q8 FPGA 锚点直喂 WorkV5 KL 罚项。
3. `Q3` 严格同策略延迟重置：三方均为 `APPROVE_WITH_CONDITIONS`。一致拒绝一轮滞后异策略流水线，仅允许轮间重叠下一波环境重置与 `ppo_update`，正式组件须断言全空闲后方派发重置。
4. `Q4` 进程数与内存门禁：三方均为 `APPROVE_WITH_CONDITIONS`。锁定十二个零 `torch` 工作进程，拒绝十四与十六进程及人为凑包窗口，待独立洁净子进程实测峰值 RSS 不超 `4608 MiB`。
5. `Q5` 单板 FPGA 增量纠偏：首轮两位己方专家均下达 `VETO`，主智能体已全盘接受并撤回 `Arm3` 相对 `Arm1` 快 `11.40%` 之混杂归因。诚实口径为 `Arm3` 即 `14.030 s` 较纯主机最优 `Arm2` 即 `14.114 s` 仅快 `0.084 s` 即 `0.61%`，且单板七子图 `768` 步累计耗时 `11.217 s` 已逼近采样窗口饱和，故原 `VETO` 正式清零。
6. `Q6` 通用模块化封装与分工：三方完成签字确认，同意下沉为 `fpga_torch 0.7.0` 与 `fpga_torch.pipeline` 两大通用层，薄适配器待对方完成 R2 `P0` 与 `GateB1` 后协同接入。


## 2. 可复用模块化两层架构与协作分工

全部已验证改进按领域无关原则沉淀为通用库模块，严禁把 WorkV5 专属字段名或物理常数写死进通用算子与流水库。

1. 算子与设备层 `fpga_torch 0.7.0` 由本侧维护：包含 `CompactSubgraph`、`FpgaGRU`、`FpgaLayerNorm`、`offload_module`、带断线熔断回退之 `AsyncAnchorRunner`、以及泛化键名后的 `FrozenAnchorCache`，下沉前须移除默认硬编码 `ANCHOR_SCALAR_KEYS`。
2. 通用流水优化层 `fpga_torch.pipeline` 由本侧维护，可同时复用于强化学习、离线行为克隆与 `MdTrans` 工作流：包含连续预分配 `FlatRolloutBuffer`、严格同策略轮间重叠调度器 `DeferredResetScheduler`、单次拷贝影子镜像 `CpuMirrorPolicySync`、以及双缓冲真锁页预取器 `DualStreamPinnedPrefetcher`。下沉前须补充批量不超 `max_batch` 断言并注明可分页源数据内存口径。
3. WorkV5 领域薄适配器由对方线程科研代码与工程专家 E2 全权对接：在 `workv5_b1/learning/` 通过默认关闭开关 `--pipeline-mode` 挂载直算 `p_blocked`、批量 `build_step_dict`、带 `episode_id` 与三维位姿键之阶段一静态 L1 缓存、以及单槽独占之常驻四线程信念更新池。


## 3. 实测加速预期与否决清单

全部预期均直接来自 [bench_pipeline_preexp.json](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/bench_pipeline_preexp.json) 之真实测量，不含任何无法实现的预设。

1. WorkV5 在线 PPO 端到端主路径采用纯主机模块化流水线：十二进程即时异步派发、`CpuMirrorPolicySync`、直算 `p_blocked` 批量特征打包、阶段一静态 L1 缓存、`FlatRolloutBuffer`、`FrozenAnchorCache` 零次重算与 `DeferredResetScheduler` 组合。实测吞吐由 `Arm0` 之 `35.97 env_steps/s` 提升至 `Arm1` 之 `49.14 env_steps/s` 即增 `36.61%`，叠加四线程信念更新之 `Arm2` 达 `54.41 env_steps/s` 即增 `51.26%`。预计洁净子进程去除了同进程缓存抖动后稳态提升落在 `35%` 至 `55%` 区间。
2. 离线行为克隆显存优化采用 `DualStreamPinnedPrefetcher`：`N=576` 规模峰值显存由 `5927.91 MiB` 降至 `4531.58 MiB` 即省 `23.56%`，损失差仅 `3e-6`，双轮耗时保持 `15.159 s` 对 `15.054 s` 持平。后续改用双缓冲真锁页暂存区后需经 `Check C` 复测确认。
3. 单板 PYNQ-Z2 硬件加速真实定位：不在 WorkV5 在线二十一万参数热路径上强行抢跑显卡或处理器。其经实测验证的优势场景为无电脑端侧闭环低延迟推理即板端 `B=1` 约 `0.155 ms`、显存受限之 `MdTrans` 与 `UniMERNet` 卸载、以及后续通用宽矩阵强化学习网络即维度不小于 `256` 之批量离线计算。
4. 明确否决且不予实现的预设项：L1 `event_encoder` 卸载至 FPGA 慢 `29.1` 倍；Q8 FPGA 锚点直喂 WorkV5 KL 罚项漂移 `0.9496%` 超 `0.5%` 门禁；`tau=3/6 ms` 人为微批凑包略降吞吐；扩容十四或十六进程致峰值 RSS 达 `5123 / 5626 MiB` 超上限；以及一轮滞后异策略流水线违背超鞅因果与同策略红线。

## 4. 挂起门禁 `Gate-Reverify` 与后续执行顺序

应 [螺丝迷宫目标重拟](t3-thread://v2/bd568125-1876-4d55-abb1-f76e4a26b190/4bb30ab3-c76f-4f16-951c-52378ecedd29) E2 明确要求，当前严格停用主机 GPU 与多核 CPU 压测，已将 [bench_pipeline_reverify.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/bench/bench_pipeline_reverify.py) 挂起为强制验收门禁。

1. 第一步：待 `v5_screw_maze_lab` 完成 R2 `P0` 整改并获批准通过 `GateB1` 后，先在本工作树微调 `Arm3` 去除二次 `anchor_gpu` 前向、补充 `batch_size <= max_batch` 断言并分离异步 CPU 锚点与四线程更新单因素臂。
2. 第二步：在独立洁净子进程中执行 `bench_pipeline_reverify.py --mode all`，逐项验收 `Check A` 非零事件零误差、`Check B` 同轨迹偏差归因与控 `fused` KL 漂移不超过 `0.5%`、`Check C` 真锁页显存下降、四臂峰值 RSS 均不超 `4608.0 MiB` 与 `zero_torch_ok` 为真。
3. 第三步：在本工作树打包发布通用库 `fpga_torch 0.7.0` 与 `fpga_torch.pipeline`，随后与 E2 在隔离分支接入默认关闭之 `--pipeline-mode` 薄适配器并执行全链路验收。
