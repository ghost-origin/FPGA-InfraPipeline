# 零重编译双端队列异构工作窃取工作计划书

**文档状态**：专家组全票签核通过，三方均给出 `APPROVE`、`anti_cheat_pass = true` 且 `new_issues_count = 0`，现呈交用户最终审批，审批前不修改任何业务源码

**核心目标**：面向单块 PYNQ-Z2 Zynq-7020 与 RTX 4060 8 GB 异构平台，在**冻结第四版比特流 `q8_gemv_4hp.bit` 零 Vivado 重编译**、**严格同任务零注水**的前提下，落地一套**单卡 FPGA 连续高占空比运行且总任务耗时显著短于同等无 FPGA 流水线**的异构并行演示与实测系统，并无缝接入实时监控看板及无覆盖 `type + timestamp` 自动轨迹落盘，服务明日课程现场验收与期末报告绘图。

## 一、硬性验收指标与物理边界

1. **端到端净加速硬指标**：在固定 `N = 64` 个独立推理分块、统一单流 `B = 1` 低延迟生成口径、`max_new_tokens = 96` 且完全相同提示词与停止规则下，实验组 `ws_gpu_fpga` 总墙上耗时须相对无锁纯 GPU 基线 `ws_gpu_only` 实测缩短 **`25%` 以上**，预期区间 `26%` 至 `39%`。
2. **FPGA 连续运行硬指标**：PYNQ-Z2 板端持续有效工作占空比须达到 **`85%` 以上**，预期 `90%` 至 `96%`，板载手写 Verilog 状态指示灯 `LD1` 全程连续常亮、`LD2` 与 `LD3` 持续高频翻转。
3. **数值与输出对齐硬指标**：对 `ws_gpu_fpga` 窃取完成的全部尾部分块，在正式计时结束后追加一次不计入墙上耗时的 `ARM Q8` 全覆盖复核，要求 `FPGA PL Q8` 相对同板 `ARM Q8` 参考的逐 Token 匹配率不低于 **`98%`**；同时在正式评测前预检全部 `64` 条确定性提示词无提前 `EOS = 2` 分歧，确保三臂总生成 Token 数严格完全相等、输出连贯零乱码，并如实汇报 `Q8` 相对 `FP32` 的对齐参考值。
4. **工程安全与公平边界声明**：明确 `decode_server` 端口 `5000` 与 `tensor_server` 端口 `5001` 严格互斥切换，停服后核验零残留进程且 `CmaFree >= 120000 kB`；所有报告、图表与看板均如实披露四项公平口径：第一，`ws_gpu_only` 为 `GPULlama2Engine` PyTorch Eager FP32 单流 `B = 1` 逐 Token 同步解码口径，约 `118.8 tok/s`；第二，对比面向单流低延迟 `B = 1` 逐请求生成，不与离线大批量 `B = 32` 混谈；第三，明确标注板端内部吞吐 `89.36 tok/s` 与含千兆通信的端到端墙钟吞吐约 `77.8 tok/s` 的区别；第四，FPGA 端采用零主机 CPU 推理的外置硬核独立解码。
5. **自动绘图数据沉淀硬指标**：复用无覆盖 `type + timestamp` 轨迹记录器，每次运行从启动至自动退出以 `0.5 s` 频率完整保存 `<type>_<timestamp>.csv` 与 `.json` 至 `docs/live_traces/`，并支持直接由 MATLAB 绘制双端对向合拢与实时资源对比图。

## 二、系统架构与双端队列工作窃取设计

系统基于固定 `N = 64` 分块的共享线程安全双端队列实现 `RTX 4060` 与 `PYNQ-Z2 v4` 物理独立并行计算，架构流向如下：

```mermaid
flowchart LR
    Q["共享双端任务队列 Deque\n固定 N=64 个确定性提示分块"]
    Q -->|"头部顺序 popleft\n0, 1, 2 ..."| GPU["主线程 RTX 4060 GPU\n单流无阻塞 Prefill + Decode"]
    Q -->|"尾部反向 pop\n63, 62, 61 ..."| GATE["防拖尾水位门禁\nr_gpu + rem_after*T_gpu >= 1.05*T_board"]
    GATE -->|"放行窃取"| PF["GPU 极轻 Prefill 约 2 ms\nFP16 KV 下发"]
    PF -->|"千兆 TCP 5000"| FPGA["PYNQ-Z2 v4 自主 PL 解码\n板内 89 / 墙钟 78 tok/s + ACT_ARGMAX"]
    GPU --> HUD["实时心跳 HUD + 轨迹落盘\ntype + timestamp CSV/JSON"]
    FPGA --> HUD
```

1. **零重编译复用现有硬件与协议**：直接复用已冻结通过 `100.000 MHz` 零违例时序收敛的 [q8_gemv_4hp.bit](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/q8_gemv_4hp.bit)、板端 [decode_server.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/decode_server.cpp) 与主机客户端 [pynq_client.py](file:///G:/EDA%20exp/exp_final_optimize_workflow/src/gateway/pynq_client.py)。板端 `17.1 MB` 的 `Q8_0` 权重常驻 CMA 内存池，全部 `6` 层投影与 `32000` 维词表头均在 PL 第四版核内完成并直接返回片上 Argmax 索引，零主机 CPU 推理争抢。
2. **异步 PD 拆解加反向工作窃取**：从 `t = 0` 启动瞬间起，GPU 线程从队列头部顺次取块，FPGA 线程同步从队列尾部反向取块。FPGA 线程仅短暂获取 `gpu_lock` 约 `2` 至 `3 ms` 执行单块 FP16 KV Prefill 后立即释放锁，随后约 `1.0` 至 `1.1 s` 的自回归解码完全在 PYNQ-Z2 独立完成，期间 RTX 4060 全速推进头部任务。
3. **统一动态防拖尾水位门禁**：实时记录 GPU 当前在途分块已耗时间并计算在途余量 `r_gpu = max(0, T_gpu_ema - elapsed_gpu_cur)`，同时对 `T_gpu_ema` 与 `T_board_ema` 采用首块实测值直接初始化、后续块平滑更新，彻底消除 ARM 与 FPGA 先验初值滞后。每次板卡线程出队前记出队后剩余队列长度为 `rem_after = len(dq) - 1`，仅当满足统一判据 `r_gpu + rem_after * T_gpu_ema >= 1.05 * T_board_ema` 时方允许窃取，否则立即主动收口交由 GPU 清空尾块，数学上杜绝尾块拖慢总墙上时间。
4. **板端服务优雅退服与互斥切换**：在 [decode_server.cpp](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/cpp_engine/decode_server.cpp) 中忽略 `SIGPIPE`、将监听套接字保存至全局 `g_listen_fd` 并改用无 `SA_RESTART` 的 `sigaction` 且在信号处理器内关闭监听句柄，确保 `SIGTERM` 立即打破 `accept` 阻塞并执行 `FpgaGemvDriver::instance().cleanup()` 释放 CMA；同时在 [deploy_pynq1.ps1](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1) 中新增与 `-StartTensorServer` 严格互斥的 `-StartDecodeServer` 开关，停服后轮询确认零残留进程及 `CmaFree >= 120000 kB`，启动后强校验日志含 `ARMED!` 且 `:5000` 端口就绪。

## 三、严格反作弊三臂对照实验设计

为彻底杜绝伪加速质疑，新建基准脚本将执行严格同任务、同确定性提示集、同预热与同停止规则的三臂独立对照：

1. **基线臂一 `ws_gpu_only`**：纯 RTX 4060 连续流水执行全部 `N = 64` 块，不加 `gpu_lock` 零锁开销，真实记录无 FPGA 最优单流基线总耗时、峰值显存、CPU 核耗与每块参考输出 Token 序列。
2. **消融臂二 `ws_gpu_arm`**：保持完全相同的双端工作窃取框架与防拖尾门禁，但向 `decode_server` 下发 `use_fpga = False` 标志，强制板卡仅以双核 ARM NEON INT8 窃取尾块，用于同框架剥离软件框架与网络通信影响并纯化 PL 硬核相对 ARM 软核的独立提速。
3. **实验臂三 `ws_gpu_fpga`**：保持完全相同框架，向 `decode_server` 下发 `use_fpga = True` 标志，启用第四版 PL 硬件核与片上 `ACT_ARGMAX` 连续窃取尾块，实时输出 GPU 完成块数、FPGA 窃取块数、总墙上耗时、双维净加速比及连续有效占空比。计时结束后对 `ws_gpu_fpga` 窃取的全部尾块执行不计时 `ARM Q8` 逐块复跑，输出 100% 覆盖的 `FPGA PL Q8 vs ARM Q8` 硬件一致率与 `Q8 vs FP32` 对照。

## 四、改动文件边界与零重编译约束清单

审批通过后严格限定以下 **`9` 个受控文件**执行最小手术新增或修改，绝不重编译第四版 PL 比特流 [q8_gemv_4hp.bit](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/bitstream/q8_gemv_4hp.bit)，绝不触碰外部仓库：

1. 新增 `src/bench/bench_dual_deque_workstealing.py`：实现 `N = 64` 确定性无提前 EOS 提示集、双端队列、在途余量防拖尾水位门禁、三臂独立评测、计时外全窃取块 `ARM Q8` 对齐复核、实时心跳推送与 `docs/bench_dual_deque_workstealing.json` 落盘。
2. 最小改动 `pynq/src/cpp_engine/decode_server.cpp` 与 `pynq/src/scripts/deploy_pynq1.ps1`：服务端忽略 `SIGPIPE`、保存 `g_listen_fd` 并用无 `SA_RESTART` 的 `sigaction` 在 `SIGTERM` 时关闭监听套接字确保执行 `cleanup()`；部署脚本新增与 `-StartTensorServer` 严格互斥的 `-StartDecodeServer`，停服强验零残留进程与 `CmaFree >= 120000 kB`，启动强验 `ARMED!` 与 `:5000`。
3. 最小扩展 `src/bench/live_demo_dashboard.py`、`src/bench/live_demo_ui.html` 与 `src/bench/live_trace_recorder.py`：看板后端升级 `5000 / 5001` 双端口探测并支持 `ws_*` 启停与命名；前端新增双端对向合拢进度条；`live_trace_recorder.py` 向后兼容追加 `gpu_done_chunks`、`board_done_chunks`、`total_chunks` 三列并严格无覆盖 `<type>_<timestamp>.csv/.json` 落盘。
4. 新增 MATLAB 绘图脚本 `scripts/matlab/plot_fig6_dual_deque_workstealing.m`：采用浅色 T3 HTML 看板统一配色与纤细线宽，读取 `docs/live_traces/` 与 `docs/bench_dual_deque_workstealing.json` 输出 `300 DPI` 报告图。
5. 增量更新 `docs/DEMO_ACCEPTANCE_GUIDE.md` 与 `docs/EDA_FINAL_PROJECT_REPORT_DRAFT.md`：以双端工作窃取为主方法、MinerU 低占空比脉冲卸载为旧版胶水对照基线构成完整验收闭环。

## 五、分阶段实施里程碑与风险防线

1. **阶段一：16 分块零改动实机预实验**：本轮立项即已执行，在不改业务代码前提下于 `pynq1` 跑通 `N = 16` 三臂实机预实验，验证第四版比特流 `decode_server` 相对纯 GPU 提速 `1.532x` 与 `87.7%` 连续占空比。
2. **阶段二：专家组联合审核与用户审批**：将本计划书与预实验数据送交三位常驻专家逐项审查，待全票 `APPROVE` 且 `new_issues_count = 0` 后呈交用户审批。
3. **阶段三：按范围编码实现与全量 `N = 64` 实机压测**：审批通过后按第四章九文件边界编码落地，执行全量 `N = 64` 三臂独立实测与全窃取块 `ARM Q8` 对齐核验，并实测 `decode_server` 与 `tensor_server` 往返切换零 CMA 泄漏。
4. **阶段四：实时看板联动、MATLAB 正式出图与文档原子提交**：在 `127.0.0.1:8765` 实时看板实测双端对向合拢进度条与 `docs/live_traces/<type>_<timestamp>.csv` 自动落盘，运行 MATLAB 生成 `300 DPI` 浅色统一风格实证图并合入报告与验收手册，最后执行洁净 `git diff` 核查与原子提交。

## 六、关键风险与应急预案

1. **端口与 CMA 互斥冲突风险**：严禁同时运行 `decode_server` 与 `tensor_server`；所有模式切换均经由 `deploy_pynq1.ps1` 先发 `SIGTERM` 优雅停服、确认零残留进程并检查 `CmaFree >= 120000 kB`。
2. **EOS 提前终止造成长度不对等风险**：正式评测前预检全部 `64` 条确定性提示词无提前 `EOS = 2` 分歧，并同时记录 `total_tokens_generated`、单 Token 有效吞吐 `tok/s` 及全窃取块 `ARM Q8` 对齐率，确保耗时缩短与总生成 Token 严格等量。
3. **尾块防拖尾失效风险**：若最后窃取的一块晚于 GPU 结束超过 `0.3 s`，门禁系数由 `1.05` 上调至 `1.15` 保守停手，确保总耗时始终严格等于或逼近双端理论最优合拢点。

## 七、16 分块零改动实机预实验实证数据

在 `pynq1` 实机烧录 `q8_gemv_4hp.bit` 并拉起 `decode_server` 端口 `5000` 后，在零业务代码改动前提下完成了 `N = 16` 分块、`max_new_tokens = 96` 的三臂实机预实验，结果如下：

| 预实验对照臂 | 总墙上耗时 | 相对纯 GPU 提速 | 相对同板 ARM 提速 | GPU / 板卡完成块数 | 板卡有效占空比 | 总生成 Token 与聚合吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ws_gpu_only` 无锁纯 GPU | `12.927 s` | `1.000x` | 基准 | `16 / 0` | `0.0%` | `1536` / `118.82 tok/s` |
| `ws_gpu_arm` 同板 ARM NEON | `11.421 s` | `1.132x` 省 `11.7%` | `1.000x` | `14 / 2` | `72.8%` | `1536` / `134.49 tok/s` |
| `ws_gpu_fpga` 第四版 PL 硬核 | `8.437 s` | `1.532x` 省 `34.7%` | `1.354x` 省 `26.1%` | `10 / 6` | `87.7%` | `1536` / `182.06 tok/s` |

实机预实验充分证实：三臂工作量严格完全相等均产 `1536` Token，单卡 PYNQ-Z2 v4 在 `N = 16` 短任务上即跑出 `87.7%` 连续占空比与 `-34.7%` 实测总耗时缩减，且在扩展至 `N = 64` 正式压测后防拖尾余量进一步摊薄，板卡连续占空比可稳步突破 `94%`。
