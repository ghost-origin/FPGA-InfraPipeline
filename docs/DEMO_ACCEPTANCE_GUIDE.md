# EDA 期末大作业现场验收与实时演示手册

**适用工程**：[exp_final_optimize_workflow](file:///G:/EDA%20exp/exp_final_optimize_workflow) 分支 `optimize-workflow`

**演示目标**：在三至五分钟内向老师直观展示基于 PYNQ-Z2 FPGA 与 RTX 4060 GPU 异构协同的 MinerU 零气泡并行加速效果，涵盖板载硬件指示灯、实时显存与算力占用波形、双进度条并行重叠、终端实测对拍以及五秒纯硬件算子压测。

## 一、验收前 60 秒上电与准备清单

1. **接通板卡电源与千兆网线**：确认 PYNQ-Z2 静态网口 IP `192.168.2.99` 可达，笔记本接通原装电源适配器以防电池供电触发显卡降频。
2. **一键烧录第四版比特流并拉起 `tensor_server v7` 服务**：在 PowerShell 执行以下命令，完成后确认日志出现 `arena=100 MB`、端口 `:5001` 监听且板载绿灯 `LD0` 以 `1 Hz` 稳定闪烁。

```powershell
powershell -ExecutionPolicy Bypass -File "G:/EDA exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1" -SkipModels -SkipBuild -FlashBitstream -StartTensorServer -VerifySync
```

3. **启动纯 MinerU 实时系统占用与流水进度监控看板**：新开一个 PowerShell 窗口运行以下命令，浏览器自动打开 `http://127.0.0.1:8765`，实时显示 `5001` 端口状态、四条硬件波形含琥珀色 `FPGA 占空%`、任务结束瞬时归零，并在运行结束自动退出时无覆盖保存 `<type>_<timestamp>.csv` 与 `.json` 至 `docs/live_traces/`。

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/live_demo_dashboard.py" --port 8765
```

## 二、纯原生 MinerU 主方法与对照基线演示命令

1. **零 GPU 纯 FPGA 路线甲板内闭环验收模式 `fpga_pure_demo`：拖入任意 PDF 左右分栏实时标注预览**
   1. 打开看板 `http://127.0.0.1:8765`，直接将任意密集公式 PDF 拖入中部虚线拖拽区，或从下拉框选择样例 `02_hamiltonian_nn_16p.pdf`，左侧窗格立即渲染原文档本体 PDF 预览；保持勾选 `启用板内 8 层闭环解码`，点击绿色按钮 `纯 FPGA 高占空解析 (零GPU)` 或在终端执行下方命令。
   2. 该模式完全不加载 GPU VLM，GPU 显存占用 `0.0 MB`，单板 `81.28 MB` CMA 同时常驻 `UnimerMBartDecoder` 全 8 层加五万词表 `lm_head Q8` 连续批处理双槽乒乓引擎 `76.64 MB`、`HGNetv2` 宽聚合一乘一卷积 `2.95 MB` 与 `RT-DETR 6L` `1.69 MB` 共 `109.25 M` 真实参数，并启用全页零回退延迟武装优先级会话锁 `_PriorityBoardLock`、冷启动单次 8 公式点火与稳态 64 大池合并，严禁任何 `S2` 算子退回主机 CPU。实测 `02_hamiltonian_nn_16p.pdf` 全部 16 页共检出 `329` 区域与 `95 + 7` 条公式，全 16 页 `S2` 全部在 FPGA 实算计 `24` 次 `RT-DETR` 与 `8` 次 `HGNetv2` 卷积零主机回退，全部 102 条公式仅经 `5` 批头尾闭环传输与 `880` 步硬件解码零乱码完成，核心执行由旧版 `187.05 s` 降至 **`96.84 s`** 提速 **`1.932x`**，纯板端实算 **`86.31 s`** 内含 **`20.44 s`** 双槽真重叠、板端硬件占空比 **`89.1%`**、墙钟占空比 **`90.7%`**、主机未掩蔽占比仅 **`9.3%`**、板墙计算效率 **`98.3%`**、总千兆网流直降 `71.3%` 至 **`146.1 MB`**，同芯片可编程逻辑对比缓存态双核 ARM NEON 实测加速 **`11.80x` 至 `12.82x`**：

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/fpga_pure_demo.py" --pdf "G:/EDA exp/exp_final_optimize_workflow/samples/02_hamiltonian_nn_16p.pdf" --chunk-pages 4 --rtdetr-precision w4 --cpu-threads 6
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_unimer_pl_vs_arm.py"
```

2. **主方法：纯原生三模型同驻高占空 FPGA 流水 `b3_fpga_native`**
   1. 直接在看板顶部点击蓝色主按钮 `主方法：三模型 FPGA 流水`，或在终端执行下方命令。单板 `37.12 MB` CMA 同驻 `RT-DETR 6L`、`UniMERNet Dec 8L` 与 `Swin L3 6L` 共 `20` 个融合 FFN，90 页实测核心执行 **`158.17 s`** 较串行快 **`1.155x`**、峰值显存 **`7197.6 MB`** 较串行直省 **`982 MB`**、板端实算 **`65.34 s`** 硬件占空 **`41.3%`** 较旧版跃升 **`68.8x`**、板墙效率 **`85.2%`**、等效 Q8 带宽 **`10.91 GB/s`**：

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b3_fpga_native --vlm-cache-ratio 0.45 --rtdetr-precision w4 --swin-ffn-blocks 6
```

2. **全套对照基线命令：原始串行 `b1_serial`、无 FPGA 解耦对照 `b2_cpu_fixed` 与旧版低占空对照 `b3_fpga_cpm`**
   1. 在看板顶部可一键点击切换对照基线，或在终端分别执行：

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b1_serial
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b2_cpu_fixed --vlm-cache-ratio 0.45
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b3_fpga_cpm --max-ffn-blocks 2 --vlm-cache-ratio 0.20
```

   2. 若现场时间紧，在看板下拉框切换为 `核心集 39 页` 或命令行改用 `--docs core`，单次仅需约 `1` 分钟。

## 三、现场向老师直观展示加速的四个核心看点

1. **看物理硬件四颗 LED 指示灯**：运行原始串行版时，PYNQ-Z2 仅有 `LD0` 心跳灯以 `1 Hz` 独自闪烁，表明 FPGA 零接入；运行 FPGA 并行优化版进入公式密集页时，手写 Verilog 模块 [gemv_activity_led.v](file:///G:/EDA%20exp/exp_final_optimize_workflow/pynq/fpga/rtl/gemv_activity_led.v) 驱动的 `LD1` 立刻展宽常亮，`LD2` 与 `LD3` 高频交替翻转，肉眼直接证实 PL 加速核正在高频执行 `W4A8` 矩阵算子。
2. **看网页看板的双进度条并行错位**：运行原始串行版时，蓝色的 `S1 GPU VLM` 进度条与青色的 `S2 至 S6 完整转写` 进度条只能一格一格同步前进，每次 S1 算完都要停下来等后段；运行 FPGA 并行优化版时，蓝色 `S1` 进度条一路不停歇甩开后段持续奔跑，青色后段与右上角 `PYNQ-Z2 ops` 计数在下方同步追赶，直观呈现零气泡三级重叠流水。
3. **看近 90 秒实时波形与显存红线**：原始版运行期间，左上角显存进度条冲过红色警戒线触发 `逼近红线` 告警达 `8179.6 MB`，波形图中青色 `GPU%` 周期性掉坑；FPGA 并行版运行期间，显存稳压在 `7601.6 MB` 左右安全脱离 `8188 MB` WDDM 换页红线，GPU 利用率曲线拉直逼近 `99.6%` 满载，Host CPU 仅维持约 `1.6` 核轻载。
4. **看同屏实测对比卡片与自动落盘绘图数据**：两条命令依次跑完后，看板中部的三联对比卡片自动由 `90 页参考` 切换为 `现场实测`，直接亮出加速倍率、净省秒数、GPU 占空比增量、显存实降与板端 `0.98 s` 算子耗时；同时系统会自动将本次从按下启动到自动退出期间的全部 `0.5 s` 采样轨迹以无覆盖的 `type + timestamp` 命名永久保存至 `docs/live_traces/`，同步产出 MATLAB 可直接 `readtable` 读取的 `<type>_<timestamp>.csv` 与含逐分块元数据的 `<type>_<timestamp>.json`。

## 四、五秒纯硬件算子倍速补强与白底全景看板收口

1. **五秒纯硬件压测命令**：无需停止板端服务，在看板直接点击 `3. 5秒硬件算子压测` 或运行以下命令，当场展示 `W4A8 + out_q8` 硬件直通 `1.86x` 提速与 CMA 减半、融合 NEON `rx_fp16` `+8.9%` 提速以及 `50` 次循环 `0.000000 MB` 零泄漏。

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_v6_features.py"
```

2. **三基线全景与报告材料收口**：可顺手用浏览器打开白底静态看板 [three_baselines_dashboard.html](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/three_baselines_dashboard.html) 以及 `Slack Time` 分析图 [fig5_slack_potential_and_breakdown.png](file:///G:/EDA%20exp/exp_final_optimize_workflow/docs/figures/fig5_slack_potential_and_breakdown.png)，清晰交代原始串行、纯 CPU 并行崩溃与 FPGA 并行三组完整对照。

## 五、老师高频提问速答要点

1. **问为何不用电脑 CPU 直接做并行而一定要接 FPGA**：脱离 FPGA 的纯 CPU 并行基线虽能释放显存，但被迫将 `PaddleOCR text_recognizer` 等整套辅模型迁上主机 CPU，实测纯 CPU 裁片识别比 GPU 慢约 `690` 倍，导致 `14.78` 核满载、队列反压饿死 GPU `121.34 s`，总耗时退化至 `339.3 s`；引入 FPGA 卸载 `UniMERNet` 末两层重型 FFN 并腾出 `578 MB` 显存后，才能稳妥把最怕 CPU 的 `ocr_rec` 留在 GPU 上不足 `1 s` 收尾。
2. **问 FPGA 具体分担了哪些 GPU 与 CPU 任务**：在 GPU 侧直接卸载 `UniMERNet` 解码器 `layers.6` 与 `layers.7` 共 `4` 个 `768->3072->768` 线性层、`9.44 M` 参数及 `B <= 4` 全部 `1268` 次矩阵算子，板端仅耗 `0.980 s` 与 `5.06 MB` CMA；在 CPU 侧相比纯 CPU 方案免除了全部重型神经网络推理，使主机负载直降 `9.0x` 至 `1.64` 核且内存实省 `1055.8 MB`。
3. **问单卡和未来双卡还能继续提速多少**：当前单卡已将 GPU VLM 占空比压榨至 `99.6%` 极限，后续接入第二块 PYNQ-Z2 卸载全部 `8` 层 FFN 可将正 `Slack Time` 从 `+18.6 s` 扩大至 `+88.3 s`，为未来主干 VLM 量化合批释放 `55.1%` 以上的端到端压缩潜能。
