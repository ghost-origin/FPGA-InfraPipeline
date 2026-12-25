# EDA 期末大作业现场验收与实时演示手册

**适用工程**：[exp_final_optimize_workflow](file:///G:/EDA%20exp/exp_final_optimize_workflow) 分支 `optimize-workflow`

**演示目标**：在三至五分钟内向老师直观展示基于 PYNQ-Z2 FPGA 与 RTX 4060 GPU 异构协同的 MinerU 零气泡并行加速效果，涵盖板载硬件指示灯、实时显存与算力占用波形、双进度条并行重叠、终端实测对拍以及五秒纯硬件算子压测。

## 一、验收前 60 秒上电与准备清单

1. **接通板卡电源与千兆网线**：确认 PYNQ-Z2 静态网口 IP `192.168.2.99` 可达，笔记本接通原装电源适配器以防电池供电触发显卡降频。
2. **一键烧录第四版比特流并拉起主方法 `decode_server` 服务**：在 PowerShell 执行以下命令，完成后确认日志出现 `ARMED!`、端口 `:5000` 监听且板载绿灯 `LD0` 以 `1 Hz` 稳定闪烁。

```powershell
powershell -ExecutionPolicy Bypass -File "G:/EDA exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1" -SkipModels -SkipBuild -FlashBitstream -StartDecodeServer -VerifySync
```

3. **启动实时系统占用与双端进度监控看板**：新开一个 PowerShell 窗口运行以下命令，浏览器自动打开 `http://127.0.0.1:8765`，实时显示 `5000 / 5001` 双端口状态、四条硬件波形含琥珀色 `FPGA 占空%`、双端对向合拢进度条，并在运行结束自动退出时无覆盖保存 `<type>_<timestamp>.csv` 与 `.json` 至 `docs/live_traces/`。

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/live_demo_dashboard.py" --port 8765
```

## 二、两套独立实机实验的主方法与对照基线演示命令

1. **实验一：小语言模型生成实验即 `TinyStories-15M` 固定 `64` 分块双端工作窃取，面向单流 `B = 1` 公平口径展示 `93.9%` 连续满载与 `-28.2%` 总耗时缩短**
   1. 直接在看板第一排 `实验一 · 小语言模型生成` 依次点击 `对照基线：纯 GPU 单流`、`消融基线：GPU+ARM 尾窃取` 与 `主方法：GPU+FPGA 尾窃取`，或在终端分别执行，控制台会逐块实时滚动打印 GPU 头部与 FPGA 尾部生成的英文故事文本：

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_dual_deque_workstealing.py" --chunks 64 --single-mode ws_gpu_only
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_dual_deque_workstealing.py" --chunks 64 --single-mode ws_gpu_fpga
```

   2. 实机锁版对拍指标：三臂均严格产出 `6144` Token，纯 GPU 耗时 `30.950 s`、GPU 加同板 ARM 窃取 `27.958 s`，开启第四版 PL 硬核连续窃取仅需 **`22.220 s`**，相对纯 GPU 净省 **`8.73 s` 即 `-28.2%` 提速 `1.393x`**、相对同板 ARM 提速 **`1.258x`**，FPGA 连续分担 `17 / 64` 块即 `26.6%` 任务量、有效占空比高达 **`93.9%`** 且 `LD1` 全程常亮。

2. **实验二：MinerU 多模态文档解析实验与低占空比脉冲卸载对比**
   1. 在看板第二排 `实验二 · MinerU 多模态文档解析` 点击 `主方法：MinerU FPGA 并行流水` 时，看板会自动调用 `deploy_pynq1.ps1` 将板端从 `5000` 端口优雅切换至 `tensor_server` 端口 `5001` 并校验 `CmaFree >= 120000 kB`；如需手动在终端切换，可执行：

```powershell
powershell -ExecutionPolicy Bypass -File "G:/EDA exp/exp_final_optimize_workflow/pynq/src/scripts/deploy_pynq1.ps1" -SkipModels -SkipBuild -StartTensorServer -VerifySync
```

   2. 依次对比 `对照基线：MinerU 串行`、`退化对照：MinerU CPU 并行` 与 `主方法：MinerU FPGA 并行流水`，清晰展示两套实验的互补定位：实验一展示纯 Transformer 解码下的 `93.9%` 连续高占空比工作窃取，实验二展示多模态文档解析下的 `578 MB` 显存解耦、零气泡 `99.6%` VLM 满载及反证纯 CPU 崩溃：

```powershell
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b1_serial
& "E:/anaconda/envs/mineru/python.exe" "G:/EDA exp/exp_final_optimize_workflow/src/bench/bench_three_baselines.py" --docs all --single-mode b3_fpga_cpm --max-ffn-blocks 2 --vlm-cache-ratio 0.20
```

   3. 若现场时间紧，将 `--docs all` 改为 `--docs core` 即切换为 `39` 页约 `1` 分钟演示。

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
