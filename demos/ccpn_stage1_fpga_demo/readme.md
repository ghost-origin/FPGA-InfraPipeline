# CCPN 阶段一只读 FPGA 演示包

本目录包含面向锁版 `213,784` 参数 `CCPNAssemblyActorCritic` 的五文件独立只读演示与对齐核验资产，仅卸载冻结无梯度 `bc_anchor` 的五类紧凑子图，所有主机 FP32 红线模块与在线 PPO 反向传播一律留驻主机。

## 1. 文件组成

1. `manifest.json`：记录演示包元数据、硬件版本、检查点路径、卸载子图清单与红线保留清单。
2. `fpga_backend_demo.py`：独立只读核验脚本，依次运行套件 A、B、C、D。
3. `subgraph_parity_report.json`：汇总官方校验器、七个子图实例、真实阶段一张量与全 `120` 局 `dev_30_39` 对齐报告。
4. `async_overlap_trace.json`：汇总真实 RTX 4060 纯 FP32 训练步与 PYNQ-Z2 异步重叠时序，以及真实权重批量扫描结果。
5. `readme.md`：本说明文件。

## 2. 运行环境与复现命令

1. 硬件端：`pynq1` 地址 `192.168.2.99:5001`，`tensor_server` 第五版，CMA 容量 `100.0 MB`，混合自动分流阈值 `kCompactPlMinBatch = 4`。
2. 主机端：固定 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`torch.set_num_threads(1)`，使用 `E:/anaconda/envs/pytorch2.4.0/python.exe`。
3. 完整复现命令：`E:/anaconda/envs/pytorch2.4.0/python.exe demos/ccpn_stage1_fpga_demo/fpga_backend_demo.py`。
4. 快速复跑套件 A、B 与 D：`E:/anaconda/envs/pytorch2.4.0/python.exe demos/ccpn_stage1_fpga_demo/fpga_backend_demo.py --reuse-suite-c`。

## 3. 红线保留与精度对齐结论

1. 留驻主机 FP32 模块：低温亥姆霍兹自由能 `F_4`、三扇区势能头、`GRO` 风险头、超鞅财富递推、单峰 `Beta` 头、带掩码 `softmax`、三重价值网、`wave_encoder`、`memory` GRU 以及 L1 与 L2 信念更新。
2. 套件 A 官方校验器：`map_embed` 余弦相似度 `0.999976` 且零 `NaN`，`belief_embed` 余弦相似度 `0.999970` 且零 `NaN`，总结果通过。
3. 套件 B 七个子图与真实阶段一腔内张量：采样自 `bc_demos_v32_pilot/bc_shard_00.pt`，全部七个子图在四组批次上最小余弦相似度 `0.999949`，最大余弦相似度 `1.000000`，零 `NaN` 与零 `Inf`；独立残差 `pre_ln_ffn` 余弦相似度 `0.999997`；整网前向输出最小余弦相似度 `0.999882`，`g_comp_raw` 与 `g_fault_raw` 误差均为 `0.0`。
4. 套件 C 全 `120` 局 `dev_30_39` 对齐评测：`e2e_drift` 为 `0.0`，`norm_sr_drift` 为 `0.0`，`active_ret_comp_drift` 与 `active_ret_fault_drift` 均为 `0.0`，`sup_E_W_comp_H0` 与 `sup_E_W_fault_H0` 均为 `1.0`，MuJoCo 警告总数为 `0`。由于交付的 `bc_ccpn_full_s29_readonly.pt` 为未校准先导检查点且在 `dev_30_39` 上未进入螺腔，CPU FP32 基线与 FPGA 的 `active_weighted_return` 均落于默认值 `1.0`，绝对阈值 `0.95` 仅在已校准检查点上强制断言。

## 4. RTX 4060 与 PYNQ-Z2 异步重叠及分流扫描

1. 批量 `12`：纯 GPU 基线 `38.856 ms`，混合串行 `58.993 ms`，混合异步重叠 `31.436 ms`，较串行节省 `27.556 ms`，较纯 GPU 基线净快 `7.420 ms` 即降低 `19.1%`。
2. 批量 `64` 至 `256`：令牌展开后行数达 `2,560` 至 `11,264` 行，混合异步重叠耗时 `165.134 ms` 至 `647.797 ms`，慢于纯 RTX 4060 基线 `37.194 ms` 至 `40.153 ms`，故大批量仍应留驻 GPU。
3. 显存变化：冻结 `bc_anchor` 权重体积小，峰值显存差值为 `0.0 MiB`。
4. 真实权重 PL 与 PS 扫描：在批量大于等于 `4` 时 PL 第四版均优于 PS NEON，例如批量 `2048` 下 `fusion_gate` 板端耗时 PL `40.094 ms` 对比 PS `103.066 ms`，`map_to_belief_pre_ln_ffn` 板端耗时 PL `34.956 ms` 对比 PS `64.052 ms`。
