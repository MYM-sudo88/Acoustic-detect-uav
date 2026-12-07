# 实验入口与运行命令

以下命令均从仓库根目录运行。重新计算的输出建议放在`reproduced/`或`runs/`中，
避免覆盖已归档的论文结果。不要把示例流程产生的权重用于论文结果。

## 1. 四方法仿真

唯一正式入口位于`fpga_acoustic/simulation/`：

- `offline_doa_sim_compare_azimuth.py`：固定俯仰角30度、SNR 10 dB，36个方位角，各200次。
- `offline_doa_sim_compare_snr.py`：固定方位角0度、俯仰角30度，SNR从−20到5 dB，各200次。
- `complex_environment_robustness.py`：反射/混响及径向运动，默认50次、SNR 5 dB、距离10米、阵列高0.5米。

默认复用已归档的三种传统/CNN基线逐次结果，重新计算IcoCNN行；输入裁剪的配对关系会检查。
若从零重算四种方法，设`ACOUSTIC_SIM_REUSE_BASELINE=0`，复杂环境命令去掉`--reuse-baseline`。
完整CNN仿真计算路径要求CUDA；CPU快速检查使用下方的验证脚本。

PowerShell示例：

```powershell
$env:ACOUSTIC_SIM_REUSE_BASELINE='1'
$env:ACOUSTIC_SIM_GPU_ID='1'
$env:ACOUSTIC_SIM_WORKERS='4'
$env:ACOUSTIC_SIM_OUT_DIR='reproduced/azimuth'
python fpga_acoustic/simulation/offline_doa_sim_compare_azimuth.py
$env:ACOUSTIC_SIM_OUT_DIR='reproduced/snr'
python fpga_acoustic/simulation/offline_doa_sim_compare_snr.py
python fpga_acoustic/simulation/complex_environment_robustness.py --reuse-baseline --out_dir reproduced/complex
```

Linux Bash用`export NAME=value`设置相同环境变量。物理GPU编号1仅是示例，请按本机修改。
在进程内该物理GPU可能显示为`cuda:0`。

## 2. IcoCNN重训

```bash
python fpga_acoustic/simulation/train_ico_doa_baseline.py --verify-scenes-only
python fpga_acoustic/simulation/validate_ico_doa_pipeline.py
python fpga_acoustic/simulation/train_ico_doa_baseline.py --physical-gpu-id 1 --epochs 60 --batch-size 4 --patience 5 --out-dir reproduced/ico_training
```

缓存生成在CPU进行，网络训练使用指定GPU。中断后已存在完整缓存时可使用`--cache-only`。
首次运行不要加该参数。训练场景为1728，随机验证99，固定角度验证50，测试源不参与训练。
验证缓存存在后可使用`validate_ico_doa_checkpoint.py --checkpoint ... --cache-dir ...`诊断。
测试新权重时设置`ICO_DOA_CHECKPOINT`指向新生成的`best.pt`，否则仍使用发布的原权重。

## 3. 真实RTK数据：划分、构建、训练及消融

完整录音/分片数据不在此最小发布包内。恢复原数据到`fpga_acoustic/record_wav/`
下元数据所列路径后，使用以下脚本。所有参数请以`--help`及原训练报告为准。

| 阶段 | 脚本 |
|---|---|
| 录制带时间元数据的32通道WAV | `record_32ch_with_time_meta.py` |
| 训练/验证/测试划分 | `resplit_fixed_point_manifest_6_8_final.py` |
| RTK几何标签与Multi-PHAT分片 | `build_real_rtk_absolute_cnn_tdoa_dataset.py` |
| 主CNN训练 | `train_real_rtk_tdoa_cnn_final.py` |
| M1–M6及超参数/数据组成消融 | `train_real_rtk_m1_m6.py` |
| 全32通道、496对消融测试 | `test_real_rtk_m1_m6.py` |

仅做最小特征格式/流程检查（结果不用于论文）：

```bash
python tools/smoke_inference.py
python fpga_acoustic/record_wav/train_real_rtk_tdoa_cnn_final.py --data_dir fpga_acoustic/record_wav/examples_pair_features --out_dir reproduced/example_cnn --epochs 1 --batch_size 64 --patience 1 --no_amp
```

原M1–M6组件消融权重目录未在本机找到，已保留其逐窗口预测和汇总结果。
等训练量混合组的文件名仍为旧D4，对应论文D3，见组名映射文件。

## 4. 真实飞行误差与不确定性

```bash
python fpga_acoustic/rtk/plot_real_flight_error_uncertainty.py --out reproduced/flight_uncertainty --block-seconds 10 --replicates 2000
python fpga_acoustic/rtk/plot_compare_rtk_srp_cnn_trajectory.py --rtk_file ../save_traj_results/6_9_5.csv --pred_file ../save_traj_results/dual_srp_phat_cnn_srp_raw_6_9_5_20260609_161737.csv --out_dir ../../reproduced/flight1
python fpga_acoustic/rtk/plot_compare_rtk_srp_cnn_trajectory.py --rtk_file ../save_traj_results/6_9_6.csv --pred_file ../save_traj_results/dual_srp_phat_cnn_srp_raw_6_9_6_20260609_162500.csv --out_dir ../../reproduced/flight2
```

轨迹脚本的相对路径按脚本所在目录解析；误差条脚本按项目目录解析。
俯仰角/方位角误差与RTK距离辅助三维重建误差必须区分。

## 5. 软件同步与1 Hz RTK分析

`network_clock_probe.py`与`rtk_one_click_sync_pi.py`分别用于PC探测和树莓派采集。
NTRIP账号通过`RTK_NTRIP_USER`、`RTK_NTRIP_PASS`环境变量或交互输入提供。
发布包未包含账号密码。串口路径按实际NMEA/RTCM接线指定，不能假设USB编号固定。

```bash
python fpga_acoustic/rtk/analyze_sync_session_12_2_1.py
```

该命令使用`data/sync_session`中的CSV和必要会话元数据，输出至
`reproduced/sync_analysis_12_2_1`。原CSV已保留，无需原视频或完整录音即可进行时间统计。
统计量不等于绝对音频—RTK同步误差；0.5 Hz留出检查不等于直接测得1 Hz区间内的真实轨迹误差。

## 6. 阵列优化与频率加权

MATLAB需Global Optimization Toolbox；频谱计算需Signal Processing Toolbox。

```bash
python tools/prepare_analysis_audio.py
python fpga_acoustic/simulation/analyze_hhxx_band_energy_snr.py --out-dir reproduced/band_energy
```

在MATLAB中进入`matlab/`，运行`plot_9_1`，输出位于`matlab/runs/weight_sensitivity`。
`nsga2_optimize_spoke_array_d`用于重做NSGA-II优化，不是复绘结果的必要步骤。
该优化脚本包含`UseParallel=true`，没有并行工具箱时自行设为false。
`reference_results`和仿真目录`weight_sensitivity`保留原始结果。

频带定位敏感性原默认使用原录音20–50秒。最小发布包只提供20–25秒的分析窗口，
**不能**用零填充代替未发布的25–50秒来声称精确重现该实验。

## 7. 图表

```bash
python tools/replot_paper.py
python tools/replot_paper.py --table
```

输出到`reproduced/paper_4_5_assets`，保持归档的原图表不变。
