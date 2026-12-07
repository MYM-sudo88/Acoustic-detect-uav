## 项目说明

本仓库提供尚未发表的论文 **《UAV Acoustic Source Localization Method and
System Development Based on an Optimized Microphone Array and CNN-SRP-PHAT》**
所对应的代码、部分数据及预训练模型权重。论文发表后，将补充正式出版信息和引用格式。

项目内容包括麦克风阵列优化、CNN-SRP-PHAT训练与评估、基线方法对比、
仿真实验及真实飞行误差分析。所使用的第三方代码及其适用许可证见
`THIRD_PARTY_NOTICES.md`。

## 主要内容

| 路径 | 内容 |
|---|---|
| `fpga_acoustic/simulation` | 修正后的IcoCNN v4及方位角、SNR、复杂环境三个仿真实验 |
| `fpga_acoustic/simulation/results_12_2` | 当前论文四方法的逐次结果、汇总表、出图和Word表格脚本 |
| `fpga_acoustic/record_wav` | 数据集构建、划分、训练、M1–M6、数据组成和超参数消融 |
| `fpga_acoustic/record_wav/examples_pair_features` | 从真实数据抽取的训练256、验证128、测试128个麦克风对特征示例 |
| `fpga_acoustic/rtk` | 网络时钟探测、RTK采集、同步分析、轨迹和Bootstrap误差条 |
| `fpga_acoustic/save_traj_results` | 飞行RTK与声学定位CSV |
| `fpga_acoustic/realtime_srp_refactor` | 实时采集入口依赖的本地模块 |
| `matlab` | NSGA-II阵列优化、宽带方向图和频率加权分析 |
| `data` | 同步实验日志、标定点及PSD分析原始音频片段 |
| `docs` | 实验入口、数据/模型说明、路径修改记录、源文件清单与组名映射 |

## 安装与快速检查

建议Python 3.10或以上。PyTorch按目标电脑的CPU/CUDA环境安装。

```bash
python -m pip install -r requirements.txt
python tools/verify_release.py
python fpga_acoustic/simulation/train_ico_doa_baseline.py --verify-scenes-only
python fpga_acoustic/simulation/validate_ico_doa_pipeline.py
```

要复绘已有论文结果，无需重新训练：

```bash
python tools/replot_paper.py
python fpga_acoustic/rtk/plot_real_flight_error_uncertainty.py --out reproduced/real_flight_uncertainty --block-seconds 10 --replicates 2000
```

完整命令见[实验说明](docs/EXPERIMENTS.md)，权重及未提供数据见[数据与模型说明](docs/DATA_AND_MODELS.md)。
部分历史CSV实际采用制表符分隔，读取时需自动判断分隔符；发布副本保留原数值与文件。

## 必须区分的内容

1. **仿真CNN权重不等于真实RTK训练的CNN权重。** 前者位于仿真目录的
   `TDOA_Models_5_11_hhxx`，不能直接拿M6消融权重替代。
2. **旧脚本D4＝论文D3（等训练量混合组）**；论文D4是全量混合M6。
   已提供`docs/dataset_group_mapping.json`，保留旧文件名防止追溯时混淆。
3. IcoCNN的训练/验证/测试源音频划分与May-11源音频一致，但使用了新的角度均衡场景，
   **不是原CNN完全相同的297个训练场景**。移植采用32通道、496个麦克风对和上半球输出。
4. 最小特征示例仅供格式和流程检查，不能用来重新得到论文精度。
   完整真实数据重训需要另外恢复完整32通道录音或完整特征分片。
5. 本地未找到原`real_rtk_ablation_M1_M6`六组权重，故未拿其他模型冒充。
   六组测试结果、训练代码及现有数据组成/超参数消融权重均已保留。
6. 真实飞行三维轨迹结合了RTK距离；误差条的置信区间反映当前轨迹内部统计波动。

## PSD与频率加权音频

```bash
python tools/prepare_analysis_audio.py
python fpga_acoustic/simulation/analyze_hhxx_band_energy_snr.py --out-dir reproduced/band_energy
```

只保存原录音0.5–2.5秒、3.5–4.5秒、20–25秒的完整32通道PCM样本。
重建文件的其他时间段为零填充，不是完整原录音；仅用于上述指定窗口的PSD、SNR与权重分析。
频带定位脚本原默认使用20–50秒，精确复现该实验须补充原始完整`hhxx_4.wav`，
不能把未提供区间的零填充当作真实音频。

## 上传GitHub

把**本目录内的内容**作为仓库根目录上传，不要把整个工作区或本目录外的`.git`上传。
推荐Git方式推送，命令见英文README。整理过程没有执行提交或推送。
若更新现有仓库，先在独立克隆中合并检查，避免把工作目录中大量缓存文件一并提交。

第三方许可证已保留，详见`THIRD_PARTY_NOTICES.md`；本次整理没有擅自为原创代码、
数据或权重指定MIT等新许可证。
