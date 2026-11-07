# KartBridge

CMU 16-831 课程项目。只在开源的 SuperTuxKart (STK) 中训练赛车策略，用冻结的基础模型把 STK 与马里奥赛车 Wii 的画面都转成深度（及道路/墙面分割），再将 STK 策略零样本测试于马里奥赛车。

更新：2026-10-12。开题截止：2026-10-13 23:59（美东）。

## 目录

```
README.md
requirements.txt          Python 3.10；torch 的 CUDA 版本需单独安装
docs/EXPERIMENT_LOG.md    实验命令与逐项结果
baseline_rgb/             RGB 基线（包 rgb_baseline、config、1.1M 步 checkpoint，自带 README，MIT）
kartbridge/               深度、外观、域差距、单赛道 BTR 实验代码
scripts/                  Wii-RL 评测、分割试探、基线评测表转录
third_party/btr/          BTR 网络与智能体（MIT，VIPTankz/BTR）
results/                  各实验 csv / md / 图
figures/                  开题图表与 figure_data.md
samples/                  五条 STK 赛道预览图（RGB | 逆深度 | 分割真值，`scripts/make_previews.py` 生成）
```

## 结果

| 实验 | 结果 | 局限 | 位置 |
|---|---|---|---|
| Depth Anything V2 对 STK 真值 | 140×75 下 δ<1.25：Small 0.87，Large 0.89；Small 约 179 帧/秒 | 100 帧，5 条赛道 | `results/exp2*` |
| 外观扰动不变性 | 七种扰动下深度变化量为灰度的 3–46% | 低对比度几乎不影响两种表示 | `results/expA_*` |
| 马里奥赛车画面的深度 | Small 与 Large 相关 0.997；帧间变化约为灰度的 7% | 无真值；仅 Luigi Circuit | `results/exp3_*` |
| 单赛道 BTR，灰度 vs 真值深度 | 完赛回合：灰度 0/1390，深度 19/1118 | 单种子；训练计划缩短；用渲染器真值而非 Depth Anything；只说明流程可学 | `results/expB` |
| RGB 基线（3 训练赛道，1.1M 步，种子 831） | 训练赛道 594/660 次起跑完赛；留出赛道 snowtuxpeak 0/220，进度 1.2–4.5% | 单种子、单留出赛道；成绩表由截图转录，无原始日志；原因未验证 | `results/rgb_baseline_eval.csv` |
| STK 与马里奥赛车深度图的可分性 | 分类准确率 0.94，两条 STK 赛道间 0.74；遮挡 HUD/车/路/天空、随机平移缩放均不下降 | 马里奥赛车仅一条赛道；原因未知 | `results/exp4_*` |
| Wii-RL 预训练模型 | 3 次中 2 次跑完三圈 | 单机测试 | `docs/EXPERIMENT_LOG.md` |
| 分割试探 | 现成街景模型在 STK 上道路 IoU 0.67 / 0.52；在马里奥赛车中把草地与护栏标为路（目视） | 马里奥赛车无真值 | `scripts/seg_probe.py` |

已撤回：“相机几何是深度图差异的主因”（相机参数扫描未生效，无证据）。pystk2 0.7.4 的 `instance` 分割全为 0，分割真值需用 PySuperTuxKart 1.1.2。

## RGB 基线

BTR 风格 Munchausen IQN，输入 STK RGB（`config.yaml` 与 checkpoint）：

- 观测 12 通道（3×4 帧）140×75；5 个转向动作，0.1 秒一次决策。
- 奖励：沿赛道进度，出界惩罚并提前终止。
- 网络：BTR IMPALA（model_size 1）+ 256 维线性层，3.73M 参数；回放 2^14；ColorJitter 0.2。
- 训练：lighthouse / hacienda / zengarden，按有效转移数平衡，1.1M 决策步。
- 环境：Linux/WSL2、Python 3.12、uv；在 `baseline_rgb/` 下 `uv sync --locked`，再 `fetch_assets.py`，入口为 `python -m rgb_baseline.train` / `rgb_baseline.infer`。包名与根目录的 `kartbridge` 不同，可共存。

checkpoint 为 `baseline_rgb/ckpt/policy.pt`（7.8 MB，seed 831、1.1M 步）。没有评测脚本、`episodes.jsonl` 与逐 checkpoint 日志，成绩未经独立复核。

## 运行环境

- 下载、采集帧和训练输出统一放在环境变量 `KARTBRIDGE_CACHE` 指定的目录，未设置时为仓库下的 `./cache`（见 `kartbridge/paths.py`）。命令行参数仍可单独覆盖。Wii-RL 目录用 `WIIRL_DIR` 指定，STK 的 Windows DLL 目录用 `KARTBRIDGE_STK_DLLS`。
- Windows 上 `pysupertuxkart2` 0.7.4 需手动补 DLL，见 `docs/EXPERIMENT_LOG.md` 的“安装”。
- 16 GB 内存下，BTR 训练与 Depth Anything Large 同时运行会耗尽内存，需依次运行。

## 待办

| 事项 | 说明 |
|---|---|
| 统一两套 STK 环境 | 深度实验环境：20 动作、4/60 秒一次决策、检查点奖励；RGB 基线：5 动作、0.1 秒、进度奖励 + 出界终止。Wii-RL 为 4/60 秒，决策间隔需对齐 |
| 评测日志与脚本 | 补充基线的评测脚本、逐 checkpoint 日志与硬件信息 |
| 更多留出赛道与种子 | 目前仅 1 条留出赛道、1 个种子 |
| 分割器 | 在 STK 真值标签上微调小分割模型（如 SegFormer-B0），强外观增强；建议用 BTR 的三条训练赛道生成标签，留出 snowtuxpeak（待确认） |
| 零样本迁移 | 在 Dolphin 环境接入深度/分割观测，实测 STK 到马里奥赛车 |