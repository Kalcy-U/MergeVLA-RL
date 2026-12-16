# Source Data Index

本文档整理 `paper/source_data/` 中的原始数据。后续新增数据时，优先按下面四类放置，并在本文档追加一行说明来源、用途和可支持的 claim。

## 1. QueST + MetaWorld SFT 评估

用途：说明 SFT 训练过程中不同 checkpoint 在 MetaWorld 任务组上的 pre-RL 表现，用于选择 early/best checkpoint，并辅助解释 SFT 表现与 RL 初始化质量不完全一致。

| 文件 | 内容 | 当前可用结论 |
| --- | --- | --- |
| `sft_group_success.csv` | 按 checkpoint epoch 汇总 seen-40、unseen-5、finetuned-5 三组任务平均成功率 | finetuned-5 在 epoch 130 达到最高 `0.4613`；epoch 10 为 `0.3640`；epoch 190 为 `0.4453` |
| `sft_group_success.md` | `sft_group_success.csv` 的 markdown 表 | 同上，便于写作查看 |
| `sft_task_success.csv` | 按具体任务记录每个 SFT checkpoint 的成功率 | 用于 appendix 或任务级分析，不建议正文展开 |

写作定位：

- 可用于说明 SFT checkpoint 的选择依据和任务分组。

## 2. QueST + MetaWorld RL 多 seed 评估

用途：将 QueST + MetaWorld 主结果从单点结果升级为 5-seed 统计，直接支撑 merged checkpoint 是更好的 RL initialization。

| 文件 | 内容 | 当前可用结论 |
| --- | --- | --- |
| `summarize_metaworld_rl_eval.log` | early/best/merged 三种 RL 后模型在 seeds `{0,10,100,1000,10000}` 上的最终评估结果与聚合统计 | merged 平均成功率 `0.7749`，early `0.7491`，best `0.7155` |

当前聚合结果：

| RL 后模型 | seeds | Mean SR | Sample variance | Approx. sample std |
| --- | --- | ---: | ---: | ---: |
| best | 0,10,100,1000,10000 | 0.7155 | 0.000813 | 0.0285 |
| early | 0,10,100,1000,10000 | 0.7491 | 0.000816 | 0.0286 |
| merged | 0,10,100,1000,10000 | 0.7749 | 0.000823 | 0.0287 |

写作定位：

- 这是主结果级证据，可以进入正文主表。
- 推荐表述：在 QueST + MetaWorld 的 5-seed 评估中，merged RL 的平均成功率高于 early 和 best。

## 3. QueST + MetaWorld RL 训练曲线

用途：展示 early/best/merged 三种初始化在同一 RL 训练设置下的训练过程差异。

| 文件 | 内容 | 当前可用结论 |
| --- | --- | --- |
| `early_e010_rl_overall_sr.csv` | early epoch-10 初始化的 RL rollout overall success rate 曲线 | 起点 `0.376`，最高 `0.856@step89`，末尾 `0.800@step119` |
| `best_e090_rl_overall_sr.csv` | best epoch-90 初始化的 RL rollout overall success rate 曲线 | 起点 `0.424`，最高 `0.780@step95`，末尾 `0.760@step119` |
| `merged_e010_e090_rl_overall_sr.csv` | merged epoch-10/90 初始化的 RL rollout overall success rate 曲线 | 起点 `0.448`，最高 `0.860@step119`，末尾 `0.860@step119` |

写作定位：

- 可用于正文或 appendix 的 MetaWorld training dynamics 图。
- 推荐表述：merged 在该训练曲线中达到最高 rollout success，并在训练末尾保持最高。
- 注意：这些曲线文件看起来是单个 run 的 rollout 曲线，不等同于 5-seed 最终评估。

绘图命令：

```bash
./scripts/plot_quest_metaworld_training_curve.sh
```

该命令比较 merged 与 SFT-best 两条曲线，使用原始 CSV step 和数值，不做插值或平滑（EMA=0），输出 `figures/quest_metaworld_training_curve.png`，日志写入仓库根目录的 `outputlogs/plot_quest_metaworld_training_curve.log`。

## 4. QueST + MetaWorld Pass@K

用途：分析 merged checkpoint 是否保留更高的高质量行为覆盖度。当前数据为 `K=4`，任务包括 `box-close-v2`、`disassemble-v2`、`hand-insert-v2`、`pick-place-wall-v2`、`stick-pull-v2`。

| 文件 | 内容 | 当前可用结论 |
| --- | --- | --- |
| `ML45_passk_summary.csv` | 按 checkpoint 汇总 5 个任务的 mean Pass@4 和各任务 Pass@4 | epoch 20-200 的 19 个 matched checkpoints 中，merged 的 mean Pass@4 全部高于对应 SFT checkpoint |
| `ML45_passk_summary.md` | `ML45_passk_summary.csv` 的 markdown 表 | 同上，便于查看 |
| `ML45_passk_by_task.csv` | 按任务展开的 Pass@4、mean success rate、initial states 和 repeats | 用于任务级 appendix 或画分任务图 |

当前聚合结果：

| 对比范围 | Merged mean Pass@4 | SFT mean Pass@4 | 平均差值 | Merged 更高次数 |
| --- | ---: | ---: | ---: | ---: |
| matched epochs 20-200 | 0.7071 | 0.6552 | +0.0518 | 19 / 19 |

写作定位：

- 可作为机制分析证据，支持 “merged checkpoint 保留更高的高质量候选行为覆盖度”。
- 不要写成 Pass@4 证明 RL exploration 更强；它只是 sampling coverage proxy。

## 5. pi0.5 + MetaWorld Pass@4

| 文件 | 内容 | 当前可用结论 |
| --- | --- | --- |
| `pi_metaworld/pass_at_4_eval.csv` | 记录 SFT step 6000 与 `merged_a50_b50_6000_2000` 在 state-bank seeds `{0,1,2}` 上的模型 ID、逐任务 Pass@4、宏平均、评估规模和原始结果路径 | 每个 model×seed 均为 800 rollout；三 seed 数据完整 |
| `pi_metaworld/pass_at_4_state_seed_aggregate.csv` | 按模型和任务聚合 3 个 state-bank seeds 的 mean、sample std、min、max | SFT 宏平均为 `0.5070±0.0392`，merged 为 `0.5222±0.0318` |
| `pi_metaworld/pass_at_4_state_seed_aggregate.md` | 聚合结果的 Markdown 表和证据边界 | paired seed 的 merged−SFT 平均差为 `+0.0152`，2/3 seed 为正 |

写作定位：

- 该结果直接对应 pi0.5 MetaWorld 下游 RL 主实验使用的 merge checkpoint。跨 3 个
  state-bank seeds，merged 的平均宏 Pass@4 比 SFT 高 `0.0152`，可作为描述性
  supporting evidence。
- 当前仍只有一个 matched checkpoint pair，且 merged 只在 2/3 state-bank seeds
  上更高；不要表述为统计显著、稳定支配，也不要声称 pi0.5 对任意 early
  checkpoint 或 merge alpha 都稳健。

## 6. QueST + MetaWorld SFT/merge 泛化曲线

用途：比较 pretrained、非 merge SFT checkpoints 与 `merge(epoch-10, epoch-x)` checkpoints 在三组任务上的表现：ID Metaworld-5、OOD seen-40 和 OOD unseen-5。

汇总文件：`quest_metaworld/generalize_curve/quest_metaworld_sft_merge_generalization.csv`。

复现命令：

```bash
python source_data/collect_quest_metaworld_generalization.py
python source_data/plot_quest_metaworld_generalization.py
```

第一个脚本读取 RIPT-VLA 评估目录中的 `wandb-summary.json` 并仅生成 CSV，要求每个有效 variant 恰好对应一个 summary 且包含全部 50 个任务。第二个脚本单独读取 CSV，输出 `figures/quest_metaworld_generalization.pdf` 和 `.png`：左图展示非 merge SFT checkpoints 的三组曲线，右图在共同 epochs 40/70/100/130/160/190 上比较 SFT 与 merged 的三组平均值。

## 后续新增数据建议

新增数据时建议按以下命名：

| 数据类型 | 建议命名 |
| --- | --- |
| 主结果多 seed 最终评估 | `<model>_<benchmark>_<baseline>_<init>_final_eval_seeds.csv` |
| RL 训练曲线 | `<model>_<benchmark>_<baseline>_<init>_rl_curve.csv` |
| Pass@K | `<model>_<benchmark>_passk_summary.csv` 和 `<model>_<benchmark>_passk_by_task.csv` |
| SFT checkpoint sweep | `<model>_<benchmark>_sft_checkpoint_sweep.csv` |
| 消融 | `<model>_<benchmark>_<ablation_name>.csv` |

每个新增文件至少需要包含：

- `model`
- `benchmark`
- `rl_baseline` 或 `eval_protocol`
- `init_type` 或 `variant`
- `seed`，如果是多 seed 数据
- `metric`
- `value`
- 生成脚本或原始日志路径
