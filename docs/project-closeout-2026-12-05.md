# PRISM 项目终态封存（2026-12-05）

## 状态

本课题的训练、PPO、付费 Judge 和追加实验已经结束。本次封存只整理、校验、归档和清理
既有结果，没有启动新训练、PPO 或 API 调用。任何恢复计算都需要用户新的明确授权。

正式实验族为：

1. V5 10k 线性 Reward：同预算 Empirical / PRISM；
2. V5 14k 线性 Reward：同预算 Empirical / PRISM；
3. V6 20k 线性 Reward：同预算 Empirical / PRISM；
4. 全池 LoRA Reward PPO：16k / 32k / 65k 三个策略 checkpoint，作为控制。

V5 8k 是必须报告的失败边界，但不计入四个正式 headline 实验族。

## 正式结果

线性实验均从同一固定 revision 的 OLMo-2-0425-1B-SFT 出发，Reward 预算内两方法使用
相同的 16,384 PPO episodes。Win rate 为固定 HH500、AB/BA、`gpt-6-luna` medium；
KL 是外部 sequence KL；IFEval 是官方 541 prompts / 834 instructions 的 prompt-strict。

| Reward 预算 | PRISM vs Empirical，95% CI | PRISM vs SFT | Empirical vs SFT | KL（P / E） | tokens（P / E） | IFEval（P / E） |
|---:|---:|---:|---:|---:|---:|---:|
| 10k | 52.85% [48.95, 56.90] | 69.85% | 64.55% | 9.7950 / 12.7264 | 98.628 / 170.884 | 38.0776% / 39.0018% |
| 14k | 59.20% [55.35, 63.15] | 71.35% | 66.90% | 10.5526 / 12.7732 | 167.810 / 185.390 | 40.4806% / 41.9593% |
| 20k | 55.65% [51.70, 59.40] | 71.65% | 67.00% | 10.3287 / 13.7820 | 154.132 / 214.800 | 40.8503% / 39.3715% |

SFT 的 IFEval prompt-strict 为 45.4713%。因此，PRISM 在 14k 和 20k 的直接配对比较中
显著高于 Empirical，10k 方向为正但置信区间跨 50%；三组线性策略均不能被描述为无条件
优于 SFT，因为指令遵循仍有损失。

### 全池 LoRA Reward 控制

选中 Reward checkpoint 已见 147,360 个偏好对；完整训练共 159,682 对。

| PPO episodes | vs SFT win rate，95% CI | KL | tokens | IFEval prompt-strict |
|---:|---:|---:|---:|---:|
| 16,384 | 65.15% [61.20, 68.80] | 5.9122 | 172.776 | 42.5139% |
| 32,768 | 64.65% [60.75, 68.55] | 6.4437 | 152.464 | 42.8835% |
| 65,536 | 65.90% [62.15, 69.55] | 6.4843 | 160.830 | 41.2200% |

该控制没有与 PRISM 的直接配对 Judge，不能通过跨实验点估计声称 LoRA 或 PRISM 彼此更优。

### 8k 失败边界

PRISM vs Empirical 为 40.75% [36.65, 45.05]；PRISM / Empirical vs SFT 为
56.20% / 67.00%。这排除了“PRISM 在每个预算都更好”的表述，也使固定 16k PPO 对低预算
Reward 的过度优化成为与结果相容但尚未由单 seed 唯一证明的解释。

### 推断边界

- 所有置信区间都是单训练 seed 条件下的 prompt bootstrap，不是跨 seed 不确定性。
- V6 同时改变了 capped-simplex solver 和 PRISM dependent-rounding 抽样；跨 V5/V6 的变化
  只能作预算曲线描述，不能当作纯预算因果效应。
- Reward 开发指标不能替代策略层的直接 Win rate、KL 和 IFEval。
- 结果支持有限协议内的样本选择结论，不支持“普遍优于随机抽样”或“无损提升能力”。

## 权威证据

- 从首次平台探针起、含失败重跑与取消项的全历史目录：
  [`docs/all-experiments-catalog-2026-12-05.md`](all-experiments-catalog-2026-12-05.md)
- 928 条 Slurm row 的逐行索引与资源汇总：
  [`results/history`](../results/history)
- 跨实验单一索引：[`results/v6/formal-evaluation-summary.json`](../results/v6/formal-evaluation-summary.json)
- V5 完整 registry：[`results/v5/evaluation-registry.json`](../results/v5/evaluation-registry.json)
- V6 完整 registry：[`results/v6/evaluation-registry.json`](../results/v6/evaluation-registry.json)
- 10k：[`docs/v5-10k-results-2026-11-21.md`](v5-10k-results-2026-11-21.md)
- 14k：[`docs/v3-linear-ppo-results-2026-11-20.md`](v3-linear-ppo-results-2026-11-20.md)
- 20k：[`docs/v6-20k-results-2026-11-22.md`](v6-20k-results-2026-11-22.md)
- 8k：[`docs/v5-8k-results-2026-11-20.md`](v5-8k-results-2026-11-20.md)
- 统一协议：[`docs/v5-protocol-and-results.md`](v5-protocol-and-results.md)

两份 registry 共出现 59 条证据引用、39 个唯一证据文件；封存前全部重新计算 SHA-256，
均存在且与登记值一致。10k 的 3,000 个有效 Judge 判断由多次恢复共同组成，因此本机
`local/v5-execution/judge-10k` 整体保留，不按普通 attempt 清理。

原先探索的 DFPA 理论对齐未进入最终方法，已明确降级为历史材料：
[`docs/archive/dfpa-alignment/README.md`](archive/dfpa-alignment/README.md)。旧代理执行流水移至
[`docs/archive/AGENTS-history-2026-12-05.md`](archive/AGENTS-history-2026-12-05.md)。

## 盐城集群归档

终态归档位于：

```text
/online1/yangyanxin/yangyanxin/prism/archive/prism-final-2026-12-05
```

- 目录实际大小：4,620,651,358 bytes；
- 总文件数：4,411；`SHA256SUMS` 覆盖 4,409 个内容文件，另两个文件是清单本身和完成标记；
- 清单 SHA-256：`5dc3daac58a1c0045a1ecde247229ea8be641220a41bd241e50215ba03370fb6`；
- 完成标记 SHA-256：`8b6939077d132ead0295c49f1ff9670eac123daa56e59016a6a05daad4e4a0f9`；
- 全量 `sha256sum -c SHA256SUMS` 在建档后、清理后均退出 0；
- 12 个关键权重逐一与原始目录 SHA 匹配：8k/10k/14k/20k 的 Empirical 与 PRISM
  最终策略、LoRA 16k/32k/65k、以及选中 LoRA Reward step-2304；
- 四份正式配置、六个不可变源码 release、1,634 份 Slurm 日志均已归档；
- `slurm-accounting.psv` 中 11 个正式 PPO 作业均为 `COMPLETED|0:0`；最终队列为空。

版本化的集群清单、完成标记、Slurm 快照与清理回执位于
[`results/archive/cluster-2026-12-05`](../results/archive/cluster-2026-12-05)。

后续全历史审计把查询起点前移到 2026-11-13，补回旧快照遗漏的 5 个平台/网络 probe。
修正后共有 928 rows / 576 base jobs，完整 `WorkDir`、`SubmitLine` 和 1,838 条 step 记录
保存在集群 `archive/all-history-2026-12-05` 及本机私有副本；可公开的平面快照、分类和 SHA
位于 [`results/archive/cluster-2026-12-05/all-history`](../results/archive/cluster-2026-12-05/all-history)。
该补档不改变任何实验指标。

主归档中原始 10k 集群目录只有 `judge/packet.json`，不足以单独重建由多次本机恢复组成的
3,000 条有效 Judge 判断。为消除这一单机依赖，完整的 `local/v5-execution/judge-10k`
另存为只读 companion archive：

```text
/online1/yangyanxin/yangyanxin/prism/archive/prism-10k-judge-local-2026-12-05
```

其源目录为 5,534 个文件、159,810,887 bytes；压缩包为 49,181,919 bytes、5,550 个 tar
entries，SHA-256 为
`d37c0ec6d6c07e35e545eb02c639951da3571711fa12c5c962504e2e1e01da33`。上传后已执行
`sha256sum -c`、条目计数和路径逃逸检查。companion 的版本化说明、清单和完成标记位于
[`results/archive/cluster-2026-12-05/10k-judge-companion`](../results/archive/cluster-2026-12-05/10k-judge-companion)；
原始 Judge 内容含外部评价记录，因此只保存在私有集群归档和本机，不提交 Git。
该 companion 在主清理回执生成后补入，所以回执中的 `after_root_bytes` 不含这 49,181,919
bytes；主归档及其原始清单本身未被改写。

## 清理结果

### 本机

保留：

- `local/v2-execution` 中仍被正式 registry 引用的 SFT IFEval 基准及 V2 付费审计；
- `local/v3-execution`、`local/v5-execution`、`local/v6-execution` 的评价、Judge、收据和报告；
- `local/project-closeout-2026-12-05` 中的集群回执副本。

删除了 V4 7B 下载缓存、HF cache/tar、旧 SIF、PPO pilot、虚拟环境、pytest/tmp、空 runs
和 Python bytecode，共 50 个明确目标与 29 个 `__pycache__`，释放 **25.248 GiB**。

### 盐城集群

删除了已归档的 V3/V5/V6 原始 run、被正式口径排除的 V4 与旧 V1/V2 scratch、HF cache、
容器、作业目录、重复 source release/repository clone 和旧日志。清理过程的 SSH 传输在删除后、
写回执前中断，因此无法诚实恢复精确的删除前总字节数；基于删除前逐目录审计，可确认释放下界为
**84,897,456,128 bytes（79.067 GiB）**。该边界和中断事实已写入回执，未用估算值冒充精确值。

清理后 `/online1/yangyanxin/yangyanxin/prism` 只剩：

- `archive/`
- `configs/`
- `secrets/`
- `env.sh`

清理回执 SHA-256 为
`f2ad8520c47a8eb48e23a031b4241a16b30ec13532f31059e3e6d4bdc55b0f3c`；清理后再次全量校验
归档并确认 Slurm 队列为空。

## 只读复核

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONUTF8 = "1"
python -m prism.v6 validate --config configs/experiment.v6.yaml
python -m json.tool results/v6/formal-evaluation-summary.json > $null
python -m pytest -q
```

这些命令只允许本地只读复核；不得添加 `--execute`、提交 Slurm、下载模型或调用付费 API。

封存时的最终复核结果：

- V6 结构校验通过，配置 SHA-256 仍为
  `c8dd44eac8105042df26157c87bba1cb036fe8fc204ec2529e1f93835147b90f`；
- 59 条 registry 引用、39 个唯一证据文件全部重新计算 SHA-256 并通过；
- 全库测试在清除 Codex 进程注入的 `GIT_CONFIG_*` 临时环境变量后为
  **443 passed, 19 skipped**；
- 首轮未清除该环境变量时为 430 passed、18 skipped、14 setup errors，错误均来自临时测试仓库
  的 `git init` 报告空 `GIT_CONFIG_VALUE_0`，没有项目断言失败，也没有因此修改代码或用户 Git 配置。
