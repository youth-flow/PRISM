# PRISM — 研究项目终态封存

Prospective-Regret-Aware Preference Sampling for Reward Modeling in RLHF.

本课题已于 2026-12-05 结束计算并封存。正式主结论来自 V5 10k、V5 14k、V6 20k
三组同预算 PRISM/Empirical 线性 Reward PPO，以及全池 LoRA Reward PPO 控制；V5 8k
作为失败边界保留。后续不得把单个预算的优势扩写成“PRISM 在所有预算都更好”。

## 正式线性实验

所有策略均由同一 OLMo-2-0425-1B-SFT 出发，PPO 为 16,384 episodes。Win rate 使用固定
HH500、AB/BA、`gpt-6-luna` medium；IFEval 为官方 prompt-strict。

| Reward 预算 | PRISM vs Empirical | PRISM / Empirical vs SFT | KL（P / E） | tokens（P / E） | IFEval（P / E） |
|---:|---:|---:|---:|---:|---:|
| 10k | 52.85% [48.95, 56.90] | 69.85% / 64.55% | 9.795 / 12.726 | 98.63 / 170.88 | 38.08% / 39.00% |
| 14k | 59.20% [55.35, 63.15] | 71.35% / 66.90% | 10.553 / 12.773 | 167.81 / 185.39 | 40.48% / 41.96% |
| 20k | 55.65% [51.70, 59.40] | 71.65% / 67.00% | 10.329 / 13.782 | 154.13 / 214.80 | 40.85% / 39.37% |

8k 失败边界中，PRISM vs Empirical 为 **40.75%** [36.65, 45.05]。结果支持“在 14k
和 20k 的既定协议下更优、10k 方向为正但区间跨 50%”，不支持预算单调性；线性策略的
IFEval 也普遍低于 SFT 45.47%。不确定性是单训练 seed 下的 prompt bootstrap，而非跨 seed
不确定性。V6 同时改变了约束求解与 PRISM 抽样实现，跨 V5/V6 的预算趋势只能描述，不能作
纯预算因果解释。

## 全池 LoRA Reward 控制

| PPO episodes | vs SFT win rate | KL | tokens | IFEval prompt-strict |
|---:|---:|---:|---:|---:|
| 16k | 65.15% | 5.912 | 172.78 | 42.51% |
| 32k | 64.65% | 6.444 | 152.46 | 42.88% |
| 65k | 65.90% | 6.484 | 160.83 | 41.22% |

LoRA 控制没有与 PRISM 的直接配对 Judge，跨行点估计只作描述。

## 权威入口

- [项目终态说明](docs/project-closeout-2026-12-05.md)
- [跨实验机器可读汇总](results/v6/formal-evaluation-summary.json)
- [V5 完整 registry](results/v5/evaluation-registry.json)与
  [V6 完整 registry](results/v6/evaluation-registry.json)
- [V5 协议与结果](docs/v5-protocol-and-results.md)、
  [V6 20k 结果](docs/v6-20k-results-2026-11-22.md)
- [数学定义](docs/protocol.md)、[数值协议](docs/numerical-protocol.md)
- [已停止采用的 DFPA 理论对齐材料](docs/archive/dfpa-alignment/README.md)

## 只读复核

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONUTF8 = "1"
python -m prism.v6 validate --config configs/experiment.v6.yaml
python -m json.tool results/v6/formal-evaluation-summary.json > $null
python -m pytest -q
```

上述命令不得下载模型、提交 Slurm、启动训练或调用付费 API。历史执行流水已封存在
[`docs/archive/AGENTS-history-2026-12-05.md`](docs/archive/AGENTS-history-2026-12-05.md)；
当前维护约束见 [`AGENTS.md`](AGENTS.md)。
