# PRISM 封存约定

本课题已于 2026-12-05 结束并封存。后续代理或维护者必须遵守：

- 不得自动启动训练、Reward 拟合、PPO、付费 API、追加预算、追加 seed 或重跑 Judge。
- 权威结果入口是 `results/v6/formal-evaluation-summary.json`；详细来源是
  `results/v5/evaluation-registry.json` 与 `results/v6/evaluation-registry.json`。
- 正式四个实验族是 V5 10k、V5 14k、V6 20k，以及全池 LoRA Reward PPO 控制；
  V5 8k 必须作为失败边界保留并报告。
- 不得删除或改写 registry 引用的证据、SHA-256、正式配置、最终报告、集群归档清单、
  选中 Reward、最终 Policy checkpoint 或 Judge 原始审计记录。
- 10k 完整 Judge 恢复记录除本机目录外，另有私有集群 companion archive
  `archive/prism-10k-judge-local-2026-12-05`；该归档同样不得删除或改写。
- 历史执行流水已移至 `docs/archive/AGENTS-history-2026-12-05.md`，只作审计背景，
  不覆盖本封存约定。
- 允许只读复核、文档勘误和安全修复；任何恢复实验的动作都需要用户新的明确授权。

提交前至少运行与修改范围相称的测试，并确保 `git status` 不含缓存、模型、密钥、
pytest 临时目录或本地运行产物。
