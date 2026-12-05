PRISM final cluster archive, created 2026-12-05 Asia/Shanghai.

Retained experiment families:
- V5 8k failure boundary (Empirical and PRISM, 16,384 PPO episodes)
- V5 10k formal experiment (Empirical and PRISM, 16,384 PPO episodes)
- V5 14k formal experiment (Empirical and PRISM, 16,384 PPO episodes)
- V6 20k formal experiment (Empirical and PRISM, 16,384 PPO episodes)
- Full-pool LoRA Reward control (16,384 / 32,768 / 65,536 PPO checkpoints)

Each linear run retains the final checkpoint, exported actor/critic artifacts,
Reward/normalization, design/sampling summaries, evaluation/Judge outputs,
receipts, audits and reports. Regenerable features, geometry, base-model cache,
intermediate PPO checkpoints and Slurm scratch are intentionally excluded.
