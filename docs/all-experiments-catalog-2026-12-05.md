# PRISM 全实验与运行目录（2026-12-05）

## 口径

本目录把“所有跑过的”定义为：平台探针、工程 smoke、正式训练、Reward/Design/PPO、评价、
校准、诊断、失败后重跑和已进入 Slurm 但被取消的任务。它不把每个 Slurm row 都冒充一项
科学实验，也不把同一条连续训练轨迹的 checkpoint 冒充独立预算实验。

盐城 SlurmDBD 现存记录从 2026-11-13 10:48:33 到 2026-11-22 10:51:29，共
**928 rows / 576 base jobs**：842 completed、58 failed、28 cancelled。逐行索引见
[`results/history/slurm-job-index.csv`](../results/history/slurm-job-index.csv)，机器汇总见
[`results/history/all-run-summary.json`](../results/history/all-run-summary.json)。2026-11-23 以后为 0，
封存时本人队列为空。

## 运行流水总表

| 运行族 | rows / base jobs | 完成 / 失败 / 取消 | GPU 卡时 | CPU 核时 | 科学语义 |
|---|---:|---:|---:|---:|---|
| 平台验证 | 5 / 5 | 3 / 0 / 2 | 0.0014 | 0.0028 | GPU、提交钩子和网络探针 |
| V1 正式、诊断与 pilots | 189 / 161 | 156 / 28 / 5 | 33.9236 | 259.4983 | 首轮 1B 研究及数值、Judge、PPO 工程诊断 |
| V2 两预算 | 163 / 163 | 147 / 8 / 8 | 81.4783 | 572.4347 | 2048/4096 两预算、双 seed、失败重跑与评价 |
| V3 Design / Reward | 120 / 50 | 118 / 2 / 0 | 20.2672 | 90.7256 | HH 几何、14k Reward、全池 Reward 曲线 |
| V4 7B Reward 曲线 | 50 / 20 | 47 / 2 / 1 | 17.0139 | 72.1556 | OLMo-3 7B 冻结线性 Reward 诊断 |
| 全池 LoRA Reward PPO | 147 / 63 | 130 / 5 / 12 | 117.9936 | 912.7000 | PPO 工程关卡、16k/32k/65k 续跑与评价 |
| 14k 线性 PPO | 48 / 20 | 48 / 0 / 0 | 52.8842 | 409.5817 | V3 历史命名，最终归入 V5 14k |
| V5 8k | 65 / 30 | 63 / 2 / 0 | 51.0206 | 395.9433 | 必须报告的失败边界 |
| V5 10k | 70 / 28 | 61 / 9 / 0 | 50.8158 | 394.0889 | 正式线性实验；Judge 含恢复尝试 |
| V6 20k | 71 / 36 | 69 / 2 / 0 | 52.8983 | 416.8317 | capped-simplex / dependent-rounding 正式实验 |
| **合计** | **928 / 576** | **842 / 58 / 28** | **478.2969** | **3523.9625** | 含失败和取消，不能只作为成功实验成本 |

资源按 accounting 中的已分配 TRES × elapsed 计算；取消项既包括已分配后取消，也包括从未
获得分配的 0 秒任务。

## 从最开始到最终版本

### V1：首轮 1B 研究

主实验是 Empirical / PRISM × seed 11 / 23，四个策略各训练 4,096 PPO episodes。

| 方法 / seed | vs SFT win rate | IFEval prompt-strict | sequence KL |
|---|---:|---:|---:|
| Empirical / 11 | 51.70% | 46.3956% | 0.002366 |
| Empirical / 23 | 53.20% | 44.9168% | 0.019454 |
| PRISM / 11 | 50.15% | 46.9501% | 0.009678 |
| PRISM / 23 | 50.70% | 47.8743% | -0.002606 |

PRISM vs Empirical 为 48.70% / 47.65%，置信区间均跨 50%。主证据在
[`docs/final-experiment-report.md`](final-experiment-report.md) 和
[`docs/experiment-progress.md`](experiment-progress.md)。同一阶段还真实执行了：

- 两次未收敛 Design 后的 joint L-BFGS 重跑与独立 audit；
- Judge v1/v2/v3 失败、v4 schema 成功，旧 batch 排除；
- stored-answer Reward 泛化、BF16→FP32、动态 PPO 与数值协议审计；
- A–E PPO 参数 pilot（10×512 episodes 加 4 次 confirmation）；
- PRISM 采样集中度诊断。

这些是失败重跑、诊断或 pilot，不是额外正式 headline 实验。PPO 参数 pilot 的公共报告仍在
[`docs/ppo-parameter-pilot.md`](ppo-parameter-pilot.md)，但它的 `local/ppo-pilot*` 私有 raw 已在
此前清理中删除。

### V2：2048 / 4096 两预算

V2 实际完成 Empirical / PRISM × 2048 / 4096 × seed 11 / 23，共八个策略；8192 被明确取消，
没有产生第三预算结果。

| 预算 | 方法 | vs SFT 两 seed 均值 | IFEval | KL |
|---:|---|---:|---:|---:|
| 2048 | Empirical | 50.00% | 46.30% | 0.052744 |
| 2048 | PRISM | 49.20% | 45.93% | 0.046990 |
| 4096 | Empirical | 51.05% | 45.93% | 0.065964 |
| 4096 | PRISM | 51.30% | 46.58% | 0.061295 |

四个直接 PRISM-vs-Empirical 比较均约 49–50%，没有显著优势。初版 PPO loader 边界错误的
轨迹和七个后序取消项保留为 failed-retried，修复后八个单元全部重跑。另完成 Empirical Reward
posthoc 和覆盖度诊断。详见
[`docs/v2-results-2026-11-17.md`](v2-results-2026-11-17.md) 与
[`docs/v2-empirical-reward-ppo-diagnosis-2026-11-17.md`](v2-empirical-reward-ppo-diagnosis-2026-11-17.md)。

### V3：HH 几何、14k Reward 与全池 Reward

- 几何 / Design：λ=.001/.01/.1 的正支持为 14,189 / 14,075 / 13,026，ESS 为
  9,563.81 / 9,462.07 / 8,671.45；选择 λ=.001、N=14k。
- 14k 冻结线性 Reward：Empirical / PRISM 的开发准确率为 57.0801% / 57.9590%，公共开发
  NLL 规则都选 L2=.1；后续 PPO 即下文 V5 14k 的同一批结果。
- 全池冻结线性 Reward：L2=.001/.01/.1 的开发准确率为 60.2539% / 60.6934% /
  59.7168%，选 .01；这只是 Reward 诊断，没有对应 PPO。
- 全池 LoRA Reward 是一条连续 one-epoch 曲线：10k / 50k / 100k / full 的开发准确率为
  57.7148% / 66.8945% / 69.3359% / 69.2871%；选中的 147,360-pair checkpoint 为
  69.6289%，NLL .566590。四个里程碑不是四个独立预算实验。

此前 LoRA 工程 pause 所取消的 1987542/43/48/49 都是 0 分配，不算完成训练；fresh-head
恢复后才形成正式曲线。入口见 [`docs/v3-plan.md`](v3-plan.md) 和
[`docs/v3-runbook.md`](v3-runbook.md)。

### V4：OLMo-3 7B 冻结 Reward 曲线

V4 使用不同模型 OLMo-3-7B-Instruct-SFT，只完成冻结线性 Reward 诊断，没有 Design、PPO 或
Judge。10k / 50k / 100k / 159,682 是同一条 one-pass 轨迹的 checkpoint：

| 已见偏好对 | train acc | dev acc | test acc | test NLL |
|---:|---:|---:|---:|---:|
| 10,000 | 61.1800% | 59.2285% | 59.2503% | .66151569 |
| 50,000 | 63.0960% | 60.1074% | 60.8542% | .64830877 |
| 100,000 | 63.3230% | 60.7910% | 61.8053% | .64455795 |
| 159,682 | 63.0941% | 60.7422% | 62.0850% | .64407864 |

确切源码保留在远程 `v4` 分支提交 `d2ff0c4`；结果级本机证据在
`local/v4-execution/linear-reward-final`。它不进入当前 1B 正式比较。

### 全池 LoRA Reward PPO 控制

8-GPU 首次 smoke 1991464 OOM，随后只改物理 microbatch/accumulation 保持全局数学配置，
2048 和 8192 工程关卡通过。2048 / 8192 只有内部 probe；16k / 32k / 65k 才有外部评价。

| PPO episodes | vs SFT win rate | KL | tokens | IFEval prompt-strict |
|---:|---:|---:|---:|---:|
| 16,384 | 65.15% | 5.9122 | 172.776 | 42.5139% |
| 32,768 | 64.65% | 6.4437 | 152.464 | 42.8835% |
| 65,536 | 65.90% | 6.4843 | 160.830 | 41.2200% |

这是一次 continuation 的三个 checkpoint，不是三次从头训练；65k 是正式全池 LoRA control。
证据见 [`docs/v3-lora-ppo.md`](v3-lora-ppo.md) 和 V5 registry。

### 最终线性实验与失败边界

| Reward 预算 | 定位 | PRISM vs Empirical | PRISM / Empirical vs SFT | KL（P / E） | IFEval（P / E） |
|---:|---|---:|---:|---:|---:|
| 8k | 失败边界 | 40.75% [36.65,45.05] | 56.20% / 67.00% | 14.4634 / 12.8252 | 31.7930% / 40.1109% |
| 10k | 正式 | 52.85% [48.95,56.90] | 69.85% / 64.55% | 9.7950 / 12.7264 | 38.0776% / 39.0018% |
| 14k | 正式 | 59.20% [55.35,63.15] | 71.35% / 66.90% | 10.5526 / 12.7732 | 40.4806% / 41.9593% |
| 20k | 正式 V6 | 55.65% [51.70,59.40] | 71.65% / 67.00% | 10.3287 / 13.7820 | 40.8503% / 39.3715% |

V3 14k linear PPO 与 V5 14k 是同一批运行的历史别名，只计一次。8k 完成但必须作为反例保留；
10k 的 CI 跨 50%；14k 和 20k 的直接比较显著。完整正式指标仍以
[`results/v6/formal-evaluation-summary.json`](../results/v6/formal-evaluation-summary.json)、
V5/V6 registry 和 [`docs/project-closeout-2026-12-05.md`](project-closeout-2026-12-05.md) 为准。

## 三处保存状态

### Git 远程

- `main` / `v6` 保存最终代码、registry、正式总结和本目录；历史 `v2`、`v3`、`Lora`、`v4`、
  `v5` 分支继续保留精确阶段源码。
- V4 是唯一没有并入 V6 ancestry 的旁支，因此必须保留其提交 `d2ff0c4` 和专用历史 tag；
  全 refs Git bundle 另存本机和盐城。
- Git 只保存可公开的结果、索引和 SHA；原始付费 API request/response、SQLite 和私有 Judge
  流水不公开 push。

### 本机

本机 `local/` 对 V1、V2、V3、V4、LoRA、V5 和 V6 都保有结论级证据。V2 最完整，包含原始
ledger、wire 和 response sidecars；14k 原始评价位于
`local/v3-execution/lora-ppo/{linear-final,linear-judge}`，不是重复放在 `v5-execution`。
现存证据已按 **106,662 files / 3,707,685,603 bytes** 生成逐文件 SHA manifest；manifest SHA 为
`6ca9d7d8cf0f4190803540bb1219dde3904646e1e25ed243f996635ff47a5a7b`。主 zstd 包为
1,455,753,547 bytes，SHA
`6214f9227f64ffc047a5886aa886c62156d1406087d82727af5990c1df008256`。
Windows bsdtar 通过 UTF-8 文件列表时不能正确访问 13 份同内容的中文路径 `实验流程.pdf`；
因此主包明确覆盖 106,649 条，另用 ASCII 内容寻址补充包保存唯一 blob 和 13 路映射。补充包
116,543 bytes，SHA `dccd6f3bd77ce1d6ddf7dc81ad944b8d41ff857d5e35ba6a6f6566d46c30c608`；
两包并集与 manifest 的 106,662 条完全相等。两份压缩流均通过本机 zstd 完整性测试。

### 盐城集群

- 正式主归档：`/online1/yangyanxin/yangyanxin/prism/archive/prism-final-2026-12-05`；
- 10k Judge companion：`.../archive/prism-10k-judge-local-2026-12-05`；
- 全历史 Slurm 元数据：`.../archive/all-history-2026-12-05`，含完整 `WorkDir`、`SubmitLine`、
  928 jobs 和 1,838 step records；
- 本机全历史证据包与 Git bundle 放在
  `.../archive/prism-local-all-history-2026-12-05`。主包、补充包、manifest、inventory 和 summary
  上传后的远端 SHA 均与本机一致；集群登录节点没有 zstd 解压器，因此条目覆盖在本机验证，
  远端以整包 SHA 验证传输字节一致。

## 已删除且无法伪装为恢复的内容

此前清理已删除 V1/V2/V4 的集群执行树、V3 非正式 scratch、中间缓存/容器，以及本机 V4
约 13.6 GiB 模型与 runtime 缓存。Lustre 上没有用户可见 snapshot、trash、HSM 归档或其他
PRISM 副本；普通用户无法恢复这些 bitwise 原件。仍存在的结论、权重、审计、代码、Slurm
命令和本机 raw 已全部归档，但不能声称“三处都保有当时所有 scratch”。若必须追索被删的集群
原件，唯一剩余渠道是询问集群管理员是否有用户不可见的离线备份。

除 PPO parameter pilot 私有 raw 和可再生成的大缓存外，未发现正式结果被误删。此轮只做
只读审计、哈希、整理和归档，没有启动训练、PPO、Slurm 计算或付费 API。

