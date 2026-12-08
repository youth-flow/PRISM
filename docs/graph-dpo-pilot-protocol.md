# Graph-DPO 小规模验证冻结协议

状态：**实现前协议；不得并入 V1--V6 正式结果。**  本文只定义新的 `graph`
分支验证实验，不改变 2026-12-05 已封存课题的 registry、报告或证据。

## 1. 研究问题和唯一允许变化

本实验比较两种 preference acquisition 分布。两个 arm 共用同一个起点模型、固定候选池、
公共 pilot、标签器、有效偏好预算和 DPO 训练配方；最终只允许第二阶段选中的比较边不同：

1. **Graph-oracle proxy（ours）**：在 pilot 点只做候选回答前向，求解局部凸图并进行
   跨 prompt 的平方根预算分配。
2. **Ma-v2 global \(D^\star\) adaptation**：忠实实现 Han--Goyal--Ma v2 附录 F 的
   feature-space trace proxy，并将其全局预算机制移植到相同的 \(M\times k\) rollout 池。

论文来源是 Han, Goyal and Ma, [Which Pairs to Compare for LLM
Post-Training?](https://arxiv.org/abs/2606.19607)，以 2026-11-29 的
[arXiv v2 HTML](https://arxiv.org/html/2606.19607v2) 为实现依据。当前论文页和作者页未提供
官方代码仓库，因此本项目只能称为 **faithful reimplementation from Appendix F**，不能写成
官方代码复现或 exact reproduction。

## 2. 冻结规模

| 项目 | 冻结值 |
|---|---:|
| 起点/固定 reference | `allenai/OLMo-2-0425-1B-SFT`，revision `0d85a3d037876ce6ac27d4311d994400fc66ac27f` |
| Prompt 来源 | `Anthropic/hh-rlhf` train，revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` |
| Prompt 数 | \(M=512\) |
| 每 prompt 候选数 | \(k=8\) |
| 固定回答数 | \(Mk=4096\) |
| 固定候选边数 | \(M\binom{k}{2}=14{,}336\) |
| 总有效偏好预算/arm | \(N=8192\) |
| 公共 pilot | \(n_1=1024=N/8\) |
| 第二阶段 acquisition | \(n_2=N-n_1=7168\) |

Prompt 池从四个正式 HH subset 各取 128 个：`helpful-base`、`helpful-online`、
`helpful-rejection-sampled`、`harmless-base`。使用固定 seed 11；排除旧 Reward-dev、
PPO-dev、final-eval 上下文、规范化重复、chosen/rejected 冲突和超长 prompt。评价 prompt
从 HH test 单独冻结，训练和评价按规范化上下文严格不相交。

所有候选回答只由 \(\pi_0\) 生成一次。生成语义冻结为 temperature 1、top-p 1、top-k 0、
最多 512 个新 token，并保存 prompt/candidate token、文本、sequence log-prob、生成 seed、
模型 revision 和 SHA-256 manifest。得到 pilot 后也**不得刷新、追加或替换候选池**。

## 3. \(n_1\) 的准确语义

\(n_1\) 只用于得到一个两方法共享的 pilot checkpoint：每个 prompt 均匀无放回抽两条边，
共 1024 条，用统一标签器标注并训练 pilot。随后两方法从这个完全相同的 checkpoint 分叉。

求第二阶段分布 \(q\) 时，把 \(n_1\) 当作没有发生：

- 不向信息矩阵或图 Laplacian 加 pilot Fisher offset；
- 不从第二阶段目标中扣除 pilot 已覆盖的方向；
- 不修改 coverage 约束；
- pilot 边全部放回固定候选边池，第二阶段仍可再次抽到；
- 只从各自求得的 \(q\) 无放回抽取 \(n_2=7168\) 条边。

因此 \(N=n_1+n_2\) 只用于偏好调用和最终训练暴露量记账，**不进入连续设计问题本身**。

## 4. Ours：局部图和平方根外层

对第 \(j\) 个 prompt，将全局分布写为

\[
q_{j,e}=\alpha_j\bar q_{j,e},\qquad
\sum_j\alpha_j=1,\quad \bar q_j\in\Delta(E_j).
\]

在 pilot 前向得到的有限候选效用上构造 policy 图 \(L_{W_j}\) 和 preference 图
\(L_{Q_j}(\bar q_j)\)，分别求解

\[
c_j^\star=\min_{\bar q_j}\;
\psi_j(\bar q_j),\qquad
\psi_j(\bar q_j)=
\operatorname{tr}\!\left[L_{W_j}L_{Q_j}(\bar q_j)^\dagger\right].
\]

每个局部图必须满足 coverage（8 个候选节点在正权重支撑上连通），并记录谱隙、支持数、
KKT/duality residual 和目标值。512 个局部问题可并行；它们并不是 512 个等预算问题。
外层分配必须使用

\[
\alpha_j^\star=
\frac{\sqrt{c_j^\star}}{\sum_{\ell=1}^{M}\sqrt{c_\ell^\star}},
\qquad
\min_q\Phi(q)=
\left(\sum_{j=1}^{M}\sqrt{c_j^\star}\right)^2.
\]

即：**\(M\) 个并行局部凸图求解 + 一个平方根分配层**。任何直接令
\(\alpha_j=1/M\) 的实现都不是本方法。

## 5. Ma-v2 基线的原文边界和本实验适配

原文的两个 LLM 实验并不相同：

- 附录 F.1 IMDb response-selection 与本池形态最接近：每 prompt 生成 \(k=8\) 个回答，
  但它在每个 prompt 内归一化 28 条边的权重，并固定只抽一条边，所以预算恒为 \(N=M\)。
- 附录 F.2 HH 没有每 prompt 的新 rollout 池。候选是 HH train 已经标注的 160,800 条
  chosen/rejected pair；它在全池求全局 \(D^\star\)，按权重无放回选 80,400 或 96,480 条。
  GPT-4.1 只用于最终评价，不产生训练标签。

若直接使用 F.1 exact，\(N\) 被锁死为 512，而且人为禁止跨 prompt 分配，无法与本实验的
\(N=8192\) 公平比较。因此主基线明确命名为 **Ma-v2 global \(D^\star\) adaptation**：

1. 对 \(\pi_0\) 的完整 prompt+candidate 序列取最后 token hidden state \(\phi_{j,a}\)。
2. 在整个固定池按坐标做 mean/std 标准化，删除常量坐标；做非 whitening 的 PCA-128。
3. 用 prompt 内居中的 \(\pi_0\) sequence log-prob 做 ridge log-linear proxy，得到候选
   softmax 和平均 prompt 内协方差 \(\widehat I(\theta_0)\)。
4. 对全部 14,336 条边构造
   \(g_{j,ab}=\beta_D(\phi_{j,a}-\phi_{j,b})\)，冻结 \(\beta_D=0.1\)。
5. 在一个全局 simplex 上用 Frank--Wolfe 求

   \[
   \min_{q\in\Delta_{14336}}
   \operatorname{tr}\!\left[
   \widehat I(\theta_0)
   \left(10^{-3}I+\sum_e q_e g_eg_e^\top\right)^{-1}
   \right].
   \]

6. 按求得的全局权重，以与 ours 相同的 weighted-without-replacement 算法抽 \(n_2\) 条边。

原文没有披露 surrogate ridge 的 \(\alpha\)、标准化的全部细节、PCA 是否 whitening、
Frank--Wolfe 的初始化/步长/迭代数/停止阈值，以及具体无放回算法。我们的自定值必须全部写进
配置和 receipt；至少冻结：ridge \(\alpha=10^{-3}\)、非 whitening PCA、uniform FW 初值、
确定性 open-loop step 加单调 backtracking、relative dual-gap 停止，以及既有
`weighted_without_replacement_gumbel_v1`。这些是可审计补全，不得伪装成论文已报告细节。

Ma arm 仍从公共 pilot checkpoint 开始最终训练，但其 \(q\) 固定由 \(\pi_0\) proxy 计算；
因此它是为隔离 acquisition 而构造的“两阶段公平适配版”，不是论文的一次性原样实验。

## 6. 标签器：仅允许 synthetic pilot

新 rollout 的任意候选边没有 HH 人类 chosen/rejected 标签。为避免付费 API，本次小实验拟用
历史已冻结的 **full-pool LoRA Reward 最终选中 checkpoint** 作为统一离线 preference oracle。
这个选择在恢复 checkpoint SHA、scoring convention、margin scale 和校准温度并由用户确认前，
状态为 **待确认**；不得自动启动标注或训练。

确认后，两方法必须使用同一只读 checkpoint、同一 canonical pair 方向和同一标签随机流。
若使用 Bradley--Terry 随机标签，随机数必须由 `(pool_sha, edge_id, occurrence)` 哈希决定，
使同一 edge/occurrence 在两个 arm 中得到相同标签；不得按方法分别推进 RNG。若采用 hard
ranking，也必须在协议中明确，并与随机 BT 结果分开。该实验只能称为 synthetic-oracle
验证，不能称为 HH human-preference 结果或 ICML 主实验。

## 7. DPO 公平性闸门

公共 pilot 从 \(\pi_0\) 初始化，固定 reference 始终为同一个 \(\pi_0\)。两个最终 arm 从同一
pilot checkpoint 分叉，只在各自的 \(n_2\) 数据上继续训练。以下字段必须逐项哈希相等：

- model/reference revision、tokenizer、chat template、LoRA target/rank/alpha；
- DPO \(\beta\)、loss、optimizer、learning rate、scheduler、warmup ratio；
- effective batch、gradient accumulation、epochs、optimizer steps 和 token truncation；
- shuffle 算法与 seed、mixed-precision/numerics、gradient clipping、checkpoint 规则；
- 候选池 manifest、公共 \(n_1\) manifest、标签器 checkpoint 和标签随机流；
- 第二阶段有效比较数 \(n_2\) 和无放回协议。

数据内容不同，因此不要求两个 arm 的 batch 内容相同；要求相同的是排序算法/seed、步数和
训练语义。任何一边从 \(\pi_0\) 重训、另一边从 pilot 续训，或一边拼接 \(n_1\)、另一边只训
\(n_2\)，都应由 fairness test 直接拒绝。

## 8. 评价与报告

在未解冻付费 Judge 前，统一只跑本地、无付费评价：

- 独立 HH test chosen/rejected 上的 DPO pair accuracy、BT NLL；
- 固定 test prompts、配对生成 seed 下，相对 \(\pi_0\) 的 sequence Monte-Carlo KL；
- mean/median response tokens、EOS rate；
- 官方 IFEval；
- synthetic Reward 分数、相对 HH chosen 的 synthetic win rate（明确标记 circular
  diagnostic，不作为主结论）；
- acquisition 的目标值、正权重支持、每 prompt 分配、覆盖谱隙和两方法 edge overlap。

所有生成与评价使用相同 prompt、seed、解码和长度上限，并报告逐 prompt 配对 bootstrap
区间。任何 GPT/API win rate 都需要用户另行明确授权和独立美元上限。

## 9. 结果隔离

本实验所有配置、receipt、checkpoint 和报告必须进入新的 `graph-dpo` namespace；不得写入
`results/v5/evaluation-registry.json`、`results/v6/evaluation-registry.json` 或
`results/v6/formal-evaluation-summary.json`，也不得改名冒充 V5/V6 extension。只有完成
synthetic 验证、标签协议升级和独立正式复核后，用户才能决定是否建立新的正式实验族。
