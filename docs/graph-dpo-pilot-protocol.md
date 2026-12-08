# Graph-DPO 三组小规模实验冻结协议

状态：**plan-only；API key 轮换并通过环境变量注入前不得执行。** 本实验属于新的
`graph-dpo` namespace，不改写或混入 V1--V6 的正式 registry、证据和结论。

## 1. 唯一研究变量

实验比较三种 phase-2 preference acquisition 分布：

1. **Pilot-Graph（ours）**：在公共 pilot 点只做候选回答前向，解 prompt 内凸图，再做
   跨 prompt 平方根分配。
2. **Han--Goyal--Ma v2 global \(D^\star\) adaptation（Ma-v2）**：按论文附录 F 的
   feature-space trace proxy，在同一固定 rollout 边池上作全局预算适配。
3. **Uniform-global**：在全部候选边上全局等权抽样。

三组共用起点模型、固定候选池、公共 pilot、API Judge、标签 ledger、phase-2 预算、
DPO reference、LoRA 结构、优化器语义和评价协议。只允许 phase-2 的边分布不同。

Ma-v2 的依据是 Han, Goyal and Ma,
[Which Pairs to Compare for LLM Post-Training?](https://arxiv.org/abs/2606.19607) 的
[2026-11-29 v2](https://arxiv.org/html/2606.19607v2)。作者未公开官方代码，故本项目只能称
**faithful reimplementation from Appendix F**，不能称 exact reproduction。

## 2. 冻结规模

| 项目 | 冻结值 |
|---|---:|
| 起点/固定 reference | `allenai/OLMo-2-0425-1B-SFT`，revision `0d85a3d037876ce6ac27d4311d994400fc66ac27f` |
| Prompt 来源 | `Anthropic/hh-rlhf` train，revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` |
| Prompt 池 | 四个正式 subset 各 256，\(M=1024\) |
| 每 prompt 候选 | \(k=6\) |
| 固定回答数 | \(Mk=6144\) |
| 每 prompt 边数 | \(\binom 62=15\) |
| 全池边数 | \(1024\times15=15{,}360\) |
| 公共 pilot | \(n_1=1024\)，每 prompt 1 条 uniform 边 |
| 每组 phase-2 | \(n_2=8192\) 条无放回边 |
| 每组统计预算 | \(N=n_1+n_2=9216\)，\(n_1/N=1/9\) |

Prompt 使用固定 seed 11；排除旧 Reward-dev、PPO-dev、final-eval 上下文、规范化重复、
chosen/rejected 冲突和超长 prompt。评价 prompt 从 HH test 单独冻结，训练/评价上下文严格不相交。

候选回答仅由 \(\pi_0\) 生成一次：temperature 1、top-p 1、top-k 0、最多 512 个新 token。
必须保存 token、文本、sequence log-prob、生成 seed、模型 revision 和 SHA-256 manifest。
得到 pilot 后不得刷新、追加或替换候选池。

## 3. 公共 pilot 与 \(n_1\) 的语义

每个 prompt 均匀选 1 条边，经同一 API 协议得到 1024 个二元偏好，使用标准 binary DPO
把 \(\pi_0\) 训练为唯一公共 pilot。三组随后从同一个 pilot adapter checkpoint 分叉。

求三组 phase-2 分布时把 \(n_1\) 当作没有发生：

- 不向 graph/Fisher 加 pilot offset；
- 不扣除 pilot 已覆盖方向；
- pilot 边放回完整 15,360 边池；
- phase-2 三组各自无放回抽 8192 条；
- 三组使用相同 edge ordering、相同 seed 11 和相同 Gumbel key，实现 coupled sampling。

实际 manifest 必须由 `sample_three_arms` 一次生成；它强制 prompt-major canonical edge 顺序，
把 ours 的 \((M,15)\) 权重按 C-order 展平，并在 joint receipt 中绑定 edge-order、逐边
Gumbel key、三组权重和三份 selection 的 SHA-256。禁止三个方法分别调用随机采样器。

若同一 edge 在 pilot 和 phase-2 都出现，它们是两个不同 phase observation，分别请求标签；
若同一 edge 出现在多个 phase-2 arm，则只标一次，三组引用同一 phase-2 标签。

## 4. Ours：forward-only 局部图 + 平方根层

对 fixed pool 中第 \(j\) 个 prompt、候选 \(a\)，从 pilot 和 \(\pi_0\) 只做 sequence-logp
前向，计算 DPO 隐式效用

\[
u_{j,a}=\beta_{\rm DPO}
\left[\log\pi_{\rm pilot}(y_{j,a}\mid x_j)-
\log\pi_0(y_{j,a}\mid x_j)\right],\qquad \beta_{\rm DPO}=0.1.
\]

实现必须通过 `implicit_dpo_utilities` 从两组 sequence log-prob 构造该量，禁止调用方自行
省略、重复或错置 \(\beta_{\rm DPO}\)。

由 \(u\) 构造有限池 policy 权重 \(W_j\) 以及每条边的 preference 曲率
\(\sigma'(u_{j,a}-u_{j,b})\)。将全局设计分解为

\[
q_{j,e}=\alpha_j\bar q_{j,e},\qquad
\bar q_j\in\Delta^{14},\quad\sum_j\alpha_j=1.
\]

1024 个局部问题可并行求解：

\[
c_j^\star=\min_{\bar q_j}
\operatorname{tr}\!\left[L_{W_j}L_{Q_j}(\bar q_j)^\dagger\right],
\]

且正权重边支撑必须连通 6 个候选节点。外层不是等预算，而是解析平方根分配：

\[
\alpha_j^\star=
\frac{\sqrt{c_j^\star}}{\sum_\ell\sqrt{c_\ell^\star}},
\qquad
q_{j,e}^\star=\alpha_j^\star\bar q_{j,e}^\star.
\]

最后按 \(q^\star\) 用共享 Gumbel keys 无放回取 8192 条边。整个设计阶段不求参数梯度，
只需要 pilot/\(\pi_0\) 在固定回答上的前向 log-prob。

## 5. Ma-v2 global adaptation

原文 IMDb response-selection 每 prompt 生成 8 个回答并固定只抽 1 条边，预算被锁为 \(N=M\)；
原文 HH 则从 160,800 条已有 chosen/rejected pair 中作全局无放回筛选。两者都不能原样匹配
当前 \(1024\times6\) rollout 池和 \(n_2=8192\)。因此主对照明确是全局预算适配版：

1. 用 \(\pi_0\) 对完整 prompt+candidate 取最后 token hidden \(\phi_{j,a}\)。
2. 全池 coordinate mean/std 标准化，删除常量维，做 non-whitening PCA-128。
3. 用 prompt 内居中的 \(\pi_0\) sequence log-prob 拟合 ridge log-linear proxy；本复现冻结
   surrogate ridge \(\alpha=10^{-3}\)。
4. 得到候选 softmax 与平均 prompt 内协方差 \(\widehat I(\theta_0)\)。
5. 对 15,360 条边构造 \(g_{j,ab}=0.1(\phi_{j,a}-\phi_{j,b})\)。
6. 用 uniform 初值、deterministic Frank--Wolfe、open-loop step 加单调 backtracking 求

   \[
   \min_{q\in\Delta_{15360}}
   \operatorname{tr}\!\left[
   \widehat I(\theta_0)
   \left(10^{-3}I+\sum_e q_eg_eg_e^\top\right)^{-1}
   \right].
   \]

7. relative dual gap \(10^{-6}\)、最多 1000 次迭代；按全局 \(q\) 和共享 Gumbel keys
   无放回取 8192 条。

Ma 的 \(q\) 只用 \(\pi_0\) proxy，不使用 pilot 标签或 pilot 参数；但最终 DPO 和另外两组一样
从公共 pilot 分叉。因此它是公平的两阶段适配版，而非论文的一次性原样实验。

## 6. Uniform-global

对全池每条 canonical edge 固定

\[
q_e^{\rm uniform}=1/15360.
\]

不做每 prompt 配额，也不强制每题恰好 8 条；直接用与另两组相同的 edge ordering、seed 11、
Gumbel ranking 无放回取 8192 条。这样 Uniform 与两种全局 \(q\) 的唯一区别就是权重。

## 7. OpenAI API 标签协议

用户已授权训练标签使用 OpenAI Responses API：

| 字段 | 冻结值 |
|---|---|
| 模型 | `gpt-6-luna` |
| reasoning | `medium` |
| service tier | `default` |
| max output | 512 tokens |
| 凭证 | 仅环境变量 `OPENAI_API_KEY`；禁止写入仓库、receipt 或命令日志 |
| 软停止 | 108 USD |
| 硬上限 | 120 USD |
| transport/schema attempts | 每个 request 最多 3 次 |

用户在聊天中暴露过的 key 必须撤销并轮换；当前环境尚无新 key，所以 committed config 仍保持
`plan_only`、`allow_paid_api_calls: false`。新 key 只能在执行主机或集群秘密环境中注入。

### 7.1 标签顺序与聚合

每个 phase-edge observation 先发 AB、BA 两个请求，允许 `A`、`B`、`TIE`。方法名、
采样权重和 arm 身份不得进入 Judge prompt。输出统一映射回 canonical candidate id：

- 两次给出同一 decisive winner：采用该 winner；
- 一次 decisive、一次 tie：采用 decisive winner；
- decisive conflict 或 double tie：发第三次 strict-binary adjudication，禁止 tie；其 AB/BA
  方向由 method-blind edge ID 哈希确定，request ID 同时绑定前两票证据与完整 prompt contract；
- 第三次仍无合法输出或达到预算上限：fail closed，不换模型、不静默降级。

最终每条 observation 都得到标准二元 chosen/rejected；三个 arm 统一训练标准 sigmoid DPO，
不使用 soft-label DPO，也不因 tie 丢边后重采样。

### 7.2 去重、阶段与审计

1. 先冻结并标注 pilot manifest，训练公共 pilot。
2. 冻结 ours、Ma、Uniform 三份 phase-2 manifest。
3. 对三份 phase-2 manifest 求 canonical edge 并集；同一 edge 只生成一份 phase-2 聚合标签。
4. pilot 和 phase-2 的 ledger key 含 phase，因此同边跨 phase 会得到独立 observation。
5. 请求 id、prompt/schema hash、response id、原始输出 hash、解析结果、token usage 和费用均写入
   append-only ledger；API key 永不落盘。

必须同时报告每 arm 的 9216 次训练 exposure，以及实际唯一 API observation/request 数。
API runner 在累计估算费用达到 108 USD 时停止发新请求，在任何情况下不得超过 120 USD。
按 2026-12-08 的 [OpenAI 官方价格](https://developers.openai.com/api/docs/models/gpt-6-luna)，
`gpt-6-luna` Standard 为每百万 input/output token 0.10/0.50 USD。最多 16,384 个
phase-edge observation、每个最多三次判断、输入按 3,584 tokens、输出按 512 tokens 计，
一轮最坏上界约 30.2 USD；即使把三次 transport/schema attempts 全按已计费重复估算也约
90.6 USD，低于 108/120 USD 两道闸门。

## 8. 公共 LoRA-DPO 配方

所有三组使用完全相同的实现：标准 binary sigmoid DPO，固定 reference 始终是 \(\pi_0\)，
\(\beta=0.1\)，seed 11，bf16，max prompt 2048、max response 512、max length 2560，
max grad norm 1.0。

LoRA：rank 16、alpha 32、dropout 0.05、`all-linear`。有效 batch 为
\(4\text{ GPU}\times2\text{ samples/GPU}\times8\text{ accumulation}=64\)。

- Pilot：AdamW，lr \(5\times10^{-6}\)，3 epochs，cosine，warmup ratio 0.10；
  共 \(1024/64\times3=48\) optimizer steps。
- Phase-2：三组都从同一 pilot adapter 权重开始，重置 optimizer，AdamW，
  lr \(3\times10^{-6}\)，2 epochs，cosine，warmup ratio 0.05；
  每组 \(8192/64\times2=256\) optimizer steps。

三组不得一组拼接 \(n_1\)、另一组只训 \(n_2\)；phase-2 均只显式加载各自 8192 条数据。
运行时还必须校验固定 \(\pi_0\) 的 model ID/revision 和全冻结参数、共享 pilot checkpoint tree
SHA、数据/selection/label-ledger SHA 以及实际 TRL/PEFT 参数。Pilot 和三组最终 LoRA adapter
都用显式 no-overwrite finalizer 保存，并生成逐文件哈希 receipt；不得把 `save_strategy: no`
误当成无需保存最终 checkpoint。

## 9. 评价与结果隔离

三组使用相同 test prompts、generation seeds、解码和长度限制。至少报告：HH test pair accuracy/
BT NLL、相对 \(\pi_0\) 的 sequence Monte-Carlo KL、response tokens、EOS rate、官方 IFEval，
以及 acquisition objective、每 prompt 质量、coverage 谱隙、三组 edge overlap 和 API AB/BA
一致率。任何额外 API 最终 win-rate 评价需要独立预算，不得占用训练标签的 120 USD。

所有配置、ledger、checkpoint 和报告进入新的 `graph-dpo` namespace；不得写入
`results/v5/evaluation-registry.json`、`results/v6/evaluation-registry.json` 或
`results/v6/formal-evaluation-summary.json`。
