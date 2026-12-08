# Graph-DPO 三组小规模实验冻结协议

状态：**plan-only；API key 轮换并通过环境变量注入前不得执行。** 本实验属于新的
`graph-dpo` namespace，冻结协议为 `hh_fixed_pool_graph_dpo_v2`；不改写或混入 V1--V6
的正式 registry、证据和结论。

## 1. 三个等预算方法

实验比较三个总标签预算完全相同的方法：

1. **Pilot-Graph（ours）**：从起点均匀采 \(n_1\) 做 warmup 得到 pilot，在 pilot 点解
   prompt 内凸图和平方根分配，再采 \(n_2\)，从 pilot 继续训练。
2. **Han--Goyal--Ma v2 global \(D^\star\) adaptation（Ma-v2）**：按论文附录 F 的
   PCA + log-linear proxy，在起点直接选满 \(N\)，从起点训练。
3. **Uniform-global**：在全部候选边上全局等权直接选满 \(N\)，从起点训练。

三组共用起点模型、固定候选池、API Judge、DPO reference、LoRA 结构、每臂总标签数、
每个样本的训练次数、总 optimizer steps 和评价协议。只有 ours 有 pilot；两条基线不得读取、
加载或受益于这个 pilot。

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
| Ours warmup | \(n_1=1024\)，每 prompt 1 条 uniform 边 |
| Ours adaptive | \(n_2=8192\) 条无放回边 |
| Ma / Uniform direct | 各自直接无放回抽 \(N=9216\) 条 |
| 每臂总统计预算 | \(N=n_1+n_2=9216\)，三组完全相同 |

Prompt 使用固定 seed 11；排除旧 Reward-dev、PPO-dev、final-eval 上下文、规范化重复、
chosen/rejected 冲突和超长 prompt。评价 prompt 从 HH test 单独冻结，训练/评价上下文严格不相交。

候选回答仅由 \(\pi_0\) 生成一次：temperature 1、top-p 1、top-k 0、最多 512 个新 token。
生成 seed 明确冻结为
`11 + global_prompt_index * 6 + candidate_index`，协议名为
`global_prompt_index_times_k_plus_candidate_v1`；分片数或调度顺序不得改变任一候选的 seed。
必须保存 token、文本、sequence log-prob、生成 seed、模型 revision 和 SHA-256 manifest。
ours 得到 pilot 后也不得刷新、追加或替换候选池。
为避免重复占用 GPU，\(\pi_0\) rollout 在生成每条候选后立即保存同一次固定模型的
last-token hidden state 与 sequence log-prob；WillMa 只复用这些冻结前向产物，不再另跑
一遍 \(\pi_0\) forward。pilot forward 仍在 warmup checkpoint 产生后单独执行。

## 3. 等预算与 ours 的 warmup 语义

每个 prompt 均匀选 1 条边，经同一 API 协议得到 1024 个二元偏好，使用标准 binary DPO
把 \(\pi_0\) 训练成 ours 独有的 pilot。随后 ours 再采 8192 条并从 pilot 继续训练，因此
ours 的总预算是 \(1024+8192=9216\)。Ma 和 Uniform 不做 warmup，各自在起点直接采 9216
条并从 \(\pi_0\) 训练，所以三组的总预算仍严格相同。

ours 在 pilot 点求 adaptive 分布时，只在设计矩阵和剩余边池的意义上把 \(n_1\) 当作没有发生：

- 不向 graph/Fisher 加 pilot offset；
- 不扣除 pilot 已覆盖方向；
- pilot 边放回完整 15,360 边池；
- ours adaptive 无放回抽 8192 条；Ma 和 Uniform 各自无放回抽 9216 条；
- 三个 main design 使用相同 edge ordering、seed 11 和逐 edge Gumbel key。

实际 manifest 必须由 mixed-size joint sampler 一次生成；它强制 prompt-major canonical edge
顺序，把 ours 的 \((M,15)\) 权重按 C-order 展平，并在 joint receipt 中绑定 edge-order、
逐边 Gumbel key、三组权重、每组 sample size 和三份 selection 的 SHA-256。

若同一 edge 同时出现在 ours warmup 和 ours adaptive，它们是两个独立 observation，分别标注；
同一 edge 出现在多个 main manifest 时只标一次，由相应方法共同引用。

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
当前 \(1024\times6\) rollout 池和直接预算 \(N=9216\)。因此主对照明确是全局预算适配版：

1. 用起点 \(\pi_0\) 对完整 prompt+candidate 取最后非 padding token hidden
   \(\phi_{j,a}\)。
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
   无放回取满 \(N=9216\) 条。

Ma 使用的就是 **PCA + log-linear** 版本；hidden feature 和 sequence log-prob 全都来自
起点 \(\pi_0\)。它不读取 ours 的 1024 条 warmup 标签或 pilot checkpoint，直接用选出的
9216 条偏好从 \(\pi_0\) 训练。

## 6. Uniform-global

对全池每条 canonical edge 固定

\[
q_e^{\rm uniform}=1/15360.
\]

不做每 prompt 配额；直接用相同 edge ordering、seed 11 和逐 edge Gumbel key，全局无放回
取满 \(N=9216\) 条，并从 \(\pi_0\) 训练。Uniform 不读取 ours 的 warmup 或 pilot。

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

1. 冻结并标注 ours warmup manifest，训练 ours 独有的 pilot。
2. 用 pilot 冻结 ours adaptive manifest；Ma/Uniform direct manifest 只依赖起点，可独立冻结。
3. 对 ours adaptive、Ma direct、Uniform direct 三份 main manifest 求 canonical edge 并集；
   同一 edge 只生成一份 main 聚合标签。
4. ours warmup 和 main 的 ledger key 含不同 phase，因此同边跨阶段是独立 observation。
5. 请求 id、prompt/schema hash、response id、原始输出 hash、解析结果、token usage 和费用均写入
   append-only ledger；API key 永不落盘。

必须同时报告每 arm 的 9216 个 preference observations、18,432 次 example exposures，
以及跨 arm 去重后的实际唯一 API observation/request 数。
API runner 在累计估算费用达到 108 USD 时停止发新请求，在任何情况下不得超过 120 USD。
按 2026-12-08 的 [OpenAI 官方价格](https://developers.openai.com/api/docs/models/gpt-6-luna)，
`gpt-6-luna` Standard 为每百万 input/output token 0.10/0.50 USD。最多 16,384 个
pilot+main observation、每个最多三次判断、输入按 3,584 tokens、输出按 512 tokens 计，
一轮最坏上界约 30.2 USD；即使把三次 transport/schema attempts 全按已计费重复估算也约
90.6 USD，低于 108/120 USD 两道闸门。

### 7.3 本地导入与 receipt 封存

Saltcity dispatcher 永远不提交 `pilot_label_import` 或 `main_label_import`；这两个阶段必须在
本地拿到完整 append-only `results.jsonl` 后，使用专用命令
`python -m prism.graph_dpo seal-manual-import ... --execute` 封存。命令重新验证 immutable
packet、全部 AB/BA/裁决结果、二元 labels、plan authorization 和前置 stage receipts，随后才写
对应的 DAG receipt。普通 `stage --execute` 仍拒绝任何 `offline_import`，因此不会把 API
凭证或手工结果导入误当成集群作业。

## 8. 等训练量 LoRA-DPO 配方

所有三组使用标准 binary sigmoid DPO，固定 reference 始终是 \(\pi_0\)，
\(\beta=0.1\)，seed 11，bf16，max prompt 2048、max response 512、max length 2560，
max grad norm 1.0。

LoRA：rank 16、alpha 32、dropout 0.05、`all-linear`。有效 batch 为
\(4\text{ GPU}\times2\text{ samples/GPU}\times8\text{ accumulation}=64\)。

公共 schedule：AdamW，lr \(3\times10^{-6}\)，每个样本 2 epochs，单一 288-step cosine
schedule，warmup ratio 0.05。每臂都看到 \(9216\times2=18{,}432\) 个 example exposures，
有效 batch 64，因此每臂恰好 288 optimizer steps。

- **Ours**：先在 \(n_1=1024\) 上运行 32 steps 得到 pilot；求解并标注 \(n_2\) 后，继续同一
  adapter、AdamW state 和 cosine scheduler 再运行 256 steps。阶段边界不 reset。
- **Ma / Uniform**：各自在自己的 \(N=9216\) 条直接数据上，从 \(\pi_0\) 初始化的 LoRA
  连续运行 288 steps，不加载 ours 的 pilot。

运行时必须校验固定 \(\pi_0\) 的 model ID/revision 和全冻结 reference、各臂正确初始化、
数据/selection/label-ledger SHA、相同的 18,432 exposures 与 288 optimizer steps。ours 还必须
校验 warmup pilot checkpoint tree SHA 和 optimizer/scheduler 连续性。所有最终 adapter 使用
显式 no-overwrite finalizer 保存并生成逐文件哈希 receipt。

仅 ours continuation 允许加载 PEFT pilot adapter；ours warmup、Ma、Uniform 的 policy 以及
所有 reference 都必须是无任何既有 adapter 的纯 \(\pi_0\)，否则运行时直接拒绝。

## 9. 评价与结果隔离

三组使用相同 test prompts、generation seeds、解码和长度限制。至少报告：HH test pair accuracy/
BT NLL、相对 \(\pi_0\) 的 sequence Monte-Carlo KL、response tokens、EOS rate、官方 IFEval，
以及 acquisition objective、每 prompt 质量、coverage 谱隙、三组 edge overlap 和 API AB/BA
一致率。任何额外 API 最终 win-rate 评价需要独立预算，不得占用训练标签的 120 USD。

所有配置、ledger、checkpoint 和报告进入新的 `graph-dpo` namespace；不得写入
`results/v5/evaluation-registry.json`、`results/v6/evaluation-registry.json` 或
`results/v6/formal-evaluation-summary.json`。
