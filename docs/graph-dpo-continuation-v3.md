# Graph-DPO continuation v3 正式协议说明

状态：`hh_fixed_pool_graph_dpo_continuation_v3` 是后续正式执行协议；提交本文件及代码本身
不会启动 Slurm、训练或付费 API。旧的 `hh_fixed_pool_graph_dpo_v2` 是一次已归档的失败尝试，
仅保留 load、validate、plan-build 和旧证据审计能力；当前 source 对其所有 stage execution
与 cluster submission 均 fail-closed。旧协议和旧 run 不得改写。

权威机器可读配置是
[`configs/experiment.graph-dpo-continuation-v3.yaml`](../configs/experiment.graph-dpo-continuation-v3.yaml)。

## 候选池与 eligibility

候选池仍是起点模型一次性 rollout 得到的固定池：(M=1024)、(k=6)，共有
(1024\binom 62=15{,}360) 条 canonical edge。API 无法区分完全相同的回答；因此只要两端
token 序列完全相同，或保存的字符串完全相同，该 edge 就不可标注。冻结 mask 排除 29 条，
留下 15,331 条 eligible edge，并验证每个 prompt 的局部图仍连通。mask SHA-256 为
`b0196cb00df5693cf16bea4530bf7883d708108a93723e3d820011d1a1470063`。

main sampling 使用 categorical with replacement。理论 oracle 优化的是概率分布，未加入有限池
“每条边最多一次”的预算约束；无放回实现会额外强加约 (q_e\le 1/n) 的 inclusion cap，因而不再
是该无预算目标的实现。放回抽样直接实现求得的分布，并允许重复 occurrence；重复不合并。

## 公平预算与独立 observation

三条训练臂的总偏好预算仍各为 (N=9{,}216)：

- ours：先均匀 warmup (n_1=1{,}024)，再从 pilot 分布抽 (n_2=8{,}192)；
- WillMa：从起点直接抽 9,216；
- uniform：在 15,331 条 eligible edge 上等权直接抽 9,216。

因此 main occurrence 共 (8{,}192+9{,}216+9{,}216=26{,}624)，加上 pilot 后共有
27,648 个独立 label observations。同一 canonical edge 在同一臂重复出现、跨臂出现，或分别在
pilot/main 出现时，都获得不同 observation ID、独立 AB/BA 顺序和独立标签；训练数据按各臂
manifest 的 occurrence 顺序投影，不按 canonical edge 去重。

标签协议使用 `gpt-6-luna`，每个 request 最多 2 次 attempt；每个 observation 是 AB、BA，
仅在冲突或 tie 时增加一次 strict binary adjudication。冻结最坏 billed attempts 为 165,888，
每次最多 896 个输出 token，固定池全量 payload 的保守输入界为 2,000 token。保守最坏成本为
107.495424 美元，低于 108 美元 review soft stop 和 120 美元 hard cap。896-token 上限修复了
首轮正式 Pilot 中少数请求把原 512-token 上限全部用于 reasoning、未生成结构化正文的问题；
失败 Pilot 的已付费结果与账本原样保留，不用于正式训练。

## 两个设计求解器

ours 只用 pilot checkpoint 的前向量，在每个 prompt 的 eligible 局部图上独立求解，再通过理论中的
平方根结构做全局 prompt allocation。pilot 数据不作为 graph/Fisher offset，warmup edge 放回池中。

WillMa 使用起点前向的 standardized PCA + log-linear proxy。正式 solver 是
`normalized_nonnegative_lbfgsb`，以 eligible-edge uniform 初始化，最多 1,000 次迭代；接受证书必须
重新在原始 simplex 上计算 `fresh_original_simplex_frank_wolfe_dual_gap`，相对容差 (10^{-6})。

## 旧池 handoff 与 DAG

v3 不重跑 prompt preparation 或 rollout。handoff 对旧 run 做只读验证：旧 plan、config、profile、
authorization、immutable source manifest、从 preflight 到 candidate-pool merge 的完整 DAG、内部
prompt/32 shards/pool receipts，以及所有 receipt 绑定文件的物理 SHA-256。旧 root 与新 root 必须
不重叠，旧 root/release 仅以 read-only bind 暴露给 handoff stage。

验证通过后只 byte-copy pool 三件套和训练 prompt 两件套；不复制任何旧 receipt，也不导入旧 run
的后续或失败产物。新 run 生成自己的 handoff internal receipt、provenance 和 DAG receipt。正式
起始链为：

`preflight_new -> candidate_pool_handoff_import -> eligibility_prepare`

v3 plan 中不存在 `prompt_pool_prepare`、`candidate_rollout_shards` 或 `candidate_pool_merge`。训练 stage
还直接依赖其实际消费的 selection manifest：warmup 依赖 `warmup_manifest`，三个 main training
stage 依赖 `main_occurrence_manifests`，从而在加载前复验 direct-dependency 的物理 SHA。

## 付费 API gate

通用 `label-dispatch` 只能 dry-run，`--execute` 被禁止。正式付费路径只能使用 plan-bound gate：

1. `label-authorize` 对 v3 plan、phase、已落盘 export receipt、packet ID/SHA、固定 observation 数、
   固定 run-root 路径和共享 `labels/api_budget.sqlite` 生成一次性 authorization；authorization 文件
   必须保存在 repository 外；
2. `plan-label-dispatch` 不接受用户提供 packet、ledger 或 results 路径，只能使用 plan 冻结路径；
3. `--execute` 同时需要 authorization 文件及其精确 token；pilot 与 main 共用同一 USD ledger；
4. phase 完成后必须由 packet、results 和 ledger 生成不可变 settlement，才能 import labels。

### Windows 本机 physical mirror

在 Windows 上执行 plan-bound API gate 时，formal plan、ledger contract 与 receipts 仍始终绑定集群
上的逻辑 POSIX `run_root`；`--physical-run-root` 只把这些逻辑路径映射到一份字节完全一致的本机
镜像。authorization 同时绑定 logical root 与解析后的 physical root，不能换用另一份镜像。

所有 receipt 输出都必须位于逻辑 `run_root` 内，并在对应 physical mirror 中重新计算 SHA-256；
越界路径、缺失文件或内容变化均 fail-closed。付费执行前必须先在同一镜像上 dry-run。API key 不得
写入 repository、authorization、命令行或日志，只能在执行进程内从本机受保护凭据临时注入。

以上 gate 只定义可审计的执行入口，不代表已经发起任何网络请求或花费。
