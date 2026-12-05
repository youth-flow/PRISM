# PRISM 全历史运行索引

这里覆盖项目从第一次盐城平台探针到 V6 20k 最终审计的全部已登记运行，而不只覆盖论文
headline 结果。

- `slurm-job-index.csv`：928 条 Slurm accounting row；成功、失败、重跑和取消均保留并按实验族分类。
- `job-family-map.csv`：逐作业语义分类、纯 ID 分类及 7 个跨阶段前检的显式差异。
- `all-run-summary.json`：576 个 base job、状态和资源的汇总。
- 完整人读目录：[`docs/all-experiments-catalog-2026-12-05.md`](../../docs/all-experiments-catalog-2026-12-05.md)。
- Slurm 原始平面快照：
  [`results/archive/cluster-2026-12-05/all-history/slurm-accounting-flat.psv`](../archive/cluster-2026-12-05/all-history/slurm-accounting-flat.psv)。
- 含完整 `WorkDir`、`SubmitLine` 和 1,838 条 step 记录的私有 JSON 保存在本机与盐城集群，
  不公开提交；其文件级 SHA 位于上述集群归档目录的 `SHA256SUMS`。

`slurm-job-index.csv` 的一行是 Slurm base/array-task accounting row，不等于一个独立科学实验。
连续训练的 checkpoint、工程 smoke、诊断和正式实验必须按人读目录中的语义区分。

