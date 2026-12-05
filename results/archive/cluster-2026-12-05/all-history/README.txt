PRISM complete Slurm history archive, generated 2026-12-05 Asia/Shanghai.

Scope
-----
Query user: yangyanxin
Query interval: 2026-11-13 through 2026-12-06 (end exclusive)
Observed execution interval: 2026-11-13T10:48:33+08:00 through
2026-11-22T10:51:29+08:00

The earlier closeout accounting snapshot began on 2026-11-14 and contained 923
rows. This corrected export contains all 928 rows still present in SlurmDBD,
including five 2026-11-13 environment/network probes. No jobs exist on or after
2026-11-23, and the final queue snapshot is empty.

Files
-----
- slurm-accounting-expanded.json: complete JSON export with 928 jobs and 1,838
  nested step records. JSON safely preserves WorkDir and SubmitLine, including
  shell pipe characters. Step TRES statistics retain MaxRSS-equivalent memory
  maxima.
- slurm-accounting-jobs-only.json: job-only JSON export with the same 928 rows.
- slurm-accounting-flat.psv: convenient 928-row index plus header. MaxRSS is
  normally blank at job level; consult expanded step JSON for memory maxima.
- slurm-after-2026-11-23.json: explicit zero-job query for the post-experiment
  interval.
- slurm-queue-final.txt: empty final queue snapshot.
- audit-summary.json: machine-readable counts and coverage assertions.
- SECURITY_SCAN.txt: credential-pattern scan of the export before versioning.

State totals
------------
COMPLETED 842
FAILED 58
CANCELLED 28

This archive recovers complete job metadata and exact submit commands. It does
not recreate deleted V1/V2/V4 checkpoints, features, or stdout/stderr that were
not included in the main formal archive. No user-visible Lustre snapshot, trash,
HSM archive copy, or alternate project directory was found during the audit.
