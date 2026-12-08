"""Fixed-pool graph-design utilities for the post-archive DPO study."""

from .config import load_config, validate
from .graph_oracle import (
    allocate_prompt_mass,
    implicit_dpo_utilities,
    solve_fixed_pool_graph_design,
    solve_prompt_graph,
)
from .labels import synthetic_bt_labels
from .joint_sampling import sample_three_arms, sample_uniform_warmup
from .uniform import sample_uniform_global, uniform_global_design

__all__ = [
    "allocate_prompt_mass",
    "implicit_dpo_utilities",
    "load_config",
    "sample_three_arms",
    "sample_uniform_warmup",
    "sample_uniform_global",
    "solve_fixed_pool_graph_design",
    "solve_prompt_graph",
    "synthetic_bt_labels",
    "uniform_global_design",
    "validate",
]
