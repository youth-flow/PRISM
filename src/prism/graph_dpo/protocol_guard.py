"""Fail-closed execution guard for the archived v2 and active v3 protocols."""


V3_PROTOCOL = "hh_fixed_pool_graph_dpo_continuation_v3"


def require_continuation_execution(*, plan=None, config=None, operation):
    """Permit execution only for v3; v2 remains loadable for archive audit."""
    plan_protocol = (
        plan.get("experiment_protocol") if isinstance(plan, dict) else None
    )
    config_protocol = config.get("protocol") if isinstance(config, dict) else None
    if plan is not None and plan_protocol != V3_PROTOCOL:
        raise RuntimeError(
            f"{operation} is disabled for v2 in the current source; use the "
            "archived r2 source for audit/replay"
        )
    if config is not None and config_protocol != V3_PROTOCOL:
        raise RuntimeError(
            f"{operation} is disabled for v2 in the current source; use the "
            "archived r2 source for audit/replay"
        )
    if (
        plan is not None
        and config is not None
        and plan_protocol != config_protocol
    ):
        raise ValueError("Execution plan and config protocols differ")
    return V3_PROTOCOL
