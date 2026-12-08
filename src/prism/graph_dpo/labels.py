"""Order-independent synthetic Bradley--Terry labels for selected graph edges.

This module only converts already-computed frozen-oracle candidate scores into
auditable labels.  It never loads a checkpoint, calls an API, or mutates the
archived experiment registries.
"""
import hashlib

import numpy as np
from scipy.special import expit


def _uniform_for_edge(seed, phase, prompt, left, right):
    payload = f"graph-dpo-bt-v1\0{seed}\0{phase}\0{prompt}\0{left}\0{right}".encode()
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return (integer + 0.5) / 2**64


def synthetic_bt_labels(candidate_scores, edges, *, temperature=1.0, seed=11, phase):
    """Label selected canonical edges with a common, order-free random stream.

    Reordering or subsetting ``edges`` cannot change any edge's label.  Pilot
    and phase-2 calls must use distinct phase names; this makes a returned
    pilot edge a new independent annotation while preserving common random
    numbers across the two phase-2 acquisition arms.
    """
    scores = np.asarray(candidate_scores, dtype=np.float64)
    selected = np.asarray(edges, dtype=np.int64)
    if scores.ndim != 2 or min(scores.shape) < 1 or not np.isfinite(scores).all():
        raise ValueError("candidate_scores must be a nonempty finite (M,k) matrix")
    if selected.ndim != 2 or selected.shape[1:] != (3,):
        raise ValueError("edges must have shape (n,3): prompt,left,right")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(phase, str) or not phase.strip():
        raise ValueError("phase must be a nonempty string")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if len(selected):
        prompt, left, right = selected.T
        if (np.any(prompt < 0) or np.any(prompt >= scores.shape[0])
                or np.any(left < 0) or np.any(right >= scores.shape[1])
                or np.any(left >= right)):
            raise ValueError("edges must be in range and canonically oriented left < right")
        margins = (scores[prompt, left] - scores[prompt, right]) / temperature
    else:
        margins = np.empty(0, dtype=np.float64)
    probabilities = expit(margins)
    uniforms = np.asarray([
        _uniform_for_edge(seed, phase, int(prompt), int(left), int(right))
        for prompt, left, right in selected
    ], dtype=np.float64)
    labels = uniforms < probabilities
    return {
        "protocol": "frozen_score_bt_common_random_edges_v1",
        "seed": seed,
        "phase": phase,
        "temperature": float(temperature),
        "edges": selected,
        "left_preference_probabilities": probabilities,
        "common_uniforms": uniforms,
        "left_preferred": labels,
    }
