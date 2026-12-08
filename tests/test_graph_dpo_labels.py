import numpy as np
import pytest

from prism.graph_dpo.labels import synthetic_bt_labels


def test_common_random_labels_are_edge_keyed_not_order_keyed():
    scores = np.array([[2., 1., 0.], [0., 1., 3.]])
    edges = np.array([[0, 0, 1], [1, 0, 2], [0, 1, 2]])
    forward = synthetic_bt_labels(scores, edges, seed=17, phase="phase2")
    reverse = synthetic_bt_labels(scores, edges[::-1], seed=17, phase="phase2")
    np.testing.assert_allclose(forward["common_uniforms"], reverse["common_uniforms"][::-1])
    np.testing.assert_array_equal(forward["left_preferred"], reverse["left_preferred"][::-1])
    np.testing.assert_allclose(
        forward["left_preference_probabilities"],
        reverse["left_preference_probabilities"][::-1],
    )


def test_pilot_and_phase2_use_independent_but_replayable_annotation_streams():
    scores = np.array([[1., 0.]])
    edge = np.array([[0, 0, 1]])
    pilot = synthetic_bt_labels(scores, edge, seed=11, phase="pilot")
    phase2 = synthetic_bt_labels(scores, edge, seed=11, phase="phase2")
    assert pilot["common_uniforms"][0] != phase2["common_uniforms"][0]
    replay = synthetic_bt_labels(scores, edge, seed=11, phase="phase2")
    assert phase2["common_uniforms"][0] == replay["common_uniforms"][0]


def test_bt_probability_uses_frozen_score_margin_and_temperature():
    result = synthetic_bt_labels(
        np.array([[2., 0.]]), np.array([[0, 0, 1]]),
        temperature=2., seed=3, phase="pilot",
    )
    assert result["left_preference_probabilities"][0] == pytest.approx(1 / (1 + np.exp(-1)))


@pytest.mark.parametrize("edges", [
    np.array([[0, 1, 0]]),
    np.array([[1, 0, 1]]),
    np.array([[0, 0, 2]]),
])
def test_rejects_noncanonical_or_out_of_range_edges(edges):
    with pytest.raises(ValueError):
        synthetic_bt_labels(np.zeros((1, 2)), edges, phase="pilot")
