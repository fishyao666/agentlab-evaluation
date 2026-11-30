from agentlab.evaluation import (evaluate, metric_failure_classification,
                                  metric_gate, metric_replay_determinism)


def test_failure_classification_metric_full():
    assert metric_failure_classification()["value"] == 1.0


def test_replay_determinism_metric():
    assert metric_replay_determinism()["value"] == 1.0


def test_gate_metric():
    assert metric_gate()["value"] == 1.0


def test_overall_self_eval_passes():
    assert evaluate()["overall_pass_rate"] == 1.0
