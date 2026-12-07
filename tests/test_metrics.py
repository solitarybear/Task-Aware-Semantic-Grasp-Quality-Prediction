import math

import numpy as np
import pytest

from utils.common import apply_overrides, normalize_point, to_builtin
from utils.metrics import (compute_classification_metrics, compute_gqs,
                           compute_ranking_metrics, compute_regression_metrics,
                           expected_calibration_error, gqs_verdict, gqs_weights,
                           grasp_quality_score)


def test_classification_metrics_perfect_and_single_class():
    m = compute_classification_metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2]))
    assert m["accuracy"] == 1.0 and m["auroc"] == 1.0
    single = compute_classification_metrics(np.array([1, 1]), np.array([0.7, 0.9]))
    assert math.isnan(single["auroc"])


def test_ece():
    assert expected_calibration_error(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0
    assert expected_calibration_error(np.array([0, 0]), np.array([0.9, 0.9])) == pytest.approx(0.9)


def test_regression_metrics_constant_prediction_is_safe():
    m = compute_regression_metrics(np.array([0.1, 0.5, 0.9]), np.array([0.5, 0.5, 0.5]))
    assert m["spearman"] == 0.0 and m["pearson"] == 0.0
    assert m["mse"] == pytest.approx((0.16 + 0 + 0.16) / 3)


def test_ranking_metrics():
    labels = [1, 0, 0, 0, 1, 0, 1, 1]
    scores = [0.9, 0.1, 0.2, 0.8, 0.3, 0.4, 0.5, 0.6]
    groups = ["a", "a", "a", "b", "b", "b", "c", "c"]   # group c has no negative → skipped
    m = compute_ranking_metrics(labels, scores, groups)
    assert m["top1_success"] == 0.5
    assert m["n_groups"] == 2


def test_gqs_weights_and_verdict():
    assert gqs_weights(0.6, 0.25, 0.15, with_physics=False) == (0.6, pytest.approx(0.4), 0.0)
    a, b, g = gqs_weights(0.5, 0.25, 0.25, with_physics=True)
    assert a + b + g == pytest.approx(1.0)
    assert compute_gqs(1.0, 1.0, 1.0) == pytest.approx(1.0)
    assert compute_gqs(1.0, 1.0) == pytest.approx(1.0)
    th = {"excellent": 90, "acceptable": 50, "poor": 10}
    assert gqs_verdict(85, th) == "Acceptable"
    assert gqs_verdict(5, th) == "Reject"


def test_grasp_quality_score_handles_zero_physics():
    r = grasp_quality_score(0.9, 0.8, p_physics=0.0)
    assert r["physics_score"] == 0.0           # 0.0 is a value, not "missing"
    assert r["grasp_quality"] < grasp_quality_score(0.9, 0.8, p_physics=1.0)["grasp_quality"]


def test_normalize_point_pixel_centres():
    assert normalize_point(0, 0, 4) == (-0.75, -0.75)
    assert normalize_point(3, 3, 4) == (0.75, 0.75)


def test_overrides_and_to_builtin():
    cfg = apply_overrides({"a": {"b": 1}}, ["a.b=2.5", "a.c=[1, 2]", "x.y=true"])
    assert cfg == {"a": {"b": 2.5, "c": [1, 2]}, "x": {"y": True}}
    assert to_builtin({"v": np.float32(1.5), "n": float("nan"), "arr": np.arange(2)}) == \
        {"v": 1.5, "n": None, "arr": [0, 1]}
