import numpy as np
import pytest

from src.risk_scoring import probability_to_score, score_to_tier, score_transactions


def test_probability_to_score_bounds_and_rounding():
    assert probability_to_score(0.0) == 0
    assert probability_to_score(1.0) == 100
    assert probability_to_score(0.456) == 46
    assert probability_to_score(1.5) == 100   # clipped
    assert probability_to_score(-0.2) == 0    # clipped


@pytest.mark.parametrize("score,tier", [(0, "Low"), (30, "Low"), (31, "Medium"),
                                        (70, "Medium"), (71, "High"), (100, "High")])
def test_default_tier_boundaries(score, tier):
    assert str(score_to_tier(score)) == tier


def test_custom_thresholds():
    assert str(score_to_tier(50, low_max=10, medium_max=40)) == "High"


def test_invalid_thresholds_raise():
    with pytest.raises(ValueError):
        score_to_tier(10, low_max=50, medium_max=40)


def test_score_transactions_frame():
    out = score_transactions(np.array([0.05, 0.5, 0.95]))
    assert list(out["risk_tier"]) == ["Low", "Medium", "High"]
    assert list(out["risk_score"]) == [5, 50, 95]
