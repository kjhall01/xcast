import numpy as np

from xcast.verification.flat_metrics import rank_probability_score

# below normal observed
observed = np.array([[1.0, 0.0, 0.0]])


def test_rps_by_hand():
    """cumulative forecast 0.2, 0.5, 1 against cumulative observation 1, 1, 1"""
    predicted = np.array([[0.2, 0.3, 0.5]])
    np.testing.assert_allclose(rank_probability_score(predicted, observed), 0.8**2 + 0.5**2)


def test_rps_penalises_distance():
    """missing by two categories is worse than missing by one"""
    near = np.array([[0.1, 0.8, 0.1]])
    far = np.array([[0.1, 0.1, 0.8]])
    assert rank_probability_score(far, observed) > rank_probability_score(near, observed)
