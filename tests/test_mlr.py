import numpy as np

from xcast.flat_estimators.mlr import linear_regression


def test_mlr_uses_every_sample():
    """the coefficients are those of ordinary least squares on all samples"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 2))
    y = 1 + x @ np.array([[0.8], [0.3]]) + rng.normal(size=(30, 1))
    design = np.hstack([np.ones((30, 1)), x])
    expected = np.linalg.lstsq(design, y, rcond=None)[0]

    mlr = linear_regression()
    mlr.fit(x, y)

    np.testing.assert_allclose(mlr.coef_, expected)
    np.testing.assert_allclose(mlr.predict(x), design @ expected)
