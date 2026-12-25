import numpy as np
import pytest
from harmonifl.metrics import calibration_in_the_large


@pytest.mark.parametrize("predicted", [1e-6, 0.1, 0.5, 0.99, 1 - 1e-6])
def test_constant_risk_has_known_offset(predicted):
    y = np.array([0, 1, 0, 1])
    correction = calibration_in_the_large(y, np.full(4, predicted))
    assert correction == pytest.approx(np.log((1 - predicted) / predicted), abs=1e-8)
