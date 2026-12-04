import numpy as np
from sentinel.ml.nab import detect


def test_detects_a_large_shift_after_the_probation_period():
    x = np.random.default_rng(0).normal(10, 1, 2000)
    x[1500:1550] += 20
    alarms, start = detect(x)
    assert start == 300 and alarms["zscore"][1500:1550].any()
