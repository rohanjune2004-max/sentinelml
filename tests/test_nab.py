import numpy as np
from sentinel.ml.nab import detect


def test_detects_a_large_shift_after_the_probation_period():
    x = np.random.default_rng(0).normal(10, 1, 2000)
    x[1500:1550] += 20
    alarms, start = detect(x)
    assert start == 300 and alarms["zscore"][1500:1550].any()


def test_trailing_percentile_uses_only_past_values():
    from sentinel.ml.nab import trailing_percentile
    x = np.random.default_rng(1).normal(size=500)
    y = x.copy()
    y[300:] += 1000                      # change only the future
    a = trailing_percentile(x, 99, 51, x[:20])
    b = trailing_percentile(y, 99, 51, x[:20])
    assert np.array_equal(a[:301], b[:301]) and not np.array_equal(a, b)


def test_rolling_thresholds_detect_a_shift():
    x = np.random.default_rng(0).normal(10, 1, 2000)
    x[1500:1550] += 20
    alarms, _ = detect(x, window=301, quantile=99.0, debounce=1)
    assert alarms["zscore"][1500:1550].any()


def test_split_is_disjoint_and_covers_both_groups():
    from sentinel.ml.nab import split_files
    tune, hold = set(split_files("tune")), set(split_files("holdout"))
    assert not tune & hold and len(tune | hold) == 24
    assert {k.split("/")[0] for k in hold} == {"realKnownCause", "realAWSCloudwatch"}
