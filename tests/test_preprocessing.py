"""Cleaning, chronological split, windowing/horizon alignment, train-only preprocessing."""
import numpy as np
import pytest

from src.data.preprocessing import (ChannelScaler, chronological_split, clean_tensor,
                                    forward_fill_time, sensor_encoding, window_accounting,
                                    window_times)

L, HS = 12, [1, 3, 6, 12]


def test_split_is_chronological_and_contiguous():
    b = chronological_split(16992, 0.7, 0.15)
    assert b.train == (0, 11894)
    assert b.val == (11894, 14443)
    assert b.test == (14443, 16992)
    assert b.train[1] == b.val[0] and b.val[1] == b.test[0]


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        chronological_split(100, 0.9, 0.2)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_all_targets_inside_own_split(split):
    b = chronological_split(16992)
    s0, s1 = getattr(b, split)
    t = window_times((s0, s1), L, max(HS))
    for h in HS:
        assert (t + h >= s0).all() and (t + h < s1).all()
    assert (t - L + 1 >= 0).all()  # inputs exist
    # inputs never in the future of t: by construction inputs are t-L+1..t
    # maximal: no further prediction time could be added without a target leaving the split
    assert t[-1] + max(HS) == s1 - 1
    assert t[0] == max(s0 - 1, L - 1)


def test_no_label_crosses_boundary_and_no_overlap_of_targets():
    b = chronological_split(16992)
    tr = window_times(b.train, L, 12)
    va = window_times(b.val, L, 12)
    te = window_times(b.test, L, 12)
    assert tr.max() + 12 < b.val[0]
    assert va.min() + 1 >= b.val[0] and va.max() + 12 < b.test[0]
    assert te.min() + 1 >= b.test[0]


def test_window_accounting_counts():
    b = chronological_split(16992)
    acc = window_accounting(b, L, 12)
    # train loses L-1 leading steps and 12 trailing; val/test lose 12 trailing, gain 1 leading
    assert acc["train"]["prediction_times"] == 11894 - 11 - 12
    assert acc["val"]["prediction_times"] == (14443 - 11894) - 12 + 1
    assert acc["test"]["prediction_times"] == (16992 - 14443) - 12 + 1


def test_zero_speed_is_not_missing_but_out_of_range_is_invalid(synthetic_tensor):
    x = synthetic_tensor.copy()
    x[10, 0, 0] = 0.0      # zero speed: valid
    x[11, 1, 0] = 150.0    # impossible speed: invalid
    x[12, 2, 0] = np.nan
    xc, valid, rep = clean_tensor(x, 0.0, 100.0)
    assert valid[10, 0] and xc[10, 0, 0] == 0.0
    assert not valid[11, 1] and xc[11, 1, 0] == x[10, 1, 0]  # forward-filled from the past
    assert not valid[12, 2]
    assert rep["speed_out_of_range"] == 1 and rep["speed_nan_before"] == 1


def test_forward_fill_uses_only_past():
    a = np.array([[1.0], [np.nan], [np.nan], [4.0], [np.nan]])[:, :, None]
    out = forward_fill_time(a)
    np.testing.assert_array_equal(out[:, 0, 0], [1, 1, 1, 4, 4])


def test_scaler_fitted_on_train_only(synthetic_tensor):
    x = synthetic_tensor.copy()
    tr = (0, 280)
    s1 = ChannelScaler().fit(x, tr)
    x2 = x.copy()
    x2[280:] += 1000.0  # change val/test drastically
    s2 = ChannelScaler().fit(x2, tr)
    np.testing.assert_allclose(s1.mean_, s2.mean_)
    np.testing.assert_allclose(s1.std_, s2.std_)
    np.testing.assert_allclose(s1.mean_, x[:280].reshape(-1, 3).mean(0), rtol=1e-5)


def test_sensor_encoding_train_only(synthetic_tensor):
    x = synthetic_tensor.copy()
    e1 = sensor_encoding(x, (0, 280))
    x[280:, :, 0] = 0
    e2 = sensor_encoding(x, (0, 280))
    np.testing.assert_allclose(e1, e2)
