import numpy as np

from condition_calibration import ConditionCalibrator, condition_share, heldout_benchmark


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    rows, y, cond = [], [], []
    for c in range(4):
        for label in (0, 1):
            X = rng.normal(size=(40, 5)) + 0.8 * label + 5.0 * c
            rows.append(X); y += [label] * 40; cond += [c] * 40
    return np.vstack(rows), np.array(y), np.array(cond)


def test_calibrator_removes_condition_offset():
    X, y, cond = synthetic()
    Z = ConditionCalibrator().fit_transform(X, cond)
    for c in np.unique(cond):
        assert np.allclose(Z[cond == c].mean(0), 0, atol=1e-9)


def test_unseen_condition_uses_its_own_rows():
    X, y, cond = synthetic()
    cal = ConditionCalibrator().fit(X[cond < 3], cond[cond < 3])
    Z = cal.transform(X[cond == 3], cond[cond == 3])
    assert np.allclose(Z.mean(0), 0, atol=1e-9)


def test_condition_share_high_when_conditions_dominate():
    X, y, cond = synthetic()
    assert condition_share(X, cond) > 0.9


def test_benchmark_calibration_helps_on_condition_shift():
    X, y, cond = synthetic()
    rows = heldout_benchmark({"raw": X}, y, units=cond, conditions=cond, random_splits=5)
    lr = [r for r in rows if r["model"] == "logreg"][0]
    assert lr["held_out_unit_calibrated"] > lr["held_out_unit"] + 0.2
