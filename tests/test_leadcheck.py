import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

from leadcheck.features import feature_matrix, feature_names, preprocess
from leadcheck.leads import CLASSES, IDX, make_examples, swap_la_ll, swap_la_ra, swap_ra_ll
from leadcheck.rules import rule_predict_many
from leadcheck.synthetic import make_synthetic_ecgs


def electrodes_to_leads(ra, la, ll):
    """Compute the six limb leads from electrode potentials."""
    return np.stack([la - ra, ll - ra, ll - la,
                     ra - (la + ll) / 2, la - (ra + ll) / 2, ll - (ra + la) / 2])


@pytest.fixture(scope="module")
def electrodes():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3, 50))


def _check(swap_fn, ra, la, ll, ra2, la2, ll2):
    true = np.zeros((12, ra.size))
    true[:6] = electrodes_to_leads(ra, la, ll)
    expected = np.zeros_like(true)
    expected[:6] = electrodes_to_leads(ra2, la2, ll2)
    np.testing.assert_allclose(swap_fn(true), expected, atol=1e-12)


def test_limb_swaps_match_electrode_physics(electrodes):
    ra, la, ll = electrodes
    _check(swap_la_ra, ra, la, ll, la, ra, ll)
    _check(swap_la_ll, ra, la, ll, ra, ll, la)
    _check(swap_ra_ll, ra, la, ll, ll, la, ra)


def test_swaps_leave_precordial_leads_alone():
    ecg = make_synthetic_ecgs(1, seed=1)[0]
    for fn in (swap_la_ra, swap_la_ll, swap_ra_ll):
        np.testing.assert_array_equal(fn(ecg)[IDX["V1"]:], ecg[IDX["V1"]:])


def test_make_examples_is_balanced():
    ecgs = make_synthetic_ecgs(4, seed=2)
    X, y, g = make_examples(ecgs, np.random.default_rng(0), groups=np.arange(4))
    assert X.shape == (20, 12, 1000)
    assert np.bincount(y).tolist() == [4] * len(CLASSES)
    assert g.tolist() == np.repeat(np.arange(4), len(CLASSES)).tolist()
    np.testing.assert_array_equal(X[0], ecgs[0])


def test_feature_shape():
    ecgs = preprocess(make_synthetic_ecgs(3, seed=3), fs=100)
    F = feature_matrix(ecgs)
    assert F.shape == (3, len(feature_names())) == (3, 66 + 12 + 12)
    assert np.isfinite(F).all()


def test_rule_catches_la_ra_swap():
    ecgs = preprocess(make_synthetic_ecgs(40, seed=4), fs=100)
    swapped = np.stack([swap_la_ra(e) for e in ecgs])
    assert (rule_predict_many(swapped) == 1).mean() > 0.5
    assert (rule_predict_many(ecgs) == 0).mean() > 0.6


def test_feature_model_learns_on_synthetic_data():
    ecgs = preprocess(make_synthetic_ecgs(160, seed=5), fs=100)
    X, y, g = make_examples(ecgs, np.random.default_rng(0), groups=np.arange(len(ecgs)))
    F = feature_matrix(X)
    train, test = g < 120, g >= 120
    clf = HistGradientBoostingClassifier(random_state=0).fit(F[train], y[train])
    assert accuracy_score(y[test], clf.predict(F[test])) > 0.8
