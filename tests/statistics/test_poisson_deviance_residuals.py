from types import SimpleNamespace

import numpy as np
import pytest
import sparse as sp
from histpy import Histogram

from cosipy.statistics.likelihood_functions import PoissonLikelihood
from cosipy.interfaces.threeml_plugin_interface import ThreeMLPluginInterface


class MockExpectation:
    """Returns a fixed Histogram as the expectation (response or background)."""
    def __init__(self, hist):
        self._hist = hist

    def expectation(self, copy=True):
        return self._hist.copy() if copy else self._hist


def _likelihood(data, source, bkg=None, sparse_data=False):
    # binned data is usually sparse; the expectations are dense
    edges = np.arange(len(data) + 1)
    h = lambda c: Histogram(edges, contents=np.asarray(c, dtype=float))
    d = Histogram(edges, contents=sp.COO.from_numpy(np.asarray(data, dtype=float))) if sparse_data else h(data)
    return PoissonLikelihood(SimpleNamespace(data=d),
                             MockExpectation(h(source)),
                             None if bkg is None else MockExpectation(h(bkg)))


def _saturated(d):
    # -2 log L + 2 * sum(d ln d - d) = sum(deviance), with 0 ln 0 = 0
    d = np.asarray(d, dtype=float)
    return 2 * np.sum(np.where(d > 0, d * np.log(np.where(d > 0, d, 1)), 0) - d)


@pytest.mark.parametrize("sparse_data", [False, True])
def test_sum_of_squares_matches_log_like(sparse_data):
    data = [0, 3, 10, 7, 0]
    source = [0.5, 2.0, 12.0, 6.0, 0.0]
    bkg = [0.1, 0.4, 1.0, 1.0, 0.2]
    like = _likelihood(data, source, bkg, sparse_data=sparse_data)

    r = like.get_deviance_residuals()

    assert r.shape == (len(data),)
    np.testing.assert_allclose(np.sum(r ** 2),
                               -2 * like.get_log_like() + _saturated(data))


def test_sign_and_values():
    data = [0, 2, 5, 4]
    model = [1.0, 2.0, 3.0, 6.0]
    r = _likelihood(data, model).get_deviance_residuals()

    d, m = np.array(data, float), np.array(model, float)
    expected = np.sign(d - m) * np.sqrt(
        2 * (np.where(d > 0, d * np.log(np.where(d > 0, d, 1) / m), 0) - (d - m)))

    np.testing.assert_allclose(r, expected)
    assert r[0] < 0 and r[1] == 0 and r[2] > 0 and r[3] < 0


def test_empty_bins_contribute_nothing():
    # m = 0 and d = 0: skipped by get_log_like (nansum), zero residual here
    r = _likelihood([0, 4], [0.0, 4.0]).get_deviance_residuals()
    np.testing.assert_array_equal(r, [0.0, 0.0])


def test_plugin_passes_residuals_through():
    like = _likelihood([1, 2, 3], [1.5, 2.0, 2.5])
    plugin = ThreeMLPluginInterface("cosi", like, response=None)

    np.testing.assert_allclose(plugin.get_deviance_residuals(), like.get_deviance_residuals())


def test_plugin_raises_without_residuals():
    like = SimpleNamespace(get_log_like=lambda: 0.0, nobservations=1)
    plugin = ThreeMLPluginInterface("cosi", like, response=None)

    with pytest.raises(NotImplementedError):
        plugin.get_deviance_residuals()
