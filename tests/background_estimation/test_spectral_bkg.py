import numpy as np
import pytest
from astropy import units as u
from histpy import Histogram, Axis
from scipy.optimize import minimize
from scipy.integrate import quad

from cosipy import test_data
from cosipy.spacecraftfile import SpacecraftHistory
from cosipy.background_estimation import (FreeNormBinnedBackground,
                                          FreeNormSpectralBinnedBackground,
                                          PowerLawTilt)
from cosipy.interfaces import ThreeMLPluginInterface

sc_history = SpacecraftHistory.open(test_data.path / "20280301_2s.fits")
livetime = sc_history.cumulative_livetime().to_value(u.s)

em_edges = np.geomspace(100, 10000, 11)


def make_template(seed=0):
    rng = np.random.default_rng(seed)
    axes = [Axis(em_edges * u.keV, label='Em'),
            Axis(np.linspace(0, 180, 7) * u.deg, label='Phi')]
    return Histogram(axes, contents=rng.uniform(1, 2, size=(10, 6)))


def test_weights_bin_average():
    shape = PowerLawTilt()
    for g in [-1.3, 0, 1, 1 + 1e-12, 2.5]:
        w = shape.weights(em_edges, index=g)
        expected = np.array([quad(lambda e: e ** -g, lo, hi)[0] / (hi - lo)
                             for lo, hi in zip(em_edges[:-1], em_edges[1:])])
        np.testing.assert_allclose(w / w[0], expected / expected[0], rtol=1e-7)

    with pytest.raises(ValueError):
        shape.weights(np.array([0., 1., 2.]), index=1)


def test_index_zero_matches_free_norm():
    t = make_template()
    ref = FreeNormBinnedBackground(t, sc_history=sc_history)
    bkg = FreeNormSpectralBinnedBackground(t, sc_history=sc_history,
                                           spectral_shapes=PowerLawTilt())
    for b in (ref, bkg):
        b.set_parameters(bkg_norm=3 * u.Hz)

    assert set(bkg.parameters) == {'bkg_norm', 'bkg_index'}
    np.testing.assert_allclose(bkg.expectation().contents, ref.expectation().contents)


def test_multicomponent_tilt_and_total_rate():
    t1, t2 = make_template(1), make_template(2)
    bkg = FreeNormSpectralBinnedBackground({'a': t1, 'b': t2}, sc_history=sc_history,
                                           spectral_shapes={'a': PowerLawTilt()})
    ref_b = FreeNormBinnedBackground(t2, sc_history=sc_history)

    assert set(bkg.parameters) == {'a', 'b', 'a_index'}

    bkg.set_parameters(a=2 * u.Hz, b=5 * u.Hz)
    exp0 = bkg.expectation()

    # Partial update: only the index. Cache must be invalidated
    bkg.set_parameters(a_index=1.7 * u.dimensionless_unscaled)
    assert bkg.parameters['a_index'] == 1.7
    exp1 = bkg.expectation()
    assert not np.allclose(exp0.contents, exp1.contents)

    # Total rate is preserved
    np.testing.assert_allclose(np.sum(exp1.contents), 7 * livetime)

    # Component a alone: ratio wrt untilted is proportional to the bin-averaged PL
    ref_b.set_parameters(bkg_norm=5 * u.Hz)
    a_tilt = exp1.contents - ref_b.expectation().contents
    a_flat = exp0.contents - ref_b.expectation().contents
    ratio = (a_tilt / a_flat)[:, 0]
    w = PowerLawTilt().weights(em_edges, index=1.7)
    np.testing.assert_allclose(ratio / ratio[0], w / w[0], rtol=1e-6)
    np.testing.assert_allclose((a_tilt / a_flat), ratio[:, None] * np.ones((1, 6)), rtol=1e-6)

    with pytest.raises(ValueError):
        bkg.set_parameters(b_index=1)


def test_threeml_nuisance_parameters():
    t = make_template()
    bkg = FreeNormSpectralBinnedBackground({'a': t}, sc_history=sc_history,
                                           spectral_shapes={'a': PowerLawTilt()})
    plugin = ThreeMLPluginInterface('cosi', likelihood=None, response=None, bkg=bkg)

    assert set(plugin.nuisance_parameters) == {'cosi_a', 'cosi_a_index'}

    plugin.bkg_parameter['a_index'].value = 0.8
    plugin._update_bkg_parameters('a_index')
    assert bkg.parameters['a_index'].value == pytest.approx(0.8)


def test_asimov_recovery():
    t = make_template(3)
    bkg = FreeNormSpectralBinnedBackground(t, sc_history=sc_history,
                                           spectral_shapes=PowerLawTilt())

    true_norm, true_index = 1e4, 0.6
    bkg.set_parameters(bkg_norm=true_norm * u.Hz, bkg_index=true_index * u.dimensionless_unscaled)
    data = bkg.expectation().contents

    def nll(p):
        bkg.set_parameters(bkg_norm=p[0] * u.Hz, bkg_index=p[1] * u.dimensionless_unscaled)
        m = bkg.expectation(copy=False).contents
        return -np.sum(data * np.log(m) - m)

    res = minimize(nll, x0=[0.8 * true_norm, 0.], method='Nelder-Mead',
                   options=dict(xatol=1e-6, fatol=1e-8, maxiter=5000))

    np.testing.assert_allclose(res.x, [true_norm, true_index], rtol=1e-3)
