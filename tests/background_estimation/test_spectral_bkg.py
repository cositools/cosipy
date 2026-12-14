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
    # Same sign convention as 3ML's Powerlaw: E^index
    for g in [1.3, 0, -1, -1 + 1e-12, -2.5]:
        w = shape.weights(em_edges, index=g)
        expected = np.array([quad(lambda e: e ** g, lo, hi)[0] / (hi - lo)
                             for lo, hi in zip(em_edges[:-1], em_edges[1:])])
        np.testing.assert_allclose(w / w[0], expected / expected[0], rtol=1e-7)

    with pytest.raises(ValueError):
        shape.weights(np.array([0., 1., 2.]), index=1)

    # Negative index softens: weights decrease with energy
    assert np.all(np.diff(shape.weights(em_edges, index=-2)) < 0)
    assert np.all(np.diff(shape.weights(em_edges, index=2)) > 0)


def test_extreme_index_does_not_fail():
    t = make_template()
    bkg = FreeNormSpectralBinnedBackground(t, sc_history=sc_history,
                                           spectral_shapes=PowerLawTilt())
    bkg.set_parameters(bkg_norm=2 * u.Hz)

    for g in [-1000., -50., 50., 1000.]:
        bkg.set_parameters(bkg_index=g * u.dimensionless_unscaled)
        exp = bkg.expectation().contents
        assert np.all(np.isfinite(exp))
        np.testing.assert_allclose(np.sum(exp), 2 * livetime)

    # All counts end up in the last (first) Em bin for a very hard (soft) tilt
    bkg.set_parameters(bkg_index=1000 * u.dimensionless_unscaled)
    np.testing.assert_allclose(bkg.expectation().contents[-1].sum(), 2 * livetime)
    bkg.set_parameters(bkg_index=-1000 * u.dimensionless_unscaled)
    np.testing.assert_allclose(bkg.expectation().contents[0].sum(), 2 * livetime)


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

    # Default bounds suggested by the shape. Norm stays unbounded as before
    index_par = plugin.bkg_parameter['a_index']
    assert (index_par.min_value, index_par.max_value) == (-3, 3)
    assert plugin.bkg_parameter['a'].min_value is None
    assert plugin.bkg_parameter['a'].max_value is None

    # Custom bounds
    bkg2 = FreeNormSpectralBinnedBackground({'a': t}, sc_history=sc_history,
                                            spectral_shapes={'a': PowerLawTilt(min_index=-1, max_index=0.5)})
    plugin2 = ThreeMLPluginInterface('cosi', likelihood=None, response=None, bkg=bkg2)
    assert (plugin2.bkg_parameter['a_index'].min_value, plugin2.bkg_parameter['a_index'].max_value) == (-1, 0.5)

    with pytest.raises(ValueError):
        PowerLawTilt(index=5)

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
