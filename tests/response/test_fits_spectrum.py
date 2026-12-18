"""Check tabulated photon integrals and their use in detector-space folding."""

import astropy.units as u
from astropy.io import fits
from astromodels import Gaussian, PointSource
from histpy import Axes, Axis, HealpixAxis
import numpy as np
import pytest
from scipy.integrate import quad

from cosipy.response import PointSourceResponse
from cosipy.response.functions import get_spectrum_unit
from cosipy.response.integrals import get_integral_values, integral_sample_segments
from cosipy.threeml.custom_functions import SpecFromFits


@pytest.fixture
def make_spectrum(tmp_path):
    def make(energy, flux, interpolation="LINLIN"):
        path = tmp_path / "spectrum.fits"
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="ENERGY", format="D", unit="keV", array=energy),
            fits.Column(name="FLUX", format="D", unit="ph cm-2 s-1 keV-1", array=flux),
        ], name="SPECTRAL_MODEL")
        table.writeto(path, checksum=True)
        return SpecFromFits(fits_file=str(path), interpolation=interpolation)
    return make


def test_linear_integral_clips_to_table_support_and_scales_once(make_spectrum):
    spectrum = make_spectrum([100., 200., 400.], [100., 200., 400.])
    edges = [50., 100., 150., 250., 400., 500.]
    # The table is phi(E)=E on [100,400], so its primitive is E**2/2.
    expected = np.array([0., 6250., 20000., 48750., 0.])
    np.testing.assert_allclose(get_integral_values(spectrum, edges), expected)
    spectrum.K.value = 2.5
    np.testing.assert_allclose(get_integral_values(spectrum, edges), 2.5 * expected)
    spectrum.K.value = 0.
    np.testing.assert_array_equal(get_integral_values(spectrum, edges), 0.)


@pytest.mark.parametrize("index", [-2., -1., -1. + 1e-10, 1.])
def test_log_integral_matches_an_independent_powerlaw_integral(make_spectrum, index):
    nodes = np.array([100., 200., 400.])
    spectrum = make_spectrum(nodes, 4. * (nodes / 100.)**index, "LOGLOG")
    edges = np.array([50., 100., 150., 250., 400., 500.])
    expected = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        lo, hi = max(lower, 100.), min(upper, 400.)
        expected.append(quad(lambda energy: 4. * (energy / 100.)**index,
                             lo, hi, epsabs=1e-11, epsrel=1e-12)[0] if hi > lo else 0.)
    np.testing.assert_allclose(get_integral_values(spectrum, edges), expected, rtol=1e-12)


def test_unsupported_table_interpolation_raises():
    with pytest.raises(ValueError, match="Unsupported interpolation"):
        integral_sample_segments(np.array([100., 200.]), np.array([1., 2.]), "CUBIC")


def test_native_samples_preserve_a_line_inside_a_broad_response_bin(make_spectrum):
    spectrum = make_spectrum([100., 510., 511., 512., 1000.], [0., 0., 2., 0., 0.])
    edges = [100., 398.107, 630.957, 1000.]
    # The triangle has area (512-510)*2/2 = 2 photons cm^-2 s^-1.
    np.testing.assert_allclose(get_integral_values(spectrum, edges), [0., 2., 0.], atol=0.)


def test_faint_tail_is_not_lost_by_subtracting_large_cumulative_integrals(make_spectrum):
    spectrum = make_spectrum([100., 200., 300., 400.], [1., 1., 1e-30, 1e-30])
    actual = get_integral_values(spectrum, [100., 300., 400.])
    np.testing.assert_allclose(actual, [150., 1e-28], rtol=1e-14, atol=0.)


@pytest.mark.parametrize("order", ["fits_first", "fits_last", "scalar_first"])
def test_units_of_fits_and_additive_spectra(make_spectrum, order):
    spectrum = make_spectrum([100., 200., 400.], [1., 1., 1.])
    line = Gaussian(F=3., mu=250., sigma=1.)
    shape = {"fits_first": lambda: spectrum + line,
             "fits_last": lambda: line + spectrum,
             "scalar_first": lambda: 2. + spectrum}[order]()
    PointSource("unit_check", l=0., b=0., spectral_shape=shape)
    flux_unit = 1 / (u.keV * u.cm**2 * u.s)
    assert get_spectrum_unit(spectrum) == flux_unit
    assert get_spectrum_unit(shape) == flux_unit
    assert spectrum.K.unit == u.dimensionless_unscaled


def test_fits_plus_line_folds_to_expected_dimensionless_counts(make_spectrum):
    spectrum = make_spectrum([100., 510., 511., 512., 1000.], [0., 0., 2., 0., 0.])
    shape = spectrum + Gaussian(F=3., mu=511., sigma=.01)
    PointSource("fold_check", l=0., b=0., spectral_shape=shape)
    axes = Axes([
        Axis([100., 398.107, 630.957, 1000.], unit=u.keV, label="Ei"),
        Axis([100., 500., 1000.], unit=u.keV, label="Em"),
        Axis([0., 180.], unit=u.deg, label="Phi"),
        HealpixAxis(nside=1, coordsys="galactic", label="PsiChi"),
    ])
    values = np.zeros(axes.shape)
    values[1, 0, 0, 0] = 10.
    values[1, 1, 0, 0] = 20.
    response = PointSourceResponse(axes, contents=values, unit=u.cm**2 * u.s)
    prediction = response.get_expectation(shape)
    # Both features are inside Ei bin 1: flux 2+3, response [10,20].
    assert prediction.unit == u.dimensionless_unscaled
    np.testing.assert_allclose(prediction.project("Em").contents, [50., 100.], rtol=1e-12)
    spectrum.K.value = .25
    np.testing.assert_allclose(response.get_expectation(shape).project("Em").contents,
                               [35., 70.], rtol=1e-12)
