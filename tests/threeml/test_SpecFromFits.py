"""Physical FITS spectra retain their flux and use a dimensionless scale."""

import importlib

import astropy.units as u
from astropy.io import fits
from astromodels import Model, PointSource, clone_model, load_model
import numpy as np
import pytest

from cosipy.threeml.custom_functions import SpecFromFits


@pytest.fixture
def make_spectrum(tmp_path):
    def make(name="spectrum", energy=(100., 200., 400.), flux=(8., 4., 2.),
             interpolation="LINLIN", energy_unit="keV",
             flux_unit="ph cm-2 s-1 keV-1", energy_format="D", flux_format="D"):
        path = tmp_path / f"{name}.fits"
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="ENERGY", format=energy_format, unit=energy_unit,
                        array=np.asarray(energy, dtype=float)),
            fits.Column(name="FLUX", format=flux_format, unit=flux_unit,
                        array=np.asarray(flux, dtype=float)),
        ], name="SPECTRAL_MODEL")
        table.writeto(path, checksum=True)
        return SpecFromFits(fits_file=str(path), interpolation=interpolation)
    return make


def test_linear_interpolation_preserves_absolute_flux_and_support(make_spectrum):
    spectrum = make_spectrum()
    energies = np.array([0., 99., 100., 150., 200., 300., 400., 401.])
    expected = np.array([0., 0., 8., 6., 4., 3., 2., 0.])
    np.testing.assert_allclose(spectrum(energies), expected)
    assert spectrum(150.) == pytest.approx(6.)
    spectrum.K.value = 2.5
    np.testing.assert_allclose(spectrum(energies), 2.5 * expected)
    spectrum.K.value = 0.
    np.testing.assert_array_equal(spectrum(energies), np.zeros_like(energies))


def test_log_interpolation_is_a_powerlaw_and_has_finite_support(make_spectrum):
    spectrum = make_spectrum(interpolation="LOGLOG")
    energies = np.array([100., 125., 200., 320., 400.])
    # These samples describe exactly 800/E, including between input nodes.
    np.testing.assert_allclose(spectrum(energies), 800. / energies, rtol=1e-14)
    np.testing.assert_array_equal(spectrum(np.array([-1., 0., 99., 401.])), 0.)
    assert spectrum(125.) == pytest.approx(6.4)


def test_table_and_requested_units_are_converted(make_spectrum):
    spectrum = make_spectrum(
        energy=(.1, .2, .4), energy_unit="MeV",
        flux=(8000., 4000., 2000.), flux_unit="ph cm-2 s-1 MeV-1",
    )
    # Unbound numeric evaluation uses the documented keV/per-keV convention.
    np.testing.assert_allclose(spectrum(np.array([100., 150., 400.])), [8., 6., 2.])

    output_unit = 1 / (u.cm**2 * u.s * u.MeV)
    spectrum.set_units(u.MeV, output_unit)
    assert spectrum.K.unit == u.dimensionless_unscaled
    np.testing.assert_allclose(spectrum(np.array([.1, .15, .4])), [8000., 6000., 2000.])
    np.testing.assert_allclose(
        spectrum(np.array([100., 150., 400.]) * u.keV).to_value(output_unit),
        [8000., 6000., 2000.],
    )
    spectrum.K.value = .25
    assert spectrum(.15 * u.MeV).to_value(output_unit) == pytest.approx(1500.)


def test_loaded_table_is_reused_and_filename_or_interpolation_invalidates_it(
        make_spectrum, monkeypatch):
    spectrum = make_spectrum()
    other = make_spectrum(name="other", flux=(16., 8., 4.))
    module = importlib.import_module("cosipy.threeml.custom_functions")
    original_open = module.fits.open
    reads = []

    def counting_open(path, *args, **kwargs):
        reads.append(str(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(module.fits, "open", counting_open)
    assert spectrum(150.) == pytest.approx(6.)
    assert spectrum(150.) == pytest.approx(6.)
    assert len(reads) == 1

    spectrum.interpolation.value = "LOGLOG"
    assert spectrum(150.) == pytest.approx(800. / 150.)
    assert len(reads) == 2

    spectrum.fits_file.value = other.fits_file.value
    assert spectrum(150.) == pytest.approx(1600. / 150.)
    assert len(reads) == 3


@pytest.mark.parametrize("energy,flux", [
    ([100.], [1.]),
    ([100., 100.], [1., 2.]),
    ([200., 100.], [1., 2.]),
    ([0., 100.], [1., 2.]),
    ([-1., 100.], [1., 2.]),
    ([100., np.nan], [1., 2.]),
    ([100., np.inf], [1., 2.]),
    ([100., 200.], [1., np.nan]),
    ([100., 200.], [1., np.inf]),
    ([100., 200.], [1., -1.]),
])
def test_invalid_samples_are_rejected(make_spectrum, energy, flux):
    spectrum = make_spectrum(energy=energy, flux=flux)
    with pytest.raises(ValueError, match="Invalid spectral model table"):
        spectrum(150.)


@pytest.mark.parametrize("vector_column", ["energy", "flux"])
def test_vector_columns_are_rejected(make_spectrum, vector_column):
    options = dict(energy=[100., 200.], flux=[1., 2.])
    options[vector_column] = [[100., 110.], [200., 210.]]
    options[f"{vector_column}_format"] = "2D"
    spectrum = make_spectrum(**options)
    with pytest.raises(ValueError, match="Invalid spectral model table"):
        spectrum(150.)


def test_log_interpolation_rejects_zero_flux(make_spectrum):
    spectrum = make_spectrum(flux=(8., 0., 2.), interpolation="LOGLOG")
    with pytest.raises(ValueError, match="strictly positive flux"):
        spectrum(150.)


def test_model_yaml_and_clone_preserve_the_physical_spectrum(make_spectrum, tmp_path):
    spectrum = make_spectrum(interpolation="LOGLOG")
    spectrum.K.value = 2.5
    spectrum.K.fix = True
    model = Model(PointSource("fits_source", l=10., b=20., spectral_shape=spectrum))
    model_path = tmp_path / "catalog.yaml"
    model.save(model_path)

    energies = np.array([100., 125., 200., 400.])
    for restored in (load_model(model_path), clone_model(model)):
        shape = restored.fits_source.spectrum.main.shape
        assert shape.fits_file.value == spectrum.fits_file.value
        assert shape.interpolation.value == "LOGLOG"
        assert shape.K.unit == u.dimensionless_unscaled
        assert shape.K.value == 2.5
        assert shape.K.fix
        np.testing.assert_allclose(shape(energies), 2000. / energies, rtol=1e-14)
