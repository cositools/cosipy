"""Check that fitting recovers a known spectrum after folding it through a response."""

import numpy as np
import pytest

from compare_crab_spectra import fit_spectrum


def test_recovers_known_spectrum_and_background_multiplier():
    energy_edges = np.array([100, 200, 400, 800, 1600], dtype=float)
    background = np.array([40, 60, 80, 100, 140], dtype=float)
    response = np.column_stack((np.eye(4) * 8e4, np.zeros(4)))
    amplitude = 3e-5
    index = 2.4
    background_multiplier = 1.15
    exponent = 1 - index
    integrated_flux = amplitude * 300**index * np.diff(energy_edges**exponent) / exponent
    observed = integrated_flux @ response + background_multiplier * background

    estimate = fit_spectrum(observed, background, response, energy_edges)

    assert estimate["normalization_at_300_keV"] == pytest.approx(amplitude, rel=2e-5)
    assert estimate["photon_index"] == pytest.approx(index, abs=2e-5)
    assert estimate["background_multiplier"] == pytest.approx(background_multiplier, rel=2e-5)
    assert estimate["poisson_deviance"] == pytest.approx(0, abs=1e-7)


def test_flux_projection_matches_a_small_background_perturbation():
    from compare_crab_spectra import integrated_power_law, power_law_quadrature
    from diagnose_crab_flux import flux_projection

    energy_edges = np.array([100, 200, 400, 800, 1600], dtype=float)
    background = np.array([40, 60, 80, 100, 140], dtype=float)
    response = np.column_stack((np.eye(4) * 8e4, np.zeros(4)))
    integrated, _ = integrated_power_law(2.4, power_law_quadrature(energy_edges))
    observed = 3e-5 * (integrated @ response) + 1.15 * background
    reference = fit_spectrum(observed, background, response, energy_edges)
    error = np.array([0.05, -0.1, 0.07, 0.09, -0.03])
    flux_weights, index_weights = flux_projection(reference, background, response, energy_edges)
    changed = fit_spectrum(observed, background + error, response, energy_edges)

    actual_flux = changed["flux_300_1000_keV"] / reference["flux_300_1000_keV"] - 1
    actual_index = changed["photon_index"] - reference["photon_index"]
    assert flux_weights @ error == pytest.approx(actual_flux, abs=2e-5)
    assert index_weights @ error == pytest.approx(actual_index, abs=2e-5)
    assert abs(flux_weights @ background) < 1e-12
