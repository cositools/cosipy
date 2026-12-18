#!/usr/bin/env python3
"""Check how each DC3 background estimate changes the fitted Crab spectrum."""

import argparse
import csv
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.response import PointSourceResponse
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from scipy.special import xlogy

from crab_benchmark import INPUT_DIR, RESULTS_DIR, containment_fraction, verified_inputs


PIVOT_KEV = 300.0
REFERENCE_NORMALIZATION = 1e-4
FLUX_BAND_KEV = (300.0, 1000.0)
FIT_BOUNDS = ((-16.0, 6.0), (0.5, 5.0), (-6.0, 6.0))


def power_law_quadrature(energy_edges):
    """Set up the integral of the power law over the response's true-energy bins."""
    nodes, weights = leggauss(16)
    lower, upper = energy_edges[:-1], energy_edges[1:]
    half_width = 0.5 * (upper - lower)
    center = 0.5 * (upper + lower)
    energies = center[:, None] + half_width[:, None] * nodes
    return np.log(energies / PIVOT_KEV), half_width[:, None] * weights


def integrated_power_law(photon_index, quadrature):
    """Integrate a unit-normalized power law and differentiate it with respect to the photon index."""
    log_energy, weights = quadrature
    integrand = weights * np.exp(-photon_index * log_energy)
    return integrand.sum(axis=1), (-integrand * log_energy).sum(axis=1)


def fit_spectrum(observed, background, response, energy_edges):
    """Fit the source power law and one background multiplier to the selected cells."""
    if observed.shape != background.shape or response.shape[1:] != observed.shape:
        raise ValueError("Observed counts, background and response have incompatible shapes.")
    for values in (observed, background, response):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Spectral fitting requires finite, nonnegative inputs.")
    if not np.any(background > 0) or not np.any(response > 0):
        raise ValueError("The selection needs nonzero background and source response.")
    unsupported = (background == 0) & ~np.any(response > 0, axis=0)
    if np.any(observed[unsupported] > 0):
        raise ValueError("Some positive observed counts have zero support in the model.")

    quadrature = power_law_quadrature(energy_edges)
    stat_scale = max(float(observed.sum()), 1.0)

    def objective(parameters):
        log_normalization, photon_index, log_background = parameters
        normalization = REFERENCE_NORMALIZATION * np.exp(log_normalization)
        integrated, index_derivative = integrated_power_law(photon_index, quadrature)
        source_counts = normalization * (integrated @ response)
        background_counts = np.exp(log_background) * background
        expected = source_counts + background_counts
        selected = ~unsupported
        expected, measured = expected[selected], observed[selected]
        deviance = np.sum(expected - measured + xlogy(measured, measured / expected))
        residual_weight = 1 - measured / expected
        slope_counts = normalization * (index_derivative @ response)
        gradient = np.array([
            residual_weight @ source_counts[selected],
            residual_weight @ slope_counts[selected],
            residual_weight @ background_counts[selected],
        ])
        return deviance / stat_scale, gradient / stat_scale

    result = minimize(
        objective, [0.0, 2.2, 0.0], jac=True, method="L-BFGS-B", bounds=FIT_BOUNDS,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 400},
    )
    if not result.success:
        raise RuntimeError(f"Crab spectrum fit failed: {result.message}")

    log_normalization, photon_index, log_background = result.x
    normalization = REFERENCE_NORMALIZATION * np.exp(log_normalization)
    flux_quadrature = power_law_quadrature(np.array(FLUX_BAND_KEV))
    flux_integral, _ = integrated_power_law(photon_index, flux_quadrature)
    at_bound = any(
        np.isclose(value, bound, rtol=0, atol=1e-5)
        for value, bounds in zip(result.x, FIT_BOUNDS)
        for bound in bounds
    )
    return {
        "normalization_at_300_keV": float(normalization),
        "photon_index": float(photon_index),
        "flux_300_1000_keV": float(normalization * flux_integral[0]),
        "background_multiplier": float(np.exp(log_background)),
        "poisson_deviance": float(2 * stat_scale * result.fun),
        "parameter_at_bound": at_bound,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_crab_spectral_comparison")
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    parser.add_argument(
        "--background", action="append", nargs=2, metavar=("NAME", "H5_PATH"), required=True
    )
    args = parser.parse_args()
    try:
        paths, provenance = verified_inputs(args.input_dir)
    except ValueError as error:
        parser.error(str(error))

    method = ContinuumEstimationInterp()
    _, observed = method.load_projected_data(str(paths["combined"]))
    _, projected_response = method.load_projected_psr(str(paths["psr"]))
    masked = method.mask_from_cumdist_vectorized(projected_response, args.containment) == 0
    response = PointSourceResponse.open(paths["psr"])
    response = response.project(["Ei", "Em", "Phi", "PsiChi"]).to_dense(copy=False)
    energy_edges = response.axes["Ei"].edges.to_value(u.keV)
    masked_response = response.contents.to_value(u.cm**2 * u.s)[:, masked]
    measured_counts = observed[masked].astype(float)

    models = [("simulated_background_truth", paths["background"]), *args.background]
    rows = []
    for label, background_path in models:
        _, background = method.load_projected_model(str(background_path))
        if background.shape != observed.shape:
            raise ValueError(f"{label} has a different Compton data space shape.")
        fit = fit_spectrum(measured_counts, background[masked], masked_response, energy_edges)
        rows.append({"background": label, "input_path": str(background_path), **fit})

    reference = rows[0]
    for row in rows:
        row["flux_relative_to_truth_background"] = (
            row["flux_300_1000_keV"] / reference["flux_300_1000_keV"]
        )
        row["photon_index_minus_truth_background"] = (
            row["photon_index"] - reference["photon_index"]
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "spectral_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reference))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "model": "response-folded single power law with a free background multiplier",
        "containment": args.containment,
        "masked_cells": int(masked.sum()),
        "inputs": provenance,
        "fits": rows,
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_dir / "run.json").write_text(report + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
