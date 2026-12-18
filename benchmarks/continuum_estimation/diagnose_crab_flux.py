#!/usr/bin/env python3
"""Measure how masked background errors and source leakage shift the DC3 Crab fit."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.response import PointSourceResponse

from compare_crab_spectra import (
    FLUX_BAND_KEV,
    fit_spectrum,
    integrated_power_law,
    power_law_quadrature,
)
from crab_benchmark import INPUT_DIR, RESULTS_DIR, containment_fraction, verified_inputs
from run_harmonic_baseline import fill_plane, healpix_laplacian
from run_poisson_baseline import fit_background


def flux_projection(reference, background, response, energy_edges):
    """Return weights mapping a background error to first-order flux and index shifts."""
    normalization = reference["normalization_at_300_keV"]
    index = reference["photon_index"]
    integrated, derivative = integrated_power_law(index, power_law_quadrature(energy_edges))
    source = normalization * (integrated @ response)
    source_derivative = normalization * (derivative @ response)
    background_model = reference["background_multiplier"] * background
    expected = source + background_model
    supported = expected > 0

    # Columns are derivatives with respect to log normalization, index, and log background.
    jacobian = np.stack([source, source_derivative, background_model], axis=1)
    weighted_transpose = jacobian[supported].T / expected[supported]
    fisher = weighted_transpose @ jacobian[supported]
    weights = np.zeros((3, background.size))
    weights[:, supported] = -reference["background_multiplier"] * np.linalg.solve(
        fisher, weighted_transpose
    )
    band = power_law_quadrature(np.array(FLUX_BAND_KEV))
    band_integral, band_derivative = integrated_power_law(index, band)
    flux_weights = weights[0] + (band_derivative[0] / band_integral[0]) * weights[1]
    return flux_weights, weights[1]


def graph_fill(counts, masked, laplacian, poisson_strength=None):
    """Keep visible counts and use a fitted value for each masked cell."""
    estimate = np.array(counts, dtype=float, copy=True)
    for plane in np.ndindex(counts.shape[:2]):
        hidden = masked[plane]
        if not hidden.any():
            continue
        if poisson_strength is None:
            filled = fill_plane(counts[plane], ~hidden, laplacian)
        else:
            filled = fit_background(counts[plane], ~hidden, laplacian, poisson_strength)
        estimate[plane][hidden] = filled[hidden]
    return estimate


def evaluate(observed, truth, estimate, fill_error, leakage, response, energy_edges, reference):
    fit = fit_spectrum(observed, estimate, response, energy_edges)
    flux_weights, index_weights = flux_projection(reference, truth, response, energy_edges)
    return {
        "predicted_flux_shift": float(flux_weights @ (fill_error + leakage)),
        "predicted_flux_shift_from_fill": float(flux_weights @ fill_error),
        "predicted_flux_shift_from_leakage": float(flux_weights @ leakage),
        "predicted_index_shift": float(index_weights @ (fill_error + leakage)),
        "fitted_flux_shift": fit["flux_300_1000_keV"] / reference["flux_300_1000_keV"] - 1,
        "fitted_index_shift": fit["photon_index"] - reference["photon_index"],
        "fitted_flux": fit["flux_300_1000_keV"],
        "fitted_index": fit["photon_index"],
        "background_multiplier": fit["background_multiplier"],
        "fit_at_bound": fit["parameter_at_bound"],
    }


def plot_flux_shifts(rows, filename):
    """Compare fitted and predicted shifts as the source mask grows."""
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout="constrained")
    colors = {"interpolation": "C0", "harmonic": "C1", "poisson_0.03": "C2"}
    labels = {"interpolation": "DC3 interpolation", "harmonic": "Harmonic",
              "poisson_0.03": "Poisson, 0.03"}
    for name, axis in zip(("masked", "all_cells"), axes):
        for method, color in colors.items():
            sample = sorted(
                (row for row in rows if row["method"] == method and row["fit_cells"] == name),
                key=lambda row: row["containment"],
            )
            x = [100 * row["containment"] for row in sample]
            axis.plot(x, [100 * row["fitted_flux_shift"] for row in sample],
                      marker="o", color=color, label=labels[method])
            axis.plot(x, [100 * row["predicted_flux_shift"] for row in sample],
                      linestyle="--", color=color)
        axis.axhline(0, color="0.6", linewidth=0.8)
        axis.set(xlabel="Response containment (%)",
                 title="Masked cells" if name == "masked" else "All cells")
    axes[0].set_ylabel("Crab flux shift (%)")
    axes[0].legend(frameon=False, fontsize="small")
    figure.suptitle("DC3 Crab power-law fit (solid) and first-order prediction (dashed)")
    figure.savefig(filename, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_crab_flux_diagnostics")
    parser.add_argument("--containments", nargs="+", type=containment_fraction,
                        default=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    args = parser.parse_args()
    paths, provenance = verified_inputs(args.input_dir)
    estimator = ContinuumEstimationInterp()
    histogram, observed = estimator.load_projected_data(paths["combined"])
    _, truth = estimator.load_projected_model(paths["background"])
    _, crab = estimator.load_projected_data(paths["crab"])
    _, psr = estimator.load_projected_psr(paths["psr"])
    if not np.array_equal(observed, truth + crab):
        raise ValueError("Combined counts must equal background plus Crab counts.")
    axis = histogram.axes["PsiChi"]
    laplacian = healpix_laplacian(axis.nside, axis.scheme == "NESTED")
    response = PointSourceResponse.open(paths["psr"])
    response = response.project(["Ei", "Em", "Phi", "PsiChi"]).to_dense(copy=False)
    energy_edges = response.axes["Ei"].edges.to_value(u.keV)
    response = response.contents.to_value(u.cm**2 * u.s)
    all_cells = np.ones_like(observed, dtype=bool)
    all_reference = fit_spectrum(observed[all_cells], truth[all_cells],
                                 response[:, all_cells], energy_edges)
    rows = []
    with TemporaryDirectory() as temporary:
        for containment in args.containments:
            masked = estimator.mask_from_cumdist_vectorized(psr, containment) == 0
            masked_reference = fit_spectrum(observed[masked], truth[masked],
                                            response[:, masked], energy_edges)
            interpolation = {}
            for name in ("combined", "background", "crab"):
                estimator.estimate_bg(
                    paths[name], paths["psr"], prefix=str(Path(temporary) / name),
                    containment=containment,
                )
                interpolation[name] = np.asarray(estimator.inpainted_maps, dtype=float)
            methods = (
                ("interpolation", interpolation["combined"], interpolation["background"],
                 interpolation["crab"]),
                ("harmonic", graph_fill(observed, masked, laplacian),
                 graph_fill(truth, masked, laplacian), graph_fill(crab, masked, laplacian)),
                ("poisson_0.03", graph_fill(observed, masked, laplacian, 0.03),
                 graph_fill(truth, masked, laplacian, 0.03), None),
            )
            for method, estimate, background_only, crab_only in methods:
                fill_error = background_only - truth
                leakage = estimate - background_only
                additivity_error = None
                if crab_only is not None:
                    additivity_error = float(np.max(np.abs(leakage[masked] - crab_only[masked])))
                for selection, reference in ((masked, masked_reference), (all_cells, all_reference)):
                    name = "masked" if selection is masked else "all_cells"
                    rows.append({
                        "method": method,
                        "fit_cells": name,
                        "containment": containment,
                        "masked_cells": int(masked.sum()),
                        "crab_fraction_outside_mask": float(crab[~masked].sum() / crab.sum()),
                        "masked_count_bias": float((estimate - truth)[masked].sum() / truth[masked].sum()),
                        "max_masked_additivity_error_counts": additivity_error,
                        **evaluate(observed[selection], truth[selection], estimate[selection],
                                   fill_error[selection], leakage[selection], response[:, selection],
                                   energy_edges, reference),
                    })
            print(f"Finished {containment:.0%} response containment.", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "flux_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_flux_shifts(rows, args.output_dir / "flux_diagnostics.png")
    summary = {"inputs": provenance, "seed": None, "fit_model": "power law with precomputed response",
               "rows": rows}
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
