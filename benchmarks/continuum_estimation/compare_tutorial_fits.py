#!/usr/bin/env python3
"""Compare full-data Crab fits with the COSIPY tutorial response and Band spectrum."""

import argparse
import csv
from pathlib import Path

import astropy.units as u
import astromodels
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp, FreeNormBinnedBackground
from cosipy.data_io import EmCDSBinnedData
from cosipy.response import (
    BinnedInstrumentResponse,
    BinnedThreeMLModelFolding,
    BinnedThreeMLPointSourceResponse,
    FullDetectorResponse,
)
from cosipy.spacecraftfile import SpacecraftHistory
from scipy.integrate import quad
from scipy.special import xlogy
from scipy.optimize import minimize

from compare_crab_spectra import FLUX_BAND_KEV
from crab_benchmark import INPUT_DIR, RESULTS_DIR, verified_inputs


def fit_template_amplitudes(observed, source, background):
    """Fit the tutorial's two free amplitudes with a centered Poisson statistic."""
    supported = (source > 0) | (background > 0)
    if np.any(observed[~supported] > 0):
        raise ValueError(f"{np.count_nonzero(observed[~supported])} observed cells lack model support.")
    observed = observed[supported]
    templates = np.stack([source[supported], background[supported]])
    for values in (observed, templates):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expected finite, nonnegative counts.")
    scale = float(observed.sum())

    def objective(amplitudes):
        expected = amplitudes @ templates
        log_likelihood_gap = np.sum(expected - observed + xlogy(observed, observed / expected))
        gradient = templates @ (1 - observed / expected)
        return log_likelihood_gap / scale, gradient / scale

    result = minimize(objective, [1.0, 1.0], method="L-BFGS-B", jac=True,
                      bounds=[(1e-10, None), (1e-10, 100)],
                      options={"ftol": 1e-13, "gtol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Tutorial fit failed: {result.message}")
    return result.x, -scale * result.fun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_tutorial_fits")
    parser.add_argument("--detector-response", type=Path, required=True)
    parser.add_argument("--orientation", type=Path, required=True)
    parser.add_argument("--spectral-model", type=Path, required=True)
    parser.add_argument("--background", action="append", nargs=2, metavar=("NAME", "H5_PATH"),
                        required=True)
    args = parser.parse_args()
    paths, _ = verified_inputs(args.input_dir)
    estimator = ContinuumEstimationInterp()
    observed, _ = estimator.load_projected_data(paths["combined"])
    data = EmCDSBinnedData(observed)
    history = SpacecraftHistory.open(args.orientation)
    detector_response = FullDetectorResponse.open(args.detector_response)
    instrument_response = BinnedInstrumentResponse(detector_response, data)
    source_response = BinnedThreeMLPointSourceResponse(
        data=data, instrument_response=instrument_response, sc_history=history,
        energy_axis=detector_response.axes["Ei"],
        polarization_axis=detector_response.axes["Pol"] if "Pol" in detector_response.axes.labels else None,
        nside=2 * data.axes["PsiChi"].nside,
    )
    response = BinnedThreeMLModelFolding(data=data, point_source_response=source_response)
    model = astromodels.load_model(str(args.spectral_model))
    shape = model["source"].spectrum.main.shape
    if {parameter.name for parameter in model.free_parameters.values()} != {"K"}:
        raise ValueError("Expected the tutorial model with only the Band normalization free.")
    response.set_model(model)
    source = np.asarray(response.expectation().to_dense(copy=False).contents)
    observed = np.asarray(observed.to_dense(copy=False).contents)
    initial_flux, _ = quad(lambda energy: float(shape(energy)), *FLUX_BAND_KEV)

    rows = []
    for name, filename in [("simulated_background_truth", paths["background"]), *args.background]:
        background_histogram, _ = estimator.load_projected_model(filename)
        background = FreeNormBinnedBackground({"total_bkg": background_histogram},
                                              sc_history=history, copy=False)
        background.set_parameters(total_bkg=1 * u.Hz)
        background_counts = np.asarray(background.expectation().to_dense(copy=False).contents)
        try:
            (source_scale, rate), log_likelihood = fit_template_amplitudes(
                observed, source, background_counts
            )
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"Full-data fit for {name} failed: {error}") from error
        row = {
            "background": name,
            "input_path": str(filename),
            "flux_300_1000_keV": float(initial_flux * source_scale),
            "band_normalization": float(shape.K.value * source_scale),
            "centered_log_likelihood": float(log_likelihood),
            "band_alpha": float(shape.alpha.value),
            "band_beta": float(shape.beta.value),
            "band_peak_keV": float(shape.xp.value),
            "background_rate_hz": float(rate),
        }
        rows.append(row)
        print(name, row, flush=True)

    for row in rows:
        row["flux_shift"] = row["flux_300_1000_keV"] / rows[0]["flux_300_1000_keV"] - 1
        row["band_alpha_shift"] = row["band_alpha"] - rows[0]["band_alpha"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "tutorial_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
