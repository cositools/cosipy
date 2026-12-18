#!/usr/bin/env python3
"""Fill the DC3 Crab mask with COSIPY interpolation and compare against the simulated background."""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
from cosipy import __version__ as cosipy_version
from cosipy.background_estimation import ContinuumEstimationInterp

from crab_benchmark import (
    INPUT_DIR,
    RESULTS_DIR,
    containment_fraction,
    masked_scores,
    masked_scores_by_energy,
    verified_inputs,
    write_report,
)


def axis_info(axis):
    result = {"bins": int(axis.nbins)}
    if hasattr(axis, "scheme"):
        result.update(scheme=str(axis.scheme), nside=int(axis.nside))
    elif hasattr(axis, "edges"):
        result["edges"] = np.asarray(axis.edges).tolist()
    return result


def save_residual_plot(rows, output_path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    energy_bins = [row["Em_bin"] for row in rows]
    bias = np.asarray([row["relative_bias"] for row in rows], dtype=float)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.axhline(0, color="black", linewidth=0.8)
    axis.plot(energy_bins, bias, marker="o", linewidth=1)
    axis.set(
        xlabel="Measured energy bin (Em)",
        ylabel="(estimated - true) / true in masked pixels",
        title="DC3 Crab continuum interpolation: masked background recovery",
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_interp_0p6")
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    parser.add_argument("--fetch", action="store_true", help="download the four public inputs")
    args = parser.parse_args()
    try:
        paths, provenance = verified_inputs(args.input_dir, fetch=args.fetch)
    except ValueError as error:
        parser.error(str(error))

    estimator = ContinuumEstimationInterp()
    projected, observed = estimator.load_projected_data(str(paths["combined"]))
    _, truth = estimator.load_projected_model(str(paths["background"]))
    _, crab = estimator.load_projected_data(str(paths["crab"]))
    _, response = estimator.load_projected_psr(str(paths["psr"]))
    if not (observed.shape == truth.shape == crab.shape == response.shape):
        raise ValueError("Observed counts, truth, Crab and response have different shapes.")
    if not np.array_equal(observed, truth + crab):
        raise ValueError("The combined input must equal the background and Crab counts.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / "interp"
    start = time.perf_counter()
    estimator.estimate_bg(
        str(paths["combined"]),
        str(paths["psr"]),
        prefix=str(prefix),
        containment=args.containment,
        evaluate=False,
        visualize=False,
    )
    runtime = time.perf_counter() - start

    keep = estimator.mask_from_cumdist_vectorized(response, args.containment) == 1
    mask = ~keep
    estimate = estimator.inpainted_maps
    scores = masked_scores(mask, estimate, truth)
    rows = masked_scores_by_energy(mask, estimate, truth)
    for energy, row in enumerate(rows):
        row["source_counts_unmasked"] = float(crab[energy][keep[energy]].sum())

    summary = {
        "cosipy_version": cosipy_version,
        "method": "ContinuumEstimationInterp.estimate_bg",
        "containment": args.containment,
        "seed": None,
        "runtime_seconds": runtime,
        "projected_shape_Em_Phi_PsiChi": list(observed.shape),
        "projected_axes": {
            name: axis_info(projected.axes[name]) for name in ("Em", "Phi", "PsiChi")
        },
        "combined_equals_background_plus_crab": True,
        "zero_response_Em_Phi_planes": int(np.count_nonzero(response.sum(axis=-1) == 0)),
        "masked_pixels": scores.pop("masked_pixels"),
        "masked_fraction": float(mask.mean()),
        **{f"masked_{name}": value for name, value in scores.items()},
        "source_counts_unmasked": float(crab[keep].sum()),
        "source_counts_masked": float(crab[mask].sum()),
        "inputs": provenance,
        "estimated_histogram": str((args.output_dir / "interp_estimated_bg.h5").resolve()),
    }
    write_report(args.output_dir, rows, summary)
    save_residual_plot(rows, args.output_dir / "masked_residual_by_energy.png")


if __name__ == "__main__":
    main()
