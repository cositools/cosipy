#!/usr/bin/env python3
"""Fit a Poisson background to visible Crab counts and test recovery under the mask."""

import argparse
import time
from collections import deque
from pathlib import Path

import healpy as hp
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from scipy.optimize import Bounds, minimize
from scipy.special import xlogy

from crab_benchmark import (
    INPUT_DIR,
    RESULTS_DIR,
    containment_fraction,
    masked_scores,
    masked_scores_by_energy,
    verified_inputs,
    write_report,
)
from run_harmonic_baseline import healpix_laplacian


def fit_background(observed, keep, laplacian, strength):
    """Fit the mean counts of one HEALPix plane using the visible cells."""
    if observed.ndim != 1 or keep.shape != observed.shape:
        raise ValueError("Counts and visibility must describe the same one-dimensional plane.")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Smoothing strength must be finite and positive.")
    if not np.any(keep):
        raise ValueError("Poisson fitting requires at least one visible cell.")
    visible_counts = observed[keep]
    if np.any(visible_counts < 0) or not np.isfinite(visible_counts).all():
        raise ValueError("Visible counts must be finite and nonnegative.")
    scale = float(visible_counts.mean())
    if scale == 0:
        return np.zeros(observed.shape, dtype=float)
    scaled_counts = visible_counts / scale

    def objective(log_rate):
        visible_log_rate = log_rate[keep]
        visible_rate = np.exp(visible_log_rate)
        roughness_gradient = laplacian @ log_rate
        likelihood = np.sum(visible_rate - scaled_counts * visible_log_rate)
        roughness = 0.5 * strength * (log_rate @ roughness_gradient)
        gradient = strength * roughness_gradient
        gradient[keep] += visible_rate - scaled_counts
        return likelihood + roughness, gradient

    # Bound log rates so the exponential stays finite even for nearly empty cells.
    result = minimize(
        objective,
        np.zeros(observed.shape, dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=Bounds(-18.0, 18.0),
        options={"ftol": 1e-10, "maxiter": 600},
    )
    if not result.success:
        raise RuntimeError(f"Poisson graph fit failed: {result.message}")
    return scale * np.exp(result.x)


def connected_holdout(keep, neighbors, radius, rng):
    """Hide a connected patch of visible cells and leave one or more visible."""
    holdout = np.zeros_like(keep)
    eligible = np.flatnonzero(keep)
    if eligible.size < 2:
        return holdout

    center = int(rng.choice(eligible))
    holdout[center] = True
    remaining = eligible.size - 2
    frontier = deque([(center, 0)])
    while frontier and remaining:
        cell, depth = frontier.popleft()
        if depth == radius:
            continue
        for neighbor in neighbors[cell]:
            if neighbor >= 0 and keep[neighbor] and not holdout[neighbor]:
                holdout[neighbor] = True
                frontier.append((neighbor, depth + 1))
                remaining -= 1
                if not remaining:
                    break
    return holdout


def poisson_deviance(counts, means):
    """Return twice the Poisson log-likelihood gap from a fit with one mean per cell."""
    safe_means = np.maximum(means, np.finfo(float).tiny)
    return float(2 * np.sum(xlogy(counts, counts) - xlogy(counts, safe_means) - counts + means))


def select_strength(observed, keep, laplacian, neighbors, strengths, radius, seed):
    """Pick the smoothing strength using the same observed holdout patches."""
    rng = np.random.default_rng(seed)
    deviance = dict.fromkeys(strengths, 0.0)
    patch_sizes = []
    for plane_index in np.ndindex(observed.shape[:2]):
        plane = observed[plane_index]
        visible = keep[plane_index]
        holdout = connected_holdout(visible, neighbors, radius, rng)
        if not np.any(holdout):
            continue
        patch_sizes.append(int(holdout.sum()))
        training_keep = visible & ~holdout
        for strength in strengths:
            try:
                mean_counts = fit_background(plane, training_keep, laplacian, strength)
            except RuntimeError as error:
                raise RuntimeError(
                    f"Validation fit failed for plane {plane_index}, strength {strength}."
                ) from error
            deviance[strength] += poisson_deviance(plane[holdout], mean_counts[holdout])

    total_cells = sum(patch_sizes)
    if not total_cells:
        raise ValueError("There are no eligible validation cells.")
    scores = {strength: value / total_cells for strength, value in deviance.items()}
    return min(scores, key=scores.get), scores, patch_sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_poisson_0p6")
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    parser.add_argument("--strengths", nargs="+", type=float, default=(0.03, 0.1, 0.3, 1.0))
    parser.add_argument("--holdout-radius", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    strengths = tuple(dict.fromkeys(args.strengths))
    if any(not np.isfinite(value) or value <= 0 for value in strengths):
        parser.error("--strengths must be finite and positive")
    if args.holdout_radius < 1 or args.seed < 0:
        parser.error("--holdout-radius must be positive and --seed must be nonnegative")
    try:
        paths, provenance = verified_inputs(args.input_dir)
    except ValueError as error:
        parser.error(str(error))

    method = ContinuumEstimationInterp()
    histogram, observed = method.load_projected_data(str(paths["combined"]))
    _, response = method.load_projected_psr(str(paths["psr"]))
    if observed.shape != response.shape:
        raise ValueError("Observed counts and response must have matching shapes.")
    axis = histogram.axes["PsiChi"]
    nest = axis.scheme == "NESTED"

    start = time.perf_counter()
    laplacian = healpix_laplacian(axis.nside, nest)
    pixels = np.arange(hp.nside2npix(axis.nside))
    neighbors = hp.get_all_neighbours(axis.nside, pixels, nest=nest).T
    keep = method.mask_from_cumdist_vectorized(response, args.containment) == 1
    strength, scores, patch_sizes = select_strength(
        observed, keep, laplacian, neighbors, strengths, args.holdout_radius, args.seed
    )
    selection_seconds = time.perf_counter() - start

    start = time.perf_counter()
    estimate = np.array(observed, dtype=float, copy=True)
    for plane_index in np.ndindex(observed.shape[:2]):
        visible = keep[plane_index]
        if np.all(visible):
            continue
        try:
            mean_counts = fit_background(observed[plane_index], visible, laplacian, strength)
        except RuntimeError as error:
            raise RuntimeError(f"Final fit failed for plane {plane_index}.") from error
        estimate[plane_index][~visible] = mean_counts[~visible]
    fit_seconds = time.perf_counter() - start

    _, truth = method.load_projected_model(str(paths["background"]))
    mask = ~keep
    rows = masked_scores_by_energy(mask, estimate, truth)
    summary = {
        "method": "Poisson log intensity with a HEALPix graph penalty",
        "containment": args.containment,
        "seed": args.seed,
        "holdout_graph_radius": args.holdout_radius,
        "validation_patches": len(patch_sizes),
        "validation_cells": sum(patch_sizes),
        "median_validation_patch_size": float(np.median(patch_sizes)),
        "max_validation_patch_size": max(patch_sizes),
        "holdout_deviance_per_cell": scores,
        "selected_smoothing_strength": strength,
        "validation_seconds_excluding_io": selection_seconds,
        "fit_seconds_excluding_io": fit_seconds,
        "truth_used_for_fitting_or_selection": False,
        "inputs": provenance,
        **masked_scores(mask, estimate, truth),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "poisson_estimated_bg.h5"
    method.save_inpainted_histpy(histogram, estimate, str(output_path))
    write_report(args.output_dir, rows, summary)


if __name__ == "__main__":
    main()
