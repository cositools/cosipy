#!/usr/bin/env python3
"""Fill the DC3 Crab mask from its HEALPix boundary and score the estimate."""

import argparse
import time
from pathlib import Path

import healpy as hp
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from crab_benchmark import (
    INPUT_DIR,
    RESULTS_DIR,
    containment_fraction,
    masked_scores,
    masked_scores_by_energy,
    verified_inputs,
    write_report,
)


def healpix_laplacian(nside, nest):
    """Build a graph Laplacian with equal weights for the HEALPix neighbors."""
    pixels = np.arange(hp.nside2npix(nside))
    neighbors = hp.get_all_neighbours(nside, pixels, nest=nest)
    present = neighbors >= 0
    rows = np.broadcast_to(pixels, neighbors.shape)[present]
    columns = neighbors[present]
    adjacency = csr_matrix(
        (np.ones(rows.size), (rows, columns)), shape=(pixels.size, pixels.size)
    )
    return (diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency).tocsr()


def fill_plane(observed, keep, laplacian):
    """Fill the hidden cells while keeping their observed boundary fixed."""
    visible = np.flatnonzero(keep)
    hidden = np.flatnonzero(~keep)
    if not hidden.size:
        return observed.copy()
    if not visible.size:
        raise ValueError("Harmonic interpolation needs at least one visible cell")

    estimate = np.array(observed, dtype=float, copy=True)
    estimate[hidden] = spsolve(
        laplacian[hidden][:, hidden], -laplacian[hidden][:, visible] @ observed[visible]
    )
    return estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_harmonic_0p6")
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    args = parser.parse_args()
    try:
        paths, provenance = verified_inputs(args.input_dir)
    except ValueError as error:
        parser.error(str(error))

    method = ContinuumEstimationInterp()
    hist, observed = method.load_projected_data(str(paths["combined"]))
    _, response = method.load_projected_psr(str(paths["psr"]))
    _, truth = method.load_projected_model(str(paths["background"]))
    observed = np.asarray(observed, dtype=float)
    if observed.shape != response.shape or observed.shape != truth.shape:
        raise ValueError("observed map, response, and truth dimensions differ")

    axis = hist.axes["PsiChi"]
    start = time.perf_counter()
    laplacian = healpix_laplacian(axis.nside, axis.scheme == "NESTED")
    keep = method.mask_from_cumdist_vectorized(response, args.containment) == 1
    estimate = np.empty_like(observed)
    for energy, phi in np.ndindex(observed.shape[:2]):
        estimate[energy, phi] = fill_plane(observed[energy, phi], keep[energy, phi], laplacian)
    solve_seconds = time.perf_counter() - start
    if not np.isfinite(estimate).all() or not np.array_equal(estimate[keep], observed[keep]):
        raise ValueError("invalid estimate or modified visible counts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    method.save_inpainted_histpy(hist, estimate, str(args.output_dir / "harmonic_estimated_bg.h5"))

    mask = ~keep
    rows = masked_scores_by_energy(mask, estimate, truth)
    summary = {
        "method": "unweighted HEALPix graph Laplacian",
        "containment": args.containment,
        "solve_seconds_excluding_io": solve_seconds,
        "truth_used_for_interpolation": False,
        "inputs": provenance,
        **masked_scores(mask, estimate, truth),
    }
    write_report(args.output_dir, rows, summary)


if __name__ == "__main__":
    main()
