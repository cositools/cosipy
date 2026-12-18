"""Check the Poisson fit and connected holdouts on small HEALPix maps."""

import healpy as hp
import numpy as np
import pytest

from run_harmonic_baseline import healpix_laplacian
from run_poisson_baseline import connected_holdout, fit_background, poisson_deviance


def test_poisson_fit_recovers_flat_counts_without_using_hidden_values():
    counts = np.full(12, 14.0)
    visible = np.ones(12, dtype=bool)
    visible[[0, 2, 4, 8]] = False
    counts[~visible] = np.nan

    prediction = fit_background(counts, visible, healpix_laplacian(1, False), 0.1)

    np.testing.assert_allclose(prediction, 14)


def test_poisson_fit_recovers_nonconstant_counts_and_ignores_hidden_values():
    counts = np.arange(2.0, 14.0)
    visible = np.ones(12, dtype=bool)
    visible[[0, 3, 8]] = False
    laplacian = healpix_laplacian(1, False)

    prediction = fit_background(counts, visible, laplacian, 0.05)
    counts[~visible] = 10_000
    altered = fit_background(counts, visible, laplacian, 0.05)

    np.testing.assert_array_equal(altered, prediction)
    observed_counts = counts[visible]
    constant_mean = np.full(observed_counts.shape, observed_counts.mean())
    assert poisson_deviance(observed_counts, prediction[visible]) < poisson_deviance(
        observed_counts, constant_mean
    )
    np.testing.assert_allclose(prediction[visible].sum(), observed_counts.sum(), rtol=1e-5)
    assert np.all(prediction > 0)


def test_poisson_fit_handles_empty_counts_and_invalid_constraints():
    counts = np.zeros(12)
    visible = np.arange(12) % 2 == 0
    laplacian = healpix_laplacian(1, False)

    np.testing.assert_array_equal(fit_background(counts, visible, laplacian, 1), counts)
    with pytest.raises(ValueError, match="at least one visible cell"):
        fit_background(counts, np.zeros_like(visible), laplacian, 1)
    counts[0] = -1
    with pytest.raises(ValueError, match="finite and nonnegative"):
        fit_background(counts, visible, laplacian, 1)


def test_holdout_grows_a_connected_patch_outside_the_permanent_mask():
    pixels = np.arange(48)
    neighbors = hp.get_all_neighbours(2, pixels).T
    visible = pixels % 7 != 0

    holdout = connected_holdout(visible, neighbors, radius=2, rng=np.random.default_rng(0))

    hidden = set(np.flatnonzero(holdout))
    assert len(hidden) > 1
    assert np.all(visible[holdout])
    assert np.any(visible & ~holdout)
    visited = {min(hidden)}
    frontier = list(visited)
    while frontier:
        for next_cell in neighbors[frontier.pop()]:
            if next_cell in hidden and next_cell not in visited:
                visited.add(next_cell)
                frontier.append(next_cell)
    assert visited == hidden
