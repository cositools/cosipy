"""Check the Crab benchmark on known counts, masks and input files."""

import numpy as np
import pytest

from analyze_mask_geometry import distance_to_visible
from crab_benchmark import masked_scores, verified_input
from run_harmonic_baseline import fill_plane, healpix_laplacian


def test_harmonic_fill_recovers_a_constant_field():
    observed = np.full(12, 17)
    keep = np.ones(12, dtype=bool)
    keep[[0, 1, 4, 5, 8, 9]] = False
    observed[~keep] = 999
    laplacian = healpix_laplacian(nside=1, nest=False)

    estimate = fill_plane(observed, keep, laplacian)

    np.testing.assert_allclose(estimate, 17)
    np.testing.assert_array_equal(estimate[keep], observed[keep])


def test_harmonic_fill_requires_a_visible_boundary():
    laplacian = healpix_laplacian(nside=1, nest=False)
    with pytest.raises(ValueError, match="at least one visible"):
        fill_plane(np.ones(12), np.zeros(12, dtype=bool), laplacian)


def test_score_ignores_unselected_cells():
    estimate = np.array([13, 800, 17])
    truth = np.array([10, 0, 20])
    selected = np.array([True, False, True])

    scores = masked_scores(selected, estimate, truth)

    assert scores == {
        "masked_pixels": 2,
        "truth_counts": 30,
        "estimated_counts": 30,
        "relative_bias": 0,
        "mae_counts_per_pixel": 3,
        "rmse_counts_per_pixel": 3,
    }


def test_wrong_tutorial_input_fails_checksum(tmp_path):
    (tmp_path / "crab_psr.h5").write_bytes(b"wrong response")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verified_input(tmp_path, "psr")


def test_mask_distance_keeps_unreachable_cells_distinct():
    keep = np.array([True, False, False, False])
    neighbors = np.array([[1, -1], [0, 2], [1, -1], [-1, -1]])

    np.testing.assert_array_equal(distance_to_visible(keep, neighbors), [0, 1, 2, -1])
