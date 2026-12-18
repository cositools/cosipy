"""Choose background pixels to hide during continuum training."""

import numpy as np


def sample_self_supervised_mask(source_keep, fraction, rng=None):
    """Hold out a random sample of the pixels outside the source mask.

    Parameters
    ----------
    source_keep : array-like of bool
        True for pixels that may be used as background training targets.
    fraction : float
        Fraction of eligible pixels to hide for this training step.
    rng : numpy random generator, optional
        Generator for reproducible sampling. Defaults to NumPy's global RNG.

    Returns
    -------
    training_keep : ndarray of bool
        Pixels the model can see during this training pass.
    holdout : ndarray of int
        Indices the loss scores on this pass, drawn from outside the source mask.
    """
    if not 0 < fraction <= 1:
        raise ValueError("self_mask_fraction must be in (0, 1]")

    source_keep = np.asarray(source_keep, dtype=bool)
    if source_keep.ndim != 1:
        raise ValueError("source_keep must be a one-dimensional mask")

    eligible = np.flatnonzero(source_keep)
    if eligible.size == 0:
        raise ValueError("self-supervised training needs at least one unmasked pixel")

    count = max(1, int(eligible.size * fraction))
    random = np.random if rng is None else rng
    holdout = random.choice(eligible, size=count, replace=False)
    training_keep = source_keep.copy()
    training_keep[holdout] = False
    return training_keep, holdout
