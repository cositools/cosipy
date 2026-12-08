#!/usr/bin/env python
# coding: UTF-8

"""
Build an HDF5 file loadable with FullDetectorResponse.open() out of an
UnpolarizedNFFarFieldInstrumentResponseFunction (the neural-network / flow
based response), in the *absolute* CDS format (axes NuLambda, Ei, Em, Phi,
PsiChi -- see e.g. the DRM/AXES group of a MEGAlib-derived
'...binnedimaging.imagingresponse.h5' file).

This is the FullDetectorResponse counterpart of
cosipy/response/scripts/IRFRelativeHist/relative_hist_irf_from_nf_response.py,
which instead builds the *relative*-CDS histogram expected by
IRFRelativeHistUnpolarized.

Pipeline (Monte Carlo, see "Why Monte Carlo instead of quadrature" below for
why this replaced an earlier bin-center-evaluation scheme): for every
(NuLambda, Ei) pair of a target 5D grid (NuLambda, Ei, Em, Phi, PsiChi),

  1. evaluate the NF response's total effective area (NuLambda, Ei) once
     (NFResponse.evaluate_effective_area() -- cheap, and checked against the
     nominal MEGAlib response's implied effective area to be accurate), then
  2. draw `n_samples` events from NFResponse.sample_density(), which samples
     (Em, Phi, PsiChi-direction) directly from the model's own (by
     construction, correctly normalized) conditional distribution, and
  3. histogram those samples into the (Em, Phi, PsiChi) bins of `axes`,
     scaling by tot_aeff / n_samples.

i.e. bin_content = tot_aeff(NuLambda, Ei) * (# samples landing in that bin)
/ n_samples -- the per-bin effective area (cm^2) FullDetectorResponse expects
in its COUNTS dataset (see the "Output HDF5 layout" note below). This is
essentially a Monte Carlo simulation of `n_samples` incident photons per
(NuLambda, Ei) pair, using the NF response as the generator instead of
MEGAlib -- the same philosophy MEGAlib-derived responses themselves use (see
the "Note on EFF_AREA/COUNTS" below), just with the NF model as the source of
events instead of a physics simulation.

Why Monte Carlo instead of quadrature
---------------------------------------
An earlier version of this script instead evaluated
NFResponse.evaluate_density() once at the center of every (Em, Phi, PsiChi)
bin (0-order / midpoint-rule integration, the same philosophy as
build_relative_hist_irf()) and multiplied by that bin's phase-space volume.
Two problems were found with that approach, empirically:

1. Summing `density * phase_space` over the full (Em, Phi, PsiChi) grid for
   a given (NuLambda, Ei) did not converge to 1 (as it should, since
   evaluate_effective_area() already carries the correct normalization) even
   after refining the Phi/PsiChi grid resolution by 4x+ -- i.e.
   NFResponse.evaluate_density()'s absolute scale is genuinely
   mis-normalized by a roughly slice-constant factor (tens of x were
   observed), not a discretization artifact. The root cause (presumably in
   NFResponseModels.py's density Jacobian) was not identified.
2. Independently of (1), some (Em, Phi, PsiChi) bins -- specifically the one
   containing the sharp full-absorption-like feature at Em ~ Ei -- did not
   converge reliably under grid refinement at all: sub-sampling that one bin
   with up to 200 log-spaced points still changed the integrated value by
   several percent between 100 and 200 points, with no clean monotonic
   trend. This means the feature is narrow enough that no practical amount
   of quadrature refinement was clearly safe.

Drawing Monte Carlo samples from NFResponse.sample_density() instead avoids
both problems at once: it never calls the mis-normalized evaluate_density()
at all, and it cannot "miss" an arbitrarily narrow feature the way grid
evaluation can, since samples are drawn directly from the true distribution
and land wherever the probability mass actually is. Convergence is the
ordinary Monte Carlo 1/sqrt(n_samples) (Poisson counting statistics per
bin), not a quadrature question. It is also much cheaper: `n_samples` model
calls per (NuLambda, Ei) pair, instead of nEm * nPhi * npix_psichi.

Grid size / runtime
--------------------
The bulk of the work is one call to NFResponse.sample_density() per
`grid_batch_size`-sized batch. The total number of samples drawn is

    npix * nEi * n_samples

Unlike the quadrature approach this replaced, this does *not* scale with the
output grid's Em/Phi/PsiChi resolution at all -- e.g. nside=8 (768 pixels)
for NuLambda with 10 Ei bins and n_samples=100_000 is 7.68e8 samples, versus
~1.4e10 evaluations the old quadrature approach needed for the same grid
with 10/30/768 Em/Phi/PsiChi bins. `grid_batch_size` only bounds the memory
used by one batch (as many whole (NuLambda, Ei) pairs as fit are packed into
one call, to amortize NFResponse.sample_density()'s fixed per-call
multiprocessing/IPC overhead -- see NFBase.sample_density() -- over more
rows; falls back to splitting a single pair's own n_samples across multiple
calls only if n_samples alone already exceeds grid_batch_size).

`grid_batch_size=None` (the default) picks it automatically, via
recommend_grid_batch_size(), *after* n_samples has been resolved -- sized
off the largest individual n_samples in the grid, not a fixed number. This
matters because a fixed grid_batch_size that comfortably batches several
pairs together at one samples_per_bin setting can quietly stop doing so
once samples_per_bin (and therefore the peak n_samples) is raised: fewer
pairs fit per call, so more calls are needed for the same total work, and
per-call overhead that used to be amortized over ~6-8 pairs is now spread
over far fewer -- this was found, empirically, to cut measured throughput
by several x even while GPU utilization still reported ~100% (that metric
only reflects whether *some* kernel is running, not how efficiently).

Choosing `n_samples`
---------------------
The naive "statistical noise" argument (a bin holding a fraction f of a
pair's probability has ~1/sqrt(n_samples * f) relative noise) badly
undersells how much `n_samples` actually matters here, and isn't the
dominant effect in practice. The real driver, found empirically while
validating this against a GRB fit (see the "Signal-only fit" tutorial
notebook, docs/tutorials/spectral_fits/continuum_fit/grb/
example_grb_fit_nf_response_full_detector.ipynb): if `n_samples` is small
relative to the number of (Em, Phi, PsiChi) output bins, many bins end up at
*exactly* zero purely from sampling sparsity -- e.g. n_samples=100_000
against ~230,000 bins is under 0.5 samples/bin on average. A real event
landing in such an exact-zero bin forces a likelihood that uses a
background/regularization floor (to avoid -logL = -inf) to pay a large,
avoidable penalty there (e.g. ~23 units of -logL per event for a floor of
1e-10) -- in one real test this accounted for a large fraction of a much
bigger-than-expected mismatch against an independent (MEGAlib) response for
the same source. This has nothing to do with the generic small-signal
sampling-noise argument above; it's specifically about how many bins get
*zero* samples at all, which is set by the ratio of `n_samples` to the
number of output bins, not by the absolute size of `n_samples` alone.

Because of that, `n_samples=None` (the default) picks `n_samples`
automatically from `axes` via `recommend_n_samples()`, scaling with the
number of (Em, Phi, PsiChi) bins so finer target grids get proportionally
more samples -- see that function's docstring for the exact rule and its
`samples_per_bin` knob. Pass an explicit `n_samples` to override.

Output HDF5 layout
-------------------
Full-size absolute-CDS responses are too large to hold in memory as a dense
float array (768x10x10x30x768 would be ~56 GB as float32). By default
(`in_memory=False`), build_full_detector_response() therefore writes one
HDF5 chunk -- the full (Em, Phi, PsiChi) sub-grid for one (NuLambda, Ei)
pair -- to disk as soon as it is computed, matching the "one chunk per CDS"
layout RspConverter._create_h5() uses for MEGAlib-derived responses. Peak
memory use is then independent of the grid size.

If you have enough RAM for the whole grid, pass `in_memory=True` to instead
accumulate the full response in memory and write it to the COUNTS dataset in
a single call -- this avoids the (minor) overhead of many small HDF5 writes.

Note on EFF_AREA/COUNTS: MEGAlib-derived responses store integer simulated
*counts* in COUNTS and a separate per-Ei EFF_AREA correction (cm^2 per
simulated photon) such that COUNTS * EFF_AREA (broadcast along Ei) gives the
effective area -- see RspConverter._get_eff_area_correction(). We instead
write the already-physical effective area (cm^2) directly into COUNTS as
`dtype` (float32 by default) and set EFF_AREA to all ones, so that
FullDetectorResponse's `COUNTS * EFF_AREA` reconstruction is a no-op and
recovers exactly what was written here. (Conceptually, though, COUNTS here
is still built from a Monte Carlo sample count per bin, just generated from
the NF response instead of a MEGAlib simulation -- see "Pipeline" above.)
"""

import resource
#this part is needed if you use GPUs
# Get current limits of number of files that can be opened in the terminal (soft, hard)
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
print(f"Current limits - Soft: {soft}, Hard: {hard}")

# Increase the soft limit to the maximum allowed hard limit
resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch

import astropy.units as u

import h5py as h5
import hdf5plugin

from histpy import Axes, Axis, HealpixAxis

from scoords import SpacecraftFrame

from cosipy.response.ml.NFResponse import NFResponse
from cosipy.response.RspConverter import RspConverter
from cosipy.response.FullDetectorResponse import FullDetectorResponse

logger = logging.getLogger(__name__)

_EXPECTED_LABELS = ['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi']


def _to_value(quantity_like, unit=None):
    """Like Quantity.to_value(), but also accepts plain arrays."""

    if hasattr(quantity_like, 'to_value'):
        return quantity_like.to_value(unit) if unit is not None else quantity_like.to_value(u.dimensionless_unscaled)

    return np.asarray(quantity_like, dtype=float)


def axes_from_h5_template(template_path: Union[str, Path]) -> Axes:
    """
    Load the NuLambda/Ei/Em/Phi/PsiChi axes (bin edges, healpix nside,
    units -- everything except the contents) from an existing
    FullDetectorResponse-compatible absolute-CDS HDF5 file, to reuse as the
    target grid for build_full_detector_response().

    Parameters
    ----------
    template_path : str or Path
        Path to an HDF5 file loadable with FullDetectorResponse.open(),
        with axes ['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi'] (no Pol axis).
    """

    with FullDetectorResponse.open(template_path) as response:
        if response.is_relative_cds:
            raise ValueError("template_path is a relative-CDS response; "
                             "build_full_detector_response() only supports absolute-CDS axes "
                             "['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi'].")

        axes = response.axes

    _validate_axes(axes)

    return axes


def _validate_axes(axes: Axes):
    if not np.array_equal(axes.labels, _EXPECTED_LABELS):
        raise ValueError(f"axes labels must be {_EXPECTED_LABELS}, got {list(axes.labels)}")

    for label in ('NuLambda', 'PsiChi'):
        axis = axes[label]
        if not isinstance(axis, HealpixAxis):
            raise ValueError(f"{label} axis must be a HealpixAxis")
        if not isinstance(axis.coordsys, SpacecraftFrame):
            raise ValueError(f"{label} axis must be defined in the spacecraft frame")

    for label in ('Ei', 'Em'):
        axis = axes[label]
        if axis.unit is None or not axis.unit.is_equivalent(u.keV):
            raise ValueError(f"{label} axis is expected to have units of energy.")

    phi_axis = axes['Phi']
    if phi_axis.unit is None or not phi_axis.unit.is_equivalent(u.rad):
        raise ValueError("Phi axis is expected to have units of angle.")


def _evaluate_effective_area_grid(nf_response: NFResponse,
                                  nulambda_lon_rad: np.ndarray,
                                  nulambda_colat_rad: np.ndarray,
                                  ei_centers_keV: np.ndarray,
                                  grid_batch_size: int) -> np.ndarray:
    """
    Evaluate NFResponse.evaluate_effective_area() on the full outer product
    of a set of NuLambda pixel (lon, colatitude) pairs and Ei bin centers,
    in grid_batch_size-sized chunks.

    Returns
    -------
    numpy.ndarray
        Shape (len(nulambda_lon_rad), len(ei_centers_keV)), in cm^2.
    """

    npix = len(nulambda_lon_rad)
    nEi = len(ei_centers_keV)

    ipix_grid, iei_grid = np.meshgrid(np.arange(npix), np.arange(nEi), indexing='ij')
    ipix_flat = ipix_grid.ravel()
    iei_flat = iei_grid.ravel()

    tot_aeff = np.empty(npix * nEi, dtype=float)
    for start in range(0, len(ipix_flat), grid_batch_size):
        end = min(start + grid_batch_size, len(ipix_flat))
        sl = slice(start, end)
        context = torch.stack([
            torch.as_tensor(nulambda_lon_rad[ipix_flat[sl]], dtype=torch.float32),
            torch.as_tensor(nulambda_colat_rad[ipix_flat[sl]], dtype=torch.float32),
            torch.as_tensor(ei_centers_keV[iei_flat[sl]], dtype=torch.float32),
        ], dim=1)
        tot_aeff[sl] = np.asarray(nf_response.evaluate_effective_area(context))

    return tot_aeff.reshape(npix, nEi)


def _histogram_samples(samples: np.ndarray,
                       em_edges_keV: np.ndarray,
                       phi_edges_rad: np.ndarray,
                       psichi_axis: HealpixAxis) -> np.ndarray:
    """
    Bin NFResponse.sample_density() samples (columns: Em [keV], Phi [rad],
    PsiChi lon [rad], PsiChi colat [rad]) into a flat (Em, Phi, PsiChi)
    histogram. Samples falling outside the Em/Phi bin edges are dropped
    (NFResponse.sample_density() only rejects samples outside the model's
    own trained menergy_cuts/phi_cuts, which may be wider than `axes`).

    Returns
    -------
    numpy.ndarray
        Flat (nEm * nPhi * npix_psichi,) array of counts.
    """

    nEm = len(em_edges_keV) - 1
    nPhi = len(phi_edges_rad) - 1
    npix_psichi = psichi_axis.nbins

    em_samples, phi_samples, lon_samples, colat_samples = samples.T

    iEm = np.searchsorted(em_edges_keV, em_samples, side='right') - 1
    iPhi = np.searchsorted(phi_edges_rad, phi_samples, side='right') - 1
    iPix = psichi_axis.ang2pix(colat_samples, lon_samples)

    valid = (iEm >= 0) & (iEm < nEm) & (iPhi >= 0) & (iPhi < nPhi)

    flat_idx = (iEm[valid] * nPhi + iPhi[valid]) * npix_psichi + iPix[valid]

    return np.bincount(flat_idx, minlength=nEm * nPhi * npix_psichi)


def recommend_n_samples(axes: Axes, tot_aeff: np.ndarray, samples_per_bin: int = 10,
                        min_n_samples: int = 10_000, aeff_power: float = 0.5) -> np.ndarray:
    """
    Recommend a number of Monte Carlo samples for *each* (NuLambda, Ei)
    pair of `axes`, weighted by that pair's total effective area relative
    to the grid's peak effective area -- i.e. spend more of the sampling
    budget on (NuLambda, Ei) combinations the instrument is actually
    sensitive to, and less on ones that barely matter for any analysis
    using this response, instead of a flat n_samples for every pair
    regardless of how much it matters.

    This is a source-agnostic weighting: effective area is a property of
    the instrument, not of any particular source's spectrum, so the result
    stays broadly reusable for any analysis (including full-sky use), not
    just whichever source you happened to be testing with (unlike weighting
    by a specific source's own expected counts, which would be more
    efficient for one analysis but would bias the response towards that
    source's spectral shape -- and unlike restricting the NuLambda axis to
    one observation's exposed sky pixels, which would make the file
    unusable for any other pointing).

    Rationale for the overall scale (see module docstring, "Choosing
    n_samples"): the dominant failure mode found in practice isn't generic
    small-signal sampling noise, it's (Em, Phi, PsiChi) bins landing at
    *exactly* zero because n_samples is small relative to the number of
    output bins -- which then costs a large, avoidable likelihood penalty
    wherever real data has a count in one of those bins. At the pair with
    the largest effective area, this recommends n_samples so the *average*
    number of samples per output bin is `samples_per_bin`:

        n_samples[peak pair] = samples_per_bin * nEm * nPhi * npix_psichi

    every other pair gets proportionally fewer samples (down to
    `min_n_samples`), scaled by (tot_aeff[pair] / tot_aeff.max()) **
    aeff_power.

    Why `aeff_power` (and why it defaults to 0.5, not 1.0): a full-sky grid
    can have effective area spanning several orders of magnitude across
    NuLambda (on-axis vs. occluded/far-off-axis directions), on top of its
    variation across Ei. With aeff_power=1 (pure linear weighting), a large
    fraction of pairs can end up pinned at `min_n_samples` -- and raising
    `samples_per_bin` then doesn't just scale the already-scaling pairs, it
    also pulls many of those previously-floored pairs above the floor,
    compounding into *much* worse than linear growth in total compute (a
    4x increase in samples_per_bin was found, empirically, to cost ~6.7x
    more total samples/runtime for a full-sky grid). aeff_power < 1
    compresses the dynamic range of the weighting (aeff_power=0 recovers a
    flat, unweighted allocation; aeff_power=1 recovers the original pure
    linear weighting), which keeps far fewer pairs pinned at the floor and
    makes total cost scale close to linearly with `samples_per_bin` again,
    at the cost of somewhat less aggressive concentration of samples on the
    most sensitive pairs. This is a simple, axis-size-and-sensitivity-aware
    rule of thumb, not a rigorous bound -- the true (Em, Phi, PsiChi)
    distribution is concentrated, not uniform, so some bins will still do
    notably better or worse than this average.

    Parameters
    ----------
    axes : histpy.Axes
        Target grid, labels ['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi'].
    tot_aeff : numpy.ndarray
        Shape (axes['NuLambda'].nbins, axes['Ei'].nbins) -- total effective
        area (cm^2) for each (NuLambda, Ei) pair, as returned by
        _evaluate_effective_area_grid().
    samples_per_bin : int, optional
        Target average number of samples per (Em, Phi, PsiChi) output bin,
        at the pair with the largest effective area.
    min_n_samples : int, optional
        Floor on the recommendation for any individual pair.
    aeff_power : float, optional
        Exponent applied to the normalized effective-area weight
        (tot_aeff / tot_aeff.max()). 1.0 = pure linear weighting (most
        compute-efficient, but prone to the super-linear cost-vs-
        samples_per_bin scaling described above for wide-dynamic-range
        grids); 0.0 = flat/unweighted. 0.5 (the default) is a compromise
        that still clearly favors sensitive (NuLambda, Ei) pairs while
        keeping total cost close to linear in `samples_per_bin`.

    Returns
    -------
    numpy.ndarray
        Shape (axes['NuLambda'].nbins, axes['Ei'].nbins), dtype int.
    """

    n_bins = axes['Em'].nbins * axes['Phi'].nbins * axes['PsiChi'].nbins
    n_samples_peak = samples_per_bin * n_bins

    aeff_peak = float(np.max(tot_aeff))
    if aeff_peak <= 0:
        return np.full(tot_aeff.shape, min_n_samples, dtype=int)

    weights = (np.clip(tot_aeff, 0, None) / aeff_peak) ** aeff_power

    return np.maximum(min_n_samples, np.round(n_samples_peak * weights)).astype(int)


def recommend_grid_batch_size(n_samples: np.ndarray, pairs_per_batch: int = 8) -> int:
    """
    Recommend a `grid_batch_size` for build_full_detector_response()'s
    sample-drawing step, given an already-resolved per-pair `n_samples`
    array (see recommend_n_samples()), sized so that even the *largest*
    individual pair's n_samples still leaves room for several whole
    (NuLambda, Ei) pairs to batch together into one NFResponse.
    sample_density() call (see module docstring, "Grid size / runtime",
    and "Choosing n_samples" -- this is the thing that needs to scale with
    the peak n_samples, not stay fixed, to keep GPU utilization high).

    Empirically, a fixed `grid_batch_size` that was comfortably larger than
    the peak n_samples at one `samples_per_bin` setting became a bottleneck
    once `samples_per_bin` was raised and the peak n_samples grew with it:
    `grid_batch_size` only barely exceeding the new peak meant just 1-2
    pairs could batch together (down from ~6-8 before), and -- even though
    GPU utilization still reported ~100% throughout, since that metric only
    reflects "some kernel is running", not how efficiently -- measured
    throughput (samples/s) dropped by several x. Raising `grid_batch_size`
    to restore a similar pairs-per-call ratio recovered most of the lost
    throughput.

    Parameters
    ----------
    n_samples : numpy.ndarray
        Shape (npix_nu, nEi), as returned by recommend_n_samples() (or
        whatever array you're about to pass as build_full_detector_
        response()'s n_samples argument).
    pairs_per_batch : int, optional
        Target number of (NuLambda, Ei) pairs, at the *largest* individual
        n_samples in the grid, to batch together into one call. 8 is
        comfortably above the ~6.5 that was found empirically to restore
        full throughput; the memory cost of going higher is trivial (a
        float32 context/source tensor is a few tens of bytes per row), so
        there's little reason to tune this down unless you hit an actual
        memory limit.

    Returns
    -------
    int
    """

    return int(pairs_per_batch) * int(np.max(n_samples))


def _iter_response_chunks(nf_response: NFResponse,
                          axes: Axes,
                          tot_aeff: np.ndarray,
                          n_samples: np.ndarray,
                          grid_batch_size: int,
                          dtype,
                          show_progress: bool):
    """
    Yield (ipix_nulambda, iEi, chunk) for every (NuLambda, Ei) pair of
    `axes`, where `chunk` (shape (nEm, nPhi, npix_psichi)) is the per-bin
    effective area (cm^2, as `dtype`) built from `n_samples[ipix, iEi]`
    Monte Carlo samples for that pair -- i.e. exactly one "good chunk" of
    the output COUNTS dataset (see module docstring, "Pipeline").

    `n_samples` can now vary per (NuLambda, Ei) pair (see
    recommend_n_samples()), unlike earlier versions of this function which
    took a single scalar shared by every pair.

    Even though a "chunk" (one yielded item) is always exactly one
    (NuLambda, Ei) pair's worth of data, the calls to
    NFResponse.sample_density() underneath are not restricted to one pair at
    a time: as many consecutive pairs as fit (by their individual, possibly
    different, n_samples) are batched into a single `grid_batch_size`-sized
    call, to amortize sample_density()'s fixed per-call multiprocessing/IPC
    overhead over as much GPU work as possible. A pair whose own n_samples
    already exceeds grid_batch_size instead has its samples drawn across
    multiple calls on its own.

    Parameters
    ----------
    tot_aeff : numpy.ndarray
        Shape (npix_nu, nEi), as returned by _evaluate_effective_area_grid()
        -- passed in rather than recomputed here so callers that also need
        it (e.g. to resolve n_samples via recommend_n_samples()) only pay
        for it once.
    n_samples : numpy.ndarray
        Shape (npix_nu, nEi), number of Monte Carlo samples to draw for
        each (NuLambda, Ei) pair.
    """

    nulambda_axis, ei_axis, em_axis, phi_axis, psichi_axis = (axes[label] for label in _EXPECTED_LABELS)

    npix_nu = nulambda_axis.nbins
    nEi = ei_axis.nbins
    nEm = em_axis.nbins
    nPhi = phi_axis.nbins
    npix_psichi = psichi_axis.nbins

    # Photon directions (spacecraft frame) for every NuLambda pixel, and
    # their (lon, colatitude) in radians -- colatitude because that is the
    # convention UnpolarizedNFFarFieldInstrumentResponseFunction._get_context
    # / ._get_source use internally (lat -> -lat + pi/2).
    nulambda_dir = nulambda_axis.pix2skycoord(np.arange(npix_nu))
    nulambda_lon_rad = nulambda_dir.lon.rad
    nulambda_colat_rad = np.pi / 2 - np.clip(nulambda_dir.lat.rad, -np.pi / 2, np.pi / 2)

    ei_centers_keV = _to_value(ei_axis.centers, u.keV)
    em_edges_keV = _to_value(em_axis.edges, u.keV)
    phi_edges_rad = _to_value(phi_axis.edges, u.rad)

    out_shape = (nEm, nPhi, npix_psichi)

    pairs = [(ipix, iEi) for ipix in range(npix_nu) for iEi in range(nEi)]
    npairs = len(pairs)
    pair_n_samples = np.array([int(n_samples[ipix, iEi]) for ipix, iEi in pairs])

    logger.info(f"Drawing {int(pair_n_samples.sum()):.4g} total Monte Carlo samples across "
               f"{npairs} (NuLambda, Ei) pairs (n_samples ranges {pair_n_samples.min()} - "
               f"{pair_n_samples.max()} per pair).")

    if show_progress:
        from tqdm.auto import tqdm
        # Tracked by samples drawn, not chunks (NuLambda, Ei) pairs completed:
        # n_samples can vary by orders of magnitude between pairs (see
        # recommend_n_samples()), so a chunk-counting progress bar gives a
        # badly misleading ETA -- its rate estimate is skewed by whatever
        # mix of cheap/expensive chunks happened to be processed so far,
        # not actual work remaining.
        progress = tqdm(total=int(pair_n_samples.sum()), desc="Filling FullDetectorResponse",
                        unit="sample", unit_scale=True)
    else:
        progress = None

    batch_start = 0
    while batch_start < npairs:
        if pair_n_samples[batch_start] > grid_batch_size:
            # This single pair's samples alone don't fit in one call --
            # draw them across multiple calls on their own.
            ipix, iEi = pairs[batch_start]
            this_n = int(pair_n_samples[batch_start])
            counts = np.zeros(nEm * nPhi * npix_psichi, dtype=np.int64)

            for start in range(0, this_n, grid_batch_size):
                end = min(start + grid_batch_size, this_n)
                n = end - start

                context = torch.stack([
                    torch.full((n,), float(nulambda_lon_rad[ipix]), dtype=torch.float32),
                    torch.full((n,), float(nulambda_colat_rad[ipix]), dtype=torch.float32),
                    torch.full((n,), float(ei_centers_keV[iEi]), dtype=torch.float32),
                ], dim=1)

                samples = np.asarray(nf_response.sample_density(context))
                counts += _histogram_samples(samples, em_edges_keV, phi_edges_rad, psichi_axis)

            chunk = (tot_aeff[ipix, iEi] / this_n) * counts.reshape(out_shape)

            if progress is not None:
                progress.update(this_n)
            yield ipix, iEi, chunk.astype(dtype, copy=False)

            batch_start += 1
            continue

        # Pack as many consecutive pairs as fit within grid_batch_size,
        # by their cumulative (possibly unequal) n_samples -- always at
        # least the one pair we already confirmed fits on its own above.
        batch_end = batch_start
        cum = 0
        while batch_end < npairs:
            next_n = int(pair_n_samples[batch_end])
            if next_n > grid_batch_size:
                break
            if batch_end > batch_start and cum + next_n > grid_batch_size:
                break
            cum += next_n
            batch_end += 1

        batch_pairs = pairs[batch_start:batch_end]
        batch_n_samples = pair_n_samples[batch_start:batch_end]
        n_batch_pairs = len(batch_pairs)

        # Combine n_batch_pairs whole (NuLambda, Ei) pairs into a single
        # sample_density() call -- context is constant within each pair's
        # (now possibly differently-sized) block of rows.
        ipix_batch = np.fromiter((p[0] for p in batch_pairs), dtype=int, count=n_batch_pairs)
        iEi_batch = np.fromiter((p[1] for p in batch_pairs), dtype=int, count=n_batch_pairs)

        context = torch.stack([
            torch.as_tensor(np.repeat(nulambda_lon_rad[ipix_batch], batch_n_samples), dtype=torch.float32),
            torch.as_tensor(np.repeat(nulambda_colat_rad[ipix_batch], batch_n_samples), dtype=torch.float32),
            torch.as_tensor(np.repeat(ei_centers_keV[iEi_batch], batch_n_samples), dtype=torch.float32),
        ], dim=1)

        samples = np.asarray(nf_response.sample_density(context))

        offsets = np.concatenate([[0], np.cumsum(batch_n_samples)])

        for k, (ipix, iEi) in enumerate(batch_pairs):
            sl = slice(int(offsets[k]), int(offsets[k + 1]))
            counts = _histogram_samples(samples[sl], em_edges_keV, phi_edges_rad, psichi_axis)
            chunk = (tot_aeff[ipix, iEi] / batch_n_samples[k]) * counts.reshape(out_shape)

            if progress is not None:
                progress.update(int(batch_n_samples[k]))
            yield ipix, iEi, chunk.astype(dtype, copy=False)

        batch_start = batch_end

    if progress is not None:
        progress.close()


def _create_h5(axes: Axes, output_path: Path, overwrite: bool, compress: bool, dtype) -> "tuple[h5.File, h5.Dataset]":
    """
    Create the HDF5 skeleton expected by FullDetectorResponse.open() --
    everything except the contents of COUNTS -- and return the open file
    and the (empty) COUNTS dataset for the caller to fill in. Mirrors
    RspConverter._create_h5(), except there are no MEGAlib headers to
    preserve and COUNTS already holds the physical effective area (see
    module docstring).
    """

    if output_path.exists() and not overwrite:
        raise RuntimeError(f"Not overwriting existing HDF5 file {output_path}")

    f = h5.File(output_path, mode="w")

    drm = f.create_group('DRM')
    drm.attrs['VERSION'] = FullDetectorResponse.rsp_version
    drm.attrs['UNIT'] = 'cm2'
    drm.attrs['SPARSE'] = False

    # no MEGAlib headers to preserve -- record an empty HEADERS group /
    # HEADER_ORDER so FullDetectorResponse.headers still works.
    drm.create_group('HEADERS')
    drm.attrs['HEADER_ORDER'] = np.array([], dtype=int)

    axes_group = drm.create_group('AXES')
    axes.write(axes_group)

    axes_desc_group = drm.create_group('AXIS_DESCRIPTIONS')
    for label in axes.labels:
        axes_desc_group.attrs[label] = RspConverter.axis_description[label]

    # COUNTS already holds the physical effective area (cm^2); EFF_AREA is
    # a no-op correction so that FullDetectorResponse's COUNTS * EFF_AREA
    # reconstruction recovers it unchanged.
    eff_area = np.ones(axes['Ei'].nbins, dtype=np.float32)
    drm.create_dataset('EFF_AREA', data=eff_area, track_times=False)

    # One HDF5 chunk per (NuLambda, Ei) pair, matching RspConverter's
    # "good chunks" scheme.
    chunk_shape = (1, 1) + axes.shape[2:]
    compression = hdf5plugin.Bitshuffle() if compress else None

    ds = drm.create_dataset('COUNTS',
                            axes.shape,
                            dtype=dtype,
                            chunks=chunk_shape,
                            compression=compression,
                            track_times=False)

    return f, ds


def build_full_detector_response(nf_response: NFResponse,
                                 axes: Axes,
                                 output_path: Union[str, Path],
                                 devices: Optional[List] = ("cpu",),
                                 n_samples: Optional[int] = None,
                                 samples_per_bin: int = 10,
                                 aeff_power: float = 0.5,
                                 grid_batch_size: Optional[int] = None,
                                 pairs_per_batch: int = 8,
                                 dtype=np.float32,
                                 overwrite: bool = False,
                                 compress: bool = True,
                                 in_memory: bool = False,
                                 show_progress: bool = True) -> Path:
    """
    Build a FullDetectorResponse-compatible HDF5 file (absolute-CDS
    layout) from an UnpolarizedNFFarFieldInstrumentResponseFunction, by
    drawing `n_samples` Monte Carlo events per (NuLambda, Ei) pair from
    NFResponse.sample_density() and histogramming them into the (Em, Phi,
    PsiChi) bins of `axes`. See module docstring, in particular "Why Monte
    Carlo instead of quadrature" and "Choosing n_samples".

    Parameters
    ----------
    nf_response : NFResponse
        Must be unpolarized (nf_response.is_polarized == False).
    axes : histpy.Axes
        Target 5D grid, labels ['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi'].
        See axes_from_h5_template() to reuse an existing file's binning,
        or build one by hand (NuLambda and PsiChi must be HealpixAxis in
        the spacecraft frame).
    output_path : str or Path
        Where to write the resulting HDF5 file (loadable with
        FullDetectorResponse.open(output_path)).
    devices : list, optional
        Passed to NFResponse.init_compute_pool(). Defaults to a single CPU
        worker; pass e.g. ["cuda:0"] or [0, 1] to use GPU(s) instead.
    n_samples : int, numpy.ndarray, or None, optional
        Number of Monte Carlo events drawn from NFResponse.sample_density()
        for each (NuLambda, Ei) pair. If None (the default), this is
        computed automatically, *per pair*, via recommend_n_samples(axes,
        tot_aeff, samples_per_bin) -- weighted by each pair's effective
        area, so (NuLambda, Ei) combinations the instrument is more
        sensitive to get proportionally more samples than ones that barely
        matter for any analysis using this response (a source-agnostic
        weighting -- see recommend_n_samples() docstring). Pass a single
        int to use the same n_samples for every pair instead, or an array
        of shape (axes['NuLambda'].nbins, axes['Ei'].nbins) for full manual
        control. See module docstring, "Choosing n_samples", for why this
        matters far more than it would for a generic Monte Carlo noise
        argument.
    samples_per_bin : int, optional
        Only used when `n_samples` is None -- passed through to
        recommend_n_samples() as the target average samples per output bin
        at the pair with the largest effective area.
    aeff_power : float, optional
        Only used when `n_samples` is None -- passed through to
        recommend_n_samples() as the exponent on the normalized
        effective-area weighting. See that function's docstring for why
        the default (0.5, not 1.0) matters a lot for full-sky grids.
    grid_batch_size : int or None, optional
        Upper bound on the number of (NuLambda, Ei, sample) combinations
        drawn from the NF response in one call -- as many whole (NuLambda,
        Ei) pairs as fit are batched into each call (see module docstring,
        "Grid size / runtime"). This only bounds memory use. It is
        unrelated to nf_response's own area_batch_size/density_batch_size.
        Larger values amortize sample_density()'s per-call
        multiprocessing/IPC overhead over more rows, which matters a lot
        for keeping a GPU busy. If None (the default), this is computed
        automatically, *after* n_samples is resolved, via
        recommend_grid_batch_size(n_samples_arr, pairs_per_batch) -- i.e.
        it scales with the largest individual n_samples in the grid, so it
        doesn't silently become a bottleneck if you raise samples_per_bin
        (or pass a larger explicit n_samples) later -- see that function's
        docstring for why a *fixed* grid_batch_size that used to be plenty
        can quietly tank throughput once the peak n_samples grows past it,
        even while GPU utilization still reports ~100%.
    pairs_per_batch : int, optional
        Only used when `grid_batch_size` is None -- passed through to
        recommend_grid_batch_size() as the target number of (NuLambda, Ei)
        pairs, at the largest individual n_samples, to batch into one call.
    dtype : numpy dtype, optional
        dtype of the output COUNTS dataset.
    overwrite : bool, optional
        If True, overwrite `output_path` if it already exists.
    compress : bool, optional
        If True, compress the COUNTS dataset (bitshuffle), as MEGAlib-
        derived responses do.
    in_memory : bool, optional
        If False (default), stream each (NuLambda, Ei) chunk straight to
        disk as soon as it is computed, so peak memory use is independent
        of the grid size -- recommended for large grids. If True, instead
        accumulate the full response in memory and write it to the
        COUNTS dataset in a single call; only use this if you have enough
        RAM for the whole (NuLambda, Ei, Em, Phi, PsiChi) grid as `dtype`.
    show_progress : bool, optional
        Print a progress bar over the (NuLambda, Ei)-chunk loop.

    Returns
    -------
    Path
        `output_path`, for convenience.
    """

    if nf_response.is_polarized:
        raise ValueError("nf_response is polarized; build_full_detector_response() only supports "
                         "unpolarized NF responses (see UnpolarizedNFFarFieldInstrumentResponseFunction).")

    _validate_axes(axes)

    npix_nu = axes['NuLambda'].nbins
    nEi = axes['Ei'].nbins

    output_path = Path(output_path)

    f, ds = _create_h5(axes, output_path, overwrite, compress, dtype)

    try:
        nf_response.init_compute_pool(list(devices))
        try:
            # Effective area is needed regardless of how n_samples is
            # resolved below (as the trusted overall scale for every
            # chunk -- see module docstring, "Pipeline"), so it's computed
            # once here and passed through, rather than recomputed inside
            # _iter_response_chunks().
            nulambda_dir = axes['NuLambda'].pix2skycoord(np.arange(npix_nu))
            nulambda_lon_rad = nulambda_dir.lon.rad
            nulambda_colat_rad = np.pi / 2 - np.clip(nulambda_dir.lat.rad, -np.pi / 2, np.pi / 2)
            ei_centers_keV = _to_value(axes['Ei'].centers, u.keV)

            # The effective-area evaluation itself is cheap regardless (just
            # npix_nu * nEi evaluations -- e.g. 7680 for a typical grid), so
            # it doesn't need the same careful batch sizing the much bigger
            # sample-drawing step below does; fall back to a generic size
            # for it specifically when grid_batch_size wasn't given.
            tot_aeff = _evaluate_effective_area_grid(
                nf_response, nulambda_lon_rad, nulambda_colat_rad, ei_centers_keV,
                grid_batch_size if grid_batch_size is not None else 1_000_000)

            if n_samples is None:
                n_samples_arr = recommend_n_samples(
                    axes, tot_aeff, samples_per_bin=samples_per_bin, aeff_power=aeff_power)
                logger.info(f"n_samples not given; using an effective-area-weighted allocation "
                           f"(samples_per_bin={samples_per_bin}, aeff_power={aeff_power}): ranges "
                           f"{n_samples_arr.min()} - {n_samples_arr.max()} per pair, "
                           f"{int(n_samples_arr.sum()):.4g} total")
            elif np.isscalar(n_samples):
                n_samples_arr = np.full((npix_nu, nEi), int(n_samples), dtype=int)
            else:
                n_samples_arr = np.asarray(n_samples, dtype=int)
                if n_samples_arr.shape != (npix_nu, nEi):
                    raise ValueError(f"n_samples array must have shape {(npix_nu, nEi)} "
                                     f"(NuLambda.nbins, Ei.nbins), got {n_samples_arr.shape}")

            if grid_batch_size is None:
                resolved_grid_batch_size = recommend_grid_batch_size(
                    n_samples_arr, pairs_per_batch=pairs_per_batch)
                logger.info(f"grid_batch_size not given; using {resolved_grid_batch_size:.4g} "
                           f"(pairs_per_batch={pairs_per_batch} x peak n_samples="
                           f"{int(n_samples_arr.max()):.4g})")
            else:
                resolved_grid_batch_size = grid_batch_size

            chunks = _iter_response_chunks(
                nf_response, axes, tot_aeff, n_samples_arr, resolved_grid_batch_size, dtype, show_progress)

            if in_memory:
                contents = np.empty(axes.shape, dtype=dtype)
                for ipix, iEi, chunk in chunks:
                    contents[ipix, iEi] = chunk
                ds[...] = contents
            else:
                for ipix, iEi, chunk in chunks:
                    ds[ipix, iEi] = chunk
        finally:
            nf_response.shutdown_compute_pool()
    finally:
        f.close()

    return output_path


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    from cosipy.util import fetch_wasabi_file

    data_path = Path("./")

    # NF response
    nf_response_path = data_path / "unpolarized_nfresponse_v1-01.pt"
    fetch_wasabi_file('COSI-SMEX/DC4/Data/Responses/unpolarized_nfresponse_v1-01.pt',
                      output=str(nf_response_path),
                      checksum='bf2d0c16eac5954fb56489480c2602ca')

    nf_response = NFResponse(
        path_to_model=nf_response_path,
        area_batch_size=300_000,
        density_batch_size=100_000,
        devices=["cpu"],
        area_compile_mode=None,
        density_compile_mode=None,
        show_progress=True)

    # --- Option A: reuse the axes of an existing absolute-CDS response file ---
    template_path = data_path / "ResponseContinuum.o3.e100_10000.b10log.s10396905069491.m2284.filtered.nonsparse.binnedimaging.imagingresponse.h5"
    axes = axes_from_h5_template(template_path)

    # --- Option B: build a custom (typically coarser) grid instead ---
    # import astropy.units as u
    # from histpy import Axis, Axes, HealpixAxis
    # from scoords import SpacecraftFrame
    #
    # axes = Axes([
    #     HealpixAxis(nside=8, scheme='ring', coordsys=SpacecraftFrame(), label='NuLambda'),
    #     Axis(np.geomspace(100, 10000, 11) * u.keV, label='Ei', scale='log'),
    #     Axis(np.geomspace(100, 10000, 11) * u.keV, label='Em', scale='log'),
    #     Axis(np.linspace(0, 180, 31) * u.deg, label='Phi'),
    #     HealpixAxis(nside=8, scheme='ring', coordsys=SpacecraftFrame(), label='PsiChi'),
    # ])

    output_path = data_path / "full_detector_response_from_nf_response.h5"

    output_path = build_full_detector_response(
        nf_response,
        axes,
        output_path=output_path,
        devices=["cpu"],
        # n_samples left as None: computed automatically from axes via
        # recommend_n_samples() -- pass samples_per_bin=... to tune it, or
        # n_samples=... directly to override.
        # grid_batch_size left as None too: computed automatically from the
        # resolved n_samples via recommend_grid_batch_size() -- pass
        # pairs_per_batch=... to tune it, or grid_batch_size=... to override.
        # in_memory=True,  # uncomment if you have enough RAM for the whole grid
        overwrite=True)

    print(f"Wrote {output_path}")

    # Sanity check: load it back and compare the total effective area
    # against the NF response directly.
    from astropy.coordinates import SkyCoord

    with FullDetectorResponse.open(output_path) as response:
        coord = SkyCoord(lon=10 * u.deg, lat=20 * u.deg, frame=SpacecraftFrame())
        drm = response.get_interp_response(coord)
        aeff_hist = drm.get_spectral_response().get_effective_area()
        print("Effective area (hist):", aeff_hist)

    nf_response.init_compute_pool(["cpu"])
    context = torch.tensor([[np.deg2rad(10), np.pi / 2 - np.deg2rad(20), 500.]], dtype=torch.float32)
    print("Effective area (NF):  ", np.asarray(nf_response.evaluate_effective_area(context)))
    nf_response.shutdown_compute_pool()
