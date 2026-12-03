import logging
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)
import numpy as np
from threeML import XYLike


# ==============================================================================
# Helper functions for Light Curve extraction and binning
# ==============================================================================

def make_native_tslices(binned_data, tstart: float = None, tstop: float = None):
    """
    Generate time bin edges using the native binning of the input dataset.

    Parameters
    ----------
    binned_data : histpy.Histogram
        Input binned data containing a 'Time' axis.
    tstart : float, optional
        Lower time limit (unix seconds).
    tstop : float, optional
        Upper time limit (unix seconds).

    Returns
    -------
    tmins, tmaxs : tuple of np.ndarray
        Start and stop timestamps of each native bin.
    """
    edges = binned_data.axes['Time'].edges.value
    if tstart is not None:
        edges = edges[edges >= (tstart - 1e-6)]
    if tstop is not None:
        edges = edges[edges <= (tstop + 1e-6)]
    if len(edges) < 2:
        raise ValueError(f"Not enough native time bins between tstart={tstart} and tstop={tstop}.")
    return edges[:-1], edges[1:]


def make_eqsize_tslices(tstart: float, tstop: float, nbins: int, binned_data=None):
    """
    Generate equal-duration time bins between tstart and tstop.

    Parameters
    ----------
    tstart : float
        Start time (unix seconds).
    tstop : float
        Stop time (unix seconds).
    nbins : int
        Total number of equal-sized time bins.
    binned_data : histpy.Histogram, optional
        Input binned data containing a 'Time' axis, used to ensure each bin
        is at least as wide as the native time resolution.

    Returns
    -------
    tmins, tmaxs : tuple of np.ndarray
        Start and stop timestamps of each slice.
    """
    if nbins is None or int(nbins) < 1:
        raise ValueError("For 'equal_size' binning, 'nbins' must be an integer >= 1.")

    nbins = int(nbins)

    if binned_data is not None:
        min_dt = float(np.min(np.diff(binned_data.axes['Time'].edges.value)))
        if (tstop - tstart) / nbins < (min_dt - 1e-6):
            raise ValueError(
                f"nbins={nbins} produces bins narrower than native time resolution ({min_dt} s)."
            )

    edges = np.linspace(tstart, tstop, nbins + 1)
    return edges[:-1], edges[1:]



def make_minsn_tslices(binned_data, min_sn):
    """
    Generates variable-width time slices from a binned dataset such that each
    time bin meets a minimum signal-to-noise ratio (S/N) threshold.

    Assuming Poisson statistics (S/N = S / sqrt(S) = sqrt(S)), consecutive native
    time bins are accumulated until the total counts reach or exceed `min_sn**2`.
    Any trailing counts at the end of the dataset that do not reach the threshold
    are merged into the final bin.

    Parameters
    ----------
    binned_data : histpy.Histogram
        The input binned dataset containing a `'Time'` axis.
    min_sn : float
        Minimum required signal-to-noise ratio per time slice.

    Returns
    -------
    tmins : numpy.ndarray
        1D array of start times (left bin edges) for each time slice.
    tmaxs : numpy.ndarray
        1D array of stop times (right bin edges) for each time slice.
    """
    time_edges = binned_data.axes['Time'].edges.value
    n_edges = len(time_edges)
    # Assuming Poisson statistics, S / sqrt(S) >= min_sn is equivalent to S >= min_sn^2
    target_counts = min_sn ** 2

    tmins = []
    tmaxs = []
    start_idx = 0

    # Accumulate consecutive native time bins until the target count threshold is met
    for i in range(1, n_edges):
        data_sliced = binned_data.slice[{'Time': slice(start_idx, i)}].project('Em')
        signal = np.sum(data_sliced.to_dense(copy=False).contents)

        # Close the current time slice once the threshold is reached,
        # leaving the final native bin(s) to be handled below
        if signal >= target_counts and i < n_edges - 1:
            tmins.append(time_edges[start_idx])
            tmaxs.append(time_edges[i])
            start_idx = i

    # Close the trailing interval by extending the last valid bin to the end
    # of the dataset (or creating a single bin if the threshold was never met)
    if start_idx < n_edges - 1:
        if tmaxs:
            tmaxs[-1] = time_edges[-1]
        else:
            tmins.append(time_edges[0])
            tmaxs.append(time_edges[-1])

    return np.array(tmins, dtype=float), np.array(tmaxs, dtype=float)



