import numpy as np
import matplotlib.pyplot as plt


##### PLOTTING

def get_ene(data):
    """
    Computes the central energy and the half-width of each energy bin
    of a dataset (for plotting purposes)


    Parameters
    ----------
    data : histpy:Histogram
        The dataset to be plotted.

    Returns
    -------
    ene : numpy:array
        The central energy value of each bin.
    e_ene: numpy:array
        The half-width of each energy bin.

    """
    #
    binned_energy_edges = data.axes['Em'].edges.value
    #
    ene = np.array([])
    e_ene = np.array([])
    #
    for j in range(len(binned_energy_edges) - 1):
        delta_ene = (binned_energy_edges[j + 1] - binned_energy_edges[j])
        ene = np.append(ene, (binned_energy_edges[j] + 0.5 * delta_ene))
        e_ene = np.append(e_ene, 0.5 * delta_ene)
        #
    return (ene, e_ene)


def get_counts_ene(data):
    """
    Computes the counts and poissonian errors for each energy bin of dataset
    (for plotting purposes).

    Parameters
    ----------
    data : histpy:Histogram
        The dataset to be plotted.

    Returns
    -------
    cts : numpy:array
        The counts in each energy bin.
    e_cts: numpy:array
        The poissonian error for the counts in each energy bin.
    """
    cts = data.project('Em').to_dense(copy=False).contents
    e_cts = np.sqrt(cts)
    return (cts, e_cts)


def get_fit_residuals(cts, e_cts, cts_exp):
    """
     Computes the residuals, in terms of Chi-squared, of a fit.
     (for plotting purposes).

     Parameters
     ----------
     cts : numpy:array
        The counts in each energy bin.
     e_cts : numpy:array
        The poissonian errors for the counts in each energy bins.
     cts_exp : numpy:array
        The counts predicted in each energy bin by the fitted model.

     Returns
     -------
     resid : numpy:array
        The fit residuals in each energy bin: (data-model)/error
     e_resid: numpy:array
        The errors of the residuals.
     """
    #
    resid = (cts - cts_exp) / e_cts
    e_resid = np.abs((e_cts / cts) * resid)
    return (resid, e_resid)


def plot_fit(sou, cts_exp, figname):
    """
     Save a plot of the fit and fit residuals.
     (for plotting purposes).

     Parameters
     ----------
     sou : histpy:Histogram
        The dataset to be plotted.
     cts_exp : numpy:array
        The counts predicted in each energy bin by the fitted model.
     figname : str
        The name of the figure to be saved.
    """
    #
    ene, e_ene = get_ene(sou)
    cts, e_cts = get_counts_ene(sou)
    #
    resid, e_resid = get_fit_residuals(cts, e_cts, cts_exp)
    #
    cm = 1 / 2.54
    #
    fig, ax = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [0.7, 0.3]})
    fig.tight_layout()
    #
    ax[0].scatter(ene, cts, color='purple')
    ax[0].errorbar(ene, cts, xerr=e_ene, yerr=e_cts, color='purple', fmt='.', capsize=0)
    #
    ax[0].step(ene, cts_exp, where='mid', color='red', label="Best fit convolved with response plus background")
    #
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(5e1, 2e4)
    ax[0].set_ylabel("Counts")
    ax[0].legend()
    #
    #
    #
    ax[1].errorbar(ene, resid, xerr=e_ene, yerr=e_resid, color='purple', fmt='.', capsize=0)
    ax[1].errorbar(ene, resid, xerr=e_ene, yerr=e_resid, color='purple', fmt='.', capsize=0)
    ax[1].axhline(y=0, color='black')
    ax[1].set_xscale("log")
    ax[1].set_yscale("linear")
    ax[1].set_xlim(5e1, 2e4)
    ax[1].set_ylabel("Obs-Model/Err")
    ax[1].set_xlabel("Energy (keV)")
    #
    plt.savefig(figname)
    plt.close(fig)
    return ()

def plot_lightcurve(tmeds, rates, e_tmeds=None, e_rates=None, figname=None,
                    title=None, binning_method=None, time_zero=None,
                    color="purple", figsize=(8, 5)):
    """
    Plot a point source count-rate light curve with error bars and save it to file.

    Parameters
    ----------
    tmeds : array-like
        Array of central time values for each bin (unix seconds).
    rates : array-like
        Array of measured count rates in each bin (counts/s).
    e_tmeds : array-like, optional
        Array of half-durations (symmetric time errors) for each bin.
    e_rates : array-like, optional
        Array of uncertainties on the count rates.
    figname : str or pathlib.Path, optional
        Path where the figure will be saved. If None, the figure is not saved to disk.
    title : str, optional
        Title of the plot. If None, defaults to 'Point Source Light Curve'
        (including the binning method if specified).
    binning_method : str, optional
        Name of the binning strategy ('native', 'equal_size', 'min_sn').
    time_zero : float, optional
        Reference start time (unix seconds). If provided, times are plotted
        relative to this epoch (i.e. Time - time_zero) in seconds.
    color : str, optional
        Color of the data points and error bars (default: 'purple').
    figsize : tuple, optional
        Figure dimensions in inches (default: (8, 5)).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created matplotlib Figure object.
    ax : matplotlib.axes.Axes
        The created matplotlib Axes object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if time_zero is not None:
        x = np.asarray(tmeds) - time_zero
        xlabel = f"Time - {time_zero:.1f} (s)"
    else:
        x = tmeds
        xlabel = "Time (unix seconds)"

    ax.errorbar(
        x,
        rates,
        xerr=e_tmeds,
        yerr=e_rates,
        color=color,
        fmt="o",
        capsize=0,
    )

    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Total Rate in mask (counts/s)")

    if title is None:
        if binning_method is not None:
            title = f"Point Source Light Curve ({binning_method} binning)"
        else:
            title = "Point Source Light Curve"
    ax.set_title(title)

    fig.tight_layout()

    if figname is not None:
        plt.savefig(figname)
        plt.close(fig)

    return fig, ax


def plot_flux_lightcurve(tmeds, rates, e_tmeds=None, e_rates=None,
                         fls=None, e_low_fls=None, e_hi_fls=None,
                         pars_dict=None,
                         figname_flux=None, figname_pars=None,
                         binning_method=None, time_zero=None):
    """
    Plot flux light curve, count rate, and fitted parameters time series as auxiliary functions.

    Parameters
    ----------
    tmeds : array-like
        Array of central time values for each bin (unix seconds).
    rates : array-like
        Array of source expected count rates in each bin (counts/s).
    e_tmeds : array-like, optional
        Array of half-durations (symmetric time errors) for each bin.
    e_rates : array-like, optional
        Array of uncertainties on the count rates.
    fls : array-like, optional
        Array of fitted integrated fluxes [photons s^-1 cm^-2].
    e_low_fls : array-like, optional
        Array of negative flux uncertainties.
    e_hi_fls : array-like, optional
        Array of positive flux uncertainties.
    pars_dict : dict, optional
        Dictionary mapping parameter names to tuples of (values_array, errors_array).
    figname_flux : str or pathlib.Path, optional
        Path where the Flux and Rate figure will be saved.
    figname_pars : str or pathlib.Path, optional
        Path where the Free Parameters figure will be saved.
    binning_method : str, optional
        Name of the binning strategy used ('native', 'equal_size', 'min_sn').
    time_zero : float, optional
        Reference start time (unix seconds). If provided, times are plotted
        relative to this epoch (i.e. Time - time_zero) in seconds.

    Returns
    -------
    fig_flux, fig_pars : tuple of matplotlib.figure.Figure (or None)
        The created matplotlib Figure objects.
    """
    if time_zero is not None:
        x = np.asarray(tmeds) - time_zero
        xlabel = f"Time - {time_zero:.1f} (s)"
    else:
        x = tmeds
        xlabel = "Time (unix seconds)"

    fig_flux = None
    if fls is not None and len(fls) > 0:
        fig_flux, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))

        # 1. Flux Lightcurve
        yerr_fl = None
        if e_low_fls is not None and e_hi_fls is not None:
            yerr_fl = [e_low_fls, e_hi_fls]
        axs[0].errorbar(x, fls, xerr=e_tmeds, yerr=yerr_fl, fmt='o', color='navy', capsize=2)
        axs[0].set_ylabel(r"0.1 --10.0 MeV Flux ($\mathrm{ph\ s^{-1}\ cm^{-2}}$)")
        title = "Point Source Flux Light Curve"
        if binning_method:
            title += f" ({binning_method} binning)"
        axs[0].set_title(title)
        axs[0].grid(True, linestyle=":", alpha=0.6)

        # 2. Count Rate
        axs[1].errorbar(x, rates, xerr=e_tmeds, yerr=e_rates, fmt='o', color='purple', capsize=2)
        axs[1].set_xlabel(xlabel)
        axs[1].set_ylabel("Source Exp.Rate (counts/s)")
        axs[1].grid(True, linestyle=":", alpha=0.6)

        fig_flux.tight_layout()
        if figname_flux is not None:
            plt.savefig(figname_flux, dpi=150)
            plt.close(fig_flux)

    fig_pars = None
    if pars_dict and len(pars_dict) > 0:
        npar = len(pars_dict)
        fig_pars, axs_p = plt.subplots(npar, 1, sharex=True, figsize=(8, max(2.5 * npar, 4)))
        if npar == 1:
            axs_p = [axs_p]

        for i, (par_name, (vals, errs)) in enumerate(pars_dict.items()):
            short_name = par_name.split(".")[-1]
            axs_p[i].errorbar(x, vals, xerr=e_tmeds, yerr=errs, fmt='o', color='crimson', capsize=2)
            axs_p[i].set_ylabel(short_name)
            axs_p[i].grid(True, linestyle=":", alpha=0.6)
            if i == 0:
                p_title = "Fitted Free Parameters vs Time"
                if binning_method:
                    p_title += f" ({binning_method} binning)"
                axs_p[i].set_title(p_title)

        axs_p[-1].set_xlabel(xlabel)
        fig_pars.tight_layout()
        if figname_pars is not None:
            plt.savefig(figname_pars, dpi=150)
            plt.close(fig_pars)

    return fig_flux, fig_pars


