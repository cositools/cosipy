###
### Test integration code for assorted Astromodels spectral functions
###

import numpy as np
import pytest

from astromodels import (
    Constant,
    Line,
    Quadratic,
    Cubic,
    Quartic,
    Band,
    Band_grbm,
    Powerlaw,
    Cutoff_powerlaw,
    Super_cutoff_powerlaw,
    Gaussian,
    DiracDelta,
    StepFunction,
    StepFunctionUpper,
    GenericFunction,
)

from cosipy.threeml.custom_functions import Band_Eflux
from cosipy.threeml import BinnedSED

from cosipy.response.integrals import get_integral_values


def test_integrate():

    x = np.geomspace(10, 10000, num=11)

    ## Constant
    const = Constant(k=1e-1)
    v     = get_integral_values(const, x)
    v_q   = get_integral_values(const, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Line
    line = Line(a=1e-1, b=4e-5)
    v    = get_integral_values(line, x)
    v_q  = get_integral_values(line, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Quadratic
    quad = Quadratic(a=1e-1, b=4e-5, c=1e-9)
    v    = get_integral_values(quad, x)
    v_q  = get_integral_values(quad, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Cubic
    cubic = Cubic(a=1e-1, b=4e-5, c=1e-9, d=4e-13)
    v    = get_integral_values(cubic, x)
    v_q  = get_integral_values(cubic, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Quartic
    quartic = Quartic(a=1e-1, b=4e-5, c=1e-9, d=4e-13, e=1e-17)
    v    = get_integral_values(quartic, x)
    v_q  = get_integral_values(quartic, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Test generic function integration (falls back to adaptive
    ## quadrature)
    gen = GenericFunction()
    gen.set_function(lambda x: 1e-1) # like Constant()
    v = get_integral_values(gen, x)
    v0 = get_integral_values(const, x)
    assert np.allclose(v, v0)

    ## Powerlaw
    pl = Powerlaw(index=-1, piv=100., K=400.)
    v   = get_integral_values(pl, x)
    v_q = get_integral_values(pl, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Cutoff_powerlaw

    # test all three possible branches based on value of index
    # (> -1, negative integer, non-integer < -1)
    pl = Cutoff_powerlaw(index=-2.53, piv=100., xc = 400., K=10.)
    v   = get_integral_values(pl, x)
    v_q = get_integral_values(pl, x, force_quad=True)
    assert np.allclose(v, v_q)

    pl = Cutoff_powerlaw(index=-2.0, piv=100., xc = 400., K=10.)
    v   = get_integral_values(pl, x)
    v_q = get_integral_values(pl, x, force_quad=True)
    assert np.allclose(v, v_q)

    pl = Cutoff_powerlaw(index=-0.9, piv=100., xc = 400., K=10.)
    v   = get_integral_values(pl, x)
    v_q = get_integral_values(pl, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Band

    # test all three possible branches based on value of cutoff
    # (less than all of x, greater than all of x, in the middle)
    bs = Band(alpha=-0.5, beta=-2.53, piv=100, xp=500, K=10)
    v   = get_integral_values(bs, x)
    v_q = get_integral_values(bs, x, force_quad=True)
    assert np.allclose(v, v_q)

    bs = Band(alpha=-0.5, beta=-2.53, piv=100, xp=10, K=10)
    bs.xp.min_value = 5.
    bs.xp.value = 5.
    v   = get_integral_values(bs, x)
    v_q = get_integral_values(bs, x, force_quad=True)
    assert np.allclose(v, v_q)

    bs = Band(alpha=-0.5, beta=-2.53, piv=100, xp=50000, K=10)
    v   = get_integral_values(bs, x)
    v_q = get_integral_values(bs, x, force_quad=True)
    assert np.allclose(v, v_q)

    # test cutoff falling right on bin boundary, as opposed
    # to between two boundaries
    x_simple = np.array([10, 100, 1000, 10000])
    bs = Band(alpha=-1, beta=-2, piv=100, xp=1000, K=10)
    v   = get_integral_values(bs, x_simple)
    v_q = get_integral_values(bs, x_simple, force_quad=True)
    assert np.allclose(v, v_q)

    ## Band_grbm (NOT THE SAME AS Band!)
    bs = Band_grbm(alpha=-0.5, beta=-2.53, piv=100, xc=500, K=10)
    v   = get_integral_values(bs, x)
    v_q = get_integral_values(bs, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Band_Eflux
    bs = Band_Eflux(a=100, b=600, alpha=-0.5, beta=-2.53, E0=500, K=10)
    v   = get_integral_values(bs, x)
    v_q = get_integral_values(bs, x, force_quad=True)
    assert np.allclose(v, v_q)

    ## Gaussian

    x = np.linspace(-10,10,num=21)
    g = Gaussian(mu=1.1, sigma=2.3, F=2.)
    v   = get_integral_values(g, x)
    v_q = get_integral_values(g, x, force_quad=True)
    assert np.allclose(v, v_q)

    ################################################################

    # These need to be compared to an explicit result, as they can't
    # be numerically integrated accurately

    x = np.arange(-10, 11, dtype=np.float64)

    ## StepFunction
    step = StepFunction(upper_bound=5, lower_bound=-5, value=3)
    v = get_integral_values(step, x)
    v0 = [0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    step = StepFunction(upper_bound=5.5, lower_bound=-5.5, value=3)
    v = get_integral_values(step, x)
    v0 = [0, 0, 0, 0, 1.5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1.5, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    v = get_integral_values(step, x, force_quad=True) # ignored for Step
    assert np.allclose(v, v0)

    ## StepFunctionUpper
    step = StepFunctionUpper(upper_bound=5, lower_bound=-5, value=3)
    v = get_integral_values(step, x)
    v0 = [0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    step = StepFunction(upper_bound=5.5, lower_bound=-5.5, value=3)
    v = get_integral_values(step, x)
    v0 = [0, 0, 0, 0, 1.5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1.5, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    v = get_integral_values(step, x, force_quad=True) # ignored for StepUpper
    assert np.allclose(v, v0)

    ## DiracDelta
    delta = DiracDelta(value=3, zero_point=1.5)
    v = get_integral_values(delta, x)
    v0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    delta = DiracDelta(value=3, zero_point=1)
    v = get_integral_values(delta, x)
    v0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0]
    assert np.allclose(v, v0)

    v = get_integral_values(delta, x, force_quad=True) # ignored for Delta
    assert np.allclose(v, v0)


def test_super_cutoff_powerlaw_integral():
    spectrum = Super_cutoff_powerlaw()
    spectrum.K.value = 1e-6
    spectrum.piv.value = 1000.0
    spectrum.index.value = 0.3
    spectrum.xc.value = 900.0
    spectrum.gamma.value = 1.1

    x = np.geomspace(100.0, 10000.0, 13)

    v = get_integral_values(spectrum, x)
    v_q = get_integral_values(spectrum, x, force_quad=True)

    assert np.allclose(v, v_q, rtol=1e-8, atol=1e-14)


def test_binned_sed_integral():
    from types import SimpleNamespace
    import astropy.units as u

    x = np.geomspace(100.0, 10000.0, 7)
    response = SimpleNamespace(
        axes={
            "Ei": SimpleNamespace(
                edges=x * u.keV,
                nbins=len(x) - 1,
            )
        }
    )

    spectrum = BinnedSED.from_response(
        response,
        initial_fluxes=1e-6 * np.arange(1, len(x)),
    )

    v = get_integral_values(spectrum, x)
    v_q = get_integral_values(spectrum, x, force_quad=True)

    assert np.allclose(v, v_q, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("index", [0., 1., 2.])
def test_cutoff_powerlaw_nonnegative_integer_index(index):
    from scipy.integrate import quad

    edges = np.geomspace(100., 10000., 11)
    spectrum = Cutoff_powerlaw(K=2e-5, piv=200., index=index, xc=400.)
    expected = [quad(lambda energy: 2e-5 * (energy / 200.)**index * np.exp(-energy / 400.),
                     lo, hi, epsabs=1e-16, epsrel=1e-12)[0]
                for lo, hi in zip(edges[:-1], edges[1:])]
    np.testing.assert_allclose(get_integral_values(spectrum, edges), expected,
                               rtol=1e-10, atol=1e-16)


def test_additive_spectrum_retains_narrow_line():
    edges = np.array([100., 400., 630., 1000.])
    continuum = Powerlaw(K=2e-5, piv=100., index=-2.)
    line = Gaussian(F=.007, mu=511., sigma=.001)
    # Integrate E^-2 explicitly; the narrow line is entirely in the middle bin.
    expected = 2e-5 * 100.**2 * (1. / edges[:-1] - 1. / edges[1:])
    expected[1] += .007
    np.testing.assert_allclose(get_integral_values(continuum + line, edges), expected,
                               rtol=1e-13, atol=0.)


@pytest.mark.parametrize("scalar_first", [False, True])
def test_additive_constant_and_nested_spectra(scalar_first):
    edges = np.array([100., 400., 630., 1000.])
    continuum = Powerlaw(K=2e-5, piv=100., index=-2.)
    line = Gaussian(F=.007, mu=511., sigma=.001)
    composite = continuum + line
    composite = 2. + composite if scalar_first else composite + 2.
    expected = 2. * np.diff(edges) + 2e-5 * 100.**2 * (1. / edges[:-1] - 1. / edges[1:])
    expected[1] += .007
    np.testing.assert_allclose(get_integral_values(composite, edges), expected,
                               rtol=1e-13, atol=0.)
