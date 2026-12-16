"""Shared FITS conventions for COSI mission products."""

from astropy import units as u
from astropy.time import Time


def mission_time(values, header):
    """Convert mission elapsed times using the reference in a FITS extension."""
    if "MJDREF" in header:
        reference = Time(header["MJDREF"], format="mjd", scale=header["TIMESYS"].lower())
    else:
        reference = Time(header["MJDREFI"], header.get("MJDREFF", 0),
                         format="mjd", scale=header["TIMESYS"].lower())
    elapsed = (values + header.get("TIMEZERO", 0)) * u.Unit(header.get("TIMEUNIT", "s"))
    return reference + elapsed
