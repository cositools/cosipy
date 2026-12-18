"""Axis metadata for HEASARC binned responses."""

import numpy as np
from histpy import Axes, Axis, HealpixAxis
from scoords import SpacecraftFrame


def response_axes(hdus, expected_frame):
    """Read the axis tables in NumPy order, reversing the FITS image order."""
    image = hdus[0]
    header = image.header
    if header.get('HDUCLAS2') != 'RSP_MATRIX':
        raise ValueError("Expected a HEASARC binned response FITS image")

    axes = []
    for index in range(header['NAXIS'], 0, -1):
        label = header[f'CTYPE{index}']
        table = hdus[label]
        metadata = table.header
        if 'NSIDE' in metadata:
            frame_name = metadata['COORDSYS'].lower()
            if frame_name != expected_frame:
                raise ValueError(f"{label} is in {frame_name} coordinates; expected {expected_frame}")
            frame = SpacecraftFrame() if frame_name == 'spacecraftframe' else frame_name
            axis = HealpixAxis(nside=metadata['NSIDE'], scheme=metadata['ORDERING'].lower(),
                               coordsys=frame, label=label)
        else:
            edges = np.asarray(table.data['EDGES'], dtype=float)
            axis = Axis(edges, label=label, unit=table.columns['EDGES'].unit,
                        scale=metadata['SCALE'].lower())
        axes.append(axis)

    axes = Axes(axes, copy_axes=False)
    if axes.labels[0] != 'NuLambda' or tuple(axes.nbins) != image.shape:
        raise ValueError("The response axis tables do not match the FITS image")
    return axes
