#!/usr/bin/env python3
"""Count how many HEALPix hops separate the masked Crab cells from visible data."""

import argparse
from collections import deque
from pathlib import Path

import healpy as hp
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp

from crab_benchmark import INPUT_DIR, containment_fraction, verified_input


def distance_to_visible(keep, neighbors):
    """Find the nearest visible cell in graph hops. Use -1 if there is no path."""
    distance = np.full(keep.size, -1, dtype=int)
    queue = deque(np.flatnonzero(keep).tolist())
    distance[keep] = 0
    while queue:
        pixel = queue.popleft()
        for neighbor in neighbors[pixel]:
            if neighbor >= 0 and distance[neighbor] < 0:
                distance[neighbor] = distance[pixel] + 1
                queue.append(int(neighbor))
    return distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    args = parser.parse_args()
    try:
        response_path, _ = verified_input(args.input_dir, "psr")
    except ValueError as error:
        parser.error(str(error))

    histogram, response = ContinuumEstimationInterp.load_projected_psr(str(response_path))
    keep = ContinuumEstimationInterp.mask_from_cumdist_vectorized(response, args.containment) == 1
    axis = histogram.axes["PsiChi"]
    pixels = np.arange(hp.nside2npix(axis.nside))
    neighbors = hp.get_all_neighbours(axis.nside, pixels, nest=axis.scheme == "NESTED").T
    distances = np.concatenate([
        distance_to_visible(plane, neighbors)[~plane]
        for plane in keep.reshape(-1, pixels.size)
    ])
    if not distances.size:
        print("No masked cells.")
        return

    for limit in range(1, 7):
        count = int(np.count_nonzero(distances > limit))
        print(f"Masked cells more than {limit} graph hops from visible: "
              f"{count} ({count / distances.size:.2%})")
    print(f"Largest finite distance: {distances.max()}")
    print(f"Masked cells with no visible boundary: {np.count_nonzero(distances < 0)}")


if __name__ == "__main__":
    main()
