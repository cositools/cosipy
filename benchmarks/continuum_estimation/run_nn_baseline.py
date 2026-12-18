#!/usr/bin/env python3
"""Run the DC3 Crab GCN and score what it fills under the source mask.

Use COSIPY's ML extras. To compare checkouts, select each one with PYTHONPATH
and use a separate output directory. The simulated background is used for scoring.
"""

import argparse
import inspect
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from cosipy import __version__ as cosipy_version
from cosipy.background_estimation.ml import ContinuumEstimationNN

from crab_benchmark import (
    INPUT_DIR,
    RESULTS_DIR,
    containment_fraction,
    masked_scores,
    masked_scores_by_energy,
    verified_inputs,
    write_report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_gcn_self")
    parser.add_argument("--containment", type=containment_fraction, default=0.6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    try:
        paths, provenance = verified_inputs(args.input_dir)
    except ValueError as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    estimator = ContinuumEstimationNN()
    start = time.perf_counter()
    estimator.estimate_bg(
        str(paths["combined"]), str(paths["psr"]),
        background_model=None, training_mode="self", containment=args.containment,
        epochs=args.epochs, model_type="gcn", nn_model="new",
        nn_model_savename=str(args.output_dir / "gcn_model"),
        prefix=str(args.output_dir / "gcn"), evaluate=False, visualize=False,
        verbose=False,
    )
    runtime = time.perf_counter() - start

    _, truth = estimator.load_projected_model(str(paths["background"]))
    _, response = estimator.load_projected_psr(str(paths["psr"]))
    keep = estimator.mask_from_cumdist_vectorized(response, args.containment) == 1
    masked = ~keep
    estimated = estimator.inpainted_maps
    scores = masked_scores(masked, estimated, truth)
    rows = masked_scores_by_energy(masked, estimated, truth)
    summary = {
        "cosipy_version": cosipy_version,
        "cosipy_source": str(Path(inspect.getfile(ContinuumEstimationNN)).resolve()),
        "torch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "device": str(estimator.device),
        "host": platform.node(),
        "torch_threads": torch.get_num_threads(),
        "training_mode": "self",
        "model_type": "gcn",
        "epochs": args.epochs,
        "seed": args.seed,
        "containment": args.containment,
        "runtime_seconds": runtime,
        "masked_pixels": scores.pop("masked_pixels"),
        **{f"masked_{name}": value for name, value in scores.items()},
        "masked_negative_predictions": int(np.count_nonzero(estimated[masked] < 0)),
        "truth_used_for_training": False,
        "inputs": provenance,
    }
    write_report(args.output_dir, rows, summary)


if __name__ == "__main__":
    main()
