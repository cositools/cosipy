import pytest

from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.background_estimation.self_supervision import sample_self_supervised_mask
from cosipy import test_data
import cosipy
import numpy as np


def test_self_supervised_holdout_hides_only_background_pixels():
    observed = np.array([12, 1000, 7, 0, 900, 4], dtype=float)
    source_keep = np.array([True, False, True, True, False, True])

    training_keep, holdout = sample_self_supervised_mask(
        source_keep, fraction=0.5, rng=np.random.default_rng(3)
    )
    training_input = observed * training_keep

    assert holdout.size == 2
    assert np.all(source_keep[holdout])
    assert np.all(training_input[holdout] == 0)
    assert not np.any(training_keep[~source_keep])
    assert not np.any(np.isin(np.flatnonzero(~source_keep), holdout))


def test_self_supervised_training_excludes_source_from_target(tmp_path, monkeypatch):
    if not cosipy.with_ml:
        pytest.skip(reason="Optional [ml] dependencies not installed")

    import importlib
    import torch
    from cosipy.background_estimation.ml import ContinuumEstimationNN
    nn_module = importlib.import_module(
        "cosipy.background_estimation.ml.ContinuumEstimationNN"
    )

    class RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.0))
            self.inputs = []

        def forward(self, x, edge_index):
            self.inputs.append(x.detach().clone())
            return self.scale * x

    model = RecordingModel()
    monkeypatch.setattr(nn_module, "GCN", lambda **kwargs: model)
    monkeypatch.setattr(
        ContinuumEstimationNN,
        "build_healpix_graph",
        lambda self, nside: torch.empty((2, 0), dtype=torch.long),
    )
    monkeypatch.setattr(
        ContinuumEstimationNN,
        "select_device",
        lambda self: torch.device("cpu"),
    )

    def fixed_holdout(source_keep, fraction):
        training_keep = np.asarray(source_keep, dtype=bool).copy()
        training_keep[[0, 2]] = False
        return training_keep, np.array([0, 2])

    monkeypatch.setattr(nn_module, "sample_self_supervised_mask", fixed_holdout)

    counts = np.array([10, 1000, 7, 0, 900, 4, 2, 1, 3, 5, 6, 8], dtype=float)
    keep = np.ones(12, dtype=float)
    keep[[1, 4]] = 0
    estimator = ContinuumEstimationNN()
    model_prefix = tmp_path / "model"
    estimator.train_inpaint(
        counts.reshape(1, 1, 12), keep.reshape(1, 1, 12), nside=1,
        mode="self", epochs=1, nn_model_savename=str(model_prefix), verbose=False,
    )

    assert np.all(model.inputs[0].numpy()[[0, 1, 2, 4]] == 0)
    assert model.inputs[-1].numpy()[0] == counts[0]
    assert model.inputs[-1].numpy()[1] == 0
    loss = np.load(f"{model_prefix}_training_loss.npy")[0, 0, 0]
    assert loss == pytest.approx((10**2 + 7**2) / 2)


def test_continuum_background_estimation_interp(tmp_path, monkeypatch):

    # Test simple inpainting method:
    input_data = test_data.path / "crab_bkg_binned_data_for_continuum_bg_testing.hdf5"
    psr_file = test_data.path / "test_precomputed_response.h5"

    instance = ContinuumEstimationInterp()
    instance.estimate_bg(input_data, psr_file,
                         prefix=str(tmp_path) + "/inpainted")

def test_continuum_background_estimation_nn(tmp_path,monkeypatch):

    if not cosipy.with_ml:
        pytest.skip(reason="Optional [ml] dependencies not installed")

    from cosipy.background_estimation.ml import ContinuumEstimationNN

    monkeypatch.chdir(tmp_path)

    instance = ContinuumEstimationNN()

    # Test main method:
    input_data = test_data.path / "crab_bkg_binned_data_for_continuum_bg_testing.hdf5"
    psr_file = test_data.path / "test_precomputed_response.h5"

    # The precomputed response fixture has finer Em and Phi bins than this input.
    # Use a matching response grid so the evaluation compares corresponding cells.
    input_hist, input_counts = instance.load_projected_data(input_data)
    response_counts = np.ones_like(input_counts)
    response_counts[..., 0] = 8
    monkeypatch.setattr(instance, "load_projected_psr",
                        lambda _: (input_hist, response_counts))

    instance.estimate_bg(input_data, psr_file, background_model=None,
            training_mode="self", containment=0.6, epochs=1, model_type="gcn",
            nn_model="new", nn_model_file=None, nn_model_savename="inpainting_nn_model",
            lr=1e-3, self_mask_fraction=0.1, lambda_sup=0.5, lambda_self=0.5,
            prefix=str(tmp_path) + "/inpainted", visualize=False, em_bin=1, phi_bin=1,
            evaluate_only=False, inpainted_file=None,
            evaluate=False, show_plots=False)

    instance.estimate_bg(input_data, psr_file, background_model=input_data,
        training_mode="supervised", containment=0.6, epochs=1, em_bin=1, phi_bin=1,
        evaluate=True,visualize=True)

    instance.estimate_bg(input_data, psr_file, background_model=input_data,
        training_mode="supervised", containment=0.6, epochs=1, em_bin=1, phi_bin=1,
        nn_model="load", nn_model_file="inpainting_nn_model.pth", nn_model_savename="inpainting_nn_model_new")

    instance.estimate_bg(input_data, psr_file, background_model=input_data,
        training_mode="supervised", containment=0.6, epochs=1, em_bin=1, phi_bin=1,
        nn_model="load_full", nn_model_file="inpainting_nn_model.pth", nn_model_savename="inpainting_nn_model_new")

    instance.estimate_bg(input_data, psr_file, background_model=input_data,
        training_mode="hybrid", containment=0.6, epochs=1, em_bin=1, phi_bin=1)

    instance.plot_training_loss("inpainting_nn_model_training_loss.npy",1,"training_loss",show_plot=False)


def test_inpainting_accuracy_uses_only_masked_cells(tmp_path, monkeypatch):
    from histpy import Axis, HealpixAxis, Histogram

    axes = [Axis([100, 200, 400], label="Em"),
            Axis([0, 10, 20], label="Phi"),
            HealpixAxis(nside=1, scheme="ring", label="PsiChi")]
    truth = np.full((2, 2, 12), 1000.0)
    estimate = np.full_like(truth, 4000.0)
    masked = np.zeros_like(truth, dtype=bool)
    masked[0, 1, 3] = True
    estimate[0, 1, 3] = 1250.0
    estimator = ContinuumEstimationInterp()
    reports = {}
    monkeypatch.setattr(estimator, "write_csv",
                        lambda x, y, name, **kwargs: reports.update({name: y}))
    estimator.evaluate_inpainting_accuracy(
        Histogram(axes, contents=truth), Histogram(axes, contents=estimate),
        prefix=str(tmp_path / "eval"), masked_cells=masked,
    )

    np.testing.assert_allclose(reports["Em_diff"], [0.25, np.nan])
    np.testing.assert_allclose(reports["phi_diff"], [np.nan, 0.25])
    assert reports["psichi_diff"][3] == pytest.approx(0.25)
    assert np.isfinite(reports["psichi_diff"]).sum() == 1
