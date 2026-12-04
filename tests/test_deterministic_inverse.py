import numpy as np
import pytest
import torch
from opentwin.deterministic_inverse import InverseOperator, make_inputs
from opentwin.models import pde_residual
from opentwin.physics import observation_layout
from opentwin.solve_inverse import read_measurements


def test_inverse_operator_is_deterministic_bounded_and_obeys_hard_constraints():
    model = InverseOperator().double()
    inputs = torch.tensor(make_inputs(np.ones((3, 20)), [2., .1, -.1], .02), dtype=torch.float64)
    parameters = model.parameters_from_observations(inputs)
    torch.testing.assert_close(parameters, model.parameters_from_observations(inputs), rtol=0, atol=0)
    assert (parameters > model.bounds[:, 0]).all() and (parameters < model.bounds[:, 1]).all()
    xt = torch.tensor([[0., .7], [1., .9], [.4, 0.]], dtype=torch.float64)
    assert torch.count_nonzero(model(inputs, xt)) == 0
    xt = torch.tensor([[.2, .5], [.4, .7], [.8, 1.]], dtype=torch.float64)
    paired, _ = model.paired(inputs, xt)
    torch.testing.assert_close(paired, model(inputs, xt).diagonal())


def test_pde_residual_sends_gradients_to_inverse_encoder_and_decoder():
    torch.manual_seed(5)
    model = InverseOperator()
    inputs = torch.tensor(make_inputs(np.ones((8, 20)), [2., .1, -.1], .02))
    xt = torch.rand(8, 2, requires_grad=True)
    prediction, theta = model.paired(inputs, xt)
    residual = pde_residual(prediction, xt, theta)
    residual.square().mean().backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.decoder.branch[0].weight.grad.abs().sum() > 0
    assert torch.isfinite(model.encoder[0].weight.grad).all()


def test_observation_contract_rejects_invalid_and_reads_only_measurement_arrays(tmp_path):
    path = tmp_path/"data.npz"
    np.savez_compressed(path, coordinates=observation_layout(), measurements=np.zeros(20))
    coordinates, measured = read_measurements(path)
    assert coordinates.shape == (20, 2) and measured.shape == (20,)
    with pytest.raises(ValueError):
        make_inputs(np.zeros(19), [2., 0., 0.], .02)
    with pytest.raises(ValueError):
        make_inputs(np.zeros(20), [2., 0., 0.], 0.)
    np.savez_compressed(path, coordinates=np.full((20, 2), 2.), measurements=np.zeros(20))
    with pytest.raises(ValueError):
        read_measurements(path)
