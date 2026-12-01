import numpy as np
import pytest
import torch
from opentwin.conditional_flow import ConditionalPosterior, AffineCoupling, conditions, observation_layout


def test_coupling_roundtrip_and_autograd_log_jacobian():
    torch.manual_seed(9)
    layer = AffineCoupling(3, 12, flip=True).double()
    with torch.no_grad():
        layer.net[-1].weight.normal_(0, .1)
    x, c = torch.randn(4, 2, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64)
    transformed, logdet = layer(x, c)
    restored, inverse_logdet = layer(transformed, c, inverse=True)
    torch.testing.assert_close(restored, x, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(logdet+inverse_logdet, torch.zeros_like(logdet), atol=1e-10, rtol=1e-10)
    jac = torch.autograd.functional.jacobian(lambda v: layer(v[None], c[:1])[0][0], x[0])
    torch.testing.assert_close(torch.linalg.slogdet(jac)[1], logdet[0])


def test_bounded_density_change_of_variables():
    model = ConditionalPosterior(width=16, layers=2).double()
    theta = torch.tensor([[.1, 1.3]], dtype=torch.float64)
    context = torch.zeros(1, 24, dtype=torch.float64)
    unit = (theta-model.bounds[:, 0])/(model.bounds[:, 1]-model.bounds[:, 0])
    z = torch.logit(unit)
    expected = torch.distributions.Normal(0., 1.).log_prob(z).sum(-1)
    expected += (-torch.log(model.bounds[:, 1]-model.bounds[:, 0])-torch.log(unit)-torch.log1p(-unit)).sum(-1)
    torch.testing.assert_close(model.log_prob(theta, context), expected)
    assert torch.isneginf(model.log_prob(torch.tensor([[.001, 1.]], dtype=torch.float64), context)).all()
    samples = model.sample(context, 128)
    assert samples.shape == (1, 128, 2)
    assert (samples > model.bounds[:, 0]).all() and (samples < model.bounds[:, 1]).all()


def test_learned_conditional_sampling_on_known_toy_problem():
    torch.set_num_threads(2)
    torch.manual_seed(21)
    model = ConditionalPosterior(width=24, layers=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(250):
        c = torch.zeros(128, 24)
        c[:, 0] = torch.rand(128)*2-1
        z = torch.stack([1.7*c[:, 0], -.7*c[:, 0]], -1)+.2*torch.randn(128, 2)
        theta = model.bounds[:, 0]+torch.sigmoid(z)*(model.bounds[:, 1]-model.bounds[:, 0])
        loss = -model.log_prob(theta, c).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    c = torch.zeros(2, 24)
    c[:, 0] = torch.tensor([-1., 1.])
    draws = model.sample(c, 512)
    assert draws[1, :, 0].mean()-draws[0, :, 0].mean() > .05
    assert draws[0, :, 1].mean()-draws[1, :, 1].mean() > .3


def test_condition_contract_and_fixed_observation_geometry():
    c = conditions(np.zeros((2, 20)), [2., .1, -.1], .01)
    assert c.shape == (2, 24)
    assert observation_layout().shape == (20, 2)
    with pytest.raises(ValueError):
        conditions(np.zeros((2, 19)), [2., 0., 0.], .01)
    with pytest.raises(ValueError):
        conditions(np.zeros((2, 20)), [2., 0., 0.], 0.)
