import numpy as np
from opentwin.models import DeepONet, pde_residual
from opentwin.inverse import posterior, correct_surrogate
import torch


def test_exact_hard_constraints_and_paired_operator():
    model = DeepONet().double()
    theta = torch.tensor([[.1, 1., 2., 0., 0.], [.12, 2., 1., .1, -.1]], dtype=torch.float64)
    coords = torch.tensor([[0., .5], [1., .8], [.3, 0.]], dtype=torch.float64)
    assert torch.count_nonzero(model(theta, coords)) == 0
    coords = torch.tensor([[.2, .5], [.7, .8]], dtype=torch.float64)
    torch.testing.assert_close(model.paired(theta, coords), model(theta, coords).diagonal())


def test_autodiff_residual_against_manufactured_expression():
    xt = torch.rand(20, 2, dtype=torch.float64, requires_grad=True)
    theta = torch.tensor([[.1, 1., 2., .2, -.1]], dtype=torch.float64).expand(20, -1)
    x, t = xt[:, 0], xt[:, 1]
    sine = torch.sin(torch.pi*x)
    prediction = t*sine
    computed = pde_residual(prediction, xt, theta)
    forcing = sine*(2+.2*torch.cos(torch.pi*x)-.1*torch.cos(2*torch.pi*x))*(1+.5*torch.sin(2*torch.pi*t))
    expected = sine+.1*torch.pi**2*t*sine+prediction**3-forcing
    torch.testing.assert_close(computed, expected, atol=1e-10, rtol=1e-10)


def test_operator_parameter_sensitivity_matches_finite_difference():
    model = DeepONet().double()
    theta = torch.tensor([[.1, 1., 2., .1, 0.]], dtype=torch.float64, requires_grad=True)
    coords = torch.tensor([[.3, .5], [.6, .9]], dtype=torch.float64)
    value = model(theta, coords).sum()
    gradient = torch.autograd.grad(value, theta)[0]
    eps = 1e-5
    plus, minus = theta.detach().clone(), theta.detach().clone()
    plus[0, 2] += eps
    minus[0, 2] -= eps
    finite_difference = (model(plus, coords).sum()-model(minus, coords).sum())/(2*eps)
    torch.testing.assert_close(gradient[0, 2], finite_difference, atol=1e-8, rtol=1e-5)


def test_quadrature_normalization_and_known_marginal():
    d, k = np.linspace(0, 1, 101), np.linspace(0, 1, 81)
    dd, _ = np.meshgrid(d, k, indexing="ij")
    mass, summary = posterior(dd.ravel()[:, None], np.array([.4]), .05, d, k)
    assert abs(mass.sum()-1) < 1e-12
    np.testing.assert_allclose(summary["mean"], [.4, .5], atol=1e-5)


def test_map_uses_density_not_quadrature_endpoint_weights():
    d, k = np.linspace(0, 1, 11), np.linspace(0, 1, 11)
    dd, kk = np.meshgrid(d, k, indexing="ij")
    values = (dd+.01*(kk-.5)**2).ravel()[:, None]
    _, summary = posterior(values, np.array([0.]), 1., d, k)
    assert summary["map"] == [0., .5]


def test_discrepancy_fit_does_not_use_non_anchor_reference_values():
    d, k = np.linspace(0, 1, 17), np.linspace(0, 1, 17)
    dd, kk = np.meshgrid(d, k, indexing="ij")
    surrogate = np.zeros((17*17, 2))
    truth = np.c_[dd.ravel(), kk.ravel()]
    corrected, info = correct_surrogate(surrogate, truth, d, k)
    poisoned = truth.reshape(17, 17, 2).copy()
    poisoned[1::2] += 100
    again, _ = correct_surrogate(surrogate, poisoned.reshape(-1, 2), d, k)
    np.testing.assert_allclose(corrected, again, atol=1e-12)
    np.testing.assert_allclose(corrected, truth, atol=1e-6)
    assert info["anchor_solver_calls"] == 81
