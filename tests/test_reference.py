import numpy as np
import pytest
from opentwin.physics import solve, source, observe, sample_parameters, BOUNDS


def analytic_linear(x, t, diffusivity=.1, amplitude=2.):
    a, w = diffusivity*np.pi**2, 2*np.pi
    response = (1-np.exp(-a*t))/a + .5*(a*np.sin(w*t)-w*np.cos(w*t)+w*np.exp(-a*t))/(a*a+w*w)
    return amplitude*response[:, None]*np.sin(np.pi*x)[None, :]


def test_reference_against_analytic_solution_and_mesh_convergence():
    errors = []
    for nx in (33, 65):
        x, t, u = solve([.1, 0., 2., 0., 0.], nx=nx)
        errors.append(np.linalg.norm(u-analytic_linear(x, t))/np.linalg.norm(u))
        assert np.max(np.abs(u[:, [0, -1]])) == 0
        assert np.max(np.abs(u[0])) == 0
    assert errors[1] < 4e-4
    assert errors[0]/errors[1] > 3.8


def test_nonlinear_reference_and_observation_consistency():
    theta = [.07, 1.8, 2.1, .15, -.12]
    x, t, u = solve(theta)
    assert u.min() >= -1e-8
    coords = np.array([[x[16], t[12]], [x[32], t[32]]])
    np.testing.assert_allclose(observe(theta, coords), [u[12, 16], u[32, 32]], atol=1e-6)


def test_sampled_sources_and_ood_are_explicit():
    theta = sample_parameters(12, 7)
    np.testing.assert_array_equal(theta, sample_parameters(12, 7))
    assert np.all(theta >= BOUNDS[:, 0]) and np.all(theta <= BOUNDS[:, 1])
    assert all(source(np.linspace(0, 1, 101), p[2:]).min() >= -1e-10 for p in theta)
    assert np.max(sample_parameters(12, 8, stress=True)[:, 0]) < BOUNDS[0, 0]


def test_invalid_physics_rejected():
    with pytest.raises(ValueError):
        solve([-.1, 1, 2, 0, 0])
