import numpy as np
import pytest

import elfi


def test_sample():
    n_samples = 10
    parameter_names = ['a', 'b']
    distance_name = 'dist'
    samples = [
        np.random.random(n_samples),
        np.random.random(n_samples),
        np.random.random(n_samples)
    ]
    outputs = dict(zip(parameter_names + [distance_name], samples))
    sample = elfi.methods.results.Sample(
        method_name="TestRes",
        outputs=outputs,
        parameter_names=parameter_names,
        discrepancy_name=distance_name,
        something='x',
        something_else='y',
        n_sim=0, )

    assert sample.method_name == "TestRes"
    assert hasattr(sample, 'samples')
    assert sample.n_samples == n_samples
    assert sample.dim == len(parameter_names)
    assert not sample.is_multivariate

    assert np.allclose(samples[0], sample.samples_array[:, 0])
    assert np.allclose(samples[1], sample.samples_array[:, 1])
    assert np.allclose(samples[-1], sample.discrepancies)

    assert hasattr(sample, 'something')
    assert sample.something_else == 'y'

    with pytest.raises(AttributeError):
        sample.not_here

    # Test summary
    sample.summary()


def test_sample_covariance_uses_weights():
    parameter_names = ['a', 'b']
    samples = np.array([[0., 1., 2., 5.], [1., 3., 2., 0.]])
    weights = np.array([1., 2., 3., 4.])
    outputs = dict(zip(parameter_names, samples))

    sample = elfi.methods.results.Sample(
        method_name="TestRes", outputs=outputs, parameter_names=parameter_names)
    assert np.allclose(sample.get_sample_covariance(), np.cov(samples))

    weighted = elfi.methods.results.Sample(
        method_name="TestRes", outputs=outputs, parameter_names=parameter_names, weights=weights)
    assert np.allclose(weighted.get_sample_covariance(), np.cov(samples, aweights=weights))


def test_mcmc_sample():
    n_chains = 3
    n_iters = 10
    warmup = 5
    parameter_names = ['a', 'b']
    chains = np.random.random((n_chains, n_iters, len(parameter_names)))

    result = elfi.methods.results.McmcSample(
        method_name="TestRes",
        chains=chains,
        parameter_names=parameter_names,
        warmup=warmup,
        something='x',
        something_else='y',
        n_sim=0, )

    assert result.method_name == "TestRes"
    assert hasattr(result, 'samples')
    assert hasattr(result, 'chains')
    assert hasattr(result, 'outputs')
    assert result.n_samples == n_chains * (n_iters - warmup)
    assert result.dim == len(parameter_names)
    assert not result.is_multivariate

    # verify that chains are merged correctly
    s0 = np.concatenate([chains[i, warmup:, 0] for i in range(n_chains)])
    s1 = np.concatenate([chains[i, warmup:, 1] for i in range(n_chains)])
    assert np.allclose(s0, result.samples[parameter_names[0]])
    assert np.allclose(s1, result.samples[parameter_names[1]])

    assert hasattr(result, 'something')
    assert result.something_else == 'y'


@pytest.mark.parametrize('multivariate_model', [3], indirect=True)
def test_multivariate(multivariate_model):
    n_samples = 10
    rej = elfi.Rejection(multivariate_model['d'], batch_size=5)
    sample = rej.sample(n_samples)
    assert sample.outputs['t1'].shape == (n_samples, 3)
    assert sample.outputs['d'].shape == (n_samples,)
    assert sample.is_multivariate
