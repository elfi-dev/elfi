import matplotlib.pyplot as plt
import numpy as np
import pytest

import elfi
from elfi.methods.results import Sample, SmcSample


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


def test_smc_sample_plots():
    outputs = dict(a=np.arange(10.), b=np.arange(10.)**2)
    pop = Sample('SMC', outputs, ['a', 'b'])
    sample = SmcSample('SMC', outputs, ['a', 'b'], populations=[pop], weights=np.ones(10))

    assert sample.plot_pairs(fontsize=12).shape == (2, 2)
    axes = sample.plot_marginals(selector=['b'], bins=3, fontsize=12)
    assert axes[0].get_xlabel() == 'b'
    assert len(axes[0].patches) == 3

    for plot in (sample.plot_marginals, sample.plot_pairs):
        plot(all=True, figsize=(8, 2), fontsize=12)
        assert np.allclose(plt.gcf().get_size_inches(), (8, 2))
    plt.close('all')


@pytest.mark.parametrize('multivariate_model', [3], indirect=True)
def test_multivariate(multivariate_model):
    n_samples = 10
    rej = elfi.Rejection(multivariate_model['d'], batch_size=5)
    sample = rej.sample(n_samples)
    assert sample.outputs['t1'].shape == (n_samples, 3)
    assert sample.outputs['d'].shape == (n_samples,)
    assert sample.is_multivariate
