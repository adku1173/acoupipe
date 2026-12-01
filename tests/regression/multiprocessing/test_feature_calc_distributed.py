"""Distributed generation must evaluate calc-based features like sequential generation.

Features that implement :meth:`~acoupipe.datasets.features.Feature.calc` are sent to the
Ray actors as whole objects, including their Acoular runtime objects, their prepare
callbacks and, possibly, locally defined classes. These tests guard the planned
migration of all built-in features from ``get_calc_func`` to ``calc``.
"""

# ruff: noqa: S101

import acoular as ac
from acoupipe.datasets import Config, Dataset
from acoupipe.datasets.base.parameters import ParameterSet
from acoupipe.datasets.features import Feature

import numpy as np
import pytest
from traits.api import Instance

pytestmark = pytest.mark.multiprocessing

FEATURE_NAMES = ['env_c', 'local_c_plus_one']


class EnvironmentSpeedFeature(Feature):
    """Return the speed of sound of an Acoular environment that a prepare callback updates."""

    env = Instance(ac.Environment)

    def calc(self):
        """Return the current speed of sound of :attr:`env`."""
        return {self.name: self.env.c}


def create_config_and_features():
    """Create a Config with a sampled speed of sound and two calc-based features.

    ``env_c`` reads an Acoular object that its prepare callback updates per sample.
    The prepare callback and the feature share the same object, which must also hold
    on the Ray actors. ``local_c_plus_one`` is an instance of a locally defined class,
    as created by :func:`~acoupipe.datasets.features.create_feature`.
    """
    config = Config(parameters=ParameterSet(c=343.0))
    config.sample('c', random_func=lambda rng: float(rng.uniform(300.0, 400.0)))

    @config.prepare
    def share_c(parameters):
        return {'sampled_c': parameters.c}

    env = ac.Environment(c=343.0)

    def update_env(data):
        env.c = data['sampled_c']

    class LocalFeature(Feature):
        def calc(self, data):
            return {self.name: data['sampled_c'] + 1.0}

    features = [
        EnvironmentSpeedFeature(name='env_c', env=env, dtype=np.float64, shape=(), prepare_func=update_env),
        LocalFeature(name='local_c_plus_one', dtype=np.float64, shape=()),
    ]
    return config, features


def generate(tasks, size=4):
    """Generate samples with the given number of tasks, keyed by sample index."""
    config, features = create_config_and_features()
    dataset = Dataset(config=config, tasks=tasks, seed=7)
    samples = dataset.generate(features=features, size=size, progress_bar=False)
    return {sample['idx']: sample for sample in samples}


def test_calc_based_features_match_sequential_generation():
    """Calc-based features yield the same values on Ray actors as in sequential generation.

    ``env_c`` differs from the initial 343.0 only if the prepare callback updated the
    same environment object that the feature reads on the actor.
    """
    sequential = generate(tasks=1)
    distributed = generate(tasks=2)

    assert distributed.keys() == sequential.keys()
    for idx, expected in sequential.items():
        sample = distributed[idx]
        for name in FEATURE_NAMES:
            assert float(sample[name]) == float(expected[name])
        assert float(sample['env_c']) != 343.0
        assert float(sample['local_c_plus_one']) == float(sample['env_c']) + 1.0
