"""Tests for the acoupipe samplers and pipelines."""

from unittest.mock import patch

from acoular import ImportGrid, MicGeom, PointSource, SourceMixer, WNoiseGenerator
from acoupipe.pipeline import BasePipeline
from acoupipe.sampler import (
    ContainerSampler,
    LocationSampler,
    MicGeomSampler,
    NumericAttributeSampler,
    PointSourceSampler,
    SetSampler,
    SourceSetSampler,
)

import numpy as np
import pytest
from numpy.random import RandomState, default_rng
from numpy.testing import assert_almost_equal
from scipy.spatial.distance import cdist
from scipy.stats import norm

SAMPLER_CLASSES = [
    NumericAttributeSampler,
    SetSampler,
    SourceSetSampler,
    PointSourceSampler,
    ContainerSampler,
    MicGeomSampler,
]
STATES = [1, RandomState(1), default_rng(1)]

FLOAT_SET = [0.1, 0.2, 0.3, 0.4]  # a set with floats for testing


class LinkedTarget:
    """Class that is used in Sampler tests."""

    linked_attribute = 0


class Target:
    """Class that is used in Sampler tests."""

    attribute = 0


def test_location_sampler_mindist(location_sampler):
    """Test if minimum distance is respected."""
    location_sampler.sample()
    dist = cdist(location_sampler.target.T, location_sampler.target.T).max()
    assert np.min(dist) < 0.4

    location_sampler.mindist = 0.4
    location_sampler.sample()
    dist = cdist(location_sampler.target.T, location_sampler.target.T).max()
    assert np.min(dist) > 0.4


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize(('bounds', 'outside'), [((0.0, None), -1.0), ((None, 0.0), 1.0)])
def test_location_sampler_zero_bound(axis, bounds, outside):
    """A single zero bound rejects outliers but includes the boundary."""
    sampler = LocationSampler(nsources=1)
    setattr(sampler, ('x_bounds', 'y_bounds', 'z_bounds')[axis], bounds)
    invalid = np.zeros(3)
    invalid[axis] = outside
    with patch.object(LocationSampler, 'rvs', side_effect=[invalid, np.zeros(3)]):
        sampler.sample()
    np.testing.assert_array_equal(sampler.target[:, 0], np.zeros(3))


def test_location_sampler_grid_bounds_and_mindist(location_sampler):
    """Check bounds before snapping and minimum distance after snapping, including retries."""
    location_sampler.nsources = 2
    location_sampler.mindist = 0.15
    location_sampler.grid = ImportGrid(pos=np.array([[-0.5, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]))
    draws = np.array(
        [
            [0.75, 0.0, 0.5],  # outside, even though it would snap to the edge
            [0.0, 0.0, 0.5],
            [0.2, 0.0, 0.5],  # too close only after snapping
            [0.75, 0.0, 0.5],  # outside on a retry
            [-0.4, 0.0, 0.5],
        ]
    )
    with patch.object(LocationSampler, 'rvs', side_effect=draws):
        location_sampler.sample()
    np.testing.assert_array_equal(location_sampler.target.T, [[0.0, 0.0, 0.5], [-0.5, 0.0, 0.5]])


def test_location_sampler_unbounded_grid():
    """Unbounded draws may snap to the same grid point when no minimum distance is set."""
    grid = ImportGrid(pos=np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))
    sampler = LocationSampler(nsources=2, grid=grid)
    with patch.object(LocationSampler, 'rvs', side_effect=np.array([[2.0, 0.0, 0.0], [0.8, 0.0, 0.0]])):
        sampler.sample()
    np.testing.assert_array_equal(sampler.target.T, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])


@pytest.mark.parametrize('equal_value', [False, True])
def test_set_sampler_equal_value(equal_value):
    """Test equal_value capabilities."""
    sampler = SetSampler(random_state=RandomState(1), set=FLOAT_SET, attribute='attribute', replace=False)
    sampler.target = [Target() for _ in range(3)]
    sampler.equal_value = equal_value
    sampler.sample()
    samples = [tr.attribute for tr in sampler.target]
    if equal_value:
        assert len(set(samples)) == 1
    else:
        assert len(set(samples)) > 1


def test_set_sampler_sampling_linked_attributes():
    """Test assignment to linked attributes."""
    linked_target = LinkedTarget()
    target = Target()
    target.attribute = linked_target
    sampler = SetSampler(
        random_state=RandomState(1), set=FLOAT_SET, attribute='attribute.linked_attribute', replace=False
    )
    sampler.target = [target]
    sampler.sample()
    assert linked_target.linked_attribute != 0


@pytest.mark.parametrize(
    ('equal_value', 'nsources', 'expected_setsize'),
    [
        (False, 1, 1),
        (True, 1, 1),
        (False, 2, 2),
    ],
)
def test_source_set_sampler(equal_value, nsources, expected_setsize):
    """Test that the SourceSetSampler draws the expected number of sources."""
    ps_set = [PointSource(signal=WNoiseGenerator(sample_freq=10), mics=MicGeom()) for _ in range(4)]
    sampler = SourceSetSampler(
        target=[SourceMixer(), SourceMixer()],
        set=ps_set,
        replace=False,
        random_state=RandomState(1),
        nsources=nsources,
        equal_value=equal_value,
    )
    sampler.sample()
    l1 = len(sampler.target[0].sources)
    l2 = len(sampler.target[1].sources)
    assert (l1, l2) == (expected_setsize, expected_setsize)
    if equal_value:  # assert that same sources at every target
        assert sampler.target[0].sources == sampler.target[1].sources
    else:
        assert sampler.target[0].sources != sampler.target[1].sources


def test_numeric_attribute_sampler_order(numeric_attribute_sampler):
    """Assert that ordering of numeric samples works."""
    sampler = numeric_attribute_sampler
    sampler.sample()
    values = [t.attribute for t in sampler.target]
    assert values[0] != min(values)
    assert values[-1] != max(values)

    sampler.order = 'ascending'
    sampler.sample()
    values = [t.attribute for t in sampler.target]
    assert values[0] == min(values)
    assert values[-1] == max(values)

    sampler.order = 'descending'
    sampler.sample()
    values = [t.attribute for t in sampler.target]
    assert values[0] == max(values)
    assert values[-1] == min(values)


def test_numeric_attribute_sampler_normalization(numeric_attribute_sampler):
    """Verifies that normalization works."""
    sampler = numeric_attribute_sampler
    sampler.normalize = True
    sampler.sample()
    values = [t.attribute for t in sampler.target]
    assert max(values) == 1.0


@pytest.mark.parametrize(
    ('rng1', 'rng2'),
    [
        (RandomState(10), RandomState(10)),
        (default_rng(5), default_rng(5)),
    ],
)
def test_container_sampler_sampling(container_sampler, rng1, rng2):
    """Test the ContainerSampler sampling with two random states."""
    sampler, target = container_sampler
    sampler.random_state = rng1
    sampler.sample()
    assert target.attribute == rng2.random()


def test_container_sampler_error_handling(container_sampler):
    """Tests if ValueError is thrown for wrong random_func input."""
    sampler, _ = container_sampler

    def random_func(rng, x):
        pass

    sampler.random_func = random_func
    with pytest.raises(ValueError, match='random_func callable has to have a signature'):
        sampler.sample()


@pytest.mark.parametrize('mode', ['deviate', 'rotate', 'translate'])
def test_micgeom_sampler(mode):
    """Test the MicGeomSampler in both noise modes."""
    rng = RandomState(1)
    micgeom = MicGeom(pos_total=rng.rand(3, 10))
    digest1 = micgeom.digest

    rng = RandomState(2)
    normal_distribution = norm(loc=0, scale=0.1)
    if mode == 'deviate':
        sampler = MicGeomSampler(random_var=normal_distribution, random_state=rng, ddir=np.array([[1.0], [1.0], [1.0]]))
    elif mode == 'rotate':
        sampler = MicGeomSampler(random_var=normal_distribution, random_state=rng, rvec=np.array([[1.0], [1.0], [1.0]]))
    elif mode == 'translate':
        sampler = MicGeomSampler(random_var=normal_distribution, random_state=rng, tdir=np.array([[1.0], [1.0], [1.0]]))

    sampler.target = micgeom
    mpos_target = micgeom.pos_total.copy()
    sampler.sample()
    digest2 = micgeom.digest
    assert_almost_equal(mpos_target, sampler.mpos_init)
    assert micgeom.pos_total[0, 0] != mpos_target[0, 0]
    assert digest1 != digest2


@pytest.mark.parametrize('cls', SAMPLER_CLASSES)
def test_sampler_instancing(cls):
    """Create an instance of each class defined in module."""
    cls()


@pytest.mark.parametrize('cls', SAMPLER_CLASSES)
@pytest.mark.parametrize('state', STATES)
def test_sampler_seeding(cls, state):
    """Tests if different random states can be assigned to sampler objects."""
    if cls not in [SetSampler, SourceSetSampler, ContainerSampler]:
        cls(random_state=state)


def test_pipeline_with_default_seed(base_pipeline):
    """Test that the pipeline returns data with the default seed."""
    data = next(base_pipeline.get_data(progress_bar=False))
    assert data['data']


@pytest.mark.parametrize(
    'finput',
    [
        lambda _sampler: {'res': True},
        (lambda _sampler, x: {'res': x}, True),
    ],
)
def test_valid_pipeline_funcs(finput):
    """Test that valid pipeline feature functions are accepted."""
    pipeline = BasePipeline(numsamples=2, feature_func=finput)
    data = next(pipeline.get_data(progress_bar=False))
    assert data['res']


@pytest.mark.parametrize(
    ('finput', 'error'),
    [
        (None, TypeError),
        (lambda: {'res': True}, ValueError),
        ((lambda _sampler, x: {'res': x}, True, True), ValueError),
    ],
)
def test_invalid_pipeline_funcs(finput, error):
    """Test that invalid pipeline feature functions raise the expected error."""
    pipeline = BasePipeline(numsamples=2, feature_func=finput)
    with pytest.raises(error):
        next(pipeline.get_data(progress_bar=False))


def test_deprecated_features_alias():
    """Test that the deprecated features alias forwards to feature_func."""

    def finput(sampler):  # noqa: ARG001
        return {'res': True}

    with pytest.warns(DeprecationWarning, match='BasePipeline.features is deprecated'):
        pipeline = BasePipeline(numsamples=2, features=finput)
    assert pipeline.feature_func is finput
    with pytest.warns(DeprecationWarning, match='BasePipeline.features is deprecated'):
        assert pipeline.features is finput
    data = next(pipeline.get_data(progress_bar=False))
    assert data['res']
