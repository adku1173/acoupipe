"""Tests for the distributed pipeline with different samplers."""

from acoupipe.pipeline import DistributedPipeline

import pytest

pytestmark = pytest.mark.multiprocessing


def test_distributed_pipeline_with_default_seed(distributed_pipeline):
    """Test that the distributed pipeline returns data with the default seed."""
    data = next(distributed_pipeline.get_data(progress_bar=False))
    assert data['data']


@pytest.mark.parametrize(
    'finput',
    [
        lambda sampler: {'res': True},  # noqa: ARG005 (feature functions receive sampler by name)
        (lambda sampler, x: {'res': x}, True),  # noqa: ARG005 (feature functions receive sampler by name)
    ],
)
def test_distributed_pipeline_valid_pipeline_funcs(finput):
    """Test that valid pipeline feature functions are accepted."""
    pipeline = DistributedPipeline(numsamples=2, feature_func=finput)
    data = next(pipeline.get_data(progress_bar=False))
    assert data['res']


@pytest.mark.parametrize(
    ('finput', 'error'),
    [
        (None, TypeError),
        (lambda: {'res': True}, ValueError),
        ((lambda sampler, x: {'res': x}, True, True), ValueError),  # noqa: ARG005
    ],
)
def test_distributed_pipeline_invalid_pipeline_funcs(finput, error):
    """Test that invalid pipeline feature functions raise the expected error."""
    pipeline = DistributedPipeline(numsamples=2, feature_func=finput)
    with pytest.raises(error):
        next(pipeline.get_data(progress_bar=False))
