"""Tests for the resources of the DistributedPipeline actors."""

import os

from acoupipe.pipeline import DistributedPipeline

import pytest
import ray

pytestmark = pytest.mark.multiprocessing


@pytest.fixture
def ray_one_cpu():
    """Provide a local Ray instance with a single CPU."""
    ray.shutdown()
    ray.init(num_cpus=1, include_dashboard=False)
    yield
    ray.shutdown()


@pytest.mark.usefixtures('ray_one_cpu')
def test_actors_reserve_one_cpu():
    """Each actor occupies one CPU; samples are only assigned to started actors.

    With a single CPU, only one of two actors starts. The pipeline must deliver all samples
    with it instead of waiting for the second actor.
    """
    pipeline = DistributedPipeline(
        numsamples=6,
        numworkers=2,
        samples_per_task=1,
        feature_func=lambda sampler: {'pid': os.getpid()},  # noqa: ARG005 (feature functions receive sampler by name)
    )
    pids = {data['pid'] for data in pipeline.get_data(progress_bar=False)}
    assert len(pids) == 1
