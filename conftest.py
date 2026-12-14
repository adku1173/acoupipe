"""Pytest configuration for the doctests in src (pytest --doctest-modules src)."""

import pytest
from _pytest.doctest import DoctestItem


@pytest.fixture(autouse=True)
def _doctest_in_tmp_path(request):
    """Run each doctest in a temporary directory, so that examples can write files."""
    if isinstance(request.node, DoctestItem):
        request.getfixturevalue('monkeypatch').chdir(request.getfixturevalue('tmp_path'))
