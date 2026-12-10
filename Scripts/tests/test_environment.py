"""Smoke tests: the Phase 1 libraries import and the Python version is pinned.

These tests read no medical data.
"""

import importlib
import sys

import pytest


def test_python_version():
    assert sys.version_info[:2] == (3, 12)


@pytest.mark.parametrize("module", ["numpy", "scipy", "pandas", "matplotlib", "nibabel", "pydicom", "SimpleITK"])
def test_import(module):
    importlib.import_module(module)
