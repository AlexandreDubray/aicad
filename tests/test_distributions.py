"""The warning when both distributions, aicad-compiler and aicad-learning, are installed."""

import warnings
from importlib import metadata

import pytest

from aicad import _distributions


def _pretend_installed(monkeypatch, names):
    def distribution(name):
        if name in names:
            return object()
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(_distributions.metadata, "distribution", distribution)


def test_both_distributions_installed_warns(monkeypatch):
    _pretend_installed(monkeypatch, {"aicad-compiler", "aicad-learning"})
    with pytest.warns(RuntimeWarning, match="both aicad-compiler and aicad-learning"):
        _distributions.warn_if_both_installed()


@pytest.mark.parametrize("names", [set(), {"aicad-compiler"}, {"aicad-learning"}])
def test_one_distribution_or_a_checkout_does_not_warn(monkeypatch, names):
    _pretend_installed(monkeypatch, names)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _distributions.warn_if_both_installed()
    assert _distributions.installed() == [n for n in _distributions.DISTRIBUTIONS if n in names]
