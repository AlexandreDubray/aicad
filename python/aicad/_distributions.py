"""The two distributions of the package on PyPI, which install the same ``aicad`` module.

``aicad-compiler`` has the compiler, sampling and the belief-propagation search;
``aicad-learning`` has all of it, plus training and the neural searches. Exactly one of them is
meant to be installed. pip cannot declare that two distributions exclude each other, so a second
one silently overwrites the files of the first, and which one is then running is unclear.
"""

from __future__ import annotations

import warnings
from importlib import metadata

__all__ = ["DISTRIBUTIONS", "installed", "warn_if_both_installed"]

#: The names of the two distributions, the lighter first.
DISTRIBUTIONS = ("aicad-compiler", "aicad-learning")


def installed() -> list[str]:
    """The distributions of :data:`DISTRIBUTIONS` that are installed, in that order."""
    found = []
    for name in DISTRIBUTIONS:
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def warn_if_both_installed() -> None:
    """Warns, at import, when both distributions are installed in the same environment."""
    if len(installed()) == len(DISTRIBUTIONS):
        warnings.warn(
            "both aicad-compiler and aicad-learning are installed, and they provide the same "
            "`aicad` module: the one installed last overwrote the other. Uninstall both, then "
            "install the one you need (aicad-learning includes everything aicad-compiler has).",
            RuntimeWarning,
            stacklevel=3,
        )
