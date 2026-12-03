"""Shared test setup.

A build of aicad without the `learning` feature has no training and no neural searches. The
tests that need them are marked `needs_learning` and skipped there, with the reason shown by
`pytest -rs`.
"""

import pytest

import aicad as ac

needs_learning = pytest.mark.skipif(
    not ac.HAS_LEARNING,
    reason="this build of aicad has no `learning` feature (build with --features learning)",
)


def pytest_report_header(config):
    return f"aicad learning feature: {'yes' if ac.HAS_LEARNING else 'NO (training tests skipped)'}"
