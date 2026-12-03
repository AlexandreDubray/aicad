#!/usr/bin/env python3
"""Checks an installed wheel: run it with the Python the wheel was installed into, from a
directory that does not contain the source tree (so that ``import aicad`` is the installed one).

    python smoke_test.py compiler --version 1.0.0
    python smoke_test.py learning --version 1.0.0

Exits with an error at the first check that fails. A few seconds for ``compiler``; ``learning``
also trains a tiny network for two epochs on the CPU and searches with it.
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
from importlib import metadata


def colouring(rng: random.Random, nodes: int, colours: int, degree: float):
    """A satisfiable graph colouring: the edges join nodes of different hidden colours."""
    import aicad as ac

    hidden = [rng.randrange(colours) for _ in range(nodes)]
    model = ac.Model()
    colour = model.int_vars(nodes, domain=range(colours))
    pairs = [(i, j) for i in range(nodes) for j in range(i + 1, nodes) if hidden[i] != hidden[j]]
    probability = min(1.0, degree * nodes / 2 / len(pairs))
    for i, j in pairs:
        if rng.random() < probability:
            model.add(ac.not_equal(colour[i], colour[j]))
    return model


def check(condition: bool, message: str) -> None:
    if not condition:
        sys.exit(f"FAILED: {message}")
    print(f"ok: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("distribution", choices=["compiler", "learning"])
    parser.add_argument("--version", help="the expected version of the package (PEP 440)")
    args = parser.parse_args()

    import aicad as ac

    name = f"aicad-{args.distribution}"
    print(f"{name} on Python {sys.version.split()[0]}: {ac.version()}")
    installed = metadata.version(name)
    if args.version:
        check(installed == args.version, f"{name} is version {args.version} (found {installed})")
    check(ac.HAS_LEARNING == (args.distribution == "learning"), f"HAS_LEARNING is {ac.HAS_LEARNING}")
    check(ac.version().profile == "release", "the native module is a release build")

    model = ac.Model()
    x = model.int_vars((4, 4), domain=range(4))
    model.add(ac.all_different(row) for row in x)
    model.add(ac.all_different(col) for col in zip(*x))
    check(ac.Compiler(model).compile().count() == 576, "the 4 x 4 latin squares are counted")

    rng = random.Random(0)
    problems = [colouring(rng, nodes=20, colours=3, degree=3.0) for _ in range(4)]
    limits = ac.Limits(time=20, iterations=2000)
    search = ac.BeliefPropagationSearch(destroy="worst", destroy_fraction=0.2)
    results = ac.local_search(problems, search, limits, seed=0)
    check(any(r.found for r in results), "the belief-propagation search solves a colouring")

    if args.distribution == "compiler":
        try:
            ac.local_search(problems, ac.NeuralPriorSearch("unused"), limits, seed=0)
        except ac.FeatureUnavailableError:
            check(True, "the neural searches are refused with FeatureUnavailableError")
        else:
            check(False, "the neural searches are refused with FeatureUnavailableError")
        return

    from aicad import learning

    print(f"cuda_available: {ac.cuda_available()}")
    training = [colouring(rng, nodes=20, colours=3, degree=3.0) for _ in range(20)]
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = learning.fit(
            training, "consformer-mdd", checkpoint_dir=directory, seed=0, epochs=2,
            validation_interval=1, embedding_size=16, hidden_size=16, expand_size=32, num_heads=2,
        )
        check(True, "a network is trained and saved")
        search = ac.NeuralPriorBPSearch(learning.load(directory), destroy="worst", destroy_fraction=0.2)
        results = ac.local_search(problems, search, limits, seed=0)
        check(len(results) == len(problems), "the neural search runs with the trained network")
        del checkpoint


if __name__ == "__main__":
    main()
