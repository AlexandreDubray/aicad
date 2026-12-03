#!/usr/bin/env python3
"""Turns pyproject.toml into the release build of one of the two distributions.

The checked-in pyproject.toml builds ``aicad-compiler`` with the version-specific ABI, which is
what a local ``maturin develop`` wants. A release builds:

- ``compiler``: ``aicad-compiler``, features ``python`` and ``abi3``;
- ``learning``: ``aicad-learning``, features ``python``, ``abi3`` and ``learning``.

The name and the features are written into pyproject.toml itself, rather than given to maturin
on the command line, so that the source archive of each distribution builds what its wheels
contain. Run it in a throwaway checkout (the release workflow does); it refuses a pyproject.toml
that does not look like the checked-in one.

    python scripts/release/set_distribution.py learning
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DISTRIBUTIONS = {
    "compiler": ("aicad-compiler", ["python", "abi3"]),
    "learning": ("aicad-learning", ["python", "abi3", "learning"]),
}

NAME = re.compile(r'^name = "aicad-compiler"$', re.MULTILINE)
FEATURES = re.compile(r'^features = \["python"\]$', re.MULTILINE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("distribution", choices=sorted(DISTRIBUTIONS))
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    args = parser.parse_args()

    name, features = DISTRIBUTIONS[args.distribution]
    text = args.pyproject.read_text()
    if len(NAME.findall(text)) != 1 or len(FEATURES.findall(text)) != 1:
        sys.exit(f"{args.pyproject}: expected exactly one `name = \"aicad-compiler\"` and one "
                 "`features = [\"python\"]` line; was it already changed?")
    text = NAME.sub(f'name = "{name}"', text)
    text = FEATURES.sub("features = [" + ", ".join(f'"{f}"' for f in features) + "]", text)
    args.pyproject.write_text(text)
    print(f"{args.pyproject}: {name}, features {features}")


if __name__ == "__main__":
    main()
