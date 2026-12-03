# Releasing

A release publishes the crate `aicad` on crates.io and two Python distributions on PyPI, built
from the same commit:

| Distribution | Cargo features | Wheels |
|---|---|---|
| `aicad-compiler` | `python`, `abi3` | Linux x86_64 and aarch64, Windows x86_64, macOS arm64 |
| `aicad-learning` | `python`, `abi3`, `learning` | Linux x86_64, Windows x86_64, macOS arm64 |

Both install the module `aicad`. The checked-in `pyproject.toml` is the one of `aicad-compiler`
without `abi3`, which is what a local `maturin develop` wants; the release workflow rewrites the
name and the features with `scripts/release/set_distribution.py` before building each
distribution, so that its source archive builds what its wheels contain.

**abi3.** The wheels use the stable ABI of Python from 3.11 on: one wheel per platform serves
every later Python. The `abi3` feature turns it on; local builds leave it off and keep the
version-specific build.

**CUDA.** On every platform but macOS, `learning` includes burn's CUDA backend (a target-specific
dependency in `Cargo.toml`). The CUDA libraries are loaded at run time, so the wheels are built on
machines without CUDA, and a machine without a usable GPU runs on the CPU.

## Steps

1. Set the version in `Cargo.toml` (`pyproject.toml` takes it from there), for instance
   `1.0.0` or `1.1.0-rc.1`, and commit.
2. Optionally, try the build first: *Actions*, *release*, *Run workflow* on the branch. It builds
   and tests every wheel and releases nothing.
3. Tag the commit and push the tag: `git tag v1.0.0 && git push origin v1.0.0`. The workflow
   `.github/workflows/release.yml` then:
   - checks that the tag matches the version of `Cargo.toml`;
   - builds every wheel and the two source archives;
   - installs every wheel alone in a fresh environment, on Python 3.11 and on the newest
     Python, and runs `scripts/release/smoke_test.py` on it;
   - drafts a GitHub release with all the files.
4. Read the draft release, edit its notes, and publish it.

Publishing to PyPI and crates.io runs in the same workflow, by trusted publishing (no token is
stored), once it is switched on: the repository variables `PUBLISH_PYPI` and `PUBLISH_CRATES`
set to `true`, and the trusted publishers configured on PyPI (for both distributions, with the
environment `pypi`) and on crates.io, as the comments of the workflow describe.
