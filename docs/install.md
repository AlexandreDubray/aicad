---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Installation

`aicad` is a Rust crate, and a Python package of the same name built from it. Install the one you need.

## Python

```
pip install aicad-compiler     # the compiler, sampling and the belief-propagation search
pip install aicad-learning     # all of it, plus training and the neural searches
```

Both install the same module, `import aicad`, so install **one of the two**:

- **`aicad-compiler`** has the modelling, the compiler and the diagrams, and the local search with
  belief propagation (`BeliefPropagationSearch`). It has no heavy dependency.
- **`aicad-learning`** adds training and the neural searches (`NeuralPriorSearch`,
  `NeuralPriorBPSearch`, `NeuralRelaxedMddSearch`, `aicad.learning`). It embeds the deep-learning
  framework [burn](https://burn.dev).

To move from one to the other, uninstall the first: `pip uninstall aicad-compiler`, then
`pip install aicad-learning`. With both installed, the last one overwrites the other, and
`import aicad` warns about it.

`aicad.HAS_LEARNING` tells which one is installed. Asking `aicad-compiler` for something that needs
`aicad-learning` raises `FeatureUnavailableError`, with a message saying so.

```{code-cell} python
import aicad as ac

print(ac.__version__, "- learning included:", ac.HAS_LEARNING, "- on a GPU:", ac.cuda_available())
```

### Supported platforms

Both packages need Python 3.11 or later. One wheel per platform serves every Python version from
3.11 on.

| Platform | `aicad-compiler` | `aicad-learning` |
|---|---|---|
| Linux x86_64 | yes | yes, CPU and CUDA GPU |
| Linux aarch64 | yes | from source |
| Windows x86_64 | yes | yes, CPU and CUDA GPU |
| macOS, Apple silicon | yes | yes, CPU only |

On another platform, pip builds the package from its source archive, which needs a
[Rust toolchain](https://rustup.rs). `aicad-compiler` builds in a few minutes; `aicad-learning`
takes much longer, because of burn.

### GPU

With `aicad-learning` on Linux or Windows, training and the neural searches run on an NVIDIA GPU
when one can be used, and on the CPU otherwise. Nothing CUDA-specific is installed with the
package: the CUDA libraries are looked up when the library first needs them. Using the GPU needs
the NVIDIA driver and the CUDA runtime compiler (NVRTC), which comes with the
[CUDA toolkit](https://developer.nvidia.com/cuda-downloads). `aicad.cuda_available()` tells
whether the GPU is used.

## Rust

```
cargo add aicad                       # the compiler, belief propagation, local search
cargo add aicad --features learning   # and the neural networks, their training and the neural searches
```

The `learning` feature pulls in [burn](https://burn.dev), which takes a long time to compile, and is
off by default, as for the Python package. The code that needs it is gated with
`#[cfg(feature = "learning")]`, and the Rust guide marks the chapter that needs it. On Linux and
Windows it includes burn's CUDA backend; building needs no CUDA installation, since the CUDA
libraries are loaded at run time, and `aicad::neural::cuda_available` tells whether a GPU is used.
The `python` feature only builds the Python bindings: a Rust program never needs it.

## Building from source

From a checkout, with [maturin](https://www.maturin.rs):

```
maturin develop                                 # aicad-compiler
maturin develop --features python,learning      # with learning, as aicad-learning
```

A `--features` given on the command line replaces the list in `pyproject.toml`, so `python` has to
be named again. Both builds install under the name `aicad-compiler`; `aicad.HAS_LEARNING` tells
them apart.

To run the Python tests, `pip install -r requirements.txt`; to build this documentation,
`pip install -r docs/requirements.txt` and `sphinx-build -W docs docs/_build` (it needs the
learning build, since the guide runs the training).
