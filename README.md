# amchi

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Typing: ty](https://img.shields.io/badge/typing-ty-EFC621.svg)](https://github.com/astral-sh/ty)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-border.json)](https://github.com/copier-org/copier)

amchi computes the AMChI string of a species (minimum) or a transition state from a 3D structure.
It is a small, standalone rewrite of the AMChI of the old AutoMol (Copan et al., *J. Phys. Chem. A* 2024).

## Installation

Installation instructions...

## Usage

The pipeline mirrors protomol's names, without depending on protomol:

```python
import amchi

graph = amchi.from_geometry(geometry)  # Graph; or from_ts_geometries, or protomol's
graph = amchi.low_t(graph)  # StereoGraph: the stereo candidates
graph = amchi.with_parities(graph, geometry)  # their local parities
value, atom_map = amchi.canonical_string(graph)  # directed=False: a TS ends in /r2
```

Corrections are graph edits before `with_parities`: `add_bond_candidate(graph, bond)` and `remove_candidate(graph, key)`.
See the user guide (`user_guide/using-amchi.qmd`).

## Contributing

Pull requests are welcome. For major changes, please open an issue first
to discuss what you would like to change.

## Credits

This package was created with [copier](https://copier.readthedocs.io/) and the [avcopan/copier-pixi-python](https://github.com/avcopan/copier-pixi-python) project template.
