"""The public pipeline: a graph, its candidates, their parities, the AMChI string.

The functions mirror protomol's pipeline and names (D43): `from_geometry` or
`from_ts_geometries` gives a `Graph`, `low_t` its candidates, `with_parities` their
local parities, and `canonical_string` the string and the atom map. Inside, the core
`string(geometry, connectivity, candidates)` of D9 stays, private.

The components are written one by one and joined as the old AutoMol joins them
(`amchi.base.sorted_join`): sorted by the old sort key, highest first, with repeated
layers written once behind a multiplier (`2*`).
"""

import itertools
from collections import Counter
from collections.abc import Collection, Sequence

import numpy as np

from ._candidates import add_bond_candidate as _add_bond_candidate
from ._candidates import candidates as _candidates
from ._candidates import remove_candidate as _remove_candidate
from ._canon import CanonicalForm, canonical_forms
from ._connect import connectivity as _connectivity
from ._connect import ts_connectivity as _ts_connectivity
from ._element import valence
from ._graph import MolGraph, explicit_graph, implicit_graph, with_stereo
from ._layers import component_layers, component_string
from ._parity import local_stereo
from ._types import (
    AtomStereo,
    BondStereo,
    Candidates,
    Connectivity,
    GeometryLike,
    Graph,
    GraphLike,
    StereoGraph,
    UnsupportedChargeError,
)

_LETTERS = ("c", "h", "b", "t", "m", "s", "k", "f", "r")
"""The layers after the formula, in the order they are written."""


def from_geometry(geometry: GeometryLike) -> Graph:
    """The graph of a species, with its bonds perceived from the distances.

    The bonds are the old AutoMol's. The charge is the geometry's, if it has one.

    Raises:
        UnsupportedElementError: A symbol has no element data.
        ValueError: The coordinates aren't N x 3.

    Examples:
        >>> import amchi
        >>> from types import SimpleNamespace
        >>> # CHFClBr and its mirror image
        >>> chfclbr = SimpleNamespace(
        ...     symbols=["C", "H", "F", "Cl", "Br"],
        ...     coordinates=[
        ...         [0, 0, 0], [0, 0, 1.09], [1.31, 0, -0.46],
        ...         [-0.83, 1.44, -0.59], [-0.91, -1.58, -0.65],
        ...     ],
        ... )
        >>> graph = amchi.from_geometry(chfclbr)
        >>> graph.bonds
        ((0, 1), (0, 2), (0, 3), (0, 4))
        >>> amchi.canonical_string(amchi.with_parities(amchi.low_t(graph), chfclbr))
        ('AMChI=2S/CHBrClF/c2-1(3)4/h1H/t1-/m1/s1', (0, 4, 3, 2, 1))
        >>> chfclbr.coordinates = [[-x, y, z] for x, y, z in chfclbr.coordinates]
        >>> amchi.canonical_string(amchi.with_parities(amchi.low_t(graph), chfclbr))
        ('AMChI=2S/CHBrClF/c2-1(3)4/h1H/t1-/m0/s1', (0, 4, 3, 2, 1))
        >>> amchi.canonical_string(graph)[0]  # without stereo
        'AMChI=2S/CHBrClF/c2-1(3)4/h1H'
    """
    connectivity = _connectivity(geometry)
    return Graph(
        symbols=tuple(geometry.symbols),
        bonds=connectivity.bonds,
        charge=getattr(geometry, "charge", 0),
    )


def from_ts_geometries(
    geometry: GeometryLike,
    reactant_geometry: GeometryLike,
    product_geometry: GeometryLike,
) -> Graph:
    """The graph of a TS, with its breaking and forming bonds from its two sides.

    The three geometries are in the same atom order: the TS and its reactant side and
    product side, whose bonds are perceived as by `from_geometry`. A bond of the
    reactant side only is breaking, and one of the product side only is forming. The
    TS geometry is only checked for its atoms; it gives the parities later.

    Raises the errors of `from_geometry`, and `ValueError` if the atoms differ.

    Examples:
        >>> import amchi
        >>> from types import SimpleNamespace
        >>> symbols = ["C", "H", "H", "H", "H", "O", "H"]
        >>> ring = [[0, 0, 0.3], [1, 0, 0.3], [-0.5, 0.87, 0.3], [-0.5, -0.87, 0.3]]
        >>> # CH3 + H2O: H4 moves from O5 to C0
        >>> ts = SimpleNamespace(
        ...     symbols=symbols,
        ...     coordinates=[[0, 0, 0], *ring[1:], [0, 0, -1.3], [0, 0, -2.5],
        ...                  [0.9, 0, -2.8]],
        ... )
        >>> reactant = SimpleNamespace(
        ...     symbols=symbols,
        ...     coordinates=[[0, 0, 0], *ring[1:], [-0.5, 0.5, -3.2], [0, 0, -2.5],
        ...                  [0.9, 0, -2.8]],
        ... )
        >>> product = SimpleNamespace(
        ...     symbols=symbols,
        ...     coordinates=[[0, 0, 0], *ring[1:], [0, 0, -1.09], [0, 0, -3.2],
        ...                  [0.9, 0, -3.5]],
        ... )
        >>> graph = amchi.from_ts_geometries(ts, reactant, product)
        >>> graph.breaking, graph.forming
        (((4, 5),), ((0, 4),))
        >>> amchi.canonical_string(graph)[0]
        'AMChI=2S/CH5O/c1-3-2/h2H,1H3/k3-2/f3-1/r0'
        >>> reverse = amchi.from_ts_geometries(ts, product, reactant)
        >>> amchi.canonical_string(reverse)[0]
        'AMChI=2S/CH5O/c1-3-2/h2H,1H3/k3-2/f3-1/r1'
        >>> amchi.canonical_string(reverse, directed=False)[0]
        'AMChI=2S/CH5O/c1-3-2/h2H,1H3/k3-2/f3-1/r2'
    """
    if list(geometry.symbols) != list(reactant_geometry.symbols):
        msg = "The TS and reactant geometries have different atoms"
        raise ValueError(msg)
    connectivity = _ts_connectivity(reactant_geometry, product_geometry)
    return Graph(
        symbols=tuple(geometry.symbols),
        bonds=(*connectivity.bonds, *connectivity.breaking, *connectivity.forming),
        breaking=connectivity.breaking,
        forming=connectivity.forming,
        charge=getattr(geometry, "charge", 0),
    )


def low_t(graph: GraphLike) -> StereoGraph:
    """The graph with its stereo candidates, whose parities are not yet read.

    The candidates follow the low-temperature principle (D41, D42), on the graph alone.
    Any object with protomol's graph fields is accepted (see `GraphLike`). A
    `StereoGraph` is returned as it is, so that its corrections are kept.

    Raises:
        UnsupportedChargeError: The graph is charged.
        UnsupportedElementError: A symbol has no element data.

    Examples:
        >>> import amchi
        >>> # CHFClBr
        >>> graph = amchi.Graph(
        ...     symbols=["C", "F", "Cl", "Br", "H"],
        ...     bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
        ... )
        >>> amchi.low_t(graph).atom_stereo
        {0: AtomStereo(neighbors=(4, 1, 2, 3), parity=None, reverse_neighbors=None,
                       reverse_parity=None)}
    """
    if isinstance(graph, StereoGraph):
        return graph
    graph = _graph(graph)
    if graph.charge != 0:
        msg = f"Formal charges are out of scope: charge {graph.charge}"
        raise UnsupportedChargeError(msg)
    candidates = _candidates(graph.symbols, _connectivity_of(graph))
    atom_stereo = {
        atom: AtomStereo(
            neighbors=neighbors,
            reverse_neighbors=candidates.reverse_atoms.get(atom),
        )
        for atom, neighbors in candidates.atoms.items()
    }
    bond_stereo = {
        bond: BondStereo(
            neighbors=sides,
            parities=tuple((None,) * len(sides[1]) for _ in sides[0]),
        )
        for bond, sides in candidates.bonds.items()
    }
    return StereoGraph(**dict(graph), atom_stereo=atom_stereo, bond_stereo=bond_stereo)


def with_parities(graph: GraphLike, geometry: GeometryLike) -> StereoGraph:
    """The graph with its candidates' local parities read from the geometry.

    For a TS, the geometry is the TS's. A parity that is exactly zero stays `None`;
    `canonical_string` raises only if that candidate is a stereocenter. A graph that
    isn't a `StereoGraph` has no candidates, so nothing is read.

    Raises:
        ValueError: The geometry's atoms aren't the graph's, or its coordinates aren't
            N x 3, or a candidate's neighbors aren't those of its atom or bond.

    Examples:
        >>> import amchi
        >>> from types import SimpleNamespace
        >>> chfclbr = SimpleNamespace(
        ...     symbols=["C", "H", "F", "Cl", "Br"],
        ...     coordinates=[
        ...         [0, 0, 0], [0, 0, 1.09], [1.31, 0, -0.46],
        ...         [-0.83, 1.44, -0.59], [-0.91, -1.58, -0.65],
        ...     ],
        ... )
        >>> graph = amchi.low_t(amchi.from_geometry(chfclbr))
        >>> amchi.with_parities(graph, chfclbr).atom_stereo[0].parity
        False
    """
    graph = (
        graph if isinstance(graph, StereoGraph) else StereoGraph(**dict(_graph(graph)))
    )
    if list(geometry.symbols) != list(graph.symbols):
        msg = "The geometry's atoms aren't the graph's"
        raise ValueError(msg)
    candidates = _candidates_of(graph)
    _check(graph.symbols, geometry, _connectivity_of(graph), candidates)
    atom_stereo, bond_stereo = local_stereo(geometry, candidates)
    return graph.model_copy(
        update={"atom_stereo": atom_stereo, "bond_stereo": bond_stereo}
    )


def canonical_string(
    graph: GraphLike, *, directed: bool = True
) -> tuple[str, tuple[int, ...]]:
    """The AMChI string of a graph, and its atom map.

    The stereo layers (`b`, `t`, `m`, `s`) come from a `StereoGraph`'s parities; any
    other graph gives the string without them. No coordinates are read. A TS has the
    `k` (breaking) and `f` (forming) layers, as read in its canonical direction, and
    the `r` layer: `r0` if the given direction is the canonical one, `r1` if it is the
    reverse, and none if the two are equal. With `directed=False`, every TS ends in
    `r2` instead, so a TS and its reverse get one string (D44).

    `atom_map[k]` is the input index of the atom numbered `k` (0-based): first the
    atoms of the string, by their numbers, component after component, then each
    hydrogen left out of it (D19), in the order of the atoms they are bonded to.

    Raises:
        UnsupportedElementError: A symbol has no element data.
        IllDefinedParityError: A stereocenter's parity is `None`.
        ValueError: A candidate's neighbors aren't those of its atom or bond.

    Examples:
        >>> import amchi
        >>> water = amchi.Graph(symbols=["H", "O", "H"], bonds=[(0, 1), (1, 2)])
        >>> amchi.canonical_string(water)
        ('AMChI=2S/H2O/h1H2', (1, 0, 2))
    """
    graph = _graph(graph) if not isinstance(graph, Graph) else graph
    symbols = list(graph.symbols)
    for symbol in set(symbols):
        valence(symbol)  # raises UnsupportedElementError
    connectivity = _connectivity_of(graph)
    stereo = isinstance(graph, StereoGraph)
    candidates = _candidates_of(graph) if stereo else Candidates()
    _check_fit(symbols, connectivity, candidates)
    explicit = explicit_graph(symbols, connectivity)
    implicit = implicit_graph(explicit)
    if isinstance(graph, StereoGraph):
        with_stereo(implicit, graph.atom_stereo, graph.bond_stereo)
    forms = canonical_forms(implicit)
    string, order = _join(implicit, forms, directed=directed)
    return string, _atom_map(explicit, implicit, [forms[i] for i in order])


def add_bond_candidate(
    graph: StereoGraph,
    bond: Collection[int],
    sides: tuple[Sequence[int], Sequence[int]] | None = None,
) -> StereoGraph:
    """Add a bond candidate, whose parities are not yet read.

    The sides default to all the neighbors of each end, by ascending index. No filter
    is applied: a caller overrides the perception on purpose. Remove an atom candidate
    of the bond yourself where it applies. Read the parities afterwards
    (`with_parities`).

    Raises:
        ValueError: The pair isn't a bond, or one of its atoms has no other neighbor.

    Examples:
        >>> import amchi
        >>> # HN=N(O)OH, whose N=N bond isn't perceived as a candidate
        >>> graph = amchi.low_t(amchi.Graph(
        ...     symbols=["H", "N", "N", "O", "O", "H"],
        ...     bonds=[(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)],
        ... ))
        >>> graph.bond_stereo
        {}
        >>> amchi.add_bond_candidate(graph, (2, 1)).bond_stereo
        {(1, 2): BondStereo(neighbors=((0,), (3, 4)), parities=((None, None),))}
    """
    connectivity = _connectivity_of(graph)
    if sides is None:
        candidates = _add_bond_candidate(Candidates(), connectivity, bond)
    else:  # a bond given as (j, i) has its sides swapped
        candidates = Candidates(bonds={tuple(bond): sides})
        _check_fit(list(graph.symbols), connectivity, candidates)
    ((key, key_sides),) = candidates.bonds.items()
    stereo = BondStereo(
        neighbors=key_sides,
        parities=tuple((None,) * len(key_sides[1]) for _ in key_sides[0]),
    )
    bond_stereo = dict(sorted({**graph.bond_stereo, key: stereo}.items()))
    return graph.model_copy(update={"bond_stereo": bond_stereo})


def remove_candidate(graph: StereoGraph, key: int | Collection[int]) -> StereoGraph:
    """Remove an atom candidate (an index) or a bond candidate (a pair).

    Raises:
        KeyError: It isn't a candidate.

    Examples:
        >>> import amchi
        >>> graph = amchi.low_t(amchi.Graph(
        ...     symbols=["C", "F", "Cl", "Br", "H"],
        ...     bonds=[(0, 1), (0, 2), (0, 3), (0, 4)],
        ... ))
        >>> amchi.remove_candidate(graph, 0).atom_stereo
        {}
    """
    candidates = _remove_candidate(_candidates_of(graph), key)
    atom_stereo = {a: graph.atom_stereo[a] for a in candidates.atoms}
    bond_stereo = {b: graph.bond_stereo[b] for b in candidates.bonds}
    return graph.model_copy(
        update={"atom_stereo": atom_stereo, "bond_stereo": bond_stereo}
    )


def string(
    geometry: GeometryLike,
    connectivity: Connectivity,
    candidates: Candidates,
    *,
    stereo: bool = True,
) -> str:
    """The AMChI string of a species or a TS from its three inputs (the D9 core).

    With `stereo=False`, the candidates are ignored, and the string has no `b`, `t`,
    `m` or `s` layer.

    Raises:
        UnsupportedElementError: A symbol has no element data.
        IllDefinedParityError: A stereocenter's parity is exactly zero.
        ValueError: The inputs don't fit each other: the coordinates aren't N x 3,
            a bond names a missing atom, or a candidate's neighbors aren't the
            neighbors of its atom or bond (for a TS: aren't among them, over the
            breaking and forming bonds too).

    Examples:
        >>> from types import SimpleNamespace
        >>> from amchi._amchi import string
        >>> from amchi._types import Candidates, Connectivity
        >>> water = SimpleNamespace(
        ...     symbols=["O", "H", "H"],
        ...     coordinates=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
        ... )
        >>> string(water, Connectivity(bonds=[(0, 1), (0, 2)]), Candidates())
        'AMChI=2S/H2O/h1H2'
    """
    symbols = list(geometry.symbols)
    if not stereo:
        candidates = Candidates()
    _check(symbols, geometry, connectivity, candidates)
    graph = implicit_graph(explicit_graph(symbols, connectivity))
    with_stereo(graph, *local_stereo(geometry, candidates))
    forms = canonical_forms(graph)
    return _join(graph, forms)[0]


def _graph(graph: GraphLike) -> Graph:
    """A `Graph` from the five fields of any graph-like object."""
    if isinstance(graph, Graph):
        return Graph(**{k: getattr(graph, k) for k in Graph.model_fields})
    return Graph(
        symbols=tuple(graph.symbols),
        bonds=tuple(graph.bonds),
        breaking=tuple(getattr(graph, "breaking", ())),
        forming=tuple(getattr(graph, "forming", ())),
        charge=getattr(graph, "charge", 0),
    )


def _connectivity_of(graph: Graph) -> Connectivity:
    """The internal connectivity: the bonds present throughout, and the changes."""
    breaking, forming = set(graph.breaking), set(graph.forming)
    return Connectivity(
        bonds=set(graph.bonds) - breaking - forming,
        breaking=breaking,
        forming=forming,
    )


def _candidates_of(graph: StereoGraph) -> Candidates:
    """The internal candidates of a stereo graph."""
    return Candidates(
        atoms={a: s.neighbors for a, s in graph.atom_stereo.items()},
        reverse_atoms={
            a: s.reverse_neighbors
            for a, s in graph.atom_stereo.items()
            if s.reverse_neighbors is not None
        },
        bonds={b: s.neighbors for b, s in graph.bond_stereo.items()},
    )


def _atom_map(
    explicit: MolGraph, implicit: MolGraph, forms: Sequence[CanonicalForm]
) -> tuple[int, ...]:
    """The input index of each atom: those of the string, then the implicit Hs.

    The forms are in the joined order. An implicit hydrogen follows the position of
    the atom it is bonded to, ties by its input index.
    """
    nodes = [
        atom
        for form in forms
        for atom in sorted(form.numbers, key=form.numbers.__getitem__)
    ]
    position = {atom: k for k, atom in enumerate(nodes)}
    hydrogens = sorted(
        (atom for atom in explicit if atom not in implicit),
        key=lambda h: (position[next(iter(explicit[h]))], h),
    )
    return (*nodes, *hydrogens)


def _check(
    symbols: Sequence[str],
    geometry: GeometryLike,
    connectivity: Connectivity,
    candidates: Candidates,
) -> None:
    """Check the three inputs against each other."""
    for symbol in set(symbols):
        valence(symbol)  # raises UnsupportedElementError
    shape = np.shape(geometry.coordinates)
    if shape != (len(symbols), 3):
        msg = f"Expected {len(symbols)} x 3 coordinates, got {shape}"
        raise ValueError(msg)
    _check_fit(symbols, connectivity, candidates)


def _check_fit(
    symbols: Sequence[str], connectivity: Connectivity, candidates: Candidates
) -> None:
    """Check that the bonds name atoms, and the candidates' neighbors fit them."""
    # A species' candidate lists exactly its atom's or bond's neighbors. A TS's
    # lists those of one side or of several, so only some of all its neighbors.
    is_ts = bool(connectivity.breaking or connectivity.forming)
    fits = set.issubset if is_ts else set.__eq__
    neighbors: list[set[int]] = [set() for _ in symbols]
    for i, j in (*connectivity.bonds, *connectivity.breaking, *connectivity.forming):
        if j >= len(symbols):
            msg = f"A bond names a missing atom: {(i, j)}"
            raise ValueError(msg)
        neighbors[i].add(j)
        neighbors[j].add(i)
    for atoms in (candidates.atoms, candidates.reverse_atoms):
        for atom, atom_neighbors in atoms.items():
            if atom >= len(symbols) or not fits(set(atom_neighbors), neighbors[atom]):
                msg = f"An atom candidate's neighbors aren't its atom's: {atom}"
                raise ValueError(msg)
    for (i, j), (side_i, side_j) in candidates.bonds.items():
        if (
            j >= len(symbols)
            or i not in neighbors[j]
            or not fits(set(side_i), neighbors[i] - {j})
            or not fits(set(side_j), neighbors[j] - {i})
        ):
            msg = f"A bond candidate's neighbors aren't its bond's: {(i, j)}"
            raise ValueError(msg)


def _join(
    graph: MolGraph, forms: Sequence[CanonicalForm], *, directed: bool = True
) -> tuple[str, list[int]]:
    """The string of all components, sorted and joined as the old code does.

    Also returns the joined order of the components, as indices into `forms`. With
    `directed=False`, the `r` layer of a TS is `2` (D44).
    """
    layers = [component_layers(graph, form) for form in forms]
    symbols = _sorted_symbols({graph.nodes[k]["symbol"] for k in graph} | {"H"})
    keys = [_sort_key(graph, form, symbols) for form in forms]
    order = sorted(range(len(forms)), key=keys.__getitem__, reverse=True)
    layers = [layers[i] for i in order]

    joined = {"formula": _join_layer([x["formula"] for x in layers], "", ".")}
    for letter in _LETTERS:
        values = [x.get(letter, "") for x in layers]
        if not any(values):
            continue
        if letter == "m":
            joined[letter] = "".join(value or "." for value in values)
        elif letter == "s":
            joined[letter] = max((value for value in values if value), key=int)
        else:
            joined[letter] = _join_layer(values, "*", ";")
    is_ts = any(change for *_, change in graph.edges(data="change"))
    if is_ts and not directed:
        joined["r"] = "2"
    return component_string(joined), order


def _join_layer(values: Sequence[str], count_separator: str, separator: str) -> str:
    """Join one layer of each component, with a count before a repeated value.

    As the old `join_layer_strings`: equal neighbors are counted (`2*1H2`), and an
    empty value is kept as an empty slot between separators.
    """
    parts = []
    for value, group in itertools.groupby(values):
        count = len(list(group))
        if value:
            parts.append(f"{count}{count_separator}{value}" if count > 1 else value)
        else:
            parts.append(separator * (count - 1))
    return separator.join(parts)


def _sorted_symbols(symbols: set[str]) -> list[str]:
    """C first, then alphabetical: the old `argsort` doesn't put H second."""
    return sorted(symbols, key=lambda s: (s != "C", s))


def _sort_key(graph: MolGraph, form: CanonicalForm, symbols: Sequence[str]) -> tuple:
    """The old sort key of a component (`amchi.base.argsort`), from its layers.

    The formula counts, the neighbors and the hydrogen count of each atom by
    canonical number, the bond and atom parities in the order of their layers, and
    whether it is the inverted enantiomer. The charge, always 0 here, is left out.
    Before the last, unlike the old key: the breaking and forming bonds as read in the
    canonical direction, so that two components equal but for them are ordered by
    them, and not by their `m` (which reflecting flips; `rgd1:MR_242866_0`).
    """
    atoms = sorted(form.numbers, key=form.numbers.__getitem__)
    counts = Counter(graph.nodes[k]["symbol"] for k in atoms)
    counts["H"] += sum(graph.nodes[k]["hydrogens"] for k in atoms)
    formula = tuple(counts[s] for s in symbols)
    neighbors = [sorted(form.numbers[n] for n in graph[k]) for k in atoms]
    hydrogens = [graph.nodes[k]["hydrogens"] for k in atoms]
    bond_parities = [
        parity
        for _, parity in sorted(
            (sorted((form.numbers[i], form.numbers[j]), reverse=True), parity)
            for (i, j), parity in form.bond_parities.items()
        )
    ]
    atom_parities = [form.atom_parities[k] for k in atoms if k in form.atom_parities]
    changes = ("breaking", "forming")
    if form.is_canonical_direction is False:
        changes = changes[::-1]
    reacting = [
        sorted(
            sorted((form.numbers[i], form.numbers[j]), reverse=True)
            for i, j, change in graph.edges(atoms, data="change")
            if change == value
        )
        for value in changes
    ]
    # None (no m layer) sorts below both values, where the old code would fail
    inverted = (
        -1 if form.is_canonical_enantiomer is None else not form.is_canonical_enantiomer
    )
    return (
        formula,
        neighbors,
        hydrogens,
        bond_parities,
        atom_parities,
        reacting,
        inverted,
    )
