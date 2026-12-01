"""The input models and the GeometryLike protocol."""

from collections.abc import Sequence
from typing import Any, Protocol, Self

from numpy.typing import ArrayLike
from pydantic import BaseModel, Field, field_validator, model_validator

from ._element import AmchiError

type Bond = tuple[int, int]
"""A bond, as a pair of atom indices `(i, j)` with `i < j`."""


class IllDefinedParityError(AmchiError):
    """A stereocenter whose parity the coordinates don't define.

    Examples:
        >>> import amchi
        >>> from types import SimpleNamespace
        >>> # CHFClBr with the four substituents in one plane
        >>> flat = SimpleNamespace(
        ...     symbols=["C", "H", "F", "Cl", "Br"],
        ...     coordinates=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        ... )
        >>> graph = amchi.low_t(amchi.from_geometry(flat))
        >>> graph = amchi.with_parities(graph, flat)
        >>> amchi.canonical_string(graph)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        amchi._types.IllDefinedParityError: ...
    """


class GeometryLike(Protocol):
    """Anything with atomic symbols and Cartesian coordinates (N x 3, Å).

    Examples:
        >>> import amchi
        >>> from types import SimpleNamespace
        >>> helium = SimpleNamespace(symbols=["He"], coordinates=[[0, 0, 0]])
        >>> amchi.from_geometry(helium)
        Graph(symbols=('He',), bonds=(), breaking=(), forming=(), charge=0)
    """

    @property
    def symbols(self) -> Sequence[str]:
        """The atomic symbols."""
        ...

    @property
    def coordinates(self) -> ArrayLike:
        """The coordinates, N x 3 in Å."""
        ...


def _sorted_pair(pair: Any) -> Any:  # noqa: ANN401
    try:
        return tuple(sorted(pair))
    except TypeError:
        return pair  # left for pydantic to reject


class Connectivity(BaseModel, frozen=True):
    """The bonds of a species or a transition state.

    `bonds` are the bonds present throughout. A TS also has `breaking` and `forming`
    bonds, which are not repeated in `bonds`: the reactant has `bonds + breaking` and
    the product `bonds + forming`. Each pair is sorted to `(i, j)` with `i < j`.

    Examples:
        >>> from amchi._types import Connectivity
        >>> Connectivity(bonds=[[1, 0], [0, 2]]).bonds
        ((0, 1), (0, 2))
    """

    bonds: tuple[Bond, ...]
    breaking: tuple[Bond, ...] = ()
    forming: tuple[Bond, ...] = ()

    @field_validator("bonds", "breaking", "forming", mode="before")
    @classmethod
    def _sort(cls, pairs: Any) -> Any:  # noqa: ANN401
        try:
            return tuple(sorted(_sorted_pair(pair) for pair in pairs))
        except TypeError:
            return pairs  # left for pydantic to reject

    @model_validator(mode="after")
    def _check(self) -> Self:
        pairs = [*self.bonds, *self.breaking, *self.forming]
        for i, j in pairs:
            if i < 0 or i == j:
                msg = f"Invalid bond: {(i, j)}"
                raise ValueError(msg)
        if len(set(pairs)) != len(pairs):
            repeated = sorted({p for p in pairs if pairs.count(p) > 1})
            msg = f"Bonds listed more than once: {repeated}"
            raise ValueError(msg)
        return self


class Candidates(BaseModel, frozen=True):
    """The stereocenter candidates, each with its stereo-determining neighbors.

    `atoms` maps an atom to its 3 or 4 neighbors. `bonds` maps a bond `(i, j)` to
    the neighbors of `i`, then of `j`, without the other bond atom (1 to 4 on each
    side: 4 in a TS where `i` swaps both its other neighbors). Any neighbor order is
    valid: a local parity is measured against the order given. A bond given as
    `(j, i)` is sorted, with its two sides swapped.

    For a TS, `atoms` holds the reactant-side neighbors, or the product-side ones if
    the atom is tetrahedral only there. `reverse_atoms` holds the product-side
    neighbors of an atom that is tetrahedral on both sides with different neighbors;
    reading the TS reversed uses them. Each of its keys is also a key of `atoms`.

    Examples:
        >>> from amchi._types import Candidates
        >>> candidates = Candidates(bonds={(3, 1): ([4], [0, 5])})
        >>> candidates.bonds
        {(1, 3): ((0, 5), (4,))}
    """

    atoms: dict[int, tuple[int, ...]] = Field(default_factory=dict)
    reverse_atoms: dict[int, tuple[int, ...]] = Field(default_factory=dict)
    bonds: dict[Bond, tuple[tuple[int, ...], tuple[int, ...]]] = Field(
        default_factory=dict
    )

    @field_validator("bonds", mode="before")
    @classmethod
    def _sort_bonds(cls, bonds: Any) -> Any:  # noqa: ANN401
        if not isinstance(bonds, dict):
            return bonds
        sorted_bonds = {}
        for bond, sides in bonds.items():
            if isinstance(bond, Sequence) and len(bond) == 2 and bond[0] > bond[1]:  # noqa: PLR2004
                sorted_bonds[(bond[1], bond[0])] = tuple(reversed(sides))
            else:
                sorted_bonds[bond] = sides
        return sorted_bonds

    @model_validator(mode="after")
    def _check(self) -> Self:
        for atom, neighbors in [*self.atoms.items(), *self.reverse_atoms.items()]:
            if len(neighbors) not in (3, 4) or not _distinct(atom, *neighbors):
                msg = f"An atom candidate needs 3 or 4 distinct neighbors: {atom}"
                raise ValueError(msg)
        if extra := sorted(set(self.reverse_atoms) - set(self.atoms)):
            msg = f"Reverse neighbors of atoms that aren't candidates: {extra}"
            raise ValueError(msg)
        for bond, sides in self.bonds.items():
            ok = _distinct(*bond) and all(
                1 <= len(side) <= 4 and _distinct(*bond, *side)  # noqa: PLR2004
                for side in sides
            )
            if not ok:
                msg = f"A bond candidate needs 1 to 4 distinct neighbors a side: {bond}"
                raise ValueError(msg)
        return self


def _distinct(*atoms: int) -> bool:
    return len(set(atoms)) == len(atoms) and min(atoms) >= 0


class UnsupportedChargeError(AmchiError):
    """A charged graph: formal charges are out of scope.

    Examples:
        >>> import amchi
        >>> hydroxide = amchi.Graph(symbols=["O", "H"], bonds=[(0, 1)], charge=-1)
        >>> amchi.low_t(hydroxide)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        amchi._types.UnsupportedChargeError: ...
    """


class AtomStereo(BaseModel, frozen=True):
    """The stereo of an atom candidate: its neighbors and its local parity.

    A TS atom that is a candidate on both sides with different neighbors (D26) also has
    its product-side neighbors and their local parity, used when the TS is read
    reversed. A parity is `None` until it is read, or if it is ill-defined.

    Examples:
        >>> import amchi
        >>> amchi.AtomStereo(neighbors=(1, 2, 3, 4), parity=True).parity
        True
    """

    neighbors: tuple[int, ...]
    parity: bool | None = None
    reverse_neighbors: tuple[int, ...] | None = None
    reverse_parity: bool | None = None


class BondStereo(BaseModel, frozen=True):
    """The stereo of a bond candidate: the neighbors of each end and a parity table.

    `parities[i][j]` is the local parity with `neighbors[0][i]` and `neighbors[1][j]`
    as the reference neighbors (D27); `None` until it is read, or if it is ill-defined.

    Examples:
        >>> import amchi
        >>> amchi.BondStereo(neighbors=((0,), (3,)), parities=((True,),)).parities
        ((True,),)
    """

    neighbors: tuple[tuple[int, ...], tuple[int, ...]]
    parities: tuple[tuple[bool | None, ...], ...]


class GraphLike(Protocol):
    """Anything with protomol's graph fields: `symbols` and `bonds`.

    `breaking`, `forming` (empty for a species) and `charge` (0) are read if present,
    so a protomol `MolGraph` or `ReactionGraph` is one. Nothing else is read.
    """

    @property
    def symbols(self) -> Sequence[str]:
        """The atomic symbols."""
        ...

    @property
    def bonds(self) -> Sequence[Sequence[int]]:
        """Every bond, as pairs of atom indices."""
        ...


class Graph(BaseModel, frozen=True):
    """A species or TS graph, with protomol's field names and bond convention.

    `bonds` is every bond; `breaking` and `forming` are disjoint subsets of it (empty
    for a species): the reactant side is `bonds` without `forming`, the product side
    `bonds` without `breaking`. Hydrogens are explicit. Each pair is sorted.

    Examples:
        >>> import amchi
        >>> graph = amchi.Graph(
        ...     symbols=["H", "H", "H"],
        ...     bonds=[(1, 0), (1, 2)],
        ...     breaking=[(0, 1)],
        ...     forming=[(2, 1)],
        ... )
        >>> graph.bonds, graph.forming
        (((0, 1), (1, 2)), ((1, 2),))
    """

    symbols: tuple[str, ...]
    bonds: tuple[Bond, ...]
    breaking: tuple[Bond, ...] = ()
    forming: tuple[Bond, ...] = ()
    charge: int = 0

    @field_validator("bonds", "breaking", "forming", mode="before")
    @classmethod
    def _sort(cls, pairs: Any) -> Any:  # noqa: ANN401
        try:
            return tuple(sorted(_sorted_pair(pair) for pair in pairs))
        except TypeError:
            return pairs  # left for pydantic to reject

    @model_validator(mode="after")
    def _check(self) -> Self:
        for pairs in (self.bonds, self.breaking, self.forming):
            if len(set(pairs)) != len(pairs):
                msg = f"Bonds listed more than once: {pairs}"
                raise ValueError(msg)
        for i, j in self.bonds:
            if i < 0 or i == j or j >= len(self.symbols):
                msg = f"Invalid bond: {(i, j)}"
                raise ValueError(msg)
        breaking, forming = set(self.breaking), set(self.forming)
        if not (breaking | forming) <= set(self.bonds) or breaking & forming:
            msg = "Breaking and forming bonds must be disjoint subsets of the bonds"
            raise ValueError(msg)
        return self


class StereoGraph(Graph, frozen=True):
    """A graph with its stereo candidates and their local parities.

    `atom_stereo` maps an atom candidate to its stereo, and `bond_stereo` a bond
    candidate (one of `bonds`) to its stereo. A parity is `None` until
    `with_parities` reads it, or if it is ill-defined.

    Examples:
        >>> import amchi
        >>> # FN=NF
        >>> graph = amchi.Graph(
        ...     symbols=["F", "N", "N", "F"], bonds=[(0, 1), (1, 2), (2, 3)]
        ... )
        >>> amchi.low_t(graph).bond_stereo
        {(1, 2): BondStereo(neighbors=((0,), (3,)), parities=((None,),))}
    """

    atom_stereo: dict[int, AtomStereo] = Field(default_factory=dict)
    bond_stereo: dict[Bond, BondStereo] = Field(default_factory=dict)
