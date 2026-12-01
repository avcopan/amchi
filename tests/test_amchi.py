"""Tests for the public pipeline, against the old strings.

A string equals the old one except for the version prefix and the c layer (D24). The
c layer must describe the same graph in the same canonical numbers as the old one;
the writer itself is tested against InChI in `test__layers.py`.
"""

import functools
import gzip
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import ArrayLike
from pydantic import ValidationError

import amchi
from amchi import _amchi, _candidates, _connect
from amchi._types import Bond, Candidates, Connectivity

from .test__layers import _inchi_graph

DATA = Path(__file__).parent / "data"


@dataclass
class Geometry:
    """A minimal GeometryLike."""

    symbols: list[str]
    coordinates: ArrayLike


def _from_geometry(geometry: Geometry, *, stereo: bool = True) -> str:
    """The string of a species through the public pipeline."""
    graph = amchi.from_geometry(geometry)
    if stereo:
        graph = amchi.with_parities(amchi.low_t(graph), geometry)
    return amchi.canonical_string(graph)[0]


def _from_ts_geometries(
    geometry: Geometry,
    reactant_geometry: Geometry,
    product_geometry: Geometry,
    *,
    stereo: bool = True,
) -> str:
    """The string of a TS through the public pipeline, its parities from the TS."""
    graph = amchi.from_ts_geometries(geometry, reactant_geometry, product_geometry)
    if stereo:
        graph = amchi.with_parities(amchi.low_t(graph), geometry)
    return amchi.canonical_string(graph)[0]


def _c_graphs(layer: str) -> list[set[tuple[int, int]]]:
    """The bonds of each component of a c layer, with multipliers expanded."""
    graphs = []
    for part in layer.split(";"):
        count, _, value = part.rpartition("*")
        graph = _inchi_graph(value)
        graphs += [{tuple(sorted(e)) for e in graph.edges}] * int(count or 1)
    return graphs


def _assert_old(string: str, old: str, name: str) -> None:
    """The string equals the old one but for the prefix and the writing of c."""
    prefix, *layers = string.split("/")
    old_prefix, *old_layers = old.split("/")
    assert (prefix, old_prefix) == ("AMChI=2S", "AMChI=1"), name
    c_layers = [x[1:] for x in layers if x.startswith("c")]
    old_c_layers = [x[1:] for x in old_layers if x.startswith("c")]
    assert list(map(_c_graphs, c_layers)) == list(map(_c_graphs, old_c_layers)), name
    rest = [x for x in layers if not x.startswith("c")]
    old_rest = [x for x in old_layers if not x.startswith("c")]
    assert rest == old_rest, name


def _assert_old_or_new(
    string: str, old: str, low_t: dict[str, dict], name: str
) -> None:
    """The old string, or the new one where D41 or D42 changes it."""
    if name in low_t:
        assert string == low_t[name]["new"], name
    else:
        _assert_old(string, old, name)


def _without_stereo(string: str) -> str:
    return "/".join(x for x in string.split("/") if x[0] not in "btms")


def _shuffled(geometry: Geometry, rng: np.random.Generator) -> Geometry:
    order = rng.permutation(len(geometry.symbols))
    symbols = [geometry.symbols[k] for k in order]
    return Geometry(symbols, np.asarray(geometry.coordinates)[order])


@pytest.fixture(scope="module")
def species(records: list[dict]) -> list[dict]:
    """The 600 species, each with its geometry and its string from `from_geometry`."""
    result = []
    for record in records:
        if record["kind"] != "ts":
            geometry = Geometry(record["symbols"], record["xyz"])
            string = _from_geometry(geometry)
            result.append(record | {"geometry": geometry, "amchi": string})
    assert len(result) == 600
    return result


@pytest.fixture(scope="module")
def transition_states(records: list[dict]) -> list[dict]:
    """The 300 TSs as sampled, each with its connectivity and its string.

    The string goes through the public pipeline, from a graph with the old bonds.
    """
    result = []
    for record in records:
        if record["kind"] == "ts":
            old = record["old"]
            geometry = Geometry(record["symbols"], record["xyz"])
            connectivity = Connectivity(
                bonds=old["bonds"], breaking=old["breaking"], forming=old["forming"]
            )
            graph = amchi.Graph(
                symbols=record["symbols"],
                bonds=[*old["bonds"], *old["breaking"], *old["forming"]],
                breaking=old["breaking"],
                forming=old["forming"],
            )
            graph = amchi.with_parities(amchi.low_t(graph), geometry)
            string, _ = amchi.canonical_string(graph)
            result.append(
                record
                | {"geometry": geometry, "connectivity": connectivity, "amchi": string}
            )
    assert len(result) == 300
    return result


@pytest.fixture(scope="module")
def ts_differences() -> dict[str, dict]:
    """The TSs whose new strings differ from the old ones (D28, D29), by id."""
    cases = json.loads((DATA / "ts_differences.json").read_text())
    return {case["id"]: case for case in cases}


@pytest.fixture(scope="module")
def ring_differences() -> dict[str, dict]:
    """The 12 species whose strings gain para-stereocenters (D32, D33), by id."""
    cases = json.loads((DATA / "ring_stereo_differences.json").read_text())
    return {case["id"]: case for case in cases}


@pytest.fixture(scope="module")
def components() -> list[dict]:
    """Species of the sample put together, written by `baseline/dump_components.py`."""
    return json.loads((DATA / "components.json").read_text())


def test__from_geometry(
    species: list[dict],
    ring_differences: dict[str, dict],
    low_t: dict[str, dict[str, dict]],
) -> None:
    """The 600 species give the old strings (D13), with the c layer of D24.

    The 12 with a para-stereocenter (D32, D33) and the 148 whose candidates D41 or D42
    change (65 closed shells, 83 radicals) give the new strings of the fixtures. One,
    `stjohn:53107_0`, is in both, and gives the string of D41.
    """
    changed = {k for k, v in low_t["records"].items() if isinstance(v["new"], str)}
    assert len(changed) == 148
    for record in species:
        if record["id"] in changed:
            assert record["amchi"] == low_t["records"][record["id"]]["new"]
        elif record["id"] in ring_differences:
            case = ring_differences[record["id"]]
            assert record["amchi"] == case["new"], record["id"]
            assert case["old"] != case["new"], record["id"]
        else:
            _assert_old(record["amchi"], record["old"]["amchi"], record["id"])


VARIANTS = ("forward", "reversed", "mirrored", "reversed_mirrored")


def _variant(
    geometry: Geometry, connectivity: Connectivity, variant: str
) -> tuple[Geometry, Connectivity]:
    """A TS reversed (breaking and forming swapped), mirrored (x negated), or both."""
    if "reversed" in variant:
        connectivity = Connectivity(
            bonds=connectivity.bonds,
            breaking=connectivity.forming,
            forming=connectivity.breaking,
        )
    if "mirrored" in variant:
        coordinates = np.asarray(geometry.coordinates) * [-1, 1, 1]
        geometry = Geometry(geometry.symbols, coordinates)
    return geometry, connectivity


def _ts_string(geometry: Geometry, connectivity: Connectivity) -> str:
    candidates = _candidates.candidates(geometry.symbols, connectivity)
    return _amchi.string(geometry, connectivity, candidates)


@pytest.fixture(scope="module")
def ts_variants(transition_states: list[dict]) -> dict[str, dict[str, str]]:
    """The strings of the four variants of the 300 TSs, by id and variant."""
    return {
        record["id"]: {
            variant: _ts_string(
                *_variant(record["geometry"], record["connectivity"], variant)
            )
            for variant in VARIANTS
        }
        for record in transition_states
    }


def _assert_variants(
    strings: dict[str, str],
    old: dict[str, str],
    difference: dict | None,
    name: str,
    low_t: dict | None = None,
) -> int:
    """Each variant gives the old string, or the new one of the differences files.

    The strings that D41 and D42 change (`low_t`) take precedence. Returns the number of
    new strings of D28 and D29.
    """
    differing, new = (
        (difference["differing"], difference["new"]) if difference else ([], {})
    )
    for variant in VARIANTS:
        if low_t is not None:
            assert strings[variant] == low_t["new"][variant], (name, variant)
        elif variant in differing:
            assert strings[variant] == new[variant], (name, variant)
        else:
            _assert_old(strings[variant], old[variant], f"{name} {variant}")
    return len(differing)


def test__string__ts(
    transition_states: list[dict],
    ts_variants: dict[str, dict[str, str]],
    ts_differences: dict[str, dict],
    low_t: dict[str, dict[str, dict]],
) -> None:
    """The four variants of the 300 TSs give the old strings, but for 34 (D28, D29).

    That is 1,166 old strings and the 34 new ones of the differences file, except for
    the 106 TSs whose candidates D41 changes, which give the strings of its fixture.
    These include TSs with two components (`/k;3-2,5-1/f;5-3/r;0`) and with the
    canonical direction the reverse of the given one (`/r1`).
    """
    old_variants = {
        x["id"]: x for x in json.loads((DATA / "ts_variants.json").read_text())
    }
    differing = 0
    for record in transition_states:
        name = record["id"]
        assert old_variants[name]["forward"] == record["old"]["amchi"], name
        differing += _assert_variants(
            ts_variants[name],
            old_variants[name],
            ts_differences.get(name),
            name,
            low_t["records"].get(name),
        )
    assert sum(not isinstance(v["new"], str) for v in low_t["records"].values()) == 106
    assert differing == 34
    assert len(ts_differences) == 11


def test__string__ts__old_tests() -> None:
    """The four variants of the nine TSs of the old tests give the old strings.

    These include radical TSs and halogens, which the sample lacks.
    """
    cases = json.loads((DATA / "ts_hand_cases.json").read_text())
    assert len(cases) == 9
    for case in cases:
        geometry = Geometry(case["symbols"], case["xyz"])
        connectivity = Connectivity(
            bonds=case["bonds"], breaking=case["breaking"], forming=case["forming"]
        )
        strings = {
            variant: _ts_string(*_variant(geometry, connectivity, variant))
            for variant in VARIANTS
        }
        assert _assert_variants(strings, case, None, case["id"]) == 0


def _layer_digits(string: str, layer: str) -> tuple[str, str]:
    """The string with the digits of a one-digit layer removed, and those digits."""
    pattern = rf"/{layer}([0-9;*.]*)(?=/|$)"
    digits = "".join(re.findall(pattern, string))
    return re.sub(pattern, f"/{layer}", string), digits


SWAP_01 = str.maketrans("01", "10")

# The TSs whose mirror image is their own reverse (D29)
MIRROR_IS_REVERSE = {
    "rgd1:MR_35814_1",
    "rgd1:MR_448099_1",
    "rgd1:MR_103507_0",
    "rgd1:MR_323646_1",
}


def test__string__ts__reversed_and_mirrored(
    ts_variants: dict[str, dict[str, str]],
) -> None:
    """Reversing changes the digits of r only; reflecting those of m only.

    A TS whose two directions are equal has no r layer, so reversing changes nothing.
    The exception: a TS whose mirror image is its reverse has no m layer, and
    reflecting it gives the reversed string.
    """
    for name, strings in ts_variants.items():
        forward = strings["forward"]
        rest, r = _layer_digits(forward, "r")
        reversed_rest, reversed_r = _layer_digits(strings["reversed"], "r")
        assert reversed_rest == rest, name
        assert r.translate(SWAP_01) == reversed_r, name
        if name in MIRROR_IS_REVERSE:
            assert "/m" not in forward, name
            assert strings["mirrored"] == strings["reversed"], name
            assert strings["reversed_mirrored"] == forward, name
            continue
        rest, m = _layer_digits(forward, "m")
        mirrored_rest, mirrored_m = _layer_digits(strings["mirrored"], "m")
        assert mirrored_rest == rest, name
        assert m.translate(SWAP_01) == mirrored_m, name
    without_r = {name for name, x in ts_variants.items() if "/r" not in x["forward"]}
    assert without_r == {"rgd1:MR_348096_1", "rgd1:MR_573487_1"}


def _shuffled_ts(
    geometry: Geometry, connectivity: Connectivity, rng: np.random.Generator
) -> tuple[Geometry, Connectivity]:
    order = rng.permutation(len(geometry.symbols))
    index = {int(old): new for new, old in enumerate(order)}

    def renumber(bonds: Sequence[Bond]) -> list[Bond]:
        pairs = ((index[i], index[j]) for i, j in bonds)
        return [(min(pair), max(pair)) for pair in pairs]

    shuffled = Connectivity(
        bonds=renumber(connectivity.bonds),
        breaking=renumber(connectivity.breaking),
        forming=renumber(connectivity.forming),
    )
    coordinates = np.asarray(geometry.coordinates)[order]
    return Geometry([geometry.symbols[k] for k in order], coordinates), shuffled


def test__string__ts__shuffled(transition_states: list[dict]) -> None:
    """Shuffling the atoms of a TS leaves its string unchanged."""
    rng = np.random.default_rng(0)
    for record in transition_states:
        for _ in range(2):
            shuffled = _shuffled_ts(record["geometry"], record["connectivity"], rng)
            assert _ts_string(*shuffled) == record["amchi"], record["id"]


def test__string__ts__stereo_false(transition_states: list[dict]) -> None:
    """Without stereo, a TS string has no b, t, m or s layer.

    It is the stereo string without them, except where the stereo decides the
    direction: then the direction is chosen without it, which can drop `r` or change
    the numbering.
    """
    decided_by_stereo = []
    for record in transition_states:
        string = _amchi.string(
            record["geometry"], record["connectivity"], Candidates(), stereo=False
        )
        assert string == _without_stereo(string), record["id"]
        if string != _without_stereo(record["amchi"]):
            decided_by_stereo.append(record["id"])
    assert len(decided_by_stereo) == 8


def test__from_ts_geometries(transition_states: list[dict]) -> None:
    """The geometries of the 300 TSs give the string of their dumped connectivity."""
    for record in transition_states:
        ts, reactant, product = (
            Geometry(record["symbols"], record[key])
            for key in ("xyz", "xyz_reactant", "xyz_product")
        )
        string = _from_ts_geometries(ts, reactant, product)
        assert string == record["amchi"], record["id"]
        string = _from_ts_geometries(ts, reactant, product, stereo=False)
        expected = _amchi.string(ts, record["connectivity"], Candidates(), stereo=False)
        assert string == expected, record["id"]


# CH3 + H2O: H4 moves from O5 to C0
H_TRANSFER = Geometry(
    ["C", "H", "H", "H", "H", "O", "H"],
    [[0, 0, 0], [1, 0, 0.3], [-0.5, 0.87, 0.3], [-0.5, -0.87, 0.3],
     [0, 0, -1.3], [0, 0, -2.5], [0.9, 0, -2.8]],
)  # fmt: skip
H_TRANSFER_BONDS = [(0, 1), (0, 2), (0, 3), (5, 6)]


@pytest.mark.parametrize(
    ("breaking", "forming", "expected"),
    [
        ((4, 5), (0, 4), "AMChI=2S/CH5O/c1-3-2/h2H,1H3/k3-2/f3-1/r0"),
        ((0, 4), (4, 5), "AMChI=2S/CH5O/c1-3-2/h2H,1H3/k3-2/f3-1/r1"),
    ],
)
def test__string__ts__h_transfer(
    breaking: tuple[int, int], forming: tuple[int, int], expected: str
) -> None:
    """The transferring H is a node, in the c, k and f layers; reversing changes r."""
    connectivity = Connectivity(
        bonds=H_TRANSFER_BONDS, breaking=[breaking], forming=[forming]
    )
    candidates = _candidates.candidates(H_TRANSFER.symbols, connectivity)
    assert _amchi.string(H_TRANSFER, connectivity, candidates) == expected


def test__string__ts__candidates() -> None:
    """A TS candidate may list some of its atom's neighbors, but no other atom."""
    connectivity = Connectivity(bonds=H_TRANSFER_BONDS, breaking=[(4, 5)])
    candidates = Candidates(atoms={0: (1, 2, 3)})
    string = _amchi.string(H_TRANSFER, connectivity, candidates)
    assert string == _amchi.string(H_TRANSFER, connectivity, Candidates())
    with pytest.raises(ValueError, match="atom candidate"):
        _amchi.string(H_TRANSFER, connectivity, Candidates(atoms={0: (1, 2, 5)}))
    reverse = Candidates(atoms={0: (1, 2, 3)}, reverse_atoms={0: (1, 2, 6)})
    with pytest.raises(ValueError, match="atom candidate"):
        _amchi.string(H_TRANSFER, connectivity, reverse)
    with pytest.raises(ValueError, match="bond candidate"):
        _amchi.string(
            H_TRANSFER, connectivity, Candidates(bonds={(0, 5): ((1,), (6,))})
        )


def test__from_geometry__components(components: list[dict]) -> None:
    """Components are sorted, counted (`2*`) and joined as by the old code.

    The chiral species is 3,4-dihydroxybutanoic acid, with one carbon stereocenter (D41
    and D42 change none of the four strings). A pair of enantiomers gives `m10`.
    """
    for case in components:
        string = _from_geometry(Geometry(case["symbols"], case["xyz"]))
        _assert_old(string, case["amchi"], case["id"])
    by_id = {case["id"]: case["amchi"] for case in components}
    assert "/m10/" in by_id["enantiomers"]
    assert "/t2*4-/" in by_id["enantiomers"]
    assert "2*1H2" in by_id["water+chiral+water"]


def test__from_geometry__stereo_false(
    species: list[dict], ring_differences: dict[str, dict]
) -> None:
    """Without stereo, the string drops the b, t, m and s layers and nothing else.

    The old code does the same on all 600 species (`geom.amchi(geo, stereo=False)`).
    The 12 with a para-stereocenter give the string of the fixture, whose c layer can
    differ from the stereo string's, since the stereo splits atoms before the numbering.
    """
    for record in species:
        string = _from_geometry(record["geometry"], stereo=False)
        if record["id"] in ring_differences:
            assert string == ring_differences[record["id"]]["new_stereo_false"]
        else:
            assert string == _without_stereo(record["amchi"]), record["id"]


def test__from_geometry__shuffled(species: list[dict], components: list[dict]) -> None:
    """Shuffling the atoms leaves the string unchanged."""
    rng = np.random.default_rng(0)
    geometries = [(r["id"], r["geometry"], r["amchi"]) for r in species]
    geometries += [
        (c["id"], geometry, _from_geometry(geometry))
        for c in components
        for geometry in [Geometry(c["symbols"], c["xyz"])]
    ]
    for name, geometry, string in geometries:
        for _ in range(2):
            shuffled = _shuffled(geometry, rng)
            assert _from_geometry(shuffled) == string, name


def test__from_geometry__hand_cases(
    hand_cases: dict[str, list[dict]], low_t: dict[str, dict[str, dict]]
) -> None:
    """The control ring pairs and the larger molecules give the old strings.

    HNNO loses its fictitious atom stereocenter (D41), so its two geometries give one
    string. The symmetric ring pairs, which the old code gives one string, now differ
    (W6), and give the old string without stereo.
    """
    for group in ("hnno", "ring_control", "scaling"):
        for case in hand_cases[group]:
            geometry = Geometry(case["symbols"], case["xyz"])
            changed = low_t.get(f"hand_cases:{group}", {})
            string = _from_geometry(geometry)
            _assert_old_or_new(string, case["amchi"], changed, case["id"])
    assert len({case["new"] for case in low_t["hand_cases:hnno"].values()}) == 1
    strings = {}
    for case in hand_cases["ring"]:
        geometry = Geometry(case["symbols"], case["xyz"])
        string = _from_geometry(geometry, stereo=False)
        _assert_old(string, case["amchi"], case["id"])
        strings[case["id"]] = _from_geometry(geometry)
    for name in ("1,3-dimethylcyclobutane", "1,4-dimethylcyclohexane"):
        assert strings[f"ring:{name}:a"] != strings[f"ring:{name}:b"], name


def test__from_geometry__achiral_bond_stereo() -> None:
    """An achiral species with bond stereocenters gets no m layer in any atom order.

    The enantiomers of bicyclo[4.2.2]deca-2,4,7-triene compare equal; the sides of a
    bond candidate once compared in their stored order (stjohn:122910_00879f).
    """
    rng = np.random.default_rng(0)
    for case in json.loads((DATA / "achiral_cases.json").read_text()):
        geometry = Geometry(case["symbols"], case["xyz"])
        mirror = Geometry(case["symbols"], np.asarray(case["xyz"]) * [-1, 1, 1])
        for variant in (geometry, mirror):
            _assert_old(_from_geometry(variant), case["amchi"], case["id"])
            for _ in range(8):
                string = _from_geometry(_shuffled(variant, rng))
                _assert_old(string, case["amchi"], case["id"])


def test__large_differences(low_t: dict[str, dict[str, dict]]) -> None:
    """The records of the large sample whose strings differ from the old ones (D34-D37).

    Each gives the recorded new string, or fails with the recorded error where the new
    code fails too. The record that can't be read is skipped. Where D41 or D42 changes
    the string, it is the one of their fixture.
    """
    with gzip.open(DATA / "large_differences.json.gz", "rt") as f:
        cases = json.load(f)
    assert len(cases) == 351
    for case in cases:
        if case["decision"] == "reader":
            continue
        if case["kind"] == "ts":
            ts, reactant, product = (
                Geometry(case["symbols"], case[k]) for k in ("xyz_ts", "xyz_r", "xyz_p")
            )
            run = functools.partial(_from_ts_geometries, ts, reactant, product)
        else:
            run = functools.partial(
                _from_geometry, Geometry(case["symbols"], case["xyz"])
            )
        if case["id"] in low_t["large_differences"]:
            expected = low_t["large_differences"][case["id"]]["new"]
            assert run() == expected, case["id"]
            assert expected != case["old"], case["id"]
        elif case["new"] is None:
            error = getattr(amchi, case["new_error"].split(":")[0])
            with pytest.raises(error):
                run()
        else:
            assert run() == case["new"], case["id"]
            assert case["new"] != case["old"], case["id"]


HNNO_CORRECTED = {
    "hnno:1": "AMChI=2S/H2N2O2/c1-2(3)4/h1,4H/b2-1+",
    "hnno:2": "AMChI=2S/H2N2O2/c1-2(3)4/h1,4H/b2-1-",
}


def test__string__override(hand_cases: dict[str, list[dict]]) -> None:
    """The HNNO test: the two HN=N(O)OH geometries, as is and with the N=N bond added.

    With D41 the central N is no candidate, so nothing is a candidate and both
    geometries give one string (the known limitation: the N=N bond is missed). Adding
    the bond candidate gives the two strings, which equal the old overridden ones.
    """
    cases = hand_cases["hnno"]
    assert {case["id"] for case in cases} == set(HNNO_CORRECTED)
    plain = set()
    for case in cases:
        geometry = Geometry(case["symbols"], case["xyz"])
        graph = amchi.low_t(amchi.from_geometry(geometry))
        assert not set(case["override"]["remove_atoms"]) & set(graph.atom_stereo)
        assert not graph.atom_stereo
        assert not graph.bond_stereo
        plain.add(_from_geometry(geometry))
        for bond in case["override"]["add_bonds"]:
            graph = amchi.add_bond_candidate(graph, bond)
        string, _ = amchi.canonical_string(amchi.with_parities(graph, geometry))
        assert string == HNNO_CORRECTED[case["id"]]
        _assert_old(string, case["amchi_overridden"], case["id"])
    assert plain == {"AMChI=2S/H2N2O2/c1-2(3)4/h1,4H"}


# CHFClBr: C0 with H1, F2, Cl3, Br4 at the corners of a tetrahedron
CHFCLBR = ["C", "H", "F", "Cl", "Br"]
TETRAHEDRON = [[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
STAR = Connectivity(bonds=[(0, 1), (0, 2), (0, 3), (0, 4)])
CENTER = Candidates(atoms={0: (1, 2, 3, 4)})


def test__string__mirror_and_shuffle() -> None:
    """Reflecting flips m and nothing else; any neighbor order of a candidate works."""
    string = _amchi.string(Geometry(CHFCLBR, TETRAHEDRON), STAR, CENTER)
    mirror = (np.array(TETRAHEDRON) * [-1, 1, 1]).tolist()
    mirror_string = _amchi.string(Geometry(CHFCLBR, mirror), STAR, CENTER)
    assert re.findall("/m(.)/", string + mirror_string) in (["0", "1"], ["1", "0"])
    assert re.sub("/m./", "", string) == re.sub("/m./", "", mirror_string)
    reordered = Candidates(atoms={0: (2, 1, 3, 4)})
    assert _amchi.string(Geometry(CHFCLBR, mirror), STAR, reordered) == mirror_string
    stereo_free = _amchi.string(Geometry(CHFCLBR, mirror), STAR, CENTER, stereo=False)
    assert stereo_free == _without_stereo(string)


CHFCLBR_GEOMETRY = Geometry(CHFCLBR, TETRAHEDRON)


@pytest.mark.parametrize(
    ("geometry", "connectivity", "candidates", "error"),
    [
        (Geometry(["C", "Xx"], np.eye(2, 3)), Connectivity(bonds=[(0, 1)]),
         Candidates(), (amchi.UnsupportedElementError, "Xx")),
        (Geometry(CHFCLBR, np.zeros((4, 3))), STAR, CENTER,
         (ValueError, "coordinates")),
        (CHFCLBR_GEOMETRY, Connectivity(bonds=[(0, 5)]), Candidates(),
         (ValueError, "missing atom")),
        (CHFCLBR_GEOMETRY, Connectivity(bonds=[(0, 1)], forming=[(0, 5)]),
         Candidates(), (ValueError, "missing atom")),
        (CHFCLBR_GEOMETRY, STAR, Candidates(atoms={0: (1, 2, 3)}),
         (ValueError, "atom candidate")),
        (CHFCLBR_GEOMETRY, STAR, Candidates(atoms={1: (0, 2, 3)}),
         (ValueError, "atom candidate")),
        (CHFCLBR_GEOMETRY, STAR, Candidates(bonds={(0, 1): ((2, 3, 4), (2,))}),
         (ValueError, "bond candidate")),
        (CHFCLBR_GEOMETRY, STAR, Candidates(bonds={(1, 2): ((0,), (0,))}),
         (ValueError, "bond candidate")),
        (Geometry(CHFCLBR, np.zeros((5, 3))), STAR, CENTER,
         (amchi.IllDefinedParityError, "atom 0")),
    ],
)  # fmt: skip
def test__string__errors(
    geometry: Geometry,
    connectivity: Connectivity,
    candidates: Candidates,
    error: tuple[type[Exception], str],
) -> None:
    """Inputs that don't fit each other, and the named errors."""
    error_type, match = error
    with pytest.raises(error_type, match=match):
        _amchi.string(geometry, connectivity, candidates)


# Para-stereocenters (W6) --------------------------------------------------------------
# Pairs that the old code and `main` give one string, and that now differ
MUST_SPLIT = [
    ("cis-1,3-dimethylcyclobutane", "trans-1,3-dimethylcyclobutane"),
    ("cis-1,4-dimethylcyclohexane", "trans-1,4-dimethylcyclohexane"),
    ("cis-bicyclo[3.3.0]octane", "trans-bicyclo[3.3.0]octane"),
    (
        "3,3'-dimethyl-1,1'-bi(cyclobutylidene) A",
        "3,3'-dimethyl-1,1'-bi(cyclobutylidene) B",
    ),
]
# Stereoisomers that now get one string each, and how many there are
ISOMERS = {"bi(3-methylcyclobutyl)": 3, "1,3,5-trimethylcyclohexane": 2}
# Cases without a kept para-stereocenter, which keep their strings from `main`
UNCHANGED = [
    "methylcyclobutane",
    "propane",
    "propan-2-ol",
    "ethylidenecyclobutane",
    "cis-1,2-dimethylcyclobutane",
    "trans-1,2-dimethylcyclobutane",
]


@pytest.fixture(scope="module")
def ring_stereo() -> dict[str, dict]:
    """The W6 cases by name, each with its geometry and its string."""
    records = json.loads((DATA / "ring_stereo.json").read_text())
    for record in records.values():
        record["geometry"] = Geometry(record["symbols"], record["coordinates"])
        record["amchi"] = _from_geometry(record["geometry"])
    return records


def test__from_geometry__para(ring_stereo: dict[str, dict]) -> None:
    """Symmetric rings get their cis/trans stereo; the other cases are unchanged."""
    for a, b in MUST_SPLIT:
        assert ring_stereo[a]["main"] == ring_stereo[b]["main"], a
        assert ring_stereo[a]["amchi"] != ring_stereo[b]["amchi"], a
    for prefix, count in ISOMERS.items():
        isomers = [r for name, r in ring_stereo.items() if name.startswith(prefix)]
        assert len({r["amchi"] for r in isomers}) == len(isomers) == count, prefix
    chiral = ring_stereo["1-ethylidene-3-methylcyclobutane"]["amchi"]
    assert chiral.endswith("/b6-3+/t7-/m1/s1"), chiral
    for name in UNCHANGED:
        assert ring_stereo[name]["amchi"] == ring_stereo[name]["main"], name
    # Without stereo, every string is the one of `main` without stereo
    for name, record in ring_stereo.items():
        string = _from_geometry(record["geometry"], stereo=False)
        assert string == _without_stereo(record["main"]), name


def test__from_geometry__para_shuffled_and_mirrored(
    ring_stereo: dict[str, dict],
) -> None:
    """Shuffling the atoms changes nothing, and reflecting changes only m."""
    rng = np.random.default_rng(0)
    for name, record in ring_stereo.items():
        for _ in range(4):
            shuffled = _shuffled(record["geometry"], rng)
            assert _from_geometry(shuffled) == record["amchi"], name
        xyz = np.asarray(record["coordinates"]) * [-1, 1, 1]
        mirrored = _from_geometry(Geometry(record["symbols"], xyz))
        rest, m = _layer_digits(record["amchi"], "m")
        mirrored_rest, mirrored_m = _layer_digits(mirrored, "m")
        assert mirrored_rest == rest, name
        assert m.translate(SWAP_01) == mirrored_m, name


# 1,3-dimethylcyclobutane on a square, with C0 and its neighbors in the plane z = 0
SQUARE_SYMBOLS = ["C", "C", "C", "C", "C", "C", "H", *["H"] * 11]
SQUARE_XYZ = [
    [0, 0, 0], [1, 1, 0], [2, 0, 0], [1, -1, 0],  # the ring: C0, C1, C2, C3
    [-1, 0, 0], [3, 0, 1],  # the methyls on C0 and C2
    [-1, 1, 0], [3, 0, -1],  # the ring H on C0 and C2
    [1, 2, 0.5], [1, 2, -0.5], [1, -2, 0.5], [1, -2, -0.5],  # the CH2 hydrogens
    [-2, 0, 0.5], [-2, 0.5, -0.5], [-2, -0.5, -0.5],  # methyl on C0
    [4, 0, 1.5], [3, 1, 1.5], [3, -1, 1.5],  # methyl on C2
]  # fmt: skip
SQUARE_BONDS = [
    (0, 1), (1, 2), (2, 3), (0, 3), (0, 4), (2, 5), (0, 6), (2, 7),
    (1, 8), (1, 9), (3, 10), (3, 11), (4, 12), (4, 13), (4, 14),
    (5, 15), (5, 16), (5, 17),
]  # fmt: skip


def test__string__para_ill_defined() -> None:
    """A kept para-stereocenter with an ill-defined parity raises; a dropped one not.

    C0 of 1,3-dimethylcyclobutane is kept with C2, so it raises. Without the methyl
    on C2 (methylcyclobutane), C0's flip is a symmetry, and it is dropped.
    """
    geometry = Geometry(SQUARE_SYMBOLS, SQUARE_XYZ)
    connectivity = Connectivity(bonds=SQUARE_BONDS)
    candidates = _candidates.candidates(SQUARE_SYMBOLS, connectivity)
    assert 0 in candidates.atoms
    with pytest.raises(amchi.IllDefinedParityError, match="atom 0"):
        _amchi.string(geometry, connectivity, candidates)

    # Methylcyclobutane: the methyl on C2 becomes an H
    symbols = [*SQUARE_SYMBOLS[:5], "H", *SQUARE_SYMBOLS[6:15]]
    bonds = SQUARE_BONDS[:-3]
    geometry = Geometry(symbols, SQUARE_XYZ[:15])
    connectivity = Connectivity(bonds=bonds)
    candidates = _candidates.candidates(symbols, connectivity)
    assert _amchi.string(geometry, connectivity, candidates) == (
        "AMChI=2S/C5H10/c1-5-3-2-4-5/h5H,2-4H2,1H3"
    )


def _abstraction(record: dict) -> tuple[Geometry, Connectivity]:
    """An H atom 1.2 Å beyond a methyl H, which it abstracts."""
    geometry = record["geometry"]
    xyz = np.asarray(geometry.coordinates)
    bonds = _connect.connectivity(geometry).bonds
    symbols = geometry.symbols
    hydrogens = {
        k: sorted(n for b in bonds if k in b for n in b if symbols[n] == "H")
        for k, s in enumerate(symbols)
        if s == "C"
    }
    carbon = min(k for k, hs in hydrogens.items() if len(hs) == 3)
    hydrogen = hydrogens[carbon][0]
    direction = xyz[hydrogen] - xyz[carbon]
    new = xyz[hydrogen] + 1.2 * direction / np.linalg.norm(direction)
    breaking = (min(carbon, hydrogen), max(carbon, hydrogen))
    connectivity = Connectivity(
        bonds=[b for b in bonds if b != breaking],
        breaking=[breaking],
        forming=[(hydrogen, len(symbols))],
    )
    return Geometry([*symbols, "H"], np.vstack([xyz, new])), connectivity


def test__string__para_ts(ring_stereo: dict[str, dict]) -> None:
    """H abstraction from cis- and trans-1,3-dimethylcyclobutane: two strings.

    Reversing changes only r, reflecting only m, and shuffling nothing.
    """
    rng = np.random.default_rng(0)
    strings = []
    for name in MUST_SPLIT[0]:
        geometry, connectivity = _abstraction(ring_stereo[name])
        string = _ts_string(geometry, connectivity)
        assert "/t" in string, name
        strings.append(string)

        reverse = connectivity.model_copy(
            update={"breaking": connectivity.forming, "forming": connectivity.breaking}
        )
        rest, r = _layer_digits(string, "r")
        reversed_rest, reversed_r = _layer_digits(_ts_string(geometry, reverse), "r")
        assert reversed_rest == rest, name
        assert r.translate(SWAP_01) == reversed_r, name

        xyz = np.asarray(geometry.coordinates) * [-1, 1, 1]
        mirror = Geometry(geometry.symbols, xyz)
        rest, m = _layer_digits(string, "m")
        mirrored_rest, mirrored_m = _layer_digits(_ts_string(mirror, connectivity), "m")
        assert mirrored_rest == rest, name
        assert m.translate(SWAP_01) == mirrored_m, name

        for _ in range(4):
            shuffled = _shuffled_ts(geometry, connectivity, rng)
            assert _ts_string(*shuffled) == string, name
    assert strings[0] != strings[1]


# Findings of the metamorphic tests on the full datasets -----------------------------
@pytest.fixture(scope="module")
def metamorphic() -> dict[str, dict]:
    """The records of the full datasets that broke a metamorphic rule, by id."""
    records = json.loads((DATA / "metamorphic.json").read_text())
    return {r["id"]: r for r in records}


def test__from_geometry__cage(metamorphic: dict[str, dict]) -> None:
    """A C10H10 cage whose tied atoms are not all symmetric: shuffles change nothing.

    Promoting any atom of a tied class gave three different c layers.
    """
    record = metamorphic["stjohn:138545_0"]
    geometry = Geometry(record["symbols"], record["xyz"])
    string = _from_geometry(geometry)
    assert string == record["amchi"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert _from_geometry(_shuffled(geometry, rng)) == string


def test__from_ts_geometries__equal_components(
    metamorphic: dict[str, dict], low_t: dict[str, dict[str, dict]]
) -> None:
    """A TS with two components equal but for the reacting bonds (`2CH4N2`).

    Reflecting changes only m, reversing only r, and shuffling nothing: the order of
    the components doesn't follow their m.
    """
    record = metamorphic["rgd1:MR_242866_0"]
    symbols = record["symbols"]
    xyzs = [np.asarray(record[k]) for k in ("xyz_ts", "xyz_r", "xyz_p")]

    def string(ts: ArrayLike, reactant: ArrayLike, product: ArrayLike) -> str:
        geometries = (Geometry(symbols, xyz) for xyz in (ts, reactant, product))
        return _from_ts_geometries(*geometries)

    ts, reactant, product = xyzs
    given = string(ts, reactant, product)
    assert given == low_t["metamorphic"][record["id"]]["new"]  # D41
    mirror = [xyz * [-1, 1, 1] for xyz in xyzs]
    rest, m = _layer_digits(given, "m")
    mirrored_rest, mirrored_m = _layer_digits(string(*mirror), "m")
    assert (mirrored_rest, mirrored_m) == (rest, m.translate(SWAP_01))
    rest, r = _layer_digits(given, "r")
    reversed_rest, reversed_r = _layer_digits(string(ts, product, reactant), "r")
    assert (reversed_rest, reversed_r) == (rest, r.translate(SWAP_01))
    rng = np.random.default_rng(0)
    for _ in range(4):
        order = rng.permutation(len(symbols))
        shuffled = [Geometry([symbols[k] for k in order], xyz[order]) for xyz in xyzs]
        assert _from_ts_geometries(*shuffled) == given


def test__from_ts_geometries__four_neighbors(
    metamorphic: dict[str, dict], low_t: dict[str, dict[str, dict]]
) -> None:
    """8 TSs where an atom of a planar bond swaps both its other neighbors.

    The bond's side lists the 4 neighbors of both sides, and the strings equal the old
    ones, or the new ones where D41 changes them; in `rgd1:MR_447071_2` the bond is a
    stereocenter (`b6-1-`).
    """
    cases = [r for r in metamorphic.values() if r["finding"] == "four-neighbors"]
    assert len(cases) == 8
    for record in cases:
        symbols = record["symbols"]
        geometries = [
            Geometry(symbols, record[k]) for k in ("xyz_ts", "xyz_r", "xyz_p")
        ]
        string = _from_ts_geometries(*geometries)
        _assert_old_or_new(string, record["old"], low_t["metamorphic"], record["id"])
        if record["id"] == "rgd1:MR_447071_2":
            assert "/b6-1-" in string


def test__from_geometry__ring_radical(species: list[dict]) -> None:
    """The radical C3 of 2-methoxy-3-methylcyclopropyl is a stereocenter (D42)."""
    (record,) = [r for r in species if r["id"] == "stjohn:143459_0"]
    assert record["old"]["amchi"].endswith("/t4-,5+/m0/s1")
    assert (
        record["amchi"] == "AMChI=2S/C5H9O/c1-4-3-5(4)6-2/h3-5H,1-2H3/t3-,4+,5-/m1/s1"
    )


# The protomol-shaped API (D43) and the direction-free string (D44) -------------------
def _undirected(directed: str) -> str:
    """The directed string with its r layer, if any, replaced by `r2`."""
    return re.sub(r"/r[^/]*$", "", directed) + "/r2"


def test__canonical_string__undirected(transition_states: list[dict]) -> None:
    """A TS and its reverse get one direction-free string: the directed one, `r2`."""
    for record in transition_states:
        ts, reactant, product = (
            Geometry(record["symbols"], record[key])
            for key in ("xyz", "xyz_reactant", "xyz_product")
        )
        values = set()
        for sides in ((reactant, product), (product, reactant)):
            graph = amchi.from_ts_geometries(ts, *sides)
            graph = amchi.with_parities(amchi.low_t(graph), ts)
            directed, _ = amchi.canonical_string(graph)
            undirected, _ = amchi.canonical_string(graph, directed=False)
            assert undirected == _undirected(directed), record["id"]
            values.add(undirected)
        assert len(values) == 1, record["id"]


def test__canonical_string__undirected_symmetric() -> None:
    """A TS whose two directions are equal has no r layer, and `r2` undirected."""
    reactant = Geometry(["H", "H", "H"], [[0, 0, 0], [0.74, 0, 0], [3, 0, 0]])
    product = Geometry(["H", "H", "H"], [[0, 0, 0], [2.26, 0, 0], [3, 0, 0]])
    ts = Geometry(["H", "H", "H"], [[0, 0, 0], [0.93, 0, 0], [1.86, 0, 0]])
    graph = amchi.low_t(amchi.from_ts_geometries(ts, reactant, product))
    graph = amchi.with_parities(graph, ts)
    directed, _ = amchi.canonical_string(graph)
    assert "/r" not in directed
    assert amchi.canonical_string(graph, directed=False)[0] == directed + "/r2"


def test__canonical_string__species_undirected(species: list[dict]) -> None:
    """A species' string doesn't depend on `directed`."""
    for record in species[:50]:
        geometry = record["geometry"]
        graph = amchi.with_parities(
            amchi.low_t(amchi.from_geometry(geometry)), geometry
        )
        assert amchi.canonical_string(graph, directed=False)[0] == record["amchi"]


def _relabeled(
    symbols: Sequence[str], graph: amchi.Graph, atom_map: Sequence[int]
) -> tuple[list[str], set[tuple[int, ...]], list[set[tuple[int, ...]]]]:
    """The symbols and bonds of a graph in the numbering of an atom map."""
    position = {atom: k for k, atom in enumerate(atom_map)}
    bonds = {tuple(sorted((position[i], position[j]))) for i, j in graph.bonds}
    changes = [
        {tuple(sorted((position[i], position[j]))) for i, j in pairs}
        for pairs in (graph.breaking, graph.forming)
    ]
    return [symbols[k] for k in atom_map], bonds, changes


def _ts_graph(symbols: Sequence[str], connectivity: Connectivity) -> amchi.Graph:
    """The graph of a TS from its internal connectivity."""
    changes = (*connectivity.breaking, *connectivity.forming)
    return amchi.Graph(
        symbols=tuple(symbols),
        bonds=(*connectivity.bonds, *changes),
        breaking=connectivity.breaking,
        forming=connectivity.forming,
    )


def test__canonical_string__atom_map(
    species: list[dict], transition_states: list[dict]
) -> None:
    """The atom map is a permutation, and a shuffle of the atoms keeps its graph."""
    rng = np.random.default_rng(0)
    for record in [*species[::6], *transition_states[::6]]:
        geometry = record["geometry"]
        symbols = geometry.symbols
        if record["kind"] == "ts":
            order = rng.permutation(len(symbols))
            position = {int(old): new for new, old in enumerate(order)}
            shuffled = Geometry(
                [symbols[k] for k in order], np.asarray(geometry.coordinates)[order]
            )
            connectivity = record["connectivity"]
            moved = Connectivity(
                **{
                    key: [(position[i], position[j]) for i, j in pairs]
                    for key, pairs in dict(connectivity).items()
                }
            )
            geometries = [geometry, shuffled]
            graphs = [
                _ts_graph(geometry.symbols, connectivity),
                _ts_graph(shuffled.symbols, moved),
            ]
        else:
            geometries = [geometry, _shuffled(geometry, rng)]
            graphs = [amchi.from_geometry(g) for g in geometries]
        results = []
        for graph, g in zip(graphs, geometries, strict=True):
            stereo = amchi.with_parities(amchi.low_t(graph), g)
            value, atom_map = amchi.canonical_string(stereo)
            assert sorted(atom_map) == list(range(len(g.symbols))), record["id"]
            results.append((value, _relabeled(list(g.symbols), graph, atom_map)))
        assert results[0] == results[1], record["id"]


def test__low_t__graph_like() -> None:
    """Any object with protomol's fields goes in; nothing else of it is read."""
    graph = SimpleNamespace(
        symbols=("C", "F", "Cl", "Br", "H"),
        bonds=((0, 1), (0, 2), (0, 3), (0, 4)),
        breaking=(),
        forming=(),
        charge=0,
        atom_stereo=("ignored",),
    )
    stereo = amchi.low_t(graph)
    assert stereo == amchi.low_t(amchi.Graph(symbols=graph.symbols, bonds=graph.bonds))
    assert amchi.low_t(stereo) is stereo
    minimal = SimpleNamespace(symbols=graph.symbols, bonds=graph.bonds)
    assert amchi.low_t(minimal) == stereo
    value, _ = amchi.canonical_string(minimal)
    assert value == "AMChI=2S/CHBrClF/c2-1(3)4/h1H"
    plain = SimpleNamespace(symbols=CHFCLBR, bonds=STAR.bonds)
    assert amchi.with_parities(plain, CHFCLBR_GEOMETRY_BONDED).atom_stereo == {}


# CHFClBr at bond lengths, so that from_geometry perceives its bonds
CHFCLBR_GEOMETRY_BONDED = Geometry(
    CHFCLBR,
    [[0, 0, 0], [0, 0, 1.09], [1.31, 0, -0.46], [-0.83, 1.44, -0.59],
     [-0.91, -1.58, -0.65]],
)  # fmt: skip


def test__low_t__charged() -> None:
    """A charged graph raises UnsupportedChargeError, an AmchiError."""
    graph = amchi.Graph(symbols=["O", "H"], bonds=[(0, 1)], charge=-1)
    with pytest.raises(amchi.UnsupportedChargeError, match="charge -1"):
        amchi.low_t(graph)
    geometry = SimpleNamespace(
        symbols=["O", "H"], coordinates=[[0, 0, 0], [0.97, 0, 0]], charge=-1
    )
    assert amchi.from_geometry(geometry).charge == -1
    assert issubclass(amchi.UnsupportedChargeError, amchi.AmchiError)


@pytest.mark.parametrize(
    "fields",
    [
        {"bonds": [(0, 1), (1, 0)]},  # a repeated pair
        {"bonds": [(0, 0)]},  # a self-bond
        {"bonds": [(0, 3)]},  # a missing atom
        {"bonds": [(0, 1)], "breaking": [(1, 2)]},  # a change that isn't a bond
        {"bonds": [(0, 1)], "breaking": [(0, 1)], "forming": [(0, 1)]},  # both
    ],
)
def test__graph__invalid(fields: dict) -> None:
    """Invalid graphs are rejected."""
    with pytest.raises(ValidationError):
        amchi.Graph(symbols=["H", "H", "H"], **fields)


def test__graph_edits() -> None:
    """Corrections are graph edits, and the parities are read afterwards."""
    geometry = CHFCLBR_GEOMETRY_BONDED
    graph = amchi.low_t(amchi.from_geometry(geometry))
    assert list(graph.atom_stereo) == [0]
    removed = amchi.remove_candidate(graph, 0)
    assert removed.atom_stereo == {}
    value, _ = amchi.canonical_string(amchi.with_parities(removed, geometry))
    assert value == "AMChI=2S/CHBrClF/c2-1(3)4/h1H"
    with pytest.raises(KeyError):
        amchi.remove_candidate(removed, 0)

    # FN=NF, with the bond's sides given in another order
    fnnf = amchi.Graph(symbols=["F", "N", "N", "F"], bonds=[(0, 1), (1, 2), (2, 3)])
    graph = amchi.remove_candidate(amchi.low_t(fnnf), (1, 2))
    assert graph.bond_stereo == {}
    added = amchi.add_bond_candidate(graph, (2, 1), ([3], [0]))
    assert added.bond_stereo[1, 2].neighbors == ((0,), (3,))
    assert amchi.remove_candidate(added, (2, 1)).bond_stereo == {}
    with pytest.raises(ValueError, match="bond candidate"):
        amchi.add_bond_candidate(graph, (1, 2), ([0], [1]))
    with pytest.raises(ValueError, match="Not a bond"):
        amchi.add_bond_candidate(graph, (0, 3))


def test__with_parities__errors() -> None:
    """The geometry must have the graph's atoms, and TS geometries one atom order."""
    graph = amchi.low_t(amchi.from_geometry(CHFCLBR_GEOMETRY_BONDED))
    other = Geometry(["C", "H", "F", "Cl", "I"], CHFCLBR_GEOMETRY_BONDED.coordinates)
    with pytest.raises(ValueError, match="atoms"):
        amchi.with_parities(graph, other)
    with pytest.raises(ValueError, match="different atoms"):
        amchi.from_ts_geometries(
            other, CHFCLBR_GEOMETRY_BONDED, CHFCLBR_GEOMETRY_BONDED
        )
