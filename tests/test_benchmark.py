"""Performance / memory sanity check on a large synthetic deck (planning §8).

Marked ``slow``; deselect with ``pytest -m "not slow"``. The point is twofold:
the columnar parse stays fast, and bulk storage is compact numpy arrays rather
than one Python object per row.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from HBMToolbox import DynaParser

N = 200_000


def _synthetic_node_deck(n: int) -> str:
    lines = ["*KEYWORD", "*NODE"]
    lines += [f"{i:8d}{float(i):16.6f}{0.0:16.6f}{0.0:16.6f}" for i in range(1, n + 1)]
    lines.append("*END")
    return "\n".join(lines) + "\n"


@pytest.mark.slow
def test_large_node_deck_parse_is_fast_and_compact() -> None:
    text = _synthetic_node_deck(N)

    start = time.perf_counter()
    deck = DynaParser.read_string(text)
    elapsed = time.perf_counter() - start

    node = deck.filter("*NODE")[0]
    assert len(node.table) == N

    # Compact columnar storage: int64 ids + float64 coordinates.
    assert node.ids.dtype == np.int64
    assert node.coordinates.dtype == np.float64
    ids_bytes = node.table.column("nid").nbytes
    coord_bytes = sum(node.table.column(c).nbytes for c in ("x", "y", "z"))
    assert ids_bytes == N * 8
    assert coord_bytes == N * 3 * 8

    # Generous bound to assert "fast" without being flaky on CI.
    assert elapsed < 10.0, f"parsing {N} nodes took {elapsed:.2f}s"


# -- id-lookup / graph-reuse benchmark ---------------------------------------

N_PARTS = 2_000
N_MATS = 2_000
N_SETS = 800
LOOKUPS = 500


def _synthetic_model_deck():
    """A deck with many parts / materials / node sets (lots of keyword objects).

    The point is a large ``deck.keywords`` list so that a per-call O(N) scan (a
    fresh ModelGraph, or a linear ``filter``) is clearly slower than reusing one
    cached graph.
    """
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    for i in range(1, N_MATS + 1):
        deck.add_material_elastic(i)
    for i in range(1, N_PARTS + 1):
        part = deck.add_part(i, title=f"part{i}")
        part.secid, part.mid, part.hgid = 1, i, 0
    for i in range(1, N_SETS + 1):
        deck.add_set_node(10_000 + i, node_ids=[i, i + 1, i + 2])
    return deck


def _query(deck, part_ids, set_ids) -> list:
    """One pass of the id lookups a model-walking script makes."""
    out = [deck.part(pid).title for pid in part_ids]
    out += [len(deck.evaluate_set(sid, kind="node")) for sid in set_ids]
    return out


def _lookups(deck, part_ids, set_ids) -> list:
    """The same pass without the per-call result objects -- index hits only."""
    graph = deck.graph
    out = [graph.parts[pid].title for pid in part_ids]
    out += [len(graph.node_sets[sid].ids) for sid in set_ids]
    return out


@pytest.mark.slow
def test_graph_indices_are_built_once_not_per_query() -> None:
    """The deck's graph keeps its indices, so a second pass is lookups only."""
    deck = _synthetic_model_deck()
    part_ids = list(range(1, LOOKUPS + 1))
    set_ids = [10_000 + i for i in range(1, LOOKUPS + 1)]

    # Baseline: the indices thrown away before each query, which is what
    # deck.graph used to do on every single access.
    start = time.perf_counter()
    base = []
    for pid in part_ids:
        deck.invalidate_graph()
        base.append(deck.part(pid).title)
    for sid in set_ids:
        deck.invalidate_graph()
        base.append(len(deck.evaluate_set(sid, kind="node")))
    rebuilt = time.perf_counter() - start

    deck.invalidate_graph()
    start = time.perf_counter()
    kept = _query(deck, part_ids, set_ids)               # one build, then lookups
    cached = time.perf_counter() - start

    assert kept == base                                  # identical results
    # O(N) once instead of O(LOOKUPS x N). The gap is two orders of magnitude at
    # this size, so an order of magnitude is a safe, non-flaky guard.
    assert cached * 10 < rebuilt, f"cached {cached:.3f}s vs rebuilt {rebuilt:.3f}s"


@pytest.mark.slow
def test_adding_nodes_and_elements_keeps_the_other_indices() -> None:
    """A model-building pass -- mirroring -- adds mesh between queries.

    The adds have to invalidate the node / element indices and nothing else, or
    every batch would rebuild the part and set indices it did not touch and the
    pass would be quadratic again.
    """
    deck = _synthetic_model_deck()
    part_ids = list(range(1, LOOKUPS + 1))
    set_ids = [10_000 + i for i in range(1, LOOKUPS + 1)]
    _lookups(deck, part_ids, set_ids)                    # indices built

    start = time.perf_counter()
    nid = 1_000_000
    for batch in range(20):
        deck.add_nodes({nid + batch * 100 + i: (float(i), 0.0, 0.0)
                        for i in range(100)})
        deck.add_element_shell(900_000 + batch, 1,
                               [nid + batch * 100 + i for i in range(4)])
        _lookups(deck, part_ids, set_ids)
    interleaved = time.perf_counter() - start

    # The same 20 passes with everything dropped each time -- what a blanket
    # invalidation on any edit would cost.
    start = time.perf_counter()
    for _ in range(20):
        deck.invalidate_graph()
        _lookups(deck, part_ids, set_ids)
    blanket = time.perf_counter() - start

    assert interleaved < blanket, (
        f"interleaved {interleaved:.3f}s !< blanket {blanket:.3f}s")
    # The nodes really did land, and the graph really did see them.
    assert deck.graph.has_node(nid + 19 * 100 + 99)
    assert deck.get_shell(900_019).nodes[0] == nid + 19 * 100
