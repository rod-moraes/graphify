"""`affected` stays short: direct users in full, the rest capped and counted."""
from __future__ import annotations

import networkx as nx

from graphify.affected import _MAX_SITES, format_affected


def _graph() -> nx.DiGraph:
    G = nx.DiGraph()
    for name in ("Cart", "direct", *(f"far{n}" for n in range(5))):
        G.add_node(name, label=name, source_file=f"lib/{name}.dart", source_location="L1")
    lines = [{"source_file": "lib/direct.dart", "source_location": f"L{n}"} for n in range(11, 20)]
    G.add_edge("direct", "Cart", relation="calls", source_file="lib/direct.dart", source_location="L10",
               also_seen=lines)
    for n in range(5):
        G.add_edge(f"far{n}", "direct", relation="calls", source_file=f"lib/far{n}.dart", source_location="L3")
    return G


def test_indirect_users_are_capped_and_counted() -> None:
    text = format_affected(_graph(), "Cart", max_indirect=2)
    assert text.count("- far") == 2 and "- direct" in text
    assert "... and 3 more beyond depth 1" in text
    assert format_affected(_graph(), "Cart").count("- far") == 5


def test_use_sites_of_one_node_are_capped_and_counted() -> None:
    line = next(x for x in format_affected(_graph(), "Cart").splitlines() if x.startswith("- direct"))
    assert line.count("L1") == _MAX_SITES
    assert line.endswith("(+2 lines)")


def test_only_chosen_relations_are_listed() -> None:
    assert "Relations:" not in format_affected(_graph(), "Cart")
    assert "Relations: calls" in format_affected(_graph(), "Cart", relations=["calls"])
