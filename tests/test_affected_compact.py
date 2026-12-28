"""`affected` and `explain` answer briefly: a line per file, with real totals."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

import graphify.__main__ as mainmod
from graphify.affected import _DIRECT_FILES, _OTHER_FILES, format_affected, format_affected_files


def _graph(direct: int = 2, members: int = 2, far: int = 2) -> nx.DiGraph:
    """``Cart`` with a constructor and a method, used by files of each kind."""
    G = nx.DiGraph()

    def node(name: str, file: str, line: int = 1) -> None:
        G.add_node(name, label=name, source_file=file, source_location=f"L{line}")

    def edge(source: str, target: str, relation: str, line: int, *more: int) -> None:
        file = G.nodes[source]["source_file"]
        G.add_edge(source, target, relation=relation, source_file=file, source_location=f"L{line}",
                   confidence="EXTRACTED",
                   also_seen=[{"source_file": file, "source_location": f"L{n}"} for n in more])

    node("Cart", "lib/cart.dart", 4)
    node("Cart.empty()", "lib/cart.dart", 5)
    node(".total()", "lib/cart.dart", 6)
    edge("Cart", "Cart.empty()", "method", 5)
    edge("Cart", ".total()", "method", 6)
    for n in range(direct):
        node(f"direct{n}", f"lib/direct{n}.dart")
        edge(f"direct{n}", "Cart", "references", 10, 11, 12, 13, 14)
        edge(f"direct{n}", ".total()", "calls", 20)
    for n in range(members):
        node(f"member{n}", f"lib/member{n}.dart")
        edge(f"member{n}", ".total()", "calls", 30)
    for n in range(far):
        node(f"far{n}", f"lib/far{n}.dart")
        edge(f"far{n}", "direct0" if direct else "member0", "calls", 40)
    return G


def test_users_of_the_node_come_first_one_line_per_file() -> None:
    assert format_affected_files(_graph(), "Cart").splitlines() == [
        "Cart lib/cart.dart:L4",
        "Use it: 2 files",
        "lib/direct0.dart:10,11,12+2",
        "lib/direct1.dart:10,11,12+2",
        "Use only its members: 2 files, none listed (--all lists all)",
        "Indirect: 2 files, not listed (--depth 2)",
    ]


def test_calling_the_constructor_is_using_the_class() -> None:
    G = _graph(direct=0, members=0, far=0)
    G.add_node("shop", label="shop()", source_file="lib/shop.dart", source_location="L1")
    G.add_edge("shop", "Cart.empty()", relation="calls", source_file="lib/shop.dart", source_location="L3")
    assert format_affected_files(G, "Cart").splitlines()[1:] == ["Use it: 1 file", "lib/shop.dart:3"]


def test_without_direct_users_some_of_the_next_section_is_listed() -> None:
    text = format_affected_files(_graph(direct=0, members=9), "Cart", all_hint="all=true")
    assert f"Use only its members: 9 files, {_OTHER_FILES} listed (all=true lists all)" in text
    assert text.count("lib/member") == _OTHER_FILES
    assert "Indirect: 2 files, not listed" in text


def test_a_widely_used_node_stays_short_and_states_its_totals() -> None:
    G = _graph(direct=500, members=500, far=500)
    text = format_affected_files(G, "Cart")
    assert f"Use it: 500 files, {_DIRECT_FILES} listed (--all lists all)" in text
    assert "Use only its members: 500 files, none listed" in text
    assert len(text) < 3000
    assert format_affected(G, "Cart").count("\n- ") == 1500


def test_uses_in_the_declaring_file_do_not_repeat_its_path() -> None:
    G = _graph(direct=0, members=0, far=0)
    G.add_node("make", label="make()", source_file="lib/cart.dart", source_location="L9")
    G.add_edge("make", "Cart", relation="calls", source_file="lib/cart.dart", source_location="L9")
    assert "(its own file):9" in format_affected_files(G, "Cart")


def test_only_chosen_relations_are_listed() -> None:
    assert "Relations:" not in format_affected_files(_graph(), "Cart")
    text = format_affected_files(_graph(), "Cart", relations=["calls"])
    assert "Relations: calls" in text
    assert "Use only its members: 4 files" in text


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(nx.node_link_data(_graph(direct=30), edges="links")), encoding="utf-8")
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)

    def cli(*argv: str) -> str:
        monkeypatch.setattr(mainmod.sys, "argv", ["graphify", *argv, "--graph", str(path)])
        mainmod.main()
        return capsys.readouterr().out

    return cli


def test_all_lists_every_direct_use_and_leaves_the_indirect_ones_counted() -> None:
    G = _graph(direct=70, members=2, far=2)
    text = format_affected_files(G, "Cart", every=True)
    assert "Use it: 70 files\n" in text
    assert "lib/direct69.dart:10,11,12,13,14\n" in text
    assert "Use only its members: 2 files\nlib/member0.dart:30\nlib/member1.dart:30\n" in text
    assert text.endswith("Indirect: 2 files, not listed (--depth 2)")
    assert "--all" not in text


def test_a_depth_lists_what_is_reached_through_other_files() -> None:
    G = _graph(far=70)
    assert f"Indirect (depth 2): 70 files, {_DIRECT_FILES} listed (--all lists all)" in format_affected_files(
        G, "Cart", depth=2)
    text = format_affected_files(G, "Cart", depth=2, every=True)
    assert text.count("lib/far") == 70
    assert "listed" not in text
    assert "Indirect" not in format_affected_files(G, "Cart", depth=1)


def test_all_is_only_suggested_when_a_direct_use_was_left_out() -> None:
    assert "--all" not in format_affected_files(_graph(members=0), "Cart")
    assert "--all" in format_affected_files(_graph(direct=61, members=0), "Cart")


def test_explain_says_how_to_see_the_names_it_left_out_of_its_own_file() -> None:
    from graphify.serve import _connections_by_file

    G = _graph(direct=0, members=0, far=0)
    for n in range(8):
        G.add_node(f"own{n}", label=f"own{n}", source_file="lib/cart.dart", source_location=f"L{n + 10}")
    lines = _connections_by_file(G, "Cart", [("out", f"own{n}", {"relation": "method"}) for n in range(8)], "--all")
    assert lines == ["In its own file: own0, own1, own2, own3, own4, own5 +2 (--all lists all)"]


def test_the_cli_is_short_unless_asked_for_all(run) -> None:
    assert "Use it: 30 files\n" in run("affected", "Cart")
    assert "lib/direct0.dart:10,11,12,13,14\n" in run("affected", "Cart", "--all")
    assert "lib/far0.dart:40" not in run("affected", "Cart", "--all")
    assert "lib/far0.dart:40" in run("affected", "Cart", "--all", "--depth", "2")
    assert "- member1 [calls] lib/member1.dart:L30" in run("affected", "Cart", "--nodes")


def test_explain_folds_many_connections_by_file(run) -> None:
    text = run("explain", "Cart")
    assert "Connections (32):" in text
    assert "In its own file: " in text
    assert "Used by: 30 files, 30 connections, 5 listed (--all lists all)" in text
    assert "lib/direct0.dart:10,11,12+2 direct0 [references]" in text
    assert run("explain", "Cart", "--all").count("<-- direct") == 30
