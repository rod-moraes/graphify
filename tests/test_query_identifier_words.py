"""`query` ranks an identifier made of several of the question's words first."""
from __future__ import annotations

import networkx as nx
import pytest

from graphify.serve import _identifier_words, _query_graph_text, _query_terms


def _graph(*rows: tuple[str, str], **docs: str) -> nx.Graph:
    G = nx.Graph()
    for n, (label, source) in enumerate(rows):
        G.add_node(f"n{n}", label=label, source_file=source, source_location=f"L{n + 1}", file_type="code",
                   community=n, **({"doc": docs[label]} if label in docs else {}))
    return G


def _shown(text: str) -> list[str]:
    return [line.split(" [")[0][len("NODE "):] for line in text.splitlines() if line.startswith("NODE ")]


def test_two_words_of_one_name_beat_a_name_equal_to_one_word() -> None:
    G = _graph(("audio", "lib/kind.dart"), ("mixer", "lib/header.dart"), ("FancyAudioMixer", "lib/media.dart"))
    assert _shown(_query_graph_text(G, "where is the audio mixer"))[0] == "FancyAudioMixer"


def test_the_file_name_completes_the_match() -> None:
    G = _graph(("service", "lib/a.dart"), ("orders", "lib/b.dart"), ("Service", "lib/orders_service.dart"))
    assert _shown(_query_graph_text(G, "orders service"))[0] == "Service"


@pytest.mark.parametrize("text, words", [
    ("FancyAudioMixer", {"fancy", "audio", "mixer"}),
    ("boil_kettles", {"boil", "kettle"}),
    (".loadHTTPClass()", {"load", "http", "class"}),
    ("Edificações", {"edificacao"}),
])
def test_identifier_words(text: str, words: set[str]) -> None:
    assert _identifier_words(text) == words


def test_portuguese_filler_is_not_searched() -> None:
    # "fica" used to seed on `Edificacao`, which merely contains it.
    assert _query_terms("onde fica o carrinho") == ["carrinho"]


def test_a_declaration_is_found_by_its_documentation() -> None:
    G = _graph(("Ledger", "lib/a.dart"), ("Other", "lib/b.dart"), Ledger="Keeps every refund issued.")
    assert _shown(_query_graph_text(G, "refund"))[0] == "Ledger"


def test_one_large_file_does_not_take_the_whole_answer() -> None:
    rows = [("OrderPage", "lib/page.dart"), *((f"order{n}", "lib/page.dart") for n in range(30)),
            ("OrderRepository", "lib/repository.dart")]
    G = _graph(*rows)
    G.add_edges_from((("n0", f"n{n}", {"relation": "contains"}) for n in range(1, len(rows))))
    text = _query_graph_text(G, "order", token_budget=150)
    assert "TRUNCATED" in text
    assert "OrderRepository" in _shown(text)


def test_an_unnamed_community_is_not_printed() -> None:
    G = _graph(("Cart", "lib/a.dart"))
    assert "community=" not in _query_graph_text(G, "cart")
    G = _graph(("Cart", "lib/a.dart"))
    G.nodes["n0"]["community_name"] = "Checkout"
    assert "community=Checkout" in _query_graph_text(G, "cart")


def test_an_ambiguous_name_lists_file_and_line() -> None:
    G = _graph(("Cart", "lib/a.dart"), ("Cart", "lib/b.dart"))
    text = _query_graph_text(G, "Cart")
    assert "lib/a.dart L1\n" in text and "lib/b.dart L2\n" in text
