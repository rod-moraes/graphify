"""Who uses a Dart member: more receivers get a type, and a use whose receiver
has none is told apart instead of left out. All code is invented."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import networkx as nx
import pytest

from graphify.affected import format_affected_files, load_graph, resolve_seed
from graphify.extract import extract
from graphify.extractors import dart_ts

pytestmark = pytest.mark.skipif(dart_ts._load_language() is None, reason="needs tree-sitter-language-pack")

# Two types with the same method: linking to the wrong one shows.
SHAPES = """
    class Ship { void sail() {} String get flag => ''; }
    class Raft { void sail() {} }
"""


def _graph(root: Path, files: dict[str, str]) -> nx.Graph:
    paths = []
    for rel, text in {"pubspec.yaml": "name: shop\n", **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        if rel.endswith(".dart"):
            paths.append(path)
    result = extract(paths, cache_root=root, root=root)
    out = root / "graph.json"
    out.write_text(json.dumps({"nodes": result["nodes"], "links": result["edges"]}), encoding="utf-8")
    return load_graph(out)


def _answer(graph: nx.Graph, name: str, **options) -> list[str]:
    seed = resolve_seed(graph, name)
    assert seed is not None, name
    return format_affected_files(graph, seed, **options).splitlines()[1:]


def _links(graph: nx.DiGraph, target: str) -> list[tuple[int, str]]:
    """``(line, confidence)`` of every use linked to ``target``, "Type.member"."""
    seed = resolve_seed(graph, target)
    out = []
    for _, _, data in graph.in_edges(seed, data=True):
        if data["relation"] in ("calls", "references"):
            out += [(int(row["source_location"][1:]), row["confidence"]) for row in (data, *data.get("also_seen", ()))]
    return sorted(out)


# --- receivers that get a type ------------------------------------------------


@pytest.mark.parametrize("use", [
    "class Bay { late final ship; void open() { ship = 1; } } void f() { var s; s = Ship(); s.sail(); }",
    "typedef Dock = ({Ship ship, int size}); void f(Dock dock) => dock.ship.sail();",
    "Future<(int, Ship)> two() async => (1, Ship()); void f() async { final (_, s) = await two(); s.sail(); }",
    "void f() { final dock = (size: 1, ship: Ship()); dock.ship.sail(); }",
    "T first<T>(List<T> all) => all.last; void f(List<Ship> ships) => first(ships).sail();",
    "void each<T>(List<T> all, void Function(T item) run) {} void f(List<Ship> ships) => each(ships, (s) => s.sail());",
    "class Box<T> { Box(this.item); final T item; } void f() => Box(Ship()).item.sail();",
    "class Bay { Bay(this.edit); final void Function(void Function(Ship ship) change) edit; "
    "void f() => edit((s) => s.sail()); }",
    "void f(bool a, bool b) { final s = a || b ? Ship() : Ship(); s.sail(); }",
    "void f() => Column(children: [1, BlocBuilder<Raft, Ship>(builder: (context, s) => s.sail())]);",
    "void f() { final ships = {'a': Ship()}; for (final e in ships.entries) { e.value.sail(); } }",
    "void f(List<Object> all) { for (final s in all.whereType<Ship>()) { s.sail(); } }",
    "void f() { final held = ValueNotifier(Ship()); held.value.sail(); }",
    "void f() { final done = Completer<Ship>(); done.future.then((s) => s.sail()); }",
    "void f(Object s) { switch (s) { case Ship(): s.sail(); } }",
    "void f(Object s) { s as Ship; s.sail(); }",
    "void f(List<Ship> ships) { for (final (_, s) in ships.indexed) { s.sail(); } }",
])
def test_the_receiver_s_type_comes_from_the_code_around_it(tmp_path: Path, use: str) -> None:
    graph = _graph(tmp_path, {"lib/shapes.dart": SHAPES, "lib/use.dart": f"import 'shapes.dart';\n{use}\n"})
    assert _links(graph, "Ship.sail") == [(2, "INFERRED")]
    assert _links(graph, "Raft.sail") == []
    assert _answer(graph, "Raft.sail") == ["No affected nodes found."]


@pytest.mark.parametrize(("body", "runs"), [
    ("switch (k) { case 1: if (x is! B) return; x.run(); case 2: x.run(); }", "AB"),
    ("if (x is B) { x = A(); x.run(); }", "A"),
    ("if (!(x is! B)) x.run();", "B"),
    ("if (x is B) {} else { return; } x.run();", "B"),
    ("if (x is! B) { try { return; } finally {} } x.run();", "B"),
    ("do { if (x is! B) return; } while (k == 1); x.run();", "B"),
    ("do { if (k == 2) break; if (x is! B) return; } while (k == 1); x.run();", "A"),
])
def test_a_type_test_holds_just_where_dart_says(tmp_path: Path, body: str, runs: str) -> None:
    graph = _graph(tmp_path, {
        "lib/types.dart": "class A { void run() {} }\nclass B extends A { void run() {} }\n",
        "lib/use.dart": f"import 'types.dart';\nvoid f(A x, int k) {{ {body} }}\n",
    })
    assert "".join(name for name in "AB" if _links(graph, f"{name}.run")) == runs


SPELL = "extension InkSpelling on Ink { String spelled() => ''; }\nextension Room on BuildContext { int get nooks => 1; }\n"


def test_an_extension_with_the_only_member_of_that_name_is_linked(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/spell.dart": SPELL,
        "lib/use.dart": """\
            import 'spell.dart';
            final a = Inks.blue.spelled();
            class Page extends StatelessWidget {
              Widget build(c) => Foo(build: (context) => Text(context.nooks), other: c.nooks);
            }
        """,
    })
    assert _links(graph, "InkSpelling.spelled") == [(2, "INFERRED")]
    assert _links(graph, "Room.nooks") == [(4, "INFERRED")]


def test_nested_generics_and_maps_do_not_multiply_the_work(tmp_path: Path) -> None:
    import time

    nested = "Box(" * 40 + "Ship()" + ")" * 40
    maps = "{'a': " * 40 + "Ship()" + "}" * 40
    start = time.process_time()
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nclass Box<T> { Box(this.item); final T item; }\n"
                        f"final a = {nested};\nfinal b = {maps};\n",
    })
    assert time.process_time() - start < 20
    assert graph.number_of_nodes()


def test_a_known_external_receiver_is_no_use_of_a_class_member(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nvoid f(Harbor h) { h.sail(); Boats.big.sail(); h.dock.sail(); }\n",
    })
    assert _answer(graph, "Ship.sail") == ["No affected nodes found."]


def test_a_field_that_implements_a_member_stands_for_it(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/style.dart": "mixin Style { int get tone; }\n",
        "lib/card.dart": "import 'style.dart';\nclass Card with Style {\n  final int tone;\n}\n",
        "lib/use.dart": "import 'card.dart';\nint f(Card card) => card.tone;\n",
    })
    assert _answer(graph, "Style.tone") == ["Use it: 2 files", "lib/card.dart:3", "lib/use.dart:2"]


def test_an_object_pattern_uses_the_members_it_reads(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nvoid f(Object o) {\n  if (o case Ship(:final flag)) print(flag);\n}\n",
    })
    assert _links(graph, "Ship.flag") == [(3, "INFERRED")]
