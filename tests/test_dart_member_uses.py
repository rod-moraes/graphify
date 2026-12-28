"""Who uses a Dart member: more receivers get a type, and a use whose receiver
has none is told apart instead of left out. All code is invented."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import networkx as nx
import pytest

import graphify.__main__ as mainmod
from graphify.affected import format_affected, format_affected_files, load_graph, resolve_seed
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


def _links(graph: nx.Graph, target: str) -> list[tuple[int, str]]:
    """``(line, confidence)`` of every use linked to ``target``, "Type.member"."""
    seed = resolve_seed(graph, target)
    out = []
    for _, used, data in graph.edges(data=True):
        if used == seed and data["relation"] in ("calls", "references"):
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


def test_an_extension_is_linked_only_on_the_type_it_extends(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/spell.dart": SPELL,
        "lib/use.dart": """\
            import 'spell.dart';
            final a = Inks.blue.spelled();
            String b(Ink ink) => ink.spelled();
            String c(Paint other) => other.spelled();
            String d(dynamic any) => any.spelled();
            final e = Foo(build: (context) => Text(context.nooks));
        """,
    })
    assert _links(graph, "InkSpelling.spelled") == [(3, "INFERRED")]
    assert _answer(graph, "InkSpelling.spelled")[-1] == "lib/use.dart:2,4,5"  # may use it
    assert _links(graph, "Room.nooks") == [(6, "INFERRED")]


@pytest.mark.parametrize(("typedef", "use"), [
    ("typedef Deck = ({int size, String name});", "f(Deck d) => d.path;"),
    ("typedef Deck = ({int size, String name});\nFuture<Deck> open() async => (size: 1, name: '');",
     "f() async { final d = await open(); d.path; }"),
    ("typedef Deck = List<int>;", "f(Deck d) => d.path;"),
    ("typedef Deck = List<int>;", "f(List<int> d) => d.path;"),
    ("typedef Deck = Map<String, dynamic>;", "f(Deck d) => d.path;"),
    ("typedef Deck = String;", "f() => 'x'.path;"),
    ("typedef Deck = void Function(int);", "f(Deck d) => d.path;"),
    ("typedef Pile = List<int>;\ntypedef Deck = Pile;", "f(Pile d) => d.path;"),
])
def test_an_extension_on_a_typedef_is_one_on_the_type_it_names(tmp_path: Path, typedef: str, use: str) -> None:
    graph = _graph(tmp_path, {
        "lib/deck.dart": f"{typedef}\nextension DeckPath on Deck {{ String get path => ''; }}\n"
                         "extension Other on Uri { String get path => ''; }\n",
        "lib/use.dart": f"import 'deck.dart';\n{use}\n",
    })
    assert _links(graph, "DeckPath.path") == [(2, "INFERRED")]
    assert _links(graph, "Other.path") == []


def test_a_generic_typedef_hands_its_argument_to_the_extension(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES + "typedef Fleet<E> = List<E>;\n"
                                    "extension Lead<T> on Fleet<T> { T get lead => first; }\n",
        "lib/use.dart": "import 'shapes.dart';\nvoid f(List<Raft> all) => all.lead.sail();\n",
    })
    assert _links(graph, "Raft.sail") == [(2, "INFERRED")]


def test_a_member_of_a_function_is_a_use(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/twice.dart": "extension Twice on int Function() { int twice() => 2; }\nclass Coin { int flip() => 1; }\n",
        "lib/use.dart": "import 'twice.dart';\nint one() => 1;\nfinal a = one.twice();\nfinal b = one.flip();\n",
    })
    assert _links(graph, "Twice.twice") == [(3, "INFERRED")]
    assert _answer(graph, "Coin.flip") == ["May use it (receiver type not found): 1 file", "lib/use.dart:4"]


@pytest.mark.parametrize("use", [
    "final a = () => Mint.make()..['k'] = 1;",
    "final a = run(x: () => Mint.make(size: 1)..['k'] = null);",
    "Function? m; void f() { run(() => m = () => Mint.make()); }",
    "final a = (Mint make) => make.again(make)..['k'] = 1;",
])
def test_what_follows_a_closure_belongs_to_its_body(tmp_path: Path, use: str) -> None:
    graph = _graph(tmp_path, {
        "lib/mint.dart": "class Mint { static Map make({int? size}) => {}; Map again(Mint m) => {}; }\n",
        "lib/use.dart": f"import 'mint.dart';\n{use}\n",
    })
    assert [line for line, _ in _links(graph, "Mint.again" if ".again" in use else "Mint.make")] == [2]


def test_that_extension_is_not_linked_where_it_cannot_apply(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/spell.dart": SPELL,
        "lib/text.dart": "import 'spell.dart';\nfinal a = 'x'.spelled();\n",
        "lib/unseen.dart": "final a = Inks.blue.spelled();\n",
    })
    assert _links(graph, "InkSpelling.spelled") == []
    # No import shows the extension, so it is only a possibility.
    assert _answer(graph, "InkSpelling.spelled") == ["May use it (receiver type not found): 1 file", "lib/unseen.dart:1"]


def test_a_member_two_types_declare_is_never_guessed(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/spell.dart": SPELL + "class Dye { String spelled() => ''; }\n",
        "lib/use.dart": "import 'spell.dart';\nvoid f(x) => x.spelled();\n",
    })
    for name in ("InkSpelling.spelled", "Dye.spelled"):
        assert _links(graph, name) == []
        assert _answer(graph, name) == ["May use it (receiver type not found): 1 file", "lib/use.dart:2"]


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


def test_an_external_receiver_leaves_the_extension_a_candidate(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/spell.dart": SPELL + "extension Look on BuildContext { Font get font => Font(); }\n"
                              "class Font { int get body => 1; }\nclass Theme { Font get font => Font(); }\n",
        "lib/use.dart": "import 'spell.dart';\nfinal a = tester.element(1).font.body;\nint f(x) => x.font.body;\n",
    })
    # The external type may have a `font` of its own, so it is not linked, and
    # what `font` gives stays unknown.
    assert _links(graph, "Look.font") == _links(graph, "Font.body") == []
    assert _answer(graph, "Look.font")[1:] == _answer(graph, "Font.body")[1:] == ["lib/use.dart:2,3"]
    assert _answer(graph, "Theme.font")[1:] == ["lib/use.dart:3"]


def test_a_known_external_receiver_is_no_use_of_a_class_member(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nvoid f(Harbor h) { h.sail(); Boats.big.sail(); h.dock.sail(); }\n",
    })
    assert _answer(graph, "Ship.sail") == ["No affected nodes found."]


def test_generated_code_can_hand_back_what_the_project_declares(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nclass Bay with _$Bay { void f() { ship.sail(); this.ship.sail(); } }\n",
    })
    assert _answer(graph, "Ship.sail")[0] == "May use it (receiver type not found): 1 file"


def test_a_field_that_implements_a_member_stands_for_it(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/style.dart": "mixin Style { int get tone; }\n",
        "lib/card.dart": "import 'style.dart';\nclass Card with Style {\n  final int tone;\n}\n",
        "lib/use.dart": "import 'card.dart';\nint f(Card card) => card.tone;\n",
    })
    assert _answer(graph, "Style.tone") == ["Use it: 2 files", "lib/card.dart:3", "lib/use.dart:2"]


def test_the_uses_of_an_override_are_told_apart(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/port.dart": "abstract class Port { void open(); }\n",
        "lib/sea.dart": "import 'port.dart';\nclass SeaPort implements Port {\n  void open() {}\n}\n",
        "lib/use.dart": "import 'sea.dart';\nvoid f(SeaPort p) => p.open();\n",
    })
    assert _answer(graph, "Port.open") == ["Override it or use an override: 2 files", "lib/sea.dart:3", "lib/use.dart:2"]


def test_an_object_pattern_uses_the_members_it_reads(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "import 'shapes.dart';\nvoid f(Object o) {\n  if (o case Ship(:final flag)) print(flag);\n}\n",
    })
    assert _links(graph, "Ship.flag") == [(3, "INFERRED")]


def test_calling_an_object_uses_its_call_method(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/send.dart": "class Send { int call() => 1; }\n",
        "lib/use.dart": "import 'send.dart';\nvoid f(Send send, other) { send(); other(); }\n",
    })
    assert _links(graph, "Send.call") == [(2, "INFERRED")]
    assert "May use it (receiver type not found): 1 file" in _answer(graph, "Send.call")


# --- what the answers say -----------------------------------------------------


@pytest.fixture
def many(tmp_path: Path) -> Path:
    """`Ship.sail` used once by type and by twelve files with no type at all."""
    _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/known.dart": "import 'shapes.dart';\nvoid f(Ship s, x) { s.sail();\n x.sail(); }\n",
        **{f"lib/loose{n:02}.dart": "void f(x) => x.sail();\n" for n in range(12)},
    })
    return tmp_path / "graph.json"


def test_possible_uses_show_their_total_and_a_few_likely_files(many: Path) -> None:
    graph = load_graph(many)
    assert _answer(graph, "Ship.sail") == [
        "Use it: 1 file", "lib/known.dart:2",
        "May use it (receiver type not found): 13 files, 3 listed (--all lists all)",
        "lib/known.dart:3", "lib/loose00.dart:1", "lib/loose01.dart:1",
    ]
    assert len(_answer(graph, "Ship.sail", every=True)) == 2 + 1 + 13
    seed = resolve_seed(graph, "Raft.sail")
    assert seed is not None
    per_node = format_affected(graph, "Raft.sail", seed=seed)
    assert "No affected nodes found." not in per_node
    assert "May use it (receiver type not found): 13 files" in per_node


def test_a_type_answers_for_the_names_only_it_declares(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/use.dart": "void f(x) {\n  x.sail();\n  x.flag;\n}\n",
    })
    assert _answer(graph, "Ship") == ["May use it (receiver type not found): 1 file", "lib/use.dart:3"]
    assert _answer(graph, "Raft") == ["No affected nodes found."]


def test_an_operator_says_its_uses_are_not_linked(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {"lib/sum.dart": "class Sum { Sum operator +(Sum other) => this; }\n"})
    seed = next(n for n, d in graph.nodes(data=True) if d["label"].startswith(".operator"))
    text = format_affected_files(graph, seed)
    assert "not linked: search the code" in text
    assert "No affected nodes found." not in text


def test_the_cli_shows_possible_uses(many: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)

    def run(*argv: str) -> str:
        monkeypatch.setattr(mainmod.sys, "argv", ["graphify", *argv, "--graph", str(many)])
        mainmod.main()
        return capsys.readouterr().out

    for command in ("affected", "explain"):
        short, full = run(command, "Raft.sail"), run(command, "Raft.sail", "--all")
        assert "May use it (receiver type not found): 13 files, 3 listed (--all lists all)" in short
        assert short.count("lib/loose") == 2
        assert full.count("lib/loose") == 12


def test_a_super_call_outlives_a_graph_with_one_edge_per_pair(tmp_path: Path) -> None:
    """The clustered graph is undirected: the override's edge and the call to the
    member it overrides share a pair of nodes."""
    from networkx.readwrite import json_graph

    from graphify.build import build_from_json

    _graph(tmp_path, {
        "lib/shapes.dart": SHAPES,
        "lib/boat.dart": "import 'shapes.dart';\nclass Tug extends Ship {\n  @override\n"
                        "  void sail() {\n    super.sail();\n  }\n}\n",
    })
    raw = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))
    built = build_from_json({"nodes": raw["nodes"], "edges": raw["links"]}, root=tmp_path)
    data = json_graph.node_link_data(built, edges="links")
    for link in data["links"]:
        link["source"], link["target"] = link.pop("_src"), link.pop("_tgt")
    (tmp_path / "graph.json").write_text(json.dumps(data), encoding="utf-8")
    assert _answer(load_graph(tmp_path / "graph.json"), "Ship.sail") == ["Use it: 1 file", "lib/boat.dart:5"]


OUTSIDE = "Overrides a member declared outside the project: calls through that type are not listed."


def test_an_override_of_an_external_member_says_what_is_not_listed(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/a.dart": """\
            class Desk implements Store, Shape {
              @override void fetch() {}
              @override void draw() {}
              void extra() {}
            }
            abstract class Shape { void draw(); }
            class Lamp extends Desk { @override void fetch() {} }
        """,
        "lib/use.dart": "import 'package:store/store.dart';\nvoid f(Store s) => s.fetch();\n",
    })
    assert _answer(graph, "Lamp.fetch") == [OUTSIDE]
    assert OUTSIDE in _answer(graph, "Desk.fetch")
    assert OUTSIDE not in _answer(graph, "Desk.draw") + _answer(graph, "Desk.extra") + _answer(graph, "Desk")


def test_a_field_with_no_node_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    graph = _graph(tmp_path, {
        "lib/a.dart": "class Trip {\n  final String? fault;\n  final int stops = 0;\n  Trip({this.fault});\n"
                      "  factory Trip.fault(String m) => Trip(fault: m);\n  factory Trip.empty() => Trip();\n}\n",
        "lib/use.dart": "import 'a.dart';\nvoid f(Trip t) => print(t.fault);\n",
    })
    assert _answer(graph, "Trip.fault") == [
        "This is the constructor. The field fault is not in the graph, nor is who reads it: search the code."]
    assert _answer(graph, "Trip.empty") == ["No affected nodes found."]
    for name, told in (("Trip.stops", True), ("Nobody.stops", False)):
        monkeypatch.setattr("sys.argv", ["graphify", "affected", name, "--graph", str(tmp_path / "graph.json")])
        with pytest.raises(SystemExit) as stop:
            mainmod.main()
        assert stop.value.code == 4
        assert ("A Dart field with no doc comment is not" in capsys.readouterr().err) == told


@pytest.mark.parametrize("name", ["Sum.operator +", "Sum.operator+()", ".operator+()"])
def test_an_operator_is_found_as_it_is_written(tmp_path: Path, name: str) -> None:
    graph = _graph(tmp_path, {"lib/a.dart": "class Sum { Sum operator +(Sum o) => o; Sum operator -(Sum o) => o; }\n"})
    assert _answer(graph, name) == ["Uses written with the operator are not linked: search the code for them."]


def test_a_relational_pattern_uses_the_member_it_tests(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {
        "lib/a.dart": "class Coin { int get worth => 1; }\n",
        "lib/use.dart": "import 'a.dart';\nvoid f(Object o) {\n  if (o case Coin(worth: > 3)) {}\n}\n",
    })
    assert _links(graph, "Coin.worth") == [(3, "INFERRED")]
