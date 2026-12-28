"""The tree-sitter Dart extractor and the cross-file pass that links its facts.

Both read invented code. Everything here needs the optional grammar; the regex
extractor used without it has its own tests in ``test_dart.py``.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from graphify.affected import affected_nodes, load_graph, resolve_seed_outcome
from graphify.extract import extract
from graphify.extractors import dart_ts

pytestmark = pytest.mark.skipif(dart_ts._load_language() is None, reason="needs tree-sitter-language-pack")

PUBSPEC = "name: shop\nversion: 1.0.0\n"


def _write(root: Path, files: dict[str, str]) -> list[Path]:
    paths = []
    for rel, text in {"pubspec.yaml": PUBSPEC, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        if rel.endswith(".dart"):
            paths.append(path)
    return paths


class _Graph:
    def __init__(self, root: Path, files: dict[str, str]) -> None:
        self.result = extract(_write(root, files), cache_root=root, root=root)
        self.nodes = {n["id"]: n for n in self.result["nodes"]}

    def name(self, nid: str) -> str:
        """``file`` for a file node, ``file:label`` for the rest."""
        node = self.nodes[nid]
        base = Path(node["source_file"]).name
        return base if node["label"] == base else f"{base}:{node['label']}"

    def edges(self, *relations: str) -> set[tuple[str, str]]:
        return {(self.name(e["source"]), self.name(e["target"]))
                for e in self.result["edges"] if e["relation"] in relations}

    def edge(self, source: str, target: str) -> dict:
        found = [e for e in self.result["edges"]
                 if self.name(e["source"]) == source and self.name(e["target"]) == target]
        assert len(found) == 1, found
        return found[0]

    def labels(self) -> list[str]:
        return sorted(n["label"] for n in self.result["nodes"])


CART = """
    /// Items waiting for checkout.
    class Cart {
      const Cart(this.items);
      Cart.empty() : items = const [];
      factory Cart.fromJson(Map<String, Object?> json) => Cart.empty();
      final List<Item> items;
      static const int limit = 9;
      Item get first => items.first;
      int total() => items.length;
      void _log() {}
    }

    class Item {
      const Item(this.price);
      final int price;
      Item discounted() => this;
    }
"""


def test_a_use_points_at_the_declaration_and_mints_no_copy(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/page.dart": """
            import 'package:shop/cart.dart';
            import 'package:flutter/material.dart';

            class CartPage extends StatelessWidget {
              final Cart cart;
              Widget build(BuildContext context) => Text('${cart.total()}');
            }
        """,
    })
    assert g.labels().count("Cart") == 1
    assert all(n["source_file"] and n["source_location"] for n in g.result["nodes"])
    assert ("page.dart", "cart.dart") in g.edges("imports")
    assert ("page.dart:CartPage", "cart.dart:Cart") in g.edges("references")
    assert ("page.dart:.build()", "cart.dart:.total()") in g.edges("calls")
    # Nothing outside the corpus becomes a node.
    assert not {"StatelessWidget", "Widget", "BuildContext", "Text", "package:flutter/material.dart"} & set(g.labels())


def test_members_hang_from_their_type(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/cart.dart": CART})
    assert g.edges("method") == {
        ("cart.dart:Cart", f"cart.dart:{m}") for m in (".empty()", ".fromJson()", ".first", ".total()", "._log()")
    } | {("cart.dart:Item", "cart.dart:.discounted()")}
    assert g.edges("contains") == {
        ("cart.dart", "cart.dart:Cart"), ("cart.dart", "cart.dart:Item"), ("cart.dart:Cart", "cart.dart:limit"),
    }
    cart = next(n for n in g.result["nodes"] if n["label"] == "Cart")
    assert (cart["source_location"], cart["doc"]) == ("L3", "Items waiting for checkout.")


@pytest.mark.parametrize("directive, linked", [
    ("import 'cart.dart';", True),
    ("import 'package:shop/cart.dart' show Cart;", True),
    ("import 'package:shop/cart.dart' show Item;", False),
    ("import 'package:shop/cart.dart' hide Cart;", False),
    ("import 'package:shop/cart.dart' as c;", False),
    ("import 'package:other/cart.dart';", False),
    ("import 'barrel.dart';", True),
])
def test_a_name_is_visible_only_through_its_imports(tmp_path: Path, directive: str, linked: bool) -> None:
    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/barrel.dart": "export 'cart.dart';",
        "lib/use.dart": f"{directive}\nvoid run() {{ Cart.empty(); }}\n",
    })
    assert (("use.dart:run()", "cart.dart:.empty()") in g.edges("calls")) is linked


def test_a_prefixed_name_and_a_conditional_import(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/stub.dart": "void save() {}",
        "lib/io.dart": "void save() {}",
        "lib/use.dart": """
            import 'cart.dart' as c;
            import 'stub.dart' if (dart.library.io) 'io.dart';
            void run(c.Cart cart) { c.Cart.empty(); save(); }
        """,
    })
    assert ("use.dart:run()", "cart.dart:Cart") in g.edges("references")
    assert ("use.dart:run()", "cart.dart:.empty()") in g.edges("calls")
    assert {("use.dart", "stub.dart"), ("use.dart", "io.dart")} <= g.edges("imports")


def test_a_relative_import_stops_at_the_package_root(tmp_path: Path) -> None:
    graph = _Graph(tmp_path, {
        "lib/shared/lamp.dart": "class Lamp {}\n",
        "lib/a/b/room.dart": "import '../../../../shared/lamp.dart';\nfinal Lamp lamp = Lamp();\n",
    })
    assert ("room.dart", "lamp.dart") in graph.edges("imports", "imports_from")


def test_naming_a_class_to_reach_its_member_is_a_use_of_both(tmp_path: Path) -> None:
    graph = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/use.dart": "import 'cart.dart';\nfinal cart = Cart.fromJson({});\nint sum(Cart c) => c.total();\n",
        "lib/far.dart": "import 'use.dart';\nint more() => cart.total();\n",
    })
    uses = graph.edges("calls", "references")
    assert {("use.dart:cart", "cart.dart:Cart"), ("use.dart:cart", "cart.dart:.fromJson()")} <= uses
    assert ("far.dart:more()", "cart.dart:.total()") in uses
    assert ("far.dart:more()", "cart.dart:Cart") not in uses


def test_two_packages_of_one_name_keep_to_their_own_files(tmp_path: Path) -> None:
    paths = []
    for root in ("one", "two"):
        paths += _write(tmp_path / root, {
            "lib/lamp.dart": "class Lamp {}\n",
            "lib/room.dart": "import 'package:shop/lamp.dart';\nfinal lamp = Lamp();\n",
        })
    paths += _write(tmp_path / "third", {
        "pubspec.yaml": "name: third\n",
        "lib/shop.dart": "import 'package:shop/lamp.dart';\nfinal lamp = Lamp();\n",
    })
    result = extract(paths, cache_root=tmp_path, root=tmp_path)
    where = {n["id"]: n["source_file"] for n in result["nodes"]}
    crossed = {(where[e["source"]], where[e["target"]]) for e in result["edges"]
               if where[e["source"]] != where[e["target"]]}
    assert crossed == {("one/lib/room.dart", "one/lib/lamp.dart"), ("two/lib/room.dart", "two/lib/lamp.dart")}


@pytest.mark.parametrize("body, linked", [
    ("if (x is B) x.run();", True),
    ("if (x is B && x.run()) return;", True),
    ("if (x is! B) return; x.run();", True),
    ("if (x is! B || !x.run()) return;", True),
    ("if (!(x is B)) { throw x; } x.run();", True),
    ("if (x is! B) { print(x); } else { x.run(); }", True),
    ("final ok = x is! B ? false : x.run();", True),
    ("final all = [if (x is B) x.run()];", True),
    ("while (x is B) { x.run(); }", True),
    ("if (x is! B) x.run();", False),
    ("if (x is B) { print(x); } x.run();", False),
    ("if (x is! B) { print(x); } x.run();", False),
    ("if (x is B || x.run()) return;", False),
    ("final ok = x is B ? true : x.run();", False),
    ("final ok = x is B; x.run();", False),
    ("while (x is B) {} x.run();", False),
])
@pytest.mark.parametrize("subject", ["parameter", "field"])
def test_a_type_test_holds_only_where_it_was_proven(tmp_path: Path, body: str, linked: bool, subject: str) -> None:
    head = "void go(dynamic x) {" if subject == "parameter" else "class Go { dynamic x; void go() {"
    tail = "}" if subject == "parameter" else "} }"
    graph = _Graph(tmp_path, {
        "lib/b.dart": "class B { bool run() => true; }\n",
        "lib/go.dart": f"import 'b.dart';\n{head} {body} {tail}\n",
    })
    runs = [e for e in graph.result["edges"] if e["relation"] == "calls" and graph.name(e["target"]) == "b.dart:.run()"]
    assert bool(runs) == linked


def test_a_syntax_error_that_loses_a_declaration_is_reported(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = "class Kept {}\n\nclass Torn {\n  void a( {\n    if (\n  }\n\nclass Lost {\n  int b() => 1;\n}\n"
    graph = _Graph(tmp_path, {"lib/broken.dart": broken})
    assert "Lost" not in graph.labels()
    assert "lib/broken.dart (error region at line 3" in capsys.readouterr().err


def test_a_syntax_error_that_loses_nothing_is_not_reported(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    graph = _Graph(tmp_path, {"lib/odd.dart": "class Kept {\n  int a() => 1 +;\n}\n\nclass Also {}\n"})
    assert {"Kept", "Also", ".a()"} <= set(graph.labels())
    assert "syntax errors" not in capsys.readouterr().err


def test_a_local_function_is_not_a_lost_declaration(tmp_path: Path) -> None:
    broken = "\n  final (:a, :b) = = 1;\n  void open() => a;\n  @@\n"
    path = tmp_path / "a.dart"
    path.write_text(f"void main() {{{broken}}}\n", encoding="utf-8")
    assert "parse_errors" not in dart_ts.extract_dart(path)


def test_parts_share_the_library_scope(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/state.dart": "import 'cart.dart';\npart 'state_part.dart';\nclass _Base {}\n",
        "lib/state_part.dart": "part of 'state.dart';\nclass Ready extends _Base { final Cart cart; }\n",
    })
    assert ("state.dart", "state_part.dart") in g.edges("includes")
    assert ("state_part.dart:Ready", "state.dart:_Base") in g.edges("inherits")
    assert ("state_part.dart:Ready", "cart.dart:Cart") in g.edges("references")


def test_the_receiver_type_picks_the_member(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/repo.dart": """
            import 'cart.dart';
            class Repo {
              Future<Cart> load() async => Cart.empty();
              void total() {}
            }
        """,
        "lib/use.dart": """
            import 'cart.dart';
            import 'repo.dart';
            class Screen {
              Screen(this.repo);
              final Repo repo;
              Future<void> open() async {
                final cart = await repo.load();
                cart.total();
                for (final item in cart.items) { item.discounted(); }
                cart.items.where((i) => i.price > 1).map((i) => i.discounted());
              }
              void find() { locator<Repo>().total(); }
              void unknown(dynamic x) { x.total(); }
            }
        """,
    })
    calls = g.edges("calls")
    assert ("use.dart:.open()", "repo.dart:.load()") in calls
    assert ("use.dart:.open()", "cart.dart:.total()") in calls
    assert ("use.dart:.open()", "repo.dart:.total()") not in calls
    assert ("use.dart:.find()", "repo.dart:.total()") in calls
    assert not [target for source, target in calls if source == "use.dart:.unknown()"]
    twice = g.edge("use.dart:.open()", "cart.dart:.discounted()")
    assert twice["confidence"] == "INFERRED"
    assert [twice["source_location"], *(s["source_location"] for s in twice["also_seen"])] == ["L10", "L11"]


def test_locals_and_members_shadow_the_library(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/a.dart": """
        void save() {}
        void send() {}
        class Form {
          void save() {}
          void submit(void Function() send) { save(); send(); }
        }
    """})
    ids = {e["target"] for e in g.result["edges"] if e["relation"] == "calls"}
    assert ids == {"lib_a_form_save"}


def test_inherited_members_and_overrides(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/base.dart": "abstract class Store {\n  void put();\n  void drop() {}\n}\nmixin Loud { void shout() {} }\n",
        "lib/disk.dart": """
            import 'base.dart';
            class Disk extends Store with Loud {
              void put() { drop(); shout(); super.drop(); }
            }
        """,
    })
    assert ("disk.dart:Disk", "base.dart:Store") in g.edges("inherits")
    assert ("disk.dart:Disk", "base.dart:Loud") in g.edges("mixes_in")
    assert {("disk.dart:.put()", "base.dart:.drop()"), ("disk.dart:.put()", "base.dart:.shout()")} <= g.edges("calls")
    assert ("base.dart:.put()", "disk.dart:.put()") in g.edges("dispatches_to")


def test_flutter_generics_type_their_closures(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/state.dart": "class CartState { bool isEmpty() => true; }\nclass CartCubit extends Cubit<CartState> { void load() { state.isEmpty(); } }\n",
        "lib/view.dart": """
            import 'state.dart';
            class View extends StatefulWidget { void refresh() {} }
            class _ViewState extends State<View> {
              Widget build(BuildContext context) {
                widget.refresh();
                context.read<CartCubit>().load();
                return BlocBuilder<CartCubit, CartState>(builder: (context, state) => Text('${state.isEmpty()}'));
              }
            }
        """,
    })
    assert ("state.dart:.load()", "state.dart:.isEmpty()") in g.edges("calls")
    assert {("view.dart:.build()", t) for t in ("view.dart:.refresh()", "state.dart:.load()", "state.dart:.isEmpty()")} <= g.edges("calls")


def test_extensions_enums_patterns_and_callbacks(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {
        "lib/kit.dart": """
            enum Size { small, large; bool get big => this == Size.large; }
            extension Shout on String { String loud() => toUpperCase(); }
            sealed class Shape { void draw() {} }
            class Circle extends Shape { Circle(this.size); final Size size; }
            class Button { const Button({required this.onTap}); final void Function(Shape shape) onTap; }
        """,
        "lib/use.dart": """
            import 'kit.dart';
            void run(Shape shape) {
              'a'.loud();
              switch (shape) { case Circle(:final size): size.big; }
              Button(onTap: (s) => s.draw());
              if (shape is Circle) { shape.size.big; }
            }
        """,
    })
    use = {t.split(":", 1)[1] for s, t in g.edges("calls", "references") if s == "use.dart:run()"}
    assert use == {"Shape", ".loud()", "Circle", ".big", "Button", "onTap", ".draw()"}
    assert ("kit.dart:.big", "kit.dart:large") in g.edges("references")


def test_generated_provider_names_lead_to_their_source(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/p.dart": """
        @riverpod
        int answer(Ref ref) => 42;
        @riverpod
        class CounterNotifier extends _$CounterNotifier { void bump() {} }
        void run(WidgetRef ref) {
          ref.watch(answerProvider);
          ref.read(counterProvider.notifier).bump();
        }
    """})
    used = {t for s, t in g.edges("references", "calls") if s == "p.dart:run()"}
    assert used == {"p.dart:answer()", "p.dart:CounterNotifier", "p.dart:.bump()"}
    assert g.edge("p.dart", "p.dart:CounterNotifier")["source_location"] == "L5"


def test_names_that_normalize_to_nothing_or_to_a_twin_keep_apart(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/a.dart": r"""
        class Only { Only._(); static final Only instance = Only._(); }
        void _() {}
        void __() {}
        void $() {}
        void run() {}
        void _run() {}
        class Run {}
    """})
    ids = [n["id"] for n in g.result["nodes"]]
    assert len(ids) == len(set(ids))
    assert sorted(n["label"] for n in g.result["nodes"] if n["source_location"] != "L1") == sorted(
        ["Only", "instance", "_()", "__()", "$()", "run()", "_run()", "Run"])
    assert "lib_a" in ids  # the file node survives `Only._()` and `_`


def test_forms_the_grammar_rejects_still_parse(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/a.dart": """
        /// About this file.
        library;

        sealed class Load {}
        class Busy extends Load {}
        class Failed extends Load {}
        class Done extends Load { void show() {} }

        void run(Load load) {
          switch (load) {
            case Busy():
              break;
            case Done done:
              done.show();
          }
          final text = switch (load) { Busy() || Failed() => 'a', _ => 'b' };
        }
        void after(Done done) { done.show(); }
    """})
    calls = g.edges("calls")
    assert {("a.dart:run()", "a.dart:.show()"), ("a.dart:after()", "a.dart:.show()")} <= calls
    assert {("a.dart:run()", "a.dart:Busy"), ("a.dart:run()", "a.dart:Failed")} <= g.edges("references")
    assert next(n for n in g.result["nodes"] if n["label"] == "a.dart")["doc"] == "About this file."
    after = next(n for n in g.result["nodes"] if n["label"] == "after()")
    assert after["source_location"] == "L19"


def test_a_generic_call_after_await_is_not_a_comparison(tmp_path: Path) -> None:
    g = _Graph(tmp_path, {"lib/a.dart": """
        class Data { void use() {} }
        class Box { Future<T> open<T>(int q) async => throw q; }
        Future<void> run(Box box) async {
          (await box.open<Data>(1)).use();
          await box.open<Data>(2);
        }
    """})
    assert {("a.dart:run()", "a.dart:.open()"), ("a.dart:run()", "a.dart:.use()")} <= g.edges("calls")


def test_affected_takes_a_class_name_alone(tmp_path: Path) -> None:
    import networkx as nx

    g = _Graph(tmp_path, {
        "lib/cart.dart": CART,
        "lib/other.dart": "class Item {}\n",
        "lib/use.dart": "import 'cart.dart';\nvoid run() {\n  Cart.empty();\n}\n",
    })
    graph = nx.node_link_graph({"directed": True, "multigraph": False, "graph": {},
                                "nodes": g.result["nodes"], "links": g.result["edges"]}, edges="links")
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(nx.node_link_data(graph, edges="links")), encoding="utf-8")
    graph = load_graph(path)
    seed, rivals = resolve_seed_outcome(graph, "Cart")
    assert seed is not None and not rivals
    hits = {(g.name(h.node_id), h.via_location) for h in affected_nodes(graph, seed, relations=("calls",), depth=1)}
    assert ("use.dart:run()", "L3") in hits
    seed, rivals = resolve_seed_outcome(graph, "Item")
    assert seed is None and len(rivals) == 2


def test_the_regex_fallback_is_announced_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(dart_ts, "_load_language", lambda: None)
    monkeypatch.setattr(dart_ts, "_FALLBACK_TOLD", False)
    for name in ("one", "two"):
        _Graph(tmp_path / name, {"lib/a.dart": "class A {}\n"})
    assert capsys.readouterr().err.count("Install the `dart` extra") == 1


def test_without_the_grammar_the_regex_extractor_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dart_ts, "_load_language", lambda: None)
    path = _write(tmp_path, {"lib/cart.dart": CART})[0]
    result = dart_ts.extract_dart(path)
    assert "dart_facts" not in result
    assert "Cart" in {n["label"] for n in result["nodes"]}
