"""Updating one Dart file gives the graph a build from scratch gives.

Dart edges depend on declarations files away from the edited one: the return
type of a member, a `show` on a barrel. All code is invented.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from graphify.watch import _incremental_partners, partners_to_refresh

CART = """
    class Cart {
      Cart.empty();
      int total() => 0;
    }
    class Item {}
"""


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in {"pubspec.yaml": "name: shop\n", **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")


# Runs the CLI as another release would: its own version, no Dart grammar.
_OTHER = """
import sys
from graphify import __main__, cache
from graphify.extractors import dart_ts
cache._EXTRACTOR_VERSION = "0.0.1"
dart_ts._load_language = lambda: None
sys.argv[0] = "graphify"
__main__.main()
"""


def _cli(root: Path, out: Path, command: str, run: tuple[str, ...] = ("-m", "graphify")) -> dict[str, set[str]]:
    env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and not k.startswith("GRAPHIFY_")}
    env.update(GRAPHIFY_BACKEND="none", GRAPHIFY_OUT=str(out / "graphify-out"), GRAPHIFY_NO_AUTO_REFRESH="1",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONHASHSEED="0")
    argv = ["extract", str(root), "--code-only", "--out", str(out)] if command == "extract" else ["update", str(root)]
    done = subprocess.run([sys.executable, *run, *argv, "--no-cluster"], env=env,
                          cwd=root, text=True, capture_output=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    graph = json.loads((out / "graphify-out/graph.json").read_text(encoding="utf-8"))
    return {key: {json.dumps(row, sort_keys=True) for row in graph.get(key, [])} for key in ("nodes", "links", "edges")}


@pytest.mark.parametrize("command", ["extract", "update"])
def test_an_incremental_run_equals_a_fresh_one(tmp_path: Path, command: str) -> None:
    root = tmp_path / "src"
    _write(root, {
        "lib/cart.dart": CART,
        "lib/barrel.dart": "export 'cart.dart';\n",
        "lib/repo.dart": "import 'barrel.dart';\nclass Repo { Cart load() => Cart.empty(); }\n",
        # Mentions neither `Cart` nor its file: only `load`'s return type leads there.
        "lib/use.dart": "import 'repo.dart';\nvoid run(Repo repo) {\n  repo.load().total();\n}\n",
    })
    warm = tmp_path / "warm"
    before = _cli(root, warm, command)
    steps = {
        "a renamed member": ("lib/cart.dart", CART.replace("total()", "sum()")),
        "a narrower export": ("lib/barrel.dart", "export 'cart.dart' show Item;\n"),
        "everything back": ("lib/barrel.dart", "export 'cart.dart';\n"),
        "a deleted file": ("lib/cart.dart", None),
    }
    for n, (step, (rel, text)) in enumerate(steps.items()):
        if text is None:
            (root / rel).unlink()
        else:
            (root / rel).write_text(textwrap.dedent(text), encoding="utf-8")
        now = _cli(root, warm, command)
        assert now == _cli(root, tmp_path / f"cold{n}", command), step
        assert now != before, step
        before = now


@pytest.mark.parametrize("command", ["extract", "update"])
@pytest.mark.parametrize("built_with", ["extract", "update"])
def test_another_extractor_s_graph_is_rebuilt(tmp_path: Path, built_with: str, command: str) -> None:
    root = tmp_path / "src"
    _write(root, {
        "lib/cart.dart": CART,
        "lib/use.dart": "import 'cart.dart';\nint run(Cart cart) => cart.total();\n",
    })
    warm = tmp_path / "warm"
    before = _cli(root, warm, built_with, ("-c", _OTHER))
    now = _cli(root, warm, command)
    assert now != before
    assert now == _cli(root, tmp_path / "cold", command)


def test_a_change_list_does_not_mix_two_extractors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from graphify import cache, watch

    asked = []
    _write(tmp_path, {"lib/cart.dart": CART, "lib/use.dart": "import 'cart.dart';\nfinal cart = Cart.empty();\n"})
    monkeypatch.setattr(cache, "_EXTRACTOR_VERSION", "0.0.1")
    assert watch._rebuild_code(tmp_path, no_cluster=True)
    monkeypatch.setattr(cache, "_EXTRACTOR_VERSION", "0.0.2")
    real = watch._built_by_other_extractor
    monkeypatch.setattr(watch, "_built_by_other_extractor", lambda out: asked.append(real(out)) or asked[-1])
    for _ in range(2):
        assert watch._rebuild_code(tmp_path, changed_paths=[tmp_path / "lib/use.dart"], no_cluster=True)
    assert asked == [True, False]


def test_a_dart_change_takes_every_dart_file_from_the_cache(tmp_path: Path) -> None:
    files = [tmp_path / n for n in ("a.dart", "b.dart", "c.py")]
    for path in files:
        path.write_text("", encoding="utf-8")

    def partners(targets: list[Path], deleted: set[str]) -> list[str]:
        got = _incremental_partners(targets, deleted, files, {}, lambda s: s, tmp_path, set())
        assert partners_to_refresh(got) == []
        return [p.name for p in got]

    assert partners([files[0]], set()) == ["b.dart"]
    assert partners([], {str(tmp_path / "gone.dart")}) == ["a.dart", "b.dart"]
    assert partners([files[2]], set()) == []


def _asks(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    from graphify import watch

    asked: list[bool] = []
    real = watch._built_by_other_extractor
    monkeypatch.setattr(watch, "_built_by_other_extractor", lambda out: asked.append(real(out)) or asked[-1])
    return asked


def test_extract_reads_all_code_again_once_after_another_version_s_update(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from graphify import __main__, cache, watch

    root = tmp_path / "src"
    _write(root, {"lib/cart.dart": CART})
    monkeypatch.setattr(cache, "_EXTRACTOR_VERSION", "0.0.1")
    assert watch._rebuild_code(root, no_cluster=True)
    monkeypatch.setattr(cache, "_EXTRACTOR_VERSION", "0.0.2")
    asked = _asks(monkeypatch)
    monkeypatch.setattr(__main__, "_check_skill_version", lambda _: None)
    for clustering in ([], ["--no-cluster"], []):
        monkeypatch.setattr(sys, "argv", ["graphify", "extract", str(root), "--code-only", *clustering])
        try:
            __main__.main()
        except SystemExit as done:
            assert not done.code
    assert asked == [True, False, False]


def test_a_graph_with_no_cache_nor_stamp_is_read_again_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    from graphify import watch

    _write(tmp_path, {"lib/cart.dart": CART})
    assert watch._rebuild_code(tmp_path, no_cluster=True)
    out = tmp_path / "graphify-out"
    assert (out / "manifest.json").is_file()
    shutil.rmtree(out / "cache")
    (out / watch._BUILD_STATE_NAME).unlink(missing_ok=True)
    asked = _asks(monkeypatch)
    for _ in range(2):
        assert watch._rebuild_code(tmp_path, changed_paths=[tmp_path / "lib/cart.dart"], no_cluster=True)
    assert asked == [True, False]


@pytest.mark.parametrize("flags", [("--no-cluster",), ()])
def test_a_project_whose_files_are_never_cached_is_read_once(tmp_path: Path, flags: tuple[str, ...]) -> None:
    """JS and TS leave no AST cache, so `extract` itself has to say who built the graph."""
    import shutil

    def read_again() -> bool:
        env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and not k.startswith("GRAPHIFY_")}
        env.update(GRAPHIFY_BACKEND="none", GRAPHIFY_NO_AUTO_REFRESH="1", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        done = subprocess.run([sys.executable, "-m", "graphify", "extract", ".", "--code-only", *flags], env=env,
                              cwd=tmp_path, text=True, capture_output=True, timeout=60)
        assert done.returncode == 0, done.stdout + done.stderr
        return "built by another graphify" in done.stdout + done.stderr

    cache = tmp_path / "graphify-out/cache"
    (tmp_path / "one.ts").write_text("export const one = 1;\n", encoding="utf-8")
    assert not read_again()
    assert not list(cache.glob("ast/*/*.json")), "TS is cached now: this test needs another language"
    (tmp_path / "two.ts").write_text("export const two = 2;\n", encoding="utf-8")
    assert not read_again()
    shutil.rmtree(cache)
    assert [read_again(), read_again()] == [True, False]


def test_a_use_with_no_known_type_follows_an_incremental_run(tmp_path: Path) -> None:
    """What `affected` says of unresolved uses comes from node attributes: an
    edit has to move them as it moves the edges."""
    def kept(out: Path) -> dict:
        graph = json.loads((out / "graphify-out/graph.json").read_text(encoding="utf-8"))
        return {n["id"]: {k: n[k] for k in ("unresolved_uses", "called_as") if k in n} for n in graph["nodes"]}

    root, warm = tmp_path / "src", tmp_path / "warm"
    _write(root, {"lib/cart.dart": CART, "lib/use.dart": "int run(cart) => cart.total();\n"})
    for text in (None, "\n\nint run(cart) => cart.total();\n", "int run(Object cart) => 1;\n"):
        if text is not None:
            _write(root, {"lib/use.dart": text})
        _cli(root, warm, "update")
        cold = tmp_path / f"cold{len(text or '')}"
        _cli(root, cold, "update")
        assert kept(warm) == kept(cold)
        assert any(kept(warm).values()) == ("total" in (text or "total"))
