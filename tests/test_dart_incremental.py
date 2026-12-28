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


def _cli(root: Path, out: Path, command: str) -> dict[str, set[str]]:
    env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and not k.startswith("GRAPHIFY_")}
    env.update(GRAPHIFY_BACKEND="none", GRAPHIFY_OUT=str(out / "graphify-out"), GRAPHIFY_NO_AUTO_REFRESH="1",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONHASHSEED="0")
    argv = ["extract", str(root), "--code-only", "--out", str(out)] if command == "extract" else ["update", str(root)]
    done = subprocess.run([sys.executable, "-m", "graphify", *argv, "--no-cluster"], env=env,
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
