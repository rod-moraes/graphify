"""Cross-file resolution for Dart.

:mod:`graphify.extractors.dart_ts` leaves ``dart_facts`` on every file it
extracts: its directives, the types it declares and an outline of what each body
mentions. This pass reads the facts of the whole corpus and turns them into
edges between declarations, following Dart's own rules:

- a URI is resolved against the importing file or, for ``package:``, against the
  ``pubspec.yaml`` that names the package; ``show``, ``hide``, ``as``, re-exports
  and parts are honoured;
- a bare name is looked up in the enclosing functions, the class, the library,
  its imports and finally the inherited members;
- a member access follows the static type of its receiver, taken from
  annotations, initializers, constructor calls and the few core and Flutter
  generics listed below.

A name found lexically gives an ``EXTRACTED`` edge and one found through a
receiver's type an ``INFERRED`` one. A name the corpus does not declare gives no
edge and no node: an SDK or package symbol has no source to point at.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

_PACKAGE_NAME_RE = re.compile(r"^name:[ \t]*['\"]?([A-Za-z0-9_]+)", re.MULTILINE)

_TYPE_KINDS = frozenset({"class", "mixin", "enum", "extension"})

_SEQUENCES = frozenset({"List", "Iterable", "Set", "Queue", "Stream", "UnmodifiableListView"})
_SAME_SEQUENCE = frozenset({
    "where", "toList", "toSet", "reversed", "take", "skip", "takeWhile", "skipWhile",
    "followedBy", "sublist", "sorted", "sortedBy", "distinct", "union", "difference",
    "intersection", "whereNot", "asBroadcastStream", "getRange",
})
_ELEMENT = frozenset({
    "first", "last", "single", "firstWhere", "lastWhere", "singleWhere", "elementAt",
    "removeAt", "removeLast", "reduce", "firstOrNull", "lastOrNull", "singleOrNull",
    "firstWhereOrNull", "lastWhereOrNull", "singleWhereOrNull", "elementAtOrNull", "lookup",
})
# Members of generic types declared outside the corpus whose type is one of the
# type arguments: {type: {member: argument index}}.
_ARGUMENT_MEMBERS: dict[str, dict[str, int]] = {
    "State": {"widget": 0}, "ConsumerState": {"widget": 0},
    "Cubit": {"state": 0}, "Bloc": {"state": 1}, "HydratedCubit": {"state": 0},
    "HydratedBloc": {"state": 1}, "StateNotifier": {"state": 0}, "Notifier": {"state": 0},
    "AutoDisposeNotifier": {"state": 0},
    "ValueNotifier": {"value": 0}, "ValueListenable": {"value": 0},
    "AsyncSnapshot": {"data": 0, "requireData": 0},
    "AsyncValue": {"value": 0, "valueOrNull": 0, "requireValue": 0},
    "MapEntry": {"key": 0, "value": 1},
    "Map": {"remove": 1, "putIfAbsent": 1, "update": 1},
}
# Parameter types of the closures handed to widely used generic widgets:
# {constructor: {label: parameter types}}; a number is a type argument.
_CLOSURE_PARAMS: dict[str, dict[str, tuple]] = {
    "BlocBuilder": {"builder": (None, 1), "buildWhen": (1, 1)},
    "BlocListener": {"listener": (None, 1), "listenWhen": (1, 1)},
    "BlocConsumer": {"builder": (None, 1), "listener": (None, 1), "buildWhen": (1, 1), "listenWhen": (1, 1)},
    "BlocSelector": {"selector": (1,), "builder": (None, 2)},
    "ValueListenableBuilder": {"builder": (None, 0, None)},
    "StreamBuilder": {"builder": (None, "AsyncSnapshot")},
    "FutureBuilder": {"builder": (None, "AsyncSnapshot")},
    "Consumer": {"builder": (None, 0, None)},
    "Selector": {"selector": (None, 0), "builder": (None, 1, None)},
}
_BOOL = ("X", "bool", ())


class _Decl:
    __slots__ = ("file", "name", "kind", "index", "raw", "tparams", "provider")

    def __init__(self, file: "_File", raw: dict, name: str | None = None, provider: bool = False) -> None:
        self.file = file
        self.raw = raw
        self.name = raw["n"] if name is None else name
        self.kind = raw["k"]
        self.index = raw["i"]
        self.tparams = raw.get("tp") or []
        self.provider = provider

    @property
    def id(self) -> str:
        return self.file.nodes[self.index]["id"]


class _File:
    def __init__(self, result: dict) -> None:
        self.nodes = result["nodes"]
        self.facts = result["dart_facts"]
        self.source = str(self.nodes[0]["source_file"])
        self.path = os.path.abspath(self.source).replace("\\", "/")
        self.library: _File = self
        self.imports: list[tuple] = []       # (prefix, targets, combinators)
        self.exports: list[tuple] = []       # (targets, combinators)
        self.scope: dict[str, _Decl] = {}    # library-wide, on the library's file
        self.public: dict[str, _Decl] = {}
        self.extensions: list[_Decl] = []
        self.found: dict[tuple, _Decl | None] = {}
        self.decls = [_Decl(self, raw) for raw in self.facts["decls"]]

    @property
    def id(self) -> str:
        return self.nodes[0]["id"]


def _allowed(name: str, combinators: list) -> bool:
    return all((name in names) == (kind == "show") for kind, names in combinators)


def resolve_dart_references(per_file: list[dict], all_nodes: list[dict], all_edges: list[dict]) -> None:
    """Link every Dart file's facts across the corpus; see the module docs."""
    files = [
        _File(result) for result in per_file
        if isinstance(result, dict) and result.get("dart_facts") and result.get("nodes")
    ]
    if files:
        files.sort(key=lambda f: f.path)
        all_edges.extend(_Resolver(files).run())


class _Resolver:
    def __init__(self, files: list[_File]) -> None:
        self.files = files
        self.by_path = {f.path: f for f in files}
        self.packages: dict[str, tuple[str, str] | None] = {}
        self.package_roots: dict[str, set[str]] = {}
        self.edges: list[dict] = []
        self.inferred: dict[tuple, tuple | None] = {}

    # --- libraries ------------------------------------------------------------

    def package_of(self, directory: str) -> tuple[str, str] | None:
        """``(name, root)`` of the nearest ``pubspec.yaml`` at or above ``directory``."""
        if directory in self.packages:
            return self.packages[directory]
        found = None
        try:
            text = Path(directory, "pubspec.yaml").read_text(encoding="utf-8", errors="replace")
            match = _PACKAGE_NAME_RE.search(text)
            if match:
                found = (match.group(1), directory)
        except OSError:
            pass
        parent = os.path.dirname(directory)
        if found is None and parent != directory:
            found = self.package_of(parent)
        self.packages[directory] = found
        return found

    def target(self, file: _File, uri: str) -> _File | None:
        if uri.startswith("package:"):
            name, _, rest = uri[len("package:"):].partition("/")
            roots = self.package_roots.get(name, set())
            if len(roots) > 1:
                # Two packages of one name (an app and its copy): a file means its
                # own. From a third package nothing tells them apart.
                own = self.package_of(os.path.dirname(file.path))
                roots = {own[1].replace("\\", "/").rstrip("/")} if own and own[0] == name else set()
            return next((self.by_path.get(f"{root}/lib/{rest}") for root in roots), None)
        if ":" in uri.split("/", 1)[0]:
            return None
        directory = os.path.dirname(file.path).replace("\\", "/")
        package = self.package_of(os.path.dirname(file.path))
        lib = package[1].replace("\\", "/").rstrip("/") + "/lib" if package else None
        if lib and f"{directory}/".startswith(f"{lib}/"):
            # Under lib/ the base is a `package:` URI, where a `..` too many stops
            # at the package root instead of leaving lib/.
            joined = lib + os.path.normpath(f"{directory[len(lib):]}/{uri}".replace("//", "/")).replace("\\", "/")
        else:
            joined = os.path.normpath(f"{directory}/{uri}").replace("\\", "/")
        return self.by_path.get(joined)

    def link_libraries(self) -> None:
        for file in self.files:
            package = self.package_of(os.path.dirname(file.path))
            if package:
                self.package_roots.setdefault(package[0], set()).add(package[1].replace("\\", "/").rstrip("/"))
        named = {f.facts["library"]: f for f in self.files if f.facts["library"]}
        for file in self.files:
            for uri, line in file.facts["parts"]:
                part = self.target(file, uri)
                if part is not None and part is not file:
                    part.library = file
                    self.edge(file, file.id, part.id, "includes", [line], context="part")
        for file in self.files:
            owner = file.facts["part_of"]
            if owner and file.library is file:
                parent = self.target(file, owner[0]) if owner[0].endswith(".dart") else named.get(owner[0])
                if parent is not None and parent is not file:
                    file.library = parent
                    self.edge(file, parent.id, file.id, "includes", [owner[1]], context="part")
        for file in self.files:
            library = file.library
            for decl in file.decls:
                if decl.kind == "extension":
                    library.extensions.append(decl)
                if decl.name:
                    library.scope.setdefault(decl.name, decl)
        for file in self.files:
            for decl in file.decls:
                for alias in decl.raw.get("alias") or ():
                    file.library.scope.setdefault(alias, _Decl(file, decl.raw, alias, provider=True))
            linked: dict[str, tuple[str, list[int]]] = {}
            for exports, uris, prefix, combinators, line in file.facts["imports"]:
                targets = []
                for uri in uris:
                    target = self.target(file, uri)
                    if target is None or target is file:
                        continue
                    targets.append(target.library)
                    linked.setdefault(target.id, ("re_exports" if exports else "imports", []))[1].append(line)
                if exports:
                    file.library.exports.append((targets, combinators))
                else:
                    file.library.imports.append((prefix, targets, combinators))
            for target_id, (relation, lines) in linked.items():
                self.edge(file, file.id, target_id, relation, lines, context="export" if relation == "re_exports" else "import")
        libraries = [f for f in self.files if f.library is f]
        for lib in libraries:
            lib.public = {n: d for n, d in lib.scope.items() if not n.startswith("_")}
        changed = True
        while changed:
            changed = False
            for lib in libraries:
                for targets, combinators in lib.exports:
                    for target in targets:
                        for name, decl in list(target.public.items()):
                            if name not in lib.public and _allowed(name, combinators):
                                lib.public[name] = decl
                                changed = True

    def lookup(self, lib: _File, prefix: str, name: str) -> _Decl | None:
        key = (prefix, name)
        if key in lib.found:
            return lib.found[key]
        got = None if prefix else lib.scope.get(name)
        if got is None and not name.startswith("_"):
            for pre, targets, combinators in lib.imports:
                if (pre or "") != prefix or not _allowed(name, combinators):
                    continue
                got = next((t.public[name] for t in targets if name in t.public), None)
                if got is not None:
                    break
        lib.found[key] = got
        return got

    def has_prefix(self, lib: _File, name: str) -> bool:
        return any(pre == name for pre, _, _ in lib.imports)

    # --- types ----------------------------------------------------------------

    def type(self, file: _File, ref: list | None, env: dict, depth: int = 0) -> tuple | None:
        """The value of type ``ref`` as written in ``file``, or None if unknown."""
        if ref is None or depth > 12:
            return None
        prefix, name, args, _line = ref
        if not prefix and name in env:
            return env[name]
        values = tuple(self.type(file, a, env, depth + 1) for a in args)
        decl = self.lookup(file.library, prefix, name)
        if decl is None:
            return ("X", name, values)
        if decl.kind == "alias":
            inner = {p: values[i] if i < len(values) else None for i, p in enumerate(decl.tparams)}
            return self.type(decl.file, decl.raw["t"], inner, depth + 1)
        return ("I", decl, values) if decl.kind in _TYPE_KINDS else None

    @staticmethod
    def env_of(value: tuple) -> dict:
        decl, args = value[1], value[2]
        return {p: args[i] if i < len(args) else None for i, p in enumerate(decl.tparams)}

    def supertypes(self, value: tuple, own_on: bool = True) -> list[tuple]:
        """Direct supertypes, nearest in Dart's member lookup order first."""
        decl = value[1]
        raw = decl.raw
        env = self.env_of(value)
        refs = [*reversed(raw.get("mix") or ()), raw.get("sup"), *(raw.get("imp") or ())]
        if own_on:
            refs.extend(raw.get("on") or ())
        out = [self.type(decl.file, ref, env) for ref in refs if ref]
        return [t for t in out if t]

    def member(self, value: tuple, name: str, skip_own: bool = False) -> tuple | None:
        """``(declaring type, record)`` of an instance member, or
        ``(external type, None)`` when a supertype outside the corpus types it."""
        queue = [value]
        seen = set()
        external = None
        while queue:
            current = queue.pop(0)
            if current[0] == "X":
                if external is None and name in _ARGUMENT_MEMBERS.get(current[1], ()):
                    external = current
                continue
            if current[0] != "I" or id(current[1].raw) in seen:
                continue
            seen.add(id(current[1].raw))
            record = current[1].raw.get("m", {}).get(name)
            if record is not None and not record[3] and not (skip_own and current is value):
                return current, record
            queue[:0] = self.supertypes(current)
        return (external, None) if external else None

    def extension_member(self, lib: _File, value: tuple, name: str) -> tuple | None:
        names = {value[1] if value[0] == "X" else value[1].name}
        visible = list(lib.extensions)
        for _, targets, combinators in lib.imports:
            for target in targets:
                visible.extend(
                    d for n, d in target.public.items() if d.kind == "extension" and _allowed(n, combinators))
        for ext in visible:
            record = ext.raw["m"].get(name)
            if record is None or record[3] or not ext.raw["on"]:
                continue
            on = ext.raw["on"][0]
            if on[1] in ext.tparams or not self.matches(value, on[1], names):
                continue
            env = {}
            for i, arg in enumerate(on[2]):
                if arg and arg[1] in ext.tparams and i < len(value[2]):
                    env[arg[1]] = value[2][i]
            return ("I", ext, tuple(env.get(p) for p in ext.tparams)), record
        return None

    def matches(self, value: tuple, name: str, names: set[str]) -> bool:
        if name in names or (name == "Iterable" and value[1] in _SEQUENCES):
            return True
        if name == "num" and value[1] in ("int", "double"):
            return True
        queue, seen = [value], set()
        while queue:
            current = queue.pop()
            if current[0] == "X":
                if current[1] == name:
                    return True
            elif current[0] == "I" and id(current[1].raw) not in seen:
                seen.add(id(current[1].raw))
                if current[1].name == name:
                    return True
                queue.extend(self.supertypes(current))
        return False

    def record_type(self, owner: tuple, record: list, targs: tuple = ()) -> tuple | None:
        """The type a member yields: its declared type or that of its initializer."""
        decl = owner[1]
        env = self.env_of(owner)
        names = record[5] if len(record) > 5 else []
        env.update((p, targs[i] if i < len(targs) else None) for i, p in enumerate(names))
        if record[2]:
            return self.type(decl.file, record[2], env)
        return self.infer(decl.file, record[4])

    def infer(self, file: _File, body: int | None) -> tuple | None:
        if body is None or body < 0:
            return None
        key = (file.path, body)
        if key not in self.inferred:
            self.inferred[key] = None  # a cycle has no type
            self.inferred[key] = _Body(self, file, body, quiet=True).value()
        return self.inferred[key]

    # --- output ---------------------------------------------------------------

    def edge(self, file: _File, source: str, target: str, relation: str, lines, *,
             exact: bool = True, context: str | None = None) -> None:
        if source == target:
            return
        lines = sorted(set(lines))
        evidence = {
            "confidence": "EXTRACTED" if exact else "INFERRED",
            "confidence_score": 1.0 if exact else 0.85,
            "source_file": file.source,
        }
        edge = {"source": source, "target": target, "relation": relation, "weight": 1.0,
                **evidence, "source_location": f"L{lines[0]}" if lines else None}
        if context:
            edge["context"] = context
        if len(lines) > 1:
            edge["also_seen"] = [{**evidence, "source_location": f"L{n}"} for n in lines[1:]]
        self.edges.append(edge)

    def run(self) -> list[dict]:
        self.link_libraries()
        templates = {t: f.nodes[i]["id"] for f in self.files for i, _, ids, _ in f.facts["docs"] for t in ids}
        for file in self.files:
            uses: dict[tuple[str, str], list] = {}
            for at in range(len(file.facts["bodies"])):
                _Body(self, file, at, uses=uses).run()
            for decl in file.decls:
                if decl.kind in _TYPE_KINDS:
                    self.hierarchy(file, decl, uses)
            for (source, target), (relation, exact, lines) in uses.items():
                self.edge(file, source, target, relation, lines, exact=exact)
            for index, see_also, _, macros in file.facts["docs"]:
                source = file.nodes[index]["id"]
                linked = {t for s, t in uses if s == source}
                for name in see_also:
                    found = self.lookup(file.library, "", name)
                    if found is not None and found.id not in linked:
                        linked.add(found.id)
                        self.edge(file, source, found.id, "references", [], context="dartdoc_see_also")
                for macro in macros:
                    owner = templates.get(macro)
                    if owner and owner not in linked:
                        linked.add(owner)
                        self.edge(file, source, owner, "references", [], context="dartdoc_macro")
        return self.edges

    def hierarchy(self, file: _File, decl: _Decl, uses: dict) -> None:
        raw = decl.raw
        rows = [("inherits", [raw["sup"]] if raw["sup"] else []), ("mixes_in", raw["mix"]),
                ("implements", raw["imp"]), ("extends", raw["on"])]
        env: dict = dict.fromkeys(decl.tparams)
        for relation, refs in rows:
            for ref in refs:
                found = self.type(file, ref, env)
                if found and found[0] == "I":
                    known = uses.get((decl.id, found[1].id))
                    lines = known[2] | {ref[3]} if known else {ref[3]}
                    uses[decl.id, found[1].id] = [relation, True, lines]
                for arg in ref[2]:
                    self.mention(file, decl.id, arg, env, uses)
        # A call through the supertype runs the override: join the two members.
        value = ("I", decl, tuple(None for _ in decl.tparams))
        if raw["k"] == "extension":
            return
        for name, record in raw["m"].items():
            if record[1] < 0 or record[3]:
                continue
            for parent in self.supertypes(value):
                got = self.member(parent, name)
                if got and got[1] and got[1][1] >= 0:
                    base = got[0][1]
                    self.edge(file, base.file.nodes[got[1][1]]["id"], file.nodes[record[1]]["id"], "dispatches_to",
                              [int(file.nodes[record[1]]["source_location"][1:])], exact=False)
                    break

    def mention(self, file: _File, source: str, ref: list | None, env: dict, uses: dict) -> None:
        if ref is None:
            return
        prefix, name, args, line = ref
        if prefix or name not in env:
            decl = self.lookup(file.library, prefix, name)
            if decl is not None:
                note_use(uses, source, decl.id, "references", True, line)
        for arg in args:
            self.mention(file, source, arg, env, uses)


def note_use(uses: dict, source: str, target: str, relation: str, exact: bool, line: int) -> None:
    """Fold one use into the single edge kept per pair; a call outranks a mention."""
    row = uses.get((source, target))
    if row is None:
        uses[source, target] = [relation, exact, {line}]
        return
    row[2].add(line)
    row[1] = row[1] or exact
    if relation == "calls" and row[0] == "references":
        row[0] = "calls"


_READ, _CALL, _RECEIVER = 0, 1, 2


class _Body:
    """Evaluates one declaration's outline, noting each declaration it uses."""

    def __init__(self, resolver: _Resolver, file: _File, at: int, uses: dict | None = None,
                 quiet: bool = False) -> None:
        self.r = resolver
        self.file = file
        self.lib = file.library
        decl, owner, self.static, tparams, self.ops, self.result = file.facts["bodies"][at]
        self.cls = file.decls[decl] if decl >= 0 else None
        self.owner = file.nodes[owner]["id"]
        self.env: dict = dict.fromkeys(tparams)
        self.uses: dict = {} if uses is None else uses
        self.quiet = 1 if quiet else 0
        self.slots: dict[int, tuple | None] = {}
        self.promoted: dict[str, tuple | None] = {}
        self.tested: list[tuple[dict, Any, Any]] = []  # what each type test replaced
        self.cascade: list = []

    def run(self) -> None:
        for op in self.ops:
            self.ev(op)
        self.ev(self.result)

    def value(self) -> tuple | None:
        for op in self.ops:
            self.ev(op)
        return self.ev(self.result)

    # --- notes ----------------------------------------------------------------

    def note(self, target: str, mode: int, line: int, exact: bool = True) -> None:
        if self.quiet or target == self.owner or (self.cls is not None and target == self.cls.id):
            return
        note_use(self.uses, self.owner, target, "calls" if mode == _CALL else "references", exact, line)

    def mention(self, ref: list | None) -> None:
        if not self.quiet and ref is not None:
            prefix, name, args, line = ref
            if prefix or name not in self.env:
                decl = self.r.lookup(self.lib, prefix, name)
                if decl is not None:
                    self.note(decl.id, _READ, line)
            for arg in args:
                self.mention(arg)

    def this(self) -> tuple | None:
        if self.cls is None:
            return None
        if self.cls.kind == "extension" and self.cls.raw["on"]:
            return self.r.type(self.file, self.cls.raw["on"][0], self.env)
        return ("I", self.cls, tuple(self.env.get(p) for p in self.cls.tparams))

    # --- evaluation -----------------------------------------------------------

    def ev(self, e: list | None, mode: int = _READ) -> tuple | None:
        if e is None:
            return None
        return _EVALUATORS[e[0]](self, e, mode)

    def local(self, e, mode):
        return self.slots.get(e[1])

    def this_(self, e, mode):
        return self.this()

    def super_(self, e, mode):
        return ("S", self.cls) if self.cls is not None else None

    def receiver(self, e, mode):
        return self.cascade[-1] if self.cascade else None

    def name(self, e, mode):
        name, line = e[1], e[2]
        if name in self.promoted:
            return self.promoted[name]
        cls = self.cls
        if cls is not None:
            record = cls.raw["m"].get(name)
            if record is not None:
                own = ("I", cls, tuple(self.env.get(p) for p in cls.tparams))
                return self.use_member(own, record, mode, line, True)
        decl = self.r.lookup(self.lib, "", name)
        if decl is not None:
            return self.use_decl(decl, mode, line)
        if self.r.has_prefix(self.lib, name):
            return ("P", name)
        this = self.this()
        if this is not None and this[0] in "IX":
            return self.access(this, name, mode, line, True)
        return None

    def use_decl(self, decl: _Decl, mode: int, line: int):
        if decl.kind in _TYPE_KINDS and not decl.provider:
            # `Foo.bar` names `Foo` as well as its member.
            self.note(decl.id, mode, line)
            return ("C", decl, "")
        self.note(decl.id, mode, line)
        if decl.provider:
            return ("V", decl)
        if decl.kind == "alias":
            target = self.r.type(decl.file, decl.raw["t"], dict.fromkeys(decl.tparams))
            return ("C", target[1], "") if target and target[0] == "I" else None
        raw = decl.raw
        got = (self.r.type(decl.file, raw["t"], dict.fromkeys(decl.tparams)) if raw["t"]
               else self.r.infer(decl.file, raw.get("b")))
        return got if decl.kind == "var" or raw.get("g") else ("F", got, None, (decl.file, raw["p"]))

    def use_member(self, owner: tuple, record: list, mode: int, line: int, exact: bool):
        kind, index = record[0], record[1]
        if index >= 0:
            self.note(owner[1].file.nodes[index]["id"], mode, line, exact)
        got = self.r.record_type(owner, record)
        return ("F", got, (owner, record), (owner[1].file, record[6])) if kind == "m" else got

    def access(self, value: tuple | None, name: str, mode: int, line: int, exact: bool = False):
        """The value of ``value.name``, noting the declaration it names."""
        if value is None:
            return None
        kind = value[0]
        if kind == "P":
            decl = self.r.lookup(self.lib, value[1], name)
            return self.use_decl(decl, mode, line) if decl is not None else None
        if kind == "C":
            return self.static_access(value[1], name, mode, line)
        if kind == "V":
            decl = value[1]
            if name == "notifier" and decl.kind == "class":
                return ("I", decl, ())
            return value if name in ("future", "select", "selectAsync") else None
        if kind == "S":
            for parent in self.r.supertypes(("I", value[1], tuple(self.env.get(p) for p in value[1].tparams))):
                got = self.r.member(parent, name) if parent[0] == "I" else None
                if got and got[1]:
                    return self.use_member(got[0], got[1], mode, line, True)
            return None
        if kind not in "IX":
            return None
        got = self.r.member(value, name)
        if got and got[1]:
            return self.use_member(got[0], got[1], mode, line, exact)
        extended = self.r.extension_member(self.lib, value, name)
        if extended:
            return self.use_member(extended[0], extended[1], mode, line, False)
        if got:
            args = got[0][2]
            at = _ARGUMENT_MEMBERS[got[0][1]][name]
            return args[at] if at < len(args) else None
        return self.core_member(value, name)

    @staticmethod
    def core_member(value: tuple, name: str):
        if value[0] != "X":
            return None
        core, args = value[1], value[2]
        first = args[0] if args else None
        if core in _SEQUENCES:
            if name in _SAME_SEQUENCE:
                return value
            if name in _ELEMENT:
                return first
        elif core == "Map" and len(args) == 2:
            if name == "values":
                return ("X", "Iterable", (args[1],))
            if name == "keys":
                return ("X", "Iterable", (first,))
            if name == "entries":
                return ("X", "Iterable", (("X", "MapEntry", args),))
        elif core == "Future" and name in ("timeout", "whenComplete", "catchError"):
            return value
        return None

    def static_access(self, decl: _Decl, name: str, mode: int, line: int):
        raw = decl.raw
        ctor = raw["c"].get(name)
        if ctor is not None or name == "new":
            self.note(decl.file.nodes[ctor[0] if ctor else decl.index]["id"], mode, line)
            return ("C", decl, name)
        record = raw["m"].get(name)
        if record is not None and record[3]:
            if record[1] < 0:
                self.note(decl.id, mode, line)
            return self.use_member(("I", decl, ()), record, mode, line, True)
        self.note(decl.id, mode, line)
        if decl.kind == "enum":
            this = ("I", decl, ())
            if name == "values":
                return ("X", "List", (this,))
            return None
        # A constructor the corpus only generates (`fromJson`) or a private one.
        return ("C", decl, name) if mode == _CALL else None

    def member(self, e, mode):
        return self.access(self.ev(e[1], _RECEIVER), e[2], mode, e[3], e[1][0] == "th")

    def call(self, e, mode):
        callee, targs, args, line = e[1], e[2], e[3], e[4]
        base: Any = None
        got: Any

        if callee[0] == "m":
            base = self.ev(callee[1], _RECEIVER)
            got = self.access(base, callee[2], _CALL, callee[3], callee[1][0] == "th")
        else:
            got = self.ev(callee, _CALL)
        for targ in targs:
            self.mention(targ)
        types = tuple(self.r.type(self.file, t, self.env) for t in targs)
        returned, first = self.arguments(args, self.expected(got, types, args) or self.hints(callee, base, types))
        if got is None:
            if base is not None and base[0] == "X" and callee[0] == "m":
                if callee[2] in ("map", "expand", "mapIndexed", "then", "asyncMap") and returned:
                    if callee[2] == "expand" and returned[0] == "X" and returned[2]:
                        return returned
                    wrapper = base[1] if base[1] in ("Future", "Stream") else "Iterable"
                    return ("X", wrapper, (returned,))
                if base[1].endswith("Ref") and callee[2] in ("read", "watch"):
                    return first
            # `locator<Foo>()`, `context.read<Foo>()`: the one type asked for.
            return types[0] if len(types) == 1 else None
        if got[0] == "C":
            return ("I", got[1], types)
        if got[0] == "F":
            if types and got[2] is not None:
                return self.r.record_type(got[2][0], got[2][1], types)
            return got[1]
        if got[0] == "X" and got[1] == "Function":
            return got[2][0] if got[2] else None
        if got[0] == "I":
            found = self.r.member(got, "call")
            if found and found[1]:
                return self.r.record_type(found[0], found[1])
        return got if callee[0] == "m" else None

    def expected(self, callee: tuple | None, types: tuple, args: list) -> dict:
        """Parameter types of the closures ``callee`` declares it takes, keyed by
        the argument's label or position. An argument that fills a field with a
        node of its own is noted as a use of it."""
        if callee is None or callee[0] not in "CF":
            return {}
        fields: dict = {}
        env: dict = {}
        if callee[0] == "C":
            decl = callee[1]
            ctor = decl.raw["c"].get("" if callee[2] == "new" else callee[2])
            if ctor is None:
                return {}
            file, params = decl.file, ctor[1]
            fields = decl.raw["m"]
            env = {p: types[i] if i < len(types) else None for i, p in enumerate(decl.tparams)}
        elif callee[3] is None:
            return {}
        else:
            file, params = callee[3]
            if callee[2] is not None:
                env = self.r.env_of(callee[2][0])
        out: dict = {}
        given = {label: line for label, _, line in args if label}
        for at, (label, ref, field) in enumerate(params):
            if ref is None and field in fields:
                ref, index = fields[field][2], fields[field][1]
                if index >= 0 and label in given:
                    self.note(file.nodes[index]["id"], _READ, given[label])
            if ref is None:
                continue
            got = self.r.type(file, ref, env)
            if got and got[0] == "X" and got[1] == "Function":
                out[at if label is None else label] = got[2][1:]
        return out

    def arguments(self, args: list, hints: dict) -> tuple:
        """Evaluate call arguments; returns what the last closure among them yields
        and the value of the first argument."""
        returned = first = None
        for at, (label, arg, _line) in enumerate(args):
            if arg is not None and arg[0] == "fn":
                got = self.closure(arg, _READ, hints.get(at if label is None else label) or hints.get(label) or ())
                returned = got[1] or returned
            else:
                got = self.ev(arg)
                first = got if at == 0 else first
        return returned, first

    def hints(self, callee: list, base: tuple | None, types: tuple) -> dict:
        if callee[0] == "id" and types:
            table = _CLOSURE_PARAMS.get(callee[1])
            if table:
                return {
                    label: [("X", p, types) if isinstance(p, str)
                            else types[p] if p is not None and p < len(types) else None for p in params]
                    for label, params in table.items()
                }
        if base is not None and base[0] == "X" and base[2]:
            core, args = base[1], base[2]
            if core in _SEQUENCES:
                if callee[2] in ("fold", "foldIndexed"):
                    return {None: [None, args[0]]}
                if callee[2].endswith("Indexed"):
                    return {None: [None, args[0]]}
                return {None: [args[0], args[0]]}
            if core == "Map":
                return {None: list(args)}
            if core == "Future":
                return {None: [args[0]]}
        return {}

    def closure(self, e, mode, hints=()):
        for i, (_, slot, declared, _named) in enumerate(e[1]):
            self.slots[slot] = (self.r.type(self.file, declared, self.env) if declared
                                else hints[i] if i < len(hints) else None)
        mark = len(self.tested)
        for op in e[2]:
            self.ev(op)
        got = self.ev(e[3])
        self.forget(mark)
        return ("F", self.r.type(self.file, e[4], self.env) if e[4] else got, None, None)

    def create(self, e, mode):
        _, ref, ctor, args, line = e
        prefix, name, targs, at = ref
        found = self.r.lookup(self.lib, prefix, name)
        if found is None and prefix and not ctor:
            # `const Foo.named()` reads as the type `named` of prefix `Foo`.
            owner = self.r.lookup(self.lib, "", prefix)
            if owner is not None and owner.kind in _TYPE_KINDS:
                found, ctor = owner, name
        got = None
        if found is not None and found.kind == "alias":
            target = self.r.type(found.file, found.raw["t"], dict.fromkeys(found.tparams))
            self.note(found.id, _CALL, at)
            got = target
        elif found is not None and found.kind in _TYPE_KINDS:
            made = found.raw["c"].get(ctor or "")
            self.note(found.id, _CALL, at)
            if made:
                self.note(found.file.nodes[made[0]]["id"], _CALL, at)
            got = ("I", found, tuple(self.r.type(self.file, t, self.env) for t in targs))
        for targ in targs:
            self.mention(targ)
        types = tuple(self.r.type(self.file, t, self.env) for t in targs)
        made_by = ("C", found, ctor or "") if got and found is not None and found.kind != "alias" else None
        self.arguments(args, self.expected(made_by, types, args) or self.hints(["id", name], None, types))
        return got or ("X", name, types)

    def await_(self, e, mode):
        got = self.ev(e[1])
        if got and got[0] == "X" and got[1] in ("Future", "FutureOr"):
            return got[2][0] if got[2] else None
        return got

    def element(self, value: tuple | None) -> tuple | None:
        if value and value[0] == "X" and value[1] in _SEQUENCES and value[2]:
            return value[2][0]
        return None

    def index(self, e, mode):
        base = self.ev(e[1])
        for item in e[2]:
            self.ev(item)
        if base and base[0] == "X" and base[1] == "Map" and len(base[2]) == 2:
            return base[2][1]
        if base and base[0] == "I":
            found = self.r.member(base, "operator[]")
            if found and found[1]:
                return self.r.record_type(found[0], found[1])
        return self.element(base)

    def cascade_(self, e, mode):
        base = self.ev(e[1], mode)
        self.cascade.append(base)
        for section in e[2]:
            self.ev(section)
        self.cascade.pop()
        return base

    def choose(self, e, mode):
        mark = len(self.tested)
        for item in e[1]:
            self.ev(item)
        first = self.ev(e[2])
        self.forget(mark)
        self.assume_failed(e[1])
        second = self.ev(e[3])
        self.forget(mark)
        return first or second

    def branch(self, e, mode):
        mark = len(self.tested)
        for op in (*e[1], *e[2]):
            self.ev(op)
        self.forget(mark)
        self.assume_failed(e[1])
        for op in e[3]:
            self.ev(op)
        if not e[4]:
            self.forget(mark)
        return None

    def either(self, e, mode):
        mark = len(self.tested)
        for item in e[1]:
            held = len(self.tested)
            self.ev(item)
            self.forget(held)
            self.assume_failed([item])  # the next operand runs only then
        self.forget(mark)
        return _BOOL

    def scoped(self, e, mode):
        mark = len(self.tested)
        got = self.ev(e[1], mode)
        self.forget(mark)
        return got

    def narrow(self, subject: list | None, got: tuple | None) -> None:
        if not (got and got[0] == "I" and subject):
            return
        if subject[0] == "lo":
            store: dict = self.slots
        elif subject[0] == "id":
            store = self.promoted
        else:
            return
        self.tested.append((store, subject[1], store.get(subject[1], self)))
        store[subject[1]] = got

    def forget(self, mark: int) -> None:
        """Undo the type tests made since ``mark``."""
        while len(self.tested) > mark:
            store, key, before = self.tested.pop()
            if before is self:
                store.pop(key, None)
            else:
                store[key] = before

    def assume_failed(self, condition: list) -> None:
        """Narrow by a condition known to be false: `x is! B`, `!(x is B)`, or
        an `||` holding one."""
        for op in condition if len(condition) == 1 else ():
            if op[0] == "is" and op[3]:
                self.narrow(op[1], self.r.type(self.file, op[2], self.env))
            elif op[0] == "not" and op[1][0] == "is" and not op[1][3]:
                self.narrow(op[1][1], self.r.type(self.file, op[1][2], self.env))
            elif op[0] == "or":
                for item in op[1]:
                    self.assume_failed([item])

    def refute(self, e, mode):
        self.scoped(e, mode)
        return _BOOL

    def cast(self, e, mode):
        self.ev(e[1])
        self.mention(e[2])
        return self.r.type(self.file, e[2], self.env)

    def test(self, e, mode):
        self.ev(e[1])
        self.mention(e[2])
        if not e[3]:
            self.narrow(e[1], self.r.type(self.file, e[2], self.env))
        return _BOOL

    def type_mention(self, e, mode):
        self.mention(e[1])
        return None

    def literal(self, e, mode):
        types = tuple(self.r.type(self.file, t, self.env) for t in e[2])
        for targ in e[2]:
            self.mention(targ)
        found = None
        for item in e[3]:
            got = self.ev(item)
            found = found or got
        if not types and found and e[1] in ("List", "Set"):
            types = (found,)
        return ("X", e[1], types)

    def several(self, e, mode):
        for item in e[1]:
            self.ev(item)
        return None

    def silent(self, e, mode):
        self.quiet += 1
        try:
            return self.ev(e[1])
        finally:
            self.quiet -= 1

    def declare(self, e, mode):
        got = self.ev(e[3])
        self.slots[e[1]] = self.r.type(self.file, e[2], self.env) if e[2] else got
        return None

    def iterate(self, e, mode):
        got = self.element(self.ev(e[3]))
        self.slots[e[1]] = self.r.type(self.file, e[2], self.env) if e[2] else got
        return None

    def match(self, e, mode):
        self.bind(e[1], self.ev(e[2]))
        return None

    def match_each(self, e, mode):
        self.bind(e[1], self.element(self.ev(e[2])))
        return None

    def bind(self, pattern: list, value: tuple | None) -> None:
        kind = pattern[0]
        if kind == "v":
            self.mention(pattern[2])
            self.slots[pattern[1]] = self.r.type(self.file, pattern[2], self.env) if pattern[2] else value
        elif kind == "k":
            self.ev(pattern[1])
        elif kind == "l":
            for inner in pattern[1]:
                self.bind(inner, self.element(value))
        else:
            self.mention(pattern[1])
            if pattern[1]:
                value = self.r.type(self.file, pattern[1], self.env) or value
            for i, (label, inner) in enumerate(pattern[2]):
                got = None
                if value and value[0] == "X" and value[1] == "()":
                    got = value[2][i] if i < len(value[2]) else None
                elif label:
                    self.quiet += 1
                    got = self.access(value, label, _READ, 0)
                    self.quiet -= 1
                self.bind(inner, got)


_EVALUATORS = {
    "id": _Body.name, "lo": _Body.local, "th": _Body.this_, "su": _Body.super_, "rv": _Body.receiver,
    "m": _Body.member, "c": _Body.call, "n": _Body.create, "aw": _Body.await_, "ix": _Body.index,
    "cs": _Body.cascade_, "if": _Body.choose, "as": _Body.cast, "is": _Body.test,
    "t": _Body.type_mention, "fn": _Body.closure, "x": _Body.literal, "s": _Body.several,
    "br": _Body.branch, "or": _Body.either, "not": _Body.refute, "sc": _Body.scoped,
    "nv": _Body.silent, "d": _Body.declare, "it": _Body.iterate, "pa": _Body.match, "pi": _Body.match_each,
}
