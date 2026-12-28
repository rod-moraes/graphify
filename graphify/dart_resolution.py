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

A member access whose receiver has no known type is not dropped. When the corpus
declares a member of that name, the node holding the access keeps it in
``unresolved_uses`` (``{name: lines}``), or in ``unresolved_extension_uses`` when
the receiver is known to be an external type, so only an extension can match. The
members such a use may mean carry ``called_as``. ``affected`` and ``explain`` read
the three; see :func:`graphify.affected.possible_uses`.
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
_GENERIC = _SEQUENCES | _ARGUMENT_MEMBERS.keys() | {"Future", "FutureOr", "Completer"}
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
    "blocTest": {"act": (0,), "verify": (0,)},
}
# What an untyped closure parameter of this name is, by Flutter's convention.
_NAMED_PARAMS = {
    "context": "BuildContext", "tester": "WidgetTester", "constraints": "BoxConstraints", "ref": "WidgetRef",
}
_BOOL = ("X", "bool", ())
# A value of some external type nobody named. Code declared elsewhere cannot give
# back a type declared here unless it is handed one: see ``_Resolver.closed``.
_OPAQUE = ("X", "", ())
_STATIC_RE = re.compile(r"[_$]*[A-Z]")
_OBJECT_MEMBERS = {"toString": "String", "hashCode": "int", "runtimeType": "Type", "noSuchMethod": "dynamic"}
_ENUM_MEMBERS = {"name": "String", "index": "int"}
# Calls on external receivers whose type argument is that of the elements.
_MANY = frozenset({"whereType", "cast", "widgetList", "elementList", "stateList", "renderObjectList"})
_MAPPED = frozenset({"map", "expand", "mapIndexed", "then", "asyncMap"})
# Core types whose supertypes are all known: ``matches`` answers for them, but for
# the interfaces of the second set. The third holds those nothing can extend.
_CORE_TYPES = frozenset({
    "String", "int", "double", "num", "bool", "DateTime", "Duration", "Function", "Uri",
    "List", "Set", "Map", "Iterable", "Future", "Stream",
})
_CORE_INTERFACES = frozenset({"Comparable", "Pattern"})
_FINAL_TYPES = frozenset({"String", "int", "double", "num", "bool"})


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
        self.visible: list[_Decl] | None = None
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
        self.fields: dict[tuple[int, str], str | None] = {}
        self.on_types: dict[int, list | None] = {}
        self.dispatched: dict[tuple[str, str], dict] = {}  # (override, base): its edge
        # Instance members with a node, by name, and how many types declare each name.
        self.members: dict[str, list[tuple[_Decl, dict]]] = {}
        self.declared: dict[str, int] = {}
        self.type_names = {d.name for f in files for d in f.decls if d.kind in _TYPE_KINDS and d.name}
        self.top_names = {d.name for f in files for d in f.decls} | {
            alias for f in files for d in f.decls for alias in d.raw.get("alias") or ()}
        for file in files:
            for decl in file.decls:
                for name, (index, _) in (decl.raw.get("c") or {}).items():
                    field = decl.raw["m"].get(name)
                    if field is not None and field[1] < 0:
                        file.nodes[index]["shares_name_with_field"] = True
                for name, record in (decl.raw.get("m") or {}).items():
                    if record[3]:
                        continue
                    self.declared[name] = self.declared.get(name, 0) + 1
                    if record[1] >= 0:
                        self.members.setdefault(name, []).append((decl, file.nodes[record[1]]))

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

    def extensions(self, lib: _File) -> list[_Decl]:
        """Every extension ``lib`` declares or imports."""
        if lib.visible is None:
            lib.visible = list(lib.extensions)
            for _, targets, combinators in lib.imports:
                for target in targets:
                    lib.visible.extend(
                        d for n, d in target.public.items() if d.kind == "extension" and _allowed(n, combinators))
        return lib.visible

    def on_type(self, ext: _Decl) -> list | None:
        """The type ``ext`` extends, with every ``typedef`` that names it replaced."""
        key = id(ext.raw)
        if key not in self.on_types:
            ref, file = (ext.raw["on"] or [None])[0], ext.file
            for _ in range(12):
                if ref is None or ref[1] in ext.tparams:
                    break
                decl = self.lookup(file.library, ref[0], ref[1])
                if decl is None or decl.kind != "alias" or decl.raw["t"] is None:
                    break
                given = dict(zip(decl.tparams, ref[2]))
                ref, file = with_arguments(decl.raw["t"], given), decl.file
            self.on_types[key] = ref
        return self.on_types[key]

    def may_extend(self, ext: _Decl, value: tuple | None) -> bool:
        """False when ``ext`` is on a type ``value`` cannot have."""
        on = self.on_type(ext)
        if value is None or on is None or on[1] in ext.tparams or on[1] in ("Object", "dynamic"):
            return True
        target = self.type(ext.file, on, dict.fromkeys(ext.tparams))
        if target is None:
            return True
        if value[0] == "X":
            # An external type derives from nothing declared here.
            return target[1] == value[1] or (target[0] == "X" and target[1] not in _FINAL_TYPES
                    and (value[1] not in _CORE_TYPES and not value[1].startswith("(")
                         or target[1] in _CORE_INTERFACES))
        return target[0] == "X" and target[1] not in _FINAL_TYPES

    def extension_member(self, lib: _File, value: tuple, name: str) -> tuple | None:
        names = {value[1] if value[0] == "X" else value[1].name}
        for ext in self.extensions(lib):
            record = ext.raw["m"].get(name)
            on = self.on_type(ext)
            if record is None or record[3] or on is None:
                continue
            if on[1] in ext.tparams or not self.matches(value, on[1], names):
                continue
            env = {}
            for i, arg in enumerate(on[2]):
                if arg and arg[1] in ext.tparams and i < len(value[2]):
                    env[arg[1]] = value[2][i]
            return ("I", ext, tuple(env.get(p) for p in ext.tparams)), record
        return None

    def external(self, value: tuple) -> bool:
        """Whether ``value`` is an external type or derives from one, so that a
        member not found here can be declared there."""
        queue, seen, found = [value], set(), False
        while queue:
            current = queue.pop()
            if current[0] == "X":
                if current[1].startswith(("_$", "$")):
                    return False  # generated code: what it declares may come from here
                found = True
            elif id(current[1].raw) not in seen:
                seen.add(id(current[1].raw))
                queue.extend(self.supertypes(current))
        return found

    def closed(self, value: tuple | None) -> bool:
        """Whether ``value`` holds no type declared here, nor one unknown, that a
        member of its external type could give back."""
        if value is None:
            return False
        if value[0] == "X":
            if value[1] in ("dynamic", "Object", "Function") or value[1] in _GENERIC and not value[2]:
                return False
            if value[1].startswith(("_$", "$")):  # generated next to code of the corpus
                return False
            return all(self.closed(a) for a in value[2])
        return value[0] in "CE"

    def gives_external(self, value: tuple) -> bool:
        """Whether a member of ``value`` that nothing here declares has an external type."""
        if value[0] == "X":
            return self.closed(value)
        queue, seen = [value], set()
        while queue:
            current = queue.pop()
            if current[0] == "X":
                if not self.closed(current):
                    return False
            elif id(current[1].raw) not in seen:
                seen.add(id(current[1].raw))
                queue.extend(self.supertypes(current))
        return True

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
                body = _Body(self, file, at, uses=uses)
                body.run()
                self.keep_unresolved(file, body)
            for decl in file.decls:
                if decl.kind in _TYPE_KINDS:
                    self.hierarchy(file, decl, uses)
            for (source, target), (relation, exact, lines) in uses.items():
                dispatch = self.dispatched.get((source, target))
                if dispatch is not None:  # an undirected graph keeps one edge per pair
                    dispatch["override_uses_base"] = {"relation": relation, "lines": sorted(lines)}
                else:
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

    def keep_unresolved(self, file: _File, body: "_Body") -> None:
        """Store on the body's node the uses whose receiver has no known type."""
        node = file.nodes[body.at]
        for (name, extension), lines in body.unresolved.items():
            kept = node.setdefault("unresolved_extension_uses" if extension else "unresolved_uses", {})
            kept[name] = sorted({*kept.get(name, ()), *lines})
            for decl, member in self.members[name]:
                if decl.kind == "extension":
                    member["called_as"] = {"name": name, "extension": True}
                elif not extension:
                    member["called_as"] = {"name": name}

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
            if record[3]:
                continue
            if record[1] >= 0 and self.overrides_outside(value, name):
                file.nodes[record[1]]["overrides_outside"] = True
            if record[1] < 0:
                base = self.overridden(value, name)
                if base:
                    line = record[2][3] if record[2] else raw["l"]
                    note_use(uses, decl.id, base, "references", False, line)
                continue
            for parent in self.supertypes(value):
                got = self.member(parent, name)
                if got and got[1] and got[1][1] >= 0:
                    base = got[0][1]
                    source, target = base.file.nodes[got[1][1]]["id"], file.nodes[record[1]]["id"]
                    self.edge(file, source, target, "dispatches_to",
                              [int(file.nodes[record[1]]["source_location"][1:])], exact=False)
                    if source != target:
                        self.dispatched[target, source] = self.edges[-1]
                    break

    def overrides_outside(self, value: tuple, name: str) -> bool:
        """Whether the member marked `@override` overrides one no file here declares."""
        seen: set[int] = set()
        while id(value[1].raw) not in seen and name in value[1].raw["ov"]:
            seen.add(id(value[1].raw))
            got = next((g for p in self.supertypes(value) if (g := self.member(p, name)) and g[1]), None)
            if got is None:
                return True
            value = got[0]
        return False

    def overridden(self, value: tuple, name: str) -> str | None:
        """The declaration that the plain field ``name`` of ``value``'s type
        implements. The field has no node: using it is using that one."""
        key = (id(value[1].raw), name)
        if name not in self.members or key in self.fields:
            return self.fields.get(key)
        found = None
        for parent in self.supertypes(value):
            got = self.member(parent, name)
            if got and got[1] and got[1][1] >= 0:
                found = got[0][1].file.nodes[got[1][1]]["id"]
                break
        self.fields[key] = found
        return found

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


def with_arguments(ref: list | None, given: dict) -> list | None:
    """Type ``ref`` with the type parameters in ``given`` replaced."""
    if ref is None:
        return None
    if not ref[0] and ref[1] in given:
        return given[ref[1]]
    return [ref[0], ref[1], [with_arguments(a, given) for a in ref[2]], ref[3]]


def names_any(ref: list | None, names: list) -> bool:
    """Whether type ``ref`` mentions one of ``names``."""
    return ref is not None and (not ref[0] and ref[1] in names or any(names_any(a, names) for a in ref[2]))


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
_INFERRED_DEPTH = 3


class _Body:
    """Evaluates one declaration's outline, noting each declaration it uses."""

    def __init__(self, resolver: _Resolver, file: _File, at: int, uses: dict | None = None,
                 quiet: bool = False) -> None:
        self.r = resolver
        self.file = file
        self.lib = file.library
        decl, owner, self.static, tparams, self.ops, self.result = file.facts["bodies"][at]
        self.cls = file.decls[decl] if decl >= 0 else None
        self.at = owner
        self.owner = file.nodes[owner]["id"]
        self.unresolved: dict[tuple[str, bool], set[int]] = {}
        self.env: dict = dict.fromkeys(tparams)
        self.uses: dict = {} if uses is None else uses
        self.quiet = 1 if quiet else 0
        self.inferring = 0
        self.slots: dict[int, tuple | None] = {}
        self.promoted: dict[str, tuple | None] = {}
        self.tested: list[tuple[dict, Any, Any]] = []  # what each type test replaced
        self.cascade: list = []
        self.loose: set[int] = set()  # variables declared with neither type nor value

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

    def unknown(self, value: tuple | None, name: str, line: int) -> None:
        """Keep the use of a member no known type declares for whoever asks about
        a member of that name."""
        if self.quiet or name not in self.r.members:
            return
        extension = value is not None
        if extension and not any(d.kind == "extension" and self.r.may_extend(d, value) for d, _ in self.r.members[name]):
            return
        self.unresolved.setdefault((name, extension), set()).add(line)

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
                return self.use_member(own, record, mode, line, True, name)
        decl = self.r.lookup(self.lib, "", name)
        if decl is not None:
            return self.use_decl(decl, mode, line)
        if self.r.has_prefix(self.lib, name):
            return ("P", name)
        this = self.this()
        if this is not None and this[0] in "IX":
            got = self.access(this, name, mode, line, True)
            if got is not None and got is not _OPAQUE:
                return got
        if name in _NAMED_PARAMS:
            return ("X", _NAMED_PARAMS[name], ())
        if name in self.r.top_names:
            return None
        if _STATIC_RE.match(name):
            return ("E", name)
        return _OPAQUE if this is None or this[0] == "I" and self.r.gives_external(this) else None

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
        return got if decl.kind == "var" or raw.get("g") else ("F", got, None, (decl.file, raw["p"]), decl)

    def use_field(self, owner: tuple, name: str, line: int) -> None:
        base = self.r.overridden(owner, name)
        if base:
            self.note(base, _READ, line, False)

    def use_member(self, owner: tuple, record: list, mode: int, line: int, exact: bool, name: str = ""):
        kind, index = record[0], record[1]
        if index >= 0:
            self.note(owner[1].file.nodes[index]["id"], mode, line, exact)
        elif name and not record[3] and not self.quiet:
            self.use_field(owner, name, line)
        got = self.r.record_type(owner, record)
        return ("F", got, (owner, record), (owner[1].file, record[6]), None) if kind == "m" else got

    def access(self, value: tuple | None, name: str, mode: int, line: int, exact: bool = False):
        """The value of ``value.name``, noting the declaration it names."""
        if value is None or value[0] == "X" and (value[1] in ("dynamic", "Object") or value[1] in self.r.type_names):
            self.unknown(None, name, line)
            return None
        kind = value[0]
        if kind == "P":
            decl = self.r.lookup(self.lib, value[1], name)
            return self.use_decl(decl, mode, line) if decl is not None else None
        if kind == "E":
            return _OPAQUE  # a static member of an external type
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
        if kind == "F":
            if name == "call":
                return value
            extended = self.r.extension_member(self.lib, ("X", "Function", (value[1],)), name)
            if extended:
                return self.use_member(extended[0], extended[1], mode, line, False)
            if name not in _OBJECT_MEMBERS:
                self.unknown(None, name, line)
            return None
        if kind not in "IX":
            return None
        got = self.r.member(value, name)
        if got and got[1]:
            return self.use_member(got[0], got[1], mode, line, exact, name)
        extended = self.r.extension_member(self.lib, value, name)
        if extended:
            return self.use_member(extended[0], extended[1], mode, line, False)
        if got:
            args = got[0][2]
            at = _ARGUMENT_MEMBERS[got[0][1]][name]
            return args[at] if at < len(args) else None
        known = self.core_member(value, name)
        if known is not None:
            return known
        core = _OBJECT_MEMBERS.get(name) or kind == "I" and value[1].kind == "enum" and _ENUM_MEMBERS.get(name)
        if core:
            return ("X", core, ())
        external = self.r.external(value)
        self.unknown(value if external else None, name, line)
        if not external or not self.r.gives_external(value):
            return None
        # What an extension declared here gives is not external.
        return None if any(d.kind == "extension" for d, _ in self.r.members.get(name, ())) else _OPAQUE

    @staticmethod
    def core_member(value: tuple, name: str):
        if value[0] != "X":
            return None
        core, args = value[1], value[2]
        first = args[0] if args else None
        if core.startswith("("):  # a record: its fields' names, `$1` on for the others
            names = core[1:-1].split(",")
            return args[names.index(name)] if name in names else None
        if core in _SEQUENCES:
            if name == "indexed":
                return ("X", "Iterable", (("X", "($1,$2)", (("X", "int", ()), first)),))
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
        elif core == "Completer" and name == "future":
            return ("X", "Future", args)
        elif core == "TypeMatcher" and name == "having":
            return value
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
        types = tuple(self.r.type(self.file, t, self.env) for t in targs) or self.inferred_types(got, args)
        returned, first, closed = self.arguments(
            args, self.expected(got, types, args) or self.hints(callee, base, types))
        if got is None or got is _OPAQUE:
            if got is None and callee[0] == "lo":
                self.unknown(None, "call", line)
            return self.external_call(callee, base, got, types, returned, first, closed)
        if got[0] == "E":
            return self.external_made(got[1], types, first, closed)
        if got[0] == "C":
            return ("I", got[1], types)
        if got[0] == "F":
            if types and got[2] is not None:
                return self.r.record_type(got[2][0], got[2][1], types)
            if types and got[4] is not None and got[4].raw["t"]:
                return self.r.type(got[4].file, got[4].raw["t"], dict(zip(got[4].tparams, types)))
            return got[1]
        if got[0] == "X" and got[1] == "Function":
            return got[2][0] if got[2] else None
        if got[0] == "I":
            found = self.r.member(got, "call")
            if found and found[1]:
                called = self.use_member(found[0], found[1], _CALL, line, False)
                return called[1] if called and called[0] == "F" else called
        return got if callee[0] == "m" else None

    @staticmethod
    def external_call(callee: list, base: tuple | None, got: tuple | None, types: tuple,
                      returned: tuple | None, first: tuple | None, closed: bool) -> tuple | None:
        """What calling something not declared here gives."""
        name = callee[2] if callee[0] == "m" else callee[1] if callee[0] == "id" else ""
        if base is not None and base[0] == "X":
            if name in _MAPPED and (types or returned):
                inner = types[0] if types else returned
                if name == "expand" and not types and returned and returned[0] == "X" and returned[2]:
                    return returned
                return ("X", base[1] if base[1] in ("Future", "Stream") else "Iterable", (inner,))
            if base[1].endswith("Ref") and name in ("read", "watch"):
                return first
        if name in _MANY and types:
            return ("X", "Iterable", types)
        if name == "isA":
            return ("X", "TypeMatcher", types)
        # `locator<Foo>()`, `context.read<Foo>()`: the one type asked for.
        if len(types) == 1:
            return types[0]
        return _OPAQUE if got is _OPAQUE and closed and not types else None

    def inferred_types(self, callee: tuple | None, args: list) -> tuple:
        """The type arguments a generic declared here takes from ``args`` when
        none is written: `first(carts)` for `T first<T>(List<T> all)`."""
        if callee is None or callee[0] not in "CF":
            return ()
        params: list | tuple
        if callee[0] == "C":
            names = callee[1].tparams
            ctor = callee[1].raw["c"].get("" if callee[2] == "new" else callee[2])
            params, fields = (ctor[1] if ctor else ()), callee[1].raw["m"]
        elif callee[3] is None:
            return ()
        else:
            names = callee[4].tparams if callee[4] else callee[2][1][5]
            params, fields = callee[3][1], {}
        # Each level evaluates its arguments once more: stop before that adds up.
        if not names or self.inferring >= _INFERRED_DEPTH:
            return ()
        found: dict = {}
        given = {at if label is None else label: arg for at, (label, arg, _) in enumerate(args)}
        self.quiet += 1
        self.inferring += 1
        for at, (label, ref, field) in enumerate(params):
            arg = given.get(at if label is None else label)
            if ref is None and field in fields:
                ref = fields[field][2]
            if arg is not None and names_any(ref, names):
                self.unify(ref, self.ev(arg), names, found)
        self.inferring -= 1
        self.quiet -= 1
        return tuple(found.get(n) for n in names) if found else ()

    def unify(self, ref: list | None, value: tuple | None, names: list, found: dict) -> None:
        """Bind the type parameters ``names`` that ``ref`` mentions to their part of ``value``."""
        if ref is None or value is None:
            return
        prefix, name, args, _ = ref
        if not prefix and name in names:
            if value[0] in "IX" and value is not _OPAQUE:
                found.setdefault(name, value)
        elif value[0] == "F":
            if name == "Function" and args:
                self.unify(args[0], value[1], names, found)
        elif name == "FutureOr" and not (value[0] == "X" and value[1] in ("Future", "FutureOr")):
            self.unify(args[0] if args else None, value, names, found)
        else:
            queue, seen = [value], set()
            while queue:
                current = queue.pop(0)
                if current[0] not in "IX":
                    return
                own = current[1] if current[0] == "X" else current[1].name
                if own == name or current[0] == "X" and own in _SEQUENCES and name in _SEQUENCES:
                    for inner, part in zip(args, current[2]):
                        self.unify(inner, part, names, found)
                    return
                if current[0] == "I" and id(current[1].raw) not in seen:
                    seen.add(id(current[1].raw))
                    queue.extend(self.r.supertypes(current))

    @staticmethod
    def external_made(name: str, types: tuple, first: tuple | None, closed: bool) -> tuple:
        """What a constructor of an external type gives. With no type written, a
        generic one takes it from its argument (`ValueNotifier(cart)`)."""
        if not types and not closed:
            types = (first if first and first[0] in "IX" else None,)
        return ("X", name, types)

    def expected(self, callee: tuple | None, types: tuple, args: list) -> dict:
        """Parameter types of the closures ``callee`` declares it takes, keyed by
        the argument's label or position. An argument that fills a field with a
        node of its own is noted as a use of it."""
        if callee is not None and callee[0] == "X" and callee[1] == "Function":
            return {at: t[2][1:] for at, t in enumerate(callee[2][1:]) if t and t[0] == "X" and t[1] == "Function"}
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
            names = callee[4].tparams if callee[4] else callee[2][1][5] if callee[2] else []
            env.update((p, types[i] if i < len(types) else None) for i, p in enumerate(names))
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
        """Evaluate call arguments; returns what the last closure among them yields,
        the value of the first argument, and whether none carries a type declared here."""
        returned = first = None
        closed = True
        for at, (label, arg, _line) in enumerate(args):
            if arg is not None and arg[0] == "fn":
                got = self.closure(arg, _READ, hints.get(at if label is None else label) or hints.get(label) or ())
                returned = got[1] or returned
                closed = closed and self.r.closed(got[1])
            else:
                got = self.ev(arg)
                first = got if at == 0 else first
                closed = closed and (arg is None or self.r.closed(got))
        return returned, first, closed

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
            if core in ("Future", "TypeMatcher"):
                return {None: [args[0]]}
        return {}

    def closure(self, e, mode, hints=()):
        for i, (name, slot, declared, _named) in enumerate(e[1]):
            got = self.r.type(self.file, declared, self.env) if declared else hints[i] if i < len(hints) else None
            if got is None and not declared and name in _NAMED_PARAMS:
                got = ("X", _NAMED_PARAMS[name], ())
            self.slots[slot] = got
        mark = len(self.tested)
        for op in e[2]:
            self.ev(op)
        got = self.ev(e[3])
        self.forget(mark)
        return ("F", self.r.type(self.file, e[4], self.env) if e[4] else got, None, None, None)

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
            got = ("I", found, ())
        for targ in targs:
            self.mention(targ)
        made_by = ("C", found, ctor or "") if got and found is not None and found.kind != "alias" else None
        types = tuple(self.r.type(self.file, t, self.env) for t in targs) or self.inferred_types(made_by, args)
        if made_by:
            got = ("I", found, types)
        _, first, closed = self.arguments(args, self.expected(made_by, types, args) or self.hints(["id", name], None, types))
        return got or self.external_made(name, types, first, closed)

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
        if e[4]:
            return None
        self.forget(mark)
        if e[5]:  # only a true condition gets past the `else`
            self.assume_held(e[1])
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
            elif op[0] == "not":
                self.assume_held([op[1]])
            elif op[0] == "or":
                for item in op[1]:
                    self.assume_failed([item])

    def assume_held(self, condition: list) -> None:
        """Narrow by a condition known to be true."""
        for op in condition:
            if op[0] == "is" and not op[3]:
                self.narrow(op[1], self.r.type(self.file, op[2], self.env))
            elif op[0] == "s":
                self.assume_held(op[1])
            elif op[0] == "not":
                self.assume_failed([op[1]])

    def refute(self, e, mode):
        self.scoped(e, mode)
        self.assume_failed([e[1]])
        return _BOOL

    def cast(self, e, mode):
        self.ev(e[1])
        self.mention(e[2])
        got = self.r.type(self.file, e[2], self.env)
        self.narrow(e[1], got)
        return got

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
            if e[1] == "Map" and item[0] == "s" and len(item[1]) == 2:
                pair = tuple(self.ev(part) for part in item[1])
                types = types or (pair if any(pair) else ())
                continue
            got = self.ev(item)
            found = found or got
        if not types and found and e[1] in ("List", "Set"):
            types = (found,)
        return ("X", e[1], types)

    def record(self, e, mode):
        return ("X", e[1], tuple(self.ev(item) for item in e[2]))

    def assign(self, e, mode):
        """`x = value`: what a test said of ``x`` no longer holds, and a variable
        declared with neither type nor value takes this one."""
        self.ev(e[1])
        got = self.ev(e[2])
        store: dict = self.slots if e[1][0] == "lo" else self.promoted
        key = e[1][1]
        if e[1][0] == "lo" and key in self.loose:
            self.slots[key] = got
            return got
        before = next((b for s, k, b in self.tested if s is store and k == key), None)
        if before is not None:
            self.tested.append((store, key, store.get(key, self)))
            if before is self:
                store.pop(key, None)
            else:
                store[key] = before
        return got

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
        if e[2] is None and e[3] is None:
            self.loose.add(e[1])
        return None

    def iterate(self, e, mode):
        got = self.element(self.ev(e[3]))
        self.slots[e[1]] = self.r.type(self.file, e[2], self.env) if e[2] else got
        return None

    def match(self, e, mode):
        pattern, source = e[1], e[2]
        self.bind(pattern, self.ev(source))
        # `case Foo():` proves the matched variable a `Foo`.
        declared = pattern[1] if pattern[0] == "o" else pattern[2] if pattern[0] == "v" else None
        if declared and source and source[0] == "nv":
            self.narrow(source[1], self.r.type(self.file, declared, self.env))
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
            place = 0
            for label, inner, line in pattern[2]:
                if not label:
                    place += 1
                    label = f"${place}"
                self.bind(inner, self.access(value, label, _READ, line))


_EVALUATORS = {
    "id": _Body.name, "lo": _Body.local, "th": _Body.this_, "su": _Body.super_, "rv": _Body.receiver,
    "m": _Body.member, "c": _Body.call, "n": _Body.create, "aw": _Body.await_, "ix": _Body.index,
    "cs": _Body.cascade_, "if": _Body.choose, "as": _Body.cast, "is": _Body.test,
    "t": _Body.type_mention, "fn": _Body.closure, "x": _Body.literal, "s": _Body.several,
    "br": _Body.branch, "or": _Body.either, "not": _Body.refute, "sc": _Body.scoped,
    "nv": _Body.silent, "rec": _Body.record, "=": _Body.assign, "d": _Body.declare, "it": _Body.iterate, "pa": _Body.match, "pi": _Body.match_each,
}
