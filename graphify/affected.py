from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import unicodedata

import networkx as nx

from graphify.build import edge_lines


DEFAULT_AFFECTED_RELATIONS = (
    "calls",
    "indirect_call",
    "references",
    "imports",
    "imports_from",
    # `import('…')` — emitted by the Svelte/Astro/Vue rescue passes and (since
    # #2575) by plain JS/TS too. Omitting it made every dynamic import
    # invisible to blast-radius traversal even where the edge WAS in the
    # graph, and dynamic import is precisely how codebases break require
    # cycles, so the missing edges sat under the most load-bearing modules.
    "dynamic_import",
    "re_exports",
    "inherits",
    "extends",
    "implements",
    "uses",
    "mixes_in",
    "embeds",
    # `defines` — emitted when a file declares a named symbol (class, function,
    # type, etc.). Without it, `affected "<Symbol>"` is blind in languages
    # where the only incoming edge to a symbol is its `defines` edge from the
    # source file — Dart/Flutter, Python, Go, etc. — because every other
    # relation (calls, references, imports) targets the *file* node, not the
    # symbol node. The reverse walk follows `defines` from the symbol back to
    # its defining file and then continues through `imports` to consumers.
    "defines",
    "requires",
)


# Edges from a type to the types it derives from. A method declared again in a
# subtype overrides the supertype's same-named member.
_SUPERTYPE_RELATIONS = frozenset({"inherits", "extends", "implements"})


@dataclass(frozen=True)
class AffectedHit:
    node_id: str
    depth: int
    via_relation: str
    # The traversed edge's location — the actual call/import/reference SITE in
    # this node's file, not the node's own definition line (#BUG1). Defaults keep
    # existing constructors/tests working; None falls back to the node's def line.
    via_file: "str | None" = None
    via_location: "str | None" = None
    # Every line of the traversed edge in via_file (source_location + also_seen).
    via_lines: "tuple[int, ...]" = ()
    # The node the traversed edge leads to: the seed, or a member of it.
    via_target: "str | None" = None


def _node_label(graph: nx.Graph, node_id: str) -> str:
    data = graph.nodes[node_id]
    return str(data.get("label") or node_id)


def _format_location(data: dict) -> str:
    source_file = data.get("source_file") or "-"
    source_location = data.get("source_location")
    if source_location:
        return f"{source_file}:{source_location}"
    return str(source_file)


def _bare_name(label: str) -> str:
    """Lowercased label with the callable decoration (trailing "()") removed."""
    label = _normalize_label(label)
    return label[:-2] if label.endswith("()") else label


def _normalize_label(label: str) -> str:
    return unicodedata.normalize("NFC", label).casefold()


def _as_repo_relative(query: str, root: Path | None = None) -> str:
    """Repo-relative form of a path query, for matching a stored `source_file`.

    The graph stores repo-relative paths, so `./src/x.py` and
    `/abs/repo/src/x.py` name the same file as `src/x.py` and yet matched
    nothing. `affected` then printed an empty list and exited 0 — a blast-radius
    tool answering "nothing depends on this" about a file with sixteen
    dependents, and indistinguishable from a genuine zero or a typo.

    An absolute path is anchored to `root` when given — the repo root derived
    from the graph's own location — so a seed resolves regardless of the caller's
    working directory (#2706: an absolute-path seed previously only matched when
    cwd happened to be the analysed repo root, which no editor or script can
    guarantee). `root` falls back to the current directory to preserve the prior
    behaviour when a caller has no graph location to derive it from.

    Non-path queries pass through unchanged: `Path("myFunc()").as_posix()` is
    `"myFunc()"`, so label resolution is untouched. An absolute path rooted
    outside `root` is left alone — no basename guessing.
    """
    path = Path(query)
    if path.is_absolute():
        anchor = root if root is not None else Path.cwd()
        try:
            return path.relative_to(anchor).as_posix()
        except ValueError:
            # Rooted outside the repo: nothing here can make it repo-relative,
            # so leave it alone rather than guess at a basename that would match
            # some unrelated file with the same name.
            return query
    return path.as_posix()


def _prefer_file_node(
    graph: nx.Graph,
    node_ids: list[str],
    query: str,
) -> str | None:
    """Return the file-level node when a source_file query matches many nodes."""
    query_basename = _normalize_label(Path(query).name)
    exact_file_nodes = [
        node_id
        for node_id in node_ids
        if str(graph.nodes[node_id].get("source_location", "")) == "L1"
        and _normalize_label(str(graph.nodes[node_id].get("label", ""))) == query_basename
    ]
    if len(exact_file_nodes) == 1:
        return exact_file_nodes[0]

    # #2032 relabels colliding basenames to their shortest unique path suffix
    # ("alpha/hooks.py"), so neither pass above nor the one below matches a file
    # node whose basename is shared. The label is still a path form of the
    # node's OWN source_file, which is what _is_file_node_label encodes (the
    # predicate build/analyze already treat as "this node names its file").
    # Checked before the L1 fallback because a module docstring (a `rationale`
    # node located on the docstring's line) or a one-line top-level definition
    # can also sit on L1, leaving that fallback with more than one candidate
    # (#4698).
    from graphify.build import _is_file_node_label

    path_file_nodes = [
        node_id
        for node_id in node_ids
        if str(graph.nodes[node_id].get("source_location", "")) == "L1"
        and _is_file_node_label(
            str(graph.nodes[node_id].get("label", "")),
            str(graph.nodes[node_id].get("source_file", "")),
        )
    ]
    if len(path_file_nodes) == 1:
        return path_file_nodes[0]

    l1_nodes = [
        node_id
        for node_id in node_ids
        if str(graph.nodes[node_id].get("source_location", "")) == "L1"
    ]
    if len(l1_nodes) == 1:
        return l1_nodes[0]

    basename_nodes = [
        node_id
        for node_id in node_ids
        if _normalize_label(str(graph.nodes[node_id].get("label", ""))) == query_basename
    ]
    if len(basename_nodes) == 1:
        return basename_nodes[0]

    return None


def resolve_reference_forms(graph: nx.Graph, query: str) -> str | None:
    """Resolve the reference forms `explain` accepts but `resolve_seed` did not.

    `explain` resolves a `path::Symbol` reference (#3485) and a dotted Python
    name (`pkg.mod.func` / `pkg.mod:func`, #4366) to a single node; `affected` and
    `query --seed` rejected both with "No unique node match" even when `explain`
    resolved the very same string. Following the README's own advice ("use the
    precise ID returned by the graph") therefore forced a caller through
    `explain` first just to obtain an id (#4792).

    Only the two path-qualified forms are handled here — they carry their own
    disambiguating context, so a match is never a guess. A bare name keeps going
    through `resolve_seed`'s existing tiers, where an exact-name tie must stay
    unresolved rather than be broken by graph-iteration order.

    Returns the unique node id, or None to fall through to the ordinary tiers.
    """
    from graphify.serve import _find_node_tiers

    source_exact, exact, _prefix, _substring = _find_node_tiers(graph, query)
    for tier in (source_exact, exact):
        if len(tier) == 1:
            return str(tier[0])
        if tier:
            # Several nodes in the winning tier is ambiguity, not precedence;
            # do not fall back to a looser tier and pick one arbitrarily.
            break
    return None


def resolve_seed(graph: nx.Graph, query: str, root: Path | None = None) -> str | None:
    # A trailing path separator must not change a source-file match — serve's
    # _find_node tokenizes the path (which drops it), so strip it here for parity
    # (otherwise `affected "src/x.ts/"` returned None while `explain` resolved it).
    query = query.rstrip("/\\") or query
    if query in graph:
        return query
    operator = re.fullmatch(r"(?:(\w+)\.)?\.?operator\s*([^\w\s]+?)\s*(?:\(\))?", query)
    if operator:  # `Money.operator +`: no name in it for the tiers below
        found = [str(n) for n, d in graph.nodes(data=True) if d.get("label") == f".operator{operator[2]}()"
                 and (not operator[1] or any(_node_label(graph, owner) == operator[1] for owner in _owners(graph, str(n))))]
        return found[0] if len(found) == 1 else None
    # `path::Symbol` and dotted Python names resolve exactly as `explain` does
    # (#4792); checked before the label tiers, which cannot express them.
    qualified = resolve_reference_forms(graph, query)
    if qualified is not None:
        return qualified
    query_lower = _normalize_label(query)
    exact_label_matches = [
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if _normalize_label(str(data.get("label", ""))) == query_lower
    ]
    if len(exact_label_matches) == 1:
        return exact_label_matches[0]
    # Callable labels are decorated ("name()"), so a bare "name" query falls
    # through exact matching and then ties with any "name*" sibling in the
    # contains pass. Match on the undecorated name before giving up.
    query_bare = _bare_name(query_lower)
    bare_name_matches = [
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if _bare_name(str(data.get("label", ""))) == query_bare
    ]
    if len(bare_name_matches) == 1:
        return bare_name_matches[0]
    # Compare paths in repo-relative form. Only this branch is path-shaped; the
    # label branches above keep the query verbatim.
    query_path = _normalize_label(_as_repo_relative(query, root))
    exact_source_matches = [
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if _normalize_label(str(data.get("source_file", ""))) in (query_lower, query_path)
    ]
    if len(exact_source_matches) == 1:
        return exact_source_matches[0]
    if exact_source_matches:
        preferred_file_node = _prefer_file_node(
            graph, exact_source_matches, _as_repo_relative(query, root)
        )
        if preferred_file_node is not None:
            return preferred_file_node
    contains_matches = [
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if query_lower in _normalize_label(str(data.get("label", "")))
    ]
    if len(contains_matches) == 1:
        return contains_matches[0]
    return None


def _supertypes(graph: nx.DiGraph, type_id: str, cache: dict[str, list[str]]) -> list[str]:
    """Every type ``type_id`` derives from, nearest first (cycles cut)."""
    if type_id in cache:
        return cache[type_id]
    found: list[str] = []
    seen = {type_id}
    frontier = [type_id]
    while frontier:
        nxt = []
        for t in frontier:
            for _s, base, data in graph.out_edges(t, data=True):
                base = str(base)
                if str(data.get("relation", "")) in _SUPERTYPE_RELATIONS and base not in seen:
                    seen.add(base)
                    found.append(base)
                    nxt.append(base)
        frontier = nxt
    cache[type_id] = found
    return found


def _overridden_members(
    graph: nx.DiGraph,
    node: str,
    supertype_cache: dict[str, list[str]],
    base_member_cache: dict[str, dict[str | None, list[str]]],
) -> list[str]:
    """The supertype members ``node`` overrides: same-named methods of the types
    its class derives from. A call bound to one of them can run ``node`` at
    runtime (`visitor.head()` typed `NodeVisitor` runs `FormattingVisitor.head`)."""
    owners = [str(s) for s, _t, d in graph.in_edges(node, data=True)
              if str(d.get("relation", "")) == "method"]
    if not owners:
        return []
    label = graph.nodes[node].get("label")
    found: list[str] = []
    for owner in owners:
        for base in _supertypes(graph, owner, supertype_cache):
            if base not in base_member_cache:
                by_label: dict[str | None, list[str]] = {}
                for _s, member, data in graph.out_edges(base, data=True):
                    if str(data.get("relation", "")) == "method":
                        member_label = graph.nodes[member].get("label")
                        by_label.setdefault(member_label, []).append(str(member))
                base_member_cache[base] = by_label
            same_name = [
                member for member in base_member_cache[base].get(label, []) if member != node
            ]
            found.extend(_overload_compatible(graph, node, same_name))
    return found


_JAVA_PRIMITIVES = frozenset(
    {"boolean", "byte", "char", "short", "int", "long", "float", "double"}
)


def _java_params(signature: object) -> list[str] | None:
    """A recorded erased signature as its parameter list, ``T...`` as ``T[]``
    (a variadic parameter is an array one, so it overrides ``T[]``)."""
    if not isinstance(signature, str):
        return None
    return [p.replace("...", "[]") for p in signature.split(",")] if signature else []


def _may_be_same_param(mine: str, theirs: str) -> bool:
    """False only when two erased parameter types can never be one type: a
    primitive differs from anything else, or two arrays differ in a primitive
    element. Two different reference types may still match (a type variable
    erases to its bound, `save(T)` overridden by `save(String)`)."""
    if mine == theirs:
        return True
    if mine in _JAVA_PRIMITIVES or theirs in _JAVA_PRIMITIVES:
        return False
    if mine.endswith("[]") and theirs.endswith("[]"):
        a, b = mine[:-2], theirs[:-2]
        if a in _JAVA_PRIMITIVES or b in _JAVA_PRIMITIVES:
            return a == b
    return True


def _overload_compatible(graph: nx.DiGraph, node: str, members: list[str]) -> list[str]:
    """The ``members`` of one supertype that ``node`` can override (#5251).

    Overloads of a name are separate nodes with one label, so the label alone
    would tie ``run(int)`` to a supertype's ``run()``. An override has the same
    declared parameter count (a ``T...`` parameter counts as one, like ``T[]``)
    and parameter types that can be the same: a primitive never matches another
    type, but two reference types may (a generic supertype's ``save(T)`` is
    overridden by ``save(String)``), so those stay. A node without a recorded
    arity (other languages) keeps the label-only match.
    """
    meta = graph.nodes[node].get("metadata") or {}
    arity = meta.get("arity")
    if not isinstance(arity, int):
        return members
    # The type comparison is Java's: C# generics take primitive type arguments
    # (`IRepo<int>.Save(T)` is overridden by `Save(int)`), so there the parameter
    # count alone decides.
    is_java = str(graph.nodes[node].get("source_file") or "").endswith(".java")
    mine = _java_params(meta.get("signature")) if is_java else None
    compatible = []
    for m in members:
        other = graph.nodes[m].get("metadata") or {}
        other_arity = other.get("arity")
        if other_arity is None:
            compatible.append(m)
            continue
        if other_arity != arity:
            continue
        theirs = _java_params(other.get("signature")) if is_java else None
        if (mine is not None and theirs is not None and len(mine) == len(theirs)
                and not all(_may_be_same_param(a, b) for a, b in zip(mine, theirs))):
            continue
        compatible.append(m)
    return compatible


def affected_nodes(
    graph: nx.Graph,
    seed: str,
    *,
    relations: Iterable[str] = DEFAULT_AFFECTED_RELATIONS,
    depth: int = 2,
) -> list[AffectedHit]:
    relation_set = set(relations)
    seen = {seed}
    queue: deque[tuple[str, int]] = deque([(seed, 0)])
    hits: list[AffectedHit] = []

    # #1669: seed the reverse walk with the root's own member nodes (one outward
    # `method`/`contains` hop). A caller can bind to a class's method node rather
    # than the class node itself (e.g. `Service.call` resolves to the `def
    # self.call` node, #1634), so those callers are unreachable from the class
    # otherwise. The member nodes are seeds only (not reported as hits), and
    # `method`/`contains` stay out of the general relation-filtered walk, so this
    # adds no forward noise anywhere else.
    member_queue = deque([seed])
    while member_queue:
        parent = member_queue.popleft()
        if hasattr(graph, "out_edges"):
            member_edges = graph.out_edges(parent, data=True)
        else:
            member_edges = []
            for _, neighbor, data in graph.edges(parent, data=True):
                if "_src" in data and "_tgt" in data:
                    if data["_src"] == parent:
                        member_edges.append((parent, data["_tgt"], data))
                else:
                    member_edges.append((parent, neighbor, data))
        for _s, member, data in member_edges:
            if str(data.get("relation", "")) not in ("method", "contains"):
                continue
            member = str(member)
            if member not in seen:
                seen.add(member)
                queue.append((member, 0))
                member_queue.append(member)

    supertype_cache: dict[str, list[str]] = {}
    base_member_cache: dict[str, dict[str | None, list[str]]] = {}
    # Overridden members walked without being reported; one that a real edge
    # also reaches (an overload calling the abstract one) is reported then.
    stepping_stones: set[str] = set()
    while queue:
        current, current_depth = queue.popleft()
        if current_depth >= depth:
            continue
        # A caller bound to the supertype member a method overrides depends on
        # the override too, so walk that member's callers at the same depth. The
        # member itself did not change: like the seed's members above, it is a
        # stepping stone, not a hit. Needs edge direction, so directed graphs only
        # (MultiDiGraph, what load_graph returns, is a DiGraph subclass).
        if isinstance(graph, nx.DiGraph):
            for overridden in _overridden_members(graph, current, supertype_cache, base_member_cache):
                if overridden not in seen:
                    seen.add(overridden)
                    stepping_stones.add(overridden)
                    # front of the queue: same depth as `current`, so it must be
                    # walked before the deeper nodes already queued
                    queue.appendleft((overridden, current_depth))
        if hasattr(graph, "in_edges"):
            incoming = graph.in_edges(current, data=True)
        else:
            incoming = []
            for _, neighbor, data in graph.edges(current, data=True):
                if "_src" in data and "_tgt" in data:
                    if data["_tgt"] == current:
                        incoming.append((data["_src"], current, data))
                else:
                    incoming.append((neighbor, current, data))
        for source, _target, data in (*incoming, *_uses_by_overrides(graph, current)):
            relation = str(data.get("relation", ""))
            if relation not in relation_set:
                continue
            source = str(source)
            queued = source in stepping_stones
            if queued:
                stepping_stones.discard(source)  # walked already; report it now
            elif source in seen:
                continue
            seen.add(source)
            # Carry the matched edge's location (taken from the SAME edge dict
            # whose relation passed the filter, so relation and location stay
            # consistent) — that is the call/import/reference site in `source`'s
            # own file, which is where the user should click (#BUG1).
            hit = AffectedHit(
                source, current_depth + 1, relation,
                via_file=str(data.get("source_file") or "") or None,
                via_location=str(data.get("source_location") or "") or None,
                via_lines=tuple(edge_lines(data)),
                via_target=current,
            )
            hits.append(hit)
            if not queued:
                queue.append((source, current_depth + 1))

    return hits


def no_match_message(graph: nx.Graph, query: str) -> str:
    """What to say of a ``query`` that names no node. A plain Dart field has none."""
    message = f"No unique node match for {query}"
    owner, _, member = query.rpartition(".")
    owner = owner.rpartition(".")[2]
    if owner and member.isidentifier() and any(
            d.get("label") == owner and str(d.get("source_file") or "").endswith(".dart")
            for _, d in graph.nodes(data=True)):
        message += (f"\n{owner} is in the graph. A Dart field with no doc comment is not: "
                    f"to see who uses it, search the code (grep -rnw {member}).")
    return message


def resolve_seed_outcome(
    graph: nx.Graph, query: str, root: Path | None = None
) -> tuple[str | None, list[str]]:
    """Resolve a seed and report why it failed, so the CLI can set an exit code.

    `affected` printed "No unique node match" and still exited 0, so a script
    could not branch on the outcome the README documents (3 = ambiguous,
    4 = no match) while `explain` already follows it (#4792). Returns
    ``(node_id, [])`` on success, ``(None, rivals)`` when the query is the
    ambiguous name of several nodes, and ``(None, [])`` when nothing matched.
    """
    seed = resolve_seed(graph, query, root)
    if seed is not None:
        return seed, []
    from graphify.serve import find_node_ambiguity

    normalized = query.rstrip("/\\") or query
    rivals = find_node_ambiguity(graph, normalized)
    return None, [str(node_id) for node_id in rivals]


def format_affected(
    graph: nx.Graph,
    query: str,
    *,
    relations: Iterable[str] = DEFAULT_AFFECTED_RELATIONS,
    depth: int = 2,
    root: Path | None = None,
    seed: str | None = None,
) -> str:
    """Render every affected node with every line it uses ``query`` on."""
    relation_list = tuple(relations)
    if seed is None:
        seed = resolve_seed(graph, query, root)
    if seed is None:
        return no_match_message(graph, query)

    hits = affected_nodes(graph, seed, relations=relation_list, depth=depth)
    lines = [f"Affected nodes for {_node_label(graph, seed)}"]
    if relation_list != DEFAULT_AFFECTED_RELATIONS:
        lines.append(f"Relations: {', '.join(relation_list)}")
    lines.append(f"Depth: {depth}")
    beyond = _uses_without_edge(graph, seed, relation_list, every=True)
    if not hits:
        return "\n".join([*lines, *(beyond or ["No affected nodes found."])])

    for hit in hits:
        data = graph.nodes[hit.node_id]
        if hit.via_location:
            # The relation SITE in this node's file (call/import/reference line),
            # labeled by [via_relation] so it's never mistaken for a def line.
            where = ",".join(f"L{n}" for n in hit.via_lines) if len(hit.via_lines) > 1 else hit.via_location
            location = f"{hit.via_file or data.get('source_file') or '-'}:{where}"
        else:
            location = _format_location(data)  # honest fallback: the node's own def line
        lines.append(
            f"- {_node_label(graph, hit.node_id)} [{hit.via_relation}] {location}"
        )
    return "\n".join([*lines, *beyond])


_MEMBER_RELATIONS = ("method", "contains")


def _member_name(graph: nx.Graph, node: str) -> "tuple[str, bool] | None":
    called = graph.nodes[node].get("called_as")
    if not isinstance(called, dict) or not isinstance(called.get("name"), str):
        return None
    return called["name"], bool(called.get("extension"))


def possible_uses(graph: nx.Graph, seed: str) -> dict[str, set[int]]:
    """Lines, by file, that name a member like ``seed`` on a receiver whose type
    was not found: each may be a use of it, and no edge says so.

    A type is used without being named when one of its members is, so for a type
    these are the uses of the member names no other type shares.
    """
    called = _member_name(graph, seed)
    if called:
        names = {called[0]: called[1]}
    else:
        own = {m: called for _, m, d in _out_edges(graph, seed)
               if d.get("relation") in _MEMBER_RELATIONS and (called := _member_name(graph, m))}
        if not own:
            return {}
        shared: dict[str, int] = {}
        for node in graph.nodes:
            other = _member_name(graph, node)
            if other:
                shared[other[0]] = shared.get(other[0], 0) + 1
        names = {name: extension for name, extension in own.values() if shared[name] == 1}
    found: dict[str, set[int]] = {}
    for node, data in graph.nodes(data=True):
        for key in ("unresolved_uses", "unresolved_extension_uses"):
            kept = data.get(key)
            if not isinstance(kept, dict):
                continue
            for name, extension in names.items():
                if name in kept and (extension or key == "unresolved_uses"):
                    path = str(data.get("source_file") or "") or _node_label(graph, node)
                    found.setdefault(path, set()).update(kept[name])
    return found


def override_uses(graph: nx.Graph, seed: str) -> dict[str, set[int]]:
    """Lines, by file, that override ``seed`` or use one of its overrides.

    A call bound to the override does not run ``seed``, but the override has to
    follow a change of signature, and its callers with it.
    """
    found: dict[str, set[int]] = {}
    seen = {seed}
    frontier = [seed]
    while frontier:
        nxt = []
        for node in frontier:
            for _, override, data in _out_edges(graph, node):
                if data.get("relation") != "dispatches_to":
                    continue
                path = str(data.get("source_file") or graph.nodes[override].get("source_file") or "")
                found.setdefault(path or _node_label(graph, override), set()).update(edge_lines(data))
                if override not in seen:
                    seen.add(override)
                    nxt.append(override)
        frontier = nxt
    for override in seen - {seed}:
        if any(d.get("relation") in _MEMBER_RELATIONS for _, _, d in _out_edges(graph, override)):
            continue  # a type that overrides with a plain field: its uses say nothing of the field
        for hit in affected_nodes(graph, override, depth=1):
            found.setdefault(hit.via_file or "", set()).update(hit.via_lines)
    return found


def _uses_by_overrides(graph: nx.Graph, node: str) -> list[tuple[str, str, dict]]:
    """The uses of ``node`` by its own overrides (`super.pay()`), which the edge
    between the two carries: most graphs keep one edge per pair of nodes."""
    out = []
    for _, override, data in _out_edges(graph, node):
        use = data.get("override_uses_base")
        if isinstance(use, dict) and use.get("lines"):
            sites = [{"source_file": data.get("source_file"), "source_location": f"L{n}"} for n in use["lines"]]
            out.append((override, node, {"relation": use.get("relation"), **sites[0], "also_seen": sites[1:]}))
    return out


def _owners(graph: nx.Graph, node: str) -> list[str]:
    """The types or files that declare ``node``."""
    return [str(s) for s, _, d in graph.in_edges(node, data=True) if d.get("relation") in _MEMBER_RELATIONS
            ] if isinstance(graph, nx.DiGraph) else []


def _out_edges(graph: nx.Graph, node: str) -> list[tuple[str, str, dict]]:
    if isinstance(graph, nx.DiGraph):
        return list(graph.out_edges(node, data=True))
    return [(node, data.get("_tgt", other), data) for _, other, data in graph.edges(node, data=True)
            if data.get("_src", node) == node]


# Files listed in the short answer: those that use the node itself or, when none
# does, a few of the next section. Every section states its real total, so a
# short list never reads as the whole one.
_DIRECT_FILES = 60
_OTHER_FILES = 3
_MAYBE_FILES = 10  # possible uses are all listed up to here, and a few beyond
_LINES_PER_FILE = 3


def _file_rows(files: dict[str, set[int]], limit: int | None, home: str = "", first: "set[str] | None" = None) -> list[str]:
    """One line per file, the ones in ``first`` and the busiest on top. Without a
    limit, every file with every line."""
    order = sorted(files, key=lambda path: (path not in (first or ()), -len(files[path]), path))
    out = []
    for path in order[:limit]:
        lines = sorted(files[path])
        shown = lines if limit is None else lines[:_LINES_PER_FILE]
        where = ",".join(map(str, shown)) + (f"+{len(lines) - len(shown)}" if len(lines) > len(shown) else "")
        name = "(its own file)" if path == home else path
        out.append(f"{name}:{where}" if where else name)
    return out


def _file_section(title: str, files: dict[str, set[int]], limit: int | None, hint: str, home: str = "",
                  first: "set[str] | None" = None) -> list[str]:
    if not files:
        return []
    cut = "" if limit is None or len(files) <= limit else f", {limit or 'none'} listed ({hint})"
    return [f"{title}: {len(files)} file{'s' if len(files) > 1 else ''}{cut}", *_file_rows(files, limit, home, first)]


def possible_use_lines(graph: nx.Graph, seed: str, *, every: bool = False, all_hint: str = "--all") -> list[str]:
    """The section on ``possible_uses``, then the kinds of use that nothing in the
    graph shows. Empty when there is neither. The files that use the type that
    declares ``seed`` come first: they are the likeliest."""
    files = possible_uses(graph, seed)
    if not files:
        return _unseen_uses(graph, seed)
    near = {hit.via_file or "" for owner in _owners(graph, seed) for hit in affected_nodes(graph, owner, depth=1)}
    limit = None if every else _MAYBE_FILES if len(files) <= _MAYBE_FILES else _OTHER_FILES
    home = str(graph.nodes[seed].get("source_file") or "")
    return [*_file_section("May use it (receiver type not found)", files, limit, f"{all_hint} lists all", home, near),
            *_unseen_uses(graph, seed)]


def _unseen_uses(graph: nx.Graph, seed: str) -> list[str]:
    data = graph.nodes[seed]
    out = []
    if data.get("shares_name_with_field"):
        name = _node_label(graph, seed).strip(".()")
        out.append(f"This is the constructor. The field {name} is not in the graph, nor is who reads it: search the code.")
    if data.get("overrides_outside"):
        out.append("Overrides a member declared outside the project: calls through that type are not listed.")
    if _node_label(graph, seed).startswith(".operator"):
        out.append("Uses written with the operator are not linked: search the code for them.")
    return out


def _uses_without_edge(graph: nx.Graph, seed: str, relations: tuple[str, ...], *, every: bool = False,
                       all_hint: str = "--all", listed: "set[str] | None" = None) -> list[str]:
    """What an answer about ``seed`` has to say besides the edges that reach it."""
    if not {"calls", "references"} & set(relations):
        return []
    home = str(graph.nodes[seed].get("source_file") or "")
    overrides = {path: lines for path, lines in override_uses(graph, seed).items() if path not in (listed or ())}
    out = _file_section("Override it or use an override", overrides, None if every else _OTHER_FILES,
                        f"{all_hint} lists all", home)
    return out + possible_use_lines(graph, seed, every=every, all_hint=all_hint)


# How languages name the member a construction call links to.
_CONSTRUCTORS = frozenset({"__init__", "constructor", "__construct", "initialize", "new", "init"})


def _is_constructor_of(graph: nx.Graph, member: str, owner: str) -> bool:
    name = _node_label(graph, member).lstrip(".").split("(")[0]
    cls = _node_label(graph, owner).split("(")[0]
    return name in _CONSTRUCTORS or name == cls or name.startswith(f"{cls}.")


def format_affected_files(
    graph: nx.Graph,
    seed: str,
    *,
    relations: Iterable[str] = DEFAULT_AFFECTED_RELATIONS,
    depth: int | None = None,
    every: bool = False,
    all_hint: str = "--all",
    depth_hint: str = "--depth 2",
) -> str:
    """The files affected by ``seed``, one line each.

    Files that use the node itself come first, then those that only touch a
    member of it, then the uses no edge holds. Those reached through other files
    are counted, and listed only when ``depth`` asks for them. ``every`` lifts the
    limits; ``all_hint`` and ``depth_hint`` name the options that do each.
    """
    relation_list = tuple(relations)
    reach = depth or 2
    home = str(graph.nodes[seed].get("source_file") or "")
    sections: tuple[dict[str, set[int]], ...] = ({}, {}, {})
    for hit in affected_nodes(graph, seed, relations=relation_list, depth=reach):
        data = graph.nodes[hit.node_id]
        path = hit.via_file or str(data.get("source_file") or "") or _node_label(graph, hit.node_id)
        if hit.via_relation == "defines" and path == home:
            continue  # the file that declares it, named in the first line
        if hit.depth > 1:
            rank = 2
        elif hit.via_target in (None, seed) or _is_constructor_of(graph, str(hit.via_target), seed):
            rank = 0
        else:
            rank = 1
        lines = hit.via_lines or tuple(_line_numbers(hit.via_location or data.get("source_location")))
        sections[rank].setdefault(path, set()).update(lines)

    out = [f"{_node_label(graph, seed)} {_format_location(graph.nodes[seed])}"]
    if relation_list != DEFAULT_AFFECTED_RELATIONS:
        out.append(f"Relations: {', '.join(relation_list)}")
    direct, members, indirect = sections
    members = {path: lines for path, lines in members.items() if path not in direct}
    body = _file_section("Use it", direct, None if every else _DIRECT_FILES, f"{all_hint} lists all", home)
    body += _file_section("Use only its members", members,
                          None if every else 0 if direct.keys() - {home} else _OTHER_FILES,
                          f"{all_hint} lists all", home)
    listed = direct.keys() | members.keys()
    body += _uses_without_edge(graph, seed, relation_list, every=every, all_hint=all_hint, listed=set(listed))
    indirect = {path: lines for path, lines in indirect.items() if path not in listed}
    if depth is None:
        if indirect:
            body.append(f"Indirect: {len(indirect)} file{'s' if len(indirect) > 1 else ''}, not listed ({depth_hint})")
    else:
        body += _file_section(f"Indirect (depth {reach})", indirect, None if every else _DIRECT_FILES,
                              f"{all_hint} lists all", home)
    return "\n".join([*out, *(body or ["No affected nodes found."])])


def _line_numbers(location: object) -> list[int]:
    head = str(location or "").lstrip("L").split("-")[0]
    return [int(head)] if head.isdigit() else []


def load_graph(path: Path) -> nx.Graph:
    import json
    from networkx.readwrite import json_graph

    try:
        from graphify.paths import consumed, read_graph_json
        raw = read_graph_json(path)
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Cannot read graph file {path}: {exc}. "
            "Re-run 'graphify extract' to regenerate it."
        ) from exc
    # Force directed so stored caller→callee direction survives the round-trip;
    # mirrors serve.py and __main__.py (#1174).
    raw = {**raw, "directed": True}
    # Normalize the edge key: graphify's `extract` output uses "edges" while
    # networkx's node_link_data default is "links". Without this, an edges-keyed
    # graph.json raises an uncaught KeyError: 'links' here — every other loader
    # (__main__.py) already normalizes this (#738; same class as #1198).
    if "links" not in raw and "edges" in raw:
        raw = dict(raw, links=raw["edges"])
    raw = dict(raw, nodes=consumed(raw["nodes"]), links=consumed(raw["links"]))
    return json_graph.node_link_graph(raw, edges="links")
