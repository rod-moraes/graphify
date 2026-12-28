"""Dart extractor (tree-sitter AST).

The regex extractor in ``graphify.extractors.dart`` sees one file at a time, so
every type a file mentions becomes a sourceless copy of that type and every
import points at a URI node. This one parses the file with the Dart grammar of
the optional ``tree-sitter-language-pack`` (the ``dart`` extra) and splits the
work in two:

- here, per file and cacheable: one node per declaration, plus ``dart_facts``, a
  JSON summary of the imports, the declared types and what each body mentions;
- in :mod:`graphify.dart_resolution`, once every file is known: the facts are
  resolved under Dart's own scoping rules and become edges between the real
  declarations. A name the corpus does not declare produces nothing.

Without the grammar ``extract_dart`` falls back to the regex extractor, as Blood
does. ``dart_facts`` names nodes by their index in ``nodes``: ids are rewritten
after extraction, positions are not.

Expressions are kept as small tagged lists, evaluated by the resolver:

    ["id", name, line]            a name no enclosing function declares
    ["lo", slot]                  a parameter or local variable
    ["th"] / ["su"] / ["rv"]      this / super / the receiver of a cascade
    ["m", expr, name, line]       member access
    ["c", expr, targs, args, line]  call; args are [label or None, expr, line]
    ["n", type, ctor, args, line] const / new object expression
    ["aw", e] ["ix", e, [e]] ["cs", e, [e]] ["if", [e], a, b]
    ["as", e, type] ["is", e, type, negated] ["t", type]
    ["or", [e]] ["not", e]        conditions, for what a failed test proves
    ["br", [cond], [then], [else], leaves, else leaves]   if; leaves: `then` never falls through
    ["sc", e]                     e, whose type tests hold no further
    ["fn", params, ops, value, return type]
    ["x", name, targs, [e]]       a literal of a core type
    ["rec", name, [e]]            a record literal; see ``record_name``
    ["=", e, e]                   assignment to a variable
    ["nv", e]                     e's value only: its names are noted elsewhere
    ["s", [e]]                    anything else: evaluated, no value
    ["d", slot, type, e]          local declaration
    ["it", slot, type, e]         for-in variable
    ["pa", pattern, e] ["pi", pattern, e]   pattern match / for-in pattern

A type is ``[prefix, name, [type arguments], line]``.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from graphify.extractors.base import _file_stem, _make_id, _read_source_bytes
from graphify.extractors.dart import _parse_dartdoc, extract_dart as _extract_dart_regex
from graphify.extractors.engine import _underscore_salted_nid
from graphify.ids import normalize_id

_LANG = None
_LANG_TRIED = False
_LANG_ERROR = ""
_FALLBACK_TOLD = False


def _load_language():
    """The Dart grammar, or ``None`` without the optional language pack."""
    global _LANG, _LANG_TRIED, _LANG_ERROR
    if not _LANG_TRIED:
        _LANG_TRIED = True
        try:
            from tree_sitter_language_pack import get_language

            _LANG = get_language("dart")
        except ImportError:
            _LANG_ERROR = "tree-sitter-language-pack is not installed"
        except Exception as exc:
            _LANG_ERROR = f"the Dart grammar failed to load ({type(exc).__name__})"
    return _LANG


def warn_without_grammar() -> None:
    """Say once per process that Dart is going through the regex extractor."""
    global _FALLBACK_TOLD
    if _FALLBACK_TOLD or _load_language() is not None:
        return
    _FALLBACK_TOLD = True
    print(
        f"  warning: {_LANG_ERROR or 'no Dart grammar'}, so .dart files go through the less precise "
        "regex extractor. Install the `dart` extra for links between files.",
        file=sys.stderr, flush=True,
    )


# Declarations a reader sees at the left margin (or, for a method, one indent
# in), to tell which ones a syntax error swallowed.
_VISIBLE_DECLARATION_RE = re.compile(
    r"^(?:(?:abstract|sealed|base|interface|final|mixin)[ ]+)*"
    r"(?:class|mixin|enum|extension[ ]+type|extension|typedef)[ ]+(?!on\b)([A-Za-z_$][\w$]*)"
    r"|^(?:[ ]{2})?(?!return\b|await\b|throw\b|else\b|new\b|case\b|const\b)"
    r"[A-Za-z_$][\w$<>?,. ]*[ ]([a-z_$][\w$]*)\([^;{}]*\)[ ]*(?:async[*]?[ ]*|sync[*][ ]*)?(?:\{|=>)",
    re.MULTILINE,
)


_TYPE_HEADER_RE = re.compile(r"(?:(?:abstract|sealed|base|interface|final|mixin)[ ]+)*(?:class|mixin|enum|extension)\b")


def extract_dart(path: Path) -> dict:
    """Extract a Dart file, with the regex extractor when the grammar is absent."""
    language = _load_language()
    if language is None:
        return _extract_dart_regex(path)
    try:
        source = _read_source_bytes(path)
    except OSError:
        return {"nodes": [], "edges": [], "error": f"cannot read {path}"}
    try:
        return _FileExtractor(path, source, language).run()
    except RecursionError:
        return _extract_dart_regex(path)


# The grammar rejects two valid forms. Both are rewritten to an accepted
# spelling of the same length, so every offset and line stays right:
# `library;` is blanked and an object pattern with no fields, `case Foo():`,
# becomes the variable pattern `case Foo _:`.
_BARE_LIBRARY_RE = re.compile(rb"^[ \t]*library[ \t]*;", re.MULTILINE)
_EMPTY_OBJECT_PATTERN_RE = re.compile(
    rb"((?:\bcase\s|[{,(]|\|\|)\s*(?:final\s+)?[\w$.]*[A-Z][\w$]*(?:<[^<>(){};]*>)?)\(\)"
    rb"(?=\s*(?:=>|:|\|\||&&|when\b))"
)


def _parse(source: bytes, language):
    from tree_sitter import Parser

    parser = Parser(language)
    text = _BARE_LIBRARY_RE.sub(lambda m: b" " * len(m[0]), source)
    tree = parser.parse(text)
    if tree.root_node.has_error:
        # `||` between two empty patterns shares its separator: run it twice.
        fixed = text
        for _ in range(2):
            fixed = _EMPTY_OBJECT_PATTERN_RE.sub(rb"\1 _", fixed)
        if fixed != text:
            tree = parser.parse(fixed)
    return tree.root_node


# A type test made here says nothing about the statement after it. An `if` is
# not listed: `if (x is! B) return;` proves something about what follows.
_TEST_SCOPES = frozenset({
    "block", "expression_statement", "local_variable_declaration", "return_statement", "while_statement",
    "for_statement", "assert_statement", "switch_statement", "yield_statement",
    "switch_statement_case", "switch_expression_case", "switch_statement_default",
})


_PLAIN_STATEMENTS = frozenset({"expression_statement", "local_variable_declaration"})


def _id_part(name: str) -> str:
    """``name``, or its code points when nothing in it survives id normalization.

    `_`, `__` and `$` are valid Dart names that would otherwise all collapse
    onto the enclosing class or file.
    """
    return name if normalize_id(name) else "".join(f"u{ord(c):x}" for c in name)


_SELECTORS = frozenset({
    "selector", "unconditional_assignable_selector", "conditional_assignable_selector",
    "argument_part", "cascade_section",
})
_TYPE_STARTS = frozenset({"type_identifier", "function_type", "record_type", "void_type"})
_BINARY = frozenset({
    "logical_or_expression", "logical_and_expression", "equality_expression", "relational_expression",
    "additive_expression", "multiplicative_expression", "bitwise_or_expression", "bitwise_and_expression",
    "bitwise_xor_expression", "shift_expression", "if_null_expression",
})
_LITERALS = {
    "decimal_integer_literal": "int", "hex_integer_literal": "int",
    "decimal_floating_point_literal": "double", "true": "bool", "false": "bool",
}
_SIGNATURES = frozenset({
    "function_signature", "getter_signature", "setter_signature", "operator_signature",
    "constructor_signature", "constant_constructor_signature", "factory_constructor_signature",
    "redirecting_factory_constructor_signature",
})
_TYPE_DECLS = {
    "class_definition": "class", "mixin_declaration": "mixin", "enum_declaration": "enum",
    "extension_declaration": "extension", "extension_type_declaration": "class",
}
_VARIABLE_LISTS = frozenset({"initialized_identifier_list", "static_final_declaration_list"})


# Function types, written out or by the names Flutter gives them.
_CALLBACK_TYPE_RE = re.compile(r"^(?:Function|ValueChanged|ValueSetter|ValueGetter)$|(?:Callback|Builder)$")


class _FileExtractor:
    def __init__(self, path: Path, source: bytes, language) -> None:
        self.path = path
        self.source = source
        self.root = _parse(source, language)
        self.lines = source.decode("utf-8", errors="replace").splitlines()
        self.stem = _file_stem(path)
        self.nodes: list[dict] = [{
            "id": _make_id(str(path)), "label": path.name, "file_type": "code",
            "source_file": str(path), "source_location": "L1",
        }]
        self.edges: list[dict] = []
        self.taken: set[str] = {self.nodes[0]["id"]}
        self.decls: list[dict] = []
        self.bodies: list[list] = []
        self.docs: list[list] = []
        self.facts: dict = {
            "imports": [], "parts": [], "part_of": None, "library": None,
            "decls": self.decls, "bodies": self.bodies, "docs": self.docs,
        }
        self.scopes: list[dict[str, int]] = []
        self.arrows: dict[int, dict[str, int]] = {}  # closure node: the scope of its body
        self.tests = 0  # type tests seen, to know which statements hold one
        self.casts = 0
        self.slots = 0

    # --- helpers --------------------------------------------------------------

    def text(self, node) -> str:
        return self.source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def line(node) -> int:
        return node.start_point[0] + 1

    def node(self, parent: int, relation: str, name: str, label: str, line: int,
             groups: dict[str, set[str]]) -> int:
        base = self.nodes[parent]["id"] if parent else self.stem
        plain = _make_id(base, _id_part(name))
        nid = _underscore_salted_nid(plain, name, groups, private_prefixes=("_", "$"))
        if nid in self.taken:
            nid = _make_id(nid, f"L{line}")
        self.taken.add(nid)
        source_file = str(self.path)
        self.nodes.append({
            "id": nid, "label": label, "file_type": "code",
            "source_file": source_file, "source_location": f"L{line}",
        })
        self.edges.append({
            "source": self.nodes[parent]["id"], "target": nid, "relation": relation,
            "confidence": "EXTRACTED", "confidence_score": 1.0, "weight": 1.0,
            "source_file": source_file, "source_location": f"L{line}",
        })
        return len(self.nodes) - 1

    def groups(self, parent: int, names) -> dict[str, set[str]]:
        base = self.nodes[parent]["id"] if parent else self.stem
        out: dict[str, set[str]] = {}
        for name in names:
            out.setdefault(_make_id(base, _id_part(name)), set()).add(name)
        return out

    def doc_above(self, row: int) -> dict | None:
        """The parsed ``///`` block above ``row``, past blanks, annotations and ``//``."""
        i = row - 1
        while i >= 0:
            text = self.lines[i].strip()
            if text.startswith("///"):
                break
            if text and not text.startswith(("@", "//")):
                return None
            i -= 1
        if i < 0:
            return None
        block: list[str] = []
        while i >= 0 and (text := self.lines[i].strip()).startswith("///"):
            block.append(text[4:] if text[3:4] == " " else text[3:])
            i -= 1
        return _parse_dartdoc("\n".join(reversed(block)))

    def doc_for(self, first, declaration) -> dict | None:
        doc = self.doc_above(first.start_point[0])
        if doc is None and first is not declaration:
            doc = self.doc_above(declaration.start_point[0])
        return doc

    def attach_doc(self, index: int, doc: dict | None) -> None:
        if not doc:
            return
        node = self.nodes[index]
        if doc["doc"]:
            node["doc"] = f"{node['doc']}\n\n{doc['doc']}" if node.get("doc") else doc["doc"]
        if doc["see_also"] or doc["templates"] or doc["macros"]:
            self.docs.append([index, doc["see_also"], doc["templates"], doc["macros"]])

    # --- types ----------------------------------------------------------------

    def take_type(self, children: list, i: int, extra: list) -> tuple[list | None, int]:
        """Read one type starting at ``children[i]``.

        ``extra`` collects mentions that have no place in the returned type.
        """
        node = children[i]
        kind = node.type
        line = self.line(node)
        i += 1
        if kind == "void_type":
            return None, i
        if kind == "function_type":
            # Its arguments are the result, then each parameter.
            kids = node.children
            at = next((j for j, c in enumerate(kids) if c.type == "Function"), 0)
            parts = [self.find_type(kids[:at], extra)]
            for param in self.descend(node, {"normal_parameter_type", "typed_identifier"}):
                inner = next((c for c in param.children if c.type == "typed_identifier"), param)
                parts.append(self.find_type(inner.children, extra))
            return ["", "Function", parts, line], i
        if kind == "record_type":
            fields: list = []
            names: list[str] = []
            for field in self.descend(node, {"record_type_field", "typed_identifier"}):
                kids = field.children
                for j, kid in enumerate(kids):
                    if kid.type in _TYPE_STARTS:
                        fields.append(self.take_type(kids, j, extra)[0])
                        names.append(self.text(kids[-1]) if field.type == "typed_identifier" else "")
                        break
            return ["", self.record_name(names), fields, line], i
        prefix, name = "", self.text(node)
        if i + 1 < len(children) and children[i].type == "." and children[i + 1].type == "type_identifier":
            prefix, name = name, self.text(children[i + 1])
            i += 2
        args: list = []
        if i < len(children) and children[i].type == "type_arguments":
            args = self.type_args(children[i], extra)
            i += 1
        if i < len(children) and children[i].type == "nullable_type":
            i += 1
        return [prefix, name, args, line], i

    @staticmethod
    def record_name(names: list[str]) -> str:
        """The name a record type goes by: its fields', `$1` on for those without."""
        count = iter(range(1, len(names) + 1))
        return "(" + ",".join(name or f"${next(count)}" for name in names) + ")"

    @staticmethod
    def descend(node, kinds: set[str]) -> list:
        """The nearest descendants of ``node`` whose type is in ``kinds``."""
        out: list = []
        for child in node.children:
            if child.type in kinds:
                out.append(child)
            elif child.child_count:
                out.extend(_FileExtractor.descend(child, kinds))
        return out

    def type_args(self, node, extra: list) -> list:
        kids = node.children
        out: list = []
        i = 0
        while i < len(kids):
            if kids[i].type in _TYPE_STARTS:
                got, i = self.take_type(kids, i, extra)
                out.append(got)
            else:
                i += 1
        return out

    def mentioned_types(self, node) -> list:
        """Every named type below ``node``, flat, as ``["t", type]`` mentions."""
        out: list = []
        kids = node.children
        i = 0
        while i < len(kids):
            if kids[i].type == "type_identifier":
                got, i = self.take_type(kids, i, out)
                out.append(["t", got])
                continue
            if kids[i].type != "type_parameters" and kids[i].child_count:
                out.extend(self.mentioned_types(kids[i]))
            i += 1
        return out

    def find_type(self, children: list, extra: list) -> list | None:
        """The declared type among a declaration's own children."""
        for i, child in enumerate(children):
            if child.type in _TYPE_STARTS:
                return self.take_type(children, i, extra)[0]
        return None

    def type_params(self, node) -> tuple[list[str], list]:
        names: list[str] = []
        ops: list = []
        for child in node.children:
            if child.type != "type_parameters":
                continue
            for param in child.children:
                if param.type != "type_parameter":
                    continue
                kids = param.children
                named = False
                i = 0
                while i < len(kids):
                    if kids[i].type in _TYPE_STARTS:
                        if not named:
                            names.append(self.text(kids[i]))
                            named = True
                            i += 1
                            continue
                        got, i = self.take_type(kids, i, ops)
                        ops.append(["t", got])
                        continue
                    i += 1
        return names, ops

    # --- scopes ---------------------------------------------------------------

    def declare(self, name: str) -> int:
        self.slots += 1
        if self.scopes and name != "_":
            self.scopes[-1][name] = self.slots
        return self.slots

    def name_ref(self, node, name: str | None = None) -> list:
        name = name or self.text(node)
        for scope in reversed(self.scopes):
            if name in scope:
                return ["lo", scope[name]]
        return ["id", name, self.line(node)]

    # --- expressions ----------------------------------------------------------

    def seq(self, children: list) -> list:
        """Expressions among ``children``, gluing selectors to what they follow."""
        out: list = []
        skip = 0
        before = None  # what the last of ``out`` was read from
        for at, child in enumerate(children):
            kind = child.type
            if at < skip:
                continue
            if kind == "relational_expression":
                got, skip = self.split_call(children, at)
                if got is not None:
                    out.append(got)
                    before = None
                    continue
            if kind in _SELECTORS:
                if out:
                    out[-1] = self.inside(out[-1], before, child)
                else:
                    out.extend(self.seq(child.children))
                continue
            if not child.is_named:
                continue
            got = self.expr(child)
            if got is not None:
                out.append(got)
                before = child
        return out

    def inside(self, base: list, node, selector) -> list:
        """Apply ``selector`` to ``base``, the outline of ``node``. After a closure
        the grammar leaves `() => a.b()` as `(() => a).b()`: it belongs to the body."""
        if node is not None and node.type == "function_expression" and base[0] == "fn" and base[3]:
            body = node.child_by_field_name("body")
            self.scopes.append(self.arrows.get(node.id, {}))
            base[3] = self.inside(base[3], body.named_children[-1], selector)
            self.scopes.pop()
            return base
        if node is not None and node.type == "assignment_expression" and base[0] in ("=", "s"):
            holder, at = (base, 2) if base[0] == "=" else (base[1], -1)
            if holder and holder[at]:
                holder[at] = self.inside(holder[at], node.named_children[-1], selector)
            return base
        return self.select(base, selector)

    def one(self, children: list) -> list | None:
        got = self.seq(children)
        if not got:
            return None
        return got[0] if len(got) == 1 else ["s", got]

    def select(self, base: list, node) -> list:
        kind = node.type
        if kind == "cascade_section":
            section: list = ["rv"]
            values: list = []
            after = False
            for child in node.children:
                if child.type == "cascade_selector":
                    names = [c for c in child.children if c.type == "identifier"]
                    if names:
                        section = ["m", section, self.text(names[0]), self.line(names[0])]
                    else:
                        section = ["ix", section, self.seq(child.children)]
                elif not after and child.type in _SELECTORS:
                    section = self.select(section, child)
                elif child.type.endswith("="):
                    after = True
                elif after:
                    values.append(child)
            sections = [section, *self.seq(values)]
            if base[0] == "cs":
                base[2].extend(sections)
                return base
            return ["cs", base, sections]
        if kind == "argument_part":
            targs: list = []
            args: list = []
            extra: list = []
            for child in node.children:
                if child.type == "type_arguments":
                    targs = self.type_args(child, extra)
                elif child.type == "arguments":
                    args = self.arguments(child)
            args.extend([None, op, 0] for op in extra)
            return ["c", base, targs, args, self.line(node)]
        for child in node.children:
            if child.type in _SELECTORS:
                base = self.select(base, child)
            elif child.type == "identifier":
                base = ["m", base, self.text(child), self.line(child)]
            elif child.type == "index_selector":
                base = ["ix", base, self.seq(child.children)]
            elif child.type == "type_arguments":
                mentions: list = []
                mentions.extend(["t", t] for t in self.type_args(child, mentions) if t)
                base = ["cs", base, mentions]
        return base

    def split_call(self, elements: list, at: int) -> tuple[list | None, int]:
        """The call that starts at ``elements[at]``, and where it ends.

        Among the elements of a list or of an argument list, `Foo<A, B>(x: 1)`
        parses as two comparisons, `Foo < A` and `B > (x: 1)`.
        """
        def parts(node) -> list:
            return [c for c in node.children if c.type not in ("comment", "documentation_comment")]

        head = parts(elements[at])
        if [c.type for c in head[-2:]] != ["relational_operator", "identifier"] or self.text(head[-2]) != "<":
            return None, 0
        targs = [["", self.text(head[-1]), [], self.line(head[-1])]]
        for i in range(at + 1, len(elements)):
            node = elements[i]
            if node.type in (",", "comment", "documentation_comment"):
                continue
            if node.type == "identifier":
                targs.append(["", self.text(node), [], self.line(node)])
                continue
            tail = parts(node) if node.type == "relational_expression" else []
            if ([c.type for c in tail[:2]] != ["identifier", "relational_operator"] or self.text(tail[1]) != ">"
                    or len(tail) < 3 or tail[2].type not in ("record_literal", "parenthesized_expression")):
                break
            targs.append(["", self.text(tail[0]), [], self.line(tail[0])])
            got = ["c", self.one(head[:-2]), targs, self.fields(tail[2]), self.line(tail[0])]
            for child in tail[3:]:
                if child.type in _SELECTORS:
                    got = self.select(got, child)
            return got, i + 1
        return None, 0

    def fields(self, node) -> list:
        """The parenthesized ``node``, a record or a single value, as ``arguments`` gives them."""
        groups = [c.children for c in node.children if c.type == "record_field"] or [node.children]
        out: list = []
        for group in groups:
            label = next((c for c in group if c.type == "label"), None)
            value = self.one([c for c in group if c.type != "label"])
            if value is not None or label is not None:
                out.append([self.text(label).rstrip(": \n") if label is not None else None, value,
                            self.line(group[0])])
        return out

    def arguments(self, node) -> list:
        out: list = []
        values = [c.children[-1] if c.type in ("argument", "named_argument") and c.children else c
                  for c in node.children]
        skip = 0
        for at, child in enumerate(node.children):
            if at < skip:
                continue
            if values[at].type == "relational_expression":
                got, skip = self.split_call(values, at)
                if got is not None:
                    name = child.children[0] if child.type == "named_argument" else None
                    out.append([self.text(name).rstrip(": \n") if name is not None else None, got, self.line(child)])
                    continue
            if child.type == "named_argument":
                label = None
                rest = []
                for part in child.children:
                    if part.type == "label":
                        label = self.text(part).rstrip(": \n")
                    else:
                        rest.append(part)
                out.append([label, self.one(rest), self.line(child)])
            elif child.type == "argument":
                out.append([None, self.one(child.children), 0])
            elif child.type == "ERROR":
                out.extend([None, e, 0] for e in self.seq(child.children))
        return out

    def block(self, children: list) -> list:
        self.scopes.append({})
        try:
            return self.seq(children)
        finally:
            self.scopes.pop()

    def expr(self, node) -> list | None:
        kind = node.type
        if kind in _TEST_SCOPES:
            before = self.tests, self.casts
            got = self.plain(node)
            # `x as B;` proves its point for what follows the statement.
            ends = self.tests != before[0] or self.casts != before[1] and kind not in _PLAIN_STATEMENTS
            return ["sc", got] if got and ends else got
        return self.plain(node)

    def plain(self, node) -> list | None:
        kind = node.type
        if kind in _BINARY:
            got = self.loose_conditional(node)
            if got:
                return got
        handler = getattr(self, "x_" + kind, None)
        if handler is not None:
            return handler(node)
        core = _LITERALS.get(kind)
        if core:
            return ["x", core, [], []]
        if not node.child_count:
            return None
        return self.one(node.children)

    def x_identifier(self, node):
        return self.name_ref(node)

    x_identifier_dollar_escaped = x_identifier

    def x_type_identifier(self, node):
        return ["t", ["", self.text(node), [], self.line(node)]]

    def x_this(self, node):
        return ["th"]

    def x_super(self, node):
        return ["su"]

    def x_comment(self, node):
        return None

    x_documentation_comment = x_label = x_comment

    def x_string_literal(self, node):
        return ["x", "String", [], self.seq(node.children)]

    def _collection(self, node, core: str):
        targs: list = []
        extra: list = []
        rest = []
        for child in node.children:
            if child.type == "type_arguments":
                targs = self.type_args(child, extra)
            else:
                rest.append(child)
        items = self.seq(rest)
        if core == "Set" and (len(targs) == 2 or any(c.type == "pair" for c in rest)):
            core = "Map"
        return ["x", core, targs, extra + items]

    def x_list_literal(self, node):
        return self._collection(node, "List")

    def x_set_or_map_literal(self, node):
        return self._collection(node, "Set")

    def x_pair(self, node):
        return ["s", self.seq(node.children)]

    x_spread_element = x_pair

    def x_record_literal(self, node):
        fields = self.fields(node)
        return ["rec", self.record_name([label or "" for label, _, _ in fields]), [value for _, value, _ in fields]]

    def x_assignment_expression(self, node):
        kids = [c for c in node.children if c.type not in ("comment", "documentation_comment")]
        at = next((i for i, c in enumerate(kids) if c.type == "="), 0)
        target = self.one(kids[:at]) if at else None
        if target is None or target[0] not in ("lo", "id"):
            return self.one(kids)
        return ["=", target, self.one(kids[at + 1:])]

    def x_await_expression(self, node):
        inner = self.one(node.children)
        return ["aw", inner] if inner else None

    def loose_conditional(self, node) -> list | None:
        """`a || b ? c : d`, which parses as `a || (b ? c : d)`, put right."""
        left = []
        while node.type in _BINARY and node.children:
            left.append((node.type, node.children[:-1]))
            node = node.children[-1]
        if node.type != "conditional_expression":
            return None
        whole = self.x_conditional_expression(node)
        for kind, kids in reversed(left):
            held = [*self.seq(kids), *whole[1]]
            whole[1] = [["or", held]] if kind == "logical_or_expression" else held
        return whole

    def x_conditional_expression(self, node):
        parts: list[list] = [[], [], []]
        at = 0
        for child in node.children:
            if child.type in ("?", ":"):
                at = min(at + 1, 2)
            else:
                parts[at].append(child)
        return ["if", self.seq(parts[0]), self.one(parts[1]), self.one(parts[2])]

    def x_if_null_expression(self, node):
        first = [c for i, c in enumerate(node.children) if node.field_name_for_child(i) == "first"]
        rest = [c for i, c in enumerate(node.children) if node.field_name_for_child(i) == "second"]
        return ["if", [], self.one(first), self.one(rest)]

    def _typed(self, node, wrapper: str, tag: str):
        value = [c for c in node.children if c.type != wrapper]
        base = self.one(value)
        for child in node.children:
            if child.type == wrapper:
                extra: list = []
                got = self.find_type(child.children, extra)
                if got:
                    base = [tag, base, got]
                    self.casts += tag == "as"
                    self.tests += tag == "is"
                    if tag == "is":
                        base.append(any(c.type == "is_operator" and c.child_count > 1 for c in child.children))
                if extra:
                    base = ["cs", base, extra]
        return base

    def x_type_cast_expression(self, node):
        return self._typed(node, "type_cast", "as")

    def x_type_test_expression(self, node):
        return self._typed(node, "type_test", "is")

    def x_logical_or_expression(self, node):
        return ["or", self.seq(node.children)]

    def x_unary_expression(self, node):
        value = self.one(node.children)
        negated = bool(node.children) and self.text(node.children[0]) == "!"
        return ["not", value] if negated and value else value

    def _creation(self, node):
        kids = node.children
        extra: list = []
        made = None
        ctor = None
        args: list = []
        i = 0
        while i < len(kids):
            kind = kids[i].type
            if kind == "type_identifier" and made is None:
                made, i = self.take_type(kids, i, extra)
                continue
            if kind == "identifier":
                ctor = self.text(kids[i])
            elif kind == "arguments":
                args = self.arguments(kids[i])
            i += 1
        if made is None:
            return self.one(kids)
        args.extend([None, op, 0] for op in extra)
        return ["n", made, ctor, args, self.line(node)]

    x_const_object_expression = x_new_expression = x_constructor_invocation = _creation

    def x_relational_expression(self, node):
        # `b.read<Foo>(q)!.d` after `await` parses as the comparison
        # `(b.read < Foo) > (q)!.d`. A comparison never has that shape.
        kids = [c for c in node.children if c.type not in ("comment", "documentation_comment")]
        inner = kids[0] if kids else None
        if (inner is not None and inner.type == "relational_expression" and len(kids) > 2
                and self.text(kids[1]) == ">" and kids[2].type in ("parenthesized_expression", "record_literal")):
            low = inner.children
            at = next((i for i, c in enumerate(low) if c.type == "relational_operator"), 0)
            if at and self.text(low[at]) == "<" and [c.type for c in low[at + 1:]] == ["identifier"]:
                callee = self.one(low[:at])
                waits = False
                if callee and callee[0] == "aw":
                    waits = True
                    callee = callee[1]
                targ = ["", self.text(low[-1]), [], self.line(low[-1])]
                args = self.fields(kids[2])
                got = ["c", callee, [targ], args, self.line(low[-1])]
                rest = kids[3:]
                if waits and not rest:
                    return ["aw", got]
                for child in rest:
                    if child.type in _SELECTORS:
                        got = self.select(got, child)
                return ["aw", got] if waits else got
        return ["s", self.seq(node.children)]

    def x_block(self, node):
        return ["s", self.block(node.children)]

    x_switch_statement_default = x_block

    def x_function_expression(self, node):
        return self.closure(node.child_by_field_name("parameters"), node.child_by_field_name("body"), node.id)

    def x_local_function_declaration(self, node):
        lambda_node = node.children[0] if node.children else None
        signature = lambda_node.child_by_field_name("parameters") if lambda_node else None
        name = signature.child_by_field_name("name") if signature else None
        if lambda_node is None or signature is None or name is None:
            return self.one(node.children)
        slot = self.declare(self.text(name))
        return ["d", slot, None, self.closure(signature, lambda_node.child_by_field_name("body"))]

    def closure(self, signature, body, key: int = 0) -> list:
        self.scopes.append({})
        try:
            ops: list = []
            returns = None
            params: list = []
            if signature is not None:
                holder = signature
                if signature.type == "function_signature":
                    returns = self.find_type(signature.children, ops)
                    if returns:
                        ops.append(["t", returns])
                    holder = next((c for c in signature.children if c.type == "formal_parameter_list"), None)
                if holder is not None:
                    params = self.parameters(holder, ops)
            value = self.body(body, ops)
            return ["fn", params, ops, value, returns]
        finally:
            self.arrows[key] = self.scopes.pop()

    def body(self, node, ops: list) -> list | None:
        """Append a function body's statements to ``ops``; return an arrow's value."""
        if node is None:
            return None
        arrow = any(c.type == "=>" for c in node.children)
        got = self.seq(node.children)
        if arrow and len(got) == 1:
            return got[0]
        ops.extend(got)
        return None

    def parameters(self, node, ops: list) -> list:
        """Declare a parameter list in the current scope: ``[name, slot, type, named]`` rows."""
        out: list = []
        rest: list = []
        for child in node.children:
            if child.type == "optional_formal_parameters":
                named = any(c.type == "{" for c in child.children)
                out.extend([*row[:3], named] for row in self.parameters(child, ops))
            elif child.type == "formal_parameter":
                row = self.parameter(child, ops)
                if row:
                    out.append(row)
            elif child.is_named:
                rest.append(child)
        ops.extend(self.seq(rest))
        return out

    def parameter(self, node, ops: list) -> list | None:
        kids = node.children
        forwarded = next((c for c in kids if c.type in ("constructor_param", "super_formal_parameter")), None)
        if forwarded is not None:
            name = next((c for c in reversed(forwarded.children) if c.type == "identifier"), None)
            if name is None:
                return None
            declared = self.find_type(forwarded.children, ops)
            if declared:
                ops.append(["t", declared])
            text = self.text(name)
            slot = self.declare(text)
            if forwarded.type == "constructor_param":
                ops.append(["d", slot, declared, ["m", ["th"], text, self.line(name)]])
            return [text, slot, declared, False]
        for child in kids:
            if child.type == "annotation":
                ops.append(self.annotation(child))
        name = node.child_by_field_name("name") or next(
            (c for c in reversed(kids) if c.type == "identifier"), None)
        if name is None:
            return None
        declared = self.find_type(kids, ops)
        if declared:
            ops.append(["t", declared])
        text = self.text(name)
        return [text, self.declare(text), declared, False]

    def annotation(self, node) -> list:
        kids = [c for c in node.children if c.type != "@"]
        got = self.seq([c for c in kids if c.type != "arguments"])
        base = got[0] if got else ["s", []]
        for extra in got[1:]:
            if extra[0] == "id":
                base = ["m", base, extra[1], extra[2]]
        for child in kids:
            if child.type == "arguments":
                base = ["c", base, [], self.arguments(child), self.line(node)]
        return base

    x_annotation = annotation

    # --- statements that bind names -------------------------------------------

    def x_initialized_variable_definition(self, node):
        ops: list = []
        kids = node.children
        declared = self.find_type(kids, ops)
        if declared:
            ops.append(["t", declared])
        at = next((i for i in range(len(kids)) if node.field_name_for_child(i) == "name"), None)
        if at is None:
            return self.one(kids)
        end = next((i for i in range(at, len(kids)) if kids[i].type == ","), len(kids))
        # The initializer cannot see the variable it initializes.
        value = self.one(kids[at + 1:end])
        ops.append(["d", self.declare(self.text(kids[at])), declared, value])
        for child in kids[end:]:
            if child.type == "initialized_identifier":
                ops.append(self.variable(child, declared))
        return ops[0] if len(ops) == 1 else ["s", ops]

    def variable(self, node, declared) -> list:
        value = self.one(node.children[1:])
        return ["d", self.declare(self.text(node.children[0])), declared, value]

    def x_pattern_variable_declaration(self, node):
        kids = node.children
        at = next((i for i, c in enumerate(kids) if c.type == "="), len(kids))
        value = self.one(kids[at + 1:])
        pattern = next((c for c in kids[:at] if c.type.endswith("_pattern")), None)
        if pattern is None:
            return value
        return ["pa", self.pattern(pattern, True), value]

    def x_for_statement(self, node):
        self.scopes.append({})
        try:
            return ["s", self.seq(node.children)]
        finally:
            self.scopes.pop()

    x_for_element = x_for_statement

    def x_for_loop_parts(self, node):
        kids = node.children
        at = next((i for i, c in enumerate(kids) if c.type == "in"), None)
        if at is None:
            return self.one(kids)
        source = self.one(kids[at + 1:])
        head = kids[:at]
        pattern = next((c for c in head if c.type.endswith("_pattern")), None)
        if pattern is not None:
            return ["pi", self.pattern(pattern, True), source]
        ops: list = []
        declared = self.find_type(head, ops)
        name = next((c for c in reversed(head) if c.type == "identifier"), None)
        if declared:
            ops.append(["t", declared])
        if name is None:
            return source
        if len([c for c in head if c.is_named]) == 1:  # `for (x in xs)` assigns
            return ["s", [self.name_ref(name), source]]
        ops.append(["it", self.declare(self.text(name)), declared, source])
        return ops[0] if len(ops) == 1 else ["s", ops]

    def x_do_statement(self, node):
        # The body runs before anything after it, so its tests outlive it, unless
        # a jump can skip them.
        before = self.tests
        got: list = []
        for child in node.children:
            got.extend(self.block(child.children) if child.type == "block" else self.seq([child]))
        jumps = self.descend(node, {"break_statement", "continue_statement"})
        return ["sc", ["s", got]] if jumps and self.tests != before else ["s", got]

    def x_try_statement(self, node):
        out: list = []
        caught = None
        kids = node.children
        i = 0
        params = None
        while i < len(kids):
            child = kids[i]
            if child.type == "on":
                params = None
                caught, i = self.take_type(kids, i + 1, out)
                if caught:
                    out.append(["t", caught])
                continue
            if child.type == "catch_clause":
                params = [c for p in child.children if p.type == "catch_parameters"
                          for c in p.children if c.type == "identifier"]
            elif child.type == "block":
                self.scopes.append({})
                for n, name in enumerate(params or ()):
                    out.append(["d", self.declare(self.text(name)), caught if n == 0 else None, None])
                out.extend(self.seq(child.children))
                self.scopes.pop()
                params = caught = None
            elif child.is_named:
                out.extend(self.seq([child]))
            i += 1
        return ["s", out]

    def x_if_statement(self, node):
        self.scopes.append({})
        try:
            kids = [c for c in node.children if c.type not in ("comment", "documentation_comment")]
            close = next((i for i, c in enumerate(kids) if c.type == ")"), None)
            if close is None:
                return ["s", self.matching(kids, None)]
            other = next((i for i in range(close, len(kids)) if kids[i].type == "else"), len(kids))
            condition = self.matching(kids[:close], None)
            then = kids[close + 1:other]
            rest = kids[other + 1:]
            return ["br", condition, self.seq(then), self.seq(rest), bool(then) and self.leaves(then[-1]),
                    bool(rest) and self.leaves(rest[-1])]
        finally:
            self.scopes.pop()

    x_if_element = x_if_statement

    @staticmethod
    def leaves(node) -> bool:
        """Whether control never reaches what follows ``node``."""
        while node.type in ("block", "expression_statement"):
            named = [c for c in node.children if c.is_named and c.type != "comment"]
            if not named:
                return False
            node = named[-1]
        if node.type == "try_statement":
            blocks = [c for c in node.children if c.type == "block"]
            last = next((c for c in node.children if c.type == "finally_clause"), None)
            return (all(_FileExtractor.leaves(b) for b in blocks) and bool(blocks)
                    or last is not None and _FileExtractor.leaves(last.children[-1]))
        return node.type in ("return_statement", "throw_expression", "break_statement", "continue_statement")

    def matching(self, children: list, subject) -> list:
        """Expressions among ``children``, binding each pattern against the
        expression before it, or against ``subject``."""
        out: list = []
        run: list = []
        for child in children:
            if child.type.endswith("_pattern"):
                before = self.seq(run)
                run = []
                out.extend(before)
                source = subject if subject is not None else (["nv", before[-1]] if before else None)
                out.append(["pa", self.pattern(child, False), source])
            elif child.type in _SELECTORS:
                run.append(child)
            else:
                out.extend(self.seq(run))
                run = [child]
        out.extend(self.seq(run))
        return out

    def _switch(self, node):
        condition = node.child_by_field_name("condition")
        subject = self.one([condition]) if condition is not None else None
        out = [subject] if subject else []
        quiet = ["nv", subject] if subject else None
        cases = self.descend(node, {"switch_statement_case", "switch_statement_default", "switch_expression_case"})
        arms = []
        for case in cases:
            self.scopes.append({})
            got = self.matching(case.children, quiet)
            self.scopes.pop()
            value = got.pop() if case.type == "switch_expression_case" and got else None
            if got or value:
                arms.append((got, value))
        # Each arm's tests end with it; the value is that of the first arm with one.
        chain: list | None = None
        for got, value in reversed(arms):
            chain = ["if", [], ["if", got, value, None], chain]
        return ["if", out, chain, None]

    x_switch_statement = x_switch_expression = _switch

    def pattern(self, node, binds: bool) -> list:
        kind = node.type
        kids = node.children
        if kind == "variable_pattern":
            extra: list = []
            declared = self.find_type(kids, extra)
            name = next((c for c in reversed(kids) if c.type == "identifier"), None)
            return ["v", self.declare(self.text(name)) if name is not None else 0, declared]
        if kind == "constant_pattern":
            named = [c for c in kids if c.is_named]
            if binds and len(named) == 1 and named[0].type == "identifier":
                return ["v", self.declare(self.text(named[0])), None]
            return ["k", self.one(kids)]
        if kind == "qualified":
            return ["k", self.x_qualified(node)]
        if kind in ("object_pattern", "record_pattern"):
            extra = []
            declared = None
            at = 0
            if kind == "object_pattern":
                declared, at = self.take_type(kids, 0, extra)
            fields: list = []
            label = None
            colon = False
            for child in kids[at:]:
                if child.type == ",":
                    label, colon = None, False
                elif child.type == ":":
                    colon = True
                elif child.type == "relational_operator" and label:  # `x: > 3`
                    fields.append([label, ["l", []], self.line(child)])
                    label = None
                elif child.type == "identifier":
                    label = self.text(child)
                elif child.type.endswith("_pattern"):
                    inner = self.pattern(child, binds)
                    if label is None and colon:
                        # `:final x` / `:x` names the field after the variable.
                        names = [c for c in self.descend(child, {"identifier"})]
                        label = self.text(names[-1]) if names else None
                        if inner[0] == "k" and kind == "object_pattern" and names:
                            inner = ["v", self.declare(self.text(names[-1])), None]
                    fields.append([label, inner, self.line(child)])
                    label = None
            return ["o", declared, fields]
        return ["l", [self.pattern(c, binds) for c in kids
                      if c.type.endswith("_pattern") or c.type == "qualified"]]

    def x_qualified(self, node):
        """``X.b`` or ``p.X.b`` in a constant pattern."""
        got = None
        for child in node.children:
            if child.type in ("type_identifier", "identifier"):
                got = (self.name_ref(child) if got is None
                       else ["m", got, self.text(child), self.line(child)])
        return got

    # --- declarations ---------------------------------------------------------

    def run(self) -> dict:
        kids = self.root.children
        units = self.units(kids)
        self.directives(kids)
        names: list[str] = []
        for unit in units:
            names.extend(self.unit_names(unit))
        groups = self.groups(0, names)
        for unit in units:
            self.top_level(unit, groups)
        match = _BARE_LIBRARY_RE.search(self.source)
        if match:
            row = self.source.count(b"\n", 0, match.start()) + match[0].count(b"\n")
            self.attach_doc(0, self.doc_above(row))
        out = {"nodes": self.nodes, "edges": self.edges, "dart_facts": self.facts}
        line = self.swallowed() if self.root.has_error else 0
        if line:
            out["parse_errors"] = {"first_error_line": line, "multiline_error": True}
        return out

    def swallowed(self) -> int:
        """The line of the first declaration a syntax error kept out, or 0."""
        known = {n["label"].strip(".()") for n in self.nodes}
        text = self.source.decode("utf-8", errors="replace")
        for match in _VISIBLE_DECLARATION_RE.finditer(text):
            if (match[1] or match[2]) in known:
                continue
            row = text.count("\n", 0, match.start())
            if not match[0].startswith(" ") or self.in_type(row):
                return row + 1
        return 0

    def in_type(self, row: int) -> bool:
        """Whether the declaration around an indented ``row`` is a type. In a
        function's body, what looks like a method is a local function."""
        for line in reversed(self.lines[:row]):
            if line[:1].isalpha() or line.startswith(("_", "$")):
                return bool(_TYPE_HEADER_RE.match(line))
        return True

    def units(self, children: list) -> list[list]:
        """Split a flat child list into declarations.

        The grammar leaves a declaration's annotations, its signature, its body
        and (at top level) every token of a variable as siblings.
        """
        out: list[list] = []
        current: list = []
        for child in children:
            kind = child.type
            if kind in ("comment", "documentation_comment", "{", "}", ","):
                if kind == "," and current:
                    out.append(current)
                    current = []
                continue
            if kind == "ERROR":
                if current:
                    out.append(current)
                    current = []
                out.extend(self.units(child.children))
                continue
            if current and kind not in ("function_body", ";") and self.closed(current[-1]):
                out.append(current)
                current = []
            if kind == ";" and not current:
                continue
            current.append(child)
            if kind in ("function_body", ";"):
                out.append(current)
                current = []
        if current:
            out.append(current)
        return out

    @staticmethod
    def closed(node) -> bool:
        """True when nothing but a body or `;` may follow ``node`` in its unit."""
        return (node.type in _TYPE_DECLS or node.type in _SIGNATURES or node.type in _VARIABLE_LISTS
                or node.type in ("method_signature", "declaration", "type_alias", "enum_constant",
                                 "library_name", "import_or_export", "part_directive", "part_of_directive"))

    def unit_names(self, unit: list) -> list[str]:
        out: list[str] = []
        for node in unit:
            kind = node.type
            if kind in _TYPE_DECLS or kind in ("function_signature", "getter_signature",
                                               "setter_signature", "type_alias"):
                name = self.declared_name(node)
                if name:
                    out.append(name)
            elif kind in _VARIABLE_LISTS:
                out.extend(self.text(v.children[0]) for v in node.named_children if v.children)
        return out

    def declared_name(self, node) -> str | None:
        name = node.child_by_field_name("name")
        if name is not None:
            return self.text(name)
        if node.type == "extension_declaration":
            return None
        if node.type == "type_alias":
            kids = node.children
            old = [i for i, c in enumerate(kids) if c.type == "formal_parameter_list"]
            stop = old[0] if old else next((i for i, c in enumerate(kids) if c.type in ("=", "type_parameters")), 0)
            names = [c for c in kids[:stop] if c.type == "type_identifier"]
            return self.text(names[-1]) if names else None
        for child in node.children:
            if child.type == "mixin_application_class":
                return self.declared_name(child)
            if child.type == "identifier":
                return self.text(child)
        return None

    def directives(self, children: list) -> None:
        for node in children:
            kind = node.type
            if kind == "ERROR":
                self.directives(node.children)
            elif kind == "library_name":
                names = self.descend(node, {"dotted_identifier_list"})
                self.facts["library"] = self.text(names[0]).replace(" ", "") if names else None
                self.attach_doc(0, self.doc_above(node.start_point[0]))
            elif kind == "import_or_export":
                self.import_(node)
            elif kind in ("part_directive", "part_of_directive"):
                uris = [self.text(u).strip().strip("r").strip("'\"") for u in self.descend(node, {"uri"})]
                if kind == "part_directive":
                    self.facts["parts"].extend([u, self.line(node)] for u in uris)
                elif uris:
                    self.facts["part_of"] = [uris[0], self.line(node)]
                else:
                    names = self.descend(node, {"dotted_identifier_list"})
                    if names:
                        self.facts["part_of"] = [self.text(names[0]).replace(" ", ""), self.line(node)]

    def import_(self, node) -> None:
        uris = [self.text(u).strip("'\"") for u in self.descend(node, {"string_literal"})]
        if not uris:
            return
        exports = bool(self.descend(node, {"export"}))
        prefix = None
        for spec in self.descend(node, {"import_specification"}):
            prefix = next((self.text(c) for c in spec.children if c.type == "identifier"), None)
        combinators: list = []
        for comb in self.descend(node, {"combinator"}):
            combinators.append([comb.children[0].type,
                                [self.text(c) for c in comb.children if c.type == "identifier"]])
        self.facts["imports"].append([exports, uris, prefix, combinators, self.line(node)])

    def begin(self) -> None:
        self.scopes = [{}]
        self.arrows = {}
        self.slots = 0

    def end(self, decl: int, owner: int, static: bool, tparams: list[str], ops: list, value=None) -> int:
        """Record what one declaration's code mentions; returns its position."""
        self.scopes = []
        if not ops and value is None:
            return -1
        self.bodies.append([decl, owner, static, tparams, ops, value])
        return len(self.bodies) - 1

    def top_level(self, unit: list, groups) -> None:
        annotations = [c for c in unit if c.type == "annotation"]
        body = next((c for c in unit if c.type == "function_body"), None)
        for node in unit:
            kind = node.type
            if kind in _TYPE_DECLS:
                self.type_decl(node, unit[0], annotations, groups)
            elif kind == "type_alias":
                self.alias(node, unit[0], annotations, groups)
            elif kind in ("function_signature", "getter_signature", "setter_signature"):
                self.function(node, unit[0], annotations, body, groups)
            elif kind in _VARIABLE_LISTS:
                self.begin()
                extra: list = []
                declared = self.find_type(unit, extra)
                self.scopes = []
                for var in node.named_children:
                    if not var.children or var.children[0].type != "identifier":
                        continue
                    name = self.text(var.children[0])
                    index = self.node(0, "contains", name, name, self.line(var), groups)
                    self.attach_doc(index, self.doc_for(unit[0], var))
                    self.begin()
                    ops = [*extra, *(self.annotation(a) for a in annotations)]
                    if declared:
                        ops.append(["t", declared])
                    at = self.end(-1, index, True, [], ops, self.one(var.children[1:]))
                    self.decls.append({"n": name, "k": "var", "i": index, "t": declared, "b": at})

    def alias_names(self, annotations: list, name: str, function: bool) -> list[str]:
        """The provider names riverpod's generator derives from ``name``."""
        if not any((n := a.child_by_field_name("name")) is not None
                   and self.text(n).lower() == "riverpod" for a in annotations):
            return []
        lower = name[:1].lower() + name[1:]
        names = [f"{lower}Provider"]
        if not function and lower.endswith("Notifier") and lower != "Notifier":
            names.append(f"{lower[:-len('Notifier')]}Provider")
        return names

    def function(self, node, first, annotations, body, groups) -> None:
        name = self.declared_name(node)
        if not name:
            return
        known = next((d for d in self.decls if d["n"] == name and d["k"] == "func"), None)
        accessor = node.type != "function_signature"
        if known is not None and accessor:
            index = known["i"]
        else:
            index = self.node(0, "contains", name, name if accessor else f"{name}()", self.line(node), groups)
        self.attach_doc(index, self.doc_for(first, node))
        returns, tparams, at, params = self.callable(node, body, annotations, -1, index, True)
        if known is None:
            self.decls.append({"n": name, "k": "func", "i": index, "t": returns, "b": at, "tp": tparams, "p": params,
                               "g": accessor, "alias": self.alias_names(annotations, name, True)})
        elif node.type == "getter_signature":
            known["t"], known["b"] = returns, at

    @staticmethod
    def signature(rows: list) -> list:
        """What a caller needs of a parameter list: ``[name if named, type, field]``."""
        return [[row[0] if row[3] else None, row[2], None if row[2] else row[0]] for row in rows]

    def callable(self, signature, body, annotations, decl: int, index: int, static: bool):
        self.begin()
        ops = [self.annotation(a) for a in annotations]
        tparams, bounds = self.type_params(signature)
        ops.extend(bounds)
        returns = None
        if not signature.type.endswith("constructor_signature"):
            returns = self.find_type(signature.children, ops)
            if returns:
                ops.append(["t", returns])
        else:  # `factory A.f() = _B;`
            at = next((i for i, c in enumerate(signature.children) if c.type == "="), None)
            if at is not None:
                target = self.find_type(signature.children[at + 1:], ops)
                if target:
                    ops.append(["t", target])
        rows: list = []
        for params in (c for c in signature.children if c.type == "formal_parameter_list"):
            rows = self.parameters(params, ops)
            ops.extend(["d", row[1], row[2], None] for row in rows if row[2])
        value = self.body(body, ops)
        return returns, tparams, self.end(decl, index, static, tparams, ops, value), self.signature(rows)

    def alias(self, node, first, annotations, groups) -> None:
        name = self.declared_name(node)
        if not name:
            return
        index = self.node(0, "contains", name, name, self.line(node), groups)
        self.attach_doc(index, self.doc_for(first, node))
        self.begin()
        ops = [self.annotation(a) for a in annotations]
        kids = node.children
        at = next((i for i, c in enumerate(kids) if c.type == "="), None)
        target = None
        if at is not None:
            target = self.find_type(kids[at + 1:], ops)
            if target:
                ops.append(["t", target])
        else:
            returns = self.find_type(kids[:-2], ops)
            if returns and returns[1] != name:
                ops.append(["t", returns])
            for child in kids:
                if child.type == "formal_parameter_list":
                    self.parameters(child, ops)
        tparams, bounds = self.type_params(node)
        self.end(-1, index, True, tparams, ops + bounds)
        self.decls.append({"n": name, "k": "alias", "i": index, "t": target, "tp": tparams})

    def type_decl(self, node, first, annotations, groups) -> None:
        holder = node
        for child in node.children:
            if child.type == "mixin_application_class":
                holder = child
        name = self.declared_name(node)
        # The class node starts at its annotations.
        annotations = [*annotations, *(c for c in node.children if c.type == "annotation")]
        head = next((c for c in node.children if c.type != "annotation"), node)
        line = self.line(head)
        extra: list = []
        sup, mixes, implements, on = None, [], [], []
        section = None
        kids = holder.children
        body = None
        i = 0
        while i < len(kids):
            child = kids[i]
            kind = child.type
            if kind == "superclass":
                sup = self.find_type(child.children, extra)
                for sub in child.children:
                    if sub.type == "mixins":
                        mixes.extend(self.type_args(sub, extra))
            elif kind == "mixin_application":
                sup = self.find_type(child.children, extra)
                for sub in child.children:
                    if sub.type == "mixins":
                        mixes.extend(self.type_args(sub, extra))
                    elif sub.type == "interfaces":
                        implements.extend(self.type_args(sub, extra))
            elif kind == "mixins":
                mixes.extend(self.type_args(child, extra))
            elif kind == "interfaces":
                implements.extend(self.type_args(child, extra))
            elif kind == "on":
                section = "on"
            elif section == "on" and kind in _TYPE_STARTS:
                got, i = self.take_type(kids, i, extra)
                on.append(got)
                continue
            elif kind.endswith("_body"):
                body = child
            i += 1
        if name is None:
            if not on or on[0] is None:
                return
            label = f"extension on {on[0][1]}"
            index = self.node(0, "contains", f"{label} L{line}", label, line, groups)
        else:
            index = self.node(0, "contains", name, name, line, groups)
        self.attach_doc(index, self.doc_for(first, head))
        self.begin()
        ops = [*extra, *(self.annotation(a) for a in annotations)]
        tparams, bounds = self.type_params(holder)
        at = len(self.decls)
        self.end(at, index, True, tparams, ops + bounds)
        decl: dict = {
            "n": name or "", "k": _TYPE_DECLS[node.type], "i": index, "tp": tparams, "sup": sup,
            "mix": [m for m in mixes if m], "imp": [m for m in implements if m],
            "on": [o for o in on if o], "l": line, "m": {}, "c": {}, "ov": [],
            "alias": self.alias_names(annotations, name or "", False),
        }
        self.decls.append(decl)
        for rep in node.children:
            if rep.type == "representation_declaration":
                field = rep.child_by_field_name("name")
                declared = self.find_type(rep.children, [])
                if field is not None:
                    decl["m"][self.text(field)] = ["f", -1, declared, False, -1]
                    self.begin()
                    self.end(at, index, True, tparams, [["t", declared]] if declared else [])
        if body is not None:
            self.members(self.units(body.children), decl, at)

    def members(self, units: list[list], decl: dict, at: int) -> None:
        owner = decl["i"]
        flat: list[tuple[list, Any, list]] = []
        names: list[str] = []
        ctor_docs: dict[str, dict] = {}
        for unit in units:
            annotations = [c for c in unit if c.type == "annotation"]
            for child in unit:
                if child.type in ("method_signature", "declaration"):
                    inner = next((c for c in child.children if c.type in _SIGNATURES), None)
                    flat.append((unit, inner if inner is not None else child, annotations))
                    if inner is None:
                        for lst in child.children:
                            if lst.type in _VARIABLE_LISTS:
                                names.extend(self.text(v.children[0]) for v in lst.named_children if v.children)
                    elif inner.type.endswith("constructor_signature"):
                        ctor = self.ctor_name(inner)
                        if ctor:
                            names.append(ctor)
                        self.param_docs(inner, ctor_docs)
                    else:
                        names.append(self.member_name(inner))
                elif child.type == "enum_constant":
                    flat.append((unit, child, annotations))
                    names.append(self.declared_name(child) or "")
        groups = self.groups(owner, [n for n in names if n])
        members, ctors = decl["m"], decl["c"]
        overrides = decl["ov"]
        for unit, node, annotations in flat:
            body = next((c for c in unit if c.type == "function_body"), None)
            holder = next((c for c in unit if c.type in ("method_signature", "declaration")), node)
            doc = self.doc_for(unit[0], holder)
            static = any(c.type == "static" for c in holder.children)
            kind = node.type
            if kind == "enum_constant":
                name = self.declared_name(node) or ""
                index = self.node(owner, "contains", name, name, self.line(node), groups)
                own = [c for c in node.children if c.type == "annotation"]
                self.attach_doc(index, self.doc_for(own[0], node) if own else doc)
                self.begin()
                ops = [self.annotation(a) for a in own]
                rest = [c for c in node.children if c.type not in ("annotation", "identifier")]
                for part in rest:
                    if part.type == "argument_part":
                        ops.append(self.select(["s", []], part))
                self.end(at, index, True, decl["tp"], ops)
                members[name] = ["e", index, ["", decl["n"], [], self.line(node)], True, -1]
            elif kind == "declaration":
                self.field_decl(node, unit, annotations, decl, at, groups, doc, static, ctor_docs)
            elif kind.endswith("constructor_signature"):
                ctor = self.ctor_name(node)
                index = owner
                if ctor:
                    index = self.node(owner, "method", ctor, f".{ctor}()", self.line(node), groups)
                self.attach_doc(index, doc)
                self.begin()
                extra = [c for c in holder.children if c.type in ("initializers", "redirection")]
                ctors[ctor or ""] = [index, self.constructor(node, extra, body, annotations, decl, at, index)]
            else:
                name = self.member_name(node)
                known = members.get(name)
                accessor = kind in ("getter_signature", "setter_signature")
                if known is not None and accessor and known[1] >= 0:
                    index = known[1]
                else:
                    label = f".{name}" if accessor else f".{name}()"
                    index = self.node(owner, "method", name, label, self.line(node), groups)
                self.attach_doc(index, doc)
                if self.is_override(annotations):
                    overrides.append(name)
                returns, tparams, where, params = self.callable(node, body, annotations, at, index, static)
                self.bodies_tparams(where, decl["tp"])
                if known is None or kind == "getter_signature":
                    members[name] = ["g" if accessor else "m", index, returns, static, where, tparams, params]

    def is_override(self, annotations: list) -> bool:
        return any("".join(self.text(a).split()) == "@override" for a in annotations)

    def bodies_tparams(self, where: int, outer: list[str]) -> None:
        if where >= 0 and outer:
            self.bodies[where][3] = [*self.bodies[where][3], *outer]

    def member_name(self, node) -> str:
        if node.type == "operator_signature":
            kids = [c for c in node.children if c.type == "binary_operator" or c.type not in _TYPE_STARTS]
            for i, child in enumerate(kids):
                if child.type == "operator" and i + 1 < len(kids):
                    end = next((c for c in kids[i + 1:] if c.type == "formal_parameter_list"), None)
                    stop = end.start_byte if end is not None else kids[i + 1].end_byte
                    raw = self.source[kids[i + 1].start_byte:stop].decode("utf-8", errors="replace")
                    return "operator" + "".join(raw.split())
            return "operator"
        return self.declared_name(node) or ""

    def ctor_name(self, node) -> str | None:
        """The name after the dot, or ``None`` for the unnamed constructor.

        The generative private `Foo._()` is the class's own: it gets no node.
        """
        stop = next((i for i, c in enumerate(node.children) if c.type == "formal_parameter_list"), None)
        names = [self.text(c) for c in node.children[:stop] if c.type in ("identifier", "new")]
        if len(names) < 2 or names[1] == "new" or not names[1].strip("_"):
            return None
        return names[1]

    def param_docs(self, node, out: dict[str, dict]) -> None:
        for param in self.descend(node, {"formal_parameter"}):
            for forwarded in param.children:
                if forwarded.type != "constructor_param":
                    continue
                name = next((c for c in reversed(forwarded.children) if c.type == "identifier"), None)
                row = param.start_point[0]
                if name is not None and self.lines[row][:param.start_point[1]].strip() in ("", "required"):
                    doc = self.doc_above(row)
                    if doc:
                        out.setdefault(self.text(name), doc)

    def constructor(self, node, initializers, body, annotations, decl, at: int, index: int) -> list:
        ops = [self.annotation(a) for a in annotations]
        marks = [i for i, c in enumerate(node.children) if c.type == "="]
        if marks:
            target = self.find_type(node.children[marks[0] + 1:], ops)
            if target:
                ops.append(["t", target])
        rows: list = []
        for params in (c for c in node.children if c.type == "formal_parameter_list"):
            rows = self.parameters(params, ops)
            ops.extend(["d", row[1], row[2], None] for row in rows if row[2])
        for part in initializers:
            for entry in self.descend(part, {"field_initializer"}):
                eq = next((i for i, c in enumerate(entry.children) if c.type == "="), 0)
                field = next((c for c in entry.children[:eq] if c.type == "identifier"), None)
                if field is not None:
                    ops.append(["m", ["th"], self.text(field), self.line(field)])
                ops.extend(self.seq(entry.children[eq + 1:]))
            for entry in part.children:
                if entry.type == "initializer_list_entry" and entry.children[0].type == "field_initializer":
                    continue
                for args in self.descend(entry, {"arguments"}) if entry.type != "arguments" else [entry]:
                    ops.extend(e for _, e, _ in self.arguments(args) if e)
                for args in self.descend(entry, {"assertion_arguments"}):
                    ops.extend(self.seq(args.children))
        value = self.body(body, ops)
        self.end(at, index, False, decl["tp"], ops, value)
        return self.signature(rows)

    def field_decl(self, node, unit, annotations, decl, at, groups, doc, static, ctor_docs) -> None:
        owner = decl["i"]
        self.begin()
        extra: list = []
        declared = self.find_type(node.children, extra)
        for lst in node.children:
            if lst.type not in _VARIABLE_LISTS:
                continue
            for var in lst.named_children:
                if not var.children or var.children[0].type != "identifier":
                    continue
                name = self.text(var.children[0])
                about = doc or ctor_docs.get(name)
                index = -1
                # A plain instance field is part of its class. A callback is called
                # by name like a method, and documentation needs a node to sit on.
                if static or about or (declared and _CALLBACK_TYPE_RE.search(declared[1])):
                    index = self.node(owner, "contains", name, name, self.line(var), groups)
                    self.attach_doc(index, about)
                self.begin()
                ops = [*extra, *(self.annotation(a) for a in annotations)]
                if declared:
                    ops.append(["t", declared])
                late = any(c.type == "late" for c in node.children)
                where = self.end(at, index if index >= 0 else owner, static or not late, decl["tp"], ops,
                                 self.one(var.children[1:]))
                decl["m"][name] = ["f", index, declared, static, where]
                if self.is_override(annotations):
                    decl["ov"].append(name)
