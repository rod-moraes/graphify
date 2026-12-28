"""Dart extractor. Moved verbatim from graphify/extract.py."""
from __future__ import annotations

import bisect
import html
import os
import re

from pathlib import Path
from graphify.extractors.base import _file_stem, _make_id, _read_source_text
from graphify.extractors.engine import _underscore_salted_nid
from graphify.extractors.resolution import _resolve_dart_import_target
from graphify.ids import normalize_id

# A match starting with `typedef` is declared in step 2.5, so the variable and
# method passes skip it. Precompiled: those passes test every match they make.
_TYPEDEF_LINE = re.compile(r"\s*typedef\b")

_DART_DECL_BODY_RE = re.compile(r"\s*(?:(?:async|sync)\*?\s*)?(?:\{|=>)")
_DART_DECL_PREFIX_RE = re.compile(r"(?:typedef|class|mixin|enum|extension\s+type)\s+$")
_DART_EXPR_PREFIX_RE = re.compile(r"(?:\b(?:return|await|throw|yield|new|const|else)|[.=(\[,:?&|!+\-*/])$")
# The text between the previous `;`, `{` or `}` and a `{` declares the block a
# type body: a class, mixin, enum or extension (`extension type`, the unnamed
# `extension on T` and `extension<T> on List<T>`), after any modifiers. A Dart
# name may start with `$`, as generated classes do (`$FooCopyWith`).
_DART_TYPE_BODY_HEADER_RE = re.compile(
    r"(?<![\w$])(?:(?:abstract|sealed|base|interface|final|mixin)\s+)*"
    r"(?:(?:class|mixin|enum)\s+[\w$]|extension(?:\s+[\w$]|\s*<))"
)
# Words that can never name a type: Dart's reserved words, the built-in
# identifiers a type may not be declared with, and `await` / `yield`. Inside a
# function body a "type" spelled like one of these is a statement
# (`return value;`, `await x;`, `throw e;`), not a declaration.
_DART_NON_TYPE_WORDS = frozenset({
    "assert", "break", "case", "catch", "class", "const", "continue", "default", "do",
    "else", "enum", "extends", "false", "final", "finally", "for", "if", "in", "is",
    "new", "null", "rethrow", "return", "super", "switch", "this", "throw", "true",
    "try", "var", "void", "while", "with",
    "abstract", "as", "covariant", "deferred", "export", "extension", "external",
    "factory", "get", "implements", "import", "interface", "late", "library", "mixin",
    "operator", "part", "required", "set", "static", "typedef",
    "await", "yield",
})
_DART_IDENTIFIER_RE = re.compile(r"[A-Za-z_$][\w$]*")
_DART_QUOTE_RE = re.compile(r"['\"]")
_DART_STRING_STOP_RE = re.compile(r"[\\\n$'\"]")
_DART_INTERPOLATION_STOP_RE = re.compile(r"['\"{}]")
_DART_SCOPE_TOKEN_RE = re.compile(r"[{}()\[\];]")


def _dart_string_end(text: str, start: int) -> int:
    """Index just past the string literal whose opening quote is at ``start``.

    Follows raw (`r'...'`) and triple-quoted strings, backslash escapes, and
    `${...}` interpolations with strings nested inside them. A one-line string
    left open ends at the newline.
    """
    n = len(text)
    quote = text[start]
    raw = start > 0 and text[start - 1] == "r" and not (start > 1 and (text[start - 2].isalnum() or text[start - 2] in "_$"))
    close = quote * 3 if text.startswith(quote * 3, start) else quote
    i = start + len(close)
    while i < n:
        m = _DART_STRING_STOP_RE.search(text, i)
        if m is None:
            return n
        i = m.start()
        ch = text[i]
        if ch == "\\":
            i += 1 if raw else 2
        elif text.startswith(close, i):
            return i + len(close)
        elif ch == "\n" and len(close) == 1:
            return i
        elif ch == "$" and not raw and text.startswith("${", i):
            i = _dart_interpolation_end(text, i + 2)
        else:
            i += 1
    return n


def _dart_interpolation_end(text: str, start: int) -> int:
    """Index just past the `}` closing the `${` interpolation whose body starts at ``start``."""
    depth = 1
    i = start
    while True:
        m = _DART_INTERPOLATION_STOP_RE.search(text, i)
        if m is None:
            return len(text)
        i = m.start()
        ch = text[i]
        if ch in "'\"":
            i = _dart_string_end(text, i)
            continue
        depth += 1 if ch == "{" else -1
        i += 1
        if depth == 0:
            return i


def _dart_code_without_strings(text: str) -> str:
    """``text`` with every string literal blanked to spaces, offsets unchanged."""
    parts: list[str] = []
    pos = 0
    while (m := _DART_QUOTE_RE.search(text, pos)) is not None:
        end = _dart_string_end(text, m.start())
        parts.append(text[pos:m.start()])
        parts.append(" " * (end - m.start()))
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _dart_function_body_spans(text: str) -> list[tuple[int, int]]:
    """Sorted `(start, end)` spans of the outermost blocks that are not type bodies.

    The variable and function passes record a declaration only at file top
    level or directly inside a class, mixin, enum or extension body. Any other
    `{ ... }` (a function or closure body, a statement block, a collection
    literal) holds statements, so a match inside one is not a declaration.
    Their 0-2-space indentation limit cannot tell on its own: the body of a
    top-level function sits at two spaces, the standard Dart indent.

    String literals are blanked first, so a brace or a keyword inside one
    counts for nothing. A `{` inside parentheses or brackets (a record type
    `Cubit<({bool loading})>`, named parameters, a map argument) belongs to
    the surrounding declaration, so it does not end that declaration's header.
    If braces, parentheses or brackets do not balance (text the comment
    stripper left behind, such as the tail of a nested `/* /* */ */`), the
    scan is not trusted: no spans are returned and the passes keep their
    indentation limit alone. Text that is not Dart, such as a Mason template
    header `class {{name}}Page {`, is not recognized as a type body.
    """
    code = _dart_code_without_strings(text)
    spans: list[tuple[int, int]] = []
    # One entry per open brace: (type body?, paren depth outside the brace)
    stack: list[tuple[bool, int]] = []
    non_type_open = 0
    span_start = 0
    boundary = 0  # just past the last `;`, or `{` / `}` outside parentheses
    parens = 0
    for m in _DART_SCOPE_TOKEN_RE.finditer(code):
        i = m.start()
        ch = code[i]
        if ch in "([":
            parens += 1
        elif ch in ")]":
            if parens == 0:
                return []
            parens -= 1
        elif ch == ";":
            boundary = i + 1
        elif ch == "{":
            is_type = (parens == 0 and non_type_open == 0
                       and _DART_TYPE_BODY_HEADER_RE.search(code, boundary, i) is not None)
            if not is_type:
                if non_type_open == 0:
                    span_start = i
                non_type_open += 1
            stack.append((is_type, parens))
            if parens == 0:
                boundary = i + 1
            parens = 0
        else:
            if not stack or parens:
                return []
            is_type, parens = stack.pop()
            if not is_type:
                non_type_open -= 1
                if non_type_open == 0:
                    spans.append((span_start, i + 1))
            if parens == 0:
                boundary = i + 1
    return [] if stack or parens else spans


def _in_dart_function_body(spans: list[tuple[int, int]], offset: int) -> bool:
    """True when ``offset`` falls inside one of ``_dart_function_body_spans``."""
    k = bisect.bisect_right(spans, (offset, float("inf"))) - 1
    return k >= 0 and spans[k][0] < offset < spans[k][1]


def _parse_dart_type_params(raw_params: str) -> set[str]:
    """Extract declared generic parameter names from the text inside `<...>`."""
    names: set[str] = set()
    if not raw_params:
        return names
    parts: list[str] = []
    cur: list[str] = []
    angle = 0
    paren = 0
    for ch in raw_params:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "," and angle == 0 and paren == 0:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur))
    for part in parts:
        m = re.match(r"\s*(?:covariant\s+)?([A-Za-z_]\w*)", part)
        if m:
            names.add(m.group(1))
    return names


def _find_matching_paren(text: str, open_paren_pos: int) -> int:
    """Return index just after matching `)`, or -1 if unmatched."""
    depth = 0
    in_dq = False
    in_sq = False
    escape = False
    for i in range(open_paren_pos, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "'" and not in_dq:
            in_sq = not in_sq
        elif not in_dq and not in_sq:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i + 1
    return -1


def _is_dart_generic_declaration(text: str, match: re.Match) -> bool:
    """True when `name<TypeArgs>(` starts a declaration rather than an invocation."""
    line_start = text.rfind("\n", 0, match.start()) + 1
    prefix = text[line_start : match.start()]
    if _DART_DECL_PREFIX_RE.search(prefix):
        return True
    if prefix.rstrip().endswith("."):
        return False
    after_paren = _find_matching_paren(text, match.end() - 1)
    if after_paren == -1:
        return False
    tail = text[after_paren:]
    if _DART_DECL_BODY_RE.match(tail):
        return True
    stripped_prefix = prefix.strip()
    if tail.lstrip().startswith(";") and stripped_prefix and not _DART_EXPR_PREFIX_RE.search(stripped_prefix):
        return True
    return False


# ── Dartdoc (`///`) ───────────────────────────────────────────────────────────
# The comment-stripping pass in extract_dart() deletes every `//`-prefixed line
# before a single symbol is extracted, and `///` is just a special case of `//`.
# For a Dart corpus that throws away the richest human-authored statement of what
# an API is for and how it is used — 14.4k doc blocks in Flutter's own
# `src/material` alone. These helpers recover it from the RAW source, before the
# stripping runs, so the existing passes keep operating on comment-free text.

_DARTDOC_LINE = re.compile(r"^[ \t]*///[ \t]?(.*)$")

# Type-shaped declarations a doc block can precede. Mirrors the class pattern used
# by section 1 so both agree on what counts as a declaration.
_DARTDOC_TYPE_DECL = re.compile(
    r"^\s*(?:(?:abstract|sealed|base|interface|final|mixin)\s+)*"
    r"(?:class|mixin|enum|extension\s+type|extension|typedef)\s+(\w+)"
)
# A constructor is the one declaration whose name IS the enclosing type, with no
# return type in front: `Foo(`, `const Foo(`, `factory Foo.fromJson(`, `Foo._(`.
# The `type == enclosing type` check at the call site is what keeps a widget
# constructor CALL inside a build method (`Padding(`) from matching.
_DARTDOC_CONSTRUCTOR_DECL = re.compile(
    r"^\s*(?:(?:const|factory|external)\s+)*"
    r"(?P<type>[A-Z]\w*)(?:\.(?P<name>\w+))?\s*\("
)
# Inside a constructor's parameter list, `this.x` / `super.x` forwards to a field
# that already has its own node, so a doc above it documents that field.
_DARTDOC_FORWARDED_PARAM = re.compile(r"^\s*(?:required\s+)?(?:this|super)\.(\w+)")
# Any other parameter: the last identifier before the end of the declaration,
# once a default value has been cut off (a default can itself contain commas and
# identifiers — `= EdgeInsets.only(left: 1, right: 2)` — and the parameter name is
# always to its left). The trailing class covers `field, {`, where the brace opens
# the named-parameter group. Only consulted when the line is known to sit inside a
# parameter list.
_DARTDOC_PARAM_NAME = re.compile(r"(\w+)\s*[,;)}\]{\s]*$")
# Everything else (methods, fields, getters, top-level functions/variables): the
# declared name is the last identifier before the first `(`, `=`, `;` or `{`.
_DARTDOC_MEMBER_DECL = re.compile(r"(\w+)\s*[(=;{]")
_DARTDOC_LIBRARY_DECL = re.compile(r"^\s*library\b")

# Line-level dartdoc directives (`@docImport 'x.dart';`, `@nodoc`) carry no prose
# and must never leak into the doc text.
_DARTDOC_LINE_DIRECTIVE = re.compile(r"^\s*@\w+")
# Inline directives: {@template id}, {@macro id}, {@tool dartpad}, {@youtube ...}.
_DARTDOC_INLINE_DIRECTIVE = re.compile(r"\{@[^}]*\}")
_DARTDOC_TEMPLATE = re.compile(r"\{@template\s+([^\s}]+)\}")
_DARTDOC_MACRO = re.compile(r"\{@macro\s+([^\s}]+)\}")
# The runnable example a {@tool} block points at, e.g.
# `** See code in examples/api/lib/material/scaffold/scaffold.0.dart **`.
_DARTDOC_SAMPLE = re.compile(r"\*\*\s*See code in (\S+)\s*\*\*")
# The curated cross-reference list dartdoc convention puts at the end of a block.
_DARTDOC_SEE_ALSO = re.compile(r"^See also:\s*$", re.MULTILINE)
_DARTDOC_SEE_ALSO_ENTRY = re.compile(r"^\s*\*\s+\[([A-Za-z_]\w*)", re.MULTILINE)
# Dartdoc renders inline HTML, and generated files lean on it — every one of the
# ~8.8k icon constants in Flutter's icons.dart is documented as an <i> tag. Strip
# the markup so the text reads as prose. The tag-name charset excludes ":" so
# dartdoc's <https://...> autolinks survive.
_DARTDOC_HTML_TAG = re.compile(r"</?[a-zA-Z][\w-]*(?:\s[^>\n]*)?>")
# `[Foo]` / `[Foo.bar]` inside prose is a dartdoc reference, not a markdown link.
_DARTDOC_REF = re.compile(r"\[([^\]\n]+)\]")
# A control character in a node attribute breaks the HTML export (#2897).
_DARTDOC_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# Blanked before counting brackets for structural context: string literals and
# trailing `//` comments, whose brackets are not code. Doc lines start with `///`
# so they are already excluded.
_DARTDOC_LINE_NOISE = re.compile(
    r"'''[\s\S]*?'''"
    r'|"""[\s\S]*?"""'
    r"|'(?:\\.|[^'\\])*'"
    r'|"(?:\\.|[^"\\])*"'
    r"|//.*$"
)

# Scalar/collection builtins are never worth a `references` edge — same list the
# type-lookup pass in section 7 filters on.
_DARTDOC_REF_NOISE = frozenset({
    "String", "int", "double", "bool", "num", "dynamic", "Object", "void",
    "List", "Map", "Set", "Iterable", "Future", "Stream", "Function", "Record",
    "Null", "Never",
})


def _parse_dartdoc(body: str) -> dict:
    """Split one raw dartdoc block into the parts worth putting in a graph.

    ``doc`` is the block's full prose — every paragraph, joined by blank lines,
    with directives removed, inline HTML stripped and `[refs]` unwrapped. It is
    deliberately NOT truncated: a consumer that wants the one-line summary takes
    ``doc.split("\\n\\n")[0]``, which is dartdoc's own convention for the first
    paragraph, and one that wants the whole explanation now has it.

    ``see_also`` is the curated cross-reference list; ``samples`` are the runnable
    example files a ``{@tool}`` block points at; ``templates`` and ``macros`` are
    the two halves of dartdoc's transclusion (`{@template id}` declares a reusable
    fragment, `{@macro id}` pastes it in — 714 macros resolving to 224 templates
    across Flutter's `src/material`, many living in another package entirely).
    """
    see_also: list[str] = []
    prose_source = body
    marker = _DARTDOC_SEE_ALSO.search(body)
    if marker:
        for name in _DARTDOC_SEE_ALSO_ENTRY.findall(body[marker.end():]):
            if name not in see_also:
                see_also.append(name)
        prose_source = body[:marker.start()]

    prose_lines = [
        line for line in prose_source.splitlines()
        if not _DARTDOC_LINE_DIRECTIVE.match(line)
    ]
    prose = "\n".join(prose_lines)
    prose = _DARTDOC_SAMPLE.sub("", prose)
    prose = _DARTDOC_INLINE_DIRECTIVE.sub("", prose)
    prose = _DARTDOC_HTML_TAG.sub("", prose)
    prose = html.unescape(prose)
    prose = _DARTDOC_REF.sub(r"\1", prose)
    prose = _DARTDOC_CONTROL.sub("", prose)

    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", prose) if p.strip()]

    return {
        "doc": "\n\n".join(paragraphs),
        "see_also": see_also,
        "samples": _DARTDOC_SAMPLE.findall(body),
        "templates": _DARTDOC_TEMPLATE.findall(body),
        "macros": _DARTDOC_MACRO.findall(body),
    }


def _dartdoc_constructor_label(type_name: str, ctor_name: str | None) -> str:
    """Node label for a constructor. The trailing `()` is what keeps an unnamed
    constructor's label from colliding with its class's."""
    return f"{type_name}.{ctor_name}()" if ctor_name else f"{type_name}()"


def _dartdoc_constructor_key(type_name: str, ctor_name: str | None) -> str:
    """ID fragment for a constructor. A name made only of underscores normalizes
    to nothing, which would collapse `Foo._()` onto the class node — or, for the
    bare `_`, onto the FILE node (#2738)."""
    if not ctor_name:
        return f"{type_name}.new"
    return f"{type_name}.{ctor_name}" if ctor_name.strip("_") else f"{type_name}.private"


def _dartdoc_structure(lines: list[str]) -> tuple[list, list]:
    """For every line, the type that encloses it and the constructor whose
    parameter list it sits in.

    Brace depth resolves the enclosing type, paren depth resolves the parameter
    list, both counted on lines with strings and trailing comments blanked out.
    """
    enclosing: list[str | None] = []
    param_of: list[tuple[str, str, str | None] | None] = []
    stack: list[tuple[int, str]] = []
    depth = 0
    current_ctor: tuple[str, str, str | None] | None = None
    paren_depth = 0

    for raw in lines:
        line = _DARTDOC_LINE_NOISE.sub("", raw)
        enclosing.append(stack[-1][1] if stack else None)
        param_of.append(current_ctor)

        type_match = _DARTDOC_TYPE_DECL.match(line)
        if type_match:
            stack.append((depth, type_match.group(1)))
        elif current_ctor is None and stack:
            ctor_match = _DARTDOC_CONSTRUCTOR_DECL.match(line)
            if ctor_match and ctor_match.group("type") == stack[-1][1]:
                current_ctor = (
                    _dartdoc_constructor_label(
                        ctor_match.group("type"), ctor_match.group("name")
                    ),
                    ctor_match.group("type"),
                    ctor_match.group("name"),
                )
                paren_depth = 0

        if current_ctor is not None:
            paren_depth += line.count("(") - line.count(")")
            if paren_depth <= 0:
                current_ctor = None
                paren_depth = 0

        depth += line.count("{") - line.count("}")
        while stack and depth <= stack[-1][0]:
            stack.pop()

    return enclosing, param_of


def _collect_dartdoc(src: str) -> tuple[dict, dict, dict, list]:
    """Bind every dartdoc block to the declaration it documents.

    A block attaches to the first thing below it that is not more documentation,
    skipping the blank lines, annotations and plain `//` comments Dart allows in
    between — and it attaches at that declaration's own granularity:

    - above ``library;``            -> the file
    - above a class/mixin/enum/...  -> that type
    - above a constructor           -> that constructor
    - above a constructor parameter -> the field it forwards to (``this.x``), or
                                       the parameter itself
    - anything else                 -> that member (field, method, getter, ...)

    Returns ``(library_doc, by_label, constructors, parameters)``. ``by_label`` is
    keyed by the LABEL the node will carry, so ``add_node`` picks a doc up without
    knowing which pass created the node. A label declared twice in one file —
    ``build`` in two widget classes — already resolves to a single node, so the
    first block wins, matching the ID collision that already exists.
    """
    lines = src.splitlines()
    enclosing, param_of = _dartdoc_structure(lines)
    library_doc: dict = {}
    by_label: dict[str, dict] = {}
    constructors: dict[str, tuple[str, str | None]] = {}
    parameters: list[tuple[str, str]] = []
    total = len(lines)
    i = 0

    while i < total:
        if _DARTDOC_LINE.match(lines[i]) is None:
            i += 1
            continue
        block: list[str] = []
        while i < total:
            match = _DARTDOC_LINE.match(lines[i])
            if match is None:
                break
            block.append(match.group(1))
            i += 1
        j = i
        while j < total:
            stripped = lines[j].strip()
            if stripped and not stripped.startswith("@") and not stripped.startswith("//"):
                break
            j += 1
        if j >= total:
            continue

        declaration = lines[j]
        parsed = _parse_dartdoc("\n".join(block))

        if _DARTDOC_LIBRARY_DECL.match(declaration):
            if not library_doc:
                library_doc = parsed
            continue

        owner_ctor = param_of[j]
        if owner_ctor is not None:
            forwarded = _DARTDOC_FORWARDED_PARAM.match(declaration)
            name_match = forwarded or _DARTDOC_PARAM_NAME.search(
                declaration.split("=", 1)[0]
            )
            if name_match is None:
                continue
            ctor_label, ctor_type, ctor_name = owner_ctor
            constructors.setdefault(ctor_label, (ctor_type, ctor_name))
            parameters.append((ctor_label, name_match.group(1)))
            by_label.setdefault(name_match.group(1), parsed)
            continue

        type_match = _DARTDOC_TYPE_DECL.match(declaration)
        if type_match:
            by_label.setdefault(type_match.group(1), parsed)
            continue

        ctor_match = _DARTDOC_CONSTRUCTOR_DECL.match(declaration)
        if ctor_match and ctor_match.group("type") == enclosing[j]:
            label = _dartdoc_constructor_label(
                ctor_match.group("type"), ctor_match.group("name")
            )
            constructors.setdefault(
                label, (ctor_match.group("type"), ctor_match.group("name"))
            )
            by_label.setdefault(label, parsed)
            continue

        member_match = _DARTDOC_MEMBER_DECL.search(declaration)
        if member_match is not None:
            by_label.setdefault(member_match.group(1), parsed)

    return library_doc, by_label, constructors, parameters


def extract_dart(path: Path) -> dict:
    """Extract classes, mixins, functions, imports, generic calls, and annotations from a .dart file using regex."""
    try:
        src = _read_source_text(path)
    except OSError:
        return {"error": f"cannot read {path}"}

    # Remove inline and multi-line comments while leaving string literals untouched to prevent stripping URLs/paths inside strings
    comment_string_pattern = re.compile(
        r'"""(?:\\.|[\s\S])*?"""'
        r"|'''(?:\\.|[\s\S])*?'''"
        r'|"(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*'"
        r"|/\*[\s\S]*?\*/"
        r"|//[^\n]*"
    )
    def _comment_replace(match: re.Match) -> str:
        token = match.group(0)
        if token.startswith("/"):
            # Blank to the SAME number of newlines the comment spanned, not
            # to an empty string: every offset computed against src_clean
            # below (including every source_location line number) is only
            # valid if src_clean's line count tracks the original file's.
            # Deleting a multi-line comment outright shifted every later
            # line number up by the comment's own height (#3365).
            return "\n" * token.count("\n")
        return token
    src_clean = comment_string_pattern.sub(_comment_replace, src)

    def _line_at(offset: int) -> int:
        return src_clean[:offset].count("\n") + 1

    # Recover the dartdoc the stripping above just deleted. Read from `src`,
    # not `src_clean`, and keep every later pass on the comment-free text.
    (library_doc, dartdoc_by_label,
     dartdoc_constructors, dartdoc_parameters) = _collect_dartdoc(src)

    stem = _file_stem(path)
    file_nid = _make_id(str(path))

    # Check if this is a part-of file and redirect to parent
    part_of_match = re.search(r"^\s*part\s+of\s+['\"]([^'\"]+)['\"]", src_clean, re.MULTILINE)
    is_part = False
    part_of_line = None
    if part_of_match:
        parent_ref = part_of_match.group(1)
        if parent_ref.endswith(".dart"):
            try:
                # Existence is still checked on the resolved path, so symlinks and `..`
                # behave as before. The id and stem are minted from the parent in the SAME
                # path space the caller passed in: resolving first made a part file's
                # symbols absolute-derived while the library's own stayed relative, so one
                # Dart library occupied two id namespaces and its parts were stranded.
                # It also wrote the machine's directory layout into the persisted graph
                # (issue #3522).
                parent_path = Path(os.path.normpath(path.parent / parent_ref))
                if (path.parent / parent_ref).resolve().exists():
                    stem = _file_stem(parent_path)
                    file_nid = _make_id(str(parent_path))
                    is_part = True
                    part_of_line = _line_at(part_of_match.start(1))
            except Exception:
                pass

    # Every scanned file keeps its own file node. For a part file the symbols
    # still belong to the library (file_nid above); the part's node is linked
    # from the library and to its symbols at the end of extraction.
    own_nid = _make_id(str(path))
    nodes = [{"id": own_nid, "label": path.name, "file_type": "code",
              "source_file": str(path), "source_location": None}]
    if library_doc.get("doc") and not is_part:
        nodes[0]["doc"] = library_doc["doc"]
    edges = []
    defined: set[str] = set()
    node_by_id: dict[str, dict] = {}
    type_param_spans: list[tuple[int, int, set[str]]] = []

    def _active_type_params(offset: int) -> set[str]:
        if not type_param_spans:
            return set()
        active: set[str] = set()
        for span_start, span_end, tps in type_param_spans:
            if span_start <= offset < span_end:
                active |= tps
        return active

    def add_node(nid: str, label: str, ftype: str = "code", source_file: str | None = str(path),
                 line: int | None = None) -> None:
        # Only a symbol DECLARED here can carry this file's dartdoc. Nodes minted
        # for referenced external types pass source_file=None, and a name collision
        # with a local symbol must not hand them its doc.
        doc = dartdoc_by_label.get(label, {}).get("doc") if source_file is not None else None
        if nid not in defined:
            node = {"id": nid, "label": label, "file_type": ftype,
                    "source_file": source_file,
                    "source_location": f"L{line}" if line else None}
            if doc:
                node["doc"] = doc
            nodes.append(node)
            node_by_id[nid] = node
            defined.add(nid)
        elif doc:
            # An earlier pass already created this node under a different label
            # that carried no doc. IDs are normalized, so `_field` and `field`
            # are one node; without this the doc for the second label is dropped.
            node_by_id[nid].setdefault("doc", doc)

    def add_edge(src_id: str, tgt_id: str, relation: str, weight: float = 1.0, context: str | None = None,
                 line: int | None = None) -> None:
        edge = {"source": src_id, "target": tgt_id, "relation": relation,
                "confidence": "EXTRACTED", "confidence_score": 1.0,
                "source_file": str(path),
                "source_location": f"L{line}" if line else None, "weight": weight}
        if context:
            edge["context"] = context
        edges.append(edge)

    def _split_types(text: str) -> list[str]:
        parts = []
        current = []
        depth = 0
        for char in text:
            if char == "<":
                depth += 1
                current.append(char)
            elif char == ">":
                depth -= 1
                current.append(char)
            elif char == "," and depth == 0:
                parts.append("".join(current).strip())
                current = []
            else:
                current.append(char)
        if current:
            parts.append("".join(current).strip())
        return [p for p in parts if p]

    def _find_matching_brace(text: str, start_pos: int) -> int:
        brace_count = 0
        in_double_quote = False
        in_single_quote = False
        escape = False

        first_brace = text.find("{", start_pos)
        if first_brace == -1:
            return len(text)

        brace_count = 1
        i = first_brace + 1
        n = len(text)
        while i < n:
            char = text[i]
            if escape:
                escape = False
                i += 1
                continue
            if char == "\\":
                escape = True
                i += 1
                continue
            if text[i:i+3] == '"""' and not in_single_quote:
                i += 3
                end = text.find('"""', i)
                i = end + 3 if end != -1 else n
                continue
            if text[i:i+3] == "'''" and not in_double_quote:
                i += 3
                end = text.find("'''", i)
                i = end + 3 if end != -1 else n
                continue
            if char == '"' and not in_single_quote:
                in_double_quote = not in_double_quote
            elif char == "'" and not in_double_quote:
                in_single_quote = not in_single_quote
            elif not in_double_quote and not in_single_quote:
                if char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        return i + 1
            i += 1
        return len(text)

    # 1. Classes, mixins, and enums declarations (with inheritance, mixins, interfaces, and generics)
    # Supports multiple combined modifiers (e.g., abstract base class, mixin class) without capturing "class" as a name
    class_pattern = r"^\s*(?:(?:abstract|sealed|base|interface|final|mixin)\s+)*(?:class|mixin|enum|extension\s+type)\s+(\w+)"
    for m in re.finditer(class_pattern, src_clean, re.MULTILINE):
        class_name = m.group(1)
        # Anchor on the capture group, not the whole match: the pattern's
        # leading ^\s* makes m.start() land before the blank/indent lines
        # that precede the declaration, reporting the line too early (#3365).
        class_line = _line_at(m.start(1))
        class_nid = _make_id(stem, class_name)
        add_node(class_nid, class_name, line=class_line)
        add_edge(file_nid, class_nid, "defines", line=class_line)

        # Manually parse extends/on, with, and implements in header to handle nested generics brackets balanced
        start_idx = m.end()
        rest = src_clean[start_idx : start_idx + 500]

        # Skip class generic parameters (recording declared names in scope)
        class_type_params: set[str] = set()
        if rest.lstrip().startswith("<"):
            offset = rest.find("<")
            depth = 1
            i = offset + 1
            while i < len(rest) and depth > 0:
                if rest[i] == "<": depth += 1
                elif rest[i] == ">": depth -= 1
                i += 1
            if depth == 0:
                class_type_params = _parse_dart_type_params(rest[offset + 1 : i - 1])
            rest = rest[i:]

        # Skip primary constructor (e.g. extension type MyExt(int id))
        if rest.lstrip().startswith("("):
            offset = rest.find("(")
            depth = 1
            i = offset + 1
            while i < len(rest) and depth > 0:
                if rest[i] == "(": depth += 1
                elif rest[i] == ")": depth -= 1
                i += 1
            rest = rest[i:]

        header_end = rest.find("{")
        if header_end == -1:
            header_end = rest.find(";")
        if header_end == -1:
            header_end = len(rest)
        header = rest[:header_end]

        mixins_list = []
        interfaces_list = []

        def _consume_generic_args(text: str) -> tuple[str | None, str]:
            if not text.strip().startswith("<"):
                return None, text
            start_idx = text.find("<")
            depth = 1
            i = start_idx + 1
            while i < len(text) and depth > 0:
                if text[i] == "<":
                    depth += 1
                elif text[i] == ">":
                    depth -= 1
                    if depth == 0:
                        return text[start_idx + 1 : i], text[i + 1:]
                i += 1
            return None, text

        # Parse extends or on. A mixin's `on` clause may list several
        # superclass constraints, comma-separated (`mixin Foo on A, B {}`);
        # `extends` never does, since Dart classes have single inheritance.
        base_entries: list[tuple[str, str | None]] = []
        extends_m = re.search(r"^\s*(extends|on)\s+([a-zA-Z0-9_.]+)", header)
        if extends_m:
            is_on = extends_m.group(1) == "on"
            base_class = extends_m.group(2)
            header = header[extends_m.end():]
            generics, header = _consume_generic_args(header)
            base_entries.append((base_class, generics))

            if is_on:
                while True:
                    comma_m = re.match(r"\s*,\s*([a-zA-Z0-9_.]+)", header)
                    if not comma_m:
                        break
                    header = header[comma_m.end():]
                    extra_generics, header = _consume_generic_args(header)
                    base_entries.append((comma_m.group(1), extra_generics))

        # Parse with
        with_m = re.search(r"^\s*with\s+", header)
        if with_m:
            rest_header = header[with_m.end():]
            impl_idx = rest_header.find("implements")
            if impl_idx != -1:
                mixins_str = rest_header[:impl_idx]
                header = rest_header[impl_idx:]
            else:
                mixins_str = rest_header
                header = ""
            mixins_list = _split_types(mixins_str)

        # Parse implements
        impl_m = re.search(r"^\s*implements\s+", header)
        if impl_m:
            interfaces_list = _split_types(header[impl_m.end():])

        # Map extends/on inheritance relation(s)
        for base_class, generics in base_entries:
            base_nid = _make_id(base_class)
            add_node(base_nid, base_class, source_file=None)
            add_edge(class_nid, base_nid, "inherits", line=class_line)

            # Map generic type arguments (e.g. MyBloc extends Bloc<MyEvent, MyState>)
            if generics:
                for gen in _split_types(generics):
                    gen_clean = gen.split("<")[0].strip()
                    if (
                        gen_clean
                        and gen_clean not in {"String", "int", "double", "bool", "num", "dynamic", "Object", "void"}
                        and gen_clean not in class_type_params
                    ):
                        gen_nid = _make_id(gen_clean)
                        add_node(gen_nid, gen_clean, source_file=None)
                        add_edge(class_nid, gen_nid, "references", line=class_line)

        # Map mixins
        for mixin in mixins_list:
            mixin_clean = mixin.split("<")[0].strip()
            mixin_nid = _make_id(mixin_clean)
            add_node(mixin_nid, mixin_clean, source_file=None)
            add_edge(class_nid, mixin_nid, "mixes_in", line=class_line)

        # Map interfaces
        for interface in interfaces_list:
            interface_clean = interface.split("<")[0].strip()
            interface_nid = _make_id(interface_clean)
            add_node(interface_nid, interface_clean, source_file=None)
            add_edge(class_nid, interface_nid, "implements", line=class_line)

        # Extract class body for precise framework dependencies and event handling
        start_idx = m.start()
        brace_pos = src_clean.find("{", start_idx)
        semi_pos = src_clean.find(";", start_idx)

        has_body = brace_pos != -1
        if has_body and semi_pos != -1 and semi_pos < brace_pos:
            has_body = False

        if has_body:
            end_pos = _find_matching_brace(src_clean, start_idx)
            if class_type_params:
                type_param_spans.append((brace_pos, end_pos, class_type_params))
            class_body = src_clean[brace_pos:end_pos]

            # Bloc event registration: on<MyEvent>()
            for em in re.finditer(r"\bon<(\w+)>\s*\(", class_body):
                event_name = em.group(1)
                event_nid = _make_id(event_name)
                add_node(event_nid, event_name, source_file=None)
                add_edge(class_nid, event_nid, "calls", context="bloc_event",
                          line=_line_at(brace_pos + em.start(1)))

            # Bloc state emissions: emit(MyState) or yield MyState
            for sm in re.finditer(r"\b(?:emit|yield)\s*\(?\s*(?:const\s+)?([A-Z]\w*)\b", class_body):
                state_name = sm.group(1)
                if state_name not in {"String", "List", "Map", "Set", "Future", "Stream", "Object"}:
                    state_nid = _make_id(state_name)
                    add_node(state_nid, state_name, source_file=None)
                    add_edge(class_nid, state_nid, "calls", context="emit_state",
                              line=_line_at(brace_pos + sm.start(1)))

            # Bloc event additions: widget.add(MyEvent()) or bloc.add(MyEvent())
            for am in re.finditer(r"\b(?:\w*[Bb]loc\w*|context\.read<\w+>\(\))\.add\(\s*(?:const\s+)?([A-Z]\w*)\b", class_body):
                event_name = am.group(1)
                if event_name not in {"String", "List", "Map", "Set", "Future", "Stream", "Object"}:
                    event_nid = _make_id(event_name)
                    add_node(event_nid, event_name, source_file=None)
                    add_edge(class_nid, event_nid, "calls", context="bloc_add_event",
                              line=_line_at(brace_pos + am.start(1)))

            # Riverpod provider references: ref.watch(provider)
            for rm in re.finditer(r"\bref\.(?:watch|read|listen)\s*\(\s*(\w+)\b", class_body):
                provider_name = rm.group(1)
                provider_nid = _make_id(provider_name)
                add_node(provider_nid, provider_name, source_file=None)
                add_edge(class_nid, provider_nid, "references", context="riverpod_reference",
                          line=_line_at(brace_pos + rm.start(1)))

            # Widget to Bloc references: BlocBuilder<MyBloc, ...>
            for bm in re.finditer(r"\bBloc(?:Builder|Listener|Consumer|Provider|Selector)\s*<\s*([a-zA-Z0-9_]+)\b", class_body):
                bloc_name = bm.group(1)
                if bloc_name not in {"String", "int", "double", "bool", "num", "dynamic", "Object", "void"}:
                    bloc_nid = _make_id(bloc_name)
                    add_node(bloc_nid, bloc_name, source_file=None)
                    add_edge(class_nid, bloc_nid, "references", context="bloc_widget_binding",
                              line=_line_at(brace_pos + bm.start(1)))

            # context.read<MyBloc>() or BlocProvider.of<MyBloc>(context)
            for lm in re.finditer(r"\b(?:read|watch|select|of)\s*<([a-zA-Z0-9_]+)>", class_body):
                bloc_name = lm.group(1)
                if (
                    bloc_name not in {"String", "int", "double", "bool", "num", "dynamic", "Object", "void"}
                    and bloc_name not in class_type_params
                ):
                    bloc_nid = _make_id(bloc_name)
                    add_node(bloc_nid, bloc_name, source_file=None)
                    add_edge(class_nid, bloc_nid, "references", context="bloc_lookup",
                              line=_line_at(brace_pos + lm.start(1)))

    # 2. Annotations mapping (class, mixin, enum, or function level annotations)
    # Support: @riverpod, @Riverpod(...), @injectable, @singleton, @RoutePage(), @HiveType(typeId: 0), @RestApi()
    # Matches `@annotation` and links it to the next class/mixin/enum/function declaration in the file
    annotation_pattern = r"@(\w+)(?:\([^)]*\))?"
    for am in re.finditer(annotation_pattern, src_clean):
        annotation_name = am.group(1)
        if annotation_name in {"override", "deprecated", "required", "protected", "mustCallSuper"}:
            continue
        annotation_pos = am.end()
        intervening_text = src_clean[annotation_pos : annotation_pos + 300]

        class_m = re.search(r"^\s*(?:(?:abstract|sealed|base|interface|final|mixin)\s+)*(?:class|mixin|enum|extension\s+type)\s+(\w+)", intervening_text, re.MULTILINE)
        func_m = re.search(r"^\s*(?:factory\s+|static\s+|async\s+|external\s+|abstract\s+)?(?:\([^)]+\)|[a-zA-Z0-9_<>,.?]+)(?:\s+[a-zA-Z0-9_<>,.?]+){0,3}\s+(\w+)\s*\(", intervening_text, re.MULTILINE)

        target_nid = None
        target_name = None
        target_type = None

        if class_m and func_m:
            if class_m.start() < func_m.start():
                target_name = class_m.group(1)
                target_type = "class"
                target_nid = _make_id(stem, target_name)
            else:
                target_name = func_m.group(1)
                target_type = "function"
                target_nid = _make_id(stem, target_name)
        elif class_m:
            target_name = class_m.group(1)
            target_type = "class"
            target_nid = _make_id(stem, target_name)
        elif func_m:
            target_name = func_m.group(1)
            target_type = "function"
            target_nid = _make_id(stem, target_name)

        if target_nid and target_name:
            actual_intervening = intervening_text[:min(class_m.start() if class_m else 300, func_m.start() if func_m else 300)]
            if ";" not in actual_intervening and "}" not in actual_intervening and "{" not in actual_intervening:
                annotation_line = _line_at(am.start(1))
                annotation_nid = _make_id("annotation", annotation_name.lower())
                add_node(annotation_nid, f"@{annotation_name}", ftype="concept", source_file=None)
                add_edge(target_nid, annotation_nid, "configures", line=annotation_line)

                # Riverpod specific provider generation mapping (supports camelCase class and functional providers)
                if annotation_name.lower() == "riverpod":
                     if target_type == "class":
                         provider_name = target_name[0].lower() + target_name[1:] + "Provider" if len(target_name) > 1 else target_name.lower() + "Provider"
                     else:
                         provider_name = target_name + "Provider"
                     provider_nid = _make_id(provider_name)
                     add_node(provider_nid, provider_name, ftype="concept", source_file=str(path), line=annotation_line)
                     add_edge(target_nid, provider_nid, "defines", context="riverpod_provider", line=annotation_line)

    # 2.5 Typedefs (Type Aliases)
    # `typedef Name<T> = <type>;`, whose type may be a function type with
    # parentheses (`void Function(int)`), and the legacy function-typedef form
    # `typedef int Compare(Object a, Object b);`. Every alias is a node in this
    # file. Only an alias of a plain named type references it: a function
    # type's leading name is its return type, not the type it aliases.
    typedef_pattern = r"^\s*typedef\s+(\w+)\s*(?:<([^>]+)>)?\s*=\s*([^;]+);"
    # Return-type tokens are whitespace-separated runs that cannot contain
    # whitespace themselves, so a long line that never reaches `(` fails in
    # linear time instead of trying every way to split it into tokens. A token
    # may carry one parameter list, so a function-typed return type
    # (`typedef int Function(int) Make();`) is skipped as a whole, and the
    # name is never `Function`: that is the return type's head, not the alias.
    legacy_typedef_pattern = (r"^[ \t]*typedef[ \t]+(?:[\w<>,.?]+(?:\([^()\n]*\)[\w<>,.?]*)?[ \t]+)*?"
                              r"(?!Function\b)(\w+)[ \t]*(?:<[^>\n]+>)?[ \t]*\(")
    typedef_builtins = {"String", "int", "double", "bool", "num", "dynamic", "Object", "List", "Map", "Set", "void", "Function"}
    # Most files declare no typedef: skip both scans with one substring test.
    for pattern in (typedef_pattern, legacy_typedef_pattern) if "typedef" in src_clean else ():
        for m in re.finditer(pattern, src_clean, re.MULTILINE):
            typedef_name = m.group(1)
            typedef_line = _line_at(m.start(1))
            typedef_nid = _make_id(stem, typedef_name)
            if typedef_nid in defined:
                continue
            add_node(typedef_nid, typedef_name, line=typedef_line)
            add_edge(file_nid, typedef_nid, "defines", line=typedef_line)
            if pattern is typedef_pattern:
                typedef_type_params = _parse_dart_type_params(m.group(2) or "")
                named = re.fullmatch(r"([\w.]+)\s*(?:<.*>)?\s*\??", m.group(3).strip(), re.DOTALL)
            else:
                typedef_type_params = set()
                named = None
            target_type = named.group(1).split(".")[-1] if named else ""
            if target_type and target_type not in typedef_builtins and target_type not in typedef_type_params:
                target_nid = _make_id(target_type)
                add_node(target_nid, target_type, source_file=None)
                add_edge(typedef_nid, target_nid, "references", context="typedef", line=typedef_line)

    # 3. Extensions (extension MyExt on MyClass, or the anonymous `extension on
    # MyClass` form). The name and its generics sit in one optional group,
    # together with the whitespace that follows them: splitting that
    # whitespace into two separate `\s+` runs (one before the name, one
    # before `on`) makes both demand at least one space of their own, which
    # a single space between `extension` and `on` can never satisfy when the
    # name is absent, so the anonymous form never matched at all.
    ext_pattern = r"^\s{0,4}extension\s+(?:(\w+)\s*(?:<[^>]+>)?\s+)?on\s+(\w+)"
    for m in re.finditer(ext_pattern, src_clean, re.MULTILINE):
        ext_name = m.group(1) or f"{stem}_anonymous_extension"
        target_class = m.group(2)
        ext_line = _line_at(m.start(2))

        ext_nid = _make_id(stem, ext_name)
        label = m.group(1) or f"Extension on {target_class}"
        add_node(ext_nid, label, line=ext_line)
        add_edge(file_nid, ext_nid, "defines", line=ext_line)

        target_nid = _make_id(target_class)
        add_node(target_nid, target_class, source_file=None)
        add_edge(ext_nid, target_nid, "extends", line=ext_line)

    # Pre-scan generic function/method/extension-type declarations so Steps 4, 5,
    # and 7 skip declared type parameters across their scopes without missing real calls.
    for dm in re.finditer(r"\b\w+\s*<([^>\n;]+)>\s*\(", src_clean):
        if _is_dart_generic_declaration(src_clean, dm):
            decl_tps = _parse_dart_type_params(dm.group(1))
            if decl_tps:
                after_p = _find_matching_paren(src_clean, dm.end() - 1)
                if after_p != -1:
                    tail_m = _DART_DECL_BODY_RE.match(src_clean[after_p:])
                    if tail_m and tail_m.group(0).endswith("{"):
                        decl_end = _find_matching_brace(src_clean, after_p)
                    else:
                        decl_end = src_clean.find(";", after_p)
                        decl_end = len(src_clean) if decl_end == -1 else decl_end + 1
                    type_param_spans.append((dm.start(), decl_end, decl_tps))

    # 4. Top-level and class-level variable declarations (generic variables, records, late, and destructuring)
    # Restrict indentation to 0-2 spaces to avoid matching local variables inside functions or switch expressions.
    # A top-level function's body sits at two spaces too, so a match inside any
    # function body is skipped as well (#6320).
    body_spans = _dart_function_body_spans(src_clean)
    var_pattern = r"^\s{0,2}(?:late\s+)?(?:(?:final|const|var)\s+)?(?:\([^)]+\)\s+|([a-zA-Z0-9_<>,.?]+(?:\s+[a-zA-Z0-9_<>,.?]+){0,3})\s+)?(?:(\w+)|(?:\w+\s*)?\(([^)]+)\))\s*(?:=|$|;)"
    for m in re.finditer(var_pattern, src_clean, re.MULTILINE):
        var_type = m.group(1)
        single_name = m.group(2)
        destructured_names = m.group(3)

        if not re.match(r"^\s*(?:late|final|const|var)\b", m.group(0)) and not var_type:
            continue
        if _TYPEDEF_LINE.match(m.group(0)):  # declared as an alias in 2.5
            continue
        # A local of a function body is not a declaration of the file. A typed
        # local (`AuthService auth = ...`) still shows that the file uses the
        # type, so that reference is kept, unless the "type" is a word no type
        # can be named (`return value;` is a statement, not a declaration).
        in_body = _in_dart_function_body(body_spans, m.start(2) if single_name else m.start(3))
        if in_body:
            type_word = var_type.split("<")[0].split(".")[-1].strip().rstrip("?") if var_type else ""
            if not (single_name and _DART_IDENTIFIER_RE.fullmatch(type_word)
                    and type_word not in _DART_NON_TYPE_WORDS):
                continue

        if single_name:
            # A name of only `_`/`$` normalizes to nothing: its id would be the
            # bare file stem, which is the file node's own.
            if normalize_id(single_name) and single_name not in {"if", "for", "while", "switch", "catch", "return"}:
                var_line = _line_at(m.start(2))
                if not in_body:
                    var_nid = _make_id(stem, single_name)
                    add_node(var_nid, single_name, line=var_line)
                    add_edge(file_nid, var_nid, "defines", line=var_line)

                # `static const Foo x` and `Foo get x` carry words that are not the type.
                type_words = [w for w in var_type.split("<")[0].split() if w not in _DART_NON_TYPE_WORDS] if var_type else []
                clean_type = type_words[-1].split(".")[-1].rstrip("?") if type_words else ""
                if normalize_id(clean_type) and clean_type not in {"String", "int", "double", "bool", "num", "dynamic", "Object", "List", "Map", "Set", "void"}:
                    if clean_type not in _active_type_params(m.start(1)):
                        type_nid = _make_id(clean_type)
                        add_node(type_nid, clean_type, source_file=None)
                        add_edge(file_nid, type_nid, "references", context="variable_type", line=var_line)
        elif destructured_names:
            destructure_line = _line_at(m.start(3))
            for name in [n.strip() for n in destructured_names.split(",") if n.strip()]:
                if ":" in name:
                    name = name.split(":")[-1].strip()
                if re.match(r"^[a-zA-Z_]\w*$", name) and not re.match(r"^[A-Z]", name):
                    if normalize_id(name) and name not in {"if", "for", "while", "switch", "catch", "return"}:
                        var_nid = _make_id(stem, name)
                        add_node(var_nid, name, line=destructure_line)
                        add_edge(file_nid, var_nid, "defines", line=destructure_line)

    # 5. Top-level and member functions/methods (supports typed/generic/record return types and Riverpod/Bloc references)
    # Restrict indentation to 0-2 spaces to avoid matching nested local functions or methods inside multiline switch statements
    method_pattern = r"^\s{0,2}(?:factory\s+|static\s+|async\s+|external\s+|abstract\s+)?(?:\([^)]+\)|[a-zA-Z0-9_<>,.?]+)(?:\s+[a-zA-Z0-9_<>,.?]+){0,3}\s+(\w+(?:\.\w+)?)\s*\("
    method_matches: list[tuple[re.Match, str]] = []
    for m in re.finditer(method_pattern, src_clean, re.MULTILINE):
        if _TYPEDEF_LINE.match(m.group(0)):  # legacy alias, declared in 2.5
            continue
        if _in_dart_function_body(body_spans, m.start(1)):  # a statement, e.g. `return f(x);`
            continue
        raw_name = m.group(1)
        name = raw_name.split(".")[-1]
        if name in {"if", "for", "while", "switch", "catch", "return", "void", "dynamic", "final", "const", "get", "set"}:
            continue
        if re.match(r"^[A-Z]", name):
            continue
        if not normalize_id(name):  # `Foo._()`: the id would be the file node's own
            continue
        method_matches.append((m, name))
    # A function's id is the file stem plus its name, and `make_id` drops a
    # leading `_` and folds case, so the library-private `_dispose()` and
    # `dispose()` of one file (in one class or in two) minted one id and the
    # second vanished. Group the names by the id they would get and apply
    # `_underscore_salted_nid`, the Python/C#/Solidity/Java rule (#3302,
    # #4415, #5058, #5151): a unique public name keeps the plain id, every
    # other colliding name is salted; a name that collides with nothing keeps
    # its old id. A `_UpperCamel` name is a private type the pattern caught
    # in a constructor call (`return _Page(`), not a function: it joins no group.
    method_names: dict[str, set[str]] = {}
    for _, name in method_matches:
        if not re.match(r"^_+[A-Z]", name):
            method_names.setdefault(_make_id(stem, name), set()).add(name)
    method_groups = {nid: names for nid, names in method_names.items() if len(names) >= 2}
    for m, name in method_matches:
        method_line = _line_at(m.start(1))
        nid = _underscore_salted_nid(_make_id(stem, name), name, method_groups)
        add_node(nid, name, line=method_line)
        add_edge(file_nid, nid, "defines", line=method_line)

        # Get function body using matching brace to extract Riverpod reference patterns
        start_idx = m.start()
        brace_pos = src_clean.find("{", start_idx)
        semi_pos = src_clean.find(";", start_idx)
        arrow_pos = src_clean.find("=>", start_idx)

        has_body = brace_pos != -1
        if has_body and semi_pos != -1 and semi_pos < brace_pos:
            has_body = False
        if has_body and arrow_pos != -1 and arrow_pos < brace_pos:
            has_body = False

        if has_body:
            end_pos = _find_matching_brace(src_clean, start_idx)
            body_type_params = _active_type_params(brace_pos)
            func_body = src_clean[brace_pos:end_pos]

            # Extract Riverpod provider references: ref.watch(provider)
            for rm in re.finditer(r"\bref\.(?:watch|read|listen)\s*\(\s*(\w+)\b", func_body):
                provider_name = rm.group(1)
                provider_nid = _make_id(provider_name)
                add_node(provider_nid, provider_name, source_file=None)
                add_edge(nid, provider_nid, "references", context="riverpod_reference",
                          line=_line_at(brace_pos + rm.start(1)))

            # Extract Bloc event additions: widget.add(MyEvent()) or bloc.add(MyEvent())
            for am in re.finditer(r"\b(?:\w*[Bb]loc\w*|context\.read<\w+>\(\))\.add\(\s*(?:const\s+)?([A-Z]\w*)\b", func_body):
                event_name = am.group(1)
                if event_name not in {"String", "List", "Map", "Set", "Future", "Stream", "Object"}:
                    event_nid = _make_id(event_name)
                    add_node(event_nid, event_name, source_file=None)
                    add_edge(nid, event_nid, "calls", context="bloc_add_event",
                              line=_line_at(brace_pos + am.start(1)))

            # context.read<MyBloc>() or BlocProvider.of<MyBloc>(context)
            for lm in re.finditer(r"\b(?:read|watch|select|of)\s*<([a-zA-Z0-9_]+)>", func_body):
                bloc_name = lm.group(1)
                if (
                    bloc_name not in {"String", "int", "double", "bool", "num", "dynamic", "Object", "void"}
                    and bloc_name not in body_type_params
                ):
                    bloc_nid = _make_id(bloc_name)
                    add_node(bloc_nid, bloc_name, source_file=None)
                    add_edge(nid, bloc_nid, "references", context="bloc_lookup",
                              line=_line_at(brace_pos + lm.start(1)))

            # Universal Navigation Patters (GoRouter, AutoRoute, Navigator)
            for nm in re.finditer(r"\b(?:go|push|goNamed|pushNamed|replace|replaceNamed)\s*\(\s*(?:context\s*,\s*)?['\"]([a-zA-Z0-9_/?=&%-]+)['\"]", func_body):
                route_path = nm.group(1)
                route_nid = _make_id("route", route_path.replace("/", "_").replace("?", "_").replace("=", "_").replace("&", "_"))
                add_node(route_nid, f"Route {route_path}", ftype="concept", source_file=None)
                add_edge(nid, route_nid, "navigates", context="route_path",
                          line=_line_at(brace_pos + nm.start(1)))

            for cm in re.finditer(r"\b(?:go|push|goNamed|pushNamed|replace|replaceNamed)\s*\(\s*(?:context\s*,\s*)?([A-Z][a-zA-Z0-9_]*\.[a-zA-Z0-9_]+)", func_body):
                route_const = cm.group(1)
                route_nid = _make_id("route", route_const.replace(".", "_"))
                add_node(route_nid, route_const, ftype="concept", source_file=None)
                add_edge(nid, route_nid, "navigates", context="route_const",
                          line=_line_at(brace_pos + cm.start(1)))

            for om in re.finditer(r"\b(?:push|replace)\s*\(\s*(?:context\s*,\s*)?.*?\b([A-Z]\w*(?:Route|Screen|Page))\b", func_body):
                route_class = om.group(1)
                route_nid = _make_id(route_class)
                add_node(route_nid, route_class, source_file=None)
                add_edge(nid, route_nid, "navigates", context="route_object",
                          line=_line_at(brace_pos + om.start(1)))

    # 6. Imports and Exports
    # A directive may carry configurable URIs that pick a platform-specific
    # library: `export 'x_stub.dart' if (dart.library.io) 'x_io.dart';`. The
    # default URI keeps its plain edge; every `if (...)` alternative is emitted
    # too, tagged context="conditional_uri", because the real implementation
    # usually lives there. A string literal inside the condition itself
    # (`if (dart.library.io == 'true')`) is part of the test, not a URI.
    quoted = r"""(?:'[^']*'|"[^"]*")"""
    condition = rf"""if\s*\(\s*[\w.]+\s*(?:==\s*{quoted}\s*)?\)\s*"""
    branch_re = re.compile(rf"""{condition}(['"])(?P<uri>[^'"]+)\1""")
    for kind, relation in (("import", "imports"), ("export", "exports")):
        directive_re = re.compile(
            rf"""^\s*{kind}\s+(['"])(?P<uri>[^'"]+)\1(?P<branches>(?:\s*{condition}{quoted})*)""",
            re.MULTILINE,
        )
        for m in directive_re.finditer(src_clean):
            uris: list[tuple[str, int, str | None]] = [(m.group("uri"), m.start("uri"), None)]
            for bm in branch_re.finditer(m.group("branches")):
                uris.append((bm.group("uri"), m.start("branches") + bm.start("uri"), "conditional_uri"))
            for pkg, offset, context in uris:
                # A URI that names a file on disk points at that file's own node,
                # so "who imports this file" and `affected` work (#2329); one
                # outside the project keeps its URI node.
                resolved = _resolve_dart_import_target(pkg, str(path))
                if resolved is not None:
                    add_edge(file_nid, _make_id(str(resolved)), relation, context=context, line=_line_at(offset))
                    edges[-1]["target_file"] = str(resolved)
                    continue
                tgt_nid = _make_id(pkg)
                add_node(tgt_nid, pkg, source_file=None)
                add_edge(file_nid, tgt_nid, relation, context=context, line=_line_at(offset))

    # 7. Generic Invocations / Type Lookups (Universal Dependency Lookup)
    # Matches any method call with type parameters: methodName<Type>() or object.methodName<Type>()
    # Automatically extracts GetIt, Injectable, Riverpod, Provider, BlocProvider, and InheritedWidget type lookups!
    generic_call_pattern = r"\b\w+<([a-zA-Z0-9_.]+(?:<[a-zA-Z0-9_.,\s<>]+>)?)\s*>\s*\("
    type_blacklist = {"String", "int", "double", "bool", "num", "dynamic", "Object", "List", "Map", "Set", "Future", "Stream", "void"}
    for m in re.finditer(generic_call_pattern, src_clean):
        if _is_dart_generic_declaration(src_clean, m):
            continue
        type_name = m.group(1).split(".")[-1].strip()
        clean_name = type_name.split("<")[0].strip()
        if clean_name not in type_blacklist and clean_name not in _active_type_params(m.start(1)):
            target_nid = _make_id(clean_name)
            add_node(target_nid, clean_name, source_file=None)
            add_edge(file_nid, target_nid, "references", context="type_lookup",
                      line=_line_at(m.start(1)))

    if is_part:
        # The library includes this part; the part physically contains the
        # declarations the library defines from it. Ids stay in the library's
        # namespace, so the library is not split in two.
        part_edges = [{**e, "source": own_nid, "relation": "contains"}
                      for e in edges
                      if e["source"] == file_nid and e["relation"] == "defines"]
        add_edge(file_nid, own_nid, "includes", line=part_of_line)
        edges.extend(part_edges)
        # The symbols' ids carry the library's prefix while their source_file is
        # this part, so extract()'s id canonicalization has to be told which
        # file the prefix belongs to (#3522). Transient: extract() drops it.
        for n in nodes:
            if n["id"] != own_nid and n.get("source_file") == str(path):
                n["_id_scope_file"] = str(parent_path)

    # 8. Dartdoc-declared API surface
    # A documented constructor and its documented parameters are API surface the
    # author chose to describe, but no earlier pass mints a node for either: the
    # method pass skips any name starting uppercase (so every constructor), and
    # parameter lists are never walked. Create them here — only when a doc block
    # points at them, so this stays proportional to the documentation rather than
    # minting a node for every constructor in the corpus.
    dartdoc_nid_by_label: dict[str, str] = {}
    for ctor_label, (ctor_type, ctor_name) in dartdoc_constructors.items():
        type_nid = _make_id(stem, ctor_type)
        if type_nid not in defined:
            continue
        ctor_nid = _make_id(stem, _dartdoc_constructor_key(ctor_type, ctor_name))
        if ctor_nid in (type_nid, file_nid):
            continue
        add_node(ctor_nid, ctor_label)
        add_edge(type_nid, ctor_nid, "contains", context="dartdoc_constructor")
        dartdoc_nid_by_label[ctor_label] = ctor_nid

    for ctor_label, param_label in dartdoc_parameters:
        ctor_nid = dartdoc_nid_by_label.get(ctor_label)
        if ctor_nid is None:
            continue
        param_nid = _make_id(stem, param_label)
        if param_nid in (ctor_nid, file_nid):
            continue
        # A `this.x` parameter forwards to a field that already has a node, so
        # this reuses it rather than declaring a second owner for the same prop —
        # hence `references`, not `contains`.
        add_node(param_nid, param_label)
        add_edge(ctor_nid, param_nid, "references", context="dartdoc_parameter")

    # 9. Dartdoc cross-references
    # Only the parts a human curated as a relation become edges. `See also:` is an
    # explicit "these belong together" list; a {@tool} block names the runnable file
    # that shows how to use the symbol; {@template}/{@macro} is dartdoc's own
    # transclusion, so linking them makes reused documentation traversable across
    # files and packages. Inline `[Foo]` mentions in prose are deliberately NOT
    # emitted: on Flutter's src/material they add ~6.6k edges (+16%) that mostly
    # restate relations the AST passes above already found.
    # Every edge is tagged `context="dartdoc_*"` so a doc-stated relation stays
    # distinguishable from one proven by code (#2270).
    def add_dartdoc_edges(owner_nid: str, doc: dict) -> None:
        for name in doc["see_also"]:
            if name in _DARTDOC_REF_NOISE:
                continue
            if name[:1].isupper():
                target_nid = _make_id(name)          # a type: resolve globally
            else:
                target_nid = _make_id(stem, name)    # a top-level function declared here
                if target_nid not in defined:
                    continue                         # a bare member ref resolves to nothing
            if target_nid == owner_nid:
                continue
            add_node(target_nid, name, source_file=None)
            add_edge(owner_nid, target_nid, "references", context="dartdoc_see_also")

        for sample in doc["samples"]:
            sample_nid = _make_id(sample)
            add_node(sample_nid, sample, source_file=None)
            add_edge(owner_nid, sample_nid, "references", context="dartdoc_sample")

        for template_id in doc["templates"]:
            template_nid = _make_id("dartdoc", template_id)
            add_node(template_nid, f"{{@template {template_id}}}", ftype="concept")
            add_edge(owner_nid, template_nid, "defines", context="dartdoc_template")

        for macro_id in doc["macros"]:
            template_nid = _make_id("dartdoc", macro_id)
            add_node(template_nid, f"{{@template {macro_id}}}", ftype="concept", source_file=None)
            add_edge(owner_nid, template_nid, "references", context="dartdoc_macro")

    if not is_part and library_doc:
        add_dartdoc_edges(file_nid, library_doc)
    for owner_label, doc in dartdoc_by_label.items():
        owner_nid = dartdoc_nid_by_label.get(owner_label) or _make_id(stem, owner_label)
        if owner_nid in defined:
            add_dartdoc_edges(owner_nid, doc)

    return {"nodes": nodes, "edges": edges}
