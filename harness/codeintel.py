"""Code intelligence: AST symbol index and dependency graph (stdlib only).

Phase 1 implements the AST / static-analysis / dependency-graph concepts
for a coding agent without new dependencies:

- Python files are parsed with the stdlib ``ast`` module (definitions,
  references, imports).
- JS/TS/HTML/CSS files use small, dependency-free extractors (regular
  expressions and ``html.parser``). Tree-sitter can replace these later
  behind the same interface when evals show the lite version is not enough.
- Files connect into a dependency graph via resolved imports and shared
  symbol references, weighted by ``sqrt(reference count)``.

All results are approximations by name matching: dynamic dispatch,
reflection, and same-name collisions can mislink. Treat the graph as
navigation hints; correctness still comes from verify().
"""

from __future__ import annotations

import ast
import math
import os
import re
import posixpath
from html.parser import HTMLParser
from pathlib import Path

SUPPORTED_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css"}
SKIP_DIRS = {
    ".git", ".venv", ".worktrees", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".tox", "dist", "build",
}
MAX_FILE_BYTES = 1_000_000

_JS_KEYWORDS = {
    "const", "let", "var", "function", "return", "if", "else", "for",
    "while", "import", "from", "export", "class", "new", "typeof", "default",
}

# Cache parsed files by (path, mtime_ns, size): agent edits change mtime,
# so stale entries are never reused after a file changes.
_CACHE: dict[tuple[str, int, int], dict] = {}


def _supported_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() in SUPPORTED_SUFFIXES:
                found.append(Path(dirpath) / filename)
    return found


def has_supported_files(root: Path) -> bool:
    """True when the tree contains at least one supported source file."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for filename in filenames:
            if Path(filename).suffix.lower() in SUPPORTED_SUFFIXES:
                return True
    return False


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _parse_python(text: str) -> tuple[list[dict], list[tuple[str, int]], list[str]]:
    """Return (definitions, references, imports) for one Python file."""
    defs: list[dict] = []
    refs: list[tuple[str, int]] = []
    imports: list[str] = []
    tree = ast.parse(text)

    def signature(node: ast.AST, name: str) -> str:
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                try:
                    bases.append(ast.unparse(base))
                except Exception:
                    bases.append("...")
            if bases:
                return f"class {name}({', '.join(bases)})"
            return f"class {name}"
        args = []
        params = getattr(node, "args", None)
        if params is not None:
            args = [a.arg for a in params.args]
        return f"def {name}({', '.join(args)})"

    def visit(node: ast.AST, current_class: str | None) -> None:
        if isinstance(node, ast.ClassDef):
            defs.append({
                "name": node.name, "kind": "class", "line": node.lineno,
                "signature": signature(node, node.name),
            })
            for child in node.body:
                visit(child, node.name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "method" if current_class else "function"
            if current_class:
                display = f"{current_class}.{node.name}"
            else:
                display = node.name
            defs.append({
                "name": node.name, "kind": kind, "line": node.lineno,
                "signature": signature(node, display),
            })
            for child in node.body:
                visit(child, None)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
            return
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports.append("." * node.level + module)
            return
        if isinstance(node, ast.Name):
            refs.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            refs.append((node.attr, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, current_class)

    visit(tree, None)
    return defs, refs, imports


_JS_DEF_PATTERNS = [
    ("function", re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)")),
    ("class", re.compile(r"\bclass\s+([A-Za-z_$][\w$]*)\b")),
    ("variable", re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=")),
]
_JS_IMPORT_RE = re.compile(
    r"""(?:\bfrom\s+|\bimport\s+|\brequire\s*\()\s*['"]([^'"]+)['"]"""
)
_JS_TOKEN_RE = re.compile(r"[A-Za-z_$][\w$]*")


def _parse_js(text: str) -> tuple[list[dict], list[tuple[str, int]], list[str]]:
    defs: list[dict] = []
    refs: list[tuple[str, int]] = []
    imports: list[str] = []
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        for kind, pattern in _JS_DEF_PATTERNS:
            for match in pattern.finditer(line):
                name = match.group(1)
                sig = f"{kind} {name}"
                if kind == "function" and match.groups() and len(match.groups()) >= 2:
                    sig = f"function {name}({match.group(2).strip()})"
                defs.append({"name": name, "kind": kind, "line": lineno, "signature": sig})
        for match in _JS_IMPORT_RE.finditer(line):
            imports.append(match.group(1))
        for match in _JS_TOKEN_RE.finditer(line):
            token = match.group(0)
            if token not in _JS_KEYWORDS:
                refs.append((token, lineno))
    return defs, refs, imports


def _parse_css(text: str) -> tuple[list[dict], list[tuple[str, int]], list[str]]:
    defs: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "{" not in line:
            continue
        selector = line.split("{", 1)[0]
        for match in re.finditer(r"\.([A-Za-z_][\w-]*)", selector):
            defs.append({
                "name": match.group(1), "kind": "class", "line": lineno,
                "signature": f".{match.group(1)}",
            })
        for match in re.finditer(r"#([A-Za-z_][\w-]*)", selector):
            defs.append({
                "name": match.group(1), "kind": "id", "line": lineno,
                "signature": f"#{match.group(1)}",
            })
    return defs, [], []


class _HTMLCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.defs: list[dict] = []
        self.refs: list[tuple[str, int]] = []
        self.imports: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        line = self.getpos()[0]
        attr = dict(attrs)
        if attr.get("id"):
            self.defs.append({
                "name": attr["id"], "kind": "id", "line": line,
                "signature": f'id="{attr["id"]}"',
            })
        for token in (attr.get("class") or "").split():
            self.refs.append((token, line))
        for key in ("href", "src"):
            value = attr.get(key) or ""
            if value and not value.startswith(("http://", "https://", "#", "data:")):
                self.imports.append(value)


def _parse_html(text: str) -> tuple[list[dict], list[tuple[str, int]], list[str]]:
    collector = _HTMLCollector()
    collector.feed(text)
    return collector.defs, collector.refs, collector.imports


def _load_file(root: Path, path: Path) -> dict | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    if stat.st_size > MAX_FILE_BYTES:
        return None
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    suffix = path.suffix.lower()
    info: dict = {
        "path": _rel(root, path), "defs": [], "refs": [], "ref_counts": {},
        "imports": [], "error": "",
    }
    try:
        if suffix == ".py":
            defs, refs, imports = _parse_python(text)
        elif suffix == ".html":
            defs, refs, imports = _parse_html(text)
        elif suffix == ".css":
            defs, refs, imports = _parse_css(text)
        else:
            defs, refs, imports = _parse_js(text)
    except SyntaxError as exc:
        info["error"] = str(exc)
        defs, refs, imports = [], [], []
    info["defs"] = defs
    info["refs"] = refs
    info["imports"] = imports
    counts: dict[str, int] = {}
    for name, _line in refs:
        counts[name] = counts.get(name, 0) + 1
    info["ref_counts"] = counts
    if len(_CACHE) > 5000:
        _CACHE.clear()
    _CACHE[cache_key] = info
    return info


def _resolve_import(from_rel: str, spec: str, file_set: set[str]) -> str:
    """Resolve one import specifier to a repo-relative file path, or ''."""
    suffix = Path(from_rel).suffix.lower()
    candidates: list[str] = []
    if suffix == ".py":
        if spec.startswith("."):
            level = len(spec) - len(spec.lstrip("."))
            module = spec.lstrip(".")
            parts = from_rel.split("/")[:-1]
            if level > 1:
                parts = parts[: len(parts) - (level - 1)] if level - 1 <= len(parts) else []
            base = "/".join(parts + ([module.replace(".", "/")] if module else []))
            candidates = [base + ".py", base + "/__init__.py"] if base else []
        else:
            dotted = spec.replace(".", "/")
            candidates = [dotted + ".py", dotted + "/__init__.py"]
            if not any(c in file_set for c in candidates):
                matches = sorted(p for p in file_set if p.endswith("/" + candidates[0]) or p == candidates[0])
                return matches[0] if matches else ""
    else:
        if spec.startswith("."):
            base_dir = posixpath.dirname(from_rel)
            stem = posixpath.normpath(posixpath.join(base_dir, spec))
            candidates = [
                stem, stem + ".js", stem + ".ts", stem + ".jsx", stem + ".tsx",
                stem + ".html", stem + "/index.html", stem + "/index.js",
            ]
        else:
            candidates = [spec]
    for candidate in candidates:
        if candidate in file_set:
            return candidate
    return ""


def build_index(root: Path) -> dict:
    """Parse supported files and build definition/reference/import edges."""
    files: list[dict] = []
    for path in _supported_files(root):
        info = _load_file(root, path)
        if info is not None:
            files.append(info)
    file_set = {info["path"] for info in files}
    defs_by_name: dict[str, list[tuple[str, dict]]] = {}
    for info in files:
        for definition in info["defs"]:
            defs_by_name.setdefault(definition["name"], []).append((info["path"], definition))
    edges: dict[str, dict[str, float]] = {info["path"]: {} for info in files}
    for info in files:
        src = info["path"]
        resolved_imports: set[str] = set()
        for spec in info["imports"]:
            target = _resolve_import(src, spec, file_set)
            if target and target != src:
                resolved_imports.add(target)
        for target in resolved_imports:
            edges[src][target] = edges[src].get(target, 0.0) + 5.0
        for name, count in info["ref_counts"].items():
            for def_path, _definition in defs_by_name.get(name, []):
                if def_path != src:
                    edges[src][def_path] = edges[src].get(def_path, 0.0) + math.sqrt(count)
    return {"files": files, "defs_by_name": defs_by_name, "edges": edges}


def _ranked_definitions(index: dict, query: str) -> list[tuple[float, str, dict]]:
    files = index["files"]
    defs_by_name = index["defs_by_name"]
    edges = index["edges"]
    query_tokens = [t for t in re.split(r"\W+", query.lower()) if t]
    indegree: dict[str, int] = {info["path"]: 0 for info in files}
    for targets in edges.values():
        for target in targets:
            indegree[target] = indegree.get(target, 0) + 1
    scored: list[tuple[float, str, dict]] = []
    for info in files:
        for definition in info["defs"]:
            score = 0.5 * indegree.get(info["path"], 0)
            for other in files:
                if other["path"] == info["path"]:
                    continue
                count = other["ref_counts"].get(definition["name"], 0)
                if count:
                    score += math.sqrt(count)
            lowered_name = definition["name"].lower()
            lowered_path = info["path"].lower()
            for token in query_tokens:
                if token == lowered_name or token in lowered_path:
                    score = score * 10.0 + 10.0
                    break
            scored.append((score, info["path"], definition))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]["line"]))
    return scored


def repo_map(root: Path, query: str = "", max_chars: int = 4000) -> str:
    """Ranked, budget-capped outline: file -> top symbol signatures."""
    index = build_index(root)
    if not index["files"]:
        return "(no supported source files found)"
    ranked = _ranked_definitions(index, query)
    if not ranked:
        return "(no symbols found in supported files)"
    selected: list[tuple[str, dict]] = []
    used = 0
    for _score, path, definition in ranked:
        line_len = len(definition["signature"]) + 24
        if used + line_len > max_chars and selected:
            break
        selected.append((path, definition))
        used += line_len
    grouped: dict[str, list[dict]] = {}
    for path, definition in selected:
        grouped.setdefault(path, []).append(definition)
    lines: list[str] = []
    for path, definitions in grouped.items():
        lines.append(path)
        for definition in definitions:
            lines.append(f"  {definition['signature']} :{definition['line']}")
    skipped = [i["path"] for i in index["files"] if i.get("error")]
    if skipped:
        lines.append(f"({len(skipped)} unparseable file(s) skipped)")
    return "\n".join(lines)


def find_symbol(root: Path, name: str, kind: str = "any") -> str:
    """List definition/reference lines for an exact symbol name."""
    short_name = name.rsplit(".", 1)[-1]
    index = build_index(root)
    lines: list[str] = []
    if kind in ("any", "definition"):
        for path, definition in index["defs_by_name"].get(short_name, []):
            lines.append(
                f"{path}:{definition['line']} definition {definition['kind']} {definition['signature']}"
            )
    if kind in ("any", "reference"):
        for info in index["files"]:
            for ref_name, line_no in info["refs"]:
                if ref_name == short_name:
                    lines.append(f"{info['path']}:{line_no} reference {ref_name}")
    if not lines:
        return f"(no matches for '{short_name}' in supported files)"
    if len(lines) > 100:
        lines = lines[:100] + [f"... ({len(lines) - 100} more)"]
    return "\n".join(lines)


def related_files(root: Path, rel_path: str, limit: int = 20) -> str:
    """Files connected to rel_path by shared symbols or imports, ranked."""
    index = build_index(root)
    by_path = {info["path"]: info for info in index["files"]}
    target = by_path.get(rel_path)
    if target is None:
        return f"(file not in index: {rel_path})"
    scores: dict[str, float] = {}
    shared: dict[str, set[str]] = {}

    def bump(other_path: str, symbol: str, weight: float) -> None:
        if other_path == rel_path:
            return
        scores[other_path] = scores.get(other_path, 0.0) + weight
        shared.setdefault(other_path, set()).add(symbol)

    target_def_names = {d["name"] for d in target["defs"]}
    for info in index["files"]:
        if info["path"] == rel_path:
            continue
        for name in target_def_names:
            count = info["ref_counts"].get(name, 0)
            if count:
                bump(info["path"], name, math.sqrt(count))
        for name, count in info["ref_counts"].items():
            if any(d["name"] == name for d in info["defs"]):
                bump(info["path"], name, math.sqrt(count))
    for other_path in index["edges"].get(rel_path, {}):
        if other_path != rel_path:
            scores[other_path] = scores.get(other_path, 0.0) + 5.0
            shared.setdefault(other_path, set()).add("(import)")
    for src, targets in index["edges"].items():
        if rel_path in targets and src != rel_path:
            scores[src] = scores.get(src, 0.0) + 5.0
            shared.setdefault(src, set()).add("(imported-by)")
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    if not ranked:
        return f"(no related files for {rel_path})"
    lines: list[str] = []
    for path, _score in ranked:
        names = sorted(shared.get(path, set()))
        shown = ", ".join(names[:8])
        if len(names) > 8:
            shown += f", +{len(names) - 8} more"
        lines.append(f"{path} (shared: {shown})")
    return "\n".join(lines)
